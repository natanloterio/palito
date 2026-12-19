//! GPU i-quant kernels (IQ2_XXS, IQ2_XS, IQ1_S, IQ3_S, IQ1_M) against the CPU
//! dequantizer in `gguf::decode`, which is itself pinned to gguf-py golden vectors.

use super::*;

const IQ_KINDS: [(u32, usize); 5] = [(16, 66), (17, 74), (19, 50), (21, 110), (29, 56)];
/// The wave4 kernels also cover IQ4_XS (23), which shares the 256-element super-block.
const WAVE4_KINDS: [(u32, usize); 6] = [(16, 66), (17, 74), (19, 50), (21, 110), (29, 56), (23, 136)];

/// Deterministic pseudo-random packed rows with sane finite f16 scales.
fn iq_fixture(kind: u32, size: usize, width: usize, rows: usize) -> Vec<u8> {
    let blocks = width / 256 * rows;
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(kind);
    let mut bytes = vec![0u8; blocks * size];
    for b in bytes.iter_mut() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *b = state as u8;
    }
    for (n, block) in bytes.chunks_exact_mut(size).enumerate() {
        let d = half::f16::from_f32(0.004 + 0.001 * (n % 7) as f32).to_bits();
        if kind == 29 {
            for (w, nib) in (0..4).map(|w| (48 + 2 * w, (d >> (4 * w)) & 15)) {
                let v = u16::from_le_bytes([block[w], block[w + 1]]) & 0x0fff | (nib << 12);
                block[w..w + 2].copy_from_slice(&v.to_le_bytes());
            }
        } else {
            block[0..2].copy_from_slice(&d.to_le_bytes());
        }
    }
    bytes
}

fn cpu_rows(kind: u32, size: usize, bytes: &[u8], width: usize, x: &[f32]) -> Vec<f64> {
    let mut row = vec![0.0f32; width];
    bytes
        .chunks_exact(width / 256 * size)
        .map(|packed| {
            for (inp, out) in packed.chunks_exact(size).zip(row.chunks_exact_mut(256)) {
                crate::gguf::decode(kind, inp, out);
            }
            row.iter().zip(x).map(|(w, x)| f64::from(*w) * f64::from(*x)).sum()
        })
        .collect()
}

#[test]
fn iq_matvec_and_prefill_match_cpu_dequant() -> Result<()> {
    let Ok(context) = CudaContext::new(0) else {
        return Ok(());
    };
    let module = context
        .load_module(
            compile_ptx_with_opts(
                concat!(include_str!("kernels.cu"), "\n", include_str!("prefill.cu")),
                CompileOptions {
                    fmad: Some(false),
                    ..Default::default()
                },
            )
            .map_err(failure)?,
        )
        .map_err(failure)?;
    let stream = context.default_stream();
    let matvec = module.load_function("matvec").map_err(failure)?;
    let prefill = module.load_function("prefill_matmul").map_err(failure)?;
    let (width, rows, tokens) = (512usize, 40usize, 3usize);
    let x: Vec<f32> = (0..tokens * width)
        .map(|i| ((i * 7919) % 1000) as f32 / 333.3 - 1.5)
        .collect();
    let d_x = stream.clone_htod(&x).map_err(failure)?;
    let zero_ids = stream.alloc_zeros::<i32>(4).map_err(failure)?;
    for (kind, size) in IQ_KINDS {
        let bytes = iq_fixture(kind, size, width, rows);
        let d_w = stream.clone_htod(&bytes).map_err(failure)?;
        let (kind_i32, width_i32, rows_i32, tokens_i32) =
            (kind as i32, width as i32, rows as i32, tokens as i32);

        let mut y = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
        let mut args = stream.launch_builder(&matvec);
        args.arg(&d_w)
            .arg(&kind_i32)
            .arg(&d_x)
            .arg(&mut y)
            .arg(&width_i32)
            .arg(&rows_i32)
            .arg(&zero_ids)
            .arg(&0i32)
            .arg(&0i32);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let got = stream.clone_dtoh(&y).map_err(failure)?;
        let want = cpu_rows(kind, size, &bytes, width, &x[..width]);
        assert_close(kind, "matvec", &got, &want);

        let mut yp = stream.alloc_zeros::<f32>(rows * tokens).map_err(failure)?;
        let mut args = stream.launch_builder(&prefill);
        args.arg(&d_w)
            .arg(&kind_i32)
            .arg(&d_x)
            .arg(&mut yp)
            .arg(&width_i32)
            .arg(&rows_i32)
            .arg(&tokens_i32);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (rows as u32, (tokens as u32).div_ceil(4), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let got = stream.clone_dtoh(&yp).map_err(failure)?;
        for t in 0..tokens {
            let want = cpu_rows(kind, size, &bytes, width, &x[t * width..(t + 1) * width]);
            assert_close(kind, "prefill_matmul", &got[t * rows..(t + 1) * rows], &want);
        }
    }
    Ok(())
}

fn assert_close(kind: u32, kernel: &str, got: &[f32], want: &[f64]) {
    for (r, (g, w)) in got.iter().zip(want).enumerate() {
        let tol = 1e-4 * w.abs().max(1.0);
        assert!(
            (f64::from(*g) - w).abs() <= tol,
            "{kernel} kind {kind} row {r}: gpu {g} vs cpu {w}"
        );
    }
}

/// The wave4 decode kernels (`w4_matvec_fast`, and `w4_matvec_cols` over 3
/// inputs) match the CPU dequantization for every IQ type.
#[test]
fn iq_wave4_matvec_matches_cpu_dequant() -> Result<()> {
    let Ok(context) = CudaContext::new(0) else {
        return Ok(());
    };
    let attr = |a| context.attribute(a).map_err(failure);
    let major = attr(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
    let minor = attr(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
    let src = format!(
        "#define CUDA_PACKED_DECODE\n#define CUDA_NATIVE_HALF 1\n{}\n{}\n{}",
        include_str!("kernels.cu"),
        include_str!("prefill.cu"),
        include_str!("wave4.cu")
    );
    let module = context
        .load_module(
            compile_ptx_with_opts(
                src,
                CompileOptions {
                    fmad: Some(false),
                    options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                    ..Default::default()
                },
            )
            .map_err(failure)?,
        )
        .map_err(failure)?;
    let stream = context.default_stream();
    let fast = module.load_function("w4_matvec_fast").map_err(failure)?;
    let cols = module.load_function("w4_matvec_cols").map_err(failure)?;
    // 1024 wide: four super-blocks, so multi-warp row splits are exercised.
    let (width, rows, ncols) = (1024usize, 40usize, 3usize);
    let x: Vec<f32> = (0..ncols * width)
        .map(|i| ((i * 7919) % 1000) as f32 / 333.3 - 1.5)
        .collect();
    let d_x = stream.clone_htod(&x).map_err(failure)?;
    let zero_ids = stream.alloc_zeros::<i32>(4).map_err(failure)?;
    for (kind, size) in WAVE4_KINDS {
        let bytes = iq_fixture(kind, size, width, rows);
        let d_w = stream.clone_htod(&bytes).map_err(failure)?;
        let (kind_i32, width_i32, rows_i32, ncols_i32) =
            (kind as i32, width as i32, rows as i32, ncols as i32);
        let (gx, gy, gz) = crate::cuda::matvec_grid(
            crate::cuda::CudaMatmul::F32Tiled,
            kind_i32,
            rows_i32,
            1,
            width_i32,
        );

        let mut y = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
        let mut args = stream.launch_builder(&fast);
        args.arg(&d_w)
            .arg(&kind_i32)
            .arg(&d_x)
            .arg(&mut y)
            .arg(&width_i32)
            .arg(&rows_i32)
            .arg(&zero_ids)
            .arg(&0i32)
            .arg(&0i32);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (gx, gy, gz),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let single = stream.clone_dtoh(&y).map_err(failure)?;
        let want = cpu_rows(kind, size, &bytes, width, &x[..width]);
        assert_close(kind, "w4_matvec_fast", &single, &want);

        let mut yc = stream.alloc_zeros::<f32>(rows * ncols).map_err(failure)?;
        let mut args = stream.launch_builder(&cols);
        args.arg(&d_w)
            .arg(&kind_i32)
            .arg(&d_x)
            .arg(&mut yc)
            .arg(&width_i32)
            .arg(&rows_i32)
            .arg(&ncols_i32);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (gx * ncols as u32, gy, gz),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let got = stream.clone_dtoh(&yc).map_err(failure)?;
        // Column 0 is bit-identical to the single-input kernel.
        assert_eq!(&got[..rows], &single[..], "w4_matvec_cols kind {kind} col 0");
        for c in 0..ncols {
            let want = cpu_rows(kind, size, &bytes, width, &x[c * width..(c + 1) * width]);
            assert_close(kind, "w4_matvec_cols", &got[c * rows..(c + 1) * rows], &want);
        }
    }
    Ok(())
}

fn wave4_module(context: &Arc<CudaContext>, fmad: bool) -> Result<Arc<cudarc::driver::CudaModule>> {
    let attr = |a| context.attribute(a).map_err(failure);
    let major = attr(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
    let minor = attr(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
    let src = format!(
        "#define CUDA_PACKED_DECODE\n#define CUDA_NATIVE_HALF 1\n{}\n{}\n{}",
        include_str!("kernels.cu"),
        include_str!("prefill.cu"),
        include_str!("wave4.cu")
    );
    let ptx = compile_ptx_with_opts(
        src,
        CompileOptions {
            fmad: Some(fmad),
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        },
    )
    .map_err(failure)?;
    context.load_module(ptx).map_err(failure)
}

/// Decode-speed bench of `w4_matvec_fast` per weight kind at an expert-like
/// shape: `cargo test --release --features cuda --lib w4_matvec_bandwidth -- --ignored --nocapture`.
#[test]
#[ignore]
fn w4_matvec_bandwidth() -> Result<()> {
    let Ok(context) = CudaContext::new(0) else {
        return Ok(());
    };
    let module = wave4_module(&context, true)?;
    let stream = context.default_stream();
    let fast = module.load_function("w4_matvec_fast").map_err(failure)?;
    // Many copies of the matrix so the weights come from DRAM, not L2.
    let (width, rows, copies, reps) = (2048usize, 4096usize, 24usize, 20usize);
    let x: Vec<f32> = (0..width).map(|i| ((i * 7919) % 1000) as f32 / 333.3 - 1.5).collect();
    let d_x = stream.clone_htod(&x).map_err(failure)?;
    let zero_ids = stream.alloc_zeros::<i32>(4).map_err(failure)?;
    let mut y = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
    for (kind, size) in [(21u32, 110usize), (23, 136), (12, 144), (8, 0), (19, 50)] {
        let row_bytes = if kind == 8 { width / 32 * 34 } else { width / 256 * size };
        let bytes = if kind == 8 || kind == 12 {
            vec![0x11u8; row_bytes * rows]
        } else {
            iq_fixture(kind, size, width, rows)
        };
        let mats: Vec<_> = (0..copies)
            .map(|_| stream.clone_htod(&bytes).map_err(failure))
            .collect::<Result<_>>()?;
        let (kind_i32, width_i32, rows_i32) = (kind as i32, width as i32, rows as i32);
        let grid = crate::cuda::matvec_grid(crate::cuda::CudaMatmul::F32Tiled, kind_i32, rows_i32, 1, width_i32);
        let launch = |w: &CudaSlice<u8>, y: &mut CudaSlice<f32>| -> Result<()> {
            let mut args = stream.launch_builder(&fast);
            args.arg(w).arg(&kind_i32).arg(&d_x).arg(y).arg(&width_i32).arg(&rows_i32)
                .arg(&zero_ids).arg(&0i32).arg(&0i32);
            unsafe {
                args.launch(LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: 0 })
            }
            .map(|_| ())
            .map_err(failure)
        };
        for w in &mats {
            launch(w, &mut y)?;
        }
        stream.synchronize().map_err(failure)?;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            for w in &mats {
                launch(w, &mut y)?;
            }
        }
        stream.synchronize().map_err(failure)?;
        let secs = t.elapsed().as_secs_f64();
        let launches = (reps * copies) as f64;
        println!(
            "kind {kind:2}: {:6.1} us/launch, {:6.1} GB/s",
            secs / launches * 1e6,
            (row_bytes * rows) as f64 * launches / secs / 1e9
        );
    }
    Ok(())
}

/// `w4_matvec_q4k_cols` gives, column for column, exactly the bits of
/// `w4_matvec_fast` on each input alone (the MTP verify relies on it).
#[test]
fn q4k_cols_is_bit_identical_to_single_decode() -> Result<()> {
    let Ok(context) = CudaContext::new(0) else {
        return Ok(());
    };
    let attr = |a| context.attribute(a).map_err(failure);
    let major = attr(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
    let minor = attr(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
    let src = format!(
        "#define CUDA_PACKED_DECODE\n#define CUDA_NATIVE_HALF 1\n{}\n{}\n{}",
        include_str!("kernels.cu"),
        include_str!("prefill.cu"),
        include_str!("wave4.cu")
    );
    let module = context
        .load_module(
            compile_ptx_with_opts(
                src,
                CompileOptions {
                    fmad: Some(false),
                    options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                    ..Default::default()
                },
            )
            .map_err(failure)?,
        )
        .map_err(failure)?;
    let stream = context.default_stream();
    let fast = module.load_function("w4_matvec_fast").map_err(failure)?;
    let cols = module.load_function("w4_matvec_q4k_cols").map_err(failure)?;
    let zero_ids = stream.alloc_zeros::<i32>(4).map_err(failure)?;
    for (width, rows) in [(2048usize, 96usize), (4096, 40)] {
        // Q4_K: 144-byte blocks, f16 d and dmin kept small and finite.
        let mut bytes: Vec<u8> = (0..rows * width / 256 * 144)
            .map(|i| ((i * 2654435761usize) >> 7) as u8)
            .collect();
        for b in bytes.chunks_mut(144) {
            b[..4].copy_from_slice(&[0x00, 0x20, 0x00, 0x1c]);
        }
        let d_w = stream.clone_htod(&bytes).map_err(failure)?;
        let (width_i32, rows_i32) = (width as i32, rows as i32);
        let (gx, gy, gz) =
            crate::cuda::matvec_grid(crate::cuda::CudaMatmul::F32Tiled, 12, rows_i32, 1, width_i32);
        for ncols in 2..=4usize {
            let x: Vec<f32> = (0..ncols * width)
                .map(|i| ((i * 7919 + ncols) % 1000) as f32 / 333.3 - 1.5)
                .collect();
            let d_x = stream.clone_htod(&x).map_err(failure)?;
            let mut yc = stream.alloc_zeros::<f32>(rows * ncols).map_err(failure)?;
            let ncols_i32 = ncols as i32;
            let mut args = stream.launch_builder(&cols);
            args.arg(&d_w).arg(&d_x).arg(&mut yc).arg(&width_i32).arg(&rows_i32).arg(&ncols_i32);
            let cfg = LaunchConfig {
                grid_dim: (gx, gy, gz),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(cfg) }.map_err(failure)?;
            let got = stream.clone_dtoh(&yc).map_err(failure)?;
            for c in 0..ncols {
                let x_c = stream.clone_htod(&x[c * width..(c + 1) * width]).map_err(failure)?;
                let mut y = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
                let mut args = stream.launch_builder(&fast);
                args.arg(&d_w)
                    .arg(&12i32)
                    .arg(&x_c)
                    .arg(&mut y)
                    .arg(&width_i32)
                    .arg(&rows_i32)
                    .arg(&zero_ids)
                    .arg(&0i32)
                    .arg(&0i32);
                unsafe { args.launch(cfg) }.map_err(failure)?;
                let want = stream.clone_dtoh(&y).map_err(failure)?;
                let got_c = &got[c * rows..(c + 1) * rows];
                for (r, (g, w)) in got_c.iter().zip(&want).enumerate() {
                    assert_eq!(g.to_bits(), w.to_bits(), "width {width} ncols {ncols} col {c} row {r}: {g} vs {w}");
                }
            }
        }
    }
    Ok(())
}


/// The wave4 Q8_0 decode path (four blocks in flight per lane, then a tail loop)
/// against the CPU Q8_0 decode, at widths that do and do not fill the unrolled step.
#[test]
fn wave4_q8_0_matches_cpu_dequant() -> Result<()> {
    let Ok(context) = CudaContext::new(0) else {
        return Ok(());
    };
    let module = wave4_module(&context, false)?;
    let stream = context.default_stream();
    let fast = module.load_function("w4_matvec_fast").map_err(failure)?;
    let zero_ids = stream.alloc_zeros::<i32>(4).map_err(failure)?;
    for (width, rows) in [(2048usize, 96usize), (2080, 40), (5120, 17)] {
        let blocks = width / 32;
        let mut state = 0x2545_f491_4f6c_dd1du64 ^ width as u64;
        let mut bytes = vec![0u8; blocks * rows * 34];
        for (n, block) in bytes.chunks_exact_mut(34).enumerate() {
            let d = half::f16::from_f32(0.002 + 0.0005 * (n % 5) as f32).to_bits();
            block[0..2].copy_from_slice(&d.to_le_bytes());
            for b in &mut block[2..] {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *b = state as u8;
            }
        }
        let x: Vec<f32> = (0..width).map(|i| ((i * 7919) % 1000) as f32 / 333.3 - 1.5).collect();
        let want: Vec<f64> = bytes
            .chunks_exact(blocks * 34)
            .map(|row| {
                let mut w = vec![0.0f32; width];
                for (inp, out) in row.chunks_exact(34).zip(w.chunks_exact_mut(32)) {
                    crate::gguf::decode(8, inp, out);
                }
                w.iter().zip(&x).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum()
            })
            .collect();
        let d_w = stream.clone_htod(&bytes).map_err(failure)?;
        let d_x = stream.clone_htod(&x).map_err(failure)?;
        let mut y = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
        let (kind_i32, width_i32, rows_i32) = (8i32, width as i32, rows as i32);
        let grid = crate::cuda::matvec_grid(crate::cuda::CudaMatmul::F32Tiled, 8, rows_i32, 1, width_i32);
        let mut args = stream.launch_builder(&fast);
        args.arg(&d_w).arg(&kind_i32).arg(&d_x).arg(&mut y).arg(&width_i32).arg(&rows_i32)
            .arg(&zero_ids).arg(&0i32).arg(&0i32);
        unsafe {
            args.launch(LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }
        .map_err(failure)?;
        let got = stream.clone_dtoh(&y).map_err(failure)?;
        assert_close(8, "w4 q8_0", &got, &want);
    }
    Ok(())
}
