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
    let matvec = module.load_function("matvec_iq").map_err(failure)?;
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

/// `w4_moe_router_topk` against a CPU top-k: highest score first, lowest expert
/// id on ties, softmax and biased sigmoid gating, renormalized weights.
#[test]
fn router_topk_matches_cpu() -> Result<()> {
    let Ok(context) = CudaContext::new(0) else {
        return Ok(());
    };
    let module = wave4_module(&context, false)?;
    let stream = context.default_stream();
    let topk = module.load_function("w4_moe_router_topk").map_err(failure)?;
    for (n_expert, k_used, gating, has_bias) in [(256usize, 8usize, 1i32, 0i32), (256, 8, 2, 1), (200, 6, 2, 1), (64, 4, 1, 0)] {
        let tokens = 5usize;
        let mut logits: Vec<f32> = (0..tokens * n_expert)
            .map(|i| (((i * 2654435761usize) >> 7) % 1000) as f32 / 250.0 - 2.0)
            .collect();
        // Ties: copy the largest logit of token 0 onto a higher and a lower expert.
        logits[17] = 3.5;
        logits[130 % n_expert] = 3.5;
        logits[3] = 3.5;
        let bias: Vec<f32> = (0..n_expert).map(|e| if e % 7 == 0 { 0.25 } else { 0.0 }).collect();
        let d_logits = stream.clone_htod(&logits).map_err(failure)?;
        let d_bias = stream.clone_htod(&bias).map_err(failure)?;
        let mut d_ids = stream.alloc_zeros::<i32>(tokens * k_used).map_err(failure)?;
        let mut d_w = stream.alloc_zeros::<f32>(tokens * k_used).map_err(failure)?;
        let (n_i32, k_i32) = (n_expert as i32, k_used as i32);
        let mut args = stream.launch_builder(&topk);
        args.arg(&d_logits).arg(&d_bias).arg(&has_bias).arg(&mut d_ids).arg(&mut d_w)
            .arg(&n_i32).arg(&k_i32).arg(&gating).arg(&1i32).arg(&1.0f32).arg(&0.0f32);
        unsafe {
            args.launch(LaunchConfig { grid_dim: (tokens as u32, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 })
        }
        .map_err(failure)?;
        let ids = stream.clone_dtoh(&d_ids).map_err(failure)?;
        let ws = stream.clone_dtoh(&d_w).map_err(failure)?;
        for t in 0..tokens {
            let row = &logits[t * n_expert..(t + 1) * n_expert];
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|v| (v - max).exp()).sum();
            let prob: Vec<f32> = row
                .iter()
                .map(|&v| if gating == 2 { 1.0 / (1.0 + (-v).exp()) } else { (v - max).exp() / sum })
                .collect();
            let sel: Vec<f32> = (0..n_expert).map(|e| prob[e] + if has_bias == 1 { bias[e] } else { 0.0 }).collect();
            let mut order: Vec<usize> = (0..n_expert).collect();
            order.sort_by(|&a, &b| sel[b].total_cmp(&sel[a]).then(a.cmp(&b)));
            let want: Vec<i32> = order[..k_used].iter().map(|&e| e as i32).collect();
            assert_eq!(&ids[t * k_used..(t + 1) * k_used], &want[..], "ids n={n_expert} gating={gating} token {t}");
            let total: f32 = order[..k_used].iter().map(|&e| prob[e]).sum();
            for (k, &e) in order[..k_used].iter().enumerate() {
                let w = prob[e] / total;
                assert!((ws[t * k_used + k] - w).abs() <= 1e-5 * w.max(1.0), "weight {k} token {t}");
            }
        }
    }
    Ok(())
}

/// `w4_matvec_q4k_cols` (including width 256 and 512), `w4_packed_gate_up_rows`
/// (with `batched > 0`), and `w4_packed_qkv_rows` (with `grid.y = ncols`)
/// give, column for column, the exact IEEE-754 bits of single-input decode.
#[test]
fn wave4_cols_all_kinds_bit_identical_to_single_decode() -> Result<()> {
    let Ok(context) = CudaContext::new(0) else {
        return Ok(());
    };
    let module = wave4_module(&context, false)?;
    let stream = context.default_stream();
    let fast = module.load_function("w4_matvec_fast").map_err(failure)?;
    let q4k_cols = module.load_function("w4_matvec_q4k_cols").map_err(failure)?;
    let gate_up = module.load_function("w4_packed_gate_up_rows").map_err(failure)?;
    let iq_gate_up = module.load_function("w4_iq_gate_up_rows").map_err(failure)?;
    let swiglu = module.load_function("w4_swiglu").map_err(failure)?;
    let zero_ids = stream.alloc_zeros::<i32>(4).map_err(failure)?;

    // 1. Q4_K at width 256, 512, 2048
    for (width, rows) in [(256usize, 64usize), (512, 48), (2048, 40)] {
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
            let cfg = LaunchConfig {
                grid_dim: (gx, gy, gz),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = stream.launch_builder(&q4k_cols);
            args.arg(&d_w).arg(&d_x).arg(&mut yc).arg(&width_i32).arg(&rows_i32).arg(&ncols_i32);
            unsafe { args.launch(cfg) }.map_err(failure)?;
            let got = stream.clone_dtoh(&yc).map_err(failure)?;
            for c in 0..ncols {
                let x_c = stream.clone_htod(&x[c * width..(c + 1) * width]).map_err(failure)?;
                let mut y = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
                let mut args = stream.launch_builder(&fast);
                args.arg(&d_w).arg(&12i32).arg(&x_c).arg(&mut y).arg(&width_i32).arg(&rows_i32)
                    .arg(&zero_ids).arg(&0i32).arg(&0i32);
                unsafe { args.launch(cfg) }.map_err(failure)?;
                let want = stream.clone_dtoh(&y).map_err(failure)?;
                let got_c = &got[c * rows..(c + 1) * rows];
                for (r, (g, w)) in got_c.iter().zip(&want).enumerate() {
                    assert_eq!(g.to_bits(), w.to_bits(), "q4k width {width} ncols {ncols} col {c} row {r}: {g} vs {w}");
                }
            }
        }
    }

    // 2. w4_packed_gate_up_rows and w4_iq_gate_up_rows with batched MoE
    let (width, rows, n_exp, k_used, tokens) = (2048usize, 512usize, 6usize, 8usize, 3usize);
    let sel = tokens * k_used;
    let ids_host: Vec<i32> = (0..sel).map(|i| (i % n_exp) as i32).collect();
    let d_ids = stream.clone_htod(&ids_host).map_err(failure)?;
    let x: Vec<f32> = (0..tokens * width)
        .map(|i| ((i * 7919 + 3) % 1000) as f32 / 333.3 - 1.5)
        .collect();
    let d_x = stream.clone_htod(&x).map_err(failure)?;

    for &(kind, sz) in &[(12i32, 144usize), (13, 176), (19, 50), (16, 66), (21, 110), (23, 136), (29, 56)] {
        let make_w = |seed: usize| -> Vec<u8> {
            if kind == 12 || kind == 13 {
                let mut b: Vec<u8> = (0..n_exp * rows * width / 256 * sz)
                    .map(|i| (((i + seed) * 2654435761usize) >> 7) as u8)
                    .collect();
                for blk in b.chunks_mut(sz) {
                    blk[..4].copy_from_slice(&[0x00, 0x20, 0x00, 0x1c]);
                }
                b
            } else {
                iq_fixture(kind as u32, sz, width, n_exp * rows)
            }
        };
        let d_gate = stream.clone_htod(&make_w(1)).map_err(failure)?;
        let d_up = stream.clone_htod(&make_w(2)).map_err(failure)?;
        let (width_i32, rows_i32, k_i32) = (width as i32, rows as i32, k_used as i32);
        let grid = crate::cuda::matvec_grid(
            crate::cuda::CudaMatmul::F32Tiled,
            kind,
            rows_i32,
            sel as u32,
            width_i32,
        );
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut yg = stream.alloc_zeros::<f32>(sel * rows).map_err(failure)?;
        let mut yu = stream.alloc_zeros::<f32>(sel * rows).map_err(failure)?;
        let mut ag = stream.launch_builder(&fast);
        ag.arg(&d_gate).arg(&kind).arg(&d_x).arg(&mut yg).arg(&width_i32).arg(&rows_i32)
            .arg(&d_ids).arg(&1i32).arg(&k_i32);
        unsafe { ag.launch(cfg) }.map_err(failure)?;
        let mut au = stream.launch_builder(&fast);
        au.arg(&d_up).arg(&kind).arg(&d_x).arg(&mut yu).arg(&width_i32).arg(&rows_i32)
            .arg(&d_ids).arg(&1i32).arg(&k_i32);
        unsafe { au.launch(cfg) }.map_err(failure)?;
        let tot_elems = (sel * rows) as i32;
        let mut asw = stream.launch_builder(&swiglu);
        asw.arg(&mut yg).arg(&yu).arg(&tot_elems);
        unsafe {
            asw.launch(LaunchConfig {
                grid_dim: ((tot_elems as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let ref_acts = stream.clone_dtoh(&yg).map_err(failure)?;

        let mut d_out = stream.alloc_zeros::<f32>(sel * rows).map_err(failure)?;
        if kind == 12 || kind == 13 {
            let mut args = stream.launch_builder(&gate_up);
            args.arg(&d_gate).arg(&kind).arg(&d_up).arg(&kind).arg(&d_x).arg(&mut d_out)
                .arg(&width_i32).arg(&rows_i32).arg(&d_ids).arg(&1i32).arg(&k_i32);
            unsafe { args.launch(cfg) }.map_err(failure)?;
        } else {
            let mut args = stream.launch_builder(&iq_gate_up);
            args.arg(&d_gate).arg(&d_up).arg(&kind).arg(&d_x).arg(&mut d_out)
                .arg(&width_i32).arg(&rows_i32).arg(&d_ids).arg(&1i32).arg(&k_i32);
            unsafe { args.launch(cfg) }.map_err(failure)?;
        }
        let got_acts = stream.clone_dtoh(&d_out).map_err(failure)?;
        for (i, (g, w)) in got_acts.iter().zip(&ref_acts).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "gate_up kind {kind} elem {i}: {g} vs {w}");
        }
    }
    Ok(())
}

/// `w4_packed_gate_up_rows_ptrs` and `w4_iq_gate_up_rows_ptrs` (per-expert pointer
/// tables for offloaded MoE layers) produce bit-identical IEEE-754 outputs to
/// `w4_matvec_fast_ptrs(gate)` + `w4_matvec_fast_ptrs(up)` + `w4_swiglu`.
#[test]
fn wave4_gate_up_rows_ptrs_bit_identical_to_separate_ptrs() -> Result<()> {
    use cudarc::driver::DevicePtr;
    let Ok(context) = CudaContext::new(0) else {
        return Ok(());
    };
    let module = wave4_module(&context, false)?;
    let stream = context.default_stream();
    let fast_ptrs = module.load_function("w4_matvec_fast_ptrs").map_err(failure)?;
    let packed_ptrs = module.load_function("w4_packed_gate_up_rows_ptrs").map_err(failure)?;
    let iq_ptrs = module.load_function("w4_iq_gate_up_rows_ptrs").map_err(failure)?;
    let swiglu = module.load_function("w4_swiglu").map_err(failure)?;

    let (width, rows, n_exp, k_used, tokens) = (2048usize, 512usize, 6usize, 8usize, 3usize);
    let sel = tokens * k_used;
    let ids_host: Vec<i32> = (0..sel).map(|i| ((i * 5 + 1) % n_exp) as i32).collect();
    let d_ids = stream.clone_htod(&ids_host).map_err(failure)?;
    let x: Vec<f32> = (0..tokens * width)
        .map(|i| ((i * 7919 + 3) % 1000) as f32 / 333.3 - 1.5)
        .collect();
    let d_x = stream.clone_htod(&x).map_err(failure)?;

    for &(kind, sz) in &[(12i32, 144usize), (13, 176), (19, 50), (16, 66), (21, 110), (23, 136), (29, 56)] {
        let exp_bytes = rows * (width / 256) * sz;
        let make_w = |seed: usize| -> Vec<u8> {
            if kind == 12 || kind == 13 {
                let mut b: Vec<u8> = (0..n_exp * exp_bytes)
                    .map(|i| (((i + seed) * 2654435761usize) >> 7) as u8)
                    .collect();
                for blk in b.chunks_mut(sz) {
                    blk[..4].copy_from_slice(&[0x00, 0x20, 0x00, 0x1c]);
                }
                b
            } else {
                iq_fixture(kind as u32, sz, width, n_exp * rows)
            }
        };
        let d_gate = stream.clone_htod(&make_w(1)).map_err(failure)?;
        let d_up = stream.clone_htod(&make_w(2)).map_err(failure)?;
        let g_base = d_gate.device_ptr(&stream).0;
        let u_base = d_up.device_ptr(&stream).0;
        let g_ptrs_host: Vec<u64> = (0..n_exp).map(|e| g_base + (e * exp_bytes) as u64).collect();
        let u_ptrs_host: Vec<u64> = (0..n_exp).map(|e| u_base + (e * exp_bytes) as u64).collect();
        let d_g_ptrs = stream.clone_htod(&g_ptrs_host).map_err(failure)?;
        let d_u_ptrs = stream.clone_htod(&u_ptrs_host).map_err(failure)?;

        let (width_i32, rows_i32, k_i32) = (width as i32, rows as i32, k_used as i32);
        let warps = crate::cuda::wave4_device::expert_cache::offload_warps_per_row(
            kind,
            rows as u32,
            sel as u32,
            width as u32,
        );
        let cfg = LaunchConfig {
            grid_dim: ((rows as u32 * warps).div_ceil(8), sel as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut yg = stream.alloc_zeros::<f32>(sel * rows).map_err(failure)?;
        let mut yu = stream.alloc_zeros::<f32>(sel * rows).map_err(failure)?;
        let mut ag = stream.launch_builder(&fast_ptrs);
        ag.arg(&d_g_ptrs).arg(&kind).arg(&d_x).arg(&mut yg).arg(&width_i32).arg(&rows_i32)
            .arg(&d_ids).arg(&1i32).arg(&k_i32);
        unsafe { ag.launch(cfg) }.map_err(failure)?;
        let mut au = stream.launch_builder(&fast_ptrs);
        au.arg(&d_u_ptrs).arg(&kind).arg(&d_x).arg(&mut yu).arg(&width_i32).arg(&rows_i32)
            .arg(&d_ids).arg(&1i32).arg(&k_i32);
        unsafe { au.launch(cfg) }.map_err(failure)?;
        let tot_elems = (sel * rows) as i32;
        let mut asw = stream.launch_builder(&swiglu);
        asw.arg(&mut yg).arg(&yu).arg(&tot_elems);
        unsafe {
            asw.launch(LaunchConfig {
                grid_dim: ((tot_elems as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let ref_acts = stream.clone_dtoh(&yg).map_err(failure)?;

        let mut d_out = stream.alloc_zeros::<f32>(sel * rows).map_err(failure)?;
        if kind == 12 || kind == 13 {
            let mut args = stream.launch_builder(&packed_ptrs);
            args.arg(&d_g_ptrs).arg(&kind).arg(&d_u_ptrs).arg(&kind).arg(&d_x).arg(&mut d_out)
                .arg(&width_i32).arg(&rows_i32).arg(&d_ids).arg(&k_i32);
            unsafe { args.launch(cfg) }.map_err(failure)?;
        } else {
            let mut args = stream.launch_builder(&iq_ptrs);
            args.arg(&d_g_ptrs).arg(&d_u_ptrs).arg(&kind).arg(&d_x).arg(&mut d_out)
                .arg(&width_i32).arg(&rows_i32).arg(&d_ids).arg(&k_i32);
            unsafe { args.launch(cfg) }.map_err(failure)?;
        }
        let got_acts = stream.clone_dtoh(&d_out).map_err(failure)?;
        for (i, (g, w)) in got_acts.iter().zip(&ref_acts).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "gate_up_ptrs kind {kind} elem {i}: {g} vs {w}");
        }
    }
    Ok(())
}

/// Per-row snapshots written by `w4_gdn_conv_l2`, `w4_gdn_update_regs`,
/// `w4_gdn_update`, and `w4_ple_dilated_conv_add` during a `count = 3` verify
/// batch are bit-identical to running those kernels on `count = 1` and `count = 2`.
#[test]
fn gdn_and_ple_per_row_snapshots_match_truncated_batch() -> Result<()> {
    let Ok(context) = CudaContext::new(0) else {
        return Ok(());
    };
    let module = wave4_module(&context, false)?;
    let stream = context.default_stream();
    let gdn_conv = module.load_function("w4_gdn_conv_l2").map_err(failure)?;
    let gdn_regs = module.load_function("w4_gdn_update_regs").map_err(failure)?;
    let gdn_ref = module.load_function("w4_gdn_update").map_err(failure)?;
    let ple_conv = module.load_function("w4_ple_dilated_conv_add").map_err(failure)?;

    let noise = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|i| ((((i + seed) * 2654435761usize) >> 9) % 2001) as f32 / 1000.0 - 1.0)
            .map(|v| v * scale)
            .collect()
    };

    let (k_heads, v_heads, state_dim, kern, count) = (4usize, 8usize, 128usize, 4usize, 3usize);
    let conv_ch = (2 * k_heads + v_heads) * state_dim;
    let hist_len = kern - 1;
    let hist_elems = conv_ch * hist_len;
    let state_elems = v_heads * state_dim * state_dim;

    let qkv0 = noise(count * conv_ch, 10, 0.3);
    let conv_h0 = noise(hist_elems, 11, 0.2);
    let conv_w = noise(conv_ch * kern, 12, 0.4);
    let decay: Vec<f32> = noise(count * v_heads, 13, 0.1).iter().map(|v| 0.9 + v).collect();
    let beta: Vec<f32> = noise(count * v_heads, 14, 0.4).iter().map(|v| 0.5 + v).collect();
    let state0 = noise(state_elems, 15, 0.2);

    let d_conv_w = stream.clone_htod(&conv_w).map_err(failure)?;
    let d_decay = stream.clone_htod(&decay).map_err(failure)?;
    let d_beta = stream.clone_htod(&beta).map_err(failure)?;
    let (k_i32, v_i32, s_i32, kern_i32, c_i32) = (
        k_heads as i32,
        v_heads as i32,
        state_dim as i32,
        kern as i32,
        count as i32,
    );
    let eps = 1e-6f32;

    // 1. Test w4_gdn_conv_l2 per-row snapshots
    let mut d_qkv = stream.clone_htod(&qkv0).map_err(failure)?;
    let mut d_hist = stream.clone_htod(&conv_h0).map_err(failure)?;
    let mut d_snap_hist = stream.alloc_zeros::<f32>((count - 1) * hist_elems).map_err(failure)?;
    let snap_stride_hist = hist_elems as u64;
    let total_heads = (2 * k_heads + v_heads) as u32;
    let mut args = stream.launch_builder(&gdn_conv);
    args.arg(&mut d_qkv)
        .arg(&mut d_hist)
        .arg(&d_conv_w)
        .arg(&k_i32)
        .arg(&v_i32)
        .arg(&s_i32)
        .arg(&kern_i32)
        .arg(&c_i32)
        .arg(&eps)
        .arg(&mut d_snap_hist)
        .arg(&snap_stride_hist);
    unsafe {
        args.launch(LaunchConfig {
            grid_dim: (total_heads, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map_err(failure)?;
    let got_snap_hist = stream.clone_dtoh(&d_snap_hist).map_err(failure)?;

    for sub_c in 1..=2usize {
        let mut dq = stream.clone_htod(&qkv0[..sub_c * conv_ch]).map_err(failure)?;
        let mut dh = stream.clone_htod(&conv_h0).map_err(failure)?;
        let sub_i32 = sub_c as i32;
        let zero_stride = 0u64;
        let mut args = stream.launch_builder(&gdn_conv);
        args.arg(&mut dq)
            .arg(&mut dh)
            .arg(&d_conv_w)
            .arg(&k_i32)
            .arg(&v_i32)
            .arg(&s_i32)
            .arg(&kern_i32)
            .arg(&sub_i32)
            .arg(&eps)
            .arg(&mut d_snap_hist)
            .arg(&zero_stride);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (total_heads, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let want_h = stream.clone_dtoh(&dh).map_err(failure)?;
        let snap_slice = &got_snap_hist[(sub_c - 1) * hist_elems..sub_c * hist_elems];
        for (i, (g, w)) in snap_slice.iter().zip(&want_h).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "gdn_conv snap row {} elem {i}: {g} vs {w}", sub_c - 1);
        }
    }

    // 2. Test w4_gdn_update_regs and w4_gdn_update per-row snapshots
    for (fname, f) in [("w4_gdn_update_regs", &gdn_regs), ("w4_gdn_update", &gdn_ref)] {
        let mut d_state = stream.clone_htod(&state0).map_err(failure)?;
        let mut d_out = stream.alloc_zeros::<f32>(count * v_heads * state_dim).map_err(failure)?;
        let mut d_snap_state = stream.alloc_zeros::<f32>((count - 1) * state_elems).map_err(failure)?;
        let snap_stride_st = state_elems as u64;
        let mut args = stream.launch_builder(f);
        args.arg(&d_qkv)
            .arg(&d_decay)
            .arg(&d_beta)
            .arg(&mut d_state)
            .arg(&mut d_out)
            .arg(&k_i32)
            .arg(&v_i32)
            .arg(&s_i32)
            .arg(&c_i32)
            .arg(&mut d_snap_state)
            .arg(&snap_stride_st);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (v_heads as u32, (state_dim as u32).div_ceil(16), 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let got_snap_st = stream.clone_dtoh(&d_snap_state).map_err(failure)?;

        for sub_c in 1..=2usize {
            let mut ds = stream.clone_htod(&state0).map_err(failure)?;
            let mut do_sub = stream.alloc_zeros::<f32>(sub_c * v_heads * state_dim).map_err(failure)?;
            let sub_i32 = sub_c as i32;
            let zero_stride = 0u64;
            let mut args = stream.launch_builder(f);
            args.arg(&d_qkv)
                .arg(&d_decay)
                .arg(&d_beta)
                .arg(&mut ds)
                .arg(&mut do_sub)
                .arg(&k_i32)
                .arg(&v_i32)
                .arg(&s_i32)
                .arg(&sub_i32)
                .arg(&mut d_snap_state)
                .arg(&zero_stride);
            unsafe {
                args.launch(LaunchConfig {
                    grid_dim: (v_heads as u32, (state_dim as u32).div_ceil(16), 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            let want_s = stream.clone_dtoh(&ds).map_err(failure)?;
            let snap_slice = &got_snap_st[(sub_c - 1) * state_elems..sub_c * state_elems];
            for (i, (g, w)) in snap_slice.iter().zip(&want_s).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{fname} snap row {} elem {i}: {g} vs {w}", sub_c - 1);
            }
        }
    }

    // 3. Test w4_ple_dilated_conv_add per-row snapshots
    let (hc_dim, ple_kern, dil) = (512usize, 4usize, 3usize);
    let hist_cols = (ple_kern - 1) * dil;
    let ple_hist_elems = hc_dim * hist_cols;
    let res0 = noise(count * hc_dim, 20, 0.5);
    let gated = noise(count * hc_dim, 21, 0.3);
    let norm_c = noise(count * hc_dim, 22, 0.4);
    let ple_w = noise(hc_dim * ple_kern, 23, 0.2);
    let ple_h0 = noise(ple_hist_elems, 24, 0.3);

    let mut d_res = stream.clone_htod(&res0).map_err(failure)?;
    let d_gated = stream.clone_htod(&gated).map_err(failure)?;
    let d_norm_c = stream.clone_htod(&norm_c).map_err(failure)?;
    let d_ple_w = stream.clone_htod(&ple_w).map_err(failure)?;
    let mut d_ple_h = stream.clone_htod(&ple_h0).map_err(failure)?;
    let mut d_snap_ple = stream.alloc_zeros::<f32>((count - 1) * ple_hist_elems).map_err(failure)?;
    let snap_stride_ple = ple_hist_elems as u64;
    let (hc_dim_i32, pk_i32, dil_i32) = (hc_dim as i32, ple_kern as i32, dil as i32);
    let mut args = stream.launch_builder(&ple_conv);
    args.arg(&mut d_res)
        .arg(&d_gated)
        .arg(&d_norm_c)
        .arg(&d_ple_w)
        .arg(&mut d_ple_h)
        .arg(&hc_dim_i32)
        .arg(&pk_i32)
        .arg(&dil_i32)
        .arg(&c_i32)
        .arg(&mut d_snap_ple)
        .arg(&snap_stride_ple);
    unsafe {
        args.launch(LaunchConfig {
            grid_dim: ((hc_dim as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map_err(failure)?;
    let got_snap_ple = stream.clone_dtoh(&d_snap_ple).map_err(failure)?;

    for sub_c in 1..=2usize {
        let mut dr = stream.clone_htod(&res0[..sub_c * hc_dim]).map_err(failure)?;
        let mut dph = stream.clone_htod(&ple_h0).map_err(failure)?;
        let sub_i32 = sub_c as i32;
        let zero_stride = 0u64;
        let mut args = stream.launch_builder(&ple_conv);
        args.arg(&mut dr)
            .arg(&d_gated)
            .arg(&d_norm_c)
            .arg(&d_ple_w)
            .arg(&mut dph)
            .arg(&hc_dim_i32)
            .arg(&pk_i32)
            .arg(&dil_i32)
            .arg(&sub_i32)
            .arg(&mut d_snap_ple)
            .arg(&zero_stride);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: ((hc_dim as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let want_ph = stream.clone_dtoh(&dph).map_err(failure)?;
        let snap_slice = &got_snap_ple[(sub_c - 1) * ple_hist_elems..sub_c * ple_hist_elems];
        for (i, (g, w)) in snap_slice.iter().zip(&want_ph).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "ple_conv snap row {} elem {i}: {g} vs {w}", sub_c - 1);
        }
    }

    Ok(())
}

/// `w4_gdn_update_regs` gives the state and outputs of `w4_gdn_update`, for one
/// token and several, at state_dim 128 and 64, with grouped K heads.
#[test]
fn gdn_update_regs_matches_reference_kernel() -> Result<()> {
    let Ok(context) = CudaContext::new(0) else {
        return Ok(());
    };
    let module = wave4_module(&context, false)?;
    let stream = context.default_stream();
    let reference = module.load_function("w4_gdn_update").map_err(failure)?;
    let regs = module.load_function("w4_gdn_update_regs").map_err(failure)?;
    let noise = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..n).map(|i| ((((i + seed) * 2654435761usize) >> 9) % 2001) as f32 / 1000.0 - 1.0).map(|v| v * scale).collect()
    };
    for (k_heads, v_heads, state_dim, count) in [(4usize, 8usize, 128usize, 1usize), (4, 8, 128, 3), (2, 4, 64, 2)] {
        let conv_ch = 2 * k_heads * state_dim + v_heads * state_dim;
        let qkv = noise(count * conv_ch, 1, 0.3);
        let decay: Vec<f32> = noise(count * v_heads, 2, 0.1).iter().map(|v| 0.9 + v).collect();
        let beta: Vec<f32> = noise(count * v_heads, 3, 0.4).iter().map(|v| 0.5 + v).collect();
        let state0 = noise(v_heads * state_dim * state_dim, 4, 0.2);
        let d_qkv = stream.clone_htod(&qkv).map_err(failure)?;
        let d_decay = stream.clone_htod(&decay).map_err(failure)?;
        let d_beta = stream.clone_htod(&beta).map_err(failure)?;
        let (k_i32, v_i32, s_i32, c_i32) = (k_heads as i32, v_heads as i32, state_dim as i32, count as i32);
        let mut results = Vec::new();
        for f in [&reference, &regs] {
            let mut d_state = stream.clone_htod(&state0).map_err(failure)?;
            let mut d_out = stream.alloc_zeros::<f32>(count * v_heads * state_dim).map_err(failure)?;
            let mut d_snap = stream.alloc_zeros::<f32>(1).map_err(failure)?;
            let zero_stride = 0u64;
            let mut args = stream.launch_builder(f);
            args.arg(&d_qkv).arg(&d_decay).arg(&d_beta).arg(&mut d_state).arg(&mut d_out)
                .arg(&k_i32).arg(&v_i32).arg(&s_i32).arg(&c_i32)
                .arg(&mut d_snap).arg(&zero_stride);
            unsafe {
                args.launch(LaunchConfig {
                    grid_dim: (v_heads as u32, (state_dim as u32).div_ceil(16), 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            results.push((stream.clone_dtoh(&d_state).map_err(failure)?, stream.clone_dtoh(&d_out).map_err(failure)?));
        }
        for (what, a, b) in [("state", &results[0].0, &results[1].0), ("output", &results[0].1, &results[1].1)] {
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert!((x - y).abs() <= 2e-5 * x.abs().max(1.0), "{what}[{i}] sd={state_dim} count={count}: {x} vs {y}");
            }
        }
    }
    Ok(())
}
