use super::*;
use half::f16;

const BLOCK: usize = 34;
const SEGMENTS: usize = 8;

/// `rows x width` Q8_0 bytes with varied scales and the full s8 range.
fn weights(width: usize, rows: usize) -> Vec<u8> {
    (0..width / 32 * rows)
        .flat_map(|b| {
            let scale = f16::from_f32(0.001 + (b * 7 % 97) as f32 / 8192.0);
            let values = (0..32).map(move |i| ((b * 31 + i * 57 + b * i) % 256) as u8);
            scale.to_bits().to_le_bytes().into_iter().chain(values)
        })
        .collect()
}

fn activations(width: usize, tokens: usize) -> (Vec<i8>, Vec<f32>) {
    let values = (0..width * tokens).map(|i| ((i * 73 + i / 32 * 11) % 255) as i32 - 127);
    let scales = (0..width / 32 * tokens).map(|i| 0.003 + (i * 13 % 89) as f32 / 4096.0);
    (values.map(|v| v as i8).collect(), scales.collect())
}

/// The canonical sum of slot_q8_0.cu for one row and token.
fn reference(row: &[u8], values: &[i8], scales: &[f32]) -> f32 {
    let per_segment = scales.len() / SEGMENTS;
    row.chunks_exact(BLOCK * per_segment)
        .zip(values.chunks_exact(32 * per_segment))
        .zip(scales.chunks_exact(per_segment))
        .map(|((blocks, x), s)| {
            blocks
                .chunks_exact(BLOCK)
                .zip(x.chunks_exact(32))
                .zip(s)
                .fold(0.0f32, |acc, ((block, x), s)| {
                    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
                    let dot: i32 = block[2..]
                        .iter()
                        .zip(x)
                        .map(|(&w, &x)| i32::from(w as i8) * i32::from(x))
                        .sum();
                    d.mul_add(dot as f32 * s, acc)
                })
        })
        .fold(0.0, |sum, part| sum + part)
}

#[test]
fn shapes_cover_whole_segments_and_row_tiles() {
    assert!(shape_ok(8, 4096, 4096));
    assert!(shape_ok(8, 12288, 4096));
    assert!(shape_ok(8, 4096, 151_936));
    assert!(!shape_ok(14, 4096, 4096));
    assert!(!shape_ok(8, 4096 + 256, 4096));
    assert!(!shape_ok(8, 4096, 4104));
    assert!(!shape_ok(8, 0, 4096));
}

#[test]
fn prompt_plan_fills_the_device() {
    assert_eq!(prompt_plan(4096, 64), (PromptKernel::Small, (256, 4, 1)));
    assert_eq!(prompt_plan(4096, 65), (PromptKernel::Tile64, (64, 2, 1)));
    assert_eq!(prompt_plan(1024, 1915), (PromptKernel::Tile64, (16, 30, 1)));
    assert_eq!(
        prompt_plan(4096, 1915),
        (PromptKernel::Tile128, (32, 15, 1))
    );
    assert_eq!(
        prompt_plan(12288, 2048),
        (PromptKernel::Tile128, (96, 16, 1))
    );
}

#[test]
fn reference_matches_a_plain_sum() {
    let (w, (x, s)) = (weights(1024, 1), activations(1024, 1));
    let plain: f64 = w
        .chunks_exact(BLOCK)
        .zip(x.chunks_exact(32))
        .zip(&s)
        .map(|((b, x), &s)| {
            let d = f64::from(f16::from_le_bytes([b[0], b[1]]).to_f32());
            let dot: i32 = b[2..]
                .iter()
                .zip(x)
                .map(|(&w, &x)| i32::from(w as i8) * i32::from(x))
                .sum();
            d * f64::from(s) * f64::from(dot)
        })
        .sum();
    let got = f64::from(reference(&w, &x, &s));
    assert!(
        (got - plain).abs() <= 1e-4 * plain.abs().max(1.0),
        "{got} vs {plain}"
    );
}

/// Every kernel against the canonical sum, bit for bit.
#[test]
#[ignore = "requires an sm_80+ GPU with CUDA 13"]
fn q8_0_slot_kernels_match_the_canonical_sum() {
    let context = cudarc::driver::CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let ptx = cache::compile(
        None,
        SOURCE,
        CompileOptions {
            fmad: Some(false),
            options: vec![cache::nvrtc_arch_flag(
                context.compute_capability().unwrap(),
                false,
            )],
            ..Default::default()
        },
    )
    .unwrap();
    let module = context.load_module(ptx).unwrap();
    for (width, rows) in [(1024usize, 16usize), (1024, 208), (4096, 144)] {
        let w = weights(width, rows);
        let gpu_w = stream.clone_htod(&w).unwrap();
        for tokens in [1usize, 2, 7, 8, 9, 16, 17, 64, 65, 130] {
            let (x, s) = activations(width, tokens);
            let (gpu_x, gpu_s) = (
                stream.clone_htod(&x).unwrap(),
                stream.clone_htod(&s).unwrap(),
            );
            let expected: Vec<u32> = (0..tokens)
                .flat_map(|t| (0..rows).map(move |r| (t, r)))
                .map(|(t, r)| {
                    let row = &w[r * width / 32 * BLOCK..(r + 1) * width / 32 * BLOCK];
                    let blocks = width / 32;
                    reference(
                        row,
                        &x[t * width..(t + 1) * width],
                        &s[t * blocks..(t + 1) * blocks],
                    )
                    .to_bits()
                })
                .collect();
            let (width_i, rows_i, tokens_i) = (width as i32, rows as i32, tokens as i32);
            for (name, tile) in [("q8_0_slot_multi8", 8u32), ("q8_0_slot_multi16", 16)] {
                // The same matrix three times: checks the matrix selection too.
                let mut outputs: Vec<CudaSlice<f32>> = (0..3)
                    .map(|_| stream.alloc_zeros(tokens * rows).unwrap())
                    .collect();
                let mut status: CudaSlice<i32> = stream.alloc_zeros(1).unwrap();
                let pointers: Vec<u64> = outputs
                    .iter_mut()
                    .map(|y| y.device_ptr_mut(&stream).0)
                    .collect();
                let kernel = module.load_function(name).unwrap();
                let mut args = stream.launch_builder(&kernel);
                args.arg(&gpu_w).arg(&gpu_w).arg(&gpu_w);
                args.arg(&pointers[0]).arg(&pointers[1]).arg(&pointers[2]);
                args.arg(&rows_i).arg(&rows_i).arg(&rows_i);
                args.arg(&gpu_x)
                    .arg(&gpu_s)
                    .arg(&width_i)
                    .arg(&tokens_i)
                    .arg(&mut status);
                unsafe {
                    args.launch(LaunchConfig {
                        grid_dim: (3 * rows as u32 / 16, (tokens as u32).div_ceil(tile), 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();
                for (m, y) in outputs.iter().enumerate() {
                    let got: Vec<u32> = stream
                        .clone_dtoh(y)
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    assert!(
                        got == expected,
                        "{name} matrix {m} {width}x{rows} n={tokens}"
                    );
                }
                assert_eq!(stream.clone_dtoh(&status).unwrap(), [0]);
            }
            for (name, tile, shared) in [
                ("q8_0_prompt64", 64u32, 0),
                ("q8_0_prompt128", 128, PROMPT_128_SHARED),
            ] {
                let mut y: CudaSlice<f32> = stream.alloc_zeros(tokens * rows).unwrap();
                let mut status: CudaSlice<i32> = stream.alloc_zeros(1).unwrap();
                let kernel = if shared > 0 {
                    load_prompt128(&module).unwrap()
                } else {
                    module.load_function(name).unwrap()
                };
                let mut args = stream.launch_builder(&kernel);
                args.arg(&gpu_w).arg(&gpu_x).arg(&gpu_s).arg(&mut y);
                args.arg(&width_i)
                    .arg(&rows_i)
                    .arg(&tokens_i)
                    .arg(&mut status);
                unsafe {
                    args.launch(LaunchConfig {
                        grid_dim: (
                            (rows as u32).div_ceil(tile),
                            (tokens as u32).div_ceil(tile),
                            1,
                        ),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: shared,
                    })
                }
                .unwrap();
                let got: Vec<u32> = stream
                    .clone_dtoh(&y)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert!(got == expected, "{name} {width}x{rows} n={tokens}");
                assert_eq!(stream.clone_dtoh(&status).unwrap(), [0]);
            }
        }
    }
}

#[test]
fn dense_dp4a_takes_whole_q8_0_steps_only() {
    use crate::cuda::dense_dp4a_shape_ok;
    assert!(dense_dp4a_shape_ok(8, 4096));
    assert!(dense_dp4a_shape_ok(8, 12288));
    assert!(!dense_dp4a_shape_ok(8, 128));
    assert!(!dense_dp4a_shape_ok(8, 4096 + 32));
    assert!(!dense_dp4a_shape_ok(14, 4096));
    assert!(dense_dp4a_shape_ok(42, 64));
    assert!(dense_dp4a_shape_ok(140, 4096));
}

/// The B=1 kernels with the coalesced loader (`load_q8_0_warp8`) against the same sum.
/// They add in another order, so this compares within rounding.
#[test]
#[ignore = "requires an sm_80+ GPU with CUDA 13"]
fn q8_0_dp4a_matvecs_match_the_reference() {
    let context = cudarc::driver::CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let source = format!(
        "#define CUDA_PACKED_DECODE 1\n#define CUDA_NATIVE_HALF 1\n{}",
        include_str!("kernels.cu")
    );
    let ptx = cache::compile(
        None,
        &source,
        CompileOptions {
            fmad: Some(false),
            options: vec![cache::nvrtc_arch_flag(
                context.compute_capability().unwrap(),
                false,
            )],
            ..Default::default()
        },
    )
    .unwrap();
    let module = context.load_module(ptx).unwrap();
    for (width, rows) in [(256usize, 64usize), (4096, 96), (12288, 64)] {
        let w = weights(width, rows);
        let (x, s) = activations(width, 1);
        // struct dp4a_q8_1 { float d; int sum_q; int qs4[8]; }
        let packed: Vec<u8> = x
            .chunks_exact(32)
            .zip(&s)
            .flat_map(|(block, scale)| {
                let sum: i32 = block.iter().map(|&v| i32::from(v)).sum();
                let values: Vec<u8> = block.iter().map(|&v| v as u8).collect();
                [
                    scale.to_le_bytes().to_vec(),
                    sum.to_le_bytes().to_vec(),
                    values,
                ]
                .concat()
            })
            .collect();
        let (gpu_w, gpu_x) = (
            stream.clone_htod(&w).unwrap(),
            stream.clone_htod(&packed).unwrap(),
        );
        let unused = stream.alloc_zeros::<f32>(width).unwrap();
        let ids = stream.alloc_zeros::<i32>(1).unwrap();
        let (kind, width_i, rows_i) = (KIND_Q8_0, width as i32, rows as i32);
        for head in [false, true] {
            let mut y = stream.alloc_zeros::<f32>(rows).unwrap();
            let name = if head {
                "matvec_q8_1_lmhead"
            } else {
                "matvec_q8_1_rows"
            };
            let kernel = module.load_function(name).unwrap();
            let mut args = stream.launch_builder(&kernel);
            args.arg(&gpu_w).arg(&kind);
            if !head {
                args.arg(&unused);
            }
            args.arg(&gpu_x).arg(&mut y).arg(&width_i).arg(&rows_i);
            if !head {
                args.arg(&ids).arg(&0i32).arg(&0i32);
            }
            let grid_dim = if head {
                ((rows as u32).div_ceil(32), 1, 1)
            } else {
                crate::cuda::q8_1_matvec_grid(KIND_Q8_0, rows_i, 1, width_i)
            };
            unsafe {
                args.launch(LaunchConfig {
                    grid_dim,
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .unwrap();
            for (r, got) in stream.clone_dtoh(&y).unwrap().into_iter().enumerate() {
                let row = &w[r * width / 32 * BLOCK..(r + 1) * width / 32 * BLOCK];
                let magnitude: f32 = row
                    .chunks_exact(BLOCK)
                    .zip(&s)
                    .map(|(b, s)| {
                        f16::from_le_bytes([b[0], b[1]]).to_f32() * s * 32.0 * 64.0 * 64.0
                    })
                    .sum();
                let expected = reference(row, &x, &s);
                assert!(
                    (got - expected).abs() <= 1e-5 * magnitude,
                    "{name} {width} row {r}: {got} vs {expected}"
                );
            }
        }
    }
}
