use super::*;
use half::f16;

const BLOCK: usize = 34;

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

/// Ascending segment sum for `segments` equal K-segments (1 for prompt/lmhead, 4 for multi).
fn reference_segments(row: &[u8], values: &[i8], scales: &[f32], segments: usize) -> f32 {
    let per_segment = scales.len() / segments;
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

/// Exact sum of `q8_0_slot_splitk4` (4 splits, each reducing 2 intra-CTA warps).
#[cfg(test)]
fn reference_splitk4(row: &[u8], values: &[i8], scales: &[f32]) -> f32 {
    let per_sub = scales.len() / 8;
    let subs: Vec<f32> = row
        .chunks_exact(BLOCK * per_sub)
        .zip(values.chunks_exact(32 * per_sub))
        .zip(scales.chunks_exact(per_sub))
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
        .collect();
    subs.chunks_exact(2)
        .map(|pair| pair[0] + pair[1])
        .fold(0.0f32, |sum, p| sum + p)
}

#[cfg(test)]
fn cpu_tree_sum256(mut partial: [f32; 256]) -> f32 {
    let mut stride = 128;
    while stride > 0 {
        for lane in 0..stride {
            partial[lane] += partial[lane + stride];
        }
        stride /= 2;
    }
    partial[0]
}

#[cfg(test)]
fn cpu_quantize32(src: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; src.len()];
    let mut scales = vec![0.0f32; src.len() / 32];
    for (b, chunk) in src.chunks_exact(32).enumerate() {
        let max_abs = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = if max_abs == 0.0 {
            0.0
        } else {
            (max_abs / 127.0f32).max(f32::from_bits(1))
        };
        scales[b] = d;
        for (i, &v) in chunk.iter().enumerate() {
            let val = if d == 0.0 {
                0
            } else {
                ((v / d).round_ties_even() as i32).clamp(-127, 127)
            };
            q[b * 32 + i] = val as i8;
        }
    }
    (q, scales)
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
fn prompt_plan_multi_fills_the_device() {
    assert_eq!(
        prompt_plan_multi(&[4096], 64),
        (PromptKernel::Small, (256, 4, 1))
    );
    assert_eq!(
        prompt_plan_multi(&[4096, 1024, 1024], 64),
        (PromptKernel::Small, (384, 4, 1))
    );
    assert_eq!(
        prompt_plan_multi(&[4096], 65),
        (PromptKernel::Tile64, (64, 2, 1))
    );
    assert_eq!(
        prompt_plan_multi(&[4096, 1024, 1024], 400),
        (PromptKernel::Tile128, (48, 4, 1))
    );
    assert_eq!(
        prompt_plan_multi(&[12288, 12288], 400),
        (PromptKernel::Tile128, (192, 4, 1))
    );
    assert_eq!(
        prompt_plan_multi(&[1024], 1915),
        (PromptKernel::Tile64, (16, 30, 1))
    );
    assert_eq!(
        prompt_plan_multi(&[4096, 1024, 1024], 1915),
        (PromptKernel::Tile128, (48, 15, 1))
    );
    assert_eq!(
        prompt_plan_multi(&[4096], 3900),
        (PromptKernel::Tile128, (32, 31, 1))
    );
    assert_eq!(
        prompt_plan_multi(&[12288, 12288], 3900),
        (PromptKernel::Tile128, (192, 31, 1))
    );
}

#[test]
fn reference_matches_a_plain_sum() {
    let (w, (x, s)) = (weights(2048, 1), activations(2048, 1));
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
    for got in [
        reference_segments(&w, &x, &s, 1),
        reference_segments(&w, &x, &s, 4),
        reference_splitk4(&w, &x, &s),
    ] {
        assert!(
            (f64::from(got) - plain).abs() <= 1e-4 * plain.abs().max(1.0),
            "{got} vs {plain}"
        );
    }
}

/// Every projection kernel (lmhead8/16, multi8/16, splitk4_8/16, prompt_multi64/128)
/// against its exact segment reference, bit for bit.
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
    for (width, rows) in [(1024usize, 16usize), (2048, 208), (4096, 144)] {
        let w = weights(width, rows);
        let gpu_w = stream.clone_htod(&w).unwrap();
        for tokens in [1usize, 2, 7, 8, 9, 16, 17, 64, 65, 130] {
            let (x, s) = activations(width, tokens);
            let (gpu_x, gpu_s) = (
                stream.clone_htod(&x).unwrap(),
                stream.clone_htod(&s).unwrap(),
            );
            let eval_exp = |mode: usize| -> Vec<u32> {
                (0..tokens)
                    .flat_map(|t| (0..rows).map(move |r| (t, r)))
                    .map(|(t, r)| {
                        let row = &w[r * width / 32 * BLOCK..(r + 1) * width / 32 * BLOCK];
                        let blocks = width / 32;
                        let xv = &x[t * width..(t + 1) * width];
                        let sv = &s[t * blocks..(t + 1) * blocks];
                        match mode {
                            1 => reference_segments(row, xv, sv, 1),
                            4 => reference_segments(row, xv, sv, 4),
                            _ => reference_splitk4(row, xv, sv),
                        }
                        .to_bits()
                    })
                    .collect()
            };
            let exp_1seg = eval_exp(1);
            let exp_4seg = eval_exp(4);
            let (width_i, rows_i, tokens_i) = (width as i32, rows as i32, tokens as i32);

            // 1. LM head (64 rows/CTA, SMEM-shared x, 1-segment ascending order).
            for (name, tile) in [("q8_0_slot_lmhead8", 8u32), ("q8_0_slot_lmhead16", 16)] {
                let mut y: CudaSlice<f32> = stream.alloc_zeros(tokens * rows).unwrap();
                let mut status: CudaSlice<i32> = stream.alloc_zeros(1).unwrap();
                let kernel = module.load_function(name).unwrap();
                let mut args = stream.launch_builder(&kernel);
                args.arg(&gpu_w)
                    .arg(&mut y)
                    .arg(&rows_i)
                    .arg(&gpu_x)
                    .arg(&gpu_s)
                    .arg(&width_i)
                    .arg(&tokens_i)
                    .arg(&mut status);
                unsafe {
                    args.launch(LaunchConfig {
                        grid_dim: ((rows as u32).div_ceil(64), (tokens as u32).div_ceil(tile), 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();
                let got: Vec<u32> = stream
                    .clone_dtoh(&y)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert!(got == exp_1seg, "{name} {width}x{rows} n={tokens}");
                assert_eq!(stream.clone_dtoh(&status).unwrap(), [0]);
            }

            // 2. Single-pass 128-bit streaming multi8/16 (4-segment in-CTA reduce).
            for (name, tile) in [("q8_0_slot_multi8", 8u32), ("q8_0_slot_multi16", 16)] {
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
                        block_dim: (128, 1, 1),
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
                        got == exp_4seg,
                        "{name} matrix {m} {width}x{rows} n={tokens}"
                    );
                }
                assert_eq!(stream.clone_dtoh(&status).unwrap(), [0]);
            }

            // 3. 4-way Split-K decode kernels (width % 2048 == 0, block 64, tokens <= 8 / <= 16).
            if width % 2048 == 0 && rows % 32 == 0 {
                let exp_sk4 = eval_exp(4);
                for (name, cap) in [
                    ("q8_0_slot_splitk4_8", 8usize),
                    ("q8_0_slot_splitk4_16", 16),
                ] {
                    if tokens > cap {
                        continue;
                    }
                    let total_rows = 3 * rows;
                    let mut partials: CudaSlice<f32> = stream
                        .alloc_zeros(SPLITK_SPLITS * tokens * total_rows)
                        .unwrap();
                    let kernel = module.load_function(name).unwrap();
                    let mut args = stream.launch_builder(&kernel);
                    args.arg(&gpu_w).arg(&gpu_w).arg(&gpu_w);
                    args.arg(&mut partials);
                    args.arg(&rows_i).arg(&rows_i).arg(&rows_i);
                    args.arg(&gpu_x).arg(&gpu_s).arg(&width_i).arg(&tokens_i);
                    unsafe {
                        args.launch(LaunchConfig {
                            grid_dim: (total_rows as u32 / 32, SPLITK_SPLITS as u32, 1),
                            block_dim: (64, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .unwrap();
                    let host_p = stream.clone_dtoh(&partials).unwrap();
                    for m in 0..3 {
                        let got: Vec<u32> = (0..tokens)
                            .flat_map(|t| (0..rows).map(move |r| (t, r)))
                            .map(|(t, r)| {
                                let mut sum = 0.0f32;
                                for sp in 0..SPLITK_SPLITS {
                                    sum += host_p[(sp * tokens + t) * total_rows + m * rows + r];
                                }
                                sum.to_bits()
                            })
                            .collect();
                        assert!(
                            got == exp_sk4,
                            "{name} matrix {m} {width}x{rows} n={tokens}"
                        );
                    }
                }
            }

            // 4. Multi-matrix prompt GEMMs (64x64 and 128x128, 1-segment ascending).
            for (name, mr, bn, smem) in [
                ("q8_0_prompt_multi64", 64u32, 64u32, 0u32),
                ("q8_0_prompt_multi128", 128, 128, PROMPT_128_SHARED),
            ] {
                let mut outputs: Vec<CudaSlice<f32>> = (0..3)
                    .map(|_| stream.alloc_zeros(tokens * rows).unwrap())
                    .collect();
                let mut status: CudaSlice<i32> = stream.alloc_zeros(1).unwrap();
                let pointers: Vec<u64> = outputs
                    .iter_mut()
                    .map(|y| y.device_ptr_mut(&stream).0)
                    .collect();
                let kernel = if smem > 0 {
                    load_prompt_multi128(&module).unwrap()
                } else {
                    module.load_function(name).unwrap()
                };
                let mut args = stream.launch_builder(&kernel);
                args.arg(&gpu_w).arg(&gpu_w).arg(&gpu_w);
                args.arg(&pointers[0]).arg(&pointers[1]).arg(&pointers[2]);
                args.arg(&rows_i).arg(&rows_i).arg(&rows_i);
                args.arg(&gpu_x)
                    .arg(&gpu_s)
                    .arg(&width_i)
                    .arg(&tokens_i)
                    .arg(&mut status);
                let m_tiles = 3 * (rows as u32).div_ceil(mr);
                unsafe {
                    args.launch(LaunchConfig {
                        grid_dim: (m_tiles, (tokens as u32).div_ceil(bn), 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: smem,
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
                        got == exp_1seg,
                        "{name} matrix {m} {width}x{rows} n={tokens}"
                    );
                }
                assert_eq!(stream.clone_dtoh(&status).unwrap(), [0]);
            }
        }
    }
}

/// Fused Residual+RMSNorm+quant, parallel Split-K=4 add_residual + RMSNorm+quant match
/// the exact CPU canonical reference bit for bit.
#[test]
#[ignore = "requires an sm_80+ GPU with CUDA 13"]
fn q8_0_fused_norm_swiglu_quant_match_reference() {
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

    let width = 1024usize;
    let tokens = 6usize;
    let eps = 1e-6f32;
    let x_init: Vec<f32> = (0..tokens * width)
        .map(|i| (((i * 37) % 200) as f32 - 100.0) * 0.013)
        .collect();
    let delta: Vec<f32> = (0..tokens * width)
        .map(|i| (((i * 53 + 11) % 200) as f32 - 100.0) * 0.007)
        .collect();
    let norm_w: Vec<f32> = (0..width)
        .map(|i| 0.5 + ((i * 19) % 100) as f32 * 0.01)
        .collect();
    let norm_w_bytes: Vec<u8> = norm_w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let gpu_nw = stream.clone_htod(&norm_w_bytes).unwrap();
    let (width_i, tokens_i) = (width as i32, tokens as i32);

    // 1. q8_0_residual_rms_norm_quant
    let mut x_expected = vec![0.0f32; tokens * width];
    let mut norm_expected = vec![0.0f32; tokens * width];
    for t in 0..tokens {
        let mut partial = [0.0f32; 256];
        for i in 0..width {
            let v = x_init[t * width + i] + delta[t * width + i];
            x_expected[t * width + i] = v;
            partial[i % 256] += v * v;
        }
        let inv = 1.0f32 / (cpu_tree_sum256(partial) / width as f32 + eps).sqrt();
        for i in 0..width {
            norm_expected[t * width + i] = x_expected[t * width + i] * inv * norm_w[i];
        }
    }
    let (q_exp, s_exp) = cpu_quantize32(&norm_expected);

    let mut gpu_x = stream.clone_htod(&x_init).unwrap();
    let gpu_delta = stream.clone_htod(&delta).unwrap();
    let mut gpu_q: CudaSlice<i8> = stream.alloc_zeros(tokens * width).unwrap();
    let mut gpu_s: CudaSlice<f32> = stream.alloc_zeros(tokens * (width / 32)).unwrap();
    let mut status: CudaSlice<i32> = stream.alloc_zeros(1).unwrap();
    let k_res = module.load_function("q8_0_residual_rms_norm_quant").unwrap();
    let mut args = stream.launch_builder(&k_res);
    args.arg(&mut gpu_x)
        .arg(&gpu_delta)
        .arg(&gpu_nw)
        .arg(&mut gpu_q)
        .arg(&mut gpu_s)
        .arg(&width_i)
        .arg(&eps)
        .arg(&mut status);
    unsafe {
        args.launch(LaunchConfig {
            grid_dim: (tokens as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .unwrap();
    assert_eq!(stream.clone_dtoh(&gpu_x).unwrap(), x_expected);
    assert_eq!(stream.clone_dtoh(&gpu_q).unwrap(), q_exp);
    assert_eq!(
        stream
            .clone_dtoh(&gpu_s)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        s_exp.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(stream.clone_dtoh(&status).unwrap(), [0]);

    // 2. Parallel q8_0_splitk4_add_residual + q8_0_rms_norm_quant
    let mut partials = vec![0.0f32; SPLITK_SPLITS * tokens * width];
    for sp in 0..SPLITK_SPLITS {
        for idx in 0..tokens * width {
            partials[sp * tokens * width + idx] = delta[idx] / SPLITK_SPLITS as f32;
        }
    }
    let mut x_sk_exp = vec![0.0f32; tokens * width];
    let mut norm_sk_exp = vec![0.0f32; tokens * width];
    for t in 0..tokens {
        let mut partial = [0.0f32; 256];
        for i in 0..width {
            let mut acc = 0.0f32;
            for sp in 0..SPLITK_SPLITS {
                acc += partials[(sp * tokens + t) * width + i];
            }
            let v = x_init[t * width + i] + acc;
            x_sk_exp[t * width + i] = v;
            partial[i % 256] += v * v;
        }
        let inv = 1.0f32 / (cpu_tree_sum256(partial) / width as f32 + eps).sqrt();
        for i in 0..width {
            norm_sk_exp[t * width + i] = x_sk_exp[t * width + i] * inv * norm_w[i];
        }
    }
    let (q_sk_exp, s_sk_exp) = cpu_quantize32(&norm_sk_exp);
    let mut gpu_x2 = stream.clone_htod(&x_init).unwrap();
    let gpu_p = stream.clone_htod(&partials).unwrap();
    let mut gpu_q2: CudaSlice<i8> = stream.alloc_zeros(tokens * width).unwrap();
    let mut gpu_s2: CudaSlice<f32> = stream.alloc_zeros(tokens * (width / 32)).unwrap();
    let k_add = module.load_function("q8_0_splitk4_add_residual").unwrap();
    {
        let mut args = stream.launch_builder(&k_add);
        args.arg(&mut gpu_x2)
            .arg(&gpu_p)
            .arg(&width_i)
            .arg(&tokens_i)
            .arg(&mut status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: ((width as u32).div_ceil(256), tokens as u32, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .unwrap();
    }
    let k_norm = module.load_function("q8_0_rms_norm_quant").unwrap();
    {
        let mut args = stream.launch_builder(&k_norm);
        args.arg(&gpu_x2)
            .arg(&gpu_nw)
            .arg(&mut gpu_q2)
            .arg(&mut gpu_s2)
            .arg(&width_i)
            .arg(&eps)
            .arg(&mut status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (tokens as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .unwrap();
    }
    assert_eq!(stream.clone_dtoh(&gpu_x2).unwrap(), x_sk_exp);
    assert_eq!(stream.clone_dtoh(&gpu_q2).unwrap(), q_sk_exp);
    assert_eq!(
        stream
            .clone_dtoh(&gpu_s2)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        s_sk_exp.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(stream.clone_dtoh(&status).unwrap(), [0]);
}

/// High-occupancy 4-warp key-split F16 multi-slot decode attention + fused combine-quantize
/// against exact CPU FP32 attention + quantize32_q8.
#[test]
#[ignore = "requires an sm_80+ GPU with CUDA 13"]
fn q8_0_attention_decode_and_combine_quant_match_reference() {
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

    let heads = 8usize;
    let kv_heads = 2usize;
    let dim = 128usize;
    let rows = 4usize;
    let positions: Vec<i32> = vec![2, 31, 129, 259];
    let max_kv = 260usize;
    let chunks = 4usize;

    let q_host: Vec<f32> = (0..rows * heads * dim)
        .map(|i| (((i * 29) % 97) as f32 - 48.0) * 0.02)
        .collect();
    let mut k_slots: Vec<Vec<u16>> = Vec::new();
    let mut v_slots: Vec<Vec<u16>> = Vec::new();
    let mut k_gpu: Vec<CudaSlice<u16>> = Vec::new();
    let mut v_gpu: Vec<CudaSlice<u16>> = Vec::new();
    for r in 0..rows {
        let kh: Vec<u16> = (0..max_kv * kv_heads * dim)
            .map(|i| f16::from_f32((((i * 41 + r * 17) % 89) as f32 - 44.0) * 0.02).to_bits())
            .collect();
        let vh: Vec<u16> = (0..max_kv * kv_heads * dim)
            .map(|i| f16::from_f32((((i * 59 + r * 23) % 83) as f32 - 41.0) * 0.02).to_bits())
            .collect();
        k_gpu.push(stream.clone_htod(&kh).unwrap());
        v_gpu.push(stream.clone_htod(&vh).unwrap());
        k_slots.push(kh);
        v_slots.push(vh);
    }
    let k_ptrs: Vec<u64> = k_gpu.iter().map(|s| s.device_ptr(&stream).0).collect();
    let v_ptrs: Vec<u64> = v_gpu.iter().map(|s| s.device_ptr(&stream).0).collect();
    let gpu_q = stream.clone_htod(&q_host).unwrap();
    let gpu_k_ptrs = stream.clone_htod(&k_ptrs).unwrap();
    let gpu_v_ptrs = stream.clone_htod(&v_ptrs).unwrap();
    let gpu_pos = stream.clone_htod(&positions).unwrap();
    let mut gpu_partials: CudaSlice<f32> =
        stream.alloc_zeros(rows * heads * chunks * (dim + 2)).unwrap();
    let mut gpu_out_q: CudaSlice<i8> = stream.alloc_zeros(rows * heads * dim).unwrap();
    let mut gpu_out_s: CudaSlice<f32> = stream.alloc_zeros(rows * heads * (dim / 32)).unwrap();
    let mut status: CudaSlice<i32> = stream.alloc_zeros(1).unwrap();

    let k_attn = module
        .load_function("q8_0_attention_decode_slots_g4_f16")
        .unwrap();
    let k_comb = module
        .load_function("q8_0_attention_combine_quant_slots")
        .unwrap();
    let (heads_i, kv_heads_i, chunks_i, zero_i) =
        (heads as i32, kv_heads as i32, chunks as i32, 0i32);
    {
        let mut args = stream.launch_builder(&k_attn);
        args.arg(&gpu_q)
            .arg(&gpu_k_ptrs)
            .arg(&gpu_v_ptrs)
            .arg(&mut gpu_partials)
            .arg(&heads_i)
            .arg(&kv_heads_i)
            .arg(&gpu_pos)
            .arg(&zero_i)
            .arg(&zero_i);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (kv_heads as u32, chunks as u32, rows as u32),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .unwrap();
    }
    {
        let mut args = stream.launch_builder(&k_comb);
        args.arg(&gpu_partials)
            .arg(&mut gpu_out_q)
            .arg(&mut gpu_out_s)
            .arg(&heads_i)
            .arg(&zero_i)
            .arg(&chunks_i)
            .arg(&zero_i)
            .arg(&gpu_pos)
            .arg(&mut status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (heads as u32, rows as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .unwrap();
    }
    assert_eq!(stream.clone_dtoh(&status).unwrap(), [0]);
    let got_q = stream.clone_dtoh(&gpu_out_q).unwrap();
    let got_s = stream.clone_dtoh(&gpu_out_s).unwrap();

    let scale = (dim as f32).sqrt().recip();
    for r in 0..rows {
        let count = (positions[r] + 1) as usize;
        for h in 0..heads {
            let kvh = h / 4;
            let qv = &q_host[(r * heads + h) * dim..(r * heads + h + 1) * dim];
            let mut scores = vec![0.0f32; count];
            let mut max_s = f32::NEG_INFINITY;
            for p in 0..count {
                let kv = &k_slots[r][(p * kv_heads + kvh) * dim..(p * kv_heads + kvh + 1) * dim];
                let dot: f32 = qv
                    .iter()
                    .zip(kv)
                    .map(|(&q, &k)| q * f16::from_bits(k).to_f32())
                    .sum::<f32>()
                    * scale;
                scores[p] = dot;
                max_s = max_s.max(dot);
            }
            let mut denom = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            let mut exp_out = vec![0.0f32; dim];
            for p in 0..count {
                let w = scores[p] / denom;
                let vv = &v_slots[r][(p * kv_heads + kvh) * dim..(p * kv_heads + kvh + 1) * dim];
                for d in 0..dim {
                    exp_out[d] += w * f16::from_bits(vv[d]).to_f32();
                }
            }
            let base = (r * heads + h) * dim;
            let (exp_q, exp_s) = cpu_quantize32(&exp_out);
            for d in 0..dim {
                let got_v = f32::from(got_q[base + d]) * got_s[(base + d) / 32];
                let exp_v = f32::from(exp_q[d]) * exp_s[d / 32];
                assert!(
                    (got_v - exp_v).abs() <= 5e-3,
                    "row {r} head {h} d {d}: got {got_v} vs exp {exp_v}"
                );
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
                let expected = reference_segments(row, &x, &s, 1);
                assert!(
                    (got - expected).abs() <= 1e-5 * magnitude,
                    "{name} {width} row {r}: {got} vs {expected}"
                );
            }
        }
    }
}
