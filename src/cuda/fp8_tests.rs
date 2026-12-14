use super::*;

/// CPU reference E4M3FN decoder (exact IEEE-like 1-sign, 4-exp bias=7, 3-mant, no Inf, 0x7F/0xFF = NaN).
fn decode_e4m3_cpu(code: u8) -> f32 {
    let sign = ((code & 0x80) as u32) << 24;
    let b = (code & 0x7F) as u32;
    if b == 0x7F {
        return f32::from_bits(sign | 0x7FC0_0000);
    }
    if b < 8 {
        let v = (b as f32) * (1.0 / 512.0);
        return if sign != 0 { -v } else { v };
    }
    f32::from_bits(sign | ((b << 20) + 0x3C00_0000))
}

/// CPU reference E4M3FN encoder (round-to-nearest-even, saturate to +-448.0).
fn encode_e4m3_cpu(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = if (bits & 0x8000_0000) != 0 { 0x80u8 } else { 0u8 };
    let ax = x.abs();
    if !(ax > 0.0) {
        return sign;
    }
    if ax >= 448.0 {
        return sign | 0x7E;
    }
    if ax <= (1.0 / 1024.0) {
        return sign;
    }
    if ax < (1.0 / 64.0) {
        let m = (ax * 512.0).round_ties_even() as i32;
        return sign | (m.clamp(0, 8) as u8);
    }
    let mut e_biased = (((bits >> 23) & 0xFF) as i32) - 120;
    if e_biased < 1 {
        e_biased = 1;
    }
    let f_mant = bits & 0x7F_FFFF;
    let mut mant = (f_mant >> 20) & 7;
    let rem = f_mant & 0xF_FFFF;
    if rem > 0x8_0000 || (rem == 0x8_0000 && (mant & 1) != 0) {
        mant += 1;
        if mant == 8 {
            mant = 0;
            e_biased += 1;
        }
    }
    if e_biased > 15 || (e_biased == 15 && mant > 6) {
        return sign | 0x7E;
    }
    sign | (((e_biased as u8) << 3) | (mant as u8))
}

fn pack_fp8_b128_cpu(weights_f32: &[f32], rows: usize, width: usize) -> Vec<u8> {
    assert_eq!(weights_f32.len(), rows * width);
    assert_eq!(width % 128, 0);
    let total = fp8_packed_bytes(rows, width);
    let scales_off = fp8_scales_offset(rows, width);
    let scale_rows = rows.div_ceil(128);
    let scale_cols = width / 128;
    let mut buf = vec![0u8; total];
    let mut scales = vec![0.0f32; scale_rows * scale_cols];

    for sr in 0..scale_rows {
        let r0 = sr * 128;
        let r1 = (r0 + 128).min(rows);
        for sc in 0..scale_cols {
            let c0 = sc * 128;
            let mut amax = 0.0f32;
            for r in r0..r1 {
                for c in c0..(c0 + 128) {
                    amax = amax.max(weights_f32[r * width + c].abs());
                }
            }
            let scale = if amax > 0.0 {
                (amax / 448.0).max(1e-12)
            } else {
                0.0
            };
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            scales[sr * scale_cols + sc] = scale;
            for r in r0..r1 {
                for c in c0..(c0 + 128) {
                    buf[r * width + c] = encode_e4m3_cpu(weights_f32[r * width + c] * inv);
                }
            }
        }
    }
    for (i, &s) in scales.iter().enumerate() {
        buf[scales_off + i * 4..scales_off + (i + 1) * 4].copy_from_slice(&s.to_le_bytes());
    }
    buf
}

fn dequant_fp8_b128_cpu(packed: &[u8], rows: usize, width: usize) -> Vec<f64> {
    let scales_off = fp8_scales_offset(rows, width);
    let scale_cols = width / 128;
    let mut out = vec![0.0f64; rows * width];
    for r in 0..rows {
        let sr = r >> 7;
        for c in 0..width {
            let sc = c >> 7;
            let s_idx = sr * scale_cols + sc;
            let scale = f32::from_le_bytes(
                packed[scales_off + s_idx * 4..scales_off + (s_idx + 1) * 4]
                    .try_into()
                    .unwrap(),
            );
            let code = packed[r * width + c];
            out[r * width + c] = (decode_e4m3_cpu(code) as f64) * (scale as f64);
        }
    }
    out
}

/// Matches `FP8_ACT_MAX = 1.0f` in `fp8.cu` (`128 * 448.0 * 1.0 = 57,344 < 65,504 = FP16_MAX`).
const FP8_ACT_MAX: f32 = 1.0;

fn quantize_128_cpu(x: &[f32]) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(x.len() % 128, 0);
    let blocks = x.len() / 128;
    let mut q = vec![0u8; x.len()];
    let mut scales = vec![0.0f32; blocks];
    for b in 0..blocks {
        let slice = &x[b * 128..(b + 1) * 128];
        let amax = slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if amax > 0.0 {
            (amax * (1.0 / FP8_ACT_MAX)).max(1e-12)
        } else {
            0.0
        };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        scales[b] = scale;
        for i in 0..128 {
            q[b * 128 + i] = encode_e4m3_cpu(slice[i] * inv);
        }
    }
    (q, scales)
}

fn lcg_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) * (1.0 / 16_777_216.0);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn cosine_and_max_err(got: &[f32], expected: &[f64]) -> (f64, f64) {
    assert_eq!(got.len(), expected.len());
    let mut dot = 0.0f64;
    let mut ng = 0.0f64;
    let mut ne = 0.0f64;
    let mut max_err = 0.0f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        let gf = g as f64;
        dot += gf * e;
        ng += gf * gf;
        ne += e * e;
        max_err = max_err.max((gf - e).abs());
    }
    let cos = if ng > 0.0 && ne > 0.0 {
        dot / (ng.sqrt() * ne.sqrt())
    } else {
        1.0
    };
    (cos, max_err)
}

#[test]
fn fp8_layout_offsets_and_alignment() {
    // Exact 128-multiple shapes (Qwen3-8B Q/O/Down/Gate/Up).
    assert_eq!(fp8_scales_offset(4096, 4096), 4096 * 4096);
    assert_eq!(fp8_scales_offset(4096, 4096) % 16, 0);
    assert_eq!(
        fp8_packed_bytes(4096, 4096),
        4096 * 4096 + 32 * 32 * 4
    );
    assert_eq!(
        fp8_packed_bytes(12288, 4096),
        12288 * 4096 + 96 * 32 * 4
    );

    // Non-128-multiple rows (e.g. vocab or odd row count): scales_offset stays 16B-aligned.
    assert_eq!(fp8_scales_offset(130, 256), 130 * 256);
    assert_eq!(fp8_scales_offset(130, 256) % 16, 0);
    assert_eq!(fp8_packed_bytes(130, 256), 130 * 256 + 2 * 2 * 4);

    assert_eq!(fp8_scales_offset(151936, 4096), 151936 * 4096);
    assert_eq!(
        fp8_packed_bytes(151936, 4096),
        151936 * 4096 + 151936usize.div_ceil(128) * 32 * 4
    );
}

#[test]
fn fp8_prompt_plan_tiles_and_grid() {
    // Small prompt: 4096 rows, 64 tokens -> m128*n128 = 32*1 = 32 < 170 -> Tile64 (64, 1, 1).
    let (tile, grid) = fp8_prompt_plan(&[4096], 64);
    assert_eq!(tile, Fp8PromptTile::Tile64);
    assert_eq!(grid, (64, 1, 1));

    // Large prefill: Gate+Up (12288, 12288), 2048 tokens -> m128=192, n128=16 -> 3072 >= 170 -> Tile128.
    let (tile, grid) = fp8_prompt_plan(&[12288, 12288], 2048);
    assert_eq!(tile, Fp8PromptTile::Tile128);
    assert_eq!(grid, (192, 16, 1));

    // QKV fused (4096, 1024, 1024), 512 tokens -> m128=32+8+8=48, n128=4 -> 192 >= 170 -> Tile128.
    let (tile, grid) = fp8_prompt_plan(&[4096, 1024, 1024], 512);
    assert_eq!(tile, Fp8PromptTile::Tile128);
    assert_eq!(grid, (48, 4, 1));
}

#[test]
fn fp8_shape_validators() {
    assert!(fp8_shape_ok(128, 1));
    assert!(fp8_shape_ok(4096, 12288));
    assert!(!fp8_shape_ok(64, 128));
    assert!(!fp8_shape_ok(128, 0));

    assert!(fp8_splitk4_shape_ok(512, 16));
    assert!(fp8_splitk4_shape_ok(4096, 1024));
    assert!(!fp8_splitk4_shape_ok(256, 32));
    assert!(!fp8_splitk4_shape_ok(512, 12));
}

#[test]
fn fp8_cpu_e4m3_codec_roundtrip() {
    assert_eq!(encode_e4m3_cpu(0.0), 0x00);
    assert_eq!(encode_e4m3_cpu(-0.0), 0x80);
    assert_eq!(encode_e4m3_cpu(448.0), 0x7E);
    assert_eq!(encode_e4m3_cpu(1000.0), 0x7E);
    assert_eq!(encode_e4m3_cpu(-1000.0), 0xFE);
    assert_eq!(decode_e4m3_cpu(0x7E), 448.0);
    assert_eq!(decode_e4m3_cpu(0xFE), -448.0);
    assert_eq!(decode_e4m3_cpu(0x38), 1.0);
    assert_eq!(decode_e4m3_cpu(0xB8), -1.0);
    for code in 0u8..=255 {
        if (code & 0x7F) == 0x7F {
            assert!(decode_e4m3_cpu(code).is_nan());
            continue;
        }
        let v = decode_e4m3_cpu(code);
        assert_eq!(encode_e4m3_cpu(v), code, "roundtrip mismatch for code 0x{code:02X} ({v})");
    }
}

/// IEEE-754 binary16 round-to-nearest-even helper for offline CPU verification of f16 inner accum.
fn f32_to_f16_roundtrip(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let sign = if x.is_sign_negative() { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    if ax > 65504.0 {
        return sign * f32::INFINITY;
    }
    if ax < 2.0f32.powi(-24) {
        return sign * 0.0;
    }
    if ax < 2.0f32.powi(-14) {
        let q = (ax * 2.0f32.powi(24)).round_ties_even();
        return sign * q * 2.0f32.powi(-24);
    }
    let exp = ax.log2().floor() as i32;
    let step = 2.0f32.powi(exp - 10);
    let q = (ax / step).round_ties_even() * step;
    sign * if q > 65504.0 { f32::INFINITY } else { q }
}

#[test]
fn fp8_act_max_overflow_free_and_f16_accum_parity() {
    // 1. Verify |x_q| <= FP8_ACT_MAX (1.0) across normal, huge, tiny (< 1e-12), and zero inputs.
    let mut x = lcg_vec(512, 777, 10.0);
    for v in &mut x[128..256] {
        *v *= 1e-15; // tiny block hits 1e-12 floor
    }
    for v in &mut x[256..384] {
        *v = 0.0; // all-zero block
    }
    let (xq, xs) = quantize_128_cpu(&x);
    for &code in &xq {
        let v = decode_e4m3_cpu(code);
        assert!(
            v.is_finite() && v.abs() <= FP8_ACT_MAX,
            "activation code 0x{code:02X} decoded to {v} > {FP8_ACT_MAX}"
        );
    }
    assert_eq!(xs[2], 0.0);

    // 2. Worst-case adversarial 128-K dot product (every w_q = 448.0, every x_q = 1.0) stays finite in f16.
    let mut h_acc = 0.0f32;
    for _ in 0..4 {
        let mut k32 = 0.0f32;
        for _ in 0..32 {
            k32 += decode_e4m3_cpu(0x7E) * decode_e4m3_cpu(encode_e4m3_cpu(FP8_ACT_MAX));
        }
        h_acc = f32_to_f16_roundtrip(h_acc + k32);
    }
    assert_eq!(h_acc, 57344.0);
    assert!(h_acc.is_finite() && h_acc < 65504.0);

    // 3. Simulated f16 inner-accum over 128-K blocks achieves cos > 0.99999 and max_abs_err < 5e-3.
    let (rows, width, tokens) = (32usize, 512usize, 16usize);
    let w_f32 = lcg_vec(rows * width, 101, 0.5);
    let x_f32 = lcg_vec(tokens * width, 102, 0.5);
    let w_packed = pack_fp8_b128_cpu(&w_f32, rows, width);
    let w_deq = dequant_fp8_b128_cpu(&w_packed, rows, width);
    let (x_q, x_s) = quantize_128_cpu(&x_f32);
    let x_deq: Vec<f64> = (0..tokens * width)
        .map(|i| (decode_e4m3_cpu(x_q[i]) as f64) * (x_s[i / 128] as f64))
        .collect();
    let scales_off = fp8_scales_offset(rows, width);
    let num_k128 = width / 128;

    let mut expected = vec![0.0f64; tokens * rows];
    let mut got = vec![0.0f32; tokens * rows];
    for tok in 0..tokens {
        for r in 0..rows {
            let mut ref_acc = 0.0f64;
            for k in 0..width {
                ref_acc += w_deq[r * width + k] * x_deq[tok * width + k];
            }
            expected[tok * rows + r] = ref_acc;

            let mut acc = 0.0f32;
            for k128 in 0..num_k128 {
                let mut sub = 0.0f32;
                for b in 0..4 {
                    let k0 = k128 * 128 + b * 32;
                    let mut p = 0.0f32;
                    for kk in 0..32 {
                        let wv = decode_e4m3_cpu(w_packed[r * width + k0 + kk]);
                        let xv = decode_e4m3_cpu(x_q[tok * width + k0 + kk]);
                        p += wv * xv;
                    }
                    sub = f32_to_f16_roundtrip(sub + p);
                }
                let s_idx = (r >> 7) * num_k128 + k128;
                let ws = f32::from_le_bytes(
                    w_packed[scales_off + s_idx * 4..scales_off + (s_idx + 1) * 4]
                        .try_into()
                        .unwrap(),
                );
                let xs_val = x_s[tok * num_k128 + k128];
                acc = sub.mul_add(ws * xs_val, acc);
            }
            got[tok * rows + r] = acc;
        }
    }
    let (cos, max_err) = cosine_and_max_err(&got, &expected);
    assert!(
        cos > 0.99999 && max_err < 5e-3,
        "f16 inner-accum parity failed: cos={cos} max_err={max_err}"
    );
}

/// Full GPU parity + TFLOPS / GB/s microbenchmark across all 4 kernel families.
/// Run on an RTX 5090 (`sm_120`) or Ada/Hopper (`sm_89+`) with:
/// `cargo test --release --features cuda --lib cuda::fp8::tests::fp8_kernels_parity_and_tflops -- --ignored --nocapture`
#[test]
#[ignore]
fn fp8_kernels_parity_and_tflops() {
    use cudarc::driver::{CudaContext, DevicePtr};
    use std::time::Instant;

    let ctx = CudaContext::new(0).expect("CUDA device 0");
    let stream = ctx.default_stream();
    let compute_cap = ctx.compute_capability().expect("compute capability");
    let kernels = Fp8Kernels::compile(&ctx, compute_cap, None).expect("compile fp8.cu");
    let mut status = stream.alloc_zeros::<i32>(1).unwrap();

    // ------------------------------------------------------------------------
    // 1. Dynamic 1x128 Quantizers (quantize, rms_norm_quant, add_rms_norm_quant, swiglu_quant)
    // ------------------------------------------------------------------------
    {
        let rows = 8usize;
        let width = 1024usize;
        let count = rows * width;
        let x_host = lcg_vec(count, 11, 3.0);
        let (q_ref, s_ref) = quantize_128_cpu(&x_host);

        let x_dev = stream.clone_htod(&x_host).unwrap();
        let mut q_dev = stream.alloc_zeros::<u8>(count).unwrap();
        let mut s_dev = stream.alloc_zeros::<f32>(count / 128).unwrap();
        kernels
            .launch_quantize_128(&stream, &x_dev, &mut q_dev, &mut s_dev, count as i32, &mut status)
            .unwrap();
        let q_got = stream.clone_dtoh(&q_dev).unwrap();
        let s_got = stream.clone_dtoh(&s_dev).unwrap();
        for (i, (&sg, &sr)) in s_got.iter().zip(s_ref.iter()).enumerate() {
            assert!((sg - sr).abs() <= 1e-6, "quantize_128 scale[{i}] {sg} vs {sr}");
        }
        let max_deq_err = q_got
            .iter()
            .zip(q_ref.iter())
            .enumerate()
            .map(|(i, (&g, &r))| {
                let s = s_ref[i / 128];
                ((decode_e4m3_cpu(g) - decode_e4m3_cpu(r)) * s).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(max_deq_err < 1e-3, "quantize_128 max_deq_err={max_deq_err}");

        // RMSNorm + quantize
        let w_host = lcg_vec(width, 22, 1.5);
        let eps = 1e-6f32;
        let mut normed = vec![0.0f32; count];
        for r in 0..rows {
            let row = &x_host[r * width..(r + 1) * width];
            let ms: f32 = row.iter().map(|&v| v * v).sum::<f32>() / (width as f32);
            let inv = 1.0 / (ms + eps).sqrt();
            for c in 0..width {
                normed[r * width + c] = row[c] * inv * w_host[c];
            }
        }
        let (_, sn_ref) = quantize_128_cpu(&normed);
        let w_dev = stream.clone_htod(&w_host).unwrap();
        kernels
            .launch_rms_norm_quant_128(
                &stream, &x_dev, &w_dev, eps, &mut q_dev, &mut s_dev, rows as i32, width as i32,
                &mut status,
            )
            .unwrap();
        let sn_got = stream.clone_dtoh(&s_dev).unwrap();
        for (i, (&sg, &sr)) in sn_got.iter().zip(sn_ref.iter()).enumerate() {
            assert!((sg - sr).abs() <= 1e-5, "rms_norm_quant_128 scale[{i}] {sg} vs {sr}");
        }

        // SwiGLU + quantize
        let gate_host = lcg_vec(count, 33, 2.0);
        let up_host = lcg_vec(count, 44, 2.0);
        let swi_ref: Vec<f32> = gate_host
            .iter()
            .zip(up_host.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let (_, ss_ref) = quantize_128_cpu(&swi_ref);
        let g_dev = stream.clone_htod(&gate_host).unwrap();
        let u_dev = stream.clone_htod(&up_host).unwrap();
        kernels
            .launch_swiglu_quant_128(
                &stream, &g_dev, &u_dev, &mut q_dev, &mut s_dev, count as i32, &mut status,
            )
            .unwrap();
        let ss_got = stream.clone_dtoh(&s_dev).unwrap();
        for (i, (&sg, &sr)) in ss_got.iter().zip(ss_ref.iter()).enumerate() {
            assert!((sg - sr).abs() <= 1e-5, "swiglu_quant_128 scale[{i}] {sg} vs {sr}");
        }
    }

    // ------------------------------------------------------------------------
    // 2. Prompt GEMM Parity (fp8_prompt_multi64 & fp8_prompt_multi128) + TFLOPS
    // ------------------------------------------------------------------------
    {
        let rows = 256usize;
        let width = 512usize;
        let tokens = 192usize;
        let w_f32 = lcg_vec(rows * width, 101, 0.5);
        let x_f32 = lcg_vec(tokens * width, 102, 0.5);
        let w_packed = pack_fp8_b128_cpu(&w_f32, rows, width);
        let w_deq = dequant_fp8_b128_cpu(&w_packed, rows, width);
        let (x_q, x_s) = quantize_128_cpu(&x_f32);
        let x_deq: Vec<f64> = (0..tokens * width)
            .map(|i| (decode_e4m3_cpu(x_q[i]) as f64) * (x_s[i / 128] as f64))
            .collect();

        let mut expected = vec![0.0f64; tokens * rows];
        for tok in 0..tokens {
            for r in 0..rows {
                let mut acc = 0.0f64;
                for k in 0..width {
                    acc += w_deq[r * width + k] * x_deq[tok * width + k];
                }
                expected[tok * rows + r] = acc;
            }
        }

        let w_dev = stream.clone_htod(&w_packed).unwrap();
        let xq_dev = stream.clone_htod(&x_q).unwrap();
        let xs_dev = stream.clone_htod(&x_s).unwrap();
        for tile in [Fp8PromptTile::Tile64, Fp8PromptTile::Tile128] {
            let y_dev = stream.alloc_zeros::<f32>(tokens * rows).unwrap();
            let target = (w_dev.device_ptr(&stream).0, y_dev.device_ptr(&stream).0, rows as i32);
            kernels
                .launch_prompt_multi(
                    &stream,
                    &[target],
                    &xq_dev,
                    &xs_dev,
                    width as i32,
                    tokens as i32,
                    Some(tile),
                    &mut status,
                )
                .unwrap();
            let y_got = stream.clone_dtoh(&y_dev).unwrap();
            let (cos, max_err) = cosine_and_max_err(&y_got, &expected);
            println!("[FP8 prompt {tile:?}] cos={cos:.7} max_abs_err={max_err:.6}");
            assert!(cos > 0.99999 && max_err < 1e-2, "prompt {tile:?} failed: cos={cos} err={max_err}");
        }

        // TFLOPS benchmark: M=2048 tokens, N=12288 rows, K=4096 width
        let bm = 2048usize;
        let bn = 12288usize;
        let bk = 4096usize;
        let w_bench = stream.alloc_zeros::<u8>(fp8_packed_bytes(bn, bk)).unwrap();
        let xq_bench = stream.alloc_zeros::<u8>(bm * bk).unwrap();
        let xs_bench = stream.alloc_zeros::<f32>(bm * (bk / 128)).unwrap();
        let y_bench = stream.alloc_zeros::<f32>(bm * bn).unwrap();
        let tgt = (w_bench.device_ptr(&stream).0, y_bench.device_ptr(&stream).0, bn as i32);
        for _ in 0..3 {
            kernels
                .launch_prompt_multi(
                    &stream, &[tgt], &xq_bench, &xs_bench, bk as i32, bm as i32,
                    Some(Fp8PromptTile::Tile128), &mut status,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let iters = 20;
        let t0 = Instant::now();
        for _ in 0..iters {
            kernels
                .launch_prompt_multi(
                    &stream, &[tgt], &xq_bench, &xs_bench, bk as i32, bm as i32,
                    Some(Fp8PromptTile::Tile128), &mut status,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let secs = t0.elapsed().as_secs_f64() / (iters as f64);
        let tflops = (2.0 * (bm as f64) * (bn as f64) * (bk as f64)) / secs / 1e12;
        println!("[FP8 prompt_multi128 bench (M={bm}, N={bn}, K={bk})] {:.3} ms -> {:.1} TFLOPS", secs * 1e3, tflops);
    }

    // ------------------------------------------------------------------------
    // 3. B=1 Matvec Parity (matvec, matvec_qkv, matvec_gate_up_swiglu) + GB/s
    // ------------------------------------------------------------------------
    {
        let rows = 512usize;
        let width = 1024usize;
        let w_f32 = lcg_vec(rows * width, 201, 0.5);
        let x_f32 = lcg_vec(width, 202, 0.5);
        let w_packed = pack_fp8_b128_cpu(&w_f32, rows, width);
        let w_deq = dequant_fp8_b128_cpu(&w_packed, rows, width);
        let expected: Vec<f64> = (0..rows)
            .map(|r| (0..width).map(|k| w_deq[r * width + k] * (x_f32[k] as f64)).sum())
            .collect();

        let w_dev = stream.clone_htod(&w_packed).unwrap();
        let x_dev = stream.clone_htod(&x_f32).unwrap();
        let mut y_dev = stream.alloc_zeros::<f32>(rows).unwrap();
        kernels
            .launch_matvec(&stream, &w_dev, &x_dev, &mut y_dev, rows as i32, width as i32, &mut status)
            .unwrap();
        let y_got = stream.clone_dtoh(&y_dev).unwrap();
        let (cos, max_err) = cosine_and_max_err(&y_got, &expected);
        println!("[FP8 matvec] cos={cos:.7} max_abs_err={max_err:.6}");
        assert!(cos > 0.999999 && max_err < 1e-3);

        // Bandwidth benchmark: 12288 x 4096
        let bn = 12288usize;
        let bk = 4096usize;
        let wb = stream.alloc_zeros::<u8>(fp8_packed_bytes(bn, bk)).unwrap();
        let xb = stream.alloc_zeros::<f32>(bk).unwrap();
        let mut yb = stream.alloc_zeros::<f32>(bn).unwrap();
        for _ in 0..5 {
            kernels.launch_matvec(&stream, &wb, &xb, &mut yb, bn as i32, bk as i32, &mut status).unwrap();
        }
        stream.synchronize().unwrap();
        let iters = 100;
        let t0 = Instant::now();
        for _ in 0..iters {
            kernels.launch_matvec(&stream, &wb, &xb, &mut yb, bn as i32, bk as i32, &mut status).unwrap();
        }
        stream.synchronize().unwrap();
        let secs = t0.elapsed().as_secs_f64() / (iters as f64);
        let gbps = (fp8_packed_bytes(bn, bk) as f64) / secs / 1e9;
        println!("[FP8 matvec bench ({bn}x{bk})] {:.3} ms -> {:.1} GB/s", secs * 1e3, gbps);
    }

    // ------------------------------------------------------------------------
    // 4. Multi-Slot Split-K=4 Decode (N=4, 8, 16) + BF16 LM-Head Parity
    // ------------------------------------------------------------------------
    {
        let rows = 256usize;
        let width = 1024usize;
        let w_f32 = lcg_vec(rows * width, 301, 0.5);
        let w_packed = pack_fp8_b128_cpu(&w_f32, rows, width);
        let w_deq = dequant_fp8_b128_cpu(&w_packed, rows, width);
        let w_dev = stream.clone_htod(&w_packed).unwrap();

        for tokens in [4usize, 8, 16] {
            let x_f32 = lcg_vec(tokens * width, 302 + tokens as u64, 0.5);
            let (x_q, x_s) = quantize_128_cpu(&x_f32);
            let x_deq: Vec<f64> = (0..tokens * width)
                .map(|i| (decode_e4m3_cpu(x_q[i]) as f64) * (x_s[i / 128] as f64))
                .collect();
            let mut expected = vec![0.0f64; tokens * rows];
            for tok in 0..tokens {
                for r in 0..rows {
                    expected[tok * rows + r] =
                        (0..width).map(|k| w_deq[r * width + k] * x_deq[tok * width + k]).sum();
                }
            }
            let xq_dev = stream.clone_htod(&x_q).unwrap();
            let xs_dev = stream.clone_htod(&x_s).unwrap();
            let mut partials = stream.alloc_zeros::<f32>(FP8_SPLITK_SPLITS * tokens * rows).unwrap();
            kernels
                .launch_slot_splitk4(
                    &stream,
                    &[(w_dev.device_ptr(&stream).0, rows as i32)],
                    &mut partials,
                    &xq_dev,
                    &xs_dev,
                    width as i32,
                    tokens as i32,
                )
                .unwrap();
            let p_host = stream.clone_dtoh(&partials).unwrap();
            let mut reduced = vec![0.0f32; tokens * rows];
            for s in 0..FP8_SPLITK_SPLITS {
                for i in 0..(tokens * rows) {
                    reduced[i] += p_host[s * tokens * rows + i];
                }
            }
            let (cos, max_err) = cosine_and_max_err(&reduced, &expected);
            println!("[FP8 slot_splitk4 N={tokens}] cos={cos:.7} max_abs_err={max_err:.6}");
            assert!(cos > 0.99999 && max_err < 1e-2);
        }

        // BF16 LM-head parity
        let l_rows = 192usize;
        let l_width = 512usize;
        let l_tokens = 12usize;
        let lw_f32 = lcg_vec(l_rows * l_width, 401, 0.5);
        let lw_bf16: Vec<u16> = lw_f32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
        let lx_f32 = lcg_vec(l_tokens * l_width, 402, 0.5);
        let mut l_exp = vec![0.0f64; l_tokens * l_rows];
        for tok in 0..l_tokens {
            for r in 0..l_rows {
                let mut acc = 0.0f64;
                for k in 0..l_width {
                    let wv = f32::from_bits((lw_bf16[r * l_width + k] as u32) << 16) as f64;
                    let xv = f32::from_bits((lx_f32[tok * l_width + k].to_bits() >> 16) << 16) as f64;
                    acc += wv * xv;
                }
                l_exp[tok * l_rows + r] = acc;
            }
        }
        let lw_dev = stream.clone_htod(&lw_bf16).unwrap();
        let lx_dev = stream.clone_htod(&lx_f32).unwrap();
        let mut logits_dev = stream.alloc_zeros::<f32>(l_tokens * l_rows).unwrap();
        kernels
            .launch_bf16_slot_lmhead(
                &stream,
                &lw_dev,
                &lx_dev,
                &mut logits_dev,
                l_rows as i32,
                l_width as i32,
                l_tokens as i32,
                &mut status,
            )
            .unwrap();
        let logits_got = stream.clone_dtoh(&logits_dev).unwrap();
        let (cos, max_err) = cosine_and_max_err(&logits_got, &l_exp);
        println!("[BF16 slot_lmhead N={l_tokens}] cos={cos:.7} max_abs_err={max_err:.6}");
        assert!(cos > 0.9999 && max_err < 5e-2);
    }

    let st = stream.clone_dtoh(&status).unwrap()[0];
    assert_eq!(st, 0, "CUDA status error flags set: 0x{st:X}");
}
