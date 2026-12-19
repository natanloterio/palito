//! Parity, cancellation, and latency tests for the native CUDA ViT encoder (`CudaVitEncoder`).

use palito::vision::{
    FfnOp, ImageData, VisionArch, VisionDeepstackWeights, VisionLayerWeights, VisionMetadata,
    VisionProjector, VisionQkvWeights, VisionWeights,
};

#[cfg(feature = "cuda")]
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector length mismatch");
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = f64::from(x);
        let yd = f64::from(y);
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

/// Fast deterministic pseudo-random vector in `[-scale, scale]`.
fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = ((state >> 33) as u32) as f32 / (u32::MAX as f32);
        out.push((bits * 2.0 - 1.0) * scale);
    }
    out
}

/// Fast tiled pattern vector for large benchmark weight matrices (avoids slow debug-mode init).
#[cfg(feature = "cuda")]
fn tiled_det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let tile = det_vec(len.min(1024), seed, scale);
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let take = (len - out.len()).min(tile.len());
        out.extend_from_slice(&tile[..take]);
    }
    out
}

fn synthetic_rgb(width: u32, height: u32) -> ImageData {
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 7 + y * 3) % 256) as u8;
            let g = ((x * 5 + y * 11 + 40) % 256) as u8;
            let b = ((x * 13 + y * 17 + 90) % 256) as u8;
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        }
    }
    ImageData { width, height, rgb }
}

fn synthetic_qwen3_weights(n_layer: usize) -> VisionWeights {
    let n_embd = 64;
    let n_head = 4;
    let d_head = n_embd / n_head;
    let n_ff = 128;
    let projection_dim = 48;
    let patch_size = 14;
    let n_merge = 2;
    let merge_dim = n_embd * n_merge * n_merge;
    let unit = (patch_size * n_merge) as u64;

    let meta = VisionMetadata {
        arch: VisionArch::Qwen3Vl,
        n_embd,
        n_head,
        n_head_kv: n_head,
        d_head,
        n_ff,
        n_layer,
        projection_dim,
        patch_size,
        n_merge,
        image_size: 112,
        image_min_pixels: 4 * unit * unit,
        image_max_pixels: 256 * unit * unit,
        image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
        image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
        eps: 1e-6,
        rope_theta: 10_000.0,
        ffn_op: FfnOp::Gelu,
    };

    let mut layers = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        let s = (il as u64 + 1) * 100;
        let deepstack = if il == 1 {
            Some(VisionDeepstackWeights {
                norm_w: vec![1.0; merge_dim],
                norm_b: Some(det_vec(merge_dim, s + 90, 0.05)),
                fc1_w: det_vec(merge_dim * merge_dim, s + 91, 0.04),
                fc1_b: Some(det_vec(merge_dim, s + 92, 0.02)),
                fc2_w: det_vec(projection_dim * merge_dim, s + 93, 0.04),
                fc2_b: Some(det_vec(projection_dim, s + 94, 0.02)),
            })
        } else {
            None
        };
        layers.push(VisionLayerWeights {
            ln1_w: vec![1.0; n_embd],
            ln1_b: Some(det_vec(n_embd, s + 1, 0.05)),
            qkv: VisionQkvWeights::Fused {
                w: det_vec(3 * n_embd * n_embd, s + 2, 0.08),
                b: Some(det_vec(3 * n_embd, s + 3, 0.02)),
            },
            o_w: det_vec(n_embd * n_embd, s + 4, 0.08),
            o_b: Some(det_vec(n_embd, s + 5, 0.02)),
            ln2_w: vec![1.0; n_embd],
            ln2_b: Some(det_vec(n_embd, s + 6, 0.05)),
            ff_up_w: det_vec(n_ff * n_embd, s + 7, 0.08),
            ff_up_b: Some(det_vec(n_ff, s + 8, 0.02)),
            ff_gate_w: None,
            ff_gate_b: None,
            ff_down_w: det_vec(n_embd * n_ff, s + 9, 0.08),
            ff_down_b: Some(det_vec(n_embd, s + 10, 0.02)),
            deepstack,
        });
    }

    let pos_side = 6usize;
    VisionWeights {
        meta,
        use_rms_norm: false,
        n_wa_pattern: 0,
        patch_kernel: det_vec(n_embd * 3 * patch_size * patch_size, 1, 0.05),
        patch_bias: Some(det_vec(n_embd, 2, 0.02)),
        pos_embd: Some((det_vec(pos_side * pos_side * n_embd, 3, 0.05), pos_side)),
        pre_ln_w: Some(vec![1.0; n_embd]),
        pre_ln_b: Some(det_vec(n_embd, 4, 0.02)),
        layers,
        post_ln_w: Some(vec![1.0; n_embd]),
        post_ln_b: Some(det_vec(n_embd, 5, 0.02)),
        mm_0_w: det_vec(merge_dim * merge_dim, 6, 0.04),
        mm_0_b: Some(det_vec(merge_dim, 7, 0.02)),
        mm_1_w: det_vec(projection_dim * merge_dim, 8, 0.04),
        mm_1_b: Some(det_vec(projection_dim, 9, 0.02)),
    }
}

#[cfg(feature = "cuda")]
fn synthetic_qwen25_weights(n_layer: usize) -> VisionWeights {
    let n_embd = 64;
    let n_head = 4;
    let d_head = n_embd / n_head;
    let n_ff = 128;
    let projection_dim = 48;
    let patch_size = 14;
    let n_merge = 2;
    let merge_dim = n_embd * n_merge * n_merge;
    let unit = (patch_size * n_merge) as u64;

    let meta = VisionMetadata {
        arch: VisionArch::Qwen25Vl,
        n_embd,
        n_head,
        n_head_kv: n_head,
        d_head,
        n_ff,
        n_layer,
        projection_dim,
        patch_size,
        n_merge,
        image_size: 112,
        image_min_pixels: 4 * unit * unit,
        image_max_pixels: 256 * unit * unit,
        image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
        image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
        eps: 1e-6,
        rope_theta: 10_000.0,
        ffn_op: FfnOp::Silu,
    };

    let mut layers = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        let s = (il as u64 + 1) * 200;
        layers.push(VisionLayerWeights {
            ln1_w: vec![1.0; n_embd],
            ln1_b: None,
            qkv: VisionQkvWeights::Split {
                q_w: det_vec(n_embd * n_embd, s + 1, 0.08),
                q_b: Some(det_vec(n_embd, s + 2, 0.02)),
                k_w: det_vec(n_embd * n_embd, s + 3, 0.08),
                k_b: None,
                v_w: det_vec(n_embd * n_embd, s + 4, 0.08),
                v_b: Some(det_vec(n_embd, s + 5, 0.02)),
            },
            o_w: det_vec(n_embd * n_embd, s + 6, 0.08),
            o_b: None,
            ln2_w: vec![1.0; n_embd],
            ln2_b: None,
            ff_up_w: det_vec(n_ff * n_embd, s + 7, 0.08),
            ff_up_b: None,
            ff_gate_w: Some(det_vec(n_ff * n_embd, s + 8, 0.08)),
            ff_gate_b: None,
            ff_down_w: det_vec(n_embd * n_ff, s + 9, 0.08),
            ff_down_b: None,
            deepstack: None,
        });
    }

    VisionWeights {
        meta,
        use_rms_norm: true,
        n_wa_pattern: 2,
        patch_kernel: det_vec(n_embd * 3 * patch_size * patch_size, 11, 0.05),
        patch_bias: None,
        pos_embd: None,
        pre_ln_w: None,
        pre_ln_b: None,
        layers,
        post_ln_w: Some(vec![1.0; n_embd]),
        post_ln_b: None,
        mm_0_w: det_vec(merge_dim * merge_dim, 12, 0.04),
        mm_0_b: Some(det_vec(merge_dim, 13, 0.02)),
        mm_1_w: det_vec(projection_dim * merge_dim, 14, 0.04),
        mm_1_b: Some(det_vec(projection_dim, 15, 0.02)),
    }
}

#[test]
fn vision_weights_cpu_reference_roundtrip() {
    let weights = synthetic_qwen3_weights(2);
    let proj = VisionProjector::from_qwen_vl_weights(&weights).expect("build CPU projector");
    let extracted = proj.extract_qwen_vl_weights().expect("extract weights");
    assert_eq!(extracted.meta.n_embd, weights.meta.n_embd);
    assert_eq!(extracted.layers.len(), weights.layers.len());

    let img = synthetic_rgb(84, 56);
    let out = proj.encode_image(&img).expect("CPU encode");
    assert_eq!(out.embeddings.len(), out.n_tokens * out.n_embd);
    assert!(out.embeddings.iter().all(|v| v.is_finite()));
    assert_eq!(out.deepstack.len(), 1);
}

#[cfg(feature = "cuda")]
mod cuda_tests {
    use super::*;
    use palito::{
        Error,
        manager::GpuRuntime,
        slots::CancelFlag,
        vision::CudaVitEncoder,
    };
    use std::sync::Arc;
    use std::time::Instant;

    #[test]
    fn cuda_vit_parity_qwen3vl_fused_qkv_pos_embd_and_deepstack() {
        let weights = synthetic_qwen3_weights(3);
        let cpu_proj = VisionProjector::from_qwen_vl_weights(&weights).expect("CPU projector");
        let runtime = Arc::new(GpuRuntime::new(0, None).expect("init GpuRuntime"));
        let cuda_enc = CudaVitEncoder::new(runtime, &weights).expect("init CudaVitEncoder");

        // Non-aligned dimensions force smart_resize + bicubic resize on GPU & CPU.
        let img = synthetic_rgb(160, 96);
        let cpu_out = cpu_proj.encode_image(&img).expect("CPU encode");

        let cancel = CancelFlag::new();
        let cuda_out = cuda_enc
            .encode_image(&img, &cancel)
            .expect("CUDA encode_image");
        let cuda_rgb_vec = cuda_enc
            .encode_rgb(&img.rgb, img.width, img.height, &cancel)
            .expect("CUDA encode_rgb");

        assert_eq!(cuda_out.n_tokens, cpu_out.n_tokens);
        assert_eq!(cuda_out.n_embd, cpu_out.n_embd);
        assert_eq!(cuda_out.grid_w, cpu_out.grid_w);
        assert_eq!(cuda_out.grid_h, cpu_out.grid_h);
        assert_eq!(cuda_out.embeddings.len(), cpu_out.embeddings.len());
        assert_eq!(cuda_rgb_vec.len(), cpu_out.embeddings.len());

        let cos = cosine_similarity(&cuda_out.embeddings, &cpu_out.embeddings);
        assert!(
            cos >= 0.999,
            "Qwen3-VL CUDA vs CPU cosine similarity {cos:.6} < 0.999"
        );
        let cos_rgb = cosine_similarity(&cuda_rgb_vec, &cpu_out.embeddings);
        assert!(
            cos_rgb >= 0.999,
            "Qwen3-VL encode_rgb CUDA vs CPU cosine similarity {cos_rgb:.6} < 0.999"
        );

        assert_eq!(cuda_out.deepstack.len(), cpu_out.deepstack.len());
        for (i, (c_ds, r_ds)) in cuda_out
            .deepstack
            .iter()
            .zip(cpu_out.deepstack.iter())
            .enumerate()
        {
            let ds_cos = cosine_similarity(c_ds, r_ds);
            assert!(
                ds_cos >= 0.999,
                "deepstack[{i}] CUDA vs CPU cosine similarity {ds_cos:.6} < 0.999"
            );
        }
    }

    #[test]
    fn cuda_vit_parity_qwen25vl_split_qkv_rmsnorm_windowed_silu() {
        let weights = synthetic_qwen25_weights(4);
        let cpu_proj = VisionProjector::from_qwen_vl_weights(&weights).expect("CPU projector");
        let runtime = Arc::new(GpuRuntime::new(0, None).expect("init GpuRuntime"));
        let cuda_enc = CudaVitEncoder::new(runtime, &weights).expect("init CudaVitEncoder");

        // Exact factor-aligned dimensions (112 = 4 * 28) exercise direct normalize path + 4x4 windows.
        let img = synthetic_rgb(168, 140);
        let cpu_out = cpu_proj.encode_image(&img).expect("CPU encode");

        let cancel = CancelFlag::new();
        let cuda_vec = cuda_enc
            .encode_rgb(&img.rgb, img.width, img.height, &cancel)
            .expect("CUDA encode_rgb");

        assert_eq!(cuda_vec.len(), cpu_out.embeddings.len());
        let cos = cosine_similarity(&cuda_vec, &cpu_out.embeddings);
        assert!(
            cos >= 0.999,
            "Qwen2.5-VL CUDA vs CPU cosine similarity {cos:.6} < 0.999"
        );
    }

    #[test]
    fn cuda_vit_cancel_flag_aborts_cleanly_without_stream_errors() {
        let weights = synthetic_qwen3_weights(8);
        let runtime = Arc::new(GpuRuntime::new(0, None).expect("init GpuRuntime"));
        let cuda_enc = CudaVitEncoder::new(runtime, &weights).expect("init CudaVitEncoder");
        let img = synthetic_rgb(112, 112);

        // 1. Pre-cancelled flag aborts immediately.
        let pre_cancel = CancelFlag::new();
        pre_cancel.cancel();
        let err = cuda_enc
            .encode_rgb(&img.rgb, img.width, img.height, &pre_cancel)
            .expect_err("expected cancellation error");
        assert!(matches!(err, Error::Cancelled), "got {err:?}");

        // 2. Mid-encode CancelFlag flip between transformer blocks aborts before remaining blocks.
        let mid_cancel = CancelFlag::new();
        let mut seen_blocks = 0usize;
        let err = cuda_enc
            .encode_image_with_block_hook(&img, &mid_cancel, |il| {
                seen_blocks += 1;
                if il == 2 {
                    mid_cancel.cancel();
                }
            })
            .expect_err("expected mid-block cancellation error");
        assert!(matches!(err, Error::Cancelled), "got {err:?}");
        assert_eq!(
            seen_blocks, 3,
            "expected abort immediately at block 2 (3 hook calls), saw {seen_blocks}"
        );

        // 3. Subsequent uncancelled encode on the same encoder/stream succeeds cleanly.
        let fresh = CancelFlag::new();
        let ok_out = cuda_enc
            .encode_rgb(&img.rgb, img.width, img.height, &fresh)
            .expect("encode after cancel must succeed without stream errors");
        assert!(!ok_out.is_empty());
        assert!(ok_out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn cuda_vit_720p_encode_latency() {
        // Realistic Qwen3-VL ViT dimensions for 720p latency verification (<35 ms target on RTX 5090).
        let n_embd = 1152;
        let n_head = 16;
        let d_head = n_embd / n_head;
        let n_ff = 4304;
        let n_layer = 27;
        let projection_dim = 2048;
        let patch_size = 14;
        let n_merge = 2;
        let merge_dim = n_embd * n_merge * n_merge;
        let unit = (patch_size * n_merge) as u64;

        let meta = VisionMetadata {
            arch: VisionArch::Qwen3Vl,
            n_embd,
            n_head,
            n_head_kv: n_head,
            d_head,
            n_ff,
            n_layer,
            projection_dim,
            patch_size,
            n_merge,
            image_size: 384,
            image_min_pixels: 8 * unit * unit,
            image_max_pixels: 4096 * unit * unit,
            image_mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            image_std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
            eps: 1e-6,
            rope_theta: 10_000.0,
            ffn_op: FfnOp::Gelu,
        };

        let qkv_w = tiled_det_vec(3 * n_embd * n_embd, 100, 0.02);
        let qkv_b = tiled_det_vec(3 * n_embd, 101, 0.01);
        let o_w = tiled_det_vec(n_embd * n_embd, 102, 0.02);
        let o_b = tiled_det_vec(n_embd, 103, 0.01);
        let ff_up_w = tiled_det_vec(n_ff * n_embd, 104, 0.02);
        let ff_up_b = tiled_det_vec(n_ff, 105, 0.01);
        let ff_down_w = tiled_det_vec(n_embd * n_ff, 106, 0.02);
        let ff_down_b = tiled_det_vec(n_embd, 107, 0.01);
        let ln_w = vec![1.0f32; n_embd];
        let ln_b = vec![0.0f32; n_embd];

        let layers = (0..n_layer)
            .map(|_| VisionLayerWeights {
                ln1_w: ln_w.clone(),
                ln1_b: Some(ln_b.clone()),
                qkv: VisionQkvWeights::Fused {
                    w: qkv_w.clone(),
                    b: Some(qkv_b.clone()),
                },
                o_w: o_w.clone(),
                o_b: Some(o_b.clone()),
                ln2_w: ln_w.clone(),
                ln2_b: Some(ln_b.clone()),
                ff_up_w: ff_up_w.clone(),
                ff_up_b: Some(ff_up_b.clone()),
                ff_gate_w: None,
                ff_gate_b: None,
                ff_down_w: ff_down_w.clone(),
                ff_down_b: Some(ff_down_b.clone()),
                deepstack: None,
            })
            .collect();

        let weights = VisionWeights {
            meta,
            use_rms_norm: false,
            n_wa_pattern: 0,
            patch_kernel: tiled_det_vec(n_embd * 3 * patch_size * patch_size, 1, 0.02),
            patch_bias: Some(vec![0.0; n_embd]),
            pos_embd: Some((tiled_det_vec(24 * 24 * n_embd, 2, 0.02), 24)),
            pre_ln_w: None,
            pre_ln_b: None,
            layers,
            post_ln_w: Some(ln_w),
            post_ln_b: Some(ln_b),
            mm_0_w: tiled_det_vec(merge_dim * merge_dim, 3, 0.01),
            mm_0_b: Some(vec![0.0; merge_dim]),
            mm_1_w: tiled_det_vec(projection_dim * merge_dim, 4, 0.01),
            mm_1_b: Some(vec![0.0; projection_dim]),
        };

        let runtime = Arc::new(GpuRuntime::new(0, None).expect("init GpuRuntime"));
        let cuda_enc = CudaVitEncoder::new(runtime, &weights).expect("init CudaVitEncoder");
        let img = synthetic_rgb(1280, 720);
        let cancel = CancelFlag::new();

        // Warmup
        let _ = cuda_enc
            .encode_rgb(&img.rgb, img.width, img.height, &cancel)
            .expect("warmup encode");

        let t0 = Instant::now();
        let out = cuda_enc
            .encode_rgb(&img.rgb, img.width, img.height, &cancel)
            .expect("720p encode");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "CUDA ViT 720p (1280x720, 27 layers, n_embd=1152) encode latency: {elapsed_ms:.2} ms ({} floats)",
            out.len()
        );
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(
            elapsed_ms < 150.0,
            "720p encode latency {elapsed_ms:.2} ms exceeded 150 ms budget"
        );
    }
}
