//! End-to-end public-API integration suite for the `.palito v2` (`PLT2`) Tier 1 -> Tier 3 roadmap:
//! - Tier 1: `PALITO2\0` container, `NvFp4Blk16`, `RouterFp16`, `LmHeadTwoStage`,
//!   `HostIsaCache::optimize_palito_file` (`AVX2` `T-MAC` `vpshufb` + `Block-TEAL`), and `PagedKvArena`.
//! - Tier 2: `EbMtpController` (`E_max = 24`), `8P` `AVX-VNNI` `VnniColdExpertPool`,
//!   `SplitMoeLayerRuntime`, and `ZeroCopyPagedKvPool`.
//! - Tier 3: `CudaPlt2Runtime` (`3:1 GatedDeltaNet` L2-resident `BF16` + `PagedK4V4` +
//!   `SharedPlusSparseMoe` + `CudaGraph` replay + `DeltaStateCheckpointer` dual prefix restore +
//!   `CudaEngramMemory` async PCIe 5.0 DDR5 N-gram conditional lookup).

use palito::{
    cpu::{
        tmac::{BlockTealMode, HostIsaCache, HybridCpuDispatcher},
        vnni_moe::{VnniColdExpertPool, VnniExpertWeights},
    },
    nvfp4::{LmHeadTwoStageHost, NvFp4TensorHost, RouterFp16Host, calibrate_block_teal_thresholds},
    plt1::{
        Codec, PLT2_VERSION, Plt1Index, Plt1Writer, TensorDesc, is_plt1_file, is_plt2_file,
        tensor_flags,
    },
    plt2::{
        ChannelPermutationSet, EngramTableDesc, FastMtpHeadDesc, FfnKind, LayerChannelPerm,
        LayerGraphIr, Plt2Sections, apply_swiglu_channel_perm, compute_swiglu_channel_perm,
        recommend_plt2_plan,
    },
    speculative::{DEFAULT_MOE_EXPERT_BUDGET, SpecTree, TokenExpertCache, mask384_from_u128},
};
use std::{fs::File, io::BufWriter, path::PathBuf};

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u64 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-12)
}

#[test]
fn tier1_to_tier2_container_host_isa_cache_vnni_and_eb_mtp_pipeline() {
    let tmp_dir = std::env::temp_dir().join(format!("palito-plt2-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let isa_dir = tmp_dir.join("isa-cache");
    unsafe {
        std::env::set_var("PALITO_ISA_CACHE_DIR", &isa_dir);
    }

    // 1. Adaptive planner check for RTX 5090 (32 GiB).
    let plan = recommend_plt2_plan(30_530_000_000, 128, 4, 32 * 1024 * 1024 * 1024);
    assert_eq!(plan.attn_codec, Codec::NvFp4Blk16);
    assert!(plan.avoid_absorbed_mla);

    // 2. Lossless channel-sorted SwiGLU + NVFP4 + RouterFp16 + LmHeadTwoStage -> PALITO2\0 file.
    let d_model = 256usize;
    let inter_k = 128usize;
    let vocab = 512usize;
    let mut wg = det_vec(inter_k * d_model, 11, 0.15);
    let mut wu = det_vec(inter_k * d_model, 22, 0.15);
    let mut wd = det_vec(d_model * inter_k, 33, 0.15);
    for k in 96..inter_k {
        for d in 0..d_model {
            wg[k * d_model + d] *= 4.0;
            wu[k * d_model + d] *= 4.0;
            wd[d * inter_k + k] *= 4.0;
        }
    }
    let perm = compute_swiglu_channel_perm(&wg, &wu, &wd, d_model, inter_k).unwrap();
    apply_swiglu_channel_perm(&mut wg, &mut wu, &mut wd, d_model, inter_k, &perm).unwrap();

    let x_act = det_vec(d_model, 44, 0.8);
    let silu = |v: f32| v / (1.0 + (-v).exp());
    let h_swiglu: Vec<f32> = (0..inter_k)
        .map(|k| {
            let g: f32 = (0..d_model).map(|d| wg[k * d_model + d] * x_act[d]).sum();
            let u: f32 = (0..d_model).map(|d| wu[k * d_model + d] * x_act[d]).sum();
            silu(g) * u
        })
        .collect();
    let teal_t = calibrate_block_teal_thresholds(&h_swiglu, inter_k);
    let wd_nvfp4 = NvFp4TensorHost::quantize(&wd, d_model, inter_k).unwrap();
    let router = RouterFp16Host::quantize(&det_vec(16 * d_model, 55, 0.1), 16, d_model).unwrap();
    let lm_head = LmHeadTwoStageHost::quantize(&det_vec(vocab * d_model, 66, 0.1), vocab, d_model).unwrap();

    let ir = LayerGraphIr::hybrid_deltanet_moe(
        4,
        4,
        8,
        2,
        32,
        32,
        8,
        4,
        32,
        FfnKind::SharedPlusSparseMoe {
            n_shared_experts: 1,
            shared_inter_dim: inter_k as u32,
            n_routed_experts: 16,
            top_k: 8,
            routed_inter_dim: inter_k as u32,
        },
        Codec::NvFp4Blk16,
    );
    let engram_desc = EngramTableDesc {
        ngram_order: 3,
        n_heads: 4,
        num_buckets: 1024,
        head_dim: 64,
        inject_layers: vec![1],
        gate_scale: 0.5,
        table_tensor_name: "engram.weight".into(),
    };
    let mtp_desc = FastMtpHeadDesc {
        num_draft_steps: 3,
        hidden_dim: d_model as u32,
        shared_kv_layer: 3,
        expert_union_budget: DEFAULT_MOE_EXPERT_BUDGET,
        proj_prefix: "mtp".into(),
    };

    let plt2_path: PathBuf = tmp_dir.join("model.palito");
    {
        let hdr = Plt2Sections::new_v2_header(
            1200,
            Plt2Sections::default_v2_flags(true, true, true),
            4,
            d_model as u32,
            inter_k as u32,
            vocab as u32,
        );
        let mut writer = Plt1Writer::new(hdr);
        Plt2Sections::write_layer_graph(&mut writer, &ir).unwrap();
        Plt2Sections::write_engram_desc(&mut writer, &engram_desc).unwrap();
        Plt2Sections::write_fast_mtp_desc(&mut writer, &mtp_desc).unwrap();
        Plt2Sections::write_channel_perms(
            &mut writer,
            &ChannelPermutationSet {
                block_k: 16,
                layers: vec![LayerChannelPerm {
                    layer_idx: 0,
                    perm: perm.clone(),
                }],
            },
        )
        .unwrap();
        writer.add_tensor(
            TensorDesc {
                name: "blk.0.ffn_down.weight".into(),
                rows: d_model as u32,
                cols: inter_k as u32,
                codec: Codec::NvFp4Blk16,
                flags: tensor_flags::CHANNEL_SORTED_K,
                pair_bits: 4,
                lut_bits: 0,
                scale: wd_nvfp4.global_scale,
                teal_thresholds: teal_t,
                data_offset: 0,
                data_size: 0,
                lut_offset: 0,
            },
            wd_nvfp4.to_bytes(),
            None,
        );
        writer.add_tensor(
            TensorDesc {
                name: "blk.0.router.weight".into(),
                rows: 16,
                cols: d_model as u32,
                codec: Codec::RouterFp16,
                flags: 0,
                pair_bits: 16,
                lut_bits: 0,
                scale: 1.0,
                teal_thresholds: [0.0; 4],
                data_offset: 0,
                data_size: 0,
                lut_offset: 0,
            },
            router.to_bytes(),
            None,
        );
        writer.add_tensor(
            TensorDesc {
                name: "output.weight".into(),
                rows: vocab as u32,
                cols: d_model as u32,
                codec: Codec::LmHeadTwoStage,
                flags: 0,
                pair_bits: 4,
                lut_bits: 0,
                scale: 1.0,
                teal_thresholds: [0.0; 4],
                data_offset: 0,
                data_size: 0,
                lut_offset: 0,
            },
            lm_head.to_bytes(),
            None,
        );
        let mut bw = BufWriter::new(File::create(&plt2_path).unwrap());
        writer.write_to(&mut bw).unwrap();
    }

    assert!(is_plt1_file(&plt2_path));
    assert!(is_plt2_file(&plt2_path));
    let mut rf = File::open(&plt2_path).unwrap();
    let idx = Plt1Index::read_from(&mut rf).unwrap();
    assert_eq!(idx.header.version, PLT2_VERSION);
    assert_eq!(Plt2Sections::read_layer_graph(&idx, &mut rf).unwrap().unwrap(), ir);

    // 3. `palito pull --optimize-host` path: transcode NVFP4 -> host AVX2 T-MAC slabs & run Block-TEAL!
    let cached_n = HostIsaCache::optimize_palito_file(&plt2_path, Some("sha-e2e-test"), 3).unwrap();
    assert_eq!(cached_n, 1);
    let tmac_down = HostIsaCache::load_tensor("sha-e2e-test", "blk.0.ffn_down.weight", 3).unwrap();
    let mut y_tmac = vec![0.0f32; d_model];
    let stats = tmac_down
        .gemv_with_mode(
            &h_swiglu,
            &mut y_tmac,
            BlockTealMode::from_level(Some(1)),
            HybridCpuDispatcher::global(),
        )
        .unwrap();
    assert!(stats.active_slabs < stats.total_slabs);
    let y_ref: Vec<f32> = (0..d_model)
        .map(|r| (0..inter_k).map(|k| wd[r * inter_k + k] * h_swiglu[k]).sum())
        .collect();
    assert!(cosine(&y_tmac, &y_ref) > 0.985);

    // 4. `8P`-pinned `AVX-VNNI` Cold Expert Pool parity check.
    let exp0 = VnniExpertWeights::quantize(&wg, &wu, &wd, d_model, inter_k).unwrap();
    let pool = VnniColdExpertPool::new(vec![exp0], d_model, inter_k).unwrap();
    let mut y_vnni = vec![0.0f32; d_model];
    pool.forward_routed(&x_act, &[(0, 1.0)], &mut y_vnni).unwrap();
    assert!(cosine(&y_vnni, &y_ref) > 0.995);

    // 5. `EB-MTP` (`E_max = 24`) tree pruning & TokenExpertCache check.
    let mut tok_cache = TokenExpertCache::new(8);
    tok_cache.observe(10, mask384_from_u128(0x00FF)); // experts 0..8
    tok_cache.observe(11, mask384_from_u128(0x03FC)); // experts 2..10 (union 10 <= 12)
    tok_cache.observe(12, mask384_from_u128(0xFF00_0000_0000)); // experts 40..48 (+8 -> 18 > 12)
    let raw_tree = SpecTree::from_nodes(&[(10, -1), (11, 0), (12, 0)]);
    let masks = tok_cache.predict_tree_masks(&raw_tree);
    let (pruned, kept) = raw_tree.prune_expert_budget(&masks, Some(&[1.0, 0.9, 0.5]), 12);
    assert_eq!(kept, vec![0, 1]);
    assert_eq!(pruned.tokens, vec![10, 11]);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[cfg(feature = "cuda")]
#[test]
fn tier3_rtx5090_hybrid_deltanet_paged_k4v4_engram_and_graph_e2e() {
    use half::f16;
    use palito::{
        cuda::{
            engram::{ EngramHostBundle, EngramInjectWeightsHost },
            plt2_runtime::{
                CudaPlt2Runtime, GatedDeltaNetWeightsHost, GqaWeightsHost, Plt2FfnWeightsHost,
                Plt2LayerWeightsHost, Plt2ModelHost, Plt2RuntimeConfig, Plt2SeqMixerWeightsHost,
            },
        },
        nvfp4::NvFp4MoeTensorHost,
        plt2::KvQuantPolicy,
    };

    let d_model = 128usize;
    let inter_dim = 128usize;
    let vocab = 256usize;
    let n_experts = 8usize;
    let top_k = 2usize;

    let mut ir = LayerGraphIr::hybrid_deltanet_moe(
        4,
        4,
        4,
        2,
        64,
        64,
        4,
        2,
        64,
        FfnKind::SharedPlusSparseMoe {
            n_shared_experts: 1,
            shared_inter_dim: inter_dim as u32,
            n_routed_experts: n_experts as u32,
            top_k: top_k as u32,
            routed_inter_dim: inter_dim as u32,
        },
        Codec::NvFp4Blk16,
    );
    ir.state_checkpoint_stride = 64;
    // Ensure layer 3 uses PagedK4V4TokHadamard.
    ir.layers[3].kv_policy = KvQuantPolicy::PagedK4V4TokHadamard;

    let make_ffn = |seed: u64| -> Plt2FfnWeightsHost {
        Plt2FfnWeightsHost::SharedPlusSparseMoe {
            shared_gate: NvFp4TensorHost::quantize(&det_vec(inter_dim * d_model, seed + 1, 0.08), inter_dim, d_model).unwrap(),
            shared_up: NvFp4TensorHost::quantize(&det_vec(inter_dim * d_model, seed + 2, 0.08), inter_dim, d_model).unwrap(),
            shared_down: NvFp4TensorHost::quantize(&det_vec(d_model * inter_dim, seed + 3, 0.08), d_model, inter_dim).unwrap(),
            shared_expert_gate_f16: Some(vec![f16::from_f32(0.1).to_bits(); d_model]),
            router: RouterFp16Host::quantize(&det_vec(8 * d_model, seed + 4, 0.1), 8, d_model).unwrap(),
            routed_gate: NvFp4MoeTensorHost::quantize(&det_vec(n_experts * inter_dim * d_model, seed + 5, 0.08), n_experts, inter_dim, d_model).unwrap(),
            routed_up: NvFp4MoeTensorHost::quantize(&det_vec(n_experts * inter_dim * d_model, seed + 6, 0.08), n_experts, inter_dim, d_model).unwrap(),
            routed_down: NvFp4MoeTensorHost::quantize(&det_vec(n_experts * d_model * inter_dim, seed + 7, 0.08), n_experts, d_model, inter_dim).unwrap(),
        }
    };

    // GatedDeltaNet: n_qk_heads=2, n_v_heads=4, state_dim=64 -> qkv_channels = (2 + 2 + 4)*64 = 512, z = 4*64 = 256.
    let qkv_ch = (2 + 2 + 4) * 64;
    let z_dim = 4 * 64;
    let make_delta = |seed: u64| -> Plt2SeqMixerWeightsHost {
        let ab_f32 = det_vec(2 * 4 * d_model, seed + 12, 0.05);
        Plt2SeqMixerWeightsHost::GatedDeltaNet(GatedDeltaNetWeightsHost {
            w_qkv: NvFp4TensorHost::quantize(&det_vec(qkv_ch * d_model, seed + 10, 0.08), qkv_ch, d_model).unwrap(),
            w_z: NvFp4TensorHost::quantize(&det_vec(z_dim * d_model, seed + 11, 0.08), z_dim, d_model).unwrap(),
            w_ab_f16: ab_f32.into_iter().map(|v| f16::from_f32(v).to_bits()).collect(),
            dt_bias: vec![0.1f32; 4],
            a_decay: vec![-0.5f32; 4],
            conv_weight: det_vec(qkv_ch * 4, seed + 13, 0.1),
            ssm_norm: vec![1.0f32; 64],
            w_out: NvFp4TensorHost::quantize(&det_vec(d_model * z_dim, seed + 14, 0.08), d_model, z_dim).unwrap(),
        })
    };

    let gqa_layer = Plt2SeqMixerWeightsHost::Gqa(GqaWeightsHost {
        w_q: NvFp4TensorHost::quantize(&det_vec(256 * d_model, 400, 0.08), 256, d_model).unwrap(),
        w_k: NvFp4TensorHost::quantize(&det_vec(128 * d_model, 401, 0.08), 128, d_model).unwrap(),
        w_v: NvFp4TensorHost::quantize(&det_vec(128 * d_model, 402, 0.08), 128, d_model).unwrap(),
        w_o: NvFp4TensorHost::quantize(&det_vec(d_model * 256, 403, 0.08), d_model, 256).unwrap(),
        q_norm: Some(vec![1.0f32; 64]),
        k_norm: Some(vec![1.0f32; 64]),
    });

    let layers = vec![
        Plt2LayerWeightsHost {
            input_norm: vec![1.0f32; d_model],
            seq_mixer: make_delta(100),
            post_attn_norm: vec![1.0f32; d_model],
            ffn: make_ffn(150),
        },
        Plt2LayerWeightsHost {
            input_norm: vec![1.0f32; d_model],
            seq_mixer: make_delta(200),
            post_attn_norm: vec![1.0f32; d_model],
            ffn: make_ffn(250),
        },
        Plt2LayerWeightsHost {
            input_norm: vec![1.0f32; d_model],
            seq_mixer: make_delta(300),
            post_attn_norm: vec![1.0f32; d_model],
            ffn: make_ffn(350),
        },
        Plt2LayerWeightsHost {
            input_norm: vec![1.0f32; d_model],
            seq_mixer: gqa_layer,
            post_attn_norm: vec![1.0f32; d_model],
            ffn: make_ffn(450),
        },
    ];

    let engram_desc = EngramTableDesc {
        ngram_order: 3,
        n_heads: 2,
        num_buckets: 256,
        head_dim: 32,
        inject_layers: vec![1],
        gate_scale: 0.25,
        table_tensor_name: "engram.table".into(),
    };
    let engram_dim = 64usize;
    let table_f16: Vec<u16> = det_vec(256 * engram_dim, 900, 0.1)
        .into_iter()
        .map(|v| f16::from_f32(v).to_bits())
        .collect();
    let inj_w = EngramInjectWeightsHost::from_f32(
        1,
        d_model,
        engram_dim,
        1,
        1e-6,
        vec![1.0f32; d_model],
        &det_vec(d_model, 901, 0.1),
        &det_vec(d_model * engram_dim, 902, 0.08),
    )
    .unwrap();
    let engram = EngramHostBundle::new(engram_desc, d_model, table_f16, vec![inj_w]).unwrap();

    let emb_f16: Vec<u16> = det_vec(vocab * d_model, 777, 0.1)
        .into_iter()
        .map(|v| f16::from_f32(v).to_bits())
        .collect();
    let model = Plt2ModelHost {
        ir,
        d_model,
        vocab_size: vocab,
        rms_eps: 1e-6,
        rope_theta: 10_000.0,
        token_embd_f16: emb_f16,
        layers,
        final_norm: vec![1.0f32; d_model],
        lm_head: LmHeadTwoStageHost::quantize(&det_vec(vocab * d_model, 888, 0.08), vocab, d_model).unwrap(),
        engram: Some(engram),
    };

    let cfg = Plt2RuntimeConfig {
        max_seq_len: 512,
        max_batch_tokens: 64,
        max_kv_pages: 64,
        kv_splits: 4,
        lm_head_shortlist_k: 64,
        teal_threshold: 0.0,
        max_delta_checkpoints: 8,
        checkpoint_stride_override: Some(64),
    };

    let mut rt = CudaPlt2Runtime::open_on_device(0, model, cfg, None).unwrap();

    // 1. Prefill 128 tokens (creates 2 dual checkpoints at 64 & 128).
    let prompt_a: Vec<i32> = (0..128).map(|i| (i * 3 + 7) % vocab as i32).collect();
    let _logits_prefill = rt.prefill(&prompt_a).unwrap();
    assert_eq!(rt.current_seq_len(), 128);
    assert!(rt.checkpointer().cached_checkpoints() >= 1);

    // 2. Compare eager decode vs dual-checkpoint restore + captured CudaGraph replay bit-for-bit!
    let logits_eager = rt.step_decode(42, 128).unwrap();
    // `restore_prefix` always leaves at least one prompt token unrestored (the engine must
    // evaluate it to get logits), so ask for `prompt_a + [42]`: the 128 cached tokens come
    // back from the checkpoint and token 42 is the one replayed below.
    let mut prompt_b = prompt_a.clone();
    prompt_b.push(42);
    let restored = rt.restore_prefix(&prompt_b).unwrap();
    assert_eq!(restored, 128);
    assert_eq!(rt.current_seq_len(), 128);
    rt.capture_decode_graph().unwrap();
    assert!(rt.has_decode_graph());
    let logits_graph = rt.replay_decode_step(42, 128).unwrap();
    assert_eq!(logits_eager.len(), vocab);
    for (i, (&a, &b)) in logits_eager.iter().zip(&logits_graph).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "logit {i} diverged: {a} vs {b}");
    }
}
