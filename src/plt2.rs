//! `.palito v2` (`PLT2` / `PALITO2\0`) typed operator-graph container, adaptive
//! codec planner, lossless SwiGLU channel-magnitude permutation (`P`), `FastMTP`
//! self-drafting descriptor, and deterministic `Engram` DDR5 N-gram lookup schema.

use crate::{
    Error, Result,
    plt1::{
        Codec, PLT2_VERSION, Plt1Header, Plt1Index, Plt1Writer, SectionKind, flags,
    },
};
use serde::{Deserialize, Serialize};
use std::io::{Read, Seek, SeekFrom};

/// Sequence-mixing operator for a `PLT2` transformer/hybrid layer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeqMixerKind {
    /// Standard or Grouped-Query Softmax Attention (`H_q` query heads, `H_kv` KV heads).
    GqaSoftmax {
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        qk_norm: bool,
    },
    /// Linear-time Gated DeltaNet recurrent state mixer (`Qwen3.5` / `Qwen3-Next` 3:1 hybrid).
    GatedDeltaNet {
        n_v_heads: u32,
        n_qk_heads: u32,
        state_dim: u32,
        conv_kernel: u32,
    },
    /// DeepSeek-style Multi-Head Latent Attention (compressed latent `d_c` + decoupled RoPE `d_r`).
    AbsorbedMla {
        n_q_heads: u32,
        kv_lora_rank: u32,
        qk_rope_dim: u32,
        qk_nope_dim: u32,
        v_head_dim: u32,
    },
    /// Sliding-window Softmax Attention (`window_tokens` cap).
    SlidingWindowGqa {
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        window_tokens: u32,
        qk_norm: bool,
    },
}

/// Feed-forward / conditional-compute block for a `PLT2` layer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FfnKind {
    DenseSwiGlu {
        intermediate_dim: u32,
    },
    SparseMoe {
        n_experts: u32,
        top_k: u32,
        expert_inter_dim: u32,
    },
    SharedPlusSparseMoe {
        n_shared_experts: u32,
        shared_inter_dim: u32,
        n_routed_experts: u32,
        top_k: u32,
        routed_inter_dim: u32,
    },
}

/// Runtime KV/recurrent state storage policy in `DualStateArena`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvQuantPolicy {
    ContiguousF16,
    /// 16-token paged blocks with inline warp `FWHT-128` key rotation + K4/V4 + 64-tok FP16 hot tail.
    PagedK4V4TokHadamard,
    /// 16-token paged blocks with inline warp `FWHT-128` key rotation + FP8 E4M3.
    PagedFp8E4M3Hadamard,
    /// L2-resident `BF16` `[H_v, d_k, d_v]` recurrent state + 4,096-token async DDR5 checkpoints.
    RecurrentBf16State,
}

/// Physical memory placement tier for weights and state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryTier {
    Gddr7Pinned,
    Ddr5PinnedZeroCopy,
    Ddr5CpuAvx2Native,
    /// Pins hot experts + attention in GDDR7 while co-executing cold experts on `8P` DDR5.
    AdaptiveSplit {
        hot_experts_gpu: u32,
    },
}

/// Typed operator-graph descriptor for one `PLT2` model layer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerDescriptor {
    pub layer_idx: u32,
    pub seq_mixer: SeqMixerKind,
    pub ffn: FfnKind,
    pub kv_policy: KvQuantPolicy,
    pub memory_tier: MemoryTier,
    pub attn_codec: Codec,
    pub ffn_codec: Codec,
    pub block_teal_k16: bool,
}

/// Complete per-layer operator graph stored in `SectionKind::LayerGraphIr`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerGraphIr {
    pub arch_family: String,
    pub state_checkpoint_stride: u32,
    pub layers: Vec<LayerDescriptor>,
}

impl LayerGraphIr {
    /// Builds a Horizon 1 zero-retraining `LayerGraphIr` for a uniform GQA + Sparse-MoE
    /// model (e.g. `Qwen3-30B-A3B`: 48L, `32Q/4KV`, `d_h=128`, `128E` top-8).
    pub fn uniform_gqa_moe(
        n_layers: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_experts: u32,
        top_k: u32,
        expert_inter_dim: u32,
        attn_codec: Codec,
        ffn_codec: Codec,
        memory_tier: MemoryTier,
    ) -> Self {
        let layers = (0..n_layers)
            .map(|layer_idx| LayerDescriptor {
                layer_idx,
                seq_mixer: SeqMixerKind::GqaSoftmax {
                    n_q_heads,
                    n_kv_heads,
                    head_dim,
                    rotary_dim: head_dim,
                    qk_norm: true,
                },
                ffn: FfnKind::SparseMoe {
                    n_experts,
                    top_k,
                    expert_inter_dim,
                },
                kv_policy: KvQuantPolicy::PagedK4V4TokHadamard,
                memory_tier,
                attn_codec,
                ffn_codec,
                block_teal_k16: true,
            })
            .collect();
        Self {
            arch_family: "qwen3moe-plt2".into(),
            state_checkpoint_stride: 0,
            layers,
        }
    }

    /// Builds a Horizon 2 `3:1` Hybrid (`GatedDeltaNet` + `GqaSoftmax`) operator graph
    /// (`Qwen3.5-35B-A3B` / `Qwen3-Next` topology: 3 recurrent layers per 1 full softmax layer).
    pub fn hybrid_deltanet_moe(
        n_layers: u32,
        full_attn_interval: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        attn_head_dim: u32,
        rotary_dim: u32,
        n_v_heads: u32,
        n_qk_heads: u32,
        state_dim: u32,
        ffn: FfnKind,
        codec: Codec,
    ) -> Self {
        let interval = full_attn_interval.max(1);
        let layers = (0..n_layers)
            .map(|layer_idx| {
                let is_full_attn = (layer_idx + 1) % interval == 0;
                if is_full_attn {
                    LayerDescriptor {
                        layer_idx,
                        seq_mixer: SeqMixerKind::GqaSoftmax {
                            n_q_heads,
                            n_kv_heads,
                            head_dim: attn_head_dim,
                            rotary_dim,
                            qk_norm: true,
                        },
                        ffn: ffn.clone(),
                        kv_policy: KvQuantPolicy::PagedK4V4TokHadamard,
                        memory_tier: MemoryTier::Gddr7Pinned,
                        attn_codec: codec,
                        ffn_codec: codec,
                        block_teal_k16: true,
                    }
                } else {
                    LayerDescriptor {
                        layer_idx,
                        seq_mixer: SeqMixerKind::GatedDeltaNet {
                            n_v_heads,
                            n_qk_heads,
                            state_dim,
                            conv_kernel: 4,
                        },
                        ffn: ffn.clone(),
                        kv_policy: KvQuantPolicy::RecurrentBf16State,
                        memory_tier: MemoryTier::Gddr7Pinned,
                        attn_codec: codec,
                        ffn_codec: codec,
                        block_teal_k16: true,
                    }
                }
            })
            .collect();
        Self {
            arch_family: "qwen35-hybrid-plt2".into(),
            state_checkpoint_stride: 4096,
            layers,
        }
    }

    pub fn count_recurrent_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| matches!(l.seq_mixer, SeqMixerKind::GatedDeltaNet { .. }))
            .count()
    }

    pub fn count_softmax_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| {
                matches!(
                    l.seq_mixer,
                    SeqMixerKind::GqaSoftmax { .. }
                        | SeqMixerKind::AbsorbedMla { .. }
                        | SeqMixerKind::SlidingWindowGqa { .. }
                )
            })
            .count()
    }
}

/// Metadata for a deterministic token-ID N-gram conditional memory table (`SectionKind::EngramTable`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EngramTableDesc {
    pub ngram_order: u32,
    pub n_heads: u32,
    pub num_buckets: u32,
    pub head_dim: u32,
    pub inject_layers: Vec<u32>,
    pub gate_scale: f32,
    pub table_tensor_name: String,
}

impl EngramTableDesc {
    /// Deterministic O(1) rolling multiplicative N-gram bucket hash known at `t = 0`
    /// from input token IDs before Layer 0 executes on the GPU.
    #[inline]
    pub fn bucket_for_tokens(&self, recent_tokens: &[u32], head_idx: u32) -> u32 {
        const P1: u64 = 0x9E37_79B9_7F4A_7C15;
        const P2: u64 = 0xBF58_476D_1CE4_E5B9;
        const P3: u64 = 0x94D0_49BB_1331_11EB;
        let order = (self.ngram_order as usize).max(1);
        let start = recent_tokens.len().saturating_sub(order);
        let mut h = (head_idx as u64).wrapping_add(1).wrapping_mul(P3);
        for &tok in &recent_tokens[start..] {
            h = h.rotate_left(13) ^ (u64::from(tok).wrapping_add(1).wrapping_mul(P1));
            h = h.wrapping_mul(P2);
        }
        h ^= h >> 32;
        (h % u64::from(self.num_buckets.max(1))) as u32
    }
}

/// Metadata for a shared-KV Multi-Token Prediction head (`SectionKind::FastMtpHead`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastMtpHeadDesc {
    pub num_draft_steps: u32,
    pub hidden_dim: u32,
    pub shared_kv_layer: u32,
    pub expert_union_budget: u32,
    pub proj_prefix: String,
}

/// Offline SwiGLU intermediate channel permutations (`perm_k` per layer/expert)
/// stored in `SectionKind::ChannelPermutations`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelPermutationSet {
    pub block_k: u32,
    pub layers: Vec<LayerChannelPerm>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerChannelPerm {
    pub layer_idx: u32,
    /// Permutation indices `perm[new_k] = old_k` in descending activation-importance order.
    pub perm: Vec<u16>,
}

/// Computes the descending channel importance permutation `perm[new_k] = old_k`
/// for SwiGLU (`h_k = SiLU(gate_k) * up_k`) from column L2 norms of `W_down`
/// weighted by row L2 norms of `W_gate` and `W_up`.
///
/// Applying `P` to rows of `W_gate` and `W_up` (`[inter_k, d_model]`) and columns
/// of `W_down` (`[d_model, inter_k]`) is mathematically **100% lossless** at 0%
/// sparsity (`(W_down P)(P^T h) == W_down h`) while clustering cold channels into
/// contiguous `K_BLK = 16` blocks for `Block-TEAL` skipping.
pub fn compute_swiglu_channel_perm(
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    d_model: usize,
    inter_k: usize,
) -> Result<Vec<u16>> {
    if inter_k > u16::MAX as usize + 1 {
        return Err(Error::Invalid(format!(
            "inter_k {inter_k} exceeds u16 permutation index limit"
        )));
    }
    if w_gate.len() != inter_k * d_model
        || w_up.len() != inter_k * d_model
        || w_down.len() != d_model * inter_k
    {
        return Err(Error::Invalid("SwiGLU matrix shape mismatch in compute_swiglu_channel_perm".into()));
    }

    let mut scores = vec![0.0f64; inter_k];
    for k in 0..inter_k {
        let g_row = &w_gate[k * d_model..(k + 1) * d_model];
        let u_row = &w_up[k * d_model..(k + 1) * d_model];
        let g_norm = g_row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        let u_norm = u_row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        let mut d_sq = 0.0f64;
        for r in 0..d_model {
            let v = f64::from(w_down[r * inter_k + k]);
            d_sq += v * v;
        }
        scores[k] = g_norm * u_norm * d_sq.sqrt();
    }

    let mut perm: Vec<u16> = (0..inter_k as u16).collect();
    perm.sort_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then_with(|| a.cmp(&b))
    });
    Ok(perm)
}

/// Permutes `W_gate` (`[inter_k, d_model]`), `W_up` (`[inter_k, d_model]`), and
/// `W_down` (`[d_model, inter_k]`) in-place using `perm[new_k] = old_k`.
pub fn apply_swiglu_channel_perm(
    w_gate: &mut [f32],
    w_up: &mut [f32],
    w_down: &mut [f32],
    d_model: usize,
    inter_k: usize,
    perm: &[u16],
) -> Result<()> {
    if perm.len() != inter_k
        || w_gate.len() != inter_k * d_model
        || w_up.len() != inter_k * d_model
        || w_down.len() != d_model * inter_k
    {
        return Err(Error::Invalid("SwiGLU permutation dimension mismatch".into()));
    }
    let old_gate = w_gate.to_vec();
    let old_up = w_up.to_vec();
    for (new_k, &old_k_u16) in perm.iter().enumerate() {
        let old_k = old_k_u16 as usize;
        w_gate[new_k * d_model..(new_k + 1) * d_model]
            .copy_from_slice(&old_gate[old_k * d_model..(old_k + 1) * d_model]);
        w_up[new_k * d_model..(new_k + 1) * d_model]
            .copy_from_slice(&old_up[old_k * d_model..(old_k + 1) * d_model]);
    }
    let mut row_buf = vec![0.0f32; inter_k];
    for r in 0..d_model {
        let row = &mut w_down[r * inter_k..(r + 1) * inter_k];
        for (new_k, &old_k_u16) in perm.iter().enumerate() {
            row_buf[new_k] = row[old_k_u16 as usize];
        }
        row.copy_from_slice(&row_buf);
    }
    Ok(())
}

/// Adaptive codec & KV recommendation produced by the `PLT2` hardware planner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdaptiveCodecPlan {
    pub attn_codec: Codec,
    pub ffn_codec: Codec,
    pub router_codec: Codec,
    pub lm_head_codec: Codec,
    pub memory_tier: MemoryTier,
    pub recommended_kv: KvQuantPolicy,
    pub avoid_absorbed_mla: bool,
}

/// Applies the Rubber-Duck verified hardware rules for RTX 5090 (`32 GiB` GDDR7):
/// - `<= 35B` params fitting in `<= 22 GiB` @ 4.5 bpw -> All-`NvFp4Blk16` (+4.53 dB SQNR, 2.8x prefill)
/// - `35B..=65B` params -> Mixed `NvFp4Blk16` (Attention) + `QtipHybQ5` 3.0 bpw (MoE FFN) to fit 32 GiB
/// - `> 65B` params -> `AdaptiveSplit` (`NvFp4Blk16` hot GPU experts + DDR5 `8P` AVX-VNNI cold experts)
/// - Flags `avoid_absorbed_mla = true` when `n_kv_heads <= 4` (where Absorbed MLA inflates FLOPs 4.25x
///   and loses to `PagedK4V4TokHadamard` GQA).
pub fn recommend_plt2_plan(
    total_params: u64,
    n_experts: u32,
    n_kv_heads: u32,
    vram_limit_bytes: u64,
) -> AdaptiveCodecPlan {
    let nvfp4_bytes = (total_params as f64 * 4.55 / 8.0) as u64;
    let qtip3_bytes = (total_params as f64 * 3.10 / 8.0) as u64;
    let kv_headroom = 4 * 1024 * 1024 * 1024u64; // 4 GiB minimum state + workspace reserve

    let (attn_codec, ffn_codec, memory_tier) = if nvfp4_bytes + kv_headroom <= vram_limit_bytes {
        (Codec::NvFp4Blk16, Codec::NvFp4Blk16, MemoryTier::Gddr7Pinned)
    } else if qtip3_bytes + kv_headroom <= vram_limit_bytes {
        (Codec::NvFp4Blk16, Codec::QtipHybQ5, MemoryTier::Gddr7Pinned)
    } else {
        let hot = (n_experts * 3 / 4).max(8);
        (
            Codec::NvFp4Blk16,
            Codec::NvFp4Blk16,
            MemoryTier::AdaptiveSplit {
                hot_experts_gpu: hot,
            },
        )
    };

    AdaptiveCodecPlan {
        attn_codec,
        ffn_codec,
        router_codec: Codec::RouterFp16,
        lm_head_codec: Codec::LmHeadTwoStage,
        memory_tier,
        recommended_kv: KvQuantPolicy::PagedK4V4TokHadamard,
        avoid_absorbed_mla: n_kv_heads <= 4,
    }
}

/// Extension helpers for writing and reading `PLT2` typed sections inside `Plt1Writer` / `Plt1Index`.
pub struct Plt2Sections;

impl Plt2Sections {
    pub fn new_v2_header(
        target_sm: u32,
        extra_flags: u32,
        n_layers: u32,
        d_model: u32,
        d_ff: u32,
        vocab_size: u32,
    ) -> Plt1Header {
        Plt1Header {
            version: PLT2_VERSION,
            target_sm,
            flags: extra_flags,
            num_sections: 0,
            section_dir_offset: 0,
            n_layers,
            d_model,
            d_ff,
            vocab_size,
        }
    }

    pub fn write_layer_graph(writer: &mut Plt1Writer, ir: &LayerGraphIr) -> Result<()> {
        let payload = serde_json::to_vec(ir)?;
        writer.add_section(SectionKind::LayerGraphIr, 0, payload);
        Ok(())
    }

    pub fn write_engram_desc(writer: &mut Plt1Writer, desc: &EngramTableDesc) -> Result<()> {
        let payload = serde_json::to_vec(desc)?;
        writer.add_section(SectionKind::EngramTable, 0, payload);
        Ok(())
    }

    pub fn write_fast_mtp_desc(writer: &mut Plt1Writer, desc: &FastMtpHeadDesc) -> Result<()> {
        let payload = serde_json::to_vec(desc)?;
        writer.add_section(SectionKind::FastMtpHead, 0, payload);
        Ok(())
    }

    pub fn write_channel_perms(writer: &mut Plt1Writer, perms: &ChannelPermutationSet) -> Result<()> {
        let payload = serde_json::to_vec(perms)?;
        writer.add_section(SectionKind::ChannelPermutations, 0, payload);
        Ok(())
    }

    fn read_json_section<R: Read + Seek, T: for<'de> Deserialize<'de>>(
        index: &Plt1Index,
        r: &mut R,
        kind: SectionKind,
    ) -> Result<Option<T>> {
        let Some(sec) = index.sections.iter().find(|s| s.kind == kind) else {
            return Ok(None);
        };
        r.seek(SeekFrom::Start(sec.offset))?;
        let mut buf = vec![0u8; sec.size as usize];
        r.read_exact(&mut buf)?;
        Ok(Some(serde_json::from_slice(&buf)?))
    }

    pub fn read_layer_graph<R: Read + Seek>(
        index: &Plt1Index,
        r: &mut R,
    ) -> Result<Option<LayerGraphIr>> {
        Self::read_json_section(index, r, SectionKind::LayerGraphIr)
    }

    pub fn read_engram_desc<R: Read + Seek>(
        index: &Plt1Index,
        r: &mut R,
    ) -> Result<Option<EngramTableDesc>> {
        Self::read_json_section(index, r, SectionKind::EngramTable)
    }

    pub fn read_fast_mtp_desc<R: Read + Seek>(
        index: &Plt1Index,
        r: &mut R,
    ) -> Result<Option<FastMtpHeadDesc>> {
        Self::read_json_section(index, r, SectionKind::FastMtpHead)
    }

    pub fn read_channel_perms<R: Read + Seek>(
        index: &Plt1Index,
        r: &mut R,
    ) -> Result<Option<ChannelPermutationSet>> {
        Self::read_json_section(index, r, SectionKind::ChannelPermutations)
    }

    /// Ensures global header flags reflect attached `PLT2` sections.
    pub const fn default_v2_flags(has_engram: bool, has_mtp: bool, channel_sorted: bool) -> u32 {
        let mut f = flags::HAS_LAYER_GRAPH_IR;
        if has_engram {
            f |= flags::HAS_ENGRAM_TABLE;
        }
        if has_mtp {
            f |= flags::HAS_FAST_MTP;
        }
        if channel_sorted {
            f |= flags::CHANNEL_SORTED_WDOWN;
        }
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plt1::{PAYLOAD_ALIGN, TensorDesc, tensor_flags};
    use std::io::Cursor;

    #[test]
    fn plt2_container_round_trips_hybrid_deltanet_engram_and_mtp() {
        let ir = LayerGraphIr::hybrid_deltanet_moe(
            8,
            4,
            32,
            4,
            128,
            64,
            32,
            16,
            128,
            FfnKind::SharedPlusSparseMoe {
                n_shared_experts: 1,
                shared_inter_dim: 768,
                n_routed_experts: 128,
                top_k: 8,
                routed_inter_dim: 768,
            },
            Codec::NvFp4Blk16,
        );
        assert_eq!(ir.count_recurrent_layers(), 6);
        assert_eq!(ir.count_softmax_layers(), 2);

        let engram = EngramTableDesc {
            ngram_order: 3,
            n_heads: 8,
            num_buckets: 1_000_003,
            head_dim: 256,
            inject_layers: vec![1, 5],
            gate_scale: 1.0,
            table_tensor_name: "engram.table.weight".into(),
        };
        let mtp = FastMtpHeadDesc {
            num_draft_steps: 3,
            hidden_dim: 2048,
            shared_kv_layer: 7,
            expert_union_budget: 24,
            proj_prefix: "mtp.head".into(),
        };

        let hdr = Plt2Sections::new_v2_header(
            1200,
            Plt2Sections::default_v2_flags(true, true, true),
            8,
            2048,
            768,
            151936,
        );
        let mut writer = Plt1Writer::new(hdr);
        Plt2Sections::write_layer_graph(&mut writer, &ir).unwrap();
        Plt2Sections::write_engram_desc(&mut writer, &engram).unwrap();
        Plt2Sections::write_fast_mtp_desc(&mut writer, &mtp).unwrap();
        writer.add_tensor(
            TensorDesc {
                name: "blk.0.router.weight".into(),
                rows: 128,
                cols: 2048,
                codec: Codec::RouterFp16,
                flags: tensor_flags::SKIP_IN_RHT,
                pair_bits: 16,
                lut_bits: 0,
                scale: 1.0,
                teal_thresholds: [0.0; 4],
                data_offset: 0,
                data_size: 0,
                lut_offset: 0,
            },
            vec![0u8; 128 * 2048 * 2],
            None,
        );

        let mut buf = Cursor::new(Vec::new());
        writer.write_to(&mut buf).unwrap();
        assert_eq!(&buf.get_ref()[0..8], b"PALITO2\0");

        let parsed = Plt1Index::read_from(&mut buf).unwrap();
        assert_eq!(parsed.header.version, PLT2_VERSION);
        assert_eq!(parsed.tensors[0].codec, Codec::RouterFp16);
        assert_eq!(parsed.tensors[0].data_offset % PAYLOAD_ALIGN as u64, 0);

        let read_ir = Plt2Sections::read_layer_graph(&parsed, &mut buf).unwrap().unwrap();
        let read_engram = Plt2Sections::read_engram_desc(&parsed, &mut buf).unwrap().unwrap();
        let read_mtp = Plt2Sections::read_fast_mtp_desc(&parsed, &mut buf).unwrap().unwrap();
        assert_eq!(read_ir, ir);
        assert_eq!(read_engram, engram);
        assert_eq!(read_mtp, mtp);
    }

    #[test]
    fn swiglu_channel_perm_is_lossless_and_clusters_energy() {
        let d_model = 16usize;
        let inter_k = 32usize;
        let mut w_gate = vec![0.0f32; inter_k * d_model];
        let mut w_up = vec![0.0f32; inter_k * d_model];
        let mut w_down = vec![0.0f32; d_model * inter_k];

        for k in 0..inter_k {
            // Make high-indexed channels stronger beforehand so sorting must reorder them.
            let boost = if k >= 24 { 8.0f32 } else { 0.25f32 };
            for d in 0..d_model {
                w_gate[k * d_model + d] = ((k * 7 + d * 3) as f32 * 0.03).sin() * boost;
                w_up[k * d_model + d] = ((k * 5 + d * 11) as f32 * 0.02).cos() * boost;
                w_down[d * inter_k + k] = ((d * 13 + k * 2) as f32 * 0.04).sin() * boost;
            }
        }
        let x: Vec<f32> = (0..d_model).map(|i| (i as f32 * 0.37).cos()).collect();
        let silu = |v: f32| v / (1.0 + (-v).exp());

        let eval_swiglu = |wg: &[f32], wu: &[f32], wd: &[f32], keep_k: usize| -> Vec<f32> {
            let mut h = vec![0.0f32; inter_k];
            for k in 0..keep_k {
                let g: f32 = (0..d_model).map(|d| wg[k * d_model + d] * x[d]).sum();
                let u: f32 = (0..d_model).map(|d| wu[k * d_model + d] * x[d]).sum();
                h[k] = silu(g) * u;
            }
            (0..d_model)
                .map(|d| (0..keep_k).map(|k| wd[d * inter_k + k] * h[k]).sum())
                .collect()
        };

        let ref_out = eval_swiglu(&w_gate, &w_up, &w_down, inter_k);
        let unsorted_half = eval_swiglu(&w_gate, &w_up, &w_down, inter_k / 2);
        let cosine = |u: &[f32], v: &[f32]| -> f32 {
            let dot: f32 = u.iter().zip(v).map(|(a, b)| a * b).sum();
            let na: f32 = u.iter().map(|a| a * a).sum::<f32>().sqrt();
            let nb: f32 = v.iter().map(|b| b * b).sum::<f32>().sqrt();
            dot / (na * nb)
        };
        let unsorted_cos = cosine(&ref_out, &unsorted_half);

        let perm = compute_swiglu_channel_perm(&w_gate, &w_up, &w_down, d_model, inter_k).unwrap();
        // Top 8 indices must all come from the boosted 24..32 channels.
        assert!(perm[..8].iter().all(|&idx| idx >= 24));

        apply_swiglu_channel_perm(&mut w_gate, &mut w_up, &mut w_down, d_model, inter_k, &perm)
            .unwrap();
        let perm_out = eval_swiglu(&w_gate, &w_up, &w_down, inter_k);
        for (a, b) in ref_out.iter().zip(&perm_out) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }

        // Keeping only the top 50% (16/32) sorted channels beats unsorted truncation dramatically.
        let half_out = eval_swiglu(&w_gate, &w_up, &w_down, inter_k / 2);
        let cos = cosine(&ref_out, &half_out);
        assert!(cos > 0.99, "expected high energy concentration, got cos={cos}");
        assert!(
            cos > unsorted_cos + 0.10,
            "sorted cos={cos} must beat unsorted cos={unsorted_cos}"
        );
    }

    #[test]
    fn adaptive_planner_selects_nvfp4_mixed_and_split_regimes_accurately() {
        let vram_32g = 32 * 1024 * 1024 * 1024u64;
        // 30.5B Qwen3-30B-A3B (`4KV`) -> All-NVFP4 + avoid Absorbed MLA
        let p30 = recommend_plt2_plan(30_500_000_000, 128, 4, vram_32g);
        assert_eq!(p30.attn_codec, Codec::NvFp4Blk16);
        assert_eq!(p30.ffn_codec, Codec::NvFp4Blk16);
        assert_eq!(p30.memory_tier, MemoryTier::Gddr7Pinned);
        assert!(p30.avoid_absorbed_mla);

        // 55B model -> Mixed NVFP4 Attention + QtipHybQ5 3.0 bpw FFN fits inside 32 GiB
        let p55 = recommend_plt2_plan(55_000_000_000, 128, 8, vram_32g);
        assert_eq!(p55.attn_codec, Codec::NvFp4Blk16);
        assert_eq!(p55.ffn_codec, Codec::QtipHybQ5);
        assert_eq!(p55.memory_tier, MemoryTier::Gddr7Pinned);
        assert!(!p55.avoid_absorbed_mla);

        // 80B Qwen3-Next -> AdaptiveSplit across GDDR7 + DDR5
        let p80 = recommend_plt2_plan(80_000_000_000, 128, 2, vram_32g);
        assert!(matches!(p80.memory_tier, MemoryTier::AdaptiveSplit { .. }));
    }
}
