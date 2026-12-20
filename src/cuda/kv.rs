//! Per-layer K/V cache buffers: F32 on strict profiles, FP16 (`2` bytes/elem) by
//! default on `int8-fast`, 4-byte-aligned `Q8_0` (`36` bytes per `32` elements =
//! `1.125` bytes/elem, `-43.75%` vs FP16), and Walsh-Hadamard incoherent `Q4_0`
//! (`20` bytes per `32` elements = `0.625` bytes/elem, `-68.75%` vs FP16) when
//! requested via `--kv-cache` or selected automatically to fit long contexts into VRAM.

use super::{CudaMatmul, KvCacheType, failure, invalid};
use crate::Result;
use cudarc::driver::{CudaSlice, CudaStream, LaunchArgs, PushKernelArg};
use std::sync::Arc;

/// Kernels that read or write the K/V cache and have `_f16` and `_q8` variants
/// with identical launch signatures. On an FP16 or Q8_0 cache the variant is
/// registered under the base name, so launch sites stay format-agnostic.
pub(super) const F16_KERNELS: &[(&str, &str)] = &[
    ("cache_kv", "cache_kv_f16"),
    ("cache_kv_decode", "cache_kv_decode_f16"),
    (
        "rotary_factored_cache_kv_decode",
        "rotary_factored_cache_kv_decode_f16",
    ),
    (
        "rotary_splitk_factored_cache_kv_decode",
        "rotary_splitk_factored_cache_kv_decode_f16",
    ),
    (
        "rotary_factored_cache_kv_batch",
        "rotary_factored_cache_kv_batch_f16",
    ),
    (
        "rotary_factored_cache_kv_batch_graph",
        "rotary_factored_cache_kv_batch_graph_f16",
    ),
    (
        "olmoe_qk_norm_rope_cache_decode",
        "olmoe_qk_norm_rope_cache_decode_f16",
    ),
    ("qkv_head_norm_rope_cache", "qkv_head_norm_rope_cache_f16"),
    (
        "qkv_head_norm_rope_cache_decode",
        "qkv_head_norm_rope_cache_decode_f16",
    ),
    (
        "qkv_splitk_head_norm_rope_cache_decode",
        "qkv_splitk_head_norm_rope_cache_decode_f16",
    ),
    (
        "qkv_head_norm_rope_cache_batch",
        "qkv_head_norm_rope_cache_batch_f16",
    ),
    (
        "qkv_head_norm_rope_cache_batch_graph",
        "qkv_head_norm_rope_cache_batch_graph_f16",
    ),
    ("attention_scores", "attention_scores_f16"),
    ("alibi_attention_scores", "alibi_attention_scores_f16"),
    ("attention_values", "attention_values_f16"),
    ("gemma_attention_scores", "gemma_attention_scores_f16"),
    ("gemma_attention_values", "gemma_attention_values_f16"),
    (
        "gemma_attention_scores_decode",
        "gemma_attention_scores_decode_f16",
    ),
    (
        "gemma_attention_values_decode",
        "gemma_attention_values_decode_f16",
    ),
    ("attention_fused", "attention_fused_f16"),
    ("attention_warp128", "attention_warp128_f16"),
    ("attention_warp128_decode", "attention_warp128_decode_f16"),
    ("attention_tree", "attention_tree_f16"),
    (
        "attention_tree_prefix_shared",
        "attention_tree_prefix_shared_f16",
    ),
    (
        "attention_tree_prefix_shared_graph",
        "attention_tree_prefix_shared_graph_f16",
    ),
    ("attention_tree_combine", "attention_tree_combine_f16"),
    (
        "attention_tree_combine_graph",
        "attention_tree_combine_graph_f16",
    ),
    ("attention_fused_decode", "attention_fused_decode_f16"),
    ("attention_split", "attention_split_f16"),
    ("attention_split_decode", "attention_split_decode_f16"),
    ("attention_split_gqa", "attention_split_gqa_f16"),
    (
        "attention_split_gqa_decode",
        "attention_split_gqa_decode_f16",
    ),
    ("attention_split_head", "attention_split_head_f16"),
    (
        "attention_split_head_decode",
        "attention_split_head_decode_f16",
    ),
    ("attention_split_group", "attention_split_group_f16"),
    (
        "attention_split_group_decode",
        "attention_split_group_decode_f16",
    ),
    (
        "attention_split_group_batch",
        "attention_split_group_batch_f16",
    ),
    (
        "attention_split_group_batch_graph",
        "attention_split_group_batch_graph_f16",
    ),
    (
        "attention_split_group_shared",
        "attention_split_group_shared_f16",
    ),
    (
        "attention_split_group_shared_graph",
        "attention_split_group_shared_graph_f16",
    ),
    ("attention_prefill_flash4", "attention_prefill_flash4_f16"),
    (
        "attention_prefill_flash4_dim",
        "attention_prefill_flash4_dim_f16",
    ),
    ("quest_build_page_bounds", "quest_build_page_bounds_f16"),
    (
        "quest_update_page_on_boundary",
        "quest_update_page_on_boundary_f16",
    ),
    (
        "quest_update_and_select_pages_decode",
        "quest_update_and_select_pages_decode_f16",
    ),
    (
        "quest_score_and_update_decode",
        "quest_score_and_update_decode_f16",
    ),
    (
        "attention_split_group_sparse",
        "attention_split_group_sparse_f16",
    ),
    (
        "attention_split_group_sparse_decode",
        "attention_split_group_sparse_decode_f16",
    ),
    (
        "attention_tree_prefix_shared_sparse",
        "attention_tree_prefix_shared_sparse_f16",
    ),
    (
        "attention_tree_prefix_shared_sparse_graph",
        "attention_tree_prefix_shared_sparse_graph_f16",
    ),
    (
        "attention_tree_combine_sparse",
        "attention_tree_combine_sparse_f16",
    ),
    (
        "attention_tree_combine_sparse_graph",
        "attention_tree_combine_sparse_graph_f16",
    ),
];

pub(super) const Q8_KERNELS: &[(&str, &str)] = &[
    ("cache_kv", "cache_kv_q8"),
    ("cache_kv_decode", "cache_kv_decode_q8"),
    (
        "rotary_factored_cache_kv_decode",
        "rotary_factored_cache_kv_decode_q8",
    ),
    (
        "rotary_splitk_factored_cache_kv_decode",
        "rotary_splitk_factored_cache_kv_decode_q8",
    ),
    (
        "rotary_factored_cache_kv_batch",
        "rotary_factored_cache_kv_batch_q8",
    ),
    (
        "rotary_factored_cache_kv_batch_graph",
        "rotary_factored_cache_kv_batch_graph_q8",
    ),
    (
        "olmoe_qk_norm_rope_cache_decode",
        "olmoe_qk_norm_rope_cache_decode_q8",
    ),
    ("qkv_head_norm_rope_cache", "qkv_head_norm_rope_cache_q8"),
    (
        "qkv_head_norm_rope_cache_decode",
        "qkv_head_norm_rope_cache_decode_q8",
    ),
    (
        "qkv_splitk_head_norm_rope_cache_decode",
        "qkv_splitk_head_norm_rope_cache_decode_q8",
    ),
    (
        "qkv_head_norm_rope_cache_batch",
        "qkv_head_norm_rope_cache_batch_q8",
    ),
    (
        "qkv_head_norm_rope_cache_batch_graph",
        "qkv_head_norm_rope_cache_batch_graph_q8",
    ),
    ("attention_scores", "attention_scores_q8"),
    ("alibi_attention_scores", "alibi_attention_scores_q8"),
    ("attention_values", "attention_values_q8"),
    ("gemma_attention_scores", "gemma_attention_scores_q8"),
    ("gemma_attention_values", "gemma_attention_values_q8"),
    (
        "gemma_attention_scores_decode",
        "gemma_attention_scores_decode_q8",
    ),
    (
        "gemma_attention_values_decode",
        "gemma_attention_values_decode_q8",
    ),
    ("attention_fused", "attention_fused_q8"),
    ("attention_warp128", "attention_warp128_q8"),
    ("attention_warp128_decode", "attention_warp128_decode_q8"),
    ("attention_tree", "attention_tree_q8"),
    (
        "attention_tree_prefix_shared",
        "attention_tree_prefix_shared_q8",
    ),
    (
        "attention_tree_prefix_shared_graph",
        "attention_tree_prefix_shared_graph_q8",
    ),
    ("attention_tree_combine", "attention_tree_combine_q8"),
    (
        "attention_tree_combine_graph",
        "attention_tree_combine_graph_q8",
    ),
    ("attention_fused_decode", "attention_fused_decode_q8"),
    ("attention_split", "attention_split_q8"),
    ("attention_split_decode", "attention_split_decode_q8"),
    ("attention_split_gqa", "attention_split_gqa_q8"),
    (
        "attention_split_gqa_decode",
        "attention_split_gqa_decode_q8",
    ),
    ("attention_split_head", "attention_split_head_q8"),
    (
        "attention_split_head_decode",
        "attention_split_head_decode_q8",
    ),
    ("attention_split_group", "attention_split_group_q8"),
    (
        "attention_split_group_decode",
        "attention_split_group_decode_q8",
    ),
    (
        "attention_split_group_batch",
        "attention_split_group_batch_q8",
    ),
    (
        "attention_split_group_batch_graph",
        "attention_split_group_batch_graph_q8",
    ),
    (
        "attention_split_group_shared",
        "attention_split_group_shared_q8",
    ),
    (
        "attention_split_group_shared_graph",
        "attention_split_group_shared_graph_q8",
    ),
    ("attention_prefill_flash4", "attention_prefill_flash4_q8"),
    (
        "attention_prefill_flash4_dim",
        "attention_prefill_flash4_dim_q8",
    ),
    ("quest_build_page_bounds", "quest_build_page_bounds_q8"),
    (
        "quest_update_page_on_boundary",
        "quest_update_page_on_boundary_q8",
    ),
    (
        "quest_update_and_select_pages_decode",
        "quest_update_and_select_pages_decode_q8",
    ),
    (
        "quest_score_and_update_decode",
        "quest_score_and_update_decode_q8",
    ),
    (
        "attention_split_group_sparse",
        "attention_split_group_sparse_q8",
    ),
    (
        "attention_split_group_sparse_decode",
        "attention_split_group_sparse_decode_q8",
    ),
    (
        "attention_tree_prefix_shared_sparse",
        "attention_tree_prefix_shared_sparse_q8",
    ),
    (
        "attention_tree_prefix_shared_sparse_graph",
        "attention_tree_prefix_shared_sparse_graph_q8",
    ),
    (
        "attention_tree_combine_sparse",
        "attention_tree_combine_sparse_q8",
    ),
    (
        "attention_tree_combine_sparse_graph",
        "attention_tree_combine_sparse_graph_q8",
    ),
];

pub(super) const Q4_KERNELS: &[(&str, &str)] = &[
    ("cache_kv", "cache_kv_q4"),
    ("cache_kv_decode", "cache_kv_decode_q4"),
    (
        "rotary_factored_cache_kv_decode",
        "rotary_factored_cache_kv_decode_q4",
    ),
    (
        "rotary_splitk_factored_cache_kv_decode",
        "rotary_splitk_factored_cache_kv_decode_q4",
    ),
    (
        "rotary_factored_cache_kv_batch",
        "rotary_factored_cache_kv_batch_q4",
    ),
    (
        "rotary_factored_cache_kv_batch_graph",
        "rotary_factored_cache_kv_batch_graph_q4",
    ),
    (
        "olmoe_qk_norm_rope_cache_decode",
        "olmoe_qk_norm_rope_cache_decode_q4",
    ),
    ("qkv_head_norm_rope_cache", "qkv_head_norm_rope_cache_q4"),
    (
        "qkv_head_norm_rope_cache_decode",
        "qkv_head_norm_rope_cache_decode_q4",
    ),
    (
        "qkv_splitk_head_norm_rope_cache_decode",
        "qkv_splitk_head_norm_rope_cache_decode_q4",
    ),
    (
        "qkv_head_norm_rope_cache_batch",
        "qkv_head_norm_rope_cache_batch_q4",
    ),
    (
        "qkv_head_norm_rope_cache_batch_graph",
        "qkv_head_norm_rope_cache_batch_graph_q4",
    ),
    ("attention_scores", "attention_scores_q4"),
    ("alibi_attention_scores", "alibi_attention_scores_q4"),
    ("attention_values", "attention_values_q4"),
    ("gemma_attention_scores", "gemma_attention_scores_q4"),
    ("gemma_attention_values", "gemma_attention_values_q4"),
    (
        "gemma_attention_scores_decode",
        "gemma_attention_scores_decode_q4",
    ),
    (
        "gemma_attention_values_decode",
        "gemma_attention_values_decode_q4",
    ),
    ("attention_fused", "attention_fused_q4"),
    ("attention_warp128", "attention_warp128_q4"),
    ("attention_warp128_decode", "attention_warp128_decode_q4"),
    ("attention_tree", "attention_tree_q4"),
    (
        "attention_tree_prefix_shared",
        "attention_tree_prefix_shared_q4",
    ),
    (
        "attention_tree_prefix_shared_graph",
        "attention_tree_prefix_shared_graph_q4",
    ),
    ("attention_tree_combine", "attention_tree_combine_q4"),
    (
        "attention_tree_combine_graph",
        "attention_tree_combine_graph_q4",
    ),
    ("attention_fused_decode", "attention_fused_decode_q4"),
    ("attention_split", "attention_split_q4"),
    ("attention_split_decode", "attention_split_decode_q4"),
    ("attention_split_gqa", "attention_split_gqa_q4"),
    (
        "attention_split_gqa_decode",
        "attention_split_gqa_decode_q4",
    ),
    ("attention_split_head", "attention_split_head_q4"),
    (
        "attention_split_head_decode",
        "attention_split_head_decode_q4",
    ),
    ("attention_split_group", "attention_split_group_q4"),
    (
        "attention_split_group_decode",
        "attention_split_group_decode_q4",
    ),
    (
        "attention_split_group_batch",
        "attention_split_group_batch_q4",
    ),
    (
        "attention_split_group_batch_graph",
        "attention_split_group_batch_graph_q4",
    ),
    (
        "attention_split_group_shared",
        "attention_split_group_shared_q4",
    ),
    (
        "attention_split_group_shared_graph",
        "attention_split_group_shared_graph_q4",
    ),
    ("attention_prefill_flash4", "attention_prefill_flash4_q4"),
    (
        "attention_prefill_flash4_dim",
        "attention_prefill_flash4_dim_q4",
    ),
    ("quest_build_page_bounds", "quest_build_page_bounds_q4"),
    (
        "quest_update_page_on_boundary",
        "quest_update_page_on_boundary_q4",
    ),
    (
        "quest_update_and_select_pages_decode",
        "quest_update_and_select_pages_decode_q4",
    ),
    (
        "quest_score_and_update_decode",
        "quest_score_and_update_decode_q4",
    ),
    (
        "attention_split_group_sparse",
        "attention_split_group_sparse_q4",
    ),
    (
        "attention_split_group_sparse_decode",
        "attention_split_group_sparse_decode_q4",
    ),
    (
        "attention_tree_prefix_shared_sparse",
        "attention_tree_prefix_shared_sparse_q4",
    ),
    (
        "attention_tree_prefix_shared_sparse_graph",
        "attention_tree_prefix_shared_sparse_graph_q4",
    ),
    (
        "attention_tree_combine_sparse",
        "attention_tree_combine_sparse_q4",
    ),
    (
        "attention_tree_combine_sparse_graph",
        "attention_tree_combine_sparse_graph_q4",
    ),
];

/// Quest query-scoring kernels that rotate `Q` by `W = H_32 / sqrt(32)` when
/// `k_bounds` was built from Hadamard-rotated `kv_q4` keys.
pub(super) const Q4_QUEST_KERNELS: &[(&str, &str)] = &[
    ("quest_score_pages", "quest_score_pages_q4"),
    (
        "quest_score_pages_tree_graph",
        "quest_score_pages_tree_graph_q4",
    ),
    ("quest_select_pages", "quest_select_pages_q4"),
    ("quest_select_pages_decode", "quest_select_pages_decode_q4"),
    (
        "quest_select_pages_tree_graph",
        "quest_select_pages_tree_graph_q4",
    ),
];

/// Concrete on-device KV cache storage format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KvFormat {
    /// 4 bytes/element (`float`).
    F32,
    /// 2 bytes/element (`kv_f16`).
    F16,
    /// 1.125 bytes/element (`kv_q8`: 9 x `u32` = 36 bytes per 32 elements).
    Q8,
    /// 0.625 bytes/element (`kv_q4`: 5 x `u32` = 20 bytes per 32 elements, `H_32` + dual f16 sub-scales).
    Q4,
}

impl KvFormat {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8 => "q8_0",
            Self::Q4 => "q4_0",
        }
    }

    pub(super) fn is_sub_f32(self) -> bool {
        matches!(self, Self::F16 | Self::Q8 | Self::Q4)
    }

    pub(super) fn is_block_quantized(self) -> bool {
        matches!(self, Self::Q8 | Self::Q4)
    }

    /// Exact byte size for `elements` KV scalars (`elements % 32 == 0` for `Q8` / `Q4`).
    pub(super) fn bytes_for_elements(self, elements: u64) -> Option<u64> {
        match self {
            Self::F32 => elements.checked_mul(4),
            Self::F16 => elements.checked_mul(2),
            Self::Q8 => {
                if !elements.is_multiple_of(32) {
                    return None;
                }
                (elements / 32).checked_mul(36)
            }
            Self::Q4 => {
                if !elements.is_multiple_of(32) {
                    return None;
                }
                (elements / 32).checked_mul(20)
            }
        }
    }
}

impl KvCacheType {
    /// Resolves the initial KV format before optional VRAM-budget auto-upgrade.
    /// Falls back cleanly from `Q8_0` / `Q4_0` to `F16` if `dim` is not a multiple of 32.
    pub(super) fn resolve(self, matmul: CudaMatmul, dim: usize) -> KvFormat {
        match self {
            Self::F32 => KvFormat::F32,
            Self::F16 => KvFormat::F16,
            Self::Q8_0 => {
                if dim > 0 && dim.is_multiple_of(32) {
                    KvFormat::Q8
                } else {
                    KvFormat::F16
                }
            }
            Self::Q4_0 => {
                if dim > 0 && dim.is_multiple_of(32) {
                    KvFormat::Q4
                } else {
                    KvFormat::F16
                }
            }
            Self::Auto => {
                if matmul.kv_f16() {
                    KvFormat::F16
                } else {
                    KvFormat::F32
                }
            }
        }
    }
}

impl CudaMatmul {
    /// int8-fast defaults to an FP16 K/V cache; the strict profiles keep F32.
    pub(super) fn kv_f16(self) -> bool {
        self == Self::Int8Fast
    }

    #[cfg(test)]
    pub(super) fn kv_element_bytes(self) -> u64 {
        if self.kv_f16() { 2 } else { 4 }
    }
}

/// One layer's keys or values: `[position][kv_head][dim]` elements.
pub(super) enum KvBuffer {
    F32(CudaSlice<f32>),
    /// FP16 bits.
    F16(CudaSlice<u16>),
    /// 4-byte-aligned Q8_0 blocks: `(elements / 32) * 9` `u32` words (36 bytes / 32 elements).
    Q8(CudaSlice<u32>),
    /// 4-byte-aligned Hadamard Q4_0 blocks: `(elements / 32) * 5` `u32` words (20 bytes / 32 elements).
    Q4(CudaSlice<u32>),
}

impl KvBuffer {
    /// Device address of the buffer (the cache's row 0).
    pub(super) fn device_address(&self, stream: &Arc<CudaStream>) -> u64 {
        use cudarc::driver::DevicePtr;
        match self {
            Self::F32(b) => b.device_ptr(stream).0,
            Self::F16(b) => b.device_ptr(stream).0,
            Self::Q8(b) => b.device_ptr(stream).0,
            Self::Q4(b) => b.device_ptr(stream).0,
        }
    }

    /// Copies rows `[0, rows)` of `source` (same format and row width) into this buffer.
    pub(super) fn copy_prefix_from(
        &mut self,
        stream: &Arc<CudaStream>,
        source: &Self,
        rows: usize,
        row_width: usize,
    ) -> Result<()> {
        fn copy<T: cudarc::driver::DeviceRepr>(
            stream: &Arc<CudaStream>,
            dst: &mut CudaSlice<T>,
            src: &CudaSlice<T>,
            len: usize,
        ) -> Result<()> {
            if len > dst.len() || len > src.len() {
                return Err(invalid("KV prefix copy exceeds the buffer"));
            }
            stream
                .memcpy_dtod(&src.slice(0..len), &mut dst.slice_mut(0..len))
                .map_err(failure)
        }
        match (self, source) {
            (Self::F32(d), Self::F32(s)) => copy(stream, d, s, rows * row_width),
            (Self::F16(d), Self::F16(s)) => copy(stream, d, s, rows * row_width),
            (Self::Q8(d), Self::Q8(s)) => copy(stream, d, s, rows * (row_width / 32) * 9),
            (Self::Q4(d), Self::Q4(s)) => copy(stream, d, s, rows * (row_width / 32) * 5),
            _ => Err(invalid("KV prefix copy between different formats")),
        }
    }

    /// Copies one KV row (`src_row` -> `dst_row`, `dst_row < src_row`) in-place
    /// during speculative tree compaction.
    pub(super) fn copy_row(
        &mut self,
        stream: &Arc<CudaStream>,
        src_row: usize,
        dst_row: usize,
        row_width: usize,
    ) -> Result<()> {
        if src_row == dst_row {
            return Ok(());
        }
        match self {
            Self::F32(buf) => {
                let src_start = src_row * row_width;
                let dst_start = dst_row * row_width;
                let (mut left, right) = buf.split_at_mut(src_start);
                let src = right.slice(0..row_width);
                let mut dst = left.slice_mut(dst_start..dst_start + row_width);
                stream.memcpy_dtod(&src, &mut dst).map_err(failure)
            }
            Self::F16(buf) => {
                let src_start = src_row * row_width;
                let dst_start = dst_row * row_width;
                let (mut left, right) = buf.split_at_mut(src_start);
                let src = right.slice(0..row_width);
                let mut dst = left.slice_mut(dst_start..dst_start + row_width);
                stream.memcpy_dtod(&src, &mut dst).map_err(failure)
            }
            Self::Q8(buf) => {
                let row_words = (row_width / 32) * 9;
                let src_start = src_row * row_words;
                let dst_start = dst_row * row_words;
                let (mut left, right) = buf.split_at_mut(src_start);
                let src = right.slice(0..row_words);
                let mut dst = left.slice_mut(dst_start..dst_start + row_words);
                stream.memcpy_dtod(&src, &mut dst).map_err(failure)
            }
            Self::Q4(buf) => {
                let row_words = (row_width / 32) * 5;
                let src_start = src_row * row_words;
                let dst_start = dst_row * row_words;
                let (mut left, right) = buf.split_at_mut(src_start);
                let src = right.slice(0..row_words);
                let mut dst = left.slice_mut(dst_start..dst_start + row_words);
                stream.memcpy_dtod(&src, &mut dst).map_err(failure)
            }
        }
    }

    pub(super) fn zeros(
        stream: &Arc<CudaStream>,
        elements: usize,
        format: KvFormat,
    ) -> Result<Self> {
        Ok(match format {
            KvFormat::F32 => Self::F32(stream.alloc_zeros(elements).map_err(failure)?),
            KvFormat::F16 => Self::F16(stream.alloc_zeros(elements).map_err(failure)?),
            KvFormat::Q8 => {
                if !elements.is_multiple_of(32) {
                    return Err(invalid("Q8_0 KV cache requires elements % 32 == 0"));
                }
                let words = (elements / 32)
                    .checked_mul(9)
                    .ok_or_else(|| invalid("Q8_0 KV word overflow"))?;
                Self::Q8(stream.alloc_zeros(words).map_err(failure)?)
            }
            KvFormat::Q4 => {
                if !elements.is_multiple_of(32) {
                    return Err(invalid("Q4_0 KV cache requires elements % 32 == 0"));
                }
                let words = (elements / 32)
                    .checked_mul(5)
                    .ok_or_else(|| invalid("Q4_0 KV word overflow"))?;
                Self::Q4(stream.alloc_zeros(words).map_err(failure)?)
            }
        })
    }

    /// Zeroes rows `[from_row, to_row)` (`row_width` elements per row).
    pub(super) fn zero_rows(
        &mut self,
        stream: &Arc<CudaStream>,
        from_row: usize,
        to_row: usize,
        row_width: usize,
    ) -> Result<()> {
        if to_row <= from_row {
            return Ok(());
        }
        match self {
            Self::F32(buf) => {
                let start = from_row * row_width;
                let end = (to_row * row_width).min(buf.len());
                if start < end {
                    stream
                        .memset_zeros(&mut buf.slice_mut(start..end))
                        .map_err(failure)?;
                }
            }
            Self::F16(buf) => {
                let start = from_row * row_width;
                let end = (to_row * row_width).min(buf.len());
                if start < end {
                    stream
                        .memset_zeros(&mut buf.slice_mut(start..end))
                        .map_err(failure)?;
                }
            }
            Self::Q8(buf) => {
                let rw = (row_width / 32) * 9;
                let start = from_row * rw;
                let end = (to_row * rw).min(buf.len());
                if start < end {
                    stream
                        .memset_zeros(&mut buf.slice_mut(start..end))
                        .map_err(failure)?;
                }
            }
            Self::Q4(buf) => {
                let rw = (row_width / 32) * 5;
                let start = from_row * rw;
                let end = (to_row * rw).min(buf.len());
                if start < end {
                    stream
                        .memset_zeros(&mut buf.slice_mut(start..end))
                        .map_err(failure)?;
                }
            }
        }
        Ok(())
    }
}

// Launch arguments: the device pointer of whichever buffer the profile holds; the
// kernel registered under the launched name takes that element type.
unsafe impl<'a, 'b: 'a> PushKernelArg<&'b KvBuffer> for LaunchArgs<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b KvBuffer) -> &mut Self {
        match arg {
            KvBuffer::F32(slice) => self.arg(slice),
            KvBuffer::F16(slice) => self.arg(slice),
            KvBuffer::Q8(slice) => self.arg(slice),
            KvBuffer::Q4(slice) => self.arg(slice),
        }
    }
}

unsafe impl<'a, 'b: 'a> PushKernelArg<&'b mut KvBuffer> for LaunchArgs<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b mut KvBuffer) -> &mut Self {
        match arg {
            KvBuffer::F32(slice) => self.arg(slice),
            KvBuffer::F16(slice) => self.arg(slice),
            KvBuffer::Q8(slice) => self.arg(slice),
            KvBuffer::Q4(slice) => self.arg(slice),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_int8_fast_stores_f16() {
        for matmul in [
            CudaMatmul::F32,
            CudaMatmul::F32Tiled,
            CudaMatmul::Int8Prefill,
            CudaMatmul::ResidualMma3Research,
        ] {
            assert!(!matmul.kv_f16(), "{matmul:?}");
            assert_eq!(matmul.kv_element_bytes(), 4);
            assert_eq!(KvCacheType::Auto.resolve(matmul, 128), KvFormat::F32);
        }
        assert!(CudaMatmul::Int8Fast.kv_f16());
        assert_eq!(CudaMatmul::Int8Fast.kv_element_bytes(), 2);
        assert_eq!(
            KvCacheType::Auto.resolve(CudaMatmul::Int8Fast, 128),
            KvFormat::F16
        );
    }

    #[test]
    fn q8_resolution_and_byte_budget() {
        assert_eq!(
            KvCacheType::Q8_0.resolve(CudaMatmul::Int8Fast, 128),
            KvFormat::Q8
        );
        assert_eq!(
            KvCacheType::Q8_0.resolve(CudaMatmul::F32Tiled, 64),
            KvFormat::Q8
        );
        assert_eq!(
            KvCacheType::Q8_0.resolve(CudaMatmul::Int8Fast, 96),
            KvFormat::Q8
        );
        // Non-multiple-of-32 head dim falls back cleanly to F16 instead of panicking.
        assert_eq!(
            KvCacheType::Q8_0.resolve(CudaMatmul::Int8Fast, 48),
            KvFormat::F16
        );
        assert_eq!(
            KvCacheType::Q8_0.resolve(CudaMatmul::Int8Fast, 0),
            KvFormat::F16
        );

        assert_eq!(
            KvCacheType::Q4_0.resolve(CudaMatmul::Int8Fast, 128),
            KvFormat::Q4
        );
        assert_eq!(
            KvCacheType::Q4_0.resolve(CudaMatmul::F32Tiled, 64),
            KvFormat::Q4
        );
        assert_eq!(
            KvCacheType::Q4_0.resolve(CudaMatmul::Int8Fast, 96),
            KvFormat::Q4
        );
        assert_eq!(
            KvCacheType::Q4_0.resolve(CudaMatmul::Int8Fast, 48),
            KvFormat::F16
        );
        assert_eq!(
            KvCacheType::Q4_0.resolve(CudaMatmul::Int8Fast, 0),
            KvFormat::F16
        );

        // Llama 3.1 8B at 32k context: 32 layers * 2 (K+V) * 32768 * 8 * 128 elements:
        let per_layer_elems = 32768u64 * 8 * 128;
        let total_f16 = 32 * 2 * KvFormat::F16.bytes_for_elements(per_layer_elems).unwrap();
        let total_q8 = 32 * 2 * KvFormat::Q8.bytes_for_elements(per_layer_elems).unwrap();
        let total_q4 = 32 * 2 * KvFormat::Q4.bytes_for_elements(per_layer_elems).unwrap();
        assert_eq!(total_f16, 4096 * 1024 * 1024); // 4,096 MiB
        assert_eq!(total_q8, 2304 * 1024 * 1024); // 2,304 MiB (-1,792 MiB = -43.75%)
        assert_eq!(total_q4, 1280 * 1024 * 1024); // 1,280 MiB (-2,816 MiB = -68.75% vs F16, -1,024 MiB vs Q8_0)
    }

    #[test]
    fn f16_and_q8_variants_match_and_are_suffixed() {
        let mut f16_names: Vec<_> = F16_KERNELS.iter().map(|(name, _)| *name).collect();
        f16_names.sort_unstable();
        f16_names.dedup();
        assert_eq!(f16_names.len(), F16_KERNELS.len());
        for (name, entry) in F16_KERNELS {
            assert_eq!(*entry, format!("{name}_f16"));
        }

        let mut q8_names: Vec<_> = Q8_KERNELS.iter().map(|(name, _)| *name).collect();
        q8_names.sort_unstable();
        q8_names.dedup();
        assert_eq!(q8_names.len(), Q8_KERNELS.len());
        assert_eq!(f16_names, q8_names);
        for (name, entry) in Q8_KERNELS {
            assert_eq!(*entry, format!("{name}_q8"));
        }

        let mut q4_names: Vec<_> = Q4_KERNELS.iter().map(|(name, _)| *name).collect();
        q4_names.sort_unstable();
        q4_names.dedup();
        assert_eq!(q4_names.len(), Q4_KERNELS.len());
        assert_eq!(f16_names, q4_names);
        for (name, entry) in Q4_KERNELS {
            assert_eq!(*entry, format!("{name}_q4"));
        }
        for (name, entry) in Q4_QUEST_KERNELS {
            assert_eq!(*entry, format!("{name}_q4"));
        }
    }

    fn cosine_and_max_abs(a: &[f32], b: &[f32]) -> (f64, f32) {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut aa, mut bb, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for (&x, &y) in a.iter().zip(b) {
            assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
            max_abs = max_abs.max((x - y).abs());
            let (xf, yf) = (f64::from(x), f64::from(y));
            dot += xf * yf;
            aa += xf * xf;
            bb += yf * yf;
        }
        let cos = if aa == 0.0 && bb == 0.0 {
            1.0
        } else {
            dot / (aa.sqrt() * bb.sqrt())
        };
        (cos, max_abs)
    }

    #[test]
    fn q8_kv_gpu_kernels_and_copy_row_match_f16() {
        use cudarc::driver::{CudaContext, LaunchConfig, sys};
        use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

        if super::super::nvrtc::ensure_libraries().is_err() {
            return;
        }
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap();
        let minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap();
        if major < 8 {
            return;
        }

        let source = format!(
            "#define CUDA_PACKED_DECODE 1\n\
             #define CUDA_REGISTER_PREFILL 1\n\
             #define CUDA_NATIVE_HALF 1\n\
             #define CUDA_KV_F16 1\n\
             #define CUDA_KV_Q8 1\n\
             {}\n{}\n{}\n{}",
            include_str!("kernels.cu"),
            include_str!("prefill.cu"),
            include_str!("attention.cu"),
            include_str!("attention_mma.cu"),
        );
        let ptx = compile_ptx_with_opts(
            &source,
            CompileOptions {
                fmad: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .expect("NVRTC compile of F16 + Q8 KV kernels");
        let module = ctx.load_module(ptx).unwrap();
        let stream = ctx.default_stream();

        // 1. Test qkv_head_norm_rope_cache_batch + _decode (neox = 0 and neox = 1),
        //    KvBuffer::copy_row, attention_prefill_mma_fast_g4d128, attention_split_group,
        //    attention_split_group_shared, and attention_decode_mma_decode!
        let heads = 16i32;
        let kv_heads = 4i32;
        let dim = 128i32;
        let tokens = 40usize;
        let tokens_i = tokens as i32;
        let qw = (heads * dim) as usize;
        let kw = (kv_heads * dim) as usize;
        let eps = 1e-5f32;
        let rope_base = 500_000.0f32;

        let q_host: Vec<f32> = (0..tokens * qw)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.04)
            .collect();
        let k_host: Vec<f32> = (0..tokens * kw)
            .map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.05)
            .collect();
        let v_host: Vec<f32> = (0..tokens * kw)
            .map(|i| ((i * 29 % 89) as f32 - 44.0) * 0.03)
            .collect();
        let norm_bytes: Vec<u8> = (0..dim as usize)
            .map(|i| 0.8f32 + (i as f32) * 0.003)
            .flat_map(f32::to_le_bytes)
            .collect();
        let d_norm = stream.clone_htod(&norm_bytes).unwrap();

        for neox in [0i32, 1i32] {
            let mut d_q_f16 = stream.clone_htod(&q_host).unwrap();
            let mut d_k_f16 = stream.clone_htod(&k_host).unwrap();
            let d_v = stream.clone_htod(&v_host).unwrap();
            let mut d_q_q8 = stream.clone_htod(&q_host).unwrap();
            let mut d_k_q8 = stream.clone_htod(&k_host).unwrap();

            let cap = 64usize;
            let mut keys_f16 = KvBuffer::zeros(&stream, cap * kw, KvFormat::F16).unwrap();
            let mut vals_f16 = KvBuffer::zeros(&stream, cap * kw, KvFormat::F16).unwrap();
            let mut keys_q8 = KvBuffer::zeros(&stream, cap * kw, KvFormat::Q8).unwrap();
            let mut vals_q8 = KvBuffer::zeros(&stream, cap * kw, KvFormat::Q8).unwrap();

            let pos0 = 0i32;
            let rk_f16 = module
                .load_function("qkv_head_norm_rope_cache_batch_f16")
                .unwrap();
            let rk_q8 = module
                .load_function("qkv_head_norm_rope_cache_batch_q8")
                .unwrap();
            let cfg_rk = LaunchConfig {
                grid_dim: ((heads + kv_heads) as u32, tokens as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(&rk_f16)
                    .arg(&mut d_q_f16)
                    .arg(&d_norm)
                    .arg(&heads)
                    .arg(&mut d_k_f16)
                    .arg(&d_norm)
                    .arg(&d_v)
                    .arg(&mut keys_f16)
                    .arg(&mut vals_f16)
                    .arg(&kv_heads)
                    .arg(&eps)
                    .arg(&pos0)
                    .arg(&rope_base)
                    .arg(&neox)
                    .launch(cfg_rk)
                    .unwrap();
                stream
                    .launch_builder(&rk_q8)
                    .arg(&mut d_q_q8)
                    .arg(&d_norm)
                    .arg(&heads)
                    .arg(&mut d_k_q8)
                    .arg(&d_norm)
                    .arg(&d_v)
                    .arg(&mut keys_q8)
                    .arg(&mut vals_q8)
                    .arg(&kv_heads)
                    .arg(&eps)
                    .arg(&pos0)
                    .arg(&rope_base)
                    .arg(&neox)
                    .launch(cfg_rk)
                    .unwrap();
            }

            // Test prefill MMA fast g4d128 parity
            let mut out_f16 = stream.alloc_zeros::<f32>(tokens * qw).unwrap();
            let mut out_q8 = stream.alloc_zeros::<f32>(tokens * qw).unwrap();
            let count1 = 1i32;
            let pf_f16 = module
                .load_function("attention_prefill_mma_fast_g4d128_f16")
                .unwrap();
            let pf_q8 = module
                .load_function("attention_prefill_mma_fast_g4d128_q8")
                .unwrap();
            let cfg_pf = LaunchConfig {
                grid_dim: (kv_heads as u32, (tokens as u32).div_ceil(32), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(&pf_f16)
                    .arg(&d_q_f16)
                    .arg(&keys_f16)
                    .arg(&vals_f16)
                    .arg(&mut out_f16)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&tokens_i)
                    .arg(&count1)
                    .launch(cfg_pf)
                    .unwrap();
                stream
                    .launch_builder(&pf_q8)
                    .arg(&d_q_q8)
                    .arg(&keys_q8)
                    .arg(&vals_q8)
                    .arg(&mut out_q8)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&tokens_i)
                    .arg(&count1)
                    .launch(cfg_pf)
                    .unwrap();
            }
            let h_pf_f16 = stream.clone_dtoh(&out_f16).unwrap();
            let h_pf_q8 = stream.clone_dtoh(&out_q8).unwrap();
            let (cos_pf, err_pf) = cosine_and_max_abs(&h_pf_f16, &h_pf_q8);
            assert!(
                cos_pf >= 0.9999 && err_pf < 0.02,
                "prefill g4d128 neox={neox}: cos={cos_pf} max_abs={err_pf}"
            );

            // Compact row 39 -> row 20 on both F16 and Q8 (`copy_row`) and run decode MMA at pos=20!
            keys_f16.copy_row(&stream, 39, 20, kw).unwrap();
            vals_f16.copy_row(&stream, 39, 20, kw).unwrap();
            keys_q8.copy_row(&stream, 39, 20, kw).unwrap();
            vals_q8.copy_row(&stream, 39, 20, kw).unwrap();

            // Write one more decode step at pos=21 via _decode (device control)
            let d_ctrl = stream.clone_htod(&[0i32, 21i32, 0i32]).unwrap();
            let rkd_f16 = module
                .load_function("qkv_head_norm_rope_cache_decode_f16")
                .unwrap();
            let rkd_q8 = module
                .load_function("qkv_head_norm_rope_cache_decode_q8")
                .unwrap();
            let cfg_rkd = LaunchConfig {
                grid_dim: ((heads + kv_heads) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(&rkd_f16)
                    .arg(&mut d_q_f16)
                    .arg(&d_norm)
                    .arg(&heads)
                    .arg(&mut d_k_f16)
                    .arg(&d_norm)
                    .arg(&d_v)
                    .arg(&mut keys_f16)
                    .arg(&mut vals_f16)
                    .arg(&kv_heads)
                    .arg(&eps)
                    .arg(&d_ctrl)
                    .arg(&rope_base)
                    .arg(&neox)
                    .launch(cfg_rkd)
                    .unwrap();
                stream
                    .launch_builder(&rkd_q8)
                    .arg(&mut d_q_q8)
                    .arg(&d_norm)
                    .arg(&heads)
                    .arg(&mut d_k_q8)
                    .arg(&d_norm)
                    .arg(&d_v)
                    .arg(&mut keys_q8)
                    .arg(&mut vals_q8)
                    .arg(&kv_heads)
                    .arg(&eps)
                    .arg(&d_ctrl)
                    .arg(&rope_base)
                    .arg(&neox)
                    .launch(cfg_rkd)
                    .unwrap();
            }

            let row_chunks = 4i32;
            let mut part_f16 = stream
                .alloc_zeros::<f32>(heads as usize * row_chunks as usize * (dim as usize + 2))
                .unwrap();
            let mut part_q8 = stream
                .alloc_zeros::<f32>(heads as usize * row_chunks as usize * (dim as usize + 2))
                .unwrap();
            let mut dec_f16 = stream.alloc_zeros::<f32>(qw).unwrap();
            let mut dec_q8 = stream.alloc_zeros::<f32>(qw).unwrap();
            let dm_f16 = module
                .load_function("attention_decode_mma_decode_f16")
                .unwrap();
            let dm_q8 = module
                .load_function("attention_decode_mma_decode_q8")
                .unwrap();
            let comb = module
                .load_function("attention_combine_rows_decode")
                .unwrap();
            unsafe {
                stream
                    .launch_builder(&dm_f16)
                    .arg(&d_q_f16)
                    .arg(&keys_f16)
                    .arg(&vals_f16)
                    .arg(&mut part_f16)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&comb)
                    .arg(&part_f16)
                    .arg(&mut dec_f16)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();

                stream
                    .launch_builder(&dm_q8)
                    .arg(&d_q_q8)
                    .arg(&keys_q8)
                    .arg(&vals_q8)
                    .arg(&mut part_q8)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&comb)
                    .arg(&part_q8)
                    .arg(&mut dec_q8)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            let h_dec_f16 = stream.clone_dtoh(&dec_f16).unwrap();
            let h_dec_q8 = stream.clone_dtoh(&dec_q8).unwrap();
            let (cos_dec, err_dec) = cosine_and_max_abs(&h_dec_f16, &h_dec_q8);
            assert!(
                cos_dec >= 0.9999 && err_dec < 0.02,
                "decode_mma + copy_row neox={neox}: cos={cos_dec} max_abs={err_dec}"
            );

            // Also verify attention_split_group_decode_q8 parity!
            let sg_f16 = module
                .load_function("attention_split_group_decode_f16")
                .unwrap();
            let sg_q8 = module
                .load_function("attention_split_group_decode_q8")
                .unwrap();
            let comb_g = module
                .load_function("attention_combine_group_decode")
                .unwrap();
            unsafe {
                stream
                    .launch_builder(&sg_f16)
                    .arg(&d_q_f16)
                    .arg(&keys_f16)
                    .arg(&vals_f16)
                    .arg(&mut part_f16)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&comb_g)
                    .arg(&part_f16)
                    .arg(&mut dec_f16)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();

                stream
                    .launch_builder(&sg_q8)
                    .arg(&d_q_q8)
                    .arg(&keys_q8)
                    .arg(&vals_q8)
                    .arg(&mut part_q8)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&comb_g)
                    .arg(&part_q8)
                    .arg(&mut dec_q8)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            let h_sg_f16 = stream.clone_dtoh(&dec_f16).unwrap();
            let h_sg_q8 = stream.clone_dtoh(&dec_q8).unwrap();
            let (cos_sg, err_sg) = cosine_and_max_abs(&h_sg_f16, &h_sg_q8);
            assert!(
                cos_sg >= 0.9999 && err_sg < 0.02,
                "split_group_decode neox={neox}: cos={cos_sg} max_abs={err_sg}"
            );
        }

        // 2. Test rotary_factored_cache_kv_batch_q8 + attention_prefill_mma_fast_mha96_q8 (dim=96, neox=0/1)
        {
            let mha_heads = 6i32;
            let mha_dim = 96i32;
            let n_tok = 36usize;
            let n_tok_i = n_tok as i32;
            let w96 = (mha_heads * mha_dim) as usize;
            let w96_i = w96 as i32;
            let q96: Vec<f32> = (0..n_tok * w96)
                .map(|i| ((i * 41 % 83) as f32 - 41.0) * 0.04)
                .collect();
            let k96: Vec<f32> = (0..n_tok * w96)
                .map(|i| ((i * 59 % 79) as f32 - 39.0) * 0.05)
                .collect();
            let v96: Vec<f32> = (0..n_tok * w96)
                .map(|i| ((i * 31 % 73) as f32 - 36.0) * 0.03)
                .collect();
            let d_v96 = stream.clone_htod(&v96).unwrap();
            let rf_f16 = module
                .load_function("rotary_factored_cache_kv_batch_f16")
                .unwrap();
            let rf_q8 = module
                .load_function("rotary_factored_cache_kv_batch_q8")
                .unwrap();
            let mha96_f16 = module
                .load_function("attention_prefill_mma_fast_mha96_f16")
                .unwrap();
            let mha96_q8 = module
                .load_function("attention_prefill_mma_fast_mha96_q8")
                .unwrap();

            for neox in [0i32, 1i32] {
                let mut dq_f16 = stream.clone_htod(&q96).unwrap();
                let mut dk_f16 = stream.clone_htod(&k96).unwrap();
                let mut dq_q8 = stream.clone_htod(&q96).unwrap();
                let mut dk_q8 = stream.clone_htod(&k96).unwrap();
                let mut kf16 = KvBuffer::zeros(&stream, n_tok * w96, KvFormat::F16).unwrap();
                let mut vf16 = KvBuffer::zeros(&stream, n_tok * w96, KvFormat::F16).unwrap();
                let mut kq8 = KvBuffer::zeros(&stream, n_tok * w96, KvFormat::Q8).unwrap();
                let mut vq8 = KvBuffer::zeros(&stream, n_tok * w96, KvFormat::Q8).unwrap();

                let total_pairs = ((w96_i / 2 + w96_i / 2) as u32).div_ceil(256);
                let pos0 = 0i32;
                let null_factors = 0u64;
                let mag = 1.0f32;
                let cfg_rf = LaunchConfig {
                    grid_dim: (total_pairs, n_tok as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    stream
                        .launch_builder(&rf_f16)
                        .arg(&mut dq_f16)
                        .arg(&w96_i)
                        .arg(&mut dk_f16)
                        .arg(&d_v96)
                        .arg(&mut kf16)
                        .arg(&mut vf16)
                        .arg(&w96_i)
                        .arg(&mha_dim)
                        .arg(&pos0)
                        .arg(&rope_base)
                        .arg(&neox)
                        .arg(&null_factors)
                        .arg(&mag)
                        .launch(cfg_rf)
                        .unwrap();
                    stream
                        .launch_builder(&rf_q8)
                        .arg(&mut dq_q8)
                        .arg(&w96_i)
                        .arg(&mut dk_q8)
                        .arg(&d_v96)
                        .arg(&mut kq8)
                        .arg(&mut vq8)
                        .arg(&w96_i)
                        .arg(&mha_dim)
                        .arg(&pos0)
                        .arg(&rope_base)
                        .arg(&neox)
                        .arg(&null_factors)
                        .arg(&mag)
                        .launch(cfg_rf)
                        .unwrap();
                }

                let mut out96_f16 = stream.alloc_zeros::<f32>(n_tok * w96).unwrap();
                let mut out96_q8 = stream.alloc_zeros::<f32>(n_tok * w96).unwrap();
                let count1 = 1i32;
                let cfg96 = LaunchConfig {
                    grid_dim: (mha_heads as u32, (n_tok as u32).div_ceil(64), 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    stream
                        .launch_builder(&mha96_f16)
                        .arg(&dq_f16)
                        .arg(&kf16)
                        .arg(&vf16)
                        .arg(&mut out96_f16)
                        .arg(&mha_heads)
                        .arg(&mha_heads)
                        .arg(&n_tok_i)
                        .arg(&count1)
                        .launch(cfg96)
                        .unwrap();
                    stream
                        .launch_builder(&mha96_q8)
                        .arg(&dq_q8)
                        .arg(&kq8)
                        .arg(&vq8)
                        .arg(&mut out96_q8)
                        .arg(&mha_heads)
                        .arg(&mha_heads)
                        .arg(&n_tok_i)
                        .arg(&count1)
                        .launch(cfg96)
                        .unwrap();
                }
                let h96_f16 = stream.clone_dtoh(&out96_f16).unwrap();
                let h96_q8 = stream.clone_dtoh(&out96_q8).unwrap();
                let (cos96, err96) = cosine_and_max_abs(&h96_f16, &h96_q8);
                assert!(
                    cos96 >= 0.9999 && err96 < 0.02,
                    "rotary_factored + mha96 neox={neox}: cos={cos96} max_abs={err96}"
                );
            }
        }
    }

    #[test]
    fn q8_kv_backend_end_to_end_and_auto_vram_upgrade() {
        use crate::{
            Config,
            backend::Backend,
            cuda::{CudaBackend, CudaMatmul, CudaOptions, KvCacheType},
            slots::SlotBackend,
        };
        use std::path::Path;

        if super::super::nvrtc::ensure_libraries().is_err() {
            return;
        }
        let model_path = Path::new(
            "/media/loterio/workspace/workspace/gaia/local_inference_rust/palito/models/SmolLM2-135M-Instruct-Q4_K_M.gguf",
        );
        if !model_path.is_file() {
            return;
        }

        let cache_dir = std::env::temp_dir().join("palito-q8-kv-test-kcache");
        let cfg = Config {
            context_tokens: 512,
            batch_tokens: 64,
            prefill_chunk: 64,
            threads: 2,
        };
        let mut f16_be = CudaBackend::open(
            model_path,
            &cfg,
            CudaOptions {
                kernel_cache_dir: Some(cache_dir.clone()),
                matmul: CudaMatmul::Int8Fast,
                kv_cache: KvCacheType::F16,
                decode_graph: true,
                prefix_cache: true,
                slots: 2,
                ..CudaOptions::default()
            },
        )
        .unwrap();
        let mut q8_be = CudaBackend::open(
            model_path,
            &cfg,
            CudaOptions {
                kernel_cache_dir: Some(cache_dir.clone()),
                matmul: CudaMatmul::Int8Fast,
                kv_cache: KvCacheType::Q8_0,
                decode_graph: true,
                prefix_cache: true,
                slots: 2,
                ..CudaOptions::default()
            },
        )
        .unwrap();

        assert_eq!(f16_be.kv_cache_format(), "f16");
        assert_eq!(q8_be.kv_cache_format(), "q8_0");

        let f16_mem = f16_be.memory_usage().unwrap();
        let q8_mem = q8_be.memory_usage().unwrap();
        // Exact 9/16 = 56.25% (-43.75%) KV byte ratio!
        assert_eq!(
            q8_mem.kv_allocated_bytes * 16,
            f16_mem.kv_allocated_bytes * 9
        );

        let prompt = f16_be
            .tokenize("Explain how 8-bit groupwise KV cache quantization reduces memory bandwidth.")
            .unwrap();
        f16_be.evaluate(&prompt, 0).unwrap();
        q8_be.evaluate(&prompt, 0).unwrap();
        let (cos0, _) = cosine_and_max_abs(f16_be.logits().unwrap(), q8_be.logits().unwrap());
        assert!(cos0 >= 0.9995, "prefill logit cosine {cos0}");

        // Decode graph steps via evaluate_for_sampling + sample_greedy across slots
        let tok0_f16 = f16_be.sample_greedy().unwrap();
        let tok0_q8 = q8_be.sample_greedy().unwrap();
        assert_eq!(tok0_f16, tok0_q8);
        f16_be
            .evaluate_for_sampling(&[tok0_f16], prompt.len() as u32)
            .unwrap();
        q8_be
            .evaluate_for_sampling(&[tok0_q8], prompt.len() as u32)
            .unwrap();
        assert_eq!(
            f16_be.sample_greedy().unwrap(),
            q8_be.sample_greedy().unwrap()
        );

        // Slot 1 switch + independent evaluation
        f16_be.select_slot(1).unwrap();
        q8_be.select_slot(1).unwrap();
        let prompt2 = f16_be.tokenize("The quick brown fox jumps over").unwrap();
        f16_be.evaluate(&prompt2, 0).unwrap();
        q8_be.evaluate(&prompt2, 0).unwrap();
        let (cos_s1, _) = cosine_and_max_abs(f16_be.logits().unwrap(), q8_be.logits().unwrap());
        assert!(cos_s1 >= 0.9995, "slot 1 logit cosine {cos_s1}");
        assert_eq!(
            f16_be.sample_greedy().unwrap(),
            q8_be.sample_greedy().unwrap()
        );

        // Verify Auto VRAM fallback upgrades F16 -> Q8_0 before shrinking context!
        let tight_budget =
            (q8_mem.numerical_reservation_bytes + f16_mem.numerical_reservation_bytes) / 2;
        drop(f16_be);
        drop(q8_be);

        let auto_be = CudaBackend::open(
            model_path,
            &cfg,
            CudaOptions {
                kernel_cache_dir: Some(cache_dir.clone()),
                matmul: CudaMatmul::Int8Fast,
                kv_cache: KvCacheType::Auto,
                memory_limit_bytes: tight_budget,
                fit_context: true,
                decode_graph: true,
                slots: 2,
                ..CudaOptions::default()
            },
        )
        .unwrap();
        assert_eq!(auto_be.kv_cache_format(), "q8_0");
        assert_eq!(
            auto_be.info().context_tokens,
            512,
            "Auto Q8_0 upgrade should fit full 512 context without shrinking"
        );
        drop(auto_be);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn shared_kv_tree_attention_matches_reference_up_to_16k() {
        use cudarc::{
            driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg, sys},
            nvrtc::{CompileOptions, compile_ptx_with_opts},
        };

        if super::super::nvrtc::ensure_libraries().is_err() {
            return;
        }
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap();
        let minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap();
        if major < 8 {
            return;
        }

        let source = format!(
            "#define CUDA_PACKED_DECODE 1\n\
             #define CUDA_REGISTER_PREFILL 1\n\
             #define CUDA_NATIVE_HALF 1\n\
             #define CUDA_KV_F16 1\n\
             #define CUDA_KV_Q8 1\n\
             {}\n{}\n{}\n{}",
            include_str!("kernels.cu"),
            include_str!("prefill.cu"),
            include_str!("attention.cu"),
            include_str!("attention_mma.cu"),
        );
        let ptx = compile_ptx_with_opts(
            &source,
            CompileOptions {
                fmad: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .expect("NVRTC compile of shared-KV tree attention kernels");
        let module = ctx.load_module(ptx).unwrap();
        let stream = ctx.default_stream();

        let heads = 16i32;
        let kv_heads = 4i32;
        let dim = 128i32;
        let group = (heads / kv_heads) as u32;
        let qw = (heads * dim) as usize;
        let kw = (kv_heads * dim) as usize;
        let max_total = 16384 + 16;
        let row_chunks = 64i32;

        // Deterministic pseudo-random K, V up to 16,400 positions and Q up to 16 tree nodes,
        // with realistic key/value scale so softmax forms peaked attention distributions.
        let k_host: Vec<f32> = (0..max_total * kw)
            .map(|i| (((i.wrapping_mul(2654435761)) >> 16) as i16 as f32) * (1.0 / 32768.0) * 1.2)
            .collect();
        let v_host: Vec<f32> = (0..max_total * kw)
            .map(|i| {
                (((i.wrapping_mul(2246822519)) >> 16) as i16 as f32) * (1.0 / 32768.0) * 0.8 + 0.05
            })
            .collect();
        let q_host: Vec<f32> = (0..16 * qw)
            .map(|i| (((i.wrapping_mul(3266489917)) >> 16) as i16 as f32) * (1.0 / 32768.0) * 1.2)
            .collect();

        let d_q = stream.clone_htod(&q_host).unwrap();
        let d_k_f32 = stream.clone_htod(&k_host).unwrap();
        let d_v_f32 = stream.clone_htod(&v_host).unwrap();

        let mut keys_f16 = KvBuffer::zeros(&stream, max_total * kw, KvFormat::F16).unwrap();
        let mut vals_f16 = KvBuffer::zeros(&stream, max_total * kw, KvFormat::F16).unwrap();
        let mut keys_q8 = KvBuffer::zeros(&stream, max_total * kw, KvFormat::Q8).unwrap();
        let mut vals_q8 = KvBuffer::zeros(&stream, max_total * kw, KvFormat::Q8).unwrap();

        let cache_f16 = module.load_function("cache_kv_f16").unwrap();
        let cache_q8 = module.load_function("cache_kv_q8").unwrap();
        let kw_i = kw as i32;
        let zero_pos = 0i32;
        unsafe {
            stream
                .launch_builder(&cache_f16)
                .arg(&d_k_f32)
                .arg(&d_v_f32)
                .arg(&mut keys_f16)
                .arg(&mut vals_f16)
                .arg(&kw_i)
                .arg(&zero_pos)
                .launch(LaunchConfig {
                    grid_dim: ((kw as u32).div_ceil(256), max_total as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&cache_q8)
                .arg(&d_k_f32)
                .arg(&d_v_f32)
                .arg(&mut keys_q8)
                .arg(&mut vals_q8)
                .arg(&kw_i)
                .arg(&zero_pos)
                .launch(LaunchConfig {
                    grid_dim: ((kw as u32).div_ceil(256), max_total as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
        }

        let fn_tree_f32 = module.load_function("attention_tree").unwrap();
        let fn_tree_f16 = module.load_function("attention_tree_f16").unwrap();
        let fn_tree_q8 = module.load_function("attention_tree_q8").unwrap();
        let fn_pref_sh_f32 = module
            .load_function("attention_tree_prefix_shared")
            .unwrap();
        let fn_pref_sh_g_f32 = module
            .load_function("attention_tree_prefix_shared_graph")
            .unwrap();
        let fn_comb_f32 = module.load_function("attention_tree_combine").unwrap();
        let fn_comb_g_f32 = module
            .load_function("attention_tree_combine_graph")
            .unwrap();
        let fn_pref_mma_f16 = module
            .load_function("attention_tree_prefix_mma_f16")
            .unwrap();
        let fn_pref_mma_g_f16 = module
            .load_function("attention_tree_prefix_mma_graph_f16")
            .unwrap();
        let fn_comb_f16 = module.load_function("attention_tree_combine_f16").unwrap();
        let fn_comb_g_f16 = module
            .load_function("attention_tree_combine_graph_f16")
            .unwrap();
        let fn_pref_mma_q8 = module
            .load_function("attention_tree_prefix_mma_q8")
            .unwrap();
        let fn_pref_mma_g_q8 = module
            .load_function("attention_tree_prefix_mma_graph_q8")
            .unwrap();
        let fn_comb_q8 = module.load_function("attention_tree_combine_q8").unwrap();
        let fn_comb_g_q8 = module
            .load_function("attention_tree_combine_graph_q8")
            .unwrap();

        let mut partials = stream
            .alloc_zeros::<f32>(16 * heads as usize * row_chunks as usize * (dim as usize + 2))
            .unwrap();

        let make_branching_mask = |tlen: usize| -> Vec<u64> {
            let nodes: Vec<(u32, i8)> = match tlen {
                1 => vec![(10, -1)],
                6 => vec![(10, -1), (11, 0), (12, 0), (13, 1), (14, 1), (15, 2)],
                8 => vec![
                    (10, -1),
                    (11, 0),
                    (12, 0),
                    (13, 1),
                    (14, 3),
                    (15, 4),
                    (16, 5),
                    (17, 2),
                ],
                16 => vec![
                    (10, -1),
                    (11, 0),
                    (12, 0),
                    (13, 0),
                    (14, 1),
                    (15, 1),
                    (16, 4),
                    (17, 6),
                    (18, 7),
                    (19, 8),
                    (20, 5),
                    (21, 10),
                    (22, 2),
                    (23, 2),
                    (24, 12),
                    (25, 3),
                ],
                _ => unreachable!(),
            };
            let tree = crate::speculative::SpecTree::from_nodes(&nodes);
            tree.attn_mask[..tlen].to_vec()
        };

        let compute_prefix_ref = |prefix_len: usize| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
            let d = dim as usize;
            let h_cnt = heads as usize;
            let kvh_cnt = kv_heads as usize;
            let g_sz = h_cnt / kvh_cnt;
            let inv_sqrt = 1.0f64 / (d as f64).sqrt();
            let max_tlen = 16usize;
            let mut pref_max = vec![f64::NEG_INFINITY; max_tlen * h_cnt];
            let mut pref_sum = vec![0.0f64; max_tlen * h_cnt];
            let mut pref_acc = vec![0.0f64; max_tlen * h_cnt * d];
            for kvh in 0..kvh_cnt {
                for t in 0..prefix_len {
                    let k_slice = &k_host[(t * kvh_cnt + kvh) * d..(t * kvh_cnt + kvh + 1) * d];
                    let v_slice = &v_host[(t * kvh_cnt + kvh) * d..(t * kvh_cnt + kvh + 1) * d];
                    for tok in 0..max_tlen {
                        for g_off in 0..g_sz {
                            let h = kvh * g_sz + g_off;
                            let idx = tok * h_cnt + h;
                            let q_slice = &q_host[idx * d..(idx + 1) * d];
                            let mut dot = 0.0f64;
                            for i in 0..d {
                                dot += (q_slice[i] as f64) * (k_slice[i] as f64);
                            }
                            let sc = dot * inv_sqrt;
                            let m_old = pref_max[idx];
                            let m_new = m_old.max(sc);
                            let alpha = if m_old.is_finite() {
                                (m_old - m_new).exp()
                            } else {
                                0.0
                            };
                            let p = (sc - m_new).exp();
                            pref_max[idx] = m_new;
                            pref_sum[idx] = pref_sum[idx] * alpha + p;
                            let acc_slice = &mut pref_acc[idx * d..(idx + 1) * d];
                            for i in 0..d {
                                acc_slice[i] = acc_slice[i] * alpha + p * (v_slice[i] as f64);
                            }
                        }
                    }
                }
            }
            (pref_max, pref_sum, pref_acc)
        };

        let finish_cpu_ref = |prefix_len: usize,
                              tree_len: usize,
                              masks: &[u64],
                              pref_max: &[f64],
                              pref_sum: &[f64],
                              pref_acc: &[f64]|
         -> Vec<f32> {
            let d = dim as usize;
            let h_cnt = heads as usize;
            let kvh_cnt = kv_heads as usize;
            let g_sz = h_cnt / kvh_cnt;
            let inv_sqrt = 1.0f64 / (d as f64).sqrt();
            let mut out = vec![0.0f32; tree_len * h_cnt * d];
            for tok in 0..tree_len {
                let mask = masks[tok];
                for h in 0..h_cnt {
                    let kvh = h / g_sz;
                    let idx = tok * h_cnt + h;
                    let q_slice = &q_host[idx * d..(idx + 1) * d];
                    let mut m_cur = pref_max[idx];
                    let mut s_cur = pref_sum[idx];
                    let mut acc = pref_acc[idx * d..(idx + 1) * d].to_vec();
                    for j in 0..tree_len {
                        if ((mask >> j) & 1) == 0 {
                            continue;
                        }
                        let t = prefix_len + j;
                        let k_slice = &k_host[(t * kvh_cnt + kvh) * d..(t * kvh_cnt + kvh + 1) * d];
                        let v_slice = &v_host[(t * kvh_cnt + kvh) * d..(t * kvh_cnt + kvh + 1) * d];
                        let mut dot = 0.0f64;
                        for i in 0..d {
                            dot += (q_slice[i] as f64) * (k_slice[i] as f64);
                        }
                        let sc = dot * inv_sqrt;
                        let m_new = m_cur.max(sc);
                        let alpha = if m_cur.is_finite() {
                            (m_cur - m_new).exp()
                        } else {
                            0.0
                        };
                        let p = (sc - m_new).exp();
                        m_cur = m_new;
                        s_cur = s_cur * alpha + p;
                        for i in 0..d {
                            acc[i] = acc[i] * alpha + p * (v_slice[i] as f64);
                        }
                    }
                    let out_slice = &mut out[idx * d..(idx + 1) * d];
                    for i in 0..d {
                        out_slice[i] = (acc[i] / s_cur) as f32;
                    }
                }
            }
            out
        };

        for prefix_len in [0usize, 37, 512, 4096, 16384] {
            let (pref_max, pref_sum, pref_acc) = compute_prefix_ref(prefix_len);
            for tree_len in [1usize, 6, 8, 16] {
                let masks = make_branching_mask(tree_len);
                let expected = finish_cpu_ref(
                    prefix_len, tree_len, &masks, &pref_max, &pref_sum, &pref_acc,
                );
                let d_mask = stream.clone_htod(&masks).unwrap();
                let mask_ptr = d_mask.device_ptr(&stream).0;
                let d_ctrl = stream.clone_htod(&[0i32, prefix_len as i32, 0i32]).unwrap();
                let plen_i = prefix_len as i32;
                let tlen_i = tree_len as i32;
                let total_rows = (tree_len as u32) * group;
                let out_len = tree_len * qw;

                // 1. Online-softmax zero-dynamic-SMEM `attention_tree` (F32, F16, Q8_0)
                let mut out_tree_f32 = stream.alloc_zeros::<f32>(out_len).unwrap();
                let mut out_tree_f16 = stream.alloc_zeros::<f32>(out_len).unwrap();
                let mut out_tree_q8 = stream.alloc_zeros::<f32>(out_len).unwrap();
                let cfg_tree = LaunchConfig {
                    grid_dim: (heads as u32, tree_len as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    stream
                        .launch_builder(&fn_tree_f32)
                        .arg(&d_q)
                        .arg(&d_k_f32)
                        .arg(&d_v_f32)
                        .arg(&mut out_tree_f32)
                        .arg(&dim)
                        .arg(&heads)
                        .arg(&kv_heads)
                        .arg(&plen_i)
                        .arg(&tlen_i)
                        .arg(&d_mask)
                        .launch(cfg_tree)
                        .unwrap();
                    stream
                        .launch_builder(&fn_tree_f16)
                        .arg(&d_q)
                        .arg(&keys_f16)
                        .arg(&vals_f16)
                        .arg(&mut out_tree_f16)
                        .arg(&dim)
                        .arg(&heads)
                        .arg(&kv_heads)
                        .arg(&plen_i)
                        .arg(&tlen_i)
                        .arg(&d_mask)
                        .launch(cfg_tree)
                        .unwrap();
                    stream
                        .launch_builder(&fn_tree_q8)
                        .arg(&d_q)
                        .arg(&keys_q8)
                        .arg(&vals_q8)
                        .arg(&mut out_tree_q8)
                        .arg(&dim)
                        .arg(&heads)
                        .arg(&kv_heads)
                        .arg(&plen_i)
                        .arg(&tlen_i)
                        .arg(&d_mask)
                        .launch(cfg_tree)
                        .unwrap();
                }
                let h_tree_f32 = stream.clone_dtoh(&out_tree_f32).unwrap();
                let h_tree_f16 = stream.clone_dtoh(&out_tree_f16).unwrap();
                let h_tree_q8 = stream.clone_dtoh(&out_tree_q8).unwrap();
                let (cos_tf32, err_tf32) = cosine_and_max_abs(&expected, &h_tree_f32);
                let (cos_tf16, err_tf16) = cosine_and_max_abs(&expected, &h_tree_f16);
                assert!(
                    cos_tf32 >= 0.99999 && err_tf32 <= 1e-4,
                    "attention_tree F32 plen={prefix_len} tlen={tree_len}: cos={cos_tf32} err={err_tf32}"
                );
                assert!(
                    cos_tf16 >= 0.99999 && err_tf16 <= 1e-3,
                    "attention_tree F16 plen={prefix_len} tlen={tree_len}: cos={cos_tf16} err={err_tf16}"
                );

                // 2. Shared-Prefix Split-KV (`shared` F32 + `mma` F16 + `mma` Q8_0, both host & `_graph`)
                let mut out_sh_f32 = stream.alloc_zeros::<f32>(out_len).unwrap();
                let mut out_mma_f16 = stream.alloc_zeros::<f32>(out_len).unwrap();
                let mut out_mma_q8 = stream.alloc_zeros::<f32>(out_len).unwrap();
                let use_graph = (prefix_len + tree_len) % 2 == 1;
                unsafe {
                    if use_graph {
                        stream
                            .launch_builder(&fn_pref_sh_g_f32)
                            .arg(&d_q)
                            .arg(&d_k_f32)
                            .arg(&d_v_f32)
                            .arg(&mut partials)
                            .arg(&dim)
                            .arg(&heads)
                            .arg(&kv_heads)
                            .arg(&tlen_i)
                            .arg(&d_ctrl)
                            .launch(LaunchConfig {
                                grid_dim: (
                                    kv_heads as u32,
                                    row_chunks as u32,
                                    total_rows.div_ceil(16),
                                ),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            })
                            .unwrap();
                        stream
                            .launch_builder(&fn_comb_g_f32)
                            .arg(&d_q)
                            .arg(&d_k_f32)
                            .arg(&d_v_f32)
                            .arg(&partials)
                            .arg(&mut out_sh_f32)
                            .arg(&dim)
                            .arg(&heads)
                            .arg(&kv_heads)
                            .arg(&row_chunks)
                            .arg(&d_ctrl)
                            .arg(&tlen_i)
                            .arg(&mask_ptr)
                            .launch(cfg_tree)
                            .unwrap();
                    } else {
                        if prefix_len > 0 {
                            stream
                                .launch_builder(&fn_pref_sh_f32)
                                .arg(&d_q)
                                .arg(&d_k_f32)
                                .arg(&d_v_f32)
                                .arg(&mut partials)
                                .arg(&dim)
                                .arg(&heads)
                                .arg(&kv_heads)
                                .arg(&tlen_i)
                                .arg(&plen_i)
                                .launch(LaunchConfig {
                                    grid_dim: (
                                        kv_heads as u32,
                                        row_chunks as u32,
                                        total_rows.div_ceil(16),
                                    ),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                                .unwrap();
                        }
                        stream
                            .launch_builder(&fn_comb_f32)
                            .arg(&d_q)
                            .arg(&d_k_f32)
                            .arg(&d_v_f32)
                            .arg(&partials)
                            .arg(&mut out_sh_f32)
                            .arg(&dim)
                            .arg(&heads)
                            .arg(&kv_heads)
                            .arg(&row_chunks)
                            .arg(&plen_i)
                            .arg(&tlen_i)
                            .arg(&mask_ptr)
                            .launch(cfg_tree)
                            .unwrap();
                    }

                    // F16 MMA + combine
                    if use_graph {
                        stream
                            .launch_builder(&fn_pref_mma_g_f16)
                            .arg(&d_q)
                            .arg(&keys_f16)
                            .arg(&vals_f16)
                            .arg(&mut partials)
                            .arg(&dim)
                            .arg(&heads)
                            .arg(&kv_heads)
                            .arg(&tlen_i)
                            .arg(&d_ctrl)
                            .launch(LaunchConfig {
                                grid_dim: (
                                    kv_heads as u32,
                                    row_chunks as u32,
                                    total_rows.div_ceil(64),
                                ),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            })
                            .unwrap();
                        stream
                            .launch_builder(&fn_comb_g_f16)
                            .arg(&d_q)
                            .arg(&keys_f16)
                            .arg(&vals_f16)
                            .arg(&partials)
                            .arg(&mut out_mma_f16)
                            .arg(&dim)
                            .arg(&heads)
                            .arg(&kv_heads)
                            .arg(&row_chunks)
                            .arg(&d_ctrl)
                            .arg(&tlen_i)
                            .arg(&mask_ptr)
                            .launch(cfg_tree)
                            .unwrap();
                    } else {
                        if prefix_len > 0 {
                            stream
                                .launch_builder(&fn_pref_mma_f16)
                                .arg(&d_q)
                                .arg(&keys_f16)
                                .arg(&vals_f16)
                                .arg(&mut partials)
                                .arg(&dim)
                                .arg(&heads)
                                .arg(&kv_heads)
                                .arg(&tlen_i)
                                .arg(&plen_i)
                                .launch(LaunchConfig {
                                    grid_dim: (
                                        kv_heads as u32,
                                        row_chunks as u32,
                                        total_rows.div_ceil(64),
                                    ),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                                .unwrap();
                        }
                        stream
                            .launch_builder(&fn_comb_f16)
                            .arg(&d_q)
                            .arg(&keys_f16)
                            .arg(&vals_f16)
                            .arg(&partials)
                            .arg(&mut out_mma_f16)
                            .arg(&dim)
                            .arg(&heads)
                            .arg(&kv_heads)
                            .arg(&row_chunks)
                            .arg(&plen_i)
                            .arg(&tlen_i)
                            .arg(&mask_ptr)
                            .launch(cfg_tree)
                            .unwrap();
                    }

                    // Q8_0 MMA + combine
                    if use_graph {
                        stream
                            .launch_builder(&fn_pref_mma_g_q8)
                            .arg(&d_q)
                            .arg(&keys_q8)
                            .arg(&vals_q8)
                            .arg(&mut partials)
                            .arg(&dim)
                            .arg(&heads)
                            .arg(&kv_heads)
                            .arg(&tlen_i)
                            .arg(&d_ctrl)
                            .launch(LaunchConfig {
                                grid_dim: (
                                    kv_heads as u32,
                                    row_chunks as u32,
                                    total_rows.div_ceil(64),
                                ),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            })
                            .unwrap();
                        stream
                            .launch_builder(&fn_comb_g_q8)
                            .arg(&d_q)
                            .arg(&keys_q8)
                            .arg(&vals_q8)
                            .arg(&partials)
                            .arg(&mut out_mma_q8)
                            .arg(&dim)
                            .arg(&heads)
                            .arg(&kv_heads)
                            .arg(&row_chunks)
                            .arg(&d_ctrl)
                            .arg(&tlen_i)
                            .arg(&mask_ptr)
                            .launch(cfg_tree)
                            .unwrap();
                    } else {
                        if prefix_len > 0 {
                            stream
                                .launch_builder(&fn_pref_mma_q8)
                                .arg(&d_q)
                                .arg(&keys_q8)
                                .arg(&vals_q8)
                                .arg(&mut partials)
                                .arg(&dim)
                                .arg(&heads)
                                .arg(&kv_heads)
                                .arg(&tlen_i)
                                .arg(&plen_i)
                                .launch(LaunchConfig {
                                    grid_dim: (
                                        kv_heads as u32,
                                        row_chunks as u32,
                                        total_rows.div_ceil(64),
                                    ),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                                .unwrap();
                        }
                        stream
                            .launch_builder(&fn_comb_q8)
                            .arg(&d_q)
                            .arg(&keys_q8)
                            .arg(&vals_q8)
                            .arg(&partials)
                            .arg(&mut out_mma_q8)
                            .arg(&dim)
                            .arg(&heads)
                            .arg(&kv_heads)
                            .arg(&row_chunks)
                            .arg(&plen_i)
                            .arg(&tlen_i)
                            .arg(&mask_ptr)
                            .launch(cfg_tree)
                            .unwrap();
                    }
                }

                let h_sh_f32 = stream.clone_dtoh(&out_sh_f32).unwrap();
                let h_mma_f16 = stream.clone_dtoh(&out_mma_f16).unwrap();
                let h_mma_q8 = stream.clone_dtoh(&out_mma_q8).unwrap();

                let (cos_sf32, err_sf32) = cosine_and_max_abs(&expected, &h_sh_f32);
                let (cos_mf16, err_mf16) = cosine_and_max_abs(&expected, &h_mma_f16);
                let (cos_mq8_ref, err_mq8_ref) = cosine_and_max_abs(&h_tree_q8, &h_mma_q8);
                let (cos_mq8_f32, err_mq8_f32) = cosine_and_max_abs(&expected, &h_mma_q8);

                assert!(
                    cos_sf32 >= 0.99999 && err_sf32 <= 1e-4,
                    "tree_prefix_shared F32 plen={prefix_len} tlen={tree_len}: cos={cos_sf32} err={err_sf32}"
                );
                assert!(
                    cos_mf16 >= 0.99999 && err_mf16 <= 1e-3,
                    "tree_prefix_mma F16 plen={prefix_len} tlen={tree_len}: cos={cos_mf16} err={err_mf16}"
                );
                assert!(
                    cos_mq8_ref >= 0.99999 && err_mq8_ref <= 1e-3,
                    "tree_prefix_mma Q8 vs exact Q8 tree plen={prefix_len} tlen={tree_len}: cos={cos_mq8_ref} err={err_mq8_ref}"
                );
                assert!(
                    cos_mq8_f32 >= 0.9998 && err_mq8_f32 <= 1e-2,
                    "tree_prefix_mma Q8 vs F32 plen={prefix_len} tlen={tree_len}: cos={cos_mq8_f32} err={err_mq8_f32}"
                );
            }
        }
    }

    #[test]
    fn quest_sparse_attention_bitwise_short_and_needle_recall_f16_q8_graph() {
        use cudarc::driver::{CudaContext, LaunchConfig, sys};
        use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

        if super::super::nvrtc::ensure_libraries().is_err() {
            return;
        }
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap();
        let minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap();
        if major < 8 {
            return;
        }

        let source = format!(
            "#define CUDA_PACKED_DECODE 1\n\
             #define CUDA_REGISTER_PREFILL 1\n\
             #define CUDA_NATIVE_HALF 1\n\
             #define CUDA_KV_F16 1\n\
             #define CUDA_KV_Q8 1\n\
             {}\n{}\n{}\n{}",
            include_str!("kernels.cu"),
            include_str!("prefill.cu"),
            include_str!("attention.cu"),
            include_str!("attention_mma.cu"),
        );
        let ptx = compile_ptx_with_opts(
            &source,
            CompileOptions {
                fmad: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .expect("NVRTC compile of Quest sparse attention kernels");
        let module = ctx.load_module(ptx).unwrap();
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream().unwrap();

        let heads = 16i32;
        let kv_heads = 4i32;
        let dim = 128i32;
        let qw = (heads * dim) as usize;
        let kw = (kv_heads * dim) as usize;
        let max_count = 8192usize;
        let max_pages = max_count / 64;
        let budget_tokens = 2048i32;
        let budget_pages = (budget_tokens / 64) as usize;
        let row_chunks = 64i32;

        // Deterministic background haystack + strong planted needles at pages [0, 17, 63, 127].
        let mut q_host: Vec<f32> = (0..qw)
            .map(|i| (((i.wrapping_mul(1597334677)) >> 16) as i16 as f32) * (1.0 / 32768.0))
            .collect();
        for h in 0..(heads as usize) {
            let d = dim as usize;
            let norm: f32 = q_host[h * d..(h + 1) * d]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt();
            for x in &mut q_host[h * d..(h + 1) * d] {
                *x = *x / norm * (d as f32).sqrt();
            }
        }
        let mut k_host: Vec<f32> = (0..max_count * kw)
            .map(|i| (((i.wrapping_mul(2654435761)) >> 16) as i16 as f32) * (1.0 / 32768.0) * 0.35)
            .collect();
        let mut v_host: Vec<f32> = (0..max_count * kw)
            .map(|i| (((i.wrapping_mul(2246822519)) >> 16) as i16 as f32) * (1.0 / 32768.0) * 0.25)
            .collect();

        let needle_pages = [0usize, 17, 63, 127];
        for kvh in 0..(kv_heads as usize) {
            for (g_off, &page) in needle_pages.iter().enumerate() {
                let h = kvh * 4 + g_off;
                let pos = page * 64 + 13 + g_off * 7;
                let d = dim as usize;
                for c in 0..d {
                    k_host[(pos * (kv_heads as usize) + kvh) * d + c] = q_host[h * d + c] * 2.1;
                    v_host[(pos * (kv_heads as usize) + kvh) * d + c] =
                        ((h * 31 + c * 7 + 1) as f32).sin() * 2.5;
                }
            }
        }

        let d_q = stream.clone_htod(&q_host).unwrap();
        let d_k_f32 = stream.clone_htod(&k_host).unwrap();
        let d_v_f32 = stream.clone_htod(&v_host).unwrap();
        let mut keys_f16 = KvBuffer::zeros(&stream, max_count * kw, KvFormat::F16).unwrap();
        let mut vals_f16 = KvBuffer::zeros(&stream, max_count * kw, KvFormat::F16).unwrap();
        let mut keys_q8 = KvBuffer::zeros(&stream, max_count * kw, KvFormat::Q8).unwrap();
        let mut vals_q8 = KvBuffer::zeros(&stream, max_count * kw, KvFormat::Q8).unwrap();

        let cache_f16 = module.load_function("cache_kv_f16").unwrap();
        let cache_q8 = module.load_function("cache_kv_q8").unwrap();
        let kw_i = kw as i32;
        let zero_i = 0i32;
        unsafe {
            stream
                .launch_builder(&cache_f16)
                .arg(&d_k_f32)
                .arg(&d_v_f32)
                .arg(&mut keys_f16)
                .arg(&mut vals_f16)
                .arg(&kw_i)
                .arg(&zero_i)
                .launch(LaunchConfig {
                    grid_dim: ((kw as u32).div_ceil(256), max_count as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&cache_q8)
                .arg(&d_k_f32)
                .arg(&d_v_f32)
                .arg(&mut keys_q8)
                .arg(&mut vals_q8)
                .arg(&kw_i)
                .arg(&zero_i)
                .launch(LaunchConfig {
                    grid_dim: ((kw as u32).div_ceil(256), max_count as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
        }

        let fn_build_f16 = module.load_function("quest_build_page_bounds_f16").unwrap();
        let fn_build_q8 = module.load_function("quest_build_page_bounds_q8").unwrap();
        let fn_upd_f16 = module
            .load_function("quest_update_page_on_boundary_f16")
            .unwrap();
        let fn_upd_q8 = module
            .load_function("quest_update_page_on_boundary_q8")
            .unwrap();
        let fn_sel = module.load_function("quest_select_pages").unwrap();
        let _fn_sel_dec = module.load_function("quest_select_pages_decode").unwrap();
        let fn_dense_f16 = module.load_function("attention_decode_mma_f16").unwrap();
        let fn_dense_q8 = module.load_function("attention_decode_mma_q8").unwrap();
        let fn_sp_f16 = module
            .load_function("attention_decode_mma_sparse_f16")
            .unwrap();
        let fn_sp_dec_f16 = module
            .load_function("attention_decode_mma_sparse_decode_f16")
            .unwrap();
        let fn_sp_q8 = module
            .load_function("attention_decode_mma_sparse_q8")
            .unwrap();
        let fn_sp_dec_q8 = module
            .load_function("attention_decode_mma_sparse_decode_q8")
            .unwrap();
        let fn_comb = module.load_function("attention_combine_rows").unwrap();
        let fn_comb_sp = module
            .load_function("attention_combine_rows_sparse")
            .unwrap();
        let fn_comb_sp_dec = module
            .load_function("attention_combine_rows_sparse_decode")
            .unwrap();

        let bounds_len = max_pages * (kv_heads as usize) * 2 * (dim as usize);
        let mut bounds_f16 = stream.alloc_zeros::<u16>(bounds_len).unwrap();
        let mut bounds_q8 = stream.alloc_zeros::<u16>(bounds_len).unwrap();
        // Build pages [0 .. 126) via batch kernel, and build page 126 via boundary kernel!
        let init_pages = 126i32;
        unsafe {
            stream
                .launch_builder(&fn_build_f16)
                .arg(&keys_f16)
                .arg(&mut bounds_f16)
                .arg(&dim)
                .arg(&kv_heads)
                .arg(&zero_i)
                .arg(&init_pages)
                .launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, init_pages as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&fn_build_q8)
                .arg(&keys_q8)
                .arg(&mut bounds_q8)
                .arg(&dim)
                .arg(&kv_heads)
                .arg(&zero_i)
                .arg(&init_pages)
                .launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, init_pages as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
        }
        // Trigger boundary update at pos = 127 * 64 - 1 = 8127 (completes page 126).
        let boundary_ctrl = stream.clone_htod(&[0i32, 127 * 64 - 1, 0i32]).unwrap();
        unsafe {
            stream
                .launch_builder(&fn_upd_f16)
                .arg(&keys_f16)
                .arg(&mut bounds_f16)
                .arg(&dim)
                .arg(&kv_heads)
                .arg(&boundary_ctrl)
                .launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&fn_upd_q8)
                .arg(&keys_q8)
                .arg(&mut bounds_q8)
                .arg(&dim)
                .arg(&kv_heads)
                .arg(&boundary_ctrl)
                .launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
        }

        let mut partials = stream
            .alloc_zeros::<f32>((heads as usize) * (row_chunks as usize) * (dim as usize + 2))
            .unwrap();
        let mut sel_pages = stream
            .alloc_zeros::<i32>((kv_heads as usize) * budget_pages)
            .unwrap();

        // (a) Verify BIT-FOR-BIT identical output to dense attention for count <= budget_tokens!
        for count in [1i32, 63, 64, 65, 513, 2048] {
            let mut dense_f16 = stream.alloc_zeros::<f32>(qw).unwrap();
            let mut sparse_f16 = stream.alloc_zeros::<f32>(qw).unwrap();
            let mut dense_q8 = stream.alloc_zeros::<f32>(qw).unwrap();
            let mut sparse_q8 = stream.alloc_zeros::<f32>(qw).unwrap();
            let one_i = 1i32;
            unsafe {
                // Dense F16
                stream
                    .launch_builder(&fn_dense_f16)
                    .arg(&d_q)
                    .arg(&keys_f16)
                    .arg(&vals_f16)
                    .arg(&mut partials)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&count)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_comb)
                    .arg(&partials)
                    .arg(&mut dense_f16)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&count)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                // Sparse F16
                stream
                    .launch_builder(&fn_sel)
                    .arg(&d_q)
                    .arg(&bounds_f16)
                    .arg(&mut sel_pages)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&one_i)
                    .arg(&count)
                    .arg(&budget_tokens)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_sp_f16)
                    .arg(&d_q)
                    .arg(&keys_f16)
                    .arg(&vals_f16)
                    .arg(&mut partials)
                    .arg(&sel_pages)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&count)
                    .arg(&budget_tokens)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_comb_sp)
                    .arg(&partials)
                    .arg(&mut sparse_f16)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&count)
                    .arg(&budget_tokens)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();

                // Dense Q8_0 vs Sparse Q8_0
                stream
                    .launch_builder(&fn_dense_q8)
                    .arg(&d_q)
                    .arg(&keys_q8)
                    .arg(&vals_q8)
                    .arg(&mut partials)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&count)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_comb)
                    .arg(&partials)
                    .arg(&mut dense_q8)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&count)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_sel)
                    .arg(&d_q)
                    .arg(&bounds_q8)
                    .arg(&mut sel_pages)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&one_i)
                    .arg(&count)
                    .arg(&budget_tokens)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_sp_q8)
                    .arg(&d_q)
                    .arg(&keys_q8)
                    .arg(&vals_q8)
                    .arg(&mut partials)
                    .arg(&sel_pages)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&count)
                    .arg(&budget_tokens)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_comb_sp)
                    .arg(&partials)
                    .arg(&mut sparse_q8)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&count)
                    .arg(&budget_tokens)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            let h_df16 = stream.clone_dtoh(&dense_f16).unwrap();
            let h_sf16 = stream.clone_dtoh(&sparse_f16).unwrap();
            let h_dq8 = stream.clone_dtoh(&dense_q8).unwrap();
            let h_sq8 = stream.clone_dtoh(&sparse_q8).unwrap();
            for i in 0..qw {
                assert_eq!(
                    h_df16[i].to_bits(),
                    h_sf16[i].to_bits(),
                    "F16 bitwise mismatch at count={count} idx={i}: {} vs {}",
                    h_df16[i],
                    h_sf16[i]
                );
                assert_eq!(
                    h_dq8[i].to_bits(),
                    h_sq8[i].to_bits(),
                    "Q8 bitwise mismatch at count={count} idx={i}: {} vs {}",
                    h_dq8[i],
                    h_sq8[i]
                );
            }
        }

        // (b) At count = 8192 (pos = 8191), capture & replay CUDA Graph for F16 and Q8_0
        //     and verify 100% needle page selection [0, 17, 63, 127] + cosine >= 0.9999!
        let count_long = 8192i32;
        let mut dense_long_f16 = stream.alloc_zeros::<f32>(qw).unwrap();
        let mut dense_long_q8 = stream.alloc_zeros::<f32>(qw).unwrap();
        let mut graph_out_f16 = stream.alloc_zeros::<f32>(qw).unwrap();
        let mut graph_out_q8 = stream.alloc_zeros::<f32>(qw).unwrap();
        let mut sel_pages_q8 = stream
            .alloc_zeros::<i32>((kv_heads as usize) * budget_pages)
            .unwrap();
        let mut d_ctrl = stream.clone_htod(&[0i32, 0i32, 0i32]).unwrap();

        unsafe {
            stream
                .launch_builder(&fn_dense_f16)
                .arg(&d_q)
                .arg(&keys_f16)
                .arg(&vals_f16)
                .arg(&mut partials)
                .arg(&dim)
                .arg(&heads)
                .arg(&kv_heads)
                .arg(&count_long)
                .launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&fn_comb)
                .arg(&partials)
                .arg(&mut dense_long_f16)
                .arg(&dim)
                .arg(&row_chunks)
                .arg(&count_long)
                .launch(LaunchConfig {
                    grid_dim: (heads as u32, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();

            stream
                .launch_builder(&fn_dense_q8)
                .arg(&d_q)
                .arg(&keys_q8)
                .arg(&vals_q8)
                .arg(&mut partials)
                .arg(&dim)
                .arg(&heads)
                .arg(&kv_heads)
                .arg(&count_long)
                .launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&fn_comb)
                .arg(&partials)
                .arg(&mut dense_long_q8)
                .arg(&dim)
                .arg(&row_chunks)
                .arg(&count_long)
                .launch(LaunchConfig {
                    grid_dim: (heads as u32, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
        }
        stream.synchronize().unwrap();

        let fn_score_dec_f16 = module
            .load_function("quest_score_and_update_decode_f16")
            .unwrap();
        let fn_score_dec_q8 = module
            .load_function("quest_score_and_update_decode_q8")
            .unwrap();
        let fn_topk_dec = module.load_function("quest_topk_pages_decode").unwrap();
        let mut page_scores_f16 = stream
            .alloc_zeros::<f32>((kv_heads as usize) * 1024)
            .unwrap();
        let mut page_scores_q8 = stream
            .alloc_zeros::<f32>((kv_heads as usize) * 1024)
            .unwrap();

        // Capture full 128-CTA Quest decode pipeline (`quest_score_and_update_decode` +
        // `quest_topk_pages_decode` + `attention_decode_mma_sparse_decode` + `combine`)
        // inside a CUDA Graph, then update control[1] = 8191 and replay!
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .unwrap();
        unsafe {
            stream
                .launch_builder(&fn_score_dec_f16)
                .arg(&d_q)
                .arg(&keys_f16)
                .arg(&mut bounds_f16)
                .arg(&mut page_scores_f16)
                .arg(&dim)
                .arg(&heads)
                .arg(&kv_heads)
                .arg(&d_ctrl)
                .arg(&budget_tokens)
                .launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, 16, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&fn_topk_dec)
                .arg(&page_scores_f16)
                .arg(&mut sel_pages)
                .arg(&kv_heads)
                .arg(&d_ctrl)
                .arg(&budget_tokens)
                .launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&fn_sp_dec_f16)
                .arg(&d_q)
                .arg(&keys_f16)
                .arg(&vals_f16)
                .arg(&mut partials)
                .arg(&sel_pages)
                .arg(&dim)
                .arg(&heads)
                .arg(&kv_heads)
                .arg(&d_ctrl)
                .arg(&budget_tokens)
                .launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&fn_comb_sp_dec)
                .arg(&partials)
                .arg(&mut graph_out_f16)
                .arg(&dim)
                .arg(&row_chunks)
                .arg(&d_ctrl)
                .arg(&budget_tokens)
                .launch(LaunchConfig {
                    grid_dim: (heads as u32, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();

            stream
                .launch_builder(&fn_score_dec_q8)
                .arg(&d_q)
                .arg(&keys_q8)
                .arg(&mut bounds_q8)
                .arg(&mut page_scores_q8)
                .arg(&dim)
                .arg(&heads)
                .arg(&kv_heads)
                .arg(&d_ctrl)
                .arg(&budget_tokens)
                .launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, 16, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&fn_topk_dec)
                .arg(&page_scores_q8)
                .arg(&mut sel_pages_q8)
                .arg(&kv_heads)
                .arg(&d_ctrl)
                .arg(&budget_tokens)
                .launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&fn_sp_dec_q8)
                .arg(&d_q)
                .arg(&keys_q8)
                .arg(&vals_q8)
                .arg(&mut partials)
                .arg(&sel_pages_q8)
                .arg(&dim)
                .arg(&heads)
                .arg(&kv_heads)
                .arg(&d_ctrl)
                .arg(&budget_tokens)
                .launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream
                .launch_builder(&fn_comb_sp_dec)
                .arg(&partials)
                .arg(&mut graph_out_q8)
                .arg(&dim)
                .arg(&row_chunks)
                .arg(&d_ctrl)
                .arg(&budget_tokens)
                .launch(LaunchConfig {
                    grid_dim: (heads as u32, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
        }
        let graph = stream
            .end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
            .unwrap()
            .unwrap();

        stream
            .memcpy_htod(&[0i32, count_long - 1, 0i32], &mut d_ctrl)
            .unwrap();
        graph.launch().unwrap();
        stream.synchronize().unwrap();

        let h_sel_f16 = stream.clone_dtoh(&sel_pages).unwrap();
        let h_sel_q8 = stream.clone_dtoh(&sel_pages_q8).unwrap();
        for (fmt, h_sel) in [("F16", &h_sel_f16), ("Q8_0", &h_sel_q8)] {
            for kvh in 0..(kv_heads as usize) {
                let pages = &h_sel[kvh * budget_pages..(kvh + 1) * budget_pages];
                for w in pages.windows(2) {
                    assert!(
                        w[0] < w[1],
                        "{fmt} kvh={kvh}: selected pages must be strictly increasing without duplicates: {pages:?}"
                    );
                }
                assert_eq!(pages[budget_pages - 1], 127);
                for &np in &needle_pages {
                    assert!(
                        pages.contains(&(np as i32)),
                        "{fmt} kvh={kvh}: missed planted needle page {np} in {pages:?}"
                    );
                }
            }
        }

        let h_dense_f16 = stream.clone_dtoh(&dense_long_f16).unwrap();
        let h_graph_f16 = stream.clone_dtoh(&graph_out_f16).unwrap();
        let h_dense_q8 = stream.clone_dtoh(&dense_long_q8).unwrap();
        let h_graph_q8 = stream.clone_dtoh(&graph_out_q8).unwrap();
        let (cos_f16, err_f16) = cosine_and_max_abs(&h_dense_f16, &h_graph_f16);
        let (cos_q8, err_q8) = cosine_and_max_abs(&h_dense_q8, &h_graph_q8);
        assert!(
            cos_f16 >= 0.9999,
            "Quest F16 CUDA-Graph decode cosine={cos_f16} max_abs={err_f16}"
        );
        assert!(
            cos_q8 >= 0.9999,
            "Quest Q8_0 CUDA-Graph decode cosine={cos_q8} max_abs={err_q8}"
        );
    }

    #[test]
    fn q4_hadamard_orthogonality_and_gpu_kernels_match_f16() {
        use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, sys};
        use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

        if super::super::nvrtc::ensure_libraries().is_err() {
            return;
        }
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap();
        let minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap();
        if major < 8 {
            return;
        }

        let test_harness = r#"
extern "C" __global__ void test_fwht32_invariants(
    const float *x, float *out_unit_once, float *out_unit_twice,
    float *out_f4_once, float *out_mma_once) {
    int lane = threadIdx.x & 31;
    // 1. fwht32_unit(x) and fwht32_unit(fwht32_unit(x)) across 4 blocks of 32 (128 floats)
    for (int b = 0; b < 4; b++) {
        float v = x[b * 32 + lane];
        float w1 = fwht32_unit(v);
        float w2 = fwht32_unit(w1);
        out_unit_once[b * 32 + lane] = w1;
        out_unit_twice[b * 32 + lane] = w2;
    }
    // 2. fwht32_float4(v4) across all 128 floats
    float4 v4 = reinterpret_cast<const float4 *>(x)[lane];
    reinterpret_cast<float4 *>(out_f4_once)[lane] = fwht32_float4(v4);
    // 3. fwht32_mma_thread4 across row g=0 (lanes 0..3)
    int g = lane >> 2, t = lane & 3;
    for (int b = 0; b < 4; b++) {
        int d = 32 * b + 2 * t;
        float vm[8] = {
            x[d], x[d + 1], x[d + 8], x[d + 9],
            x[d + 16], x[d + 17], x[d + 24], x[d + 25],
        };
        fwht32_mma_thread4(vm, 0.17677669529663689f);
        if (g == 0) {
            out_mma_once[d] = vm[0];
            out_mma_once[d + 1] = vm[1];
            out_mma_once[d + 8] = vm[2];
            out_mma_once[d + 9] = vm[3];
            out_mma_once[d + 16] = vm[4];
            out_mma_once[d + 17] = vm[5];
            out_mma_once[d + 24] = vm[6];
            out_mma_once[d + 25] = vm[7];
        }
    }
}
"#;

        let source = format!(
            "#define CUDA_PACKED_DECODE 1\n\
             #define CUDA_REGISTER_PREFILL 1\n\
             #define CUDA_NATIVE_HALF 1\n\
             #define CUDA_KV_F16 1\n\
             #define CUDA_KV_Q8 1\n\
             #define CUDA_KV_Q4 1\n\
             {}\n{}\n{}\n{}\n{}",
            include_str!("kernels.cu"),
            include_str!("prefill.cu"),
            include_str!("attention.cu"),
            include_str!("attention_mma.cu"),
            test_harness,
        );
        let ptx = compile_ptx_with_opts(
            &source,
            CompileOptions {
                fmad: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .expect("NVRTC compile of F16 + Q8 + Q4 KV kernels");
        let module = ctx.load_module(ptx).unwrap();
        let stream = ctx.default_stream();

        // A. Verify exact orthogonality W(W(x)) == x and bit-equivalence of all 3 W helpers!
        {
            let x_host: Vec<f32> = (0..128)
                .map(|i| {
                    let base = ((i * 73 % 113) as f32 - 56.0) * 0.11;
                    // Include strong RoPE-like channel outliers!
                    if i % 32 == 0 || i % 32 == 1 {
                        base * 9.5
                    } else {
                        base
                    }
                })
                .collect();
            let d_x = stream.clone_htod(&x_host).unwrap();
            let mut d_u1 = stream.alloc_zeros::<f32>(128).unwrap();
            let mut d_u2 = stream.alloc_zeros::<f32>(128).unwrap();
            let mut d_f4 = stream.alloc_zeros::<f32>(128).unwrap();
            let mut d_mma = stream.alloc_zeros::<f32>(128).unwrap();
            let fn_fwht = module.load_function("test_fwht32_invariants").unwrap();
            unsafe {
                stream
                    .launch_builder(&fn_fwht)
                    .arg(&d_x)
                    .arg(&mut d_u1)
                    .arg(&mut d_u2)
                    .arg(&mut d_f4)
                    .arg(&mut d_mma)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            let h_u1 = stream.clone_dtoh(&d_u1).unwrap();
            let h_u2 = stream.clone_dtoh(&d_u2).unwrap();
            let h_f4 = stream.clone_dtoh(&d_f4).unwrap();
            let h_mma = stream.clone_dtoh(&d_mma).unwrap();
            // Energy conservation ||W x||_2 == ||x||_2 and involution W(W(x)) == x to < 1e-6!
            let norm_x: f64 = x_host.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let norm_u1: f64 = h_u1.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            assert!(
                (norm_x - norm_u1).abs() / norm_x < 1e-6,
                "norm mismatch: {norm_x} vs {norm_u1}"
            );
            let (_, err_inv) = cosine_and_max_abs(&x_host, &h_u2);
            let (_, err_f4) = cosine_and_max_abs(&h_u1, &h_f4);
            let (_, err_mma) = cosine_and_max_abs(&h_u1, &h_mma);
            assert!(err_inv < 1e-5, "W(W(x)) != x: max_abs={err_inv}");
            assert!(
                err_f4 < 1e-6,
                "fwht32_float4 != fwht32_unit: max_abs={err_f4}"
            );
            assert!(
                err_mma < 1e-6,
                "fwht32_mma_thread4 != fwht32_unit: max_abs={err_mma}"
            );
        }

        let splitmix_f32 = |seed: u64, i: usize| -> f32 {
            let mut z = seed.wrapping_add((i as u64).wrapping_mul(0x9e3779b97f4a7c15));
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            ((z >> 48) as i16 as f32) * (1.0 / 32768.0)
        };

        // B. Test Q4 prefill MMA, copy_row, decode MMA, split_group, warp128, tree MMA, & Quest sparse!
        let heads = 16i32;
        let kv_heads = 4i32;
        let dim = 128i32;
        let tokens = 40usize;
        let tokens_i = tokens as i32;
        let qw = (heads * dim) as usize;
        let kw = (kv_heads * dim) as usize;
        let eps = 1e-5f32;
        let rope_base = 500_000.0f32;

        // Realistic pseudo-random Q, K, V + strong channel outliers in head_norm weights
        // (post-RMSNorm RoPE channel outliers up to 6x, just like real LLMs!).
        let q_host: Vec<f32> = (0..tokens * qw)
            .map(|i| splitmix_f32(0x1234_5678, i) * 2.2)
            .collect();
        let k_host: Vec<f32> = (0..tokens * kw)
            .map(|i| splitmix_f32(0x8765_4321, i) * 2.2)
            .collect();
        let v_host: Vec<f32> = (0..tokens * kw)
            .map(|i| splitmix_f32(0xdead_beef, i) * 0.9 + 0.15)
            .collect();
        let norm_bytes: Vec<u8> = (0..dim as usize)
            .map(|i| {
                if i < 4 {
                    4.8f32
                } else {
                    0.8f32 + (i as f32) * 0.003
                }
            })
            .flat_map(f32::to_le_bytes)
            .collect();
        let d_norm = stream.clone_htod(&norm_bytes).unwrap();

        for neox in [0i32, 1i32] {
            let mut d_q_f16 = stream.clone_htod(&q_host).unwrap();
            let mut d_k_f16 = stream.clone_htod(&k_host).unwrap();
            let d_v = stream.clone_htod(&v_host).unwrap();
            let mut d_q_q4 = stream.clone_htod(&q_host).unwrap();
            let mut d_k_q4 = stream.clone_htod(&k_host).unwrap();

            let cap = 64usize;
            let mut keys_f16 = KvBuffer::zeros(&stream, cap * kw, KvFormat::F16).unwrap();
            let mut vals_f16 = KvBuffer::zeros(&stream, cap * kw, KvFormat::F16).unwrap();
            let mut keys_q4 = KvBuffer::zeros(&stream, cap * kw, KvFormat::Q4).unwrap();
            let mut vals_q4 = KvBuffer::zeros(&stream, cap * kw, KvFormat::Q4).unwrap();

            let pos0 = 0i32;
            let rk_f16 = module
                .load_function("qkv_head_norm_rope_cache_batch_f16")
                .unwrap();
            let rk_q4 = module
                .load_function("qkv_head_norm_rope_cache_batch_q4")
                .unwrap();
            let cfg_rk = LaunchConfig {
                grid_dim: ((heads + kv_heads) as u32, tokens as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(&rk_f16)
                    .arg(&mut d_q_f16)
                    .arg(&d_norm)
                    .arg(&heads)
                    .arg(&mut d_k_f16)
                    .arg(&d_norm)
                    .arg(&d_v)
                    .arg(&mut keys_f16)
                    .arg(&mut vals_f16)
                    .arg(&kv_heads)
                    .arg(&eps)
                    .arg(&pos0)
                    .arg(&rope_base)
                    .arg(&neox)
                    .launch(cfg_rk)
                    .unwrap();
                stream
                    .launch_builder(&rk_q4)
                    .arg(&mut d_q_q4)
                    .arg(&d_norm)
                    .arg(&heads)
                    .arg(&mut d_k_q4)
                    .arg(&d_norm)
                    .arg(&d_v)
                    .arg(&mut keys_q4)
                    .arg(&mut vals_q4)
                    .arg(&kv_heads)
                    .arg(&eps)
                    .arg(&pos0)
                    .arg(&rope_base)
                    .arg(&neox)
                    .launch(cfg_rk)
                    .unwrap();
            }

            // Prefill MMA fast4_g4d128 parity
            let mut out_f16 = stream.alloc_zeros::<f32>(tokens * qw).unwrap();
            let mut out_q4 = stream.alloc_zeros::<f32>(tokens * qw).unwrap();
            let count1 = 1i32;
            let pf_f16 = module
                .load_function("attention_prefill_mma_fast4_g4d128_f16")
                .unwrap();
            let pf_q4 = module
                .load_function("attention_prefill_mma_fast4_g4d128_q4")
                .unwrap();
            let cfg_pf = LaunchConfig {
                grid_dim: (kv_heads as u32, (tokens as u32).div_ceil(16), 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(&pf_f16)
                    .arg(&d_q_f16)
                    .arg(&keys_f16)
                    .arg(&vals_f16)
                    .arg(&mut out_f16)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&tokens_i)
                    .arg(&count1)
                    .launch(cfg_pf)
                    .unwrap();
                stream
                    .launch_builder(&pf_q4)
                    .arg(&d_q_q4)
                    .arg(&keys_q4)
                    .arg(&vals_q4)
                    .arg(&mut out_q4)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&tokens_i)
                    .arg(&count1)
                    .launch(cfg_pf)
                    .unwrap();
            }
            let h_pf_f16 = stream.clone_dtoh(&out_f16).unwrap();
            let h_pf_q4 = stream.clone_dtoh(&out_q4).unwrap();
            let (cos_pf, err_pf) = cosine_and_max_abs(&h_pf_f16, &h_pf_q4);

            // Also verify attention_warp128_q4 parity (exact FP32 SIMT over kv_q4)!
            let mut w128_f16 = stream.alloc_zeros::<f32>(tokens * qw).unwrap();
            let mut w128_q4 = stream.alloc_zeros::<f32>(tokens * qw).unwrap();
            let fn_w128_f16 = module.load_function("attention_warp128_f16").unwrap();
            let fn_w128_q4 = module.load_function("attention_warp128_q4").unwrap();
            unsafe {
                stream
                    .launch_builder(&fn_w128_f16)
                    .arg(&d_q_f16)
                    .arg(&keys_f16)
                    .arg(&vals_f16)
                    .arg(&mut w128_f16)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&count1)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, tokens as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_w128_q4)
                    .arg(&d_q_q4)
                    .arg(&keys_q4)
                    .arg(&vals_q4)
                    .arg(&mut w128_q4)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&count1)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, tokens as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            let h_w128_f16 = stream.clone_dtoh(&w128_f16).unwrap();
            let h_w128_q4 = stream.clone_dtoh(&w128_q4).unwrap();
            let (cos_mma_vs_simt, err_mma_vs_simt) = cosine_and_max_abs(&h_pf_q4, &h_w128_q4);
            let (cos_w128, _) = cosine_and_max_abs(&h_w128_f16, &h_w128_q4);
            assert!(
                cos_mma_vs_simt >= 0.99999 && err_mma_vs_simt < 6e-3,
                "Tensor-Core MMA Q4 != SIMT Q4 neox={neox}: cos={cos_mma_vs_simt} max_abs={err_mma_vs_simt}"
            );
            assert!(
                cos_pf >= 0.994,
                "prefill fast4_g4d128 Q4 neox={neox}: cos={cos_pf} max_abs={err_pf}"
            );
            assert!(cos_w128 >= 0.994, "warp128 Q4 neox={neox}: cos={cos_w128}");

            // Compact row 39 -> row 20 (`copy_row`) + decode step at pos=21 + decode_mma & split_group!
            keys_f16.copy_row(&stream, 39, 20, kw).unwrap();
            vals_f16.copy_row(&stream, 39, 20, kw).unwrap();
            keys_q4.copy_row(&stream, 39, 20, kw).unwrap();
            vals_q4.copy_row(&stream, 39, 20, kw).unwrap();

            let d_ctrl = stream.clone_htod(&[0i32, 21i32, 0i32]).unwrap();
            let rkd_f16 = module
                .load_function("qkv_head_norm_rope_cache_decode_f16")
                .unwrap();
            let rkd_q4 = module
                .load_function("qkv_head_norm_rope_cache_decode_q4")
                .unwrap();
            let cfg_rkd = LaunchConfig {
                grid_dim: ((heads + kv_heads) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(&rkd_f16)
                    .arg(&mut d_q_f16)
                    .arg(&d_norm)
                    .arg(&heads)
                    .arg(&mut d_k_f16)
                    .arg(&d_norm)
                    .arg(&d_v)
                    .arg(&mut keys_f16)
                    .arg(&mut vals_f16)
                    .arg(&kv_heads)
                    .arg(&eps)
                    .arg(&d_ctrl)
                    .arg(&rope_base)
                    .arg(&neox)
                    .launch(cfg_rkd)
                    .unwrap();
                stream
                    .launch_builder(&rkd_q4)
                    .arg(&mut d_q_q4)
                    .arg(&d_norm)
                    .arg(&heads)
                    .arg(&mut d_k_q4)
                    .arg(&d_norm)
                    .arg(&d_v)
                    .arg(&mut keys_q4)
                    .arg(&mut vals_q4)
                    .arg(&kv_heads)
                    .arg(&eps)
                    .arg(&d_ctrl)
                    .arg(&rope_base)
                    .arg(&neox)
                    .launch(cfg_rkd)
                    .unwrap();
            }

            let row_chunks = 4i32;
            let mut part_f16 = stream
                .alloc_zeros::<f32>(heads as usize * row_chunks as usize * (dim as usize + 2))
                .unwrap();
            let mut part_q4 = stream
                .alloc_zeros::<f32>(heads as usize * row_chunks as usize * (dim as usize + 2))
                .unwrap();
            let mut dec_f16 = stream.alloc_zeros::<f32>(qw).unwrap();
            let mut dec_q4 = stream.alloc_zeros::<f32>(qw).unwrap();
            let dm_f16 = module
                .load_function("attention_decode_mma_decode_f16")
                .unwrap();
            let dm_q4 = module
                .load_function("attention_decode_mma_decode_q4")
                .unwrap();
            let comb = module
                .load_function("attention_combine_rows_decode")
                .unwrap();
            let comb_q4 = module
                .load_function("attention_combine_rows_decode_q4")
                .unwrap();
            unsafe {
                stream
                    .launch_builder(&dm_f16)
                    .arg(&d_q_f16)
                    .arg(&keys_f16)
                    .arg(&vals_f16)
                    .arg(&mut part_f16)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&comb)
                    .arg(&part_f16)
                    .arg(&mut dec_f16)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();

                stream
                    .launch_builder(&dm_q4)
                    .arg(&d_q_q4)
                    .arg(&keys_q4)
                    .arg(&vals_q4)
                    .arg(&mut part_q4)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&comb_q4)
                    .arg(&part_q4)
                    .arg(&mut dec_q4)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            let h_dec_f16 = stream.clone_dtoh(&dec_f16).unwrap();
            let h_dec_q4_mma = stream.clone_dtoh(&dec_q4).unwrap();
            let (cos_dec, err_dec) = cosine_and_max_abs(&h_dec_f16, &h_dec_q4_mma);
            assert!(
                cos_dec >= 0.993,
                "decode_mma + copy_row Q4 neox={neox}: cos={cos_dec} max_abs={err_dec}"
            );

            // Verify attention_split_group_decode_q4 matches attention_decode_mma_decode_q4 to >= 0.99999!
            let sg_q4 = module
                .load_function("attention_split_group_decode_q4")
                .unwrap();
            let comb_g = module
                .load_function("attention_combine_group_decode")
                .unwrap();
            unsafe {
                stream
                    .launch_builder(&sg_q4)
                    .arg(&d_q_q4)
                    .arg(&keys_q4)
                    .arg(&vals_q4)
                    .arg(&mut part_q4)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&comb_g)
                    .arg(&part_q4)
                    .arg(&mut dec_q4)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&d_ctrl)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            let h_dec_q4_sg = stream.clone_dtoh(&dec_q4).unwrap();
            let (cos_dec_exact, err_dec_exact) = cosine_and_max_abs(&h_dec_q4_mma, &h_dec_q4_sg);
            assert!(
                cos_dec_exact >= 0.99999 && err_dec_exact < 3e-3,
                "decode_mma_q4 != split_group_q4 neox={neox}: cos={cos_dec_exact} err={err_dec_exact}"
            );

            // Verify tree_prefix_mma_q4 + tree_combine_q4 parity against F16!
            let prefix_len = 16i32;
            let tree_len = 6i32;
            let tree = crate::speculative::SpecTree::from_nodes(&[
                (10, -1),
                (11, 0),
                (12, 0),
                (13, 1),
                (14, 1),
                (15, 2),
            ]);
            let d_mask = stream.clone_htod(&tree.attn_mask[..6]).unwrap();
            let mask_ptr = d_mask.device_ptr(&stream).0;
            let mut tree_part_f16 = stream
                .alloc_zeros::<f32>(6 * heads as usize * row_chunks as usize * (dim as usize + 2))
                .unwrap();
            let mut tree_part_q4 = stream
                .alloc_zeros::<f32>(6 * heads as usize * row_chunks as usize * (dim as usize + 2))
                .unwrap();
            let mut tree_out_f16 = stream.alloc_zeros::<f32>(6 * qw).unwrap();
            let mut tree_out_q4 = stream.alloc_zeros::<f32>(6 * qw).unwrap();
            let tp_f16 = module
                .load_function("attention_tree_prefix_mma_f16")
                .unwrap();
            let tc_f16 = module.load_function("attention_tree_combine_f16").unwrap();
            let tp_q4 = module
                .load_function("attention_tree_prefix_mma_q4")
                .unwrap();
            let tc_q4 = module.load_function("attention_tree_combine_q4").unwrap();
            unsafe {
                stream
                    .launch_builder(&tp_f16)
                    .arg(&d_q_f16)
                    .arg(&keys_f16)
                    .arg(&vals_f16)
                    .arg(&mut tree_part_f16)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&tree_len)
                    .arg(&prefix_len)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&tc_f16)
                    .arg(&d_q_f16)
                    .arg(&keys_f16)
                    .arg(&vals_f16)
                    .arg(&tree_part_f16)
                    .arg(&mut tree_out_f16)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&row_chunks)
                    .arg(&prefix_len)
                    .arg(&tree_len)
                    .arg(&mask_ptr)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, tree_len as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();

                stream
                    .launch_builder(&tp_q4)
                    .arg(&d_q_q4)
                    .arg(&keys_q4)
                    .arg(&vals_q4)
                    .arg(&mut tree_part_q4)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&tree_len)
                    .arg(&prefix_len)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&tc_q4)
                    .arg(&d_q_q4)
                    .arg(&keys_q4)
                    .arg(&vals_q4)
                    .arg(&tree_part_q4)
                    .arg(&mut tree_out_q4)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&row_chunks)
                    .arg(&prefix_len)
                    .arg(&tree_len)
                    .arg(&mask_ptr)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, tree_len as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            let (cos_tree, _) = cosine_and_max_abs(
                &stream.clone_dtoh(&tree_out_f16).unwrap(),
                &stream.clone_dtoh(&tree_out_q4).unwrap(),
            );
            assert!(cos_tree >= 0.993, "tree MMA Q4 neox={neox}: cos={cos_tree}");
        }

        // C. Verify Quest sparse needle recall & cosine >= 0.9985 on rotated Q4 keys at 4096 context!
        {
            let max_count = 4096usize;
            let max_pages = max_count / 64;
            let budget_tokens = 1024i32;
            let budget_pages = (budget_tokens / 64) as usize;
            let row_chunks = 32i32;

            let mut q_sp: Vec<f32> = (0..qw).map(|i| splitmix_f32(0xa5a5_5a5a, i)).collect();
            for h in 0..(heads as usize) {
                let d = dim as usize;
                let norm: f32 = q_sp[h * d..(h + 1) * d]
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    .sqrt();
                for x in &mut q_sp[h * d..(h + 1) * d] {
                    *x = *x / norm * (d as f32).sqrt();
                }
            }
            let mut k_sp: Vec<f32> = (0..max_count * kw)
                .map(|i| splitmix_f32(0x1122_3344, i) * 0.35)
                .collect();
            let mut v_sp: Vec<f32> = (0..max_count * kw)
                .map(|i| splitmix_f32(0x5566_7788, i) * 0.25)
                .collect();
            let needle_pages = [0usize, 11, 37, 63];
            for kvh in 0..(kv_heads as usize) {
                for (g_off, &page) in needle_pages.iter().enumerate() {
                    let h = kvh * 4 + g_off;
                    let pos = page * 64 + 9 + g_off * 5;
                    let d = dim as usize;
                    for c in 0..d {
                        k_sp[(pos * (kv_heads as usize) + kvh) * d + c] = q_sp[h * d + c] * 2.2;
                        v_sp[(pos * (kv_heads as usize) + kvh) * d + c] =
                            splitmix_f32(0x99aa_bbcc, h * d + c) * 2.5;
                    }
                }
            }

            let d_q = stream.clone_htod(&q_sp).unwrap();
            let d_k = stream.clone_htod(&k_sp).unwrap();
            let d_v = stream.clone_htod(&v_sp).unwrap();
            let mut keys_f16 = KvBuffer::zeros(&stream, max_count * kw, KvFormat::F16).unwrap();
            let mut vals_f16 = KvBuffer::zeros(&stream, max_count * kw, KvFormat::F16).unwrap();
            let mut keys_q4 = KvBuffer::zeros(&stream, max_count * kw, KvFormat::Q4).unwrap();
            let mut vals_q4 = KvBuffer::zeros(&stream, max_count * kw, KvFormat::Q4).unwrap();
            let cache_f16 = module.load_function("cache_kv_f16").unwrap();
            let cache_q4 = module.load_function("cache_kv_q4").unwrap();
            let kw_i = kw as i32;
            let zero_i = 0i32;
            unsafe {
                stream
                    .launch_builder(&cache_f16)
                    .arg(&d_k)
                    .arg(&d_v)
                    .arg(&mut keys_f16)
                    .arg(&mut vals_f16)
                    .arg(&kw_i)
                    .arg(&zero_i)
                    .launch(LaunchConfig {
                        grid_dim: ((kw as u32).div_ceil(256), max_count as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&cache_q4)
                    .arg(&d_k)
                    .arg(&d_v)
                    .arg(&mut keys_q4)
                    .arg(&mut vals_q4)
                    .arg(&kw_i)
                    .arg(&zero_i)
                    .launch(LaunchConfig {
                        grid_dim: ((kw as u32).div_ceil(256), max_count as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }

            let mut bounds_q4 = stream
                .alloc_zeros::<u16>(max_pages * (kv_heads as usize) * 2 * (dim as usize))
                .unwrap();
            let mut scores_q4 = stream
                .alloc_zeros::<f32>((kv_heads as usize) * 1024)
                .unwrap();
            let mut sel_q4 = stream
                .alloc_zeros::<i32>((kv_heads as usize) * budget_pages)
                .unwrap();
            let mut partials = stream
                .alloc_zeros::<f32>((heads as usize) * (row_chunks as usize) * (dim as usize + 2))
                .unwrap();
            let mut out_f16 = stream.alloc_zeros::<f32>(qw).unwrap();
            let mut out_dense_q4 = stream.alloc_zeros::<f32>(qw).unwrap();
            let mut out_q4 = stream.alloc_zeros::<f32>(qw).unwrap();

            let fn_build_q4 = module.load_function("quest_build_page_bounds_q4").unwrap();
            let fn_score_q4 = module
                .load_function("quest_score_and_update_decode_q4")
                .unwrap();
            let fn_topk = module.load_function("quest_topk_pages_decode").unwrap();
            let fn_sp_q4 = module
                .load_function("attention_decode_mma_sparse_decode_q4")
                .unwrap();
            let fn_dense_f16 = module.load_function("attention_decode_mma_f16").unwrap();
            let fn_dense_q4 = module.load_function("attention_decode_mma_q4").unwrap();
            let fn_comb = module.load_function("attention_combine_rows").unwrap();
            let fn_comb_q4 = module.load_function("attention_combine_rows_q4").unwrap();
            let fn_comb_sp = module
                .load_function("attention_combine_rows_sparse_decode_q4")
                .unwrap();

            let init_pages = (max_pages - 1) as i32;
            let count_i = max_count as i32;
            let d_ctrl = stream.clone_htod(&[0i32, count_i - 1, 0i32]).unwrap();
            unsafe {
                stream
                    .launch_builder(&fn_dense_f16)
                    .arg(&d_q)
                    .arg(&keys_f16)
                    .arg(&vals_f16)
                    .arg(&mut partials)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&count_i)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_comb)
                    .arg(&partials)
                    .arg(&mut out_f16)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&count_i)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();

                stream
                    .launch_builder(&fn_dense_q4)
                    .arg(&d_q)
                    .arg(&keys_q4)
                    .arg(&vals_q4)
                    .arg(&mut partials)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&count_i)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_comb_q4)
                    .arg(&partials)
                    .arg(&mut out_dense_q4)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&count_i)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();

                stream
                    .launch_builder(&fn_build_q4)
                    .arg(&keys_q4)
                    .arg(&mut bounds_q4)
                    .arg(&dim)
                    .arg(&kv_heads)
                    .arg(&zero_i)
                    .arg(&init_pages)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, init_pages as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_score_q4)
                    .arg(&d_q)
                    .arg(&keys_q4)
                    .arg(&mut bounds_q4)
                    .arg(&mut scores_q4)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&d_ctrl)
                    .arg(&budget_tokens)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, 16, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_topk)
                    .arg(&scores_q4)
                    .arg(&mut sel_q4)
                    .arg(&kv_heads)
                    .arg(&d_ctrl)
                    .arg(&budget_tokens)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_sp_q4)
                    .arg(&d_q)
                    .arg(&keys_q4)
                    .arg(&vals_q4)
                    .arg(&mut partials)
                    .arg(&sel_q4)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&d_ctrl)
                    .arg(&budget_tokens)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_comb_sp)
                    .arg(&partials)
                    .arg(&mut out_q4)
                    .arg(&dim)
                    .arg(&row_chunks)
                    .arg(&d_ctrl)
                    .arg(&budget_tokens)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }

            let h_sel_q4 = stream.clone_dtoh(&sel_q4).unwrap();
            for kvh in 0..(kv_heads as usize) {
                let pages = &h_sel_q4[kvh * budget_pages..(kvh + 1) * budget_pages];
                for &np in &needle_pages {
                    assert!(
                        pages.contains(&(np as i32)),
                        "Q4 Quest kvh={kvh}: missed planted needle page {np} in {pages:?}"
                    );
                }
            }
            let h_out_f16 = stream.clone_dtoh(&out_f16).unwrap();
            let h_out_dq4 = stream.clone_dtoh(&out_dense_q4).unwrap();
            let h_out_sq4 = stream.clone_dtoh(&out_q4).unwrap();
            let (cos_sp_vs_dq4, err_sp_vs_dq4) = cosine_and_max_abs(&h_out_dq4, &h_out_sq4);
            let (cos_sp_q4, err_sp_q4) = cosine_and_max_abs(&h_out_f16, &h_out_sq4);
            assert!(
                cos_sp_vs_dq4 >= 0.99999,
                "Quest Q4_0 vs Dense Q4_0 cosine={cos_sp_vs_dq4} max_abs={err_sp_vs_dq4}"
            );
            assert!(
                cos_sp_q4 >= 0.995,
                "Quest Q4_0 vs Dense F16 cosine={cos_sp_q4} max_abs={err_sp_q4}"
            );

            // Verify NaN/Inf poison preservation through kv_store_q4_warp + both SIMT & MMA!
            let mut poison_k = vec![0.25f32; 4 * kw];
            poison_k[13] = f32::INFINITY;
            let d_pk = stream.clone_htod(&poison_k).unwrap();
            let d_pv = stream.clone_htod(&vec![0.1f32; 4 * kw]).unwrap();
            let mut pk_q4 = KvBuffer::zeros(&stream, 4 * kw, KvFormat::Q4).unwrap();
            let mut pv_q4 = KvBuffer::zeros(&stream, 4 * kw, KvFormat::Q4).unwrap();
            unsafe {
                stream
                    .launch_builder(&cache_q4)
                    .arg(&d_pk)
                    .arg(&d_pv)
                    .arg(&mut pk_q4)
                    .arg(&mut pv_q4)
                    .arg(&kw_i)
                    .arg(&zero_i)
                    .launch(LaunchConfig {
                        grid_dim: ((kw as u32).div_ceil(256), 4, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            let mut pout_simt = stream.alloc_zeros::<f32>(4 * qw).unwrap();
            let mut pout_mma = stream.alloc_zeros::<f32>(4 * qw).unwrap();
            let n4_i = 4i32;
            let c1_i = 1i32;
            let fn_w128_q4 = module.load_function("attention_warp128_q4").unwrap();
            let fn_pf4_q4 = module
                .load_function("attention_prefill_mma_fast4_g4d128_q4")
                .unwrap();
            unsafe {
                stream
                    .launch_builder(&fn_w128_q4)
                    .arg(&d_q)
                    .arg(&pk_q4)
                    .arg(&pv_q4)
                    .arg(&mut pout_simt)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&c1_i)
                    .launch(LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                stream
                    .launch_builder(&fn_pf4_q4)
                    .arg(&d_q)
                    .arg(&pk_q4)
                    .arg(&pv_q4)
                    .arg(&mut pout_mma)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&n4_i)
                    .arg(&c1_i)
                    .launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            assert!(
                stream.clone_dtoh(&pout_simt).unwrap()[..128]
                    .iter()
                    .any(|x| !x.is_finite()),
                "Q4 SIMT attention must propagate non-finite KV poison"
            );
            assert!(
                stream.clone_dtoh(&pout_mma).unwrap()[..128]
                    .iter()
                    .any(|x| !x.is_finite()),
                "Q4 MMA attention must propagate non-finite KV poison"
            );
        }
    }

    #[test]
    fn q4_kv_backend_end_to_end_and_3_tier_auto_vram_cascade() {
        use crate::{
            Config,
            backend::Backend,
            cuda::{CudaBackend, CudaMatmul, CudaOptions, KvCacheType},
            slots::SlotBackend,
        };
        use std::path::Path;

        if super::super::nvrtc::ensure_libraries().is_err() {
            return;
        }
        let model_path = Path::new(
            "/media/loterio/workspace/workspace/gaia/local_inference_rust/palito/models/SmolLM2-135M-Instruct-Q4_K_M.gguf",
        );
        if !model_path.is_file() {
            return;
        }

        let cache_dir = std::env::temp_dir().join("palito-q4-kv-test-kcache");
        let cfg = Config {
            context_tokens: 512,
            batch_tokens: 64,
            prefill_chunk: 64,
            threads: 2,
        };
        let mut f16_be = CudaBackend::open(
            model_path,
            &cfg,
            CudaOptions {
                kernel_cache_dir: Some(cache_dir.clone()),
                matmul: CudaMatmul::Int8Fast,
                kv_cache: KvCacheType::F16,
                decode_graph: true,
                prefix_cache: true,
                slots: 2,
                ..CudaOptions::default()
            },
        )
        .unwrap();
        let q8_be = CudaBackend::open(
            model_path,
            &cfg,
            CudaOptions {
                kernel_cache_dir: Some(cache_dir.clone()),
                matmul: CudaMatmul::Int8Fast,
                kv_cache: KvCacheType::Q8_0,
                decode_graph: true,
                prefix_cache: true,
                slots: 2,
                ..CudaOptions::default()
            },
        )
        .unwrap();
        let mut q4_be = CudaBackend::open(
            model_path,
            &cfg,
            CudaOptions {
                kernel_cache_dir: Some(cache_dir.clone()),
                matmul: CudaMatmul::Int8Fast,
                kv_cache: KvCacheType::Q4_0,
                decode_graph: true,
                prefix_cache: true,
                slots: 2,
                ..CudaOptions::default()
            },
        )
        .unwrap();

        assert_eq!(f16_be.kv_cache_format(), "f16");
        assert_eq!(q8_be.kv_cache_format(), "q8_0");
        assert_eq!(q4_be.kv_cache_format(), "q4_0");

        let f16_mem = f16_be.memory_usage().unwrap();
        let q8_mem = q8_be.memory_usage().unwrap();
        let q4_mem = q4_be.memory_usage().unwrap();
        // Exact 5/16 = 31.25% (-68.75% vs F16) and 5/9 (-44.44% vs Q8_0) KV byte ratio!
        assert_eq!(
            q4_mem.kv_allocated_bytes * 16,
            f16_mem.kv_allocated_bytes * 5
        );
        assert_eq!(q4_mem.kv_allocated_bytes * 9, q8_mem.kv_allocated_bytes * 5);

        let prompt = f16_be
            .tokenize("Explain how Walsh-Hadamard 4-bit KV cache quantization eliminates channel outliers.")
            .unwrap();
        f16_be.evaluate(&prompt, 0).unwrap();
        q4_be.evaluate(&prompt, 0).unwrap();
        let (cos0, _) = cosine_and_max_abs(f16_be.logits().unwrap(), q4_be.logits().unwrap());
        assert!(
            cos0 >= 0.985,
            "SmolLM2-135M (30L dim=64) Q4 prefill logit cosine {cos0}"
        );

        // Decode graph steps via evaluate_for_sampling + sample_greedy + slot switching
        let tok0_f16 = f16_be.sample_greedy().unwrap();
        let tok0_q4 = q4_be.sample_greedy().unwrap();
        assert_eq!(tok0_f16, tok0_q4);
        f16_be
            .evaluate_for_sampling(&[tok0_f16], prompt.len() as u32)
            .unwrap();
        q4_be
            .evaluate_for_sampling(&[tok0_q4], prompt.len() as u32)
            .unwrap();
        assert_eq!(
            f16_be.sample_greedy().unwrap(),
            q4_be.sample_greedy().unwrap()
        );

        f16_be.select_slot(1).unwrap();
        q4_be.select_slot(1).unwrap();
        let prompt2 = f16_be.tokenize("The quick brown fox jumps over").unwrap();
        f16_be.evaluate(&prompt2, 0).unwrap();
        q4_be.evaluate(&prompt2, 0).unwrap();
        let (cos_s1, _) = cosine_and_max_abs(f16_be.logits().unwrap(), q4_be.logits().unwrap());
        assert!(
            cos_s1 >= 0.985,
            "SmolLM2-135M (30L dim=64) Q4 slot 1 logit cosine {cos_s1}"
        );

        // Verify 3-tier Auto VRAM cascade (F16 -> Q8_0 -> Q4_0):
        // Budget between Q4_0 and Q8_0 reservations must select Q4_0 and preserve full 512 context!
        let q4_tight_budget =
            (q4_mem.numerical_reservation_bytes + q8_mem.numerical_reservation_bytes) / 2;
        // And under that same tight budget, explicit F16 must shrink context to ~1/3.2x (~0 or 256),
        // whereas Auto cascades to Q4_0 and keeps 100% of 512 context (3.2x KV density)!
        drop(f16_be);
        drop(q8_be);
        drop(q4_be);

        let auto_q4 = CudaBackend::open(
            model_path,
            &cfg,
            CudaOptions {
                kernel_cache_dir: Some(cache_dir.clone()),
                matmul: CudaMatmul::Int8Fast,
                kv_cache: KvCacheType::Auto,
                memory_limit_bytes: q4_tight_budget,
                fit_context: true,
                decode_graph: true,
                slots: 2,
                ..CudaOptions::default()
            },
        )
        .unwrap();
        assert_eq!(auto_q4.kv_cache_format(), "q4_0");
        assert_eq!(
            auto_q4.info().context_tokens,
            512,
            "Auto 3-tier cascade (F16 -> Q8_0 -> Q4_0) should fit full 512 context without shrinking"
        );
        drop(auto_q4);

        // Also test Q4_0 + --sparse-kv (`sparse_kv_tokens: Some(256)`) end-to-end with decode graph!
        let mut q4_sparse = CudaBackend::open(
            model_path,
            &cfg,
            CudaOptions {
                kernel_cache_dir: Some(cache_dir.clone()),
                matmul: CudaMatmul::Int8Fast,
                kv_cache: KvCacheType::Q4_0,
                sparse_kv_tokens: Some(256),
                decode_graph: true,
                ..CudaOptions::default()
            },
        )
        .unwrap();
        q4_sparse.evaluate(&prompt, 0).unwrap();
        let t0 = q4_sparse.sample_greedy().unwrap();
        assert_eq!(t0, tok0_f16);
        q4_sparse
            .evaluate_for_sampling(&[t0], prompt.len() as u32)
            .unwrap();
        let _ = q4_sparse.sample_greedy().unwrap();
        drop(q4_sparse);

        let _ = std::fs::remove_dir_all(&cache_dir);
    }
}
