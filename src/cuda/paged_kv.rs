//! `DualStateArena` Pool A: 16-token Paged Hadamard-Rotated `K4V4` / `FP8` KV cache,
//! sequential-extent CoW page allocator, content-addressed radix prefix block table,
//! optional 64-token exact FP16 hot-tail ring buffer, and `sm_120` Flash-Decoding.

use super::{cache, failure, nvrtc};
use crate::{Result, transformer::invalid};
use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys},
    nvrtc::CompileOptions,
};
use std::{
    collections::{BTreeMap, HashMap},
    hash::{BuildHasherDefault, Hasher},
    path::Path,
    sync::Arc,
};

/// Tokens per physical KV page (`DualStateArena` Pool A canonical block size).
pub const PAGE_TOKENS: usize = 16;

/// Capacity of the optional exact-FP16 hot-tail ring buffer (`4` pages = `64` tokens).
pub const HOT_TAIL_CAP: usize = 64;

/// Maximum speculative verification query batch (`M <= 64`) for `[u64; 64]` tree masks.
pub const MAX_SPEC_TREE_TOKENS: usize = 64;

const PAGED_KV_CU: &str = include_str!("paged_kv.cu");

/// Quantization and rotation format for sealed 16-token physical KV pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPageFormat {
    /// Inline warp `FWHT` rotated `K` + symmetric `INT4` (`[-7..7]` + FP16 absmax/7 scale)
    /// and unrotated symmetric `INT4` `V` (`544 B/tok/layer` @ `4KV, d=128`, `3.76x` compression).
    K4V4Hadamard,
    /// Inline warp `FWHT` rotated `K` + `FP8 E4M3` (`amax/448` FP16 scale) and unrotated
    /// `FP8 E4M3` `V` (`1,088 B/tok/layer` @ `4KV, d=128`, `1.88x` compression).
    Fp8E4M3Hadamard,
    /// Unrotated exact `FP16` `K` and `V` (`2,048 B/tok/layer` @ `4KV, d=128`, `1.0x` vs FP16),
    /// matching `KvFormat::F16` precision for zero-copy multi-slot paged server KV pooling.
    Fp16,
}

impl KvPageFormat {
    /// Physical bytes for one `(16-token page, kv_head)` slab.
    #[inline]
    pub const fn page_head_bytes(self, head_dim: usize) -> usize {
        match self {
            Self::K4V4Hadamard => PAGE_TOKENS * head_dim + 128,
            Self::Fp8E4M3Hadamard => 2 * PAGE_TOKENS * head_dim + 256,
            Self::Fp16 => 4 * PAGE_TOKENS * head_dim,
        }
    }

    /// Physical bytes per token across all `n_kv_heads` of one transformer layer.
    #[inline]
    pub const fn bytes_per_token_per_layer(self, n_kv_heads: usize, head_dim: usize) -> usize {
        (self.page_head_bytes(head_dim) * n_kv_heads) / PAGE_TOKENS
    }

    /// Compression factor relative to a contiguous FP16 KV cache (`4 * n_kv_heads * head_dim` B/tok).
    #[inline]
    pub fn compression_ratio_vs_fp16(self, n_kv_heads: usize, head_dim: usize) -> f64 {
        let fp16_bytes = (4 * n_kv_heads * head_dim) as f64;
        fp16_bytes / (self.bytes_per_token_per_layer(n_kv_heads, head_dim) as f64)
    }

    #[inline]
    const fn is_fp8(self) -> i32 {
        match self {
            Self::K4V4Hadamard | Self::Fp16 => 0,
            Self::Fp8E4M3Hadamard => 1,
        }
    }
}

/// Maximum 16-token-aligned prefix tokens that may be restored for a prompt of length
/// `prompt_len`, leaving at least 1 final token to evaluate for next-token logits.
#[inline]
pub const fn clamp_prefix_tokens(prompt_len: usize) -> usize {
    (prompt_len.saturating_sub(1) / PAGE_TOKENS) * PAGE_TOKENS
}

/// Adaptive active split count for `paged_attention_decode_slots_fp16` (mirrors
/// `pkv_fp16_active_splits` in `paged_kv.cu`). Enforces at least 8 pages (128 tokens)
/// per active split while keeping the CUDA Graph launch grid (`max_splits`) constant.
#[inline]
pub const fn fp16_decode_active_splits(seq_len: usize, max_splits: usize) -> usize {
    if seq_len == 0 || max_splits == 0 {
        return 0;
    }
    if max_splits == 1 {
        return 1;
    }
    let num_blocks = seq_len.div_ceil(PAGE_TOKENS);
    let wanted = num_blocks.div_ceil(8);
    if wanted < max_splits {
        wanted
    } else {
        max_splits
    }
}

/// Validates `--kv-pool-fraction` (must be finite and in `0.1..=0.9`).
pub fn validate_kv_pool_fraction(fraction: f32) -> Result<f32> {
    if !fraction.is_finite() || !(0.1..=0.9).contains(&fraction) {
        return Err(invalid(
            "--kv-pool-fraction must be between 0.1 and 0.9",
        ));
    }
    Ok(fraction)
}

/// Computes the physical page budget (`max_pages`) for a shared `PagedKvArena`.
///
/// - `kv_pool_fraction == None` (default): bounded by `slots * ceil(context_tokens / 16)`
///   so desktop/workstation users never get an unconditional 72% VRAM lockup.
/// - `kv_pool_fraction == Some(frac)` (`0.1..=0.9`): allocates `floor(available_kv_bytes * frac)`
///   bytes worth of pages across all layers (at least `ceil(context_tokens / 16)` pages when
///   `available_kv_bytes` permits, otherwise fails cleanly).
pub fn compute_paged_kv_max_pages(
    slots: usize,
    context_tokens: usize,
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    format: KvPageFormat,
    kv_pool_fraction: Option<f32>,
    available_kv_bytes: u64,
) -> Result<usize> {
    if slots == 0 || context_tokens == 0 || n_layers == 0 || n_kv_heads == 0 || head_dim == 0 {
        return Err(invalid("paged KV sizing requires positive dimensions"));
    }
    let pages_per_slot = context_tokens.div_ceil(PAGE_TOKENS);
    let bytes_per_page = (n_layers as u64)
        .checked_mul(n_kv_heads as u64)
        .and_then(|n| n.checked_mul(format.page_head_bytes(head_dim) as u64))
        .ok_or_else(|| invalid("paged KV page size overflow"))?;
    if bytes_per_page == 0 {
        return Err(invalid("paged KV page size must be positive"));
    }
    match kv_pool_fraction {
        None => slots
            .checked_mul(pages_per_slot)
            .ok_or_else(|| invalid("paged KV page count overflow")),
        Some(frac) => {
            let frac = validate_kv_pool_fraction(frac)?;
            let budget_bytes = ((available_kv_bytes as f64) * f64::from(frac)).floor() as u64;
            let pages = (budget_bytes / bytes_per_page) as usize;
            if pages < pages_per_slot {
                return Err(invalid(format!(
                    "--kv-pool-fraction {frac} yields only {pages} KV pages ({} tokens), \
                     below one {context_tokens}-token context ({pages_per_slot} pages)",
                    pages * PAGE_TOKENS
                )));
            }
            Ok(pages)
        }
    }
}

/// Configuration for `PagedKvArena` (`DualStateArena` Pool A).
#[derive(Clone, Debug)]
pub struct PagedKvConfig {
    pub n_layers: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_pages: usize,
    pub max_seq_len: usize,
    pub format: KvPageFormat,
    /// Keeps the newest `<= 64` tokens in exact FP16 and seals full 16-token pages
    /// into `K4V4` / `FP8` as the window advances (or on explicit `seal_all_full_pages`).
    pub hot_tail_enabled: bool,
    /// Split-KV parallelism factor used by Flash-Decoding (fixed across CUDA Graph replays).
    pub default_splits: usize,
}

impl PagedKvConfig {
    pub fn validate(&self) -> Result<()> {
        if self.n_layers == 0 {
            return Err(invalid("PagedKvConfig requires n_layers >= 1"));
        }
        if self.n_q_heads == 0 || self.n_kv_heads == 0 || !self.n_q_heads.is_multiple_of(self.n_kv_heads) {
            return Err(invalid(
                "PagedKvConfig requires n_q_heads > 0, n_kv_heads > 0, and n_q_heads % n_kv_heads == 0",
            ));
        }
        if !matches!(self.head_dim, 64 | 128 | 256) {
            return Err(invalid("PagedKvConfig supports head_dim in {64, 128, 256}"));
        }
        if self.max_pages == 0 || self.max_seq_len == 0 {
            return Err(invalid("PagedKvConfig requires max_pages > 0 and max_seq_len > 0"));
        }
        if self.default_splits == 0 {
            return Err(invalid("PagedKvConfig requires default_splits >= 1"));
        }
        if self.format == KvPageFormat::Fp16 && self.hot_tail_enabled {
            return Err(invalid(
                "KvPageFormat::Fp16 is already exact FP16; hot_tail_enabled must be false",
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn max_blocks_per_seq(&self) -> usize {
        self.max_seq_len.div_ceil(PAGE_TOKENS)
    }
}

// -----------------------------------------------------------------------------
// Sequential-Extent Page Allocator with Reference-Counted Copy-on-Write
// -----------------------------------------------------------------------------

/// Allocates contiguous physical page extents whenever available to preserve sequential
/// GDDR7 DRAM burst / TLB locality across 19k-128k contexts, with per-page CoW refcounts.
#[derive(Clone, Debug)]
pub struct PagePoolAllocator {
    capacity_pages: usize,
    free_pages: usize,
    /// Reference count per physical page (`0` = free, `>= 1` = live / radix-cached).
    pub ref_count: Vec<u32>,
    /// Coalesced free runs: `start_page -> page_count`.
    free_extents: BTreeMap<u32, u32>,
}

impl PagePoolAllocator {
    pub fn new(capacity_pages: usize) -> Self {
        let mut free_extents = BTreeMap::new();
        if capacity_pages > 0 {
            free_extents.insert(0, capacity_pages as u32);
        }
        Self {
            capacity_pages,
            free_pages: capacity_pages,
            ref_count: vec![0; capacity_pages],
            free_extents,
        }
    }

    #[inline]
    pub fn capacity_pages(&self) -> usize {
        self.capacity_pages
    }

    #[inline]
    pub fn free_pages(&self) -> usize {
        self.free_pages
    }

    #[inline]
    pub fn used_pages(&self) -> usize {
        self.capacity_pages - self.free_pages
    }

    #[inline]
    pub fn ref_count(&self, page_id: i32) -> u32 {
        self.ref_count.get(page_id as usize).copied().unwrap_or(0)
    }

    /// Allocates `count` pages, preferring a single contiguous `[start .. start + count)`
    /// extent, and otherwise coalescing the largest available free runs.
    pub fn alloc_extent(&mut self, count: usize) -> Result<Vec<i32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if self.free_pages < count {
            return Err(failure(format!(
                "PagedKvArena OOM: requested {count} pages, only {} free of {}",
                self.free_pages, self.capacity_pages
            )));
        }

        let need_u32 = count as u32;
        if let Some((&start, &len)) = self
            .free_extents
            .iter()
            .find(|&(_, &len)| len >= need_u32)
        {
            self.free_extents.remove(&start);
            if len > need_u32 {
                self.free_extents.insert(start + need_u32, len - need_u32);
            }
            let mut out = Vec::with_capacity(count);
            for p in start..(start + need_u32) {
                self.ref_count[p as usize] = 1;
                out.push(p as i32);
            }
            self.free_pages -= count;
            return Ok(out);
        }

        // Fragmented fallback: greedily consume the longest contiguous extents first.
        let mut remaining = count;
        let mut out = Vec::with_capacity(count);
        while remaining > 0 {
            let (&best_start, &best_len) = self
                .free_extents
                .iter()
                .max_by_key(|&(&s, &l)| (l, std::cmp::Reverse(s)))
                .ok_or_else(|| failure("PagedKvArena allocator extent map corrupted"))?;
            self.free_extents.remove(&best_start);
            let take = remaining.min(best_len as usize) as u32;
            if best_len > take {
                self.free_extents.insert(best_start + take, best_len - take);
            }
            for p in best_start..(best_start + take) {
                self.ref_count[p as usize] = 1;
                out.push(p as i32);
            }
            remaining -= take as usize;
            self.free_pages -= take as usize;
        }
        Ok(out)
    }

    /// Allocates 1 page, extending `prev_page + 1` in-place whenever that physical page
    /// is free so token-by-token decoding builds contiguous sequential extents.
    pub fn alloc_page_after(&mut self, prev_page: Option<i32>) -> Result<i32> {
        if self.free_pages == 0 {
            return Err(failure("PagedKvArena OOM: 0 free pages remaining"));
        }
        if let Some(prev) = prev_page {
            let target = (prev as i64) + 1;
            if target >= 0 && (target as usize) < self.capacity_pages {
                let target_u32 = target as u32;
                if let Some((&ext_start, &ext_len)) =
                    self.free_extents.range(..=target_u32).next_back()
                {
                    if target_u32 < ext_start + ext_len {
                        self.free_extents.remove(&ext_start);
                        let left_len = target_u32 - ext_start;
                        let right_len = (ext_start + ext_len) - (target_u32 + 1);
                        if left_len > 0 {
                            self.free_extents.insert(ext_start, left_len);
                        }
                        if right_len > 0 {
                            self.free_extents.insert(target_u32 + 1, right_len);
                        }
                        self.ref_count[target_u32 as usize] = 1;
                        self.free_pages -= 1;
                        return Ok(target_u32 as i32);
                    }
                }
            }
        }
        Ok(self.alloc_extent(1)?[0])
    }

    #[inline]
    pub fn retain(&mut self, page_id: i32) {
        let idx = page_id as usize;
        debug_assert!(self.ref_count[idx] >= 1, "cannot retain freed KV page {page_id}");
        self.ref_count[idx] += 1;
    }

    /// Decrements `ref_count[page_id]`; frees and coalesces the page extent when it reaches `0`.
    pub fn release(&mut self, page_id: i32) -> bool {
        let idx = page_id as usize;
        let rc = self.ref_count[idx];
        debug_assert!(rc >= 1, "double release on KV page {page_id}");
        if rc > 1 {
            self.ref_count[idx] = rc - 1;
            return false;
        }
        self.ref_count[idx] = 0;
        self.free_pages += 1;

        let p = page_id as u32;
        let mut new_start = p;
        let mut new_len = 1u32;

        if let Some((&left_start, &left_len)) = self.free_extents.range(..p).next_back() {
            if left_start + left_len == p {
                self.free_extents.remove(&left_start);
                new_start = left_start;
                new_len += left_len;
            }
        }
        if let Some(right_len) = self.free_extents.remove(&(p + 1)) {
            new_len += right_len;
        }
        self.free_extents.insert(new_start, new_len);
        true
    }

    /// Copy-on-Write helper: if `page_id` is shared (`ref_count > 1`), allocates an
    /// exclusive replacement page, decrements `ref_count[page_id]`, and returns `(new_page, true)`.
    pub fn ensure_unique_cow(&mut self, page_id: i32, prev_hint: Option<i32>) -> Result<(i32, bool)> {
        let idx = page_id as usize;
        if self.ref_count[idx] <= 1 {
            return Ok((page_id, false));
        }
        let fresh = self.alloc_page_after(prev_hint)?;
        self.ref_count[idx] -= 1;
        Ok((fresh, true))
    }

    /// Counts contiguous sequential runs in a logical `block_table` (`1` = 100% contiguous).
    pub fn count_extents(block_table: &[i32]) -> usize {
        if block_table.is_empty() {
            return 0;
        }
        let mut extents = 1usize;
        for w in block_table.windows(2) {
            if w[1] != w[0] + 1 {
                extents += 1;
            }
        }
        extents
    }

    #[inline]
    pub fn is_contiguous(block_table: &[i32]) -> bool {
        Self::count_extents(block_table) <= 1
    }
}

// -----------------------------------------------------------------------------
// Content-Addressed Radix Prefix Block Table (O(S/16) Chained 64-bit Hash)
// -----------------------------------------------------------------------------

#[derive(Default)]
struct IdentityU64Hasher(u64);

impl Hasher for IdentityU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(b);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<IdentityU64Hasher>>;

#[derive(Clone, Debug)]
struct RadixBlockEntry {
    parent_hash: u64,
    tokens: [i32; PAGE_TOKENS],
    page_id: i32,
    children_count: u32,
    last_access_tick: u64,
}

/// Content-addressed radix block cache over sealed 16-token KV pages.
/// Holds `1` reference in `PagePoolAllocator` per cached page so cached prefixes
/// survive across multi-turn requests and enforce CoW on partial-page mutation.
#[derive(Clone, Debug)]
pub struct RadixPrefixTable {
    entries: FastHashMap<u64, RadixBlockEntry>,
    clock: u64,
}

impl Default for RadixPrefixTable {
    fn default() -> Self {
        Self::new()
    }
}

impl RadixPrefixTable {
    pub const ROOT_HASH: u64 = 0x9E37_79B9_7F4A_7C15;

    pub fn new() -> Self {
        Self {
            entries: FastHashMap::default(),
            clock: 0,
        }
    }

    #[inline]
    pub fn cached_pages(&self) -> usize {
        self.entries.len()
    }

    /// Computes a fast, high-avalanche chained 64-bit hash `H(parent_hash, tokens[0..16])`.
    #[inline]
    pub fn hash_page(parent_hash: u64, tokens: &[i32; PAGE_TOKENS]) -> u64 {
        const K0: u64 = 0xBF58_476D_1CE4_E5B9;
        const K1: u64 = 0x94D0_49BB_1331_11EB;
        let mut h = parent_hash ^ 0xD6E8_FEB8_6659_FD93;
        let mut i = 0;
        while i < PAGE_TOKENS {
            let lo = tokens[i] as u32 as u64;
            let hi = tokens[i + 1] as u32 as u64;
            let word = lo | (hi << 32);
            let mut m = word.wrapping_mul(K0);
            m = (m ^ (m >> 30)).wrapping_mul(K1);
            h ^= m;
            h = h.rotate_left(27).wrapping_mul(0x9E37_79B1_85EB_CA87).wrapping_add(0x517C_C1B7_2722_0A95);
            i += 2;
        }
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    /// Registers a sealed 16-token physical page in the radix cache if not already cached.
    /// Returns `(block_hash, canonical_page_id)`.
    pub fn insert_sealed_page(
        &mut self,
        parent_hash: u64,
        tokens: &[i32; PAGE_TOKENS],
        page_id: i32,
        allocator: &mut PagePoolAllocator,
    ) -> (u64, i32) {
        self.clock += 1;
        let tick = self.clock;
        let block_hash = Self::hash_page(parent_hash, tokens);

        if let Some(existing) = self.entries.get_mut(&block_hash) {
            if existing.parent_hash == parent_hash && &existing.tokens == tokens {
                existing.last_access_tick = tick;
                return (block_hash, existing.page_id);
            }
            // Extremely unlikely 64-bit hash collision with distinct tokens: leave existing intact.
            return (block_hash, page_id);
        }

        if parent_hash != Self::ROOT_HASH {
            if let Some(parent) = self.entries.get_mut(&parent_hash) {
                parent.children_count += 1;
            }
        }
        allocator.retain(page_id);
        self.entries.insert(
            block_hash,
            RadixBlockEntry {
                parent_hash,
                tokens: *tokens,
                page_id,
                children_count: 0,
                last_access_tick: tick,
            },
        );
        (block_hash, page_id)
    }

    /// Read-only probe returning how many leading tokens of `prompt_tokens` are
    /// cached in `RadixPrefixTable` (clamped to `clamp_prefix_tokens(prompt_tokens.len())`
    /// so at least 1 final token always remains to evaluate for logits).
    /// Never mutates `clock`, `last_access_tick`, or allocator refcounts.
    pub fn restorable_prefix_len(&self, prompt_tokens: &[i32]) -> usize {
        let max_tokens = clamp_prefix_tokens(prompt_tokens.len());
        if max_tokens == 0 || self.entries.is_empty() {
            return 0;
        }
        let mut parent_hash = Self::ROOT_HASH;
        let mut matched_pages = 0usize;
        for chunk in prompt_tokens[..max_tokens].chunks_exact(PAGE_TOKENS) {
            let page_toks: &[i32; PAGE_TOKENS] = chunk.try_into().expect("16-token exact chunk");
            let h = Self::hash_page(parent_hash, page_toks);
            let Some(entry) = self.entries.get(&h) else {
                break;
            };
            if entry.parent_hash != parent_hash || &entry.tokens != page_toks {
                break;
            }
            matched_pages += 1;
            parent_hash = h;
        }
        matched_pages * PAGE_TOKENS
    }

    /// Matches the longest 16-token-aligned prefix of `prompt_tokens` (clamped to
    /// `(prompt_tokens.len().saturating_sub(1) / PAGE_TOKENS) * PAGE_TOKENS` so exact
    /// multiples of 16 still leave at least 1 final token for logits), bumps `ref_count`
    /// on every matched physical page in `O(S/16)` CPU time, and returns `(restored_tokens, block_table)`.
    pub fn match_and_acquire_prefix(
        &mut self,
        prompt_tokens: &[i32],
        allocator: &mut PagePoolAllocator,
    ) -> (usize, Vec<i32>) {
        let max_tokens = clamp_prefix_tokens(prompt_tokens.len());
        let max_full_pages = max_tokens / PAGE_TOKENS;
        if max_full_pages == 0 || self.entries.is_empty() {
            return (0, Vec::new());
        }

        self.clock += 1;
        let tick = self.clock;
        let mut parent_hash = Self::ROOT_HASH;
        let mut block_table = Vec::with_capacity(max_full_pages);

        for chunk in prompt_tokens[..max_tokens].chunks_exact(PAGE_TOKENS) {
            let page_toks: &[i32; PAGE_TOKENS] = chunk.try_into().expect("16-token exact chunk");
            let h = Self::hash_page(parent_hash, page_toks);
            let Some(entry) = self.entries.get_mut(&h) else {
                break;
            };
            if entry.parent_hash != parent_hash || &entry.tokens != page_toks {
                break;
            }
            entry.last_access_tick = tick;
            allocator.retain(entry.page_id);
            block_table.push(entry.page_id);
            parent_hash = h;
        }

        let restored_tokens = block_table.len() * PAGE_TOKENS;
        (restored_tokens, block_table)
    }

    /// Read-only longest 16-token-aligned cached prefix length for `prompt_tokens`.
    /// Pure read: never mutates `clock`, `last_access_tick`, or `PagePoolAllocator` refcounts.
    pub fn peek_prefix_len(&self, prompt_tokens: &[i32]) -> usize {
        if prompt_tokens.len() < PAGE_TOKENS || self.entries.is_empty() {
            return 0;
        }
        let mut parent_hash = Self::ROOT_HASH;
        let mut matched_pages = 0usize;
        for chunk in prompt_tokens.chunks_exact(PAGE_TOKENS) {
            let page_toks: &[i32; PAGE_TOKENS] = chunk.try_into().expect("16-token exact chunk");
            let h = Self::hash_page(parent_hash, page_toks);
            let Some(entry) = self.entries.get(&h) else {
                break;
            };
            if entry.parent_hash != parent_hash || &entry.tokens != page_toks {
                break;
            }
            matched_pages += 1;
            parent_hash = h;
        }
        matched_pages * PAGE_TOKENS
    }

    /// Evicts up to `needed_pages` unpinned (`ref_count == 1`, leaf `children_count == 0`)
    /// cached pages in LRU order when `PagePoolAllocator` runs low on VRAM pages.
    pub fn evict_lru_leaves(
        &mut self,
        allocator: &mut PagePoolAllocator,
        needed_pages: usize,
    ) -> usize {
        let mut evicted = 0usize;
        while evicted < needed_pages {
            let candidate = self
                .entries
                .iter()
                .filter(|(_, e)| e.children_count == 0 && allocator.ref_count(e.page_id) == 1)
                .min_by_key(|(_, e)| e.last_access_tick)
                .map(|(&h, e)| (h, e.parent_hash, e.page_id));
            let Some((hash, parent_hash, page_id)) = candidate else {
                break;
            };
            self.entries.remove(&hash);
            if parent_hash != Self::ROOT_HASH {
                if let Some(parent) = self.entries.get_mut(&parent_hash) {
                    parent.children_count = parent.children_count.saturating_sub(1);
                }
            }
            allocator.release(page_id);
            evicted += 1;
        }
        evicted
    }
}

// -----------------------------------------------------------------------------
// Sequence State, Scratch Buffers, and PagedKvArena Runtime
// -----------------------------------------------------------------------------

/// Per-sequence logical-to-physical block state and device-side indirection buffers.
pub struct SequenceKvState {
    pub seq_len: usize,
    pub paged_len: usize,
    pub block_table: Vec<i32>,
    pub tokens: Vec<i32>,
    pub page_hashes: Vec<u64>,
    pub block_table_d: CudaSlice<i32>,
    pub seq_len_d: CudaSlice<i32>,
    pub paged_len_d: CudaSlice<i32>,
    pub tree_attn_mask_d: CudaSlice<u64>,
    pub hot_k_f16: Vec<CudaSlice<u16>>,
    pub hot_v_f16: Vec<CudaSlice<u16>>,
}

/// Reusable split-KV Flash-Decoding partial buffers (pre-allocated for zero-alloc CUDA Graphs).
pub struct FlashDecodeScratch {
    max_m: usize,
    max_splits: usize,
    pub part_o: CudaSlice<f32>,
    pub part_m: CudaSlice<f32>,
    pub part_l: CudaSlice<f32>,
}

impl FlashDecodeScratch {
    pub fn new(
        stream: &Arc<CudaStream>,
        max_m: usize,
        max_splits: usize,
        n_q_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let meta_elems = max_m * max_splits * n_q_heads;
        let out_elems = meta_elems * head_dim;
        Ok(Self {
            max_m,
            max_splits,
            part_o: stream.alloc_zeros(out_elems).map_err(failure)?,
            part_m: stream.alloc_zeros(meta_elems).map_err(failure)?,
            part_l: stream.alloc_zeros(meta_elems).map_err(failure)?,
        })
    }
}

#[derive(Clone, Debug)]
struct AppendSliceOp {
    src_token_offset: usize,
    count: usize,
    dst_start_pos: usize,
    to_hot_ring: bool,
    seal_ring_before: Option<(usize, usize)>,
}

/// Prepared multi-layer append plan returned by `PagedKvArena::begin_append`.
#[derive(Clone, Debug)]
pub struct AppendBatch {
    ops: Vec<AppendSliceOp>,
}

/// `DualStateArena` Pool A runtime managing physical GDDR7 KV page slabs across layers,
/// sequential-extent CoW page allocation, radix prefix deduplication, and Flash-Decoding.
pub struct PagedKvArena {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    config: PagedKvConfig,
    pub allocator: PagePoolAllocator,
    pub radix: RadixPrefixTable,
    layer_pools: Vec<CudaSlice<u8>>,
    scratch: FlashDecodeScratch,
    dummy_u16: CudaSlice<u16>,
    dummy_i32: CudaSlice<i32>,
    fn_append_k4v4: CudaFunction,
    fn_append_fp8: CudaFunction,
    fn_append_fp16: CudaFunction,
    fn_append_slots_fp16: CudaFunction,
    fn_append_hot_f16: CudaFunction,
    fn_seal_hot_ring: CudaFunction,
    fn_k4v4_flash_decode: CudaFunction,
    fn_fp8_flash_decode: CudaFunction,
    fn_fp16_flash_decode: CudaFunction,
    fn_attention_decode_slots_fp16: CudaFunction,
    fn_attention_prefill_slots_fp16: CudaFunction,
    fn_flash_decode_general: CudaFunction,
    fn_flash_reduce: CudaFunction,
    fn_write_i32: CudaFunction,
}

impl PagedKvArena {
    /// Creates a `PagedKvArena` on a newly initialized CUDA stream (with cross-stream event
    /// tracking disabled so `CudaGraph` stream capture works cleanly) on `device`.
    pub fn open_on_device(
        device: usize,
        config: PagedKvConfig,
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        nvrtc::ensure_libraries().map_err(failure)?;
        let context = CudaContext::new(device).map_err(failure)?;
        // Dedicated stream without automatic cross-stream event insertion so CudaGraph
        // stream capture works without CUDA_ERROR_STREAM_CAPTURE_ISOLATION.
        unsafe {
            context.disable_event_tracking();
        }
        let stream = context.new_stream().map_err(failure)?;
        Self::new(context, stream, config, kernel_cache_dir)
    }

    /// Creates a `PagedKvArena` bound to an existing `CudaContext` and `CudaStream`.
    pub fn new(
        context: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        config: PagedKvConfig,
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        config.validate()?;
        let major = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(failure)?;
        let minor = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(failure)?;
        let arch = cache::nvrtc_arch_flag((major, minor), false);
        let ptx = cache::compile(
            kernel_cache_dir,
            PAGED_KV_CU,
            CompileOptions {
                fmad: Some(true),
                options: vec![arch],
                ..Default::default()
            },
        )?;
        let module = context.load_module(ptx).map_err(failure)?;
        let load = |name: &str| module.load_function(name).map_err(failure);

        let fn_append_k4v4 = load("paged_kv_append_k4v4")?;
        let fn_append_fp8 = load("paged_kv_append_fp8")?;
        let fn_append_fp16 = load("paged_kv_append_fp16")?;
        let fn_append_slots_fp16 = load("paged_kv_append_slots_fp16")?;
        let fn_append_hot_f16 = load("paged_kv_append_hot_f16")?;
        let fn_seal_hot_ring = load("paged_kv_seal_hot_ring")?;
        let fn_k4v4_flash_decode = load("paged_k4v4_flash_decode")?;
        let fn_fp8_flash_decode = load("paged_fp8_flash_decode")?;
        let fn_fp16_flash_decode = load("paged_fp16_flash_decode")?;
        let fn_attention_decode_slots_fp16 = load("paged_attention_decode_slots_fp16")?;
        let fn_attention_prefill_slots_fp16 = load("paged_attention_prefill_slots_fp16")?;
        let fn_flash_decode_general = load("paged_kv_flash_decode_general")?;
        let fn_flash_reduce = load("paged_k4v4_flash_reduce")?;
        let fn_write_i32 = load("paged_kv_write_i32")?;

        let page_head_bytes = config.format.page_head_bytes(config.head_dim);
        let layer_bytes = config.max_pages * config.n_kv_heads * page_head_bytes;
        let mut layer_pools = Vec::with_capacity(config.n_layers);
        for _ in 0..config.n_layers {
            layer_pools.push(stream.alloc_zeros::<u8>(layer_bytes).map_err(failure)?);
        }

        let max_splits = config.default_splits.max(2);
        let scratch = FlashDecodeScratch::new(
            &stream,
            MAX_SPEC_TREE_TOKENS,
            max_splits,
            config.n_q_heads,
            config.head_dim,
        )?;
        let dummy_u16 = stream.alloc_zeros::<u16>(1).map_err(failure)?;
        let dummy_i32 = stream.alloc_zeros::<i32>(1).map_err(failure)?;

        Ok(Self {
            context,
            stream,
            allocator: PagePoolAllocator::new(config.max_pages),
            radix: RadixPrefixTable::new(),
            config,
            layer_pools,
            scratch,
            dummy_u16,
            dummy_i32,
            fn_append_k4v4,
            fn_append_fp8,
            fn_append_fp16,
            fn_append_slots_fp16,
            fn_append_hot_f16,
            fn_seal_hot_ring,
            fn_k4v4_flash_decode,
            fn_fp8_flash_decode,
            fn_fp16_flash_decode,
            fn_attention_decode_slots_fp16,
            fn_attention_prefill_slots_fp16,
            fn_flash_decode_general,
            fn_flash_reduce,
            fn_write_i32,
        })
    }

    #[inline]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    #[inline]
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    #[inline]
    pub fn config(&self) -> &PagedKvConfig {
        &self.config
    }

    #[inline]
    pub fn layer_pool(&self, layer: usize) -> &CudaSlice<u8> {
        &self.layer_pools[layer]
    }

    /// Allocates device indirection buffers (and optional 64-token FP16 hot-tail rings)
    /// for a new sequence.
    pub fn new_sequence(&self) -> Result<SequenceKvState> {
        let max_blocks = self.config.max_blocks_per_seq();
        let mut hot_k_f16 = Vec::new();
        let mut hot_v_f16 = Vec::new();
        if self.config.hot_tail_enabled {
            let ring_elems = HOT_TAIL_CAP * self.config.n_kv_heads * self.config.head_dim;
            hot_k_f16.reserve(self.config.n_layers);
            hot_v_f16.reserve(self.config.n_layers);
            for _ in 0..self.config.n_layers {
                hot_k_f16.push(self.stream.alloc_zeros::<u16>(ring_elems).map_err(failure)?);
                hot_v_f16.push(self.stream.alloc_zeros::<u16>(ring_elems).map_err(failure)?);
            }
        }
        Ok(SequenceKvState {
            seq_len: 0,
            paged_len: 0,
            block_table: Vec::new(),
            tokens: Vec::new(),
            page_hashes: Vec::new(),
            block_table_d: self.stream.alloc_zeros::<i32>(max_blocks).map_err(failure)?,
            seq_len_d: self.stream.alloc_zeros::<i32>(1).map_err(failure)?,
            paged_len_d: self.stream.alloc_zeros::<i32>(1).map_err(failure)?,
            tree_attn_mask_d: self
                .stream
                .alloc_zeros::<u64>(MAX_SPEC_TREE_TOKENS)
                .map_err(failure)?,
            hot_k_f16,
            hot_v_f16,
        })
    }

    /// Read-only longest cached 16-token-aligned prefix length for `prompt_tokens`.
    /// Never mutates LRU ticks or page refcounts; intended for LPM queue scoring.
    #[inline]
    pub fn peek_prefix_len(&self, prompt_tokens: &[i32]) -> usize {
        self.radix.peek_prefix_len(prompt_tokens)
    }

    /// Finds the longest cached 16-token-aligned prefix in `RadixPrefixTable`, bumps
    /// `ref_count` on every matched physical page in `O(S/16)` CPU time, and returns
    /// `(restored_tokens, block_table)`.
    #[inline]
    pub fn match_and_acquire_prefix(&mut self, prompt_tokens: &[i32]) -> (usize, Vec<i32>) {
        self.radix
            .match_and_acquire_prefix(prompt_tokens, &mut self.allocator)
    }

    /// Resets `seq` in-place (releasing its previous physical page refs without
    /// reallocating its device indirection buffers) and populates it with the longest
    /// cached 16-token prefix of `prompt_tokens` (`zero` GPU KV copies!).
    pub fn restore_sequence_from_prefix_into(
        &mut self,
        seq: &mut SequenceKvState,
        prompt_tokens: &[i32],
        use_radix: bool,
    ) -> Result<usize> {
        for pid in seq.block_table.drain(..) {
            self.allocator.release(pid);
        }
        seq.seq_len = 0;
        seq.paged_len = 0;
        seq.tokens.clear();
        seq.page_hashes.clear();
        if !use_radix {
            self.sync_lengths(seq)?;
            return Ok(0);
        }
        let (restored, block_table) = self.match_and_acquire_prefix(prompt_tokens);
        if restored > 0 {
            let mut parent = RadixPrefixTable::ROOT_HASH;
            for chunk in prompt_tokens[..restored].chunks_exact(PAGE_TOKENS) {
                let arr: &[i32; PAGE_TOKENS] = chunk.try_into().unwrap();
                let h = RadixPrefixTable::hash_page(parent, arr);
                seq.page_hashes.push(h);
                parent = h;
            }
            seq.tokens.extend_from_slice(&prompt_tokens[..restored]);
            seq.seq_len = restored;
            seq.paged_len = restored;
            self.sync_block_table_slice(seq, 0, &block_table)?;
            seq.block_table = block_table;
        }
        self.sync_lengths(seq)?;
        Ok(restored)
    }

    /// Creates a `SequenceKvState` pre-populated with the longest cached 16-token prefix
    /// of `prompt_tokens` (`zero` GPU KV recomputation for the restored prefix!).
    pub fn restore_sequence_from_prefix(
        &mut self,
        prompt_tokens: &[i32],
    ) -> Result<(usize, SequenceKvState)> {
        let mut seq = self.new_sequence()?;
        let restored = self.restore_sequence_from_prefix_into(&mut seq, prompt_tokens, true)?;
        Ok((restored, seq))
    }

    /// Zero-copy Copy-on-Write fork of `src`: shares all physical KV pages by bumping
    /// `ref_count` (`O(S/16)` CPU time) so subsequent divergent writes fork only touched pages.
    pub fn fork_sequence(&mut self, src: &SequenceKvState) -> Result<SequenceKvState> {
        let mut dst = self.new_sequence()?;
        for &pid in &src.block_table {
            self.allocator.retain(pid);
        }
        dst.seq_len = src.seq_len;
        dst.paged_len = src.paged_len;
        dst.block_table = src.block_table.clone();
        dst.tokens = src.tokens.clone();
        dst.page_hashes = src.page_hashes.clone();
        if !src.block_table.is_empty() {
            self.sync_block_table_slice(&mut dst, 0, &src.block_table)?;
        }
        self.sync_lengths(&mut dst)?;
        if self.config.hot_tail_enabled {
            for l in 0..self.config.n_layers {
                self.stream
                    .memcpy_dtod(&src.hot_k_f16[l], &mut dst.hot_k_f16[l])
                    .map_err(failure)?;
                self.stream
                    .memcpy_dtod(&src.hot_v_f16[l], &mut dst.hot_v_f16[l])
                    .map_err(failure)?;
            }
        }
        Ok(dst)
    }

    /// Releases all physical page references held by `seq` and resets its length to `0`.
    pub fn free_sequence(&mut self, seq: &mut SequenceKvState) -> Result<()> {
        for pid in seq.block_table.drain(..) {
            self.allocator.release(pid);
        }
        seq.seq_len = 0;
        seq.paged_len = 0;
        seq.tokens.clear();
        seq.page_hashes.clear();
        self.sync_lengths(seq)
    }

    /// Instant `O(1)` rewind when speculative tree verification (`EB-MTP`) rejects trailing
    /// draft tokens: releases any dropped trailing physical pages while preserving CoW & radix state.
    pub fn rewind_to(&mut self, seq: &mut SequenceKvState, new_len: usize) -> Result<()> {
        if new_len > seq.seq_len {
            return Err(invalid("rewind_to new_len exceeds current seq_len"));
        }
        if new_len == seq.seq_len {
            return Ok(());
        }

        if !self.config.hot_tail_enabled {
            let keep_pages = new_len.div_ceil(PAGE_TOKENS);
            for pid in seq.block_table.drain(keep_pages..) {
                self.allocator.release(pid);
            }
            seq.paged_len = new_len;
        } else if new_len < seq.paged_len {
            let keep_pages = new_len.div_ceil(PAGE_TOKENS);
            for pid in seq.block_table.drain(keep_pages..) {
                self.allocator.release(pid);
            }
            seq.paged_len = new_len;
        }

        seq.seq_len = new_len;
        seq.tokens.truncate(new_len);
        seq.page_hashes.truncate(seq.paged_len / PAGE_TOKENS);
        self.sync_lengths(seq)
    }

    /// Flushes any full 16-token pages currently sitting in the 64-token FP16 hot-tail ring
    /// into compressed `K4V4` / `FP8` pages and registers them in `RadixPrefixTable`.
    pub fn seal_all_full_pages(&mut self, seq: &mut SequenceKvState) -> Result<()> {
        if !self.config.hot_tail_enabled {
            return Ok(());
        }
        let target_paged = (seq.seq_len / PAGE_TOKENS) * PAGE_TOKENS;
        if target_paged <= seq.paged_len {
            return Ok(());
        }
        let seal_tokens = target_paged - seq.paged_len;
        let new_pages = seal_tokens / PAGE_TOKENS;
        let alloc_ids = self.alloc_pages_with_eviction(new_pages, seq.block_table.last().copied())?;
        let old_blocks = seq.block_table.len();
        seq.block_table.extend_from_slice(&alloc_ids);
        self.sync_block_table_slice(seq, old_blocks, &alloc_ids)?;

        for l in 0..self.config.n_layers {
            self.launch_seal_hot_ring(l, seq, seq.paged_len, seal_tokens)?;
        }
        self.register_sealed_pages(seq, seq.paged_len, target_paged);
        seq.paged_len = target_paged;
        self.sync_lengths(seq)
    }

    /// Prepares physical page allocations, Copy-on-Write forks on shared partial pages,
    /// hot-tail window sealing, and `RadixPrefixTable` registration for appending `new_tokens`.
    pub fn begin_append(
        &mut self,
        seq: &mut SequenceKvState,
        new_tokens: &[i32],
    ) -> Result<AppendBatch> {
        self.begin_append_with_radix(seq, new_tokens, true)
    }

    /// Like `begin_append`, but allows callers to disable `RadixPrefixTable` registration
    /// (for generated decode tokens or when `--no-prefix-cache` is active).
    pub fn begin_append_with_radix(
        &mut self,
        seq: &mut SequenceKvState,
        new_tokens: &[i32],
        register_radix: bool,
    ) -> Result<AppendBatch> {
        if new_tokens.is_empty() {
            return Ok(AppendBatch { ops: Vec::new() });
        }
        let new_total = seq.seq_len + new_tokens.len();
        if new_total > self.config.max_seq_len {
            return Err(invalid("PagedKvArena sequence exceeds configured max_seq_len"));
        }

        if !self.config.hot_tail_enabled {
            let old_len = seq.seq_len;
            // If old_len ends mid-page and that page is shared (e.g. after rewind_to on a
            // radix-cached or forked page), Copy-on-Write before overwriting its tail slots!
            if old_len % PAGE_TOKENS != 0 {
                let last_idx = old_len / PAGE_TOKENS;
                let old_pid = seq.block_table[last_idx];
                let prev_hint = if last_idx > 0 {
                    Some(seq.block_table[last_idx - 1])
                } else {
                    None
                };
                if self.allocator.ref_count(old_pid) > 1 && self.allocator.free_pages() == 0 {
                    self.radix.evict_lru_leaves(&mut self.allocator, 1);
                }
                let (unique_pid, copied) = self.allocator.ensure_unique_cow(old_pid, prev_hint)?;
                if copied {
                    self.copy_physical_page_all_layers(old_pid, unique_pid)?;
                    seq.block_table[last_idx] = unique_pid;
                    self.sync_block_table_slice(seq, last_idx, &[unique_pid])?;
                }
            }

            let cur_pages = seq.block_table.len();
            let req_pages = new_total.div_ceil(PAGE_TOKENS);
            if req_pages > cur_pages {
                let add_count = req_pages - cur_pages;
                let new_pids = if add_count == 1 {
                    vec![self.alloc_one_with_eviction(seq.block_table.last().copied())?]
                } else {
                    self.alloc_pages_with_eviction(add_count, seq.block_table.last().copied())?
                };
                seq.block_table.extend_from_slice(&new_pids);
                self.sync_block_table_slice(seq, cur_pages, &new_pids)?;
            }

            let prev_full_end = (old_len / PAGE_TOKENS) * PAGE_TOKENS;
            seq.tokens.extend_from_slice(new_tokens);
            seq.seq_len = new_total;
            seq.paged_len = new_total;
            let new_full_end = (new_total / PAGE_TOKENS) * PAGE_TOKENS;
            if register_radix && new_full_end > prev_full_end {
                self.register_sealed_pages(seq, prev_full_end, new_full_end);
            }
            self.sync_lengths(seq)?;

            return Ok(AppendBatch {
                ops: vec![AppendSliceOp {
                    src_token_offset: 0,
                    count: new_tokens.len(),
                    dst_start_pos: old_len,
                    to_hot_ring: false,
                    seal_ring_before: None,
                }],
            });
        }

        // Hot-tail enabled mode:
        // Case 1: Ring buffer is currently empty (seq.seq_len == seq.paged_len, e.g. fresh
        // prefill or right after restore_sequence_from_prefix). Bulk-write full historical pages
        // directly to K4V4/FP8 and place only the newest <= 64 tokens into the FP16 ring!
        let mut ops = Vec::new();
        if seq.seq_len == seq.paged_len && seq.seq_len % PAGE_TOKENS == 0 {
            let old_len = seq.seq_len;
            let target_paged = new_total
                .saturating_sub(HOT_TAIL_CAP)
                .div_ceil(PAGE_TOKENS)
                * PAGE_TOKENS;
            let direct_paged_count = target_paged.saturating_sub(old_len);
            if direct_paged_count > 0 {
                let add_pages = direct_paged_count / PAGE_TOKENS;
                let old_blocks = seq.block_table.len();
                let new_pids =
                    self.alloc_pages_with_eviction(add_pages, seq.block_table.last().copied())?;
                seq.block_table.extend_from_slice(&new_pids);
                self.sync_block_table_slice(seq, old_blocks, &new_pids)?;
                ops.push(AppendSliceOp {
                    src_token_offset: 0,
                    count: direct_paged_count,
                    dst_start_pos: old_len,
                    to_hot_ring: false,
                    seal_ring_before: None,
                });
            }
            let hot_count = new_tokens.len() - direct_paged_count;
            if hot_count > 0 {
                ops.push(AppendSliceOp {
                    src_token_offset: direct_paged_count,
                    count: hot_count,
                    dst_start_pos: old_len + direct_paged_count,
                    to_hot_ring: true,
                    seal_ring_before: None,
                });
            }
            seq.tokens.extend_from_slice(new_tokens);
            seq.seq_len = new_total;
            seq.paged_len = old_len + direct_paged_count;
            if register_radix && seq.paged_len > old_len {
                self.register_sealed_pages(seq, old_len, seq.paged_len);
            }
            self.sync_lengths(seq)?;
            return Ok(AppendBatch { ops });
        }

        // Case 2: Ring buffer holds active tokens (decode or incremental multi-token append).
        // Step in page-aligned chunks so sliding 16-token pages seal cleanly from the ring.
        let mut consumed = 0usize;
        while consumed < new_tokens.len() {
            let cur_len = seq.seq_len;
            let to_page_boundary = PAGE_TOKENS - (cur_len % PAGE_TOKENS);
            let step = (new_tokens.len() - consumed).min(to_page_boundary);
            let next_len = cur_len + step;
            let req_paged = next_len
                .saturating_sub(HOT_TAIL_CAP)
                .div_ceil(PAGE_TOKENS)
                * PAGE_TOKENS;

            let mut seal_ring_before = None;
            if req_paged > seq.paged_len {
                let seal_count = req_paged - seq.paged_len;
                let add_pages = seal_count / PAGE_TOKENS;
                let old_blocks = seq.block_table.len();
                let new_pids = if add_pages == 1 {
                    vec![self.alloc_one_with_eviction(seq.block_table.last().copied())?]
                } else {
                    self.alloc_pages_with_eviction(add_pages, seq.block_table.last().copied())?
                };
                seq.block_table.extend_from_slice(&new_pids);
                self.sync_block_table_slice(seq, old_blocks, &new_pids)?;
                seal_ring_before = Some((seq.paged_len, seal_count));
                if register_radix {
                    self.register_sealed_pages(seq, seq.paged_len, req_paged);
                }
                seq.paged_len = req_paged;
            }

            ops.push(AppendSliceOp {
                src_token_offset: consumed,
                count: step,
                dst_start_pos: cur_len,
                to_hot_ring: true,
                seal_ring_before,
            });
            seq.tokens.extend_from_slice(&new_tokens[consumed..consumed + step]);
            seq.seq_len = next_len;
            consumed += step;
        }
        self.sync_lengths(seq)?;
        Ok(AppendBatch { ops })
    }

    /// Executes a prepared `AppendBatch` for `layer` from `F32` `[num_new_tokens, n_kv_heads, head_dim]` buffers.
    pub fn append_layer_f32(
        &self,
        layer: usize,
        seq: &SequenceKvState,
        batch: &AppendBatch,
        k_new_d: &CudaSlice<f32>,
        v_new_d: &CudaSlice<f32>,
    ) -> Result<()> {
        let row_elems = self.config.n_kv_heads * self.config.head_dim;
        for op in &batch.ops {
            if let Some((seal_start, seal_count)) = op.seal_ring_before {
                self.launch_seal_hot_ring(layer, seq, seal_start, seal_count)?;
            }
            let elem_start = op.src_token_offset * row_elems;
            let elem_end = (op.src_token_offset + op.count) * row_elems;
            let k_view = k_new_d.slice(elem_start..elem_end);
            let v_view = v_new_d.slice(elem_start..elem_end);
            if op.to_hot_ring {
                let start_i32 = op.dst_start_pos as i32;
                let use_dev = 0i32;
                let count_i32 = op.count as i32;
                let n_kvh = self.config.n_kv_heads as i32;
                let hdim = self.config.head_dim as i32;
                let is_f16 = 0i32;
                let mut b = self.stream.launch_builder(&self.fn_append_hot_f16);
                b.arg(&k_view)
                    .arg(&v_view)
                    .arg(&seq.hot_k_f16[layer])
                    .arg(&seq.hot_v_f16[layer])
                    .arg(&self.dummy_i32)
                    .arg(&start_i32)
                    .arg(&use_dev)
                    .arg(&count_i32)
                    .arg(&n_kvh)
                    .arg(&hdim)
                    .arg(&is_f16);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (op.count as u32, self.config.n_kv_heads as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            } else {
                let func = match self.config.format {
                    KvPageFormat::K4V4Hadamard => &self.fn_append_k4v4,
                    KvPageFormat::Fp8E4M3Hadamard => &self.fn_append_fp8,
                    KvPageFormat::Fp16 => &self.fn_append_fp16,
                };
                let start_i32 = op.dst_start_pos as i32;
                let use_dev = 0i32;
                let count_i32 = op.count as i32;
                let n_kvh = self.config.n_kv_heads as i32;
                let hdim = self.config.head_dim as i32;
                let is_f16 = 0i32;
                let mut b = self.stream.launch_builder(func);
                b.arg(&k_view)
                    .arg(&v_view)
                    .arg(&self.layer_pools[layer])
                    .arg(&seq.block_table_d)
                    .arg(&self.dummy_i32)
                    .arg(&start_i32)
                    .arg(&use_dev)
                    .arg(&count_i32)
                    .arg(&n_kvh)
                    .arg(&hdim)
                    .arg(&is_f16);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (
                            (op.count as u32).div_ceil(4),
                            self.config.n_kv_heads as u32,
                            1,
                        ),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
        }
        Ok(())
    }

    /// Executes a prepared `AppendBatch` for `layer` from `FP16` (`u16`) `[num_new_tokens, n_kv_heads, head_dim]` buffers.
    pub fn append_layer_f16(
        &self,
        layer: usize,
        seq: &SequenceKvState,
        batch: &AppendBatch,
        k_new_d: &CudaSlice<u16>,
        v_new_d: &CudaSlice<u16>,
    ) -> Result<()> {
        let row_elems = self.config.n_kv_heads * self.config.head_dim;
        for op in &batch.ops {
            if let Some((seal_start, seal_count)) = op.seal_ring_before {
                self.launch_seal_hot_ring(layer, seq, seal_start, seal_count)?;
            }
            let elem_start = op.src_token_offset * row_elems;
            let elem_end = (op.src_token_offset + op.count) * row_elems;
            let k_view = k_new_d.slice(elem_start..elem_end);
            let v_view = v_new_d.slice(elem_start..elem_end);
            if op.to_hot_ring {
                let start_i32 = op.dst_start_pos as i32;
                let use_dev = 0i32;
                let count_i32 = op.count as i32;
                let n_kvh = self.config.n_kv_heads as i32;
                let hdim = self.config.head_dim as i32;
                let is_f16 = 1i32;
                let mut b = self.stream.launch_builder(&self.fn_append_hot_f16);
                b.arg(&k_view)
                    .arg(&v_view)
                    .arg(&seq.hot_k_f16[layer])
                    .arg(&seq.hot_v_f16[layer])
                    .arg(&self.dummy_i32)
                    .arg(&start_i32)
                    .arg(&use_dev)
                    .arg(&count_i32)
                    .arg(&n_kvh)
                    .arg(&hdim)
                    .arg(&is_f16);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (op.count as u32, self.config.n_kv_heads as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            } else {
                let func = match self.config.format {
                    KvPageFormat::K4V4Hadamard => &self.fn_append_k4v4,
                    KvPageFormat::Fp8E4M3Hadamard => &self.fn_append_fp8,
                    KvPageFormat::Fp16 => &self.fn_append_fp16,
                };
                let start_i32 = op.dst_start_pos as i32;
                let use_dev = 0i32;
                let count_i32 = op.count as i32;
                let n_kvh = self.config.n_kv_heads as i32;
                let hdim = self.config.head_dim as i32;
                let is_f16 = 1i32;
                let mut b = self.stream.launch_builder(func);
                b.arg(&k_view)
                    .arg(&v_view)
                    .arg(&self.layer_pools[layer])
                    .arg(&seq.block_table_d)
                    .arg(&self.dummy_i32)
                    .arg(&start_i32)
                    .arg(&use_dev)
                    .arg(&count_i32)
                    .arg(&n_kvh)
                    .arg(&hdim)
                    .arg(&is_f16);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (
                            (op.count as u32).div_ceil(4),
                            self.config.n_kv_heads as u32,
                            1,
                        ),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
        }
        Ok(())
    }

    /// Convenience helper for single-layer tests: calls `begin_append` + `append_layer_f32(0, ...)`.
    pub fn append_single_layer_f32(
        &mut self,
        seq: &mut SequenceKvState,
        new_tokens: &[i32],
        k_new_d: &CudaSlice<f32>,
        v_new_d: &CudaSlice<f32>,
    ) -> Result<()> {
        let batch = self.begin_append(seq, new_tokens)?;
        self.append_layer_f32(0, seq, &batch, k_new_d, v_new_d)
    }

    /// Uploads a `[u64; 64]` speculative tree causal mask for trailing `M <= 64` draft verification.
    pub fn set_tree_attn_mask(
        &self,
        seq: &mut SequenceKvState,
        mask: &[u64; MAX_SPEC_TREE_TOKENS],
    ) -> Result<()> {
        self.stream
            .memcpy_htod(mask, &mut seq.tree_attn_mask_d)
            .map_err(failure)
    }

    /// Updates `seq.seq_len_d` directly on the GPU stream via a 1-thread device write kernel
    /// (allowing device-side length mutation between `CudaGraph` replays).
    pub fn write_device_seq_len(&self, seq: &mut SequenceKvState, new_seq_len: i32) -> Result<()> {
        seq.seq_len = new_seq_len as usize;
        if !self.config.hot_tail_enabled {
            seq.paged_len = seq.seq_len;
        }
        let mut b = self.stream.launch_builder(&self.fn_write_i32);
        b.arg(&mut seq.seq_len_d).arg(&new_seq_len);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        Ok(())
    }

    /// Split-KV Paged Flash-Decoding + online LSE reduction for `layer`.
    /// - `M == 1`: single-token decode (100% CUDA-Graph capturable via `seq_len_d` & `block_table_d`,
    ///   zero allocations during launch!).
    /// - `1 < M <= 64`: speculative tree verification over trailing `M` tree nodes using `seq.tree_attn_mask_d`
    ///   when `use_tree_mask == true` (or causal chain when `false`).
    pub fn flash_decode_layer(
        &mut self,
        layer: usize,
        seq: &SequenceKvState,
        q_d: &CudaSlice<f32>,
        out_d: &mut CudaSlice<f32>,
        m_tokens: usize,
        use_tree_mask: bool,
    ) -> Result<()> {
        if m_tokens == 0 || m_tokens > self.scratch.max_m {
            return Err(invalid("flash_decode_layer requires 1 <= m_tokens <= 64"));
        }
        let num_splits = if self.config.hot_tail_enabled {
            self.config.default_splits.max(2)
        } else {
            self.config.default_splits
        };
        if num_splits > self.scratch.max_splits {
            return Err(invalid("num_splits exceeds pre-allocated FlashDecodeScratch"));
        }

        let n_qh = self.config.n_q_heads as i32;
        let n_kvh = self.config.n_kv_heads as i32;
        let hdim = self.config.head_dim as i32;
        let splits_i32 = num_splits as i32;
        let m_i32 = m_tokens as i32;
        let mask_flag = i32::from(use_tree_mask);
        let hot_flag = i32::from(self.config.hot_tail_enabled);

        let (hot_k_ref, hot_v_ref) = if self.config.hot_tail_enabled {
            (&seq.hot_k_f16[layer], &seq.hot_v_f16[layer])
        } else {
            (&self.dummy_u16, &self.dummy_u16)
        };

        if self.config.format == KvPageFormat::Fp16 {
            let mut b = self.stream.launch_builder(&self.fn_fp16_flash_decode);
            b.arg(q_d)
                .arg(&self.layer_pools[layer])
                .arg(&seq.block_table_d)
                .arg(&seq.seq_len_d)
                .arg(&seq.tree_attn_mask_d)
                .arg(&mut self.scratch.part_o)
                .arg(&mut self.scratch.part_m)
                .arg(&mut self.scratch.part_l)
                .arg(&n_qh)
                .arg(&n_kvh)
                .arg(&hdim)
                .arg(&splits_i32)
                .arg(&m_i32)
                .arg(&mask_flag);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (
                        num_splits as u32,
                        self.config.n_q_heads as u32,
                        m_tokens as u32,
                    ),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        } else if self.config.head_dim == 128 {
            let gqa_group = self.config.n_q_heads / self.config.n_kv_heads;
            let q_tiles = gqa_group.div_ceil(8);
            let grid_y = (self.config.n_kv_heads * q_tiles) as u32;
            let func = match self.config.format {
                KvPageFormat::K4V4Hadamard => &self.fn_k4v4_flash_decode,
                KvPageFormat::Fp8E4M3Hadamard => &self.fn_fp8_flash_decode,
                KvPageFormat::Fp16 => unreachable!("handled above"),
            };
            let mut b = self.stream.launch_builder(func);
            b.arg(q_d)
                .arg(&self.layer_pools[layer])
                .arg(&seq.block_table_d)
                .arg(&seq.seq_len_d)
                .arg(&seq.paged_len_d)
                .arg(hot_k_ref)
                .arg(hot_v_ref)
                .arg(&seq.tree_attn_mask_d)
                .arg(&mut self.scratch.part_o)
                .arg(&mut self.scratch.part_m)
                .arg(&mut self.scratch.part_l)
                .arg(&n_qh)
                .arg(&n_kvh)
                .arg(&splits_i32)
                .arg(&m_i32)
                .arg(&mask_flag)
                .arg(&hot_flag);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (num_splits as u32, grid_y, m_tokens as u32),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        } else {
            let is_fp8 = self.config.format.is_fp8();
            let mut b = self.stream.launch_builder(&self.fn_flash_decode_general);
            b.arg(q_d)
                .arg(&self.layer_pools[layer])
                .arg(&seq.block_table_d)
                .arg(&seq.seq_len_d)
                .arg(&seq.paged_len_d)
                .arg(hot_k_ref)
                .arg(hot_v_ref)
                .arg(&seq.tree_attn_mask_d)
                .arg(&mut self.scratch.part_o)
                .arg(&mut self.scratch.part_m)
                .arg(&mut self.scratch.part_l)
                .arg(&n_qh)
                .arg(&n_kvh)
                .arg(&hdim)
                .arg(&splits_i32)
                .arg(&m_i32)
                .arg(&mask_flag)
                .arg(&hot_flag)
                .arg(&is_fp8);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (
                        num_splits as u32,
                        self.config.n_q_heads as u32,
                        m_tokens as u32,
                    ),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        let mut rb = self.stream.launch_builder(&self.fn_flash_reduce);
        rb.arg(&self.scratch.part_o)
            .arg(&self.scratch.part_m)
            .arg(&self.scratch.part_l)
            .arg(out_d)
            .arg(&n_qh)
            .arg(&hdim)
            .arg(&splits_i32);
        unsafe {
            rb.launch(LaunchConfig {
                grid_dim: (self.config.n_q_heads as u32, m_tokens as u32, 1),
                block_dim: (self.config.head_dim as u32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        Ok(())
    }

    /// Multi-slot batched FP16 paged KV store (`KvPageFormat::Fp16`), 100% CUDA-Graph capturable.
    #[allow(clippy::too_many_arguments)]
    pub fn append_slots_fp16(
        &self,
        layer: usize,
        k_new_d: &CudaSlice<f32>,
        v_new_d: &CudaSlice<f32>,
        block_tables_d: &CudaSlice<i32>,
        row_slot_idx_d: &CudaSlice<i32>,
        positions_d: &CudaSlice<i32>,
        total_rows: usize,
    ) -> Result<()> {
        if self.config.format != KvPageFormat::Fp16 {
            return Err(invalid("append_slots_fp16 requires KvPageFormat::Fp16"));
        }
        if total_rows == 0 {
            return Ok(());
        }
        let max_blocks = self.config.max_blocks_per_seq() as i32;
        let rows_i32 = total_rows as i32;
        let n_kvh = self.config.n_kv_heads as i32;
        let hdim = self.config.head_dim as i32;
        let mut b = self.stream.launch_builder(&self.fn_append_slots_fp16);
        b.arg(k_new_d)
            .arg(v_new_d)
            .arg(&self.layer_pools[layer])
            .arg(block_tables_d)
            .arg(row_slot_idx_d)
            .arg(positions_d)
            .arg(&max_blocks)
            .arg(&rows_i32)
            .arg(&n_kvh)
            .arg(&hdim);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (
                    (total_rows as u32).div_ceil(4),
                    self.config.n_kv_heads as u32,
                    1,
                ),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        Ok(())
    }

    /// Multi-slot split-KV paged decode attention partials only (`KvPageFormat::Fp16`),
    /// leaving online LSE reduction to either `paged_k4v4_flash_reduce` or fused
    /// `slot_paged_combine_o_prep` (PLT1 prepacked fast path).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode_slots_fp16_partials(
        &self,
        layer: usize,
        q_d: &CudaSlice<f32>,
        block_tables_d: &CudaSlice<i32>,
        positions_d: &CudaSlice<i32>,
        part_o_d: &mut CudaSlice<f32>,
        part_m_d: &mut CudaSlice<f32>,
        part_l_d: &mut CudaSlice<f32>,
        n_rows: usize,
        num_splits: usize,
    ) -> Result<()> {
        if self.config.format != KvPageFormat::Fp16 {
            return Err(invalid(
                "attention_decode_slots_fp16 requires KvPageFormat::Fp16",
            ));
        }
        if n_rows == 0 || num_splits == 0 {
            return Err(invalid(
                "attention_decode_slots_fp16 requires n_rows > 0 and num_splits > 0",
            ));
        }
        let n_qh = self.config.n_q_heads as i32;
        let n_kvh = self.config.n_kv_heads as i32;
        let hdim = self.config.head_dim as i32;
        let max_blocks = self.config.max_blocks_per_seq() as i32;
        let splits_i32 = num_splits as i32;
        let gqa_group = self.config.n_q_heads / self.config.n_kv_heads;
        let q_tiles = gqa_group.div_ceil(8);
        let grid_y = (self.config.n_kv_heads * q_tiles) as u32;

        let mut b = self
            .stream
            .launch_builder(&self.fn_attention_decode_slots_fp16);
        b.arg(q_d)
            .arg(&self.layer_pools[layer])
            .arg(block_tables_d)
            .arg(positions_d)
            .arg(&mut *part_o_d)
            .arg(&mut *part_m_d)
            .arg(&mut *part_l_d)
            .arg(&n_qh)
            .arg(&n_kvh)
            .arg(&hdim)
            .arg(&max_blocks)
            .arg(&splits_i32);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (num_splits as u32, grid_y, n_rows as u32),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        Ok(())
    }

    /// Multi-slot split-KV paged decode attention + online LSE reduction (`KvPageFormat::Fp16`).
    /// Reads per-row `seq_len = positions_d[row] + 1` and `block_tables_d` from fixed-shape device
    /// buffers with constant `num_splits`, so 1 CUDA Graph per `(rows, logits_only)` covers all
    /// sequence lengths.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode_slots_fp16(
        &self,
        layer: usize,
        q_d: &CudaSlice<f32>,
        block_tables_d: &CudaSlice<i32>,
        positions_d: &CudaSlice<i32>,
        part_o_d: &mut CudaSlice<f32>,
        part_m_d: &mut CudaSlice<f32>,
        part_l_d: &mut CudaSlice<f32>,
        out_d: &mut CudaSlice<f32>,
        n_rows: usize,
        num_splits: usize,
    ) -> Result<()> {
        self.attention_decode_slots_fp16_partials(
            layer,
            q_d,
            block_tables_d,
            positions_d,
            part_o_d,
            part_m_d,
            part_l_d,
            n_rows,
            num_splits,
        )?;
        let n_qh = self.config.n_q_heads as i32;
        let hdim = self.config.head_dim as i32;
        let splits_i32 = num_splits as i32;

        let mut rb = self.stream.launch_builder(&self.fn_flash_reduce);
        rb.arg(&*part_o_d)
            .arg(&*part_m_d)
            .arg(&*part_l_d)
            .arg(out_d)
            .arg(&n_qh)
            .arg(&hdim)
            .arg(&splits_i32);
        unsafe {
            rb.launch(LaunchConfig {
                grid_dim: (self.config.n_q_heads as u32, n_rows as u32, 1),
                block_dim: (self.config.head_dim as u32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        Ok(())
    }

    /// Multi-slot (and single-slot) causal prefill attention over `KvPageFormat::Fp16` pages.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_slots_fp16(
        &self,
        layer: usize,
        q_d: &CudaSlice<f32>,
        block_tables_d: &CudaSlice<i32>,
        segments_d: &CudaSlice<i32>,
        out_d: &mut CudaSlice<f32>,
        num_segments: usize,
        max_q_tiles_8: u32,
    ) -> Result<()> {
        if self.config.format != KvPageFormat::Fp16 {
            return Err(invalid(
                "attention_prefill_slots_fp16 requires KvPageFormat::Fp16",
            ));
        }
        if num_segments == 0 || max_q_tiles_8 == 0 {
            return Ok(());
        }
        let n_qh = self.config.n_q_heads as i32;
        let n_kvh = self.config.n_kv_heads as i32;
        let hdim = self.config.head_dim as i32;
        let max_blocks = self.config.max_blocks_per_seq() as i32;

        let mut b = self
            .stream
            .launch_builder(&self.fn_attention_prefill_slots_fp16);
        b.arg(q_d)
            .arg(&self.layer_pools[layer])
            .arg(block_tables_d)
            .arg(segments_d)
            .arg(out_d)
            .arg(&n_qh)
            .arg(&n_kvh)
            .arg(&hdim)
            .arg(&max_blocks);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (
                    self.config.n_q_heads as u32,
                    max_q_tiles_8,
                    num_segments as u32,
                ),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Internal Helpers
    // -------------------------------------------------------------------------

    fn alloc_pages_with_eviction(&mut self, count: usize, _prev: Option<i32>) -> Result<Vec<i32>> {
        if self.allocator.free_pages() < count {
            let deficit = count - self.allocator.free_pages();
            self.radix.evict_lru_leaves(&mut self.allocator, deficit);
        }
        self.allocator.alloc_extent(count)
    }

    fn alloc_one_with_eviction(&mut self, prev: Option<i32>) -> Result<i32> {
        if self.allocator.free_pages() == 0 {
            self.radix.evict_lru_leaves(&mut self.allocator, 1);
        }
        self.allocator.alloc_page_after(prev)
    }

    fn copy_physical_page_all_layers(&mut self, src_page: i32, dst_page: i32) -> Result<()> {
        if src_page == dst_page {
            return Ok(());
        }
        let page_bytes =
            self.config.n_kv_heads * self.config.format.page_head_bytes(self.config.head_dim);
        let src_off = (src_page as usize) * page_bytes;
        let dst_off = (dst_page as usize) * page_bytes;
        for pool in &mut self.layer_pools {
            if src_off < dst_off {
                let (left, mut right) = pool.split_at_mut(dst_off);
                let src = left.slice(src_off..src_off + page_bytes);
                let mut dst = right.slice_mut(0..page_bytes);
                self.stream.memcpy_dtod(&src, &mut dst).map_err(failure)?;
            } else {
                let (mut left, right) = pool.split_at_mut(src_off);
                let src = right.slice(0..page_bytes);
                let mut dst = left.slice_mut(dst_off..dst_off + page_bytes);
                self.stream.memcpy_dtod(&src, &mut dst).map_err(failure)?;
            }
        }
        Ok(())
    }

    fn sync_block_table_slice(
        &self,
        seq: &mut SequenceKvState,
        offset_blocks: usize,
        ids: &[i32],
    ) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let mut dst = seq
            .block_table_d
            .slice_mut(offset_blocks..offset_blocks + ids.len());
        self.stream.memcpy_htod(ids, &mut dst).map_err(failure)
    }

    fn sync_lengths(&self, seq: &mut SequenceKvState) -> Result<()> {
        self.stream
            .memcpy_htod(&[seq.seq_len as i32], &mut seq.seq_len_d)
            .map_err(failure)?;
        self.stream
            .memcpy_htod(&[seq.paged_len as i32], &mut seq.paged_len_d)
            .map_err(failure)
    }

    fn register_sealed_pages(&mut self, seq: &mut SequenceKvState, from_pos: usize, to_pos: usize) {
        let start_page = from_pos / PAGE_TOKENS;
        let end_page = to_pos / PAGE_TOKENS;
        for p in start_page..end_page {
            let parent_hash = if p == 0 {
                RadixPrefixTable::ROOT_HASH
            } else {
                seq.page_hashes[p - 1]
            };
            let toks: &[i32; PAGE_TOKENS] = seq.tokens[p * PAGE_TOKENS..(p + 1) * PAGE_TOKENS]
                .try_into()
                .expect("full 16-token page");
            let pid = seq.block_table[p];
            let (h, _) = self
                .radix
                .insert_sealed_page(parent_hash, toks, pid, &mut self.allocator);
            if p < seq.page_hashes.len() {
                seq.page_hashes[p] = h;
            } else {
                seq.page_hashes.push(h);
            }
        }
    }

    fn launch_seal_hot_ring(
        &self,
        layer: usize,
        seq: &SequenceKvState,
        seal_start_pos: usize,
        num_seal_tokens: usize,
    ) -> Result<()> {
        let start_i32 = seal_start_pos as i32;
        let count_i32 = num_seal_tokens as i32;
        let n_kvh = self.config.n_kv_heads as i32;
        let hdim = self.config.head_dim as i32;
        let is_fp8 = self.config.format.is_fp8();
        let mut b = self.stream.launch_builder(&self.fn_seal_hot_ring);
        b.arg(&seq.hot_k_f16[layer])
            .arg(&seq.hot_v_f16[layer])
            .arg(&self.layer_pools[layer])
            .arg(&seq.block_table_d)
            .arg(&start_i32)
            .arg(&count_i32)
            .arg(&n_kvh)
            .arg(&hdim)
            .arg(&is_fp8);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (
                    (num_seal_tokens as u32).div_ceil(4),
                    self.config.n_kv_heads as u32,
                    1,
                ),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// Live RTX 5090 (sm_120) Hardware Unit Tests
// -----------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn radix_peek_prefix_len_is_pure_read_only() {
        let mut alloc = PagePoolAllocator::new(16);
        let mut radix = RadixPrefixTable::new();

        // Empty table returns 0 without mutating clock.
        let p0: Vec<i32> = (0..40).collect();
        assert_eq!(radix.peek_prefix_len(&p0), 0);
        assert_eq!(radix.clock, 0);

        // Insert 2 sealed pages (32 tokens).
        let page0: [i32; PAGE_TOKENS] = p0[0..PAGE_TOKENS].try_into().unwrap();
        let page1: [i32; PAGE_TOKENS] = p0[PAGE_TOKENS..2 * PAGE_TOKENS].try_into().unwrap();
        let id0 = alloc.alloc_page_after(None).unwrap();
        let id1 = alloc.alloc_page_after(Some(id0)).unwrap();
        let (h0, pid0) = radix.insert_sealed_page(RadixPrefixTable::ROOT_HASH, &page0, id0, &mut alloc);
        let (h1, pid1) = radix.insert_sealed_page(h0, &page1, id1, &mut alloc);
        assert_eq!(pid0, id0);
        assert_eq!(pid1, id1);

        let clock_before = radix.clock;
        let tick0_before = radix.entries.get(&h0).unwrap().last_access_tick;
        let tick1_before = radix.entries.get(&h1).unwrap().last_access_tick;
        let ref0_before = alloc.ref_count(id0);
        let ref1_before = alloc.ref_count(id1);

        // Full 2-page match + 8 unaligned tail tokens => 32.
        assert_eq!(radix.peek_prefix_len(&p0), 2 * PAGE_TOKENS);
        // Short prompt (< 16 tokens) => 0.
        assert_eq!(radix.peek_prefix_len(&p0[..PAGE_TOKENS - 1]), 0);
        // Diverges in page 1 => 16.
        let mut diverge = p0.clone();
        diverge[PAGE_TOKENS + 3] = 9999;
        assert_eq!(radix.peek_prefix_len(&diverge), PAGE_TOKENS);
        // Diverges in page 0 => 0.
        let mut miss = p0.clone();
        miss[0] = 7777;
        assert_eq!(radix.peek_prefix_len(&miss), 0);

        // Assert strict purity: clock, last_access_tick, and allocator refcounts untouched!
        assert_eq!(radix.clock, clock_before);
        assert_eq!(radix.entries.get(&h0).unwrap().last_access_tick, tick0_before);
        assert_eq!(radix.entries.get(&h1).unwrap().last_access_tick, tick1_before);
        assert_eq!(alloc.ref_count(id0), ref0_before);
        assert_eq!(alloc.ref_count(id1), ref1_before);
    }

    /// Deterministic SplitMix64 PRNG + Box-Muller normal generator for reproducible tests.
    struct DetRng(u64);

    impl DetRng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f32_open01(&mut self) -> f32 {
            let u = (self.next_u64() >> 40) as u32;
            ((u as f32) + 0.5) * (1.0 / 16_777_216.0)
        }

        fn next_normal(&mut self) -> f32 {
            let u1 = self.next_f32_open01().max(1.0e-7);
            let u2 = self.next_f32_open01();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }
    }

    fn exact_f32_attention_cpu(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_q_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let gqa_group = n_q_heads / n_kv_heads;
        let inv_sqrt_d = 1.0 / (head_dim as f64).sqrt();
        let mut out = vec![0.0f32; n_q_heads * head_dim];
        let mut max_weights = vec![0.0f32; n_q_heads];

        for qh in 0..n_q_heads {
            let kvh = qh / gqa_group;
            let q_slice = &q[qh * head_dim..(qh + 1) * head_dim];
            let mut scores = vec![0.0f64; seq_len];
            let mut m = f64::NEG_INFINITY;
            for t in 0..seq_len {
                let k_slice = &k[(t * n_kv_heads + kvh) * head_dim..(t * n_kv_heads + kvh + 1) * head_dim];
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q_slice[d]) * f64::from(k_slice[d]);
                }
                let s = dot * inv_sqrt_d;
                scores[t] = s;
                if s > m {
                    m = s;
                }
            }
            let mut l = 0.0f64;
            let mut acc = vec![0.0f64; head_dim];
            let mut best_p = 0.0f64;
            for t in 0..seq_len {
                let p = (scores[t] - m).exp();
                l += p;
                if p > best_p {
                    best_p = p;
                }
                let v_slice = &v[(t * n_kv_heads + kvh) * head_dim..(t * n_kv_heads + kvh + 1) * head_dim];
                for d in 0..head_dim {
                    acc[d] += p * f64::from(v_slice[d]);
                }
            }
            max_weights[qh] = (best_p / l) as f32;
            for d in 0..head_dim {
                out[qh * head_dim + d] = (acc[d] / l) as f32;
            }
        }
        (out, max_weights)
    }

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn fwht128_hadamard_crushes_heavy_channel_outliers_and_needle_spikes() {
        let seq_len = 4_096usize;
        let needle_pos = 1_337usize;
        let n_q_heads = 32usize;
        let n_kv_heads = 4usize;
        let head_dim = 128usize;
        let gqa_group = n_q_heads / n_kv_heads;

        assert_eq!(
            KvPageFormat::K4V4Hadamard.bytes_per_token_per_layer(n_kv_heads, head_dim),
            544
        );
        assert_eq!(
            KvPageFormat::Fp8E4M3Hadamard.bytes_per_token_per_layer(n_kv_heads, head_dim),
            1_088
        );
        let ratio = KvPageFormat::K4V4Hadamard.compression_ratio_vs_fp16(n_kv_heads, head_dim);
        assert!((ratio - 3.7647).abs() < 0.01, "unexpected ratio {ratio}");

        let mut rng = DetRng::new(0x5090_CA7E_2026);

        // 20x persistent heavy-tailed channel outliers on K (modeling Qwen3-30B-A3B).
        let mut chan_scale = vec![1.0f32; head_dim];
        chan_scale[3] = 18.0;
        chan_scale[17] = 15.0;
        chan_scale[63] = 20.0;
        chan_scale[109] = 16.0;
        chan_scale[29] = 6.5;
        chan_scale[88] = 7.5;

        let mut q = vec![0.0f32; n_q_heads * head_dim];
        for h in 0..n_q_heads {
            for d in 0..head_dim {
                let q_boost = if d == 3 || d == 63 { 2.2 } else { 0.85 };
                q[h * head_dim + d] = rng.next_normal() * q_boost;
            }
        }

        // Token-major [seq_len, n_kv_heads, head_dim]
        let mut k = vec![0.0f32; seq_len * n_kv_heads * head_dim];
        let mut v = vec![0.0f32; seq_len * n_kv_heads * head_dim];
        for t in 0..seq_len {
            for h in 0..n_kv_heads {
                for d in 0..head_dim {
                    k[(t * n_kv_heads + h) * head_dim + d] = rng.next_normal() * chan_scale[d] * 0.35;
                    v[(t * n_kv_heads + h) * head_dim + d] = rng.next_normal() * 0.5;
                }
            }
        }

        // Plant a sharp passkey needle at token 1,337 so head 0 of every GQA group
        // focuses overwhelmingly (> 99% weight) on token 1,337 and retrieves its passkey V!
        let mut needle_passkey = vec![0.0f32; n_kv_heads * head_dim];
        for h in 0..n_kv_heads {
            let q_target = h * gqa_group;
            for d in 0..head_dim {
                k[(needle_pos * n_kv_heads + h) * head_dim + d] = q[q_target * head_dim + d] * 2.6;
                let pk = if (d + h) % 2 == 0 { 3.5f32 } else { -3.5f32 };
                v[(needle_pos * n_kv_heads + h) * head_dim + d] = pk;
                needle_passkey[h * head_dim + d] = pk;
            }
        }

        let (ref_out, ref_peak_w) =
            exact_f32_attention_cpu(&q, &k, &v, n_q_heads, n_kv_heads, head_dim, seq_len);
        assert!(
            ref_peak_w[0] > 0.95,
            "expected sharp needle concentration on head 0, got {}",
            ref_peak_w[0]
        );

        // Live RTX 5090 Paged K4V4 + FWHT-128 evaluation
        let cfg = PagedKvConfig {
            n_layers: 1,
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_pages: 512,
            max_seq_len: 8_192,
            format: KvPageFormat::K4V4Hadamard,
            hot_tail_enabled: false,
            default_splits: 32,
        };
        let mut arena = PagedKvArena::open_on_device(0, cfg, None).expect("open PagedKvArena");
        let mut seq = arena.new_sequence().expect("new_sequence");
        let tokens: Vec<i32> = (0..seq_len as i32).collect();

        let k_d = arena.stream().clone_htod(&k).expect("upload K");
        let v_d = arena.stream().clone_htod(&v).expect("upload V");
        let q_d = arena.stream().clone_htod(&q).expect("upload Q");
        let mut out_d = arena
            .stream()
            .alloc_zeros::<f32>(n_q_heads * head_dim)
            .expect("alloc out");

        arena
            .append_single_layer_f32(&mut seq, &tokens, &k_d, &v_d)
            .expect("append K4V4");
        arena
            .flash_decode_layer(0, &seq, &q_d, &mut out_d, 1, false)
            .expect("flash_decode K4V4");
        let k4v4_out = arena.stream().clone_dtoh(&out_d).expect("dtoh out");

        let cos_k4v4 = cosine_similarity(&k4v4_out, &ref_out);
        let max_err_k4v4 = max_abs_diff(&k4v4_out, &ref_out);

        // Verify exact passkey needle retrieval on all 4 GQA needle heads (qh = 0, 8, 16, 24).
        let mut needle_sign_matches = 0usize;
        let mut needle_total = 0usize;
        for h in 0..n_kv_heads {
            let qh = h * gqa_group;
            let got = &k4v4_out[qh * head_dim..(qh + 1) * head_dim];
            let exp = &needle_passkey[h * head_dim..(h + 1) * head_dim];
            let needle_cos = cosine_similarity(got, exp);
            assert!(
                needle_cos > 0.9990,
                "needle head {qh} failed passkey cosine: {needle_cos}"
            );
            for d in 0..head_dim {
                needle_total += 1;
                if got[d].signum() == exp[d].signum() && (got[d] - exp[d]).abs() < 0.25 {
                    needle_sign_matches += 1;
                }
            }
        }
        println!(
            "[Test 1] PagedK4V4+FWHT128 @ S=4096 (20x outliers + needle@1337): cos={cos_k4v4:.6}, max_abs_err={max_err_k4v4:.5}, needle_bits={needle_sign_matches}/{needle_total}"
        );
        assert!(
            cos_k4v4 >= 0.9990,
            "PagedK4V4 cosine {cos_k4v4:.6} below 0.9990 gate"
        );
        assert_eq!(needle_sign_matches, needle_total);

        // Also verify FP8 E4M3 + 64-token FP16 Hot-Tail mode on the same outlier+needle tensor!
        let cfg_fp8_hot = PagedKvConfig {
            n_layers: 1,
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_pages: 512,
            max_seq_len: 8_192,
            format: KvPageFormat::Fp8E4M3Hadamard,
            hot_tail_enabled: true,
            default_splits: 32,
        };
        let mut arena_fp8 =
            PagedKvArena::open_on_device(0, cfg_fp8_hot, None).expect("open FP8 arena");
        let mut seq_fp8 = arena_fp8.new_sequence().expect("new_sequence FP8");
        let k_d2 = arena_fp8.stream().clone_htod(&k).expect("upload K2");
        let v_d2 = arena_fp8.stream().clone_htod(&v).expect("upload V2");
        let q_d2 = arena_fp8.stream().clone_htod(&q).expect("upload Q2");
        let mut out_d2 = arena_fp8
            .stream()
            .alloc_zeros::<f32>(n_q_heads * head_dim)
            .expect("alloc out2");
        arena_fp8
            .append_single_layer_f32(&mut seq_fp8, &tokens, &k_d2, &v_d2)
            .expect("append FP8+hot");
        assert_eq!(seq_fp8.seq_len, 4_096);
        assert_eq!(seq_fp8.paged_len, 4_032); // 64 tokens kept in exact FP16 hot tail!
        arena_fp8
            .flash_decode_layer(0, &seq_fp8, &q_d2, &mut out_d2, 1, false)
            .expect("decode FP8+hot");
        let fp8_out = arena_fp8.stream().clone_dtoh(&out_d2).expect("dtoh FP8");
        let cos_fp8 = cosine_similarity(&fp8_out, &ref_out);
        println!("[Test 1] PagedFp8E4M3+HotTail64 @ S=4096: cos={cos_fp8:.6}");
        assert!(cos_fp8 >= 0.9995, "PagedFp8 cosine {cos_fp8:.6} below 0.9995");
    }

    #[test]
    fn radix_prefix_cache_deduplicates_and_restores_19k_opencode_prefix() {
        let total_tokens = 19_008usize; // 1,188 pages of 16 tokens
        let shared_prefix = 18_992usize; // 1,187 pages of 16 tokens
        let n_q_heads = 32usize;
        let n_kv_heads = 4usize;
        let head_dim = 128usize;

        let cfg = PagedKvConfig {
            n_layers: 2,
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_pages: 4_000,
            max_seq_len: 32_768,
            format: KvPageFormat::K4V4Hadamard,
            hot_tail_enabled: false,
            default_splits: 64,
        };
        let mut arena = PagedKvArena::open_on_device(0, cfg.clone(), None).expect("open PagedKvArena");

        let req1_tokens: Vec<i32> = (0..total_tokens as i32)
            .map(|i| (i.wrapping_mul(31) ^ 0x1357) & 0xFFFF)
            .collect();
        let mut req2_tokens = req1_tokens.clone();
        for t in shared_prefix..total_tokens {
            req2_tokens[t] = 90_000 + (t - shared_prefix) as i32;
        }

        let mut rng = DetRng::new(0x19008_CAFE);
        let elem_per_tok = n_kv_heads * head_dim;
        let q_vec: Vec<f32> = (0..n_q_heads * head_dim)
            .map(|_| rng.next_normal() * 1.1)
            .collect();
        let mut k_req1: Vec<f32> = (0..total_tokens * elem_per_tok)
            .map(|_| rng.next_normal() * 0.5)
            .collect();
        let mut v_req1: Vec<f32> = (0..total_tokens * elem_per_tok)
            .map(|_| rng.next_normal() * 0.6)
            .collect();
        // Plant realistic attention sinks + code-context anchors inside the shared 18,992 prefix
        let gqa_group = n_q_heads / n_kv_heads;
        for &anchor in &[0usize, 512, 8_192, 16_384] {
            for h in 0..n_kv_heads {
                for qg in 0..gqa_group {
                    let qh = h * gqa_group + qg;
                    for d in 0..head_dim {
                        k_req1[(anchor * n_kv_heads + h) * head_dim + d] +=
                            q_vec[qh * head_dim + d] * 0.35;
                    }
                }
                for d in 0..head_dim {
                    v_req1[(anchor * n_kv_heads + h) * head_dim + d] =
                        if (d + anchor) % 2 == 0 { 2.0 } else { -1.5 };
                }
            }
        }

        // Turn 1: prefill all 19,008 tokens (1,188 pages) across 2 layers.
        let mut seq1 = arena.new_sequence().expect("seq1");
        let batch1 = arena.begin_append(&mut seq1, &req1_tokens).expect("begin_append 1");
        let k1_d = arena.stream().clone_htod(&k_req1).expect("k1_d");
        let v1_d = arena.stream().clone_htod(&v_req1).expect("v1_d");
        for l in 0..2 {
            arena
                .append_layer_f32(l, &seq1, &batch1, &k1_d, &v1_d)
                .expect("append layer");
        }
        assert_eq!(seq1.block_table.len(), 1_188);
        assert!(
            PagePoolAllocator::is_contiguous(&seq1.block_table),
            "Turn 1 1,188-page prefill must allocate 1 single sequential extent"
        );
        assert_eq!(arena.allocator.used_pages(), 1_188);

        let q_d = arena.stream().clone_htod(&q_vec).expect("q_d");
        let mut out1_before_d = arena
            .stream()
            .alloc_zeros::<f32>(n_q_heads * head_dim)
            .expect("out1_before");
        arena
            .flash_decode_layer(0, &seq1, &q_d, &mut out1_before_d, 1, false)
            .expect("decode seq1 before");
        let out1_before = arena.stream().clone_dtoh(&out1_before_d).expect("dtoh");

        // Benchmark pure O(S/16) CPU match_and_acquire_prefix directly on 19k tokens:
        let t_cpu = Instant::now();
        let (probe_restored, probe_bt) = arena.match_and_acquire_prefix(&req2_tokens);
        let match_us = t_cpu.elapsed().as_secs_f64() * 1.0e6;
        assert_eq!(probe_restored, 18_992);
        assert_eq!(probe_bt.len(), 1_187);
        for pid in probe_bt {
            arena.allocator.release(pid);
        }

        // Turn 2: restore 18,992-token shared prefix (1,187 pages) with ZERO re-append!
        let (restored, mut seq2) = arena
            .restore_sequence_from_prefix(&req2_tokens)
            .expect("restore req2");

        assert_eq!(restored, 18_992);
        assert_eq!(seq2.block_table.len(), 1_187);
        assert_eq!(&seq2.block_table[..], &seq1.block_table[..1_187]);
        assert!(PagePoolAllocator::is_contiguous(&seq2.block_table));
        // Still only 1,188 physical pages allocated in total before appending the 16 tail tokens!
        assert_eq!(arena.allocator.used_pages(), 1_188);

        // Append ONLY the 16 divergent tail tokens [18,992 .. 19,008) for Turn 2!
        let k_tail2: Vec<f32> = (0..16 * elem_per_tok)
            .map(|_| rng.next_normal() * 0.9)
            .collect();
        let v_tail2: Vec<f32> = (0..16 * elem_per_tok)
            .map(|_| rng.next_normal() * 0.9)
            .collect();
        let k_tail2_d = arena.stream().clone_htod(&k_tail2).expect("k_tail2_d");
        let v_tail2_d = arena.stream().clone_htod(&v_tail2).expect("v_tail2_d");
        let batch2 = arena
            .begin_append(&mut seq2, &req2_tokens[restored..])
            .expect("begin_append 2");
        for l in 0..2 {
            arena
                .append_layer_f32(l, &seq2, &batch2, &k_tail2_d, &v_tail2_d)
                .expect("append tail2");
        }
        assert_eq!(seq2.seq_len, 19_008);
        assert_eq!(arena.allocator.used_pages(), 1_189); // 1,188 + exactly 1 new physical page!

        // Verify Turn 2 GPU output matches a full uncached 19,008-token reference prefill!
        let mut k_req2_full = k_req1[..shared_prefix * elem_per_tok].to_vec();
        k_req2_full.extend_from_slice(&k_tail2);
        let mut v_req2_full = v_req1[..shared_prefix * elem_per_tok].to_vec();
        v_req2_full.extend_from_slice(&v_tail2);
        let (ref_out2, _) = exact_f32_attention_cpu(
            &q_vec,
            &k_req2_full,
            &v_req2_full,
            n_q_heads,
            n_kv_heads,
            head_dim,
            total_tokens,
        );
        let mut out2_d = arena
            .stream()
            .alloc_zeros::<f32>(n_q_heads * head_dim)
            .expect("out2");
        arena
            .flash_decode_layer(0, &seq2, &q_d, &mut out2_d, 1, false)
            .expect("decode seq2");
        let out2 = arena.stream().clone_dtoh(&out2_d).expect("dtoh out2");
        let cos2 = cosine_similarity(&out2, &ref_out2);
        assert!(cos2 > 0.9990, "restored 19k Turn 2 cosine too low: {cos2}");

        // Also verify 100% BIT-IDENTICAL output against a fresh uncached 19,008-token PagedK4V4 prefill!
        let mut arena_fresh = PagedKvArena::open_on_device(0, cfg, None).expect("fresh arena");
        let mut seq_fresh = arena_fresh.new_sequence().expect("seq_fresh");
        let k2_full_d = arena_fresh.stream().clone_htod(&k_req2_full).expect("k2_full_d");
        let v2_full_d = arena_fresh.stream().clone_htod(&v_req2_full).expect("v2_full_d");
        let q_fresh_d = arena_fresh.stream().clone_htod(&q_vec).expect("q_fresh_d");
        let mut out_fresh_d = arena_fresh
            .stream()
            .alloc_zeros::<f32>(n_q_heads * head_dim)
            .expect("out_fresh_d");
        let batch_fresh = arena_fresh
            .begin_append(&mut seq_fresh, &req2_tokens)
            .expect("begin_append fresh");
        arena_fresh
            .append_layer_f32(0, &seq_fresh, &batch_fresh, &k2_full_d, &v2_full_d)
            .expect("append fresh");
        arena_fresh
            .flash_decode_layer(0, &seq_fresh, &q_fresh_d, &mut out_fresh_d, 1, false)
            .expect("decode fresh");
        let out_fresh = arena_fresh.stream().clone_dtoh(&out_fresh_d).expect("dtoh fresh");
        for (a, b) in out2.iter().zip(&out_fresh) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "Radix-restored 19k Turn 2 must be BIT-IDENTICAL to full uncached prefill!"
            );
        }

        // Test Copy-on-Write fork: rewind seq2 into shared page 1,186 (len = 18,984 = 1186*16 + 8)
        // and overwrite its upper 8 slots; verify page 1,186 forks cleanly while seq1 stays bit-exact!
        let shared_pid_before = seq2.block_table[1_186];
        assert_eq!(shared_pid_before, seq1.block_table[1_186]);
        arena.rewind_to(&mut seq2, 18_984).expect("rewind_to mid-page");
        let cow_toks = [777_001i32; 8];
        let k_cow: Vec<f32> = vec![4.0; 8 * elem_per_tok];
        let v_cow: Vec<f32> = vec![-4.0; 8 * elem_per_tok];
        let k_cow_d = arena.stream().clone_htod(&k_cow).expect("k_cow_d");
        let v_cow_d = arena.stream().clone_htod(&v_cow).expect("v_cow_d");
        let batch_cow = arena.begin_append(&mut seq2, &cow_toks).expect("begin_append cow");
        for l in 0..2 {
            arena
                .append_layer_f32(l, &seq2, &batch_cow, &k_cow_d, &v_cow_d)
                .expect("append cow");
        }
        assert_ne!(
            seq2.block_table[1_186], seq1.block_table[1_186],
            "CoW must allocate a distinct physical page when mutating shared page 1,186"
        );

        let mut out1_after_d = arena
            .stream()
            .alloc_zeros::<f32>(n_q_heads * head_dim)
            .expect("out1_after");
        arena
            .flash_decode_layer(0, &seq1, &q_d, &mut out1_after_d, 1, false)
            .expect("decode seq1 after CoW");
        let out1_after = arena.stream().clone_dtoh(&out1_after_d).expect("dtoh after");
        for (a, b) in out1_before.iter().zip(&out1_after) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "CoW mutation on seq2 corrupted seq1's shared prefix output!"
            );
        }

        println!(
            "[Test 2] 19,008-tok opencode prefix cache: restored={restored} (1,187 pages) in {match_us:.2} us, Turn-2 cos={cos2:.6}, CoW isolation bit-exact"
        );
    }

    #[test]
    fn speculative_tree_mask_and_rewind_parity() {
        // Non-aligned 250-token prefix (15*16 + 10) so the 7-node SpecTree [250..257)
        // straddles page 15 and page 16!
        let prefix_len = 250usize;
        let m_tree = 7usize;
        let n_q_heads = 32usize;
        let n_kv_heads = 4usize;
        let head_dim = 128usize;
        let elem_kv = n_kv_heads * head_dim;
        let elem_q = n_q_heads * head_dim;

        // 7-node branching speculative tree:
        //   0 (root)
        //   ├── 1
        //   │   ├── 3
        //   │   │   └── 6
        //   │   └── 4
        //   └── 2
        //       └── 5
        let ancestors: [&[usize]; 7] = [
            &[0],
            &[0, 1],
            &[0, 2],
            &[0, 1, 3],
            &[0, 1, 4],
            &[0, 2, 5],
            &[0, 1, 3, 6],
        ];
        let mut tree_mask = [0u64; MAX_SPEC_TREE_TOKENS];
        for (node, &anc) in ancestors.iter().enumerate() {
            let mut bits = 0u64;
            for &c in anc {
                bits |= 1u64 << c;
            }
            tree_mask[node] = bits;
        }

        let mut rng = DetRng::new(0xEB_47_BEEF);
        let k_prefix: Vec<f32> = (0..prefix_len * elem_kv)
            .map(|_| rng.next_normal() * 0.7)
            .collect();
        let v_prefix: Vec<f32> = (0..prefix_len * elem_kv)
            .map(|_| rng.next_normal() * 0.7)
            .collect();
        let k_tree: Vec<f32> = (0..m_tree * elem_kv)
            .map(|_| rng.next_normal() * 0.9)
            .collect();
        let v_tree: Vec<f32> = (0..m_tree * elem_kv)
            .map(|_| rng.next_normal() * 0.9)
            .collect();
        let q_tree: Vec<f32> = (0..m_tree * elem_q)
            .map(|_| rng.next_normal() * 0.8)
            .collect();

        let cfg = PagedKvConfig {
            n_layers: 1,
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_pages: 256,
            max_seq_len: 2_048,
            format: KvPageFormat::K4V4Hadamard,
            hot_tail_enabled: false,
            default_splits: 16,
        };
        let mut arena = PagedKvArena::open_on_device(0, cfg, None).expect("open PagedKvArena");

        let mut seq_tree = arena.new_sequence().expect("seq_tree");
        let prefix_toks: Vec<i32> = (1..=prefix_len as i32).collect();
        let tree_toks: Vec<i32> = (1000..1000 + m_tree as i32).collect();

        let kp_d = arena.stream().clone_htod(&k_prefix).expect("kp_d");
        let vp_d = arena.stream().clone_htod(&v_prefix).expect("vp_d");
        arena
            .append_single_layer_f32(&mut seq_tree, &prefix_toks, &kp_d, &vp_d)
            .expect("append prefix");

        let kt_d = arena.stream().clone_htod(&k_tree).expect("kt_d");
        let vt_d = arena.stream().clone_htod(&v_tree).expect("vt_d");
        arena
            .append_single_layer_f32(&mut seq_tree, &tree_toks, &kt_d, &vt_d)
            .expect("append tree");
        arena
            .set_tree_attn_mask(&mut seq_tree, &tree_mask)
            .expect("set mask");

        let qt_d = arena.stream().clone_htod(&q_tree).expect("qt_d");
        let mut tree_out_d = arena
            .stream()
            .alloc_zeros::<f32>(m_tree * elem_q)
            .expect("tree_out_d");
        arena
            .flash_decode_layer(0, &seq_tree, &qt_d, &mut tree_out_d, m_tree, true)
            .expect("flash_decode tree");
        let tree_out = arena.stream().clone_dtoh(&tree_out_d).expect("dtoh tree_out");

        // Compare EVERY node 0..7 against an independent single-branch causal evaluation!
        let mut worst_node_diff = 0.0f32;
        for (node, &branch) in ancestors.iter().enumerate() {
            let mut seq_ref = arena.new_sequence().expect("seq_ref");
            arena
                .append_single_layer_f32(&mut seq_ref, &prefix_toks, &kp_d, &vp_d)
                .expect("ref prefix");
            let mut branch_k = Vec::with_capacity(branch.len() * elem_kv);
            let mut branch_v = Vec::with_capacity(branch.len() * elem_kv);
            let mut branch_toks = Vec::with_capacity(branch.len());
            for &anc_idx in branch {
                branch_toks.push(tree_toks[anc_idx]);
                branch_k.extend_from_slice(&k_tree[anc_idx * elem_kv..(anc_idx + 1) * elem_kv]);
                branch_v.extend_from_slice(&v_tree[anc_idx * elem_kv..(anc_idx + 1) * elem_kv]);
            }
            let bk_d = arena.stream().clone_htod(&branch_k).expect("bk_d");
            let bv_d = arena.stream().clone_htod(&branch_v).expect("bv_d");
            arena
                .append_single_layer_f32(&mut seq_ref, &branch_toks, &bk_d, &bv_d)
                .expect("ref branch");

            let q_node = &q_tree[node * elem_q..(node + 1) * elem_q];
            let qn_d = arena.stream().clone_htod(q_node).expect("qn_d");
            let mut ref_node_d = arena.stream().alloc_zeros::<f32>(elem_q).expect("ref_node_d");
            arena
                .flash_decode_layer(0, &seq_ref, &qn_d, &mut ref_node_d, 1, false)
                .expect("decode ref branch");
            let ref_node = arena.stream().clone_dtoh(&ref_node_d).expect("dtoh ref_node");
            let got_node = &tree_out[node * elem_q..(node + 1) * elem_q];

            let diff = max_abs_diff(got_node, &ref_node);
            worst_node_diff = worst_node_diff.max(diff);
            assert!(
                diff < 1.0e-5,
                "tree node {node} (branch {branch:?}) diverged from causal branch: max_diff={diff}"
            );
            arena.free_sequence(&mut seq_ref).expect("free seq_ref");
        }

        // Accept path [0, 1] (at contiguous positions 250, 251 -> rewind_to(252)), then
        // append accepted bonus token + next decode token and verify parity with clean reference!
        arena
            .rewind_to(&mut seq_tree, prefix_len + 2)
            .expect("rewind_to accepted [0, 1]");
        assert_eq!(seq_tree.seq_len, 252);

        // Commit accepted node 3 (from branch [0, 1, 3]) + next bonus token at 252, 253
        let mut commit_k = k_tree[3 * elem_kv..4 * elem_kv].to_vec();
        let mut commit_v = v_tree[3 * elem_kv..4 * elem_kv].to_vec();
        let bonus_k: Vec<f32> = (0..elem_kv).map(|_| rng.next_normal() * 0.75).collect();
        let bonus_v: Vec<f32> = (0..elem_kv).map(|_| rng.next_normal() * 0.75).collect();
        commit_k.extend_from_slice(&bonus_k);
        commit_v.extend_from_slice(&bonus_v);

        let ck_d = arena.stream().clone_htod(&commit_k).expect("ck_d");
        let cv_d = arena.stream().clone_htod(&commit_v).expect("cv_d");
        arena
            .append_single_layer_f32(&mut seq_tree, &[tree_toks[3], 2026], &ck_d, &cv_d)
            .expect("append committed");

        // Fresh clean sequence with [prefix, node0, node1, node3, bonus]
        let mut seq_clean = arena.new_sequence().expect("seq_clean");
        arena
            .append_single_layer_f32(&mut seq_clean, &prefix_toks, &kp_d, &vp_d)
            .expect("clean prefix");
        let mut clean_tail_k = k_tree[0..2 * elem_kv].to_vec();
        clean_tail_k.extend_from_slice(&commit_k);
        let mut clean_tail_v = v_tree[0..2 * elem_kv].to_vec();
        clean_tail_v.extend_from_slice(&commit_v);
        let ctk_d = arena.stream().clone_htod(&clean_tail_k).expect("ctk_d");
        let ctv_d = arena.stream().clone_htod(&clean_tail_v).expect("ctv_d");
        arena
            .append_single_layer_f32(
                &mut seq_clean,
                &[tree_toks[0], tree_toks[1], tree_toks[3], 2026],
                &ctk_d,
                &ctv_d,
            )
            .expect("clean tail");

        let q_next: Vec<f32> = (0..elem_q).map(|_| rng.next_normal()).collect();
        let qnext_d = arena.stream().clone_htod(&q_next).expect("qnext_d");
        let mut out_rewound_d = arena.stream().alloc_zeros::<f32>(elem_q).expect("out_rewound");
        let mut out_clean_d = arena.stream().alloc_zeros::<f32>(elem_q).expect("out_clean");
        arena
            .flash_decode_layer(0, &seq_tree, &qnext_d, &mut out_rewound_d, 1, false)
            .expect("decode rewound");
        arena
            .flash_decode_layer(0, &seq_clean, &qnext_d, &mut out_clean_d, 1, false)
            .expect("decode clean");

        let out_rewound = arena.stream().clone_dtoh(&out_rewound_d).expect("dtoh rewound");
        let out_clean = arena.stream().clone_dtoh(&out_clean_d).expect("dtoh clean");
        let rewind_diff = max_abs_diff(&out_rewound, &out_clean);
        println!(
            "[Test 3] 7-node SpecTree mask max_diff={worst_node_diff:.2e}, post-rewind decode max_diff={rewind_diff:.2e}"
        );
        assert!(rewind_diff < 1.0e-6, "post-rewind decode mismatch: {rewind_diff}");
    }

    #[test]
    fn device_indirect_decode_is_cuda_graph_capturable() {
        let max_populated = 300usize; // 19 physical pages (crosses page boundaries!)
        let n_q_heads = 32usize;
        let n_kv_heads = 4usize;
        let head_dim = 128usize;
        let elem_kv = n_kv_heads * head_dim;
        let elem_q = n_q_heads * head_dim;

        let cfg = PagedKvConfig {
            n_layers: 1,
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_pages: 128,
            max_seq_len: 2_048,
            format: KvPageFormat::K4V4Hadamard,
            hot_tail_enabled: false,
            default_splits: 16,
        };
        let mut arena = PagedKvArena::open_on_device(0, cfg, None).expect("open PagedKvArena");
        let mut seq = arena.new_sequence().expect("new_sequence");

        let mut rng = DetRng::new(0xC0DA_62AF_5090);
        let k_all: Vec<f32> = (0..max_populated * elem_kv)
            .map(|_| rng.next_normal() * 0.8)
            .collect();
        let v_all: Vec<f32> = (0..max_populated * elem_kv)
            .map(|_| rng.next_normal() * 0.8)
            .collect();
        let q_vec: Vec<f32> = (0..elem_q).map(|_| rng.next_normal() * 0.9).collect();
        let toks: Vec<i32> = (0..max_populated as i32).collect();

        let k_d = arena.stream().clone_htod(&k_all).expect("k_d");
        let v_d = arena.stream().clone_htod(&v_all).expect("v_d");
        let q_d = arena.stream().clone_htod(&q_vec).expect("q_d");
        arena
            .append_single_layer_f32(&mut seq, &toks, &k_d, &v_d)
            .expect("populate 300 tokens");

        let mut graph_out_d = arena.stream().alloc_zeros::<f32>(elem_q).expect("graph_out_d");
        let mut eager_out_d = arena.stream().alloc_zeros::<f32>(elem_q).expect("eager_out_d");

        // Set initial seq_len_d = 256 and capture paged_k4v4_flash_decode + reduce into a CudaGraph!
        arena
            .write_device_seq_len(&mut seq, 256)
            .expect("init seq_len_d=256");
        arena.stream().synchronize().expect("sync before capture");

        let stream = arena.stream().clone();
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .expect("begin_capture");
        let capture_res = arena.flash_decode_layer(0, &seq, &q_d, &mut graph_out_d, 1, false);
        let graph = stream
            .end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
            .expect("end_capture")
            .expect("non-empty CudaGraph");
        capture_res.expect("flash_decode capture submission");

        // Mutate seq_len_d on device across multiple lengths (including unaligned & multi-page jumps)
        // WITHOUT re-capturing the CudaGraph, and verify 100% bit-identical FP32 output!
        for &test_len in &[256i32, 263, 272, 289, 300] {
            arena
                .write_device_seq_len(&mut seq, test_len)
                .expect("mutate seq_len_d on device");
            graph.launch().expect("launch captured CudaGraph");
            let graph_out = arena.stream().clone_dtoh(&graph_out_d).expect("dtoh graph_out");

            arena
                .flash_decode_layer(0, &seq, &q_d, &mut eager_out_d, 1, false)
                .expect("eager flash_decode");
            let eager_out = arena.stream().clone_dtoh(&eager_out_d).expect("dtoh eager_out");

            for (idx, (&g, &e)) in graph_out.iter().zip(&eager_out).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "CudaGraph replay mismatch at seq_len={test_len}, elem={idx}: graph={g} vs eager={e}"
                );
            }
        }
        stream.synchronize().expect("sync before dropping graph");
        drop(graph);
        println!(
            "[Test 4] CudaGraph device-indirect decode verified BIT-IDENTICAL across seq_len in [256, 263, 272, 289, 300]"
        );
    }

    #[test]
    fn general_head_dims_64_256_f16_append_and_sliding_hot_tail_seal() {
        let mut rng = DetRng::new(0x64_256_F16);

        for &head_dim in &[64usize, 256usize] {
            let n_q_heads = 16usize;
            let n_kv_heads = 4usize;
            let seq_len = 96usize; // > HOT_TAIL_CAP (64) -> exercises sliding ring seal!
            let elem_kv = n_kv_heads * head_dim;
            let elem_q = n_q_heads * head_dim;

            let q: Vec<f32> = (0..elem_q).map(|_| rng.next_normal() * 0.9).collect();
            let mut k: Vec<f32> = (0..seq_len * elem_kv)
                .map(|_| rng.next_normal() * 0.7)
                .collect();
            let mut v: Vec<f32> = (0..seq_len * elem_kv)
                .map(|_| rng.next_normal() * 0.6)
                .collect();
            // Add salient token at t = 41 (sealed into K4V4 page 2) and t = 90 (inside FP16 hot tail)
            for &salient in &[41usize, 90usize] {
                for h in 0..n_kv_heads {
                    for d in 0..head_dim {
                        k[(salient * n_kv_heads + h) * head_dim + d] =
                            q[(h * 4) * head_dim + d] * 2.2;
                        v[(salient * n_kv_heads + h) * head_dim + d] =
                            if d % 2 == 0 { 2.5 } else { -2.5 };
                    }
                }
            }

            let (ref_out, _) =
                exact_f32_attention_cpu(&q, &k, &v, n_q_heads, n_kv_heads, head_dim, seq_len);

            let cfg = PagedKvConfig {
                n_layers: 1,
                n_q_heads,
                n_kv_heads,
                head_dim,
                max_pages: 64,
                max_seq_len: 512,
                format: KvPageFormat::K4V4Hadamard,
                hot_tail_enabled: true,
                default_splits: 8,
            };
            let mut arena = PagedKvArena::open_on_device(0, cfg, None).expect("open general arena");
            let mut seq = arena.new_sequence().expect("seq");

            // Convert K, V to FP16 bits and append incrementally (first 20 tokens, then 1 by 1 to 96)
            // to exercise both unaligned hot-tail append and token-by-token ring sealing!
            let k_f16: Vec<u16> = k.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
            let v_f16: Vec<u16> = v.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
            let toks: Vec<i32> = (0..seq_len as i32).collect();

            let k_init_d = arena
                .stream()
                .clone_htod(&k_f16[..20 * elem_kv])
                .expect("k_init_d");
            let v_init_d = arena
                .stream()
                .clone_htod(&v_f16[..20 * elem_kv])
                .expect("v_init_d");
            let b0 = arena.begin_append(&mut seq, &toks[..20]).expect("b0");
            arena
                .append_layer_f16(0, &seq, &b0, &k_init_d, &v_init_d)
                .expect("append f16 init");

            for t in 20..seq_len {
                let kt_d = arena
                    .stream()
                    .clone_htod(&k_f16[t * elem_kv..(t + 1) * elem_kv])
                    .expect("kt_d");
                let vt_d = arena
                    .stream()
                    .clone_htod(&v_f16[t * elem_kv..(t + 1) * elem_kv])
                    .expect("vt_d");
                let bt = arena.begin_append(&mut seq, &[toks[t]]).expect("bt");
                arena
                    .append_layer_f16(0, &seq, &bt, &kt_d, &vt_d)
                    .expect("append f16 step");
            }
            assert_eq!(seq.seq_len, 96);
            assert_eq!(seq.paged_len, 32); // [0..32) sealed into 2 K4V4 pages, [32..96) in exact FP16 ring!
            assert!(PagePoolAllocator::is_contiguous(&seq.block_table));

            let q_d = arena.stream().clone_htod(&q).expect("q_d");
            let mut out_d = arena.stream().alloc_zeros::<f32>(elem_q).expect("out_d");
            arena
                .flash_decode_layer(0, &seq, &q_d, &mut out_d, 1, false)
                .expect("flash_decode general");
            let got = arena.stream().clone_dtoh(&out_d).expect("dtoh");
            let cos_hot = cosine_similarity(&got, &ref_out);
            assert!(
                cos_hot >= 0.9990,
                "head_dim={head_dim} hot-tail K4V4 cosine {cos_hot} < 0.9990"
            );

            // Seal remaining full pages and verify accuracy holds after full-page sealing too!
            arena.seal_all_full_pages(&mut seq).expect("seal_all_full_pages");
            assert_eq!(seq.paged_len, 96);
            arena
                .flash_decode_layer(0, &seq, &q_d, &mut out_d, 1, false)
                .expect("flash_decode sealed");
            let got_sealed = arena.stream().clone_dtoh(&out_d).expect("dtoh sealed");
            let cos_sealed = cosine_similarity(&got_sealed, &ref_out);
            assert!(
                cos_sealed >= 0.9990,
                "head_dim={head_dim} sealed K4V4 cosine {cos_sealed} < 0.9990"
            );
            println!(
                "[Test 5] head_dim={head_dim} F16-append + sliding HotTail64->K4V4: cos_hot={cos_hot:.6}, cos_sealed={cos_sealed:.6}"
            );
        }
    }

    #[test]
    fn radix_prefix_boundary_clamping_exact_multiples_of_16() {
        assert_eq!(clamp_prefix_tokens(0), 0);
        assert_eq!(clamp_prefix_tokens(1), 0);
        assert_eq!(clamp_prefix_tokens(15), 0);
        assert_eq!(clamp_prefix_tokens(16), 0);
        assert_eq!(clamp_prefix_tokens(17), 16);
        assert_eq!(clamp_prefix_tokens(31), 16);
        assert_eq!(clamp_prefix_tokens(32), 16);
        assert_eq!(clamp_prefix_tokens(33), 32);
        assert_eq!(clamp_prefix_tokens(48), 32);
        assert_eq!(clamp_prefix_tokens(49), 48);

        let mut alloc = PagePoolAllocator::new(16);
        let mut radix = RadixPrefixTable::new();
        let pids = alloc.alloc_extent(3).unwrap();
        let full_prompt: Vec<i32> = (100..148).collect(); // 48 tokens = 3 full pages
        let mut parent = RadixPrefixTable::ROOT_HASH;
        for (idx, chunk) in full_prompt.chunks_exact(PAGE_TOKENS).enumerate() {
            let arr: &[i32; PAGE_TOKENS] = chunk.try_into().unwrap();
            let (h, _) = radix.insert_sealed_page(parent, arr, pids[idx], &mut alloc);
            parent = h;
        }
        // Release initial owner references so radix holds ref_count == 1 on each page.
        for &pid in &pids {
            assert!(!alloc.release(pid));
            assert_eq!(alloc.ref_count(pid), 1);
        }

        for &(len, expected) in &[
            (1usize, 0usize),
            (15, 0),
            (16, 0),
            (17, 16),
            (32, 16),
            (33, 32),
            (48, 32),
        ] {
            let slice = &full_prompt[..len];
            assert_eq!(
                radix.restorable_prefix_len(slice),
                expected,
                "read-only restorable_prefix_len mismatch for len={len}"
            );
            let (restored, bt) = radix.match_and_acquire_prefix(slice, &mut alloc);
            assert_eq!(restored, expected, "match_and_acquire_prefix mismatch for len={len}");
            assert_eq!(bt.len(), expected / PAGE_TOKENS);
            assert!(
                len - restored >= 1,
                "must always leave >= 1 final token for logits (len={len}, restored={restored})"
            );
            for pid in bt {
                alloc.release(pid);
            }
        }
        // Extended 49-token prompt with matching 48-token prefix restores all 3 pages (48 tokens).
        let mut extended = full_prompt.clone();
        extended.push(999);
        assert_eq!(radix.restorable_prefix_len(&extended), 48);
        let (restored, bt) = radix.match_and_acquire_prefix(&extended, &mut alloc);
        assert_eq!(restored, 48);
        assert_eq!(bt, pids);
        for pid in bt {
            alloc.release(pid);
        }
    }

    #[test]
    fn radix_cow_refcount_concurrent_adoption_and_eviction() {
        let mut alloc = PagePoolAllocator::new(8);
        let mut radix = RadixPrefixTable::new();
        let prompt_a: Vec<i32> = (0..33).collect(); // 2 full pages + 1 tail token
        let p_a = alloc.alloc_extent(2).unwrap();
        let mut parent = RadixPrefixTable::ROOT_HASH;
        for (i, chunk) in prompt_a[..32].chunks_exact(PAGE_TOKENS).enumerate() {
            let arr: &[i32; PAGE_TOKENS] = chunk.try_into().unwrap();
            let (h, _) = radix.insert_sealed_page(parent, arr, p_a[i], &mut alloc);
            parent = h;
        }
        // Each page has ref_count == 2 (slot 0 + radix).
        assert_eq!(alloc.ref_count(p_a[0]), 2);
        assert_eq!(alloc.ref_count(p_a[1]), 2);

        // Slots 1, 2, 3 concurrently adopt the same 32-token prefix -> zero new pages!
        let mut acquired = Vec::new();
        for _ in 0..3 {
            let (restored, bt) = radix.match_and_acquire_prefix(&prompt_a, &mut alloc);
            assert_eq!(restored, 32);
            assert_eq!(bt, p_a);
            acquired.push(bt);
        }
        assert_eq!(alloc.used_pages(), 2);
        assert_eq!(alloc.ref_count(p_a[0]), 5); // slot0 + radix + 3 adopters
        assert_eq!(alloc.ref_count(p_a[1]), 5);

        // LRU eviction must NOT evict pinned pages (ref_count > 1).
        assert_eq!(radix.evict_lru_leaves(&mut alloc, 4), 0);

        // CoW fork on p_a[1] for slot 0: allocates 1 fresh page and decrements shared ref_count.
        let (cow_pid, copied) = alloc.ensure_unique_cow(p_a[1], Some(p_a[0])).unwrap();
        assert!(copied);
        assert_ne!(cow_pid, p_a[1]);
        assert_eq!(alloc.ref_count(cow_pid), 1);
        assert_eq!(alloc.ref_count(p_a[1]), 4);
        // Slot 0 now owns [p_a[0], cow_pid]; releasing slot 0 frees cow_pid and decrements p_a[0].
        assert!(alloc.release(cow_pid));
        assert!(!alloc.release(p_a[0]));

        // Release all 3 adopters -> radix holds ref_count == 1 on both pages, now evictable leaf-first!
        for bt in acquired {
            for pid in bt {
                assert!(!alloc.release(pid));
            }
        }
        assert_eq!(alloc.ref_count(p_a[0]), 1);
        assert_eq!(alloc.ref_count(p_a[1]), 1);
        assert_eq!(radix.evict_lru_leaves(&mut alloc, 2), 2);
        assert_eq!(radix.cached_pages(), 0);
        assert_eq!(alloc.used_pages(), 0);
        assert_eq!(alloc.free_pages(), 8);
    }

    #[test]
    fn kv_pool_fraction_sizing_math_and_validation() {
        // Default (None): bounded by slots * ceil(context / 16)
        let default_pages = compute_paged_kv_max_pages(
            16,
            2048,
            36,
            8,
            128,
            KvPageFormat::Fp16,
            None,
            20 * (1u64 << 30),
        )
        .unwrap();
        assert_eq!(default_pages, 16 * 128);

        // Opt-in fraction 0.5 of 16 GiB = 8 GiB; 1 page across 36 layers, 8 kv_heads, d=128 FP16:
        // 36 * 8 * 8192 = 2,359,296 B -> floor(8 GiB / 2,359,296) = 3640 pages.
        let frac_pages = compute_paged_kv_max_pages(
            16,
            2048,
            36,
            8,
            128,
            KvPageFormat::Fp16,
            Some(0.5),
            16 * (1u64 << 30),
        )
        .unwrap();
        let expected = ((8u64 << 30) / (36 * 8 * 8192)) as usize;
        assert_eq!(frac_pages, expected);

        // Invalid fractions rejected.
        assert!(validate_kv_pool_fraction(0.05).is_err());
        assert!(validate_kv_pool_fraction(0.95).is_err());
        assert!(validate_kv_pool_fraction(f32::NAN).is_err());
        assert!(validate_kv_pool_fraction(0.1).is_ok());
        assert!(validate_kv_pool_fraction(0.9).is_ok());

        // Fraction too small for even 1 full context is rejected cleanly.
        assert!(
            compute_paged_kv_max_pages(
                4,
                2048,
                36,
                8,
                128,
                KvPageFormat::Fp16,
                Some(0.1),
                100 * (1u64 << 20), // 10 MiB budget < 128 pages (~302 MiB)
            )
            .is_err()
        );
    }

    #[test]
    fn fp16_page_format_geometry_and_validation() {
        assert_eq!(KvPageFormat::Fp16.page_head_bytes(64), 4096);
        assert_eq!(KvPageFormat::Fp16.page_head_bytes(128), 8192);
        assert_eq!(KvPageFormat::Fp16.page_head_bytes(256), 16384);
        assert_eq!(KvPageFormat::Fp16.bytes_per_token_per_layer(8, 128), 4096);
        assert!((KvPageFormat::Fp16.compression_ratio_vs_fp16(8, 128) - 1.0).abs() < 1e-12);

        let bad_cfg = PagedKvConfig {
            n_layers: 1,
            n_q_heads: 32,
            n_kv_heads: 8,
            head_dim: 128,
            max_pages: 64,
            max_seq_len: 512,
            format: KvPageFormat::Fp16,
            hot_tail_enabled: true,
            default_splits: 16,
        };
        assert!(bad_cfg.validate().is_err());
    }

    #[test]
    #[ignore = "requires an sm_80+ GPU; verifies KvPageFormat::Fp16 paged store + multi-slot decode & prefill attention parity (< 1e-3 max abs error)"]
    fn cuda_paged_kv_fp16_store_decode_prefill_parity() {
        let mut rng = DetRng::new(0xF16_BA5E_2026);
        let n_q_heads = 32usize;
        let n_kv_heads = 8usize;
        let head_dim = 128usize;
        let elem_kv = n_kv_heads * head_dim;
        let elem_q = n_q_heads * head_dim;

        let cfg = PagedKvConfig {
            n_layers: 1,
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_pages: 128,
            max_seq_len: 512,
            format: KvPageFormat::Fp16,
            hot_tail_enabled: false,
            default_splits: 16,
        };
        let mut arena = PagedKvArena::open_on_device(0, cfg.clone(), None).expect("open fp16 arena");
        let max_blocks = cfg.max_blocks_per_seq();

        // 3 slots with varying sequence lengths crossing page boundaries (19, 48, 73).
        let lens = [19usize, 48usize, 73usize];
        let mut seqs = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        let mut qs = Vec::new();

        for (s, &len) in lens.iter().enumerate() {
            let mut seq = arena.new_sequence().expect("new_sequence");
            let k_raw: Vec<f32> = (0..len * elem_kv).map(|_| rng.next_normal() * 0.6).collect();
            let v_raw: Vec<f32> = (0..len * elem_kv).map(|_| rng.next_normal() * 0.6).collect();
            let q_raw: Vec<f32> = (0..len * elem_q).map(|_| rng.next_normal() * 0.8).collect();
            // Round K/V to FP16 for exact contiguous-F16 reference comparison.
            let k_f16_ref: Vec<f32> = k_raw.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect();
            let v_f16_ref: Vec<f32> = v_raw.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect();

            let toks: Vec<i32> = (0..len as i32).map(|t| (s as i32) * 1000 + t).collect();
            arena.begin_append(&mut seq, &toks).expect("begin_append");
            seqs.push(seq);
            ks.push((k_raw, k_f16_ref));
            vs.push((v_raw, v_f16_ref));
            qs.push(q_raw);
        }

        // Pack all 3 slots into one multi-slot prefill batch and write via append_slots_fp16.
        let total_rows: usize = lens.iter().sum();
        let mut k_cat = Vec::with_capacity(total_rows * elem_kv);
        let mut v_cat = Vec::with_capacity(total_rows * elem_kv);
        let mut q_cat = Vec::with_capacity(total_rows * elem_q);
        let mut row_slot_idx = Vec::with_capacity(total_rows);
        let mut positions = Vec::with_capacity(total_rows);
        let mut bt_host = vec![0i32; lens.len() * max_blocks];
        let mut segments = Vec::with_capacity(lens.len() * 4);
        let mut first = 0usize;
        let mut max_q_tiles = 1u32;
        for (s, &len) in lens.iter().enumerate() {
            k_cat.extend_from_slice(&ks[s].0);
            v_cat.extend_from_slice(&vs[s].0);
            q_cat.extend_from_slice(&qs[s]);
            row_slot_idx.extend(std::iter::repeat_n(s as i32, len));
            positions.extend(0..len as i32);
            bt_host[s * max_blocks..s * max_blocks + seqs[s].block_table.len()]
                .copy_from_slice(&seqs[s].block_table);
            segments.extend_from_slice(&[first as i32, len as i32, 1, 0]);
            max_q_tiles = max_q_tiles.max((len as u32).div_ceil(8));
            first += len;
        }

        let k_d = arena.stream().clone_htod(&k_cat).expect("k_d");
        let v_d = arena.stream().clone_htod(&v_cat).expect("v_d");
        let q_d = arena.stream().clone_htod(&q_cat).expect("q_d");
        let bt_d = arena.stream().clone_htod(&bt_host).expect("bt_d");
        let ridx_d = arena.stream().clone_htod(&row_slot_idx).expect("ridx_d");
        let pos_d = arena.stream().clone_htod(&positions).expect("pos_d");
        let seg_d = arena.stream().clone_htod(&segments).expect("seg_d");
        let mut prefill_out_d = arena.stream().alloc_zeros::<f32>(total_rows * elem_q).expect("out");

        arena
            .append_slots_fp16(0, &k_d, &v_d, &bt_d, &ridx_d, &pos_d, total_rows)
            .expect("append_slots_fp16");
        arena
            .attention_prefill_slots_fp16(0, &q_d, &bt_d, &seg_d, &mut prefill_out_d, lens.len(), max_q_tiles)
            .expect("attention_prefill_slots_fp16");
        let prefill_out = arena.stream().clone_dtoh(&prefill_out_d).expect("dtoh prefill");

        let mut worst_prefill = 0.0f32;
        let mut row_off = 0usize;
        for (s, &len) in lens.iter().enumerate() {
            for t in [0usize, len / 2, len - 1] {
                let (ref_t, _) = exact_f32_attention_cpu(
                    &qs[s][t * elem_q..(t + 1) * elem_q],
                    &ks[s].1,
                    &vs[s].1,
                    n_q_heads,
                    n_kv_heads,
                    head_dim,
                    t + 1,
                );
                let got_t = &prefill_out[(row_off + t) * elem_q..(row_off + t + 1) * elem_q];
                worst_prefill = worst_prefill.max(max_abs_diff(got_t, &ref_t));
            }
            row_off += len;
        }
        assert!(
            worst_prefill < 1.0e-3,
            "paged_attention_prefill_slots_fp16 max_abs_err={worst_prefill} >= 1e-3"
        );

        // Multi-slot decode attention for the last token of each slot.
        let mut q_dec = Vec::with_capacity(lens.len() * elem_q);
        let mut dec_pos = Vec::with_capacity(lens.len());
        for (s, &len) in lens.iter().enumerate() {
            q_dec.extend_from_slice(&qs[s][(len - 1) * elem_q..len * elem_q]);
            dec_pos.push((len - 1) as i32);
        }
        let q_dec_d = arena.stream().clone_htod(&q_dec).expect("q_dec_d");
        let dec_pos_d = arena.stream().clone_htod(&dec_pos).expect("dec_pos_d");
        let num_splits = 16usize;
        let meta = lens.len() * num_splits * n_q_heads;
        let mut part_o_d = arena.stream().alloc_zeros::<f32>(meta * head_dim).expect("part_o");
        let mut part_m_d = arena.stream().alloc_zeros::<f32>(meta).expect("part_m");
        let mut part_l_d = arena.stream().alloc_zeros::<f32>(meta).expect("part_l");
        let mut dec_out_d = arena.stream().alloc_zeros::<f32>(lens.len() * elem_q).expect("dec_out");

        arena
            .attention_decode_slots_fp16(
                0,
                &q_dec_d,
                &bt_d,
                &dec_pos_d,
                &mut part_o_d,
                &mut part_m_d,
                &mut part_l_d,
                &mut dec_out_d,
                lens.len(),
                num_splits,
            )
            .expect("attention_decode_slots_fp16");
        let dec_out = arena.stream().clone_dtoh(&dec_out_d).expect("dtoh dec");

        let mut worst_decode = 0.0f32;
        for (s, &len) in lens.iter().enumerate() {
            let (ref_last, _) = exact_f32_attention_cpu(
                &qs[s][(len - 1) * elem_q..len * elem_q],
                &ks[s].1,
                &vs[s].1,
                n_q_heads,
                n_kv_heads,
                head_dim,
                len,
            );
            let got_last = &dec_out[s * elem_q..(s + 1) * elem_q];
            worst_decode = worst_decode.max(max_abs_diff(got_last, &ref_last));
        }
        assert!(
            worst_decode < 1.0e-3,
            "paged_attention_decode_slots_fp16 max_abs_err={worst_decode} >= 1e-3"
        );
    }

    #[test]
    fn fp16_decode_active_splits_scales_with_seq_len() {
        assert_eq!(fp16_decode_active_splits(0, 16), 0);
        assert_eq!(fp16_decode_active_splits(1, 16), 1);
        assert_eq!(fp16_decode_active_splits(16, 16), 1);
        assert_eq!(fp16_decode_active_splits(128, 16), 1);
        assert_eq!(fp16_decode_active_splits(129, 16), 2);
        assert_eq!(fp16_decode_active_splits(256, 16), 2);
        assert_eq!(fp16_decode_active_splits(257, 16), 3);
        assert_eq!(fp16_decode_active_splits(500, 16), 4);
        assert_eq!(fp16_decode_active_splits(1024, 16), 8);
        assert_eq!(fp16_decode_active_splits(2048, 16), 16);
        assert_eq!(fp16_decode_active_splits(4096, 16), 16);
        // Never exceeds max_splits.
        assert_eq!(fp16_decode_active_splits(4096, 4), 4);
        assert_eq!(fp16_decode_active_splits(500, 1), 1);
    }

    #[test]
    #[ignore = "requires an sm_80+ GPU; verifies paged_attention_decode_slots_fp16 < 1e-3 max abs error across seq_lens 1..4096 and GQA ratios 1, 4, 8"]
    fn cuda_paged_kv_fp16_decode_slots_adaptive_splits_and_gqa_parity() {
        let head_dim = 128usize;
        let num_splits = 16usize;
        let seq_lens = [1usize, 15, 16, 17, 128, 129, 255, 256, 500, 1024, 2048, 4096];

        for &(n_q_heads, n_kv_heads) in &[(8usize, 8usize), (32, 8), (32, 4)] {
            let mut rng = DetRng::new(0xF5A_0000 ^ ((n_q_heads as u64) << 16) ^ (n_kv_heads as u64));
            let elem_kv = n_kv_heads * head_dim;
            let elem_q = n_q_heads * head_dim;
            let max_len = *seq_lens.iter().max().unwrap();

            let cfg = PagedKvConfig {
                n_layers: 1,
                n_q_heads,
                n_kv_heads,
                head_dim,
                max_pages: (max_len.div_ceil(PAGE_TOKENS)) + 16,
                max_seq_len: max_len,
                format: KvPageFormat::Fp16,
                hot_tail_enabled: false,
                default_splits: num_splits,
            };
            let mut arena = PagedKvArena::open_on_device(0, cfg.clone(), None)
                .expect("open fp16 arena for gqa parity");
            let max_blocks = cfg.max_blocks_per_seq();

            let k_raw: Vec<f32> = (0..max_len * elem_kv)
                .map(|_| rng.next_normal() * 0.5)
                .collect();
            let v_raw: Vec<f32> = (0..max_len * elem_kv)
                .map(|_| rng.next_normal() * 0.5)
                .collect();
            let k_f16_ref: Vec<f32> = k_raw
                .iter()
                .map(|&x| half::f16::from_f32(x).to_f32())
                .collect();
            let v_f16_ref: Vec<f32> = v_raw
                .iter()
                .map(|&x| half::f16::from_f32(x).to_f32())
                .collect();

            let mut seq = arena.new_sequence().expect("new_sequence");
            let toks: Vec<i32> = (0..max_len as i32).collect();
            let k_d = arena.stream().clone_htod(&k_raw).expect("k_d");
            let v_d = arena.stream().clone_htod(&v_raw).expect("v_d");
            arena
                .append_single_layer_f32(&mut seq, &toks, &k_d, &v_d)
                .expect("append max_len");

            // Test multi-row batches of 4 distinct seq_lens at a time (including 1, 17, 500, 4096).
            for chunk in seq_lens.chunks(4) {
                let n_rows = chunk.len();
                let mut q_batch = Vec::with_capacity(n_rows * elem_q);
                let mut pos_batch = Vec::with_capacity(n_rows);
                let mut bt_host = vec![0i32; n_rows * max_blocks];
                for (r, &len) in chunk.iter().enumerate() {
                    for _ in 0..elem_q {
                        q_batch.push(rng.next_normal() * 0.7);
                    }
                    pos_batch.push((len - 1) as i32);
                    let blocks = len.div_ceil(PAGE_TOKENS);
                    bt_host[r * max_blocks..r * max_blocks + blocks]
                        .copy_from_slice(&seq.block_table[..blocks]);
                }

                let q_d = arena.stream().clone_htod(&q_batch).expect("q_d");
                let pos_d = arena.stream().clone_htod(&pos_batch).expect("pos_d");
                let bt_d = arena.stream().clone_htod(&bt_host).expect("bt_d");
                let meta = n_rows * num_splits * n_q_heads;
                let mut part_o_d = arena.stream().alloc_zeros::<f32>(meta * head_dim).expect("part_o");
                let mut part_m_d = arena.stream().alloc_zeros::<f32>(meta).expect("part_m");
                let mut part_l_d = arena.stream().alloc_zeros::<f32>(meta).expect("part_l");
                let mut out_d = arena.stream().alloc_zeros::<f32>(n_rows * elem_q).expect("out");

                arena
                    .attention_decode_slots_fp16(
                        0,
                        &q_d,
                        &bt_d,
                        &pos_d,
                        &mut part_o_d,
                        &mut part_m_d,
                        &mut part_l_d,
                        &mut out_d,
                        n_rows,
                        num_splits,
                    )
                    .expect("attention_decode_slots_fp16");
                let got = arena.stream().clone_dtoh(&out_d).expect("dtoh out");

                for (r, &len) in chunk.iter().enumerate() {
                    let (ref_row, _) = exact_f32_attention_cpu(
                        &q_batch[r * elem_q..(r + 1) * elem_q],
                        &k_f16_ref[..len * elem_kv],
                        &v_f16_ref[..len * elem_kv],
                        n_q_heads,
                        n_kv_heads,
                        head_dim,
                        len,
                    );
                    let got_row = &got[r * elem_q..(r + 1) * elem_q];
                    let err = max_abs_diff(got_row, &ref_row);
                    assert!(
                        err < 1.0e-3,
                        "gqa={} seq_len={len} max_abs_err={err} >= 1e-3",
                        n_q_heads / n_kv_heads
                    );
                }
            }
        }
    }
}

