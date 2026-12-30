//! Independent dense transformer execution on CPU with packed weights and causal batched prefill.
//! Consumes the shared `transformer::Weights` normalized representation used by CUDA, Metal, and Vulkan.
pub mod plt1;
pub mod plt1_simd;
pub mod tmac;
pub mod vnni_moe;

use crate::{
    Config, Error, GenerationMode, Result,
    autotune::{
        AutoTuneConfig, AutoTuneLiveStats, BIT1_BLOCK_COLS, SidecarPaths, VaultFingerprint,
        adaptive::{AdaptiveDense, AdaptiveMoe},
        overlay::{OverlayEntry, OverlayFile, VaultReader},
        select_cold_indices, sidecar_paths,
        telemetry::{AsyncTelemetrySink, InputDomain, LayerTelemetrySpec, TelemetryStore},
    },
    backend::{Backend, MemoryUsage, ModelInfo, SpeculationStats, VisionChunkSlice},
    gguf::{Gguf, Storage, Tensor},
    tokenizer::Tokenizer,
    transformer::{Gemma, Weights, route, route_softmax},
};
use rayon::prelude::*;
use serde::Serialize;
use std::{path::Path, sync::Arc};

#[derive(Clone, Debug, Default, Serialize)]
pub struct CpuOptions {
    pub expand_weights: bool,
    pub sequential_prefill: bool,
    pub memory_limit_bytes: Option<u64>,
    pub prefix_cache_bytes: u64,
    pub speculative_window: u32,
    pub scalar_kernels: bool,
    pub int8_kernels: bool,
    pub auto_tune: Option<AutoTuneConfig>,
}

struct Workspace {
    state: Vec<f32>,
    normalized: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    attention: Vec<f32>,
    projected: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    columns: Vec<f32>,
    scores: Vec<f32>,
    saved_logits: Vec<f32>,
    verification: Vec<f32>,
    routed: Vec<f32>,
    moe_expert: Vec<f32>,
    moe_batch: usize,
    moe_max_assign: usize,
    moe_inter: Vec<f32>,
    moe_down: Vec<f32>,
    moe_token_probs: Vec<f32>,
    moe_u32: Vec<u32>,
    moe_usize: Vec<usize>,
    moe_q8: crate::kernels::MoeQuantScratch,
}

impl Workspace {
    #[allow(clippy::too_many_arguments)]
    fn new(
        sizes: [usize; 15],
        moe_batch: usize,
        moe_max_assign: usize,
        moe_inter_len: usize,
        moe_down_len: usize,
        moe_u32_len: usize,
        moe_usize_len: usize,
        moe_q8: crate::kernels::MoeQuantScratch,
    ) -> Self {
        let [
            state,
            normalized,
            query,
            key,
            value,
            attention,
            projected,
            gate,
            up,
            columns,
            scores,
            saved_logits,
            verification,
            routed,
            moe_expert,
        ] = sizes.map(|size| vec![0.0; size]);
        Self {
            state,
            normalized,
            query,
            key,
            value,
            attention,
            projected,
            gate,
            up,
            columns,
            scores,
            saved_logits,
            verification,
            routed,
            moe_expert,
            moe_batch,
            moe_max_assign,
            moe_inter: vec![0.0; moe_inter_len],
            moe_down: vec![0.0; moe_down_len],
            moe_token_probs: vec![0.0; moe_max_assign],
            moe_u32: vec![0u32; moe_u32_len],
            moe_usize: vec![0usize; moe_usize_len],
            moe_q8,
        }
    }

    fn allocated_bytes(&self) -> u64 {
        let f32_bytes: u64 = [
            &self.state,
            &self.normalized,
            &self.query,
            &self.key,
            &self.value,
            &self.attention,
            &self.projected,
            &self.gate,
            &self.up,
            &self.columns,
            &self.scores,
            &self.saved_logits,
            &self.verification,
            &self.routed,
            &self.moe_expert,
            &self.moe_inter,
            &self.moe_down,
            &self.moe_token_probs,
        ]
        .iter()
        .map(|buffer| buffer.capacity() as u64 * 4)
        .sum();
        f32_bytes
            + self.moe_u32.capacity() as u64 * 4
            + self.moe_usize.capacity() as u64 * std::mem::size_of::<usize>() as u64
            + self.moe_q8.allocated_bytes()
    }
}

enum LayerFfn {
    Dense {
        gate: AdaptiveDense,
        up: AdaptiveDense,
        down: AdaptiveDense,
    },
    Moe {
        gate: AdaptiveMoe,
        up: AdaptiveMoe,
        down: AdaptiveMoe,
    },
}

struct Layer {
    attention_norm: Option<Tensor>,
    query: AdaptiveDense,
    key: AdaptiveDense,
    value: AdaptiveDense,
    qkv_bias: Option<[Tensor; 3]>,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    attention_output: AdaptiveDense,
    ffn_norm: Option<Tensor>,
    router: Option<Tensor>,
    ffn: LayerFfn,
    post_norms: Option<[Tensor; 2]>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl Layer {
    fn hidden_dim(&self) -> usize {
        match &self.ffn {
            LayerFfn::Dense { gate, .. } => gate.dims().1,
            LayerFfn::Moe { gate, .. } => gate.dims().1,
        }
    }

    fn is_moe(&self) -> bool {
        matches!(self.ffn, LayerFfn::Moe { .. })
    }

    fn weights_allocated_bytes(&self) -> u64 {
        let mut total = 0u64;
        if let Some(t) = &self.attention_norm {
            total += t.allocated_bytes();
        }
        total += self.query.allocated_bytes();
        total += self.key.allocated_bytes();
        total += self.value.allocated_bytes();
        if let Some(biases) = &self.qkv_bias {
            for b in biases {
                total += b.allocated_bytes();
            }
        }
        if let Some(t) = &self.q_norm {
            total += t.allocated_bytes();
        }
        if let Some(t) = &self.k_norm {
            total += t.allocated_bytes();
        }
        total += self.attention_output.allocated_bytes();
        if let Some(t) = &self.ffn_norm {
            total += t.allocated_bytes();
        }
        if let Some(t) = &self.router {
            total += t.allocated_bytes();
        }
        match &self.ffn {
            LayerFfn::Dense { gate, up, down } => {
                total += gate.allocated_bytes() + up.allocated_bytes() + down.allocated_bytes();
            }
            LayerFfn::Moe { gate, up, down } => {
                total += gate.allocated_bytes() + up.allocated_bytes() + down.allocated_bytes();
            }
        }
        if let Some(norms) = &self.post_norms {
            for n in norms {
                total += n.allocated_bytes();
            }
        }
        total
    }
}

struct AutoTuneState {
    config: AutoTuneConfig,
    fingerprint: VaultFingerprint,
    sidecars: SidecarPaths,
    telemetry: TelemetryStore,
    sink: AsyncTelemetrySink,
    vault: VaultReader,
    overlay_applied: bool,
    overlay_dirty: bool,
    healed_since_trim_bytes: u64,
}

struct Prefix {
    tokens: Vec<i32>,
    logits: Vec<f32>,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    rope_delta: i32,
}

impl Prefix {
    fn allocated_bytes(&self) -> u64 {
        (self.tokens.capacity()
            + self.logits.capacity()
            + self
                .keys
                .iter()
                .chain(&self.values)
                .map(Vec::capacity)
                .sum::<usize>()) as u64
            * 4
    }
}

/// A single-use, backend-owned append transaction. Reset invalidates the handle.
#[derive(Debug)]
pub struct Transaction {
    owner: Arc<()>,
    serial: u64,
}

pub struct CpuBackend {
    info: ModelInfo,
    pool: Arc<rayon::ThreadPool>,
    embedding: Tensor,
    layers: Vec<Layer>,
    plt1: Option<plt1::Plt1CpuRuntime>,
    output_norm: Option<Tensor>,
    output: Option<Tensor>,
    rope_factors: Option<Tensor>,
    gemma: Option<Gemma>,
    width: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    experts: usize,
    used: usize,
    epsilon: f32,
    rope_base: f32,
    rope_attn_factor: f32,
    attention_scale: Option<f32>,
    embedding_scale: f32,
    residual_scale: f32,
    logit_scale: f32,
    neox: bool,
    mrope_sections: Option<[usize; 3]>,
    mrope_interleaved: bool,
    rope_delta: i32,
    eog: Vec<i32>,
    position: usize,
    logits: Vec<f32>,
    logits_valid: bool,
    tokenizer: Result<std::sync::Arc<Tokenizer>>,
    options: CpuOptions,
    workspace: Workspace,
    memory: MemoryUsage,
    history: Vec<i32>,
    prefix: Option<Prefix>,
    owner: Arc<()>,
    transaction: Option<(u64, usize, i32)>,
    transaction_serial: u64,
    speculation: SpeculationStats,
    failed: bool,
    autotune: Option<AutoTuneState>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(format!("Rust CPU: {}", message.into()))
}

pub(crate) fn norm(input: &[f32], weights: &Tensor, epsilon: f32, output: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if weights.accelerated && input.len() >= 8 {
        // SAFETY: `weights.accelerated` is only true when AVX2+FMA+F16C were verified at load.
        unsafe { norm_avx2(input, weights.floats(), epsilon, output) };
        return;
    }
    let inverse = (input.iter().map(|x| x * x).sum::<f32>() / input.len() as f32 + epsilon)
        .sqrt()
        .recip();
    for ((value, x), w) in output.iter_mut().zip(input).zip(weights.floats()) {
        *value = x * inverse * w;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn norm_avx2(input: &[f32], weights: &[f32], epsilon: f32, output: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = input.len();
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let ip = input.as_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            let x0 = _mm256_loadu_ps(ip.add(i));
            let x1 = _mm256_loadu_ps(ip.add(i + 8));
            acc0 = _mm256_fmadd_ps(x0, x0, acc0);
            acc1 = _mm256_fmadd_ps(x1, x1, acc1);
            i += 16;
        }
        if i + 8 <= n {
            let x0 = _mm256_loadu_ps(ip.add(i));
            acc0 = _mm256_fmadd_ps(x0, x0, acc0);
            i += 8;
        }
        let sum256 = _mm256_add_ps(acc0, acc1);
        let sum128 = _mm_add_ps(
            _mm256_castps256_ps128(sum256),
            _mm256_extractf128_ps::<1>(sum256),
        );
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let mut sq_sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        for k in i..n {
            let v = *ip.add(k);
            sq_sum = v.mul_add(v, sq_sum);
        }
        let inv = (sq_sum / n as f32 + epsilon).sqrt().recip();
        let v_inv = _mm256_set1_ps(inv);
        let wp = weights.as_ptr();
        let op = output.as_mut_ptr();
        let mut j = 0usize;
        while j + 8 <= n {
            let x = _mm256_loadu_ps(ip.add(j));
            let w = _mm256_loadu_ps(wp.add(j));
            _mm256_storeu_ps(op.add(j), _mm256_mul_ps(_mm256_mul_ps(x, v_inv), w));
            j += 8;
        }
        for k in j..n {
            *op.add(k) = *ip.add(k) * inv * *wp.add(k);
        }
    }
}

pub(crate) fn norm_in_place(values: &mut [f32], weights: &Tensor, epsilon: f32) {
    #[cfg(target_arch = "x86_64")]
    if weights.accelerated && values.len() >= 8 {
        // SAFETY: `weights.accelerated` is only true when AVX2+FMA+F16C were verified at load.
        unsafe { norm_in_place_avx2(values, weights.floats(), epsilon) };
        return;
    }
    let inverse = (values.iter().map(|x| x * x).sum::<f32>() / values.len() as f32 + epsilon)
        .sqrt()
        .recip();
    for (value, w) in values.iter_mut().zip(weights.floats()) {
        *value = *value * inverse * w;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn norm_in_place_avx2(values: &mut [f32], weights: &[f32], epsilon: f32) {
    use std::arch::x86_64::*;
    let n = values.len();
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let vp = values.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            let x0 = _mm256_loadu_ps(vp.add(i));
            let x1 = _mm256_loadu_ps(vp.add(i + 8));
            acc0 = _mm256_fmadd_ps(x0, x0, acc0);
            acc1 = _mm256_fmadd_ps(x1, x1, acc1);
            i += 16;
        }
        if i + 8 <= n {
            let x0 = _mm256_loadu_ps(vp.add(i));
            acc0 = _mm256_fmadd_ps(x0, x0, acc0);
            i += 8;
        }
        let sum256 = _mm256_add_ps(acc0, acc1);
        let sum128 = _mm_add_ps(
            _mm256_castps256_ps128(sum256),
            _mm256_extractf128_ps::<1>(sum256),
        );
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let mut sq_sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        for k in i..n {
            let v = *vp.add(k);
            sq_sum = v.mul_add(v, sq_sum);
        }
        let inv = (sq_sum / n as f32 + epsilon).sqrt().recip();
        let v_inv = _mm256_set1_ps(inv);
        let wp = weights.as_ptr();
        let mut j = 0usize;
        while j + 8 <= n {
            let x = _mm256_loadu_ps(vp.add(j));
            let w = _mm256_loadu_ps(wp.add(j));
            _mm256_storeu_ps(vp.add(j), _mm256_mul_ps(_mm256_mul_ps(x, v_inv), w));
            j += 8;
        }
        for k in j..n {
            *vp.add(k) = *vp.add(k) * inv * *wp.add(k);
        }
    }
}

pub(crate) fn rotary(vector: &mut [f32], head_dim: usize, position: usize, base: f32, neox: bool) {
    rotary_with_factors(vector, head_dim, position, base, neox, None, 1.0);
}

#[inline]
fn apply_rope_table(
    vector: &mut [f32],
    head_dim: usize,
    neox: bool,
    sin_buf: &[f32],
    cos_buf: &[f32],
) {
    let pairs = head_dim / 2;
    #[cfg(target_arch = "x86_64")]
    if neox && pairs >= 8 && crate::kernels::avx2_available() {
        // SAFETY: `avx2_available()` checked above; IEEE-754 mul+sub/add matches scalar bit-for-bit.
        unsafe { apply_rope_neox_avx2(vector, head_dim, sin_buf, cos_buf) };
        return;
    }
    for head in vector.chunks_exact_mut(head_dim) {
        for pair in 0..pairs {
            let (sin, cos) = (sin_buf[pair], cos_buf[pair]);
            let (a, b) = if neox {
                (pair, pair + pairs)
            } else {
                (2 * pair, 2 * pair + 1)
            };
            let (x, y) = (head[a], head[b]);
            head[a] = x * cos - y * sin;
            head[b] = x * sin + y * cos;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_rope_neox_avx2(
    vector: &mut [f32],
    head_dim: usize,
    sin_buf: &[f32],
    cos_buf: &[f32],
) {
    use std::arch::x86_64::*;
    let pairs = head_dim / 2;
    unsafe {
        let sp = sin_buf.as_ptr();
        let cp = cos_buf.as_ptr();
        for head in vector.chunks_exact_mut(head_dim) {
            let hp = head.as_mut_ptr();
            let mut p = 0usize;
            while p + 8 <= pairs {
                let vsin = _mm256_loadu_ps(sp.add(p));
                let vcos = _mm256_loadu_ps(cp.add(p));
                let vx = _mm256_loadu_ps(hp.add(p));
                let vy = _mm256_loadu_ps(hp.add(pairs + p));
                let nx = _mm256_sub_ps(_mm256_mul_ps(vx, vcos), _mm256_mul_ps(vy, vsin));
                let ny = _mm256_add_ps(_mm256_mul_ps(vx, vsin), _mm256_mul_ps(vy, vcos));
                _mm256_storeu_ps(hp.add(p), nx);
                _mm256_storeu_ps(hp.add(pairs + p), ny);
                p += 8;
            }
            for pair in p..pairs {
                let (sin, cos) = (*sp.add(pair), *cp.add(pair));
                let (x, y) = (*hp.add(pair), *hp.add(pairs + pair));
                *hp.add(pair) = x * cos - y * sin;
                *hp.add(pairs + pair) = x * sin + y * cos;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rotary_pair_with_factors(
    key: &mut [f32],
    query: &mut [f32],
    head_dim: usize,
    position: usize,
    base: f32,
    neox: bool,
    factors: Option<&[f32]>,
    magnitude: f32,
) {
    if head_dim == 0 {
        return;
    }
    let pairs = head_dim / 2;
    if pairs <= 256 {
        let mut sin_buf = [0.0f32; 256];
        let mut cos_buf = [0.0f32; 256];
        for pair in 0..pairs {
            let angle = position as f32 * base.powf(-((2 * pair) as f32) / head_dim as f32);
            let angle = factors.map_or(angle, |factors| angle / factors[pair]);
            let (sin, cos) = angle.sin_cos();
            sin_buf[pair] = sin * magnitude;
            cos_buf[pair] = cos * magnitude;
        }
        apply_rope_table(key, head_dim, neox, &sin_buf[..pairs], &cos_buf[..pairs]);
        apply_rope_table(query, head_dim, neox, &sin_buf[..pairs], &cos_buf[..pairs]);
        return;
    }
    rotary_with_factors(key, head_dim, position, base, neox, factors, magnitude);
    rotary_with_factors(query, head_dim, position, base, neox, factors, magnitude);
}

#[allow(clippy::too_many_arguments)]
fn rotary_pair_mrope_3d(
    key: &mut [f32],
    query: &mut [f32],
    head_dim: usize,
    pos_3d: [i32; 3],
    sections: [usize; 3],
    interleaved: bool,
    base: f32,
    neox: bool,
    factors: Option<&[f32]>,
    magnitude: f32,
) {
    if head_dim == 0 {
        return;
    }
    let pairs = head_dim / 2;
    let mut sin_buf = [0.0f32; 256];
    let mut cos_buf = [0.0f32; 256];
    let mut sin_heap;
    let mut cos_heap;
    let (sins, coss): (&mut [f32], &mut [f32]) = if pairs <= 256 {
        (&mut sin_buf[..pairs], &mut cos_buf[..pairs])
    } else {
        sin_heap = vec![0.0f32; pairs];
        cos_heap = vec![0.0f32; pairs];
        (&mut sin_heap, &mut cos_heap)
    };
    for pair in 0..pairs {
        let pos = crate::transformer::mrope_pair_position(pair, pos_3d, sections, interleaved);
        let angle = pos as f32 * base.powf(-((2 * pair) as f32) / head_dim as f32);
        let angle = factors.map_or(angle, |factors| angle / factors[pair]);
        let (sin, cos) = angle.sin_cos();
        sins[pair] = sin * magnitude;
        coss[pair] = cos * magnitude;
    }
    apply_rope_table(key, head_dim, neox, sins, coss);
    apply_rope_table(query, head_dim, neox, sins, coss);
}

pub(crate) fn rotary_with_factors(
    vector: &mut [f32],
    head_dim: usize,
    position: usize,
    base: f32,
    neox: bool,
    factors: Option<&[f32]>,
    magnitude: f32,
) {
    if vector.is_empty() || head_dim == 0 {
        return;
    }
    let pairs = head_dim / 2;
    if vector.len() > head_dim && pairs <= 256 {
        let mut table = [(0.0f32, 0.0f32); 256];
        for (pair, slot) in table[..pairs].iter_mut().enumerate() {
            let angle = position as f32 * base.powf(-((2 * pair) as f32) / head_dim as f32);
            let angle = factors.map_or(angle, |factors| angle / factors[pair]);
            let (sin, cos) = angle.sin_cos();
            *slot = (sin * magnitude, cos * magnitude);
        }
        for head in vector.chunks_exact_mut(head_dim) {
            for (pair, &(sin, cos)) in table[..pairs].iter().enumerate() {
                let (a, b) = if neox {
                    (pair, pair + pairs)
                } else {
                    (2 * pair, 2 * pair + 1)
                };
                let (x, y) = (head[a], head[b]);
                head[a] = x * cos - y * sin;
                head[b] = x * sin + y * cos;
            }
        }
        return;
    }
    for head in vector.chunks_exact_mut(head_dim) {
        for pair in 0..pairs {
            let angle = position as f32 * base.powf(-((2 * pair) as f32) / head_dim as f32);
            let angle = factors.map_or(angle, |factors| angle / factors[pair]);
            let (sin, cos) = angle.sin_cos();
            let (sin, cos) = (sin * magnitude, cos * magnitude);
            let (a, b) = if neox {
                (pair, pair + pairs)
            } else {
                (2 * pair, 2 * pair + 1)
            };
            let (x, y) = (head[a], head[b]);
            head[a] = x * cos - y * sin;
            head[b] = x * sin + y * cos;
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    count: usize,
    output: &mut [f32],
    scores: &mut [f32],
) {
    attend_with_divisor(
        query,
        keys,
        values,
        heads,
        kv_heads,
        head_dim,
        count,
        (head_dim as f32).sqrt(),
        0.0,
        0.0,
        output,
        scores,
    );
}

#[allow(clippy::too_many_arguments)]
fn attend_single_head(
    head: usize,
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    count: usize,
    divisor: f32,
    softcap: f32,
    alibi_max: f32,
    out_head: &mut [f32],
    scores: &mut [f32],
    accelerated: bool,
) {
    out_head.fill(0.0);
    let kv_width = kv_heads * head_dim;
    let slope = if alibi_max > 0.0 {
        let base_heads = 1 << heads.ilog2();
        if head < base_heads {
            2.0_f32
                .powf(-alibi_max / base_heads as f32)
                .powi(head as i32 + 1)
        } else {
            2.0_f32
                .powf(-alibi_max / (2 * base_heads) as f32)
                .powi((2 * (head - base_heads) + 1) as i32)
        }
    } else {
        0.0
    };
    let kv_head = head / (heads / kv_heads);
    let offset = kv_head * head_dim;
    let scores = &mut scores[..count];

    #[cfg(target_arch = "x86_64")]
    if accelerated && head_dim >= 8 {
        // SAFETY: `accelerated` is true only when AVX2+FMA were verified.
        unsafe {
            attend_head_scores_avx2(
                q, keys, kv_width, offset, head_dim, count, divisor, softcap, alibi_max, slope,
                scores,
            );
        }
    } else {
        for (time, score) in scores.iter_mut().enumerate() {
            *score = q
                .iter()
                .zip(&keys[time * kv_width + offset..time * kv_width + offset + head_dim])
                .map(|(q, k)| q * k)
                .sum::<f32>()
                / divisor;
            if softcap > 0.0 {
                *score = if score.is_finite() {
                    softcap * (*score * softcap.recip()).tanh()
                } else {
                    f32::NAN
                };
            }
            if alibi_max > 0.0 {
                *score -= slope * (count - 1 - time) as f32;
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = accelerated;
        for (time, score) in scores.iter_mut().enumerate() {
            *score = q
                .iter()
                .zip(&keys[time * kv_width + offset..time * kv_width + offset + head_dim])
                .map(|(q, k)| q * k)
                .sum::<f32>()
                / divisor;
            if softcap > 0.0 {
                *score = if score.is_finite() {
                    softcap * (*score * softcap.recip()).tanh()
                } else {
                    f32::NAN
                };
            }
            if alibi_max > 0.0 {
                *score -= slope * (count - 1 - time) as f32;
            }
        }
    }

    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0f32;
    for value in &mut *scores {
        let e = (*value - max).exp();
        *value = e;
        total += e;
    }

    #[cfg(target_arch = "x86_64")]
    if accelerated && head_dim >= 8 {
        // SAFETY: `accelerated` is true only when AVX2+FMA were verified.
        unsafe {
            attend_head_values_avx2(scores, total, values, kv_width, offset, head_dim, out_head);
        }
        return;
    }
    for (time, score) in scores.iter().enumerate() {
        let w = *score / total;
        let v_row = &values[time * kv_width + offset..time * kv_width + offset + head_dim];
        for (dst, &v) in out_head.iter_mut().zip(v_row) {
            *dst += w * v;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_head_scores_avx2(
    q: &[f32],
    keys: &[f32],
    kv_width: usize,
    offset: usize,
    head_dim: usize,
    count: usize,
    divisor: f32,
    softcap: f32,
    alibi_max: f32,
    slope: f32,
    scores: &mut [f32],
) {
    use std::arch::x86_64::*;
    let inv_div = divisor.recip();
    let inv_cap = if softcap > 0.0 { softcap.recip() } else { 0.0 };
    unsafe {
        let qp = q.as_ptr();
        let kp_base = keys.as_ptr().add(offset);
        for (time, out_s) in scores.iter_mut().enumerate().take(count) {
            let kp = kp_base.add(time * kv_width);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut d = 0usize;
            while d + 16 <= head_dim {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(qp.add(d)),
                    _mm256_loadu_ps(kp.add(d)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(qp.add(d + 8)),
                    _mm256_loadu_ps(kp.add(d + 8)),
                    acc1,
                );
                d += 16;
            }
            if d + 8 <= head_dim {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(qp.add(d)),
                    _mm256_loadu_ps(kp.add(d)),
                    acc0,
                );
                d += 8;
            }
            let sum256 = _mm256_add_ps(acc0, acc1);
            let sum128 = _mm_add_ps(
                _mm256_castps256_ps128(sum256),
                _mm256_extractf128_ps::<1>(sum256),
            );
            let shuf = _mm_movehdup_ps(sum128);
            let sums = _mm_add_ps(sum128, shuf);
            let shuf2 = _mm_movehl_ps(sums, sums);
            let mut dot = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
            for rem in d..head_dim {
                dot = (*qp.add(rem)).mul_add(*kp.add(rem), dot);
            }
            let mut s = dot * inv_div;
            if softcap > 0.0 {
                s = if s.is_finite() {
                    softcap * (s * inv_cap).tanh()
                } else {
                    f32::NAN
                };
            }
            if alibi_max > 0.0 {
                s -= slope * (count - 1 - time) as f32;
            }
            *out_s = s;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attend_head_values_avx2(
    scores: &[f32],
    total: f32,
    values: &[f32],
    kv_width: usize,
    offset: usize,
    head_dim: usize,
    out_head: &mut [f32],
) {
    use std::arch::x86_64::*;
    let inv_total = total.recip();
    unsafe {
        let vp_base = values.as_ptr().add(offset);
        let op = out_head.as_mut_ptr();
        for (time, &score) in scores.iter().enumerate() {
            let w = _mm256_set1_ps(score * inv_total);
            let vp = vp_base.add(time * kv_width);
            let mut d = 0usize;
            while d + 16 <= head_dim {
                let o0 = _mm256_loadu_ps(op.add(d));
                let o1 = _mm256_loadu_ps(op.add(d + 8));
                _mm256_storeu_ps(op.add(d), _mm256_fmadd_ps(w, _mm256_loadu_ps(vp.add(d)), o0));
                _mm256_storeu_ps(
                    op.add(d + 8),
                    _mm256_fmadd_ps(w, _mm256_loadu_ps(vp.add(d + 8)), o1),
                );
                d += 16;
            }
            if d + 8 <= head_dim {
                let o0 = _mm256_loadu_ps(op.add(d));
                _mm256_storeu_ps(op.add(d), _mm256_fmadd_ps(w, _mm256_loadu_ps(vp.add(d)), o0));
                d += 8;
            }
            let ws = score * inv_total;
            for rem in d..head_dim {
                *op.add(rem) = ws.mul_add(*vp.add(rem), *op.add(rem));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_with_divisor(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    count: usize,
    divisor: f32,
    softcap: f32,
    alibi_max: f32,
    output: &mut [f32],
    scores: &mut [f32],
) {
    attend_with_accel(
        query,
        keys,
        values,
        heads,
        kv_heads,
        head_dim,
        count,
        divisor,
        softcap,
        alibi_max,
        output,
        scores,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
fn attend_with_accel(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    count: usize,
    divisor: f32,
    softcap: f32,
    alibi_max: f32,
    output: &mut [f32],
    scores: &mut [f32],
    accelerated: bool,
) {
    for head in 0..heads {
        attend_single_head(
            head,
            &query[head * head_dim..(head + 1) * head_dim],
            keys,
            values,
            heads,
            kv_heads,
            head_dim,
            count,
            divisor,
            softcap,
            alibi_max,
            &mut output[head * head_dim..(head + 1) * head_dim],
            scores,
            accelerated,
        );
    }
}

/// Whether the fast packed CPU path can run this model. Other layouts (affine
/// FFN, recurrent/hybrid) use the reference backend.
pub fn has_fast_path(path: &Path) -> Result<bool> {
    if crate::plt1::is_plt1_file(path) {
        return Ok(true);
    }
    let (metadata, _tensors) = Gguf::read_layout(path)?;
    let arch = match metadata.get("general.architecture") {
        Some(crate::gguf::Value::Text(arch)) => arch.as_str(),
        _ => return Ok(false),
    };
    let has_experts = metadata.contains_key(&format!("{arch}.expert_count"));
    let dense_gated = matches!(
        arch,
        "llama" | "qwen2" | "qwen2vl" | "qwen3" | "qwen3vl" | "phi3" | "olmo2" | "gemma2" | "gemma3" | "granite"
    ) && !has_experts;
    let moe_gated = matches!(arch, "qwen3moe" | "olmoe")
        && has_experts
        && !metadata.contains_key(&format!("{arch}.expert_shared_count"))
        && !metadata.contains_key("olmoe.expert_weights_scale");
    Ok(dense_gated || moe_gated)
}

impl CpuBackend {
    pub fn open(path: &Path, config: &Config) -> Result<Self> {
        Self::open_with_options(path, config, CpuOptions::default())
    }

    pub fn open_with_options(path: &Path, config: &Config, options: CpuOptions) -> Result<Self> {
        config.validate()?;
        if options.speculative_window > config.batch_tokens {
            return Err(invalid("speculative window exceeds batch capacity"));
        }
        crate::plt1::reject_plt2_for_backend(path, "cpu")?;
        let is_plt1 = crate::plt1::is_plt1_file(path);
        if let Some(at_cfg) = &options.auto_tune {
            if is_plt1 {
                return Err(invalid(
                    "auto-tune is not supported for .palito (PLT1/PLT2) models; use a base .gguf Vault",
                ));
            }
            at_cfg.policy.validate()?;
        }
        let mut model = Gguf::open(path, options.expand_weights)?;
        let use_int8 = options.int8_kernels
            && !options.scalar_kernels
            && !options.expand_weights
            && crate::kernels::avx2_available();
        if options.scalar_kernels {
            for tensor in model.tensors.values_mut() {
                tensor.accelerated = false;
            }
        } else if use_int8 {
            for tensor in model.tensors.values_mut() {
                tensor.int8_kernels = true;
            }
        }
        let mut weights_allocated_bytes: u64 =
            model.tensors.values().map(Tensor::allocated_bytes).sum();
        let weights = Weights::from_gguf_with_plt1(model, config, is_plt1)?;
        let plt1 = if is_plt1 {
            let rt = plt1::Plt1CpuRuntime::open(path)?;
            if rt.layers.len() != weights.layers.len() {
                return Err(invalid(format!(
                    "PLT1 has {} layers but target model has {}",
                    rt.layers.len(),
                    weights.layers.len()
                )));
            }
            weights_allocated_bytes = weights_allocated_bytes
                .checked_add(rt.allocated_bytes())
                .ok_or_else(|| invalid("weights byte overflow"))?;
            Some(rt)
        } else {
            None
        };
        if weights.position_embedding.is_some()
            || weights.embedding_norm.is_some()
            || weights.output_norm_bias.is_some()
            || weights.spec.rotary_dim != weights.spec.dim
            || weights
                .layers
                .iter()
                .any(|l| l.affine.is_some() || l.gate.is_none())
        {
            return Err(invalid(format!(
                "fast CPU path does not support {} layout; use ReferenceBackend",
                weights.spec.info.architecture
            )));
        }
        let s = &weights.spec;
        let width = s.width;
        let heads = s.heads;
        let kv_heads = s.kv_heads;
        let head_dim = s.dim;
        let experts = s.experts;
        let used = s.used;
        let q_width = heads * head_dim;
        let kv_width = kv_heads * head_dim;
        let layer_count = weights.layers.len();
        let hidden = s.hidden;
        let vocab = s.info.vocab_tokens as usize;
        let product = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| invalid("allocation size overflow"))
        };
        let batch = config.batch_tokens as usize;
        let context = config.context_tokens as usize;
        let bw = product(batch, width)?;
        let bq = product(batch, q_width)?;
        let bk = product(batch, kv_width)?;
        let bh = product(batch, hidden)?;
        let moe_batch = if experts > 0 && plt1.is_none() && batch > 1 {
            batch.min(512)
        } else {
            0
        };
        let moe_max_assign = product(moe_batch, used)?;
        let routed_len = if moe_batch > 0 {
            product(moe_batch, experts)?
        } else {
            experts
        };
        let moe_inter_len = product(moe_max_assign, hidden)?;
        let moe_down_len = product(moe_max_assign, width)?;
        let moe_u32_len = if moe_batch > 0 {
            product(moe_max_assign, 3)?
                .checked_add(moe_batch)
                .ok_or_else(|| invalid("allocation size overflow"))?
        } else {
            0
        };
        let moe_usize_len = if moe_batch > 0 {
            product(experts, 3)?
                .checked_add(1)
                .ok_or_else(|| invalid("allocation size overflow"))?
        } else {
            0
        };
        let need_q8k_in = moe_batch > 0
            && weights.layers.iter().any(|l| {
                l.router.is_some()
                    && (l.gate.as_ref().is_some_and(Tensor::uses_q8k) || l.up.uses_q8k())
            });
        let need_q8k_inter = moe_batch > 0
            && weights
                .layers
                .iter()
                .any(|l| l.router.is_some() && l.down.uses_q8k());
        let need_q8_32_in = moe_batch > 0
            && weights.layers.iter().any(|l| {
                l.router.is_some()
                    && (l.gate.as_ref().is_some_and(Tensor::uses_q8_32) || l.up.uses_q8_32())
            });
        let need_q8_32_inter = moe_batch > 0
            && weights
                .layers
                .iter()
                .any(|l| l.router.is_some() && l.down.uses_q8_32());
        let moe_q8_bytes = crate::kernels::MoeQuantScratch::byte_size(
            need_q8k_in,
            need_q8k_inter,
            need_q8_32_in,
            need_q8_32_inter,
            moe_batch,
            moe_max_assign,
            width,
            hidden,
        );
        let sizes = [
            bw,
            bw,
            bq,
            bk,
            bk,
            bq,
            bw,
            bh,
            bh,
            product(batch, width.max(q_width).max(hidden).max(kv_width))?,
            context,
            vocab,
            product(options.speculative_window as usize, vocab)?,
            routed_len,
            if experts > 0 { width } else { 0 },
        ];
        let base_f32_elems = sizes
            .iter()
            .copied()
            .chain([moe_inter_len, moe_down_len, moe_max_assign])
            .try_fold(0u64, |sum, size| {
                sum.checked_add(size as u64)
                    .ok_or_else(|| invalid("workspace overflow"))
            })?;
        let workspace_bytes = base_f32_elems
            .checked_add(moe_u32_len as u64)
            .and_then(|n| n.checked_mul(4))
            .and_then(|b| {
                b.checked_add(
                    (moe_usize_len as u64)
                        .checked_mul(std::mem::size_of::<usize>() as u64)?,
                )
            })
            .and_then(|b| b.checked_add(moe_q8_bytes))
            .ok_or_else(|| invalid("workspace byte overflow"))?;
        let kv_allocated_bytes = (product(product(context, kv_width)?, layer_count)? as u64)
            .checked_mul(8)
            .ok_or_else(|| invalid("KV byte overflow"))?;
        let logits_bytes = vocab as u64 * 4;
        let history_bytes = context as u64 * 4;
        let maximum_prefix = kv_allocated_bytes
            .checked_add(logits_bytes)
            .and_then(|bytes| bytes.checked_add(history_bytes))
            .ok_or_else(|| invalid("prefix reservation overflow"))?;
        let prefix_capacity_bytes = options.prefix_cache_bytes.min(maximum_prefix);
        let worker_scratch_bound_bytes = u64::from(config.threads) * 1056;
        let numerical_reservation_bytes = [
            weights_allocated_bytes,
            workspace_bytes,
            kv_allocated_bytes,
            logits_bytes,
            history_bytes,
            prefix_capacity_bytes,
            worker_scratch_bound_bytes,
        ]
        .into_iter()
        .try_fold(0u64, |sum, size| {
            sum.checked_add(size)
                .ok_or_else(|| invalid("numerical reservation overflow"))
        })?;
        if options
            .memory_limit_bytes
            .is_some_and(|limit| numerical_reservation_bytes > limit)
        {
            return Err(invalid(format!(
                "numerical reservation {numerical_reservation_bytes} bytes exceeds memory limit"
            )));
        }
        let cache_elements = (config.context_tokens as usize)
            .checked_mul(kv_width)
            .ok_or_else(|| invalid("KV cache size overflow"))?;
        let mut info = weights.spec.info;
        info.backend = if plt1.is_some() {
            "rust-cpu-plt1-hyb"
        } else {
            match (
                options.expand_weights,
                !options.scalar_kernels && crate::kernels::avx2_available(),
                use_int8,
                crate::kernels::avx_vnni_available(),
            ) {
                (true, _, _, _) => "rust-cpu-f32-reference",
                (false, true, true, true) => "rust-cpu-packed-avx-vnni",
                (false, true, true, false) => "rust-cpu-packed-q8k-avx2",
                (false, true, false, _) => "rust-cpu-packed-avx2",
                (false, false, _, _) => "rust-cpu-packed-portable",
            }
        }
        .into();
        let epsilon = weights.spec.epsilon;
        let rope_base = weights.spec.rope_base;
        let rope_attn_factor = weights.spec.rope_attn_factor;
        let attention_scale = weights.spec.attention_scale;
        let embedding_scale = weights.spec.embedding_scale;
        let residual_scale = weights.spec.residual_scale;
        let logit_scale = weights.spec.logit_scale;
        let neox = weights.spec.neox;
        let mrope_sections = weights.spec.mrope_sections;
        let mrope_interleaved = weights.spec.mrope_interleaved;
        let eog = weights.spec.eog;
        let tokenizer = weights.spec.tokenizer;
        let mut layers: Vec<Layer> = weights
            .layers
            .into_iter()
            .map(|l| {
                let gate = l.gate.expect("dense gated layer");
                let ffn = if l.router.is_some() {
                    LayerFfn::Moe {
                        gate: AdaptiveMoe::from_tensor(gate),
                        up: AdaptiveMoe::from_tensor(l.up),
                        down: AdaptiveMoe::from_tensor(l.down),
                    }
                } else {
                    LayerFfn::Dense {
                        gate: AdaptiveDense::from_tensor(gate),
                        up: AdaptiveDense::from_tensor(l.up),
                        down: AdaptiveDense::from_tensor(l.down),
                    }
                };
                Layer {
                    attention_norm: l.norm,
                    query: AdaptiveDense::from_tensor(l.q),
                    key: AdaptiveDense::from_tensor(l.k),
                    value: AdaptiveDense::from_tensor(l.v),
                    qkv_bias: l.qkv_bias,
                    q_norm: l.q_norm,
                    k_norm: l.k_norm,
                    attention_output: AdaptiveDense::from_tensor(l.output),
                    ffn_norm: l.ffn_norm,
                    router: l.router,
                    ffn,
                    post_norms: l.post_norms,
                    keys: vec![0.0; cache_elements],
                    values: vec![0.0; cache_elements],
                }
            })
            .collect();
        if let Some(rt) = &plt1
            && rt.folded_rmsnorm
        {
            for layer in &mut layers {
                if let (Some(router), Some(ffn_norm), Some(r1)) =
                    (&mut layer.router, &layer.ffn_norm, &rt.r1_signs)
                    && let Storage::F32(w_f32) = &mut router.storage
                {
                    plt1::fold_router_rmsnorm_r1(w_f32, ffn_norm.floats(), r1, width);
                }
                if let Some(n) = &mut layer.attention_norm
                    && let Storage::F32(vals) = &mut n.storage
                {
                    vals.fill(1.0f32);
                }
                if let Some(n) = &mut layer.ffn_norm
                    && let Storage::F32(vals) = &mut n.storage
                {
                    vals.fill(1.0f32);
                }
            }
        }
        let num_threads = config.threads as usize;
        let mut pool_builder = rayon::ThreadPoolBuilder::new().num_threads(num_threads);
        if weights_allocated_bytes >= (1 << 20)
            && num_threads > 1
            && let Some(cpu_ids) = tmac::preferred_cpu_ids_for_pool(num_threads)
        {
            pool_builder = pool_builder.start_handler(move |idx| {
                if let Some(&cpu) = cpu_ids.get(idx) {
                    let _ = tmac::pin_current_thread_to_cpu(cpu);
                }
            });
        }
        let pool = pool_builder
            .build()
            .map_err(|error| invalid(format!("thread pool: {error}")))?;
        let moe_q8 = crate::kernels::MoeQuantScratch::new(
            need_q8k_in,
            need_q8k_inter,
            need_q8_32_in,
            need_q8_32_inter,
            moe_batch,
            moe_max_assign,
            width,
            hidden,
        );
        let workspace = Workspace::new(
            sizes,
            moe_batch,
            moe_max_assign,
            moe_inter_len,
            moe_down_len,
            moe_u32_len,
            moe_usize_len,
            moe_q8,
        );
        let workspace_allocated_bytes = workspace.allocated_bytes();
        debug_assert_eq!(workspace_allocated_bytes, workspace_bytes);
        let mut backend = Self {
            info,
            pool: Arc::new(pool),
            embedding: weights.embedding,
            layers,
            plt1,
            output_norm: weights.output_norm,
            output: weights.output,
            rope_factors: weights.rope_factors,
            gemma: weights.gemma,
            width,
            heads,
            kv_heads,
            head_dim,
            experts,
            used,
            epsilon,
            rope_base,
            rope_attn_factor,
            attention_scale,
            embedding_scale,
            residual_scale,
            logit_scale,
            neox,
            mrope_sections,
            mrope_interleaved,
            rope_delta: 0,
            eog,
            position: 0,
            logits: vec![0.0; vocab],
            logits_valid: false,
            tokenizer,
            workspace,
            history: Vec::with_capacity(context),
            memory: MemoryUsage {
                allocation_domain: "host",
                weights_allocated_bytes,
                kv_allocated_bytes,
                kv_live_bytes: 0,
                workspace_allocated_bytes,
                logits_allocated_bytes: logits_bytes,
                token_state_allocated_bytes: history_bytes,
                prefix_capacity_bytes,
                prefix_allocated_bytes: 0,
                worker_scratch_bound_bytes,
                numerical_reservation_bytes,
            },
            options,
            prefix: None,
            owner: Arc::new(()),
            transaction: None,
            transaction_serial: 0,
            speculation: SpeculationStats::default(),
            failed: false,
            autotune: None,
        };
        if let Some(at_cfg) = backend.options.auto_tune.clone() {
            let vault = VaultReader::open(path)?;
            let fingerprint = vault.fingerprint();
            let sidecars = sidecar_paths(path)?;
            let specs: Vec<LayerTelemetrySpec> = backend
                .layers
                .iter()
                .map(|l| LayerTelemetrySpec {
                    attn_norm_cols: width,
                    attn_out_cols: q_width,
                    ffn_norm_cols: width,
                    ffn_down_cols: if l.is_moe() { 0 } else { l.hidden_dim() },
                    experts: if l.is_moe() { experts } else { 0 },
                })
                .collect();
            let telemetry = if sidecars.stats.exists() {
                match TelemetryStore::load_verified(&sidecars.stats, &fingerprint) {
                    Ok(mut loaded) if loaded.layer_count() == specs.len() => {
                        loaded.set_heal_window_tokens(at_cfg.policy.heal_window_tokens);
                        loaded
                    }
                    _ => TelemetryStore::new(fingerprint, &specs, at_cfg.policy.heal_window_tokens),
                }
            } else {
                TelemetryStore::new(fingerprint, &specs, at_cfg.policy.heal_window_tokens)
            };
            let mut overlay_applied = false;
            if sidecars.overlay.exists()
                && let Ok(overlay) = OverlayFile::load_verified(&sidecars.overlay, &fingerprint)
                && backend.apply_overlay(overlay)
            {
                overlay_applied = true;
                backend.recompute_weight_memory();
            }
            let sink = AsyncTelemetrySink::spawn(sidecars.stats.clone());
            backend.autotune = Some(AutoTuneState {
                config: at_cfg,
                fingerprint,
                sidecars,
                telemetry,
                sink,
                vault,
                overlay_applied,
                overlay_dirty: false,
                healed_since_trim_bytes: 0,
            });
        }
        Ok(backend)
    }

    fn forward(&mut self, tokens: &[i32], verify: bool) -> Result<()> {
        self.forward_inner(tokens, verify, true)
    }

    fn forward_inner(&mut self, tokens: &[i32], verify: bool, compute_logits: bool) -> Result<()> {
        let width = self.width;
        let count = tokens.len();
        let w = &mut self.workspace;
        for (&token, output) in tokens.iter().zip(w.state.chunks_mut(width)) {
            self.embedding.row(token as usize, output);
            if self.gemma.is_some() {
                let scale = (width as f32).sqrt();
                for v in output {
                    *v *= scale;
                }
            } else if self.embedding_scale != 1.0 {
                for v in output {
                    *v *= self.embedding_scale;
                }
            }
        }
        self.forward_from_state(Some(tokens), count, verify, compute_logits, None)
    }

    fn forward_embeddings(&mut self, embeddings: &[f32], compute_logits: bool) -> Result<()> {
        let width = self.width;
        let count = embeddings.len() / width;
        self.workspace.state[..count * width].copy_from_slice(embeddings);
        self.forward_from_state(None, count, false, compute_logits, None)
    }

    fn forward_embeddings_vision(
        &mut self,
        slice: VisionChunkSlice<'_>,
        compute_logits: bool,
    ) -> Result<()> {
        let width = self.width;
        let count = slice.embeddings.len() / width;
        self.workspace.state[..count * width].copy_from_slice(slice.embeddings);
        self.forward_from_state(None, count, false, compute_logits, Some(slice))
    }

    fn forward_from_state(
        &mut self,
        tokens: Option<&[i32]>,
        count: usize,
        verify: bool,
        compute_logits: bool,
        vision_ctx: Option<VisionChunkSlice<'_>>,
    ) -> Result<()> {
        let width = self.width;
        let q_width = self.heads * self.head_dim;
        let kv_width = self.kv_heads * self.head_dim;
        let hidden = self.layers[0].hidden_dim();
        let olmo2 = self.info.architecture == "olmo2";
        let olmoe = self.info.architecture == "olmoe";
        let gemma_arch = self.info.architecture == "gemma3";
        let factors = self.rope_factors.as_ref().map(Tensor::floats);
        let plt1 = self.plt1.as_ref();
        let w = &mut self.workspace;
        let autotune = &mut self.autotune;
        let record_telemetry = !verify && autotune.is_some();
        if let Some(plt1) = plt1 {
            plt1.r1_enter(&mut w.state[..count * width], width, count);
        }
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let gemma_attn = self.gemma.as_ref().map(|g| {
                let dim = if gemma_arch && g.local_layers.len() == 62 {
                    width / self.heads
                } else {
                    self.head_dim
                };
                let (window, base) = if g.local_layers[layer_idx] {
                    (g.window, g.local_rope_base)
                } else {
                    (0, self.rope_base)
                };
                (window, base, (dim as f32).sqrt().recip(), g.attention_softcap)
            });
            let rope_base = gemma_attn.map_or(self.rope_base, |(_, base, _, _)| base);

            let attn_input = if olmo2 || layer.attention_norm.is_none() {
                &w.state[..count * width]
            } else {
                let attn_norm = layer.attention_norm.as_ref().unwrap();
                if count < 8 {
                    for (output, input) in w.normalized[..count * width]
                        .chunks_exact_mut(width)
                        .zip(w.state[..count * width].chunks_exact(width))
                    {
                        norm(input, attn_norm, self.epsilon, output);
                    }
                } else {
                    w.normalized[..count * width]
                        .par_chunks_mut(width)
                        .zip(w.state[..count * width].par_chunks(width))
                        .for_each(|(output, input)| norm(input, attn_norm, self.epsilon, output));
                }
                &w.normalized[..count * width]
            };
            if record_telemetry
                && let Some(at) = autotune.as_mut()
            {
                at.telemetry.record_domain_batch(
                    layer_idx,
                    InputDomain::AttnNorm,
                    attn_input,
                    width,
                    count,
                );
            }
            if let Some(plt1) = plt1 {
                let pl = &plt1.layers[layer_idx];
                plt1.matmul_qkv(
                    &pl.q,
                    &pl.k,
                    &pl.v,
                    attn_input,
                    count,
                    &mut w.query[..count * q_width],
                    &mut w.key[..count * kv_width],
                    &mut w.value[..count * kv_width],
                );
            } else if let (Some(q), Some(k), Some(v)) = (
                layer.query.as_untuned(),
                layer.key.as_untuned(),
                layer.value.as_untuned(),
            ) {
                Tensor::multiply_qkv(
                    q,
                    k,
                    v,
                    attn_input,
                    count,
                    &mut w.query[..count * q_width],
                    &mut w.key[..count * kv_width],
                    &mut w.value[..count * kv_width],
                );
            } else {
                layer.query.multiply(
                    attn_input,
                    count,
                    &mut w.query[..count * q_width],
                    &mut w.columns,
                );
                layer.key.multiply(
                    attn_input,
                    count,
                    &mut w.key[..count * kv_width],
                    &mut w.columns,
                );
                layer.value.multiply(
                    attn_input,
                    count,
                    &mut w.value[..count * kv_width],
                    &mut w.columns,
                );
            }
            if let Some([qb, kb, vb]) = &layer.qkv_bias {
                for time in 0..count {
                    for (dst, b) in w.query[time * q_width..(time + 1) * q_width]
                        .iter_mut()
                        .zip(qb.floats())
                    {
                        *dst += b;
                    }
                    for (dst, b) in w.key[time * kv_width..(time + 1) * kv_width]
                        .iter_mut()
                        .zip(kb.floats())
                    {
                        *dst += b;
                    }
                    for (dst, b) in w.value[time * kv_width..(time + 1) * kv_width]
                        .iter_mut()
                        .zip(vb.floats())
                    {
                        *dst += b;
                    }
                }
            }
            let head_dim = self.head_dim;
            let epsilon = self.epsilon;
            let neox = self.neox;
            let rope_attn_factor = self.rope_attn_factor;
            let base_pos = self.position;
            let mrope_sections = self.mrope_sections;
            let mrope_interleaved = self.mrope_interleaved;
            let rope_delta = self.rope_delta;
            let spatial_vision = vision_ctx.filter(|vs| {
                vs.grid_w > 0
                    && vs.grid_h > 0
                    && vs.grid_w.checked_mul(vs.grid_h) == Some(vs.total_tokens)
            });
            let q_norm_ref = layer.q_norm.as_ref();
            let k_norm_ref = layer.k_norm.as_ref();
            if count >= 4 {
                w.query[..count * q_width]
                    .par_chunks_mut(q_width)
                    .zip(w.key[..count * kv_width].par_chunks_mut(kv_width))
                    .enumerate()
                    .for_each(|(time, (query, key))| {
                        let kv_pos = base_pos + time;
                        if let Some(qn) = q_norm_ref {
                            let nw = if olmo2 || olmoe { q_width } else { head_dim };
                            for chunk in query.chunks_exact_mut(nw) {
                                norm_in_place(chunk, qn, epsilon);
                            }
                        }
                        if let Some(kn) = k_norm_ref {
                            let nw = if olmo2 || olmoe { kv_width } else { head_dim };
                            for chunk in key.chunks_exact_mut(nw) {
                                norm_in_place(chunk, kn, epsilon);
                            }
                        }
                        if let (Some(sections), Some(vs)) = (mrope_sections, spatial_vision) {
                            let global_idx = vs.token_offset + time;
                            let p_0 = (base_pos - vs.token_offset) as i32 + rope_delta;
                            let row = (global_idx / vs.grid_w) as i32;
                            let col = (global_idx % vs.grid_w) as i32;
                            rotary_pair_mrope_3d(
                                key,
                                query,
                                head_dim,
                                [p_0, p_0 + row, p_0 + col],
                                sections,
                                mrope_interleaved,
                                rope_base,
                                neox,
                                factors,
                                rope_attn_factor,
                            );
                        } else {
                            let rope_pos = if mrope_sections.is_some() {
                                (kv_pos as i32 + rope_delta).max(0) as usize
                            } else {
                                kv_pos
                            };
                            rotary_pair_with_factors(
                                key,
                                query,
                                head_dim,
                                rope_pos,
                                rope_base,
                                neox,
                                factors,
                                rope_attn_factor,
                            );
                        }
                    });
                layer.keys[base_pos * kv_width..(base_pos + count) * kv_width]
                    .copy_from_slice(&w.key[..count * kv_width]);
                layer.values[base_pos * kv_width..(base_pos + count) * kv_width]
                    .copy_from_slice(&w.value[..count * kv_width]);
            } else {
                for time in 0..count {
                    let kv_pos = base_pos + time;
                    let query = &mut w.query[time * q_width..(time + 1) * q_width];
                    let key = &mut w.key[time * kv_width..(time + 1) * kv_width];
                    if let Some(qn) = q_norm_ref {
                        let nw = if olmo2 || olmoe { q_width } else { head_dim };
                        for chunk in query.chunks_exact_mut(nw) {
                            norm_in_place(chunk, qn, epsilon);
                        }
                    }
                    if let Some(kn) = k_norm_ref {
                        let nw = if olmo2 || olmoe { kv_width } else { head_dim };
                        for chunk in key.chunks_exact_mut(nw) {
                            norm_in_place(chunk, kn, epsilon);
                        }
                    }
                    if let (Some(sections), Some(vs)) = (mrope_sections, spatial_vision) {
                        let global_idx = vs.token_offset + time;
                        let p_0 = (base_pos - vs.token_offset) as i32 + rope_delta;
                        let row = (global_idx / vs.grid_w) as i32;
                        let col = (global_idx % vs.grid_w) as i32;
                        rotary_pair_mrope_3d(
                            key,
                            query,
                            head_dim,
                            [p_0, p_0 + row, p_0 + col],
                            sections,
                            mrope_interleaved,
                            rope_base,
                            neox,
                            factors,
                            rope_attn_factor,
                        );
                    } else {
                        let rope_pos = if mrope_sections.is_some() {
                            (kv_pos as i32 + rope_delta).max(0) as usize
                        } else {
                            kv_pos
                        };
                        rotary_pair_with_factors(
                            key,
                            query,
                            head_dim,
                            rope_pos,
                            rope_base,
                            neox,
                            factors,
                            rope_attn_factor,
                        );
                    }
                    layer.keys[kv_pos * kv_width..(kv_pos + 1) * kv_width].copy_from_slice(key);
                    layer.values[kv_pos * kv_width..(kv_pos + 1) * kv_width]
                        .copy_from_slice(&w.value[time * kv_width..(time + 1) * kv_width]);
                }
            }
            if count > 1 {
                if let Some((_, _, scale, _)) = gemma_attn {
                    for v in &mut w.query[..count * q_width] {
                        *v *= scale;
                    }
                }
                let heads = self.heads;
                let kv_heads = self.kv_heads;
                let default_divisor = self
                    .attention_scale
                    .map_or_else(|| (head_dim as f32).sqrt(), f32::recip);
                let keys_ref = &layer.keys;
                let values_ref = &layer.values;
                let query_ref = &w.query[..count * q_width];
                let accel_attn = !self.options.scalar_kernels && crate::kernels::avx2_available();
                let attn_base = w.attention.as_mut_ptr() as usize;
                crate::kernels::par_for_tiles(count * heads, |idx| {
                    let time = count - 1 - (idx / heads);
                    let head = idx % heads;
                    let total = base_pos + time + 1;
                    let (start, divisor, softcap) = if let Some((window, _, _, softcap)) =
                        gemma_attn
                    {
                        let start = if window > 0 && total > window {
                            total - window
                        } else {
                            0
                        };
                        (start, 1.0, softcap)
                    } else {
                        (0, default_divisor, 0.0)
                    };
                    let span = total - start;
                    let mut stack_scores = [0.0f32; 2048];
                    let mut heap_scores;
                    let scores_buf: &mut [f32] = if span <= stack_scores.len() {
                        &mut stack_scores[..span]
                    } else {
                        heap_scores = vec![0.0f32; span];
                        &mut heap_scores
                    };
                    let q_head =
                        &query_ref[time * q_width + head * head_dim..][..head_dim];
                    // SAFETY: Every `(time, head)` pair maps to a strictly disjoint `head_dim` slice.
                    let out_head = unsafe {
                        std::slice::from_raw_parts_mut(
                            (attn_base as *mut f32).add(time * q_width + head * head_dim),
                            head_dim,
                        )
                    };
                    attend_single_head(
                        head,
                        q_head,
                        &keys_ref[start * kv_width..],
                        &values_ref[start * kv_width..],
                        heads,
                        kv_heads,
                        head_dim,
                        span,
                        divisor,
                        softcap,
                        0.0,
                        out_head,
                        scores_buf,
                        accel_attn,
                    );
                });
            } else {
                let accel_attn = !self.options.scalar_kernels && crate::kernels::avx2_available();
                for time in 0..count {
                    let total = base_pos + time + 1;
                    let (start, divisor, softcap) =
                        if let Some((window, _, scale, softcap)) = gemma_attn {
                            let start = if window > 0 && total > window {
                                total - window
                            } else {
                                0
                            };
                            for v in &mut w.query[time * q_width..(time + 1) * q_width] {
                                *v *= scale;
                            }
                            (start, 1.0, softcap)
                        } else {
                            let divisor = self
                                .attention_scale
                                .map_or_else(|| (head_dim as f32).sqrt(), f32::recip);
                            (0, divisor, 0.0)
                        };
                    let span = total - start;
                    if accel_attn && span >= 64 && self.heads >= 8 {
                        let heads = self.heads;
                        let kv_heads = self.kv_heads;
                        let q_tok = &w.query[time * q_width..(time + 1) * q_width];
                        let keys_slice = &layer.keys[start * kv_width..];
                        let vals_slice = &layer.values[start * kv_width..];
                        w.attention[time * q_width..(time + 1) * q_width]
                            .par_chunks_exact_mut(head_dim)
                            .enumerate()
                            .for_each(|(head, out_head)| {
                                let mut stack_scores = [0.0f32; 2048];
                                let mut heap_scores;
                                let scores_buf: &mut [f32] = if span <= stack_scores.len() {
                                    &mut stack_scores[..span]
                                } else {
                                    heap_scores = vec![0.0f32; span];
                                    &mut heap_scores
                                };
                                attend_single_head(
                                    head,
                                    &q_tok[head * head_dim..(head + 1) * head_dim],
                                    keys_slice,
                                    vals_slice,
                                    heads,
                                    kv_heads,
                                    head_dim,
                                    span,
                                    divisor,
                                    softcap,
                                    0.0,
                                    out_head,
                                    scores_buf,
                                    true,
                                );
                            });
                    } else {
                        attend_with_accel(
                            &w.query[time * q_width..(time + 1) * q_width],
                            &layer.keys[start * kv_width..],
                            &layer.values[start * kv_width..],
                            self.heads,
                            self.kv_heads,
                            head_dim,
                            span,
                            divisor,
                            softcap,
                            0.0,
                            &mut w.attention[time * q_width..(time + 1) * q_width],
                            &mut w.scores,
                            accel_attn,
                        );
                    }
                }
            }
            if record_telemetry
                && let Some(at) = autotune.as_mut()
            {
                at.telemetry.record_domain_batch(
                    layer_idx,
                    InputDomain::AttnOut,
                    &w.attention[..count * q_width],
                    q_width,
                    count,
                );
            }
            if let Some(plt1) = plt1 {
                let pl = &plt1.layers[layer_idx];
                plt1.matmul(
                    &pl.o,
                    &w.attention[..count * q_width],
                    count,
                    &mut w.projected[..count * width],
                );
            } else if let Some(attn_out) = layer.attention_output.as_untuned() {
                attn_out.multiply_direct(
                    &w.attention[..count * q_width],
                    count,
                    &mut w.projected[..count * width],
                );
            } else {
                layer.attention_output.multiply(
                    &w.attention[..count * q_width],
                    count,
                    &mut w.projected[..count * width],
                    &mut w.columns,
                );
            }
            if let Some([post_attn, _]) = &layer.post_norms {
                if count == 1 {
                    norm(
                        &w.projected[..width],
                        post_attn,
                        self.epsilon,
                        &mut w.normalized[..width],
                    );
                } else {
                    w.normalized[..count * width]
                        .par_chunks_mut(width)
                        .zip(w.projected[..count * width].par_chunks(width))
                        .for_each(|(output, input)| norm(input, post_attn, self.epsilon, output));
                }
                for (x, update) in w.state.iter_mut().zip(&w.normalized).take(count * width) {
                    *x += update;
                }
            } else if olmo2 {
                let post_attn = layer.attention_norm.as_ref().unwrap();
                if count == 1 {
                    norm(
                        &w.projected[..width],
                        post_attn,
                        self.epsilon,
                        &mut w.normalized[..width],
                    );
                } else {
                    w.normalized[..count * width]
                        .par_chunks_mut(width)
                        .zip(w.projected[..count * width].par_chunks(width))
                        .for_each(|(output, input)| norm(input, post_attn, self.epsilon, output));
                }
                for (x, update) in w.state.iter_mut().zip(&w.normalized).take(count * width) {
                    *x += update;
                }
            } else {
                for (x, update) in w.state.iter_mut().zip(&w.projected).take(count * width) {
                    *x += *update * self.residual_scale;
                }
            }

            let ffn_input = if olmo2 || layer.ffn_norm.is_none() {
                &w.state[..count * width]
            } else {
                let ffn_norm = layer.ffn_norm.as_ref().unwrap();
                if count < 8 {
                    for (output, input) in w.normalized[..count * width]
                        .chunks_exact_mut(width)
                        .zip(w.state[..count * width].chunks_exact(width))
                    {
                        norm(input, ffn_norm, self.epsilon, output);
                    }
                } else {
                    w.normalized[..count * width]
                        .par_chunks_mut(width)
                        .zip(w.state[..count * width].par_chunks(width))
                        .for_each(|(output, input)| norm(input, ffn_norm, self.epsilon, output));
                }
                &w.normalized[..count * width]
            };
            if record_telemetry
                && let Some(at) = autotune.as_mut()
            {
                at.telemetry.record_domain_batch(
                    layer_idx,
                    InputDomain::FfnNorm,
                    ffn_input,
                    width,
                    count,
                );
            }
            if let Some(plt1) = plt1 {
                let pl = &plt1.layers[layer_idx];
                if pl.moe_ffn {
                    let router = layer
                        .router
                        .as_ref()
                        .ok_or_else(|| invalid("MoE PLT1 layer missing router"))?;
                    for t in 0..count {
                        let x_tok = &ffn_input[t * width..(t + 1) * width];
                        router.multiply(
                            x_tok,
                            1,
                            &mut w.routed[..self.experts],
                            &mut w.columns,
                        );
                        let selected = if olmoe {
                            route_softmax(&w.routed[..self.experts], self.used, false)?
                        } else {
                            route(&w.routed[..self.experts], self.used)?
                        };
                        let out_tok = &mut w.projected[t * width..(t + 1) * width];
                        out_tok.fill(0.0);
                        for (expert, probability) in selected {
                            plt1.matmul_moe_gate_up(
                                &pl.gate,
                                &pl.up,
                                expert,
                                x_tok,
                                1,
                                &mut w.gate[..hidden],
                                &mut w.up[..hidden],
                            );
                            for (g, u) in w.gate.iter_mut().zip(&w.up).take(hidden) {
                                *g = *g / (1.0 + (-*g).exp()) * u;
                            }
                            plt1.matmul_moe_expert(
                                &pl.down,
                                expert,
                                &w.gate[..hidden],
                                1,
                                &mut w.moe_expert[..width],
                            );
                            for (dst, &val) in out_tok.iter_mut().zip(&w.moe_expert[..width]) {
                                *dst += probability * val;
                            }
                        }
                    }
                } else {
                    plt1.matmul_gate_up(
                        &pl.gate,
                        &pl.up,
                        ffn_input,
                        count,
                        &mut w.gate[..count * hidden],
                        &mut w.up[..count * hidden],
                    );
                    if self.gemma.is_some() {
                        if count >= 4 {
                            w.gate[..count * hidden]
                                .par_chunks_mut(4096)
                                .zip(w.up[..count * hidden].par_chunks(4096))
                                .for_each(|(gc, uc)| {
                                    for (g, &u) in gc.iter_mut().zip(uc) {
                                        let gelu = 0.5
                                            * *g
                                            * (1.0 + (0.797_884_6 * *g * (1.0 + 0.044715 * *g * *g)).tanh());
                                        *g = gelu * u;
                                    }
                                });
                        } else {
                            for (g, u) in w.gate.iter_mut().zip(&w.up).take(count * hidden) {
                                let gelu = 0.5
                                    * *g
                                    * (1.0 + (0.797_884_6 * *g * (1.0 + 0.044715 * *g * *g)).tanh());
                                *g = gelu * u;
                            }
                        }
                    } else if count >= 4 {
                        w.gate[..count * hidden]
                            .par_chunks_mut(4096)
                            .zip(w.up[..count * hidden].par_chunks(4096))
                            .for_each(|(gc, uc)| {
                                for (g, &u) in gc.iter_mut().zip(uc) {
                                    *g = *g / (1.0 + (-*g).exp()) * u;
                                }
                            });
                    } else {
                        for (g, u) in w.gate.iter_mut().zip(&w.up).take(count * hidden) {
                            *g = *g / (1.0 + (-*g).exp()) * u;
                        }
                    }
                    plt1.matmul(
                        &pl.down,
                        &w.gate[..count * hidden],
                        count,
                        &mut w.projected[..count * width],
                    );
                }
            } else if let (
                Some(router),
                LayerFfn::Moe {
                    gate: moe_gate,
                    up: moe_up,
                    down: moe_down,
                },
            ) = (&layer.router, &layer.ffn)
            {
                if let (Some(g_untuned), Some(u_untuned), Some(d_untuned)) = (
                    moe_gate.as_untuned(),
                    moe_up.as_untuned(),
                    moe_down.as_untuned(),
                ) {
                    if count > 1 && w.moe_batch > 0 && self.used > 0 {
                        let moe_batch = w.moe_batch;
                        let max_assign = w.moe_max_assign;
                        let experts = self.experts;
                        let used = self.used;
                        let is_gemma = self.gemma.is_some();

                        for chunk_start in (0..count).step_by(moe_batch) {
                            let c = (count - chunk_start).min(moe_batch);
                            let x_chunk =
                                &ffn_input[chunk_start * width..(chunk_start + c) * width];
                            router.multiply_direct(x_chunk, c, &mut w.routed[..c * experts]);

                            let (u32_tok_exp, u32_rest) = w.moe_u32.split_at_mut(max_assign);
                            let (u32_assign_tok, u32_rest2) = u32_rest.split_at_mut(max_assign);
                            let (u32_slot_assign, u32_tok_k) = u32_rest2.split_at_mut(max_assign);
                            let (expert_offsets, usize_rest) =
                                w.moe_usize.split_at_mut(experts + 1);
                            let (expert_counts, active_experts) = usize_rest.split_at_mut(experts);

                            expert_counts.fill(0);
                            for t in 0..c {
                                let selected = if olmoe {
                                    route_softmax(
                                        &w.routed[t * experts..(t + 1) * experts],
                                        used,
                                        false,
                                    )?
                                } else {
                                    route(&w.routed[t * experts..(t + 1) * experts], used)?
                                };
                                if record_telemetry
                                    && let Some(at) = autotune.as_mut()
                                {
                                    let routed_ids: Vec<usize> =
                                        selected.iter().map(|&(e, _)| e).collect();
                                    at.telemetry.record_moe_hits(layer_idx, &routed_ids);
                                }
                                let k_sel = selected.len();
                                u32_tok_k[t] = k_sel as u32;
                                for (s, &(e, prob)) in selected.iter().enumerate() {
                                    u32_tok_exp[t * used + s] = e as u32;
                                    w.moe_token_probs[t * used + s] = prob;
                                    expert_counts[e] += 1;
                                }
                            }

                            expert_offsets[0] = 0;
                            let mut n_active = 0usize;
                            for e in 0..experts {
                                let cnt = expert_counts[e];
                                expert_offsets[e + 1] = expert_offsets[e] + cnt;
                                if cnt > 0 {
                                    active_experts[n_active] = e;
                                    n_active += 1;
                                }
                            }
                            let total_assign = expert_offsets[experts];
                            expert_counts.copy_from_slice(&expert_offsets[..experts]);
                            for t in 0..c {
                                let k_sel = u32_tok_k[t] as usize;
                                for s in 0..k_sel {
                                    let e = u32_tok_exp[t * used + s] as usize;
                                    let a_idx = expert_counts[e];
                                    expert_counts[e] = a_idx + 1;
                                    u32_assign_tok[a_idx] = t as u32;
                                    u32_slot_assign[t * used + s] = a_idx as u32;
                                }
                            }

                            Tensor::multiply_experts_grouped(
                                g_untuned,
                                u_untuned,
                                d_untuned,
                                x_chunk,
                                c,
                                &active_experts[..n_active],
                                expert_offsets,
                                &u32_assign_tok[..total_assign],
                                is_gemma,
                                &mut w.moe_inter[..total_assign * hidden],
                                &mut w.moe_down[..total_assign * width],
                                &mut w.moe_q8,
                            );

                            let out_chunk =
                                &mut w.projected[chunk_start * width..(chunk_start + c) * width];
                            let probs_ref = &w.moe_token_probs;
                            let down_ref = &w.moe_down[..total_assign * width];
                            let slot_assign_ref = &u32_slot_assign[..c * used];
                            let tok_k_ref = &u32_tok_k[..c];
                            if c >= 8 {
                                out_chunk
                                    .par_chunks_exact_mut(width)
                                    .enumerate()
                                    .for_each(|(t, out_tok)| {
                                        out_tok.fill(0.0);
                                        let k_sel = tok_k_ref[t] as usize;
                                        for s in 0..k_sel {
                                            let prob = probs_ref[t * used + s];
                                            let a_idx = slot_assign_ref[t * used + s] as usize;
                                            for (dst, &val) in out_tok
                                                .iter_mut()
                                                .zip(&down_ref[a_idx * width..(a_idx + 1) * width])
                                            {
                                                *dst += prob * val;
                                            }
                                        }
                                    });
                            } else {
                                for (t, out_tok) in out_chunk.chunks_exact_mut(width).enumerate() {
                                    out_tok.fill(0.0);
                                    let k_sel = tok_k_ref[t] as usize;
                                    for s in 0..k_sel {
                                        let prob = probs_ref[t * used + s];
                                        let a_idx = slot_assign_ref[t * used + s] as usize;
                                        for (dst, &val) in out_tok
                                            .iter_mut()
                                            .zip(&down_ref[a_idx * width..(a_idx + 1) * width])
                                        {
                                            *dst += prob * val;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for t in 0..count {
                            let x_tok = &ffn_input[t * width..(t + 1) * width];
                            router.multiply_direct(x_tok, 1, &mut w.routed[..self.experts]);
                            let selected = if olmoe {
                                route_softmax(&w.routed[..self.experts], self.used, false)?
                            } else {
                                route(&w.routed[..self.experts], self.used)?
                            };
                            if record_telemetry
                                && let Some(at) = autotune.as_mut()
                            {
                                let routed_ids: Vec<usize> =
                                    selected.iter().map(|&(e, _)| e).collect();
                                at.telemetry.record_moe_hits(layer_idx, &routed_ids);
                            }
                            let out_tok = &mut w.projected[t * width..(t + 1) * width];
                            out_tok.fill(0.0);
                            let k_sel = selected.len();
                            if w.gate.len() >= k_sel * hidden
                                && w.up.len() >= k_sel * hidden
                                && w.columns.len() >= k_sel * width
                            {
                                Tensor::multiply_experts_gate_up(
                                    g_untuned,
                                    u_untuned,
                                    &selected,
                                    x_tok,
                                    &mut w.gate[..k_sel * hidden],
                                    &mut w.up[..k_sel * hidden],
                                );
                                if self.gemma.is_some() {
                                    for (g, u) in w.gate[..k_sel * hidden]
                                        .iter_mut()
                                        .zip(&w.up[..k_sel * hidden])
                                    {
                                        let gelu = 0.5
                                            * *g
                                            * (1.0
                                                + (0.797_884_6
                                                    * *g
                                                    * (1.0 + 0.044715 * *g * *g))
                                                    .tanh());
                                        *g = gelu * u;
                                    }
                                } else {
                                    for (g, u) in w.gate[..k_sel * hidden]
                                        .iter_mut()
                                        .zip(&w.up[..k_sel * hidden])
                                    {
                                        *g = *g / (1.0 + (-*g).exp()) * u;
                                    }
                                }
                                Tensor::multiply_experts_down(
                                    d_untuned,
                                    &selected,
                                    &w.gate[..k_sel * hidden],
                                    &mut w.columns[..k_sel * width],
                                );
                                for (slot, &(_, probability)) in selected.iter().enumerate() {
                                    for (dst, &val) in out_tok
                                        .iter_mut()
                                        .zip(&w.columns[slot * width..(slot + 1) * width])
                                    {
                                        *dst += probability * val;
                                    }
                                }
                            } else {
                                for (expert, probability) in selected {
                                    rayon::join(
                                        || {
                                            g_untuned.multiply_expert(
                                                expert,
                                                x_tok,
                                                &mut w.gate[..hidden],
                                            )
                                        },
                                        || {
                                            u_untuned.multiply_expert(
                                                expert,
                                                x_tok,
                                                &mut w.up[..hidden],
                                            )
                                        },
                                    );
                                    if self.gemma.is_some() {
                                        for (g, u) in w.gate.iter_mut().zip(&w.up).take(hidden) {
                                            let gelu = 0.5
                                                * *g
                                                * (1.0
                                                    + (0.797_884_6
                                                        * *g
                                                        * (1.0 + 0.044715 * *g * *g))
                                                        .tanh());
                                            *g = gelu * u;
                                        }
                                    } else {
                                        for (g, u) in w.gate.iter_mut().zip(&w.up).take(hidden) {
                                            *g = *g / (1.0 + (-*g).exp()) * u;
                                        }
                                    }
                                    d_untuned.multiply_expert(
                                        expert,
                                        &w.gate[..hidden],
                                        &mut w.moe_expert[..width],
                                    );
                                    for (dst, &val) in
                                        out_tok.iter_mut().zip(&w.moe_expert[..width])
                                    {
                                        *dst += probability * val;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for t in 0..count {
                        let x_tok = &ffn_input[t * width..(t + 1) * width];
                        router.multiply_direct(x_tok, 1, &mut w.routed[..self.experts]);
                        let selected = if olmoe {
                            route_softmax(&w.routed[..self.experts], self.used, false)?
                        } else {
                            route(&w.routed[..self.experts], self.used)?
                        };
                        if record_telemetry
                            && let Some(at) = autotune.as_mut()
                        {
                            let routed_ids: Vec<usize> =
                                selected.iter().map(|&(e, _)| e).collect();
                            at.telemetry.record_moe_hits(layer_idx, &routed_ids);
                        }
                        let out_tok = &mut w.projected[t * width..(t + 1) * width];
                        out_tok.fill(0.0);
                        for (expert, probability) in selected {
                            rayon::join(
                                || moe_gate.multiply_expert(expert, x_tok, &mut w.gate[..hidden]),
                                || moe_up.multiply_expert(expert, x_tok, &mut w.up[..hidden]),
                            );
                            if self.gemma.is_some() {
                                for (g, u) in w.gate.iter_mut().zip(&w.up).take(hidden) {
                                    let gelu = 0.5
                                        * *g
                                        * (1.0
                                            + (0.797_884_6 * *g * (1.0 + 0.044715 * *g * *g))
                                                .tanh());
                                    *g = gelu * u;
                                }
                            } else {
                                for (g, u) in w.gate.iter_mut().zip(&w.up).take(hidden) {
                                    *g = *g / (1.0 + (-*g).exp()) * u;
                                }
                            }
                            moe_down.multiply_expert(
                                expert,
                                &w.gate[..hidden],
                                &mut w.moe_expert[..width],
                            );
                            for (dst, &val) in out_tok.iter_mut().zip(&w.moe_expert[..width]) {
                                *dst += probability * val;
                            }
                        }
                    }
                }
            } else if let LayerFfn::Dense { gate, up, down } = &layer.ffn {
                if let (Some(g_untuned), Some(u_untuned)) = (gate.as_untuned(), up.as_untuned()) {
                    Tensor::multiply_pair(
                        g_untuned,
                        u_untuned,
                        ffn_input,
                        count,
                        &mut w.gate[..count * hidden],
                        &mut w.up[..count * hidden],
                    );
                } else {
                    gate.multiply(
                        ffn_input,
                        count,
                        &mut w.gate[..count * hidden],
                        &mut w.columns,
                    );
                    up.multiply(
                        ffn_input,
                        count,
                        &mut w.up[..count * hidden],
                        &mut w.columns,
                    );
                }
                if self.gemma.is_some() {
                    if count >= 4 {
                        w.gate[..count * hidden]
                            .par_chunks_mut(4096)
                            .zip(w.up[..count * hidden].par_chunks(4096))
                            .for_each(|(gc, uc)| {
                                for (g, &u) in gc.iter_mut().zip(uc) {
                                    let gelu = 0.5
                                        * *g
                                        * (1.0
                                            + (0.797_884_6 * *g * (1.0 + 0.044715 * *g * *g))
                                                .tanh());
                                    *g = gelu * u;
                                }
                            });
                    } else {
                        for (g, u) in w.gate.iter_mut().zip(&w.up).take(count * hidden) {
                            let gelu = 0.5
                                * *g
                                * (1.0 + (0.797_884_6 * *g * (1.0 + 0.044715 * *g * *g)).tanh());
                            *g = gelu * u;
                        }
                    }
                } else if count >= 4 {
                    w.gate[..count * hidden]
                        .par_chunks_mut(4096)
                        .zip(w.up[..count * hidden].par_chunks(4096))
                        .for_each(|(gc, uc)| {
                            for (g, &u) in gc.iter_mut().zip(uc) {
                                *g = *g / (1.0 + (-*g).exp()) * u;
                            }
                        });
                } else {
                    for (g, u) in w.gate.iter_mut().zip(&w.up).take(count * hidden) {
                        *g = *g / (1.0 + (-*g).exp()) * u;
                    }
                }
                if record_telemetry
                    && let Some(at) = autotune.as_mut()
                {
                    at.telemetry.record_domain_batch(
                        layer_idx,
                        InputDomain::FfnDown,
                        &w.gate[..count * hidden],
                        hidden,
                        count,
                    );
                }
                if let Some(d_untuned) = down.as_untuned() {
                    d_untuned.multiply_direct(
                        &w.gate[..count * hidden],
                        count,
                        &mut w.projected[..count * width],
                    );
                } else {
                    down.multiply(
                        &w.gate[..count * hidden],
                        count,
                        &mut w.projected[..count * width],
                        &mut w.columns,
                    );
                }
            }
            if let Some([_, post_ffn]) = &layer.post_norms {
                if count == 1 {
                    norm(
                        &w.projected[..width],
                        post_ffn,
                        self.epsilon,
                        &mut w.normalized[..width],
                    );
                } else {
                    w.normalized[..count * width]
                        .par_chunks_mut(width)
                        .zip(w.projected[..count * width].par_chunks(width))
                        .for_each(|(output, input)| norm(input, post_ffn, self.epsilon, output));
                }
                for (x, update) in w.state.iter_mut().zip(&w.normalized).take(count * width) {
                    *x += update;
                }
            } else if olmo2 {
                let post_ffn = layer.ffn_norm.as_ref().unwrap();
                if count == 1 {
                    norm(
                        &w.projected[..width],
                        post_ffn,
                        self.epsilon,
                        &mut w.normalized[..width],
                    );
                } else {
                    w.normalized[..count * width]
                        .par_chunks_mut(width)
                        .zip(w.projected[..count * width].par_chunks(width))
                        .for_each(|(output, input)| norm(input, post_ffn, self.epsilon, output));
                }
                for (x, update) in w.state.iter_mut().zip(&w.normalized).take(count * width) {
                    *x += update;
                }
            } else {
                for (x, update) in w.state.iter_mut().zip(&w.projected).take(count * width) {
                    *x += *update * self.residual_scale;
                }
            }
            if let Some(vs) = vision_ctx
                && let Some(ds) = vs.deepstack.get(layer_idx)
            {
                for t in 0..count {
                    let ds_row =
                        &ds[(vs.token_offset + t) * width..(vs.token_offset + t + 1) * width];
                    let dst_row = &mut w.state[t * width..(t + 1) * width];
                    for (dst, &val) in dst_row.iter_mut().zip(ds_row) {
                        *dst += val;
                    }
                }
            }
        }
        let start = if verify { 0 } else { (count - 1) * width };
        if let Some(plt1) = plt1 {
            let n_exit = if verify { count } else { 1 };
            plt1.r1_exit(&mut w.state[start..count * width], width, n_exit);
        }
        let final_input = if let Some(output_norm) = &self.output_norm {
            for (input, output) in w.state[start..count * width]
                .chunks(width)
                .zip(w.normalized[start..count * width].chunks_mut(width))
            {
                norm(input, output_norm, self.epsilon, output);
            }
            &w.normalized[start..count * width]
        } else {
            w.normalized[start..count * width].copy_from_slice(&w.state[start..count * width]);
            &w.normalized[start..count * width]
        };
        if !compute_logits {
            if final_input.iter().any(|value| !value.is_finite()) {
                return Err(Error::Backend(
                    "Rust CPU: non-finite hidden state; reset required".into(),
                ));
            }
            self.position += count;
            if let Some(tokens) = tokens {
                self.history.extend_from_slice(tokens);
            }
            if record_telemetry {
                self.finish_autotune_tokens(count);
            }
            return Ok(());
        }
        let output = self.output.as_ref().unwrap_or(&self.embedding);
        if verify {
            output.multiply_columns(
                final_input,
                count,
                &mut w.verification[..count * self.logits.len()],
            );
            if self.logit_scale != 1.0 {
                let inv = self.logit_scale.recip();
                for v in &mut w.verification[..count * self.logits.len()] {
                    *v *= inv;
                }
            }
            if let Some(cap) = self.gemma.as_ref().map(|g| g.final_softcap).filter(|&c| c > 0.0) {
                for v in &mut w.verification[..count * self.logits.len()] {
                    *v = cap * (*v / cap).tanh();
                }
            }
            for (row, value) in self.logits.iter_mut().enumerate() {
                *value = w.verification[row * count + count - 1];
            }
        } else {
            output.multiply(final_input, 1, &mut self.logits, &mut w.columns);
            if self.logit_scale != 1.0 {
                let inv = self.logit_scale.recip();
                for v in &mut self.logits {
                    *v *= inv;
                }
            }
            if let Some(cap) = self.gemma.as_ref().map(|g| g.final_softcap).filter(|&c| c > 0.0) {
                for v in &mut self.logits {
                    *v = cap * (*v / cap).tanh();
                }
            }
        }
        if self.logits.iter().any(|value| !value.is_finite())
            || (verify
                && w.verification[..count * self.logits.len()]
                    .iter()
                    .any(|value| !value.is_finite()))
        {
            return Err(Error::Backend(
                "Rust CPU: non-finite logits; reset required".into(),
            ));
        }
        self.logits_valid = true;
        self.position += count;
        if let Some(tokens) = tokens {
            self.history.extend_from_slice(tokens);
        }
        if record_telemetry {
            self.finish_autotune_tokens(count);
        }
        Ok(())
    }

    fn finish_autotune_tokens(&mut self, count: usize) {
        let should_heal = match self.autotune.as_mut() {
            Some(at) => at.telemetry.finish_tokens(count),
            None => return,
        };
        if should_heal {
            self.heal_spiked_regions();
            if let Some(at) = self.autotune.as_mut() {
                at.telemetry.reset_recent_window();
            }
        }
    }

    fn recompute_weight_memory(&mut self) {
        let mut total = self.embedding.allocated_bytes();
        if let Some(t) = &self.output_norm {
            total += t.allocated_bytes();
        }
        if let Some(t) = &self.output {
            total += t.allocated_bytes();
        }
        if let Some(t) = &self.rope_factors {
            total += t.allocated_bytes();
        }
        if let Some(rt) = &self.plt1 {
            total += rt.allocated_bytes();
        }
        for layer in &self.layers {
            total += layer.weights_allocated_bytes();
        }
        self.memory.weights_allocated_bytes = total;
        self.memory.numerical_reservation_bytes = self
            .memory
            .weights_allocated_bytes
            .saturating_add(self.memory.workspace_allocated_bytes)
            .saturating_add(self.memory.kv_allocated_bytes)
            .saturating_add(self.memory.logits_allocated_bytes)
            .saturating_add(self.memory.token_state_allocated_bytes)
            .saturating_add(self.memory.prefix_capacity_bytes)
            .saturating_add(self.memory.worker_scratch_bound_bytes);
    }

    fn apply_overlay(&mut self, overlay: OverlayFile) -> bool {
        let mut applied_any = false;
        for entry in overlay.entries {
            match entry {
                OverlayEntry::DenseBlocks {
                    tensor_name,
                    cold_blocks,
                    bit1,
                    ..
                } => {
                    let Some((layer_idx, suffix)) = parse_block_tensor(&tensor_name) else {
                        continue;
                    };
                    let Some(layer) = self.layers.get_mut(layer_idx) else {
                        continue;
                    };
                    let target = match suffix {
                        "attn_q.weight" => Some(&mut layer.query),
                        "attn_k.weight" => Some(&mut layer.key),
                        "attn_v.weight" => Some(&mut layer.value),
                        "attn_output.weight" => Some(&mut layer.attention_output),
                        "ffn_gate.weight" => match &mut layer.ffn {
                            LayerFfn::Dense { gate, .. } => Some(gate),
                            LayerFfn::Moe { .. } => None,
                        },
                        "ffn_up.weight" => match &mut layer.ffn {
                            LayerFfn::Dense { up, .. } => Some(up),
                            LayerFfn::Moe { .. } => None,
                        },
                        "ffn_down.weight" => match &mut layer.ffn {
                            LayerFfn::Dense { down, .. } => Some(down),
                            LayerFfn::Moe { .. } => None,
                        },
                        _ => None,
                    };
                    if let Some(proj) = target
                        && proj.apply_cold_blocks(cold_blocks, bit1).is_ok()
                    {
                        applied_any = true;
                    }
                }
                OverlayEntry::MoeExperts {
                    tensor_name,
                    cold_experts,
                    ..
                } => {
                    let Some((layer_idx, suffix)) = parse_block_tensor(&tensor_name) else {
                        continue;
                    };
                    let Some(layer) = self.layers.get_mut(layer_idx) else {
                        continue;
                    };
                    let LayerFfn::Moe { gate, up, down } = &mut layer.ffn else {
                        continue;
                    };
                    let target = match suffix {
                        "ffn_gate_exps.weight" => Some(gate),
                        "ffn_up_exps.weight" => Some(up),
                        "ffn_down_exps.weight" => Some(down),
                        _ => None,
                    };
                    if let Some(proj) = target
                        && proj.apply_cold_experts(cold_experts).is_ok()
                    {
                        applied_any = true;
                    }
                }
            }
        }
        if applied_any {
            trim_unused_heap();
        }
        applied_any
    }

    fn build_overlay_file(
        &self,
        fingerprint: VaultFingerprint,
        tuned_after_tokens: u64,
    ) -> OverlayFile {
        let mut entries = Vec::new();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            for (proj, suffix) in [
                (&layer.query, "attn_q.weight"),
                (&layer.key, "attn_k.weight"),
                (&layer.value, "attn_v.weight"),
                (&layer.attention_output, "attn_output.weight"),
            ] {
                if let Some(e) = proj.to_overlay_entry(&format!("blk.{layer_idx}.{suffix}")) {
                    entries.push(e);
                }
            }
            match &layer.ffn {
                LayerFfn::Dense { gate, up, down } => {
                    for (proj, suffix) in [
                        (gate, "ffn_gate.weight"),
                        (up, "ffn_up.weight"),
                        (down, "ffn_down.weight"),
                    ] {
                        if let Some(e) =
                            proj.to_overlay_entry(&format!("blk.{layer_idx}.{suffix}"))
                        {
                            entries.push(e);
                        }
                    }
                }
                LayerFfn::Moe { gate, up, down } => {
                    for (proj, suffix) in [
                        (gate, "ffn_gate_exps.weight"),
                        (up, "ffn_up_exps.weight"),
                        (down, "ffn_down_exps.weight"),
                    ] {
                        if let Some(e) =
                            proj.to_overlay_entry(&format!("blk.{layer_idx}.{suffix}"))
                        {
                            entries.push(e);
                        }
                    }
                }
            }
        }
        OverlayFile {
            fingerprint,
            tuned_after_tokens,
            entries,
        }
    }

    fn heal_spiked_regions(&mut self) {
        let before_bytes = self.memory.weights_allocated_bytes;
        let Some(at) = self.autotune.as_mut() else {
            return;
        };
        let spike_ratio = at.config.policy.heal_spike_ratio;
        let mut any_healed = false;

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            // 1. Dense attention projections
            for (proj, suffix, domain) in [
                (&mut layer.query, "attn_q.weight", InputDomain::AttnNorm),
                (&mut layer.key, "attn_k.weight", InputDomain::AttnNorm),
                (&mut layer.value, "attn_v.weight", InputDomain::AttnNorm),
                (
                    &mut layer.attention_output,
                    "attn_output.weight",
                    InputDomain::AttnOut,
                ),
            ] {
                if heal_dense_if_spiked(
                    proj,
                    layer_idx,
                    suffix,
                    domain,
                    spike_ratio,
                    &at.telemetry,
                    &at.vault,
                ) {
                    any_healed = true;
                }
            }

            // 2. Dense or MoE FFN projections
            match &mut layer.ffn {
                LayerFfn::Dense { gate, up, down } => {
                    for (proj, suffix, domain) in [
                        (gate, "ffn_gate.weight", InputDomain::FfnNorm),
                        (up, "ffn_up.weight", InputDomain::FfnNorm),
                        (down, "ffn_down.weight", InputDomain::FfnDown),
                    ] {
                        if heal_dense_if_spiked(
                            proj,
                            layer_idx,
                            suffix,
                            domain,
                            spike_ratio,
                            &at.telemetry,
                            &at.vault,
                        ) {
                            any_healed = true;
                        }
                    }
                }
                LayerFfn::Moe { gate, up, down } => {
                    if gate.has_cold_experts() || up.has_cold_experts() || down.has_cold_experts() {
                        let recent = at.telemetry.recent_expert_hits(layer_idx);
                        if !recent.is_empty() {
                            let recent_f32: Vec<f32> = recent.iter().map(|&h| h as f32).collect();
                            let median = median_f32(&recent_f32).max(1.0);
                            let threshold = spike_ratio * median;
                            let to_heal: Vec<usize> = recent
                                .iter()
                                .enumerate()
                                .filter_map(|(e, &hits)| {
                                    (hits > 0 && (hits as f32) >= threshold).then_some(e)
                                })
                                .collect();
                            if !to_heal.is_empty() {
                                for (proj, suffix) in [
                                    (gate, "ffn_gate_exps.weight"),
                                    (up, "ffn_up_exps.weight"),
                                    (down, "ffn_down_exps.weight"),
                                ] {
                                    let tensor_name = format!("blk.{layer_idx}.{suffix}");
                                    if let Ok(n) =
                                        proj.heal_experts(&to_heal, &at.vault, &tensor_name)
                                        && n > 0
                                    {
                                        any_healed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if any_healed {
            at.overlay_dirty = true;
            self.recompute_weight_memory();
            let after_bytes = self.memory.weights_allocated_bytes;
            let delta = after_bytes.saturating_sub(before_bytes).max(4096);
            if let Some(at) = self.autotune.as_mut() {
                at.healed_since_trim_bytes = at.healed_since_trim_bytes.saturating_add(delta);
                if at.healed_since_trim_bytes >= 16 * 1024 * 1024 {
                    trim_unused_heap();
                    at.healed_since_trim_bytes = 0;
                }
            }
        }
    }

    fn run_idle_tune(&mut self) -> Result<bool> {
        let Some(at) = self.autotune.as_mut() else {
            return Ok(false);
        };
        let dense_pct = at.config.policy.effective_dense_percentile();
        let moe_pct = at.config.policy.effective_moe_percentile();
        let mut demoted_any = false;

        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            if dense_pct > 0 {
                for (proj, domain) in [
                    (&mut layer.query, InputDomain::AttnNorm),
                    (&mut layer.key, InputDomain::AttnNorm),
                    (&mut layer.value, InputDomain::AttnNorm),
                    (&mut layer.attention_output, InputDomain::AttnOut),
                ] {
                    if demote_dense_if_eligible(proj, layer_idx, domain, dense_pct, &at.telemetry)? {
                        demoted_any = true;
                    }
                }
            }

            match &mut layer.ffn {
                LayerFfn::Dense { gate, up, down } => {
                    if dense_pct > 0 {
                        for (proj, domain) in [
                            (gate, InputDomain::FfnNorm),
                            (up, InputDomain::FfnNorm),
                            (down, InputDomain::FfnDown),
                        ] {
                            if demote_dense_if_eligible(
                                proj,
                                layer_idx,
                                domain,
                                dense_pct,
                                &at.telemetry,
                            )? {
                                demoted_any = true;
                            }
                        }
                    }
                }
                LayerFfn::Moe { gate, up, down } => {
                    if moe_pct == 0 {
                        continue;
                    }
                    let hits = at.telemetry.expert_hits(layer_idx);
                    if hits.len() >= 2 {
                        let scores: Vec<f64> = hits.iter().map(|&h| h as f64).collect();
                        let cold = select_cold_indices(&scores, moe_pct);
                        if !cold.is_empty() {
                            let ffn_norm_energy =
                                at.telemetry.domain_energy(layer_idx, InputDomain::FfnNorm);
                            for (proj, use_ffn_norm) in
                                [(gate, true), (up, true), (down, false)]
                            {
                                let (w, rows, exps) = proj.dims();
                                if !proj.supports_autotune()
                                    || w == 0
                                    || !w.is_multiple_of(BIT1_BLOCK_COLS)
                                    || rows == 0
                                    || exps != hits.len()
                                {
                                    continue;
                                }
                                let uniform;
                                let energy: &[f64] =
                                    if use_ffn_norm && ffn_norm_energy.len() == w {
                                        ffn_norm_energy
                                    } else {
                                        uniform = vec![1.0f64; w];
                                        &uniform
                                    };
                                if !proj.demote_experts(&cold, energy)?.is_empty() {
                                    demoted_any = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        at.overlay_applied = true;
        if demoted_any {
            at.overlay_dirty = true;
            at.healed_since_trim_bytes = 0;
            trim_unused_heap();
            self.recompute_weight_memory();
        }
        Ok(demoted_any)
    }

    pub fn autotune_stats(&self) -> Option<AutoTuneLiveStats> {
        let at = self.autotune.as_ref()?;
        let mut total_dense_blocks = 0usize;
        let mut cold_dense_blocks = 0usize;
        let mut total_moe_experts = 0usize;
        let mut cold_moe_experts = 0usize;

        let mut count_dense = |proj: &AdaptiveDense| {
            let (width, rows) = proj.dims();
            if width >= 512
                && width.is_multiple_of(BIT1_BLOCK_COLS)
                && rows > 0
                && proj.supports_autotune_or_tuned()
            {
                total_dense_blocks += width / BIT1_BLOCK_COLS;
                cold_dense_blocks += proj.cold_blocks().len();
            }
        };

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            count_dense(&layer.query);
            count_dense(&layer.key);
            count_dense(&layer.value);
            count_dense(&layer.attention_output);
            match &layer.ffn {
                LayerFfn::Dense { gate, up, down } => {
                    count_dense(gate);
                    count_dense(up);
                    count_dense(down);
                }
                LayerFfn::Moe { gate, up, down } => {
                    let expected_experts = at.telemetry.expert_hits(layer_idx).len();
                    let eligible: Vec<&AdaptiveMoe> = [gate, up, down]
                        .into_iter()
                        .filter(|proj| {
                            let (w, rows, exps) = proj.dims();
                            proj.supports_autotune_or_tuned()
                                && w > 0
                                && w.is_multiple_of(BIT1_BLOCK_COLS)
                                && rows > 0
                                && exps >= 2
                                && exps == expected_experts
                        })
                        .collect();
                    if !eligible.is_empty() {
                        total_moe_experts += expected_experts;
                        for e in 0..expected_experts {
                            if eligible.iter().any(|proj| proj.is_expert_cold(e)) {
                                cold_moe_experts += 1;
                            }
                        }
                    }
                }
            }
        }

        Some(AutoTuneLiveStats {
            total_tokens: at.telemetry.total_tokens(),
            cold_dense_blocks,
            total_dense_blocks,
            cold_moe_experts,
            total_moe_experts,
        })
    }

    pub fn tune_now(&mut self, bottom_percentile: u8) -> Result<usize> {
        if !(1..=90).contains(&bottom_percentile) {
            return Err(invalid(format!(
                "bottom_percentile must be in 1..=90, got {bottom_percentile}"
            )));
        }
        self.tune_now_split(bottom_percentile, bottom_percentile)
    }

    pub fn tune_now_split(&mut self, dense_percentile: u8, moe_percentile: u8) -> Result<usize> {
        if dense_percentile > 90
            || moe_percentile > 90
            || (dense_percentile == 0 && moe_percentile == 0)
        {
            return Err(invalid(format!(
                "dense_percentile ({dense_percentile}) and moe_percentile ({moe_percentile}) must be in 0..=90 with at least one >= 1"
            )));
        }
        let Some(at) = self.autotune.as_mut() else {
            return Err(invalid("auto-tune is not enabled on this CpuBackend"));
        };

        let mut newly_demoted = 0usize;
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            if dense_percentile > 0 {
                for (proj, domain) in [
                    (&mut layer.query, InputDomain::AttnNorm),
                    (&mut layer.key, InputDomain::AttnNorm),
                    (&mut layer.value, InputDomain::AttnNorm),
                    (&mut layer.attention_output, InputDomain::AttnOut),
                ] {
                    newly_demoted += demote_dense_additional(
                        proj,
                        layer_idx,
                        domain,
                        dense_percentile,
                        &at.telemetry,
                    )?;
                }
            }

            match &mut layer.ffn {
                LayerFfn::Dense { gate, up, down } => {
                    if dense_percentile > 0 {
                        for (proj, domain) in [
                            (gate, InputDomain::FfnNorm),
                            (up, InputDomain::FfnNorm),
                            (down, InputDomain::FfnDown),
                        ] {
                            newly_demoted += demote_dense_additional(
                                proj,
                                layer_idx,
                                domain,
                                dense_percentile,
                                &at.telemetry,
                            )?;
                        }
                    }
                }
                LayerFfn::Moe { gate, up, down } => {
                    if moe_percentile == 0 {
                        continue;
                    }
                    let hits = at.telemetry.expert_hits(layer_idx);
                    if hits.len() >= 2 {
                        let scores: Vec<f64> = hits.iter().map(|&h| h as f64).collect();
                        let target_cold = select_cold_indices(&scores, moe_percentile);
                        if !target_cold.is_empty() {
                            let ffn_norm_energy =
                                at.telemetry.domain_energy(layer_idx, InputDomain::FfnNorm);
                            let mut layer_newly_demoted = vec![false; hits.len()];
                            for (proj, use_ffn_norm) in
                                [(gate, true), (up, true), (down, false)]
                            {
                                let (w, rows, exps) = proj.dims();
                                if !proj.supports_autotune_or_tuned()
                                    || w == 0
                                    || !w.is_multiple_of(BIT1_BLOCK_COLS)
                                    || rows == 0
                                    || exps != hits.len()
                                {
                                    continue;
                                }
                                let uniform;
                                let energy: &[f64] =
                                    if use_ffn_norm && ffn_norm_energy.len() == w {
                                        ffn_norm_energy
                                    } else {
                                        uniform = vec![1.0f64; w];
                                        &uniform
                                    };
                                for e in proj.demote_additional_experts(&target_cold, energy)? {
                                    layer_newly_demoted[e] = true;
                                }
                            }
                            newly_demoted +=
                                layer_newly_demoted.into_iter().filter(|&v| v).count();
                        }
                    }
                }
            }
        }

        at.overlay_applied = true;
        let save_info = if newly_demoted > 0 {
            at.overlay_dirty = true;
            Some((
                at.fingerprint,
                at.telemetry.total_tokens(),
                at.sidecars.overlay.clone(),
            ))
        } else {
            None
        };

        if let Some((fingerprint, tuned_after_tokens, overlay_path)) = save_info {
            let overlay = self.build_overlay_file(fingerprint, tuned_after_tokens);
            let saved = overlay.save_atomic(&overlay_path).is_ok();
            drop(overlay);
            if let Some(at) = self.autotune.as_mut() {
                if saved {
                    at.overlay_dirty = false;
                }
                at.healed_since_trim_bytes = 0;
            }
            trim_unused_heap();
            self.recompute_weight_memory();
        }

        Ok(newly_demoted)
    }

    pub fn reset_to_vault_in_place(&mut self) -> Result<usize> {
        let Some(at) = self.autotune.as_mut() else {
            return Err(invalid("auto-tune is not enabled on this CpuBackend"));
        };

        let mut healed = 0usize;
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            for (proj, suffix) in [
                (&mut layer.query, "attn_q.weight"),
                (&mut layer.key, "attn_k.weight"),
                (&mut layer.value, "attn_v.weight"),
                (&mut layer.attention_output, "attn_output.weight"),
            ] {
                healed += proj.heal_all(&at.vault, &format!("blk.{layer_idx}.{suffix}"))?;
            }

            match &mut layer.ffn {
                LayerFfn::Dense { gate, up, down } => {
                    for (proj, suffix) in [
                        (gate, "ffn_gate.weight"),
                        (up, "ffn_up.weight"),
                        (down, "ffn_down.weight"),
                    ] {
                        healed += proj.heal_all(&at.vault, &format!("blk.{layer_idx}.{suffix}"))?;
                    }
                }
                LayerFfn::Moe { gate, up, down } => {
                    let mut layer_healed = std::collections::BTreeSet::new();
                    for (proj, suffix) in [
                        (gate, "ffn_gate_exps.weight"),
                        (up, "ffn_up_exps.weight"),
                        (down, "ffn_down_exps.weight"),
                    ] {
                        for e in proj.heal_all(&at.vault, &format!("blk.{layer_idx}.{suffix}"))? {
                            layer_healed.insert(e);
                        }
                    }
                    healed += layer_healed.len();
                }
            }
        }

        let _ = std::fs::remove_file(&at.sidecars.overlay);
        at.overlay_applied = false;
        at.overlay_dirty = false;
        at.healed_since_trim_bytes = 0;
        trim_unused_heap();
        self.recompute_weight_memory();
        Ok(healed)
    }

    pub fn logits(&self) -> Result<&[f32]> {
        if !self.logits_valid {
            return Err(Error::Backend(
                "Rust CPU: no valid logits; evaluate first".into(),
            ));
        }
        Ok(&self.logits)
    }

    pub fn begin_transaction(&mut self) -> Result<Transaction> {
        self.logits()?;
        if self.transaction.is_some() {
            return Err(invalid("nested transactions are not supported"));
        }
        self.transaction_serial = self
            .transaction_serial
            .checked_add(1)
            .ok_or_else(|| invalid("transaction serial exhausted"))?;
        self.workspace.saved_logits.copy_from_slice(&self.logits);
        self.transaction = Some((self.transaction_serial, self.position, self.rope_delta));
        Ok(Transaction {
            owner: Arc::clone(&self.owner),
            serial: self.transaction_serial,
        })
    }

    fn transaction_state(&self, transaction: &Transaction) -> Result<(usize, i32)> {
        match self.transaction {
            Some((serial, position, rope_delta))
                if Arc::ptr_eq(&transaction.owner, &self.owner)
                    && serial == transaction.serial
                    && position <= self.position =>
            {
                Ok((position, rope_delta))
            }
            _ => Err(invalid("stale or foreign transaction")),
        }
    }

    pub fn commit_transaction(&mut self, transaction: Transaction) -> Result<()> {
        self.transaction_state(&transaction)?;
        self.logits()?;
        self.transaction = None;
        Ok(())
    }

    pub fn rollback_transaction(&mut self, transaction: Transaction) -> Result<()> {
        let (position, rope_delta) = self.transaction_state(&transaction)?;
        self.position = position;
        self.rope_delta = rope_delta;
        self.history.truncate(position);
        self.logits.copy_from_slice(&self.workspace.saved_logits);
        self.logits_valid = true;
        self.transaction = None;
        self.failed = false;
        Ok(())
    }

    fn validate_evaluation(&self, tokens: &[i32], position: u32) -> Result<()> {
        if self.failed {
            return Err(Error::Backend(
                "Rust CPU: failed evaluation; reset or rollback required".into(),
            ));
        }
        if tokens.is_empty()
            || tokens.len() > self.info.batch_tokens as usize
            || position as usize != self.position
            || self
                .position
                .checked_add(tokens.len())
                .is_none_or(|end| end > self.info.context_tokens as usize)
            || tokens
                .iter()
                .any(|&token| token < 0 || token as u32 >= self.info.vocab_tokens)
        {
            return Err(invalid(
                "invalid tokens, batch size, position, or context capacity",
            ));
        }
        Ok(())
    }

    /// Commits only the greedy-matching draft prefix. Rejected KV rows remain
    /// allocated but are made unreachable by truncating the active position.
    pub fn verify_draft(&mut self, draft: &[i32]) -> Result<usize> {
        self.validate_evaluation(draft, self.position as u32)?;
        if draft.len() > self.options.speculative_window as usize {
            return Err(invalid("draft exceeds configured speculative window"));
        }
        let first = self.sample_greedy()?;
        let transaction = self.begin_transaction()?;
        let start = self.position;
        let pool = Arc::clone(&self.pool);
        self.logits_valid = false;
        if let Err(error) = pool.install(|| self.forward(draft, true)) {
            self.rollback_transaction(transaction)?;
            return Err(error);
        }
        let mut accepted = 0;
        let mut predicted = first;
        for (index, &token) in draft.iter().enumerate() {
            if token != predicted {
                break;
            }
            accepted += 1;
            let mut best = 0;
            for row in 1..self.logits.len() {
                if self.workspace.verification[row * draft.len() + index]
                    > self.workspace.verification[best * draft.len() + index]
                {
                    best = row;
                }
            }
            predicted = best as i32;
        }
        if accepted == 0 {
            self.rollback_transaction(transaction)?;
        } else {
            self.position = start + accepted;
            self.history.truncate(self.position);
            for (row, value) in self.logits.iter_mut().enumerate() {
                *value = self.workspace.verification[row * draft.len() + accepted - 1];
            }
            self.commit_transaction(transaction)?;
        }
        self.speculation.proposed_tokens += draft.len() as u64;
        self.speculation.accepted_tokens += accepted as u64;
        self.speculation.verification_batches += 1;
        Ok(accepted)
    }

    fn propose(&self, maximum: usize) -> Vec<i32> {
        for length in (1..=4.min(self.history.len())).rev() {
            let suffix = &self.history[self.history.len() - length..];
            for start in (0..self.history.len() - length).rev() {
                if &self.history[start..start + length] == suffix {
                    return self.history[start + length..]
                        .iter()
                        .take(maximum)
                        .copied()
                        .collect();
                }
            }
        }
        Vec::new()
    }
}

impl Backend for CpuBackend {
    fn logits(&self) -> Result<&[f32]> {
        CpuBackend::logits(self)
    }
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        self.tokenizer
            .as_ref()
            .map_err(|error| invalid(format!("text unavailable: {error}")))?
            .tokenize(text)
    }
    fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        self.tokenizer
            .as_ref()
            .map_err(|error| invalid(format!("text unavailable: {error}")))?
            .detokenize(tokens)
    }
    fn shared_tokenizer(&self) -> Option<std::sync::Arc<Tokenizer>> {
        self.tokenizer.as_ref().ok().cloned()
    }
    fn reset(&mut self) -> Result<()> {
        self.position = 0;
        self.rope_delta = 0;
        self.logits_valid = false;
        self.history.clear();
        self.transaction = None;
        self.speculation = SpeculationStats::default();
        self.failed = false;
        // Old cache entries are unreachable: attention only reads up to position.
        Ok(())
    }
    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.validate_evaluation(tokens, position)?;
        self.logits_valid = false;
        let pool = Arc::clone(&self.pool);
        let result = pool.install(|| {
            if self.options.sequential_prefill {
                for token in tokens.chunks(1) {
                    self.forward(token, false)?;
                }
            } else {
                self.forward(tokens, false)?;
            }
            Ok(())
        });
        if result.is_err() {
            self.logits_valid = false;
            self.failed = true;
        }
        result
    }
    fn embedding_dim(&self) -> Option<usize> {
        Some(self.width)
    }
    fn evaluate_embeddings(&mut self, embeddings: &[f32], position: u32) -> Result<()> {
        if self.failed {
            return Err(Error::Backend(
                "Rust CPU: failed evaluation; reset or rollback required".into(),
            ));
        }
        if embeddings.is_empty() || !embeddings.len().is_multiple_of(self.width) {
            return Err(invalid(
                "embeddings length must be a positive multiple of hidden width",
            ));
        }
        let count = embeddings.len() / self.width;
        if count > self.info.batch_tokens as usize
            || position as usize != self.position
            || self
                .position
                .checked_add(count)
                .is_none_or(|end| end > self.info.context_tokens as usize)
        {
            return Err(invalid(
                "invalid embedding batch size, position, or context capacity",
            ));
        }
        self.logits_valid = false;
        let pool = Arc::clone(&self.pool);
        let width = self.width;
        let result = pool.install(|| {
            if self.options.sequential_prefill {
                for row in embeddings.chunks_exact(width) {
                    self.forward_embeddings(row, true)?;
                }
            } else {
                self.forward_embeddings(embeddings, true)?;
            }
            Ok(())
        });
        if result.is_err() {
            self.logits_valid = false;
            self.failed = true;
        }
        result
    }
    fn evaluate_vision_embeddings(
        &mut self,
        slice: VisionChunkSlice<'_>,
        position: u32,
    ) -> Result<()> {
        if self.failed {
            return Err(Error::Backend(
                "Rust CPU: failed evaluation; reset or rollback required".into(),
            ));
        }
        if slice.embeddings.is_empty() || !slice.embeddings.len().is_multiple_of(self.width) {
            return Err(invalid(
                "embeddings length must be a positive multiple of hidden width",
            ));
        }
        let count = slice.embeddings.len() / self.width;
        if count > self.info.batch_tokens as usize
            || position as usize != self.position
            || self
                .position
                .checked_add(count)
                .is_none_or(|end| end > self.info.context_tokens as usize)
        {
            return Err(invalid(
                "invalid embedding batch size, position, or context capacity",
            ));
        }
        let is_spatial = slice.grid_w > 0 || slice.grid_h > 0;
        if is_spatial && slice.grid_w.checked_mul(slice.grid_h) != Some(slice.total_tokens) {
            return Err(invalid("vision grid dimensions do not match total_tokens"));
        }
        if slice
            .token_offset
            .checked_add(count)
            .is_none_or(|end| end > slice.total_tokens)
            || (is_spatial && (position as usize) < slice.token_offset)
        {
            return Err(invalid("vision chunk token_offset out of range"));
        }
        let expected_ds = slice.total_tokens.checked_mul(self.width);
        if !slice
            .deepstack
            .iter()
            .all(|ds| expected_ds == Some(ds.len()))
        {
            return Err(invalid("vision deepstack tensor length mismatch"));
        }
        self.logits_valid = false;
        let pool = Arc::clone(&self.pool);
        let width = self.width;
        let result = pool.install(|| {
            if self.options.sequential_prefill {
                for (row_idx, row) in slice.embeddings.chunks_exact(width).enumerate() {
                    let row_slice = VisionChunkSlice {
                        embeddings: row,
                        grid_w: slice.grid_w,
                        grid_h: slice.grid_h,
                        token_offset: slice.token_offset + row_idx,
                        total_tokens: slice.total_tokens,
                        deepstack: slice.deepstack,
                    };
                    self.forward_embeddings_vision(row_slice, true)?;
                }
            } else {
                self.forward_embeddings_vision(slice, true)?;
            }
            Ok(())
        });
        if result.is_err() {
            self.logits_valid = false;
            self.failed = true;
        } else if self.mrope_sections.is_some()
            && slice.grid_w > 0
            && slice.grid_h > 0
            && slice.grid_w.checked_mul(slice.grid_h) == Some(slice.total_tokens)
            && slice.token_offset + count == slice.total_tokens
        {
            self.rope_delta +=
                (slice.grid_h.max(slice.grid_w) as i32) - (slice.total_tokens as i32);
        }
        result
    }
    fn sample_greedy(&mut self) -> Result<i32> {
        let logits = self.logits()?;
        let mut best = 0;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        Ok(best as i32)
    }
    fn is_eog(&self, token: i32) -> bool {
        self.eog.contains(&token)
    }
    fn embed(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        if tokens.is_empty()
            || tokens.len() > self.info.context_tokens as usize
            || tokens
                .iter()
                .any(|&token| token < 0 || token as u32 >= self.info.vocab_tokens)
        {
            return Err(invalid(
                "empty tokens, invalid token ID, or input exceeds context",
            ));
        }
        self.reset()?;
        let chunk_size = if self.options.sequential_prefill {
            1
        } else {
            (self.info.batch_tokens as usize).max(1)
        };
        let pool = Arc::clone(&self.pool);
        let mut last_chunk_len = 1usize;
        let run = pool.install(|| -> Result<()> {
            for chunk in tokens.chunks(chunk_size) {
                self.forward_inner(chunk, false, false)?;
                last_chunk_len = chunk.len();
            }
            Ok(())
        });
        if let Err(err) = run {
            self.logits_valid = false;
            self.failed = true;
            return Err(err);
        }
        let start = (last_chunk_len - 1) * self.width;
        let mut out = self.workspace.normalized[start..start + self.width].to_vec();
        crate::backend::l2_normalize(&mut out);
        self.reset()?;
        Ok(out)
    }
    fn memory_usage(&self) -> Option<MemoryUsage> {
        let mut memory = self.memory.clone();
        memory.kv_live_bytes = self.position as u64
            * self.kv_heads as u64
            * self.head_dim as u64
            * self.layers.len() as u64
            * 8;
        memory.prefix_allocated_bytes = self.prefix.as_ref().map_or(0, Prefix::allocated_bytes);
        Some(memory)
    }
    fn restore_prefix(&mut self, prompt: &[i32]) -> Result<usize> {
        if self.position != 0 || self.logits_valid || self.transaction.is_some() {
            return Err(invalid("prefix restoration requires a reset backend"));
        }
        let Some(prefix) = self
            .prefix
            .as_ref()
            .filter(|prefix| prompt.starts_with(&prefix.tokens))
        else {
            return Ok(0);
        };
        let width = self.kv_heads * self.head_dim * prefix.tokens.len();
        for ((layer, keys), values) in self.layers.iter_mut().zip(&prefix.keys).zip(&prefix.values)
        {
            layer.keys[..width].copy_from_slice(keys);
            layer.values[..width].copy_from_slice(values);
        }
        self.position = prefix.tokens.len();
        self.rope_delta = prefix.rope_delta;
        self.history.extend_from_slice(&prefix.tokens);
        self.logits.copy_from_slice(&prefix.logits);
        self.logits_valid = true;
        Ok(self.position)
    }
    fn store_prefix(&mut self, prompt: &[i32]) -> Result<()> {
        if self.memory.prefix_capacity_bytes == 0 {
            return Ok(());
        }
        if self.transaction.is_some() || self.history != prompt || !self.logits_valid {
            return Err(invalid(
                "prefix snapshot requires exactly the evaluated prompt",
            ));
        }
        let width = self.kv_heads * self.head_dim * prompt.len();
        let required = (width as u64 * self.layers.len() as u64 * 2
            + self.logits.len() as u64
            + prompt.len() as u64)
            * 4;
        if required > self.memory.prefix_capacity_bytes
            || self
                .prefix
                .as_ref()
                .is_some_and(|prefix| prefix.tokens == prompt)
        {
            return Ok(());
        }
        // Evict before allocating the replacement so two snapshots cannot exceed the budget.
        self.prefix = None;
        self.prefix = Some(Prefix {
            tokens: prompt.to_vec(),
            logits: self.logits.clone(),
            keys: self
                .layers
                .iter()
                .map(|layer| layer.keys[..width].to_vec())
                .collect(),
            values: self
                .layers
                .iter()
                .map(|layer| layer.values[..width].to_vec())
                .collect(),
            rope_delta: self.rope_delta,
        });
        Ok(())
    }
    fn sample_tokens(&mut self, maximum: usize, mode: GenerationMode) -> Result<Vec<i32>> {
        if maximum == 0 {
            return Err(invalid("sample maximum must be positive"));
        }
        let maximum_draft = maximum
            .saturating_sub(1)
            .min(self.options.speculative_window as usize);
        if maximum_draft == 0 {
            return Ok(vec![self.sample_greedy()?]);
        }
        let mut draft = self.propose(maximum_draft);
        if mode == GenerationMode::UntilEog {
            if let Some(end) = draft.iter().position(|&token| self.is_eog(token)) {
                draft.truncate(end);
            }
        }
        if draft.is_empty() {
            return Ok(vec![self.sample_greedy()?]);
        }
        let accepted = self.verify_draft(&draft)?;
        draft.truncate(accepted);
        draft.push(self.sample_greedy()?);
        Ok(draft)
    }
    fn speculation_stats(&self) -> Option<SpeculationStats> {
        (self.options.speculative_window > 0).then(|| self.speculation.clone())
    }
    fn on_request_complete(&mut self) -> Result<()> {
        let should_idle_tune = match self.autotune.as_ref() {
            Some(at) => {
                at.sink.submit_snapshot(&at.telemetry);
                at.config.auto_tune_on_idle
                    && !at.overlay_applied
                    && at.telemetry.total_tokens() >= at.config.policy.min_tokens
            }
            None => return Ok(()),
        };
        if should_idle_tune {
            self.run_idle_tune()?;
        }
        let save_info = self.autotune.as_ref().and_then(|at| {
            at.overlay_dirty.then(|| {
                (
                    at.fingerprint,
                    at.telemetry.total_tokens(),
                    at.sidecars.overlay.clone(),
                )
            })
        });
        let mut built_overlay = false;
        if let Some((fingerprint, tuned_after_tokens, overlay_path)) = save_info {
            let overlay = self.build_overlay_file(fingerprint, tuned_after_tokens);
            let saved = overlay.save_atomic(&overlay_path).is_ok();
            drop(overlay);
            built_overlay = true;
            if saved
                && let Some(at) = self.autotune.as_mut()
            {
                at.overlay_dirty = false;
            }
        }
        let should_trim = built_overlay
            || self
                .autotune
                .as_ref()
                .is_some_and(|at| at.healed_since_trim_bytes > 0);
        if should_trim {
            trim_unused_heap();
            if let Some(at) = self.autotune.as_mut() {
                at.healed_since_trim_bytes = 0;
            }
        }
        Ok(())
    }
}

impl Drop for CpuBackend {
    fn drop(&mut self) {
        if let Some(at) = &self.autotune {
            let _ = at.sink.flush_sync(&at.telemetry);
        }
    }
}

fn parse_block_tensor(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    let layer = layer_str.parse::<usize>().ok()?;
    Some((layer, suffix))
}

fn median_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn heal_dense_if_spiked(
    proj: &mut AdaptiveDense,
    layer_idx: usize,
    suffix: &str,
    domain: InputDomain,
    spike_ratio: f32,
    telemetry: &TelemetryStore,
    vault: &VaultReader,
) -> bool {
    if proj.cold_blocks().is_empty() {
        return false;
    }
    let (width, _) = proj.dims();
    if width < 512 || !width.is_multiple_of(BIT1_BLOCK_COLS) {
        return false;
    }
    let recent = telemetry.recent_domain_energy(layer_idx, domain);
    if recent.len() != width {
        return false;
    }
    let n_blocks = width / BIT1_BLOCK_COLS;
    let mut block_e = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let start = b * BIT1_BLOCK_COLS;
        let sum: f32 = recent[start..start + BIT1_BLOCK_COLS].iter().sum();
        block_e.push(sum);
    }
    let cold_blocks = proj.cold_blocks();
    let hot_positive: Vec<f32> = (0..n_blocks)
        .filter(|&b| !cold_blocks.contains(&(b as u16)) && block_e[b] > 0.0)
        .map(|b| block_e[b])
        .collect();
    let to_heal: Vec<u16> = if hot_positive.is_empty() {
        cold_blocks
            .iter()
            .copied()
            .filter(|&b| (b as usize) < block_e.len() && block_e[b as usize] > 0.0)
            .collect()
    } else {
        let reference_energy = median_f32(&hot_positive);
        let threshold = spike_ratio * reference_energy;
        cold_blocks
            .iter()
            .copied()
            .filter(|&b| (b as usize) < block_e.len() && block_e[b as usize] >= threshold)
            .collect()
    };
    if to_heal.is_empty() {
        return false;
    }
    let tensor_name = format!("blk.{layer_idx}.{suffix}");
    match proj.heal_blocks(&to_heal, vault, &tensor_name) {
        Ok(n) => n > 0,
        Err(_) => false,
    }
}

fn demote_dense_if_eligible(
    proj: &mut AdaptiveDense,
    layer_idx: usize,
    domain: InputDomain,
    bottom_percentile: u8,
    telemetry: &TelemetryStore,
) -> Result<bool> {
    if !proj.supports_autotune() {
        return Ok(false);
    }
    let (width, rows) = proj.dims();
    if width < 512 || !width.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 {
        return Ok(false);
    }
    let energy = telemetry.domain_energy(layer_idx, domain);
    if energy.len() != width {
        return Ok(false);
    }
    let n_blocks = width / BIT1_BLOCK_COLS;
    let mut block_scores = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let start = b * BIT1_BLOCK_COLS;
        let sum: f64 = energy[start..start + BIT1_BLOCK_COLS].iter().sum();
        block_scores.push(sum);
    }
    let cold_indices = select_cold_indices(&block_scores, bottom_percentile);
    if cold_indices.is_empty() {
        return Ok(false);
    }
    let cold_blocks: Vec<u16> = cold_indices
        .iter()
        .map(|&b| {
            u16::try_from(b)
                .map_err(|_| invalid(format!("block index {b} exceeds u16::MAX")))
        })
        .collect::<Result<Vec<_>>>()?;
    proj.demote_blocks(&cold_blocks, energy)?;
    Ok(true)
}

fn demote_dense_additional(
    proj: &mut AdaptiveDense,
    layer_idx: usize,
    domain: InputDomain,
    bottom_percentile: u8,
    telemetry: &TelemetryStore,
) -> Result<usize> {
    if !proj.supports_autotune_or_tuned() {
        return Ok(0);
    }
    let (width, rows) = proj.dims();
    if width < 512 || !width.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 {
        return Ok(0);
    }
    let energy = telemetry.domain_energy(layer_idx, domain);
    if energy.len() != width {
        return Ok(0);
    }
    let n_blocks = width / BIT1_BLOCK_COLS;
    let mut block_scores = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let start = b * BIT1_BLOCK_COLS;
        let sum: f64 = energy[start..start + BIT1_BLOCK_COLS].iter().sum();
        block_scores.push(sum);
    }
    let cold_indices = select_cold_indices(&block_scores, bottom_percentile);
    if cold_indices.is_empty() {
        return Ok(0);
    }
    let cold_blocks: Vec<u16> = cold_indices
        .iter()
        .map(|&b| {
            u16::try_from(b)
                .map_err(|_| invalid(format!("block index {b} exceeds u16::MAX")))
        })
        .collect::<Result<Vec<_>>>()?;
    proj.demote_additional_blocks(&cold_blocks, energy)
}

fn trim_unused_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: glibc `malloc_trim(0)` is thread-safe and returns unused heap pages to the OS.
        unsafe {
            let _ = malloc_trim(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotary_pairs_preserve_norm_and_use_absolute_positions() {
        let mut x = [1.0, 0.0, 0.0, 1.0];
        rotary(&mut x, 4, 2, 100.0, false);
        assert!((x[0] - 2.0f32.cos()).abs() < 1e-6);
        assert!((x[1] - 2.0f32.sin()).abs() < 1e-6);
        assert!((x[2] + 0.2f32.sin()).abs() < 1e-6);
        assert!((x.iter().map(|v| v * v).sum::<f32>() - 2.0).abs() < 1e-6);
    }
    #[test]
    fn grouped_attention_reads_only_causal_positions_and_maps_kv_heads() {
        let query = [0.0; 8];
        let keys = [0.0; 12];
        let values = [
            1.0,
            2.0,
            10.0,
            20.0,
            3.0,
            4.0,
            30.0,
            40.0,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
        ];
        let mut output = [0.0; 8];
        attend(
            &query,
            &keys,
            &values,
            4,
            2,
            2,
            2,
            &mut output,
            &mut [0.0; 3],
        );
        assert_eq!(output, [2.0, 3.0, 2.0, 3.0, 20.0, 30.0, 20.0, 30.0]);
    }
}

#[cfg(test)]
mod mrope_cpu_tests {
    use super::*;
    use crate::backend::VisionChunkSlice;
    use crate::vision::PromptChunk;
    use std::path::PathBuf;

    fn gguf_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    fn synthetic_vlm_gguf(arch: &str, sections: Option<[u32; 4]>, deepstack_layers: u32) -> Vec<u8> {
        let width = 8u32;
        let heads = 1u32;
        let kv_heads = 1u32;
        let layers = 2u32;
        let hidden = 8u32;
        let context = 64u32;
        let vocab = 8u32;
        let qk_norm = arch == "qwen3vl";
        let qkv_bias = arch == "qwen2vl";

        let mut kv_count = 13u64; // arch + 10 u32 + 2 f32
        if sections.is_some() {
            kv_count += 1;
        }
        if deepstack_layers > 0 {
            kv_count += 1;
        }

        let mut tensors: Vec<(String, Vec<u64>)> = vec![
            ("token_embd.weight".into(), vec![width as u64, vocab as u64]),
            ("output_norm.weight".into(), vec![width as u64]),
        ];
        for l in 0..layers {
            tensors.push((format!("blk.{l}.attn_norm.weight"), vec![width as u64]));
            tensors.push((
                format!("blk.{l}.attn_q.weight"),
                vec![width as u64, width as u64],
            ));
            tensors.push((
                format!("blk.{l}.attn_k.weight"),
                vec![width as u64, width as u64],
            ));
            tensors.push((
                format!("blk.{l}.attn_v.weight"),
                vec![width as u64, width as u64],
            ));
            if qkv_bias {
                tensors.push((format!("blk.{l}.attn_q.bias"), vec![width as u64]));
                tensors.push((format!("blk.{l}.attn_k.bias"), vec![width as u64]));
                tensors.push((format!("blk.{l}.attn_v.bias"), vec![width as u64]));
            }
            tensors.push((
                format!("blk.{l}.attn_output.weight"),
                vec![width as u64, width as u64],
            ));
            if qk_norm {
                tensors.push((format!("blk.{l}.attn_q_norm.weight"), vec![width as u64]));
                tensors.push((format!("blk.{l}.attn_k_norm.weight"), vec![width as u64]));
            }
            tensors.push((format!("blk.{l}.ffn_norm.weight"), vec![width as u64]));
            tensors.push((
                format!("blk.{l}.ffn_gate.weight"),
                vec![width as u64, hidden as u64],
            ));
            tensors.push((
                format!("blk.{l}.ffn_up.weight"),
                vec![width as u64, hidden as u64],
            ));
            tensors.push((
                format!("blk.{l}.ffn_down.weight"),
                vec![hidden as u64, width as u64],
            ));
        }

        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&kv_count.to_le_bytes());

        gguf_string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        gguf_string(&mut bytes, arch);

        let ints = [
            (format!("{arch}.embedding_length"), width),
            (format!("{arch}.attention.head_count"), heads),
            (format!("{arch}.attention.head_count_kv"), kv_heads),
            (format!("{arch}.attention.key_length"), width),
            (format!("{arch}.attention.value_length"), width),
            (format!("{arch}.block_count"), layers),
            (format!("{arch}.feed_forward_length"), hidden),
            (format!("{arch}.context_length"), context),
            (format!("{arch}.rope.dimension_count"), width),
            ("tokenizer.ggml.eos_token_id".to_string(), 3u32),
        ];
        for (name, val) in ints {
            gguf_string(&mut bytes, &name);
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        for (name, val) in [
            (format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5f32),
            (format!("{arch}.rope.freq_base"), 10000.0f32),
        ] {
            gguf_string(&mut bytes, &name);
            bytes.extend_from_slice(&6u32.to_le_bytes());
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        if let Some(secs) = sections {
            gguf_string(&mut bytes, &format!("{arch}.rope.dimension_sections"));
            bytes.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
            bytes.extend_from_slice(&4u32.to_le_bytes()); // UINT32
            bytes.extend_from_slice(&(secs.len() as u64).to_le_bytes());
            for s in secs {
                bytes.extend_from_slice(&s.to_le_bytes());
            }
        }
        if deepstack_layers > 0 {
            gguf_string(&mut bytes, &format!("{arch}.n_deepstack_layers"));
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&deepstack_layers.to_le_bytes());
        }

        let mut data = Vec::new();
        for (t_idx, (name, dims)) in tensors.iter().enumerate() {
            while data.len() % 32 != 0 {
                data.push(0);
            }
            gguf_string(&mut bytes, name);
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in dims {
                bytes.extend_from_slice(&dim.to_le_bytes());
            }
            bytes.extend_from_slice(&0u32.to_le_bytes()); // F32
            bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
            let count: u64 = dims.iter().product();
            for index in 0..count {
                let value = if dims.len() == 1 {
                    1.0f32
                } else {
                    let seed = ((t_idx as u64 * 131 + index * 17 + 5) % 29) as f32;
                    (seed - 14.0) / 32.0
                };
                data.extend_from_slice(&value.to_le_bytes());
            }
        }
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        bytes.extend(data);
        bytes
    }

    struct TempGguf(PathBuf);

    impl TempGguf {
        fn new(name: &str, bytes: &[u8]) -> Self {
            let path = std::env::temp_dir().join(format!(
                "palito-mrope-cpu-{}-{name}.gguf",
                std::process::id()
            ));
            std::fs::write(&path, bytes).expect("write temp gguf");
            Self(path)
        }
    }

    impl Drop for TempGguf {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn test_config(prefill_chunk: u32) -> Config {
        Config {
            context_tokens: 64,
            batch_tokens: 64,
            prefill_chunk,
            threads: 1,
        }
    }

    #[test]
    fn rotary_pair_mrope_3d_matches_1d_on_equal_axes_and_separates_row_col() {
        let head_dim = 16usize;
        let base = 10000.0f32;
        let base_k: Vec<f32> = (0..head_dim).map(|i| (i as f32 + 1.0) * 0.13).collect();
        let base_q: Vec<f32> = (0..head_dim).map(|i| (i as f32 - 5.0) * 0.17).collect();

        for (sections, interleaved) in [([2, 3, 3], false), ([4, 2, 2], true)] {
            // Identity when pos_3d = [s, s, s]
            let mut k_1d = base_k.clone();
            let mut q_1d = base_q.clone();
            rotary_pair_with_factors(&mut k_1d, &mut q_1d, head_dim, 7, base, true, None, 1.0);

            let mut k_3d = base_k.clone();
            let mut q_3d = base_q.clone();
            rotary_pair_mrope_3d(
                &mut k_3d,
                &mut q_3d,
                head_dim,
                [7, 7, 7],
                sections,
                interleaved,
                base,
                true,
                None,
                1.0,
            );
            assert_eq!(k_1d, k_3d, "K must match 1D RoPE bit-for-bit when pos_3d=[s,s,s]");
            assert_eq!(q_1d, q_3d, "Q must match 1D RoPE bit-for-bit when pos_3d=[s,s,s]");

            // Row vs col axis differentiation
            let mut k_row = base_k.clone();
            let mut q_row = base_q.clone();
            rotary_pair_mrope_3d(
                &mut k_row,
                &mut q_row,
                head_dim,
                [4, 4 + 2, 4],
                sections,
                interleaved,
                base,
                true,
                None,
                1.0,
            );
            let mut k_col = base_k.clone();
            let mut q_col = base_q.clone();
            rotary_pair_mrope_3d(
                &mut k_col,
                &mut q_col,
                head_dim,
                [4, 4, 4 + 2],
                sections,
                interleaved,
                base,
                true,
                None,
                1.0,
            );
            assert_ne!(k_row, k_col, "row shift must differ from col shift");
            assert_ne!(q_row, q_col, "row shift must differ from col shift");
            assert_ne!(k_row, k_3d, "row shift must differ from uniform pos");
        }
    }

    #[test]
    fn multichunk_vision_prefill_rope_delta_deepstack_and_reset() {
        for (arch, interleaved) in [("qwen2vl", false), ("qwen3vl", true)] {
            let gguf = synthetic_vlm_gguf(arch, Some([2, 1, 1, 0]), 1);
            let file = TempGguf::new(&format!("multichunk-{arch}"), &gguf);

            let width = 8usize;
            let grid_w = 2usize;
            let grid_h = 3usize;
            let total_tokens = grid_w * grid_h; // 6 tokens
            let embeddings: Vec<f32> = (0..total_tokens * width)
                .map(|i| ((i as f32) * 0.11 - 0.5).sin())
                .collect();
            let deepstack_l0: Vec<f32> = (0..total_tokens * width)
                .map(|i| ((i as f32) * 0.07 + 0.3).cos() * 0.25)
                .collect();

            // Single-chunk evaluation via Executor (prefill_chunk = 64)
            let mut backend_single = CpuBackend::open(&file.0, &test_config(64)).unwrap();
            assert_eq!(backend_single.mrope_sections, Some([2, 1, 1]));
            assert_eq!(backend_single.mrope_interleaved, interleaved);
            assert_eq!(backend_single.rope_delta, 0);

            backend_single.evaluate(&[1, 2], 0).unwrap();
            assert_eq!(backend_single.position, 2);
            assert_eq!(backend_single.rope_delta, 0);

            let full_slice = VisionChunkSlice {
                embeddings: &embeddings,
                grid_w,
                grid_h,
                token_offset: 0,
                total_tokens,
                deepstack: std::slice::from_ref(&deepstack_l0),
            };
            backend_single
                .evaluate_vision_embeddings(full_slice, 2)
                .unwrap();
            assert_eq!(backend_single.position, 8);
            assert_eq!(
                backend_single.rope_delta,
                (grid_h.max(grid_w) as i32) - (total_tokens as i32),
                "expected rope_delta = max(2, 3) - 6 = -3"
            );
            backend_single.evaluate(&[4, 5], 8).unwrap();
            assert_eq!(backend_single.position, 10);
            assert_eq!(backend_single.rope_delta, -3);
            let single_logits = backend_single.logits().unwrap().to_vec();

            // Multi-chunk evaluation (3 sub-chunks of 2 tokens each, prefill_chunk = 2)
            let mut backend_chunked = CpuBackend::open(&file.0, &test_config(2)).unwrap();
            backend_chunked.evaluate(&[1, 2], 0).unwrap();
            let ds_slice = std::slice::from_ref(&deepstack_l0);
            for sub_idx in 0..3 {
                let tok_start = sub_idx * 2;
                let tok_end = tok_start + 2;
                let sub = &embeddings[tok_start * width..tok_end * width];
                let slice = VisionChunkSlice {
                    embeddings: sub,
                    grid_w,
                    grid_h,
                    token_offset: tok_start,
                    total_tokens,
                    deepstack: ds_slice,
                };
                backend_chunked
                    .evaluate_vision_embeddings(slice, (2 + tok_start) as u32)
                    .unwrap();
                if sub_idx < 2 {
                    assert_eq!(
                        backend_chunked.rope_delta, 0,
                        "rope_delta must only update on final sub-chunk"
                    );
                } else {
                    assert_eq!(backend_chunked.rope_delta, -3);
                }
            }
            assert_eq!(backend_chunked.position, 8);
            backend_chunked.evaluate(&[4, 5], 8).unwrap();
            let chunked_logits = backend_chunked.logits().unwrap().to_vec();

            assert_eq!(
                single_logits, chunked_logits,
                "multi-chunk prefill_chunk=2 must produce bit-identical logits to single-chunk for {arch}"
            );

            // Verify DeepStack actually affected logits compared to empty deepstack
            let mut backend_no_ds = CpuBackend::open(&file.0, &test_config(64)).unwrap();
            backend_no_ds.evaluate(&[1, 2], 0).unwrap();
            backend_no_ds
                .evaluate_vision_embeddings(
                    VisionChunkSlice {
                        embeddings: &embeddings,
                        grid_w,
                        grid_h,
                        token_offset: 0,
                        total_tokens,
                        deepstack: &[],
                    },
                    2,
                )
                .unwrap();
            backend_no_ds.evaluate(&[4, 5], 8).unwrap();
            assert_ne!(
                single_logits,
                backend_no_ds.logits().unwrap(),
                "DeepStack residual injection must change final logits"
            );

            // Verify reset() clears both rope_delta and position
            backend_single.reset().unwrap();
            assert_eq!(backend_single.position, 0);
            assert_eq!(backend_single.rope_delta, 0);

            // Verify non-spatial PromptChunk::embeddings_1d leaves rope_delta == 0
            let chunk_1d = PromptChunk::embeddings_1d(embeddings.clone(), total_tokens);
            let PromptChunk::Embeddings {
                data,
                count,
                grid_w: gw0,
                grid_h: gh0,
                deepstack: ds0,
            } = chunk_1d
            else {
                panic!("expected Embeddings");
            };
            backend_single
                .evaluate_vision_embeddings(
                    VisionChunkSlice {
                        embeddings: &data,
                        grid_w: gw0,
                        grid_h: gh0,
                        token_offset: 0,
                        total_tokens: count,
                        deepstack: &ds0,
                    },
                    0,
                )
                .unwrap();
            assert_eq!(backend_single.position, total_tokens);
            assert_eq!(backend_single.rope_delta, 0);
        }
    }

    #[test]
    fn sequential_prefill_and_text_only_mrope_identity() {
        let gguf_mrope = synthetic_vlm_gguf("qwen3vl", Some([2, 1, 1, 0]), 1);
        let gguf_1d = synthetic_vlm_gguf("qwen3vl", None, 0);
        let file_mrope = TempGguf::new("seq-mrope", &gguf_mrope);
        let file_1d = TempGguf::new("seq-1d", &gguf_1d);

        // Text-only turn on M-RoPE VLM must match 1D RoPE bit-for-bit
        let mut b_mrope = CpuBackend::open(&file_mrope.0, &test_config(64)).unwrap();
        let mut b_1d = CpuBackend::open(&file_1d.0, &test_config(64)).unwrap();
        b_mrope.evaluate(&[1, 2, 4, 5], 0).unwrap();
        b_1d.evaluate(&[1, 2, 4, 5], 0).unwrap();
        assert_eq!(b_mrope.rope_delta, 0);
        assert_eq!(
            b_mrope.logits().unwrap(),
            b_1d.logits().unwrap(),
            "text-only turn on M-RoPE VLM must match 1D RoPE bit-for-bit"
        );

        // sequential_prefill = true must match batched prefill for spatial + DeepStack
        let width = 8usize;
        let grid_w = 2usize;
        let grid_h = 3usize;
        let total_tokens = grid_w * grid_h;
        let embeddings: Vec<f32> = (0..total_tokens * width)
            .map(|i| ((i as f32) * 0.13 + 0.2).sin())
            .collect();
        let deepstack_l0: Vec<f32> = (0..total_tokens * width)
            .map(|i| ((i as f32) * 0.09 - 0.1).cos() * 0.2)
            .collect();

        let mut batched = CpuBackend::open(&file_mrope.0, &test_config(64)).unwrap();
        let mut seq = CpuBackend::open_with_options(
            &file_mrope.0,
            &test_config(64),
            CpuOptions {
                sequential_prefill: true,
                ..CpuOptions::default()
            },
        )
        .unwrap();

        let slice = VisionChunkSlice {
            embeddings: &embeddings,
            grid_w,
            grid_h,
            token_offset: 0,
            total_tokens,
            deepstack: std::slice::from_ref(&deepstack_l0),
        };
        batched.evaluate(&[1, 2], 0).unwrap();
        batched.evaluate_vision_embeddings(slice, 2).unwrap();
        batched.evaluate(&[4, 5], 8).unwrap();

        seq.evaluate(&[1, 2], 0).unwrap();
        seq.evaluate_vision_embeddings(slice, 2).unwrap();
        seq.evaluate(&[4, 5], 8).unwrap();

        assert_eq!(batched.rope_delta, -3);
        assert_eq!(seq.rope_delta, -3);
        assert_eq!(
            batched.logits().unwrap(),
            seq.logits().unwrap(),
            "sequential_prefill must produce bit-identical logits to batched M-RoPE + DeepStack"
        );
    }

    #[test]
    fn executor_prefill_chunks_and_for_sampling_preserve_mrope_rope_delta_and_deepstack() {
        let gguf = synthetic_vlm_gguf("qwen3vl", Some([2, 1, 1, 0]), 1);
        let file = TempGguf::new("executor-for-sampling", &gguf);

        let width = 8usize;
        let grid_w = 2usize;
        let grid_h = 3usize;
        let total_tokens = grid_w * grid_h;
        let embeddings: Vec<f32> = (0..total_tokens * width)
            .map(|i| ((i as f32) * 0.11 - 0.5).sin())
            .collect();
        let deepstack_l0: Vec<f32> = (0..total_tokens * width)
            .map(|i| ((i as f32) * 0.07 + 0.3).cos() * 0.25)
            .collect();

        // Reference: single-chunk evaluate_vision_embeddings
        let mut ref_backend = CpuBackend::open(&file.0, &test_config(64)).unwrap();
        ref_backend.evaluate(&[1, 2], 0).unwrap();
        ref_backend
            .evaluate_vision_embeddings(
                VisionChunkSlice {
                    embeddings: &embeddings,
                    grid_w,
                    grid_h,
                    token_offset: 0,
                    total_tokens,
                    deepstack: std::slice::from_ref(&deepstack_l0),
                },
                2,
            )
            .unwrap();
        ref_backend.evaluate(&[4, 5], 8).unwrap();
        let ref_logits = ref_backend.logits().unwrap().to_vec();
        assert_eq!(ref_backend.rope_delta, -3);

        // Multi-chunk via evaluate_vision_embeddings_for_sampling (the path used by prefill_chunks)
        let mut sampling_backend = CpuBackend::open(&file.0, &test_config(2)).unwrap();
        sampling_backend.evaluate_for_sampling(&[1, 2], 0).unwrap();
        let ds_slice = std::slice::from_ref(&deepstack_l0);
        for sub_idx in 0..3 {
            let tok_start = sub_idx * 2;
            let tok_end = tok_start + 2;
            let sub = &embeddings[tok_start * width..tok_end * width];
            let slice = VisionChunkSlice {
                embeddings: sub,
                grid_w,
                grid_h,
                token_offset: tok_start,
                total_tokens,
                deepstack: ds_slice,
            };
            sampling_backend
                .evaluate_vision_embeddings_for_sampling(slice, (2 + tok_start) as u32)
                .unwrap();
        }
        assert_eq!(
            sampling_backend.rope_delta, -3,
            "evaluate_vision_embeddings_for_sampling must update rope_delta"
        );
        sampling_backend.evaluate_for_sampling(&[4, 5], 8).unwrap();
        assert_eq!(
            ref_logits,
            sampling_backend.logits().unwrap(),
            "evaluate_vision_embeddings_for_sampling must preserve M-RoPE, rope_delta, and DeepStack"
        );

        // End-to-end Executor::generate_multimodal_streaming via Box<CpuBackend>
        // with prefill_chunk = 2 vs prefill_chunk = 64
        let chunks = vec![
            PromptChunk::Tokens(vec![1, 2]),
            PromptChunk::Embeddings {
                data: embeddings,
                count: total_tokens,
                grid_w,
                grid_h,
                deepstack: vec![deepstack_l0],
            },
            PromptChunk::Tokens(vec![4, 5]),
        ];
        let cfg_single = test_config(64);
        let cfg_chunked = test_config(2);
        let mut exec_single = crate::Executor::new(
            Box::new(CpuBackend::open(&file.0, &cfg_single).unwrap()),
            cfg_single,
        )
        .unwrap();
        let mut exec_chunked = crate::Executor::new(
            Box::new(CpuBackend::open(&file.0, &cfg_chunked).unwrap()),
            cfg_chunked,
        )
        .unwrap();
        let sample_single = exec_single
            .generate_multimodal_streaming(&chunks, 3, GenerationMode::FixedLength, |_| Ok(()))
            .unwrap();
        let sample_chunked = exec_chunked
            .generate_multimodal_streaming(&chunks, 3, GenerationMode::FixedLength, |_| Ok(()))
            .unwrap();
        assert_eq!(
            sample_single.generated_tokens, sample_chunked.generated_tokens,
            "Executor multimodal generation must match between prefill_chunk=64 and prefill_chunk=2"
        );
    }
}
