//! Streaming CUDA + `SlotBackend` execution for `qwen4exp` (`ollama:qwen4`, `36.08 GB` GGUF ->
//! `~21.5 GiB` VRAM by keeping the `160M`-row `per_layer_token_embd.weight` on host as a zero-RAM
//! `Storage::DeferredPacked` `pread` row lookup!).

use super::{ARGMAX_BLOCKS, ATTN_MAX_SPLITS, compile_wave4_functions, tensor_gpu_bytes};
use crate::cuda::{
    Backend, CudaContext, CudaFunction, CudaMatmul, CudaOptions, CudaSlice, CudaStream,
    DeviceTensor, HashMap, KvCacheType, LaunchConfig, PushKernelArg, failure,
    kv::{KvBuffer, KvFormat},
    matvec_grid, result as cuda_result, sys,
};
use crate::reference::state::{State, greedy};
use crate::reference::wave4::qwen4exp::{
    Qwen4Exp, Qwen4ExpParams, Qwen4Ffn, Qwen4GdnBetaAlpha, Qwen4GdnQkvz, Qwen4HcDown, Qwen4Mixer,
    Qwen4MoeExperts,
};
use crate::{
    Config, Error, Result,
    backend::{MemoryUsage, ModelInfo, l2_normalize},
    gguf::{Gguf, Tensor},
    slots::SlotBackend,
    tokenizer::Tokenizer,
    transformer::invalid,
};
use cudarc::driver::PinnedHostSlice;
use std::{path::Path, sync::Arc};

enum DevHcDown {
    Merged(DeviceTensor),
    Split {
        down: DeviceTensor,
        inject: DeviceTensor,
    },
}

struct DevHcMixer {
    norm: CudaSlice<f32>,
    down: DevHcDown,
    up: DeviceTensor,
}

struct DevHcHead {
    norm: CudaSlice<f32>,
    down: DeviceTensor,
    up: DeviceTensor,
}

struct DevPleLayer {
    key: DeviceTensor,
    value: DeviceTensor,
    norm_key: CudaSlice<f32>,
    norm_query: CudaSlice<f32>,
    norm_conv: CudaSlice<f32>,
    conv1d: CudaSlice<f32>,
}

struct DevQsaAttn {
    wq_full: DeviceTensor,
    wk: DeviceTensor,
    wv: DeviceTensor,
    wo: DeviceTensor,
    q_norm: DeviceTensor,
    k_norm: DeviceTensor,
    idx_q_proj: DeviceTensor,
    idx_k_proj: DeviceTensor,
    idx_q_norm: DeviceTensor,
    idx_k_norm: DeviceTensor,
    qsa_idx: usize,
}

enum DevGdnQkvz {
    Merged(DeviceTensor),
    Split { qkv: DeviceTensor, z: DeviceTensor },
}

enum DevGdnBetaAlpha {
    Merged(DeviceTensor),
    Split {
        beta: DeviceTensor,
        alpha: DeviceTensor,
    },
}

struct DevGdn {
    qkvz: DevGdnQkvz,
    beta_alpha: DevGdnBetaAlpha,
    conv1d: CudaSlice<f32>,
    dt_bias: CudaSlice<f32>,
    ssm_a: CudaSlice<f32>,
    ssm_norm: DeviceTensor,
    ssm_out: DeviceTensor,
    gdn_idx: usize,
}

enum DevMixer {
    Qsa(DevQsaAttn),
    Gdn(DevGdn),
}

enum DevMoeExperts {
    FusedGateUp(DeviceTensor),
    Split {
        gate: DeviceTensor,
        up: DeviceTensor,
    },
}

struct DevSharedExpert {
    gate_inp: DeviceTensor,
    gate: DeviceTensor,
    up: DeviceTensor,
    down: DeviceTensor,
}

enum DevFfn {
    Dense {
        gate: DeviceTensor,
        up: DeviceTensor,
        down: DeviceTensor,
    },
    Moe {
        router: DeviceTensor,
        experts: DevMoeExperts,
        down_exps: DeviceTensor,
        shared: Option<DevSharedExpert>,
    },
}

struct DevLayer {
    ple: Option<DevPleLayer>,
    hc_attn: DevHcMixer,
    mixer: DevMixer,
    hc_ffn: DevHcMixer,
    ffn: DevFfn,
}

struct SlotCache {
    keys: Vec<KvBuffer>,
    values: Vec<KvBuffer>,
    idx_k_raw: Vec<CudaSlice<f32>>,
    idx_k_pooled: Vec<CudaSlice<f32>>,
    gdn_conv_hists: Vec<CudaSlice<f32>>,
    gdn_states: Vec<CudaSlice<f32>>,
    ple_conv_hist: Option<CudaSlice<f32>>,
    tok_history: Vec<i32>,
    logits: Vec<f32>,
    sampled_token: Option<i32>,
    state: State,
}

struct Work {
    tokens: CudaSlice<i32>,
    zero_ids: CudaSlice<i32>,
    emb: CudaSlice<f32>,
    res_hc: CudaSlice<f32>,
    hc_xn: CudaSlice<f32>,
    hc_lo_inj: CudaSlice<f32>,
    hc_lo: CudaSlice<f32>,
    hc_inject: CudaSlice<f32>,
    hc_gate: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
    block_out: CudaSlice<f32>,
    ple_emb: CudaSlice<f32>,
    ple_key: CudaSlice<f32>,
    ple_val: CudaSlice<f32>,
    ple_key_n: CudaSlice<f32>,
    ple_query_n: CudaSlice<f32>,
    ple_gated: CudaSlice<f32>,
    ple_norm_c: CudaSlice<f32>,
    gdn_qkvz: CudaSlice<f32>,
    gdn_qkv: CudaSlice<f32>,
    gdn_z: CudaSlice<f32>,
    gdn_ba: CudaSlice<f32>,
    gdn_alpha: CudaSlice<f32>,
    gdn_decay: CudaSlice<f32>,
    gdn_beta: CudaSlice<f32>,
    gdn_out: CudaSlice<f32>,
    qg_full: CudaSlice<f32>,
    q: CudaSlice<f32>,
    q_gate: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    attn_partials: CudaSlice<f32>,
    idx_k_batch: CudaSlice<f32>,
    idx_q_batch: CudaSlice<f32>,
    pool_scores: CudaSlice<f32>,
    sel_indices: CudaSlice<i32>,
    sel_counts: CudaSlice<i32>,
    ffn_gate: CudaSlice<f32>,
    ffn_up: CudaSlice<f32>,
    router_logits: CudaSlice<f32>,
    selected_ids: CudaSlice<i32>,
    selected_weights: CudaSlice<f32>,
    moe_gate_up: CudaSlice<f32>,
    moe_acts: CudaSlice<f32>,
    moe_downs: CudaSlice<f32>,
    shexp_gate: CudaSlice<f32>,
    shexp_out: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    argmax_scores: CudaSlice<f32>,
    argmax_ids: CudaSlice<i32>,
    argmax_out: CudaSlice<i32>,
    dummy_f32: CudaSlice<f32>,
}

struct Qwen4ExpCacheLayer {
    cache: crate::cuda::layer_offload::MoeExpertCache,
    /// Per-matrix VRAM cache buffers: each holds `cache_slots * expert_bytes` bytes.
    mats: Vec<CudaSlice<u8>>,
    /// Byte size of a single expert in each matrix.
    expert_bytes: Vec<usize>,
    /// Host backing for all `n_experts` of this layer (Pinned RAM / Pageable / SSD).
    slab: crate::cuda::layer_offload::OffloadedLayerSlab,
}

struct Qwen4ExpLayerOffload {
    gpu_layers: usize,
    layers: Vec<Qwen4ExpCacheLayer>,
    bounce_host: crate::cuda::layer_offload::HostSlabBacking,
}

impl Qwen4ExpLayerOffload {
    fn new(
        stream: &Arc<CudaStream>,
        gpu_layers: usize,
        slabs: Vec<crate::cuda::layer_offload::OffloadedLayerSlab>,
        n_experts: usize,
        cache_slots: usize,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(slabs.len());
        let mut max_slab = 0usize;
        let mut needs_bounce = false;
        for slab in slabs {
            if matches!(
                slab.backing,
                crate::cuda::layer_offload::HostSlabBacking::Ssd { .. }
            ) {
                needs_bounce = true;
                max_slab = max_slab.max(slab.layout.total_bytes);
            }
            let mut mats = Vec::with_capacity(slab.layout.spans.len());
            let mut expert_bytes = Vec::with_capacity(slab.layout.spans.len());
            for span in &slab.layout.spans {
                let eb = span.len / n_experts.max(1);
                expert_bytes.push(eb);
                mats.push(
                    stream
                        .alloc_zeros::<u8>((eb * cache_slots).max(1))
                        .map_err(failure)?,
                );
            }
            layers.push(Qwen4ExpCacheLayer {
                cache: crate::cuda::layer_offload::MoeExpertCache::new(n_experts, cache_slots),
                mats,
                expert_bytes,
                slab,
            });
        }
        let bounce_host = crate::cuda::layer_offload::HostSlabBacking::alloc_host(
            if needs_bounce { max_slab } else { 0 },
            true,
        );
        Ok(Self {
            gpu_layers,
            layers,
            bounce_host,
        })
    }

    /// Resolves `expert_ids` for one token through the LRU VRAM cache of layer `il`,
    /// streaming ONLY cache-miss experts over PCIe, and returns remapped cache slot IDs.
    fn prepare_token_experts(
        &mut self,
        il: usize,
        expert_ids: &[i32],
        stream: &CudaStream,
    ) -> Result<Vec<i32>> {
        use cudarc::driver::DevicePtr;
        let rel = il - self.gpu_layers;
        let layer = &mut self.layers[rel];
        let (slot_ids, uploads) = layer.cache.resolve_token(expert_ids);
        if !uploads.is_empty() {
            let base_ptr: *const u8 = match &layer.slab.backing {
                crate::cuda::layer_offload::HostSlabBacking::Pinned { ptr, .. } => *ptr,
                crate::cuda::layer_offload::HostSlabBacking::Pageable(v) => v.as_ptr(),
                crate::cuda::layer_offload::HostSlabBacking::Ssd { .. } => {
                    let dst = self
                        .bounce_host
                        .as_mut_slice()
                        .ok_or_else(|| invalid("qwen4exp bounce buffer missing"))?;
                    layer.slab.copy_into_host_buf(dst)?;
                    dst.as_ptr()
                }
            };
            for (eid, slot) in uploads {
                for (mi, span) in layer.slab.layout.spans.iter().enumerate() {
                    let eb = layer.expert_bytes[mi];
                    let src_off = span.offset + eid * eb;
                    let dst_off = slot * eb;
                    let (dst_base, _g) = layer.mats[mi].device_ptr(stream);
                    let src_ptr = unsafe { base_ptr.add(src_off) }.cast::<std::ffi::c_void>();
                    let status = unsafe {
                        sys::cuMemcpyHtoDAsync_v2(
                            dst_base + dst_off as u64,
                            src_ptr,
                            eb,
                            stream.cu_stream(),
                        )
                    };
                    if status != sys::cudaError_enum::CUDA_SUCCESS {
                        return Err(Error::Backend(format!(
                            "qwen4exp expert cache H2D failed: {status:?}"
                        )));
                    }
                }
            }
        }
        Ok(slot_ids)
    }

    fn swap_into_layer(&mut self, il: usize, layer: &mut DevLayer) {
        let rel = il - self.gpu_layers;
        let mats = &mut self.layers[rel].mats;
        match &mut layer.ffn {
            DevFfn::Dense { gate, up, down } => {
                std::mem::swap(&mut gate.bytes, &mut mats[0]);
                std::mem::swap(&mut up.bytes, &mut mats[1]);
                std::mem::swap(&mut down.bytes, &mut mats[2]);
            }
            DevFfn::Moe {
                experts, down_exps, ..
            } => match experts {
                DevMoeExperts::FusedGateUp(gu) => {
                    std::mem::swap(&mut gu.bytes, &mut mats[0]);
                    std::mem::swap(&mut down_exps.bytes, &mut mats[1]);
                }
                DevMoeExperts::Split { gate, up } => {
                    std::mem::swap(&mut gate.bytes, &mut mats[0]);
                    std::mem::swap(&mut up.bytes, &mut mats[1]);
                    std::mem::swap(&mut down_exps.bytes, &mut mats[2]);
                }
            },
        }
    }
}

pub(in crate::cuda) struct Qwen4ExpCuda {
    layer_offload: Option<Qwen4ExpLayerOffload>,
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    info: ModelInfo,
    memory: MemoryUsage,
    tokenizer: Result<Tokenizer>,
    eog: Vec<i32>,
    params: Qwen4ExpParams,
    num_qsa_layers: usize,
    n_pool_max: usize,
    sel_stride: usize,
    matmul: CudaMatmul,
    embedding: DeviceTensor,
    /// Host-resident `Storage::DeferredPacked` 160M-row N-gram PLE table (never uploaded to GPU!).
    ple_table: Option<Tensor>,
    hc_head: DevHcHead,
    output: Option<DeviceTensor>,
    layers: Vec<DevLayer>,
    slots: Vec<SlotCache>,
    active_slot: usize,
    work: Work,
    ple_host_rows: Vec<usize>,
    ple_host_emb: Vec<f32>,
    pinned_tok: PinnedHostSlice<i32>,
    capacity: usize,
}

impl Drop for Qwen4ExpCuda {
    fn drop(&mut self) {
        self.stream.context().record_err(self.stream.synchronize());
    }
}

impl Qwen4ExpCuda {
    pub fn open(path: &Path, config: &Config, options: CudaOptions) -> Result<Self> {
        config.validate()?;
        if options.sparse_kv_tokens.is_some() {
            return Err(invalid("--sparse-kv is not supported for qwen4exp"));
        }
        if options.slots == 0 || options.slots > crate::slots::MAX_SLOTS {
            return Err(invalid(format!(
                "slots must be between 1 and {}",
                crate::slots::MAX_SLOTS
            )));
        }
        if !cfg!(target_os = "linux") || config.context_tokens > 65535 {
            return Err(invalid("Wave-4 CUDA requires Linux and context <= 65535"));
        }

        let gguf = Gguf::open_deferred(path)?;
        let mut model = Qwen4Exp::load(gguf, config, false)?;

        // Compute GPU weight footprint (explicitly EXCLUDING host `ple_table`!)
        let mut weight_bytes_gpu = tensor_gpu_bytes(&model.embedding)
            + (model.hc_head.norm.len() * 4) as u64
            + tensor_gpu_bytes(&model.hc_head.down)
            + tensor_gpu_bytes(&model.hc_head.up)
            + model.output.as_ref().map_or(0, tensor_gpu_bytes);

        let mut num_qsa_layers = 0usize;
        let mut num_gdn_layers = 0usize;
        for l in &model.layers {
            for hc_m in [&l.hc_attn, &l.hc_ffn] {
                weight_bytes_gpu += (hc_m.norm.len() * 4) as u64 + tensor_gpu_bytes(&hc_m.up);
                match &hc_m.down {
                    Qwen4HcDown::Merged(t) => weight_bytes_gpu += tensor_gpu_bytes(t),
                    Qwen4HcDown::Split { down, inject } => {
                        weight_bytes_gpu += tensor_gpu_bytes(down) + tensor_gpu_bytes(inject);
                    }
                }
            }
            if let Some(ple) = &l.ple {
                weight_bytes_gpu += tensor_gpu_bytes(&ple.key)
                    + tensor_gpu_bytes(&ple.value)
                    + ((ple.norm_key.len()
                        + ple.norm_query.len()
                        + ple.norm_conv.len()
                        + ple.conv1d.len())
                        * 4) as u64;
            }
            match &l.mixer {
                Qwen4Mixer::Qsa(q) => {
                    num_qsa_layers += 1;
                    weight_bytes_gpu += tensor_gpu_bytes(&q.wq_full)
                        + tensor_gpu_bytes(&q.wk)
                        + tensor_gpu_bytes(&q.wv)
                        + tensor_gpu_bytes(&q.wo)
                        + tensor_gpu_bytes(&q.q_norm)
                        + tensor_gpu_bytes(&q.k_norm)
                        + tensor_gpu_bytes(&q.idx_q_proj)
                        + tensor_gpu_bytes(&q.idx_k_proj)
                        + tensor_gpu_bytes(&q.idx_q_norm)
                        + tensor_gpu_bytes(&q.idx_k_norm);
                }
                Qwen4Mixer::Gdn(g) => {
                    num_gdn_layers += 1;
                    match &g.qkvz {
                        Qwen4GdnQkvz::Merged(t) => weight_bytes_gpu += tensor_gpu_bytes(t),
                        Qwen4GdnQkvz::Split { qkv, z } => {
                            weight_bytes_gpu += tensor_gpu_bytes(qkv) + tensor_gpu_bytes(z);
                        }
                    }
                    match &g.beta_alpha {
                        Qwen4GdnBetaAlpha::Merged(t) => weight_bytes_gpu += tensor_gpu_bytes(t),
                        Qwen4GdnBetaAlpha::Split { beta, alpha } => {
                            weight_bytes_gpu += tensor_gpu_bytes(beta) + tensor_gpu_bytes(alpha);
                        }
                    }
                    weight_bytes_gpu += ((g.conv1d.len() + g.dt_bias.len() + g.ssm_a.len()) * 4)
                        as u64
                        + tensor_gpu_bytes(&g.ssm_norm)
                        + tensor_gpu_bytes(&g.ssm_out);
                }
            }
            match &l.ffn {
                Qwen4Ffn::Dense { gate, up, down } => {
                    weight_bytes_gpu +=
                        tensor_gpu_bytes(gate) + tensor_gpu_bytes(up) + tensor_gpu_bytes(down);
                }
                Qwen4Ffn::Moe {
                    router,
                    experts,
                    down_exps,
                    shared,
                } => {
                    weight_bytes_gpu += tensor_gpu_bytes(router) + tensor_gpu_bytes(down_exps);
                    match experts {
                        Qwen4MoeExperts::FusedGateUp(gu) => weight_bytes_gpu += tensor_gpu_bytes(gu),
                        Qwen4MoeExperts::Split { gate, up } => {
                            weight_bytes_gpu += tensor_gpu_bytes(gate) + tensor_gpu_bytes(up);
                        }
                    }
                    if let Some(sh) = shared {
                        weight_bytes_gpu += tensor_gpu_bytes(&sh.gate_inp)
                            + tensor_gpu_bytes(&sh.gate)
                            + tensor_gpu_bytes(&sh.up)
                            + tensor_gpu_bytes(&sh.down);
                    }
                }
            }
        }

        crate::cuda::nvrtc::ensure_libraries().map_err(failure)?;
        let cuda = CudaContext::new(options.device).map_err(failure)?;
        let major = cuda
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(failure)?;
        let minor = cuda
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(failure)?;

        let free_budget = match cuda_result::mem_get_info() {
            Ok((free, _total)) => (free as u64).saturating_sub(256 << 20),
            Err(_) => u64::MAX,
        };
        let budget = options.memory_limit_bytes.min(free_budget);

        let p = &model.params;
        let w = p.width;
        let hc_dim = p.hc_dim();
        let q_w = p.q_width();
        let kv_w = p.kv_width();
        let conv_ch = p.gdn_conv_channels();
        let gdn_hist_elems = conv_ch * (p.ssm_conv_kernel - 1);
        let gdn_state_elems = p.v_heads * p.state_dim * p.state_dim;
        let ple_hist_elems = p.ple.as_ref().map_or(0, |ps| hc_dim * ps.conv_hist_cols());
        let ple_emb_dim = p.ple.as_ref().map_or(1, |ps| ps.emb_dim());
        let max_dense_ff = p.n_ff_dense.max(p.n_ff_shexp).max(1);

        let mut context = config.context_tokens as usize;
        let mut capacity = (config.prefill_chunk.min(128) as usize).max(1);

        let can_block_kv = num_qsa_layers > 0 && p.head_dim > 0 && p.head_dim.is_multiple_of(32);
        let block_kv_dim = if can_block_kv { p.head_dim } else { 16 };
        let mut kv_format = if num_qsa_layers == 0 {
            KvFormat::F32
        } else {
            options.kv_cache.resolve(options.matmul, block_kv_dim)
        };

        let calc_slot_bytes = |ctx: usize, fmt: KvFormat| -> u64 {
            let n_pool = if p.kpool > 0 {
                (ctx / p.kpool).max(1)
            } else {
                1
            };
            let qsa_kv_bytes = (num_qsa_layers as u64)
                * 2
                * fmt
                    .bytes_for_elements((ctx * kv_w) as u64)
                    .expect("aligned Qwen4Exp KV elements");
            let idx_per_layer = if p.kpool > 0 {
                (ctx + n_pool) * p.idx_head_dim
            } else {
                0
            };
            let gdn_per_layer = gdn_hist_elems + gdn_state_elems;
            qsa_kv_bytes
                + ((num_qsa_layers * idx_per_layer
                    + num_gdn_layers * gdn_per_layer
                    + ple_hist_elems)
                    * 4) as u64
        };

        let calc_work_bytes = |cap: usize, ctx: usize| -> u64 {
            let n_pool = if p.kpool > 0 {
                (ctx / p.kpool).max(1)
            } else {
                1
            };
            let sel_str = if p.kpool > 0 {
                p.idx_top_k + p.kpool
            } else {
                1
            };
            let mut floats = cap
                * (4 * w
                    + 3 * hc_dim
                    + 2 * p.hc_lr
                    + 2 * p.hc
                    + 2 * max_dense_ff)
                + p.vocab
                + ARGMAX_BLOCKS;
            if p.ple.is_some() {
                floats += cap * (ple_emb_dim + w + 5 * hc_dim);
            }
            if num_gdn_layers > 0 {
                floats += cap * (2 * conv_ch + 3 * p.inner + 5 * p.v_heads);
            }
            if num_qsa_layers > 0 {
                floats += cap
                    * (5 * q_w
                        + 2 * kv_w
                        + (1 + p.idx_heads) * p.idx_head_dim
                        + n_pool
                        + sel_str
                        + 1)
                    + p.heads * ATTN_MAX_SPLITS * (p.head_dim + 2);
            }
            if p.n_expert > 0 {
                floats += cap * (p.n_expert + p.n_expert_used + w + 1)
                    + p.n_expert_used * (3 * p.n_ff_exp + w);
            }
            (floats * 4 + cap * 16 + 8192) as u64
        };

        let mut slot_kv_bytes = calc_slot_bytes(context, kv_format);
        let mut work_bytes_gpu = calc_work_bytes(capacity, context);

        if num_qsa_layers > 0
            && options.kv_cache == KvCacheType::Auto
            && kv_format == KvFormat::F16
            && can_block_kv
            && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes > budget
        {
            let q8_bytes = calc_slot_bytes(context, KvFormat::Q8);
            if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * q8_bytes <= budget {
                kv_format = KvFormat::Q8;
                slot_kv_bytes = q8_bytes;
            } else {
                kv_format = KvFormat::Q4;
                slot_kv_bytes = calc_slot_bytes(context, KvFormat::Q4);
            }
        }

        let mut qwen4_offload_plan: Option<crate::cuda::layer_offload::LayerTierPlan> = None;
        if options.gpu_layers.is_some()
            || weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes > budget
        {
            while capacity > 16
                && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes
                    > budget
            {
                capacity = (capacity / 2).max(16);
                work_bytes_gpu = calc_work_bytes(capacity, context);
            }
            if options.fit_context && options.gpu_layers.is_none() && weight_bytes_gpu < budget {
                while context > 256
                    && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes
                        > budget
                {
                    context = (context / 2).max(256);
                    slot_kv_bytes = calc_slot_bytes(context, kv_format);
                    work_bytes_gpu = calc_work_bytes(capacity, context);
                }
            } else if options.fit_context && context > 16384 {
                context = 16384;
                slot_kv_bytes = calc_slot_bytes(context, kv_format);
                work_bytes_gpu = calc_work_bytes(capacity, context);
            }
            let total_needed = weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes;
            let plan_opt = if options.gpu_layers.is_some() || total_needed > budget {
                let layer_bytes: Vec<u64> = model
                    .layers
                    .iter()
                    .map(|l| match &l.ffn {
                        Qwen4Ffn::Dense { gate, up, down } => {
                            crate::cuda::tensor_packed_bytes(gate)
                                + crate::cuda::tensor_packed_bytes(up)
                                + crate::cuda::tensor_packed_bytes(down)
                        }
                        Qwen4Ffn::Moe {
                            experts, down_exps, ..
                        } => {
                            let exp_b = match experts {
                                Qwen4MoeExperts::FusedGateUp(gu) => {
                                    crate::cuda::tensor_packed_bytes(gu)
                                }
                                Qwen4MoeExperts::Split { gate, up } => {
                                    crate::cuda::tensor_packed_bytes(gate)
                                        + crate::cuda::tensor_packed_bytes(up)
                                }
                            };
                            exp_b + crate::cuda::tensor_packed_bytes(down_exps)
                        }
                    })
                    .collect();
                let total_ffn_b: u64 = layer_bytes.iter().copied().sum();
                let fixed_b = total_needed.saturating_sub(total_ffn_b);
                let vram_for_layers = budget.saturating_sub(fixed_b);
                let ram_avail = crate::cuda::layer_offload::available_host_ram_bytes(4u64 << 30);
                let plan = crate::cuda::layer_offload::plan_layer_tiers(
                    &layer_bytes,
                    vram_for_layers,
                    ram_avail,
                    options.gpu_layers,
                )?;
                if !plan.is_all_gpu() {
                    Some(plan)
                } else {
                    None
                }
            } else {
                None
            };
            if plan_opt.is_none() && total_needed > budget {
                return Err(invalid(format!(
                    "qwen4exp CUDA requires {} bytes (budget {} bytes)",
                    total_needed,
                    budget
                )));
            }
            qwen4_offload_plan = plan_opt;
        }

        model.info.context_tokens = context as u32;
        model.info.batch_tokens = model.info.batch_tokens.min(context as u32);
        model.info.backend = format!(
            "rust-cuda-wave4:device{}:{}",
            options.device,
            cuda.name().map_err(failure)?
        );

        let functions = compile_wave4_functions(
            &cuda,
            major,
            minor,
            options.kernel_cache_dir.as_deref(),
            kv_format,
        )?;
        let stream = cuda.default_stream();
        let mut staging = Vec::new();
        let mut upload = |t: Tensor| DeviceTensor::upload_with_staging(t, &stream, &mut staging);

        let embedding = upload(model.embedding)?;
        let hc_head = DevHcHead {
            norm: stream.clone_htod(&model.hc_head.norm).map_err(failure)?,
            down: upload(model.hc_head.down)?,
            up: upload(model.hc_head.up)?,
        };
        let output = model.output.map(&mut upload).transpose()?;

        let offload_gpu_layers = qwen4_offload_plan
            .as_ref()
            .map_or(model.layers.len(), |pl| pl.gpu_layers);
        let offload_ram_layers = qwen4_offload_plan
            .as_ref()
            .map_or(0, |pl| pl.ram_layers);
        let placeholder_tensor = |t: &crate::gguf::Tensor, stream: &Arc<CudaStream>| -> Result<DeviceTensor> {
            let width = t.dims[0];
            let rows = t.dims.get(1).copied().unwrap_or(1);
            let kind = match &t.storage {
                crate::gguf::Storage::F32(_) => 0i32,
                crate::gguf::Storage::Packed { kind, .. }
                | crate::gguf::Storage::DeferredPacked { kind, .. } => *kind as i32,
            };
            Ok(DeviceTensor {
                bytes: stream.alloc_zeros::<u8>(1).map_err(failure)?,
                kind,
                width: width as i32,
                rows: rows as i32,
                #[cfg(feature = "qtip-research")]
                qtip: None,
            })
        };
        let mut offload_slabs: Vec<crate::cuda::layer_offload::OffloadedLayerSlab> = Vec::new();
        let mut max_mat_sizes: Vec<usize> = Vec::new();

        let mut layers = Vec::with_capacity(model.layers.len());
        let mut qsa_cursor = 0usize;
        let mut gdn_cursor = 0usize;

        for (layer_idx, l) in model.layers.into_iter().enumerate() {
            let mut up_hc = |m: crate::reference::wave4::qwen4exp::Qwen4HcMixer| -> Result<DevHcMixer> {
                let norm = stream.clone_htod(&m.norm).map_err(failure)?;
                let down = match m.down {
                    Qwen4HcDown::Merged(t) => DevHcDown::Merged(upload(t)?),
                    Qwen4HcDown::Split { down, inject } => DevHcDown::Split {
                        down: upload(down)?,
                        inject: upload(inject)?,
                    },
                };
                let up = upload(m.up)?;
                Ok(DevHcMixer { norm, down, up })
            };
            let hc_attn = up_hc(l.hc_attn)?;
            let hc_ffn = up_hc(l.hc_ffn)?;

            let ple = if let Some(pl) = l.ple {
                Some(DevPleLayer {
                    key: upload(pl.key)?,
                    value: upload(pl.value)?,
                    norm_key: stream.clone_htod(&pl.norm_key).map_err(failure)?,
                    norm_query: stream.clone_htod(&pl.norm_query).map_err(failure)?,
                    norm_conv: stream.clone_htod(&pl.norm_conv).map_err(failure)?,
                    conv1d: stream.clone_htod(&pl.conv1d).map_err(failure)?,
                })
            } else {
                None
            };

            let mixer = match l.mixer {
                Qwen4Mixer::Qsa(q) => {
                    let idx = qsa_cursor;
                    qsa_cursor += 1;
                    DevMixer::Qsa(DevQsaAttn {
                        wq_full: upload(q.wq_full)?,
                        wk: upload(q.wk)?,
                        wv: upload(q.wv)?,
                        wo: upload(q.wo)?,
                        q_norm: upload(q.q_norm)?,
                        k_norm: upload(q.k_norm)?,
                        idx_q_proj: upload(q.idx_q_proj)?,
                        idx_k_proj: upload(q.idx_k_proj)?,
                        idx_q_norm: upload(q.idx_q_norm)?,
                        idx_k_norm: upload(q.idx_k_norm)?,
                        qsa_idx: idx,
                    })
                }
                Qwen4Mixer::Gdn(g) => {
                    let idx = gdn_cursor;
                    gdn_cursor += 1;
                    let qkvz = match g.qkvz {
                        Qwen4GdnQkvz::Merged(t) => DevGdnQkvz::Merged(upload(t)?),
                        Qwen4GdnQkvz::Split { qkv, z } => DevGdnQkvz::Split {
                            qkv: upload(qkv)?,
                            z: upload(z)?,
                        },
                    };
                    let beta_alpha = match g.beta_alpha {
                        Qwen4GdnBetaAlpha::Merged(t) => DevGdnBetaAlpha::Merged(upload(t)?),
                        Qwen4GdnBetaAlpha::Split { beta, alpha } => DevGdnBetaAlpha::Split {
                            beta: upload(beta)?,
                            alpha: upload(alpha)?,
                        },
                    };
                    DevMixer::Gdn(DevGdn {
                        qkvz,
                        beta_alpha,
                        conv1d: stream.clone_htod(&g.conv1d).map_err(failure)?,
                        dt_bias: stream.clone_htod(&g.dt_bias).map_err(failure)?,
                        ssm_a: stream.clone_htod(&g.ssm_a).map_err(failure)?,
                        ssm_norm: upload(g.ssm_norm)?,
                        ssm_out: upload(g.ssm_out)?,
                        gdn_idx: idx,
                    })
                }
            };

            let is_offloaded = layer_idx >= offload_gpu_layers;
            let mut pack_ffn_mats = |mats: Vec<crate::gguf::Tensor>| -> Result<()> {
                let rel = layer_idx - offload_gpu_layers;
                if max_mat_sizes.len() < mats.len() {
                    max_mat_sizes.resize(mats.len(), 0);
                }
                for (mi, t) in mats.iter().enumerate() {
                    max_mat_sizes[mi] =
                        max_mat_sizes[mi].max(crate::cuda::tensor_packed_bytes(t) as usize);
                }
                let dims_kinds: Vec<(usize, u32)> = mats
                    .iter()
                    .map(|t| {
                        let kind = match &t.storage {
                            crate::gguf::Storage::F32(_) => 0,
                            crate::gguf::Storage::Packed { kind, .. }
                            | crate::gguf::Storage::DeferredPacked { kind, .. } => *kind,
                        };
                        (crate::cuda::tensor_packed_bytes(t) as usize, kind)
                    })
                    .collect();
                let layout = crate::cuda::layer_offload::build_layer_slab_layout(&dims_kinds, 256);
                let all_deferred = mats
                    .iter()
                    .all(|t| matches!(t.storage, crate::gguf::Storage::DeferredPacked { .. }));
                let slab = if rel >= offload_ram_layers && all_deferred {
                    let sources = mats
                        .into_iter()
                        .map(|t| match t.storage {
                            crate::gguf::Storage::DeferredPacked {
                                file,
                                offset,
                                length,
                                ..
                            } => crate::cuda::layer_offload::SsdMatrixSource {
                                file,
                                file_offset: offset,
                                len: length,
                            },
                            _ => unreachable!(),
                        })
                        .collect();
                    crate::cuda::layer_offload::OffloadedLayerSlab::from_ssd(layout, sources)
                } else {
                    let mut buf = vec![0u8; layout.total_bytes];
                    for (span, t) in layout.spans.iter().zip(mats.into_iter()) {
                        let (_, bytes) = crate::cuda::extract_tensor_bytes(&t)?;
                        buf[span.offset..span.offset + span.len].copy_from_slice(&bytes);
                    }
                    crate::cuda::layer_offload::OffloadedLayerSlab::from_ram_bytes(
                        layout,
                        buf,
                        rel < offload_ram_layers,
                    )
                };
                offload_slabs.push(slab);
                Ok(())
            };
            let ffn = match l.ffn {
                Qwen4Ffn::Dense { gate, up, down } => {
                    if is_offloaded {
                        let gp = placeholder_tensor(&gate, &stream)?;
                        let up_p = placeholder_tensor(&up, &stream)?;
                        let dp = placeholder_tensor(&down, &stream)?;
                        pack_ffn_mats(vec![gate, up, down])?;
                        DevFfn::Dense {
                            gate: gp,
                            up: up_p,
                            down: dp,
                        }
                    } else {
                        DevFfn::Dense {
                            gate: upload(gate)?,
                            up: upload(up)?,
                            down: upload(down)?,
                        }
                    }
                }
                Qwen4Ffn::Moe {
                    router,
                    experts,
                    down_exps,
                    shared,
                } => {
                    let shared = if let Some(sh) = shared {
                        Some(DevSharedExpert {
                            gate_inp: upload(sh.gate_inp)?,
                            gate: upload(sh.gate)?,
                            up: upload(sh.up)?,
                            down: upload(sh.down)?,
                        })
                    } else {
                        None
                    };
                    if is_offloaded {
                        let (experts_dev, mut off_mats) = match experts {
                            Qwen4MoeExperts::FusedGateUp(gu) => {
                                let p = placeholder_tensor(&gu, &stream)?;
                                (DevMoeExperts::FusedGateUp(p), vec![gu])
                            }
                            Qwen4MoeExperts::Split { gate, up } => {
                                let gp = placeholder_tensor(&gate, &stream)?;
                                let up_p = placeholder_tensor(&up, &stream)?;
                                (DevMoeExperts::Split { gate: gp, up: up_p }, vec![gate, up])
                            }
                        };
                        let dp = placeholder_tensor(&down_exps, &stream)?;
                        off_mats.push(down_exps);
                        pack_ffn_mats(off_mats)?;
                        DevFfn::Moe {
                            router: upload(router)?,
                            experts: experts_dev,
                            down_exps: dp,
                            shared,
                        }
                    } else {
                        let experts = match experts {
                            Qwen4MoeExperts::FusedGateUp(gu) => {
                                DevMoeExperts::FusedGateUp(upload(gu)?)
                            }
                            Qwen4MoeExperts::Split { gate, up } => DevMoeExperts::Split {
                                gate: upload(gate)?,
                                up: upload(up)?,
                            },
                        };
                        DevFfn::Moe {
                            router: upload(router)?,
                            experts,
                            down_exps: upload(down_exps)?,
                            shared,
                        }
                    }
                }
            };

            layers.push(DevLayer {
                ple,
                hc_attn,
                mixer,
                hc_ffn,
                ffn,
            });
        }
        drop(staging);

        let alloc_f32 = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(failure);
        let alloc_i32 = |n: usize| stream.alloc_zeros::<i32>(n.max(1)).map_err(failure);

        let n_pool_max = if p.kpool > 0 {
            (context / p.kpool).max(1)
        } else {
            1
        };
        let sel_stride = if p.kpool > 0 {
            p.idx_top_k + p.kpool
        } else {
            1
        };

        let mut slots = Vec::with_capacity(options.slots as usize);
        for _ in 0..options.slots {
            let mut keys = Vec::with_capacity(num_qsa_layers);
            let mut values = Vec::with_capacity(num_qsa_layers);
            let mut idx_k_raw = Vec::with_capacity(num_qsa_layers);
            let mut idx_k_pooled = Vec::with_capacity(num_qsa_layers);
            for _ in 0..num_qsa_layers {
                keys.push(KvBuffer::zeros(&stream, context * kv_w, kv_format)?);
                values.push(KvBuffer::zeros(&stream, context * kv_w, kv_format)?);
                idx_k_raw.push(alloc_f32(if p.kpool > 0 {
                    context * p.idx_head_dim
                } else {
                    1
                })?);
                idx_k_pooled.push(alloc_f32(if p.kpool > 0 {
                    n_pool_max * p.idx_head_dim
                } else {
                    1
                })?);
            }
            let mut gdn_conv_hists = Vec::with_capacity(num_gdn_layers);
            let mut gdn_states = Vec::with_capacity(num_gdn_layers);
            for _ in 0..num_gdn_layers {
                gdn_conv_hists.push(alloc_f32(gdn_hist_elems)?);
                gdn_states.push(alloc_f32(gdn_state_elems)?);
            }
            let ple_conv_hist = if ple_hist_elems > 0 {
                Some(alloc_f32(ple_hist_elems)?)
            } else {
                None
            };
            slots.push(SlotCache {
                keys,
                values,
                idx_k_raw,
                idx_k_pooled,
                gdn_conv_hists,
                gdn_states,
                ple_conv_hist,
                tok_history: Vec::with_capacity(context.min(4096)),
                logits: vec![0.0; p.vocab],
                sampled_token: None,
                state: State::default(),
            });
        }

        let has_moe = p.n_expert > 0;
        let has_ple = p.ple.is_some();
        let work = Work {
            tokens: alloc_i32(capacity)?,
            zero_ids: alloc_i32(capacity.max(p.n_expert_used).max(4))?,
            emb: alloc_f32(capacity * w)?,
            res_hc: alloc_f32(capacity * hc_dim)?,
            hc_xn: alloc_f32(capacity * hc_dim)?,
            hc_lo_inj: alloc_f32(capacity * (p.hc_lr + p.hc))?,
            hc_lo: alloc_f32(capacity * p.hc_lr)?,
            hc_inject: alloc_f32(capacity * p.hc)?,
            hc_gate: alloc_f32(capacity * hc_dim)?,
            mixed: alloc_f32(capacity * w)?,
            block_out: alloc_f32(capacity * w)?,
            ple_emb: alloc_f32(if has_ple { capacity * ple_emb_dim } else { 1 })?,
            ple_key: alloc_f32(if has_ple { capacity * hc_dim } else { 1 })?,
            ple_val: alloc_f32(if has_ple { capacity * w } else { 1 })?,
            ple_key_n: alloc_f32(if has_ple { capacity * hc_dim } else { 1 })?,
            ple_query_n: alloc_f32(if has_ple { capacity * hc_dim } else { 1 })?,
            ple_gated: alloc_f32(if has_ple { capacity * hc_dim } else { 1 })?,
            ple_norm_c: alloc_f32(if has_ple { capacity * hc_dim } else { 1 })?,
            gdn_qkvz: alloc_f32(if num_gdn_layers > 0 {
                capacity * (conv_ch + p.inner)
            } else {
                1
            })?,
            gdn_qkv: alloc_f32(if num_gdn_layers > 0 {
                capacity * conv_ch
            } else {
                1
            })?,
            gdn_z: alloc_f32(if num_gdn_layers > 0 {
                capacity * p.inner
            } else {
                1
            })?,
            gdn_ba: alloc_f32(if num_gdn_layers > 0 {
                capacity * 2 * p.v_heads
            } else {
                1
            })?,
            gdn_alpha: alloc_f32(if num_gdn_layers > 0 {
                capacity * p.v_heads
            } else {
                1
            })?,
            gdn_decay: alloc_f32(if num_gdn_layers > 0 {
                capacity * p.v_heads
            } else {
                1
            })?,
            gdn_beta: alloc_f32(if num_gdn_layers > 0 {
                capacity * p.v_heads
            } else {
                1
            })?,
            gdn_out: alloc_f32(if num_gdn_layers > 0 {
                capacity * p.inner
            } else {
                1
            })?,
            qg_full: alloc_f32(if num_qsa_layers > 0 {
                capacity * 2 * q_w
            } else {
                1
            })?,
            q: alloc_f32(if num_qsa_layers > 0 {
                capacity * q_w
            } else {
                1
            })?,
            q_gate: alloc_f32(if num_qsa_layers > 0 {
                capacity * q_w
            } else {
                1
            })?,
            k: alloc_f32(if num_qsa_layers > 0 {
                capacity * kv_w
            } else {
                1
            })?,
            v: alloc_f32(if num_qsa_layers > 0 {
                capacity * kv_w
            } else {
                1
            })?,
            attended: alloc_f32(if num_qsa_layers > 0 {
                capacity * q_w
            } else {
                1
            })?,
            attn_partials: alloc_f32(if num_qsa_layers > 0 {
                p.heads * ATTN_MAX_SPLITS * (p.head_dim + 2)
            } else {
                1
            })?,
            idx_k_batch: alloc_f32(if num_qsa_layers > 0 && p.kpool > 0 {
                capacity * p.idx_head_dim
            } else {
                1
            })?,
            idx_q_batch: alloc_f32(if num_qsa_layers > 0 && p.kpool > 0 {
                capacity * p.idx_heads * p.idx_head_dim
            } else {
                1
            })?,
            pool_scores: alloc_f32(if num_qsa_layers > 0 && p.kpool > 0 {
                capacity * n_pool_max
            } else {
                1
            })?,
            sel_indices: alloc_i32(if num_qsa_layers > 0 && p.kpool > 0 {
                capacity * sel_stride
            } else {
                1
            })?,
            sel_counts: alloc_i32(if num_qsa_layers > 0 && p.kpool > 0 {
                capacity
            } else {
                1
            })?,
            ffn_gate: alloc_f32(capacity * max_dense_ff)?,
            ffn_up: alloc_f32(capacity * max_dense_ff)?,
            router_logits: alloc_f32(if has_moe { capacity * p.n_expert } else { 1 })?,
            selected_ids: alloc_i32(if has_moe {
                capacity * p.n_expert_used
            } else {
                1
            })?,
            selected_weights: alloc_f32(if has_moe {
                capacity * p.n_expert_used
            } else {
                1
            })?,
            moe_gate_up: alloc_f32(if has_moe {
                p.n_expert_used * 2 * p.n_ff_exp
            } else {
                1
            })?,
            moe_acts: alloc_f32(if has_moe {
                p.n_expert_used * p.n_ff_exp
            } else {
                1
            })?,
            moe_downs: alloc_f32(if has_moe { p.n_expert_used * w } else { 1 })?,
            shexp_gate: alloc_f32(if has_moe { capacity } else { 1 })?,
            shexp_out: alloc_f32(if has_moe { capacity * w } else { 1 })?,
            logits: alloc_f32(p.vocab)?,
            argmax_scores: alloc_f32(ARGMAX_BLOCKS)?,
            argmax_ids: alloc_i32(ARGMAX_BLOCKS)?,
            argmax_out: alloc_i32(1)?,
            dummy_f32: alloc_f32(1)?,
        };

        let ple_n_heads = p.ple.as_ref().map_or(0, |ps| ps.n_heads);
        let pinned_tok = unsafe { cuda.alloc_pinned::<i32>(1) }.map_err(failure)?;
        let gdn_ple_live =
            ((num_gdn_layers * (gdn_hist_elems + gdn_state_elems) + ple_hist_elems) * 4) as u64;
        let kv_allocated_bytes = (options.slots as u64) * slot_kv_bytes;
        let logits_allocated_bytes = (p.vocab * 4) as u64;
        let memory = MemoryUsage {
            allocation_domain: "cuda",
            weights_allocated_bytes: weight_bytes_gpu,
            kv_allocated_bytes,
            kv_live_bytes: gdn_ple_live,
            workspace_allocated_bytes: work_bytes_gpu,
            logits_allocated_bytes,
            token_state_allocated_bytes: (ARGMAX_BLOCKS * 8 + 16) as u64,
            prefix_capacity_bytes: 0,
            prefix_allocated_bytes: 0,
            worker_scratch_bound_bytes: 0,
            numerical_reservation_bytes: weight_bytes_gpu + kv_allocated_bytes + work_bytes_gpu,
        };

        stream.synchronize().map_err(failure)?;
        let layer_offload = if !offload_slabs.is_empty() {
            let n_exp = model.params.n_expert.max(1);
            let cache_slots = (model.params.n_expert_used * 4).clamp(16, n_exp);
            Some(Qwen4ExpLayerOffload::new(
                &stream,
                offload_gpu_layers,
                offload_slabs,
                n_exp,
                cache_slots,
            )?)
        } else {
            None
        };
        Ok(Self {
            layer_offload,
            stream,
            functions,
            info: model.info,
            memory,
            tokenizer: model.tokenizer,
            eog: model.eog,
            params: model.params,
            num_qsa_layers,
            n_pool_max,
            sel_stride,
            matmul: options.matmul,
            embedding,
            ple_table: model.ple_table,
            hc_head,
            output,
            layers,
            slots,
            active_slot: 0,
            work,
            ple_host_rows: vec![0; capacity * ple_n_heads],
            ple_host_emb: vec![0.0; capacity * ple_emb_dim],
            pinned_tok,
            capacity,
        })
    }

    fn reset_slot_state(&mut self, slot: usize) -> Result<()> {
        for h in &mut self.slots[slot].gdn_conv_hists {
            self.stream.memset_zeros(h).map_err(failure)?;
        }
        for s in &mut self.slots[slot].gdn_states {
            self.stream.memset_zeros(s).map_err(failure)?;
        }
        if let Some(ph) = &mut self.slots[slot].ple_conv_hist {
            self.stream.memset_zeros(ph).map_err(failure)?;
        }
        self.slots[slot].tok_history.clear();
        self.slots[slot].state = State::default();
        self.slots[slot].sampled_token = None;
        Ok(())
    }

    fn run_hc_mix_gpu(&mut self, il: usize, is_ffn: bool, count: usize) -> Result<()> {
        let count_i32 = count as i32;
        let w = self.params.width;
        let w_i32 = w as i32;
        let hc = self.params.hc;
        let hc_i32 = hc as i32;
        let hc_lr = self.params.hc_lr;
        let hc_lr_i32 = hc_lr as i32;
        let eps = self.params.epsilon;
        let inv_hc = 1.0f32 / hc as f32;

        {
            let norm_buf = if is_ffn {
                &self.layers[il].hc_ffn.norm
            } else {
                &self.layers[il].hc_attn.norm
            };
            w4_launch!(
                self,
                "w4_hc_grouped_rms_norm",
                (hc as u32, count as u32, 1),
                &self.work.res_hc,
                norm_buf,
                &mut self.work.hc_xn,
                &w_i32,
                &hc_i32,
                &eps
            );
        }

        let down_ref = if is_ffn {
            &self.layers[il].hc_ffn.down
        } else {
            &self.layers[il].hc_attn.down
        };
        match down_ref {
            DevHcDown::Merged(w_di) => {
                w4_project!(
                    self,
                    w_di,
                    &self.work.hc_xn,
                    &mut self.work.hc_lo_inj,
                    count_i32
                );
                let stride_u = (hc_lr + hc) as u32;
                w4_launch!(
                    self,
                    "w4_hc_split_lo_inject",
                    (stride_u.div_ceil(256), count as u32, 1),
                    &self.work.hc_lo_inj,
                    &mut self.work.hc_lo,
                    &mut self.work.hc_inject,
                    &hc_lr_i32,
                    &hc_i32
                );
            }
            DevHcDown::Split { down, inject } => {
                w4_project!(
                    self,
                    down,
                    &self.work.hc_xn,
                    &mut self.work.hc_lo,
                    count_i32
                );
                w4_project!(
                    self,
                    inject,
                    &self.work.hc_xn,
                    &mut self.work.hc_inject,
                    count_i32
                );
                let tot_lo = (count * hc_lr) as i32;
                let tot_inj = (count * hc) as i32;
                w4_launch!(
                    self,
                    "w4_hc_scale_silu",
                    ((tot_lo as u32).div_ceil(256), 1, 1),
                    &mut self.work.hc_lo,
                    &tot_lo,
                    &inv_hc
                );
                w4_launch!(
                    self,
                    "w4_hc_scale_only",
                    ((tot_inj as u32).div_ceil(256), 1, 1),
                    &mut self.work.hc_inject,
                    &tot_inj,
                    &inv_hc
                );
            }
        }

        let up_ref = if is_ffn {
            &self.layers[il].hc_ffn.up
        } else {
            &self.layers[il].hc_attn.up
        };
        w4_project!(
            self,
            up_ref,
            &self.work.hc_lo,
            &mut self.work.hc_gate,
            count_i32
        );
        w4_launch!(
            self,
            "w4_hc_pre_mix",
            ((w as u32).div_ceil(256), count as u32, 1),
            &self.work.hc_xn,
            &self.work.hc_gate,
            &mut self.work.mixed,
            &w_i32,
            &hc_i32
        );
        Ok(())
    }

    fn forward_chunk(&mut self, tokens: &[i32], start_pos: usize) -> Result<()> {
        let count = tokens.len();
        let w = self.params.width;
        let w_i32 = w as i32;
        let slot_idx = self.active_slot;

        self.slots[slot_idx].tok_history.truncate(start_pos);
        self.slots[slot_idx].tok_history.extend_from_slice(tokens);

        // Host O(1) `pread` gather of active 3-gram PLE rows (~8 KB per token!)
        if let (Some(ps), Some(tbl)) = (&self.params.ple, &self.ple_table) {
            let n_rows = count * ps.n_heads;
            ps.hash_rows(
                &self.slots[slot_idx].tok_history,
                start_pos,
                count,
                &mut self.ple_host_rows[..n_rows],
            );
            let emb_elems = count * ps.emb_dim();
            for (idx, &row) in self.ple_host_rows[..n_rows].iter().enumerate() {
                let dst = &mut self.ple_host_emb[idx * ps.head_dim..(idx + 1) * ps.head_dim];
                tbl.row(row, dst);
            }
            if self.ple_host_emb[..emb_elems].iter().any(|v| !v.is_finite()) {
                self.slots[slot_idx].state.failed = true;
                return Err(Error::Backend(
                    "non-finite weights in per_layer_token_embd.weight".into(),
                ));
            }
            if ps.scale != 1.0 {
                for v in &mut self.ple_host_emb[..emb_elems] {
                    *v *= ps.scale;
                }
            }
            self.stream
                .memcpy_htod(
                    &self.ple_host_emb[..emb_elems],
                    &mut self.work.ple_emb.slice_mut(0..emb_elems),
                )
                .map_err(failure)?;
        }

        self.stream
            .memcpy_htod(tokens, &mut self.work.tokens.slice_mut(0..count))
            .map_err(failure)?;

        w4_launch!(
            self,
            "prefill_embedding",
            ((w as u32).div_ceil(256), count as u32, 1),
            &self.embedding.bytes,
            &self.embedding.kind,
            &self.work.tokens,
            &mut self.work.emb,
            &w_i32
        );

        self.forward_chunk_from_emb(count, start_pos)
    }

    fn forward_chunk_embeddings(&mut self, embeddings: &[f32], start_pos: usize) -> Result<()> {
        let w = self.params.width;
        let count = embeddings.len() / w;
        let slot_idx = self.active_slot;
        self.slots[slot_idx].tok_history.truncate(start_pos);
        self.slots[slot_idx]
            .tok_history
            .resize(start_pos + count, 0);
        if let Some(ps) = &self.params.ple {
            let emb_elems = count * ps.emb_dim();
            self.stream
                .memset_zeros(&mut self.work.ple_emb.slice_mut(0..emb_elems))
                .map_err(failure)?;
        }
        self.stream
            .memcpy_htod(embeddings, &mut self.work.emb.slice_mut(0..count * w))
            .map_err(failure)?;
        self.forward_chunk_from_emb(count, start_pos)
    }

    fn forward_chunk_from_emb(&mut self, count: usize, start_pos: usize) -> Result<()> {
        let count_i32 = count as i32;
        let w = self.params.width;
        let w_i32 = w as i32;
        let hc = self.params.hc;
        let hc_i32 = hc as i32;
        let hc_dim = self.params.hc_dim();
        let hc_dim_i32 = hc_dim as i32;
        let eps = self.params.epsilon;
        let slot_idx = self.active_slot;
        let fast = self.matmul.f32_tiled();

        w4_launch!(
            self,
            "w4_hc_init_repeat",
            ((w as u32).div_ceil(256), hc as u32, count as u32),
            &self.work.emb,
            &mut self.work.res_hc,
            &w_i32,
            &hc_i32
        );

        let n_layers = self.params.layers;
        for il in 0..n_layers {
            // Optional PLE block on `ple.layers` (`il == 1`)
            if let (Some(ple_l), Some(ps)) = (&self.layers[il].ple, &self.params.ple) {
                w4_project!(
                    self,
                    &ple_l.key,
                    &self.work.ple_emb,
                    &mut self.work.ple_key,
                    count_i32
                );
                w4_project!(
                    self,
                    &ple_l.value,
                    &self.work.ple_emb,
                    &mut self.work.ple_val,
                    count_i32
                );
                w4_launch!(
                    self,
                    "w4_hc_grouped_rms_norm",
                    (hc as u32, count as u32, 1),
                    &self.work.ple_key,
                    &ple_l.norm_key,
                    &mut self.work.ple_key_n,
                    &w_i32,
                    &hc_i32,
                    &eps
                );
                w4_launch!(
                    self,
                    "w4_hc_grouped_rms_norm",
                    (hc as u32, count as u32, 1),
                    &self.work.res_hc,
                    &ple_l.norm_query,
                    &mut self.work.ple_query_n,
                    &w_i32,
                    &hc_i32,
                    &eps
                );
                w4_launch!(
                    self,
                    "w4_ple_gate_value",
                    (hc as u32, count as u32, 1),
                    &self.work.ple_key_n,
                    &self.work.ple_query_n,
                    &self.work.ple_val,
                    &mut self.work.ple_gated,
                    &w_i32,
                    &hc_i32
                );
                w4_launch!(
                    self,
                    "w4_hc_grouped_rms_norm",
                    (hc as u32, count as u32, 1),
                    &self.work.ple_gated,
                    &ple_l.norm_conv,
                    &mut self.work.ple_norm_c,
                    &w_i32,
                    &hc_i32,
                    &eps
                );

                let kern_i32 = ps.conv_kernel as i32;
                let dil_i32 = ps.ngram_size as i32;
                let conv_w_ref = &self.layers[il].ple.as_ref().unwrap().conv1d;
                let ple_hist = self.slots[slot_idx]
                    .ple_conv_hist
                    .as_mut()
                    .expect("PLE conv_hist allocated");
                let cfg_p = LaunchConfig {
                    grid_dim: ((hc_dim as u32).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args_p = self
                    .stream
                    .launch_builder(&self.functions["w4_ple_dilated_conv_add"]);
                args_p.arg(&mut self.work.res_hc);
                args_p.arg(&self.work.ple_gated);
                args_p.arg(&self.work.ple_norm_c);
                args_p.arg(conv_w_ref);
                args_p.arg(ple_hist);
                args_p.arg(&hc_dim_i32);
                args_p.arg(&kern_i32);
                args_p.arg(&dil_i32);
                args_p.arg(&count_i32);
                unsafe { args_p.launch(cfg_p) }.map_err(failure)?;
            }

            // 1. Token mixer HC pre-mix -> `self.work.mixed` + `self.work.hc_inject`
            self.run_hc_mix_gpu(il, false, count)?;

            match &self.layers[il].mixer {
                DevMixer::Gdn(g) => {
                    let conv_ch = self.params.gdn_conv_channels();
                    let conv_ch_i32 = conv_ch as i32;
                    let inner_i32 = self.params.inner as i32;
                    let k_heads_i32 = self.params.k_heads as i32;
                    let v_heads_i32 = self.params.v_heads as i32;
                    let state_dim_i32 = self.params.state_dim as i32;
                    let kern_i32 = self.params.ssm_conv_kernel as i32;
                    let g_idx = g.gdn_idx;

                    match &g.qkvz {
                        DevGdnQkvz::Merged(wqkvz) => {
                            w4_project!(
                                self,
                                wqkvz,
                                &self.work.mixed,
                                &mut self.work.gdn_qkvz,
                                count_i32
                            );
                            let stride_u = (conv_ch + self.params.inner) as u32;
                            w4_launch!(
                                self,
                                "w4_gdn_unpack_qkvz",
                                (stride_u.div_ceil(256), count as u32, 1),
                                &self.work.gdn_qkvz,
                                &mut self.work.gdn_qkv,
                                &mut self.work.gdn_z,
                                &conv_ch_i32,
                                &inner_i32,
                                &count_i32
                            );
                        }
                        DevGdnQkvz::Split { qkv, z } => {
                            w4_project!(
                                self,
                                qkv,
                                &self.work.mixed,
                                &mut self.work.gdn_qkv,
                                count_i32
                            );
                            w4_project!(
                                self,
                                z,
                                &self.work.mixed,
                                &mut self.work.gdn_z,
                                count_i32
                            );
                        }
                    }

                    match &g.beta_alpha {
                        DevGdnBetaAlpha::Merged(wba) => {
                            w4_project!(
                                self,
                                wba,
                                &self.work.mixed,
                                &mut self.work.gdn_ba,
                                count_i32
                            );
                            w4_launch!(
                                self,
                                "w4_gdn_gates",
                                (count as u32, 1, 1); 64,
                                &self.work.gdn_ba,
                                &self.work.dummy_f32,
                                &1i32,
                                &g.dt_bias,
                                &g.ssm_a,
                                &mut self.work.gdn_decay,
                                &mut self.work.gdn_beta,
                                &v_heads_i32
                            );
                        }
                        DevGdnBetaAlpha::Split { beta, alpha } => {
                            w4_project!(
                                self,
                                beta,
                                &self.work.mixed,
                                &mut self.work.gdn_ba,
                                count_i32
                            );
                            w4_project!(
                                self,
                                alpha,
                                &self.work.mixed,
                                &mut self.work.gdn_alpha,
                                count_i32
                            );
                            w4_launch!(
                                self,
                                "w4_gdn_gates",
                                (count as u32, 1, 1); 64,
                                &self.work.gdn_ba,
                                &self.work.gdn_alpha,
                                &0i32,
                                &g.dt_bias,
                                &g.ssm_a,
                                &mut self.work.gdn_decay,
                                &mut self.work.gdn_beta,
                                &v_heads_i32
                            );
                        }
                    }

                    {
                        let conv_hist = &mut self.slots[slot_idx].gdn_conv_hists[g_idx];
                        let total_heads = (2 * self.params.k_heads + self.params.v_heads) as u32;
                        let cfg_c = LaunchConfig {
                            grid_dim: (total_heads, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args_c =
                            self.stream.launch_builder(&self.functions["w4_gdn_conv_l2"]);
                        args_c.arg(&mut self.work.gdn_qkv);
                        args_c.arg(conv_hist);
                        args_c.arg(&g.conv1d);
                        args_c.arg(&k_heads_i32);
                        args_c.arg(&v_heads_i32);
                        args_c.arg(&state_dim_i32);
                        args_c.arg(&kern_i32);
                        args_c.arg(&count_i32);
                        args_c.arg(&eps);
                        unsafe { args_c.launch(cfg_c) }.map_err(failure)?;
                    }

                    {
                        let gdn_state = &mut self.slots[slot_idx].gdn_states[g_idx];
                        let cfg_u = LaunchConfig {
                            grid_dim: (
                                self.params.v_heads as u32,
                                (self.params.state_dim as u32).div_ceil(16),
                                1,
                            ),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args_u =
                            self.stream.launch_builder(&self.functions["w4_gdn_update"]);
                        args_u.arg(&self.work.gdn_qkv);
                        args_u.arg(&self.work.gdn_decay);
                        args_u.arg(&self.work.gdn_beta);
                        args_u.arg(gdn_state);
                        args_u.arg(&mut self.work.gdn_out);
                        args_u.arg(&k_heads_i32);
                        args_u.arg(&v_heads_i32);
                        args_u.arg(&state_dim_i32);
                        args_u.arg(&count_i32);
                        unsafe { args_u.launch(cfg_u) }.map_err(failure)?;
                    }

                    w4_launch!(
                        self,
                        "w4_gdn_norm_sigmoid_gate",
                        ((self.params.v_heads * count) as u32, 1, 1),
                        &mut self.work.gdn_out,
                        &g.ssm_norm.bytes,
                        &self.work.gdn_z,
                        &state_dim_i32,
                        &eps
                    );

                    w4_project!(
                        self,
                        &g.ssm_out,
                        &self.work.gdn_out,
                        &mut self.work.block_out,
                        count_i32
                    );
                }
                DevMixer::Qsa(qsa) => {
                    let q_w = self.params.q_width();
                    let heads = self.params.heads;
                    let heads_i32 = heads as i32;
                    let kv_heads = self.params.kv_heads;
                    let kv_heads_i32 = kv_heads as i32;
                    let hd = self.params.head_dim;
                    let hd_i32 = hd as i32;
                    let rot_i32 = self.params.rotary_dim as i32;
                    let rope_base = self.params.rope_base;
                    let start_pos_i32 = start_pos as i32;
                    let q_idx = qsa.qsa_idx;
                    let kpool = self.params.kpool;
                    let use_qsa = kpool > 0 && self.params.compress_ratios[il] == kpool;

                    // Update QSA indexer raw keys & newly completed pools
                    let mut need_sparse = false;
                    if use_qsa {
                        let idx_dim = self.params.idx_head_dim;
                        let idx_dim_i32 = idx_dim as i32;
                        let kpool_i32 = kpool as i32;

                        w4_project!(
                            self,
                            &qsa.idx_k_proj,
                            &self.work.mixed,
                            &mut self.work.idx_k_batch,
                            count_i32
                        );

                        {
                            let raw_cache = &mut self.slots[slot_idx].idx_k_raw[q_idx];
                            let cfg_r = LaunchConfig {
                                grid_dim: (count as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            };
                            let mut args_r = self
                                .stream
                                .launch_builder(&self.functions["w4_qsa_store_raw_k"]);
                            args_r.arg(&self.work.idx_k_batch);
                            args_r.arg(raw_cache);
                            args_r.arg(&idx_dim_i32);
                            args_r.arg(&start_pos_i32);
                            unsafe { args_r.launch(cfg_r) }.map_err(failure)?;
                        }

                        // Completed pools before `start_pos`: `start_pos / kpool`;
                        // completed pools after `start_pos + count`: `(start_pos + count) / kpool`!
                        let prev_pools = start_pos / kpool;
                        let cur_pools = (start_pos + count) / kpool;
                        if cur_pools > prev_pools {
                            let new_pools = cur_pools - prev_pools;
                            let first_pool_i32 = prev_pools as i32;
                            let slot = &mut self.slots[slot_idx];
                            let raw_cache = &slot.idx_k_raw[q_idx];
                            let pooled_cache = &mut slot.idx_k_pooled[q_idx];
                            let cfg_b = LaunchConfig {
                                grid_dim: (new_pools as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            };
                            let mut args_b = self
                                .stream
                                .launch_builder(&self.functions["w4_qsa_build_pools"]);
                            args_b.arg(raw_cache);
                            args_b.arg(&qsa.idx_k_norm.bytes);
                            args_b.arg(pooled_cache);
                            args_b.arg(&first_pool_i32);
                            args_b.arg(&kpool_i32);
                            args_b.arg(&idx_dim_i32);
                            args_b.arg(&rot_i32);
                            args_b.arg(&eps);
                            args_b.arg(&rope_base);
                            unsafe { args_b.launch(cfg_b) }.map_err(failure)?;
                        }

                        let max_pools = self.params.idx_top_k / kpool;
                        if cur_pools > max_pools {
                            need_sparse = true;
                            let idx_heads_i32 = self.params.idx_heads as i32;
                            let n_pool_max_i32 = self.n_pool_max as i32;
                            let max_pools_i32 = max_pools as i32;
                            let sel_stride_i32 = self.sel_stride as i32;

                            w4_project!(
                                self,
                                &qsa.idx_q_proj,
                                &self.work.mixed,
                                &mut self.work.idx_q_batch,
                                count_i32
                            );
                            w4_launch!(
                                self,
                                "w4_qsa_prep_q",
                                (self.params.idx_heads as u32, count as u32, 1),
                                &mut self.work.idx_q_batch,
                                &qsa.idx_q_norm.bytes,
                                &start_pos_i32,
                                &idx_heads_i32,
                                &idx_dim_i32,
                                &rot_i32,
                                &eps,
                                &rope_base
                            );

                            {
                                let pooled_cache = &self.slots[slot_idx].idx_k_pooled[q_idx];
                                let cfg_sc = LaunchConfig {
                                    grid_dim: (
                                        (cur_pools as u32).div_ceil(8),
                                        count as u32,
                                        1,
                                    ),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: 0,
                                };
                                let mut args_sc = self
                                    .stream
                                    .launch_builder(&self.functions["w4_qsa_score_pools"]);
                                args_sc.arg(&self.work.idx_q_batch);
                                args_sc.arg(pooled_cache);
                                args_sc.arg(&mut self.work.pool_scores);
                                args_sc.arg(&start_pos_i32);
                                args_sc.arg(&kpool_i32);
                                args_sc.arg(&idx_heads_i32);
                                args_sc.arg(&idx_dim_i32);
                                args_sc.arg(&n_pool_max_i32);
                                unsafe { args_sc.launch(cfg_sc) }.map_err(failure)?;
                            }

                            w4_launch!(
                                self,
                                "w4_qsa_select_tokens",
                                (count as u32, 1, 1),
                                &mut self.work.pool_scores,
                                &mut self.work.sel_indices,
                                &mut self.work.sel_counts,
                                &start_pos_i32,
                                &kpool_i32,
                                &max_pools_i32,
                                &n_pool_max_i32,
                                &sel_stride_i32
                            );
                        }
                    }

                    // Main QG / K / V projections + prep
                    if count == 1
                        && fast
                        && qsa.wq_full.width % 256 == 0
                        && matches!(qsa.wq_full.kind, 8 | 12 | 13 | 14 | 42)
                        && matches!(qsa.wk.kind, 8 | 12 | 13 | 14 | 42)
                        && matches!(qsa.wv.kind, 8 | 12 | 13 | 14 | 42)
                    {
                        let grid = matvec_grid(
                            self.matmul,
                            qsa.wq_full.kind,
                            qsa.wq_full.rows + qsa.wk.rows + qsa.wv.rows,
                            1,
                            qsa.wq_full.width,
                        );
                        w4_launch!(
                            self,
                            "matvec_packed_qkv_rows",
                            grid,
                            &qsa.wq_full.bytes,
                            &qsa.wq_full.kind,
                            &qsa.wq_full.rows,
                            &mut self.work.qg_full,
                            &qsa.wk.bytes,
                            &qsa.wk.kind,
                            &qsa.wk.rows,
                            &mut self.work.k,
                            &qsa.wv.bytes,
                            &qsa.wv.kind,
                            &qsa.wv.rows,
                            &mut self.work.v,
                            &self.work.mixed,
                            &qsa.wq_full.width
                        );
                    } else {
                        w4_project!(
                            self,
                            &qsa.wq_full,
                            &self.work.mixed,
                            &mut self.work.qg_full,
                            count_i32
                        );
                        w4_project!(self, &qsa.wk, &self.work.mixed, &mut self.work.k, count_i32);
                        w4_project!(self, &qsa.wv, &self.work.mixed, &mut self.work.v, count_i32);
                    }

                    {
                        let slot = &mut self.slots[slot_idx];
                        let k_cache = &mut slot.keys[q_idx];
                        let v_cache = &mut slot.values[q_idx];
                        let cfg_d = LaunchConfig {
                            grid_dim: ((heads + kv_heads) as u32, count as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args_d = self
                            .stream
                            .launch_builder(&self.functions["w4_qwen4_dense_prep"]);
                        args_d.arg(&self.work.qg_full);
                        args_d.arg(&self.work.k);
                        args_d.arg(&self.work.v);
                        args_d.arg(&qsa.q_norm.bytes);
                        args_d.arg(&qsa.k_norm.bytes);
                        args_d.arg(&mut self.work.q);
                        args_d.arg(&mut self.work.q_gate);
                        args_d.arg(k_cache);
                        args_d.arg(v_cache);
                        args_d.arg(&start_pos_i32);
                        args_d.arg(&heads_i32);
                        args_d.arg(&kv_heads_i32);
                        args_d.arg(&hd_i32);
                        args_d.arg(&rot_i32);
                        args_d.arg(&eps);
                        args_d.arg(&rope_base);
                        unsafe { args_d.launch(cfg_d) }.map_err(failure)?;
                    }

                    {
                        let k_cache = &self.slots[slot_idx].keys[q_idx];
                        let v_cache = &self.slots[slot_idx].values[q_idx];
                        if need_sparse {
                            let sel_stride_i32 = self.sel_stride as i32;
                            let cfg_i = LaunchConfig {
                                grid_dim: (heads as u32, count as u32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            };
                            let mut args_i = self
                                .stream
                                .launch_builder(&self.functions["w4_qsa_attend_indexed"]);
                            args_i.arg(&self.work.q);
                            args_i.arg(k_cache);
                            args_i.arg(v_cache);
                            args_i.arg(&self.work.sel_indices);
                            args_i.arg(&self.work.sel_counts);
                            args_i.arg(&sel_stride_i32);
                            args_i.arg(&mut self.work.attended);
                            args_i.arg(&heads_i32);
                            args_i.arg(&kv_heads_i32);
                            args_i.arg(&hd_i32);
                            unsafe { args_i.launch(cfg_i) }.map_err(failure)?;
                        } else if count == 1 && start_pos + 1 > 16 {
                            let num_splits = (start_pos + 1).div_ceil(16).clamp(1, ATTN_MAX_SPLITS);
                            let num_splits_i32 = num_splits as i32;
                            let cfg_s = LaunchConfig {
                                grid_dim: (heads as u32, num_splits as u32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            };
                            let mut args_s = self
                                .stream
                                .launch_builder(&self.functions["w4_attend_split_decode"]);
                            args_s.arg(&self.work.q);
                            args_s.arg(k_cache);
                            args_s.arg(v_cache);
                            args_s.arg(&mut self.work.attn_partials);
                            args_s.arg(&heads_i32);
                            args_s.arg(&kv_heads_i32);
                            args_s.arg(&hd_i32);
                            args_s.arg(&start_pos_i32);
                            args_s.arg(&num_splits_i32);
                            unsafe { args_s.launch(cfg_s) }.map_err(failure)?;

                            w4_launch!(
                                self,
                                "w4_attend_combine_decode",
                                (heads as u32, 1, 1),
                                &self.work.attn_partials,
                                &mut self.work.attended,
                                &hd_i32,
                                &num_splits_i32,
                                &0i32
                            );
                        } else {
                            let cfg_b = LaunchConfig {
                                grid_dim: (heads as u32, count as u32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            };
                            let mut args_b = self
                                .stream
                                .launch_builder(&self.functions["w4_nope_attend_batch"]);
                            args_b.arg(&self.work.q);
                            args_b.arg(k_cache);
                            args_b.arg(v_cache);
                            args_b.arg(&mut self.work.attended);
                            args_b.arg(&heads_i32);
                            args_b.arg(&kv_heads_i32);
                            args_b.arg(&hd_i32);
                            args_b.arg(&start_pos_i32);
                            unsafe { args_b.launch(cfg_b) }.map_err(failure)?;
                        }
                    }

                    let tot_q = (count * q_w) as i32;
                    w4_launch!(
                        self,
                        "w4_sigmoid_mul",
                        ((tot_q as u32).div_ceil(256), 1, 1),
                        &mut self.work.attended,
                        &self.work.q_gate,
                        &tot_q
                    );
                    w4_project!(
                        self,
                        &qsa.wo,
                        &self.work.attended,
                        &mut self.work.block_out,
                        count_i32
                    );
                }
            }

            w4_launch!(
                self,
                "w4_hc_post_combine",
                ((w as u32).div_ceil(256), hc as u32, count as u32),
                &mut self.work.res_hc,
                &self.work.block_out,
                &self.work.hc_inject,
                &w_i32,
                &hc_i32
            );

            // 2. FFN HC pre-mix -> `self.work.mixed` + `self.work.hc_inject`
            self.run_hc_mix_gpu(il, true, count)?;

            match &self.layers[il].ffn {
                DevFfn::Dense { gate, up, down } => {
                    let ff_elems = count_i32 * gate.rows;
                    w4_project!(
                        self,
                        gate,
                        &self.work.mixed,
                        &mut self.work.ffn_gate,
                        count_i32
                    );
                    w4_project!(self, up, &self.work.mixed, &mut self.work.ffn_up, count_i32);
                    w4_launch!(
                        self,
                        "w4_swiglu",
                        ((ff_elems as u32).div_ceil(256), 1, 1),
                        &mut self.work.ffn_gate,
                        &self.work.ffn_up,
                        &ff_elems
                    );
                    w4_project!(
                        self,
                        down,
                        &self.work.ffn_gate,
                        &mut self.work.block_out,
                        count_i32
                    );
                }
                DevFfn::Moe {
                    router,
                    experts: _,
                    down_exps: _,
                    shared,
                } => {
                    let n_exp_i32 = self.params.n_expert as i32;
                    let k_used = self.params.n_expert_used;
                    let k_used_i32 = k_used as i32;
                    let n_ff_exp = self.params.n_ff_exp;
                    let n_ff_exp_i32 = n_ff_exp as i32;
                    let w_scale = self.params.expert_weights_scale;
                    let zero_eps = 0.0f32;
                    let moe_kernel = if fast { "w4_matvec_fast" } else { "matvec" };

                    w4_project!(
                        self,
                        router,
                        &self.work.mixed,
                        &mut self.work.router_logits,
                        count_i32
                    );
                    w4_launch!(
                        self,
                        "w4_moe_router_topk",
                        (count as u32, 1, 1); 32,
                        &self.work.router_logits,
                        &self.work.dummy_f32,
                        &0i32,
                        &mut self.work.selected_ids,
                        &mut self.work.selected_weights,
                        &n_exp_i32,
                        &k_used_i32,
                        &1i32,
                        &1i32,
                        &w_scale,
                        &zero_eps
                    );

                    let has_shexp = shared.is_some();
                    if let Some(sh) = shared {
                        if count == 1
                            && fast
                            && sh.gate.kind == sh.up.kind
                            && sh.gate.width == sh.up.width
                            && sh.gate.rows == sh.up.rows
                            && sh.gate.width % 256 == 0
                            && matches!(sh.gate.kind, 8 | 12 | 13 | 14 | 42)
                        {
                            let grid = matvec_grid(
                                self.matmul,
                                sh.gate.kind,
                                sh.gate.rows,
                                1,
                                sh.gate.width,
                            );
                            w4_launch!(
                                self,
                                "matvec_packed_gate_up_rows",
                                grid,
                                &sh.gate.bytes,
                                &sh.gate.kind,
                                &sh.up.bytes,
                                &sh.up.kind,
                                &self.work.mixed,
                                &mut self.work.ffn_gate,
                                &sh.gate.width,
                                &sh.gate.rows,
                                &self.work.zero_ids,
                                &0i32
                            );
                        } else {
                            let sh_elems = count_i32 * sh.gate.rows;
                            w4_project!(
                                self,
                                &sh.gate,
                                &self.work.mixed,
                                &mut self.work.ffn_gate,
                                count_i32
                            );
                            w4_project!(
                                self,
                                &sh.up,
                                &self.work.mixed,
                                &mut self.work.ffn_up,
                                count_i32
                            );
                            w4_launch!(
                                self,
                                "w4_swiglu",
                                ((sh_elems as u32).div_ceil(256), 1, 1),
                                &mut self.work.ffn_gate,
                                &self.work.ffn_up,
                                &sh_elems
                            );
                        }
                        w4_project!(
                            self,
                            &sh.down,
                            &self.work.ffn_gate,
                            &mut self.work.shexp_out,
                            count_i32
                        );
                        w4_project!(
                            self,
                            &sh.gate_inp,
                            &self.work.mixed,
                            &mut self.work.shexp_gate,
                            count_i32
                        );
                    }

                    let is_offloaded_moe = self
                        .layer_offload
                        .as_ref()
                        .is_some_and(|off| il >= off.gpu_layers);
                    let mut host_selected_ids: Vec<i32> = Vec::new();
                    if is_offloaded_moe {
                        let total_ids = count * k_used;
                        host_selected_ids = vec![0i32; total_ids];
                        self.stream
                            .memcpy_dtoh(
                                &self.work.selected_ids.slice(0..total_ids),
                                &mut host_selected_ids,
                            )
                            .map_err(failure)?;
                    }

                    for t in 0..count {
                        if is_offloaded_moe {
                            let tok_eids = &host_selected_ids[t * k_used..(t + 1) * k_used];
                            let slot_ids = self
                                .layer_offload
                                .as_mut()
                                .unwrap()
                                .prepare_token_experts(il, tok_eids, &self.stream)?;
                            let mut dst_ids =
                                self.work.selected_ids.slice_mut(t * k_used..(t + 1) * k_used);
                            self.stream
                                .memcpy_htod(&slot_ids, &mut dst_ids)
                                .map_err(failure)?;
                        }
                        if is_offloaded_moe {
                            self.layer_offload
                                .as_mut()
                                .unwrap()
                                .swap_into_layer(il, &mut self.layers[il]);
                        }
                        let in_t = self.work.mixed.slice(t * w..(t + 1) * w);
                        let ids_t = self.work.selected_ids.slice(t * k_used..(t + 1) * k_used);
                        let w_t = self
                            .work
                            .selected_weights
                            .slice(t * k_used..(t + 1) * k_used);
                        let (experts, down_exps) = match &self.layers[il].ffn {
                            DevFfn::Moe {
                                experts, down_exps, ..
                            } => (experts, down_exps),
                            _ => unreachable!(),
                        };

                        match experts {
                            DevMoeExperts::FusedGateUp(gu) => {
                                let grid = matvec_grid(
                                    self.matmul,
                                    gu.kind,
                                    gu.rows,
                                    k_used as u32,
                                    gu.width,
                                );
                                w4_launch!(
                                    self,
                                    moe_kernel,
                                    grid,
                                    &gu.bytes,
                                    &gu.kind,
                                    &in_t,
                                    &mut self.work.moe_gate_up,
                                    &gu.width,
                                    &gu.rows,
                                    &ids_t,
                                    &1i32,
                                    &0i32
                                );
                                w4_launch!(
                                    self,
                                    "w4_fused_swiglu",
                                    ((n_ff_exp as u32).div_ceil(256), k_used as u32, 1),
                                    &self.work.moe_gate_up,
                                    &mut self.work.moe_acts,
                                    &n_ff_exp_i32,
                                    &k_used_i32
                                );
                            }
                            DevMoeExperts::Split { gate, up } => {
                                if fast
                                    && gate.kind == up.kind
                                    && gate.width == up.width
                                    && gate.rows == up.rows
                                    && gate.width % 256 == 0
                                    && matches!(gate.kind, 8 | 12 | 13 | 14 | 42)
                                {
                                    let grid = matvec_grid(
                                        self.matmul,
                                        gate.kind,
                                        gate.rows,
                                        k_used as u32,
                                        gate.width,
                                    );
                                    w4_launch!(
                                        self,
                                        "matvec_packed_gate_up_rows",
                                        grid,
                                        &gate.bytes,
                                        &gate.kind,
                                        &up.bytes,
                                        &up.kind,
                                        &in_t,
                                        &mut self.work.moe_acts,
                                        &gate.width,
                                        &gate.rows,
                                        &ids_t,
                                        &1i32
                                    );
                                } else {
                                    let grid_g = matvec_grid(
                                        self.matmul,
                                        gate.kind,
                                        gate.rows,
                                        k_used as u32,
                                        gate.width,
                                    );
                                    w4_launch!(
                                        self,
                                        moe_kernel,
                                        grid_g,
                                        &gate.bytes,
                                        &gate.kind,
                                        &in_t,
                                        &mut self.work.moe_acts,
                                        &gate.width,
                                        &gate.rows,
                                        &ids_t,
                                        &1i32,
                                        &0i32
                                    );
                                    let grid_u = matvec_grid(
                                        self.matmul,
                                        up.kind,
                                        up.rows,
                                        k_used as u32,
                                        up.width,
                                    );
                                    w4_launch!(
                                        self,
                                        moe_kernel,
                                        grid_u,
                                        &up.bytes,
                                        &up.kind,
                                        &in_t,
                                        &mut self.work.moe_gate_up,
                                        &up.width,
                                        &up.rows,
                                        &ids_t,
                                        &1i32,
                                        &0i32
                                    );
                                    let tot_exp = (k_used * n_ff_exp) as i32;
                                    w4_launch!(
                                        self,
                                        "w4_swiglu",
                                        ((tot_exp as u32).div_ceil(256), 1, 1),
                                        &mut self.work.moe_acts,
                                        &self.work.moe_gate_up,
                                        &tot_exp
                                    );
                                }
                            }
                        }

                        let grid_d = matvec_grid(
                            self.matmul,
                            down_exps.kind,
                            down_exps.rows,
                            k_used as u32,
                            down_exps.width,
                        );
                        w4_launch!(
                            self,
                            moe_kernel,
                            grid_d,
                            &down_exps.bytes,
                            &down_exps.kind,
                            &self.work.moe_acts,
                            &mut self.work.moe_downs,
                            &down_exps.width,
                            &down_exps.rows,
                            &ids_t,
                            &1i32,
                            &1i32
                        );

                        let sh_t = if has_shexp {
                            self.work.shexp_out.slice(t * w..(t + 1) * w)
                        } else {
                            self.work.dummy_f32.slice(0..1)
                        };
                        let sh_g = if has_shexp {
                            self.work.shexp_gate.slice(t..t + 1)
                        } else {
                            self.work.dummy_f32.slice(0..1)
                        };
                        let has_sh_i32 = i32::from(has_shexp);
                        let mut out_t = self.work.block_out.slice_mut(t * w..(t + 1) * w);
                        w4_launch!(
                            self,
                            "w4_moe_combine",
                            ((w as u32).div_ceil(256), 1, 1),
                            &self.work.moe_downs,
                            &w_t,
                            &sh_t,
                            &sh_g,
                            &has_sh_i32,
                            &has_sh_i32,
                            &mut out_t,
                            &w_i32,
                            &k_used_i32
                        );
                        if is_offloaded_moe {
                            self.layer_offload
                                .as_mut()
                                .unwrap()
                                .swap_into_layer(il, &mut self.layers[il]);
                        }
                    }
                }
            }

            w4_launch!(
                self,
                "w4_hc_post_combine",
                ((w as u32).div_ceil(256), hc as u32, count as u32),
                &mut self.work.res_hc,
                &self.work.block_out,
                &self.work.hc_inject,
                &w_i32,
                &hc_i32
            );
        }
        Ok(())
    }

    fn eval_final_hc_head(&mut self, last_count: usize) -> Result<()> {
        let w = self.params.width;
        let w_i32 = w as i32;
        let hc = self.params.hc;
        let hc_i32 = hc as i32;
        let hc_dim = self.params.hc_dim();
        let hc_lr_i32 = self.params.hc_lr as i32;
        let eps = self.params.epsilon;
        let inv_hc = 1.0f32 / hc as f32;

        let last_hc = self
            .work
            .res_hc
            .slice((last_count - 1) * hc_dim..last_count * hc_dim);
        w4_launch!(
            self,
            "w4_hc_grouped_rms_norm",
            (hc as u32, 1, 1),
            &last_hc,
            &self.hc_head.norm,
            &mut self.work.hc_xn,
            &w_i32,
            &hc_i32,
            &eps
        );
        w4_project!(
            self,
            &self.hc_head.down,
            &self.work.hc_xn,
            &mut self.work.hc_lo,
            1
        );
        w4_launch!(
            self,
            "w4_hc_scale_silu",
            ((hc_lr_i32 as u32).div_ceil(256), 1, 1),
            &mut self.work.hc_lo,
            &hc_lr_i32,
            &inv_hc
        );
        w4_project!(
            self,
            &self.hc_head.up,
            &self.work.hc_lo,
            &mut self.work.hc_gate,
            1
        );
        w4_launch!(
            self,
            "w4_hc_pre_mix",
            ((w as u32).div_ceil(256), 1, 1),
            &self.work.hc_xn,
            &self.work.hc_gate,
            &mut self.work.mixed,
            &w_i32,
            &hc_i32
        );
        Ok(())
    }

    fn run_eval(&mut self, tokens: &[i32], position: u32, copy_logits: bool) -> Result<()> {
        let slot_idx = self.active_slot;
        self.slots[slot_idx]
            .state
            .begin(tokens, position, &self.info)?;
        self.slots[slot_idx].sampled_token = None;

        let mut offset = 0usize;
        let mut last_count = 0usize;
        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(self.capacity);
            self.forward_chunk(&tokens[offset..offset + take], position as usize + offset)?;
            offset += take;
            last_count = take;
        }

        self.finish_eval_logits(last_count, tokens.len(), position, copy_logits)
    }

    fn run_eval_embeddings(
        &mut self,
        embeddings: &[f32],
        position: u32,
        copy_logits: bool,
    ) -> Result<()> {
        let w = self.params.width;
        if embeddings.is_empty() || !embeddings.len().is_multiple_of(w) {
            return Err(Error::Invalid(
                "qwen4exp embedding input length must be a positive multiple of hidden width".into(),
            ));
        }
        let total = embeddings.len() / w;
        let slot_idx = self.active_slot;
        self.slots[slot_idx]
            .state
            .begin_embeddings(total, position, &self.info)?;
        self.slots[slot_idx].sampled_token = None;

        let mut offset = 0usize;
        let mut last_count = 0usize;
        while offset < total {
            let take = (total - offset).min(self.capacity);
            let slice = &embeddings[offset * w..(offset + take) * w];
            self.forward_chunk_embeddings(slice, position as usize + offset)?;
            offset += take;
            last_count = take;
        }
        self.finish_eval_logits(last_count, total, position, copy_logits)
    }

    fn finish_eval_logits(
        &mut self,
        last_count: usize,
        total: usize,
        position: u32,
        copy_logits: bool,
    ) -> Result<()> {
        let slot_idx = self.active_slot;
        self.eval_final_hc_head(last_count)?;

        let vocab_i32 = self.params.vocab as i32;
        let last_hidden = self.work.mixed.slice(0..self.params.width);
        let head = self.output.as_ref().unwrap_or(&self.embedding);
        w4_project!(self, head, &last_hidden, &mut self.work.logits, 1);

        if copy_logits {
            let host_logits = &mut self.slots[slot_idx].logits;
            self.stream
                .memcpy_dtoh(&self.work.logits, host_logits)
                .map_err(failure)?;
            if host_logits.iter().any(|x| !x.is_finite()) {
                self.slots[slot_idx].state.failed = true;
                return Err(Error::Backend("nonfinite qwen4exp CUDA logits".into()));
            }
        } else {
            let n_parts = ARGMAX_BLOCKS as i32;
            w4_launch!(
                self,
                "w4_argmax_stage1",
                (ARGMAX_BLOCKS as u32, 1, 1),
                &self.work.logits,
                &vocab_i32,
                &mut self.work.argmax_scores,
                &mut self.work.argmax_ids
            );
            w4_launch!(
                self,
                "w4_argmax_stage2",
                (1, 1, 1),
                &self.work.argmax_scores,
                &self.work.argmax_ids,
                &n_parts,
                &mut self.work.argmax_out
            );
            self.stream
                .memcpy_dtoh(&self.work.argmax_out, &mut self.pinned_tok)
                .map_err(failure)?;
            let tok = self.pinned_tok.as_slice().map_err(failure)?[0];
            if tok < 0 || tok as usize >= self.params.vocab {
                self.slots[slot_idx].state.failed = true;
                return Err(Error::Backend(
                    "nonfinite qwen4exp CUDA logits during argmax".into(),
                ));
            }
            self.slots[slot_idx].sampled_token = Some(tok);
        }

        let new_pos = position as usize + total;
        self.memory.kv_live_bytes =
            (self.num_qsa_layers * 2 * new_pos * self.params.kv_width() * 4) as u64;
        self.slots[slot_idx].state.finish(total);
        Ok(())
    }
}

impl Backend for Qwen4ExpCuda {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn logits(&self) -> Result<&[f32]> {
        let slot = &self.slots[self.active_slot];
        if slot.sampled_token.is_some() {
            return Err(Error::Invalid(
                "logits were not copied during evaluate_for_sampling; call evaluate()".into(),
            ));
        }
        slot.state.logits(&slot.logits)
    }

    fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        self.tokenizer
            .as_ref()
            .map_err(|e| Error::Backend(e.to_string()))?
            .tokenize(text)
    }

    fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        self.tokenizer
            .as_ref()
            .map_err(|e| Error::Backend(e.to_string()))?
            .detokenize(tokens)
    }

    fn reset(&mut self) -> Result<()> {
        self.reset_slot_state(self.active_slot)?;
        self.memory.kv_live_bytes = 0;
        Ok(())
    }

    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.run_eval(tokens, position, true)
    }

    fn evaluate_for_sampling(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.run_eval(tokens, position, false)
    }

    fn embedding_dim(&self) -> Option<usize> {
        Some(self.params.width)
    }

    fn evaluate_embeddings(&mut self, embeddings: &[f32], position: u32) -> Result<()> {
        self.run_eval_embeddings(embeddings, position, true)
    }

    fn evaluate_embeddings_for_sampling(
        &mut self,
        embeddings: &[f32],
        position: u32,
    ) -> Result<()> {
        self.run_eval_embeddings(embeddings, position, false)
    }

    fn sample_greedy(&mut self) -> Result<i32> {
        let slot = &self.slots[self.active_slot];
        if slot.state.failed || slot.state.position == 0 {
            return Err(Error::Invalid("no valid evaluation to sample from".into()));
        }
        if let Some(tok) = slot.sampled_token {
            return Ok(tok);
        }
        greedy(&slot.logits)
    }

    fn is_eog(&self, token: i32) -> bool {
        self.eog.contains(&token)
    }

    fn memory_usage(&self) -> Option<MemoryUsage> {
        Some(self.memory.clone())
    }

    fn kv_precision(&self) -> Option<&'static str> {
        Some("f32")
    }

    fn embed(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        if tokens.is_empty()
            || tokens.len() > self.info.context_tokens as usize
            || tokens
                .iter()
                .any(|&t| t < 0 || t as u32 >= self.info.vocab_tokens)
        {
            return Err(Error::Invalid(
                "empty tokens, invalid token ID, or input exceeds context".into(),
            ));
        }
        self.reset()?;
        let mut offset = 0usize;
        let mut last_count = 0usize;
        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(self.capacity);
            self.forward_chunk(&tokens[offset..offset + take], offset)?;
            offset += take;
            last_count = take;
        }
        self.eval_final_hc_head(last_count)?;
        let w = self.params.width;
        let mut out = vec![0.0f32; w];
        self.stream
            .memcpy_dtoh(&self.work.mixed.slice(0..w), &mut out)
            .map_err(failure)?;
        if out.iter().any(|x| !x.is_finite()) {
            return Err(Error::Backend("nonfinite qwen4exp CUDA embedding".into()));
        }
        l2_normalize(&mut out);
        self.reset()?;
        Ok(out)
    }
}

impl SlotBackend for Qwen4ExpCuda {
    fn slot_count(&self) -> usize {
        self.slots.len()
    }

    fn select_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.slots.len() {
            return Err(Error::Invalid(format!("slot {slot} out of range")));
        }
        self.stream.synchronize().map_err(failure)?;
        self.active_slot = slot;
        Ok(())
    }

    fn restorable(&self, _slot: usize, _prompt: &[i32]) -> usize {
        0
    }

    fn abandon_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.slots.len() {
            return Err(Error::Invalid(format!("slot {slot} out of range")));
        }
        self.stream.synchronize().map_err(failure)?;
        self.reset_slot_state(slot)
    }

    fn device_alive(&mut self) -> Result<()> {
        self.stream.synchronize().map_err(failure)
    }
}
