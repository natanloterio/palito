//! Streaming CUDA + `SlotBackend` execution for `nemotron_h` / `nemotron_h_moe`
//! (`ollama:nemotron-3.5-lightning:30b`).

use super::{ARGMAX_BLOCKS, ATTN_MAX_SPLITS, compile_wave4_functions, tensor_gpu_bytes};
use crate::cuda::{
    Backend, CudaContext, CudaFunction, CudaMatmul, CudaOptions, CudaSlice, CudaStream,
    DeviceTensor, HashMap, KvCacheType, LaunchConfig, PushKernelArg, failure,
    kv::{KvBuffer, KvFormat},
    matvec_grid, result as cuda_result, sys,
};
use crate::reference::state::{State, greedy};
use crate::reference::wave4::nemotron_h::{NemotronBlock, NemotronH, NemotronHParams};
use crate::{
    Config, Error, Result,
    backend::{MemoryUsage, ModelInfo, l2_normalize},
    gguf::{Gguf, Tensor},
    slots::SlotBackend,
    tokenizer::Tokenizer,
    transformer::invalid,
};
use cudarc::driver::{CudaGraph, PinnedHostSlice};
use std::{path::Path, sync::Arc};

/// Keys up to which decode uses the single-pass attention kernel instead of split-K. The
/// decode graph holds the split-K kernels, so earlier positions run eagerly.
const SINGLE_PASS_KEYS: usize = 16;

/// Split-K column count for a decode step at `pos` (`w4_decode_splits` in wave4.cu).
fn decode_splits(pos: usize) -> usize {
    (pos + 1).div_ceil(16).clamp(1, ATTN_MAX_SPLITS)
}

struct DevMamba2 {
    ssm_in: DeviceTensor,
    conv1d_w: CudaSlice<f32>,
    conv1d_b: Option<CudaSlice<f32>>,
    dt_bias: CudaSlice<f32>,
    ssm_a: CudaSlice<f32>,
    ssm_d: CudaSlice<f32>,
    ssm_norm: CudaSlice<f32>,
    ssm_out: DeviceTensor,
    state_idx: usize,
}

struct DevAttn {
    heads: usize,
    kv_heads: usize,
    wq: DeviceTensor,
    wk: DeviceTensor,
    wv: DeviceTensor,
    wo: DeviceTensor,
    wq_b: Option<CudaSlice<f32>>,
    wk_b: Option<CudaSlice<f32>>,
    wv_b: Option<CudaSlice<f32>>,
    wo_b: Option<CudaSlice<f32>>,
    kv_idx: usize,
}

struct DevMoe {
    n_expert_layer: usize,
    n_expert_used: usize,
    n_ff_exp: usize,
    router: DeviceTensor,
    exp_probs_bias: Option<CudaSlice<f32>>,
    latent_down: Option<DeviceTensor>,
    latent_up: Option<DeviceTensor>,
    up_exps: DeviceTensor,
    down_exps: DeviceTensor,
    shared_up: Option<DeviceTensor>,
    shared_down: Option<DeviceTensor>,
}

struct DevDenseFfn {
    n_ff: usize,
    up: DeviceTensor,
    down: DeviceTensor,
    up_b: Option<CudaSlice<f32>>,
    down_b: Option<CudaSlice<f32>>,
}

enum DevBlock {
    Mamba2(DevMamba2),
    Attention(DevAttn),
    Moe(DevMoe),
    DenseFfn(DevDenseFfn),
}

struct DevLayer {
    norm: DeviceTensor,
    block: DevBlock,
}

struct SlotState {
    keys: Vec<KvBuffer>,
    values: Vec<KvBuffer>,
    conv_hists: Vec<CudaSlice<f32>>,
    ssm_states: Vec<CudaSlice<f32>>,
    logits: Vec<f32>,
    sampled_token: Option<i32>,
    state: State,
    /// Captured greedy decode step over this slot's KV and SSM buffers.
    decode_graph: Option<CudaGraph>,
}

struct Work {
    tokens: CudaSlice<i32>,
    /// Position of the decode step, read by the `*_graph` kernels.
    decode_pos: CudaSlice<i32>,
    zero_ids: CudaSlice<i32>,
    x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    sub_out: CudaSlice<f32>,
    ssm_proj: CudaSlice<f32>,
    ssm_xbc: CudaSlice<f32>,
    ssm_y: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    attn_partials: CudaSlice<f32>,
    router_logits: CudaSlice<f32>,
    selected_ids: CudaSlice<i32>,
    selected_weights: CudaSlice<f32>,
    latent_in: CudaSlice<f32>,
    latent_out: CudaSlice<f32>,
    moe_acts: CudaSlice<f32>,
    moe_downs: CudaSlice<f32>,
    shexp_act: CudaSlice<f32>,
    shexp_out: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    argmax_scores: CudaSlice<f32>,
    argmax_ids: CudaSlice<i32>,
    argmax_out: CudaSlice<i32>,
    dummy_f32: CudaSlice<f32>,
}

pub(in crate::cuda) struct NemotronHCuda {
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    info: ModelInfo,
    memory: MemoryUsage,
    tokenizer: Result<Tokenizer>,
    eog: Vec<i32>,
    params: NemotronHParams,
    num_attn_layers: usize,
    kv_width_per_attn: usize,
    matmul: CudaMatmul,
    embedding: DeviceTensor,
    output_norm: DeviceTensor,
    output: Option<DeviceTensor>,
    layers: Vec<DevLayer>,
    slots: Vec<SlotState>,
    active_slot: usize,
    work: Work,
    pinned_tok: PinnedHostSlice<i32>,
    capacity: usize,
    /// False under `PALITO_NO_W4_GRAPH=1` (every decode step launched kernel by kernel).
    use_decode_graph: bool,
}

impl Drop for NemotronHCuda {
    fn drop(&mut self) {
        self.stream.context().record_err(self.stream.synchronize());
        // Graphs hold raw addresses of the buffers below.
        for slot in &mut self.slots {
            slot.decode_graph = None;
        }
    }
}

impl NemotronHCuda {
    pub fn open(path: &Path, config: &Config, options: CudaOptions) -> Result<Self> {
        config.validate()?;
        if options.sparse_kv_tokens.is_some() {
            return Err(invalid("--sparse-kv is not supported for nemotron_h_moe"));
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
        let mut model = NemotronH::load(gguf, config, false)?;

        let mut weight_bytes_gpu = tensor_gpu_bytes(&model.embedding)
            + tensor_gpu_bytes(&model.output_norm)
            + model.output.as_ref().map_or(0, tensor_gpu_bytes);
        let mut num_ssm_layers = 0usize;
        let mut num_attn_layers = 0usize;
        for l in &model.layers {
            weight_bytes_gpu += tensor_gpu_bytes(&l.norm);
            match &l.block {
                NemotronBlock::Mamba2(m) => {
                    num_ssm_layers += 1;
                    weight_bytes_gpu += tensor_gpu_bytes(&m.ssm_in)
                        + (m.conv1d_w.len() * 4) as u64
                        + m.conv1d_b.as_ref().map_or(0, |b| (b.len() * 4) as u64)
                        + (m.dt_bias.len() * 4) as u64
                        + (m.ssm_a.len() * 4) as u64
                        + (m.ssm_d.len() * 4) as u64
                        + tensor_gpu_bytes(&m.ssm_norm)
                        + tensor_gpu_bytes(&m.ssm_out);
                }
                NemotronBlock::Attention(a) => {
                    num_attn_layers += 1;
                    weight_bytes_gpu += tensor_gpu_bytes(&a.wq)
                        + tensor_gpu_bytes(&a.wk)
                        + tensor_gpu_bytes(&a.wv)
                        + tensor_gpu_bytes(&a.wo)
                        + a.wq_b.as_ref().map_or(0, |b| (b.len() * 4) as u64)
                        + a.wk_b.as_ref().map_or(0, |b| (b.len() * 4) as u64)
                        + a.wv_b.as_ref().map_or(0, |b| (b.len() * 4) as u64)
                        + a.wo_b.as_ref().map_or(0, |b| (b.len() * 4) as u64);
                }
                NemotronBlock::Moe(m) => {
                    weight_bytes_gpu += tensor_gpu_bytes(&m.router)
                        + m.exp_probs_bias.as_ref().map_or(0, |b| (b.len() * 4) as u64)
                        + m.latent_down.as_ref().map_or(0, tensor_gpu_bytes)
                        + m.latent_up.as_ref().map_or(0, tensor_gpu_bytes)
                        + tensor_gpu_bytes(&m.up_exps)
                        + tensor_gpu_bytes(&m.down_exps)
                        + m.shared_up.as_ref().map_or(0, tensor_gpu_bytes)
                        + m.shared_down.as_ref().map_or(0, tensor_gpu_bytes);
                }
                NemotronBlock::DenseFfn(d) => {
                    weight_bytes_gpu += tensor_gpu_bytes(&d.up)
                        + tensor_gpu_bytes(&d.down)
                        + d.up_b.as_ref().map_or(0, |b| (b.len() * 4) as u64)
                        + d.down_b.as_ref().map_or(0, |b| (b.len() * 4) as u64);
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
        let q_w = p.heads * p.head_dim;
        let kv_w = p.kv_heads_max * p.head_dim;
        let conv_dim = p.ssm_conv_dim();
        let d_in_proj = p.ssm_in_proj_dim();
        let ssm_hist_elems = conv_dim * (p.d_conv - 1);
        let ssm_state_elems = p.d_inner * p.d_state;
        let moe_embd = if p.moe_latent_size > 0 {
            p.moe_latent_size
        } else {
            p.width
        };
        let max_sh_or_dense = p.n_ff_shexp.max(p.n_ff_dense_max).max(1);

        let mut context = config.context_tokens as usize;
        let mut capacity = (config.prefill_chunk.min(256) as usize).max(1);

        let calc_work_bytes = |cap: usize| -> u64 {
            let mut floats = cap * (3 * p.width + d_in_proj + conv_dim + p.d_inner + max_sh_or_dense)
                + p.vocab
                + ARGMAX_BLOCKS;
            if num_attn_layers > 0 {
                floats += cap * (2 * q_w + 2 * kv_w) + p.heads * ATTN_MAX_SPLITS * (p.head_dim + 2);
            }
            if p.n_expert > 0 {
                floats += cap * (p.n_expert + p.n_expert_used_max + p.width)
                    + p.n_expert_used_max * (p.n_ff_exp_max + moe_embd);
                if p.moe_latent_size > 0 {
                    floats += 2 * cap * moe_embd;
                }
            }
            (floats * 4 + cap * 8 + 4096) as u64
        };

        let can_block_kv = num_attn_layers > 0 && p.head_dim > 0 && p.head_dim.is_multiple_of(32);
        let block_kv_dim = if can_block_kv { p.head_dim } else { 16 };
        let mut kv_format = if num_attn_layers == 0 {
            KvFormat::F32
        } else {
            options.kv_cache.resolve(options.matmul, block_kv_dim)
        };
        let ssm_slot_bytes =
            (num_ssm_layers * (ssm_hist_elems + ssm_state_elems) * 4) as u64;
        let attn_kv_bytes = |ctx: usize, fmt: KvFormat| -> u64 {
            (num_attn_layers as u64)
                * 2
                * fmt
                    .bytes_for_elements((ctx * kv_w) as u64)
                    .expect("aligned NemotronH KV elements")
        };
        let mut slot_kv_bytes = ssm_slot_bytes + attn_kv_bytes(context, kv_format);
        let mut work_bytes_gpu = calc_work_bytes(capacity);

        if num_attn_layers > 0
            && options.kv_cache == KvCacheType::Auto
            && kv_format == KvFormat::F16
            && can_block_kv
            && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes > budget
        {
            let q8_bytes = ssm_slot_bytes + attn_kv_bytes(context, KvFormat::Q8);
            if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * q8_bytes <= budget {
                kv_format = KvFormat::Q8;
                slot_kv_bytes = q8_bytes;
            } else {
                kv_format = KvFormat::Q4;
                slot_kv_bytes = ssm_slot_bytes + attn_kv_bytes(context, KvFormat::Q4);
            }
        }

        if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes > budget {
            while capacity > 16
                && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes
                    > budget
            {
                capacity = (capacity / 2).max(16);
                work_bytes_gpu = calc_work_bytes(capacity);
            }
            if options.fit_context {
                while context > 256
                    && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes
                        > budget
                {
                    context = (context / 2).max(256);
                    slot_kv_bytes = ssm_slot_bytes + attn_kv_bytes(context, kv_format);
                }
            }
            if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes > budget {
                return Err(invalid(format!(
                    "{} CUDA requires {} bytes (budget {} bytes)",
                    p.arch,
                    weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes,
                    budget
                )));
            }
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
        // Dedicated non-blocking stream with event tracking disabled enables CUDA Graph capture:
        // `cuStreamBeginCapture` rejects the legacy default stream (`NULL`), and cudarc's per-slice
        // event tracking would wait on pre-capture events inside the capture region.
        // `NemotronHCuda` owns this single stream and never shares device buffers across streams.
        unsafe {
            cuda.disable_event_tracking();
        }
        let stream = cuda.new_stream().map_err(failure)?;
        let mut staging = Vec::new();
        let mut upload = |t: Tensor| DeviceTensor::upload_with_staging(t, &stream, &mut staging);

        let embedding = upload(model.embedding)?;
        let output_norm = upload(model.output_norm)?;
        let output = model.output.map(&mut upload).transpose()?;

        let mut layers = Vec::with_capacity(model.layers.len());
        let mut ssm_cursor = 0usize;
        let mut attn_cursor = 0usize;
        for l in model.layers {
            let norm = upload(l.norm)?;
            let block = match l.block {
                NemotronBlock::Mamba2(m) => {
                    let idx = ssm_cursor;
                    ssm_cursor += 1;
                    DevBlock::Mamba2(DevMamba2 {
                        ssm_in: upload(m.ssm_in)?,
                        conv1d_w: stream.clone_htod(&m.conv1d_w).map_err(failure)?,
                        conv1d_b: m
                            .conv1d_b
                            .map(|b| stream.clone_htod(&b).map_err(failure))
                            .transpose()?,
                        dt_bias: stream.clone_htod(&m.dt_bias).map_err(failure)?,
                        ssm_a: stream.clone_htod(&m.ssm_a).map_err(failure)?,
                        ssm_d: stream.clone_htod(&m.ssm_d).map_err(failure)?,
                        ssm_norm: stream.clone_htod(m.ssm_norm.floats()).map_err(failure)?,
                        ssm_out: upload(m.ssm_out)?,
                        state_idx: idx,
                    })
                }
                NemotronBlock::Attention(a) => {
                    let idx = attn_cursor;
                    attn_cursor += 1;
                    DevBlock::Attention(DevAttn {
                        heads: a.heads,
                        kv_heads: a.kv_heads,
                        wq: upload(a.wq)?,
                        wk: upload(a.wk)?,
                        wv: upload(a.wv)?,
                        wo: upload(a.wo)?,
                        wq_b: a
                            .wq_b
                            .map(|b| stream.clone_htod(&b).map_err(failure))
                            .transpose()?,
                        wk_b: a
                            .wk_b
                            .map(|b| stream.clone_htod(&b).map_err(failure))
                            .transpose()?,
                        wv_b: a
                            .wv_b
                            .map(|b| stream.clone_htod(&b).map_err(failure))
                            .transpose()?,
                        wo_b: a
                            .wo_b
                            .map(|b| stream.clone_htod(&b).map_err(failure))
                            .transpose()?,
                        kv_idx: idx,
                    })
                }
                NemotronBlock::Moe(m) => DevBlock::Moe(DevMoe {
                    n_expert_layer: m.n_expert_layer,
                    n_expert_used: m.n_expert_used,
                    n_ff_exp: m.n_ff_exp,
                    router: upload(m.router)?,
                    exp_probs_bias: m
                        .exp_probs_bias
                        .map(|b| stream.clone_htod(&b).map_err(failure))
                        .transpose()?,
                    latent_down: m.latent_down.map(&mut upload).transpose()?,
                    latent_up: m.latent_up.map(&mut upload).transpose()?,
                    up_exps: upload(m.up_exps)?,
                    down_exps: upload(m.down_exps)?,
                    shared_up: m.shared_up.map(&mut upload).transpose()?,
                    shared_down: m.shared_down.map(&mut upload).transpose()?,
                }),
                NemotronBlock::DenseFfn(d) => DevBlock::DenseFfn(DevDenseFfn {
                    n_ff: d.n_ff,
                    up: upload(d.up)?,
                    down: upload(d.down)?,
                    up_b: d
                        .up_b
                        .map(|b| stream.clone_htod(&b).map_err(failure))
                        .transpose()?,
                    down_b: d
                        .down_b
                        .map(|b| stream.clone_htod(&b).map_err(failure))
                        .transpose()?,
                }),
            };
            layers.push(DevLayer { norm, block });
        }
        drop(staging);

        let alloc_f32 = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(failure);
        let alloc_i32 = |n: usize| stream.alloc_zeros::<i32>(n.max(1)).map_err(failure);

        let mut slots = Vec::with_capacity(options.slots as usize);
        for _ in 0..options.slots {
            let mut keys = Vec::with_capacity(num_attn_layers);
            let mut values = Vec::with_capacity(num_attn_layers);
            for _ in 0..num_attn_layers {
                keys.push(KvBuffer::zeros(&stream, context * kv_w, kv_format)?);
                values.push(KvBuffer::zeros(&stream, context * kv_w, kv_format)?);
            }
            let mut conv_hists = Vec::with_capacity(num_ssm_layers);
            let mut ssm_states = Vec::with_capacity(num_ssm_layers);
            for _ in 0..num_ssm_layers {
                conv_hists.push(alloc_f32(ssm_hist_elems)?);
                ssm_states.push(alloc_f32(ssm_state_elems)?);
            }
            slots.push(SlotState {
                keys,
                values,
                conv_hists,
                ssm_states,
                logits: vec![0.0; p.vocab],
                sampled_token: None,
                state: State::default(),
                decode_graph: None,
            });
        }

        let has_moe = p.n_expert > 0;
        let work = Work {
            tokens: alloc_i32(capacity)?,
            decode_pos: alloc_i32(1)?,
            zero_ids: alloc_i32(capacity.max(p.n_expert_used_max).max(4))?,
            x: alloc_f32(capacity * p.width)?,
            normed: alloc_f32(capacity * p.width)?,
            sub_out: alloc_f32(capacity * p.width)?,
            ssm_proj: alloc_f32(if num_ssm_layers > 0 {
                capacity * d_in_proj
            } else {
                1
            })?,
            ssm_xbc: alloc_f32(if num_ssm_layers > 0 {
                capacity * conv_dim
            } else {
                1
            })?,
            ssm_y: alloc_f32(if num_ssm_layers > 0 {
                capacity * p.d_inner
            } else {
                1
            })?,
            q: alloc_f32(if num_attn_layers > 0 {
                capacity * q_w
            } else {
                1
            })?,
            k: alloc_f32(if num_attn_layers > 0 {
                capacity * kv_w
            } else {
                1
            })?,
            v: alloc_f32(if num_attn_layers > 0 {
                capacity * kv_w
            } else {
                1
            })?,
            attended: alloc_f32(if num_attn_layers > 0 {
                capacity * q_w
            } else {
                1
            })?,
            attn_partials: alloc_f32(if num_attn_layers > 0 {
                p.heads * ATTN_MAX_SPLITS * (p.head_dim + 2)
            } else {
                1
            })?,
            router_logits: alloc_f32(if has_moe { capacity * p.n_expert } else { 1 })?,
            selected_ids: alloc_i32(if has_moe {
                capacity * p.n_expert_used_max
            } else {
                1
            })?,
            selected_weights: alloc_f32(if has_moe {
                capacity * p.n_expert_used_max
            } else {
                1
            })?,
            latent_in: alloc_f32(if p.moe_latent_size > 0 {
                capacity * moe_embd
            } else {
                1
            })?,
            latent_out: alloc_f32(if p.moe_latent_size > 0 {
                capacity * moe_embd
            } else {
                1
            })?,
            moe_acts: alloc_f32(if has_moe {
                p.n_expert_used_max * p.n_ff_exp_max
            } else {
                1
            })?,
            moe_downs: alloc_f32(if has_moe {
                p.n_expert_used_max * moe_embd
            } else {
                1
            })?,
            shexp_act: alloc_f32(capacity * max_sh_or_dense)?,
            shexp_out: alloc_f32(if has_moe { capacity * p.width } else { 1 })?,
            logits: alloc_f32(p.vocab)?,
            argmax_scores: alloc_f32(ARGMAX_BLOCKS)?,
            argmax_ids: alloc_i32(ARGMAX_BLOCKS)?,
            argmax_out: alloc_i32(1)?,
            dummy_f32: alloc_f32(1)?,
        };

        let pinned_tok = unsafe { cuda.alloc_pinned::<i32>(1) }.map_err(failure)?;
        let kv_allocated_bytes = (options.slots as u64) * slot_kv_bytes;
        let logits_allocated_bytes = (p.vocab * 4) as u64;
        let memory = MemoryUsage {
            allocation_domain: "cuda",
            weights_allocated_bytes: weight_bytes_gpu,
            kv_allocated_bytes,
            kv_live_bytes: ssm_slot_bytes,
            workspace_allocated_bytes: work_bytes_gpu,
            logits_allocated_bytes,
            token_state_allocated_bytes: (ARGMAX_BLOCKS * 8 + 16) as u64,
            prefix_capacity_bytes: 0,
            prefix_allocated_bytes: 0,
            worker_scratch_bound_bytes: 0,
            numerical_reservation_bytes: weight_bytes_gpu + kv_allocated_bytes + work_bytes_gpu,
        };

        stream.synchronize().map_err(failure)?;
        Ok(Self {
            stream,
            functions,
            info: model.info,
            memory,
            tokenizer: model.tokenizer,
            eog: model.eog,
            params: model.params,
            num_attn_layers,
            kv_width_per_attn: kv_w,
            matmul: options.matmul,
            embedding,
            output_norm,
            output,
            layers,
            slots,
            active_slot: 0,
            work,
            pinned_tok,
            capacity,
            use_decode_graph: !std::env::var("PALITO_NO_W4_GRAPH")
                .is_ok_and(|v| !v.is_empty() && v != "0"),
        })
    }

    fn reset_slot_state(&mut self, slot: usize) -> Result<()> {
        for h in &mut self.slots[slot].conv_hists {
            self.stream.memset_zeros(h).map_err(failure)?;
        }
        for s in &mut self.slots[slot].ssm_states {
            self.stream.memset_zeros(s).map_err(failure)?;
        }
        self.slots[slot].state = State::default();
        self.slots[slot].sampled_token = None;
        Ok(())
    }

    fn forward_chunk(&mut self, tokens: &[i32], start_pos: usize) -> Result<()> {
        self.stream
            .memcpy_htod(tokens, &mut self.work.tokens.slice_mut(0..tokens.len()))
            .map_err(failure)?;
        self.launch_layers(tokens.len(), start_pos, false)
    }

    /// Every layer for the `count` tokens in `work.tokens`. With `graph_mode` (one token) the
    /// position comes from `work.decode_pos` on the device and `start_pos` is unused.
    fn launch_layers(&mut self, count: usize, start_pos: usize, graph_mode: bool) -> Result<()> {
        debug_assert!(!graph_mode || count == 1);
        let count_i32 = count as i32;
        let w = self.params.width;
        let w_i32 = w as i32;
        let eps = self.params.epsilon;
        let slot_idx = self.active_slot;
        let fast = self.matmul.f32_tiled();

        w4_launch!(
            self,
            "prefill_embedding",
            ((w as u32).div_ceil(256), count as u32, 1),
            &self.embedding.bytes,
            &self.embedding.kind,
            &self.work.tokens,
            &mut self.work.x,
            &w_i32
        );

        w4_launch!(
            self,
            "w4_rms_norm",
            (count as u32, 1, 1),
            &self.work.x,
            &self.layers[0].norm.bytes,
            &mut self.work.normed,
            &w_i32,
            &eps
        );

        let conv_dim = self.params.ssm_conv_dim();
        let conv_dim_i32 = conv_dim as i32;
        let d_in_proj = self.params.ssm_in_proj_dim();
        let d_in_proj_i32 = d_in_proj as i32;
        let d_inner_i32 = self.params.d_inner as i32;
        let d_state_i32 = self.params.d_state as i32;
        let n_ssm_head_i32 = self.params.n_ssm_head as i32;
        let n_group_i32 = self.params.n_group as i32;
        let d_conv_i32 = self.params.d_conv as i32;
        let group_dim_i32 = self.params.ssm_group_dim() as i32;
        let hd_i32 = self.params.head_dim as i32;

        for il in 0..self.params.layers {
            match &self.layers[il].block {
                DevBlock::Mamba2(m) => {
                    w4_project!(
                        self,
                        &m.ssm_in,
                        &self.work.normed,
                        &mut self.work.ssm_proj,
                        count_i32
                    );
                    let (cb_buf, has_cb) = match &m.conv1d_b {
                        Some(b) => (b, 1i32),
                        None => (&self.work.dummy_f32, 0i32),
                    };
                    let s_idx = m.state_idx;
                    {
                        let conv_hist = &mut self.slots[slot_idx].conv_hists[s_idx];
                        let cfg = LaunchConfig {
                            grid_dim: ((conv_dim as u32).div_ceil(256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args = self
                            .stream
                            .launch_builder(&self.functions["w4_mamba2_conv_silu"]);
                        args.arg(&self.work.ssm_proj);
                        args.arg(&mut self.work.ssm_xbc);
                        args.arg(conv_hist);
                        args.arg(&m.conv1d_w);
                        args.arg(cb_buf);
                        args.arg(&has_cb);
                        args.arg(&d_inner_i32);
                        args.arg(&conv_dim_i32);
                        args.arg(&d_in_proj_i32);
                        args.arg(&d_conv_i32);
                        args.arg(&count_i32);
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    }
                    {
                        let ssm_state = &mut self.slots[slot_idx].ssm_states[s_idx];
                        let cfg = LaunchConfig {
                            grid_dim: ((self.params.d_inner as u32).div_ceil(8), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args =
                            self.stream.launch_builder(&self.functions["w4_mamba2_scan"]);
                        args.arg(&self.work.ssm_proj);
                        args.arg(&self.work.ssm_xbc);
                        args.arg(ssm_state);
                        args.arg(&m.dt_bias);
                        args.arg(&m.ssm_a);
                        args.arg(&m.ssm_d);
                        args.arg(&mut self.work.ssm_y);
                        args.arg(&d_inner_i32);
                        args.arg(&d_state_i32);
                        args.arg(&n_ssm_head_i32);
                        args.arg(&n_group_i32);
                        args.arg(&conv_dim_i32);
                        args.arg(&d_in_proj_i32);
                        args.arg(&count_i32);
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    }
                    w4_launch!(
                        self,
                        "w4_grouped_rms_norm_inplace",
                        (self.params.n_group as u32, count as u32, 1),
                        &mut self.work.ssm_y,
                        &m.ssm_norm,
                        &group_dim_i32,
                        &n_group_i32,
                        &eps
                    );
                    w4_project!(
                        self,
                        &m.ssm_out,
                        &self.work.ssm_y,
                        &mut self.work.sub_out,
                        count_i32
                    );
                }
                DevBlock::Attention(a) => {
                    let heads_i32 = a.heads as i32;
                    let kv_heads_i32 = a.kv_heads as i32;
                    let q_w_i32 = (a.heads * self.params.head_dim) as i32;
                    let kv_w_i32 = (a.kv_heads * self.params.head_dim) as i32;
                    let start_pos_i32 = start_pos as i32;
                    let kv_idx = a.kv_idx;

                    w4_project!(self, &a.wq, &self.work.normed, &mut self.work.q, count_i32);
                    w4_project!(self, &a.wk, &self.work.normed, &mut self.work.k, count_i32);
                    w4_project!(self, &a.wv, &self.work.normed, &mut self.work.v, count_i32);

                    if let Some(qb) = &a.wq_b {
                        w4_launch!(
                            self,
                            "w4_add_row_bias",
                            ((q_w_i32 as u32).div_ceil(256), count as u32, 1),
                            &mut self.work.q,
                            qb,
                            &q_w_i32,
                            &count_i32
                        );
                    }
                    if let Some(kb) = &a.wk_b {
                        w4_launch!(
                            self,
                            "w4_add_row_bias",
                            ((kv_w_i32 as u32).div_ceil(256), count as u32, 1),
                            &mut self.work.k,
                            kb,
                            &kv_w_i32,
                            &count_i32
                        );
                    }
                    if let Some(vb) = &a.wv_b {
                        w4_launch!(
                            self,
                            "w4_add_row_bias",
                            ((kv_w_i32 as u32).div_ceil(256), count as u32, 1),
                            &mut self.work.v,
                            vb,
                            &kv_w_i32,
                            &count_i32
                        );
                    }

                    {
                        let slot = &mut self.slots[slot_idx];
                        let k_cache = &mut slot.keys[kv_idx];
                        let v_cache = &mut slot.values[kv_idx];
                        let cfg = LaunchConfig {
                            grid_dim: ((kv_w_i32 as u32).div_ceil(256), count as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let kernel = if graph_mode {
                            "w4_store_kv_nope_graph"
                        } else {
                            "w4_store_kv_nope"
                        };
                        let mut args = self.stream.launch_builder(&self.functions[kernel]);
                        args.arg(&self.work.k);
                        args.arg(&self.work.v);
                        args.arg(k_cache);
                        args.arg(v_cache);
                        args.arg(&kv_w_i32);
                        if graph_mode {
                            args.arg(&self.work.decode_pos);
                        } else {
                            args.arg(&start_pos_i32);
                            args.arg(&count_i32);
                        }
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    }

                    {
                        let k_cache = &self.slots[slot_idx].keys[kv_idx];
                        let v_cache = &self.slots[slot_idx].values[kv_idx];
                        if graph_mode {
                            // Most splits any position of this context can use.
                            let last_pos = (self.info.context_tokens as usize).max(1) - 1;
                            let max_splits = decode_splits(last_pos);
                            let max_splits_i32 = max_splits as i32;
                            let cfg_s = LaunchConfig {
                                grid_dim: (a.heads as u32, max_splits as u32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            };
                            let mut args_s = self
                                .stream
                                .launch_builder(&self.functions["w4_attend_split_decode_graph"]);
                            args_s.arg(&self.work.q);
                            args_s.arg(k_cache);
                            args_s.arg(v_cache);
                            args_s.arg(&mut self.work.attn_partials);
                            args_s.arg(&heads_i32);
                            args_s.arg(&kv_heads_i32);
                            args_s.arg(&hd_i32);
                            args_s.arg(&self.work.decode_pos);
                            args_s.arg(&max_splits_i32);
                            unsafe { args_s.launch(cfg_s) }.map_err(failure)?;

                            w4_launch!(
                                self,
                                "w4_attend_combine_decode_graph",
                                (a.heads as u32, 1, 1),
                                &self.work.attn_partials,
                                &mut self.work.attended,
                                &hd_i32,
                                &self.work.decode_pos,
                                &max_splits_i32
                            );
                        } else if count == 1 && start_pos + 1 > SINGLE_PASS_KEYS {
                            let num_splits = decode_splits(start_pos);
                            let num_splits_i32 = num_splits as i32;
                            let cfg_s = LaunchConfig {
                                grid_dim: (a.heads as u32, num_splits as u32, 1),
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
                                (a.heads as u32, 1, 1),
                                &self.work.attn_partials,
                                &mut self.work.attended,
                                &hd_i32,
                                &num_splits_i32,
                                &0i32
                            );
                        } else {
                            let cfg_b = LaunchConfig {
                                grid_dim: (a.heads as u32, count as u32, 1),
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

                    w4_project!(
                        self,
                        &a.wo,
                        &self.work.attended,
                        &mut self.work.sub_out,
                        count_i32
                    );
                    if let Some(ob) = &a.wo_b {
                        w4_launch!(
                            self,
                            "w4_add_row_bias",
                            ((w as u32).div_ceil(256), count as u32, 1),
                            &mut self.work.sub_out,
                            ob,
                            &w_i32,
                            &count_i32
                        );
                    }
                }
                DevBlock::Moe(m) => {
                    let n_exp_i32 = m.n_expert_layer as i32;
                    let k_used = m.n_expert_used;
                    let k_used_i32 = k_used as i32;
                    let n_ff_exp = m.n_ff_exp;
                    let moe_embd = if self.params.moe_latent_size > 0 {
                        self.params.moe_latent_size
                    } else {
                        w
                    };
                    let moe_embd_i32 = moe_embd as i32;
                    let norm_w_i32 = i32::from(self.params.expert_weights_norm);
                    let w_scale = self.params.expert_weights_scale;
                    let zero_eps = 0.0f32;
                    let moe_kernel = if fast { "w4_matvec_fast" } else { "matvec" };

                    w4_project!(
                        self,
                        &m.router,
                        &self.work.normed,
                        &mut self.work.router_logits,
                        count_i32
                    );
                    let (bias_buf, has_bias) = match &m.exp_probs_bias {
                        Some(b) => (b, 1i32),
                        None => (&self.work.dummy_f32, 0i32),
                    };
                    w4_launch!(
                        self,
                        "w4_moe_router_topk",
                        (count as u32, 1, 1); 32,
                        &self.work.router_logits,
                        bias_buf,
                        &has_bias,
                        &mut self.work.selected_ids,
                        &mut self.work.selected_weights,
                        &n_exp_i32,
                        &k_used_i32,
                        &2i32,
                        &norm_w_i32,
                        &w_scale,
                        &zero_eps
                    );

                    if let Some(ld) = &m.latent_down {
                        w4_project!(
                            self,
                            ld,
                            &self.work.normed,
                            &mut self.work.latent_in,
                            count_i32
                        );
                    }

                    let has_shexp = m.shared_up.is_some() && m.shared_down.is_some();
                    if let (Some(sh_up), Some(sh_down)) = (&m.shared_up, &m.shared_down) {
                        let sh_elems = count_i32 * sh_up.rows;
                        w4_project!(
                            self,
                            sh_up,
                            &self.work.normed,
                            &mut self.work.shexp_act,
                            count_i32
                        );
                        w4_launch!(
                            self,
                            "w4_relu_sqr_inplace",
                            ((sh_elems as u32).div_ceil(256), 1, 1),
                            &mut self.work.shexp_act,
                            &sh_elems
                        );
                        w4_project!(
                            self,
                            sh_down,
                            &self.work.shexp_act,
                            &mut self.work.shexp_out,
                            count_i32
                        );
                    }

                    let has_latent_up = m.latent_up.is_some();
                    for t in 0..count {
                        let in_t = if m.latent_down.is_some() {
                            self.work.latent_in.slice(t * moe_embd..(t + 1) * moe_embd)
                        } else {
                            self.work.normed.slice(t * w..(t + 1) * w)
                        };
                        let ids_t = self.work.selected_ids.slice(t * k_used..(t + 1) * k_used);
                        let w_t = self
                            .work
                            .selected_weights
                            .slice(t * k_used..(t + 1) * k_used);

                        let grid_u = matvec_grid(
                            self.matmul,
                            m.up_exps.kind,
                            m.up_exps.rows,
                            k_used as u32,
                            m.up_exps.width,
                        );
                        w4_launch!(
                            self,
                            moe_kernel,
                            grid_u,
                            &m.up_exps.bytes,
                            &m.up_exps.kind,
                            &in_t,
                            &mut self.work.moe_acts,
                            &m.up_exps.width,
                            &m.up_exps.rows,
                            &ids_t,
                            &1i32,
                            &0i32
                        );

                        let act_elems = (k_used * n_ff_exp) as i32;
                        w4_launch!(
                            self,
                            "w4_relu_sqr_inplace",
                            ((act_elems as u32).div_ceil(256), 1, 1),
                            &mut self.work.moe_acts,
                            &act_elems
                        );

                        let grid_d = matvec_grid(
                            self.matmul,
                            m.down_exps.kind,
                            m.down_exps.rows,
                            k_used as u32,
                            m.down_exps.width,
                        );
                        w4_launch!(
                            self,
                            moe_kernel,
                            grid_d,
                            &m.down_exps.bytes,
                            &m.down_exps.kind,
                            &self.work.moe_acts,
                            &mut self.work.moe_downs,
                            &m.down_exps.width,
                            &m.down_exps.rows,
                            &ids_t,
                            &1i32,
                            &1i32
                        );

                        if has_latent_up {
                            let mut dst_lat = self
                                .work
                                .latent_out
                                .slice_mut(t * moe_embd..(t + 1) * moe_embd);
                            w4_launch!(
                                self,
                                "w4_moe_combine",
                                ((moe_embd as u32).div_ceil(256), 1, 1),
                                &self.work.moe_downs,
                                &w_t,
                                &self.work.dummy_f32,
                                &self.work.dummy_f32,
                                &0i32,
                                &0i32,
                                &mut dst_lat,
                                &moe_embd_i32,
                                &k_used_i32
                            );
                        } else {
                            let sh_t = if has_shexp {
                                self.work.shexp_out.slice(t * w..(t + 1) * w)
                            } else {
                                self.work.dummy_f32.slice(0..1)
                            };
                            let has_sh_i32 = i32::from(has_shexp);
                            let mut dst_out = self.work.sub_out.slice_mut(t * w..(t + 1) * w);
                            w4_launch!(
                                self,
                                "w4_moe_combine",
                                ((w as u32).div_ceil(256), 1, 1),
                                &self.work.moe_downs,
                                &w_t,
                                &sh_t,
                                &self.work.dummy_f32,
                                &has_sh_i32,
                                &0i32,
                                &mut dst_out,
                                &w_i32,
                                &k_used_i32
                            );
                        }
                    }

                    if let Some(lu) = &m.latent_up {
                        w4_project!(
                            self,
                            lu,
                            &self.work.latent_out,
                            &mut self.work.sub_out,
                            count_i32
                        );
                        if has_shexp {
                            let tot = (count * w) as i32;
                            w4_launch!(
                                self,
                                "w4_add_inplace",
                                ((tot as u32).div_ceil(256), 1, 1),
                                &mut self.work.sub_out,
                                &self.work.shexp_out,
                                &tot
                            );
                        }
                    }
                }
                DevBlock::DenseFfn(d) => {
                    let ff_i32 = d.n_ff as i32;
                    let ff_elems = count_i32 * ff_i32;
                    w4_project!(
                        self,
                        &d.up,
                        &self.work.normed,
                        &mut self.work.shexp_act,
                        count_i32
                    );
                    if let Some(ub) = &d.up_b {
                        w4_launch!(
                            self,
                            "w4_add_row_bias",
                            ((ff_i32 as u32).div_ceil(256), count as u32, 1),
                            &mut self.work.shexp_act,
                            ub,
                            &ff_i32,
                            &count_i32
                        );
                    }
                    w4_launch!(
                        self,
                        "w4_relu_sqr_inplace",
                        ((ff_elems as u32).div_ceil(256), 1, 1),
                        &mut self.work.shexp_act,
                        &ff_elems
                    );
                    w4_project!(
                        self,
                        &d.down,
                        &self.work.shexp_act,
                        &mut self.work.sub_out,
                        count_i32
                    );
                    if let Some(db) = &d.down_b {
                        w4_launch!(
                            self,
                            "w4_add_row_bias",
                            ((w as u32).div_ceil(256), count as u32, 1),
                            &mut self.work.sub_out,
                            db,
                            &w_i32,
                            &count_i32
                        );
                    }
                }
            }

            let next_norm_bytes = if il + 1 < self.params.layers {
                &self.layers[il + 1].norm.bytes
            } else {
                &self.output_norm.bytes
            };
            w4_launch!(
                self,
                "w4_add_rms_norm",
                (count as u32, 1, 1),
                &mut self.work.x,
                &self.work.sub_out,
                next_norm_bytes,
                &mut self.work.normed,
                &w_i32,
                &eps
            );
        }
        Ok(())
    }

    /// Logits of row `row` of the last chunk.
    fn launch_head(&mut self, row: usize) -> Result<()> {
        let w = self.params.width;
        let last_normed = self.work.normed.slice(row * w..(row + 1) * w);
        let head = self.output.as_ref().unwrap_or(&self.embedding);
        w4_project!(self, head, &last_normed, &mut self.work.logits, 1);
        Ok(())
    }

    fn launch_argmax(&mut self) -> Result<()> {
        let vocab_i32 = self.params.vocab as i32;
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
        Ok(())
    }

    /// Captures one greedy decode step of the active slot. Nothing runs on the device.
    fn capture_decode_graph(&mut self) -> Result<CudaGraph> {
        if self.stream.cu_stream().is_null() || self.stream.context().is_event_tracking() {
            return Err(failure(
                "Nemotron-H decode graph capture requires a dedicated stream with event tracking disabled",
            ));
        }
        self.stream.synchronize().map_err(failure)?;
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(failure)?;
        let launched = self
            .launch_layers(1, 0, true)
            .and_then(|()| self.launch_head(0))
            .and_then(|()| self.launch_argmax());
        // End the capture even after a failed launch, so the stream stays usable.
        let captured = self
            .stream
            .end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
            .map_err(failure);
        launched?;
        captured?.ok_or_else(|| failure("Nemotron-H decode graph capture was empty"))
    }

    /// One greedy decode step through the slot's captured graph, up to `work.argmax_out`.
    fn replay_decode(&mut self, token: i32, position: usize) -> Result<()> {
        let slot_idx = self.active_slot;
        if self.slots[slot_idx].decode_graph.is_none() {
            let graph = self.capture_decode_graph()?;
            self.slots[slot_idx].decode_graph = Some(graph);
        }
        self.stream
            .memcpy_htod(&[token], &mut self.work.tokens.slice_mut(0..1))
            .map_err(failure)?;
        self.stream
            .memcpy_htod(&[position as i32], &mut self.work.decode_pos)
            .map_err(failure)?;
        self.slots[slot_idx]
            .decode_graph
            .as_ref()
            .ok_or_else(|| failure("Nemotron-H decode graph missing"))?
            .launch()
            .map_err(failure)
    }

    fn run_eval(&mut self, tokens: &[i32], position: u32, copy_logits: bool) -> Result<()> {
        let slot_idx = self.active_slot;
        self.slots[slot_idx]
            .state
            .begin(tokens, position, &self.info)?;
        self.slots[slot_idx].sampled_token = None;

        let replay = self.use_decode_graph
            && !copy_logits
            && tokens.len() == 1
            && position as usize + 1 > SINGLE_PASS_KEYS;
        if replay {
            self.replay_decode(tokens[0], position as usize)?;
        } else {
            self.launch_eval(tokens, position as usize)?;
            if !copy_logits {
                self.launch_argmax()?;
            }
        }
        self.finish_eval(tokens.len(), position as usize, copy_logits)
    }

    /// All chunks of `tokens`, then the logits of the last one.
    fn launch_eval(&mut self, tokens: &[i32], position: usize) -> Result<()> {
        let mut offset = 0usize;
        let mut last_count = 0usize;
        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(self.capacity);
            self.forward_chunk(&tokens[offset..offset + take], position + offset)?;
            offset += take;
            last_count = take;
        }
        self.launch_head(last_count - 1)
    }

    /// Reads back the logits or the sampled token and advances the slot.
    fn finish_eval(&mut self, count: usize, position: usize, copy_logits: bool) -> Result<()> {
        let slot_idx = self.active_slot;
        if copy_logits {
            let host_logits = &mut self.slots[slot_idx].logits;
            self.stream
                .memcpy_dtoh(&self.work.logits, host_logits)
                .map_err(failure)?;
            if host_logits.iter().any(|x| !x.is_finite()) {
                self.slots[slot_idx].state.failed = true;
                return Err(Error::Backend("nonfinite Nemotron-H CUDA logits".into()));
            }
        } else {
            self.stream
                .memcpy_dtoh(&self.work.argmax_out, &mut self.pinned_tok)
                .map_err(failure)?;
            let tok = self.pinned_tok.as_slice().map_err(failure)?[0];
            if tok < 0 || tok as usize >= self.params.vocab {
                self.slots[slot_idx].state.failed = true;
                return Err(Error::Backend(
                    "nonfinite Nemotron-H CUDA logits during argmax".into(),
                ));
            }
            self.slots[slot_idx].sampled_token = Some(tok);
        }

        let new_pos = position + count;
        self.memory.kv_live_bytes =
            (self.num_attn_layers * 2 * new_pos * self.kv_width_per_attn * 4) as u64;
        self.slots[slot_idx].state.finish(count);
        Ok(())
    }
}

impl Backend for NemotronHCuda {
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
        let w = self.params.width;
        let mut out = vec![0.0f32; w];
        let last_normed = self.work.normed.slice((last_count - 1) * w..last_count * w);
        self.stream
            .memcpy_dtoh(&last_normed, &mut out)
            .map_err(failure)?;
        if out.iter().any(|x| !x.is_finite()) {
            return Err(Error::Backend("nonfinite Nemotron-H CUDA embedding".into()));
        }
        l2_normalize(&mut out);
        self.reset()?;
        Ok(out)
    }
}

impl SlotBackend for NemotronHCuda {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_splits_cover_keys_within_the_workspace() {
        assert_eq!(decode_splits(0), 1);
        assert_eq!(decode_splits(15), 1);
        assert_eq!(decode_splits(16), 2);
        assert_eq!(decode_splits(2047), ATTN_MAX_SPLITS);
        assert_eq!(decode_splits(1 << 20), ATTN_MAX_SPLITS);
        for pos in 0..4096 {
            // Integer form used by `w4_decode_splits` on the device.
            assert_eq!(decode_splits(pos), ((pos + 16) / 16).min(ATTN_MAX_SPLITS));
            assert!(decode_splits(pos) <= decode_splits(pos + 1));
        }
    }

    #[test]
    fn decode_graph_kernels_are_preloaded_in_wave4() {
        for kernel in [
            "prefill_embedding",
            "w4_rms_norm",
            "w4_matvec_fast",
            "matvec",
            "w4_mamba2_conv_silu",
            "w4_mamba2_scan",
            "w4_grouped_rms_norm_inplace",
            "w4_add_row_bias",
            "w4_store_kv_nope_graph",
            "w4_attend_split_decode_graph",
            "w4_attend_combine_decode_graph",
            "w4_moe_router_topk",
            "w4_relu_sqr_inplace",
            "w4_moe_combine",
            "w4_add_inplace",
            "w4_add_rms_norm",
            "w4_argmax_stage1",
            "w4_argmax_stage2",
        ] {
            assert!(
                super::super::WAVE4_KERNELS.contains(&kernel),
                "capture-path kernel {kernel} missing from WAVE4_KERNELS"
            );
        }
    }

    /// The position-from-memory kernels with a fixed grid give the bytes of the eager ones.
    #[test]
    fn graph_attention_kernels_match_eager_bits() {
        let cuda = CudaContext::new(0).unwrap();
        let stream = cuda.default_stream();
        let f = compile_wave4_functions(&cuda, 12, 0, None, KvFormat::F32).unwrap();
        let (heads, kv_heads, dim, context) = (8usize, 2usize, 128usize, 2304usize);
        let kv_w = kv_heads * dim;
        let wave = |n: usize, m: usize| -> Vec<f32> {
            (0..n).map(|i| ((i * m % 2003) as f32 - 1001.0) / 700.0).collect()
        };
        let d_q = stream.clone_htod(&wave(heads * dim, 37)).unwrap();
        let d_k = stream.clone_htod(&wave(kv_w, 61)).unwrap();
        let d_v = stream.clone_htod(&wave(kv_w, 83)).unwrap();
        let keys = wave(context * kv_w, 101);
        let values = wave(context * kv_w, 113);
        let (heads_i, kv_heads_i, dim_i, kv_w_i) =
            (heads as i32, kv_heads as i32, dim as i32, kv_w as i32);
        let max_splits = decode_splits(context - 1);
        let grid = |x: usize, y: usize| LaunchConfig {
            grid_dim: (x as u32, y as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        for pos in [16usize, 31, 32, 700, 2047, 2048, 2303] {
            let mut outputs = Vec::new();
            for graph in [false, true] {
                let mut d_keys = stream.clone_htod(&keys).unwrap();
                let mut d_values = stream.clone_htod(&values).unwrap();
                let mut partials = stream
                    .alloc_zeros::<f32>(heads * ATTN_MAX_SPLITS * (dim + 2))
                    .unwrap();
                let mut out = stream.alloc_zeros::<f32>(heads * dim).unwrap();
                let pos_i = pos as i32;
                let d_pos = stream.clone_htod(&[pos_i]).unwrap();
                let splits = if graph { max_splits } else { decode_splits(pos) };
                let splits_i = splits as i32;
                let name = |eager, replay| &f[if graph { replay } else { eager }];

                let mut b =
                    stream.launch_builder(name("w4_store_kv_nope", "w4_store_kv_nope_graph"));
                b.arg(&d_k).arg(&d_v).arg(&mut d_keys).arg(&mut d_values).arg(&kv_w_i);
                if graph {
                    b.arg(&d_pos);
                } else {
                    b.arg(&pos_i).arg(&1i32);
                }
                unsafe { b.launch(grid(kv_w.div_ceil(256), 1)) }.unwrap();

                let mut b = stream.launch_builder(name(
                    "w4_attend_split_decode",
                    "w4_attend_split_decode_graph",
                ));
                b.arg(&d_q).arg(&d_keys).arg(&d_values).arg(&mut partials);
                b.arg(&heads_i).arg(&kv_heads_i).arg(&dim_i);
                if graph {
                    b.arg(&d_pos);
                } else {
                    b.arg(&pos_i);
                }
                b.arg(&splits_i);
                unsafe { b.launch(grid(heads, splits)) }.unwrap();

                let mut b = stream.launch_builder(name(
                    "w4_attend_combine_decode",
                    "w4_attend_combine_decode_graph",
                ));
                b.arg(&partials).arg(&mut out).arg(&dim_i);
                if graph {
                    b.arg(&d_pos).arg(&splits_i);
                } else {
                    b.arg(&splits_i).arg(&0i32);
                }
                unsafe { b.launch(grid(heads, 1)) }.unwrap();
                let bits: Vec<u32> = [&out, &d_keys, &d_values]
                    .into_iter()
                    .flat_map(|s| stream.clone_dtoh(s).unwrap())
                    .map(f32::to_bits)
                    .collect();
                outputs.push(bits);
            }
            assert!(outputs[0] == outputs[1], "position {pos}: graph kernels differ");
        }
    }
}
