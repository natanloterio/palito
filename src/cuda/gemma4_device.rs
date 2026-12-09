//! Native CUDA + NVRTC execution for `general.architecture = "gemma4"` (`e2b`, `e4b`,
//! `12b`, `26b`, `medgemma2`) and `general.architecture = "gemma-embedding2"` (`embeddinggemma-2`).
//!
//! Features:
//! - Streaming deferred disk->GPU upload (`Gguf::open_deferred`) for minimal Host RSS.
//! - `shared_kv_layers` KV cache aliasing: zero duplicate KV VRAM allocated on shared layers.
//! - GPU-resident Per-Layer Embeddings (PLE), dual SWA/global attention & proportional RoPE,
//!   parallel Dense + 128-expert top-8 MoE (`26b`), fast `matvec_packed_rows` + Split-K decode
//!   + device argmax (`evaluate_for_sampling`), and `SlotBackend` (`--parallel 1..=64`).

use crate::cuda::{
    Backend, CompileOptions, CudaContext, CudaFunction, CudaMatmul, CudaOptions, CudaSlice,
    CudaStream, DeviceTensor, HashMap, LaunchConfig, PushKernelArg, cache, failure, matvec_grid,
    result as cuda_result, sys,
};
use crate::reference::gemma4::{
    Gemma4, Gemma4MoeExperts, Gemma4Params,
};
use crate::reference::state::{State, greedy};
use crate::{
    Config, Error, Result,
    backend::{MemoryUsage, ModelInfo, l2_normalize},
    gguf::{Gguf, Storage, Tensor},
    slots::SlotBackend,
    tokenizer::Tokenizer,
    transformer::invalid,
};
use cudarc::driver::PinnedHostSlice;
use std::{path::Path, sync::Arc};

const ATTN_MAX_SPLITS: usize = 128;
const ARGMAX_BLOCKS: usize = 248;

enum DeviceMoeExperts {
    FusedGateUp(DeviceTensor),
    Split { gate: DeviceTensor, up: DeviceTensor },
}

struct DeviceMoe {
    router_proj: DeviceTensor,
    router_scale: DeviceTensor,
    pre_ffw_norm_2: DeviceTensor,
    post_ffw_norm_1: DeviceTensor,
    post_ffw_norm_2: DeviceTensor,
    experts: DeviceMoeExperts,
    down_exps: DeviceTensor,
    down_exps_scale: Option<CudaSlice<f32>>,
}

struct DeviceLayerPle {
    inp_gate: DeviceTensor,
    proj: DeviceTensor,
    post_norm: DeviceTensor,
}

struct DeviceKvWeights {
    wk: DeviceTensor,
    wv: Option<DeviceTensor>,
    k_norm: DeviceTensor,
}

struct DeviceLayer {
    attn_norm: DeviceTensor,
    wq: DeviceTensor,
    kv: Option<DeviceKvWeights>,
    q_norm: DeviceTensor,
    wo: DeviceTensor,
    post_attn_norm: DeviceTensor,
    ffn_norm: DeviceTensor,
    ffn_gate: DeviceTensor,
    ffn_up: DeviceTensor,
    ffn_down: DeviceTensor,
    post_ffw_norm: DeviceTensor,
    moe: Option<DeviceMoe>,
    ple: Option<DeviceLayerPle>,
    layer_output_scale: Option<f32>,
}

struct DeviceModelPle {
    tok_embd: Option<DeviceTensor>,
    model_proj: DeviceTensor,
    proj_norm: DeviceTensor,
}

struct SlotKvCache {
    /// Indexed `0..first_shared_kv_layer` (empty for `gemma-embedding2`).
    keys: Vec<CudaSlice<f32>>,
    values: Vec<CudaSlice<f32>>,
    logits: Vec<f32>,
    sampled_token: Option<i32>,
    state: State,
}

struct Work {
    tokens: CudaSlice<i32>,
    zero_ids: CudaSlice<i32>,
    x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    ple_all: CudaSlice<f32>,
    ple_gated: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    embed_k: CudaSlice<f32>,
    embed_v: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    mlp_normed: CudaSlice<f32>,
    moe_in: CudaSlice<f32>,
    router_in: CudaSlice<f32>,
    router_logits: CudaSlice<f32>,
    selected_ids: CudaSlice<i32>,
    selected_weights: CudaSlice<f32>,
    moe_gate_up: CudaSlice<f32>,
    moe_acts: CudaSlice<f32>,
    moe_downs: CudaSlice<f32>,
    moe_out: CudaSlice<f32>,
    attn_partials: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    pooled: CudaSlice<f32>,
    argmax_scores: CudaSlice<f32>,
    argmax_ids: CudaSlice<i32>,
    argmax_out: CudaSlice<i32>,
    dummy_f32: CudaSlice<f32>,
}

pub(in crate::cuda) struct Gemma4Cuda {
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    info: ModelInfo,
    memory: MemoryUsage,
    tokenizer: Result<Tokenizer>,
    eog: Vec<i32>,
    params: Gemma4Params,
    matmul: CudaMatmul,
    embedding: DeviceTensor,
    output_norm: DeviceTensor,
    output: Option<DeviceTensor>,
    rope_freqs: Option<CudaSlice<f32>>,
    ple: Option<DeviceModelPle>,
    layers: Vec<DeviceLayer>,
    slots: Vec<SlotKvCache>,
    active_slot: usize,
    work: Work,
    pinned_tok: PinnedHostSlice<i32>,
    capacity: usize,
}

impl Drop for Gemma4Cuda {
    fn drop(&mut self) {
        self.stream.context().record_err(self.stream.synchronize());
    }
}

macro_rules! g4_launch {
    ($self:ident, $name:expr, $grid:expr; $threads:expr, $($arg:expr),+ $(,)?) => {{
        let cfg = LaunchConfig {
            grid_dim: $grid,
            block_dim: ($threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = $self.stream.launch_builder(&$self.functions[$name]);
        $(args.arg($arg);)+
        unsafe { args.launch(cfg) }.map_err(failure)?;
    }};
    ($self:ident, $name:expr, $grid:expr, $($arg:expr),+ $(,)?) => {{
        g4_launch!($self, $name, $grid; 256, $($arg),+)
    }};
}

macro_rules! g4_project {
    ($self:ident, $t:expr, $x:expr, $y:expr, $n:expr) => {{
        let t: &DeviceTensor = $t;
        let n_i32: i32 = $n;
        if n_i32 == 1 {
            let kernel = if $self.matmul.f32_tiled() {
                "matvec_packed_rows"
            } else {
                "matvec"
            };
            let grid = matvec_grid($self.matmul, t.kind, t.rows, 1, t.width);
            g4_launch!(
                $self,
                kernel,
                grid,
                &t.bytes,
                &t.kind,
                $x,
                $y,
                &t.width,
                &t.rows,
                &$self.work.zero_ids,
                &0i32,
                &0i32
            );
        } else if n_i32 >= 8 {
            g4_launch!(
                $self,
                "prefill_matmul_8",
                (t.rows as u32, (n_i32 as u32).div_ceil(8), 1),
                &t.bytes,
                &t.kind,
                $x,
                $y,
                &t.width,
                &t.rows,
                &n_i32
            );
        } else {
            g4_launch!(
                $self,
                "prefill_matmul",
                (t.rows as u32, (n_i32 as u32).div_ceil(4), 1),
                &t.bytes,
                &t.kind,
                $x,
                $y,
                &t.width,
                &t.rows,
                &n_i32
            );
        }
    }};
}

pub(in crate::cuda) fn open(
    path: &Path,
    config: &Config,
    options: CudaOptions,
) -> Result<Box<dyn Backend>> {
    Ok(Box::new(Gemma4Cuda::open_impl(path, config, options)?))
}

pub(in crate::cuda) fn open_slots(
    path: &Path,
    config: &Config,
    options: CudaOptions,
) -> Result<Box<dyn SlotBackend>> {
    Ok(Box::new(Gemma4Cuda::open_impl(path, config, options)?))
}

fn kv_floats_per_slot(params: &Gemma4Params, context: usize) -> usize {
    if params.is_embedding {
        return 0;
    }
    (0..params.first_shared_kv_layer)
        .map(|il| 2 * context * params.kv_width(il))
        .sum()
}

impl Gemma4Cuda {
    fn open_impl(path: &Path, config: &Config, options: CudaOptions) -> Result<Self> {
        config.validate()?;
        if options.sparse_kv_tokens.is_some() {
            return Err(invalid("--sparse-kv is not supported for gemma4 models"));
        }
        if options.slots == 0 || options.slots > crate::slots::MAX_SLOTS {
            return Err(invalid(format!(
                "slots must be between 1 and {}",
                crate::slots::MAX_SLOTS
            )));
        }
        if !cfg!(target_os = "linux") || config.context_tokens > 65535 {
            return Err(invalid(
                "Gemma 4 CUDA requires Linux and context <= 65535",
            ));
        }

        let gguf = Gguf::open_deferred(path)?;
        let mut model = Gemma4::load(gguf, config, false)?;

        let tensor_bytes = |t: &Tensor| -> u64 {
            match &t.storage {
                Storage::F32(v) => (v.len() * 4) as u64,
                Storage::Packed { bytes, .. } => bytes.len() as u64,
                Storage::DeferredPacked { length, .. } => *length as u64,
            }
        };
        let mut weight_bytes_gpu = tensor_bytes(&model.embedding)
            + tensor_bytes(&model.output_norm)
            + model.output.as_ref().map_or(0, tensor_bytes);
        if let Some(ple) = &model.ple {
            weight_bytes_gpu += ple.tok_embd.as_ref().map_or(0, tensor_bytes)
                + tensor_bytes(&ple.model_proj)
                + tensor_bytes(&ple.proj_norm);
        }
        for l in &model.layers {
            weight_bytes_gpu += tensor_bytes(&l.attn_norm)
                + tensor_bytes(&l.wq)
                + tensor_bytes(&l.q_norm)
                + tensor_bytes(&l.wo)
                + tensor_bytes(&l.post_attn_norm)
                + tensor_bytes(&l.ffn_norm)
                + tensor_bytes(&l.ffn_gate)
                + tensor_bytes(&l.ffn_up)
                + tensor_bytes(&l.ffn_down)
                + tensor_bytes(&l.post_ffw_norm);
            if let Some(kv) = &l.kv {
                weight_bytes_gpu += tensor_bytes(&kv.wk)
                    + kv.wv.as_ref().map_or(0, tensor_bytes)
                    + tensor_bytes(&kv.k_norm);
            }
            if let Some(m) = &l.moe {
                weight_bytes_gpu += tensor_bytes(&m.router_proj)
                    + tensor_bytes(&m.router_scale)
                    + tensor_bytes(&m.pre_ffw_norm_2)
                    + tensor_bytes(&m.post_ffw_norm_1)
                    + tensor_bytes(&m.post_ffw_norm_2)
                    + tensor_bytes(&m.down_exps);
                match &m.experts {
                    Gemma4MoeExperts::FusedGateUp(gu) => weight_bytes_gpu += tensor_bytes(gu),
                    Gemma4MoeExperts::Split { gate, up } => {
                        weight_bytes_gpu += tensor_bytes(gate) + tensor_bytes(up);
                    }
                }
            }
            if let Some(p) = &l.ple {
                weight_bytes_gpu +=
                    tensor_bytes(&p.inp_gate) + tensor_bytes(&p.proj) + tensor_bytes(&p.post_norm);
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
        let max_qw = (0..p.layers).map(|il| p.q_width(il)).max().unwrap_or(p.width);
        let max_kvw = (0..p.layers).map(|il| p.kv_width(il)).max().unwrap_or(p.width);
        let max_ffn = p.ffn_hidden.iter().copied().max().unwrap_or(p.width);
        let max_ffn_exp = p.ffn_exp_hidden.iter().copied().max().unwrap_or(0);
        let max_head_dim = p.key_length.max(p.key_length_swa);
        let max_heads = p.heads.iter().copied().max().unwrap_or(1);

        let mut context = config.context_tokens as usize;
        let capacity = if p.is_embedding {
            // Bidirectional embedding evaluates the entire sequence in one pass; cap default 262k
            // workspace to 8192 when fitting, or exact explicit context_tokens when smaller.
            if options.fit_context {
                context = context.min(8192);
            }
            context.max(1)
        } else {
            (config.prefill_chunk.min(512) as usize).max(1)
        };

        let ple_row = p.layers * p.d_ple;
        let has_moe = p.n_expert > 0;
        let calc_work_bytes = |cap: usize| -> u64 {
            let mut floats = cap * (3 * p.width + max_qw + 2 * max_kvw + 2 * max_ffn);
            if p.d_ple > 0 {
                floats += cap * (ple_row + p.d_ple);
            }
            if p.is_embedding {
                floats += 2 * cap * max_kvw + cap * p.out_dim + p.out_dim;
            } else {
                floats += max_heads * ATTN_MAX_SPLITS * (max_head_dim + 2) + p.vocab;
            }
            if has_moe {
                floats += cap * (3 * p.width + p.n_expert + p.n_expert_used + p.width)
                    + p.n_expert_used * (3 * max_ffn_exp + p.width);
            }
            (floats * 4 + cap * 8 + 4096) as u64
        };

        let mut work_bytes_gpu = calc_work_bytes(capacity);
        let mut slot_kv_bytes = 4 * kv_floats_per_slot(p, context) as u64;

        if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes > budget {
            if options.fit_context && !p.is_embedding {
                while context > 256
                    && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes
                        > budget
                {
                    context = (context / 2).max(256);
                    slot_kv_bytes = 4 * kv_floats_per_slot(p, context) as u64;
                }
            }
            if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes > budget {
                return Err(invalid(format!(
                    "Gemma 4 CUDA requires {} bytes (budget {} bytes)",
                    weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes,
                    budget
                )));
            }
        }
        if p.is_embedding {
            work_bytes_gpu = calc_work_bytes(capacity);
        }

        model.info.context_tokens = context as u32;
        model.info.batch_tokens = model.info.batch_tokens.min(context as u32);
        model.info.backend = "rust-cuda".into();

        let ptx = cache::compile(
            options.kernel_cache_dir.as_deref(),
            concat!(
                "#define CUDA_PACKED_DECODE\n",
                include_str!("kernels.cu"),
                "\n",
                include_str!("prefill.cu"),
                "\n",
                include_str!("gemma4.cu")
            ),
            CompileOptions {
                fmad: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )?;
        let module = cuda.load_module(ptx).map_err(failure)?;
        let mut functions = HashMap::new();
        for name in [
            "prefill_embedding",
            "matvec",
            "matvec_packed_rows",
            "prefill_matmul",
            "prefill_matmul_8",
            "g4_scale_inplace",
            "g4_add_inplace",
            "g4_rms_norm",
            "g4_rms_norm_inplace",
            "g4_post_norm_add",
            "g4_post_norm_add_norm",
            "g4_ple_combine",
            "g4_ple_geglu",
            "g4_geglu",
            "g4_fused_geglu",
            "g4_q_norm_rope",
            "g4_kv_norm_rope_cache",
            "g4_attend_batch",
            "g4_attend_split_decode",
            "g4_attend_combine_decode",
            "g4_router_prep",
            "g4_router_topk_softmax",
            "g4_moe_combine_scale",
            "g4_softcap",
            "g4_mean_pool",
            "g4_argmax_stage1",
            "g4_argmax_stage2",
        ] {
            functions.insert(name, module.load_function(name).map_err(failure)?);
        }

        let stream = cuda.default_stream();
        let mut staging = Vec::new();
        let mut upload = |t: Tensor| DeviceTensor::upload_with_staging(t, &stream, &mut staging);

        let embedding = upload(model.embedding)?;
        let output_norm = upload(model.output_norm)?;
        let output = model.output.map(&mut upload).transpose()?;
        let rope_freqs = model
            .rope_freqs
            .map(|vals| stream.clone_htod(&vals).map_err(failure))
            .transpose()?;
        let ple = match model.ple {
            Some(ple_m) => Some(DeviceModelPle {
                tok_embd: ple_m.tok_embd.map(&mut upload).transpose()?,
                model_proj: upload(ple_m.model_proj)?,
                proj_norm: upload(ple_m.proj_norm)?,
            }),
            None => None,
        };

        let mut layers = Vec::with_capacity(model.layers.len());
        for l in model.layers {
            let kv = match l.kv {
                Some(kv_w) => Some(DeviceKvWeights {
                    wk: upload(kv_w.wk)?,
                    wv: kv_w.wv.map(&mut upload).transpose()?,
                    k_norm: upload(kv_w.k_norm)?,
                }),
                None => None,
            };
            let moe = match l.moe {
                Some(m) => {
                    let experts = match m.experts {
                        Gemma4MoeExperts::FusedGateUp(gu) => {
                            DeviceMoeExperts::FusedGateUp(upload(gu)?)
                        }
                        Gemma4MoeExperts::Split { gate, up } => DeviceMoeExperts::Split {
                            gate: upload(gate)?,
                            up: upload(up)?,
                        },
                    };
                    let down_exps_scale = m
                        .down_exps_scale
                        .map(|s| stream.clone_htod(&s).map_err(failure))
                        .transpose()?;
                    Some(DeviceMoe {
                        router_proj: upload(m.router_proj)?,
                        router_scale: upload(m.router_scale)?,
                        pre_ffw_norm_2: upload(m.pre_ffw_norm_2)?,
                        post_ffw_norm_1: upload(m.post_ffw_norm_1)?,
                        post_ffw_norm_2: upload(m.post_ffw_norm_2)?,
                        experts,
                        down_exps: upload(m.down_exps)?,
                        down_exps_scale,
                    })
                }
                None => None,
            };
            let layer_ple = match l.ple {
                Some(pl) => Some(DeviceLayerPle {
                    inp_gate: upload(pl.inp_gate)?,
                    proj: upload(pl.proj)?,
                    post_norm: upload(pl.post_norm)?,
                }),
                None => None,
            };
            layers.push(DeviceLayer {
                attn_norm: upload(l.attn_norm)?,
                wq: upload(l.wq)?,
                kv,
                q_norm: upload(l.q_norm)?,
                wo: upload(l.wo)?,
                post_attn_norm: upload(l.post_attn_norm)?,
                ffn_norm: upload(l.ffn_norm)?,
                ffn_gate: upload(l.ffn_gate)?,
                ffn_up: upload(l.ffn_up)?,
                ffn_down: upload(l.ffn_down)?,
                post_ffw_norm: upload(l.post_ffw_norm)?,
                moe,
                ple: layer_ple,
                layer_output_scale: l.layer_output_scale,
            });
        }
        drop(staging);

        let alloc_f32 = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(failure);
        let alloc_i32 = |n: usize| stream.alloc_zeros::<i32>(n.max(1)).map_err(failure);

        let mut slots = Vec::with_capacity(options.slots as usize);
        for _ in 0..options.slots {
            let mut keys = Vec::new();
            let mut values = Vec::new();
            if !model.params.is_embedding {
                for il in 0..model.params.first_shared_kv_layer {
                    let elems = context * model.params.kv_width(il);
                    keys.push(alloc_f32(elems)?);
                    values.push(alloc_f32(elems)?);
                }
            }
            let logit_len = if model.params.is_embedding {
                1
            } else {
                model.params.vocab
            };
            slots.push(SlotKvCache {
                keys,
                values,
                logits: vec![0.0; logit_len],
                sampled_token: None,
                state: State::default(),
            });
        }

        let p = &model.params;
        let logits_elems = if p.is_embedding {
            capacity * p.out_dim
        } else {
            p.vocab
        };
        let work = Work {
            tokens: alloc_i32(capacity)?,
            zero_ids: alloc_i32(1)?,
            x: alloc_f32(capacity * p.width)?,
            normed: alloc_f32(capacity * p.width)?,
            ple_all: alloc_f32(if p.d_ple > 0 { capacity * ple_row } else { 1 })?,
            ple_gated: alloc_f32(if p.d_ple > 0 { capacity * p.d_ple } else { 1 })?,
            q: alloc_f32(capacity * max_qw)?,
            k: alloc_f32(capacity * max_kvw)?,
            v: alloc_f32(capacity * max_kvw)?,
            embed_k: alloc_f32(if p.is_embedding {
                capacity * max_kvw
            } else {
                1
            })?,
            embed_v: alloc_f32(if p.is_embedding {
                capacity * max_kvw
            } else {
                1
            })?,
            attended: alloc_f32(capacity * max_qw)?,
            proj: alloc_f32(capacity * p.width)?,
            gate: alloc_f32(capacity * max_ffn)?,
            up: alloc_f32(capacity * max_ffn)?,
            mlp_normed: alloc_f32(if has_moe { capacity * p.width } else { 1 })?,
            moe_in: alloc_f32(if has_moe { capacity * p.width } else { 1 })?,
            router_in: alloc_f32(if has_moe { capacity * p.width } else { 1 })?,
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
                p.n_expert_used * 2 * max_ffn_exp
            } else {
                1
            })?,
            moe_acts: alloc_f32(if has_moe {
                p.n_expert_used * max_ffn_exp
            } else {
                1
            })?,
            moe_downs: alloc_f32(if has_moe {
                p.n_expert_used * p.width
            } else {
                1
            })?,
            moe_out: alloc_f32(if has_moe { capacity * p.width } else { 1 })?,
            attn_partials: alloc_f32(if p.is_embedding {
                1
            } else {
                max_heads * ATTN_MAX_SPLITS * (max_head_dim + 2)
            })?,
            logits: alloc_f32(logits_elems)?,
            pooled: alloc_f32(if p.is_embedding { p.out_dim } else { 1 })?,
            argmax_scores: alloc_f32(ARGMAX_BLOCKS)?,
            argmax_ids: alloc_i32(ARGMAX_BLOCKS)?,
            argmax_out: alloc_i32(1)?,
            dummy_f32: alloc_f32(1)?,
        };

        let pinned_tok = unsafe { cuda.alloc_pinned::<i32>(1) }.map_err(failure)?;
        stream.synchronize().map_err(failure)?;

        let memory = MemoryUsage {
            allocation_domain: "device",
            weights_allocated_bytes: weight_bytes_gpu,
            kv_allocated_bytes: (options.slots as u64) * slot_kv_bytes,
            kv_live_bytes: 0,
            workspace_allocated_bytes: work_bytes_gpu,
            logits_allocated_bytes: (logits_elems * 4) as u64,
            token_state_allocated_bytes: 0,
            prefix_capacity_bytes: 0,
            prefix_allocated_bytes: 0,
            worker_scratch_bound_bytes: 0,
            numerical_reservation_bytes: 0,
        };

        Ok(Self {
            stream,
            functions,
            info: model.info,
            memory,
            tokenizer: model.tokenizer,
            eog: model.eog,
            params: model.params,
            matmul: options.matmul,
            embedding,
            output_norm,
            output,
            rope_freqs,
            ple,
            layers,
            slots,
            active_slot: 0,
            work,
            pinned_tok,
            capacity,
        })
    }

    fn forward_chunk(&mut self, chunk: &[i32], start_pos: usize) -> Result<()> {
        let count = chunk.len();
        let count_i32 = count as i32;
        let w = self.params.width;
        let w_i32 = w as i32;
        let eps = self.params.epsilon;

        self.stream
            .memcpy_htod(chunk, &mut self.work.tokens.slice_mut(0..count))
            .map_err(failure)?;

        // 1. Embedding lookup + sqrt(width) scale
        g4_launch!(
            self,
            "prefill_embedding",
            ((w as u32).div_ceil(256), count as u32, 1),
            &self.embedding.bytes,
            &self.embedding.kind,
            &self.work.tokens,
            &mut self.work.x,
            &w_i32
        );
        let total_x = (count * w) as i32;
        let emb_scale = (w as f32).sqrt();
        g4_launch!(
            self,
            "g4_scale_inplace",
            ((total_x as u32).div_ceil(256), 1, 1),
            &mut self.work.x,
            &total_x,
            &emb_scale
        );

        // 2. Model-level PLE inputs (if d_ple > 0)
        if let Some(ple_m) = &self.ple {
            let d_ple = self.params.d_ple;
            let ple_row = self.params.layers * d_ple;
            let total_ple = (count * ple_row) as i32;
            g4_project!(
                self,
                &ple_m.model_proj,
                &self.work.x,
                &mut self.work.ple_all,
                count_i32
            );
            let inv_sqrt_w = (w as f32).sqrt().recip();
            g4_launch!(
                self,
                "g4_scale_inplace",
                ((total_ple as u32).div_ceil(256), 1, 1),
                &mut self.work.ple_all,
                &total_ple,
                &inv_sqrt_w
            );
            let d_ple_i32 = d_ple as i32;
            // In-place RMSNorm across all `count * layers` slices of `d_ple`
            g4_launch!(
                self,
                "g4_rms_norm_inplace",
                ((count * self.params.layers) as u32, 1, 1),
                &mut self.work.ple_all,
                &ple_m.proj_norm.bytes,
                &d_ple_i32,
                &eps
            );
            if let Some(tok_embd) = &ple_m.tok_embd {
                let ple_row_i32 = ple_row as i32;
                g4_launch!(
                    self,
                    "g4_ple_combine",
                    ((ple_row as u32).div_ceil(256), count as u32, 1),
                    &mut self.work.ple_all,
                    &tok_embd.bytes,
                    &tok_embd.kind,
                    &self.work.tokens,
                    &ple_row_i32,
                    &d_ple_i32,
                    &count_i32
                );
            }
        }

        // 3. Layer loop
        let slot_idx = self.active_slot;
        let is_emb = self.params.is_embedding;
        let causal_i32 = i32::from(self.params.causal);
        let swa_win_i32 = self.params.sliding_window as i32;
        let start_pos_i32 = start_pos as i32;

        for il in 0..self.params.layers {
            let is_swa = self.params.is_swa[il];
            let is_swa_i32 = i32::from(is_swa);
            let head_dim = self.params.head_dim(il);
            let head_dim_i32 = head_dim as i32;
            let heads = self.params.heads[il];
            let heads_i32 = heads as i32;
            let kv_heads = self.params.kv_heads[il];
            let kv_heads_i32 = kv_heads as i32;
            let rope_base = if is_swa {
                self.params.rope_base_swa
            } else {
                self.params.rope_base
            };
            let (freqs_slice, has_freqs) = match (&self.rope_freqs, is_swa) {
                (Some(f), false) => (f, 1i32),
                _ => (&self.work.dummy_f32, 0i32),
            };

            g4_launch!(
                self,
                "g4_rms_norm",
                (count as u32, 1, 1),
                &self.work.x,
                &self.layers[il].attn_norm.bytes,
                &mut self.work.normed,
                &w_i32,
                &eps
            );

            g4_project!(
                self,
                &self.layers[il].wq,
                &self.work.normed,
                &mut self.work.q,
                count_i32
            );
            g4_launch!(
                self,
                "g4_q_norm_rope",
                (heads as u32, count as u32, 1),
                &mut self.work.q,
                &self.layers[il].q_norm.bytes,
                freqs_slice,
                &has_freqs,
                &heads_i32,
                &head_dim_i32,
                &start_pos_i32,
                &rope_base,
                &eps
            );

            if is_emb {
                let kv_w = self.layers[il].kv.as_ref().expect("KV weights");
                g4_project!(self, &kv_w.wk, &self.work.normed, &mut self.work.k, count_i32);
                let k_eq_v = if let Some(wv) = &kv_w.wv {
                    g4_project!(self, wv, &self.work.normed, &mut self.work.v, count_i32);
                    0i32
                } else {
                    1i32
                };
                g4_launch!(
                    self,
                    "g4_kv_norm_rope_cache",
                    (kv_heads as u32, count as u32, 1),
                    &self.work.k,
                    &self.work.v,
                    &k_eq_v,
                    &kv_w.k_norm.bytes,
                    freqs_slice,
                    &has_freqs,
                    &mut self.work.embed_k,
                    &mut self.work.embed_v,
                    &kv_heads_i32,
                    &head_dim_i32,
                    &0i32,
                    &rope_base,
                    &eps
                );
                g4_launch!(
                    self,
                    "g4_attend_batch",
                    (heads as u32, count as u32, 1),
                    &self.work.q,
                    &self.work.embed_k,
                    &self.work.embed_v,
                    &mut self.work.attended,
                    &heads_i32,
                    &kv_heads_i32,
                    &head_dim_i32,
                    &0i32,
                    &count_i32,
                    &is_swa_i32,
                    &swa_win_i32,
                    &0i32
                );
            } else {
                if self.params.has_kv(il) {
                    let kv_w = self.layers[il].kv.as_ref().expect("KV weights");
                    g4_project!(self, &kv_w.wk, &self.work.normed, &mut self.work.k, count_i32);
                    let k_eq_v = if let Some(wv) = &kv_w.wv {
                        g4_project!(self, wv, &self.work.normed, &mut self.work.v, count_i32);
                        0i32
                    } else {
                        1i32
                    };
                    let slot = &mut self.slots[slot_idx];
                    let k_cache = &mut slot.keys[il];
                    let v_cache = &mut slot.values[il];
                    let cfg = LaunchConfig {
                        grid_dim: (kv_heads as u32, count as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args = self
                        .stream
                        .launch_builder(&self.functions["g4_kv_norm_rope_cache"]);
                    let k_eq_v_arg = k_eq_v;
                    args.arg(&self.work.k);
                    args.arg(&self.work.v);
                    args.arg(&k_eq_v_arg);
                    args.arg(&kv_w.k_norm.bytes);
                    args.arg(freqs_slice);
                    args.arg(&has_freqs);
                    args.arg(k_cache);
                    args.arg(v_cache);
                    args.arg(&kv_heads_i32);
                    args.arg(&head_dim_i32);
                    args.arg(&start_pos_i32);
                    args.arg(&rope_base);
                    args.arg(&eps);
                    unsafe { args.launch(cfg) }.map_err(failure)?;
                }

                let donor = self.params.kv_source[il];
                let total_kv = (start_pos + count) as i32;
                let span = if is_swa {
                    (start_pos + 1).min(self.params.sliding_window)
                } else {
                    start_pos + 1
                };
                if count == 1 && span >= 128 {
                    let num_splits = span.div_ceil(16).min(ATTN_MAX_SPLITS) as i32;
                    {
                        let k_cache = &self.slots[slot_idx].keys[donor];
                        let v_cache = &self.slots[slot_idx].values[donor];
                        let cfg = LaunchConfig {
                            grid_dim: (heads as u32, num_splits as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args = self
                            .stream
                            .launch_builder(&self.functions["g4_attend_split_decode"]);
                        args.arg(&self.work.q);
                        args.arg(k_cache);
                        args.arg(v_cache);
                        args.arg(&mut self.work.attn_partials);
                        args.arg(&heads_i32);
                        args.arg(&kv_heads_i32);
                        args.arg(&head_dim_i32);
                        args.arg(&start_pos_i32);
                        args.arg(&is_swa_i32);
                        args.arg(&swa_win_i32);
                        args.arg(&num_splits);
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    }
                    g4_launch!(
                        self,
                        "g4_attend_combine_decode",
                        (heads as u32, 1, 1),
                        &self.work.attn_partials,
                        &mut self.work.attended,
                        &head_dim_i32,
                        &num_splits
                    );
                } else {
                    let k_cache = &self.slots[slot_idx].keys[donor];
                    let v_cache = &self.slots[slot_idx].values[donor];
                    let cfg = LaunchConfig {
                        grid_dim: (heads as u32, count as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args =
                        self.stream.launch_builder(&self.functions["g4_attend_batch"]);
                    args.arg(&self.work.q);
                    args.arg(k_cache);
                    args.arg(v_cache);
                    args.arg(&mut self.work.attended);
                    args.arg(&heads_i32);
                    args.arg(&kv_heads_i32);
                    args.arg(&head_dim_i32);
                    args.arg(&start_pos_i32);
                    args.arg(&total_kv);
                    args.arg(&is_swa_i32);
                    args.arg(&swa_win_i32);
                    args.arg(&causal_i32);
                    unsafe { args.launch(cfg) }.map_err(failure)?;
                }
            }

            // Attention output projection + fused post-attn norm + residual + pre-FFN norm
            g4_project!(
                self,
                &self.layers[il].wo,
                &self.work.attended,
                &mut self.work.proj,
                count_i32
            );
            g4_launch!(
                self,
                "g4_post_norm_add_norm",
                (count as u32, 1, 1),
                &mut self.work.x,
                &self.work.proj,
                &self.layers[il].post_attn_norm.bytes,
                &mut self.work.normed,
                &self.layers[il].ffn_norm.bytes,
                &w_i32,
                &eps
            );

            // Dense FFN (shared expert when MoE is present)
            let n_ff = self.params.ffn_hidden[il];
            let total_ff = (count * n_ff) as i32;
            g4_project!(
                self,
                &self.layers[il].ffn_gate,
                &self.work.normed,
                &mut self.work.gate,
                count_i32
            );
            g4_project!(
                self,
                &self.layers[il].ffn_up,
                &self.work.normed,
                &mut self.work.up,
                count_i32
            );
            g4_launch!(
                self,
                "g4_geglu",
                ((total_ff as u32).div_ceil(256), 1, 1),
                &mut self.work.gate,
                &self.work.up,
                &total_ff
            );
            g4_project!(
                self,
                &self.layers[il].ffn_down,
                &self.work.gate,
                &mut self.work.proj,
                count_i32
            );

            if let Some(moe) = &self.layers[il].moe {
                // Path 1 post-norm
                g4_launch!(
                    self,
                    "g4_rms_norm",
                    (count as u32, 1, 1),
                    &self.work.proj,
                    &moe.post_ffw_norm_1.bytes,
                    &mut self.work.mlp_normed,
                    &w_i32,
                    &eps
                );

                // Path 2 pre-norm + router logits + top-k
                g4_launch!(
                    self,
                    "g4_rms_norm",
                    (count as u32, 1, 1),
                    &self.work.x,
                    &moe.pre_ffw_norm_2.bytes,
                    &mut self.work.moe_in,
                    &w_i32,
                    &eps
                );
                g4_launch!(
                    self,
                    "g4_router_prep",
                    (count as u32, 1, 1),
                    &self.work.x,
                    &moe.router_scale.bytes,
                    &mut self.work.router_in,
                    &w_i32,
                    &eps
                );
                g4_project!(
                    self,
                    &moe.router_proj,
                    &self.work.router_in,
                    &mut self.work.router_logits,
                    count_i32
                );

                let n_exp_i32 = self.params.n_expert as i32;
                let k_used = self.params.n_expert_used;
                let k_used_i32 = k_used as i32;
                let n_ff_exp = self.params.ffn_exp_hidden[il];
                let n_ff_exp_i32 = n_ff_exp as i32;
                g4_launch!(
                    self,
                    "g4_router_topk_softmax",
                    (count as u32, 1, 1); 32,
                    &self.work.router_logits,
                    &mut self.work.selected_ids,
                    &mut self.work.selected_weights,
                    &n_exp_i32,
                    &k_used_i32
                );

                let moe_kernel = if self.matmul.f32_tiled() {
                    "matvec_packed_rows"
                } else {
                    "matvec"
                };

                for t in 0..count {
                    let in_t = self.work.moe_in.slice(t * w..(t + 1) * w);
                    let ids_t = self.work.selected_ids.slice(t * k_used..(t + 1) * k_used);
                    let w_t = self
                        .work
                        .selected_weights
                        .slice(t * k_used..(t + 1) * k_used);

                    match &moe.experts {
                        DeviceMoeExperts::FusedGateUp(gu) => {
                            let grid = matvec_grid(
                                self.matmul,
                                gu.kind,
                                gu.rows,
                                k_used as u32,
                                gu.width,
                            );
                            g4_launch!(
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
                            g4_launch!(
                                self,
                                "g4_fused_geglu",
                                ((n_ff_exp as u32).div_ceil(256), k_used as u32, 1),
                                &self.work.moe_gate_up,
                                &mut self.work.moe_acts,
                                &n_ff_exp_i32,
                                &k_used_i32
                            );
                        }
                        DeviceMoeExperts::Split { gate, up } => {
                            let grid = matvec_grid(
                                self.matmul,
                                gate.kind,
                                gate.rows,
                                k_used as u32,
                                gate.width,
                            );
                            g4_launch!(
                                self,
                                moe_kernel,
                                grid,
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
                            g4_launch!(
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
                            let total_exp = (k_used * n_ff_exp) as i32;
                            g4_launch!(
                                self,
                                "g4_geglu",
                                ((total_exp as u32).div_ceil(256), 1, 1),
                                &mut self.work.moe_acts,
                                &self.work.moe_gate_up,
                                &total_exp
                            );
                        }
                    }

                    let grid_d = matvec_grid(
                        self.matmul,
                        moe.down_exps.kind,
                        moe.down_exps.rows,
                        k_used as u32,
                        moe.down_exps.width,
                    );
                    g4_launch!(
                        self,
                        moe_kernel,
                        grid_d,
                        &moe.down_exps.bytes,
                        &moe.down_exps.kind,
                        &self.work.moe_acts,
                        &mut self.work.moe_downs,
                        &moe.down_exps.width,
                        &moe.down_exps.rows,
                        &ids_t,
                        &1i32,
                        &1i32
                    );

                    let (scale_buf, has_scale) = match &moe.down_exps_scale {
                        Some(s) => (s, 1i32),
                        None => (&self.work.dummy_f32, 0i32),
                    };
                    let mut out_t = self.work.moe_out.slice_mut(t * w..(t + 1) * w);
                    g4_launch!(
                        self,
                        "g4_moe_combine_scale",
                        ((w as u32).div_ceil(256), 1, 1),
                        &self.work.moe_downs,
                        &ids_t,
                        &w_t,
                        scale_buf,
                        &has_scale,
                        &mut out_t,
                        &w_i32,
                        &k_used_i32
                    );
                }

                // Path 2 post-norm + combine + outer post-norm + residual
                g4_launch!(
                    self,
                    "g4_rms_norm",
                    (count as u32, 1, 1),
                    &self.work.moe_out,
                    &moe.post_ffw_norm_2.bytes,
                    &mut self.work.proj,
                    &w_i32,
                    &eps
                );
                g4_launch!(
                    self,
                    "g4_add_inplace",
                    ((total_x as u32).div_ceil(256), 1, 1),
                    &mut self.work.proj,
                    &self.work.mlp_normed,
                    &total_x
                );
            }

            g4_launch!(
                self,
                "g4_post_norm_add",
                (count as u32, 1, 1),
                &mut self.work.x,
                &self.work.proj,
                &self.layers[il].post_ffw_norm.bytes,
                &w_i32,
                &eps
            );

            // Per-layer PLE injection
            if let Some(ple_l) = &self.layers[il].ple {
                let d_ple = self.params.d_ple;
                let d_ple_i32 = d_ple as i32;
                let ple_stride_i32 = (self.params.layers * d_ple) as i32;
                let il_i32 = il as i32;
                g4_project!(
                    self,
                    &ple_l.inp_gate,
                    &self.work.x,
                    &mut self.work.ple_gated,
                    count_i32
                );
                g4_launch!(
                    self,
                    "g4_ple_geglu",
                    ((d_ple as u32).div_ceil(256), count as u32, 1),
                    &mut self.work.ple_gated,
                    &self.work.ple_all,
                    &d_ple_i32,
                    &ple_stride_i32,
                    &il_i32,
                    &count_i32
                );
                g4_project!(
                    self,
                    &ple_l.proj,
                    &self.work.ple_gated,
                    &mut self.work.proj,
                    count_i32
                );
                g4_launch!(
                    self,
                    "g4_post_norm_add",
                    (count as u32, 1, 1),
                    &mut self.work.x,
                    &self.work.proj,
                    &ple_l.post_norm.bytes,
                    &w_i32,
                    &eps
                );
            }

            if let Some(scale) = self.layers[il].layer_output_scale {
                g4_launch!(
                    self,
                    "g4_scale_inplace",
                    ((total_x as u32).div_ceil(256), 1, 1),
                    &mut self.work.x,
                    &total_x,
                    &scale
                );
            }
        }

        Ok(())
    }

    fn run_causal(&mut self, tokens: &[i32], position: u32, copy_logits: bool) -> Result<()> {
        if self.params.is_embedding {
            return Err(Error::Invalid(
                "gemma-embedding2 is an embedding model; use embed() or POST /v1/embeddings".into(),
            ));
        }
        {
            let slot = &mut self.slots[self.active_slot];
            slot.state.begin(tokens, position, &self.info)?;
            slot.sampled_token = None;
        }

        let mut offset = 0usize;
        let mut last_count = 0usize;
        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(self.capacity);
            if let Err(err) =
                self.forward_chunk(&tokens[offset..offset + take], position as usize + offset)
            {
                self.slots[self.active_slot].state.failed = true;
                return Err(err);
            }
            offset += take;
            last_count = take;
        }

        let w = self.params.width;
        let w_i32 = w as i32;
        let eps = self.params.epsilon;
        let last_slice = self.work.x.slice((last_count - 1) * w..last_count * w);
        g4_launch!(
            self,
            "g4_rms_norm",
            (1, 1, 1),
            &last_slice,
            &self.output_norm.bytes,
            &mut self.work.normed,
            &w_i32,
            &eps
        );

        let out_t = self.output.as_ref().unwrap_or(&self.embedding);
        g4_project!(self, out_t, &self.work.normed, &mut self.work.logits, 1);

        let vocab_i32 = self.params.vocab as i32;
        if self.params.final_softcap > 0.0 {
            g4_launch!(
                self,
                "g4_softcap",
                ((vocab_i32 as u32).div_ceil(256), 1, 1),
                &mut self.work.logits,
                &vocab_i32,
                &self.params.final_softcap
            );
        }

        if copy_logits {
            self.stream
                .memcpy_dtoh(
                    &self.work.logits.slice(0..self.params.vocab),
                    &mut self.slots[self.active_slot].logits,
                )
                .map_err(failure)?;
            if self.slots[self.active_slot]
                .logits
                .iter()
                .any(|x| !x.is_finite())
            {
                self.slots[self.active_slot].state.failed = true;
                return Err(Error::Backend("nonfinite CUDA logits".into()));
            }
        } else {
            let n_parts = ARGMAX_BLOCKS as i32;
            g4_launch!(
                self,
                "g4_argmax_stage1",
                (ARGMAX_BLOCKS as u32, 1, 1),
                &self.work.logits,
                &vocab_i32,
                &mut self.work.argmax_scores,
                &mut self.work.argmax_ids
            );
            g4_launch!(
                self,
                "g4_argmax_stage2",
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
                self.slots[self.active_slot].state.failed = true;
                return Err(Error::Backend("nonfinite CUDA logits during argmax".into()));
            }
            self.slots[self.active_slot].sampled_token = Some(tok);
        }

        let new_pos = position as usize + tokens.len();
        self.memory.kv_live_bytes = 4 * kv_floats_per_slot(&self.params, new_pos) as u64;
        self.slots[self.active_slot].state.finish(tokens.len());
        Ok(())
    }
}

impl Backend for Gemma4Cuda {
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
        let slot = &mut self.slots[self.active_slot];
        slot.state = State::default();
        slot.sampled_token = None;
        self.memory.kv_live_bytes = 0;
        Ok(())
    }

    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.run_causal(tokens, position, true)
    }

    fn evaluate_for_sampling(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.run_causal(tokens, position, false)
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

        if !self.params.is_embedding {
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
            let w_i32 = w as i32;
            let eps = self.params.epsilon;
            let last_slice = self.work.x.slice((last_count - 1) * w..last_count * w);
            g4_launch!(
                self,
                "g4_rms_norm",
                (1, 1, 1),
                &last_slice,
                &self.output_norm.bytes,
                &mut self.work.normed,
                &w_i32,
                &eps
            );
            let mut out = vec![0.0f32; w];
            self.stream
                .memcpy_dtoh(&self.work.normed.slice(0..w), &mut out)
                .map_err(failure)?;
            if out.iter().any(|x| !x.is_finite()) {
                return Err(Error::Backend("nonfinite CUDA embedding".into()));
            }
            l2_normalize(&mut out);
            self.reset()?;
            return Ok(out);
        }

        let count = tokens.len();
        if count > self.capacity {
            return Err(Error::Invalid(format!(
                "input of {count} tokens exceeds bidirectional workspace capacity {}",
                self.capacity
            )));
        }
        self.forward_chunk(tokens, 0)?;

        let w = self.params.width;
        let w_i32 = w as i32;
        let count_i32 = count as i32;
        let out_dim = self.params.out_dim;
        let out_dim_i32 = out_dim as i32;
        let eps = self.params.epsilon;

        g4_launch!(
            self,
            "g4_rms_norm",
            (count as u32, 1, 1),
            &self.work.x,
            &self.output_norm.bytes,
            &mut self.work.normed,
            &w_i32,
            &eps
        );
        let out_w = self.output.as_ref().expect("gemma-embedding2 output.weight");
        g4_project!(
            self,
            out_w,
            &self.work.normed,
            &mut self.work.logits,
            count_i32
        );
        g4_launch!(
            self,
            "g4_mean_pool",
            ((out_dim as u32).div_ceil(256), 1, 1),
            &self.work.logits,
            &mut self.work.pooled,
            &count_i32,
            &out_dim_i32
        );

        let mut vec_out = vec![0.0f32; out_dim];
        self.stream
            .memcpy_dtoh(&self.work.pooled.slice(0..out_dim), &mut vec_out)
            .map_err(failure)?;
        if vec_out.iter().any(|x| !x.is_finite()) {
            return Err(Error::Backend("nonfinite CUDA embedding".into()));
        }
        l2_normalize(&mut vec_out);
        Ok(vec_out)
    }
}

impl SlotBackend for Gemma4Cuda {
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
        self.slots[slot].state = State::default();
        self.slots[slot].sampled_token = None;
        Ok(())
    }

    fn device_alive(&mut self) -> Result<()> {
        self.stream.synchronize().map_err(failure)
    }
}
