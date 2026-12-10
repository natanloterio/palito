//! Native CUDA + NVRTC streaming execution for Cycle 18 Wave-3 architectures:
//! - `general.architecture = "muse-glimmer"` (`muse-glimmer:30b`)
//! - `general.architecture = "ricursive"` (`ripple-preview:65b`)
//! - `general.architecture = "flint"` (`flint-1.1`)
//!
//! Features:
//! - Streaming deferred disk->GPU upload (`Gguf::open_deferred`) through an 8 MiB staging buffer
//!   so `24.17 GB` (`flint-1.1`) and `16.76 GB` (`muse-glimmer:30b`) open with minimal Host RSS.
//! - Fused `matvec_packed_qkv_rows`, `matvec_packed_gate_up_rows` (including 256-expert MoE),
//!   Split-K decode attention with learned `attn_sinks`, 2-stage GPU argmax, and `SlotBackend`.

use crate::cuda::{
    Backend, CompileOptions, CudaContext, CudaFunction, CudaMatmul, CudaOptions, CudaSlice,
    CudaStream, DeviceTensor, HashMap, KvCacheType, LaunchConfig, PushKernelArg, cache, failure,
    kv::{KvBuffer, KvFormat},
    matvec_grid, result as cuda_result, sys,
};
use crate::reference::state::{State, greedy};
use crate::reference::wave3::{Wave3, Wave3Ffn, Wave3MoeExperts, Wave3Params, Wave3Qkv};
use crate::{
    Config, Error, Result,
    backend::{MemoryUsage, ModelInfo, l2_normalize},
    gguf::{Gguf, Storage, Tensor},
    slots::SlotBackend,
    tokenizer::Tokenizer,
    transformer::invalid,
};
use cudarc::driver::{CudaGraph, PinnedHostSlice};
use std::{path::Path, sync::Arc};

const ATTN_MAX_SPLITS: usize = 128;
const ARGMAX_BLOCKS: usize = 248;

enum DeviceQkv {
    Fused(DeviceTensor),
    Split {
        wq: DeviceTensor,
        wk: DeviceTensor,
        wv: DeviceTensor,
    },
}

enum DeviceMoeExperts {
    FusedGateUp(DeviceTensor),
    Split { gate: DeviceTensor, up: DeviceTensor },
}

struct DeviceMoe {
    router: DeviceTensor,
    exp_probs_bias: Option<CudaSlice<f32>>,
    experts: DeviceMoeExperts,
    down_exps: DeviceTensor,
    shared_gate: DeviceTensor,
    shared_up: DeviceTensor,
    shared_down: DeviceTensor,
}

enum DeviceFfn {
    Dense {
        gate: DeviceTensor,
        up: DeviceTensor,
        down: DeviceTensor,
    },
    Moe(DeviceMoe),
}

struct DeviceLayer {
    attn_norm: DeviceTensor,
    qkv: DeviceQkv,
    q_norm: DeviceTensor,
    k_norm: DeviceTensor,
    attn_gate: Option<DeviceTensor>,
    vres_mix: Option<f32>,
    attn_sinks: Option<CudaSlice<f32>>,
    wo: DeviceTensor,
    post_attn_norm: Option<DeviceTensor>,
    ffn_norm: DeviceTensor,
    ffn: DeviceFfn,
    post_ffw_norm: Option<DeviceTensor>,
}

struct SlotKvCache {
    keys: Vec<KvBuffer>,
    values: Vec<KvBuffer>,
    decode_graph: Option<CudaGraph>,
    logits: Vec<f32>,
    sampled_token: Option<i32>,
    state: State,
}

struct Work {
    tokens: CudaSlice<i32>,
    decode_control: CudaSlice<i32>,
    zero_ids: CudaSlice<i32>,
    x: CudaSlice<f32>,
    x0: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    v_in: CudaSlice<f32>,
    qkv_fused: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attn_gate: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    router_logits: CudaSlice<f32>,
    selected_ids: CudaSlice<i32>,
    selected_weights: CudaSlice<f32>,
    moe_gate_up: CudaSlice<f32>,
    moe_acts: CudaSlice<f32>,
    moe_downs: CudaSlice<f32>,
    shexp_out: CudaSlice<f32>,
    attn_partials: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    argmax_scores: CudaSlice<f32>,
    argmax_ids: CudaSlice<i32>,
    argmax_out: CudaSlice<i32>,
    dummy_f32: CudaSlice<f32>,
}

pub(in crate::cuda) struct Wave3Cuda {
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    info: ModelInfo,
    memory: MemoryUsage,
    tokenizer: Result<Tokenizer>,
    eog: Vec<i32>,
    params: Wave3Params,
    matmul: CudaMatmul,
    kv_caps: Vec<usize>,
    embedding: DeviceTensor,
    output_norm: DeviceTensor,
    output: Option<DeviceTensor>,
    layers: Vec<DeviceLayer>,
    slots: Vec<SlotKvCache>,
    active_slot: usize,
    work: Work,
    pinned_control: PinnedHostSlice<i32>,
    pinned_tok: PinnedHostSlice<i32>,
    capacity: usize,
}

impl Drop for Wave3Cuda {
    fn drop(&mut self) {
        self.stream.context().record_err(self.stream.synchronize());
        for slot in &mut self.slots {
            slot.decode_graph = None;
        }
    }
}

macro_rules! w3_launch {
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
        w3_launch!($self, $name, $grid; 256, $($arg),+)
    }};
}

macro_rules! w3_project {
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
            w3_launch!(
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
        } else if $self.matmul.f32_tiled() && t.kind == 14 && t.width % 256 == 0 {
            let total_n = n_i32 as usize;
            let w_u = t.width as usize;
            let r_u = t.rows as usize;
            let grid_x = (t.rows as u32).div_ceil(8);
            let mut base = 0usize;
            while base < total_n {
                let take = (total_n - base).min(16);
                let take_i32 = take as i32;
                let x_sub = ($x).slice(base * w_u..(base + take) * w_u);
                let mut y_sub = ($y).slice_mut(base * r_u..(base + take) * r_u);
                w3_launch!(
                    $self,
                    "matvec_q6k_multi16",
                    (grid_x, 1, 1),
                    &t.bytes,
                    &x_sub,
                    &mut y_sub,
                    &t.width,
                    &t.rows,
                    &take_i32
                );
                base += take;
            }
        } else if $self.matmul.f32_tiled() && t.kind == 12 && t.width >= 2048 && t.width % 256 == 0 {
            let total_n = n_i32 as usize;
            let w_u = t.width as usize;
            let r_u = t.rows as usize;
            let grid_x = (t.rows as u32).div_ceil(2);
            let mut base = 0usize;
            while base < total_n {
                let take = (total_n - base).min(8);
                let take_i32 = take as i32;
                let x_sub = ($x).slice(base * w_u..(base + take) * w_u);
                let mut y_sub = ($y).slice_mut(base * r_u..(base + take) * r_u);
                w3_launch!(
                    $self,
                    "matvec_q4k_multi8",
                    (grid_x, 1, 1),
                    &t.bytes,
                    &x_sub,
                    &mut y_sub,
                    &t.width,
                    &t.rows,
                    &take_i32
                );
                base += take;
            }
        } else if n_i32 >= 8 {
            w3_launch!(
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
            w3_launch!(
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
    Ok(Box::new(Wave3Cuda::open_impl(path, config, options)?))
}

pub(in crate::cuda) fn open_slots(
    path: &Path,
    config: &Config,
    options: CudaOptions,
) -> Result<Box<dyn SlotBackend>> {
    Ok(Box::new(Wave3Cuda::open_impl(path, config, options)?))
}

impl Wave3Cuda {
    fn open_impl(path: &Path, config: &Config, options: CudaOptions) -> Result<Self> {
        config.validate()?;
        if options.sparse_kv_tokens.is_some() {
            return Err(invalid("--sparse-kv is not supported for this architecture"));
        }
        if options.slots == 0 || options.slots > crate::slots::MAX_SLOTS {
            return Err(invalid(format!(
                "slots must be between 1 and {}",
                crate::slots::MAX_SLOTS
            )));
        }
        if !cfg!(target_os = "linux") || config.context_tokens > 65535 {
            return Err(invalid("Wave-3 CUDA requires Linux and context <= 65535"));
        }

        let gguf = Gguf::open_deferred(path)?;
        let mut model = Wave3::load(gguf, config, false)?;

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
        for l in &model.layers {
            weight_bytes_gpu += tensor_bytes(&l.attn_norm)
                + tensor_bytes(&l.q_norm)
                + tensor_bytes(&l.k_norm)
                + l.attn_gate.as_ref().map_or(0, tensor_bytes)
                + l.attn_sinks.as_ref().map_or(0, |s| (s.len() * 4) as u64)
                + tensor_bytes(&l.wo)
                + l.post_attn_norm.as_ref().map_or(0, tensor_bytes)
                + tensor_bytes(&l.ffn_norm)
                + l.post_ffw_norm.as_ref().map_or(0, tensor_bytes);
            match &l.qkv {
                Wave3Qkv::Fused(qkv) => weight_bytes_gpu += tensor_bytes(qkv),
                Wave3Qkv::Split { wq, wk, wv } => {
                    weight_bytes_gpu += tensor_bytes(wq) + tensor_bytes(wk) + tensor_bytes(wv);
                }
            }
            match &l.ffn {
                Wave3Ffn::Dense { gate, up, down } => {
                    weight_bytes_gpu +=
                        tensor_bytes(gate) + tensor_bytes(up) + tensor_bytes(down);
                }
                Wave3Ffn::Moe(m) => {
                    weight_bytes_gpu += tensor_bytes(&m.router)
                        + m.exp_probs_bias
                            .as_ref()
                            .map_or(0, |b| (b.len() * 4) as u64)
                        + tensor_bytes(&m.down_exps)
                        + tensor_bytes(&m.shared_gate)
                        + tensor_bytes(&m.shared_up)
                        + tensor_bytes(&m.shared_down);
                    match &m.experts {
                        Wave3MoeExperts::FusedGateUp(gu) => weight_bytes_gpu += tensor_bytes(gu),
                        Wave3MoeExperts::Split { gate, up } => {
                            weight_bytes_gpu += tensor_bytes(gate) + tensor_bytes(up);
                        }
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
        let q_w = p.q_width();
        let kv_w = p.kv_width();
        let has_fused_qkv = model.layers.iter().any(|l| matches!(l.qkv, Wave3Qkv::Fused(_)));
        let has_attn_gate = model.layers.iter().any(|l| l.attn_gate.is_some());
        let has_moe = p.n_expert > 0;
        let max_dense_ff = p.ffn_hidden.max(p.ffn_shexp_hidden).max(1);

        let mut context = config.context_tokens as usize;
        let mut capacity = (config.prefill_chunk.min(256) as usize).max(1);

        let calc_work_bytes = |cap: usize| -> u64 {
            let mut floats = cap * (3 * p.width + 2 * q_w + 2 * kv_w + 2 * max_dense_ff)
                + p.heads * ATTN_MAX_SPLITS * (p.head_dim + 2)
                + p.vocab
                + ARGMAX_BLOCKS;
            if p.save_x0_vres {
                floats += 2 * cap * p.width;
            }
            if has_fused_qkv {
                floats += cap * (q_w + 2 * kv_w);
            }
            if has_attn_gate {
                floats += cap * q_w;
            }
            if has_moe {
                floats += cap * (p.n_expert + 2 * p.n_expert_used + p.width)
                    + p.n_expert_used * (3 * p.ffn_exp_hidden + p.width);
            }
            (floats * 4 + cap * 8 + 4096) as u64
        };

        let layer_kv_caps = |ctx: usize, cap: usize| -> Vec<usize> {
            (0..p.layers)
                .map(|il| {
                    if p.is_swa[il] && p.swa_window > 0 {
                        ctx.min(p.swa_window + cap).max(1)
                    } else {
                        ctx.max(1)
                    }
                })
                .collect()
        };
        let slot_kv_bytes_for = |ctx: usize, cap: usize, fmt: KvFormat| -> u64 {
            layer_kv_caps(ctx, cap)
                .into_iter()
                .map(|c| {
                    2 * fmt
                        .bytes_for_elements((c * kv_w) as u64)
                        .expect("aligned Wave3 KV elements")
                })
                .sum()
        };

        let can_block_kv = p.head_dim > 0 && p.head_dim.is_multiple_of(32);
        let block_kv_dim = if can_block_kv { p.head_dim } else { 16 };
        let mut kv_format = options.kv_cache.resolve(options.matmul, block_kv_dim);

        let mut work_bytes_gpu = calc_work_bytes(capacity);
        let mut slot_kv_bytes = slot_kv_bytes_for(context, capacity, kv_format);

        if options.kv_cache == KvCacheType::Auto
            && kv_format == KvFormat::F16
            && can_block_kv
            && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes > budget
        {
            let q8_kv = slot_kv_bytes_for(context, capacity, KvFormat::Q8);
            if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * q8_kv <= budget {
                kv_format = KvFormat::Q8;
                slot_kv_bytes = q8_kv;
            } else {
                kv_format = KvFormat::Q4;
                slot_kv_bytes = slot_kv_bytes_for(context, capacity, KvFormat::Q4);
            }
        }

        if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes > budget {
            // Shrink prefill workspace chunk first before shrinking context.
            while capacity > 32
                && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes
                    > budget
            {
                capacity = (capacity / 2).max(32);
                work_bytes_gpu = calc_work_bytes(capacity);
                slot_kv_bytes = slot_kv_bytes_for(context, capacity, kv_format);
            }
            if options.fit_context {
                while context > 256
                    && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes
                        > budget
                {
                    context = (context / 2).max(256);
                    slot_kv_bytes = slot_kv_bytes_for(context, capacity, kv_format);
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
        let kv_caps = layer_kv_caps(context, capacity);

        model.info.context_tokens = context as u32;
        model.info.batch_tokens = model.info.batch_tokens.min(context as u32);
        model.info.backend = format!(
            "rust-cuda-wave3:device{}:{}",
            options.device,
            cuda.name().map_err(failure)?
        );

        let kv_define = match kv_format {
            KvFormat::F32 => "",
            KvFormat::F16 => "#define CUDA_KV_F16 1\n",
            KvFormat::Q8 => "#define CUDA_KV_Q8 1\n",
            KvFormat::Q4 => "#define CUDA_KV_Q4 1\n",
        };
        let cu_src = format!(
            "{kv_define}#define CUDA_PACKED_DECODE\n#define CUDA_NATIVE_HALF 1\n{}\n{}\n{}",
            include_str!("kernels.cu"),
            include_str!("prefill.cu"),
            include_str!("wave3.cu")
        );
        let ptx = cache::compile(
            options.kernel_cache_dir.as_deref(),
            &cu_src,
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
            "embedding_decode",
            "matvec",
            "matvec_packed_rows",
            "matvec_packed_qkv_rows",
            "matvec_packed_gate_up_rows",
            "matvec_q6k_multi16",
            "matvec_q4k_multi8",
            "prefill_matmul",
            "prefill_matmul_8",
            "w3_scale_inplace",
            "w3_add_inplace",
            "w3_rms_norm_unit_inplace",
            "w3_rms_norm",
            "w3_post_norm_add",
            "w3_post_norm_add_norm",
            "w3_add_norm",
            "w3_vres_lerp",
            "w3_unpack_qkv",
            "w3_qk_norm_rope_cache",
            "w3_qk_norm_rope_cache_decode",
            "w3_attend_batch",
            "w3_attend_split_decode",
            "w3_attend_split_decode_graph",
            "w3_attend_combine_decode",
            "w3_attend_combine_decode_graph",
            "w3_sigmoid_mul",
            "w3_swiglu_clamp",
            "w3_fused_swiglu",
            "w3_moe_router_topk",
            "w3_moe_combine_shexp",
            "w3_scale_softcap",
            "w3_argmax_stage1",
            "w3_argmax_stage2",
        ] {
            let entry = match (name, kv_format) {
                ("w3_qk_norm_rope_cache", KvFormat::F16) => "w3_qk_norm_rope_cache_f16",
                ("w3_qk_norm_rope_cache", KvFormat::Q8) => "w3_qk_norm_rope_cache_q8",
                ("w3_qk_norm_rope_cache", KvFormat::Q4) => "w3_qk_norm_rope_cache_q4",
                ("w3_qk_norm_rope_cache_decode", KvFormat::F16) => "w3_qk_norm_rope_cache_decode_f16",
                ("w3_qk_norm_rope_cache_decode", KvFormat::Q8) => "w3_qk_norm_rope_cache_decode_q8",
                ("w3_qk_norm_rope_cache_decode", KvFormat::Q4) => "w3_qk_norm_rope_cache_decode_q4",
                ("w3_attend_batch", KvFormat::F16) => "w3_attend_batch_f16",
                ("w3_attend_batch", KvFormat::Q8) => "w3_attend_batch_q8",
                ("w3_attend_batch", KvFormat::Q4) => "w3_attend_batch_q4",
                ("w3_attend_split_decode", KvFormat::F16) => "w3_attend_split_decode_f16",
                ("w3_attend_split_decode", KvFormat::Q8) => "w3_attend_split_decode_q8",
                ("w3_attend_split_decode", KvFormat::Q4) => "w3_attend_split_decode_q4",
                ("w3_attend_split_decode_graph", KvFormat::F16) => "w3_attend_split_decode_graph_f16",
                ("w3_attend_split_decode_graph", KvFormat::Q8) => "w3_attend_split_decode_graph_q8",
                ("w3_attend_split_decode_graph", KvFormat::Q4) => "w3_attend_split_decode_graph_q4",
                _ => name,
            };
            functions.insert(name, module.load_function(entry).map_err(failure)?);
        }

        unsafe { cuda.disable_event_tracking() };
        let stream = cuda.new_stream().map_err(failure)?;
        let mut staging = Vec::new();
        let mut upload = |t: Tensor| DeviceTensor::upload_with_staging(t, &stream, &mut staging);

        let embedding = upload(model.embedding)?;
        let output_norm = upload(model.output_norm)?;
        let output = model.output.map(&mut upload).transpose()?;

        let mut layers = Vec::with_capacity(model.layers.len());
        for l in model.layers {
            let qkv = match l.qkv {
                Wave3Qkv::Fused(t) => DeviceQkv::Fused(upload(t)?),
                Wave3Qkv::Split { wq, wk, wv } => DeviceQkv::Split {
                    wq: upload(wq)?,
                    wk: upload(wk)?,
                    wv: upload(wv)?,
                },
            };
            let vres_mix = l.vres_lambda.map(|lam| (1.0f32 + (-lam).exp()).recip());
            let attn_sinks = l
                .attn_sinks
                .map(|s| stream.clone_htod(&s).map_err(failure))
                .transpose()?;
            let ffn = match l.ffn {
                Wave3Ffn::Dense { gate, up, down } => DeviceFfn::Dense {
                    gate: upload(gate)?,
                    up: upload(up)?,
                    down: upload(down)?,
                },
                Wave3Ffn::Moe(m) => {
                    let exp_probs_bias = m
                        .exp_probs_bias
                        .map(|b| stream.clone_htod(&b).map_err(failure))
                        .transpose()?;
                    let experts = match m.experts {
                        Wave3MoeExperts::FusedGateUp(gu) => {
                            DeviceMoeExperts::FusedGateUp(upload(gu)?)
                        }
                        Wave3MoeExperts::Split { gate, up } => DeviceMoeExperts::Split {
                            gate: upload(gate)?,
                            up: upload(up)?,
                        },
                    };
                    DeviceFfn::Moe(DeviceMoe {
                        router: upload(m.router)?,
                        exp_probs_bias,
                        experts,
                        down_exps: upload(m.down_exps)?,
                        shared_gate: upload(m.shared_gate)?,
                        shared_up: upload(m.shared_up)?,
                        shared_down: upload(m.shared_down)?,
                    })
                }
            };
            layers.push(DeviceLayer {
                attn_norm: upload(l.attn_norm)?,
                qkv,
                q_norm: upload(l.q_norm)?,
                k_norm: upload(l.k_norm)?,
                attn_gate: l.attn_gate.map(&mut upload).transpose()?,
                vres_mix,
                attn_sinks,
                wo: upload(l.wo)?,
                post_attn_norm: l.post_attn_norm.map(&mut upload).transpose()?,
                ffn_norm: upload(l.ffn_norm)?,
                ffn,
                post_ffw_norm: l.post_ffw_norm.map(&mut upload).transpose()?,
            });
        }
        drop(staging);

        let alloc_f32 = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(failure);
        let alloc_i32 = |n: usize| stream.alloc_zeros::<i32>(n.max(1)).map_err(failure);

        let mut slots = Vec::with_capacity(options.slots as usize);
        for _ in 0..options.slots {
            let mut keys = Vec::with_capacity(p.layers);
            let mut values = Vec::with_capacity(p.layers);
            for &cap_il in &kv_caps {
                keys.push(KvBuffer::zeros(&stream, cap_il * kv_w, kv_format)?);
                values.push(KvBuffer::zeros(&stream, cap_il * kv_w, kv_format)?);
            }
            slots.push(SlotKvCache {
                keys,
                values,
                decode_graph: None,
                logits: vec![0.0; p.vocab],
                sampled_token: None,
                state: State::default(),
            });
        }

        let work = Work {
            tokens: alloc_i32(capacity)?,
            decode_control: alloc_i32(2)?,
            zero_ids: alloc_i32(capacity.max(p.n_expert_used).max(4))?,
            x: alloc_f32(capacity * p.width)?,
            x0: alloc_f32(if p.save_x0_vres { capacity * p.width } else { 1 })?,
            normed: alloc_f32(capacity * p.width)?,
            v_in: alloc_f32(if p.save_x0_vres { capacity * p.width } else { 1 })?,
            qkv_fused: alloc_f32(if has_fused_qkv {
                capacity * (q_w + 2 * kv_w)
            } else {
                1
            })?,
            q: alloc_f32(capacity * q_w)?,
            k: alloc_f32(capacity * kv_w)?,
            v: alloc_f32(capacity * kv_w)?,
            attn_gate: alloc_f32(if has_attn_gate { capacity * q_w } else { 1 })?,
            attended: alloc_f32(capacity * q_w)?,
            proj: alloc_f32(capacity * p.width)?,
            gate: alloc_f32(capacity * max_dense_ff)?,
            up: alloc_f32(capacity * max_dense_ff)?,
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
                p.n_expert_used * 2 * p.ffn_exp_hidden
            } else {
                1
            })?,
            moe_acts: alloc_f32(if has_moe {
                p.n_expert_used * p.ffn_exp_hidden
            } else {
                1
            })?,
            moe_downs: alloc_f32(if has_moe {
                p.n_expert_used * p.width
            } else {
                1
            })?,
            shexp_out: alloc_f32(if has_moe { capacity * p.width } else { 1 })?,
            attn_partials: alloc_f32(p.heads * ATTN_MAX_SPLITS * (p.head_dim + 2))?,
            logits: alloc_f32(p.vocab)?,
            argmax_scores: alloc_f32(ARGMAX_BLOCKS)?,
            argmax_ids: alloc_i32(ARGMAX_BLOCKS)?,
            argmax_out: alloc_i32(1)?,
            dummy_f32: alloc_f32(1)?,
        };
        let pinned_control = unsafe { cuda.alloc_pinned::<i32>(2) }.map_err(failure)?;
        let pinned_tok = unsafe { cuda.alloc_pinned::<i32>(1) }.map_err(failure)?;

        let kv_allocated_bytes = (options.slots as u64) * slot_kv_bytes;
        let logits_allocated_bytes = (p.vocab * 4) as u64;
        let memory = MemoryUsage {
            allocation_domain: "cuda",
            weights_allocated_bytes: weight_bytes_gpu,
            kv_allocated_bytes,
            kv_live_bytes: 0,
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
            matmul: options.matmul,
            kv_caps,
            embedding,
            output_norm,
            output,
            layers,
            slots,
            active_slot: 0,
            work,
            pinned_control,
            pinned_tok,
            capacity,
        })
    }

    fn reset_slot_state(&mut self, slot: usize) -> Result<()> {
        self.slots[slot].state = State::default();
        self.slots[slot].sampled_token = None;
        Ok(())
    }

    fn forward_chunk(&mut self, tokens: &[i32], start_pos: usize, graph_mode: bool) -> Result<()> {
        let count = tokens.len();
        let count_i32 = count as i32;
        let w = self.params.width;
        let w_i32 = w as i32;
        let q_w = self.params.q_width();
        let q_w_i32 = q_w as i32;
        let kv_w = self.params.kv_width();
        let kv_w_i32 = kv_w as i32;
        let heads = self.params.heads;
        let heads_i32 = heads as i32;
        let kv_heads = self.params.kv_heads;
        let kv_heads_i32 = kv_heads as i32;
        let hd = self.params.head_dim;
        let hd_i32 = hd as i32;
        let rot_dim_i32 = self.params.rotary_dim as i32;
        let neox_i32 = i32::from(self.params.neox_rope);
        let eps = self.params.epsilon;
        let post_eps = self.params.post_norm_epsilon;
        let total_x = (count * w) as i32;
        let slot_idx = self.active_slot;
        let fast = self.matmul.f32_tiled();

        if graph_mode {
            w3_launch!(
                self,
                "embedding_decode",
                ((w as u32).div_ceil(256), 1, 1),
                &self.embedding.bytes,
                &self.embedding.kind,
                &mut self.work.x,
                &w_i32,
                &self.work.decode_control
            );
        } else {
            self.stream
                .memcpy_htod(tokens, &mut self.work.tokens.slice_mut(0..count))
                .map_err(failure)?;

            w3_launch!(
                self,
                "prefill_embedding",
                ((w as u32).div_ceil(256), count as u32, 1),
                &self.embedding.bytes,
                &self.embedding.kind,
                &self.work.tokens,
                &mut self.work.x,
                &w_i32
            );
        }

        if self.params.embedding_scale != 1.0 {
            let emb_scale = self.params.embedding_scale;
            w3_launch!(
                self,
                "w3_scale_inplace",
                ((total_x as u32).div_ceil(256), 1, 1),
                &mut self.work.x,
                &total_x,
                &emb_scale
            );
        }
        if self.params.embd_norm_unit {
            w3_launch!(
                self,
                "w3_rms_norm_unit_inplace",
                (count as u32, 1, 1),
                &mut self.work.x,
                &w_i32,
                &eps
            );
        }
        if self.params.save_x0_vres {
            self.stream
                .memcpy_dtod(
                    &self.work.x.slice(0..count * w),
                    &mut self.work.x0.slice_mut(0..count * w),
                )
                .map_err(failure)?;
        }

        for il in 0..self.params.layers {
            // Note: when previous layer had no post_ffw_norm (Flint), `w3_add_norm` already
            // computed `self.work.normed` for layer `il`! Only run `w3_rms_norm` when `il == 0`
            // or previous layer had `post_ffw_norm`.
            if il == 0 || self.layers[il - 1].post_ffw_norm.is_some() {
                w3_launch!(
                    self,
                    "w3_rms_norm",
                    (count as u32, 1, 1),
                    &self.work.x,
                    &self.layers[il].attn_norm.bytes,
                    &mut self.work.normed,
                    &w_i32,
                    &eps
                );
            }

            // QKV projection (with optional ricursive `v_in = lerp(x0, normed, sigmoid(lambda))`)
            match &self.layers[il].qkv {
                DeviceQkv::Fused(wqkv) => {
                    w3_project!(
                        self,
                        wqkv,
                        &self.work.normed,
                        &mut self.work.qkv_fused,
                        count_i32
                    );
                    let stride = (q_w + 2 * kv_w) as u32;
                    w3_launch!(
                        self,
                        "w3_unpack_qkv",
                        (stride.div_ceil(256), count as u32, 1),
                        &self.work.qkv_fused,
                        &mut self.work.q,
                        &mut self.work.k,
                        &mut self.work.v,
                        &q_w_i32,
                        &kv_w_i32,
                        &count_i32
                    );
                }
                DeviceQkv::Split { wq, wk, wv } => {
                    if let Some(mix) = self.layers[il].vres_mix {
                        w3_launch!(
                            self,
                            "w3_vres_lerp",
                            ((total_x as u32).div_ceil(256), 1, 1),
                            &self.work.x0,
                            &self.work.normed,
                            &mut self.work.v_in,
                            &total_x,
                            &mix
                        );
                        w3_project!(self, wq, &self.work.normed, &mut self.work.q, count_i32);
                        w3_project!(self, wk, &self.work.normed, &mut self.work.k, count_i32);
                        w3_project!(self, wv, &self.work.v_in, &mut self.work.v, count_i32);
                    } else if count == 1
                        && fast
                        && wq.width == wk.width
                        && wk.width == wv.width
                        && wq.width % 256 == 0
                        && matches!(wq.kind, 8 | 12 | 13 | 14 | 42)
                        && matches!(wk.kind, 8 | 12 | 13 | 14 | 42)
                        && matches!(wv.kind, 8 | 12 | 13 | 14 | 42)
                    {
                        let grid = matvec_grid(
                            self.matmul,
                            wq.kind,
                            wq.rows + wk.rows + wv.rows,
                            1,
                            wq.width,
                        );
                        w3_launch!(
                            self,
                            "matvec_packed_qkv_rows",
                            grid,
                            &wq.bytes,
                            &wq.kind,
                            &wq.rows,
                            &mut self.work.q,
                            &wk.bytes,
                            &wk.kind,
                            &wk.rows,
                            &mut self.work.k,
                            &wv.bytes,
                            &wv.kind,
                            &wv.rows,
                            &mut self.work.v,
                            &self.work.normed,
                            &wq.width
                        );
                    } else {
                        w3_project!(self, wq, &self.work.normed, &mut self.work.q, count_i32);
                        w3_project!(self, wk, &self.work.normed, &mut self.work.k, count_i32);
                        w3_project!(self, wv, &self.work.normed, &mut self.work.v, count_i32);
                    }
                }
            }

            let start_pos_i32 = start_pos as i32;
            let kv_cap_i32 = self.kv_caps[il] as i32;
            let has_rope_i32 = i32::from(self.params.has_rope[il]);
            let rope_base = self.params.rope_base_for_layer(il);
            {
                let slot = &mut self.slots[slot_idx];
                let k_cache = &mut slot.keys[il];
                let v_cache = &mut slot.values[il];
                let cfg = LaunchConfig {
                    grid_dim: ((heads + kv_heads) as u32, count as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                if graph_mode {
                    let mut args = self
                        .stream
                        .launch_builder(&self.functions["w3_qk_norm_rope_cache_decode"]);
                    args.arg(&mut self.work.q);
                    args.arg(&self.work.k);
                    args.arg(&self.work.v);
                    args.arg(&self.layers[il].q_norm.bytes);
                    args.arg(&self.layers[il].k_norm.bytes);
                    args.arg(k_cache);
                    args.arg(v_cache);
                    args.arg(&self.work.decode_control);
                    args.arg(&kv_cap_i32);
                    args.arg(&heads_i32);
                    args.arg(&kv_heads_i32);
                    args.arg(&hd_i32);
                    args.arg(&rot_dim_i32);
                    args.arg(&has_rope_i32);
                    args.arg(&neox_i32);
                    args.arg(&eps);
                    args.arg(&rope_base);
                    unsafe { args.launch(cfg) }.map_err(failure)?;
                } else {
                    let mut args =
                        self.stream
                            .launch_builder(&self.functions["w3_qk_norm_rope_cache"]);
                    args.arg(&mut self.work.q);
                    args.arg(&self.work.k);
                    args.arg(&self.work.v);
                    args.arg(&self.layers[il].q_norm.bytes);
                    args.arg(&self.layers[il].k_norm.bytes);
                    args.arg(k_cache);
                    args.arg(v_cache);
                    args.arg(&start_pos_i32);
                    args.arg(&kv_cap_i32);
                    args.arg(&heads_i32);
                    args.arg(&kv_heads_i32);
                    args.arg(&hd_i32);
                    args.arg(&rot_dim_i32);
                    args.arg(&has_rope_i32);
                    args.arg(&neox_i32);
                    args.arg(&eps);
                    args.arg(&rope_base);
                    unsafe { args.launch(cfg) }.map_err(failure)?;
                }
            }

            let is_swa = self.params.is_swa[il];
            let is_swa_i32 = i32::from(is_swa);
            let swa_win_i32 = self.params.swa_window as i32;
            let (sinks_buf, has_sinks) = match &self.layers[il].attn_sinks {
                Some(s) => (s, 1i32),
                None => (&self.work.dummy_f32, 0i32),
            };
            {
                let k_cache = &self.slots[slot_idx].keys[il];
                let v_cache = &self.slots[slot_idx].values[il];
                if graph_mode {
                    let max_splits_i32 = ATTN_MAX_SPLITS as i32;
                    let cfg_s = LaunchConfig {
                        grid_dim: (heads as u32, ATTN_MAX_SPLITS as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args_s = self
                        .stream
                        .launch_builder(&self.functions["w3_attend_split_decode_graph"]);
                    args_s.arg(&self.work.q);
                    args_s.arg(k_cache);
                    args_s.arg(v_cache);
                    args_s.arg(&mut self.work.attn_partials);
                    args_s.arg(&heads_i32);
                    args_s.arg(&kv_heads_i32);
                    args_s.arg(&hd_i32);
                    args_s.arg(&self.work.decode_control);
                    args_s.arg(&kv_cap_i32);
                    args_s.arg(&is_swa_i32);
                    args_s.arg(&swa_win_i32);
                    args_s.arg(&max_splits_i32);
                    unsafe { args_s.launch(cfg_s) }.map_err(failure)?;

                    w3_launch!(
                        self,
                        "w3_attend_combine_decode_graph",
                        (heads as u32, 1, 1),
                        &self.work.attn_partials,
                        sinks_buf,
                        &has_sinks,
                        &mut self.work.attended,
                        &self.work.decode_control,
                        &hd_i32,
                        &is_swa_i32,
                        &swa_win_i32,
                        &max_splits_i32
                    );
                } else if count == 1 {
                    let active_kv = if is_swa {
                        (start_pos + 1).min(self.params.swa_window)
                    } else {
                        start_pos + 1
                    };
                    let num_splits = active_kv.div_ceil(16).clamp(1, ATTN_MAX_SPLITS);
                    if num_splits > 1 {
                        let num_splits_i32 = num_splits as i32;
                        let cfg_s = LaunchConfig {
                            grid_dim: (heads as u32, num_splits as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args_s = self
                            .stream
                            .launch_builder(&self.functions["w3_attend_split_decode"]);
                        args_s.arg(&self.work.q);
                        args_s.arg(k_cache);
                        args_s.arg(v_cache);
                        args_s.arg(&mut self.work.attn_partials);
                        args_s.arg(&heads_i32);
                        args_s.arg(&kv_heads_i32);
                        args_s.arg(&hd_i32);
                        args_s.arg(&start_pos_i32);
                        args_s.arg(&kv_cap_i32);
                        args_s.arg(&is_swa_i32);
                        args_s.arg(&swa_win_i32);
                        args_s.arg(&num_splits_i32);
                        unsafe { args_s.launch(cfg_s) }.map_err(failure)?;

                        w3_launch!(
                            self,
                            "w3_attend_combine_decode",
                            (heads as u32, 1, 1),
                            &self.work.attn_partials,
                            sinks_buf,
                            &has_sinks,
                            &mut self.work.attended,
                            &hd_i32,
                            &num_splits_i32
                        );
                    } else {
                        let cfg_b = LaunchConfig {
                            grid_dim: (heads as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args_b =
                            self.stream.launch_builder(&self.functions["w3_attend_batch"]);
                        args_b.arg(&self.work.q);
                        args_b.arg(k_cache);
                        args_b.arg(v_cache);
                        args_b.arg(sinks_buf);
                        args_b.arg(&has_sinks);
                        args_b.arg(&mut self.work.attended);
                        args_b.arg(&heads_i32);
                        args_b.arg(&kv_heads_i32);
                        args_b.arg(&hd_i32);
                        args_b.arg(&start_pos_i32);
                        args_b.arg(&kv_cap_i32);
                        args_b.arg(&is_swa_i32);
                        args_b.arg(&swa_win_i32);
                        unsafe { args_b.launch(cfg_b) }.map_err(failure)?;
                    }
                } else {
                    let cfg_b = LaunchConfig {
                        grid_dim: (heads as u32, count as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args_b =
                        self.stream.launch_builder(&self.functions["w3_attend_batch"]);
                    args_b.arg(&self.work.q);
                    args_b.arg(k_cache);
                    args_b.arg(v_cache);
                    args_b.arg(sinks_buf);
                    args_b.arg(&has_sinks);
                    args_b.arg(&mut self.work.attended);
                    args_b.arg(&heads_i32);
                    args_b.arg(&kv_heads_i32);
                    args_b.arg(&hd_i32);
                    args_b.arg(&start_pos_i32);
                    args_b.arg(&kv_cap_i32);
                    args_b.arg(&is_swa_i32);
                    args_b.arg(&swa_win_i32);
                    unsafe { args_b.launch(cfg_b) }.map_err(failure)?;
                }
            }

            if let Some(ag) = &self.layers[il].attn_gate {
                w3_project!(
                    self,
                    ag,
                    &self.work.normed,
                    &mut self.work.attn_gate,
                    count_i32
                );
                let total_q = (count * q_w) as i32;
                w3_launch!(
                    self,
                    "w3_sigmoid_mul",
                    ((total_q as u32).div_ceil(256), 1, 1),
                    &mut self.work.attended,
                    &self.work.attn_gate,
                    &total_q
                );
            }

            w3_project!(
                self,
                &self.layers[il].wo,
                &self.work.attended,
                &mut self.work.proj,
                count_i32
            );

            if let Some(pan) = &self.layers[il].post_attn_norm {
                w3_launch!(
                    self,
                    "w3_post_norm_add_norm",
                    (count as u32, 1, 1),
                    &mut self.work.x,
                    &self.work.proj,
                    &pan.bytes,
                    &mut self.work.normed,
                    &self.layers[il].ffn_norm.bytes,
                    &w_i32,
                    &post_eps,
                    &eps
                );
            } else {
                w3_launch!(
                    self,
                    "w3_add_norm",
                    (count as u32, 1, 1),
                    &mut self.work.x,
                    &self.work.proj,
                    &mut self.work.normed,
                    &self.layers[il].ffn_norm.bytes,
                    &w_i32,
                    &eps
                );
            }

            match &self.layers[il].ffn {
                DeviceFfn::Dense { gate, up, down } => {
                    let clamp = self.params.swiglu_clamp[il];
                    if count == 1
                        && fast
                        && clamp == 0.0
                        && gate.kind == up.kind
                        && gate.width == up.width
                        && gate.rows == up.rows
                        && gate.width % 256 == 0
                        && matches!(gate.kind, 8 | 12 | 13 | 14 | 42)
                    {
                        let grid =
                            matvec_grid(self.matmul, gate.kind, gate.rows, 1, gate.width);
                        w3_launch!(
                            self,
                            "matvec_packed_gate_up_rows",
                            grid,
                            &gate.bytes,
                            &gate.kind,
                            &up.bytes,
                            &up.kind,
                            &self.work.normed,
                            &mut self.work.gate,
                            &gate.width,
                            &gate.rows,
                            &self.work.zero_ids,
                            &0i32
                        );
                    } else {
                        let ff_elems = count_i32 * gate.rows;
                        w3_project!(self, gate, &self.work.normed, &mut self.work.gate, count_i32);
                        w3_project!(self, up, &self.work.normed, &mut self.work.up, count_i32);
                        w3_launch!(
                            self,
                            "w3_swiglu_clamp",
                            ((ff_elems as u32).div_ceil(256), 1, 1),
                            &mut self.work.gate,
                            &self.work.up,
                            &ff_elems,
                            &clamp
                        );
                    }
                    w3_project!(self, down, &self.work.gate, &mut self.work.proj, count_i32);
                }
                DeviceFfn::Moe(moe) => {
                    let n_exp_i32 = self.params.n_expert as i32;
                    let k_used = self.params.n_expert_used;
                    let k_used_i32 = k_used as i32;
                    let n_ff_exp = self.params.ffn_exp_hidden;
                    let n_ff_exp_i32 = n_ff_exp as i32;
                    let gating_i32 = self.params.expert_gating_func as i32;
                    let norm_w_i32 = i32::from(self.params.expert_weights_norm);
                    let w_scale = self.params.expert_weights_scale;
                    let zero_clamp = 0.0f32;
                    let moe_kernel = if fast { "matvec_packed_rows" } else { "matvec" };

                    w3_project!(
                        self,
                        &moe.router,
                        &self.work.normed,
                        &mut self.work.router_logits,
                        count_i32
                    );
                    let (bias_buf, has_bias) = match &moe.exp_probs_bias {
                        Some(b) => (b, 1i32),
                        None => (&self.work.dummy_f32, 0i32),
                    };
                    w3_launch!(
                        self,
                        "w3_moe_router_topk",
                        (count as u32, 1, 1); 32,
                        &self.work.router_logits,
                        bias_buf,
                        &has_bias,
                        &mut self.work.selected_ids,
                        &mut self.work.selected_weights,
                        &n_exp_i32,
                        &k_used_i32,
                        &gating_i32,
                        &norm_w_i32,
                        &w_scale
                    );

                    // Shared expert branch
                    if count == 1
                        && fast
                        && moe.shared_gate.kind == moe.shared_up.kind
                        && moe.shared_gate.width == moe.shared_up.width
                        && moe.shared_gate.rows == moe.shared_up.rows
                        && moe.shared_gate.width % 256 == 0
                        && matches!(moe.shared_gate.kind, 8 | 12 | 13 | 14 | 42)
                    {
                        let grid = matvec_grid(
                            self.matmul,
                            moe.shared_gate.kind,
                            moe.shared_gate.rows,
                            1,
                            moe.shared_gate.width,
                        );
                        w3_launch!(
                            self,
                            "matvec_packed_gate_up_rows",
                            grid,
                            &moe.shared_gate.bytes,
                            &moe.shared_gate.kind,
                            &moe.shared_up.bytes,
                            &moe.shared_up.kind,
                            &self.work.normed,
                            &mut self.work.gate,
                            &moe.shared_gate.width,
                            &moe.shared_gate.rows,
                            &self.work.zero_ids,
                            &0i32
                        );
                    } else {
                        let sh_elems = count_i32 * moe.shared_gate.rows;
                        w3_project!(
                            self,
                            &moe.shared_gate,
                            &self.work.normed,
                            &mut self.work.gate,
                            count_i32
                        );
                        w3_project!(
                            self,
                            &moe.shared_up,
                            &self.work.normed,
                            &mut self.work.up,
                            count_i32
                        );
                        w3_launch!(
                            self,
                            "w3_swiglu_clamp",
                            ((sh_elems as u32).div_ceil(256), 1, 1),
                            &mut self.work.gate,
                            &self.work.up,
                            &sh_elems,
                            &zero_clamp
                        );
                    }
                    w3_project!(
                        self,
                        &moe.shared_down,
                        &self.work.gate,
                        &mut self.work.shexp_out,
                        count_i32
                    );

                    for t in 0..count {
                        let in_t = self.work.normed.slice(t * w..(t + 1) * w);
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
                                w3_launch!(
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
                                w3_launch!(
                                    self,
                                    "w3_fused_swiglu",
                                    ((n_ff_exp as u32).div_ceil(256), k_used as u32, 1),
                                    &self.work.moe_gate_up,
                                    &mut self.work.moe_acts,
                                    &n_ff_exp_i32,
                                    &k_used_i32
                                );
                            }
                            DeviceMoeExperts::Split { gate, up } => {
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
                                    w3_launch!(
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
                                    let grid = matvec_grid(
                                        self.matmul,
                                        gate.kind,
                                        gate.rows,
                                        k_used as u32,
                                        gate.width,
                                    );
                                    w3_launch!(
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
                                    w3_launch!(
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
                                    w3_launch!(
                                        self,
                                        "w3_swiglu_clamp",
                                        ((total_exp as u32).div_ceil(256), 1, 1),
                                        &mut self.work.moe_acts,
                                        &self.work.moe_gate_up,
                                        &total_exp,
                                        &zero_clamp
                                    );
                                }
                            }
                        }

                        let grid_d = matvec_grid(
                            self.matmul,
                            moe.down_exps.kind,
                            moe.down_exps.rows,
                            k_used as u32,
                            moe.down_exps.width,
                        );
                        w3_launch!(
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

                        let sh_t = self.work.shexp_out.slice(t * w..(t + 1) * w);
                        let mut out_t = self.work.proj.slice_mut(t * w..(t + 1) * w);
                        w3_launch!(
                            self,
                            "w3_moe_combine_shexp",
                            ((w as u32).div_ceil(256), 1, 1),
                            &self.work.moe_downs,
                            &w_t,
                            &sh_t,
                            &mut out_t,
                            &w_i32,
                            &k_used_i32
                        );
                    }
                }
            }

            if let Some(pfn) = &self.layers[il].post_ffw_norm {
                w3_launch!(
                    self,
                    "w3_post_norm_add",
                    (count as u32, 1, 1),
                    &mut self.work.x,
                    &self.work.proj,
                    &pfn.bytes,
                    &w_i32,
                    &post_eps
                );
            } else {
                let next_norm_bytes = if il + 1 < self.params.layers {
                    &self.layers[il + 1].attn_norm.bytes
                } else {
                    &self.output_norm.bytes
                };
                w3_launch!(
                    self,
                    "w3_add_norm",
                    (count as u32, 1, 1),
                    &mut self.work.x,
                    &self.work.proj,
                    &mut self.work.normed,
                    next_norm_bytes,
                    &w_i32,
                    &eps
                );
            }
        }
        Ok(())
    }

    fn run_eval(&mut self, tokens: &[i32], position: u32, copy_logits: bool) -> Result<()> {
        let slot_idx = self.active_slot;
        self.slots[slot_idx]
            .state
            .begin(tokens, position, &self.info)?;
        self.slots[slot_idx].sampled_token = None;

        if !copy_logits && tokens.len() == 1 {
            if self.slots[slot_idx].decode_graph.is_none() {
                self.stream.synchronize().map_err(failure)?;
                self.stream
                    .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                    .map_err(failure)?;
                let rec = (|| -> Result<()> {
                    self.forward_chunk(&[0i32], 0, true)?;
                    let w = self.params.width;
                    let w_i32 = w as i32;
                    let eps = self.params.epsilon;
                    if self.layers[self.params.layers - 1].post_ffw_norm.is_some() {
                        w3_launch!(
                            self,
                            "w3_rms_norm",
                            (1, 1, 1),
                            &self.work.x,
                            &self.output_norm.bytes,
                            &mut self.work.normed,
                            &w_i32,
                            &eps
                        );
                    }
                    let head = self.output.as_ref().unwrap_or(&self.embedding);
                    w3_project!(self, head, &self.work.normed, &mut self.work.logits, 1);
                    let logit_scale = self.params.logit_scale;
                    let softcap = self.params.final_logit_softcap;
                    let vocab_i32 = self.params.vocab as i32;
                    if logit_scale != 1.0 || softcap > 0.0 {
                        w3_launch!(
                            self,
                            "w3_scale_softcap",
                            ((vocab_i32 as u32).div_ceil(256), 1, 1),
                            &mut self.work.logits,
                            &vocab_i32,
                            &logit_scale,
                            &softcap
                        );
                    }
                    let n_parts = ARGMAX_BLOCKS as i32;
                    w3_launch!(
                        self,
                        "w3_argmax_stage1",
                        (ARGMAX_BLOCKS as u32, 1, 1),
                        &self.work.logits,
                        &vocab_i32,
                        &mut self.work.argmax_scores,
                        &mut self.work.argmax_ids
                    );
                    w3_launch!(
                        self,
                        "w3_argmax_stage2",
                        (1, 1, 1),
                        &self.work.argmax_scores,
                        &self.work.argmax_ids,
                        &n_parts,
                        &mut self.work.argmax_out
                    );
                    Ok(())
                })();
                let captured = self
                    .stream
                    .end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
                    .map_err(failure)?;
                rec?;
                self.slots[slot_idx].decode_graph = Some(
                    captured.ok_or_else(|| failure("Wave3 decode graph capture was empty"))?,
                );
            }
            {
                let ctrl = self.pinned_control.as_mut_slice().map_err(failure)?;
                ctrl[0] = tokens[0];
                ctrl[1] = position as i32;
            }
            self.stream
                .memcpy_htod(&self.pinned_control, &mut self.work.decode_control)
                .map_err(failure)?;
            self.slots[slot_idx]
                .decode_graph
                .as_ref()
                .unwrap()
                .launch()
                .map_err(failure)?;
            self.stream
                .memcpy_dtoh(&self.work.argmax_out, &mut self.pinned_tok)
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
            let tok = self.pinned_tok.as_slice().map_err(failure)?[0];
            if tok < 0 || tok as usize >= self.params.vocab {
                self.slots[slot_idx].state.failed = true;
                return Err(Error::Backend("nonfinite CUDA logits during argmax".into()));
            }
            self.slots[slot_idx].sampled_token = Some(tok);
            self.slots[slot_idx].state.finish(1);
            return Ok(());
        }

        let mut offset = 0usize;
        let mut last_count = 0usize;
        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(self.capacity);
            self.forward_chunk(&tokens[offset..offset + take], position as usize + offset, false)?;
            offset += take;
            last_count = take;
        }

        let w = self.params.width;
        let w_i32 = w as i32;
        let eps = self.params.epsilon;
        if self.layers[self.params.layers - 1].post_ffw_norm.is_some() {
            let last_slice = self.work.x.slice((last_count - 1) * w..last_count * w);
            w3_launch!(
                self,
                "w3_rms_norm",
                (1, 1, 1),
                &last_slice,
                &self.output_norm.bytes,
                &mut self.work.normed,
                &w_i32,
                &eps
            );
            let head = self.output.as_ref().unwrap_or(&self.embedding);
            w3_project!(self, head, &self.work.normed, &mut self.work.logits, 1);
        } else {
            // `w3_add_norm` on the final layer already wrote `output_norm(x)` into `normed`!
            let last_normed = self.work.normed.slice((last_count - 1) * w..last_count * w);
            let head = self.output.as_ref().unwrap_or(&self.embedding);
            w3_project!(self, head, &last_normed, &mut self.work.logits, 1);
        }

        let logit_scale = self.params.logit_scale;
        let softcap = self.params.final_logit_softcap;
        let vocab_i32 = self.params.vocab as i32;
        if logit_scale != 1.0 || softcap > 0.0 {
            w3_launch!(
                self,
                "w3_scale_softcap",
                ((vocab_i32 as u32).div_ceil(256), 1, 1),
                &mut self.work.logits,
                &vocab_i32,
                &logit_scale,
                &softcap
            );
        }

        if copy_logits {
            let host_logits = &mut self.slots[slot_idx].logits;
            self.stream
                .memcpy_dtoh(&self.work.logits, host_logits)
                .map_err(failure)?;
            if host_logits.iter().any(|x| !x.is_finite()) {
                self.slots[slot_idx].state.failed = true;
                return Err(Error::Backend("nonfinite Wave-3 CUDA logits".into()));
            }
        } else {
            let n_parts = ARGMAX_BLOCKS as i32;
            w3_launch!(
                self,
                "w3_argmax_stage1",
                (ARGMAX_BLOCKS as u32, 1, 1),
                &self.work.logits,
                &vocab_i32,
                &mut self.work.argmax_scores,
                &mut self.work.argmax_ids
            );
            w3_launch!(
                self,
                "w3_argmax_stage2",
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
                return Err(Error::Backend("nonfinite Wave-3 CUDA logits during argmax".into()));
            }
            self.slots[slot_idx].sampled_token = Some(tok);
        }

        let new_pos = position as usize + tokens.len();
        self.memory.kv_live_bytes =
            (self.params.layers * 2 * new_pos * self.params.kv_width() * 4) as u64;
        self.slots[slot_idx].state.finish(tokens.len());
        Ok(())
    }
}

impl Backend for Wave3Cuda {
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
            self.forward_chunk(&tokens[offset..offset + take], offset, false)?;
            offset += take;
            last_count = take;
        }
        let w = self.params.width;
        let w_i32 = w as i32;
        let eps = self.params.epsilon;
        let mut out = vec![0.0f32; w];
        if self.layers[self.params.layers - 1].post_ffw_norm.is_some() {
            let last_slice = self.work.x.slice((last_count - 1) * w..last_count * w);
            w3_launch!(
                self,
                "w3_rms_norm",
                (1, 1, 1),
                &last_slice,
                &self.output_norm.bytes,
                &mut self.work.normed,
                &w_i32,
                &eps
            );
            self.stream
                .memcpy_dtoh(&self.work.normed.slice(0..w), &mut out)
                .map_err(failure)?;
        } else {
            let last_normed = self.work.normed.slice((last_count - 1) * w..last_count * w);
            self.stream
                .memcpy_dtoh(&last_normed, &mut out)
                .map_err(failure)?;
        }
        if out.iter().any(|x| !x.is_finite()) {
            return Err(Error::Backend("nonfinite Wave-3 CUDA embedding".into()));
        }
        l2_normalize(&mut out);
        self.reset()?;
        Ok(out)
    }
}

impl SlotBackend for Wave3Cuda {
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
