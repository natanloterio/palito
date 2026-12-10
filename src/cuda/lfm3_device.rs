//! Native CUDA + NVRTC execution for `general.architecture = "lfm3"` (Liquid AI LFM3).
//!
//! Features:
//! - Streaming deferred disk->GPU upload (`Gguf::open_deferred`) for minimal Host RSS.
//! - Register-resident GPU ShortConv (`lfm3_shortconv`, `l_cache = 7`) + fused QK-RMSNorm/RoPE/KV
//!   + per-head sigmoid-gated SWA/global GQA (`lfm3_attend_gated_batch` + Split-K decode).
//! - Fast `matvec_packed_rows` + device argmax (`evaluate_for_sampling`) + `SlotBackend`.

use crate::cuda::{
    Backend, CompileOptions, CudaContext, CudaFunction, CudaMatmul, CudaOptions, CudaSlice,
    CudaStream, DeviceTensor, HashMap, KvCacheType, LaunchConfig, PushKernelArg, cache, failure,
    kv::{KvBuffer, KvFormat},
    matvec_grid, result as cuda_result, sys,
};
use crate::reference::lfm3::{Lfm3, Lfm3Operator, Lfm3Params};
use crate::reference::state::{State, greedy};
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

enum DeviceOperator {
    ShortConv {
        in_proj: DeviceTensor,
        conv: CudaSlice<f32>,
        out_proj: DeviceTensor,
    },
    Attention {
        wq: DeviceTensor,
        wk: DeviceTensor,
        wv: DeviceTensor,
        wo: DeviceTensor,
        wgate: DeviceTensor,
        q_norm: DeviceTensor,
        k_norm: DeviceTensor,
    },
}

struct DeviceLayer {
    attn_norm: DeviceTensor,
    post_attn_norm: Option<DeviceTensor>,
    ffn_norm: DeviceTensor,
    post_ffw_norm: Option<DeviceTensor>,
    op: DeviceOperator,
    ffn_gate: DeviceTensor,
    ffn_up: DeviceTensor,
    ffn_down: DeviceTensor,
}

enum SlotLayerState {
    ShortConv { state: CudaSlice<f32> },
    Attention {
        keys: KvBuffer,
        values: KvBuffer,
    },
}

struct SlotState {
    layers: Vec<SlotLayerState>,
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
    normed: CudaSlice<f32>,
    bcx: CudaSlice<f32>,
    conv_y: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attn_gates: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    op_out: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    attn_partials: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    argmax_scores: CudaSlice<f32>,
    argmax_ids: CudaSlice<i32>,
    argmax_out: CudaSlice<i32>,
    dummy_u8: CudaSlice<u8>,
    dummy_f32: CudaSlice<f32>,
}

pub(in crate::cuda) struct Lfm3Cuda {
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    info: ModelInfo,
    memory: MemoryUsage,
    tokenizer: Result<Tokenizer>,
    eog: Vec<i32>,
    params: Lfm3Params,
    matmul: CudaMatmul,
    kv_format: KvFormat,
    kv_caps: Vec<usize>,
    embedding: DeviceTensor,
    output_norm: DeviceTensor,
    output: Option<DeviceTensor>,
    rope_freqs: Option<CudaSlice<f32>>,
    layers: Vec<DeviceLayer>,
    slots: Vec<SlotState>,
    active_slot: usize,
    work: Work,
    pinned_control: PinnedHostSlice<i32>,
    pinned_tok: PinnedHostSlice<i32>,
    capacity: usize,
}

impl Drop for Lfm3Cuda {
    fn drop(&mut self) {
        self.stream.context().record_err(self.stream.synchronize());
        for slot in &mut self.slots {
            slot.decode_graph = None;
        }
    }
}

macro_rules! lfm_launch {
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
        lfm_launch!($self, $name, $grid; 256, $($arg),+)
    }};
}

macro_rules! lfm_project {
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
            lfm_launch!(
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
                lfm_launch!(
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
        } else if $self.matmul.f32_tiled() && t.kind == 12 && t.width % 256 == 0 {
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
                lfm_launch!(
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
            lfm_launch!(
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
            lfm_launch!(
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
    Ok(Box::new(Lfm3Cuda::open_impl(path, config, options)?))
}

pub(in crate::cuda) fn open_slots(
    path: &Path,
    config: &Config,
    options: CudaOptions,
) -> Result<Box<dyn SlotBackend>> {
    Ok(Box::new(Lfm3Cuda::open_impl(path, config, options)?))
}

fn layer_kv_caps(params: &Lfm3Params, context: usize, capacity: usize) -> Vec<usize> {
    (0..params.layers)
        .map(|il| {
            if params.is_recr(il) {
                0
            } else if params.is_swa[il] && params.sliding_window > 0 {
                context.min(params.sliding_window + capacity).max(1)
            } else {
                context.max(1)
            }
        })
        .collect()
}

fn slot_kv_bytes_for(
    params: &Lfm3Params,
    context: usize,
    capacity: usize,
    fmt: KvFormat,
) -> u64 {
    layer_kv_caps(params, context, capacity)
        .into_iter()
        .enumerate()
        .filter(|&(il, _)| !params.is_recr(il))
        .map(|(il, cap)| {
            let elems = (cap * params.kv_width(il)) as u64;
            2 * fmt.bytes_for_elements(elems).expect("aligned KV elements")
        })
        .sum()
}

fn slot_kv_live_bytes(
    params: &Lfm3Params,
    kv_caps: &[usize],
    live_pos: usize,
    fmt: KvFormat,
) -> u64 {
    kv_caps
        .iter()
        .enumerate()
        .filter(|&(il, _)| !params.is_recr(il))
        .map(|(il, &cap)| {
            let elems = (live_pos.min(cap) * params.kv_width(il)) as u64;
            2 * fmt.bytes_for_elements(elems).unwrap_or(0)
        })
        .sum()
}

impl Lfm3Cuda {
    fn open_impl(path: &Path, config: &Config, options: CudaOptions) -> Result<Self> {
        config.validate()?;
        if options.sparse_kv_tokens.is_some() {
            return Err(invalid("--sparse-kv is not supported for hybrid lfm3 models"));
        }
        if options.slots == 0 || options.slots > crate::slots::MAX_SLOTS {
            return Err(invalid(format!(
                "slots must be between 1 and {}",
                crate::slots::MAX_SLOTS
            )));
        }
        if !cfg!(target_os = "linux") || config.context_tokens > 65535 {
            return Err(invalid("LFM3 CUDA requires Linux and context <= 65535"));
        }

        let gguf = Gguf::open_deferred(path)?;
        let mut model = Lfm3::load(gguf, config, false)?;
        if model.params.l_cache > 16 {
            return Err(invalid("LFM3 CUDA supports shortconv.l_cache <= 16"));
        }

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
                + l.post_attn_norm.as_ref().map_or(0, tensor_bytes)
                + tensor_bytes(&l.ffn_norm)
                + l.post_ffw_norm.as_ref().map_or(0, tensor_bytes)
                + tensor_bytes(&l.ffn_gate)
                + tensor_bytes(&l.ffn_up)
                + tensor_bytes(&l.ffn_down);
            match &l.op {
                Lfm3Operator::ShortConv {
                    in_proj,
                    conv,
                    out_proj,
                    ..
                } => {
                    weight_bytes_gpu += tensor_bytes(in_proj)
                        + (conv.len() * 4) as u64
                        + tensor_bytes(out_proj);
                }
                Lfm3Operator::Attention {
                    wq,
                    wk,
                    wv,
                    wo,
                    wgate,
                    q_norm,
                    k_norm,
                    ..
                } => {
                    weight_bytes_gpu += tensor_bytes(wq)
                        + tensor_bytes(wk)
                        + tensor_bytes(wv)
                        + tensor_bytes(wo)
                        + tensor_bytes(wgate)
                        + tensor_bytes(q_norm)
                        + tensor_bytes(k_norm);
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
        let capacity = (config.prefill_chunk.min(512) as usize).max(1);
        let qw = p.q_width();
        let max_kvw = (0..p.layers).map(|il| p.kv_width(il)).max().unwrap_or(1);

        let work_floats = capacity
            * (7 * p.width + 2 * qw + 2 * max_kvw + p.heads + 2 * p.hidden)
            + p.heads * ATTN_MAX_SPLITS * (p.head_dim + 2)
            + p.vocab;
        let work_bytes_gpu = (work_floats * 4 + capacity * 4 + 4096) as u64;

        let d_conv = p.d_conv();
        let conv_state_bytes: u64 = (0..p.layers)
            .filter(|&il| p.is_recr(il))
            .map(|_| (p.width * d_conv * 4) as u64)
            .sum();
        let has_attn = (0..p.layers).any(|il| !p.is_recr(il));
        let can_block_kv = has_attn && p.head_dim > 0 && p.head_dim.is_multiple_of(32);
        let block_kv_dim = if can_block_kv { p.head_dim } else { 16 };
        let mut kv_format = if !has_attn {
            KvFormat::F32
        } else {
            options.kv_cache.resolve(options.matmul, block_kv_dim)
        };

        let mut context = config.context_tokens as usize;
        let mut kv_only_bytes = slot_kv_bytes_for(p, context, capacity, kv_format);
        let mut slot_bytes = conv_state_bytes + kv_only_bytes;

        if has_attn
            && options.kv_cache == KvCacheType::Auto
            && kv_format == KvFormat::F16
            && can_block_kv
            && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_bytes > budget
        {
            let q8_kv = slot_kv_bytes_for(p, context, capacity, KvFormat::Q8);
            if weight_bytes_gpu
                + work_bytes_gpu
                + (options.slots as u64) * (conv_state_bytes + q8_kv)
                <= budget
            {
                kv_format = KvFormat::Q8;
                kv_only_bytes = q8_kv;
            } else {
                kv_format = KvFormat::Q4;
                kv_only_bytes = slot_kv_bytes_for(p, context, capacity, KvFormat::Q4);
            }
            slot_bytes = conv_state_bytes + kv_only_bytes;
        }

        if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_bytes > budget {
            if options.fit_context {
                while context > 256
                    && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_bytes
                        > budget
                {
                    context = (context / 2).max(256);
                    kv_only_bytes = slot_kv_bytes_for(p, context, capacity, kv_format);
                    slot_bytes = conv_state_bytes + kv_only_bytes;
                }
            }
            if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_bytes > budget {
                return Err(invalid(format!(
                    "LFM3 CUDA requires {} bytes (budget {} bytes)",
                    weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_bytes,
                    budget
                )));
            }
        }
        let kv_caps = layer_kv_caps(p, context, capacity);

        model.info.context_tokens = context as u32;
        model.info.batch_tokens = model.info.batch_tokens.min(context as u32);
        model.info.backend = "rust-cuda".into();

        let kv_define = match kv_format {
            KvFormat::F32 => "",
            KvFormat::F16 => "#define CUDA_KV_F16 1\n",
            KvFormat::Q8 => "#define CUDA_KV_Q8 1\n",
            KvFormat::Q4 => "#define CUDA_KV_Q4 1\n",
        };
        let cu_src = format!(
            "{kv_define}#define CUDA_PACKED_DECODE\n{}\n{}\n{}",
            include_str!("kernels.cu"),
            include_str!("prefill.cu"),
            include_str!("lfm3.cu")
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
            "lfm3_rms_norm",
            "lfm3_sandwich_residual",
            "lfm3_swiglu",
            "lfm3_shortconv",
            "lfm3_qk_norm_rope_cache",
            "lfm3_qk_norm_rope_cache_decode",
            "lfm3_attend_gated_batch",
            "lfm3_attend_split_decode",
            "lfm3_attend_split_decode_graph",
            "lfm3_attend_combine_gated_decode",
            "lfm3_attend_combine_gated_decode_graph",
            "lfm3_argmax_stage1",
            "lfm3_argmax_stage2",
        ] {
            let entry = match (name, kv_format) {
                ("lfm3_qk_norm_rope_cache", KvFormat::F16) => "lfm3_qk_norm_rope_cache_f16",
                ("lfm3_qk_norm_rope_cache", KvFormat::Q8) => "lfm3_qk_norm_rope_cache_q8",
                ("lfm3_qk_norm_rope_cache", KvFormat::Q4) => "lfm3_qk_norm_rope_cache_q4",
                ("lfm3_qk_norm_rope_cache_decode", KvFormat::F16) => "lfm3_qk_norm_rope_cache_decode_f16",
                ("lfm3_qk_norm_rope_cache_decode", KvFormat::Q8) => "lfm3_qk_norm_rope_cache_decode_q8",
                ("lfm3_qk_norm_rope_cache_decode", KvFormat::Q4) => "lfm3_qk_norm_rope_cache_decode_q4",
                ("lfm3_attend_gated_batch", KvFormat::F16) => "lfm3_attend_gated_batch_f16",
                ("lfm3_attend_gated_batch", KvFormat::Q8) => "lfm3_attend_gated_batch_q8",
                ("lfm3_attend_gated_batch", KvFormat::Q4) => "lfm3_attend_gated_batch_q4",
                ("lfm3_attend_split_decode", KvFormat::F16) => "lfm3_attend_split_decode_f16",
                ("lfm3_attend_split_decode", KvFormat::Q8) => "lfm3_attend_split_decode_q8",
                ("lfm3_attend_split_decode", KvFormat::Q4) => "lfm3_attend_split_decode_q4",
                ("lfm3_attend_split_decode_graph", KvFormat::F16) => "lfm3_attend_split_decode_graph_f16",
                ("lfm3_attend_split_decode_graph", KvFormat::Q8) => "lfm3_attend_split_decode_graph_q8",
                ("lfm3_attend_split_decode_graph", KvFormat::Q4) => "lfm3_attend_split_decode_graph_q4",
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
        let rope_freqs = model
            .rope_freqs
            .map(|vals| stream.clone_htod(&vals).map_err(failure))
            .transpose()?;

        let mut layers = Vec::with_capacity(model.layers.len());
        for l in model.layers {
            let op = match l.op {
                Lfm3Operator::ShortConv {
                    in_proj,
                    conv,
                    out_proj,
                    ..
                } => DeviceOperator::ShortConv {
                    in_proj: upload(in_proj)?,
                    conv: stream.clone_htod(&conv).map_err(failure)?,
                    out_proj: upload(out_proj)?,
                },
                Lfm3Operator::Attention {
                    wq,
                    wk,
                    wv,
                    wo,
                    wgate,
                    q_norm,
                    k_norm,
                    ..
                } => DeviceOperator::Attention {
                    wq: upload(wq)?,
                    wk: upload(wk)?,
                    wv: upload(wv)?,
                    wo: upload(wo)?,
                    wgate: upload(wgate)?,
                    q_norm: upload(q_norm)?,
                    k_norm: upload(k_norm)?,
                },
            };
            layers.push(DeviceLayer {
                attn_norm: upload(l.attn_norm)?,
                post_attn_norm: l.post_attn_norm.map(&mut upload).transpose()?,
                ffn_norm: upload(l.ffn_norm)?,
                post_ffw_norm: l.post_ffw_norm.map(&mut upload).transpose()?,
                op,
                ffn_gate: upload(l.ffn_gate)?,
                ffn_up: upload(l.ffn_up)?,
                ffn_down: upload(l.ffn_down)?,
            });
        }
        drop(staging);

        let alloc_f32 = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(failure);
        let alloc_i32 = |n: usize| stream.alloc_zeros::<i32>(n.max(1)).map_err(failure);

        let p = &model.params;
        let mut slots = Vec::with_capacity(options.slots as usize);
        for _ in 0..options.slots {
            let mut slayers = Vec::with_capacity(p.layers);
            for il in 0..p.layers {
                if p.is_recr(il) {
                    slayers.push(SlotLayerState::ShortConv {
                        state: alloc_f32(p.width * d_conv)?,
                    });
                } else {
                    let elems = kv_caps[il] * p.kv_width(il);
                    slayers.push(SlotLayerState::Attention {
                        keys: KvBuffer::zeros(&stream, elems, kv_format)?,
                        values: KvBuffer::zeros(&stream, elems, kv_format)?,
                    });
                }
            }
            slots.push(SlotState {
                layers: slayers,
                decode_graph: None,
                logits: vec![0.0; p.vocab],
                sampled_token: None,
                state: State::default(),
            });
        }

        let work = Work {
            tokens: alloc_i32(capacity)?,
            decode_control: alloc_i32(2)?,
            zero_ids: alloc_i32(1)?,
            x: alloc_f32(capacity * p.width)?,
            normed: alloc_f32(capacity * p.width)?,
            bcx: alloc_f32(capacity * 3 * p.width)?,
            conv_y: alloc_f32(capacity * p.width)?,
            q: alloc_f32(capacity * qw)?,
            k: alloc_f32(capacity * max_kvw)?,
            v: alloc_f32(capacity * max_kvw)?,
            attn_gates: alloc_f32(capacity * p.heads)?,
            attended: alloc_f32(capacity * qw)?,
            op_out: alloc_f32(capacity * p.width)?,
            gate: alloc_f32(capacity * p.hidden)?,
            up: alloc_f32(capacity * p.hidden)?,
            attn_partials: alloc_f32(p.heads * ATTN_MAX_SPLITS * (p.head_dim + 2))?,
            logits: alloc_f32(p.vocab)?,
            argmax_scores: alloc_f32(ARGMAX_BLOCKS)?,
            argmax_ids: alloc_i32(ARGMAX_BLOCKS)?,
            argmax_out: alloc_i32(1)?,
            dummy_u8: stream.alloc_zeros::<u8>(4).map_err(failure)?,
            dummy_f32: alloc_f32(1)?,
        };

        let pinned_control = unsafe { cuda.alloc_pinned::<i32>(2) }.map_err(failure)?;
        let pinned_tok = unsafe { cuda.alloc_pinned::<i32>(1) }.map_err(failure)?;
        stream.synchronize().map_err(failure)?;

        let memory = MemoryUsage {
            allocation_domain: "device",
            weights_allocated_bytes: weight_bytes_gpu,
            kv_allocated_bytes: (options.slots as u64) * kv_only_bytes,
            kv_live_bytes: 0,
            workspace_allocated_bytes: work_bytes_gpu,
            logits_allocated_bytes: (p.vocab * 4) as u64,
            token_state_allocated_bytes: (options.slots as u64) * conv_state_bytes,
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
            kv_format,
            kv_caps,
            embedding,
            output_norm,
            output,
            rope_freqs,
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
        for layer_state in &mut self.slots[slot].layers {
            if let SlotLayerState::ShortConv { state } = layer_state {
                self.stream.memset_zeros(state).map_err(failure)?;
            }
        }
        self.slots[slot].state = State::default();
        self.slots[slot].sampled_token = None;
        Ok(())
    }

    fn forward_chunk(&mut self, chunk: &[i32], start_pos: usize) -> Result<()> {
        let count = chunk.len();
        let count_i32 = count as i32;
        let w = self.params.width;
        let w_i32 = w as i32;
        let hidden = self.params.hidden;
        let total_ff = (count * hidden) as i32;
        let eps = self.params.epsilon;
        let heads = self.params.heads;
        let heads_i32 = heads as i32;
        let head_dim = self.params.head_dim;
        let head_dim_i32 = head_dim as i32;
        let l_cache_i32 = self.params.l_cache as i32;
        let swa_win_i32 = self.params.sliding_window as i32;
        let start_pos_i32 = start_pos as i32;
        let slot_idx = self.active_slot;

        self.stream
            .memcpy_htod(chunk, &mut self.work.tokens.slice_mut(0..count))
            .map_err(failure)?;

        lfm_launch!(
            self,
            "prefill_embedding",
            ((w as u32).div_ceil(256), count as u32, 1),
            &self.embedding.bytes,
            &self.embedding.kind,
            &self.work.tokens,
            &mut self.work.x,
            &w_i32
        );

        if self.params.layers > 0 {
            lfm_launch!(
                self,
                "lfm3_rms_norm",
                (count as u32, 1, 1),
                &self.work.x,
                &self.layers[0].attn_norm.bytes,
                &mut self.work.normed,
                &w_i32,
                &eps
            );
        }

        for il in 0..self.params.layers {
            let is_swa = self.params.is_swa[il];
            let is_swa_i32 = i32::from(is_swa);
            let rope_base = if is_swa {
                self.params.rope_base_swa
            } else {
                self.params.rope_base
            };
            let (freqs_slice, has_freqs) = match (&self.rope_freqs, is_swa) {
                (Some(f), false) => (f, 1i32),
                _ => (&self.work.dummy_f32, 0i32),
            };

            match &self.layers[il].op {
                DeviceOperator::ShortConv {
                    in_proj,
                    conv,
                    ..
                } => {
                    lfm_project!(self, in_proj, &self.work.normed, &mut self.work.bcx, count_i32);
                    {
                        let SlotLayerState::ShortConv { state } =
                            &mut self.slots[slot_idx].layers[il]
                        else {
                            unreachable!()
                        };
                        let cfg = LaunchConfig {
                            grid_dim: ((w as u32).div_ceil(256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args = self.stream.launch_builder(&self.functions["lfm3_shortconv"]);
                        args.arg(&self.work.bcx);
                        args.arg(conv);
                        args.arg(state);
                        args.arg(&mut self.work.conv_y);
                        args.arg(&w_i32);
                        args.arg(&l_cache_i32);
                        args.arg(&count_i32);
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    }
                    let out_p = match &self.layers[il].op {
                        DeviceOperator::ShortConv { out_proj, .. } => out_proj,
                        _ => unreachable!(),
                    };
                    lfm_project!(self, out_p, &self.work.conv_y, &mut self.work.op_out, count_i32);
                }
                DeviceOperator::Attention {
                    wq,
                    wk,
                    wv,
                    wgate,
                    q_norm,
                    k_norm,
                    ..
                } => {
                    let kv_heads = self.params.kv_heads[il];
                    let kv_heads_i32 = kv_heads as i32;
                    let kv_cap_i32 = self.kv_caps[il] as i32;
                    if count == 1
                        && self.matmul.f32_tiled()
                        && wq.width == wk.width
                        && wk.width == wv.width
                        && wq.width % 256 == 0
                        && matches!(wq.kind, 8 | 12 | 13 | 14 | 42)
                        && matches!(wk.kind, 8 | 12 | 13 | 14 | 42)
                        && matches!(wv.kind, 8 | 12 | 13 | 14 | 42)
                    {
                        lfm_launch!(
                            self,
                            "matvec_packed_qkv_rows",
                            matvec_grid(
                                self.matmul,
                                wq.kind,
                                wq.rows + wk.rows + wv.rows,
                                1,
                                wq.width
                            ),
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
                        lfm_project!(self, wq, &self.work.normed, &mut self.work.q, count_i32);
                        lfm_project!(self, wk, &self.work.normed, &mut self.work.k, count_i32);
                        lfm_project!(self, wv, &self.work.normed, &mut self.work.v, count_i32);
                    }
                    lfm_project!(
                        self,
                        wgate,
                        &self.work.normed,
                        &mut self.work.attn_gates,
                        count_i32
                    );

                    {
                        let SlotLayerState::Attention { keys, values } =
                            &mut self.slots[slot_idx].layers[il]
                        else {
                            unreachable!()
                        };
                        let cfg = LaunchConfig {
                            grid_dim: ((heads + kv_heads) as u32, count as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args = self
                            .stream
                            .launch_builder(&self.functions["lfm3_qk_norm_rope_cache"]);
                        args.arg(&mut self.work.q);
                        args.arg(&self.work.k);
                        args.arg(&self.work.v);
                        args.arg(&q_norm.bytes);
                        args.arg(&k_norm.bytes);
                        args.arg(freqs_slice);
                        args.arg(&has_freqs);
                        args.arg(keys);
                        args.arg(values);
                        args.arg(&heads_i32);
                        args.arg(&kv_heads_i32);
                        args.arg(&head_dim_i32);
                        args.arg(&start_pos_i32);
                        args.arg(&kv_cap_i32);
                        args.arg(&rope_base);
                        args.arg(&eps);
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    }

                    let span = if is_swa {
                        (start_pos + 1).min(self.params.sliding_window)
                    } else {
                        start_pos + 1
                    };
                    if count == 1 && span >= 128 {
                        let num_splits = span.div_ceil(16).min(ATTN_MAX_SPLITS) as i32;
                        {
                            let SlotLayerState::Attention { keys, values } =
                                &self.slots[slot_idx].layers[il]
                            else {
                                unreachable!()
                            };
                            let cfg = LaunchConfig {
                                grid_dim: (heads as u32, num_splits as u32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            };
                            let mut args = self
                                .stream
                                .launch_builder(&self.functions["lfm3_attend_split_decode"]);
                            args.arg(&self.work.q);
                            args.arg(keys);
                            args.arg(values);
                            args.arg(&mut self.work.attn_partials);
                            args.arg(&heads_i32);
                            args.arg(&kv_heads_i32);
                            args.arg(&head_dim_i32);
                            args.arg(&start_pos_i32);
                            args.arg(&kv_cap_i32);
                            args.arg(&is_swa_i32);
                            args.arg(&swa_win_i32);
                            args.arg(&num_splits);
                            unsafe { args.launch(cfg) }.map_err(failure)?;
                        }
                        lfm_launch!(
                            self,
                            "lfm3_attend_combine_gated_decode",
                            (heads as u32, 1, 1),
                            &self.work.attn_partials,
                            &self.work.attn_gates,
                            &mut self.work.attended,
                            &head_dim_i32,
                            &num_splits
                        );
                    } else {
                        let SlotLayerState::Attention { keys, values } =
                            &self.slots[slot_idx].layers[il]
                        else {
                            unreachable!()
                        };
                        let cfg = LaunchConfig {
                            grid_dim: (heads as u32, count as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args = self
                            .stream
                            .launch_builder(&self.functions["lfm3_attend_gated_batch"]);
                        args.arg(&self.work.q);
                        args.arg(keys);
                        args.arg(values);
                        args.arg(&self.work.attn_gates);
                        args.arg(&mut self.work.attended);
                        args.arg(&heads_i32);
                        args.arg(&kv_heads_i32);
                        args.arg(&head_dim_i32);
                        args.arg(&start_pos_i32);
                        args.arg(&kv_cap_i32);
                        args.arg(&is_swa_i32);
                        args.arg(&swa_win_i32);
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    }

                    let wo = match &self.layers[il].op {
                        DeviceOperator::Attention { wo, .. } => wo,
                        _ => unreachable!(),
                    };
                    lfm_project!(self, wo, &self.work.attended, &mut self.work.op_out, count_i32);
                }
            }

            // Operator post-norm (optional) + residual + FFN pre-norm
            let (post_a_bytes, has_post_a) = match &self.layers[il].post_attn_norm {
                Some(t) => (&t.bytes, 1i32),
                None => (&self.work.dummy_u8, 0i32),
            };
            lfm_launch!(
                self,
                "lfm3_sandwich_residual",
                (count as u32, 1, 1),
                &mut self.work.x,
                &self.work.op_out,
                post_a_bytes,
                &has_post_a,
                &mut self.work.normed,
                &self.layers[il].ffn_norm.bytes,
                &1i32,
                &w_i32,
                &eps
            );

            // SwiGLU FFN
            if count == 1
                && self.matmul.f32_tiled()
                && self.layers[il].ffn_gate.width == self.layers[il].ffn_up.width
                && self.layers[il].ffn_gate.rows == self.layers[il].ffn_up.rows
                && self.layers[il].ffn_gate.width % 256 == 0
                && matches!(self.layers[il].ffn_gate.kind, 8 | 12 | 13 | 14 | 42)
                && matches!(self.layers[il].ffn_up.kind, 8 | 12 | 13 | 14 | 42)
            {
                let fg = &self.layers[il].ffn_gate;
                let fu = &self.layers[il].ffn_up;
                lfm_launch!(
                    self,
                    "matvec_packed_gate_up_rows",
                    matvec_grid(self.matmul, fg.kind, fg.rows, 1, fg.width),
                    &fg.bytes,
                    &fg.kind,
                    &fu.bytes,
                    &fu.kind,
                    &self.work.normed,
                    &mut self.work.gate,
                    &fg.width,
                    &fg.rows,
                    &self.work.zero_ids,
                    &0i32
                );
            } else {
                lfm_project!(
                    self,
                    &self.layers[il].ffn_gate,
                    &self.work.normed,
                    &mut self.work.gate,
                    count_i32
                );
                lfm_project!(
                    self,
                    &self.layers[il].ffn_up,
                    &self.work.normed,
                    &mut self.work.up,
                    count_i32
                );
                lfm_launch!(
                    self,
                    "lfm3_swiglu",
                    ((total_ff as u32).div_ceil(256), 1, 1),
                    &mut self.work.gate,
                    &self.work.up,
                    &total_ff
                );
            }
            lfm_project!(
                self,
                &self.layers[il].ffn_down,
                &self.work.gate,
                &mut self.work.op_out,
                count_i32
            );

            // FFN post-norm (optional) + residual + next layer's attn_norm!
            let (post_f_bytes, has_post_f) = match &self.layers[il].post_ffw_norm {
                Some(t) => (&t.bytes, 1i32),
                None => (&self.work.dummy_u8, 0i32),
            };
            let (next_norm_bytes, has_next) = if il + 1 < self.params.layers {
                (&self.layers[il + 1].attn_norm.bytes, 1i32)
            } else {
                (&self.work.dummy_u8, 0i32)
            };
            lfm_launch!(
                self,
                "lfm3_sandwich_residual",
                (count as u32, 1, 1),
                &mut self.work.x,
                &self.work.op_out,
                post_f_bytes,
                &has_post_f,
                &mut self.work.normed,
                next_norm_bytes,
                &has_next,
                &w_i32,
                &eps
            );
        }

        Ok(())
    }

    fn record_decode_step_graph(&mut self, slot_idx: usize) -> Result<()> {
        let w = self.params.width;
        let w_i32 = w as i32;
        let hidden = self.params.hidden;
        let total_ff = hidden as i32;
        let eps = self.params.epsilon;
        let heads = self.params.heads;
        let heads_i32 = heads as i32;
        let head_dim = self.params.head_dim;
        let head_dim_i32 = head_dim as i32;
        let l_cache_i32 = self.params.l_cache as i32;
        let swa_win_i32 = self.params.sliding_window as i32;
        let max_splits_i32 = ATTN_MAX_SPLITS as i32;
        let one_i32 = 1i32;

        lfm_launch!(
            self,
            "embedding_decode",
            ((w as u32).div_ceil(256), 1, 1),
            &self.embedding.bytes,
            &self.embedding.kind,
            &mut self.work.x,
            &w_i32,
            &self.work.decode_control
        );

        if self.params.layers > 0 {
            lfm_launch!(
                self,
                "lfm3_rms_norm",
                (1, 1, 1),
                &self.work.x,
                &self.layers[0].attn_norm.bytes,
                &mut self.work.normed,
                &w_i32,
                &eps
            );
        }

        for il in 0..self.params.layers {
            let is_swa = self.params.is_swa[il];
            let is_swa_i32 = i32::from(is_swa);
            let rope_base = if is_swa {
                self.params.rope_base_swa
            } else {
                self.params.rope_base
            };
            let (freqs_slice, has_freqs) = match (&self.rope_freqs, is_swa) {
                (Some(f), false) => (f, 1i32),
                _ => (&self.work.dummy_f32, 0i32),
            };

            match &self.layers[il].op {
                DeviceOperator::ShortConv { in_proj, conv, .. } => {
                    lfm_project!(self, in_proj, &self.work.normed, &mut self.work.bcx, 1);
                    {
                        let SlotLayerState::ShortConv { state } =
                            &mut self.slots[slot_idx].layers[il]
                        else {
                            unreachable!()
                        };
                        let cfg = LaunchConfig {
                            grid_dim: ((w as u32).div_ceil(256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args = self.stream.launch_builder(&self.functions["lfm3_shortconv"]);
                        args.arg(&self.work.bcx);
                        args.arg(conv);
                        args.arg(state);
                        args.arg(&mut self.work.conv_y);
                        args.arg(&w_i32);
                        args.arg(&l_cache_i32);
                        args.arg(&one_i32);
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    }
                    let out_p = match &self.layers[il].op {
                        DeviceOperator::ShortConv { out_proj, .. } => out_proj,
                        _ => unreachable!(),
                    };
                    lfm_project!(self, out_p, &self.work.conv_y, &mut self.work.op_out, 1);
                }
                DeviceOperator::Attention {
                    wq,
                    wk,
                    wv,
                    wgate,
                    q_norm,
                    k_norm,
                    ..
                } => {
                    let kv_heads = self.params.kv_heads[il];
                    let kv_heads_i32 = kv_heads as i32;
                    let kv_cap_i32 = self.kv_caps[il] as i32;
                    if self.matmul.f32_tiled()
                        && wq.width == wk.width
                        && wk.width == wv.width
                        && wq.width % 256 == 0
                        && matches!(wq.kind, 8 | 12 | 13 | 14 | 42)
                        && matches!(wk.kind, 8 | 12 | 13 | 14 | 42)
                        && matches!(wv.kind, 8 | 12 | 13 | 14 | 42)
                    {
                        lfm_launch!(
                            self,
                            "matvec_packed_qkv_rows",
                            matvec_grid(
                                self.matmul,
                                wq.kind,
                                wq.rows + wk.rows + wv.rows,
                                1,
                                wq.width
                            ),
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
                        lfm_project!(self, wq, &self.work.normed, &mut self.work.q, 1);
                        lfm_project!(self, wk, &self.work.normed, &mut self.work.k, 1);
                        lfm_project!(self, wv, &self.work.normed, &mut self.work.v, 1);
                    }
                    lfm_project!(self, wgate, &self.work.normed, &mut self.work.attn_gates, 1);

                    {
                        let SlotLayerState::Attention { keys, values } =
                            &mut self.slots[slot_idx].layers[il]
                        else {
                            unreachable!()
                        };
                        let cfg = LaunchConfig {
                            grid_dim: ((heads + kv_heads) as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args = self
                            .stream
                            .launch_builder(&self.functions["lfm3_qk_norm_rope_cache_decode"]);
                        args.arg(&mut self.work.q);
                        args.arg(&self.work.k);
                        args.arg(&self.work.v);
                        args.arg(&q_norm.bytes);
                        args.arg(&k_norm.bytes);
                        args.arg(freqs_slice);
                        args.arg(&has_freqs);
                        args.arg(keys);
                        args.arg(values);
                        args.arg(&heads_i32);
                        args.arg(&kv_heads_i32);
                        args.arg(&head_dim_i32);
                        args.arg(&self.work.decode_control);
                        args.arg(&kv_cap_i32);
                        args.arg(&rope_base);
                        args.arg(&eps);
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    }

                    {
                        let SlotLayerState::Attention { keys, values } =
                            &self.slots[slot_idx].layers[il]
                        else {
                            unreachable!()
                        };
                        let cfg = LaunchConfig {
                            grid_dim: (heads as u32, ATTN_MAX_SPLITS as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args = self
                            .stream
                            .launch_builder(&self.functions["lfm3_attend_split_decode_graph"]);
                        args.arg(&self.work.q);
                        args.arg(keys);
                        args.arg(values);
                        args.arg(&mut self.work.attn_partials);
                        args.arg(&heads_i32);
                        args.arg(&kv_heads_i32);
                        args.arg(&head_dim_i32);
                        args.arg(&self.work.decode_control);
                        args.arg(&kv_cap_i32);
                        args.arg(&is_swa_i32);
                        args.arg(&swa_win_i32);
                        args.arg(&max_splits_i32);
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    }
                    lfm_launch!(
                        self,
                        "lfm3_attend_combine_gated_decode_graph",
                        (heads as u32, 1, 1),
                        &self.work.attn_partials,
                        &self.work.attn_gates,
                        &mut self.work.attended,
                        &self.work.decode_control,
                        &head_dim_i32,
                        &is_swa_i32,
                        &swa_win_i32,
                        &max_splits_i32
                    );

                    let wo = match &self.layers[il].op {
                        DeviceOperator::Attention { wo, .. } => wo,
                        _ => unreachable!(),
                    };
                    lfm_project!(self, wo, &self.work.attended, &mut self.work.op_out, 1);
                }
            }

            let (post_a_bytes, has_post_a) = match &self.layers[il].post_attn_norm {
                Some(t) => (&t.bytes, 1i32),
                None => (&self.work.dummy_u8, 0i32),
            };
            lfm_launch!(
                self,
                "lfm3_sandwich_residual",
                (1, 1, 1),
                &mut self.work.x,
                &self.work.op_out,
                post_a_bytes,
                &has_post_a,
                &mut self.work.normed,
                &self.layers[il].ffn_norm.bytes,
                &1i32,
                &w_i32,
                &eps
            );

            if self.matmul.f32_tiled()
                && self.layers[il].ffn_gate.width == self.layers[il].ffn_up.width
                && self.layers[il].ffn_gate.rows == self.layers[il].ffn_up.rows
                && self.layers[il].ffn_gate.width % 256 == 0
                && matches!(self.layers[il].ffn_gate.kind, 8 | 12 | 13 | 14 | 42)
                && matches!(self.layers[il].ffn_up.kind, 8 | 12 | 13 | 14 | 42)
            {
                let fg = &self.layers[il].ffn_gate;
                let fu = &self.layers[il].ffn_up;
                lfm_launch!(
                    self,
                    "matvec_packed_gate_up_rows",
                    matvec_grid(self.matmul, fg.kind, fg.rows, 1, fg.width),
                    &fg.bytes,
                    &fg.kind,
                    &fu.bytes,
                    &fu.kind,
                    &self.work.normed,
                    &mut self.work.gate,
                    &fg.width,
                    &fg.rows,
                    &self.work.zero_ids,
                    &0i32
                );
            } else {
                lfm_project!(self, &self.layers[il].ffn_gate, &self.work.normed, &mut self.work.gate, 1);
                lfm_project!(self, &self.layers[il].ffn_up, &self.work.normed, &mut self.work.up, 1);
                lfm_launch!(
                    self,
                    "lfm3_swiglu",
                    ((total_ff as u32).div_ceil(256), 1, 1),
                    &mut self.work.gate,
                    &self.work.up,
                    &total_ff
                );
            }
            lfm_project!(self, &self.layers[il].ffn_down, &self.work.gate, &mut self.work.op_out, 1);

            let (post_f_bytes, has_post_f) = match &self.layers[il].post_ffw_norm {
                Some(t) => (&t.bytes, 1i32),
                None => (&self.work.dummy_u8, 0i32),
            };
            let next_norm_bytes = if il + 1 < self.params.layers {
                &self.layers[il + 1].attn_norm.bytes
            } else {
                &self.output_norm.bytes
            };
            lfm_launch!(
                self,
                "lfm3_sandwich_residual",
                (1, 1, 1),
                &mut self.work.x,
                &self.work.op_out,
                post_f_bytes,
                &has_post_f,
                &mut self.work.normed,
                next_norm_bytes,
                &1i32,
                &w_i32,
                &eps
            );
        }

        if self.params.layers == 0 {
            lfm_launch!(
                self,
                "lfm3_rms_norm",
                (1, 1, 1),
                &self.work.x,
                &self.output_norm.bytes,
                &mut self.work.normed,
                &w_i32,
                &eps
            );
        }

        let out_t = self.output.as_ref().unwrap_or(&self.embedding);
        lfm_project!(self, out_t, &self.work.normed, &mut self.work.logits, 1);

        let vocab_i32 = self.params.vocab as i32;
        let n_parts = ARGMAX_BLOCKS as i32;
        lfm_launch!(
            self,
            "lfm3_argmax_stage1",
            (ARGMAX_BLOCKS as u32, 1, 1),
            &self.work.logits,
            &vocab_i32,
            &mut self.work.argmax_scores,
            &mut self.work.argmax_ids
        );
        lfm_launch!(
            self,
            "lfm3_argmax_stage2",
            (1, 1, 1),
            &self.work.argmax_scores,
            &self.work.argmax_ids,
            &n_parts,
            &mut self.work.argmax_out
        );
        Ok(())
    }

    fn run_eval(&mut self, tokens: &[i32], position: u32, copy_logits: bool) -> Result<()> {
        {
            let slot = &mut self.slots[self.active_slot];
            slot.state.begin(tokens, position, &self.info)?;
            slot.sampled_token = None;
        }

        if !copy_logits && tokens.len() == 1 {
            let slot_idx = self.active_slot;
            if self.slots[slot_idx].decode_graph.is_none() {
                self.stream.synchronize().map_err(failure)?;
                self.stream
                    .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                    .map_err(failure)?;
                let rec = self.record_decode_step_graph(slot_idx);
                let captured = self
                    .stream
                    .end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
                    .map_err(failure)?;
                rec?;
                self.slots[slot_idx].decode_graph = Some(
                    captured.ok_or_else(|| failure("LFM3 decode graph capture was empty"))?,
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
            let new_pos = position as usize + 1;
            self.memory.kv_live_bytes =
                slot_kv_live_bytes(&self.params, &self.kv_caps, new_pos, self.kv_format);
            self.slots[slot_idx].state.finish(1);
            return Ok(());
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
        lfm_launch!(
            self,
            "lfm3_rms_norm",
            (1, 1, 1),
            &last_slice,
            &self.output_norm.bytes,
            &mut self.work.normed,
            &w_i32,
            &eps
        );

        let out_t = self.output.as_ref().unwrap_or(&self.embedding);
        lfm_project!(self, out_t, &self.work.normed, &mut self.work.logits, 1);

        let vocab_i32 = self.params.vocab as i32;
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
            lfm_launch!(
                self,
                "lfm3_argmax_stage1",
                (ARGMAX_BLOCKS as u32, 1, 1),
                &self.work.logits,
                &vocab_i32,
                &mut self.work.argmax_scores,
                &mut self.work.argmax_ids
            );
            lfm_launch!(
                self,
                "lfm3_argmax_stage2",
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
        self.memory.kv_live_bytes =
            slot_kv_live_bytes(&self.params, &self.kv_caps, new_pos, self.kv_format);
        self.slots[self.active_slot].state.finish(tokens.len());
        Ok(())
    }
}

impl Backend for Lfm3Cuda {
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
        Some(self.kv_format.name())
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
        let w_i32 = w as i32;
        let eps = self.params.epsilon;
        let last_slice = self.work.x.slice((last_count - 1) * w..last_count * w);
        lfm_launch!(
            self,
            "lfm3_rms_norm",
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
        Ok(out)
    }
}

impl SlotBackend for Lfm3Cuda {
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
