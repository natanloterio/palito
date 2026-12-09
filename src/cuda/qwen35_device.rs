use crate::cuda::{
    Backend, CompileOptions, CudaContext, CudaFunction, CudaMatmul, CudaOptions, CudaSlice,
    CudaStream, DeviceTensor, HashMap, KvCacheType, LaunchConfig, PushKernelArg, cache, failure,
    matvec_grid, result, sys,
};
use crate::reference::qwen35::*;
use crate::reference::state::{State, greedy};
use crate::{
    Config, GenerationMode, Result,
    backend::{MemoryUsage, ModelInfo},
    gguf::{Gguf, Tensor},
    tokenizer::Tokenizer,
    transformer::invalid,
};
use cudarc::driver::{CudaGraph, PinnedHostSlice};
use std::{path::Path, sync::Arc};

const WY_CHUNK: usize = 64;
const ATTN_SPLIT_CHUNKS: usize = 256;
const ARGMAX_BLOCKS: usize = 248;

enum DeviceAttention {
    Dense {
        qg: DeviceTensor,
        k: DeviceTensor,
        v: DeviceTensor,
        q_norm: DeviceTensor,
        k_norm: DeviceTensor,
        output: DeviceTensor,
        keys: CudaSlice<f32>,
        values: CudaSlice<f32>,
    },
    Delta {
        qkv: DeviceTensor,
        z: DeviceTensor,
        alpha: DeviceTensor,
        beta: DeviceTensor,
        dt: DeviceTensor,
        decay: DeviceTensor,
        conv: DeviceTensor,
        norm: DeviceTensor,
        output: DeviceTensor,
        history: CudaSlice<f32>,
        state: CudaSlice<f32>,
    },
}

struct DeviceLayer {
    attention: DeviceAttention,
    input_norm: DeviceTensor,
    ffn_norm: DeviceTensor,
    gate: DeviceTensor,
    up: DeviceTensor,
    down: DeviceTensor,
}

struct Hybrid {
    decode_graph: Option<CudaGraph>,
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    info: ModelInfo,
    memory: MemoryUsage,
    tokenizer: Result<Tokenizer>,
    eog: Vec<i32>,
    epsilon: f32,
    base: f32,
    embedding: DeviceTensor,
    output_norm: DeviceTensor,
    layers: Vec<DeviceLayer>,
    work: Work,
    pinned_out: PinnedHostSlice<i32>,
    logits: Vec<f32>,
    sampled_token: Option<i32>,
    state: State,
    matmul: CudaMatmul,
    fast_profile: bool,
    capacity: usize,
}

impl Drop for Hybrid {
    fn drop(&mut self) {
        self.stream.context().record_err(self.stream.synchronize());
    }
}

struct Work {
    x: CudaSlice<f32>,
    normalized: CudaSlice<f32>,
    projected: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attention_gate: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    alpha: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    attn_partials: CudaSlice<f32>,
    wy_u: CudaSlice<f32>,
    wy_w: CudaSlice<f32>,
    wy_a: CudaSlice<f32>,
    wy_g: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    ids: CudaSlice<i32>,
    argmax_scores: CudaSlice<f32>,
    argmax_ids: CudaSlice<i32>,
    argmax_status: CudaSlice<i32>,
    argmax_out: CudaSlice<i32>,
    decode_control: CudaSlice<i32>,
}

fn workspace_floats(width: usize, hidden: usize, vocab: usize, capacity: usize) -> usize {
    let wy_chunks = if capacity >= 32 {
        capacity.div_ceil(WY_CHUNK)
    } else {
        1
    };
    let wy_elems = if capacity >= 32 {
        GROUPS * wy_chunks * (2 * WY_CHUNK * STATE_DIM + WY_CHUNK * WY_CHUNK + WY_CHUNK)
    } else {
        4
    };
    capacity
        * (3 * width + 2 * hidden + CHANNELS + 3 * INNER + 2 * KV_HEADS * HEAD_DIM + 2 * GROUPS)
        + HEADS * ATTN_SPLIT_CHUNKS * (HEAD_DIM + 2)
        + wy_elems
        + vocab
        + ARGMAX_BLOCKS
}

pub(in crate::cuda) fn open(
    path: &Path,
    config: &Config,
    options: CudaOptions,
) -> Result<Box<dyn Backend>> {
    config.validate()?;
    if !matches!(
        options.matmul,
        CudaMatmul::F32 | CudaMatmul::F32Tiled | CudaMatmul::Int8Prefill | CudaMatmul::Int8Fast
    ) {
        return Err(invalid(
            "Qwen3.5 CUDA supports f32, f32-tiled, int8-prefill, and int8-fast matmul profiles",
        ));
    }
    if !matches!(
        options.kv_cache,
        KvCacheType::Auto
            | KvCacheType::F32
            | KvCacheType::F16
            | KvCacheType::Q8_0
            | KvCacheType::Q4_0
    ) {
        return Err(invalid("unsupported Qwen3.5 KV cache precision"));
    }
    if !cfg!(target_os = "linux")
        || options.memory_limit_bytes == 0
        || config.context_tokens > 65535
    {
        return Err(invalid(
            "Qwen3.5 CUDA requires Linux, positive device budget, and context <= 65535",
        ));
    }
    let gguf = Gguf::open_deferred(path)?;
    let weight_bytes: u64 = gguf.tensors.values().map(Tensor::allocated_bytes).sum();
    let mut model = Qwen35::load(gguf, config, false)?;

    crate::cuda::nvrtc::ensure_libraries().map_err(failure)?;
    let cuda = CudaContext::new(options.device).map_err(failure)?;
    let (free_bytes, _) = result::mem_get_info().map_err(failure)?;
    let free_u64 = free_bytes as u64;
    let headroom_budget = free_u64
        .saturating_sub(2u64 << 30)
        .min(options.memory_limit_bytes);
    let hard_budget = free_u64.min(options.memory_limit_bytes);

    let history_elems = CHANNELS * (KERNEL - 1);
    let state_elems = GROUPS * STATE_DIM * STATE_DIM;
    let delta_state_bytes = (18 * (history_elems + state_elems) * 4) as u64;
    let vocab = model.info.vocab_tokens as usize;

    let mut context = config.context_tokens as usize;
    let calc_required = |ctx: usize| -> (usize, u64) {
        let cap = config
            .prefill_chunk
            .min(config.batch_tokens)
            .min(ctx as u32)
            .clamp(1, 2048) as usize;
        let kv_bytes = (6 * 2 * KV_HEADS * HEAD_DIM * ctx * 4) as u64;
        let ws_floats = workspace_floats(model.width, model.hidden, vocab, cap);
        let ws_ints = cap + ARGMAX_BLOCKS + 16;
        let total = weight_bytes + kv_bytes + delta_state_bytes + 4 * (ws_floats + ws_ints) as u64;
        (cap, total)
    };

    if options.fit_context {
        while context > 64 && calc_required(context).1 > headroom_budget {
            context = (context / 2).max(64);
        }
        model.info.context_tokens = context as u32;
        model.info.batch_tokens = model.info.batch_tokens.min(context as u32);
    }
    let (capacity, required) = calc_required(context);
    if required > hard_budget {
        return Err(invalid(format!(
            "Qwen3.5 CUDA requires {required} device bytes (budget {hard_budget})"
        )));
    }

    let major = cuda
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .map_err(failure)?;
    let minor = cuda
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .map_err(failure)?;
    let ptx = cache::compile(
        options.kernel_cache_dir.as_deref(),
        concat!(
            "#define CUDA_PACKED_DECODE 1\n#define CUDA_NATIVE_HALF 1\n",
            include_str!("kernels.cu"),
            "\n#define CUDA_REGISTER_PREFILL 1\n#define QWEN35_HYBRID\n",
            include_str!("prefill.cu"),
            "\n#define CUDA_NORMALIZED_ATTENTION 1\n",
            include_str!("attention.cu"),
            "\n",
            include_str!("decode.cu"),
            "\n",
            include_str!("qwen35_delta.cu")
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
        "embedding",
        "embedding_decode",
        "prefill_embedding",
        "prefill_matmul",
        "prefill_matmul_ref2x16",
        "qwen35_projection_fixed",
        "qwen35_gemm_packed",
        "matvec",
        "matvec_packed_rows",
        "matvec_packed_qkv_rows",
        "matvec_packed_gate_up_rows",
        "qwen35_packed_delta_proj",
        "qwen35_alpha_beta_prefill",
        "normalize",
        "residual",
        "qwen35_residual_norm",
        "swiglu",
        "attention_fused",
        "attention_split_gqa",
        "attention_split_gqa_decode",
        "attention_combine_chunks",
        "attention_combine_chunks_decode",
        "qwen35_attention_flash256",
        "qwen35_dense_prep",
        "qwen35_dense_prep_decode",
        "qwen35_conv_l2",
        "qwen35_delta_gates_mode",
        "qwen35_delta_batch",
        "qwen35_delta_panel",
        "qwen35_delta_step_fast",
        "qwen35_delta_wy_prep",
        "qwen35_delta_wy_sweep",
        "qwen35_delta_norm_gate",
        "qwen35_gate",
        "qwen35_argmax_stage1",
        "qwen35_argmax_stage2",
    ] {
        functions.insert(name, module.load_function(name).map_err(failure)?);
    }

    let stream = if options.decode_graph {
        unsafe {
            cuda.disable_event_tracking();
        }
        cuda.new_stream().map_err(failure)?
    } else {
        cuda.default_stream()
    };
    let alloc = |n| stream.alloc_zeros::<f32>(n).map_err(failure);
    let mut upload_staging = Vec::new();
    let mut upload =
        |tensor| DeviceTensor::upload_with_staging(tensor, &stream, &mut upload_staging);
    let kv = KV_HEADS * HEAD_DIM * context;
    let mut layers = Vec::with_capacity(model.layers.len());
    for layer in model.layers {
        let attention = match layer.attention {
            Attention::Dense(t) => DeviceAttention::Dense {
                qg: upload(t.qg)?,
                k: upload(t.k)?,
                v: upload(t.v)?,
                q_norm: upload(t.q_norm)?,
                k_norm: upload(t.k_norm)?,
                output: upload(t.output)?,
                keys: alloc(kv)?,
                values: alloc(kv)?,
            },
            Attention::Delta(t) => {
                if !matches!(t.conv.storage, crate::gguf::Storage::F32(_)) {
                    return Err(invalid("Qwen3.5 CUDA convolution requires F32 weights"));
                }
                DeviceAttention::Delta {
                    qkv: upload(t.qkv)?,
                    z: upload(t.z)?,
                    alpha: upload(t.alpha)?,
                    beta: upload(t.beta)?,
                    dt: upload(t.dt)?,
                    decay: upload(t.decay)?,
                    conv: upload(t.conv)?,
                    norm: upload(t.norm)?,
                    output: upload(t.output)?,
                    history: alloc(history_elems)?,
                    state: alloc(state_elems)?,
                }
            }
        };
        layers.push(DeviceLayer {
            attention,
            input_norm: upload(layer.input_norm)?,
            ffn_norm: upload(layer.ffn_norm)?,
            gate: upload(layer.gate)?,
            up: upload(layer.up)?,
            down: upload(layer.down)?,
        });
    }

    let wy_chunks = if capacity >= 32 {
        capacity.div_ceil(WY_CHUNK)
    } else {
        1
    };
    let wy_active = capacity >= 32;
    let work = Work {
        x: alloc(capacity * model.width)?,
        normalized: alloc(capacity * model.width)?,
        projected: alloc(capacity * model.width)?,
        gate: alloc(capacity * model.hidden)?,
        up: alloc(capacity * model.hidden)?,
        qkv: alloc(capacity * CHANNELS)?,
        q: alloc(capacity * INNER)?,
        k: alloc(capacity * KV_HEADS * HEAD_DIM)?,
        v: alloc(capacity * KV_HEADS * HEAD_DIM)?,
        attention_gate: alloc(capacity * INNER)?,
        attended: alloc(capacity * INNER)?,
        alpha: alloc(capacity * GROUPS)?,
        beta: alloc(capacity * GROUPS)?,
        attn_partials: alloc(HEADS * ATTN_SPLIT_CHUNKS * (HEAD_DIM + 2))?,
        wy_u: alloc(if wy_active {
            GROUPS * wy_chunks * WY_CHUNK * STATE_DIM
        } else {
            1
        })?,
        wy_w: alloc(if wy_active {
            GROUPS * wy_chunks * WY_CHUNK * STATE_DIM
        } else {
            1
        })?,
        wy_a: alloc(if wy_active {
            GROUPS * wy_chunks * WY_CHUNK * WY_CHUNK
        } else {
            1
        })?,
        wy_g: alloc(if wy_active {
            GROUPS * wy_chunks * WY_CHUNK
        } else {
            1
        })?,
        logits: alloc(vocab)?,
        ids: stream.alloc_zeros(capacity).map_err(failure)?,
        argmax_scores: alloc(ARGMAX_BLOCKS)?,
        argmax_ids: stream.alloc_zeros(ARGMAX_BLOCKS).map_err(failure)?,
        argmax_status: stream.alloc_zeros(1).map_err(failure)?,
        argmax_out: stream.alloc_zeros(12).map_err(failure)?,
        decode_control: stream.alloc_zeros(3).map_err(failure)?,
    };
    let pinned_out = unsafe { cuda.alloc_pinned::<i32>(12) }.map_err(failure)?;

    let kv_allocated_bytes = (6 * 2 * kv * 4) as u64 + delta_state_bytes;
    let logits_allocated_bytes = (vocab * 4) as u64;
    let workspace_allocated_bytes =
        required.saturating_sub(weight_bytes + kv_allocated_bytes + logits_allocated_bytes);
    let memory = MemoryUsage {
        allocation_domain: "cuda",
        weights_allocated_bytes: weight_bytes,
        kv_allocated_bytes,
        kv_live_bytes: delta_state_bytes,
        workspace_allocated_bytes,
        logits_allocated_bytes,
        token_state_allocated_bytes: (ARGMAX_BLOCKS * 8 + 64) as u64,
        prefix_capacity_bytes: 0,
        prefix_allocated_bytes: 0,
        worker_scratch_bound_bytes: 0,
        numerical_reservation_bytes: required,
    };

    let embedding = upload(model.embedding)?;
    let output_norm = upload(model.output_norm)?;
    drop(upload_staging);
    let fast_profile = options.matmul.f32_tiled();
    let mut hybrid = Hybrid {
        decode_graph: None,
        embedding,
        output_norm,
        stream,
        functions,
        layers,
        work,
        pinned_out,
        info: ModelInfo {
            backend: format!(
                "rust-cuda-hybrid:device{}:{}",
                options.device,
                cuda.name().map_err(failure)?
            ),
            ..model.info
        },
        memory,
        tokenizer: model.tokenizer,
        eog: model.eog,
        epsilon: model.epsilon,
        base: model.base,
        logits: vec![0.0; vocab],
        sampled_token: None,
        state: State::default(),
        matmul: options.matmul,
        fast_profile,
        capacity,
    };
    hybrid.stream.synchronize().map_err(failure)?;
    if options.decode_graph {
        hybrid.capture_decode_graph()?;
        // Reset DeltaNet recurrent state mutated during dummy graph capture!
        hybrid.reset()?;
    }
    Ok(Box::new(hybrid))
}

macro_rules! project_vec {
    ($model:ident, $t:expr, $x:ident, $y:ident) => {{
        let t = $t;
        if $model.fast_profile {
            let grid = matvec_grid($model.matmul, t.kind, t.rows, 1, t.width);
            launch!(
                $model,
                "matvec_packed_rows",
                grid,
                &t.bytes,
                &t.kind,
                &$model.work.$x,
                &mut $model.work.$y,
                &t.width,
                &t.rows,
                &$model.work.ids,
                &0i32,
                &0i32
            );
        } else {
            launch!(
                $model,
                "matvec",
                (t.rows as u32, 1, 1),
                &t.bytes,
                &t.kind,
                &$model.work.$x,
                &mut $model.work.$y,
                &t.width,
                &t.rows,
                &$model.work.ids,
                &0i32,
                &0i32
            );
        }
    }};
}

macro_rules! project_batch {
    ($model:ident, $t:expr, $x:ident, $y:ident, $n:ident) => {{
        let t = $t;
        if $n >= 32 && t.width % 256 == 0 && matches!(t.kind, 12 | 13 | 14) {
            launch!(
                $model,
                "qwen35_gemm_packed",
                ((t.rows as u32).div_ceil(64), ($n as u32).div_ceil(64), 1),
                &t.bytes,
                &t.kind,
                &$model.work.$x,
                &mut $model.work.$y,
                &t.width,
                &t.rows,
                &$n
            );
        } else {
            launch!(
                $model,
                "prefill_matmul",
                (t.rows as u32, ($n as u32).div_ceil(4), 1),
                &t.bytes,
                &t.kind,
                &$model.work.$x,
                &mut $model.work.$y,
                &t.width,
                &t.rows,
                &$n
            );
        }
    }};
}

impl Hybrid {
    fn capture_decode_graph(&mut self) -> Result<()> {
        self.stream.synchronize().map_err(failure)?;
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(failure)?;
        let submitted = self
            .step_one(0, 0, true)
            .and_then(|()| self.launch_device_argmax(true));
        let captured = self.stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        submitted?;
        let graph = captured
            .map_err(failure)?
            .ok_or_else(|| failure("Qwen3.5 decode graph capture was empty"))?;
        self.decode_graph = Some(graph);
        Ok(())
    }

    fn launch_device_argmax(&mut self, advance_control: bool) -> Result<()> {
        let vocab = self.info.vocab_tokens as i32;
        let blocks = ARGMAX_BLOCKS as i32;
        let adv = i32::from(advance_control);
        launch!(
            self,
            "qwen35_argmax_stage1",
            (ARGMAX_BLOCKS as u32, 1, 1),
            &self.work.logits,
            &vocab,
            &mut self.work.argmax_scores,
            &mut self.work.argmax_ids,
            &mut self.work.argmax_status
        );
        launch!(
            self,
            "qwen35_argmax_stage2",
            (1, 1, 1),
            &self.work.argmax_scores,
            &self.work.argmax_ids,
            &blocks,
            &mut self.work.argmax_out,
            &mut self.work.argmax_status,
            &mut self.work.decode_control,
            &adv
        );
        Ok(())
    }

    fn read_single_argmax(&mut self) -> Result<i32> {
        let dev_pair = self.work.argmax_out.slice(..2);
        let host_slice = self.pinned_out.as_mut_slice().map_err(failure)?;
        self.stream
            .memcpy_dtoh(&dev_pair, &mut host_slice[..2])
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        let id = host_slice[0];
        let bad = host_slice[1];
        if bad != 0 || id < 0 || (id as u32) >= self.info.vocab_tokens {
            self.state.failed = true;
            return Err(failure("nonfinite Qwen3.5 logits; request poisoned"));
        }
        Ok(id)
    }

    /// Single-token forward pass through all 24 hybrid layers + output_norm + LM head.
    /// Supports both eager execution (`device_state == false`) and CUDA Graph capture (`true`).
    fn step_one(&mut self, token: i32, pos: i32, device_state: bool) -> Result<()> {
        let vector = |n: i32| ((n as u32).div_ceil(256), 1, 1);
        let w = self.embedding.width;
        let inner = INNER as i32;
        let heads = HEADS as i32;
        let kv_heads = KV_HEADS as i32;
        let dim = HEAD_DIM as i32;
        let context = self.info.context_tokens as i32;
        let chunks = ((context as usize).div_ceil(16)).clamp(1, ATTN_SPLIT_CHUNKS) as i32;
        let one = 1i32;

        if device_state {
            launch!(
                self,
                "embedding_decode",
                vector(w),
                &self.embedding.bytes,
                &self.embedding.kind,
                &mut self.work.x,
                &w,
                &self.work.decode_control
            );
        } else {
            launch!(
                self,
                "embedding",
                vector(w),
                &self.embedding.bytes,
                &self.embedding.kind,
                &mut self.work.x,
                &w,
                &token
            );
        }

        launch!(
            self,
            "normalize",
            (1, 1, 1),
            &self.work.x,
            &self.layers[0].input_norm.bytes,
            &mut self.work.normalized,
            &w,
            &self.epsilon
        );

        let n_layers = self.layers.len();
        for idx in 0..n_layers {
            match &mut self.layers[idx].attention {
                DeviceAttention::Dense {
                    qg,
                    k,
                    v,
                    q_norm,
                    k_norm,
                    output,
                    keys,
                    values,
                } => {
                    if self.fast_profile
                        && qg.width == k.width
                        && k.width == v.width
                        && qg.width % 256 == 0
                        && matches!(qg.kind, 12 | 13 | 14)
                        && matches!(k.kind, 12 | 13 | 14)
                        && matches!(v.kind, 12 | 13 | 14)
                    {
                        launch!(
                            self,
                            "matvec_packed_qkv_rows",
                            matvec_grid(
                                self.matmul,
                                qg.kind,
                                qg.rows + k.rows + v.rows,
                                1,
                                qg.width
                            ),
                            &qg.bytes,
                            &qg.kind,
                            &qg.rows,
                            &mut self.work.qkv,
                            &k.bytes,
                            &k.kind,
                            &k.rows,
                            &mut self.work.k,
                            &v.bytes,
                            &v.kind,
                            &v.rows,
                            &mut self.work.v,
                            &self.work.normalized,
                            &qg.width
                        );
                    } else {
                        project_vec!(self, qg, normalized, qkv);
                        project_vec!(self, k, normalized, k);
                        project_vec!(self, v, normalized, v);
                    }

                    if device_state {
                        launch!(
                            self,
                            "qwen35_dense_prep_decode",
                            (10, 1, 1),
                            &self.work.qkv,
                            &self.work.k,
                            &self.work.v,
                            &q_norm.bytes,
                            &k_norm.bytes,
                            &mut self.work.q,
                            &mut self.work.attention_gate,
                            &mut *keys,
                            &mut *values,
                            &self.work.decode_control,
                            &self.epsilon,
                            &self.base
                        );
                    } else {
                        launch!(
                            self,
                            "qwen35_dense_prep",
                            (10, 1, 1),
                            &self.work.qkv,
                            &self.work.k,
                            &self.work.v,
                            &q_norm.bytes,
                            &k_norm.bytes,
                            &mut self.work.q,
                            &mut self.work.attention_gate,
                            &mut *keys,
                            &mut *values,
                            &pos,
                            &self.epsilon,
                            &self.base
                        );
                    }

                    if !self.fast_profile && !device_state && pos + 1 <= 1024 {
                        let count = pos + 1;
                        launch!(
                            self,
                            "attention_fused",
                            (HEADS as u32, 1, 1),
                            &self.work.q,
                            &*keys,
                            &*values,
                            &mut self.work.attended,
                            &dim,
                            &heads,
                            &kv_heads,
                            &count
                        );
                    } else if device_state {
                        launch!(
                            self,
                            "attention_split_gqa_decode",
                            (HEADS as u32, chunks as u32, 1),
                            &self.work.q,
                            &*keys,
                            &*values,
                            &mut self.work.attn_partials,
                            &dim,
                            &heads,
                            &kv_heads,
                            &self.work.decode_control
                        );
                        launch!(
                            self,
                            "attention_combine_chunks_decode",
                            (HEADS as u32, 1, 1),
                            &self.work.attn_partials,
                            &mut self.work.attended,
                            &dim,
                            &chunks,
                            &self.work.decode_control
                        );
                    } else {
                        let count = pos + 1;
                        launch!(
                            self,
                            "attention_split_gqa",
                            (HEADS as u32, chunks as u32, 1),
                            &self.work.q,
                            &*keys,
                            &*values,
                            &mut self.work.attn_partials,
                            &dim,
                            &heads,
                            &kv_heads,
                            &count
                        );
                        launch!(
                            self,
                            "attention_combine_chunks",
                            (HEADS as u32, 1, 1),
                            &self.work.attn_partials,
                            &mut self.work.attended,
                            &dim,
                            &chunks,
                            &count
                        );
                    }

                    launch!(
                        self,
                        "qwen35_gate",
                        (vector(inner).0, 1, 1),
                        &mut self.work.attended,
                        &self.work.attention_gate,
                        &0i32
                    );
                    project_vec!(self, output, attended, projected);
                }
                DeviceAttention::Delta {
                    qkv,
                    z,
                    alpha,
                    beta,
                    dt,
                    decay,
                    conv,
                    norm,
                    output,
                    history,
                    state,
                } => {
                    if self.fast_profile
                        && w == 1024
                        && qkv.kind == 13
                        && z.kind == 12
                        && alpha.kind == 8
                        && beta.kind == 8
                    {
                        launch!(
                            self,
                            "qwen35_packed_delta_proj",
                            (1028, 1, 1),
                            &qkv.bytes,
                            &z.bytes,
                            &alpha.bytes,
                            &beta.bytes,
                            &dt.bytes,
                            &decay.bytes,
                            &self.work.normalized,
                            &mut self.work.qkv,
                            &mut self.work.attention_gate,
                            &mut self.work.alpha,
                            &mut self.work.beta,
                            &w
                        );
                    } else {
                        project_vec!(self, qkv, normalized, qkv);
                        project_vec!(self, z, normalized, attention_gate);
                        project_vec!(self, alpha, normalized, alpha);
                        project_vec!(self, beta, normalized, beta);
                        launch!(
                            self,
                            "qwen35_delta_gates_mode",
                            (1, 1, 1); GROUPS as u32,
                            &mut self.work.alpha,
                            &mut self.work.beta,
                            &dt.bytes,
                            &decay.bytes,
                            &0i32
                        );
                    }
                    launch!(
                        self,
                        "qwen35_conv_l2",
                        (48, 1, 1); STATE_DIM as u32,
                        &mut self.work.qkv,
                        history,
                        &conv.bytes,
                        &one,
                        &self.epsilon
                    );
                    if self.fast_profile {
                        launch!(
                            self,
                            "qwen35_delta_step_fast",
                            (GROUPS as u32, (STATE_DIM / 16) as u32, 1); 128,
                            &self.work.qkv,
                            &self.work.alpha,
                            &self.work.beta,
                            state,
                            &mut self.work.attended
                        );
                    } else {
                        launch!(
                            self,
                            "qwen35_delta_panel",
                            (GROUPS as u32, (STATE_DIM / 32) as u32, 1); 32,
                            &self.work.qkv,
                            &self.work.alpha,
                            &self.work.beta,
                            state,
                            &mut self.work.attended,
                            &one
                        );
                    }
                    launch!(
                        self,
                        "qwen35_delta_norm_gate",
                        (GROUPS as u32, 1, 1); STATE_DIM as u32,
                        &mut self.work.attended,
                        &norm.bytes,
                        &self.work.attention_gate,
                        &self.epsilon
                    );
                    project_vec!(self, output, attended, projected);
                }
            }

            launch!(
                self,
                "qwen35_residual_norm",
                (1, 1, 1),
                &mut self.work.x,
                &self.work.projected,
                &self.layers[idx].ffn_norm.bytes,
                &mut self.work.normalized,
                &w,
                &self.epsilon
            );

            let gate_t = &self.layers[idx].gate;
            let up_t = &self.layers[idx].up;
            if self.fast_profile
                && gate_t.width == up_t.width
                && gate_t.rows == up_t.rows
                && gate_t.width % 256 == 0
                && matches!(gate_t.kind, 12 | 13 | 14)
                && matches!(up_t.kind, 12 | 13 | 14)
            {
                launch!(
                    self,
                    "matvec_packed_gate_up_rows",
                    matvec_grid(self.matmul, gate_t.kind, gate_t.rows, 1, gate_t.width),
                    &gate_t.bytes,
                    &gate_t.kind,
                    &up_t.bytes,
                    &up_t.kind,
                    &self.work.normalized,
                    &mut self.work.gate,
                    &gate_t.width,
                    &gate_t.rows,
                    &self.work.ids,
                    &0i32
                );
            } else {
                project_vec!(self, gate_t, normalized, gate);
                project_vec!(self, up_t, normalized, up);
                let hidden_elements = gate_t.rows;
                launch!(
                    self,
                    "swiglu",
                    vector(hidden_elements),
                    &mut self.work.gate,
                    &self.work.up,
                    &hidden_elements
                );
            }

            let down_t = &self.layers[idx].down;
            project_vec!(self, down_t, gate, projected);

            let next_norm_bytes = if idx + 1 < n_layers {
                &self.layers[idx + 1].input_norm.bytes
            } else {
                &self.output_norm.bytes
            };
            launch!(
                self,
                "qwen35_residual_norm",
                (1, 1, 1),
                &mut self.work.x,
                &self.work.projected,
                next_norm_bytes,
                &mut self.work.normalized,
                &w,
                &self.epsilon
            );
        }

        project_vec!(self, &self.embedding, normalized, logits);
        Ok(())
    }

    /// Multi-token prefill chunk (`tokens.len() >= 2`) using WY Chunkwise-Parallel Gated-DeltaNet
    /// (`C = 64`), parallel FlashAttention (`dim = 256`), and register-blocked packed GEMM.
    fn prefill_chunk(&mut self, tokens: &[i32], pos: i32) -> Result<()> {
        let vector = |n: i32| ((n as u32).div_ceil(256), 1, 1);
        let w = self.embedding.width;
        let inner = INNER as i32;
        let heads = HEADS as i32;
        let kv_heads = KV_HEADS as i32;
        let dim = HEAD_DIM as i32;
        let n = tokens.len() as i32;
        let use_wy = n >= 32;

        self.stream
            .memcpy_htod(tokens, &mut self.work.ids.slice_mut(..tokens.len()))
            .map_err(failure)?;
        launch!(
            self,
            "prefill_embedding",
            ((w as u32).div_ceil(256), n as u32, 1),
            &self.embedding.bytes,
            &self.embedding.kind,
            &self.work.ids,
            &mut self.work.x,
            &w
        );
        launch!(
            self,
            "normalize",
            (n as u32, 1, 1),
            &self.work.x,
            &self.layers[0].input_norm.bytes,
            &mut self.work.normalized,
            &w,
            &self.epsilon
        );

        let n_layers = self.layers.len();
        for idx in 0..n_layers {
            match &mut self.layers[idx].attention {
                DeviceAttention::Dense {
                    qg,
                    k,
                    v,
                    q_norm,
                    k_norm,
                    output,
                    keys,
                    values,
                } => {
                    project_batch!(self, qg, normalized, qkv, n);
                    project_batch!(self, k, normalized, k, n);
                    project_batch!(self, v, normalized, v, n);
                    launch!(
                        self,
                        "qwen35_dense_prep",
                        (10, n as u32, 1),
                        &self.work.qkv,
                        &self.work.k,
                        &self.work.v,
                        &q_norm.bytes,
                        &k_norm.bytes,
                        &mut self.work.q,
                        &mut self.work.attention_gate,
                        &mut *keys,
                        &mut *values,
                        &pos,
                        &self.epsilon,
                        &self.base
                    );
                    let first_count = pos + 1;
                    if !self.fast_profile && pos + n <= 1024 && n < 32 {
                        launch!(
                            self,
                            "attention_fused",
                            (HEADS as u32, n as u32, 1),
                            &self.work.q,
                            &*keys,
                            &*values,
                            &mut self.work.attended,
                            &dim,
                            &heads,
                            &kv_heads,
                            &first_count
                        );
                    } else {
                        launch!(
                            self,
                            "qwen35_attention_flash256",
                            (KV_HEADS as u32, (n as u32).div_ceil(2), 1),
                            &self.work.q,
                            &*keys,
                            &*values,
                            &mut self.work.attended,
                            &n,
                            &first_count
                        );
                    }
                    launch!(
                        self,
                        "qwen35_gate",
                        (vector(inner).0, n as u32, 1),
                        &mut self.work.attended,
                        &self.work.attention_gate,
                        &0i32
                    );
                    project_batch!(self, output, attended, projected, n);
                }
                DeviceAttention::Delta {
                    qkv,
                    z,
                    alpha,
                    beta,
                    dt,
                    decay,
                    conv,
                    norm,
                    output,
                    history,
                    state,
                } => {
                    project_batch!(self, qkv, normalized, qkv, n);
                    project_batch!(self, z, normalized, attention_gate, n);
                    let log_mode = i32::from(use_wy);
                    if (use_wy || self.fast_profile) && alpha.kind == 8 && beta.kind == 8 {
                        launch!(
                            self,
                            "qwen35_alpha_beta_prefill",
                            (4, (n as u32).div_ceil(8), 1),
                            &alpha.bytes,
                            &beta.bytes,
                            &dt.bytes,
                            &decay.bytes,
                            &self.work.normalized,
                            &mut self.work.alpha,
                            &mut self.work.beta,
                            &w,
                            &n,
                            &log_mode
                        );
                    } else {
                        project_batch!(self, alpha, normalized, alpha, n);
                        project_batch!(self, beta, normalized, beta, n);
                        launch!(
                            self,
                            "qwen35_delta_gates_mode",
                            (n as u32, 1, 1); GROUPS as u32,
                            &mut self.work.alpha,
                            &mut self.work.beta,
                            &dt.bytes,
                            &decay.bytes,
                            &log_mode
                        );
                    }
                    launch!(
                        self,
                        "qwen35_conv_l2",
                        (48, 1, 1); STATE_DIM as u32,
                        &mut self.work.qkv,
                        history,
                        &conv.bytes,
                        &n,
                        &self.epsilon
                    );
                    if use_wy {
                        let num_chunks = (n as usize).div_ceil(WY_CHUNK) as i32;
                        launch!(
                            self,
                            "qwen35_delta_wy_prep",
                            (GROUPS as u32, num_chunks as u32, 1),
                            &self.work.qkv,
                            &self.work.alpha,
                            &self.work.beta,
                            &mut self.work.wy_u,
                            &mut self.work.wy_w,
                            &mut self.work.wy_a,
                            &mut self.work.wy_g,
                            &n,
                            &num_chunks
                        );
                        launch!(
                            self,
                            "qwen35_delta_wy_sweep",
                            (GROUPS as u32, (STATE_DIM / 16) as u32, 1); 128,
                            &self.work.qkv,
                            &self.work.wy_u,
                            &self.work.wy_w,
                            &self.work.wy_a,
                            &self.work.wy_g,
                            state,
                            &mut self.work.attended,
                            &n,
                            &num_chunks
                        );
                    } else if n >= 16 {
                        launch!(
                            self,
                            "qwen35_delta_panel",
                            (GROUPS as u32, (STATE_DIM / 32) as u32, 1); 32,
                            &self.work.qkv,
                            &self.work.alpha,
                            &self.work.beta,
                            state,
                            &mut self.work.attended,
                            &n
                        );
                    } else {
                        launch!(
                            self,
                            "qwen35_delta_batch",
                            (GROUPS as u32, (STATE_DIM / 32) as u32, 1); 32,
                            &self.work.qkv,
                            &self.work.alpha,
                            &self.work.beta,
                            state,
                            &mut self.work.attended,
                            &n
                        );
                    }
                    launch!(
                        self,
                        "qwen35_delta_norm_gate",
                        (GROUPS as u32 * n as u32, 1, 1); STATE_DIM as u32,
                        &mut self.work.attended,
                        &norm.bytes,
                        &self.work.attention_gate,
                        &self.epsilon
                    );
                    project_batch!(self, output, attended, projected, n);
                }
            }

            launch!(
                self,
                "qwen35_residual_norm",
                (n as u32, 1, 1),
                &mut self.work.x,
                &self.work.projected,
                &self.layers[idx].ffn_norm.bytes,
                &mut self.work.normalized,
                &w,
                &self.epsilon
            );

            let gate_t = &self.layers[idx].gate;
            let up_t = &self.layers[idx].up;
            project_batch!(self, gate_t, normalized, gate, n);
            project_batch!(self, up_t, normalized, up, n);
            let hidden_elements = n * gate_t.rows;
            launch!(
                self,
                "swiglu",
                vector(hidden_elements),
                &mut self.work.gate,
                &self.work.up,
                &hidden_elements
            );
            let down_t = &self.layers[idx].down;
            project_batch!(self, down_t, gate, projected, n);

            if idx + 1 < n_layers {
                launch!(
                    self,
                    "qwen35_residual_norm",
                    (n as u32, 1, 1),
                    &mut self.work.x,
                    &self.work.projected,
                    &self.layers[idx + 1].input_norm.bytes,
                    &mut self.work.normalized,
                    &w,
                    &self.epsilon
                );
            } else {
                let elements = n * w;
                launch!(
                    self,
                    "residual",
                    vector(elements),
                    &mut self.work.x,
                    &self.work.projected,
                    &elements
                );
            }
        }
        Ok(())
    }

    fn run_chunks_to_logits(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        let mut offset = 0usize;
        let mut last_chunk_len = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.capacity).min(tokens.len());
            let chunk = &tokens[offset..end];
            let chunk_pos = position as i32 + offset as i32;
            if chunk.len() == 1 {
                self.step_one(chunk[0], chunk_pos, false)?;
            } else {
                self.prefill_chunk(chunk, chunk_pos)?;
            }
            last_chunk_len = chunk.len();
            offset = end;
        }
        if last_chunk_len > 1 {
            let w = self.embedding.width;
            let last = last_chunk_len - 1;
            let row = self
                .work
                .x
                .slice(last * w as usize..(last + 1) * w as usize);
            launch!(
                self,
                "normalize",
                (1, 1, 1),
                &row,
                &self.output_norm.bytes,
                &mut self.work.normalized,
                &w,
                &self.epsilon
            );
            project_vec!(self, &self.embedding, normalized, logits);
        }
        Ok(())
    }
}

impl Backend for Hybrid {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn memory_usage(&self) -> Option<MemoryUsage> {
        let mut mem = self.memory.clone();
        let dense_live = (6 * 2 * KV_HEADS * HEAD_DIM * self.state.position * 4) as u64;
        mem.kv_live_bytes = self.memory.kv_live_bytes + dense_live;
        Some(mem)
    }
    fn kv_precision(&self) -> Option<&'static str> {
        Some("f32")
    }
    fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        self.tokenizer.as_ref().map_err(failure)?.tokenize(text)
    }
    fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        self.tokenizer.as_ref().map_err(failure)?.detokenize(tokens)
    }
    fn reset(&mut self) -> Result<()> {
        self.state.failed = true;
        self.sampled_token = None;
        self.stream.synchronize().map_err(failure)?;
        for layer in &mut self.layers {
            if let DeviceAttention::Delta { history, state, .. } = &mut layer.attention {
                self.stream.memset_zeros(history).map_err(failure)?;
                self.stream.memset_zeros(state).map_err(failure)?;
            }
        }
        self.stream
            .memset_zeros(&mut self.work.argmax_status)
            .map_err(failure)?;
        self.stream
            .memset_zeros(&mut self.work.argmax_out)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        self.state = State::default();
        Ok(())
    }
    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.state.begin(tokens, position, &self.info)?;
        self.sampled_token = None;
        self.run_chunks_to_logits(tokens, position)?;
        self.stream
            .memcpy_dtoh(&self.work.logits, &mut self.logits)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if self.logits.iter().any(|x| !x.is_finite()) {
            return Err(failure("nonfinite Qwen3.5 logits; request poisoned"));
        }
        self.state.finish(tokens.len());
        Ok(())
    }
    fn evaluate_for_sampling(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.state.begin(tokens, position, &self.info)?;
        self.sampled_token = None;
        if tokens.len() == 1 && self.decode_graph.is_some() {
            self.stream
                .memcpy_htod(
                    &[tokens[0], position as i32, 0],
                    &mut self.work.decode_control,
                )
                .map_err(failure)?;
            self.decode_graph
                .as_ref()
                .unwrap()
                .launch()
                .map_err(failure)?;
        } else {
            self.run_chunks_to_logits(tokens, position)?;
            self.launch_device_argmax(false)?;
        }
        let sampled = self.read_single_argmax()?;
        self.state.finish(tokens.len());
        self.state.valid = false;
        self.sampled_token = Some(sampled);
        Ok(())
    }
    fn logits(&self) -> Result<&[f32]> {
        self.state.logits(&self.logits)
    }
    fn sample_greedy(&mut self) -> Result<i32> {
        if self.state.failed {
            return Err(failure("previous Qwen3.5 evaluation failed; call reset()"));
        }
        if let Some(tok) = self.sampled_token {
            return Ok(tok);
        }
        greedy(self.logits()?)
    }
    fn sample_tokens(&mut self, maximum: usize, mode: GenerationMode) -> Result<Vec<i32>> {
        if maximum == 0 {
            return Err(invalid("sample maximum must be positive"));
        }
        let first = self.sample_greedy()?;
        if self.decode_graph.is_none() || mode == GenerationMode::UntilEog || maximum == 1 {
            return Ok(vec![first]);
        }
        // In FixedLength mode with a captured CUDA Graph, pipeline up to 8 graph
        // replays per host synchronization (zero CPU launch/sync gap between tokens,
        // and zero risk of advancing recurrent DeltaNet state past EOG!).
        let max_steps = maximum
            .min((self.info.context_tokens as usize).saturating_sub(self.state.position) + 1);
        if max_steps <= 1 {
            return Ok(vec![first]);
        }
        let mut out = Vec::with_capacity(max_steps);
        out.push(first);
        let mut cur_tok = first;
        let mut cur_pos = self.state.position;
        self.state.valid = false;
        while out.len() < max_steps {
            let batch = (max_steps - out.len()).min(8);
            self.stream
                .memcpy_htod(&[cur_tok, cur_pos as i32, 0], &mut self.work.decode_control)
                .map_err(failure)?;
            self.stream
                .memset_zeros(&mut self.work.argmax_out.slice_mut(10..11))
                .map_err(failure)?;
            let graph = self.decode_graph.as_ref().unwrap();
            for _ in 0..batch {
                graph.launch().map_err(failure)?;
            }
            let dev_slice = self.work.argmax_out.slice(..11);
            let host = self.pinned_out.as_mut_slice().map_err(failure)?;
            self.stream
                .memcpy_dtoh(&dev_slice, &mut host[..11])
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
            if host[10] != 0 {
                self.state.failed = true;
                return Err(failure(
                    "nonfinite Qwen3.5 logits during decode graph batch",
                ));
            }
            for s in 0..batch {
                let id = host[2 + s];
                if id < 0 || (id as u32) >= self.info.vocab_tokens {
                    self.state.failed = true;
                    return Err(failure(
                        "invalid Qwen3.5 token ID during decode graph batch",
                    ));
                }
                out.push(id);
            }
            cur_tok = *out.last().unwrap();
            cur_pos += batch;
        }
        self.state.position = cur_pos;
        self.sampled_token = out.last().copied();
        Ok(out)
    }
    fn is_eog(&self, token: i32) -> bool {
        self.eog.contains(&token)
    }
    fn embed(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        if tokens.is_empty()
            || tokens.len() > self.info.context_tokens as usize
            || tokens
                .iter()
                .any(|&t| t < 0 || t as u32 >= self.info.vocab_tokens)
        {
            return Err(invalid(
                "empty tokens, invalid token ID, or input exceeds context",
            ));
        }
        self.reset()?;
        let mut offset = 0usize;
        let mut last_chunk_len = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.capacity).min(tokens.len());
            let chunk = &tokens[offset..end];
            let chunk_pos = offset as i32;
            if chunk.len() == 1 {
                self.step_one(chunk[0], chunk_pos, false)?;
            } else {
                self.prefill_chunk(chunk, chunk_pos)?;
            }
            last_chunk_len = chunk.len();
            offset = end;
        }
        let w = self.embedding.width;
        if last_chunk_len > 1 {
            let last = last_chunk_len - 1;
            let row = self
                .work
                .x
                .slice(last * w as usize..(last + 1) * w as usize);
            launch!(
                self,
                "normalize",
                (1, 1, 1),
                &row,
                &self.output_norm.bytes,
                &mut self.work.normalized,
                &w,
                &self.epsilon
            );
        }
        let mut out = vec![0.0f32; w as usize];
        self.stream
            .memcpy_dtoh(&self.work.normalized.slice(..w as usize), &mut out)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if out.iter().any(|x| !x.is_finite()) {
            self.state.failed = true;
            return Err(failure("nonfinite Qwen3.5 hidden state during embedding"));
        }
        self.reset()?;
        crate::backend::l2_normalize(&mut out);
        Ok(out)
    }
}
