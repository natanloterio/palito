//! Native CUDA + NVRTC execution for `general.architecture = "hypersphere_resolvent"`.
//!
//! Features:
//! - Zero external BLAS/cuBLAS dependencies: uses Palito's NVRTC `matvec` & `prefill_matmul_8`
//!   kernels over any packed (`F16`, `BF16`, `Q8_0`, `Q4_K`, `Q6_K`, etc.) or `F32` GGUF tensor.
//! - 100% GPU-resident chunk boundaries (`hr_wave_chunk_roll` + `hr_resolvent_euler32`),
//!   eliminating host synchronization and PCIe transfers during prefill and decode.
//! - Implements both `Backend` and `SlotBackend` (`--parallel 1..=64` for `palito serve`).

use crate::cuda::{
    Backend, CompileOptions, CudaContext, CudaFunction, CudaOptions, CudaSlice, CudaStream,
    DeviceTensor, HashMap, LaunchConfig, PushKernelArg, cache, failure, sys,
};
use crate::reference::hypersphere_resolvent::{
    HrMixer, HrParams, HypersphereResolvent, initial_s0_and_r0,
};
use crate::reference::state::{State, greedy};
use crate::{
    Config, Result,
    backend::{MemoryUsage, ModelInfo},
    gguf::{Gguf, Storage, Tensor},
    slots::SlotBackend,
    tokenizer::Tokenizer,
    transformer::invalid,
};
use cudarc::driver::result as cuda_result;
use std::{path::Path, sync::Arc};

struct DeviceResolventWeights {
    conv_w0: DeviceTensor,
    conv_w1: DeviceTensor,
    gate_shift: DeviceTensor,
    w_q: DeviceTensor,
    w_k: DeviceTensor,
    w_v: DeviceTensor,
    w_o: DeviceTensor,
    w_gates: DeviceTensor,
    b_gates: DeviceTensor,
    theta_s0: DeviceTensor,
    theta_gamma: DeviceTensor,
    landmark_queries: DeviceTensor,
    theta_pool_sharp: DeviceTensor,
    theta_ep_sharp: DeviceTensor,
    theta_recency: DeviceTensor,
    fast1_norm: DeviceTensor,
    res_norm: DeviceTensor,
    ep_norm: DeviceTensor,
    s0_init: Vec<f32>,
    r0_init: Vec<f32>,
}

struct DeviceMlaWeights {
    w_q_nope: DeviceTensor,
    w_q_rope: DeviceTensor,
    w_dkv: DeviceTensor,
    kv_norm: DeviceTensor,
    w_uk: DeviceTensor,
    w_uv: DeviceTensor,
    w_k_rope: DeviceTensor,
    w_sink_gate: DeviceTensor,
    b_sink_gate: DeviceTensor,
    w_o: DeviceTensor,
}

enum DeviceMixerWeights {
    Resolvent(Box<DeviceResolventWeights>),
    Mla(Box<DeviceMlaWeights>),
}

struct DeviceHrLayer {
    mixer: DeviceMixerWeights,
    eta_mix: Option<DeviceTensor>,
    eta_ffn: Option<DeviceTensor>,
    attn_norm: Option<DeviceTensor>,
    ffn_norm: Option<DeviceTensor>,
    gate: DeviceTensor,
    up: DeviceTensor,
    down: DeviceTensor,
}

enum SlotLayerState {
    Resolvent {
        prev_x: CudaSlice<f32>,
        prev_k: CudaSlice<f32>,
        s_mat: CudaSlice<f32>,
        r_bound: CudaSlice<f32>,
        cand_k: CudaSlice<f32>,
        cand_v: CudaSlice<f32>,
    },
    Mla {
        cache_c_kv: CudaSlice<f32>,
        cache_k_rope: CudaSlice<f32>,
    },
}

struct SlotState {
    layers: Vec<SlotLayerState>,
    logits: Vec<f32>,
    state: State,
}

struct Work {
    x: CudaSlice<f32>,
    x_in: CudaSlice<f32>,
    q_chunk: CudaSlice<f32>,
    k_raw_chunk: CudaSlice<f32>,
    v_chunk: CudaSlice<f32>,
    y_chunk: CudaSlice<f32>,
    mix_chunk: CudaSlice<f32>,
    k_blend: CudaSlice<f32>,
    gate_in: CudaSlice<f32>,
    gates_raw: CudaSlice<f32>,
    k_hat: CudaSlice<f32>,
    q_hat: CudaSlice<f32>,
    y_fast: CudaSlice<f32>,
    g_fast: CudaSlice<f32>,
    g_ep: CudaSlice<f32>,
    mat_m: CudaSlice<f32>,
    mat_p: CudaSlice<f32>,
    mat_tmp: CudaSlice<f32>,
    q_rope_chunk: CudaSlice<f32>,
    c_kv_raw_chunk: CudaSlice<f32>,
    c_kv_norm_chunk: CudaSlice<f32>,
    k_rope_raw_chunk: CudaSlice<f32>,
    sink_raw_chunk: CudaSlice<f32>,
    ffn_gate: CudaSlice<f32>,
    ffn_up: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    ids: CudaSlice<i32>,
}

pub(in crate::cuda) struct HypersphereResolventCuda {
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    info: ModelInfo,
    tokenizer: Result<Tokenizer>,
    eog: Vec<i32>,
    params: HrParams,
    embedding: DeviceTensor,
    output_norm: DeviceTensor,
    output: Option<DeviceTensor>,
    layers: Vec<DeviceHrLayer>,
    slots: Vec<SlotState>,
    active_slot: usize,
    work: Work,
    capacity: usize,
    weight_bytes_gpu: u64,
    state_bytes_per_slot: u64,
    work_bytes_gpu: u64,
}

fn state_floats_per_slot(params: &HrParams, context: usize, max_cand: usize) -> usize {
    let mut total = 0usize;
    for i in 0..params.layers {
        if params.is_mla_layer(i) {
            total += context * (params.mla_kv_lora_rank + params.mla_qk_rope_dim);
        } else {
            total += 2 * params.width
                + 2 * params.heads * params.d_head * params.d_head
                + 2 * params.heads * max_cand * params.d_head;
        }
    }
    total
}

macro_rules! hr_launch {
    ($self:ident, $name:expr, $grid:expr; $threads:expr; $smem:expr, $($arg:expr),+ $(,)?) => {{
        let cfg = LaunchConfig {
            grid_dim: $grid,
            block_dim: ($threads, 1, 1),
            shared_mem_bytes: $smem,
        };
        let mut args = $self.stream.launch_builder(&$self.functions[$name]);
        $(args.arg($arg);)+
        unsafe { args.launch(cfg) }.map_err(failure)?;
    }};
    ($self:ident, $name:expr, $grid:expr; $threads:expr, $($arg:expr),+ $(,)?) => {{
        hr_launch!($self, $name, $grid; $threads; 0, $($arg),+)
    }};
    ($self:ident, $name:expr, $grid:expr, $($arg:expr),+ $(,)?) => {{
        hr_launch!($self, $name, $grid; 256; 0, $($arg),+)
    }};
}

macro_rules! hr_project {
    ($self:ident, $t:expr, $x:expr, $y:expr, $n:expr) => {{
        let t: &DeviceTensor = $t;
        let n_i32: i32 = $n;
        if n_i32 == 1 {
            hr_launch!(
                $self,
                "matvec",
                (t.rows as u32, 1, 1),
                &t.bytes,
                &t.kind,
                $x,
                $y,
                &t.width,
                &t.rows,
                &$self.work.ids,
                &0i32,
                &0i32
            );
        } else if n_i32 >= 8 {
            hr_launch!(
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
            hr_launch!(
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
    Ok(Box::new(HypersphereResolventCuda::open_impl(
        path, config, options,
    )?))
}

pub(in crate::cuda) fn open_slots(
    path: &Path,
    config: &Config,
    options: CudaOptions,
) -> Result<Box<dyn SlotBackend>> {
    Ok(Box::new(HypersphereResolventCuda::open_impl(
        path, config, options,
    )?))
}

impl HypersphereResolventCuda {
    fn open_impl(path: &Path, config: &Config, options: CudaOptions) -> Result<Self> {
        config.validate()?;
        if options.slots == 0 || options.slots > crate::slots::MAX_SLOTS {
            return Err(invalid(format!(
                "slots must be between 1 and {}",
                crate::slots::MAX_SLOTS
            )));
        }
        if !cfg!(target_os = "linux") || config.context_tokens > 65535 {
            return Err(invalid(
                "Hypersphere-Resolvent CUDA requires Linux and context <= 65535",
            ));
        }

        let gguf = Gguf::open(path, false)?;
        let weight_bytes_gpu: u64 = gguf.tensors.values().map(Tensor::allocated_bytes).sum();
        let mut model = HypersphereResolvent::load(gguf, config, false)?;

        crate::cuda::nvrtc::ensure_libraries().map_err(failure)?;
        let cuda = CudaContext::new(options.device).map_err(failure)?;
        let major = cuda
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(failure)?;
        let minor = cuda
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(failure)?;

        // Compute available VRAM budget (respecting explicit limit + free device memory headroom)
        let free_budget = match cuda_result::mem_get_info() {
            Ok((free, _total)) => (free as u64).saturating_sub(256 << 20),
            Err(_) => u64::MAX,
        };
        let budget = options.memory_limit_bytes.min(free_budget);

        let capacity = (config.prefill_chunk.min(512) as usize).max(1);
        let p = &model.params;
        let vocab = model.info.vocab_tokens as usize;
        let d_r = p.mla_qk_rope_dim.max(2);
        let d_c = p.mla_kv_lora_rank.max(1);

        let work_floats = capacity * (7 * p.width + 2 * p.hidden + p.heads * d_r + 2 * d_c + d_r + p.heads)
            + 5 * p.width
            + 7 * p.heads
            + 3 * p.heads * p.d_head * p.d_head
            + vocab;
        let work_bytes_gpu = 4 * (work_floats as u64 + capacity as u64);

        let mut context = config.context_tokens as usize;
        let calc_max_cand = |ctx: usize| {
            let max_chunks = ctx.div_ceil(p.chunk_size) + 2;
            2 * p.chunk_size + max_chunks * p.n_landmarks
        };
        let mut max_cand = calc_max_cand(context);
        let mut per_slot_bytes = 4 * state_floats_per_slot(p, context, max_cand) as u64;

        if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * per_slot_bytes > budget {
            if options.fit_context {
                while context > p.chunk_size
                    && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * per_slot_bytes > budget
                {
                    context = (context / 2).max(p.chunk_size);
                    max_cand = calc_max_cand(context);
                    per_slot_bytes = 4 * state_floats_per_slot(p, context, max_cand) as u64;
                }
            }
            if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * per_slot_bytes > budget {
                return Err(invalid(format!(
                    "Hypersphere-Resolvent CUDA requires {} bytes (budget {} bytes)",
                    weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * per_slot_bytes,
                    budget
                )));
            }
        }

        model.params.max_cand = max_cand;
        model.info.context_tokens = context as u32;
        model.info.batch_tokens = model.info.batch_tokens.min(context as u32);
        model.info.backend = "rust-cuda".into();

        let ptx = cache::compile(
            options.kernel_cache_dir.as_deref(),
            concat!(
                include_str!("kernels.cu"),
                "\n",
                include_str!("prefill.cu"),
                "\n",
                include_str!("hypersphere_resolvent.cu")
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
            "prefill_embedding",
            "matvec",
            "prefill_matmul",
            "prefill_matmul_8",
            "normalize",
            "residual",
            "swiglu",
            "hr_sphere_project_batch",
            "hr_sphere_step_batch",
            "hr_blend_k_step",
            "hr_resolvent_fast_step",
            "hr_wave_chunk_ep_step",
            "hr_wave_chunk_roll",
            "hr_resolvent_euler32",
            "hr_mla_step",
            "hr_init_s0",
        ] {
            functions.insert(name, module.load_function(name).map_err(failure)?);
        }

        let stream = cuda.default_stream();
        let alloc = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(failure);
        let upload = |tensor: Tensor| DeviceTensor::upload(tensor, &stream);
        let plain = |tensor: Tensor| {
            if !matches!(tensor.storage, Storage::F32(_)) {
                return Err(invalid(
                    "Hypersphere-Resolvent 1D parameter tensors must be F32 in memory",
                ));
            }
            upload(tensor)
        };

        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in model.layers {
            let mixer = match layer.mixer {
                HrMixer::Resolvent(r) => {
                    let (s0_init, r0_init) = initial_s0_and_r0(
                        r.theta_s0.floats(),
                        r.theta_gamma.floats(),
                        model.params.gamma_max,
                        model.params.heads,
                        model.params.d_head,
                    );
                    DeviceMixerWeights::Resolvent(Box::new(DeviceResolventWeights {
                        conv_w0: plain(r.conv_w0)?,
                        conv_w1: plain(r.conv_w1)?,
                        gate_shift: plain(r.gate_shift)?,
                        w_q: upload(r.w_q)?,
                        w_k: upload(r.w_k)?,
                        w_v: upload(r.w_v)?,
                        w_o: upload(r.w_o)?,
                        w_gates: upload(r.w_gates)?,
                        b_gates: plain(r.b_gates)?,
                        theta_s0: plain(r.theta_s0)?,
                        theta_gamma: plain(r.theta_gamma)?,
                        landmark_queries: plain(r.landmark_queries)?,
                        theta_pool_sharp: plain(r.theta_pool_sharp)?,
                        theta_ep_sharp: plain(r.theta_ep_sharp)?,
                        theta_recency: plain(r.theta_recency)?,
                        fast1_norm: plain(r.fast1_norm)?,
                        res_norm: plain(r.res_norm)?,
                        ep_norm: plain(r.ep_norm)?,
                        s0_init,
                        r0_init,
                    }))
                }
                HrMixer::Mla(m) => DeviceMixerWeights::Mla(Box::new(DeviceMlaWeights {
                    w_q_nope: upload(m.w_q_nope)?,
                    w_q_rope: upload(m.w_q_rope)?,
                    w_dkv: upload(m.w_dkv)?,
                    kv_norm: plain(m.kv_norm)?,
                    w_uk: upload(m.w_uk)?,
                    w_uv: upload(m.w_uv)?,
                    w_k_rope: upload(m.w_k_rope)?,
                    w_sink_gate: upload(m.w_sink_gate)?,
                    b_sink_gate: plain(m.b_sink_gate)?,
                    w_o: upload(m.w_o)?,
                })),
            };

            layers.push(DeviceHrLayer {
                mixer,
                eta_mix: layer.eta_mix.map(plain).transpose()?,
                eta_ffn: layer.eta_ffn.map(plain).transpose()?,
                attn_norm: layer.attn_norm.map(plain).transpose()?,
                ffn_norm: layer.ffn_norm.map(plain).transpose()?,
                gate: upload(layer.gate)?,
                up: upload(layer.up)?,
                down: upload(layer.down)?,
            });
        }

        let mut slots = Vec::with_capacity(options.slots as usize);
        let p = &model.params;
        for _ in 0..options.slots {
            let mut slot_layers = Vec::with_capacity(layers.len());
            for layer in &layers {
                let st = match &layer.mixer {
                    DeviceMixerWeights::Resolvent(rw) => SlotLayerState::Resolvent {
                        prev_x: alloc(p.width)?,
                        prev_k: alloc(p.width)?,
                        s_mat: stream.clone_htod(&rw.s0_init).map_err(failure)?,
                        r_bound: stream.clone_htod(&rw.r0_init).map_err(failure)?,
                        cand_k: alloc(p.heads * max_cand * p.d_head)?,
                        cand_v: alloc(p.heads * max_cand * p.d_head)?,
                    },
                    DeviceMixerWeights::Mla(_) => SlotLayerState::Mla {
                        cache_c_kv: alloc(context * p.mla_kv_lora_rank)?,
                        cache_k_rope: alloc(context * p.mla_qk_rope_dim)?,
                    },
                };
                slot_layers.push(st);
            }
            slots.push(SlotState {
                layers: slot_layers,
                logits: vec![0.0; vocab],
                state: State::default(),
            });
        }

        let work = Work {
            x: alloc(capacity * p.width)?,
            x_in: alloc(capacity * p.width)?,
            q_chunk: alloc(capacity * p.width)?,
            k_raw_chunk: alloc(capacity * p.width)?,
            v_chunk: alloc(capacity * p.width)?,
            y_chunk: alloc(capacity * p.width)?,
            mix_chunk: alloc(capacity * p.width)?,
            k_blend: alloc(p.width)?,
            gate_in: alloc(p.width)?,
            gates_raw: alloc(5 * p.heads)?,
            k_hat: alloc(p.width)?,
            q_hat: alloc(p.width)?,
            y_fast: alloc(p.width)?,
            g_fast: alloc(p.heads)?,
            g_ep: alloc(p.heads)?,
            mat_m: alloc(p.heads * p.d_head * p.d_head)?,
            mat_p: alloc(p.heads * p.d_head * p.d_head)?,
            mat_tmp: alloc(p.heads * p.d_head * p.d_head)?,
            q_rope_chunk: alloc(capacity * p.heads * d_r)?,
            c_kv_raw_chunk: alloc(capacity * d_c)?,
            c_kv_norm_chunk: alloc(capacity * d_c)?,
            k_rope_raw_chunk: alloc(capacity * d_r)?,
            sink_raw_chunk: alloc(capacity * p.heads)?,
            ffn_gate: alloc(capacity * p.hidden)?,
            ffn_up: alloc(capacity * p.hidden)?,
            logits: alloc(vocab)?,
            ids: stream.alloc_zeros::<i32>(capacity).map_err(failure)?,
        };

        Ok(Self {
            embedding: upload(model.embedding)?,
            output_norm: plain(model.output_norm)?,
            output: model.output.map(upload).transpose()?,
            stream,
            functions,
            info: model.info,
            tokenizer: model.tokenizer,
            eog: model.eog,
            params: model.params,
            layers,
            slots,
            active_slot: 0,
            work,
            capacity,
            weight_bytes_gpu,
            state_bytes_per_slot: per_slot_bytes,
            work_bytes_gpu,
        })
    }

    fn reset_slot(&mut self, slot_idx: usize) -> Result<()> {
        self.slots[slot_idx].state.failed = true;
        self.stream.synchronize().map_err(failure)?;
        let heads = self.params.heads as u32;
        let d_head_u32 = self.params.d_head as u32;
        let d_head_i32 = self.params.d_head as i32;
        let gamma_max = self.params.gamma_max;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            match (&layer.mixer, &mut self.slots[slot_idx].layers[l_idx]) {
                (
                    DeviceMixerWeights::Resolvent(rw),
                    SlotLayerState::Resolvent {
                        prev_x,
                        prev_k,
                        s_mat,
                        r_bound,
                        cand_k,
                        cand_v,
                    },
                ) => {
                    self.stream.memset_zeros(prev_x).map_err(failure)?;
                    self.stream.memset_zeros(prev_k).map_err(failure)?;
                    self.stream.memset_zeros(cand_k).map_err(failure)?;
                    self.stream.memset_zeros(cand_v).map_err(failure)?;
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (heads, 1, 1),
                            block_dim: (d_head_u32, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args = self.stream.launch_builder(&self.functions["hr_init_s0"]);
                        args.arg(&mut *s_mat);
                        args.arg(&rw.theta_s0.bytes);
                        args.arg(&d_head_i32);
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    }
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (heads, 1, 1),
                            block_dim: (d_head_u32, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args =
                            self.stream.launch_builder(&self.functions["hr_resolvent_euler32"]);
                        args.arg(&*s_mat);
                        args.arg(&mut *r_bound);
                        args.arg(&rw.theta_gamma.bytes);
                        args.arg(&mut self.work.mat_m);
                        args.arg(&mut self.work.mat_p);
                        args.arg(&mut self.work.mat_tmp);
                        args.arg(&gamma_max);
                        args.arg(&d_head_i32);
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    }
                }
                (
                    DeviceMixerWeights::Mla(_),
                    SlotLayerState::Mla {
                        cache_c_kv,
                        cache_k_rope,
                    },
                ) => {
                    self.stream.memset_zeros(cache_c_kv).map_err(failure)?;
                    self.stream.memset_zeros(cache_k_rope).map_err(failure)?;
                }
                _ => unreachable!("layer weight/state mismatch"),
            }
        }
        self.stream.synchronize().map_err(failure)?;
        self.slots[slot_idx].state = State::default();
        Ok(())
    }

    fn eval_chunk(&mut self, tokens: &[i32], base_pos: i32) -> Result<()> {
        let n = tokens.len() as i32;
        let w = self.params.width as i32;
        let heads = self.params.heads as i32;
        let d_h = self.params.d_head as i32;
        let c_size = self.params.chunk_size as i32;
        let n_land = self.params.n_landmarks as i32;
        let max_cand = self.params.max_cand as i32;
        let eps = self.params.epsilon;
        let gamma_max = self.params.gamma_max;
        let rope_theta = self.params.rope_theta;
        let use_sphere = self.params.use_hypersphere;
        let slot_idx = self.active_slot;

        let vec_grid = |elems: i32| ((elems as u32).div_ceil(256), 1, 1);

        // 1. Token embeddings -> work.x (plus optional Riemannian sphere projection)
        if let [tok] = tokens {
            hr_launch!(
                self,
                "embedding",
                vec_grid(w),
                &self.embedding.bytes,
                &self.embedding.kind,
                &mut self.work.x,
                &w,
                tok
            );
        } else {
            self.stream
                .memcpy_htod(tokens, &mut self.work.ids.slice_mut(..tokens.len()))
                .map_err(failure)?;
            hr_launch!(
                self,
                "prefill_embedding",
                ((w as u32).div_ceil(256), n as u32, 1),
                &self.embedding.bytes,
                &self.embedding.kind,
                &self.work.ids,
                &mut self.work.x,
                &w
            );
        }
        if use_sphere {
            hr_launch!(
                self,
                "hr_sphere_project_batch",
                (n as u32, 1, 1),
                &mut self.work.x,
                &w,
                &n
            );
        }

        // 2. Execute all blocks (batched projections across `n`, exact causal token scan for state)
        for l_idx in 0..self.layers.len() {
            if !use_sphere {
                let norm_bytes = &self.layers[l_idx]
                    .attn_norm
                    .as_ref()
                    .expect("attn_norm")
                    .bytes;
                let cfg = LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args = self.stream.launch_builder(&self.functions["normalize"]);
                args.arg(&self.work.x);
                args.arg(norm_bytes);
                args.arg(&mut self.work.x_in);
                args.arg(&w);
                args.arg(&eps);
                unsafe { args.launch(cfg) }.map_err(failure)?;
            }

            // Borrow layer weights immutably and slot state mutably
            let layer = &self.layers[l_idx];
            match (&layer.mixer, &mut self.slots[slot_idx].layers[l_idx]) {
                (
                    DeviceMixerWeights::Resolvent(rw),
                    SlotLayerState::Resolvent {
                        prev_x,
                        prev_k,
                        s_mat,
                        r_bound,
                        cand_k,
                        cand_v,
                    },
                ) => {
                    let x_src = if use_sphere {
                        &self.work.x
                    } else {
                        &self.work.x_in
                    };
                    hr_project!(self, &rw.w_q, x_src, &mut self.work.q_chunk, n);
                    hr_project!(self, &rw.w_k, x_src, &mut self.work.k_raw_chunk, n);
                    hr_project!(self, &rw.w_v, x_src, &mut self.work.v_chunk, n);

                    for t_off in 0..n {
                        let pos = base_pos + t_off;
                        let x_src_step = if use_sphere {
                            &self.work.x
                        } else {
                            &self.work.x_in
                        };
                        hr_launch!(
                            self,
                            "hr_blend_k_step",
                            vec_grid(w),
                            x_src_step,
                            &mut *prev_x,
                            &self.work.k_raw_chunk,
                            &mut *prev_k,
                            &rw.conv_w0.bytes,
                            &rw.conv_w1.bytes,
                            &rw.gate_shift.bytes,
                            &mut self.work.k_blend,
                            &mut self.work.gate_in,
                            &w,
                            &t_off
                        );
                        hr_project!(
                            self,
                            &rw.w_gates,
                            &self.work.gate_in,
                            &mut self.work.gates_raw,
                            1i32
                        );
                        hr_launch!(
                            self,
                            "hr_resolvent_fast_step",
                            (heads as u32, 1, 1);
                            d_h as u32,
                            &self.work.q_chunk,
                            &self.work.k_blend,
                            &self.work.v_chunk,
                            &self.work.gates_raw,
                            &rw.b_gates.bytes,
                            &mut *s_mat,
                            &*r_bound,
                            &rw.fast1_norm.bytes,
                            &rw.res_norm.bytes,
                            &mut self.work.k_hat,
                            &mut self.work.q_hat,
                            &mut self.work.y_fast,
                            &mut self.work.g_fast,
                            &mut self.work.g_ep,
                            &heads,
                            &d_h,
                            &t_off
                        );
                        hr_launch!(
                            self,
                            "hr_wave_chunk_ep_step",
                            (heads as u32, 1, 1);
                            d_h as u32,
                            &self.work.q_hat,
                            &self.work.k_hat,
                            &self.work.v_chunk,
                            &self.work.y_fast,
                            &self.work.g_fast,
                            &self.work.g_ep,
                            &rw.theta_ep_sharp.bytes,
                            &rw.theta_recency.bytes,
                            &rw.ep_norm.bytes,
                            &mut *cand_k,
                            &mut *cand_v,
                            &mut self.work.y_chunk,
                            &pos,
                            &c_size,
                            &n_land,
                            &max_cand,
                            &heads,
                            &d_h,
                            &t_off
                        );

                        if (pos + 1) % c_size == 0 {
                            hr_launch!(
                                self,
                                "hr_wave_chunk_roll",
                                (heads as u32, 1, 1);
                                d_h as u32,
                                &mut *cand_k,
                                &mut *cand_v,
                                &rw.landmark_queries.bytes,
                                &rw.theta_pool_sharp.bytes,
                                &pos,
                                &c_size,
                                &n_land,
                                &max_cand,
                                &d_h
                            );
                            hr_launch!(
                                self,
                                "hr_resolvent_euler32",
                                (heads as u32, 1, 1);
                                d_h as u32,
                                &*s_mat,
                                &mut *r_bound,
                                &rw.theta_gamma.bytes,
                                &mut self.work.mat_m,
                                &mut self.work.mat_p,
                                &mut self.work.mat_tmp,
                                &gamma_max,
                                &d_h
                            );
                        }
                    }

                    hr_project!(
                        self,
                        &rw.w_o,
                        &self.work.y_chunk,
                        &mut self.work.mix_chunk,
                        n
                    );
                }
                (
                    DeviceMixerWeights::Mla(mw),
                    SlotLayerState::Mla {
                        cache_c_kv,
                        cache_k_rope,
                    },
                ) => {
                    let d_c = self.params.mla_kv_lora_rank as i32;
                    let d_r = self.params.mla_qk_rope_dim as i32;
                    let smem = ((2 * d_c + d_r + 256) as u32) * 4;
                    let x_src = if use_sphere {
                        &self.work.x
                    } else {
                        &self.work.x_in
                    };

                    hr_project!(self, &mw.w_q_nope, x_src, &mut self.work.q_chunk, n);
                    hr_project!(self, &mw.w_q_rope, x_src, &mut self.work.q_rope_chunk, n);
                    hr_project!(self, &mw.w_dkv, x_src, &mut self.work.c_kv_raw_chunk, n);
                    hr_launch!(
                        self,
                        "normalize",
                        (n as u32, 1, 1),
                        &self.work.c_kv_raw_chunk,
                        &mw.kv_norm.bytes,
                        &mut self.work.c_kv_norm_chunk,
                        &d_c,
                        &eps
                    );
                    hr_project!(self, &mw.w_k_rope, x_src, &mut self.work.k_rope_raw_chunk, n);
                    hr_project!(
                        self,
                        &mw.w_sink_gate,
                        x_src,
                        &mut self.work.sink_raw_chunk,
                        n
                    );

                    for t_off in 0..n {
                        let pos = base_pos + t_off;
                        hr_launch!(
                            self,
                            "hr_mla_step",
                            (heads as u32, 1, 1);
                            256;
                            smem,
                            &self.work.q_chunk,
                            &self.work.q_rope_chunk,
                            &self.work.c_kv_norm_chunk,
                            &self.work.k_rope_raw_chunk,
                            &mw.w_uk.bytes,
                            &mw.w_uk.kind,
                            &mw.w_uv.bytes,
                            &mw.w_uv.kind,
                            &self.work.sink_raw_chunk,
                            &mw.b_sink_gate.bytes,
                            &mut *cache_c_kv,
                            &mut *cache_k_rope,
                            &mut self.work.y_chunk,
                            &pos,
                            &heads,
                            &d_h,
                            &d_r,
                            &d_c,
                            &rope_theta,
                            &t_off
                        );
                    }

                    hr_project!(
                        self,
                        &mw.w_o,
                        &self.work.y_chunk,
                        &mut self.work.mix_chunk,
                        n
                    );
                }
                _ => unreachable!("layer weight/state mismatch"),
            }

            // Residual / Riemannian sphere step after sequence mixer
            let elems = n * w;
            if use_sphere {
                let eta_mix = &self.layers[l_idx]
                    .eta_mix
                    .as_ref()
                    .expect("eta_mix")
                    .bytes;
                hr_launch!(
                    self,
                    "hr_sphere_step_batch",
                    (n as u32, 1, 1),
                    &mut self.work.x,
                    &self.work.mix_chunk,
                    eta_mix,
                    &w,
                    &n
                );
            } else {
                hr_launch!(
                    self,
                    "residual",
                    vec_grid(elems),
                    &mut self.work.x,
                    &self.work.mix_chunk,
                    &elems
                );
                let ffn_norm = &self.layers[l_idx]
                    .ffn_norm
                    .as_ref()
                    .expect("ffn_norm")
                    .bytes;
                hr_launch!(
                    self,
                    "normalize",
                    (n as u32, 1, 1),
                    &self.work.x,
                    ffn_norm,
                    &mut self.work.x_in,
                    &w,
                    &eps
                );
            }

            // SwiGLU FFN across all `n` tokens
            {
                let x_ffn = if use_sphere {
                    &self.work.x
                } else {
                    &self.work.x_in
                };
                let g_w = &self.layers[l_idx].gate;
                let u_w = &self.layers[l_idx].up;
                hr_project!(self, g_w, x_ffn, &mut self.work.ffn_gate, n);
                hr_project!(self, u_w, x_ffn, &mut self.work.ffn_up, n);
            }
            let hidden_elems = n * (self.params.hidden as i32);
            hr_launch!(
                self,
                "swiglu",
                vec_grid(hidden_elems),
                &mut self.work.ffn_gate,
                &self.work.ffn_up,
                &hidden_elems
            );
            {
                let d_w = &self.layers[l_idx].down;
                hr_project!(self, d_w, &self.work.ffn_gate, &mut self.work.mix_chunk, n);
            }

            if use_sphere {
                let eta_ffn = &self.layers[l_idx]
                    .eta_ffn
                    .as_ref()
                    .expect("eta_ffn")
                    .bytes;
                hr_launch!(
                    self,
                    "hr_sphere_step_batch",
                    (n as u32, 1, 1),
                    &mut self.work.x,
                    &self.work.mix_chunk,
                    eta_ffn,
                    &w,
                    &n
                );
            } else {
                hr_launch!(
                    self,
                    "residual",
                    vec_grid(elems),
                    &mut self.work.x,
                    &self.work.mix_chunk,
                    &elems
                );
            }
        }
        Ok(())
    }
}

impl Backend for HypersphereResolventCuda {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        self.tokenizer.as_ref().map_err(failure)?.tokenize(text)
    }

    fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        self.tokenizer.as_ref().map_err(failure)?.detokenize(tokens)
    }

    fn reset(&mut self) -> Result<()> {
        let active = self.active_slot;
        self.reset_slot(active)
    }

    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        let slot_idx = self.active_slot;
        self.slots[slot_idx]
            .state
            .begin(tokens, position, &self.info)?;

        let mut last = 0usize;
        for (i, chunk) in tokens.chunks(self.capacity).enumerate() {
            self.eval_chunk(chunk, position as i32 + (i * self.capacity) as i32)?;
            last = chunk.len() - 1;
        }

        let w = self.params.width as i32;
        let row = self
            .work
            .x
            .slice(last * (w as usize)..(last + 1) * (w as usize));
        hr_launch!(
            self,
            "normalize",
            (1, 1, 1),
            &row,
            &self.output_norm.bytes,
            &mut self.work.x_in,
            &w,
            &self.params.epsilon
        );
        let head = self.output.as_ref().unwrap_or(&self.embedding);
        hr_project!(self, head, &self.work.x_in, &mut self.work.logits, 1i32);

        self.stream
            .memcpy_dtoh(&self.work.logits, &mut self.slots[slot_idx].logits)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if self.slots[slot_idx].logits.iter().any(|x| !x.is_finite()) {
            return Err(failure(
                "nonfinite Hypersphere-Resolvent logits; request poisoned",
            ));
        }
        self.slots[slot_idx].state.finish(tokens.len());
        Ok(())
    }

    fn logits(&self) -> Result<&[f32]> {
        let slot = &self.slots[self.active_slot];
        slot.state.logits(&slot.logits)
    }

    fn sample_greedy(&mut self) -> Result<i32> {
        greedy(self.logits()?)
    }

    fn is_eog(&self, token: i32) -> bool {
        self.eog.contains(&token)
    }

    fn memory_usage(&self) -> Option<MemoryUsage> {
        let n_slots = self.slots.len() as u64;
        let pos = self.slots[self.active_slot].state.position;
        let chunk_idx = pos / self.params.chunk_size;
        let active_cand = 2 * self.params.chunk_size + chunk_idx.saturating_sub(1) * self.params.n_landmarks;
        let mut live_floats = 0usize;
        for i in 0..self.params.layers {
            if self.params.is_mla_layer(i) {
                live_floats += pos * (self.params.mla_kv_lora_rank + self.params.mla_qk_rope_dim);
            } else {
                live_floats += 2 * self.params.width
                    + 2 * self.params.heads * self.params.d_head * self.params.d_head
                    + 2 * self.params.heads * active_cand * self.params.d_head;
            }
        }
        let kv_allocated = n_slots * self.state_bytes_per_slot;
        let logits_bytes = 4 * (self.info.vocab_tokens as u64);
        Some(MemoryUsage {
            allocation_domain: "cuda-device",
            weights_allocated_bytes: self.weight_bytes_gpu,
            kv_allocated_bytes: kv_allocated,
            kv_live_bytes: 4 * (live_floats as u64),
            workspace_allocated_bytes: self.work_bytes_gpu.saturating_sub(logits_bytes),
            logits_allocated_bytes: logits_bytes,
            token_state_allocated_bytes: 0,
            prefix_capacity_bytes: 0,
            prefix_allocated_bytes: 0,
            worker_scratch_bound_bytes: 0,
            numerical_reservation_bytes: self.weight_bytes_gpu + kv_allocated + self.work_bytes_gpu,
        })
    }
}

impl SlotBackend for HypersphereResolventCuda {
    fn slot_count(&self) -> usize {
        self.slots.len()
    }

    fn select_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.slots.len() {
            return Err(crate::Error::Invalid(format!("slot {slot} out of range")));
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
            return Err(crate::Error::Invalid(format!("slot {slot} out of range")));
        }
        self.reset_slot(slot)
    }

    fn device_alive(&mut self) -> Result<()> {
        self.stream.synchronize().map_err(failure)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::{ReferenceBackend, hypersphere_resolvent::tests::write_synthetic_hr_gguf};
    use std::fs;

    #[test]
    fn hypersphere_resolvent_cuda_matches_cpu_and_isolates_slots() -> Result<()> {
        if CudaContext::new(0).is_err() {
            return Ok(());
        }
        let gguf_path = std::env::temp_dir().join(format!(
            "palito-hr-test-{}.gguf",
            std::process::id()
        ));
        write_synthetic_hr_gguf(&gguf_path);

        let config = Config {
            context_tokens: 64,
            batch_tokens: 32,
            prefill_chunk: 8,
            threads: 2,
        };
        // 13 tokens crosses THREE C=4 chunk boundaries (rolls landmarks + refreshes Euler-32 twice)
        let seq_a = [5, 19, 42, 7, 88, 12, 63, 101, 4, 77, 29, 14, 91];
        let seq_b = [33, 8, 120, 44, 2, 99, 15, 70, 61];

        let mut cpu = ReferenceBackend::open(&gguf_path, &config)?;
        cpu.evaluate(&seq_a, 0)?;
        let cpu_logits_a = cpu.logits()?.to_vec();

        // 1. Batched CUDA prefill parity vs CPU
        let mut cuda_slots = open_slots(
            &gguf_path,
            &config,
            CudaOptions {
                slots: 2,
                ..Default::default()
            },
        )?;
        cuda_slots.select_slot(0)?;
        cuda_slots.evaluate(&seq_a, 0)?;
        let cuda_batched_a = cuda_slots.logits()?.to_vec();

        let max_diff_batched = cpu_logits_a
            .iter()
            .zip(&cuda_batched_a)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_batched < 1e-5,
            "CUDA batched vs CPU max diff {max_diff_batched}"
        );

        // 2. Interleave Slot 1 with a completely different sequence, then step Slot 0 further
        cuda_slots.select_slot(1)?;
        cuda_slots.evaluate(&seq_b, 0)?;

        cpu.evaluate(&[55], seq_a.len() as u32)?;
        let cpu_next = cpu.logits()?.to_vec();

        cuda_slots.select_slot(0)?;
        cuda_slots.evaluate(&[55], seq_a.len() as u32)?;
        let cuda_slot0_next = cuda_slots.logits()?.to_vec();

        let max_diff_slot = cpu_next
            .iter()
            .zip(&cuda_slot0_next)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_slot < 1e-5,
            "Slot 0 isolation diff {max_diff_slot}"
        );

        let _ = fs::remove_file(&gguf_path);
        Ok(())
    }
}
