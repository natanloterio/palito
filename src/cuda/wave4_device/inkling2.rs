//! Streaming CUDA + `SlotBackend` execution for `inkling2` & `inkling2_loop`
//! (`ollama:inkling-2-mini`, 24 physical layers / 3-pass `[6, 18)` loop = `48` state slots,
//! dynamic `k=4` ShortConv, QK/Rel clip + `tau`, learned relative-pos + token-sink NoPE,
//! Block-6 attention residuals, and `128`-expert `top-8` `IQ4_NL` **Situ** MoE).

use super::{ARGMAX_BLOCKS, ATTN_MAX_SPLITS, compile_wave4_functions, tensor_gpu_bytes};
use crate::cuda::{
    Backend, CudaContext, CudaFunction, CudaMatmul, CudaOptions, CudaSlice, CudaStream,
    DeviceTensor, HashMap, KvCacheType, LaunchConfig, PushKernelArg, failure,
    kv::{KvBuffer, KvFormat},
    matvec_grid, result as cuda_result, sys,
};
use crate::reference::state::{State, greedy};
use crate::reference::wave4::inkling2::{Inkling2, Inkling2Params, InklingAttnNorms};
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

const MAX_DEPTH_BLOCKS: usize = 15;

enum DevAttnNorms {
    Swa {
        attn_norm: DeviceTensor,
    },
    Full {
        q_inp_norm: DeviceTensor,
        k_inp_norm: DeviceTensor,
        v_inp_norm: DeviceTensor,
        k_conv_proj: DeviceTensor,
        v_conv_proj: DeviceTensor,
    },
}

struct DevLoopCtrl {
    down: DeviceTensor,
    gain: DeviceTensor,
    forget: DeviceTensor,
}

struct DevLoopLayer {
    msg_query: CudaSlice<f32>,
    ctrls: [DevLoopCtrl; 4],
}

struct DevPhysLayer {
    norms: DevAttnNorms,
    wq: DeviceTensor,
    wk: DeviceTensor,
    wv: DeviceTensor,
    wo: DeviceTensor,
    attn_gate: DeviceTensor,
    q_clip: CudaSlice<f32>,
    sink_proj: DeviceTensor,
    attn_rel: DeviceTensor,
    rel_bias: CudaSlice<f32>,
    rel_clip: CudaSlice<f32>,
    k_conv: CudaSlice<f32>,
    v_conv: CudaSlice<f32>,
    attn_post_conv: CudaSlice<f32>,
    ffn_post_conv: CudaSlice<f32>,
    attn_res_query: Option<CudaSlice<f32>>,
    ffn_res_query: CudaSlice<f32>,
    ffn_norm: DeviceTensor,
    router: DeviceTensor,
    exp_probs_bias: Option<CudaSlice<f32>>,
    gate_up_exps: DeviceTensor,
    down_exps: DeviceTensor,
    loop_layer: Option<DevLoopLayer>,
}

struct SlotCache {
    keys: Vec<KvBuffer>,
    values: Vec<KvBuffer>,
    conv_hists: Vec<CudaSlice<f32>>,
    logits: Vec<f32>,
    sampled_token: Option<i32>,
    state: State,
}

struct Work {
    tokens: CudaSlice<i32>,
    zero_ids: CudaSlice<i32>,
    raw_emb: CudaSlice<f32>,
    cur: CudaSlice<f32>,
    inp_sa: CudaSlice<f32>,
    ffn_inp: CudaSlice<f32>,
    prelude_cur: CudaSlice<f32>,
    blocks_norm: CudaSlice<f32>,
    prelude_blocks_norm: CudaSlice<f32>,
    bank_norm: CudaSlice<f32>,
    bank_out_norm: CudaSlice<f32>,
    cur_norm: CudaSlice<f32>,
    loop_msgs: CudaSlice<f32>,
    mixed_qkv: CudaSlice<f32>,
    inputs: [CudaSlice<f32>; 3],
    ctrl_gate_in: CudaSlice<f32>,
    ctrl_low: CudaSlice<f32>,
    ctrl_gain: CudaSlice<f32>,
    ctrl_forget: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k_raw: CudaSlice<f32>,
    v_raw: CudaSlice<f32>,
    k_conv_out: CudaSlice<f32>,
    v_conv_out: CudaSlice<f32>,
    k_dyn: CudaSlice<f32>,
    v_dyn: CudaSlice<f32>,
    r: CudaSlice<f32>,
    sinks: CudaSlice<f32>,
    attn_gate: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    attn_partials: CudaSlice<f32>,
    wo_out: CudaSlice<f32>,
    sub_out: CudaSlice<f32>,
    router_logits: CudaSlice<f32>,
    selected_ids: CudaSlice<i32>,
    selected_weights: CudaSlice<f32>,
    moe_gate_up: CudaSlice<f32>,
    moe_acts: CudaSlice<f32>,
    moe_downs: CudaSlice<f32>,
    moe_out: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    argmax_scores: CudaSlice<f32>,
    argmax_ids: CudaSlice<i32>,
    argmax_out: CudaSlice<i32>,
    dummy_f32: CudaSlice<f32>,
}

pub(in crate::cuda) struct Inkling2Cuda {
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    info: ModelInfo,
    memory: MemoryUsage,
    tokenizer: Result<Tokenizer>,
    eog: Vec<i32>,
    params: Inkling2Params,
    matmul: CudaMatmul,
    embedding: DeviceTensor,
    embd_norm: DeviceTensor,
    output_res_query: CudaSlice<f32>,
    output_norm: DeviceTensor,
    output: DeviceTensor,
    phys_layers: Vec<DevPhysLayer>,
    slots: Vec<SlotCache>,
    active_slot: usize,
    work: Work,
    pinned_tok: PinnedHostSlice<i32>,
    capacity: usize,
}

impl Drop for Inkling2Cuda {
    fn drop(&mut self) {
        self.stream.context().record_err(self.stream.synchronize());
    }
}

impl Inkling2Cuda {
    pub fn open(path: &Path, config: &Config, options: CudaOptions) -> Result<Self> {
        config.validate()?;
        if options.sparse_kv_tokens.is_some() {
            return Err(invalid("--sparse-kv is not supported for inkling2_loop"));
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
        let mut model = Inkling2::load(gguf, config, false)?;

        let p = &model.params;
        if p.n_phys / p.attn_res_block_size + 2 > MAX_DEPTH_BLOCKS {
            return Err(invalid("inkling2_loop depth block count exceeds kernel limit"));
        }

        let mut weight_bytes_gpu = tensor_gpu_bytes(&model.embedding)
            + tensor_gpu_bytes(&model.embd_norm)
            + (model.output_res_query.len() * 4) as u64
            + tensor_gpu_bytes(&model.output_norm)
            + tensor_gpu_bytes(&model.output);
        for l in &model.phys_layers {
            weight_bytes_gpu += tensor_gpu_bytes(&l.wq)
                + tensor_gpu_bytes(&l.wk)
                + tensor_gpu_bytes(&l.wv)
                + tensor_gpu_bytes(&l.wo)
                + tensor_gpu_bytes(&l.attn_gate)
                + (l.q_clip.len() * 4) as u64
                + tensor_gpu_bytes(&l.sink_proj)
                + tensor_gpu_bytes(&l.attn_rel)
                + (l.rel_bias.len() * 4) as u64
                + (l.rel_clip.len() * 4) as u64
                + ((l.k_conv.len()
                    + l.v_conv.len()
                    + l.attn_post_conv.len()
                    + l.ffn_post_conv.len()
                    + l.ffn_res_query.len())
                    * 4) as u64
                + l.attn_res_query.as_ref().map_or(0, |q| (q.len() * 4) as u64)
                + tensor_gpu_bytes(&l.ffn_norm)
                + tensor_gpu_bytes(&l.router)
                + l.exp_probs_bias.as_ref().map_or(0, |b| (b.len() * 4) as u64)
                + tensor_gpu_bytes(&l.gate_up_exps)
                + tensor_gpu_bytes(&l.down_exps);
            match &l.norms {
                InklingAttnNorms::Swa { attn_norm } => {
                    weight_bytes_gpu += tensor_gpu_bytes(attn_norm);
                }
                InklingAttnNorms::Full {
                    q_inp_norm,
                    k_inp_norm,
                    v_inp_norm,
                    k_conv_proj,
                    v_conv_proj,
                } => {
                    weight_bytes_gpu += tensor_gpu_bytes(q_inp_norm)
                        + tensor_gpu_bytes(k_inp_norm)
                        + tensor_gpu_bytes(v_inp_norm)
                        + tensor_gpu_bytes(k_conv_proj)
                        + tensor_gpu_bytes(v_conv_proj);
                }
            }
            if let Some(lp) = &l.loop_layer {
                weight_bytes_gpu += (lp.msg_query.len() * 4) as u64;
                for c in &lp.ctrls {
                    weight_bytes_gpu += tensor_gpu_bytes(&c.down)
                        + tensor_gpu_bytes(&c.gain)
                        + tensor_gpu_bytes(&c.forget);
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

        let q_w = p.q_width();
        let kv_w = p.kv_width();
        let sconv_elems = p.sconv_channels() * (p.n_conv - 1);
        let max_blocks = (p.n_phys / p.attn_res_block_size + 2).max(2);

        let mut context = config.context_tokens as usize;
        let mut capacity = (config.prefill_chunk.min(128) as usize).max(1);

        let calc_work_bytes = |cap: usize| -> u64 {
            let floats = cap
                * ((18 + 3 * max_blocks) * p.width
                    + 3 * q_w
                    + 4 * kv_w
                    + 2 * p.n_conv * p.kv_heads
                    + p.heads * (p.n_rel + 1)
                    + p.gate_rank
                    + p.n_expert
                    + p.n_expert_used)
                + p.n_expert_used * (3 * p.n_ff_exp + p.width)
                + p.heads * ATTN_MAX_SPLITS * (p.head_dim + 2)
                + p.vocab_unpadded
                + ARGMAX_BLOCKS;
            (floats * 4 + cap * 8 + 4096) as u64
        };

        let can_block_kv = p.head_dim > 0 && p.head_dim.is_multiple_of(32);
        let block_kv_dim = if can_block_kv { p.head_dim } else { 16 };
        let mut kv_format = options.kv_cache.resolve(options.matmul, block_kv_dim);
        let conv_slot_bytes = (p.n_slot * sconv_elems * 4) as u64;
        let attn_kv_bytes = |ctx: usize, fmt: KvFormat| -> u64 {
            (p.n_slot as u64)
                * 2
                * fmt
                    .bytes_for_elements((ctx * kv_w) as u64)
                    .expect("aligned Inkling2 KV elements")
        };
        let mut slot_kv_bytes = conv_slot_bytes + attn_kv_bytes(context, kv_format);
        let mut work_bytes_gpu = calc_work_bytes(capacity);

        if options.kv_cache == KvCacheType::Auto
            && kv_format == KvFormat::F16
            && can_block_kv
            && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes > budget
        {
            let q8_bytes = conv_slot_bytes + attn_kv_bytes(context, KvFormat::Q8);
            if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * q8_bytes <= budget {
                kv_format = KvFormat::Q8;
                slot_kv_bytes = q8_bytes;
            } else {
                kv_format = KvFormat::Q4;
                slot_kv_bytes = conv_slot_bytes + attn_kv_bytes(context, KvFormat::Q4);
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
                    slot_kv_bytes = conv_slot_bytes + attn_kv_bytes(context, kv_format);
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
        let stream = cuda.default_stream();
        let mut staging = Vec::new();
        let mut upload = |t: Tensor| DeviceTensor::upload_with_staging(t, &stream, &mut staging);

        let embedding = upload(model.embedding)?;
        let embd_norm = upload(model.embd_norm)?;
        let output_res_query = stream.clone_htod(&model.output_res_query).map_err(failure)?;
        let output_norm = upload(model.output_norm)?;
        let output = upload(model.output)?;

        let mut phys_layers = Vec::with_capacity(model.phys_layers.len());
        for l in model.phys_layers {
            let norms = match l.norms {
                InklingAttnNorms::Swa { attn_norm } => DevAttnNorms::Swa {
                    attn_norm: upload(attn_norm)?,
                },
                InklingAttnNorms::Full {
                    q_inp_norm,
                    k_inp_norm,
                    v_inp_norm,
                    k_conv_proj,
                    v_conv_proj,
                } => DevAttnNorms::Full {
                    q_inp_norm: upload(q_inp_norm)?,
                    k_inp_norm: upload(k_inp_norm)?,
                    v_inp_norm: upload(v_inp_norm)?,
                    k_conv_proj: upload(k_conv_proj)?,
                    v_conv_proj: upload(v_conv_proj)?,
                },
            };
            let loop_layer = if let Some(lp) = l.loop_layer {
                let msg_query = stream.clone_htod(&lp.msg_query).map_err(failure)?;
                let [c0, c1, c2, c3] = lp.ctrls;
                let mut up_ctrl = |c: crate::reference::wave4::inkling2::InklingLoopCtrl| -> Result<DevLoopCtrl> {
                    Ok(DevLoopCtrl {
                        down: upload(c.down)?,
                        gain: upload(c.gain)?,
                        forget: upload(c.forget)?,
                    })
                };
                Some(DevLoopLayer {
                    msg_query,
                    ctrls: [up_ctrl(c0)?, up_ctrl(c1)?, up_ctrl(c2)?, up_ctrl(c3)?],
                })
            } else {
                None
            };
            phys_layers.push(DevPhysLayer {
                norms,
                wq: upload(l.wq)?,
                wk: upload(l.wk)?,
                wv: upload(l.wv)?,
                wo: upload(l.wo)?,
                attn_gate: upload(l.attn_gate)?,
                q_clip: stream.clone_htod(&l.q_clip).map_err(failure)?,
                sink_proj: upload(l.sink_proj)?,
                attn_rel: upload(l.attn_rel)?,
                rel_bias: stream.clone_htod(&l.rel_bias).map_err(failure)?,
                rel_clip: stream.clone_htod(&l.rel_clip).map_err(failure)?,
                k_conv: stream.clone_htod(&l.k_conv).map_err(failure)?,
                v_conv: stream.clone_htod(&l.v_conv).map_err(failure)?,
                attn_post_conv: stream.clone_htod(&l.attn_post_conv).map_err(failure)?,
                ffn_post_conv: stream.clone_htod(&l.ffn_post_conv).map_err(failure)?,
                attn_res_query: l
                    .attn_res_query
                    .map(|q| stream.clone_htod(&q).map_err(failure))
                    .transpose()?,
                ffn_res_query: stream.clone_htod(&l.ffn_res_query).map_err(failure)?,
                ffn_norm: upload(l.ffn_norm)?,
                router: upload(l.router)?,
                exp_probs_bias: l
                    .exp_probs_bias
                    .map(|b| stream.clone_htod(&b).map_err(failure))
                    .transpose()?,
                gate_up_exps: upload(l.gate_up_exps)?,
                down_exps: upload(l.down_exps)?,
                loop_layer,
            });
        }
        drop(staging);

        let alloc_f32 = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(failure);
        let alloc_i32 = |n: usize| stream.alloc_zeros::<i32>(n.max(1)).map_err(failure);

        let mut slots = Vec::with_capacity(options.slots as usize);
        for _ in 0..options.slots {
            let mut keys = Vec::with_capacity(p.n_slot);
            let mut values = Vec::with_capacity(p.n_slot);
            let mut conv_hists = Vec::with_capacity(p.n_slot);
            for _ in 0..p.n_slot {
                keys.push(KvBuffer::zeros(&stream, context * kv_w, kv_format)?);
                values.push(KvBuffer::zeros(&stream, context * kv_w, kv_format)?);
                conv_hists.push(alloc_f32(sconv_elems)?);
            }
            slots.push(SlotCache {
                keys,
                values,
                conv_hists,
                logits: vec![0.0; p.vocab_unpadded],
                sampled_token: None,
                state: State::default(),
            });
        }

        let work = Work {
            tokens: alloc_i32(capacity)?,
            zero_ids: alloc_i32(capacity.max(p.n_expert_used).max(4))?,
            raw_emb: alloc_f32(capacity * p.width)?,
            cur: alloc_f32(capacity * p.width)?,
            inp_sa: alloc_f32(capacity * p.width)?,
            ffn_inp: alloc_f32(capacity * p.width)?,
            prelude_cur: alloc_f32(capacity * p.width)?,
            blocks_norm: alloc_f32(max_blocks * capacity * p.width)?,
            prelude_blocks_norm: alloc_f32(max_blocks * capacity * p.width)?,
            bank_norm: alloc_f32(max_blocks * capacity * p.width)?,
            bank_out_norm: alloc_f32(capacity * p.width)?,
            cur_norm: alloc_f32(capacity * p.width)?,
            loop_msgs: alloc_f32(4 * capacity * p.width)?,
            mixed_qkv: alloc_f32(3 * capacity * p.width)?,
            inputs: [
                alloc_f32(capacity * p.width)?,
                alloc_f32(capacity * p.width)?,
                alloc_f32(capacity * p.width)?,
            ],
            ctrl_gate_in: alloc_f32(capacity * 2 * p.width)?,
            ctrl_low: alloc_f32(capacity * p.gate_rank.max(1))?,
            ctrl_gain: alloc_f32(capacity * p.width)?,
            ctrl_forget: alloc_f32(capacity * p.width)?,
            q: alloc_f32(capacity * q_w)?,
            k_raw: alloc_f32(capacity * kv_w)?,
            v_raw: alloc_f32(capacity * kv_w)?,
            k_conv_out: alloc_f32(capacity * kv_w)?,
            v_conv_out: alloc_f32(capacity * kv_w)?,
            k_dyn: alloc_f32(capacity * p.n_conv * p.kv_heads)?,
            v_dyn: alloc_f32(capacity * p.n_conv * p.kv_heads)?,
            r: alloc_f32(capacity * p.heads * p.n_rel)?,
            sinks: alloc_f32(capacity * p.heads)?,
            attn_gate: alloc_f32(capacity * q_w)?,
            attended: alloc_f32(capacity * q_w)?,
            attn_partials: alloc_f32(p.heads * ATTN_MAX_SPLITS * (p.head_dim + 2))?,
            wo_out: alloc_f32(capacity * p.width)?,
            sub_out: alloc_f32(capacity * p.width)?,
            router_logits: alloc_f32(capacity * p.n_expert)?,
            selected_ids: alloc_i32(capacity * p.n_expert_used)?,
            selected_weights: alloc_f32(capacity * p.n_expert_used)?,
            moe_gate_up: alloc_f32(p.n_expert_used * 2 * p.n_ff_exp)?,
            moe_acts: alloc_f32(p.n_expert_used * p.n_ff_exp)?,
            moe_downs: alloc_f32(p.n_expert_used * p.width)?,
            moe_out: alloc_f32(capacity * p.width)?,
            logits: alloc_f32(p.vocab_unpadded)?,
            argmax_scores: alloc_f32(ARGMAX_BLOCKS)?,
            argmax_ids: alloc_i32(ARGMAX_BLOCKS)?,
            argmax_out: alloc_i32(1)?,
            dummy_f32: alloc_f32(1)?,
        };

        let pinned_tok = unsafe { cuda.alloc_pinned::<i32>(1) }.map_err(failure)?;
        let kv_allocated_bytes = (options.slots as u64) * slot_kv_bytes;
        let logits_allocated_bytes = (p.vocab_unpadded * 4) as u64;
        let memory = MemoryUsage {
            allocation_domain: "cuda",
            weights_allocated_bytes: weight_bytes_gpu,
            kv_allocated_bytes,
            kv_live_bytes: conv_slot_bytes,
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
            embedding,
            embd_norm,
            output_res_query,
            output_norm,
            output,
            phys_layers,
            slots,
            active_slot: 0,
            work,
            pinned_tok,
            capacity,
        })
    }

    fn reset_slot_state(&mut self, slot: usize) -> Result<()> {
        for h in &mut self.slots[slot].conv_hists {
            self.stream.memset_zeros(h).map_err(failure)?;
        }
        self.slots[slot].state = State::default();
        self.slots[slot].sampled_token = None;
        Ok(())
    }

    fn eval_layer_gpu(
        &mut self,
        slot_layer_idx: usize,
        ip: usize,
        n_blocks: &mut usize,
        has_loop_msgs: bool,
        count: usize,
        start_pos: usize,
    ) -> Result<()> {
        let count_i32 = count as i32;
        let w = self.params.width;
        let w_i32 = w as i32;
        let q_w = self.params.q_width();
        let kv_w = self.params.kv_width();
        let kv_w_i32 = kv_w as i32;
        let cap_w = self.capacity * w;
        let cap_w_i32 = cap_w as i32;
        let eps = self.params.epsilon;
        let mix_eps = 1e-6f32;
        let is_swa = self.params.is_swa_phys[ip];
        let is_swa_i32 = i32::from(is_swa);
        let extent = if is_swa {
            self.params.swa_window
        } else {
            self.params.rel_extent
        };
        let extent_i32 = extent as i32;
        let swa_win_i32 = self.params.swa_window as i32;
        let heads = self.params.heads;
        let heads_i32 = heads as i32;
        let kv_heads = self.params.kv_heads;
        let kv_heads_i32 = kv_heads as i32;
        let hd = self.params.head_dim;
        let hd_i32 = hd as i32;
        let n_rel = self.params.n_rel;
        let n_rel_i32 = n_rel as i32;
        let n_conv = self.params.n_conv;
        let n_conv_i32 = n_conv as i32;
        let tot_w = (count * w) as i32;
        let slot_idx = self.active_slot;
        let fast = self.matmul.f32_tiled();

        // Save `inp_sa = cur`
        self.stream
            .memcpy_dtod(
                &self.work.cur.slice(0..count * w),
                &mut self.work.inp_sa.slice_mut(0..count * w),
            )
            .map_err(failure)?;

        // 1. Attention inputs (`mix` + optional `control` + input RMSNorms)
        if let Some(res_q) = &self.phys_layers[ip].attn_res_query {
            w4_launch!(
                self,
                "w4_inkling_norm_into_stack",
                (count as u32, 1, 1),
                &self.work.cur,
                &mut self.work.cur_norm,
                &w_i32,
                &mix_eps
            );
            let n_q = if is_swa { 1u32 } else { 3u32 };
            let nb_i32 = *n_blocks as i32;
            w4_launch!(
                self,
                "w4_inkling_mix",
                (count as u32, n_q, 1),
                &self.work.blocks_norm,
                &nb_i32,
                &cap_w_i32,
                &self.work.cur_norm,
                res_q,
                &mut self.work.mixed_qkv,
                &cap_w_i32,
                &w_i32
            );
            for j in 0..3 {
                let q_idx = if is_swa { 0 } else { j };
                let src = self
                    .work
                    .mixed_qkv
                    .slice(q_idx * cap_w..q_idx * cap_w + count * w);
                self.stream
                    .memcpy_dtod(&src, &mut self.work.inputs[j].slice_mut(0..count * w))
                    .map_err(failure)?;
            }
        } else {
            for j in 0..3 {
                self.stream
                    .memcpy_dtod(
                        &self.work.cur.slice(0..count * w),
                        &mut self.work.inputs[j].slice_mut(0..count * w),
                    )
                    .map_err(failure)?;
            }
        }

        if has_loop_msgs {
            let lp = self.phys_layers[ip]
                .loop_layer
                .as_ref()
                .expect("loop core layer");
            for j in 0..3 {
                let msg_s = self.work.loop_msgs.slice(j * cap_w..j * cap_w + count * w);
                w4_launch!(
                    self,
                    "w4_inkling_ctrl_prep",
                    (count as u32, 2, 1),
                    &self.work.inputs[j],
                    &msg_s,
                    &mut self.work.ctrl_gate_in,
                    &w_i32
                );
                w4_project!(
                    self,
                    &lp.ctrls[j].down,
                    &self.work.ctrl_gate_in,
                    &mut self.work.ctrl_low,
                    count_i32
                );
                w4_project!(
                    self,
                    &lp.ctrls[j].gain,
                    &self.work.ctrl_low,
                    &mut self.work.ctrl_gain,
                    count_i32
                );
                w4_project!(
                    self,
                    &lp.ctrls[j].forget,
                    &self.work.ctrl_low,
                    &mut self.work.ctrl_forget,
                    count_i32
                );
                w4_launch!(
                    self,
                    "w4_inkling_ctrl_apply",
                    ((tot_w as u32).div_ceil(256), 1, 1),
                    &mut self.work.inputs[j],
                    &msg_s,
                    &self.work.ctrl_gain,
                    &self.work.ctrl_forget,
                    &tot_w
                );
            }
        }

        match &self.phys_layers[ip].norms {
            DevAttnNorms::Swa { attn_norm } => {
                if has_loop_msgs {
                    for j in 0..3 {
                        self.stream
                            .memcpy_dtod(
                                &self.work.inputs[j].slice(0..count * w),
                                &mut self.work.cur_norm.slice_mut(0..count * w),
                            )
                            .map_err(failure)?;
                        w4_launch!(
                            self,
                            "w4_rms_norm",
                            (count as u32, 1, 1),
                            &self.work.cur_norm,
                            &attn_norm.bytes,
                            &mut self.work.inputs[j],
                            &w_i32,
                            &eps
                        );
                    }
                } else {
                    self.stream
                        .memcpy_dtod(
                            &self.work.inputs[0].slice(0..count * w),
                            &mut self.work.cur_norm.slice_mut(0..count * w),
                        )
                        .map_err(failure)?;
                    w4_launch!(
                        self,
                        "w4_rms_norm",
                        (count as u32, 1, 1),
                        &self.work.cur_norm,
                        &attn_norm.bytes,
                        &mut self.work.inputs[0],
                        &w_i32,
                        &eps
                    );
                    let [in0, in1, in2] = &mut self.work.inputs;
                    self.stream
                        .memcpy_dtod(&in0.slice(0..count * w), &mut in1.slice_mut(0..count * w))
                        .map_err(failure)?;
                    self.stream
                        .memcpy_dtod(&in0.slice(0..count * w), &mut in2.slice_mut(0..count * w))
                        .map_err(failure)?;
                }
            }
            DevAttnNorms::Full {
                q_inp_norm,
                k_inp_norm,
                v_inp_norm,
                ..
            } => {
                for (j, nrm) in [q_inp_norm, k_inp_norm, v_inp_norm].into_iter().enumerate() {
                    self.stream
                        .memcpy_dtod(
                            &self.work.inputs[j].slice(0..count * w),
                            &mut self.work.cur_norm.slice_mut(0..count * w),
                        )
                        .map_err(failure)?;
                    w4_launch!(
                        self,
                        "w4_rms_norm",
                        (count as u32, 1, 1),
                        &self.work.cur_norm,
                        &nrm.bytes,
                        &mut self.work.inputs[j],
                        &w_i32,
                        &eps
                    );
                }
            }
        }

        // 2. Q / K / V / R / Sinks / Gate projections + ShortConv on K/V
        let layer = &self.phys_layers[ip];
        w4_project!(self, &layer.wq, &self.work.inputs[0], &mut self.work.q, count_i32);
        w4_project!(
            self,
            &layer.wk,
            &self.work.inputs[1],
            &mut self.work.k_raw,
            count_i32
        );
        w4_project!(
            self,
            &layer.wv,
            &self.work.inputs[2],
            &mut self.work.v_raw,
            count_i32
        );
        w4_project!(
            self,
            &layer.attn_rel,
            &self.work.inputs[0],
            &mut self.work.r,
            count_i32
        );
        w4_project!(
            self,
            &layer.sink_proj,
            &self.work.inputs[0],
            &mut self.work.sinks,
            count_i32
        );
        w4_project!(
            self,
            &layer.attn_gate,
            &self.work.inputs[0],
            &mut self.work.attn_gate,
            count_i32
        );

        let has_dyn = match &layer.norms {
            DevAttnNorms::Swa { .. } => false,
            DevAttnNorms::Full {
                k_conv_proj,
                v_conv_proj,
                ..
            } => {
                w4_project!(
                    self,
                    k_conv_proj,
                    &self.work.inputs[1],
                    &mut self.work.k_dyn,
                    count_i32
                );
                w4_project!(
                    self,
                    v_conv_proj,
                    &self.work.inputs[2],
                    &mut self.work.v_dyn,
                    count_i32
                );
                true
            }
        };
        let has_dyn_i32 = i32::from(has_dyn);

        {
            let conv_hist = &mut self.slots[slot_idx].conv_hists[slot_layer_idx];
            let cfg_c = LaunchConfig {
                grid_dim: ((kv_w as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let off_k = 0i32;
            let mut args_k = self
                .stream
                .launch_builder(&self.functions["w4_inkling_shortconv"]);
            args_k.arg(&self.work.k_raw);
            args_k.arg(&self.phys_layers[ip].k_conv);
            args_k.arg(&self.work.k_dyn);
            args_k.arg(&has_dyn_i32);
            args_k.arg(&kv_heads_i32);
            args_k.arg(&mut *conv_hist);
            args_k.arg(&off_k);
            args_k.arg(&mut self.work.k_conv_out);
            args_k.arg(&kv_w_i32);
            args_k.arg(&n_conv_i32);
            args_k.arg(&count_i32);
            unsafe { args_k.launch(cfg_c) }.map_err(failure)?;

            let off_v = kv_w_i32;
            let mut args_v = self
                .stream
                .launch_builder(&self.functions["w4_inkling_shortconv"]);
            args_v.arg(&self.work.v_raw);
            args_v.arg(&self.phys_layers[ip].v_conv);
            args_v.arg(&self.work.v_dyn);
            args_v.arg(&has_dyn_i32);
            args_v.arg(&kv_heads_i32);
            args_v.arg(conv_hist);
            args_v.arg(&off_v);
            args_v.arg(&mut self.work.v_conv_out);
            args_v.arg(&kv_w_i32);
            args_v.arg(&n_conv_i32);
            args_v.arg(&count_i32);
            unsafe { args_v.launch(cfg_c) }.map_err(failure)?;
        }

        // Q/K/V/R head clip + tau + KV cache store
        let start_pos_i32 = start_pos as i32;
        let log_floor_i32 = self.params.log_scale_floor as i32;
        let log_alpha = self.params.log_scale_alpha;
        let qk_clip = self.params.qk_clip;
        let rel_clip = self.params.rel_clip;
        {
            let slot = &mut self.slots[slot_idx];
            let k_cache = &mut slot.keys[slot_layer_idx];
            let v_cache = &mut slot.values[slot_layer_idx];
            let cfg_p = LaunchConfig {
                grid_dim: ((heads + kv_heads) as u32, count as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args_p = self
                .stream
                .launch_builder(&self.functions["w4_inkling_qkrv_prep"]);
            args_p.arg(&mut self.work.q);
            args_p.arg(&self.work.k_conv_out);
            args_p.arg(&self.work.v_conv_out);
            args_p.arg(&mut self.work.r);
            args_p.arg(&self.phys_layers[ip].q_clip);
            args_p.arg(&self.phys_layers[ip].rel_clip);
            args_p.arg(k_cache);
            args_p.arg(v_cache);
            args_p.arg(&start_pos_i32);
            args_p.arg(&heads_i32);
            args_p.arg(&kv_heads_i32);
            args_p.arg(&hd_i32);
            args_p.arg(&n_rel_i32);
            args_p.arg(&is_swa_i32);
            args_p.arg(&log_floor_i32);
            args_p.arg(&log_alpha);
            args_p.arg(&qk_clip);
            args_p.arg(&rel_clip);
            args_p.arg(&eps);
            unsafe { args_p.launch(cfg_p) }.map_err(failure)?;
        }

        // Attention (Split-K on decode when active_kv > 16, else batched)
        {
            let k_cache = &self.slots[slot_idx].keys[slot_layer_idx];
            let v_cache = &self.slots[slot_idx].values[slot_layer_idx];
            let active_kv = if is_swa {
                (start_pos + 1).min(self.params.swa_window)
            } else {
                start_pos + 1
            };
            if count == 1 && active_kv > 16 {
                let num_splits = active_kv.div_ceil(16).clamp(1, ATTN_MAX_SPLITS);
                let num_splits_i32 = num_splits as i32;
                let cfg_s = LaunchConfig {
                    grid_dim: (heads as u32, num_splits as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args_s = self
                    .stream
                    .launch_builder(&self.functions["w4_inkling_attend_split_decode"]);
                args_s.arg(&self.work.q);
                args_s.arg(&self.work.r);
                args_s.arg(&self.work.sinks);
                args_s.arg(&self.phys_layers[ip].rel_bias);
                args_s.arg(k_cache);
                args_s.arg(v_cache);
                args_s.arg(&mut self.work.attn_partials);
                args_s.arg(&heads_i32);
                args_s.arg(&kv_heads_i32);
                args_s.arg(&hd_i32);
                args_s.arg(&n_rel_i32);
                args_s.arg(&extent_i32);
                args_s.arg(&start_pos_i32);
                args_s.arg(&is_swa_i32);
                args_s.arg(&swa_win_i32);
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
                    &1i32
                );
            } else {
                let cfg_b = LaunchConfig {
                    grid_dim: (heads as u32, count as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args_b = self
                    .stream
                    .launch_builder(&self.functions["w4_inkling_attend_batch"]);
                args_b.arg(&self.work.q);
                args_b.arg(&self.work.r);
                args_b.arg(&self.work.sinks);
                args_b.arg(&self.phys_layers[ip].rel_bias);
                args_b.arg(k_cache);
                args_b.arg(v_cache);
                args_b.arg(&mut self.work.attended);
                args_b.arg(&heads_i32);
                args_b.arg(&kv_heads_i32);
                args_b.arg(&hd_i32);
                args_b.arg(&n_rel_i32);
                args_b.arg(&extent_i32);
                args_b.arg(&start_pos_i32);
                args_b.arg(&is_swa_i32);
                args_b.arg(&swa_win_i32);
                unsafe { args_b.launch(cfg_b) }.map_err(failure)?;
            }
        }

        let tot_q = (count * q_w) as i32;
        w4_launch!(
            self,
            "w4_sigmoid_mul",
            ((tot_q as u32).div_ceil(256), 1, 1),
            &mut self.work.attended,
            &self.work.attn_gate,
            &tot_q
        );

        w4_project!(
            self,
            &self.phys_layers[ip].wo,
            &self.work.attended,
            &mut self.work.wo_out,
            count_i32
        );

        {
            let conv_hist = &mut self.slots[slot_idx].conv_hists[slot_layer_idx];
            let off_post = (2 * kv_w) as i32;
            let cfg_c = LaunchConfig {
                grid_dim: ((w as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args_c = self
                .stream
                .launch_builder(&self.functions["w4_inkling_shortconv"]);
            args_c.arg(&self.work.wo_out);
            args_c.arg(&self.phys_layers[ip].attn_post_conv);
            args_c.arg(&self.work.dummy_f32);
            args_c.arg(&0i32);
            args_c.arg(&1i32);
            args_c.arg(conv_hist);
            args_c.arg(&off_post);
            args_c.arg(&mut self.work.sub_out);
            args_c.arg(&w_i32);
            args_c.arg(&n_conv_i32);
            args_c.arg(&count_i32);
            unsafe { args_c.launch(cfg_c) }.map_err(failure)?;
        }

        // 3. Block-6 residual update (`inkling2.cpp:395-401`)
        if ip % self.params.attn_res_block_size == 0 {
            let blk_idx = *n_blocks;
            *n_blocks += 1;
            let mut dst_blk = self
                .work
                .blocks_norm
                .slice_mut(blk_idx * cap_w..blk_idx * cap_w + count * w);
            w4_launch!(
                self,
                "w4_inkling_norm_into_stack",
                (count as u32, 1, 1),
                &self.work.inp_sa,
                &mut dst_blk,
                &w_i32,
                &mix_eps
            );
            self.stream
                .memcpy_dtod(
                    &self.work.sub_out.slice(0..count * w),
                    &mut self.work.ffn_inp.slice_mut(0..count * w),
                )
                .map_err(failure)?;
        } else {
            self.stream
                .memcpy_dtod(
                    &self.work.inp_sa.slice(0..count * w),
                    &mut self.work.ffn_inp.slice_mut(0..count * w),
                )
                .map_err(failure)?;
            w4_launch!(
                self,
                "w4_add_inplace",
                ((tot_w as u32).div_ceil(256), 1, 1),
                &mut self.work.ffn_inp,
                &self.work.sub_out,
                &tot_w
            );
        }

        // 4. MoE + Situ + FFN post-ShortConv
        w4_launch!(
            self,
            "w4_inkling_norm_into_stack",
            (count as u32, 1, 1),
            &self.work.ffn_inp,
            &mut self.work.cur_norm,
            &w_i32,
            &mix_eps
        );
        let nb_i32 = *n_blocks as i32;
        w4_launch!(
            self,
            "w4_inkling_mix",
            (count as u32, 1, 1),
            &self.work.blocks_norm,
            &nb_i32,
            &cap_w_i32,
            &self.work.cur_norm,
            &self.phys_layers[ip].ffn_res_query,
            &mut self.work.inputs[0],
            &cap_w_i32,
            &w_i32
        );

        if has_loop_msgs {
            let lp = self.phys_layers[ip]
                .loop_layer
                .as_ref()
                .expect("loop core layer");
            let msg_s = self.work.loop_msgs.slice(3 * cap_w..3 * cap_w + count * w);
            w4_launch!(
                self,
                "w4_inkling_ctrl_prep",
                (count as u32, 2, 1),
                &self.work.inputs[0],
                &msg_s,
                &mut self.work.ctrl_gate_in,
                &w_i32
            );
            w4_project!(
                self,
                &lp.ctrls[3].down,
                &self.work.ctrl_gate_in,
                &mut self.work.ctrl_low,
                count_i32
            );
            w4_project!(
                self,
                &lp.ctrls[3].gain,
                &self.work.ctrl_low,
                &mut self.work.ctrl_gain,
                count_i32
            );
            w4_project!(
                self,
                &lp.ctrls[3].forget,
                &self.work.ctrl_low,
                &mut self.work.ctrl_forget,
                count_i32
            );
            w4_launch!(
                self,
                "w4_inkling_ctrl_apply",
                ((tot_w as u32).div_ceil(256), 1, 1),
                &mut self.work.inputs[0],
                &msg_s,
                &self.work.ctrl_gain,
                &self.work.ctrl_forget,
                &tot_w
            );
        }

        {
            let [in0, in1, _] = &mut self.work.inputs;
            let cfg_n = LaunchConfig {
                grid_dim: (count as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args_n = self.stream.launch_builder(&self.functions["w4_rms_norm"]);
            args_n.arg(&*in0);
            args_n.arg(&self.phys_layers[ip].ffn_norm.bytes);
            args_n.arg(in1);
            args_n.arg(&w_i32);
            args_n.arg(&eps);
            unsafe { args_n.launch(cfg_n) }.map_err(failure)?;
        }

        let n_exp_i32 = self.params.n_expert as i32;
        let k_used = self.params.n_expert_used;
        let k_used_i32 = k_used as i32;
        let n_ff_exp = self.params.n_ff_exp;
        let n_ff_exp_i32 = n_ff_exp as i32;
        let w_scale = self.params.expert_weights_scale;
        let norm_eps = 1e-20_f32;
        let beta = self.params.situ_beta;
        let lb = self.params.situ_linear_beta;
        let moe_kernel = if fast { "w4_matvec_fast" } else { "matvec" };

        w4_project!(
            self,
            &self.phys_layers[ip].router,
            &self.work.inputs[1],
            &mut self.work.router_logits,
            count_i32
        );
        let (bias_buf, has_bias) = match &self.phys_layers[ip].exp_probs_bias {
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
            &1i32,
            &w_scale,
            &norm_eps
        );

        for t in 0..count {
            let in_t = self.work.inputs[1].slice(t * w..(t + 1) * w);
            let ids_t = self.work.selected_ids.slice(t * k_used..(t + 1) * k_used);
            let w_t = self
                .work
                .selected_weights
                .slice(t * k_used..(t + 1) * k_used);

            let gu = &self.phys_layers[ip].gate_up_exps;
            let grid_gu = matvec_grid(self.matmul, gu.kind, gu.rows, k_used as u32, gu.width);
            w4_launch!(
                self,
                moe_kernel,
                grid_gu,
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
                "w4_situ_fused_gate_up",
                ((n_ff_exp as u32).div_ceil(256), k_used as u32, 1),
                &self.work.moe_gate_up,
                &mut self.work.moe_acts,
                &n_ff_exp_i32,
                &k_used_i32,
                &beta,
                &lb
            );

            let dn = &self.phys_layers[ip].down_exps;
            let grid_d = matvec_grid(self.matmul, dn.kind, dn.rows, k_used as u32, dn.width);
            w4_launch!(
                self,
                moe_kernel,
                grid_d,
                &dn.bytes,
                &dn.kind,
                &self.work.moe_acts,
                &mut self.work.moe_downs,
                &dn.width,
                &dn.rows,
                &ids_t,
                &1i32,
                &1i32
            );

            let mut out_t = self.work.moe_out.slice_mut(t * w..(t + 1) * w);
            w4_launch!(
                self,
                "w4_moe_combine",
                ((w as u32).div_ceil(256), 1, 1),
                &self.work.moe_downs,
                &w_t,
                &self.work.dummy_f32,
                &self.work.dummy_f32,
                &0i32,
                &0i32,
                &mut out_t,
                &w_i32,
                &k_used_i32
            );
        }

        {
            let conv_hist = &mut self.slots[slot_idx].conv_hists[slot_layer_idx];
            let off_ffn = (2 * kv_w + w) as i32;
            let cfg_c = LaunchConfig {
                grid_dim: ((w as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args_c = self
                .stream
                .launch_builder(&self.functions["w4_inkling_shortconv"]);
            args_c.arg(&self.work.moe_out);
            args_c.arg(&self.phys_layers[ip].ffn_post_conv);
            args_c.arg(&self.work.dummy_f32);
            args_c.arg(&0i32);
            args_c.arg(&1i32);
            args_c.arg(conv_hist);
            args_c.arg(&off_ffn);
            args_c.arg(&mut self.work.sub_out);
            args_c.arg(&w_i32);
            args_c.arg(&n_conv_i32);
            args_c.arg(&count_i32);
            unsafe { args_c.launch(cfg_c) }.map_err(failure)?;
        }

        self.stream
            .memcpy_dtod(
                &self.work.ffn_inp.slice(0..count * w),
                &mut self.work.cur.slice_mut(0..count * w),
            )
            .map_err(failure)?;
        w4_launch!(
            self,
            "w4_add_inplace",
            ((tot_w as u32).div_ceil(256), 1, 1),
            &mut self.work.cur,
            &self.work.sub_out,
            &tot_w
        );
        Ok(())
    }

    fn forward_chunk(&mut self, tokens: &[i32], start_pos: usize) -> Result<usize> {
        let count = tokens.len();
        let w = self.params.width;
        let w_i32 = w as i32;
        let cap_w = self.capacity * w;
        let cap_w_i32 = cap_w as i32;
        let eps = self.params.epsilon;
        let mix_eps = 1e-6f32;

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
            &mut self.work.raw_emb,
            &w_i32
        );
        w4_launch!(
            self,
            "w4_rms_norm",
            (count as u32, 1, 1),
            &self.work.raw_emb,
            &self.embd_norm.bytes,
            &mut self.work.cur,
            &w_i32,
            &eps
        );

        let mut n_blocks = 0usize;
        if self.params.n_passes <= 1 {
            for ip in 0..self.params.n_phys {
                self.eval_layer_gpu(ip, ip, &mut n_blocks, false, count, start_pos)?;
            }
        } else {
            let cs = self.params.core_start;
            let ce = self.params.core_end;
            for ip in 0..cs {
                self.eval_layer_gpu(ip, ip, &mut n_blocks, false, count, start_pos)?;
            }

            let n_prelude_blocks = n_blocks;
            self.stream
                .memcpy_dtod(
                    &self.work.cur.slice(0..count * w),
                    &mut self.work.prelude_cur.slice_mut(0..count * w),
                )
                .map_err(failure)?;
            if n_prelude_blocks > 0 {
                self.stream
                    .memcpy_dtod(
                        &self.work.blocks_norm.slice(0..n_prelude_blocks * cap_w),
                        &mut self
                            .work
                            .prelude_blocks_norm
                            .slice_mut(0..n_prelude_blocks * cap_w),
                    )
                    .map_err(failure)?;
            }

            for pass in 0..self.params.n_passes {
                let mut n_bank = 0usize;
                if pass > 0 {
                    let bank_first = n_prelude_blocks + 1;
                    n_bank = n_blocks.saturating_sub(bank_first);
                    if n_bank > 0 {
                        self.stream
                            .memcpy_dtod(
                                &self
                                    .work
                                    .blocks_norm
                                    .slice(bank_first * cap_w..(bank_first + n_bank) * cap_w),
                                &mut self.work.bank_norm.slice_mut(0..n_bank * cap_w),
                            )
                            .map_err(failure)?;
                    }
                    w4_launch!(
                        self,
                        "w4_inkling_norm_into_stack",
                        (count as u32, 1, 1),
                        &self.work.cur,
                        &mut self.work.bank_out_norm,
                        &w_i32,
                        &mix_eps
                    );
                    self.stream
                        .memcpy_dtod(
                            &self.work.prelude_cur.slice(0..count * w),
                            &mut self.work.cur.slice_mut(0..count * w),
                        )
                        .map_err(failure)?;
                    if n_prelude_blocks > 0 {
                        self.stream
                            .memcpy_dtod(
                                &self
                                    .work
                                    .prelude_blocks_norm
                                    .slice(0..n_prelude_blocks * cap_w),
                                &mut self
                                    .work
                                    .blocks_norm
                                    .slice_mut(0..n_prelude_blocks * cap_w),
                            )
                            .map_err(failure)?;
                    }
                    n_blocks = n_prelude_blocks;
                }

                for ip in cs..ce {
                    let slot = if pass == 0 {
                        ip
                    } else {
                        self.params.n_phys + (pass - 1) * (ce - cs) + (ip - cs)
                    };
                    if pass == 0 {
                        self.eval_layer_gpu(slot, ip, &mut n_blocks, false, count, start_pos)?;
                    } else {
                        let nb_i32 = n_bank as i32;
                        let msg_q = &self.phys_layers[ip]
                            .loop_layer
                            .as_ref()
                            .expect("loop core layer")
                            .msg_query;
                        w4_launch!(
                            self,
                            "w4_inkling_mix",
                            (count as u32, 4, 1),
                            &self.work.bank_norm,
                            &nb_i32,
                            &cap_w_i32,
                            &self.work.bank_out_norm,
                            msg_q,
                            &mut self.work.loop_msgs,
                            &cap_w_i32,
                            &w_i32
                        );
                        self.eval_layer_gpu(slot, ip, &mut n_blocks, true, count, start_pos)?;
                    }
                }
            }

            for ip in ce..self.params.n_phys {
                self.eval_layer_gpu(ip, ip, &mut n_blocks, false, count, start_pos)?;
            }
        }

        // Output depth mix + output_norm on the last token (`count - 1`) into `work.inputs[0]`!
        w4_launch!(
            self,
            "w4_inkling_norm_into_stack",
            (count as u32, 1, 1),
            &self.work.cur,
            &mut self.work.cur_norm,
            &w_i32,
            &mix_eps
        );
        let nb_i32 = n_blocks as i32;
        w4_launch!(
            self,
            "w4_inkling_mix",
            (count as u32, 1, 1),
            &self.work.blocks_norm,
            &nb_i32,
            &cap_w_i32,
            &self.work.cur_norm,
            &self.output_res_query,
            &mut self.work.inputs[0],
            &cap_w_i32,
            &w_i32
        );
        Ok(n_blocks)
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

        let w = self.params.width;
        let w_i32 = w as i32;
        let eps = self.params.epsilon;
        let vocab_i32 = self.params.vocab_unpadded as i32;
        {
            let [in0, in1, _] = &mut self.work.inputs;
            let last_mixed = in0.slice((last_count - 1) * w..last_count * w);
            let cfg_n = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args_n = self.stream.launch_builder(&self.functions["w4_rms_norm"]);
            args_n.arg(&last_mixed);
            args_n.arg(&self.output_norm.bytes);
            args_n.arg(in1);
            args_n.arg(&w_i32);
            args_n.arg(&eps);
            unsafe { args_n.launch(cfg_n) }.map_err(failure)?;
        }
        w4_project!(
            self,
            &self.output,
            &self.work.inputs[1],
            &mut self.work.logits,
            1
        );

        let softcap = self.params.final_logit_softcap;
        if softcap > 0.0 {
            w4_launch!(
                self,
                "w4_softcap_inplace",
                ((vocab_i32 as u32).div_ceil(256), 1, 1),
                &mut self.work.logits,
                &vocab_i32,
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
                return Err(Error::Backend("nonfinite Inkling-2 CUDA logits".into()));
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
            if tok < 0 || tok as usize >= self.params.vocab_unpadded {
                self.slots[slot_idx].state.failed = true;
                return Err(Error::Backend(
                    "nonfinite Inkling-2 CUDA logits during argmax".into(),
                ));
            }
            self.slots[slot_idx].sampled_token = Some(tok);
        }

        let new_pos = position as usize + tokens.len();
        self.memory.kv_live_bytes =
            (self.params.n_slot * 2 * new_pos * self.params.kv_width() * 4) as u64;
        self.slots[slot_idx].state.finish(tokens.len());
        Ok(())
    }
}

impl Backend for Inkling2Cuda {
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
        let w_i32 = w as i32;
        let eps = self.params.epsilon;
        {
            let [in0, in1, _] = &mut self.work.inputs;
            let last_mixed = in0.slice((last_count - 1) * w..last_count * w);
            let cfg_n = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args_n = self.stream.launch_builder(&self.functions["w4_rms_norm"]);
            args_n.arg(&last_mixed);
            args_n.arg(&self.output_norm.bytes);
            args_n.arg(in1);
            args_n.arg(&w_i32);
            args_n.arg(&eps);
            unsafe { args_n.launch(cfg_n) }.map_err(failure)?;
        }
        let mut out = vec![0.0f32; w];
        self.stream
            .memcpy_dtoh(&self.work.inputs[1].slice(0..w), &mut out)
            .map_err(failure)?;
        if out.iter().any(|x| !x.is_finite()) {
            return Err(Error::Backend("nonfinite Inkling-2 CUDA embedding".into()));
        }
        l2_normalize(&mut out);
        self.reset()?;
        Ok(out)
    }
}

impl SlotBackend for Inkling2Cuda {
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
