use crate::cuda::{
    Backend, CompileOptions, CudaContext, CudaFunction, CudaMatmul, CudaOptions, CudaSlice,
    CudaStream, DeviceTensor, HashMap, KvCacheType, LaunchConfig, PushKernelArg, cache,
    dp4a_q8_kind_ok, failure,
    kv::{KvBuffer, KvFormat},
    matvec_grid, packed_decode_kind_ok, q8_1_matvec_grid, result, sys,
};
use crate::reference::qwen35::{
    Attention, HadamardSpec, LayerFfn, Qwen35, Qwen35MoeExperts, Qwen35Params,
};
use crate::reference::state::{State, greedy};
use crate::{
    Config, GenerationMode, Result,
    backend::{MemoryUsage, ModelInfo},
    gguf::Gguf,
    tokenizer::Tokenizer,
    transformer::invalid,
};
use cudarc::driver::{CudaGraph, PinnedHostSlice};
use std::{path::Path, sync::Arc};

const WY_CHUNK: usize = 64;
const WY_MAX_CHUNKS: usize = 12;
const ATTN_SPLIT_CHUNKS: usize = 84;
const ARGMAX_BLOCKS: usize = 248;

enum DeviceAttention {
    Dense {
        qg: DeviceTensor,
        k: DeviceTensor,
        v: DeviceTensor,
        q_norm: DeviceTensor,
        k_norm: DeviceTensor,
        output: DeviceTensor,
        qg_rot: bool,
        k_rot: bool,
        v_rot: bool,
        output_rot: bool,
        keys: KvBuffer,
        values: KvBuffer,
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
        qkv_rot: bool,
        z_rot: bool,
        alpha_rot: bool,
        beta_rot: bool,
        output_rot: bool,
        history: CudaSlice<f32>,
        state: CudaSlice<f32>,
    },
}

enum DeviceMoeExperts {
    FusedGateUp(DeviceTensor),
    Split { gate: DeviceTensor, up: DeviceTensor },
}

struct DeviceSharedExpert {
    gate_inp: DeviceTensor,
    gate: DeviceTensor,
    up: DeviceTensor,
    down: DeviceTensor,
}

struct DeviceMoe {
    router: DeviceTensor,
    experts: DeviceMoeExperts,
    down_exps: DeviceTensor,
    shared: Option<DeviceSharedExpert>,
}

enum DeviceFfn {
    Dense {
        gate: DeviceTensor,
        up: DeviceTensor,
        down: DeviceTensor,
        gate_rot: bool,
        up_rot: bool,
        down_rot: bool,
    },
    Moe(DeviceMoe),
}

struct DeviceLayer {
    attention: DeviceAttention,
    input_norm: DeviceTensor,
    ffn_norm: DeviceTensor,
    ffn: DeviceFfn,
}

#[inline]
fn tensor_uses_q8(t: &DeviceTensor) -> bool {
    dp4a_q8_kind_ok(t.kind, t.width)
}

impl DeviceLayer {
    /// Returns `(any_rot, need_norm_q8, need_rot_f32)` for this layer's attention entry.
    fn attn_entry_flags(&self) -> (bool, bool, bool) {
        match &self.attention {
            DeviceAttention::Dense {
                qg,
                k,
                v,
                qg_rot,
                k_rot,
                v_rot,
                ..
            } => {
                let pairs = [(*qg_rot, qg), (*k_rot, k), (*v_rot, v)];
                let any_rot = pairs.iter().any(|&(r, _)| r);
                let need_norm_q8 = pairs.iter().any(|&(r, t)| !r && tensor_uses_q8(t));
                let need_rot_f32 = pairs.iter().any(|&(r, t)| r && !tensor_uses_q8(t));
                (any_rot, need_norm_q8, need_rot_f32)
            }
            DeviceAttention::Delta {
                qkv,
                z,
                alpha,
                beta,
                qkv_rot,
                z_rot,
                alpha_rot,
                beta_rot,
                ..
            } => {
                let pairs = [
                    (*qkv_rot, qkv),
                    (*z_rot, z),
                    (*alpha_rot, alpha),
                    (*beta_rot, beta),
                ];
                let any_rot = pairs.iter().any(|&(r, _)| r);
                let need_norm_q8 = pairs.iter().any(|&(r, t)| !r && tensor_uses_q8(t));
                let need_rot_f32 = pairs.iter().any(|&(r, t)| r && !tensor_uses_q8(t));
                (any_rot, need_norm_q8, need_rot_f32)
            }
        }
    }

    /// Returns `(any_rot, need_norm_q8, need_rot_f32)` for this layer's FFN entry.
    fn ffn_entry_flags(&self) -> (bool, bool, bool) {
        match &self.ffn {
            DeviceFfn::Dense {
                gate,
                up,
                gate_rot,
                up_rot,
                ..
            } => {
                let pairs = [(*gate_rot, gate), (*up_rot, up)];
                let any_rot = pairs.iter().any(|&(r, _)| r);
                let need_norm_q8 = pairs.iter().any(|&(r, t)| !r && tensor_uses_q8(t));
                let need_rot_f32 = pairs.iter().any(|&(r, t)| r && !tensor_uses_q8(t));
                (any_rot, need_norm_q8, need_rot_f32)
            }
            DeviceFfn::Moe(moe) => {
                let mut need_q8 = tensor_uses_q8(&moe.router);
                match &moe.experts {
                    DeviceMoeExperts::FusedGateUp(gu) => need_q8 |= tensor_uses_q8(gu),
                    DeviceMoeExperts::Split { gate, up } => {
                        need_q8 |= tensor_uses_q8(gate) || tensor_uses_q8(up);
                    }
                }
                if let Some(sh) = &moe.shared {
                    need_q8 |= tensor_uses_q8(&sh.gate)
                        || tensor_uses_q8(&sh.up)
                        || tensor_uses_q8(&sh.gate_inp);
                }
                (false, need_q8, false)
            }
        }
    }
}

struct DeviceHadamard {
    block_size: i32,
    signs: HashMap<usize, CudaSlice<u8>>,
    dummy_signs: CudaSlice<u8>,
    gdn_v_grouped: bool,
    embd_inv: bool,
    output_rot: bool,
}

impl DeviceHadamard {
    fn upload(spec: HadamardSpec, stream: &Arc<CudaStream>) -> Result<Self> {
        let mut signs = HashMap::new();
        for (w, vals) in spec.signs {
            let bytes: Vec<u8> = vals.into_iter().flat_map(f32::to_le_bytes).collect();
            signs.insert(w, stream.clone_htod(&bytes).map_err(failure)?);
        }
        let dummy_signs = stream.alloc_zeros::<u8>(4).map_err(failure)?;
        Ok(Self {
            block_size: spec.block_size as i32,
            signs,
            dummy_signs,
            gdn_v_grouped: spec.gdn_v_grouped,
            embd_inv: spec.embd_inv,
            output_rot: spec.output_rot,
        })
    }

    fn signs_arg(&self, width: usize) -> (&CudaSlice<u8>, i32) {
        match self.signs.get(&width) {
            Some(buf) => (buf, 1),
            None => (&self.dummy_signs, 0),
        }
    }
}

struct Qwen35StagingSlot {
    dense_attn: Option<[CudaSlice<u8>; 4]>, // qg, k, v, output
    delta_attn: Option<[CudaSlice<u8>; 5]>, // qkv, z, alpha, beta, output
    ffn: [CudaSlice<u8>; 3],                // gate, up, down
}

struct Qwen35LayerOffload {
    gpu_layers: usize,
    slabs: Vec<(bool, crate::cuda::layer_offload::OffloadedLayerSlab)>, // (is_dense_attn, slab)
    staging: [Qwen35StagingSlot; 2],
    dma_stream: Arc<CudaStream>,
    dma_done: [cudarc::driver::CudaEvent; 2],
    compute_done: [cudarc::driver::CudaEvent; 2],
    slot_used: [bool; 2],
    bounce_host: [crate::cuda::layer_offload::HostSlabBacking; 2],
}

impl Qwen35LayerOffload {
    fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        gpu_layers: usize,
        slabs: Vec<(bool, crate::cuda::layer_offload::OffloadedLayerSlab)>,
        max_dense: Option<[usize; 4]>,
        max_delta: Option<[usize; 5]>,
        max_ffn: [usize; 3],
    ) -> Result<Self> {
        let alloc_u8 = |n: usize| stream.alloc_zeros::<u8>(n.max(1)).map_err(failure);
        let mk_slot = || -> Result<Qwen35StagingSlot> {
            Ok(Qwen35StagingSlot {
                dense_attn: match max_dense {
                    Some([a, b, c, d]) => Some([alloc_u8(a)?, alloc_u8(b)?, alloc_u8(c)?, alloc_u8(d)?]),
                    None => None,
                },
                delta_attn: match max_delta {
                    Some([a, b, c, d, e]) => {
                        Some([alloc_u8(a)?, alloc_u8(b)?, alloc_u8(c)?, alloc_u8(d)?, alloc_u8(e)?])
                    }
                    None => None,
                },
                ffn: [alloc_u8(max_ffn[0])?, alloc_u8(max_ffn[1])?, alloc_u8(max_ffn[2])?],
            })
        };
        let staging = [mk_slot()?, mk_slot()?];
        let dma_stream = ctx.new_stream().map_err(failure)?;
        let flags = Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        let mk_ev = || ctx.new_event(flags).map_err(failure);
        let dma_done = [mk_ev()?, mk_ev()?];
        let compute_done = [mk_ev()?, mk_ev()?];
        let max_slab = slabs
            .iter()
            .map(|(_, s)| s.layout.total_bytes)
            .max()
            .unwrap_or(0);
        let needs_bounce = slabs.iter().any(|(_, s)| {
            matches!(
                s.backing,
                crate::cuda::layer_offload::HostSlabBacking::Ssd { .. }
            )
        });
        let bounce_len = if needs_bounce { max_slab } else { 0 };
        let bounce_host = [
            crate::cuda::layer_offload::HostSlabBacking::alloc_host(bounce_len, true),
            crate::cuda::layer_offload::HostSlabBacking::alloc_host(bounce_len, true),
        ];
        Ok(Self {
            gpu_layers,
            slabs,
            staging,
            dma_stream,
            dma_done,
            compute_done,
            slot_used: [false, false],
            bounce_host,
        })
    }

    fn prefetch_layer(&mut self, layer_idx: usize) -> Result<()> {
        use cudarc::driver::DevicePtr;
        let rel = layer_idx
            .checked_sub(self.gpu_layers)
            .ok_or_else(|| invalid("qwen35 prefetch_layer for resident layer"))?;
        let (is_dense, slab) = &self.slabs[rel];
        let slot = rel % 2;
        if self.slot_used[slot] {
            self.dma_stream
                .wait(&self.compute_done[slot])
                .map_err(failure)?;
        }
        let base_ptr: *const u8 = match &slab.backing {
            crate::cuda::layer_offload::HostSlabBacking::Pinned { ptr, .. } => *ptr,
            crate::cuda::layer_offload::HostSlabBacking::Pageable(v) => v.as_ptr(),
            crate::cuda::layer_offload::HostSlabBacking::Ssd { .. } => {
                if self.slot_used[slot] {
                    self.dma_done[slot].synchronize().map_err(failure)?;
                }
                let dst = self.bounce_host[slot]
                    .as_mut_slice()
                    .ok_or_else(|| invalid("qwen35 bounce buffer missing"))?;
                slab.copy_into_host_buf(dst)?;
                dst.as_ptr()
            }
        };
        let st = &self.staging[slot];
        let mut dsts: Vec<&CudaSlice<u8>> = Vec::with_capacity(8);
        if *is_dense {
            let arr = st.dense_attn.as_ref().unwrap();
            dsts.extend(arr.iter());
        } else {
            let arr = st.delta_attn.as_ref().unwrap();
            dsts.extend(arr.iter());
        }
        dsts.extend(st.ffn.iter());
        for (span, dst_slice) in slab.layout.spans.iter().zip(dsts.into_iter()) {
            let (dst_ptr, _g) = dst_slice.device_ptr(&self.dma_stream);
            let src_ptr = unsafe { base_ptr.add(span.offset) }.cast::<std::ffi::c_void>();
            let status = unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    dst_ptr,
                    src_ptr,
                    span.len,
                    self.dma_stream.cu_stream(),
                )
            };
            if status != sys::cudaError_enum::CUDA_SUCCESS {
                return Err(crate::Error::Backend(format!(
                    "qwen35 layer_offload H2D failed: {status:?} (layer={layer_idx} slot={slot} dst_len={} span_len={} is_dense={})",
                    dst_slice.len(),
                    span.len,
                    *is_dense
                )));
            }
        }
        self.dma_done[slot].record(&self.dma_stream).map_err(failure)?;
        Ok(())
    }

    fn swap_into_layer(&mut self, slot: usize, layer: &mut DeviceLayer) {
        let st = &mut self.staging[slot];
        match &mut layer.attention {
            DeviceAttention::Dense { qg, k, v, output, .. } => {
                let arr = st.dense_attn.as_mut().unwrap();
                std::mem::swap(&mut qg.bytes, &mut arr[0]);
                std::mem::swap(&mut k.bytes, &mut arr[1]);
                std::mem::swap(&mut v.bytes, &mut arr[2]);
                std::mem::swap(&mut output.bytes, &mut arr[3]);
            }
            DeviceAttention::Delta { qkv, z, alpha, beta, output, .. } => {
                let arr = st.delta_attn.as_mut().unwrap();
                std::mem::swap(&mut qkv.bytes, &mut arr[0]);
                std::mem::swap(&mut z.bytes, &mut arr[1]);
                std::mem::swap(&mut alpha.bytes, &mut arr[2]);
                std::mem::swap(&mut beta.bytes, &mut arr[3]);
                std::mem::swap(&mut output.bytes, &mut arr[4]);
            }
        }
        if let DeviceFfn::Dense { gate, up, down, .. } = &mut layer.ffn {
            std::mem::swap(&mut gate.bytes, &mut st.ffn[0]);
            std::mem::swap(&mut up.bytes, &mut st.ffn[1]);
            std::mem::swap(&mut down.bytes, &mut st.ffn[2]);
        }
    }

    fn begin_layer(
        &mut self,
        idx: usize,
        n_layers: usize,
        layer: &mut DeviceLayer,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if idx + 1 == self.gpu_layers {
            self.prefetch_layer(self.gpu_layers)?;
        } else if idx >= self.gpu_layers {
            let slot = (idx - self.gpu_layers) % 2;
            compute_stream.wait(&self.dma_done[slot]).map_err(failure)?;
            self.swap_into_layer(slot, layer);
            if idx + 1 < n_layers {
                self.prefetch_layer(idx + 1)?;
            }
        }
        Ok(())
    }

    fn end_layer(
        &mut self,
        idx: usize,
        layer: &mut DeviceLayer,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if idx >= self.gpu_layers {
            let slot = (idx - self.gpu_layers) % 2;
            self.swap_into_layer(slot, layer);
            self.compute_done[slot]
                .record(compute_stream)
                .map_err(failure)?;
            self.slot_used[slot] = true;
        }
        Ok(())
    }
}

struct Hybrid {
    layer_offload: Option<Qwen35LayerOffload>,
    decode_graph: Option<CudaGraph>,
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    info: ModelInfo,
    memory: MemoryUsage,
    tokenizer: Result<Tokenizer>,
    eog: Vec<i32>,
    params: Qwen35Params,
    num_dense_layers: usize,
    epsilon: f32,
    base: f32,
    hadamard: Option<DeviceHadamard>,
    embedding: DeviceTensor,
    output_norm: DeviceTensor,
    output: Option<DeviceTensor>,
    layers: Vec<DeviceLayer>,
    work: Work,
    pinned_out: PinnedHostSlice<i32>,
    logits: Vec<f32>,
    sampled_token: Option<i32>,
    state: State,
    matmul: CudaMatmul,
    kv_format: KvFormat,
    fast_profile: bool,
    reuse_k_proj: bool,
    capacity: usize,
    /// int8-fast prefill projections on zero-spill multi-block INT8 tensor cores (mmq.cu).
    fast_mmq: Option<Qwen35FastMmq>,
    /// Dynamic shared bytes of `gqa_attend_prefill_mma_d256_g4` when loaded.
    attend_mma_shared: Option<u32>,
}

struct Qwen35FastMmq {
    xds: CudaSlice<u64>,
    sk_ctas: u32,
    x_f16: CudaSlice<u16>,
    x_scales: CudaSlice<f32>,
    values: CudaSlice<i8>,
    scales: CudaSlice<f32>,
    sums: CudaSlice<i32>,
    status: CudaSlice<i32>,
    zero_ids: CudaSlice<i32>,
    shared: HashMap<&'static str, u32>,
    f16_gemm: bool,
}

impl Qwen35FastMmq {
    fn new(
        context: &Arc<CudaContext>,
        module: &Arc<cudarc::driver::CudaModule>,
        stream: &Arc<CudaStream>,
        functions: &mut HashMap<&'static str, CudaFunction>,
        capacity: usize,
        max_inputs: usize,
        need_int8_mmq: bool,
    ) -> Result<Self> {
        for name in [
            "quantize32_q8_xds",
            "swiglu_quantize32_q8_xds",
            "sigmoid_gate_quantize32_q8_xds",
            "qwen35_delta_norm_gate_q8_xds",
            "mmq_q4_fast64_v2",
            "mmq_q4_fast128_v2",
            "mmq_q6_fast64_v2",
            "mmq_q6_fast128_v2",
            "mmq_q4_streamk_128",
            "mmq_q6_streamk_128",
            "mmq_streamk_fixup128",
            "quantize_row_f16",
            "swiglu_row_f16",
            "sigmoid_gate_row_f16",
            "qwen35_delta_norm_gate_f16_unit",
            "gemm_q4k_f16_bn128",
            "gemm_q4k_f16_bn64",
            "gemm_q4k_f16_bk64_bn64",
            "gemm_q4k_f16_bk64_bn128",
            "gemm_q6k_f16_bn128",
            "gemm_q6k_f16_bn64",
            "gemm_q6k_f16_bk64_bn64",
            "gemm_q6k_f16_bk64_bn128",
            "quantize32_q8",
            "mmq_c1_pipe128",
            "mmq_c1_pipe32",
        ] {
            let f = module.load_function(name).map_err(failure)?;
            if name.ends_with("_bk64_bn128") {
                f.set_attribute(
                    sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    65536,
                )
                .map_err(failure)?;
            }
            functions.insert(name, f);
        }
        let shared = super::shared::configure(context, module, functions)?;
        let sm_count = context
            .attribute(sys::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map_err(failure)?
            .max(1) as u32;
        let sk_ctas = 2 * sm_count;
        let max_inputs = max_inputs.next_multiple_of(32);
        let f16_gemm = std::env::var_os("PALITO_QWEN35_F16_GEMM").is_some();
        let i8_len = if !f16_gemm || need_int8_mmq {
            max_inputs
        } else {
            32
        };
        let xds_len = if !f16_gemm { max_inputs / 32 } else { 1 };
        let legacy_len = if need_int8_mmq { max_inputs / 32 } else { 1 };
        let f16_len = if f16_gemm { max_inputs } else { 32 };
        Ok(Self {
            xds: stream.alloc_zeros::<u64>(xds_len).map_err(failure)?,
            sk_ctas,
            x_f16: stream.alloc_zeros::<u16>(f16_len).map_err(failure)?,
            x_scales: stream
                .alloc_zeros::<f32>(if f16_gemm { capacity.max(1) } else { 1 })
                .map_err(failure)?,
            values: stream.alloc_zeros::<i8>(i8_len).map_err(failure)?,
            scales: stream.alloc_zeros::<f32>(legacy_len).map_err(failure)?,
            sums: stream.alloc_zeros::<i32>(legacy_len).map_err(failure)?,
            status: stream.alloc_zeros::<i32>(1).map_err(failure)?,
            zero_ids: stream.alloc_zeros::<i32>(1).map_err(failure)?,
            shared,
            f16_gemm,
        })
    }

    #[inline]
    fn fits(&self, kind: i32, width: i32, rows: i32, tokens: usize) -> bool {
        if self.f16_gemm && matches!(kind, 12 | 14) {
            return width % 256 == 0
                && rows % 128 == 0
                && tokens * width as usize <= self.x_f16.len();
        }
        matches!(kind, 8 | 12 | 13 | 14)
            && width % 256 == 0
            && rows % 128 == 0
            && tokens * width as usize <= self.values.len()
    }

    #[inline]
    fn uses_f16_for(&self, kind: i32) -> bool {
        matches!(kind, 12 | 14)
    }

    fn quantize_f16(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        x: &CudaSlice<f32>,
        tokens: i32,
        width: i32,
    ) -> Result<()> {
        if !self.f16_gemm {
            let count = tokens * width;
            let mut args = stream.launch_builder(&functions["quantize32_q8_xds"]);
            args.arg(x);
            args.arg(&mut self.values);
            args.arg(&mut self.xds);
            args.arg(&count);
            let cfg = LaunchConfig {
                grid_dim: ((count as u32).div_ceil(1024), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(cfg) }.map_err(failure)?;
            return Ok(());
        }
        let mut args = stream.launch_builder(&functions["quantize_row_f16"]);
        args.arg(x);
        args.arg(&mut self.x_f16);
        args.arg(&mut self.x_scales);
        args.arg(&width);
        let cfg = LaunchConfig {
            grid_dim: (tokens as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    fn swiglu_quantize_f16(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        tokens: i32,
        width: i32,
    ) -> Result<()> {
        if !self.f16_gemm {
            let count = tokens * width;
            let mut args = stream.launch_builder(&functions["swiglu_quantize32_q8_xds"]);
            args.arg(gate);
            args.arg(up);
            args.arg(&mut self.values);
            args.arg(&mut self.xds);
            args.arg(&count);
            let cfg = LaunchConfig {
                grid_dim: ((count as u32).div_ceil(1024), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(cfg) }.map_err(failure)?;
            return Ok(());
        }
        let mut args = stream.launch_builder(&functions["swiglu_row_f16"]);
        args.arg(gate);
        args.arg(up);
        args.arg(&mut self.x_f16);
        args.arg(&mut self.x_scales);
        args.arg(&width);
        let cfg = LaunchConfig {
            grid_dim: (tokens as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    fn sigmoid_gate_quantize_f16(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        src: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        tokens: i32,
        width: i32,
        silu: i32,
    ) -> Result<()> {
        if !self.f16_gemm {
            let count = tokens * width;
            let mut args = stream.launch_builder(&functions["sigmoid_gate_quantize32_q8_xds"]);
            args.arg(src);
            args.arg(gate);
            args.arg(&mut self.values);
            args.arg(&mut self.xds);
            args.arg(&count);
            args.arg(&silu);
            let cfg = LaunchConfig {
                grid_dim: ((count as u32).div_ceil(1024), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(cfg) }.map_err(failure)?;
            return Ok(());
        }
        let mut args = stream.launch_builder(&functions["sigmoid_gate_row_f16"]);
        args.arg(src);
        args.arg(gate);
        args.arg(&mut self.x_f16);
        args.arg(&mut self.x_scales);
        args.arg(&width);
        args.arg(&silu);
        let cfg = LaunchConfig {
            grid_dim: (tokens as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    fn delta_norm_gate_quantize_f16(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        x: &CudaSlice<f32>,
        norm_bytes: &CudaSlice<u8>,
        gate: &CudaSlice<f32>,
        v_heads: i32,
        blocks_128: u32,
        epsilon: f32,
    ) -> Result<()> {
        if !self.f16_gemm {
            let total_heads = blocks_128 as i32;
            let mut args = stream.launch_builder(&functions["qwen35_delta_norm_gate_q8_xds"]);
            args.arg(x);
            args.arg(norm_bytes);
            args.arg(gate);
            args.arg(&mut self.values);
            args.arg(&mut self.xds);
            args.arg(&total_heads);
            args.arg(&epsilon);
            let cfg = LaunchConfig {
                grid_dim: (blocks_128.div_ceil(8), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(cfg) }.map_err(failure)?;
            return Ok(());
        }
        let mut args = stream.launch_builder(&functions["qwen35_delta_norm_gate_f16_unit"]);
        args.arg(x);
        args.arg(norm_bytes);
        args.arg(gate);
        args.arg(&mut self.x_f16);
        args.arg(&mut self.x_scales);
        args.arg(&v_heads);
        args.arg(&epsilon);
        let cfg = LaunchConfig {
            grid_dim: (blocks_128, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    fn quantize_i8(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        x: &CudaSlice<f32>,
        count: i32,
    ) -> Result<()> {
        let mut args = stream.launch_builder(&functions["quantize32_q8"]);
        args.arg(x);
        args.arg(&mut self.values);
        args.arg(&mut self.scales);
        args.arg(&mut self.sums);
        args.arg(&count);
        args.arg(&mut self.status);
        let cfg = LaunchConfig {
            grid_dim: ((count as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn project_f16(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        weights: &CudaSlice<u8>,
        kind: i32,
        width: i32,
        rows: i32,
        y: &mut CudaSlice<f32>,
        sk_partials: &mut CudaSlice<f32>,
        tokens: i32,
    ) -> Result<()> {
        let row_tiles = (rows as u32).div_ceil(128);
        if !self.f16_gemm {
            let n_tiles_128 = (tokens as u32).div_ceil(128);
            let total_tiles_128 = row_tiles * n_tiles_128;
            let total_iters_128 = total_tiles_128 * ((width as u32) / 64);
            let use_streamk = tokens >= 576
                && sk_partials.len() >= (self.sk_ctas as usize) * 16_384
                && total_iters_128 >= self.sk_ctas * 2
                && !total_tiles_128.is_multiple_of(self.sk_ctas)
                && std::env::var_os("PALITO_NO_STREAMK").is_none();
            if use_streamk {
                let sk_kern = if kind == 12 {
                    "mmq_q4_streamk_128"
                } else {
                    "mmq_q6_streamk_128"
                };
                let cfg = LaunchConfig {
                    grid_dim: (self.sk_ctas, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args = stream.launch_builder(&functions[sk_kern]);
                args.arg(weights);
                args.arg(&self.values);
                args.arg(&self.xds);
                args.arg(&mut *y);
                args.arg(&mut *sk_partials);
                args.arg(&width);
                args.arg(&rows);
                args.arg(&tokens);
                unsafe { args.launch(cfg) }.map_err(failure)?;

                let sk_ctas_i = self.sk_ctas as i32;
                let mut fix = stream.launch_builder(&functions["mmq_streamk_fixup128"]);
                fix.arg(y);
                fix.arg(&*sk_partials);
                fix.arg(&width);
                fix.arg(&rows);
                fix.arg(&tokens);
                fix.arg(&sk_ctas_i);
                unsafe { fix.launch(cfg) }.map_err(failure)?;
                return Ok(());
            }
            let use_128 = tokens >= 128 && total_tiles_128 >= 144;
            let (kernel, bn) = match (kind, use_128) {
                (12, true) => ("mmq_q4_fast128_v2", 128u32),
                (12, false) => ("mmq_q4_fast64_v2", 64u32),
                (_, true) => ("mmq_q6_fast128_v2", 128u32),
                (_, false) => ("mmq_q6_fast64_v2", 64u32),
            };
            let col_tiles = (tokens as u32).div_ceil(bn);
            let base_ctas = row_tiles * col_tiles;
            let sb = (width as u32) / 256;
            let k_splits = if std::env::var_os("PALITO_MMQ_SPLITK").is_none() || base_ctas >= 170 {
                1u32
            } else if base_ctas <= 64 && sb.is_multiple_of(4) {
                4u32
            } else if base_ctas <= 112 && sb.is_multiple_of(3) {
                3u32
            } else if sb.is_multiple_of(2) {
                2u32
            } else {
                1u32
            };
            if k_splits > 1 {
                let len = tokens as usize * rows as usize;
                let mut dst = y.slice_mut(0..len);
                stream.memset_zeros(&mut dst).map_err(failure)?;
            }
            let cfg = LaunchConfig {
                grid_dim: (row_tiles, col_tiles, k_splits),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = stream.launch_builder(&functions[kernel]);
            args.arg(weights);
            args.arg(&self.values);
            args.arg(&self.xds);
            args.arg(y);
            args.arg(&width);
            args.arg(&rows);
            args.arg(&tokens);
            unsafe { args.launch(cfg) }.map_err(failure)?;
            return Ok(());
        }
        let use_bk64 = std::env::var_os("PALITO_GEMM_BK32").is_none();
        let use_128 = tokens >= 128 && row_tiles * (tokens as u32).div_ceil(128) >= 170;
        let (kernel, bn, smem) = match (kind, use_128, use_bk64) {
            (12, true, true) => ("gemm_q4k_f16_bk64_bn128", 128u32, 65536u32),
            (12, true, false) => ("gemm_q4k_f16_bn128", 128u32, 0u32),
            (12, false, true) => ("gemm_q4k_f16_bk64_bn64", 64u32, 0u32),
            (12, false, false) => ("gemm_q4k_f16_bn64", 64u32, 0u32),
            (_, true, true) => ("gemm_q6k_f16_bk64_bn128", 128u32, 65536u32),
            (_, true, false) => ("gemm_q6k_f16_bn128", 128u32, 0u32),
            (_, false, true) => ("gemm_q6k_f16_bk64_bn64", 64u32, 0u32),
            (_, false, false) => ("gemm_q6k_f16_bn64", 64u32, 0u32),
        };
        let cfg = LaunchConfig {
            grid_dim: (row_tiles, (tokens as u32).div_ceil(bn), 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        let mut args = stream.launch_builder(&functions[kernel]);
        args.arg(weights);
        args.arg(&self.x_f16);
        args.arg(&self.x_scales);
        args.arg(y);
        args.arg(&width);
        args.arg(&rows);
        args.arg(&tokens);
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn project_i8(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        weights: &CudaSlice<u8>,
        kind: i32,
        width: i32,
        rows: i32,
        y: &mut CudaSlice<f32>,
        tokens: i32,
    ) -> Result<()> {
        let row_tiles = (rows as u32).div_ceil(128);
        let tiles = |bn: u32| (tokens as u32).div_ceil(bn);
        let (kernel, columns, shared_mem_bytes) = if row_tiles * tiles(64) >= 100 {
            (
                "mmq_c1_pipe128",
                tiles(128),
                self.shared.get("mmq_c1_pipe128").copied().unwrap_or(0),
            )
        } else {
            ("mmq_c1_pipe32", tiles(32), 0)
        };
        let cfg = LaunchConfig {
            grid_dim: (row_tiles, columns, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes,
        };
        let (zero, one) = (0i32, 1i32);
        let mut args = stream.launch_builder(&functions[kernel]);
        args.arg(weights);
        args.arg(&kind);
        args.arg(&self.values);
        args.arg(&self.scales);
        args.arg(&self.sums);
        args.arg(y);
        args.arg(&width);
        args.arg(&rows);
        args.arg(&tokens);
        args.arg(&self.zero_ids);
        args.arg(&one);
        args.arg(&zero);
        args.arg(&zero);
        args.arg(&mut self.status);
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn project(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        weights: &CudaSlice<u8>,
        kind: i32,
        width: i32,
        rows: i32,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        sk_partials: &mut CudaSlice<f32>,
        tokens: i32,
    ) -> Result<()> {
        if self.uses_f16_for(kind) {
            self.quantize_f16(stream, functions, x, tokens, width)?;
            self.project_f16(
                stream,
                functions,
                weights,
                kind,
                width,
                rows,
                y,
                sk_partials,
                tokens,
            )
        } else {
            self.quantize_i8(stream, functions, x, tokens * width)?;
            self.project_i8(stream, functions, weights, kind, width, rows, y, tokens)
        }
    }
}

impl Drop for Hybrid {
    fn drop(&mut self) {
        self.stream.context().record_err(self.stream.synchronize());
    }
}

struct Work {
    x: CudaSlice<f32>,
    normalized: CudaSlice<f32>,
    hadamard: CudaSlice<f32>,
    projected: CudaSlice<f32>,
    /// Attention/DeltaNet `qkv`, then FFN `gate` (non-overlapping phases).
    qkv: CudaSlice<f32>,
    /// Dense `q`, or DeltaNet `wy_u` (mutually exclusive layer kinds).
    q: CudaSlice<f32>,
    /// Dense `k`, or DeltaNet `wy_w` (mutually exclusive layer kinds).
    k: CudaSlice<f32>,
    /// Dense `v`, or DeltaNet `wy_a` (mutually exclusive layer kinds).
    v: CudaSlice<f32>,
    /// Attention/DeltaNet `attention_gate`, then FFN `up` (non-overlapping phases).
    attention_gate: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    alpha: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    attn_partials: CudaSlice<f32>,
    wy_g: CudaSlice<f32>,
    router_logits: CudaSlice<f32>,
    selected_ids: CudaSlice<i32>,
    selected_weights: CudaSlice<f32>,
    moe_gate_up: CudaSlice<f32>,
    moe_acts: CudaSlice<f32>,
    moe_downs: CudaSlice<f32>,
    shexp_gate: CudaSlice<f32>,
    shexp_out: CudaSlice<f32>,
    readout_saved: CudaSlice<f32>,
    dummy_f32: CudaSlice<f32>,
    norm_q8: CudaSlice<u64>,
    act_q8: CudaSlice<u64>,
    q8_status: CudaSlice<i32>,
    logits: CudaSlice<f32>,
    ids: CudaSlice<i32>,
    argmax_scores: CudaSlice<f32>,
    argmax_ids: CudaSlice<i32>,
    argmax_status: CudaSlice<i32>,
    argmax_out: CudaSlice<i32>,
    decode_control: CudaSlice<i32>,
}

fn workspace_q8_u64s(p: &Qwen35Params, capacity: usize, matmul: CudaMatmul) -> (usize, usize) {
    if matmul != CudaMatmul::Int8Fast {
        return (1, 1);
    }
    let q8_cap = capacity.min(64).max(1);
    let d_attn = p.heads * p.head_dim;
    let max_attn_inner = d_attn.max(p.inner);
    let norm_blocks = q8_cap * p.width.max(32).div_ceil(32);
    let act_elems = (q8_cap * p.width.max(p.hidden).max(max_attn_inner))
        .max(p.n_expert_used * p.n_ff_exp)
        .max(32);
    let act_blocks = act_elems.div_ceil(32);
    (norm_blocks * 5, act_blocks * 5)
}

fn workspace_floats(
    p: &Qwen35Params,
    vocab: usize,
    capacity: usize,
    has_hadamard: bool,
) -> usize {
    let wy_active = capacity >= 32 && p.state_dim == 128;
    let wy_chunks = if wy_active {
        capacity.div_ceil(WY_CHUNK).min(WY_MAX_CHUNKS)
    } else {
        1
    };
    let wy_u_elems = if wy_active {
        p.v_heads * wy_chunks * WY_CHUNK * p.state_dim
    } else {
        1
    };
    let wy_a_elems = if wy_active {
        p.v_heads * wy_chunks * WY_CHUNK * WY_CHUNK
    } else {
        1
    };
    let wy_g_elems = if wy_active {
        p.v_heads * wy_chunks * WY_CHUNK
    } else {
        1
    };
    let d_attn = p.heads * p.head_dim;
    let max_attn_inner = d_attn.max(p.inner);
    let qkv_cap = p.channels.max(2 * d_attn);
    let kv_dim = p.kv_heads * p.head_dim;
    let qkv_gate_elems = capacity * qkv_cap.max(p.hidden);
    let ag_up_elems = capacity * max_attn_inner.max(p.hidden);
    let q_wyu_elems = (capacity * max_attn_inner).max(wy_u_elems);
    let k_wyw_elems = (capacity * kv_dim).max(wy_u_elems);
    let v_wya_elems = (capacity * kv_dim).max(wy_a_elems);
    let hdmd_elems = if has_hadamard {
        capacity * p.width.max(p.hidden).max(max_attn_inner)
    } else {
        1
    };
    let moe_elems = if p.n_expert > 0 {
        capacity * (p.n_expert + 2 * p.n_expert_used + 1 + p.width)
            + p.n_expert_used * (3 * p.n_ff_exp + p.width)
    } else {
        8
    };
    let max_splits = 65536usize.div_ceil(16).max(ATTN_SPLIT_CHUNKS);
    let partials_splits = if p.head_dim <= 256 && 256 % p.head_dim == 0 {
        ATTN_SPLIT_CHUNKS
    } else {
        max_splits
    };
    capacity * (3 * p.width + max_attn_inner + 2 * p.v_heads)
        + qkv_gate_elems
        + ag_up_elems
        + q_wyu_elems
        + k_wyw_elems
        + v_wya_elems
        + wy_g_elems
        + hdmd_elems
        + moe_elems
        + p.heads * partials_splits * (p.head_dim + 4)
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
    let mut model = Qwen35::load(gguf, config, false)?;
    let p = model.params;
    if p.head_dim > 256 {
        return Err(invalid("Qwen3.5 CUDA requires attention head_dim <= 256"));
    }
    let weight_bytes = model.allocated_weight_bytes();

    crate::cuda::nvrtc::ensure_libraries().map_err(failure)?;
    let cuda = CudaContext::new(options.device).map_err(failure)?;
    let (free_bytes, _) = result::mem_get_info().map_err(failure)?;
    let free_u64 = free_bytes as u64;
    let headroom_budget = free_u64
        .saturating_sub(2u64 << 30)
        .min(options.memory_limit_bytes);
    let hard_budget = free_u64.min(options.memory_limit_bytes);

    let num_dense_layers = model
        .layers
        .iter()
        .filter(|l| matches!(l.attention, Attention::Dense(_)))
        .count();
    let num_delta_layers = model.layers.len() - num_dense_layers;

    let history_elems = p.channels * (p.kernel - 1);
    let state_elems = p.v_heads * p.state_dim * p.state_dim;
    let delta_state_bytes = (num_delta_layers * (history_elems + state_elems) * 4) as u64;
    let vocab = model.info.vocab_tokens as usize;
    let has_hadamard = model.hadamard.is_some();

    let can_block_kv = num_dense_layers > 0 && p.head_dim > 0 && p.head_dim.is_multiple_of(32);
    let block_kv_dim = if can_block_kv { p.head_dim } else { 16 };
    let mut kv_format = if num_dense_layers == 0 {
        KvFormat::F32
    } else {
        options.kv_cache.resolve(options.matmul, block_kv_dim)
    };

    let cap_limit = std::env::var("PALITO_QWEN35_PREFILL_CAP")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(768);
    let mut context = config.context_tokens as usize;
    let calc_required = |ctx: usize, fmt: KvFormat| -> (usize, u64, u64) {
        let cap = config
            .prefill_chunk
            .min(config.batch_tokens)
            .min(ctx as u32)
            .clamp(1, cap_limit) as usize;
        let elems_per_layer = (p.kv_heads * p.head_dim * ctx) as u64;
        let dense_kv_bytes = (num_dense_layers as u64)
            * 2
            * fmt
                .bytes_for_elements(elems_per_layer)
                .expect("aligned Qwen3.5 KV elements");
        let ws_floats = workspace_floats(&p, vocab, cap, has_hadamard);
        let ws_ints = cap + ARGMAX_BLOCKS + 17;
        let (norm_q8_u64, act_q8_u64) = workspace_q8_u64s(&p, cap, options.matmul);
        let q8_bytes = if options.matmul == CudaMatmul::Int8Fast {
            8 * (norm_q8_u64 + act_q8_u64) as u64
        } else {
            16
        };
        let total = weight_bytes
            + dense_kv_bytes
            + delta_state_bytes
            + 4 * (ws_floats + ws_ints) as u64
            + q8_bytes;
        (cap, dense_kv_bytes, total)
    };

    if num_dense_layers > 0
        && options.kv_cache == KvCacheType::Auto
        && kv_format == KvFormat::F16
        && can_block_kv
        && calc_required(context, KvFormat::F16).2 > headroom_budget
    {
        if calc_required(context, KvFormat::Q8).2 <= headroom_budget {
            kv_format = KvFormat::Q8;
        } else {
            kv_format = KvFormat::Q4;
        }
    }

    let is_dense_only = model
        .layers
        .iter()
        .all(|l| matches!(l.ffn, LayerFfn::Dense { .. }));
    if options.fit_context {
        let min_req = calc_required(64, kv_format).2;
        if is_dense_only && (options.gpu_layers.is_some() || min_req > headroom_budget) {
            if context > 16384 {
                context = 16384;
            }
        } else {
            while context > 64 && calc_required(context, kv_format).2 > headroom_budget {
                context = (context / 2).max(64);
            }
        }
        model.info.context_tokens = context as u32;
        model.info.batch_tokens = model.info.batch_tokens.min(context as u32);
    }
    let (capacity, dense_kv_bytes, required) = calc_required(context, kv_format);
    let qwen35_offload_plan = if is_dense_only
        && (options.gpu_layers.is_some() || required > hard_budget)
    {
        let layer_bytes: Vec<u64> = model
            .layers
            .iter()
            .map(|l| {
                let attn_b = match &l.attention {
                    Attention::Dense(t) => {
                        super::tensor_packed_bytes(&t.qg)
                            + super::tensor_packed_bytes(&t.k)
                            + super::tensor_packed_bytes(&t.v)
                            + super::tensor_packed_bytes(&t.output)
                    }
                    Attention::Delta(t) => {
                        super::tensor_packed_bytes(&t.qkv)
                            + super::tensor_packed_bytes(&t.z)
                            + super::tensor_packed_bytes(&t.alpha)
                            + super::tensor_packed_bytes(&t.beta)
                            + super::tensor_packed_bytes(&t.output)
                    }
                };
                let ffn_b = match &l.ffn {
                    LayerFfn::Dense { gate, up, down, .. } => {
                        super::tensor_packed_bytes(gate)
                            + super::tensor_packed_bytes(up)
                            + super::tensor_packed_bytes(down)
                    }
                    LayerFfn::Moe(_) => 0,
                };
                attn_b + ffn_b
            })
            .collect();
        let total_layer_b: u64 = layer_bytes.iter().copied().sum();
        let fixed_b = required.saturating_sub(total_layer_b);
        let vram_for_layers = hard_budget.saturating_sub(fixed_b);
        let ram_avail = super::layer_offload::available_host_ram_bytes(4u64 << 30);
        let plan = super::layer_offload::plan_layer_tiers(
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
    if qwen35_offload_plan.is_none() && required > hard_budget {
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
    let kv_define = match kv_format {
        KvFormat::F32 => "",
        KvFormat::F16 => "#define CUDA_KV_F16 1\n",
        KvFormat::Q8 => "#define CUDA_KV_Q8 1\n",
        KvFormat::Q4 => "#define CUDA_KV_Q4 1\n",
    };
    // int8-fast: INT8 tensor-core prefill projections (mmq.cu) on sm_80+.
    let use_mmq = options.matmul == CudaMatmul::Int8Fast
        && major >= 8
        && std::env::var_os("PALITO_QWEN35_NO_MMQ").is_none();
    let mmq_src = if use_mmq {
        format!(
            "{}\n{}",
            super::shared::mmq_projection_source(),
            include_str!("gemm_f16.cu")
        )
    } else {
        String::new()
    };
    let cu_src = format!(
        "{kv_define}#define CUDA_PACKED_DECODE 1\n#define CUDA_NATIVE_HALF 1\n{}\n#define CUDA_REGISTER_PREFILL 1\n#define QWEN35_HYBRID\n{}\n#define CUDA_NORMALIZED_ATTENTION 1\n{}\n{}\n{}\n{}\n{mmq_src}",
        include_str!("kernels.cu"),
        include_str!("prefill.cu"),
        include_str!("attention.cu"),
        include_str!("decode.cu"),
        include_str!("qwen35_delta.cu"),
        concat!(
            include_str!("attention_gqa_mma_core.cu"),
            include_str!("attention_gqa_mma.cu")
        )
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
        "embedding",
        "embedding_decode",
        "prefill_embedding",
        "prefill_matmul",
        "qwen35_gemm_packed",
        "matvec",
        "matvec_packed_rows",
        "matvec_packed_qkv_rows",
        "matvec_packed_gate_up_rows",
        "qwen35_packed_delta_proj",
        "qwen35_alpha_beta_prefill_gqa",
        "normalize",
        "residual",
        "qwen35_residual_norm",
        "swiglu",
        "attention_fused",
        "attention_split",
        "attention_split_decode",
        "attention_combine",
        "attention_combine_decode",
        "attention_split_gqa",
        "attention_split_gqa_decode",
        "attention_combine_chunks",
        "attention_combine_chunks_decode",
        "qwen35_attention_flash_gqa",
        "qwen35_dense_prep_gqa",
        "qwen35_dense_prep_gqa_decode",
        "qwen35_kv_only_prep_gqa",
        "qwen35_q_only_prep_gqa",
        "qwen35_conv_l2_gqa",
        "qwen35_conv_halo",
        "qwen35_conv_l2_chunk",
        "qwen35_conv_general",
        "qwen35_l2_general",
        "qwen35_delta_gates_gqa",
        "qwen35_delta_general",
        "qwen35_delta_panel_gqa",
        "qwen35_delta_step_fast_gqa",
        "qwen35_delta_wy_prep_gqa",
        "qwen35_delta_wy_sweep_gqa",
        "qwen35_delta_norm_gate_gqa",
        "qwen35_gate_gqa",
        "qwen35_hadamard",
        "qwen35_moe_router_topk_softmax",
        "qwen35_fused_swiglu",
        "qwen35_moe_combine_shexp",
        "qwen35_argmax_stage1",
        "qwen35_argmax_stage2",
    ] {
        let entry = match (name, kv_format) {
            ("attention_fused", KvFormat::F16) => "attention_fused_f16",
            ("attention_fused", KvFormat::Q8) => "attention_fused_q8",
            ("attention_fused", KvFormat::Q4) => "attention_fused_q4",
            ("attention_split", KvFormat::F16) => "attention_split_f16",
            ("attention_split", KvFormat::Q8) => "attention_split_q8",
            ("attention_split", KvFormat::Q4) => "attention_split_q4",
            ("attention_split_decode", KvFormat::F16) => "attention_split_decode_f16",
            ("attention_split_decode", KvFormat::Q8) => "attention_split_decode_q8",
            ("attention_split_decode", KvFormat::Q4) => "attention_split_decode_q4",
            ("attention_split_gqa", KvFormat::F16) => "attention_split_gqa_f16",
            ("attention_split_gqa", KvFormat::Q8) => "attention_split_gqa_q8",
            ("attention_split_gqa", KvFormat::Q4) => "attention_split_gqa_q4",
            ("attention_split_gqa_decode", KvFormat::F16) => "attention_split_gqa_decode_f16",
            ("attention_split_gqa_decode", KvFormat::Q8) => "attention_split_gqa_decode_q8",
            ("attention_split_gqa_decode", KvFormat::Q4) => "attention_split_gqa_decode_q4",
            ("qwen35_attention_flash_gqa", KvFormat::F16) => "qwen35_attention_flash_gqa_f16",
            ("qwen35_attention_flash_gqa", KvFormat::Q8) => "qwen35_attention_flash_gqa_q8",
            ("qwen35_attention_flash_gqa", KvFormat::Q4) => "qwen35_attention_flash_gqa_q4",
            ("qwen35_dense_prep_gqa", KvFormat::F16) => "qwen35_dense_prep_gqa_f16",
            ("qwen35_dense_prep_gqa", KvFormat::Q8) => "qwen35_dense_prep_gqa_q8",
            ("qwen35_dense_prep_gqa", KvFormat::Q4) => "qwen35_dense_prep_gqa_q4",
            ("qwen35_dense_prep_gqa_decode", KvFormat::F16) => "qwen35_dense_prep_gqa_decode_f16",
            ("qwen35_dense_prep_gqa_decode", KvFormat::Q8) => "qwen35_dense_prep_gqa_decode_q8",
            ("qwen35_dense_prep_gqa_decode", KvFormat::Q4) => "qwen35_dense_prep_gqa_decode_q4",
            ("qwen35_kv_only_prep_gqa", KvFormat::F16) => "qwen35_kv_only_prep_gqa_f16",
            ("qwen35_kv_only_prep_gqa", KvFormat::Q8) => "qwen35_kv_only_prep_gqa_q8",
            ("qwen35_kv_only_prep_gqa", KvFormat::Q4) => "qwen35_kv_only_prep_gqa_q4",
            _ => name,
        };
        functions.insert(name, module.load_function(entry).map_err(failure)?);
    }
    if kv_format == KvFormat::F16 && major >= 8 {
        for name in [
            "qwen35_attend_split_gqa4_f16",
            "qwen35_attend_split_gqa4_decode_f16",
            "qwen35_attend_combine_gqa",
            "qwen35_attend_combine_gqa_decode",
        ] {
            functions.insert(name, module.load_function(name).map_err(failure)?);
        }
    }
    // F16 KV: tensor-core prefill attention for head_dim 256, GQA group 4
    // (PALITO_QWEN35_SCALAR_ATTN=1 keeps qwen35_attention_flash_gqa, for A/B checks).
    let attend_mma = if kv_format == KvFormat::F16
        && major >= 8
        && p.head_dim == 256
        && p.heads == 4 * p.kv_heads
        && std::env::var_os("PALITO_QWEN35_SCALAR_ATTN").is_none()
    {
        functions.insert(
            "gqa_attend_prefill_mma_d256_g4_t128",
            module
                .load_function("gqa_attend_prefill_mma_d256_g4_t128")
                .map_err(failure)?,
        );
        let sizes = super::shared::load_gqa_prefill_attention(
            &cuda,
            &module,
            &mut functions,
            &[("gqa_attend_prefill_mma_d256_g4", 0)],
        )?;
        Some(sizes[0])
    } else {
        None
    };
    if options.matmul == CudaMatmul::Int8Fast {
        for name in [
            "quantize_dp4a_q8_1",
            "matvec_q8_1_rows",
            "matvec_q8_1_lmhead",
            "matvec_qkv_q8_1_rows",
            "matvec_gate_up_q8_1_rows",
            "normalize_warp_q8_1",
            "qwen35_hadamard_q8_1",
            "qwen35_gate_quantize_q8_1",
            "qwen35_delta_norm_gate_q8_1",
            "qwen35_delta_norm_gate_hadamard_q8_1",
            "qwen35_residual_norm_q8_1",
            "qwen35_norm_hadamard_q8_1",
            "qwen35_residual_norm_hadamard_q8_1",
            "qwen35_packed_delta_proj_v2",
            "qwen35_matvec_q8_1_tile8",
            "qwen35_gate_up_q8_1_tile8",
        ] {
            functions.insert(name, module.load_function(name).map_err(failure)?);
        }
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
    let kv = p.kv_heads * p.head_dim * context;
    let offload_gpu_layers = qwen35_offload_plan
        .as_ref()
        .map_or(model.layers.len(), |pl| pl.gpu_layers);
    let offload_ram_layers = qwen35_offload_plan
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
    let mut offload_slabs: Vec<(bool, crate::cuda::layer_offload::OffloadedLayerSlab)> = Vec::new();
    let mut max_dense_sizes: Option<[usize; 4]> = None;
    let mut max_delta_sizes: Option<[usize; 5]> = None;
    let mut max_ffn_sizes = [0usize; 3];

    let mut layers = Vec::with_capacity(model.layers.len());
    for (layer_idx, layer) in model.layers.into_iter().enumerate() {
        let is_offloaded = layer_idx >= offload_gpu_layers;
        let mut off_mats: Vec<crate::gguf::Tensor> = Vec::new();
        let mut off_is_dense = false;
        let attention = match layer.attention {
            Attention::Dense(t) => {
                if is_offloaded {
                    off_is_dense = true;
                    let sz = [
                        super::tensor_packed_bytes(&t.qg) as usize,
                        super::tensor_packed_bytes(&t.k) as usize,
                        super::tensor_packed_bytes(&t.v) as usize,
                        super::tensor_packed_bytes(&t.output) as usize,
                    ];
                    max_dense_sizes = Some(match max_dense_sizes {
                        Some(m) => [m[0].max(sz[0]), m[1].max(sz[1]), m[2].max(sz[2]), m[3].max(sz[3])],
                        None => sz,
                    });
                    let qg_p = placeholder_tensor(&t.qg, &stream)?;
                    let k_p = placeholder_tensor(&t.k, &stream)?;
                    let v_p = placeholder_tensor(&t.v, &stream)?;
                    let out_p = placeholder_tensor(&t.output, &stream)?;
                    off_mats.push(t.qg);
                    off_mats.push(t.k);
                    off_mats.push(t.v);
                    off_mats.push(t.output);
                    DeviceAttention::Dense {
                        qg: qg_p,
                        k: k_p,
                        v: v_p,
                        q_norm: upload(t.q_norm)?,
                        k_norm: upload(t.k_norm)?,
                        output: out_p,
                        qg_rot: t.qg_rot,
                        k_rot: t.k_rot,
                        v_rot: t.v_rot,
                        output_rot: t.output_rot,
                        keys: KvBuffer::zeros(&stream, kv, kv_format)?,
                        values: KvBuffer::zeros(&stream, kv, kv_format)?,
                    }
                } else {
                    DeviceAttention::Dense {
                        qg: upload(t.qg)?,
                        k: upload(t.k)?,
                        v: upload(t.v)?,
                        q_norm: upload(t.q_norm)?,
                        k_norm: upload(t.k_norm)?,
                        output: upload(t.output)?,
                        qg_rot: t.qg_rot,
                        k_rot: t.k_rot,
                        v_rot: t.v_rot,
                        output_rot: t.output_rot,
                        keys: KvBuffer::zeros(&stream, kv, kv_format)?,
                        values: KvBuffer::zeros(&stream, kv, kv_format)?,
                    }
                }
            }
            Attention::Delta(t) => {
                if !matches!(t.conv.storage, crate::gguf::Storage::F32(_)) {
                    return Err(invalid("Qwen3.5 CUDA convolution requires F32 weights"));
                }
                if is_offloaded {
                    let sz = [
                        super::tensor_packed_bytes(&t.qkv) as usize,
                        super::tensor_packed_bytes(&t.z) as usize,
                        super::tensor_packed_bytes(&t.alpha) as usize,
                        super::tensor_packed_bytes(&t.beta) as usize,
                        super::tensor_packed_bytes(&t.output) as usize,
                    ];
                    max_delta_sizes = Some(match max_delta_sizes {
                        Some(m) => [
                            m[0].max(sz[0]),
                            m[1].max(sz[1]),
                            m[2].max(sz[2]),
                            m[3].max(sz[3]),
                            m[4].max(sz[4]),
                        ],
                        None => sz,
                    });
                    let qkv_p = placeholder_tensor(&t.qkv, &stream)?;
                    let z_p = placeholder_tensor(&t.z, &stream)?;
                    let a_p = placeholder_tensor(&t.alpha, &stream)?;
                    let b_p = placeholder_tensor(&t.beta, &stream)?;
                    let out_p = placeholder_tensor(&t.output, &stream)?;
                    off_mats.push(t.qkv);
                    off_mats.push(t.z);
                    off_mats.push(t.alpha);
                    off_mats.push(t.beta);
                    off_mats.push(t.output);
                    DeviceAttention::Delta {
                        qkv: qkv_p,
                        z: z_p,
                        alpha: a_p,
                        beta: b_p,
                        dt: upload(t.dt)?,
                        decay: upload(t.decay)?,
                        conv: upload(t.conv)?,
                        norm: upload(t.norm)?,
                        output: out_p,
                        qkv_rot: t.qkv_rot,
                        z_rot: t.z_rot,
                        alpha_rot: t.alpha_rot,
                        beta_rot: t.beta_rot,
                        output_rot: t.output_rot,
                        history: alloc(history_elems)?,
                        state: alloc(state_elems)?,
                    }
                } else {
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
                        qkv_rot: t.qkv_rot,
                        z_rot: t.z_rot,
                        alpha_rot: t.alpha_rot,
                        beta_rot: t.beta_rot,
                        output_rot: t.output_rot,
                        history: alloc(history_elems)?,
                        state: alloc(state_elems)?,
                    }
                }
            }
        };
        let ffn = match layer.ffn {
            LayerFfn::Dense {
                gate,
                up,
                down,
                gate_rot,
                up_rot,
                down_rot,
            } => {
                if is_offloaded {
                    max_ffn_sizes[0] = max_ffn_sizes[0].max(super::tensor_packed_bytes(&gate) as usize);
                    max_ffn_sizes[1] = max_ffn_sizes[1].max(super::tensor_packed_bytes(&up) as usize);
                    max_ffn_sizes[2] = max_ffn_sizes[2].max(super::tensor_packed_bytes(&down) as usize);
                    let g_p = placeholder_tensor(&gate, &stream)?;
                    let u_p = placeholder_tensor(&up, &stream)?;
                    let d_p = placeholder_tensor(&down, &stream)?;
                    off_mats.push(gate);
                    off_mats.push(up);
                    off_mats.push(down);
                    let rel = layer_idx - offload_gpu_layers;
                    let dims_kinds: Vec<(usize, u32)> = off_mats
                        .iter()
                        .map(|t| {
                            let kind = match &t.storage {
                                crate::gguf::Storage::F32(_) => 0,
                                crate::gguf::Storage::Packed { kind, .. }
                                | crate::gguf::Storage::DeferredPacked { kind, .. } => *kind,
                            };
                            (super::tensor_packed_bytes(t) as usize, kind)
                        })
                        .collect();
                    let layout = super::layer_offload::build_layer_slab_layout(&dims_kinds, 256);
                    let all_deferred = off_mats
                        .iter()
                        .all(|t| matches!(t.storage, crate::gguf::Storage::DeferredPacked { .. }));
                    let slab = if rel >= offload_ram_layers && all_deferred {
                        let sources = off_mats
                            .into_iter()
                            .map(|t| match t.storage {
                                crate::gguf::Storage::DeferredPacked {
                                    file,
                                    offset,
                                    length,
                                    ..
                                } => super::layer_offload::SsdMatrixSource {
                                    file,
                                    file_offset: offset,
                                    len: length,
                                },
                                _ => unreachable!(),
                            })
                            .collect();
                        super::layer_offload::OffloadedLayerSlab::from_ssd(layout, sources)
                    } else {
                        let mut buf = vec![0u8; layout.total_bytes];
                        for (span, t) in layout.spans.iter().zip(off_mats.into_iter()) {
                            let (_, bytes) = super::extract_tensor_bytes(&t)?;
                            buf[span.offset..span.offset + span.len].copy_from_slice(&bytes);
                        }
                        super::layer_offload::OffloadedLayerSlab::from_ram_bytes(
                            layout,
                            buf,
                            rel < offload_ram_layers,
                        )
                    };
                    offload_slabs.push((off_is_dense, slab));
                    DeviceFfn::Dense {
                        gate: g_p,
                        up: u_p,
                        down: d_p,
                        gate_rot,
                        up_rot,
                        down_rot,
                    }
                } else {
                    DeviceFfn::Dense {
                        gate: upload(gate)?,
                        up: upload(up)?,
                        down: upload(down)?,
                        gate_rot,
                        up_rot,
                        down_rot,
                    }
                }
            }
            LayerFfn::Moe(m) => {
                let experts = match m.experts {
                    Qwen35MoeExperts::FusedGateUp(gu) => {
                        DeviceMoeExperts::FusedGateUp(upload(gu)?)
                    }
                    Qwen35MoeExperts::Split { gate, up } => DeviceMoeExperts::Split {
                        gate: upload(gate)?,
                        up: upload(up)?,
                    },
                };
                let shared = match m.shared {
                    Some(sh) => Some(DeviceSharedExpert {
                        gate_inp: upload(sh.gate_inp)?,
                        gate: upload(sh.gate)?,
                        up: upload(sh.up)?,
                        down: upload(sh.down)?,
                    }),
                    None => None,
                };
                DeviceFfn::Moe(DeviceMoe {
                    router: upload(m.router)?,
                    experts,
                    down_exps: upload(m.down_exps)?,
                    shared,
                })
            }
        };
        layers.push(DeviceLayer {
            attention,
            input_norm: upload(layer.input_norm)?,
            ffn_norm: upload(layer.ffn_norm)?,
            ffn,
        });
    }

    let wy_active = capacity >= 32 && p.state_dim == 128;
    let wy_chunks = if wy_active {
        capacity.div_ceil(WY_CHUNK).min(WY_MAX_CHUNKS)
    } else {
        1
    };
    let wy_u_elems = if wy_active {
        p.v_heads * wy_chunks * WY_CHUNK * p.state_dim
    } else {
        1
    };
    let wy_a_elems = if wy_active {
        p.v_heads * wy_chunks * WY_CHUNK * WY_CHUNK
    } else {
        1
    };
    let d_attn = p.heads * p.head_dim;
    let max_attn_inner = d_attn.max(p.inner);
    let qkv_cap = p.channels.max(2 * d_attn);
    let kv_dim = p.kv_heads * p.head_dim;
    let partials_splits = if p.head_dim <= 256 && 256 % p.head_dim == 0 {
        ATTN_SPLIT_CHUNKS
    } else {
        context.div_ceil(16).max(ATTN_SPLIT_CHUNKS)
    };
    let sk_q_elems = if use_mmq && capacity >= 128 {
        let sm_count = cuda
            .attribute(sys::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map_err(failure)?
            .max(1) as usize;
        2 * sm_count * 16_384
    } else {
        1
    };
    let has_moe = p.n_expert > 0;
    let reuse_k_proj = !has_moe && !has_hadamard && use_mmq;
    let work = Work {
        x: alloc(capacity * p.width)?,
        normalized: alloc(capacity * p.width)?,
        hadamard: alloc(if has_hadamard {
            capacity * p.width.max(p.hidden).max(max_attn_inner)
        } else {
            1
        })?,
        projected: alloc(if reuse_k_proj {
            capacity.min(64).max(1) * p.width
        } else {
            capacity * p.width
        })?,
        qkv: alloc(capacity * qkv_cap.max(p.hidden))?,
        q: alloc((capacity * max_attn_inner).max(wy_u_elems).max(sk_q_elems))?,
        k: alloc(
            (capacity * kv_dim)
                .max(wy_u_elems)
                .max(if reuse_k_proj { capacity * p.width } else { 1 }),
        )?,
        v: alloc((capacity * kv_dim).max(wy_a_elems))?,
        attention_gate: alloc(capacity * max_attn_inner.max(p.hidden))?,
        attended: alloc(capacity * max_attn_inner)?,
        alpha: alloc(capacity * p.v_heads)?,
        beta: alloc(capacity * p.v_heads)?,
        attn_partials: alloc(p.heads * partials_splits * (p.head_dim + 4))?,
        wy_g: alloc(if wy_active {
            p.v_heads * wy_chunks * WY_CHUNK
        } else {
            1
        })?,
        router_logits: alloc(if has_moe { capacity * p.n_expert } else { 1 })?,
        selected_ids: stream
            .alloc_zeros(if has_moe {
                capacity * p.n_expert_used
            } else {
                1
            })
            .map_err(failure)?,
        selected_weights: alloc(if has_moe {
            capacity * p.n_expert_used
        } else {
            1
        })?,
        moe_gate_up: alloc(if has_moe {
            p.n_expert_used * 2 * p.n_ff_exp
        } else {
            1
        })?,
        moe_acts: alloc(if has_moe {
            p.n_expert_used * p.n_ff_exp
        } else {
            1
        })?,
        moe_downs: alloc(if has_moe {
            p.n_expert_used * p.width
        } else {
            1
        })?,
        shexp_gate: alloc(if has_moe { capacity } else { 1 })?,
        shexp_out: alloc(if has_moe { capacity * p.width } else { 1 })?,
        readout_saved: alloc(if p.readout_marker_token_id.is_some() {
            p.width
        } else {
            1
        })?,
        dummy_f32: alloc(1)?,
        norm_q8: {
            let (norm_u64, _) = workspace_q8_u64s(&p, capacity, options.matmul);
            stream.alloc_zeros(norm_u64).map_err(failure)?
        },
        act_q8: {
            let (_, act_u64) = workspace_q8_u64s(&p, capacity, options.matmul);
            stream.alloc_zeros(act_u64).map_err(failure)?
        },
        q8_status: stream.alloc_zeros(1).map_err(failure)?,
        logits: alloc(vocab)?,
        ids: stream.alloc_zeros(capacity).map_err(failure)?,
        argmax_scores: alloc(ARGMAX_BLOCKS)?,
        argmax_ids: stream.alloc_zeros(ARGMAX_BLOCKS).map_err(failure)?,
        argmax_status: stream.alloc_zeros(1).map_err(failure)?,
        argmax_out: stream.alloc_zeros(12).map_err(failure)?,
        decode_control: stream.alloc_zeros(3).map_err(failure)?,
    };
    let pinned_out = unsafe { cuda.alloc_pinned::<i32>(12) }.map_err(failure)?;

    let kv_allocated_bytes = dense_kv_bytes + delta_state_bytes;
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
    let output = model.output.map(&mut upload).transpose()?;
    drop(upload_staging);
    let hadamard = model
        .hadamard
        .map(|h| DeviceHadamard::upload(h, &stream))
        .transpose()?;
    let fast_profile = options.matmul.f32_tiled();
    // Largest dense projection input: width, FFN hidden or attention/SSM inner width.
    let fast_mmq = if use_mmq {
        let max_in = p
            .width
            .max(p.hidden)
            .max(p.heads * p.head_dim)
            .max(p.inner);
        let need_int8_mmq = layers.iter().any(|l| {
            let chk = |t: &DeviceTensor| {
                matches!(t.kind, 8 | 13) && t.width % 256 == 0 && t.rows % 128 == 0
            };
            let attn_need = match &l.attention {
                DeviceAttention::Dense { qg, k, v, output, .. } => {
                    chk(qg) || chk(k) || chk(v) || chk(output)
                }
                DeviceAttention::Delta { qkv, z, output, .. } => {
                    chk(qkv) || chk(z) || chk(output)
                }
            };
            let ffn_need = match &l.ffn {
                DeviceFfn::Dense { gate, up, down, .. } => chk(gate) || chk(up) || chk(down),
                DeviceFfn::Moe(m) => {
                    chk(&m.router)
                        || m.shared
                            .as_ref()
                            .is_some_and(|sh| chk(&sh.gate) || chk(&sh.up) || chk(&sh.down))
                }
            };
            attn_need || ffn_need
        });
        Some(Qwen35FastMmq::new(
            &cuda,
            &module,
            &stream,
            &mut functions,
            capacity,
            capacity * max_in,
            need_int8_mmq,
        )?)
    } else {
        None
    };
    let layer_offload = if !offload_slabs.is_empty() {
        Some(Qwen35LayerOffload::new(
            &cuda,
            &stream,
            offload_gpu_layers,
            offload_slabs,
            max_dense_sizes,
            max_delta_sizes,
            max_ffn_sizes,
        )?)
    } else {
        None
    };
    let mut hybrid = Hybrid {
        layer_offload,
        decode_graph: None,
        embedding,
        output_norm,
        output,
        hadamard,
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
        params: p,
        num_dense_layers,
        epsilon: model.epsilon,
        base: model.base,
        logits: vec![0.0; vocab],
        sampled_token: None,
        state: State::default(),
        matmul: options.matmul,
        kv_format,
        fast_profile,
        reuse_k_proj,
        fast_mmq,
        attend_mma_shared: attend_mma,
        capacity,
    };
    hybrid.stream.synchronize().map_err(failure)?;
    if options.decode_graph {
        if hybrid.layer_offload.is_none() {
            hybrid.capture_decode_graph()?;
        }
        // Reset DeltaNet recurrent state mutated during dummy graph capture!
        hybrid.reset()?;
    }
    Ok(Box::new(hybrid))
}

macro_rules! hadamard_fwd {
    ($model:ident, $src:ident, $width:expr, $tokens:expr, $perm:expr) => {{
        let hdmd = $model.hadamard.as_ref().expect("hadamard active");
        let w_u: usize = $width;
        let w_i = w_u as i32;
        let (signs_buf, has_signs) = hdmd.signs_arg(w_u);
        let (perm_hd, perm_nk, perm_rep): (i32, i32, i32) = $perm;
        let inv = 0i32;
        launch!(
            $model,
            "qwen35_hadamard",
            ((w_u as u32) / (hdmd.block_size as u32), $tokens as u32, 1),
            &$model.work.$src,
            &mut $model.work.hadamard,
            signs_buf,
            &w_i,
            &has_signs,
            &hdmd.block_size,
            &inv,
            &perm_hd,
            &perm_nk,
            &perm_rep
        );
    }};
}

macro_rules! can_hdmd_q8 {
    ($model:ident, $width:expr) => {{
        let w_u: usize = $width;
        $model.hadamard.as_ref().is_some_and(|h| {
            h.block_size >= 32
                && h.block_size <= 4096
                && w_u.is_multiple_of(h.block_size as usize)
        })
    }};
}

macro_rules! hadamard_q8 {
    ($model:ident, $src:ident, $gate:ident, $apply_gate:expr, $width:expr, $tokens:expr, $perm:expr, $write_f32:expr) => {{
        let hdmd = $model.hadamard.as_ref().expect("hadamard active");
        let w_u: usize = $width;
        let w_i = w_u as i32;
        let (signs_buf, has_signs) = hdmd.signs_arg(w_u);
        let (perm_hd, perm_nk, perm_rep): (i32, i32, i32) = $perm;
        let apply_gate_i = i32::from($apply_gate);
        let write_f32_i = i32::from($write_f32);
        launch!(
            $model,
            "qwen35_hadamard_q8_1",
            ((w_u as u32) / (hdmd.block_size as u32), $tokens as u32, 1),
            &$model.work.$src,
            &$model.work.$gate,
            &apply_gate_i,
            &mut $model.work.hadamard,
            &write_f32_i,
            &mut $model.work.act_q8,
            signs_buf,
            &w_i,
            &has_signs,
            &hdmd.block_size,
            &perm_hd,
            &perm_nk,
            &perm_rep
        );
    }};
}

macro_rules! norm_entry_q8 {
    ($model:ident, $x_src:expr, $norm_bytes:expr, $w_u:expr, $tokens:expr, $any_rot:expr, $need_norm_q8:expr, $need_rot_f32:expr) => {{
        let w_u: usize = $w_u;
        let w_i = w_u as i32;
        let toks_u: usize = $tokens;
        let any_rot: bool = $any_rot;
        let need_norm_q8: bool = $need_norm_q8;
        let need_rot_f32: bool = $need_rot_f32;
        if any_rot && w_u <= 4096 && can_hdmd_q8!($model, w_u) {
            let hdmd = $model.hadamard.as_ref().unwrap();
            let (signs_buf, has_signs) = hdmd.signs_arg(w_u);
            let wn_i = i32::from(need_norm_q8);
            let wr_i = i32::from(need_rot_f32);
            launch!(
                $model,
                "qwen35_norm_hadamard_q8_1",
                (toks_u as u32, 1, 1),
                $x_src,
                $norm_bytes,
                &mut $model.work.normalized,
                &mut $model.work.norm_q8,
                &wn_i,
                &mut $model.work.hadamard,
                &wr_i,
                &mut $model.work.act_q8,
                signs_buf,
                &w_i,
                &has_signs,
                &hdmd.block_size,
                &$model.epsilon
            );
        } else {
            if need_norm_q8 {
                launch!(
                    $model,
                    "normalize_warp_q8_1",
                    (toks_u as u32, 1, 1),
                    $x_src,
                    $norm_bytes,
                    &mut $model.work.normalized,
                    &mut $model.work.norm_q8,
                    &w_i,
                    &$model.epsilon,
                    &mut $model.work.q8_status
                );
            } else {
                launch!(
                    $model,
                    "normalize",
                    (toks_u as u32, 1, 1),
                    $x_src,
                    $norm_bytes,
                    &mut $model.work.normalized,
                    &w_i,
                    &$model.epsilon
                );
            }
            if any_rot {
                if can_hdmd_q8!($model, w_u) {
                    hadamard_q8!(
                        $model,
                        normalized,
                        dummy_f32,
                        false,
                        w_u,
                        toks_u,
                        (0, 0, 0),
                        need_rot_f32
                    );
                } else {
                    hadamard_fwd!($model, normalized, w_u, toks_u, (0, 0, 0));
                    let total_i = (toks_u * w_u) as i32;
                    launch!(
                        $model,
                        "quantize_dp4a_q8_1",
                        ((total_i as u32).div_ceil(256), 1, 1),
                        &$model.work.hadamard,
                        &mut $model.work.act_q8,
                        &total_i,
                        &mut $model.work.q8_status
                    );
                }
            }
        }
    }};
}

macro_rules! residual_norm_entry_q8 {
    ($model:ident, $norm_bytes:expr, $w_u:expr, $tokens:expr, $any_rot:expr, $need_norm_q8:expr, $need_rot_f32:expr) => {{
        let w_u: usize = $w_u;
        let w_i = w_u as i32;
        let toks_u: usize = $tokens;
        let any_rot: bool = $any_rot;
        let need_norm_q8: bool = $need_norm_q8;
        let need_rot_f32: bool = $need_rot_f32;
        let proj_buf = if $model.reuse_k_proj && toks_u > 64 {
            &$model.work.k
        } else {
            &$model.work.projected
        };
        if any_rot && w_u <= 4096 && can_hdmd_q8!($model, w_u) {
            let hdmd = $model.hadamard.as_ref().unwrap();
            let (signs_buf, has_signs) = hdmd.signs_arg(w_u);
            let wn_i = i32::from(need_norm_q8);
            let wr_i = i32::from(need_rot_f32);
            launch!(
                $model,
                "qwen35_residual_norm_hadamard_q8_1",
                (toks_u as u32, 1, 1),
                &mut $model.work.x,
                proj_buf,
                $norm_bytes,
                &mut $model.work.normalized,
                &mut $model.work.norm_q8,
                &wn_i,
                &mut $model.work.hadamard,
                &wr_i,
                &mut $model.work.act_q8,
                signs_buf,
                &w_i,
                &has_signs,
                &hdmd.block_size,
                &$model.epsilon
            );
        } else {
            if need_norm_q8 {
                launch!(
                    $model,
                    "qwen35_residual_norm_q8_1",
                    (toks_u as u32, 1, 1),
                    &mut $model.work.x,
                    proj_buf,
                    $norm_bytes,
                    &mut $model.work.normalized,
                    &mut $model.work.norm_q8,
                    &w_i,
                    &$model.epsilon
                );
            } else {
                launch!(
                    $model,
                    "qwen35_residual_norm",
                    (toks_u as u32, 1, 1),
                    &mut $model.work.x,
                    proj_buf,
                    $norm_bytes,
                    &mut $model.work.normalized,
                    &w_i,
                    &$model.epsilon
                );
            }
            if any_rot {
                if can_hdmd_q8!($model, w_u) {
                    hadamard_q8!(
                        $model,
                        normalized,
                        dummy_f32,
                        false,
                        w_u,
                        toks_u,
                        (0, 0, 0),
                        need_rot_f32
                    );
                } else {
                    hadamard_fwd!($model, normalized, w_u, toks_u, (0, 0, 0));
                    let total_i = (toks_u * w_u) as i32;
                    launch!(
                        $model,
                        "quantize_dp4a_q8_1",
                        ((total_i as u32).div_ceil(256), 1, 1),
                        &$model.work.hadamard,
                        &mut $model.work.act_q8,
                        &total_i,
                        &mut $model.work.q8_status
                    );
                }
            }
        }
    }};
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

macro_rules! project_vec_q8 {
    ($model:ident, $use_q8:expr, $t:expr, $x_f32:ident, $x_q8:ident, $y:ident) => {{
        let t = $t;
        if $use_q8 && tensor_uses_q8(t) {
            if t.rows >= 32768 && t.width <= 10240 && t.width % 64 == 0 {
                launch!(
                    $model,
                    "matvec_q8_1_lmhead",
                    ((t.rows as u32).div_ceil(32), 1, 1),
                    &t.bytes,
                    &t.kind,
                    &$model.work.$x_q8,
                    &mut $model.work.$y,
                    &t.width,
                    &t.rows
                );
            } else {
                let grid = q8_1_matvec_grid(t.kind, t.rows, 1, t.width);
                launch!(
                    $model,
                    "matvec_q8_1_rows",
                    grid,
                    &t.bytes,
                    &t.kind,
                    &$model.work.$x_f32,
                    &$model.work.$x_q8,
                    &mut $model.work.$y,
                    &t.width,
                    &t.rows,
                    &$model.work.ids,
                    &0i32,
                    &0i32
                );
            }
        } else {
            project_vec!($model, t, $x_f32, $y);
        }
    }};
}

/// Tokens per block of the token-parallel prefill conv (`qwen35_conv_l2_chunk`); the
/// `attended` workspace holds 3 halo rows per chunk (3 * channels / 32 <= max_attn_inner).
const CONV_CHUNK_TOKENS: i32 = 32;

macro_rules! project_batch {
    ($model:ident, $t:expr, $x:ident, $y:ident, $n:ident) => {{
        let t = $t;
        if $n >= 2
            && $model
                .fast_mmq
                .as_ref()
                .is_some_and(|m| m.fits(t.kind, t.width, t.rows, $n as usize))
        {
            let fm = $model.fast_mmq.as_mut().expect("checked above");
            fm.project(
                &$model.stream,
                &$model.functions,
                &t.bytes,
                t.kind,
                t.width,
                t.rows,
                &$model.work.$x,
                &mut $model.work.$y,
                &mut $model.work.q,
                $n as i32,
            )?;
        } else {
            project_batch_fallback!($model, t, $x, $y, $n);
        }
    }};
}

macro_rules! project_batch_fallback {
    ($model:ident, $t:expr, $x:ident, $y:ident, $n:ident) => {{
        let t = $t;
        let can_gemm = $n >= 32
            && ((t.width % 256 == 0 && matches!(t.kind, 12 | 13 | 14))
                || (t.kind == 8 && t.width % 32 == 0)
                || (t.kind == 42 && t.width % 64 == 0));
        if can_gemm {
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

macro_rules! project_batch_q8 {
    ($model:ident, $use_q8_tile8:expr, $t:expr, $x_f32:ident, $x_q8:ident, $y:ident, $n:ident) => {{
        let t = $t;
        if $use_q8_tile8 && tensor_uses_q8(t) {
            launch!(
                $model,
                "qwen35_matvec_q8_1_tile8",
                ((t.rows as u32).div_ceil(8), ($n as u32).div_ceil(8), 1),
                &t.bytes,
                &t.kind,
                &$model.work.$x_q8,
                &mut $model.work.$y,
                &t.width,
                &t.rows,
                &$n
            );
        } else {
            project_batch!($model, t, $x_f32, $y, $n);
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

    /// Single-token forward pass through all hybrid layers + output_norm + LM head.
    /// Supports both eager execution (`device_state == false`) and CUDA Graph capture (`true`).
    fn step_one(&mut self, token: i32, pos: i32, device_state: bool) -> Result<()> {
        let vector = |n: i32| ((n as u32).div_ceil(256), 1, 1);
        let p = self.params;
        let w = p.width as i32;
        let heads = p.heads as i32;
        let kv_heads = p.kv_heads as i32;
        let dim = p.head_dim as i32;
        let rotary_dim = p.rotary_dim as i32;
        let d_attn = (p.heads * p.head_dim) as i32;
        let k_heads = p.k_heads as i32;
        let v_heads = p.v_heads as i32;
        let state_dim = p.state_dim as i32;
        let channels = p.channels as i32;
        let kernel = p.kernel as i32;
        let context = self.info.context_tokens as i32;
        let chunks = ((context as usize).div_ceil(16)).clamp(1, ATTN_SPLIT_CHUNKS) as i32;
        let one = 1i32;
        let embd_inv = self.hadamard.as_ref().is_some_and(|h| h.embd_inv);

        if embd_inv {
            if device_state {
                launch!(
                    self,
                    "embedding_decode",
                    vector(w),
                    &self.embedding.bytes,
                    &self.embedding.kind,
                    &mut self.work.hadamard,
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
                    &mut self.work.hadamard,
                    &w,
                    &token
                );
            }
            let hdmd = self.hadamard.as_ref().unwrap();
            let (signs_buf, has_signs) = hdmd.signs_arg(p.width);
            let inv = 1i32;
            let zero = 0i32;
            launch!(
                self,
                "qwen35_hadamard",
                ((p.width as u32) / (hdmd.block_size as u32), 1, 1),
                &self.work.hadamard,
                &mut self.work.x,
                signs_buf,
                &w,
                &has_signs,
                &hdmd.block_size,
                &inv,
                &zero,
                &zero,
                &zero
            );
        } else if device_state {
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

        let use_q8 = self.matmul == CudaMatmul::Int8Fast && p.width.is_multiple_of(32);
        if use_q8 {
            let (any_rot, need_norm_q8, need_rot_f32) = self.layers[0].attn_entry_flags();
            norm_entry_q8!(
                self,
                &self.work.x,
                &self.layers[0].input_norm.bytes,
                p.width,
                1,
                any_rot,
                need_norm_q8,
                need_rot_f32
            );
        } else {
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
        }

        let gdn_grouped = self.hadamard.as_ref().is_some_and(|h| h.gdn_v_grouped);
        let n_layers = self.layers.len();
        if let Some(off) = &mut self.layer_offload
            && off.gpu_layers == 0
        {
            off.prefetch_layer(0)?;
        }
        for idx in 0..n_layers {
            if let Some(off) = &mut self.layer_offload {
                off.begin_layer(idx, n_layers, &mut self.layers[idx], &self.stream)?;
            }
            let (
                any_dense_rot,
                any_delta_rot,
                ssm_out_rot,
            ) = match &self.layers[idx].attention {
                DeviceAttention::Dense {
                    qg_rot,
                    k_rot,
                    v_rot,
                    ..
                } => (*qg_rot || *k_rot || *v_rot, false, false),
                DeviceAttention::Delta {
                    qkv_rot,
                    z_rot,
                    alpha_rot,
                    beta_rot,
                    output_rot,
                    ..
                } => (
                    false,
                    *qkv_rot || *z_rot || *alpha_rot || *beta_rot,
                    *output_rot,
                ),
            };
            if !use_q8 && (any_dense_rot || any_delta_rot) {
                hadamard_fwd!(self, normalized, p.width, 1, (0, 0, 0));
            }

            match &mut self.layers[idx].attention {
                DeviceAttention::Dense {
                    qg,
                    k,
                    v,
                    q_norm,
                    k_norm,
                    output,
                    qg_rot,
                    k_rot,
                    v_rot,
                    output_rot,
                    keys,
                    values,
                } => {
                    let qg_rot = *qg_rot;
                    let k_rot = *k_rot;
                    let v_rot = *v_rot;
                    let output_rot = *output_rot;

                    if use_q8
                        && qg_rot == k_rot
                        && k_rot == v_rot
                        && qg.width == k.width
                        && k.width == v.width
                        && packed_decode_kind_ok(qg.kind, qg.width)
                        && packed_decode_kind_ok(k.kind, k.width)
                        && packed_decode_kind_ok(v.kind, v.width)
                        && (tensor_uses_q8(qg) || tensor_uses_q8(k) || tensor_uses_q8(v))
                    {
                        let (x_f32, x_q8) = if qg_rot {
                            (&self.work.hadamard, &self.work.act_q8)
                        } else {
                            (&self.work.normalized, &self.work.norm_q8)
                        };
                        launch!(
                            self,
                            "matvec_qkv_q8_1_rows",
                            q8_1_matvec_grid(qg.kind, qg.rows + k.rows + v.rows, 1, qg.width),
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
                            x_f32,
                            x_q8,
                            &qg.width
                        );
                    } else if self.fast_profile
                        && qg_rot == k_rot
                        && k_rot == v_rot
                        && qg.width == k.width
                        && k.width == v.width
                        && qg.width % 256 == 0
                        && matches!(qg.kind, 8 | 12 | 13 | 14 | 30 | 42)
                        && matches!(k.kind, 8 | 12 | 13 | 14 | 30 | 42)
                        && matches!(v.kind, 8 | 12 | 13 | 14 | 30 | 42)
                    {
                        let x_in = if qg_rot {
                            &self.work.hadamard
                        } else {
                            &self.work.normalized
                        };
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
                            x_in,
                            &qg.width
                        );
                    } else {
                        if qg_rot {
                            project_vec_q8!(self, use_q8, qg, hadamard, act_q8, qkv);
                        } else {
                            project_vec_q8!(self, use_q8, qg, normalized, norm_q8, qkv);
                        }
                        if k_rot {
                            project_vec_q8!(self, use_q8, k, hadamard, act_q8, k);
                        } else {
                            project_vec_q8!(self, use_q8, k, normalized, norm_q8, k);
                        }
                        if v_rot {
                            project_vec_q8!(self, use_q8, v, hadamard, act_q8, v);
                        } else {
                            project_vec_q8!(self, use_q8, v, normalized, norm_q8, v);
                        }
                    }

                    let prep_items = (p.heads + p.kv_heads) as u32;
                    if device_state {
                        launch!(
                            self,
                            "qwen35_dense_prep_gqa_decode",
                            (prep_items, 1, 1),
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
                            &heads,
                            &kv_heads,
                            &dim,
                            &rotary_dim,
                            &self.epsilon,
                            &self.base
                        );
                    } else {
                        launch!(
                            self,
                            "qwen35_dense_prep_gqa",
                            (prep_items, 1, 1),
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
                            &heads,
                            &kv_heads,
                            &dim,
                            &rotary_dim,
                            &self.epsilon,
                            &self.base
                        );
                    }

                    let gqa_split_ok = p.head_dim <= 256 && 256 % p.head_dim == 0;
                    let use_gqa4_fast = self
                        .functions
                        .contains_key("qwen35_attend_split_gqa4_decode_f16")
                        && p.heads == 4 * p.kv_heads
                        && matches!(p.head_dim, 128 | 256)
                        && std::env::var_os("PALITO_QWEN35_NO_GQA4_DECODE").is_none();
                    if !self.fast_profile && !device_state && pos + 1 <= 1024 {
                        let count = pos + 1;
                        launch!(
                            self,
                            "attention_fused",
                            (heads as u32, 1, 1),
                            &self.work.q,
                            &*keys,
                            &*values,
                            &mut self.work.attended,
                            &dim,
                            &heads,
                            &kv_heads,
                            &count
                        );
                    } else if use_gqa4_fast && device_state {
                        let gqa4_splits = chunks.min(84);
                        launch!(
                            self,
                            "qwen35_attend_split_gqa4_decode_f16",
                            (kv_heads as u32, gqa4_splits as u32, 1); 128,
                            &self.work.q,
                            &*keys,
                            &*values,
                            &mut self.work.attn_partials,
                            &mut self.work.attended,
                            &dim,
                            &kv_heads,
                            &self.work.decode_control,
                            &gqa4_splits
                        );
                        launch!(
                            self,
                            "qwen35_attend_combine_gqa_decode",
                            (heads as u32, 1, 1),
                            &self.work.attn_partials,
                            &mut self.work.attended,
                            &dim,
                            &gqa4_splits,
                            &self.work.decode_control
                        );
                    } else if use_gqa4_fast {
                        let count = pos + 1;
                        let gqa4_splits = chunks.min(84);
                        launch!(
                            self,
                            "qwen35_attend_split_gqa4_f16",
                            (kv_heads as u32, gqa4_splits as u32, 1); 128,
                            &self.work.q,
                            &*keys,
                            &*values,
                            &mut self.work.attn_partials,
                            &mut self.work.attended,
                            &dim,
                            &kv_heads,
                            &count,
                            &gqa4_splits
                        );
                        launch!(
                            self,
                            "qwen35_attend_combine_gqa",
                            (heads as u32, 1, 1),
                            &self.work.attn_partials,
                            &mut self.work.attended,
                            &dim,
                            &gqa4_splits,
                            &count
                        );
                    } else if gqa_split_ok && device_state {
                        launch!(
                            self,
                            "attention_split_gqa_decode",
                            (heads as u32, chunks as u32, 1),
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
                            (heads as u32, 1, 1),
                            &self.work.attn_partials,
                            &mut self.work.attended,
                            &dim,
                            &chunks,
                            &self.work.decode_control
                        );
                    } else if gqa_split_ok {
                        let count = pos + 1;
                        launch!(
                            self,
                            "attention_split_gqa",
                            (heads as u32, chunks as u32, 1),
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
                            (heads as u32, 1, 1),
                            &self.work.attn_partials,
                            &mut self.work.attended,
                            &dim,
                            &chunks,
                            &count
                        );
                    } else if device_state {
                        let splits = (context as usize).div_ceil(16) as i32;
                        launch!(
                            self,
                            "attention_split_decode",
                            (heads as u32, splits as u32, 1),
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
                            "attention_combine_decode",
                            (heads as u32, 1, 1),
                            &self.work.attn_partials,
                            &mut self.work.attended,
                            &dim,
                            &splits,
                            &self.work.decode_control
                        );
                    } else {
                        let count = pos + 1;
                        let splits = (context as usize).div_ceil(16) as i32;
                        launch!(
                            self,
                            "attention_split",
                            (heads as u32, splits as u32, 1),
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
                            "attention_combine",
                            (heads as u32, 1, 1),
                            &self.work.attn_partials,
                            &mut self.work.attended,
                            &dim,
                            &splits,
                            &count
                        );
                    }

                    let d_attn_u = p.heads * p.head_dim;
                    if output_rot {
                        drop((keys, values));
                        let out_t = match &self.layers[idx].attention {
                            DeviceAttention::Dense { output, .. } => output,
                            _ => unreachable!(),
                        };
                        if use_q8 && tensor_uses_q8(out_t) && can_hdmd_q8!(self, d_attn_u) {
                            hadamard_q8!(
                                self,
                                attended,
                                attention_gate,
                                true,
                                d_attn_u,
                                1,
                                (0, 0, 0),
                                false
                            );
                            project_vec_q8!(self, true, out_t, hadamard, act_q8, projected);
                        } else {
                            launch!(
                                self,
                                "qwen35_gate_gqa",
                                (vector(d_attn).0, 1, 1),
                                &mut self.work.attended,
                                &self.work.attention_gate,
                                &d_attn,
                                &0i32
                            );
                            hadamard_fwd!(self, attended, d_attn_u, 1, (0, 0, 0));
                            if use_q8 && tensor_uses_q8(out_t) {
                                launch!(
                                    self,
                                    "quantize_dp4a_q8_1",
                                    vector(d_attn),
                                    &self.work.hadamard,
                                    &mut self.work.act_q8,
                                    &d_attn,
                                    &mut self.work.q8_status
                                );
                                project_vec_q8!(self, true, out_t, hadamard, act_q8, projected);
                            } else {
                                project_vec!(self, out_t, hadamard, projected);
                            }
                        }
                    } else if use_q8 && tensor_uses_q8(output) && d_attn_u.is_multiple_of(32) {
                        launch!(
                            self,
                            "qwen35_gate_quantize_q8_1",
                            (vector(d_attn).0, 1, 1),
                            &mut self.work.attended,
                            &self.work.attention_gate,
                            &mut self.work.act_q8,
                            &d_attn,
                            &0i32
                        );
                        project_vec_q8!(self, true, output, attended, act_q8, projected);
                    } else {
                        launch!(
                            self,
                            "qwen35_gate_gqa",
                            (vector(d_attn).0, 1, 1),
                            &mut self.work.attended,
                            &self.work.attention_gate,
                            &d_attn,
                            &0i32
                        );
                        project_vec!(self, output, attended, projected);
                    }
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
                    qkv_rot,
                    z_rot,
                    alpha_rot,
                    beta_rot,
                    history,
                    state,
                    ..
                } => {
                    let qkv_rot = *qkv_rot;
                    let z_rot = *z_rot;
                    let alpha_rot = *alpha_rot;
                    let beta_rot = *beta_rot;

                    if use_q8 && p.width.is_multiple_of(64) {
                        let total_rows = p.channels + p.inner + 2 * p.v_heads;
                        let inner_i = p.inner as i32;
                        let qr_i = i32::from(qkv_rot);
                        let zr_i = i32::from(z_rot);
                        let ar_i = i32::from(alpha_rot);
                        let br_i = i32::from(beta_rot);
                        launch!(
                            self,
                            "qwen35_packed_delta_proj_v2",
                            ((total_rows as u32).div_ceil(8), 1, 1),
                            &qkv.bytes,
                            &qkv.kind,
                            &qr_i,
                            &z.bytes,
                            &z.kind,
                            &zr_i,
                            &alpha.bytes,
                            &alpha.kind,
                            &ar_i,
                            &beta.bytes,
                            &beta.kind,
                            &br_i,
                            &dt.bytes,
                            &decay.bytes,
                            &self.work.normalized,
                            &self.work.norm_q8,
                            &self.work.hadamard,
                            &self.work.act_q8,
                            &mut self.work.qkv,
                            &mut self.work.attention_gate,
                            &mut self.work.alpha,
                            &mut self.work.beta,
                            &w,
                            &channels,
                            &inner_i,
                            &v_heads,
                            &1i32
                        );
                    } else if self.fast_profile
                        && !any_delta_rot
                        && w == 1024
                        && p.channels == 6144
                        && p.inner == 2048
                        && p.v_heads == 16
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
                        if qkv_rot {
                            project_vec_q8!(self, use_q8, qkv, hadamard, act_q8, qkv);
                        } else {
                            project_vec_q8!(self, use_q8, qkv, normalized, norm_q8, qkv);
                        }
                        if z_rot {
                            project_vec_q8!(self, use_q8, z, hadamard, act_q8, attention_gate);
                        } else {
                            project_vec_q8!(self, use_q8, z, normalized, norm_q8, attention_gate);
                        }
                        if alpha_rot {
                            project_vec_q8!(self, use_q8, alpha, hadamard, act_q8, alpha);
                        } else {
                            project_vec_q8!(self, use_q8, alpha, normalized, norm_q8, alpha);
                        }
                        if beta_rot {
                            project_vec_q8!(self, use_q8, beta, hadamard, act_q8, beta);
                        } else {
                            project_vec_q8!(self, use_q8, beta, normalized, norm_q8, beta);
                        }
                        let gate_threads = p.v_heads.min(256) as u32;
                        launch!(
                            self,
                            "qwen35_delta_gates_gqa",
                            (1, 1, 1); gate_threads,
                            &mut self.work.alpha,
                            &mut self.work.beta,
                            &dt.bytes,
                            &decay.bytes,
                            &v_heads,
                            &0i32
                        );
                    }

                    if p.state_dim == 128 && p.kernel == 4 {
                        let total_heads = (2 * p.k_heads + p.v_heads) as u32;
                        launch!(
                            self,
                            "qwen35_conv_l2_gqa",
                            (total_heads, 1, 1); 128,
                            &mut self.work.qkv,
                            history,
                            &conv.bytes,
                            &k_heads,
                            &channels,
                            &one,
                            &self.epsilon
                        );
                    } else {
                        launch!(
                            self,
                            "qwen35_conv_general",
                            (vector(channels).0, 1, 1),
                            &mut self.work.qkv,
                            history,
                            &conv.bytes,
                            &channels,
                            &kernel,
                            &one
                        );
                        let l2_threads = p.state_dim.min(256) as u32;
                        launch!(
                            self,
                            "qwen35_l2_general",
                            ((2 * p.k_heads) as u32, 1, 1); l2_threads,
                            &mut self.work.qkv,
                            &channels,
                            &state_dim,
                            &self.epsilon
                        );
                    }

                    if p.state_dim == 128 && self.fast_profile {
                        launch!(
                            self,
                            "qwen35_delta_step_fast_gqa",
                            (p.v_heads as u32, 4, 1); 128,
                            &self.work.qkv,
                            &self.work.alpha,
                            &self.work.beta,
                            state,
                            &mut self.work.attended,
                            &k_heads
                        );
                    } else if p.state_dim == 128 {
                        launch!(
                            self,
                            "qwen35_delta_panel_gqa",
                            (p.v_heads as u32, 4, 1); 32,
                            &self.work.qkv,
                            &self.work.alpha,
                            &self.work.beta,
                            state,
                            &mut self.work.attended,
                            &k_heads,
                            &v_heads,
                            &one
                        );
                    } else {
                        launch!(
                            self,
                            "qwen35_delta_general",
                            (p.v_heads as u32, p.state_dim.div_ceil(32) as u32, 1); 32,
                            &self.work.qkv,
                            &self.work.alpha,
                            &self.work.beta,
                            state,
                            &mut self.work.attended,
                            &k_heads,
                            &v_heads,
                            &state_dim,
                            &one
                        );
                    }

                    if !ssm_out_rot {
                        let norm_threads = p.state_dim.min(256) as u32;
                        if use_q8 && tensor_uses_q8(output) && p.state_dim.is_multiple_of(32) {
                            launch!(
                                self,
                                "qwen35_delta_norm_gate_q8_1",
                                (p.v_heads as u32, 1, 1); norm_threads,
                                &mut self.work.attended,
                                &norm.bytes,
                                &self.work.attention_gate,
                                &mut self.work.act_q8,
                                &state_dim,
                                &self.epsilon
                            );
                            project_vec_q8!(self, true, output, attended, act_q8, projected);
                        } else {
                            launch!(
                                self,
                                "qwen35_delta_norm_gate_gqa",
                                (p.v_heads as u32, 1, 1); norm_threads,
                                &mut self.work.attended,
                                &norm.bytes,
                                &self.work.attention_gate,
                                &state_dim,
                                &self.epsilon
                            );
                            project_vec!(self, output, attended, projected);
                        }
                    }
                }
            }

            if ssm_out_rot {
                let perm = if gdn_grouped && p.v_heads > p.k_heads {
                    (
                        p.state_dim as i32,
                        p.k_heads as i32,
                        (p.v_heads / p.k_heads) as i32,
                    )
                } else {
                    (0, 0, 0)
                };
                let (norm_t, out_t) = match &self.layers[idx].attention {
                    DeviceAttention::Delta { norm, output, .. } => (norm, output),
                    _ => unreachable!(),
                };
                let can_fuse_delta_out = use_q8
                    && tensor_uses_q8(out_t)
                    && perm.2 <= 1
                    && p.state_dim.is_multiple_of(32)
                    && self.hadamard.as_ref().is_some_and(|h| {
                        let bs = h.block_size as usize;
                        bs >= p.state_dim
                            && bs <= 4096
                            && bs.is_multiple_of(p.state_dim)
                            && p.inner.is_multiple_of(bs)
                    });
                if can_fuse_delta_out {
                    let hdmd = self.hadamard.as_ref().unwrap();
                    let (signs_buf, has_signs) = hdmd.signs_arg(p.inner);
                    let inner_i = p.inner as i32;
                    launch!(
                        self,
                        "qwen35_delta_norm_gate_hadamard_q8_1",
                        ((p.inner as u32) / (hdmd.block_size as u32), 1, 1),
                        &self.work.attended,
                        &norm_t.bytes,
                        &self.work.attention_gate,
                        &mut self.work.hadamard,
                        &0i32,
                        &mut self.work.act_q8,
                        signs_buf,
                        &inner_i,
                        &state_dim,
                        &has_signs,
                        &hdmd.block_size,
                        &self.epsilon
                    );
                    project_vec_q8!(self, true, out_t, hadamard, act_q8, projected);
                } else {
                    let norm_threads = p.state_dim.min(256) as u32;
                    launch!(
                        self,
                        "qwen35_delta_norm_gate_gqa",
                        (p.v_heads as u32, 1, 1); norm_threads,
                        &mut self.work.attended,
                        &norm_t.bytes,
                        &self.work.attention_gate,
                        &state_dim,
                        &self.epsilon
                    );
                    if use_q8 && tensor_uses_q8(out_t) && can_hdmd_q8!(self, p.inner) {
                        hadamard_q8!(
                            self,
                            attended,
                            dummy_f32,
                            false,
                            p.inner,
                            1,
                            perm,
                            false
                        );
                        project_vec_q8!(self, true, out_t, hadamard, act_q8, projected);
                    } else {
                        hadamard_fwd!(self, attended, p.inner, 1, perm);
                        if use_q8 && tensor_uses_q8(out_t) {
                            let inner_i = p.inner as i32;
                            launch!(
                                self,
                                "quantize_dp4a_q8_1",
                                vector(inner_i),
                                &self.work.hadamard,
                                &mut self.work.act_q8,
                                &inner_i,
                                &mut self.work.q8_status
                            );
                            project_vec_q8!(self, true, out_t, hadamard, act_q8, projected);
                        } else {
                            project_vec!(self, out_t, hadamard, projected);
                        }
                    }
                }
            }

            if use_q8 {
                let (ffn_rot, ffn_norm_q8, ffn_rot_f32) = self.layers[idx].ffn_entry_flags();
                residual_norm_entry_q8!(
                    self,
                    &self.layers[idx].ffn_norm.bytes,
                    p.width,
                    1,
                    ffn_rot,
                    ffn_norm_q8,
                    ffn_rot_f32
                );
            } else {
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
            }

            match &self.layers[idx].ffn {
                DeviceFfn::Dense {
                    gate: gate_t,
                    up: up_t,
                    down: down_t,
                    gate_rot,
                    up_rot,
                    down_rot,
                } => {
                    let gate_rot = *gate_rot;
                    let up_rot = *up_rot;
                    let down_rot = *down_rot;
                    if !use_q8 && (gate_rot || up_rot) {
                        hadamard_fwd!(self, normalized, p.width, 1, (0, 0, 0));
                    }
                    if use_q8
                        && gate_rot == up_rot
                        && gate_t.width == up_t.width
                        && gate_t.rows == up_t.rows
                        && packed_decode_kind_ok(gate_t.kind, gate_t.width)
                        && packed_decode_kind_ok(up_t.kind, up_t.width)
                        && (tensor_uses_q8(gate_t) || tensor_uses_q8(up_t))
                    {
                        let (x_f32, x_q8) = if gate_rot {
                            (&self.work.hadamard, &self.work.act_q8)
                        } else {
                            (&self.work.normalized, &self.work.norm_q8)
                        };
                        launch!(
                            self,
                            "matvec_gate_up_q8_1_rows",
                            q8_1_matvec_grid(gate_t.kind, gate_t.rows, 1, gate_t.width),
                            &gate_t.bytes,
                            &gate_t.kind,
                            &up_t.bytes,
                            &up_t.kind,
                            x_f32,
                            x_q8,
                            &mut self.work.qkv,
                            &gate_t.width,
                            &gate_t.rows,
                            &self.work.ids,
                            &0i32
                        );
                    } else if self.fast_profile
                        && gate_rot == up_rot
                        && gate_t.width == up_t.width
                        && gate_t.rows == up_t.rows
                        && gate_t.width % 256 == 0
                        && matches!(gate_t.kind, 8 | 12 | 13 | 14 | 30 | 42)
                        && matches!(up_t.kind, 8 | 12 | 13 | 14 | 30 | 42)
                    {
                        let x_in = if gate_rot {
                            &self.work.hadamard
                        } else {
                            &self.work.normalized
                        };
                        launch!(
                            self,
                            "matvec_packed_gate_up_rows",
                            matvec_grid(self.matmul, gate_t.kind, gate_t.rows, 1, gate_t.width),
                            &gate_t.bytes,
                            &gate_t.kind,
                            &up_t.bytes,
                            &up_t.kind,
                            x_in,
                            &mut self.work.qkv,
                            &gate_t.width,
                            &gate_t.rows,
                            &self.work.ids,
                            &0i32
                        );
                    } else {
                        if gate_rot {
                            project_vec_q8!(self, use_q8, gate_t, hadamard, act_q8, qkv);
                        } else {
                            project_vec_q8!(self, use_q8, gate_t, normalized, norm_q8, qkv);
                        }
                        if up_rot {
                            project_vec_q8!(self, use_q8, up_t, hadamard, act_q8, attention_gate);
                        } else {
                            project_vec_q8!(self, use_q8, up_t, normalized, norm_q8, attention_gate);
                        }
                        let hidden_elements = gate_t.rows;
                        launch!(
                            self,
                            "swiglu",
                            vector(hidden_elements),
                            &mut self.work.qkv,
                            &self.work.attention_gate,
                            &hidden_elements
                        );
                    }

                    if down_rot {
                        if use_q8 && tensor_uses_q8(down_t) && can_hdmd_q8!(self, p.hidden) {
                            hadamard_q8!(
                                self,
                                qkv,
                                dummy_f32,
                                false,
                                p.hidden,
                                1,
                                (0, 0, 0),
                                false
                            );
                            project_vec_q8!(self, true, down_t, hadamard, act_q8, projected);
                        } else {
                            hadamard_fwd!(self, qkv, p.hidden, 1, (0, 0, 0));
                            if use_q8 && tensor_uses_q8(down_t) {
                                let hid_i = p.hidden as i32;
                                launch!(
                                    self,
                                    "quantize_dp4a_q8_1",
                                    vector(hid_i),
                                    &self.work.hadamard,
                                    &mut self.work.act_q8,
                                    &hid_i,
                                    &mut self.work.q8_status
                                );
                                project_vec_q8!(self, true, down_t, hadamard, act_q8, projected);
                            } else {
                                project_vec!(self, down_t, hadamard, projected);
                            }
                        }
                    } else if use_q8 && tensor_uses_q8(down_t) {
                        let hid_i = down_t.width;
                        launch!(
                            self,
                            "quantize_dp4a_q8_1",
                            vector(hid_i),
                            &self.work.qkv,
                            &mut self.work.act_q8,
                            &hid_i,
                            &mut self.work.q8_status
                        );
                        project_vec_q8!(self, true, down_t, qkv, act_q8, projected);
                    } else {
                        project_vec!(self, down_t, qkv, projected);
                    }
                }
                DeviceFfn::Moe(moe) => {
                    let n_exp_i = p.n_expert as i32;
                    let k_used = p.n_expert_used;
                    let k_used_i = k_used as i32;
                    let n_ff_exp_i = p.n_ff_exp as i32;
                    let w_scale = p.expert_weights_scale;
                    let moe_kernel = if self.fast_profile {
                        "matvec_packed_rows"
                    } else {
                        "matvec"
                    };

                    project_vec_q8!(self, use_q8, &moe.router, normalized, norm_q8, router_logits);
                    launch!(
                        self,
                        "qwen35_moe_router_topk_softmax",
                        (1, 1, 1); 32,
                        &self.work.router_logits,
                        &mut self.work.selected_ids,
                        &mut self.work.selected_weights,
                        &n_exp_i,
                        &k_used_i,
                        &w_scale
                    );

                    match &moe.experts {
                        DeviceMoeExperts::FusedGateUp(gu) => {
                            if use_q8 && tensor_uses_q8(gu) {
                                launch!(
                                    self,
                                    "matvec_q8_1_rows",
                                    q8_1_matvec_grid(gu.kind, gu.rows, k_used as u32, gu.width),
                                    &gu.bytes,
                                    &gu.kind,
                                    &self.work.normalized,
                                    &self.work.norm_q8,
                                    &mut self.work.moe_gate_up,
                                    &gu.width,
                                    &gu.rows,
                                    &self.work.selected_ids,
                                    &1i32,
                                    &0i32
                                );
                            } else {
                                launch!(
                                    self,
                                    moe_kernel,
                                    matvec_grid(self.matmul, gu.kind, gu.rows, k_used as u32, gu.width),
                                    &gu.bytes,
                                    &gu.kind,
                                    &self.work.normalized,
                                    &mut self.work.moe_gate_up,
                                    &gu.width,
                                    &gu.rows,
                                    &self.work.selected_ids,
                                    &1i32,
                                    &0i32
                                );
                            }
                            launch!(
                                self,
                                "qwen35_fused_swiglu",
                                (vector(n_ff_exp_i).0, k_used as u32, 1),
                                &self.work.moe_gate_up,
                                &mut self.work.moe_acts,
                                &n_ff_exp_i,
                                &k_used_i
                            );
                        }
                        DeviceMoeExperts::Split { gate, up } => {
                            if use_q8
                                && gate.width == up.width
                                && gate.rows == up.rows
                                && packed_decode_kind_ok(gate.kind, gate.width)
                                && packed_decode_kind_ok(up.kind, up.width)
                                && (tensor_uses_q8(gate) || tensor_uses_q8(up))
                            {
                                launch!(
                                    self,
                                    "matvec_gate_up_q8_1_rows",
                                    q8_1_matvec_grid(gate.kind, gate.rows, k_used as u32, gate.width),
                                    &gate.bytes,
                                    &gate.kind,
                                    &up.bytes,
                                    &up.kind,
                                    &self.work.normalized,
                                    &self.work.norm_q8,
                                    &mut self.work.moe_acts,
                                    &gate.width,
                                    &gate.rows,
                                    &self.work.selected_ids,
                                    &1i32
                                );
                            } else if self.fast_profile
                                && gate.kind == up.kind
                                && gate.width == up.width
                                && gate.rows == up.rows
                                && gate.width % 256 == 0
                                && matches!(gate.kind, 8 | 12 | 13 | 14 | 30 | 42)
                            {
                                launch!(
                                    self,
                                    "matvec_packed_gate_up_rows",
                                    matvec_grid(
                                        self.matmul,
                                        gate.kind,
                                        gate.rows,
                                        k_used as u32,
                                        gate.width
                                    ),
                                    &gate.bytes,
                                    &gate.kind,
                                    &up.bytes,
                                    &up.kind,
                                    &self.work.normalized,
                                    &mut self.work.moe_acts,
                                    &gate.width,
                                    &gate.rows,
                                    &self.work.selected_ids,
                                    &1i32
                                );
                            } else {
                                launch!(
                                    self,
                                    moe_kernel,
                                    matvec_grid(
                                        self.matmul,
                                        gate.kind,
                                        gate.rows,
                                        k_used as u32,
                                        gate.width
                                    ),
                                    &gate.bytes,
                                    &gate.kind,
                                    &self.work.normalized,
                                    &mut self.work.moe_acts,
                                    &gate.width,
                                    &gate.rows,
                                    &self.work.selected_ids,
                                    &1i32,
                                    &0i32
                                );
                                launch!(
                                    self,
                                    moe_kernel,
                                    matvec_grid(
                                        self.matmul,
                                        up.kind,
                                        up.rows,
                                        k_used as u32,
                                        up.width
                                    ),
                                    &up.bytes,
                                    &up.kind,
                                    &self.work.normalized,
                                    &mut self.work.moe_gate_up,
                                    &up.width,
                                    &up.rows,
                                    &self.work.selected_ids,
                                    &1i32,
                                    &0i32
                                );
                                let total_exp = k_used_i * n_ff_exp_i;
                                launch!(
                                    self,
                                    "swiglu",
                                    vector(total_exp),
                                    &mut self.work.moe_acts,
                                    &self.work.moe_gate_up,
                                    &total_exp
                                );
                            }
                        }
                    }

                    if use_q8 && tensor_uses_q8(&moe.down_exps) {
                        let act_elems = k_used_i * n_ff_exp_i;
                        launch!(
                            self,
                            "quantize_dp4a_q8_1",
                            vector(act_elems),
                            &self.work.moe_acts,
                            &mut self.work.act_q8,
                            &act_elems,
                            &mut self.work.q8_status
                        );
                        launch!(
                            self,
                            "matvec_q8_1_rows",
                            q8_1_matvec_grid(
                                moe.down_exps.kind,
                                moe.down_exps.rows,
                                k_used as u32,
                                moe.down_exps.width
                            ),
                            &moe.down_exps.bytes,
                            &moe.down_exps.kind,
                            &self.work.moe_acts,
                            &self.work.act_q8,
                            &mut self.work.moe_downs,
                            &moe.down_exps.width,
                            &moe.down_exps.rows,
                            &self.work.selected_ids,
                            &1i32,
                            &1i32
                        );
                    } else {
                        launch!(
                            self,
                            moe_kernel,
                            matvec_grid(
                                self.matmul,
                                moe.down_exps.kind,
                                moe.down_exps.rows,
                                k_used as u32,
                                moe.down_exps.width
                            ),
                            &moe.down_exps.bytes,
                            &moe.down_exps.kind,
                            &self.work.moe_acts,
                            &mut self.work.moe_downs,
                            &moe.down_exps.width,
                            &moe.down_exps.rows,
                            &self.work.selected_ids,
                            &1i32,
                            &1i32
                        );
                    }

                    if let Some(sh) = &moe.shared {
                        if use_q8
                            && sh.gate.width == sh.up.width
                            && sh.gate.rows == sh.up.rows
                            && packed_decode_kind_ok(sh.gate.kind, sh.gate.width)
                            && packed_decode_kind_ok(sh.up.kind, sh.up.width)
                            && (tensor_uses_q8(&sh.gate) || tensor_uses_q8(&sh.up))
                        {
                            launch!(
                                self,
                                "matvec_gate_up_q8_1_rows",
                                q8_1_matvec_grid(sh.gate.kind, sh.gate.rows, 1, sh.gate.width),
                                &sh.gate.bytes,
                                &sh.gate.kind,
                                &sh.up.bytes,
                                &sh.up.kind,
                                &self.work.normalized,
                                &self.work.norm_q8,
                                &mut self.work.qkv,
                                &sh.gate.width,
                                &sh.gate.rows,
                                &self.work.ids,
                                &0i32
                            );
                        } else if self.fast_profile
                            && sh.gate.kind == sh.up.kind
                            && sh.gate.width == sh.up.width
                            && sh.gate.rows == sh.up.rows
                            && sh.gate.width % 256 == 0
                            && matches!(sh.gate.kind, 8 | 12 | 13 | 14 | 30 | 42)
                        {
                            launch!(
                                self,
                                "matvec_packed_gate_up_rows",
                                matvec_grid(
                                    self.matmul,
                                    sh.gate.kind,
                                    sh.gate.rows,
                                    1,
                                    sh.gate.width
                                ),
                                &sh.gate.bytes,
                                &sh.gate.kind,
                                &sh.up.bytes,
                                &sh.up.kind,
                                &self.work.normalized,
                                &mut self.work.qkv,
                                &sh.gate.width,
                                &sh.gate.rows,
                                &self.work.ids,
                                &0i32
                            );
                        } else {
                            project_vec_q8!(self, use_q8, &sh.gate, normalized, norm_q8, qkv);
                            project_vec_q8!(
                                self,
                                use_q8,
                                &sh.up,
                                normalized,
                                norm_q8,
                                attention_gate
                            );
                            let sh_rows = sh.gate.rows;
                            launch!(
                                self,
                                "swiglu",
                                vector(sh_rows),
                                &mut self.work.qkv,
                                &self.work.attention_gate,
                                &sh_rows
                            );
                        }
                        if use_q8 && tensor_uses_q8(&sh.down) {
                            let sh_w = sh.down.width;
                            launch!(
                                self,
                                "quantize_dp4a_q8_1",
                                vector(sh_w),
                                &self.work.qkv,
                                &mut self.work.act_q8,
                                &sh_w,
                                &mut self.work.q8_status
                            );
                            project_vec_q8!(self, true, &sh.down, qkv, act_q8, shexp_out);
                        } else {
                            project_vec!(self, &sh.down, qkv, shexp_out);
                        }
                        project_vec_q8!(self, use_q8, &sh.gate_inp, normalized, norm_q8, shexp_gate);
                        launch!(
                            self,
                            "qwen35_moe_combine_shexp",
                            vector(w),
                            &self.work.moe_downs,
                            &self.work.selected_weights,
                            &self.work.shexp_out,
                            &self.work.shexp_gate,
                            &1i32,
                            &mut self.work.projected,
                            &w,
                            &k_used_i
                        );
                    } else {
                        launch!(
                            self,
                            "qwen35_moe_combine_shexp",
                            vector(w),
                            &self.work.moe_downs,
                            &self.work.selected_weights,
                            &self.work.dummy_f32,
                            &self.work.dummy_f32,
                            &0i32,
                            &mut self.work.projected,
                            &w,
                            &k_used_i
                        );
                    }
                }
            }

            if use_q8 {
                let (next_rot, next_norm_q8, next_rot_f32, next_norm_bytes) = if idx + 1 < n_layers
                {
                    let (r, nq, rf) = self.layers[idx + 1].attn_entry_flags();
                    (r, nq, rf, &self.layers[idx + 1].input_norm.bytes)
                } else {
                    let out_rot = self.hadamard.as_ref().is_some_and(|h| h.output_rot);
                    let head = self.output.as_ref().unwrap_or(&self.embedding);
                    let h_q8 = tensor_uses_q8(head);
                    (out_rot, !out_rot && h_q8, out_rot && !h_q8, &self.output_norm.bytes)
                };
                residual_norm_entry_q8!(
                    self,
                    next_norm_bytes,
                    p.width,
                    1,
                    next_rot,
                    next_norm_q8,
                    next_rot_f32
                );
            } else {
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
            if let Some(off) = &mut self.layer_offload {
                off.end_layer(idx, &mut self.layers[idx], &self.stream)?;
            }
        }

        let out_rot = self.hadamard.as_ref().is_some_and(|h| h.output_rot);
        let head = self.output.as_ref().unwrap_or(&self.embedding);
        if use_q8 {
            if out_rot {
                project_vec_q8!(self, true, head, hadamard, act_q8, logits);
            } else {
                project_vec_q8!(self, true, head, normalized, norm_q8, logits);
            }
        } else if out_rot {
            hadamard_fwd!(self, normalized, p.width, 1, (0, 0, 0));
            let head = self.output.as_ref().unwrap_or(&self.embedding);
            project_vec!(self, head, hadamard, logits);
        } else {
            project_vec!(self, head, normalized, logits);
        }
        Ok(())
    }

    /// Multi-token prefill chunk (`tokens.len() >= 2`) using WY Chunkwise-Parallel Gated-DeltaNet
    /// (`C = 64`), parallel FlashAttention, and zero-spill multi-block INT8 MMQ.
    /// `readout_row` (`Some(r)` when the readout token lies in this chunk) enables exact
    /// last-layer token pruning: non-readout tokens on the final dense layer only write KV!
    fn prefill_chunk(
        &mut self,
        tokens: &[i32],
        pos: i32,
        readout_row: Option<usize>,
    ) -> Result<Option<usize>> {
        let p = self.params;
        let w = p.width as i32;
        let n_u = tokens.len();
        let n = n_u as i32;
        let embd_inv = self.hadamard.as_ref().is_some_and(|h| h.embd_inv);

        self.stream
            .memcpy_htod(tokens, &mut self.work.ids.slice_mut(..n_u))
            .map_err(failure)?;
        if embd_inv {
            launch!(
                self,
                "prefill_embedding",
                ((w as u32).div_ceil(256), n as u32, 1),
                &self.embedding.bytes,
                &self.embedding.kind,
                &self.work.ids,
                &mut self.work.hadamard,
                &w
            );
            let hdmd = self.hadamard.as_ref().unwrap();
            let (signs_buf, has_signs) = hdmd.signs_arg(p.width);
            let inv = 1i32;
            let zero = 0i32;
            launch!(
                self,
                "qwen35_hadamard",
                ((p.width as u32) / (hdmd.block_size as u32), n as u32, 1),
                &self.work.hadamard,
                &mut self.work.x,
                signs_buf,
                &w,
                &has_signs,
                &hdmd.block_size,
                &inv,
                &zero,
                &zero,
                &zero
            );
        } else {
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
        }
        self.prefill_chunk_from_x(n_u, pos, readout_row)
    }

    fn prefill_chunk_embeddings(&mut self, embeddings: &[f32], pos: i32) -> Result<()> {
        let p = self.params;
        let n_u = embeddings.len() / p.width;
        self.stream
            .memcpy_htod(embeddings, &mut self.work.x.slice_mut(..n_u * p.width))
            .map_err(failure)?;
        let _ = self.prefill_chunk_from_x(n_u, pos, None)?;
        Ok(())
    }

    fn prefill_chunk_from_x(
        &mut self,
        n_u: usize,
        pos: i32,
        readout_row: Option<usize>,
    ) -> Result<Option<usize>> {
        let vector = |n: i32| ((n as u32).div_ceil(256), 1, 1);
        let p = self.params;
        let w = p.width as i32;
        let heads = p.heads as i32;
        let kv_heads = p.kv_heads as i32;
        let dim = p.head_dim as i32;
        let rotary_dim = p.rotary_dim as i32;
        let d_attn = (p.heads * p.head_dim) as i32;
        let k_heads = p.k_heads as i32;
        let v_heads = p.v_heads as i32;
        let state_dim = p.state_dim as i32;
        let channels = p.channels as i32;
        let kernel = p.kernel as i32;
        let causal_i = i32::from(p.causal);
        let n = n_u as i32;
        let use_wy = n_u >= 32 && p.state_dim == 128;
        let gdn_grouped = self.hadamard.as_ref().is_some_and(|h| h.gdn_v_grouped);
        let use_q8_tile8 =
            self.matmul == CudaMatmul::Int8Fast && p.width.is_multiple_of(32) && n_u <= 64;
        if use_q8_tile8 {
            let (any_rot, need_norm_q8, need_rot_f32) = self.layers[0].attn_entry_flags();
            norm_entry_q8!(
                self,
                &self.work.x,
                &self.layers[0].input_norm.bytes,
                p.width,
                n_u,
                any_rot,
                need_norm_q8,
                need_rot_f32
            );
        } else {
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
        }

        let n_layers = self.layers.len();
        if let Some(off) = &mut self.layer_offload
            && off.gpu_layers == 0
        {
            off.prefetch_layer(0)?;
        }
        for idx in 0..n_layers {
            if let Some(off) = &mut self.layer_offload {
                off.begin_layer(idx, n_layers, &mut self.layers[idx], &self.stream)?;
            }
            let (any_dense_rot, any_delta_rot, ssm_out_rot) = match &self.layers[idx].attention {
                DeviceAttention::Dense {
                    qg_rot,
                    k_rot,
                    v_rot,
                    ..
                } => (*qg_rot || *k_rot || *v_rot, false, false),
                DeviceAttention::Delta {
                    qkv_rot,
                    z_rot,
                    alpha_rot,
                    beta_rot,
                    output_rot,
                    ..
                } => (
                    false,
                    *qkv_rot || *z_rot || *alpha_rot || *beta_rot,
                    *output_rot,
                ),
            };
            if !use_q8_tile8 && (any_dense_rot || any_delta_rot) {
                hadamard_fwd!(self, normalized, p.width, n_u, (0, 0, 0));
            }

            let ffn_plain_dense = matches!(
                self.layers[idx].ffn,
                DeviceFfn::Dense {
                    gate_rot: false,
                    up_rot: false,
                    down_rot: false,
                    ..
                }
            );
            match &mut self.layers[idx].attention {
                DeviceAttention::Dense {
                    qg,
                    k,
                    v,
                    q_norm,
                    k_norm,
                    output,
                    qg_rot,
                    k_rot,
                    v_rot,
                    output_rot,
                    keys,
                    values,
                } => {
                    let qg_rot = *qg_rot;
                    let k_rot = *k_rot;
                    let v_rot = *v_rot;
                    let output_rot = *output_rot;

                    // Exact last-layer pruning: non-readout tokens on the final dense layer
                    // never reach any future layer or logits, so only their K and V cache
                    // entries are needed!
                    let prune_last_dense = idx + 1 == n_layers
                        && p.causal
                        && ffn_plain_dense
                        && !qg_rot
                        && !k_rot
                        && !v_rot
                        && !output_rot
                        && std::env::var_os("PALITO_QWEN35_FULL_LAST").is_none();
                    if prune_last_dense {
                        if !use_q8_tile8
                            && self.fast_mmq.as_ref().is_some_and(|fm| {
                                fm.uses_f16_for(k.kind)
                                    && fm.uses_f16_for(v.kind)
                                    && fm.fits(k.kind, k.width, k.rows, n_u)
                                    && fm.fits(v.kind, v.width, v.rows, n_u)
                            })
                        {
                            let fm = self.fast_mmq.as_mut().expect("checked above");
                            fm.quantize_f16(
                                &self.stream,
                                &self.functions,
                                &self.work.normalized,
                                n,
                                k.width,
                            )?;
                            fm.project_f16(
                                &self.stream,
                                &self.functions,
                                &k.bytes,
                                k.kind,
                                k.width,
                                k.rows,
                                &mut self.work.k,
                                &mut self.work.q,
                                n,
                            )?;
                            fm.project_f16(
                                &self.stream,
                                &self.functions,
                                &v.bytes,
                                v.kind,
                                v.width,
                                v.rows,
                                &mut self.work.v,
                                &mut self.work.q,
                                n,
                            )?;
                        } else {
                            project_batch_q8!(self, use_q8_tile8, &*k, normalized, norm_q8, k, n);
                            project_batch_q8!(self, use_q8_tile8, &*v, normalized, norm_q8, v, n);
                        }
                        launch!(
                            self,
                            "qwen35_kv_only_prep_gqa",
                            (p.kv_heads as u32, n as u32, 1),
                            &self.work.k,
                            &self.work.v,
                            &k_norm.bytes,
                            &mut *keys,
                            &mut *values,
                            &pos,
                            &kv_heads,
                            &dim,
                            &rotary_dim,
                            &self.epsilon,
                            &self.base
                        );
                        let Some(r) = readout_row else {
                            if let Some(off) = &mut self.layer_offload {
                                off.end_layer(idx, &mut self.layers[idx], &self.stream)?;
                            }
                            return Ok(None);
                        };
                        if r > 0 {
                            let (mut h_x, t_x) = self.work.x.split_at_mut(r * p.width);
                            self.stream
                                .memcpy_dtod(&t_x.slice(..p.width), &mut h_x.slice_mut(..p.width))
                                .map_err(failure)?;
                            let (mut h_n, t_n) = self.work.normalized.split_at_mut(r * p.width);
                            self.stream
                                .memcpy_dtod(&t_n.slice(..p.width), &mut h_n.slice_mut(..p.width))
                                .map_err(failure)?;
                        }
                        let r_pos = pos + r as i32;
                        let r_count = r_pos + 1;
                        project_vec!(self, &*qg, normalized, qkv);
                        launch!(
                            self,
                            "qwen35_q_only_prep_gqa",
                            (heads as u32, 1, 1),
                            &self.work.qkv,
                            &q_norm.bytes,
                            &mut self.work.q,
                            &mut self.work.attention_gate,
                            &r_pos,
                            &heads,
                            &dim,
                            &rotary_dim,
                            &self.epsilon,
                            &self.base
                        );
                        let context_i = self.info.context_tokens as usize;
                        let chunks_i = context_i.div_ceil(16).clamp(1, ATTN_SPLIT_CHUNKS) as i32;
                        if self.functions.contains_key("qwen35_attend_split_gqa4_f16")
                            && p.heads == 4 * p.kv_heads
                            && matches!(p.head_dim, 128 | 256)
                            && std::env::var_os("PALITO_QWEN35_NO_GQA4_DECODE").is_none()
                        {
                            let gqa4_splits = chunks_i.min(84);
                            launch!(
                                self,
                                "qwen35_attend_split_gqa4_f16",
                                (kv_heads as u32, gqa4_splits as u32, 1); 128,
                                &self.work.q,
                                &*keys,
                                &*values,
                                &mut self.work.attn_partials,
                                &mut self.work.attended,
                                &dim,
                                &kv_heads,
                                &r_count,
                                &gqa4_splits
                            );
                            launch!(
                                self,
                                "qwen35_attend_combine_gqa",
                                (heads as u32, 1, 1),
                                &self.work.attn_partials,
                                &mut self.work.attended,
                                &dim,
                                &gqa4_splits,
                                &r_count
                            );
                        } else if p.head_dim <= 256 && 256 % p.head_dim == 0 {
                            launch!(
                                self,
                                "attention_split_gqa",
                                (heads as u32, chunks_i as u32, 1),
                                &self.work.q,
                                &*keys,
                                &*values,
                                &mut self.work.attn_partials,
                                &dim,
                                &heads,
                                &kv_heads,
                                &r_count
                            );
                            launch!(
                                self,
                                "attention_combine_chunks",
                                (heads as u32, 1, 1),
                                &self.work.attn_partials,
                                &mut self.work.attended,
                                &dim,
                                &chunks_i,
                                &r_count
                            );
                        } else {
                            let splits = context_i.div_ceil(16) as i32;
                            launch!(
                                self,
                                "attention_split",
                                (heads as u32, splits as u32, 1),
                                &self.work.q,
                                &*keys,
                                &*values,
                                &mut self.work.attn_partials,
                                &dim,
                                &heads,
                                &kv_heads,
                                &r_count
                            );
                            launch!(
                                self,
                                "attention_combine",
                                (heads as u32, 1, 1),
                                &self.work.attn_partials,
                                &mut self.work.attended,
                                &dim,
                                &splits,
                                &r_count
                            );
                        }
                        launch!(
                            self,
                            "qwen35_gate_gqa",
                            (vector(d_attn).0, 1, 1),
                            &mut self.work.attended,
                            &self.work.attention_gate,
                            &d_attn,
                            &0i32
                        );
                        project_vec!(self, &*output, attended, projected);
                        let _ = (qg, k, v, q_norm, k_norm, output, keys, values);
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
                        let DeviceFfn::Dense {
                            gate: gate_t,
                            up: up_t,
                            down: down_t,
                            ..
                        } = &self.layers[idx].ffn
                        else {
                            unreachable!("checked ffn_plain_dense above");
                        };
                        project_vec!(self, gate_t, normalized, qkv);
                        project_vec!(self, up_t, normalized, attention_gate);
                        let hid = gate_t.rows;
                        launch!(
                            self,
                            "swiglu",
                            vector(hid),
                            &mut self.work.qkv,
                            &self.work.attention_gate,
                            &hid
                        );
                        project_vec!(self, down_t, qkv, projected);
                        launch!(
                            self,
                            "residual",
                            vector(w),
                            &mut self.work.x,
                            &self.work.projected,
                            &w
                        );
                        if let Some(off) = &mut self.layer_offload {
                            off.end_layer(idx, &mut self.layers[idx], &self.stream)?;
                        }
                        return Ok(Some(0));
                    }

                    let qkv_mmq_shared = !use_q8_tile8
                        && !qg_rot
                        && !k_rot
                        && !v_rot
                        && self.fast_mmq.as_ref().is_some_and(|fm| {
                            fm.uses_f16_for(qg.kind)
                                && fm.uses_f16_for(k.kind)
                                && fm.uses_f16_for(v.kind)
                                && fm.fits(qg.kind, qg.width, qg.rows, n_u)
                                && fm.fits(k.kind, k.width, k.rows, n_u)
                                && fm.fits(v.kind, v.width, v.rows, n_u)
                        });
                    if qkv_mmq_shared {
                        let fm = self.fast_mmq.as_mut().expect("checked above");
                        fm.quantize_f16(
                            &self.stream,
                            &self.functions,
                            &self.work.normalized,
                            n,
                            qg.width,
                        )?;
                        fm.project_f16(
                            &self.stream,
                            &self.functions,
                            &qg.bytes,
                            qg.kind,
                            qg.width,
                            qg.rows,
                            &mut self.work.qkv,
                            &mut self.work.q,
                            n,
                        )?;
                        fm.project_f16(
                            &self.stream,
                            &self.functions,
                            &k.bytes,
                            k.kind,
                            k.width,
                            k.rows,
                            &mut self.work.k,
                            &mut self.work.q,
                            n,
                        )?;
                        fm.project_f16(
                            &self.stream,
                            &self.functions,
                            &v.bytes,
                            v.kind,
                            v.width,
                            v.rows,
                            &mut self.work.v,
                            &mut self.work.q,
                            n,
                        )?;
                    } else {
                        if qg_rot {
                            project_batch_q8!(self, use_q8_tile8, qg, hadamard, act_q8, qkv, n);
                        } else {
                            project_batch_q8!(self, use_q8_tile8, qg, normalized, norm_q8, qkv, n);
                        }
                        if k_rot {
                            project_batch_q8!(self, use_q8_tile8, k, hadamard, act_q8, k, n);
                        } else {
                            project_batch_q8!(self, use_q8_tile8, k, normalized, norm_q8, k, n);
                        }
                        if v_rot {
                            project_batch_q8!(self, use_q8_tile8, v, hadamard, act_q8, v, n);
                        } else {
                            project_batch_q8!(self, use_q8_tile8, v, normalized, norm_q8, v, n);
                        }
                    }
                    let prep_items = (p.heads + p.kv_heads) as u32;
                    launch!(
                        self,
                        "qwen35_dense_prep_gqa",
                        (prep_items, n as u32, 1),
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
                        &heads,
                        &kv_heads,
                        &dim,
                        &rotary_dim,
                        &self.epsilon,
                        &self.base
                    );
                    let first_count = pos + 1;
                    if !self.fast_profile && p.causal && pos + n <= 1024 && n < 32 {
                        launch!(
                            self,
                            "attention_fused",
                            (heads as u32, n as u32, 1),
                            &self.work.q,
                            &*keys,
                            &*values,
                            &mut self.work.attended,
                            &dim,
                            &heads,
                            &kv_heads,
                            &first_count
                        );
                    } else if let Some(shared_bytes) =
                        self.attend_mma_shared.filter(|_| p.causal && n > 1)
                    {
                        // Tensor-core prefill attention: query token t (position pos + t)
                        // attends keys [0, pos + t] of the plain F16 cache.
                        let (start, count, cap) = (pos, n as i32, i32::MAX);
                        let (zero, scale) = (0i32, (dim as f32).sqrt().recip());
                        let use_t128 = (n as u32).div_ceil(16) * (kv_heads as u32) < 340
                            && std::env::var_os("PALITO_QWEN35_ATTN_256").is_none();
                        let (kern, cfg) = if use_t128 {
                            (
                                "gqa_attend_prefill_mma_d256_g4_t128",
                                LaunchConfig {
                                    grid_dim: ((n as u32).div_ceil(8), kv_heads as u32, 1),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                },
                            )
                        } else {
                            (
                                "gqa_attend_prefill_mma_d256_g4",
                                LaunchConfig {
                                    grid_dim: ((n as u32).div_ceil(16), kv_heads as u32, 1),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: shared_bytes,
                                },
                            )
                        };
                        let mut args = self.stream.launch_builder(&self.functions[kern]);
                        args.arg(&self.work.q);
                        args.arg(&*keys);
                        args.arg(&*values);
                        args.arg(&mut self.work.attended);
                        args.arg(&heads);
                        args.arg(&kv_heads);
                        args.arg(&start);
                        args.arg(&count);
                        args.arg(&cap);
                        args.arg(&zero);
                        args.arg(&zero);
                        args.arg(&scale);
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    } else {
                        launch!(
                            self,
                            "qwen35_attention_flash_gqa",
                            (heads as u32, (n as u32).div_ceil(8), 1),
                            &self.work.q,
                            &*keys,
                            &*values,
                            &mut self.work.attended,
                            &heads,
                            &kv_heads,
                            &dim,
                            &n,
                            &first_count,
                            &causal_i
                        );
                    }
                    let d_attn_u = p.heads * p.head_dim;
                    if output_rot {
                        drop((keys, values));
                        let out_t = match &self.layers[idx].attention {
                            DeviceAttention::Dense { output, .. } => output,
                            _ => unreachable!(),
                        };
                        if use_q8_tile8 && tensor_uses_q8(out_t) && can_hdmd_q8!(self, d_attn_u) {
                            hadamard_q8!(
                                self,
                                attended,
                                attention_gate,
                                true,
                                d_attn_u,
                                n_u,
                                (0, 0, 0),
                                false
                            );
                            project_batch_q8!(self, true, out_t, hadamard, act_q8, projected, n);
                        } else {
                            launch!(
                                self,
                                "qwen35_gate_gqa",
                                (vector(d_attn).0, n as u32, 1),
                                &mut self.work.attended,
                                &self.work.attention_gate,
                                &d_attn,
                                &0i32
                            );
                            hadamard_fwd!(self, attended, d_attn_u, n_u, (0, 0, 0));
                            project_batch!(self, out_t, hadamard, projected, n);
                        }
                    } else if use_q8_tile8
                        && tensor_uses_q8(output)
                        && d_attn_u.is_multiple_of(32)
                    {
                        launch!(
                            self,
                            "qwen35_gate_quantize_q8_1",
                            (vector(d_attn).0, n as u32, 1),
                            &mut self.work.attended,
                            &self.work.attention_gate,
                            &mut self.work.act_q8,
                            &d_attn,
                            &0i32
                        );
                        project_batch_q8!(self, true, output, attended, act_q8, projected, n);
                    } else if !use_q8_tile8
                        && self.fast_mmq.as_ref().is_some_and(|fm| {
                            fm.uses_f16_for(output.kind)
                                && fm.fits(output.kind, output.width, output.rows, n_u)
                        })
                    {
                        let fm = self.fast_mmq.as_mut().expect("checked above");
                        fm.sigmoid_gate_quantize_f16(
                            &self.stream,
                            &self.functions,
                            &self.work.attended,
                            &self.work.attention_gate,
                            n,
                            d_attn,
                            0,
                        )?;
                        let dst_proj = if self.reuse_k_proj && n_u > 64 {
                            &mut self.work.k
                        } else {
                            &mut self.work.projected
                        };
                        fm.project_f16(
                            &self.stream,
                            &self.functions,
                            &output.bytes,
                            output.kind,
                            output.width,
                            output.rows,
                            dst_proj,
                            &mut self.work.q,
                            n,
                        )?;
                    } else {
                        launch!(
                            self,
                            "qwen35_gate_gqa",
                            (vector(d_attn).0, n as u32, 1),
                            &mut self.work.attended,
                            &self.work.attention_gate,
                            &d_attn,
                            &0i32
                        );
                        if self.reuse_k_proj && n_u > 64 {
                            project_batch!(self, output, attended, k, n);
                        } else {
                            project_batch!(self, output, attended, projected, n);
                        }
                    }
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
                    qkv_rot,
                    z_rot,
                    alpha_rot,
                    beta_rot,
                    history,
                    state,
                    ..
                } => {
                    let qkv_rot = *qkv_rot;
                    let z_rot = *z_rot;
                    let alpha_rot = *alpha_rot;
                    let beta_rot = *beta_rot;
                    let delta_mmq_shared = !use_q8_tile8
                        && !qkv_rot
                        && !z_rot
                        && self.fast_mmq.as_ref().is_some_and(|fm| {
                            fm.uses_f16_for(qkv.kind)
                                && fm.uses_f16_for(z.kind)
                                && fm.fits(qkv.kind, qkv.width, qkv.rows, n_u)
                                && fm.fits(z.kind, z.width, z.rows, n_u)
                        });
                    if delta_mmq_shared {
                        let fm = self.fast_mmq.as_mut().expect("checked above");
                        fm.quantize_f16(
                            &self.stream,
                            &self.functions,
                            &self.work.normalized,
                            n,
                            qkv.width,
                        )?;
                        fm.project_f16(
                            &self.stream,
                            &self.functions,
                            &qkv.bytes,
                            qkv.kind,
                            qkv.width,
                            qkv.rows,
                            &mut self.work.qkv,
                            &mut self.work.q,
                            n,
                        )?;
                        fm.project_f16(
                            &self.stream,
                            &self.functions,
                            &z.bytes,
                            z.kind,
                            z.width,
                            z.rows,
                            &mut self.work.attention_gate,
                            &mut self.work.q,
                            n,
                        )?;
                    } else {
                        if qkv_rot {
                            project_batch_q8!(self, use_q8_tile8, qkv, hadamard, act_q8, qkv, n);
                        } else {
                            project_batch_q8!(
                                self,
                                use_q8_tile8,
                                qkv,
                                normalized,
                                norm_q8,
                                qkv,
                                n
                            );
                        }
                        if z_rot {
                            project_batch_q8!(
                                self,
                                use_q8_tile8,
                                z,
                                hadamard,
                                act_q8,
                                attention_gate,
                                n
                            );
                        } else {
                            project_batch_q8!(
                                self,
                                use_q8_tile8,
                                z,
                                normalized,
                                norm_q8,
                                attention_gate,
                                n
                            );
                        }
                    }
                    let log_mode = i32::from(use_wy);
                    if (use_wy || self.fast_profile)
                        && !alpha_rot
                        && !beta_rot
                        && p.width % 32 == 0
                        && alpha.kind == 8
                        && beta.kind == 8
                    {
                        launch!(
                            self,
                            "qwen35_alpha_beta_prefill_gqa",
                            (((2 * p.v_heads) as u32).div_ceil(8), (n as u32).div_ceil(8), 1),
                            &alpha.bytes,
                            &beta.bytes,
                            &dt.bytes,
                            &decay.bytes,
                            &self.work.normalized,
                            &mut self.work.alpha,
                            &mut self.work.beta,
                            &w,
                            &v_heads,
                            &n,
                            &log_mode
                        );
                    } else {
                        if alpha_rot {
                            project_batch_q8!(
                                self,
                                use_q8_tile8,
                                alpha,
                                hadamard,
                                act_q8,
                                alpha,
                                n
                            );
                        } else {
                            project_batch_q8!(
                                self,
                                use_q8_tile8,
                                alpha,
                                normalized,
                                norm_q8,
                                alpha,
                                n
                            );
                        }
                        if beta_rot {
                            project_batch_q8!(self, use_q8_tile8, beta, hadamard, act_q8, beta, n);
                        } else {
                            project_batch_q8!(
                                self,
                                use_q8_tile8,
                                beta,
                                normalized,
                                norm_q8,
                                beta,
                                n
                            );
                        }
                        let gate_threads = p.v_heads.min(256) as u32;
                        launch!(
                            self,
                            "qwen35_delta_gates_gqa",
                            (n as u32, 1, 1); gate_threads,
                            &mut self.work.alpha,
                            &mut self.work.beta,
                            &dt.bytes,
                            &decay.bytes,
                            &v_heads,
                            &log_mode
                        );
                    }

                    let conv_chunks = (n_u).div_ceil(CONV_CHUNK_TOKENS as usize);
                    let halo_fits = conv_chunks * 3 * p.channels <= self.work.attended.len();
                    if p.state_dim == 128 && p.kernel == 4 && !halo_fits {
                        let total_heads = (2 * p.k_heads + p.v_heads) as u32;
                        launch!(
                            self,
                            "qwen35_conv_l2_gqa",
                            (total_heads, 1, 1); 128,
                            &mut self.work.qkv,
                            history,
                            &conv.bytes,
                            &k_heads,
                            &channels,
                            &n,
                            &self.epsilon
                        );
                    } else if p.state_dim == 128 && p.kernel == 4 {
                        let total_heads = (2 * p.k_heads + p.v_heads) as u32;
                        // Token-parallel conv: `attended` (idle until the delta sweep) holds
                        // each chunk's 3-token input halo.
                        let chunk = CONV_CHUNK_TOKENS;
                        let chunks = (n as u32).div_ceil(chunk as u32);
                        launch!(
                            self,
                            "qwen35_conv_halo",
                            ((channels as u32).div_ceil(256), chunks, 1),
                            &self.work.qkv,
                            &*history,
                            &mut self.work.attended,
                            &channels,
                            &n,
                            &chunk
                        );
                        launch!(
                            self,
                            "qwen35_conv_l2_chunk",
                            (total_heads, chunks, 1); 128,
                            &mut self.work.qkv,
                            history,
                            &conv.bytes,
                            &self.work.attended,
                            &k_heads,
                            &channels,
                            &n,
                            &chunk,
                            &self.epsilon
                        );
                    } else {
                        launch!(
                            self,
                            "qwen35_conv_general",
                            (vector(channels).0, 1, 1),
                            &mut self.work.qkv,
                            history,
                            &conv.bytes,
                            &channels,
                            &kernel,
                            &n
                        );
                        let l2_threads = p.state_dim.min(256) as u32;
                        launch!(
                            self,
                            "qwen35_l2_general",
                            ((2 * p.k_heads) as u32, n as u32, 1); l2_threads,
                            &mut self.work.qkv,
                            &channels,
                            &state_dim,
                            &self.epsilon
                        );
                    }

                    if use_wy {
                        let wy_max_tok = WY_MAX_CHUNKS * WY_CHUNK;
                        let mut t_off = 0usize;
                        while t_off < n_u {
                            let sub_u = (n_u - t_off).min(wy_max_tok);
                            let sub_i = sub_u as i32;
                            let num_chunks = sub_u.div_ceil(WY_CHUNK) as i32;
                            let qkv_sub = self
                                .work
                                .qkv
                                .slice(t_off * p.channels..(t_off + sub_u) * p.channels);
                            let alpha_sub = self
                                .work
                                .alpha
                                .slice(t_off * p.v_heads..(t_off + sub_u) * p.v_heads);
                            let beta_sub = self
                                .work
                                .beta
                                .slice(t_off * p.v_heads..(t_off + sub_u) * p.v_heads);
                            launch!(
                                self,
                                "qwen35_delta_wy_prep_gqa",
                                (p.v_heads as u32, num_chunks as u32, 1),
                                &qkv_sub,
                                &alpha_sub,
                                &beta_sub,
                                &mut self.work.q,
                                &mut self.work.k,
                                &mut self.work.v,
                                &mut self.work.wy_g,
                                &k_heads,
                                &v_heads,
                                &sub_i,
                                &num_chunks
                            );
                            let mut att_sub = self
                                .work
                                .attended
                                .slice_mut(t_off * p.inner..(t_off + sub_u) * p.inner);
                            launch!(
                                self,
                                "qwen35_delta_wy_sweep_gqa",
                                (p.v_heads as u32, 4, 1); 256,
                                &qkv_sub,
                                &self.work.q,
                                &self.work.k,
                                &self.work.v,
                                &self.work.wy_g,
                                &mut *state,
                                &mut att_sub,
                                &k_heads,
                                &v_heads,
                                &sub_i,
                                &num_chunks
                            );
                            t_off += sub_u;
                        }
                    } else if p.state_dim == 128 && n >= 16 {
                        launch!(
                            self,
                            "qwen35_delta_panel_gqa",
                            (p.v_heads as u32, 4, 1); 32,
                            &self.work.qkv,
                            &self.work.alpha,
                            &self.work.beta,
                            state,
                            &mut self.work.attended,
                            &k_heads,
                            &v_heads,
                            &n
                        );
                    } else {
                        launch!(
                            self,
                            "qwen35_delta_general",
                            (p.v_heads as u32, p.state_dim.div_ceil(32) as u32, 1); 32,
                            &self.work.qkv,
                            &self.work.alpha,
                            &self.work.beta,
                            state,
                            &mut self.work.attended,
                            &k_heads,
                            &v_heads,
                            &state_dim,
                            &n
                        );
                    }
                    if !ssm_out_rot {
                        let norm_threads = p.state_dim.min(256) as u32;
                        if use_q8_tile8 && tensor_uses_q8(output) && p.state_dim.is_multiple_of(32)
                        {
                            launch!(
                                self,
                                "qwen35_delta_norm_gate_q8_1",
                                ((p.v_heads * n_u) as u32, 1, 1); norm_threads,
                                &mut self.work.attended,
                                &norm.bytes,
                                &self.work.attention_gate,
                                &mut self.work.act_q8,
                                &state_dim,
                                &self.epsilon
                            );
                            project_batch_q8!(self, true, output, attended, act_q8, projected, n);
                        } else if !use_q8_tile8
                            && p.state_dim == 128
                            && self.fast_mmq.as_ref().is_some_and(|fm| {
                                fm.uses_f16_for(output.kind)
                                    && fm.fits(output.kind, output.width, output.rows, n_u)
                            })
                        {
                            let fm = self.fast_mmq.as_mut().expect("checked above");
                            fm.delta_norm_gate_quantize_f16(
                                &self.stream,
                                &self.functions,
                                &self.work.attended,
                                &norm.bytes,
                                &self.work.attention_gate,
                                v_heads,
                                (p.v_heads * n_u) as u32,
                                self.epsilon,
                            )?;
                            let dst_proj = if self.reuse_k_proj && n_u > 64 {
                                &mut self.work.k
                            } else {
                                &mut self.work.projected
                            };
                            fm.project_f16(
                                &self.stream,
                                &self.functions,
                                &output.bytes,
                                output.kind,
                                output.width,
                                output.rows,
                                dst_proj,
                                &mut self.work.q,
                                n,
                            )?;
                        } else {
                            launch!(
                                self,
                                "qwen35_delta_norm_gate_gqa",
                                ((p.v_heads * n_u) as u32, 1, 1); norm_threads,
                                &mut self.work.attended,
                                &norm.bytes,
                                &self.work.attention_gate,
                                &state_dim,
                                &self.epsilon
                            );
                            if self.reuse_k_proj && n_u > 64 {
                                project_batch!(self, output, attended, k, n);
                            } else {
                                project_batch!(self, output, attended, projected, n);
                            }
                        }
                    }
                }
            }

            if ssm_out_rot {
                let perm = if gdn_grouped && p.v_heads > p.k_heads {
                    (
                        p.state_dim as i32,
                        p.k_heads as i32,
                        (p.v_heads / p.k_heads) as i32,
                    )
                } else {
                    (0, 0, 0)
                };
                let (norm_t, out_t) = match &self.layers[idx].attention {
                    DeviceAttention::Delta { norm, output, .. } => (norm, output),
                    _ => unreachable!(),
                };
                let can_fuse_delta_out = use_q8_tile8
                    && tensor_uses_q8(out_t)
                    && perm.2 <= 1
                    && p.state_dim.is_multiple_of(32)
                    && self.hadamard.as_ref().is_some_and(|h| {
                        let bs = h.block_size as usize;
                        bs >= p.state_dim
                            && bs <= 4096
                            && bs.is_multiple_of(p.state_dim)
                            && p.inner.is_multiple_of(bs)
                    });
                if can_fuse_delta_out {
                    let hdmd = self.hadamard.as_ref().unwrap();
                    let (signs_buf, has_signs) = hdmd.signs_arg(p.inner);
                    let inner_i = p.inner as i32;
                    launch!(
                        self,
                        "qwen35_delta_norm_gate_hadamard_q8_1",
                        ((p.inner as u32) / (hdmd.block_size as u32), n as u32, 1),
                        &self.work.attended,
                        &norm_t.bytes,
                        &self.work.attention_gate,
                        &mut self.work.hadamard,
                        &0i32,
                        &mut self.work.act_q8,
                        signs_buf,
                        &inner_i,
                        &state_dim,
                        &has_signs,
                        &hdmd.block_size,
                        &self.epsilon
                    );
                    project_batch_q8!(self, true, out_t, hadamard, act_q8, projected, n);
                } else {
                    let norm_threads = p.state_dim.min(256) as u32;
                    launch!(
                        self,
                        "qwen35_delta_norm_gate_gqa",
                        ((p.v_heads * n_u) as u32, 1, 1); norm_threads,
                        &mut self.work.attended,
                        &norm_t.bytes,
                        &self.work.attention_gate,
                        &state_dim,
                        &self.epsilon
                    );
                    if use_q8_tile8 && tensor_uses_q8(out_t) && can_hdmd_q8!(self, p.inner) {
                        hadamard_q8!(
                            self,
                            attended,
                            dummy_f32,
                            false,
                            p.inner,
                            n_u,
                            perm,
                            false
                        );
                        project_batch_q8!(self, true, out_t, hadamard, act_q8, projected, n);
                    } else {
                        hadamard_fwd!(self, attended, p.inner, n_u, perm);
                        project_batch!(self, out_t, hadamard, projected, n);
                    }
                }
            }

            if use_q8_tile8 {
                let (ffn_rot, ffn_norm_q8, ffn_rot_f32) = self.layers[idx].ffn_entry_flags();
                residual_norm_entry_q8!(
                    self,
                    &self.layers[idx].ffn_norm.bytes,
                    p.width,
                    n_u,
                    ffn_rot,
                    ffn_norm_q8,
                    ffn_rot_f32
                );
            } else {
                let src_proj = if self.reuse_k_proj && n_u > 64 {
                    &self.work.k
                } else {
                    &self.work.projected
                };
                launch!(
                    self,
                    "qwen35_residual_norm",
                    (n as u32, 1, 1),
                    &mut self.work.x,
                    src_proj,
                    &self.layers[idx].ffn_norm.bytes,
                    &mut self.work.normalized,
                    &w,
                    &self.epsilon
                );
            }

            match &self.layers[idx].ffn {
                DeviceFfn::Dense {
                    gate: gate_t,
                    up: up_t,
                    down: down_t,
                    gate_rot,
                    up_rot,
                    down_rot,
                } => {
                    let gate_rot = *gate_rot;
                    let up_rot = *up_rot;
                    let down_rot = *down_rot;
                    if !use_q8_tile8 && (gate_rot || up_rot) {
                        hadamard_fwd!(self, normalized, p.width, n_u, (0, 0, 0));
                    }
                    if use_q8_tile8
                        && gate_rot == up_rot
                        && gate_t.kind == up_t.kind
                        && gate_t.width == up_t.width
                        && gate_t.rows == up_t.rows
                        && tensor_uses_q8(gate_t)
                    {
                        let x_q8 = if gate_rot {
                            &self.work.act_q8
                        } else {
                            &self.work.norm_q8
                        };
                        launch!(
                            self,
                            "qwen35_gate_up_q8_1_tile8",
                            ((gate_t.rows as u32).div_ceil(8), (n as u32).div_ceil(8), 1),
                            &gate_t.bytes,
                            &up_t.bytes,
                            &gate_t.kind,
                            x_q8,
                            &mut self.work.qkv,
                            &gate_t.width,
                            &gate_t.rows,
                            &n
                        );
                    } else if !use_q8_tile8
                        && !gate_rot
                        && !up_rot
                        && !down_rot
                        && self.fast_mmq.as_ref().is_some_and(|fm| {
                            fm.uses_f16_for(gate_t.kind)
                                && fm.uses_f16_for(up_t.kind)
                                && fm.uses_f16_for(down_t.kind)
                                && fm.fits(gate_t.kind, gate_t.width, gate_t.rows, n_u)
                                && fm.fits(up_t.kind, up_t.width, up_t.rows, n_u)
                                && fm.fits(down_t.kind, down_t.width, down_t.rows, n_u)
                        })
                    {
                        let fm = self.fast_mmq.as_mut().expect("checked above");
                        fm.quantize_f16(
                            &self.stream,
                            &self.functions,
                            &self.work.normalized,
                            n,
                            gate_t.width,
                        )?;
                        fm.project_f16(
                            &self.stream,
                            &self.functions,
                            &gate_t.bytes,
                            gate_t.kind,
                            gate_t.width,
                            gate_t.rows,
                            &mut self.work.qkv,
                            &mut self.work.q,
                            n,
                        )?;
                        fm.project_f16(
                            &self.stream,
                            &self.functions,
                            &up_t.bytes,
                            up_t.kind,
                            up_t.width,
                            up_t.rows,
                            &mut self.work.attention_gate,
                            &mut self.work.q,
                            n,
                        )?;
                        fm.swiglu_quantize_f16(
                            &self.stream,
                            &self.functions,
                            &self.work.qkv,
                            &self.work.attention_gate,
                            n,
                            gate_t.rows,
                        )?;
                        let dst_proj = if self.reuse_k_proj && n_u > 64 {
                            &mut self.work.k
                        } else {
                            &mut self.work.projected
                        };
                        fm.project_f16(
                            &self.stream,
                            &self.functions,
                            &down_t.bytes,
                            down_t.kind,
                            down_t.width,
                            down_t.rows,
                            dst_proj,
                            &mut self.work.q,
                            n,
                        )?;
                        let src_proj = if self.reuse_k_proj && n_u > 64 {
                            &self.work.k
                        } else {
                            &self.work.projected
                        };
                        if idx + 1 < n_layers {
                            launch!(
                                self,
                                "qwen35_residual_norm",
                                (n as u32, 1, 1),
                                &mut self.work.x,
                                src_proj,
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
                                src_proj,
                                &elements
                            );
                        }
                        if let Some(off) = &mut self.layer_offload {
                            off.end_layer(idx, &mut self.layers[idx], &self.stream)?;
                        }
                        continue;
                    } else {
                        if gate_rot {
                            project_batch_q8!(
                                self,
                                use_q8_tile8,
                                gate_t,
                                hadamard,
                                act_q8,
                                qkv,
                                n
                            );
                        } else {
                            project_batch_q8!(
                                self,
                                use_q8_tile8,
                                gate_t,
                                normalized,
                                norm_q8,
                                qkv,
                                n
                            );
                        }
                        if up_rot {
                            project_batch_q8!(
                                self,
                                use_q8_tile8,
                                up_t,
                                hadamard,
                                act_q8,
                                attention_gate,
                                n
                            );
                        } else {
                            project_batch_q8!(
                                self,
                                use_q8_tile8,
                                up_t,
                                normalized,
                                norm_q8,
                                attention_gate,
                                n
                            );
                        }
                        let hidden_elements = n * gate_t.rows;
                        launch!(
                            self,
                            "swiglu",
                            vector(hidden_elements),
                            &mut self.work.qkv,
                            &self.work.attention_gate,
                            &hidden_elements
                        );
                    }
                    if down_rot {
                        if use_q8_tile8 && tensor_uses_q8(down_t) && can_hdmd_q8!(self, p.hidden) {
                            hadamard_q8!(
                                self,
                                qkv,
                                dummy_f32,
                                false,
                                p.hidden,
                                n_u,
                                (0, 0, 0),
                                false
                            );
                            project_batch_q8!(self, true, down_t, hadamard, act_q8, projected, n);
                        } else {
                            hadamard_fwd!(self, qkv, p.hidden, n_u, (0, 0, 0));
                            project_batch!(self, down_t, hadamard, projected, n);
                        }
                    } else if use_q8_tile8 && tensor_uses_q8(down_t) {
                        let total_hid = n * down_t.width;
                        launch!(
                            self,
                            "quantize_dp4a_q8_1",
                            vector(total_hid),
                            &self.work.qkv,
                            &mut self.work.act_q8,
                            &total_hid,
                            &mut self.work.q8_status
                        );
                        project_batch_q8!(self, true, down_t, qkv, act_q8, projected, n);
                    } else if self.reuse_k_proj && n_u > 64 {
                        project_batch!(self, down_t, qkv, k, n);
                    } else {
                        project_batch!(self, down_t, qkv, projected, n);
                    }
                }
                DeviceFfn::Moe(moe) => {
                    let n_exp_i = p.n_expert as i32;
                    let k_used = p.n_expert_used;
                    let k_used_i = k_used as i32;
                    let n_ff_exp_i = p.n_ff_exp as i32;
                    let w_scale = p.expert_weights_scale;
                    let moe_kernel = if self.fast_profile {
                        "matvec_packed_rows"
                    } else {
                        "matvec"
                    };

                    project_batch!(self, &moe.router, normalized, router_logits, n);
                    launch!(
                        self,
                        "qwen35_moe_router_topk_softmax",
                        (n as u32, 1, 1); 32,
                        &self.work.router_logits,
                        &mut self.work.selected_ids,
                        &mut self.work.selected_weights,
                        &n_exp_i,
                        &k_used_i,
                        &w_scale
                    );

                    if let Some(sh) = &moe.shared {
                        project_batch!(self, &sh.gate, normalized, qkv, n);
                        project_batch!(self, &sh.up, normalized, attention_gate, n);
                        let sh_elems = n * sh.gate.rows;
                        launch!(
                            self,
                            "swiglu",
                            vector(sh_elems),
                            &mut self.work.qkv,
                            &self.work.attention_gate,
                            &sh_elems
                        );
                        project_batch!(self, &sh.down, qkv, shexp_out, n);
                        project_batch!(self, &sh.gate_inp, normalized, shexp_gate, n);
                    }

                    for t in 0..n_u {
                        let in_t = self.work.normalized.slice(t * p.width..(t + 1) * p.width);
                        let ids_t = self.work.selected_ids.slice(t * k_used..(t + 1) * k_used);
                        let w_t = self
                            .work
                            .selected_weights
                            .slice(t * k_used..(t + 1) * k_used);

                        match &moe.experts {
                            DeviceMoeExperts::FusedGateUp(gu) => {
                                launch!(
                                    self,
                                    moe_kernel,
                                    matvec_grid(
                                        self.matmul,
                                        gu.kind,
                                        gu.rows,
                                        k_used as u32,
                                        gu.width
                                    ),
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
                                launch!(
                                    self,
                                    "qwen35_fused_swiglu",
                                    (vector(n_ff_exp_i).0, k_used as u32, 1),
                                    &self.work.moe_gate_up,
                                    &mut self.work.moe_acts,
                                    &n_ff_exp_i,
                                    &k_used_i
                                );
                            }
                            DeviceMoeExperts::Split { gate, up } => {
                                if self.fast_profile
                                    && gate.kind == up.kind
                                    && gate.width == up.width
                                    && gate.rows == up.rows
                                    && gate.width % 256 == 0
                                    && matches!(gate.kind, 8 | 12 | 13 | 14 | 42)
                                {
                                    launch!(
                                        self,
                                        "matvec_packed_gate_up_rows",
                                        matvec_grid(
                                            self.matmul,
                                            gate.kind,
                                            gate.rows,
                                            k_used as u32,
                                            gate.width
                                        ),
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
                                    launch!(
                                        self,
                                        moe_kernel,
                                        matvec_grid(
                                            self.matmul,
                                            gate.kind,
                                            gate.rows,
                                            k_used as u32,
                                            gate.width
                                        ),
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
                                    launch!(
                                        self,
                                        moe_kernel,
                                        matvec_grid(
                                            self.matmul,
                                            up.kind,
                                            up.rows,
                                            k_used as u32,
                                            up.width
                                        ),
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
                                    let total_exp = k_used_i * n_ff_exp_i;
                                    launch!(
                                        self,
                                        "swiglu",
                                        vector(total_exp),
                                        &mut self.work.moe_acts,
                                        &self.work.moe_gate_up,
                                        &total_exp
                                    );
                                }
                            }
                        }

                        launch!(
                            self,
                            moe_kernel,
                            matvec_grid(
                                self.matmul,
                                moe.down_exps.kind,
                                moe.down_exps.rows,
                                k_used as u32,
                                moe.down_exps.width
                            ),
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

                        let mut out_t = self.work.projected.slice_mut(t * p.width..(t + 1) * p.width);
                        if moe.shared.is_some() {
                            let sh_out_t = self.work.shexp_out.slice(t * p.width..(t + 1) * p.width);
                            let sh_g_t = self.work.shexp_gate.slice(t..t + 1);
                            launch!(
                                self,
                                "qwen35_moe_combine_shexp",
                                vector(w),
                                &self.work.moe_downs,
                                &w_t,
                                &sh_out_t,
                                &sh_g_t,
                                &1i32,
                                &mut out_t,
                                &w,
                                &k_used_i
                            );
                        } else {
                            launch!(
                                self,
                                "qwen35_moe_combine_shexp",
                                vector(w),
                                &self.work.moe_downs,
                                &w_t,
                                &self.work.dummy_f32,
                                &self.work.dummy_f32,
                                &0i32,
                                &mut out_t,
                                &w,
                                &k_used_i
                            );
                        }
                    }
                }
            }

            if idx + 1 < n_layers {
                if use_q8_tile8 {
                    let (next_rot, next_norm_q8, next_rot_f32) =
                        self.layers[idx + 1].attn_entry_flags();
                    residual_norm_entry_q8!(
                        self,
                        &self.layers[idx + 1].input_norm.bytes,
                        p.width,
                        n_u,
                        next_rot,
                        next_norm_q8,
                        next_rot_f32
                    );
                } else {
                    let src_proj = if self.reuse_k_proj && n_u > 64 {
                        &self.work.k
                    } else {
                        &self.work.projected
                    };
                    launch!(
                        self,
                        "qwen35_residual_norm",
                        (n as u32, 1, 1),
                        &mut self.work.x,
                        src_proj,
                        &self.layers[idx + 1].input_norm.bytes,
                        &mut self.work.normalized,
                        &w,
                        &self.epsilon
                    );
                }
            } else {
                let elements = n * w;
                let src_proj = if self.reuse_k_proj && n_u > 64 {
                    &self.work.k
                } else {
                    &self.work.projected
                };
                launch!(
                    self,
                    "residual",
                    vector(elements),
                    &mut self.work.x,
                    src_proj,
                    &elements
                );
            }
            if let Some(off) = &mut self.layer_offload {
                off.end_layer(idx, &mut self.layers[idx], &self.stream)?;
            }
        }
        Ok(readout_row)
    }

    fn run_chunks_to_logits(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        let target_idx = self
            .params
            .readout_marker_token_id
            .and_then(|marker| tokens.iter().rposition(|&t| t == marker))
            .unwrap_or(tokens.len() - 1);
        let w = self.params.width as i32;
        let w_u = self.params.width;
        let use_q8 = self.matmul == CudaMatmul::Int8Fast && w_u.is_multiple_of(32);
        let mut offset = 0usize;
        let mut last_chunk_len = 0usize;
        let mut last_readout_row = 0usize;
        let mut saved_earlier_readout = false;
        while offset < tokens.len() {
            let rem = tokens.len() - offset;
            let step = if rem > self.capacity && self.capacity >= 256 {
                let n_sub = rem.div_ceil(self.capacity);
                rem.div_ceil(n_sub)
                    .next_multiple_of(128)
                    .min(self.capacity)
                    .min(rem)
            } else {
                rem.min(self.capacity)
            };
            let end = offset + step;
            let chunk = &tokens[offset..end];
            let chunk_pos = position as i32 + offset as i32;
            let chunk_readout = (offset..end).contains(&target_idx).then_some(target_idx - offset);
            let actual_row = if chunk.len() == 1 {
                self.step_one(chunk[0], chunk_pos, false)?;
                chunk_readout.map(|_| 0)
            } else {
                self.prefill_chunk(chunk, chunk_pos, chunk_readout)?
            };
            if let Some(local) = actual_row {
                if end < tokens.len() {
                    if chunk.len() == 1 {
                        let src = self.work.normalized.slice(..w_u);
                        self.stream
                            .memcpy_dtod(&src, &mut self.work.readout_saved)
                            .map_err(failure)?;
                    } else {
                        let row = self.work.x.slice(local * w_u..(local + 1) * w_u);
                        launch!(
                            self,
                            "normalize",
                            (1, 1, 1),
                            &row,
                            &self.output_norm.bytes,
                            &mut self.work.readout_saved,
                            &w,
                            &self.epsilon
                        );
                    }
                    saved_earlier_readout = true;
                } else {
                    last_readout_row = local;
                }
            }
            last_chunk_len = chunk.len();
            offset = end;
        }
        if saved_earlier_readout {
            let dst = &mut self.work.normalized.slice_mut(..w_u);
            self.stream
                .memcpy_dtod(&self.work.readout_saved, dst)
                .map_err(failure)?;
            let out_rot = self.hadamard.as_ref().is_some_and(|h| h.output_rot);
            let head = self.output.as_ref().unwrap_or(&self.embedding);
            if use_q8 && tensor_uses_q8(head) {
                if out_rot {
                    if can_hdmd_q8!(self, w_u) {
                        hadamard_q8!(self, normalized, dummy_f32, false, w_u, 1, (0, 0, 0), false);
                    } else {
                        hadamard_fwd!(self, normalized, w_u, 1, (0, 0, 0));
                        launch!(
                            self,
                            "quantize_dp4a_q8_1",
                            ((w as u32).div_ceil(256), 1, 1),
                            &self.work.hadamard,
                            &mut self.work.act_q8,
                            &w,
                            &mut self.work.q8_status
                        );
                    }
                    let head = self.output.as_ref().unwrap_or(&self.embedding);
                    project_vec_q8!(self, true, head, hadamard, act_q8, logits);
                } else {
                    launch!(
                        self,
                        "quantize_dp4a_q8_1",
                        ((w as u32).div_ceil(256), 1, 1),
                        &self.work.normalized,
                        &mut self.work.norm_q8,
                        &w,
                        &mut self.work.q8_status
                    );
                    project_vec_q8!(self, true, head, normalized, norm_q8, logits);
                }
            } else if out_rot {
                hadamard_fwd!(self, normalized, w_u, 1, (0, 0, 0));
                let head = self.output.as_ref().unwrap_or(&self.embedding);
                project_vec!(self, head, hadamard, logits);
            } else {
                project_vec!(self, head, normalized, logits);
            }
        } else if last_chunk_len > 1 {
            let last = last_readout_row;
            let out_rot = self.hadamard.as_ref().is_some_and(|h| h.output_rot);
            let head = self.output.as_ref().unwrap_or(&self.embedding);
            let h_q8 = tensor_uses_q8(head);
            if use_q8 {
                let row = self.work.x.slice(last * w_u..(last + 1) * w_u);
                norm_entry_q8!(
                    self,
                    &row,
                    &self.output_norm.bytes,
                    w_u,
                    1,
                    out_rot,
                    !out_rot && h_q8,
                    out_rot && !h_q8
                );
                let head = self.output.as_ref().unwrap_or(&self.embedding);
                if out_rot {
                    project_vec_q8!(self, true, head, hadamard, act_q8, logits);
                } else {
                    project_vec_q8!(self, true, head, normalized, norm_q8, logits);
                }
            } else {
                let row = self.work.x.slice(last * w_u..(last + 1) * w_u);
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
                if out_rot {
                    hadamard_fwd!(self, normalized, w_u, 1, (0, 0, 0));
                    let head = self.output.as_ref().unwrap_or(&self.embedding);
                    project_vec!(self, head, hadamard, logits);
                } else {
                    let head = self.output.as_ref().unwrap_or(&self.embedding);
                    project_vec!(self, head, normalized, logits);
                }
            }
        }
        Ok(())
    }

    fn run_embedding_chunks_to_logits(&mut self, embeddings: &[f32], position: u32) -> Result<()> {
        let w_u = self.params.width;
        let w = w_u as i32;
        let total = embeddings.len() / w_u;
        let use_q8 = self.matmul == CudaMatmul::Int8Fast && w_u.is_multiple_of(32);
        let mut offset = 0usize;
        let mut last_chunk_len = 0usize;
        while offset < total {
            let end = (offset + self.capacity).min(total);
            let chunk = &embeddings[offset * w_u..end * w_u];
            let chunk_pos = position as i32 + offset as i32;
            self.prefill_chunk_embeddings(chunk, chunk_pos)?;
            last_chunk_len = end - offset;
            offset = end;
        }
        let last = last_chunk_len - 1;
        let out_rot = self.hadamard.as_ref().is_some_and(|h| h.output_rot);
        let head = self.output.as_ref().unwrap_or(&self.embedding);
        let h_q8 = tensor_uses_q8(head);
        if use_q8 {
            let row = self.work.x.slice(last * w_u..(last + 1) * w_u);
            norm_entry_q8!(
                self,
                &row,
                &self.output_norm.bytes,
                w_u,
                1,
                out_rot,
                !out_rot && h_q8,
                out_rot && !h_q8
            );
            let head = self.output.as_ref().unwrap_or(&self.embedding);
            if out_rot {
                project_vec_q8!(self, true, head, hadamard, act_q8, logits);
            } else {
                project_vec_q8!(self, true, head, normalized, norm_q8, logits);
            }
        } else {
            let row = self.work.x.slice(last * w_u..(last + 1) * w_u);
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
            if out_rot {
                hadamard_fwd!(self, normalized, w_u, 1, (0, 0, 0));
                let head = self.output.as_ref().unwrap_or(&self.embedding);
                project_vec!(self, head, hadamard, logits);
            } else {
                let head = self.output.as_ref().unwrap_or(&self.embedding);
                project_vec!(self, head, normalized, logits);
            }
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
        let live_elems =
            (self.params.kv_heads * self.params.head_dim * self.state.position) as u64;
        let dense_live = (self.num_dense_layers as u64)
            * 2
            * self.kv_format.bytes_for_elements(live_elems).unwrap_or(0);
        mem.kv_live_bytes = self.memory.kv_live_bytes + dense_live;
        Some(mem)
    }
    fn kv_precision(&self) -> Option<&'static str> {
        Some(self.kv_format.name())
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
    fn embedding_dim(&self) -> Option<usize> {
        Some(self.params.width)
    }
    fn evaluate_embeddings(&mut self, embeddings: &[f32], position: u32) -> Result<()> {
        let w = self.params.width;
        if embeddings.is_empty() || !embeddings.len().is_multiple_of(w) {
            return Err(invalid(
                "embeddings length must be a positive multiple of hidden width",
            ));
        }
        let count = embeddings.len() / w;
        self.state.begin_embeddings(count, position, &self.info)?;
        self.sampled_token = None;
        self.run_embedding_chunks_to_logits(embeddings, position)?;
        self.stream
            .memcpy_dtoh(&self.work.logits, &mut self.logits)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if self.logits.iter().any(|x| !x.is_finite()) {
            return Err(failure("nonfinite Qwen3.5 logits; request poisoned"));
        }
        self.state.finish(count);
        Ok(())
    }
    fn evaluate_embeddings_for_sampling(
        &mut self,
        embeddings: &[f32],
        position: u32,
    ) -> Result<()> {
        let w = self.params.width;
        if embeddings.is_empty() || !embeddings.len().is_multiple_of(w) {
            return Err(invalid(
                "embeddings length must be a positive multiple of hidden width",
            ));
        }
        let count = embeddings.len() / w;
        self.state.begin_embeddings(count, position, &self.info)?;
        self.sampled_token = None;
        self.run_embedding_chunks_to_logits(embeddings, position)?;
        self.launch_device_argmax(false)?;
        let sampled = self.read_single_argmax()?;
        self.state.finish(count);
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
        let target_idx = self
            .params
            .readout_marker_token_id
            .and_then(|marker| tokens.iter().rposition(|&t| t == marker))
            .unwrap_or(tokens.len() - 1);
        let w = self.embedding.width;
        let w_u = w as usize;
        let mut offset = 0usize;
        let mut last_chunk_len = 0usize;
        let mut last_readout_row = 0usize;
        let mut saved_earlier = false;
        while offset < tokens.len() {
            let rem = tokens.len() - offset;
            let step = if rem > self.capacity && self.capacity >= 256 {
                let n_sub = rem.div_ceil(self.capacity);
                rem.div_ceil(n_sub)
                    .next_multiple_of(128)
                    .min(self.capacity)
                    .min(rem)
            } else {
                rem.min(self.capacity)
            };
            let end = offset + step;
            let chunk = &tokens[offset..end];
            let chunk_pos = offset as i32;
            let chunk_readout = (offset..end).contains(&target_idx).then_some(target_idx - offset);
            let actual_row = if chunk.len() == 1 {
                self.step_one(chunk[0], chunk_pos, false)?;
                chunk_readout.map(|_| 0)
            } else {
                self.prefill_chunk(chunk, chunk_pos, chunk_readout)?
            };
            if let Some(local) = actual_row {
                if end < tokens.len() {
                    if chunk.len() == 1 {
                        let src = self.work.normalized.slice(..w_u);
                        self.stream
                            .memcpy_dtod(&src, &mut self.work.readout_saved)
                            .map_err(failure)?;
                    } else {
                        let row = self.work.x.slice(local * w_u..(local + 1) * w_u);
                        launch!(
                            self,
                            "normalize",
                            (1, 1, 1),
                            &row,
                            &self.output_norm.bytes,
                            &mut self.work.readout_saved,
                            &w,
                            &self.epsilon
                        );
                    }
                    saved_earlier = true;
                } else {
                    last_readout_row = local;
                }
            }
            last_chunk_len = chunk.len();
            offset = end;
        }
        let mut out = vec![0.0f32; w_u];
        if saved_earlier {
            self.stream
                .memcpy_dtoh(&self.work.readout_saved, &mut out)
                .map_err(failure)?;
        } else {
            if last_chunk_len > 1 {
                let last = last_readout_row;
                let row = self.work.x.slice(last * w_u..(last + 1) * w_u);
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
            self.stream
                .memcpy_dtoh(&self.work.normalized.slice(..w_u), &mut out)
                .map_err(failure)?;
        }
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
