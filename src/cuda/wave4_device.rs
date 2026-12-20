//! Native CUDA + NVRTC streaming execution for Cycle 19 Wave-4 architectures:
//! - `general.architecture = "nemotron_h_moe"` / `"nemotron_h"` (`nemotron-3.5-lightning:30b`)
//! - `general.architecture = "inkling2_loop"` / `"inkling2"` (`inkling-2-mini`)
//! - `general.architecture = "qwen4exp"` (`qwen4`, with host `DeferredPacked` `pread` N-gram PLE!)

macro_rules! w4_launch {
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
        w4_launch!($self, $name, $grid; 256, $($arg),+)
    }};
}

macro_rules! w4_project {
    ($self:ident, $t:expr, $x:expr, $y:expr, $n:expr) => {{
        let t: &DeviceTensor = $t;
        let n_i32: i32 = $n;
        if n_i32 == 1 {
            let kernel = if $self.matmul.f32_tiled() {
                "w4_matvec_fast"
            } else {
                crate::cuda::generic_matvec_kernel("matvec", t.kind)
            };
            let grid = matvec_grid($self.matmul, t.kind, t.rows, 1, t.width);
            w4_launch!(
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
            w4_launch!(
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
        } else if n_i32 <= 4
            && $self.matmul.f32_tiled()
            && t.kind == 12
            && t.width % 256 == 0
        {
            // Short Q4_K batches (MTP verification): each weight decoded once for all
            // inputs, every column bit-identical to its single-input decode.
            let grid = matvec_grid($self.matmul, t.kind, t.rows, 1, t.width);
            w4_launch!(
                $self,
                "w4_matvec_q4k_cols",
                grid,
                &t.bytes,
                $x,
                $y,
                &t.width,
                &t.rows,
                &n_i32
            );
        } else if n_i32 <= 4 && $self.matmul.f32_tiled() {
            // Short batches (MTP verification): decode numerics per row, weights
            // read once (column blocks of a row block are adjacent).
            let (gx, gy, gz) = matvec_grid($self.matmul, t.kind, t.rows, 1, t.width);
            w4_launch!(
                $self,
                "w4_matvec_cols",
                (gx * n_i32 as u32, gy, gz),
                &t.bytes,
                &t.kind,
                $x,
                $y,
                &t.width,
                &t.rows,
                &n_i32
            );
        } else {
            w4_launch!(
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

mod inkling2;
mod nemotron_h;
pub(in crate::cuda) mod expert_cache;
#[allow(unsafe_op_in_unsafe_fn)]
mod cpu_bell;
mod draft_policy;
mod lookup;
mod qwen4exp;

use crate::cuda::{
    Backend, CompileOptions, CudaContext, CudaFunction, CudaOptions, HashMap, cache, failure,
    kv::KvFormat,
};
use crate::gguf::{Gguf, Storage, Tensor, Value};
use crate::slots::SlotBackend;
use crate::transformer::invalid;
use crate::{Config, Result};
use std::{path::Path, sync::Arc};

pub(in crate::cuda) const ATTN_MAX_SPLITS: usize = 128;
pub(in crate::cuda) const ARGMAX_BLOCKS: usize = 248;

pub(in crate::cuda) const WAVE4_KERNELS: &[&str] = &[
    "prefill_embedding",
    "matvec",
    "matvec_iq",
    "matvec_packed_qkv_rows",
    "matvec_packed_gate_up_rows",
    "w4_packed_qkv_rows",
    "w4_gdn_update_regs",
    "w4_packed_gate_up_rows",
    "w4_packed_gate_up_rows_ptrs",
    "w4_packed_gate_up_rows_ptrs_z",
    "w4_iq_gate_up_rows",
    "w4_iq_gate_up_rows_ptrs",
    "w4_iq_gate_up_rows_ptrs_z",
    "prefill_matmul",
    "prefill_matmul_8",
    "w4_matvec_fast",
    "w4_matvec_fast_ptrs",
    "w4_matvec_fast_ptrs_z",
    "w4_bell_ring",
    "w4_bell_add",
    "w4_expert_count",
    "w4_mtp_concat",
    "w4_matvec_cols",
    "w4_matvec_q4k_cols",
    "w4_add_inplace",
    "w4_add_row_bias",
    "w4_rms_norm",
    "w4_add_rms_norm",
    "w4_sigmoid_mul",
    "w4_swiglu",
    "w4_fused_swiglu",
    "w4_relu_sqr_inplace",
    "w4_moe_router_topk",
    "w4_moe_combine",
    "w4_softcap_inplace",
    "w4_argmax_stage1",
    "w4_argmax_stage2",
    "w4_likeliest",
    "w4_mamba2_conv_silu",
    "w4_mamba2_scan",
    "w4_grouped_rms_norm_inplace",
    "w4_store_kv_nope",
    "w4_store_kv_nope_graph",
    "w4_nope_attend_batch",
    "w4_attend_split_decode",
    "w4_attend_split_decode_graph",
    "w4_attend_combine_decode",
    "w4_attend_combine_decode_graph",
    "w4_inkling_norm_into_stack",
    "w4_inkling_mix",
    "w4_inkling_ctrl_prep",
    "w4_inkling_ctrl_apply",
    "w4_inkling_shortconv",
    "w4_inkling_qkrv_prep",
    "w4_inkling_attend_batch",
    "w4_inkling_attend_split_decode",
    "w4_situ_fused_gate_up",
    "w4_hc_init_repeat",
    "w4_hc_grouped_rms_norm",
    "w4_hc_split_lo_inject",
    "w4_hc_scale_silu",
    "w4_hc_scale_only",
    "w4_hc_pre_mix",
    "w4_hc_post_combine",
    "w4_ple_gate_value",
    "w4_ple_dilated_conv_add",
    "w4_gdn_unpack_qkvz",
    "w4_gdn_gates",
    "w4_gdn_conv_l2",
    "w4_gdn_update",
    "w4_gdn_commit_ro",
    "w4_gdn_norm_sigmoid_gate",
    "w4_qwen4_dense_prep",
    "w4_qsa_store_raw_k",
    "w4_qsa_build_pools",
    "w4_qsa_prep_q",
    "w4_qsa_score_pools",
    "w4_qsa_select_tokens",
    "w4_qsa_attend_indexed",
];

pub(in crate::cuda) fn compile_wave4_functions(
    cuda: &Arc<CudaContext>,
    major: i32,
    minor: i32,
    cache_dir: Option<&Path>,
    kv_format: KvFormat,
) -> Result<HashMap<&'static str, CudaFunction>> {
    let kv_define = match kv_format {
        KvFormat::F32 => "",
        KvFormat::F16 => "#define CUDA_KV_F16 1\n#define W4_KV_FMT_F16 1\n",
        KvFormat::Q8 => "#define CUDA_KV_Q8 1\n#define W4_KV_FMT_Q8 1\n",
        KvFormat::Q4 => "#define CUDA_KV_Q4 1\n#define W4_KV_FMT_Q4 1\n",
    };
    let cu_src = format!(
        "{kv_define}#define CUDA_PACKED_DECODE\n#define CUDA_NATIVE_HALF 1\n{}\n{}\n{}",
        include_str!("kernels.cu"),
        include_str!("prefill.cu"),
        include_str!("wave4.cu")
    );
    let ptx = cache::compile(
        cache_dir,
        &cu_src,
        CompileOptions {
            fmad: Some(false),
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        },
    )?;
    let module = cuda.load_module(ptx).map_err(failure)?;
    let mut functions = HashMap::with_capacity(WAVE4_KERNELS.len());
    for &name in WAVE4_KERNELS {
        functions.insert(name, module.load_function(name).map_err(failure)?);
    }
    Ok(functions)
}

#[inline]
pub(in crate::cuda) fn tensor_gpu_bytes(t: &Tensor) -> u64 {
    match &t.storage {
        Storage::F32(v) => (v.len() * 4) as u64,
        Storage::Packed { bytes, .. } => bytes.len() as u64,
        Storage::DeferredPacked { length, .. } => *length as u64,
    }
}

pub(in crate::cuda) fn open(
    path: &Path,
    config: &Config,
    options: CudaOptions,
) -> Result<Box<dyn Backend>> {
    let meta = Gguf::read_metadata(path)?;
    match meta.get("general.architecture") {
        Some(Value::Text(arch)) if matches!(arch.as_str(), "nemotron_h" | "nemotron_h_moe") => {
            Ok(Box::new(nemotron_h::NemotronHCuda::open(
                path, config, options,
            )?))
        }
        Some(Value::Text(arch)) if matches!(arch.as_str(), "inkling2" | "inkling2_loop") => {
            Ok(Box::new(inkling2::Inkling2Cuda::open(
                path, config, options,
            )?))
        }
        Some(Value::Text(arch)) if arch == "qwen4exp" => {
            Ok(Box::new(qwen4exp::Qwen4ExpCuda::open(
                path, config, options,
            )?))
        }
        _ => Err(invalid("unsupported Wave-4 CUDA architecture")),
    }
}

pub(in crate::cuda) fn open_slots(
    path: &Path,
    config: &Config,
    options: CudaOptions,
) -> Result<Box<dyn SlotBackend>> {
    let meta = Gguf::read_metadata(path)?;
    match meta.get("general.architecture") {
        Some(Value::Text(arch)) if matches!(arch.as_str(), "nemotron_h" | "nemotron_h_moe") => {
            Ok(Box::new(nemotron_h::NemotronHCuda::open(
                path, config, options,
            )?))
        }
        Some(Value::Text(arch)) if matches!(arch.as_str(), "inkling2" | "inkling2_loop") => {
            Ok(Box::new(inkling2::Inkling2Cuda::open(
                path, config, options,
            )?))
        }
        Some(Value::Text(arch)) if arch == "qwen4exp" => {
            Ok(Box::new(qwen4exp::Qwen4ExpCuda::open(
                path, config, options,
            )?))
        }
        _ => Err(invalid("unsupported Wave-4 CUDA architecture")),
    }
}
