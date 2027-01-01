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
        } else if n_i32 <= 4 && $self.matmul.f32_tiled() {
            // Short batches (MTP verification): decode each weight block once in
            // registers for all NC = 2..4 inputs, bit-identical to single-input decode.
            // Keep high-register kernels (q4k_c4, q5k_c{2,3,4}, q6k_c4) for tensors
            // larger than 32 MiB where single-pass DRAM reads beat SM occupancy.
            const LARGE_BYTES: usize = 32 * 1024 * 1024;
            let large = t.bytes.len() > LARGE_BYTES;
            let cols_kernel = match (t.kind, n_i32) {
                (8, 2) if t.width % 32 == 0 => Some("w4_matvec_q8_0_c2"),
                (8, 3) if t.width % 32 == 0 => Some("w4_matvec_q8_0_c3"),
                (8, 4) if t.width % 32 == 0 => Some("w4_matvec_q8_0_c4"),
                (12, 2) if t.width % 256 == 0 => Some("w4_matvec_q4k_c2"),
                (12, 3) if t.width % 256 == 0 => Some("w4_matvec_q4k_c3"),
                (12, 4) if t.width % 256 == 0 => Some(if large {
                    "w4_matvec_q4k_c4"
                } else {
                    "w4_matvec_q4k_cols"
                }),
                (13, 2) if large && t.width % 256 == 0 => Some("w4_matvec_q5k_c2"),
                (13, 3) if large && t.width % 256 == 0 => Some("w4_matvec_q5k_c3"),
                (13, 4) if large && t.width % 256 == 0 => Some("w4_matvec_q5k_c4"),
                (14, 2) if t.width % 256 == 0 => Some("w4_matvec_q6k_c2"),
                (14, 3) if t.width % 256 == 0 => Some("w4_matvec_q6k_c3"),
                (14, 4) if large && t.width % 256 == 0 => Some("w4_matvec_q6k_c4"),
                (30, _) if t.width % 256 == 0 => Some("w4_matvec_bf16_cols"),
                (1, _) if t.width % 256 == 0 => Some("w4_matvec_f16_cols"),
                (0, _) if t.width % 128 == 0 => Some("w4_matvec_f32_cols"),
                _ => None,
            };
            let (gx, gy, gz) = matvec_grid($self.matmul, t.kind, t.rows, 1, t.width);
            if let Some(kernel) = cols_kernel {
                w4_launch!(
                    $self,
                    kernel,
                    (gx, gy, gz),
                    &t.bytes,
                    $x,
                    $y,
                    &t.width,
                    &t.rows,
                    &n_i32
                );
            } else {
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
            }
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
pub(in crate::cuda) use expert_cache::has_partial_expert_cache;
mod expert_prefetch;
mod expert_tier;
mod ngram_reads;
#[allow(unsafe_op_in_unsafe_fn)]
mod cpu_bell;
mod cpu_int;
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
    "w4_tier_ring",
    "w4_tier_wait",
    "w4_expert_count",
    "w4_mtp_concat",
    "w4_matvec_cols",
    "w4_matvec_q4k_cols",
    "w4_matvec_q8_0_c2",
    "w4_matvec_q8_0_c3",
    "w4_matvec_q8_0_c4",
    "w4_packed_qkv_q8_0_c2",
    "w4_packed_qkv_q8_0_c3",
    "w4_packed_qkv_q8_0_c4",
    "w4_packed_gate_up_q8_0_c2",
    "w4_packed_gate_up_q8_0_c3",
    "w4_packed_gate_up_q8_0_c4",
    "w4_matvec_q4k_c2",
    "w4_matvec_q4k_c3",
    "w4_matvec_q4k_c4",
    "w4_matvec_q5k_c2",
    "w4_matvec_q5k_c3",
    "w4_matvec_q5k_c4",
    "w4_matvec_q6k_c2",
    "w4_matvec_q6k_c3",
    "w4_matvec_q6k_c4",
    "w4_matvec_bf16_cols",
    "w4_matvec_f16_cols",
    "w4_matvec_f32_cols",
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
    "w4_qsa_attend_split",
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
        "{kv_define}#define CUDA_PACKED_DECODE\n#define CUDA_NATIVE_HALF 1\n{}\n{}\n{}\n{}",
        include_str!("kernels.cu"),
        include_str!("prefill.cu"),
        include_str!("wave4.cu"),
        include_str!("wave4_cols.cu")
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

#[cfg(test)]
mod wave4_cols_tests {
    use super::*;
    use crate::cuda::{CudaMatmul, matvec_grid};
    use cudarc::driver::{LaunchConfig, PushKernelArg};

    fn make_weights(kind: i32, width: usize, rows: usize) -> Vec<u8> {
        let mut seed = 0x1234_5678_9abc_def0u64 ^ ((kind as u64) << 16) ^ (width as u64);
        let mut next = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        let (bs, nb) = match kind {
            0 => (1, 4),
            1 => (1, 2),
            8 => (32, 34),
            12 => (256, 144),
            13 => (256, 176),
            14 => (256, 210),
            30 => (1, 2),
            _ => unreachable!(),
        };
        let total_blocks = (rows * width) / bs;
        let mut out = vec![0u8; total_blocks * nb];
        for b in 0..total_blocks {
            let off = b * nb;
            match kind {
                0 => {
                    let v = (((next() & 0xffff) as f32) / 32768.0 - 1.0) * 0.5;
                    out[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
                1 => {
                    let v = (((next() & 0xffff) as f32) / 32768.0 - 1.0) * 0.5;
                    out[off..off + 2].copy_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
                }
                30 => {
                    let v = (((next() & 0xffff) as f32) / 32768.0 - 1.0) * 0.5;
                    out[off..off + 2].copy_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
                }
                8 => {
                    let d = half::f16::from_f32(0.01 + ((next() & 0xff) as f32) * 0.0002).to_bits();
                    out[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    for j in 2..34 {
                        out[off + j] = (next() & 0xff) as u8;
                    }
                }
                12 | 13 => {
                    let d = half::f16::from_f32(0.01 + ((next() & 0x3f) as f32) * 0.0005).to_bits();
                    let dm = half::f16::from_f32(0.005 + ((next() & 0x3f) as f32) * 0.0003).to_bits();
                    out[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    out[off + 2..off + 4].copy_from_slice(&dm.to_le_bytes());
                    for j in 4..nb {
                        out[off + j] = (next() & 0xff) as u8;
                    }
                }
                14 => {
                    for j in 0..208 {
                        out[off + j] = (next() & 0xff) as u8;
                    }
                    let d = half::f16::from_f32(0.01 + ((next() & 0x3f) as f32) * 0.0005).to_bits();
                    out[off + 208..off + 210].copy_from_slice(&d.to_le_bytes());
                }
                _ => unreachable!(),
            }
        }
        out
    }

    #[test]
    fn wave4_cols_match_single_decode_bits() {
        let cuda = CudaContext::new(0).unwrap();
        let stream = cuda.default_stream();
        let (major, minor) = cuda.compute_capability().unwrap();
        let f = compile_wave4_functions(&cuda, major, minor, None, KvFormat::F32).unwrap();
        let cases: &[(i32, [&str; 3], &[(usize, usize)])] = &[
            (
                8,
                ["w4_matvec_q8_0_c2", "w4_matvec_q8_0_c3", "w4_matvec_q8_0_c4"],
                &[(256, 260), (512, 2048), (2048, 257), (4096, 17), (8192, 260), (96, 33)],
            ),
            (
                12,
                ["w4_matvec_q4k_c2", "w4_matvec_q4k_c3", "w4_matvec_q4k_c4"],
                &[(256, 260), (512, 257), (2048, 260), (4096, 17)],
            ),
            (
                13,
                ["w4_matvec_q5k_c2", "w4_matvec_q5k_c3", "w4_matvec_q5k_c4"],
                &[(256, 17), (512, 257), (2048, 260), (4096, 17)],
            ),
            (
                14,
                ["w4_matvec_q6k_c2", "w4_matvec_q6k_c3", "w4_matvec_q6k_c4"],
                &[(256, 17), (512, 257), (2048, 260)],
            ),
            (
                30,
                ["w4_matvec_bf16_cols"; 3],
                &[(256, 17), (2048, 128), (2048, 257)],
            ),
            (1, ["w4_matvec_f16_cols"; 3], &[(256, 17), (2048, 257)]),
            (0, ["w4_matvec_f32_cols"; 3], &[(128, 17), (2048, 256)]),
        ];
        for &(kind, kernels, shapes) in cases {
            for &(width, rows) in shapes {
                let w_host = make_weights(kind, width, rows);
                let d_w = stream.clone_htod(&w_host).unwrap();
                let x_host: Vec<f32> = (0..4 * width)
                    .map(|i| (((i * 37 + 13) % 1009) as f32 - 504.0) / 300.0)
                    .collect();
                let d_x = stream.clone_htod(&x_host).unwrap();
                let d_zero = stream.alloc_zeros::<i32>(1).unwrap();
                let w_i32 = width as i32;
                let r_i32 = rows as i32;
                let grid = matvec_grid(CudaMatmul::Int8Fast, kind, r_i32, 1, w_i32);
                let cfg = LaunchConfig {
                    grid_dim: grid,
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };

                // Reference: 4 separate single-input w4_matvec_fast calls.
                let mut refs = Vec::new();
                for c in 0..4usize {
                    let xc = d_x.slice(c * width..(c + 1) * width);
                    let mut yc = stream.alloc_zeros::<f32>(rows).unwrap();
                    let mut b = stream.launch_builder(&f["w4_matvec_fast"]);
                    b.arg(&d_w)
                        .arg(&kind)
                        .arg(&xc)
                        .arg(&mut yc)
                        .arg(&w_i32)
                        .arg(&r_i32)
                        .arg(&d_zero)
                        .arg(&0i32)
                        .arg(&0i32);
                    unsafe { b.launch(cfg) }.unwrap();
                    refs.push(stream.clone_dtoh(&yc).unwrap());
                }

                for (idx, ncols) in [2i32, 3, 4].into_iter().enumerate() {
                    let kernel = kernels[idx];
                    let mut d_y = stream.alloc_zeros::<f32>(ncols as usize * rows).unwrap();
                    let mut b = stream.launch_builder(&f[kernel]);
                    b.arg(&d_w)
                        .arg(&d_x)
                        .arg(&mut d_y)
                        .arg(&w_i32)
                        .arg(&r_i32)
                        .arg(&ncols);
                    unsafe { b.launch(cfg) }.unwrap();
                    let got = stream.clone_dtoh(&d_y).unwrap();
                    for c in 0..ncols as usize {
                        for r in 0..rows {
                            let g = got[c * rows + r];
                            let e = refs[c][r];
                            assert_eq!(
                                g.to_bits(),
                                e.to_bits(),
                                "{kernel} kind={kind} w={width} r={rows} nc={ncols} c={c} row={r}: got={g} exp={e}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wave4_packed_q8_0_cols_match_rows_bits() {
        let cuda = CudaContext::new(0).unwrap();
        let stream = cuda.default_stream();
        let (major, minor) = cuda.compute_capability().unwrap();
        let f = compile_wave4_functions(&cuda, major, minor, None, KvFormat::F32).unwrap();
        let kind = 8i32;

        // 1. Packed QKV: test exact Qwen4 shape (2048 -> 8192/512/512), a small misaligned shape,
        // and warps > 1 with a partial CTA tile (rows < 8 / warps).
        for &(width, q_rows, k_rows, v_rows) in &[
            (2048usize, 8192usize, 512usize, 512usize),
            (256, 35, 19, 17),
            (512, 1, 1, 1),
        ] {
            let d_wq = stream.clone_htod(&make_weights(kind, width, q_rows)).unwrap();
            let d_wk = stream.clone_htod(&make_weights(kind, width, k_rows)).unwrap();
            let d_wv = stream.clone_htod(&make_weights(kind, width, v_rows)).unwrap();
            let x_host: Vec<f32> = (0..4 * width)
                .map(|i| (((i * 29 + 7) % 997) as f32 - 498.0) / 250.0)
                .collect();
            let d_x = stream.clone_htod(&x_host).unwrap();
            let (w_i32, qr, kr, vr) = (width as i32, q_rows as i32, k_rows as i32, v_rows as i32);
            let (gx, _, gz) = matvec_grid(CudaMatmul::Int8Fast, kind, qr + kr + vr, 1, w_i32);

            for (idx, ncols) in [2usize, 3, 4].into_iter().enumerate() {
                let mut ref_q = stream.alloc_zeros::<f32>(ncols * q_rows).unwrap();
                let mut ref_k = stream.alloc_zeros::<f32>(ncols * k_rows).unwrap();
                let mut ref_v = stream.alloc_zeros::<f32>(ncols * v_rows).unwrap();
                let mut b = stream.launch_builder(&f["w4_packed_qkv_rows"]);
                b.arg(&d_wq).arg(&kind).arg(&qr).arg(&mut ref_q)
                    .arg(&d_wk).arg(&kind).arg(&kr).arg(&mut ref_k)
                    .arg(&d_wv).arg(&kind).arg(&vr).arg(&mut ref_v)
                    .arg(&d_x).arg(&w_i32);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (gx, ncols as u32, gz),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();

                let mut got_q = stream.alloc_zeros::<f32>(ncols * q_rows).unwrap();
                let mut got_k = stream.alloc_zeros::<f32>(ncols * k_rows).unwrap();
                let mut got_v = stream.alloc_zeros::<f32>(ncols * v_rows).unwrap();
                let kname = ["w4_packed_qkv_q8_0_c2", "w4_packed_qkv_q8_0_c3", "w4_packed_qkv_q8_0_c4"][idx];
                let mut b = stream.launch_builder(&f[kname]);
                b.arg(&d_wq).arg(&qr).arg(&mut got_q)
                    .arg(&d_wk).arg(&kr).arg(&mut got_k)
                    .arg(&d_wv).arg(&vr).arg(&mut got_v)
                    .arg(&d_x).arg(&w_i32);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (gx, 1, gz),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();

                for (tag, got, exp) in [
                    ("q", stream.clone_dtoh(&got_q).unwrap(), stream.clone_dtoh(&ref_q).unwrap()),
                    ("k", stream.clone_dtoh(&got_k).unwrap(), stream.clone_dtoh(&ref_k).unwrap()),
                    ("v", stream.clone_dtoh(&got_v).unwrap(), stream.clone_dtoh(&ref_v).unwrap()),
                ] {
                    for (i, (g, e)) in got.iter().zip(&exp).enumerate() {
                        assert_eq!(g.to_bits(), e.to_bits(), "{kname} {tag} w={width} nc={ncols} i={i}: {g} != {e}");
                    }
                }
            }
        }

        // 2. Packed gate/up + SwiGLU: test exact Qwen4 shape (2048 -> 512), a small misaligned shape,
        // and warps > 1 with a partial CTA tile (rows < 8 / warps).
        for &(width, rows) in &[(2048usize, 512usize), (256, 37), (512, 3)] {
            let d_gate = stream.clone_htod(&make_weights(kind, width, rows)).unwrap();
            let d_up = stream.clone_htod(&make_weights(kind, width, rows)).unwrap();
            let d_zero = stream.alloc_zeros::<i32>(4).unwrap();
            let x_host: Vec<f32> = (0..4 * width)
                .map(|i| (((i * 41 + 11) % 1013) as f32 - 506.0) / 300.0)
                .collect();
            let d_x = stream.clone_htod(&x_host).unwrap();
            let (w_i32, r_i32) = (width as i32, rows as i32);
            let (gx, _, gz) = matvec_grid(CudaMatmul::Int8Fast, kind, r_i32, 1, w_i32);

            for (idx, ncols) in [2usize, 3, 4].into_iter().enumerate() {
                let mut ref_y = stream.alloc_zeros::<f32>(ncols * rows).unwrap();
                let mut b = stream.launch_builder(&f["w4_packed_gate_up_rows"]);
                b.arg(&d_gate).arg(&kind).arg(&d_up).arg(&kind)
                    .arg(&d_x).arg(&mut ref_y).arg(&w_i32).arg(&r_i32)
                    .arg(&d_zero).arg(&0i32).arg(&1i32);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (gx, ncols as u32, gz),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();

                let mut got_y = stream.alloc_zeros::<f32>(ncols * rows).unwrap();
                let kname = ["w4_packed_gate_up_q8_0_c2", "w4_packed_gate_up_q8_0_c3", "w4_packed_gate_up_q8_0_c4"][idx];
                let mut b = stream.launch_builder(&f[kname]);
                b.arg(&d_gate).arg(&d_up).arg(&d_x).arg(&mut got_y).arg(&w_i32).arg(&r_i32);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (gx, 1, gz),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();

                let got = stream.clone_dtoh(&got_y).unwrap();
                let exp = stream.clone_dtoh(&ref_y).unwrap();
                for (i, (g, e)) in got.iter().zip(&exp).enumerate() {
                    assert_eq!(g.to_bits(), e.to_bits(), "{kname} w={width} r={rows} nc={ncols} i={i}: {g} != {e}");
                }
            }
        }
    }
}
