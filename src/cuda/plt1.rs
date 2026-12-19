//! GPU-native `PLT1` (`.palito`) HYB `Q=5` tensor loader & full-layer dispatcher
//! for Blackwell SM_120 (RTX 5090).
//!
//! Uploads 128B-aligned MMA-swizzled HYB tiles, their 32-entry `half2` warp-register
//! LUTs, per-tensor sign vectors, and optional shared `R_1` residual-stream signs
//! directly to CUDA VRAM. Executes all 7 projections per layer in 4 fused launches
//! (`QKV`, `O`, `Gate+Up`, `Down+SwiGLU`) for `1 <= tokens <= 16`.

use crate::{
    Error, Result,
    plt1::{Codec, Plt1Index, TensorDesc, flags, tensor_flags},
};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
        PushKernelArg,
    },
    nvrtc::CompileOptions,
};
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

fn cuda_err(e: impl std::fmt::Display) -> Error {
    Error::Backend(format!("CUDA PLT1: {e}"))
}

pub struct Plt1GpuTensor {
    pub desc: TensorDesc,
    pub tiles: CudaSlice<u32>,
    pub lut: CudaSlice<u32>,
    /// Precomputed 32-entry signed `i8x4` LUT (`[+q0, -q0, +q1, -q1]` per `u32` word)
    /// for zero-branch `PRMT` decode into `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`.
    pub lut_i8: CudaSlice<u32>,
    /// `desc.scale * lut_i8_scale` for dense 2D tensors.
    pub i8_scale: f32,
    /// `[row_signs (rows), col_signs (cols)]` as F32.
    pub signs: CudaSlice<f32>,
    /// Per-expert scales `[n_experts]` for 3D MoE tensors; `None` for dense 2D tensors.
    pub scales: Option<CudaSlice<f32>>,
    /// Per-expert `scales[e] * lut_i8_scale` for 3D MoE tensors on the INT8 IMMA prefill path.
    pub scales_i8: Option<CudaSlice<f32>>,
}

/// Packs a 32-entry `f16x2` HYB codebook into exact two's-complement `[+q0, -q0, +q1, -q1]`
/// bytes (`q0, q1 in [-127, 127]`) and returns `(lut_i8_words, lut_i8_scale)`.
pub fn pack_lut_i8(lut_words: &[u32]) -> (Vec<u32>, f32) {
    let mut max_abs = 0.0f32;
    let mut pairs = Vec::with_capacity(lut_words.len());
    for &w in lut_words {
        let v0 = half::f16::from_bits((w & 0xFFFF) as u16).to_f32();
        let v1 = half::f16::from_bits((w >> 16) as u16).to_f32();
        max_abs = max_abs.max(v0.abs()).max(v1.abs());
        pairs.push((v0, v1));
    }
    let lut_i8_scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let inv = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
    let mut out = Vec::with_capacity(lut_words.len());
    for (v0, v1) in pairs {
        let q0 = (v0 * inv).round().clamp(-127.0, 127.0) as i8;
        let q1 = (v1 * inv).round().clamp(-127.0, 127.0) as i8;
        let p0 = u32::from(q0 as u8);
        let n0 = u32::from((-q0) as u8);
        let p1 = u32::from(q1 as u8);
        let n1 = u32::from((-q1) as u8);
        out.push(p0 | (n0 << 8) | (p1 << 16) | (n1 << 24));
    }
    (out, lut_i8_scale)
}

pub struct Plt1Layer {
    pub q: Plt1GpuTensor,
    pub k: Plt1GpuTensor,
    pub v: Plt1GpuTensor,
    pub o: Plt1GpuTensor,
    pub gate: Plt1GpuTensor,
    pub up: Plt1GpuTensor,
    pub down: Plt1GpuTensor,
    pub moe_ffn: bool,
}

const MOE_MAX_ASSIGNS: usize = 256;

/// Device counters per B=1 fused kernel (see `hyb_block_arrives_last`): one per row-block or
/// (row-block, expert) pair plus one for the launch. Split-K needs at most 255 pairs.
const B1_FUSED_COUNTERS: usize = 256;
/// Widest residual stream the fused unit norm covers: one `float4` per thread of a 512 block.
const B1_FUSED_NORM_MAX_WIDTH: usize = 2048;

/// `(splits, chunks_per_split)` of a B=1 split-K launch: as many column splits as fit in
/// about 510 blocks (3 per SM), none of them empty.
fn b1_splits(blocks_per_split: usize, total_chunks: usize) -> (usize, usize) {
    let wanted = (510usize / blocks_per_split.max(1)).clamp(1, total_chunks);
    let chunks_per_split = total_chunks.div_ceil(wanted);
    (total_chunks.div_ceil(chunks_per_split), chunks_per_split)
}

/// Shapes of one MoE layer's two fused B=1 launches.
#[derive(Debug, PartialEq, Eq)]
struct MoeB1Plan {
    gate_up_splits: (usize, usize),
    down_splits: (usize, usize),
}

/// The fused path needs split-K in both launches (otherwise there is no reduction to fuse),
/// Gate and Up of one shape feeding Down, and counters for every (row-block, expert) pair.
fn plan_moe_b1(
    gate: (usize, usize),
    up: (usize, usize),
    down: (usize, usize),
    used: usize,
) -> Option<MoeB1Plan> {
    let aligned = [gate.0, gate.1, down.0, down.1]
        .iter()
        .all(|n| *n > 0 && n.is_multiple_of(256));
    if !aligned || used == 0 || gate != up || gate.0 != down.1 {
        return None;
    }
    let gate_up_splits = b1_splits(2 * (gate.0 / 256) * used, gate.1 / 256);
    let down_splits = b1_splits((down.0 / 256) * used, down.1 / 256);
    (gate_up_splits.0 > 1
        && down_splits.0 > 1
        && (gate.0 / 256) * used <= B1_FUSED_COUNTERS
        && (down.0 / 256) * used < B1_FUSED_COUNTERS)
        .then_some(MoeB1Plan { gate_up_splits, down_splits })
}

/// B=1 kernels whose last block also runs the following split-K reduction, SwiGLU prep or
/// residual + norm, saving one or two launches each.
struct B1FusedKernels {
    prepacked: CudaFunction,
    moe_gate_up_prep: CudaFunction,
    moe_prepacked: CudaFunction,
}

impl B1FusedKernels {
    fn load(module: &Arc<CudaModule>) -> Result<Self> {
        let load = |name: &str| module.load_function(name).map_err(cuda_err);
        Ok(Self {
            prepacked: load("hyb_b1_prepacked_fused")?,
            moe_gate_up_prep: load("hyb_moe_b1_gate_up_prep")?,
            moe_prepacked: load("hyb_moe_b1_prepacked_fused")?,
        })
    }
}

/// Where a fused B=1 projection adds its result: `x += y`, `norm_out = x * rsqrt(mean(x^2) + eps)`.
/// All-null (`Default`) stores the projection itself.
#[derive(Clone, Copy, Default)]
struct UnitNormSink {
    x: u64,
    /// Router weights of the selected experts (MoE Down only).
    weights: u64,
    norm_out: u64,
    epsilon: f32,
}

struct Plt1KernelSet {
    b1_fused: B1FusedKernels,
    b1_plain: CudaFunction,
    b1_swiglu: CudaFunction,
    b1_prepacked: CudaFunction,
    k8_plain: CudaFunction,
    k8_swiglu: CudaFunction,
    k16_plain: CudaFunction,
    k16_swiglu: CudaFunction,
    /// Small-batch kernels reading prepacked f16x2 input (`hyb_splitk_swiglu_prep_b1`).
    k8_prepacked: CudaFunction,
    k16_prepacked: CudaFunction,
    moe_b1_plain: CudaFunction,
    moe_b1_swiglu: CudaFunction,
    moe_b1_prepacked: CudaFunction,
    moe_plain: CudaFunction,
    moe_swiglu: CudaFunction,
    prep_input: CudaFunction,
    prep_input_swiglu: CudaFunction,
    prefill_mma32: CudaFunction,
    prefill_mma64: CudaFunction,
    moe_prefill_gate_up: CudaFunction,
    moe_prefill_down: CudaFunction,
    prep_input_i8: CudaFunction,
    prep_input_i8_swiglu: CudaFunction,
    prefill_imma32: CudaFunction,
    prefill_imma32_splitk: CudaFunction,
    prefill_imma64: CudaFunction,
    prefill_imma128: CudaFunction,
    moe_prefill_imma_gate_up: CudaFunction,
    moe_prefill_imma_down: CudaFunction,
}

pub struct Plt1HybRuntime {
    pub index: Plt1Index,
    pub layers: Vec<Plt1Layer>,
    pub r1_signs: Option<CudaSlice<f32>>,
    pub folded_rmsnorm: bool,
    stream: Arc<CudaStream>,
    sm_count: usize,
    r1_enter_fn: CudaFunction,
    r1_exit_fn: CudaFunction,
    splitk_swiglu_prep_b1_fn: CudaFunction,
    moe_group_fn: CudaFunction,
    splitk_reduce_fn: CudaFunction,
    /// Scratch buffer for deterministic split-K reduction (`[splits, tokens_or_assigns, total_rows]`).
    splitk_scratch: CudaSlice<f32>,
    /// Reusable FP16 rotated-input scratch for large-M (`tokens > 16`) exact/f32-tiled prefill.
    prefill_xr_f16: CudaSlice<u16>,
    /// Reusable INT8 rotated-input + per-64-col scale scratch for `int8-prefill` / `int8-fast`.
    prefill_xr_i8: CudaSlice<i8>,
    prefill_xr_scales: CudaSlice<f32>,
    moe_group_experts: CudaSlice<i32>,
    moe_group_offsets: CudaSlice<i32>,
    moe_group_assigns: CudaSlice<i32>,
    moe_num_groups: CudaSlice<i32>,
    /// Arrival counters of the B=1 fused kernels, all zero between launches:
    /// `[O, Gate+Up, Down][B1_FUSED_COUNTERS]`.
    b1_fused_counters: CudaSlice<u32>,
    /// False under `PALITO_NO_B1_FUSION=1` (separate reduction and prep launches).
    b1_fusion: bool,
    /// Tracks `(ids_ptr, total_assigns)` grouped by `run_moe_gate_up` so the paired
    /// `run_moe_down` skips redundant re-grouping on the same layer.
    last_moe_group: (AtomicU64, AtomicUsize),
    /// `(pair_bits, skip_in, skip_out)` -> compiled HYB Q=5 kernels.
    kernels: HashMap<(u8, bool, bool), Plt1KernelSet>,
}

fn read_u32_slice_le(file: &mut File, dst: &mut [u32]) -> Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: u32 has size 4, no invalid bit patterns, and `dst` is uniquely borrowed.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len() * 4) };
        file.read_exact(bytes)?;
    }
    #[cfg(target_endian = "big")]
    {
        let mut raw = vec![0u8; dst.len() * 4];
        file.read_exact(&mut raw)?;
        for (out, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
            *out = u32::from_le_bytes(chunk.try_into().unwrap());
        }
    }
    Ok(())
}

fn read_f32_slice_le(file: &mut File, dst: &mut [f32]) -> Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: f32 has size 4, no invalid bit patterns, and `dst` is uniquely borrowed.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len() * 4) };
        file.read_exact(bytes)?;
    }
    #[cfg(target_endian = "big")]
    {
        let mut raw = vec![0u8; dst.len() * 4];
        file.read_exact(&mut raw)?;
        for (out, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
            *out = f32::from_le_bytes(chunk.try_into().unwrap());
        }
    }
    Ok(())
}

/// Activation input of a small-batch projection launch (device pointers).
#[derive(Clone, Copy)]
enum MultiInput {
    /// `[tokens][cols]` f32.
    Plain(u64),
    /// Gate and Up `[tokens][cols]` f32; the kernel applies SwiGLU while staging.
    SwiGlu(u64, u64),
    /// `[tokens][cols / 2]` f16x2, already rotated and packed.
    Prepacked(u64),
}

/// Where a `launch_multi` call left its outputs.
struct MultiLaunch {
    partials_ptr: u64,
    splits: usize,
    ys: [u64; 3],
    rows: [i32; 3],
}

impl Plt1HybRuntime {
    pub fn open(
        path: &Path,
        ctx: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
        compute_cap: (i32, i32),
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        let mut uploader = super::DoublePinnedStaging::new(&stream);
        Self::open_with_uploader(path, ctx, stream, compute_cap, kernel_cache_dir, &mut uploader)
    }

    pub(super) fn open_with_uploader(
        path: &Path,
        ctx: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
        compute_cap: (i32, i32),
        kernel_cache_dir: Option<&Path>,
        uploader: &mut super::DoublePinnedStaging,
    ) -> Result<Self> {
        let mut file = File::open(path)?;
        let index = Plt1Index::read_from(&mut file)?;
        let tensor_map: HashMap<&str, &TensorDesc> = index
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();

        let mut f32_staging: Vec<f32> = Vec::new();

        let read_f32_into = |file: &mut File,
                             name: &str,
                             buf: &mut Vec<f32>|
         -> Result<Option<usize>> {
            let Some(&desc) = tensor_map.get(name) else {
                return Ok(None);
            };
            if desc.data_size % 4 != 0 {
                return Err(Error::Invalid(format!(
                    "PLT1 F32 tensor {name} data_size {} is not a multiple of 4",
                    desc.data_size
                )));
            }
            let n = (desc.data_size / 4) as usize;
            if buf.len() < n {
                buf.resize(n, 0.0f32);
            }
            file.seek(SeekFrom::Start(desc.data_offset))?;
            read_f32_slice_le(file, &mut buf[..n])?;
            Ok(Some(n))
        };

        let r1_signs = match read_f32_into(&mut file, "plt1.r1_signs", &mut f32_staging)? {
            Some(n) => Some(uploader.upload_host_slice(&stream, &f32_staging[..n])?),
            None => None,
        };
        let folded_rmsnorm = (index.header.flags & flags::FOLDED_RMSNORM) != 0;
        let state_bits: u32 = index
            .header
            .flags
            .ne(&0)
            .then(|| {
                let sec = index
                    .sections
                    .iter()
                    .find(|s| s.kind == crate::plt1::SectionKind::MetadataJson)?;
                file.seek(SeekFrom::Start(sec.offset)).ok()?;
                let mut buf = vec![0u8; sec.size as usize];
                file.read_exact(&mut buf).ok()?;
                let v: serde_json::Value = serde_json::from_slice(&buf).ok()?;
                v.get("state_bits")?.as_u64().map(|n| n as u32)
            })
            .flatten()
            .unwrap_or(12);

        let mut kernel_keys = Vec::new();
        let mut load_hyb = |file: &mut File, name: &str| -> Result<Plt1GpuTensor> {
            let desc = tensor_map
                .get(name)
                .copied()
                .filter(|t| t.codec == Codec::QtipHybQ5)
                .ok_or_else(|| Error::Invalid(format!("missing PLT1 HYB Q=5 tensor {name}")))?
                .clone();
            if desc.data_size % 4 != 0 {
                return Err(Error::Invalid(format!(
                    "PLT1 HYB tensor {name} data_size {} is not a multiple of 4",
                    desc.data_size
                )));
            }
            let n_words = (desc.data_size / 4) as usize;
            let tiles = uploader.upload_u32_slice(&stream, file, desc.data_offset, n_words)?;

            let lut_entries = 1usize << desc.lut_bits;
            file.seek(SeekFrom::Start(desc.lut_offset))?;
            let mut lut_stack = [0u32; 64];
            let mut lut_heap = Vec::new();
            let lut_words: &[u32] = if lut_entries <= lut_stack.len() {
                read_u32_slice_le(file, &mut lut_stack[..lut_entries])?;
                &lut_stack[..lut_entries]
            } else {
                lut_heap.resize(lut_entries, 0u32);
                read_u32_slice_le(file, &mut lut_heap)?;
                &lut_heap
            };
            let (lut_i8_words, lut_i8_scale) = pack_lut_i8(lut_words);
            let lut = uploader.upload_host_slice(&stream, lut_words)?;
            let lut_i8 = uploader.upload_host_slice(&stream, &lut_i8_words)?;
            let i8_scale = desc.scale * lut_i8_scale;

            let signs_name = format!("{name}.signs");
            let signs = match read_f32_into(file, &signs_name, &mut f32_staging)? {
                Some(n) => uploader.upload_host_slice(&stream, &f32_staging[..n])?,
                None => {
                    let total_signs = (desc.rows + desc.cols) as usize;
                    if f32_staging.len() < total_signs {
                        f32_staging.resize(total_signs, 1.0f32);
                    }
                    f32_staging[..total_signs].fill(1.0f32);
                    uploader.upload_host_slice(&stream, &f32_staging[..total_signs])?
                }
            };
            let (scales, scales_i8) =
                match read_f32_into(file, &format!("{name}.scales"), &mut f32_staging)? {
                    Some(n) => {
                        let d_scales = uploader.upload_host_slice(&stream, &f32_staging[..n])?;
                        for v in &mut f32_staging[..n] {
                            *v *= lut_i8_scale;
                        }
                        let d_scales_i8 = uploader.upload_host_slice(&stream, &f32_staging[..n])?;
                        (Some(d_scales), Some(d_scales_i8))
                    }
                    None => (None, None),
                };

            let skip_in = (desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
            let skip_out = (desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
            let key = (desc.pair_bits, skip_in, skip_out);
            if !kernel_keys.contains(&key) {
                kernel_keys.push(key);
            }
            Ok(Plt1GpuTensor {
                desc,
                tiles,
                lut,
                lut_i8,
                i8_scale,
                signs,
                scales,
                scales_i8,
            })
        };

        let n_layers = index.header.n_layers as usize;
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let moe_ffn = tensor_map.contains_key(format!("blk.{l}.ffn_gate_exps.weight").as_str());
            let (gate, up, down) = if moe_ffn {
                (
                    load_hyb(&mut file, &format!("blk.{l}.ffn_gate_exps.weight"))?,
                    load_hyb(&mut file, &format!("blk.{l}.ffn_up_exps.weight"))?,
                    load_hyb(&mut file, &format!("blk.{l}.ffn_down_exps.weight"))?,
                )
            } else {
                (
                    load_hyb(&mut file, &format!("blk.{l}.ffn_gate.weight"))?,
                    load_hyb(&mut file, &format!("blk.{l}.ffn_up.weight"))?,
                    load_hyb(&mut file, &format!("blk.{l}.ffn_down.weight"))?,
                )
            };
            layers.push(Plt1Layer {
                q: load_hyb(&mut file, &format!("blk.{l}.attn_q.weight"))?,
                k: load_hyb(&mut file, &format!("blk.{l}.attn_k.weight"))?,
                v: load_hyb(&mut file, &format!("blk.{l}.attn_v.weight"))?,
                o: load_hyb(&mut file, &format!("blk.{l}.attn_output.weight"))?,
                gate,
                up,
                down,
                moe_ffn,
            });
        }

        drop(load_hyb);
        drop(tensor_map);
        drop(f32_staging);

        let sm_count = ctx
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map(|n| (n as usize).max(1))
            .unwrap_or(170);
        let arch_flag = format!("--gpu-architecture=compute_{}{}", compute_cap.0, compute_cap.1);
        let mut kernels = HashMap::new();
        let mut r1_fns = None;
        struct SharedR1Kernels {
            r1_enter: CudaFunction,
            r1_exit: CudaFunction,
            splitk_swiglu_prep_b1: CudaFunction,
            moe_group: CudaFunction,
            splitk_reduce: CudaFunction,
        }
        struct ExtraKernels {
            b1_fused: B1FusedKernels,
            b1_plain: CudaFunction,
            b1_swiglu: CudaFunction,
            b1_prepacked: CudaFunction,
            moe_b1_plain: CudaFunction,
            moe_b1_swiglu: CudaFunction,
            moe_b1_prepacked: CudaFunction,
            moe_plain: CudaFunction,
            moe_swiglu: CudaFunction,
            prep_input: CudaFunction,
            prep_input_swiglu: CudaFunction,
            prefill_mma32: CudaFunction,
            prefill_mma64: CudaFunction,
            moe_prefill_gate_up: CudaFunction,
            moe_prefill_down: CudaFunction,
            prep_input_i8: CudaFunction,
            prep_input_i8_swiglu: CudaFunction,
            prefill_imma32: CudaFunction,
            prefill_imma32_splitk: CudaFunction,
            prefill_imma64: CudaFunction,
            prefill_imma128: CudaFunction,
            moe_prefill_imma_gate_up: CudaFunction,
            moe_prefill_imma_down: CudaFunction,
        }
        for (pair_bits, skip_in, skip_out) in kernel_keys {
            let compile_max_k = |max_k: u32,
                                 want_r1: bool,
                                 want_extra: bool|
             -> Result<(
                CudaFunction,
                CudaFunction,
                CudaFunction,
                Option<SharedR1Kernels>,
                Option<ExtraKernels>,
            )> {
                let only_small_k = if !want_r1 && !want_extra {
                    "#define HYB_ONLY_SMALL_K 1\n"
                } else {
                    ""
                };
                let src = format!(
                    "{only_small_k}#define HYB_L {state_bits}\n#define HYB_B {pair_bits}\n#define HYB_Q 5\n#define HYB_UNROLL 4\n\
                     #define HYB_SKIP_IN_RHT {}\n#define HYB_SKIP_OUT_RHT {}\n\
                     #define HYB_MAX_K {max_k}\n#define HYB_VEC_K 8\n{}",
                    usize::from(skip_in),
                    usize::from(skip_out),
                    include_str!("../qtip/hyb_matvec.cu")
                );
                let ptx = super::cache::compile(
                    kernel_cache_dir,
                    &src,
                    CompileOptions {
                        options: vec![arch_flag.clone()],
                        ..Default::default()
                    },
                )?;
                let module = ctx.load_module(ptx).map_err(cuda_err)?;
                let r1 = if want_r1 {
                    Some(SharedR1Kernels {
                        r1_enter: module.load_function("hyb_r1_enter").map_err(cuda_err)?,
                        r1_exit: module.load_function("hyb_r1_exit").map_err(cuda_err)?,
                        splitk_swiglu_prep_b1: module
                            .load_function("hyb_splitk_swiglu_prep_b1")
                            .map_err(cuda_err)?,
                        moe_group: module
                            .load_function("hyb_moe_group_assignments")
                            .map_err(cuda_err)?,
                        splitk_reduce: module
                            .load_function("hyb_splitk_reduce_multi")
                            .map_err(cuda_err)?,
                    })
                } else {
                    None
                };
                let extra = if want_extra {
                    Some(ExtraKernels {
                        b1_fused: B1FusedKernels::load(&module)?,
                        b1_plain: module.load_function("hyb_b1_multi").map_err(cuda_err)?,
                        b1_swiglu: module
                            .load_function("hyb_b1_multi_swiglu")
                            .map_err(cuda_err)?,
                        b1_prepacked: module
                            .load_function("hyb_b1_prepacked")
                            .map_err(cuda_err)?,
                        moe_b1_plain: module.load_function("hyb_moe_b1").map_err(cuda_err)?,
                        moe_b1_swiglu: module
                            .load_function("hyb_moe_b1_swiglu")
                            .map_err(cuda_err)?,
                        moe_b1_prepacked: module
                            .load_function("hyb_moe_b1_prepacked")
                            .map_err(cuda_err)?,
                        moe_plain: module.load_function("hyb_moe_small_k").map_err(cuda_err)?,
                        moe_swiglu: module
                            .load_function("hyb_moe_small_k_swiglu")
                            .map_err(cuda_err)?,
                        prep_input: module
                            .load_function("hyb_prep_input_f16")
                            .map_err(cuda_err)?,
                        prep_input_swiglu: module
                            .load_function("hyb_prep_input_f16_swiglu")
                            .map_err(cuda_err)?,
                        prefill_mma32: module
                            .load_function("hyb_matmul_mma32_multi")
                            .map_err(cuda_err)?,
                        prefill_mma64: module
                            .load_function("hyb_matmul_mma64_multi")
                            .map_err(cuda_err)?,
                        moe_prefill_gate_up: module
                            .load_function("hyb_moe_mma32_gate_up")
                            .map_err(cuda_err)?,
                        moe_prefill_down: module
                            .load_function("hyb_moe_mma32_down")
                            .map_err(cuda_err)?,
                        prep_input_i8: module
                            .load_function("hyb_prep_input_i8")
                            .map_err(cuda_err)?,
                        prep_input_i8_swiglu: module
                            .load_function("hyb_prep_input_i8_swiglu")
                            .map_err(cuda_err)?,
                        prefill_imma32: module
                            .load_function("hyb_matmul_imma32_multi")
                            .map_err(cuda_err)?,
                        prefill_imma32_splitk: module
                            .load_function("hyb_matmul_imma32_splitk_multi")
                            .map_err(cuda_err)?,
                        prefill_imma64: module
                            .load_function("hyb_matmul_imma64_multi")
                            .map_err(cuda_err)?,
                        prefill_imma128: module
                            .load_function("hyb_matmul_imma128_multi")
                            .map_err(cuda_err)?,
                        moe_prefill_imma_gate_up: module
                            .load_function("hyb_moe_imma32_gate_up")
                            .map_err(cuda_err)?,
                        moe_prefill_imma_down: module
                            .load_function("hyb_moe_imma32_down")
                            .map_err(cuda_err)?,
                    })
                } else {
                    None
                };
                Ok((
                    module.load_function("hyb_small_k_multi").map_err(cuda_err)?,
                    module
                        .load_function("hyb_small_k_multi_swiglu")
                        .map_err(cuda_err)?,
                    module
                        .load_function("hyb_small_k_multi_prepacked")
                        .map_err(cuda_err)?,
                    r1,
                    extra,
                ))
            };
            let (k8_plain, k8_swiglu, k8_prepacked, r1, extra) =
                compile_max_k(8, r1_fns.is_none(), true)?;
            if r1_fns.is_none() {
                r1_fns = r1;
            }
            let extra = extra.unwrap();
            let (k16_plain, k16_swiglu, k16_prepacked, _, _) = compile_max_k(16, false, false)?;
            kernels.insert(
                (pair_bits, skip_in, skip_out),
                Plt1KernelSet {
                    b1_fused: extra.b1_fused,
                    b1_plain: extra.b1_plain,
                    b1_swiglu: extra.b1_swiglu,
                    b1_prepacked: extra.b1_prepacked,
                    k8_plain,
                    k8_swiglu,
                    k16_plain,
                    k16_swiglu,
                    k8_prepacked,
                    k16_prepacked,
                    moe_b1_plain: extra.moe_b1_plain,
                    moe_b1_swiglu: extra.moe_b1_swiglu,
                    moe_b1_prepacked: extra.moe_b1_prepacked,
                    moe_plain: extra.moe_plain,
                    moe_swiglu: extra.moe_swiglu,
                    prep_input: extra.prep_input,
                    prep_input_swiglu: extra.prep_input_swiglu,
                    prefill_mma32: extra.prefill_mma32,
                    prefill_mma64: extra.prefill_mma64,
                    moe_prefill_gate_up: extra.moe_prefill_gate_up,
                    moe_prefill_down: extra.moe_prefill_down,
                    prep_input_i8: extra.prep_input_i8,
                    prep_input_i8_swiglu: extra.prep_input_i8_swiglu,
                    prefill_imma32: extra.prefill_imma32,
                    prefill_imma32_splitk: extra.prefill_imma32_splitk,
                    prefill_imma64: extra.prefill_imma64,
                    prefill_imma128: extra.prefill_imma128,
                    moe_prefill_imma_gate_up: extra.moe_prefill_imma_gate_up,
                    moe_prefill_imma_down: extra.moe_prefill_imma_down,
                },
            );
        }
        let shared_r1 =
            r1_fns.ok_or_else(|| Error::Invalid("PLT1 file contained no HYB layers".into()))?;
        let r1_enter_fn = shared_r1.r1_enter;
        let r1_exit_fn = shared_r1.r1_exit;
        let splitk_swiglu_prep_b1_fn = shared_r1.splitk_swiglu_prep_b1;
        let moe_group_fn = shared_r1.moe_group;
        let splitk_reduce_fn = shared_r1.splitk_reduce;
        let compute_splits = |denom: usize, total_chunks: usize| -> usize {
            let s = (510usize / denom.max(1)).clamp(1, total_chunks);
            let cps = total_chunks.div_ceil(s);
            total_chunks.div_ceil(cps)
        };
        let mut max_scratch_elems = 1usize;
        for l in &layers {
            let dense_cases = [
                (
                    (l.q.desc.rows + l.k.desc.rows + l.v.desc.rows) as usize,
                    l.q.desc.cols as usize,
                ),
                (l.o.desc.rows as usize, l.o.desc.cols as usize),
            ];
            for (total_rows, cols) in dense_cases {
                let splits = compute_splits(total_rows / 256, cols / 256);
                if splits > 1 {
                    max_scratch_elems = max_scratch_elems.max(splits * 16 * total_rows);
                }
            }
            if l.moe_ffn {
                let gu_rows = (l.gate.desc.rows + l.up.desc.rows) as usize;
                let gu_cols = l.gate.desc.cols as usize;
                let d_rows = l.down.desc.rows as usize;
                let d_cols = l.down.desc.cols as usize;
                for used in 1..=16usize {
                    let max_assigns = (16 * used).min(MOE_MAX_ASSIGNS);
                    let s_gu = compute_splits((gu_rows / 256) * used, gu_cols / 256);
                    if s_gu > 1 {
                        max_scratch_elems = max_scratch_elems.max(s_gu * max_assigns * gu_rows);
                    }
                    let s_d = compute_splits((d_rows / 256) * used, d_cols / 256);
                    if s_d > 1 {
                        max_scratch_elems = max_scratch_elems.max(s_d * max_assigns * d_rows);
                    }
                }
            } else {
                let gu_rows = (l.gate.desc.rows + l.up.desc.rows) as usize;
                let s_gu = compute_splits(gu_rows / 256, l.gate.desc.cols as usize / 256);
                if s_gu > 1 {
                    max_scratch_elems = max_scratch_elems.max(s_gu * 16 * gu_rows);
                }
                let d_rows = l.down.desc.rows as usize;
                let s_d = compute_splits(d_rows / 256, l.down.desc.cols as usize / 256);
                if s_d > 1 {
                    max_scratch_elems = max_scratch_elems.max(s_d * 16 * d_rows);
                }
            }
        }
        let splitk_scratch = stream
            .alloc_zeros::<f32>(max_scratch_elems)
            .map_err(cuda_err)?;
        let prefill_xr_f16 = stream.alloc_zeros::<u16>(1).map_err(cuda_err)?;
        let prefill_xr_i8 = stream.alloc_zeros::<i8>(1).map_err(cuda_err)?;
        let prefill_xr_scales = stream.alloc_zeros::<f32>(1).map_err(cuda_err)?;
        let moe_group_experts = stream.alloc_zeros::<i32>(MOE_MAX_ASSIGNS).map_err(cuda_err)?;
        let moe_group_offsets = stream
            .alloc_zeros::<i32>(MOE_MAX_ASSIGNS + 1)
            .map_err(cuda_err)?;
        let moe_group_assigns = stream.alloc_zeros::<i32>(MOE_MAX_ASSIGNS).map_err(cuda_err)?;
        let moe_num_groups = stream.alloc_zeros::<i32>(1).map_err(cuda_err)?;
        let b1_fused_counters = stream
            .alloc_zeros::<u32>(3 * B1_FUSED_COUNTERS)
            .map_err(cuda_err)?;
        let b1_fusion =
            !std::env::var("PALITO_NO_B1_FUSION").is_ok_and(|v| !v.is_empty() && v != "0");

        Ok(Self {
            index,
            layers,
            r1_signs,
            folded_rmsnorm,
            stream,
            sm_count,
            r1_enter_fn,
            r1_exit_fn,
            splitk_swiglu_prep_b1_fn,
            moe_group_fn,
            splitk_reduce_fn,
            splitk_scratch,
            prefill_xr_f16,
            prefill_xr_i8,
            prefill_xr_scales,
            moe_group_experts,
            moe_group_offsets,
            moe_group_assigns,
            moe_num_groups,
            b1_fused_counters,
            b1_fusion,
            last_moe_group: (AtomicU64::new(0), AtomicUsize::new(0)),
            kernels,
        })
    }

    pub fn r1_enter(&self, x: &mut CudaSlice<f32>, cols: usize, tokens: usize) -> Result<()> {
        let Some(r1) = &self.r1_signs else {
            return Ok(());
        };
        let cols_i = cols as i32;
        let mut b = self.stream.launch_builder(&self.r1_enter_fn);
        b.arg(x).arg(r1).arg(&cols_i);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: ((cols / 256) as u32, tokens as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(cuda_err)?;
        Ok(())
    }

    pub fn r1_exit(&self, x: &mut CudaSlice<f32>, cols: usize, tokens: usize) -> Result<()> {
        let Some(r1) = &self.r1_signs else {
            return Ok(());
        };
        let cols_i = cols as i32;
        let mut b = self.stream.launch_builder(&self.r1_exit_fn);
        b.arg(x).arg(r1).arg(&cols_i);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: ((cols / 256) as u32, tokens as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(cuda_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_splitk_reduce(
        &self,
        partials_ptr: u64,
        y0: u64,
        y1: u64,
        y2: u64,
        rows0: i32,
        rows1: i32,
        rows2: i32,
        tokens: usize,
        splits: usize,
    ) -> Result<()> {
        let total_rows = (rows0 + rows1 + rows2) as u32;
        let tokens_i = tokens as i32;
        let splits_i = splits as i32;
        let mut b = self.stream.launch_builder(&self.splitk_reduce_fn);
        b.arg(&partials_ptr)
            .arg(&y0)
            .arg(&y1)
            .arg(&y2)
            .arg(&rows0)
            .arg(&rows1)
            .arg(&rows2)
            .arg(&tokens_i)
            .arg(&splits_i);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (total_rows.div_ceil(128), tokens as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(cuda_err)?;
        Ok(())
    }

    /// Runs 1..=3 HYB Q=5 projections sharing input `x` (and optional `x_up` for SwiGLU)
    /// for `1 <= tokens <= 16`.
    /// Uses deterministic split-K reduction (no `atomicAdd`, no pre-zeroing required).
    #[allow(clippy::too_many_arguments)]
    pub fn run_multi(
        &self,
        matrices: &[(&Plt1GpuTensor, &mut CudaSlice<f32>)],
        x: &CudaSlice<f32>,
        x_up: Option<&CudaSlice<f32>>,
        tokens: usize,
        _zero_next: &[(&mut CudaSlice<f32>, usize)],
        _zero_self: bool,
    ) -> Result<()> {
        let x_ptr = x.device_ptr(&self.stream).0;
        let x_up_ptr = x_up.map_or(0u64, |u| u.device_ptr(&self.stream).0);
        let input = if x_up.is_some() {
            MultiInput::SwiGlu(x_ptr, x_up_ptr)
        } else {
            MultiInput::Plain(x_ptr)
        };
        let launched = self.launch_multi(matrices, input, tokens)?;
        if launched.splits > 1 {
            self.reduce_multi(&launched, tokens)?;
        }
        Ok(())
    }

    fn reduce_multi(&self, launched: &MultiLaunch, tokens: usize) -> Result<()> {
        self.launch_splitk_reduce(
            launched.partials_ptr,
            launched.ys[0],
            launched.ys[1],
            launched.ys[2],
            launched.rows[0],
            launched.rows[1],
            launched.rows[2],
            tokens,
            launched.splits,
        )
    }

    /// Launches the small-batch projection kernel for 1..=3 matrices and returns where its
    /// split-K partials are, without reducing them.
    fn launch_multi(
        &self,
        matrices: &[(&Plt1GpuTensor, &mut CudaSlice<f32>)],
        input: MultiInput,
        tokens: usize,
    ) -> Result<MultiLaunch> {
        let (x_ptr, x_up_ptr) = match input {
            MultiInput::Plain(x) | MultiInput::Prepacked(x) => (x, 0u64),
            MultiInput::SwiGlu(x, up) => (x, up),
        };
        let prepacked = matches!(input, MultiInput::Prepacked(_));
        let first = matrices[0].0;
        let skip_in = (first.desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
        let skip_out = (first.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
        let kset = &self.kernels[&(first.desc.pair_bits, skip_in, skip_out)];

        let cols = first.desc.cols as usize;
        let mut tiles = [0u64; 3];
        let mut luts = [0u64; 3];
        let mut col_signs = [0u64; 3];
        let mut row_signs = [0u64; 3];
        let mut ys = [0u64; 3];
        let mut scales = [0.0f32; 3];
        let mut rows_arr = [0i32; 3];
        let mut rbs = [0usize; 3];
        let mut total_rb = 0usize;

        for (i, (t, y)) in matrices.iter().enumerate() {
            let r = t.desc.rows as usize;
            let y_ptr = y.device_ptr(&self.stream).0;
            tiles[i] = t.tiles.device_ptr(&self.stream).0;
            luts[i] = t.lut.device_ptr(&self.stream).0;
            let s_ptr = t.signs.device_ptr(&self.stream).0;
            row_signs[i] = s_ptr;
            col_signs[i] = s_ptr + (r * std::mem::size_of::<f32>()) as u64;
            ys[i] = y_ptr;
            scales[i] = t.desc.scale;
            rows_arr[i] = r as i32;
            rbs[i] = r / 256;
            total_rb += rbs[i];
        }

        let rb0 = rbs[0] as i32;
        let rb1 = if matrices.len() >= 2 {
            rbs[1] as i32
        } else {
            total_rb as i32
        };
        let total_chunks = cols / 256;
        // Target 3-block/SM full occupancy (510 blocks on RTX 5090's 170 SMs).
        let splits = (510usize / total_rb).clamp(1, total_chunks);
        let cps = total_chunks.div_ceil(splits);
        let splits = total_chunks.div_ceil(cps);

        let partials_ptr = if splits > 1 {
            self.splitk_scratch.device_ptr(&self.stream).0
        } else {
            0u64
        };
        let (cols_i, tokens_i, cps_i) = (cols as i32, tokens as i32, cps as i32);

        if tokens == 1 && !prepacked {
            let func = if x_up_ptr != 0 {
                &kset.b1_swiglu
            } else {
                &kset.b1_plain
            };
            let mut b = self.stream.launch_builder(func);
            for g in [&tiles, &luts, &col_signs, &row_signs, &ys] {
                b.arg(&g[0]).arg(&g[1]).arg(&g[2]);
            }
            b.arg(&scales[0]).arg(&scales[1]).arg(&scales[2]);
            b.arg(&rows_arr[0]).arg(&rows_arr[1]).arg(&rows_arr[2]);
            b.arg(&rb0).arg(&rb1).arg(&x_ptr).arg(&x_up_ptr);
            b.arg(&cols_i).arg(&cps_i).arg(&partials_ptr);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (total_rb as u32, splits as u32, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        } else {
            let func = match (tokens <= 8, input) {
                (true, MultiInput::Plain(_)) => &kset.k8_plain,
                (true, MultiInput::SwiGlu(..)) => &kset.k8_swiglu,
                (true, MultiInput::Prepacked(_)) => &kset.k8_prepacked,
                (false, MultiInput::Plain(_)) => &kset.k16_plain,
                (false, MultiInput::SwiGlu(..)) => &kset.k16_swiglu,
                (false, MultiInput::Prepacked(_)) => &kset.k16_prepacked,
            };
            let zs = [0u64; 3];
            let ns = [0i32; 3];
            let mut b = self.stream.launch_builder(func);
            for g in [&tiles, &luts, &col_signs, &row_signs, &ys] {
                b.arg(&g[0]).arg(&g[1]).arg(&g[2]);
            }
            b.arg(&scales[0]).arg(&scales[1]).arg(&scales[2]);
            b.arg(&rows_arr[0]).arg(&rows_arr[1]).arg(&rows_arr[2]);
            b.arg(&rb0).arg(&rb1).arg(&x_ptr).arg(&x_up_ptr);
            b.arg(&zs[0]).arg(&zs[1]).arg(&zs[2]);
            b.arg(&ns[0]).arg(&ns[1]).arg(&ns[2]);
            b.arg(&cols_i).arg(&tokens_i).arg(&cps_i).arg(&partials_ptr);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (total_rb as u32, splits as u32, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }
        Ok(MultiLaunch {
            partials_ptr,
            splits,
            ys,
            rows: rows_arr,
        })
    }

    /// Dense SwiGLU MLP for `2 <= tokens <= 16`. Gate+Up split-K partials are reduced once by
    /// `hyb_splitk_swiglu_prep_b1`, which also applies SwiGLU, the Down input rotation and the
    /// f16x2 packing, so the Down row-blocks no longer each recompute them. Same arithmetic, in
    /// the same order, as `run_multi` followed by `run_multi` with SwiGLU.
    #[allow(clippy::too_many_arguments)]
    pub fn run_dense_mlp_multi(
        &self,
        gate: &Plt1GpuTensor,
        up: &Plt1GpuTensor,
        down: &Plt1GpuTensor,
        x: &CudaSlice<f32>,
        y_gate: &mut CudaSlice<f32>,
        y_up: &mut CudaSlice<f32>,
        y_down: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<()> {
        let d_cols = down.desc.cols as usize;
        let fused = tokens >= 2
            && gate.desc.rows == up.desc.rows
            && gate.desc.rows as usize == d_cols
            && gate.desc.pair_bits == up.desc.pair_bits
            && gate.desc.flags == up.desc.flags
            && std::env::var_os("PALITO_NO_MLP_PREP").is_none();
        if !fused {
            self.run_multi(&[(gate, y_gate), (up, y_up)], x, None, tokens, &[], false)?;
            return self.run_multi(&[(down, y_down)], y_gate, Some(y_up), tokens, &[], false);
        }
        let x_ptr = x.device_ptr(&self.stream).0;
        let gu = self.launch_multi(&[(gate, y_gate), (up, y_up)], MultiInput::Plain(x_ptr), tokens)?;
        if gu.splits <= 1 {
            // Unsplit Gate+Up already wrote its outputs; there are no partials to prepack.
            return self.run_multi(&[(down, y_down)], y_gate, Some(y_up), tokens, &[], false);
        }
        let d_rows = down.desc.rows as usize;
        let d_skip_in = i32::from((down.desc.flags & tensor_flags::SKIP_IN_RHT) != 0);
        let d_col_signs =
            down.signs.device_ptr(&self.stream).0 + (d_rows * std::mem::size_of::<f32>()) as u64;
        // The prepacked [tokens][d_cols / 2] f16x2 input overwrites the Gate output buffer.
        let xr_h2 = gu.ys[0];
        let (d_cols_i, tokens_i, splits_i) = (d_cols as i32, tokens as i32, gu.splits as i32);
        let mut pb = self.stream.launch_builder(&self.splitk_swiglu_prep_b1_fn);
        pb.arg(&gu.partials_ptr)
            .arg(&d_col_signs)
            .arg(&xr_h2)
            .arg(&d_cols_i)
            .arg(&tokens_i)
            .arg(&splits_i)
            .arg(&d_skip_in);
        unsafe {
            pb.launch(LaunchConfig {
                grid_dim: ((d_cols / 256) as u32, tokens as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(cuda_err)?;
        let d = self.launch_multi(&[(down, y_down)], MultiInput::Prepacked(xr_h2), tokens)?;
        if d.splits > 1 {
            self.reduce_multi(&d, tokens)?;
        }
        Ok(())
    }

    /// Runs dense B=1 `Gate + Up` + `SwiGLU + Down RHT + f16x2` + `Down` + `splitk_reduce`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_dense_mlp_b1(
        &self,
        gate: &Plt1GpuTensor,
        up: &Plt1GpuTensor,
        down: &Plt1GpuTensor,
        x: &CudaSlice<f32>,
        xr_or_gate: &mut CudaSlice<f32>,
        y_up: &mut CudaSlice<f32>,
        y_down: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let gu_skip_in = (gate.desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
        let gu_skip_out = (gate.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
        let gu_kset = &self.kernels[&(gate.desc.pair_bits, gu_skip_in, gu_skip_out)];
        let r0 = gate.desc.rows as usize;
        let r1 = up.desc.rows as usize;
        let gu_cols = gate.desc.cols as usize;
        let rb0 = (r0 / 256) as i32;
        let rb1 = (r1 / 256) as i32;
        let gu_total_rb = r0 / 256 + r1 / 256;
        let gu_total_chunks = gu_cols / 256;
        let gu_splits = (510usize / gu_total_rb).clamp(1, gu_total_chunks);
        let gu_cps = gu_total_chunks.div_ceil(gu_splits);
        let gu_splits = gu_total_chunks.div_ceil(gu_cps);
        if gu_splits <= 1 {
            self.run_multi(&[(gate, xr_or_gate), (up, y_up)], x, None, 1, &[], false)?;
            return self.run_multi(&[(down, y_down)], xr_or_gate, Some(y_up), 1, &[], false);
        }

        let t0 = gate.tiles.device_ptr(&self.stream).0;
        let t1 = up.tiles.device_ptr(&self.stream).0;
        let l0 = gate.lut.device_ptr(&self.stream).0;
        let l1 = up.lut.device_ptr(&self.stream).0;
        let s0_ptr = gate.signs.device_ptr(&self.stream).0;
        let s1_ptr = up.signs.device_ptr(&self.stream).0;
        let c0_ptr = s0_ptr + (r0 * std::mem::size_of::<f32>()) as u64;
        let c1_ptr = s1_ptr + (r1 * std::mem::size_of::<f32>()) as u64;
        let y0 = xr_or_gate.device_ptr(&self.stream).0;
        let y1 = y_up.device_ptr(&self.stream).0;
        let zero_u64 = 0u64;
        let zero_f = 0.0f32;
        let zero_i = 0i32;
        let r0_i = r0 as i32;
        let r1_i = r1 as i32;
        let x_ptr = x.device_ptr(&self.stream).0;
        let gu_cols_i = gu_cols as i32;
        let gu_cps_i = gu_cps as i32;
        let partials_ptr = self.splitk_scratch.device_ptr(&self.stream).0;
        {
            let mut b = self.stream.launch_builder(&gu_kset.b1_plain);
            b.arg(&t0)
                .arg(&t1)
                .arg(&zero_u64)
                .arg(&l0)
                .arg(&l1)
                .arg(&zero_u64)
                .arg(&c0_ptr)
                .arg(&c1_ptr)
                .arg(&zero_u64)
                .arg(&s0_ptr)
                .arg(&s1_ptr)
                .arg(&zero_u64)
                .arg(&y0)
                .arg(&y1)
                .arg(&zero_u64)
                .arg(&gate.desc.scale)
                .arg(&up.desc.scale)
                .arg(&zero_f)
                .arg(&r0_i)
                .arg(&r1_i)
                .arg(&zero_i)
                .arg(&rb0)
                .arg(&rb1)
                .arg(&x_ptr)
                .arg(&zero_u64)
                .arg(&gu_cols_i)
                .arg(&gu_cps_i)
                .arg(&partials_ptr);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (gu_total_rb as u32, gu_splits as u32, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        let d_rows = down.desc.rows as usize;
        let d_cols = down.desc.cols as usize;
        let d_skip_in = (down.desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
        let d_skip_out = (down.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
        let d_col_signs =
            down.signs.device_ptr(&self.stream).0 + (d_rows * std::mem::size_of::<f32>()) as u64;
        let d_cols_i = d_cols as i32;
        let one_i = 1i32;
        let gu_splits_i = gu_splits as i32;
        let d_skip_in_i = i32::from(d_skip_in);
        {
            let mut pb = self.stream.launch_builder(&self.splitk_swiglu_prep_b1_fn);
            pb.arg(&partials_ptr)
                .arg(&d_col_signs)
                .arg(&y0)
                .arg(&d_cols_i)
                .arg(&one_i)
                .arg(&gu_splits_i)
                .arg(&d_skip_in_i);
            unsafe {
                pb.launch(LaunchConfig {
                    grid_dim: ((d_cols / 256) as u32, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        let d_kset = &self.kernels[&(down.desc.pair_bits, d_skip_in, d_skip_out)];
        let d_total_rb = d_rows / 256;
        let d_total_chunks = d_cols / 256;
        let d_splits = (510usize / d_total_rb).clamp(1, d_total_chunks);
        let d_cps = d_total_chunks.div_ceil(d_splits);
        let d_splits = d_total_chunks.div_ceil(d_cps);
        let dt0 = down.tiles.device_ptr(&self.stream).0;
        let dl0 = down.lut.device_ptr(&self.stream).0;
        let dr0 = down.signs.device_ptr(&self.stream).0;
        let dy0 = y_down.device_ptr(&self.stream).0;
        let d_rows_i = d_rows as i32;
        let d_cps_i = d_cps as i32;
        let d_partials_ptr = if d_splits > 1 { partials_ptr } else { 0u64 };
        {
            let mut db = self.stream.launch_builder(&d_kset.b1_prepacked);
            db.arg(&dt0)
                .arg(&dl0)
                .arg(&dr0)
                .arg(&dy0)
                .arg(&down.desc.scale)
                .arg(&d_rows_i)
                .arg(&y0)
                .arg(&d_cols_i)
                .arg(&d_cps_i)
                .arg(&d_partials_ptr);
            unsafe {
                db.launch(LaunchConfig {
                    grid_dim: (d_total_rb as u32, d_splits as u32, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }
        if d_splits > 1 {
            self.launch_splitk_reduce(d_partials_ptr, dy0, 0, 0, d_rows_i, 0, 0, 1, d_splits)?;
        }
        Ok(())
    }

    /// Launches B=1 QKV projection (`hyb_b1_multi`) and returns `Some((partials_ptr, splits))`
    /// without launching `hyb_splitk_reduce_multi` when `splits > 1`, so the caller can fuse
    /// the split-K reduction into `rotary_splitk_factored_cache_kv_decode` / `qkv_splitk_head_norm_rope_cache_decode`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_qkv_b1_partials(
        &self,
        q: &Plt1GpuTensor,
        k: &Plt1GpuTensor,
        v: &Plt1GpuTensor,
        yq: &mut CudaSlice<f32>,
        yk: &mut CudaSlice<f32>,
        yv: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
    ) -> Result<Option<(u64, i32)>> {
        let skip_in = (q.desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
        let skip_out = (q.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
        let kset = &self.kernels[&(q.desc.pair_bits, skip_in, skip_out)];

        let cols = q.desc.cols as usize;
        let mut tiles = [0u64; 3];
        let mut luts = [0u64; 3];
        let mut col_signs = [0u64; 3];
        let mut row_signs = [0u64; 3];
        let ys = [
            yq.device_ptr(&self.stream).0,
            yk.device_ptr(&self.stream).0,
            yv.device_ptr(&self.stream).0,
        ];
        let mut scales = [0.0f32; 3];
        let mut rows_arr = [0i32; 3];
        let mut rbs = [0usize; 3];
        let mut total_rb = 0usize;

        for (i, t) in [q, k, v].iter().enumerate() {
            let r = t.desc.rows as usize;
            tiles[i] = t.tiles.device_ptr(&self.stream).0;
            luts[i] = t.lut.device_ptr(&self.stream).0;
            let s_ptr = t.signs.device_ptr(&self.stream).0;
            row_signs[i] = s_ptr;
            col_signs[i] = s_ptr + (r * std::mem::size_of::<f32>()) as u64;
            scales[i] = t.desc.scale;
            rows_arr[i] = r as i32;
            rbs[i] = r / 256;
            total_rb += rbs[i];
        }

        let rb0 = rbs[0] as i32;
        let rb1 = rbs[1] as i32;
        let total_chunks = cols / 256;
        let splits = (510usize / total_rb).clamp(1, total_chunks);
        let cps = total_chunks.div_ceil(splits);
        let splits = total_chunks.div_ceil(cps);

        let x_ptr = x.device_ptr(&self.stream).0;
        let x_up_ptr = 0u64;
        let partials_ptr = if splits > 1 {
            self.splitk_scratch.device_ptr(&self.stream).0
        } else {
            0u64
        };
        let (cols_i, cps_i) = (cols as i32, cps as i32);
        let mut b = self.stream.launch_builder(&kset.b1_plain);
        for g in [&tiles, &luts, &col_signs, &row_signs, &ys] {
            b.arg(&g[0]).arg(&g[1]).arg(&g[2]);
        }
        b.arg(&scales[0]).arg(&scales[1]).arg(&scales[2]);
        b.arg(&rows_arr[0]).arg(&rows_arr[1]).arg(&rows_arr[2]);
        b.arg(&rb0).arg(&rb1).arg(&x_ptr).arg(&x_up_ptr);
        b.arg(&cols_i).arg(&cps_i).arg(&partials_ptr);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (total_rb as u32, splits as u32, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(cuda_err)?;
        if splits > 1 {
            Ok(Some((partials_ptr, splits as i32)))
        } else {
            Ok(None)
        }
    }

    ///Device pointer to `o`'s column sign vector (`signs[rows..rows+cols]`) and `SKIP_IN_RHT` flag.
    pub fn o_col_signs_ptr_and_skip(&self, o: &Plt1GpuTensor) -> (u64, i32) {
        let r = o.desc.rows as usize;
        let ptr = o.signs.device_ptr(&self.stream).0 + (r * std::mem::size_of::<f32>()) as u64;
        let skip = i32::from((o.desc.flags & tensor_flags::SKIP_IN_RHT) != 0);
        (ptr, skip)
    }

    /// Runs B=1 `O` projection using prepacked `f16x2` rotated input produced by
    /// `attention_combine_rows_o_prep_decode` (`0` redundant FWHT across `O` row-blocks!).
    pub fn run_o_b1_prepacked(
        &self,
        o: &Plt1GpuTensor,
        y_out: &mut CudaSlice<f32>,
        xr_h2: &CudaSlice<f32>,
    ) -> Result<()> {
        let y_ptr = y_out.device_ptr(&self.stream).0;
        if self.launch_o_b1_fused(o, y_ptr, xr_h2, UnitNormSink::default())? {
            return Ok(());
        }
        let skip_in = (o.desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
        let skip_out = (o.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
        let kset = &self.kernels[&(o.desc.pair_bits, skip_in, skip_out)];
        let rows = o.desc.rows as usize;
        let cols = o.desc.cols as usize;
        let total_rb = rows / 256;
        let total_chunks = cols / 256;
        let splits = (510usize / total_rb).clamp(1, total_chunks);
        let cps = total_chunks.div_ceil(splits);
        let splits = total_chunks.div_ceil(cps);

        let t0 = o.tiles.device_ptr(&self.stream).0;
        let l0 = o.lut.device_ptr(&self.stream).0;
        let r0 = o.signs.device_ptr(&self.stream).0;
        let dy0 = y_out.device_ptr(&self.stream).0;
        let xr_ptr = xr_h2.device_ptr(&self.stream).0;
        let partials_ptr = if splits > 1 {
            self.splitk_scratch.device_ptr(&self.stream).0
        } else {
            0u64
        };
        let (rows_i, cols_i, cps_i) = (rows as i32, cols as i32, cps as i32);
        {
            let mut db = self.stream.launch_builder(&kset.b1_prepacked);
            db.arg(&t0)
                .arg(&l0)
                .arg(&r0)
                .arg(&dy0)
                .arg(&o.desc.scale)
                .arg(&rows_i)
                .arg(&xr_ptr)
                .arg(&cols_i)
                .arg(&cps_i)
                .arg(&partials_ptr);
            unsafe {
                db.launch(LaunchConfig {
                    grid_dim: (total_rb as u32, splits as u32, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }
        if splits > 1 {
            self.launch_splitk_reduce(partials_ptr, dy0, 0, 0, rows_i, 0, 0, 1, splits)?;
        }
        Ok(())
    }

    /// Runs MoE B=1 `Gate + Up` + `SwiGLU + Down RHT + f16x2` + `MoE Down` (3 CTAs/SM) + `splitk_reduce`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_mlp_b1(
        &self,
        gate: &Plt1GpuTensor,
        up: &Plt1GpuTensor,
        down: &Plt1GpuTensor,
        x: &CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        xr_or_gate: &mut CudaSlice<f32>,
        y_up: &mut CudaSlice<f32>,
        y_down: &mut CudaSlice<f32>,
        used: usize,
    ) -> Result<()> {
        let x_ptr = x.device_ptr(&self.stream).0;
        let y_ptr = y_down.device_ptr(&self.stream).0;
        let sink = UnitNormSink::default();
        if self.launch_moe_b1_fused(gate, up, down, x_ptr, ids, xr_or_gate, y_ptr, sink, used)? {
            return Ok(());
        }
        let gu_skip_in = (gate.desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
        let gu_skip_out = (gate.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
        let gu_kset = &self.kernels[&(gate.desc.pair_bits, gu_skip_in, gu_skip_out)];
        let r0 = gate.desc.rows as usize;
        let r1 = up.desc.rows as usize;
        let gu_cols = gate.desc.cols as usize;
        let rb0 = (r0 / 256) as i32;
        let gu_total_rb = r0 / 256 + r1 / 256;
        let gu_total_chunks = gu_cols / 256;
        let gu_splits = (510usize / (gu_total_rb * used).max(1)).clamp(1, gu_total_chunks);
        let gu_cps = gu_total_chunks.div_ceil(gu_splits);
        let gu_splits = gu_total_chunks.div_ceil(gu_cps);
        if gu_splits <= 1 {
            self.run_moe_gate_up(gate, up, x, ids, xr_or_gate, y_up, 1, used)?;
            return self.run_moe_down(down, xr_or_gate, y_up, ids, y_down, 1, used);
        }

        let ids_ptr = ids.device_ptr(&self.stream).0;
        let y0 = xr_or_gate.device_ptr(&self.stream).0;
        let y1 = y_up.device_ptr(&self.stream).0;
        let partials_ptr = self.splitk_scratch.device_ptr(&self.stream).0;
        let t0 = gate.tiles.device_ptr(&self.stream).0;
        let t1 = up.tiles.device_ptr(&self.stream).0;
        let l0 = gate.lut.device_ptr(&self.stream).0;
        let l1 = up.lut.device_ptr(&self.stream).0;
        let sc0 = gate
            .scales
            .as_ref()
            .ok_or_else(|| Error::Invalid("MoE gate missing .scales".into()))?
            .device_ptr(&self.stream)
            .0;
        let sc1 = up
            .scales
            .as_ref()
            .ok_or_else(|| Error::Invalid("MoE up missing .scales".into()))?
            .device_ptr(&self.stream)
            .0;
        let s0 = gate.signs.device_ptr(&self.stream).0;
        let s1 = up.signs.device_ptr(&self.stream).0;
        let c0 = s0 + (r0 * std::mem::size_of::<f32>()) as u64;
        let c1 = s1 + (r1 * std::mem::size_of::<f32>()) as u64;
        let x_ptr = x.device_ptr(&self.stream).0;
        let (rows0_i, rows1_i, gu_cols_i, used_i, gu_cps_i, gu_splits_i) = (
            r0 as i32,
            r1 as i32,
            gu_cols as i32,
            used as i32,
            gu_cps as i32,
            gu_splits as i32,
        );
        {
            let mut b = self.stream.launch_builder(&gu_kset.moe_b1_plain);
            b.arg(&t0)
                .arg(&t1)
                .arg(&l0)
                .arg(&l1)
                .arg(&sc0)
                .arg(&sc1)
                .arg(&c0)
                .arg(&c1)
                .arg(&s0)
                .arg(&s1)
                .arg(&y0)
                .arg(&y1)
                .arg(&rows0_i)
                .arg(&rows1_i)
                .arg(&rb0)
                .arg(&x_ptr)
                .arg(&ids_ptr)
                .arg(&gu_cols_i)
                .arg(&used_i)
                .arg(&gu_cps_i)
                .arg(&gu_splits_i)
                .arg(&partials_ptr);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (gu_total_rb as u32, used as u32, gu_splits as u32),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        let d_rows = down.desc.rows as usize;
        let d_cols = down.desc.cols as usize;
        let d_skip_in = (down.desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
        let d_skip_out = (down.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
        let d_col_signs =
            down.signs.device_ptr(&self.stream).0 + (d_rows * std::mem::size_of::<f32>()) as u64;
        let d_cols_i = d_cols as i32;
        let d_skip_in_i = i32::from(d_skip_in);
        {
            let mut pb = self.stream.launch_builder(&self.splitk_swiglu_prep_b1_fn);
            pb.arg(&partials_ptr)
                .arg(&d_col_signs)
                .arg(&y0)
                .arg(&d_cols_i)
                .arg(&used_i)
                .arg(&gu_splits_i)
                .arg(&d_skip_in_i);
            unsafe {
                pb.launch(LaunchConfig {
                    grid_dim: ((d_cols / 256) as u32, used as u32, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        let d_kset = &self.kernels[&(down.desc.pair_bits, d_skip_in, d_skip_out)];
        let d_total_rb = d_rows / 256;
        let d_total_chunks = d_cols / 256;
        let d_splits = (510usize / (d_total_rb * used).max(1)).clamp(1, d_total_chunks);
        let d_cps = d_total_chunks.div_ceil(d_splits);
        let d_splits = d_total_chunks.div_ceil(d_cps);
        let dt0 = down.tiles.device_ptr(&self.stream).0;
        let dl0 = down.lut.device_ptr(&self.stream).0;
        let dsc0 = down
            .scales
            .as_ref()
            .ok_or_else(|| Error::Invalid("MoE down missing .scales".into()))?
            .device_ptr(&self.stream)
            .0;
        let dr0 = down.signs.device_ptr(&self.stream).0;
        let dy0 = y_down.device_ptr(&self.stream).0;
        let d_rows_i = d_rows as i32;
        let d_cps_i = d_cps as i32;
        let d_splits_i = d_splits as i32;
        let d_partials_ptr = if d_splits > 1 { partials_ptr } else { 0u64 };
        {
            let mut db = self.stream.launch_builder(&d_kset.moe_b1_prepacked);
            db.arg(&dt0)
                .arg(&dl0)
                .arg(&dsc0)
                .arg(&dr0)
                .arg(&dy0)
                .arg(&d_rows_i)
                .arg(&y0)
                .arg(&ids_ptr)
                .arg(&d_cols_i)
                .arg(&used_i)
                .arg(&d_cps_i)
                .arg(&d_splits_i)
                .arg(&d_partials_ptr);
            unsafe {
                db.launch(LaunchConfig {
                    grid_dim: (d_total_rb as u32, used as u32, d_splits as u32),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }
        if d_splits > 1 {
            self.launch_splitk_reduce(d_partials_ptr, dy0, 0, 0, d_rows_i, 0, 0, used, d_splits)?;
        }
        Ok(())
    }

    fn b1_fused_counters_ptr(&self, region: usize) -> u64 {
        self.b1_fused_counters.device_ptr(&self.stream).0
            + (region * B1_FUSED_COUNTERS * std::mem::size_of::<u32>()) as u64
    }

    /// `O` projection and its split-K reduction in one launch, writing `y_ptr` or, with a sink,
    /// the residual stream and its unit norm. Returns false (nothing launched) if unsupported.
    fn launch_o_b1_fused(
        &self,
        o: &Plt1GpuTensor,
        y_ptr: u64,
        xr_h2: &CudaSlice<f32>,
        sink: UnitNormSink,
    ) -> Result<bool> {
        let (rows, cols) = (o.desc.rows as usize, o.desc.cols as usize);
        let total_rb = rows / 256;
        let (splits, cps) = b1_splits(total_rb, cols / 256);
        if !self.b1_fusion
            || splits <= 1
            || total_rb >= B1_FUSED_COUNTERS
            || (sink.x != 0 && rows > B1_FUSED_NORM_MAX_WIDTH)
        {
            return Ok(false);
        }
        let skip_in = (o.desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
        let skip_out = (o.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
        let kset = &self.kernels[&(o.desc.pair_bits, skip_in, skip_out)];
        let partials_ptr = self.splitk_scratch.device_ptr(&self.stream).0;
        let counters_ptr = self.b1_fused_counters_ptr(0);
        let (rows_i, cols_i, cps_i) = (rows as i32, cols as i32, cps as i32);
        let mut b = self.stream.launch_builder(&kset.b1_fused.prepacked);
        b.arg(&o.tiles)
            .arg(&o.lut)
            .arg(&o.signs)
            .arg(&y_ptr)
            .arg(&o.desc.scale)
            .arg(&rows_i)
            .arg(xr_h2)
            .arg(&cols_i)
            .arg(&cps_i)
            .arg(&partials_ptr)
            .arg(&counters_ptr)
            .arg(&sink.x)
            .arg(&sink.norm_out)
            .arg(&sink.epsilon);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (total_rb as u32, splits as u32, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(cuda_err)?;
        Ok(true)
    }

    /// MoE B=1 MLP in two launches: `Gate + Up + SwiGLU prep`, then `Down + split-K reduction`,
    /// writing `y_ptr` or, with a sink, the weighted expert sum into the residual stream and its
    /// unit norm. Returns false (nothing launched) if unsupported.
    #[allow(clippy::too_many_arguments)]
    fn launch_moe_b1_fused(
        &self,
        gate: &Plt1GpuTensor,
        up: &Plt1GpuTensor,
        down: &Plt1GpuTensor,
        x_ptr: u64,
        ids: &CudaSlice<i32>,
        xr_h2: &mut CudaSlice<f32>,
        y_ptr: u64,
        sink: UnitNormSink,
        used: usize,
    ) -> Result<bool> {
        let shape = |t: &Plt1GpuTensor| (t.desc.rows as usize, t.desc.cols as usize);
        let Some(plan) = plan_moe_b1(shape(gate), shape(up), shape(down), used) else {
            return Ok(false);
        };
        let (d_rows, d_ff) = shape(down);
        if !self.b1_fusion || (sink.x != 0 && d_rows > B1_FUSED_NORM_MAX_WIDTH) {
            return Ok(false);
        }
        let flag = |t: &Plt1GpuTensor, f| (t.desc.flags & f) != 0;
        let kset = |t: &Plt1GpuTensor| {
            &self.kernels[&(
                t.desc.pair_bits,
                flag(t, tensor_flags::SKIP_IN_RHT),
                flag(t, tensor_flags::SKIP_OUT_RHT),
            )]
        };
        let scales = |t: &Plt1GpuTensor| {
            t.scales
                .as_ref()
                .map(|s| s.device_ptr(&self.stream).0)
                .ok_or_else(|| Error::Invalid(format!("MoE tensor {} missing .scales", t.desc.name)))
        };
        // `signs` holds the row signs, then the column signs.
        let signs = |t: &Plt1GpuTensor| {
            let rows_ptr = t.signs.device_ptr(&self.stream).0;
            (rows_ptr, rows_ptr + u64::from(t.desc.rows) * std::mem::size_of::<f32>() as u64)
        };
        let (gate_scales, up_scales, down_scales) = (scales(gate)?, scales(up)?, scales(down)?);
        let ((gate_rs, gate_cs), (up_rs, up_cs)) = (signs(gate), signs(up));
        let (down_rs, down_cs) = signs(down);
        let partials_ptr = self.splitk_scratch.device_ptr(&self.stream).0;
        let xr_ptr = xr_h2.device_ptr(&self.stream).0;
        let (d_ff_i, used_i) = (d_ff as i32, used as i32);
        {
            let (splits, cps) = plan.gate_up_splits;
            let (cols_i, cps_i, splits_i) = (gate.desc.cols as i32, cps as i32, splits as i32);
            let skip_down_rht = i32::from(flag(down, tensor_flags::SKIP_IN_RHT));
            let counters_ptr = self.b1_fused_counters_ptr(1);
            let mut b = self
                .stream
                .launch_builder(&kset(gate).b1_fused.moe_gate_up_prep);
            b.arg(&gate.tiles).arg(&up.tiles);
            b.arg(&gate.lut).arg(&up.lut);
            b.arg(&gate_scales).arg(&up_scales);
            b.arg(&gate_cs).arg(&up_cs);
            b.arg(&gate_rs).arg(&up_rs);
            b.arg(&d_ff_i)
                .arg(&x_ptr)
                .arg(ids)
                .arg(&cols_i)
                .arg(&used_i)
                .arg(&cps_i)
                .arg(&splits_i)
                .arg(&partials_ptr)
                .arg(&down_cs)
                .arg(&xr_ptr)
                .arg(&skip_down_rht)
                .arg(&counters_ptr);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: ((2 * d_ff / 256) as u32, used as u32, splits as u32),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }
        let (splits, cps) = plan.down_splits;
        let (rows_i, cps_i, splits_i) = (d_rows as i32, cps as i32, splits as i32);
        let counters_ptr = self.b1_fused_counters_ptr(2);
        let mut b = self.stream.launch_builder(&kset(down).b1_fused.moe_prepacked);
        b.arg(&down.tiles)
            .arg(&down.lut)
            .arg(&down_scales)
            .arg(&down_rs)
            .arg(&y_ptr)
            .arg(&rows_i)
            .arg(&xr_ptr)
            .arg(ids)
            .arg(&d_ff_i)
            .arg(&used_i)
            .arg(&cps_i)
            .arg(&splits_i)
            .arg(&partials_ptr)
            .arg(&counters_ptr)
            .arg(&sink.x)
            .arg(&sink.weights)
            .arg(&sink.norm_out)
            .arg(&sink.epsilon);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: ((d_rows / 256) as u32, used as u32, splits as u32),
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(cuda_err)?;
        Ok(true)
    }

    /// [`Self::run_o_b1_prepacked`] fused with `residual_unit_norm`: adds the projection to `x`
    /// and writes the unit-normalized stream to `norm_out`, one launch instead of three.
    /// Returns false, having launched nothing, when the caller must use the separate kernels.
    pub fn run_o_b1_prepacked_norm(
        &self,
        o: &Plt1GpuTensor,
        xr_h2: &CudaSlice<f32>,
        x: &mut CudaSlice<f32>,
        norm_out: &mut CudaSlice<f32>,
        epsilon: f32,
    ) -> Result<bool> {
        let sink = UnitNormSink {
            x: x.device_ptr(&self.stream).0,
            weights: 0,
            norm_out: norm_out.device_ptr(&self.stream).0,
            epsilon,
        };
        self.launch_o_b1_fused(o, 0, xr_h2, sink)
    }

    /// [`Self::run_moe_mlp_b1`] fused with `combine_unit_norm`: adds the `weights`-weighted
    /// expert outputs to `x` and overwrites `normalized` (the MLP input) with the next layer's
    /// unit-normalized input, two launches instead of five.
    /// Returns false, having launched nothing, when the caller must use the separate kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_mlp_b1_norm(
        &self,
        layer: &Plt1Layer,
        normalized: &mut CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        weights: &CudaSlice<f32>,
        xr_h2: &mut CudaSlice<f32>,
        x: &mut CudaSlice<f32>,
        used: usize,
        epsilon: f32,
    ) -> Result<bool> {
        let normalized_ptr = normalized.device_ptr(&self.stream).0;
        let sink = UnitNormSink {
            x: x.device_ptr(&self.stream).0,
            weights: weights.device_ptr(&self.stream).0,
            norm_out: normalized_ptr,
            epsilon,
        };
        let Plt1Layer { gate, up, down, .. } = layer;
        self.launch_moe_b1_fused(gate, up, down, normalized_ptr, ids, xr_h2, 0, sink, used)
    }

    fn group_moe_assignments(&self, ids: &CudaSlice<i32>, total_assigns: usize) -> Result<()> {
        if total_assigns > MOE_MAX_ASSIGNS {
            return Err(Error::Invalid(format!(
                "MoE assignments {total_assigns} exceeds max {MOE_MAX_ASSIGNS}"
            )));
        }
        let ids_ptr = ids.device_ptr(&self.stream).0;
        let ge_ptr = self.moe_group_experts.device_ptr(&self.stream).0;
        let go_ptr = self.moe_group_offsets.device_ptr(&self.stream).0;
        let ga_ptr = self.moe_group_assigns.device_ptr(&self.stream).0;
        let ng_ptr = self.moe_num_groups.device_ptr(&self.stream).0;
        let total_i = total_assigns as i32;
        let mut b = self.stream.launch_builder(&self.moe_group_fn);
        b.arg(&ids_ptr)
            .arg(&total_i)
            .arg(&ge_ptr)
            .arg(&go_ptr)
            .arg(&ga_ptr)
            .arg(&ng_ptr);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(cuda_err)?;
        Ok(())
    }

    /// Runs fused MoE Gate + Up HYB Q=5 projections for `tokens * used` active expert assignments.
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_gate_up(
        &self,
        gate: &Plt1GpuTensor,
        up: &Plt1GpuTensor,
        x: &CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        y_gate: &mut CudaSlice<f32>,
        y_up: &mut CudaSlice<f32>,
        tokens: usize,
        used: usize,
    ) -> Result<()> {
        let total_assigns = tokens * used;
        let ids_ptr = ids.device_ptr(&self.stream).0;
        if tokens > 1 {
            self.group_moe_assignments(ids, total_assigns)?;
            self.last_moe_group.0.store(ids_ptr, Ordering::Relaxed);
            self.last_moe_group
                .1
                .store(total_assigns, Ordering::Relaxed);
        }

        let skip_in = (gate.desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
        let skip_out = (gate.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
        let kset = &self.kernels[&(gate.desc.pair_bits, skip_in, skip_out)];
        let r0 = gate.desc.rows as usize;
        let r1 = up.desc.rows as usize;
        let cols = gate.desc.cols as usize;
        let rb0 = (r0 / 256) as i32;
        let total_rb = r0 / 256 + r1 / 256;
        let total_chunks = cols / 256;
        // Keep split count independent of `tokens` so single-token decode (B=1) and
        // batched speculative verification (B=2..16) have identical FP32 accumulation order.
        let splits = (510usize / (total_rb * used).max(1)).clamp(1, total_chunks);
        let cps = total_chunks.div_ceil(splits);
        let splits = total_chunks.div_ceil(cps);

        let y0 = y_gate.device_ptr(&self.stream).0;
        let y1 = y_up.device_ptr(&self.stream).0;
        let partials_ptr = if splits > 1 {
            self.splitk_scratch.device_ptr(&self.stream).0
        } else {
            0u64
        };
        let total_assigns_i = total_assigns as i32;

        let t0 = gate.tiles.device_ptr(&self.stream).0;
        let t1 = up.tiles.device_ptr(&self.stream).0;
        let l0 = gate.lut.device_ptr(&self.stream).0;
        let l1 = up.lut.device_ptr(&self.stream).0;
        let sc0 = gate
            .scales
            .as_ref()
            .ok_or_else(|| Error::Invalid("MoE gate missing .scales".into()))?
            .device_ptr(&self.stream)
            .0;
        let sc1 = up
            .scales
            .as_ref()
            .ok_or_else(|| Error::Invalid("MoE up missing .scales".into()))?
            .device_ptr(&self.stream)
            .0;
        let s0 = gate.signs.device_ptr(&self.stream).0;
        let s1 = up.signs.device_ptr(&self.stream).0;
        let c0 = s0 + (r0 * std::mem::size_of::<f32>()) as u64;
        let c1 = s1 + (r1 * std::mem::size_of::<f32>()) as u64;
        let x_ptr = x.device_ptr(&self.stream).0;
        let (rows0_i, rows1_i, cols_i, used_i, cps_i, splits_i) = (
            r0 as i32,
            r1 as i32,
            cols as i32,
            used as i32,
            cps as i32,
            splits as i32,
        );

        if tokens == 1 {
            let mut b = self.stream.launch_builder(&kset.moe_b1_plain);
            b.arg(&t0).arg(&t1).arg(&l0).arg(&l1);
            b.arg(&sc0).arg(&sc1).arg(&c0).arg(&c1).arg(&s0).arg(&s1);
            b.arg(&y0).arg(&y1).arg(&rows0_i).arg(&rows1_i).arg(&rb0);
            b.arg(&x_ptr)
                .arg(&ids_ptr)
                .arg(&cols_i)
                .arg(&used_i)
                .arg(&cps_i)
                .arg(&splits_i)
                .arg(&partials_ptr);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (total_rb as u32, used as u32, splits as u32),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        } else {
            let ge_ptr = self.moe_group_experts.device_ptr(&self.stream).0;
            let go_ptr = self.moe_group_offsets.device_ptr(&self.stream).0;
            let ga_ptr = self.moe_group_assigns.device_ptr(&self.stream).0;
            let ng_ptr = self.moe_num_groups.device_ptr(&self.stream).0;
            let mut b = self.stream.launch_builder(&kset.moe_plain);
            b.arg(&t0).arg(&t1).arg(&l0).arg(&l1);
            b.arg(&sc0).arg(&sc1).arg(&c0).arg(&c1).arg(&s0).arg(&s1);
            b.arg(&y0).arg(&y1).arg(&rows0_i).arg(&rows1_i).arg(&rb0);
            b.arg(&x_ptr)
                .arg(&ge_ptr)
                .arg(&go_ptr)
                .arg(&ga_ptr)
                .arg(&ng_ptr)
                .arg(&cols_i)
                .arg(&used_i)
                .arg(&cps_i)
                .arg(&splits_i)
                .arg(&partials_ptr)
                .arg(&total_assigns_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (total_rb as u32, total_assigns as u32, splits as u32),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }
        if splits > 1 {
            self.launch_splitk_reduce(
                partials_ptr,
                y0,
                y1,
                0u64,
                rows0_i,
                rows1_i,
                0i32,
                total_assigns,
                splits,
            )?;
        }
        Ok(())
    }

    /// Runs fused SwiGLU + MoE Down HYB Q=5 projection for `tokens * used` active assignments.
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_down(
        &self,
        down: &Plt1GpuTensor,
        x_gate: &CudaSlice<f32>,
        x_up: &CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        y_down: &mut CudaSlice<f32>,
        tokens: usize,
        used: usize,
    ) -> Result<()> {
        let total_assigns = tokens * used;
        let ids_ptr = ids.device_ptr(&self.stream).0;
        if tokens > 1 {
            let prev_ptr = self.last_moe_group.0.swap(0, Ordering::Relaxed);
            let prev_n = self.last_moe_group.1.swap(0, Ordering::Relaxed);
            if prev_ptr != ids_ptr || prev_n != total_assigns {
                self.group_moe_assignments(ids, total_assigns)?;
            }
        }

        let skip_in = (down.desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
        let skip_out = (down.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
        let kset = &self.kernels[&(down.desc.pair_bits, skip_in, skip_out)];
        let r0 = down.desc.rows as usize;
        let cols = down.desc.cols as usize;
        let total_rb = r0 / 256;
        let total_chunks = cols / 256;
        // Keep split count independent of `tokens` for bit-exact B=1 vs B=2..16 parity.
        let splits = (510usize / (total_rb * used).max(1)).clamp(1, total_chunks);
        let cps = total_chunks.div_ceil(splits);
        let splits = total_chunks.div_ceil(cps);

        let y0 = y_down.device_ptr(&self.stream).0;
        let partials_ptr = if splits > 1 {
            self.splitk_scratch.device_ptr(&self.stream).0
        } else {
            0u64
        };
        let total_assigns_i = total_assigns as i32;

        let t0 = down.tiles.device_ptr(&self.stream).0;
        let l0 = down.lut.device_ptr(&self.stream).0;
        let sc0 = down
            .scales
            .as_ref()
            .ok_or_else(|| Error::Invalid("MoE down missing .scales".into()))?
            .device_ptr(&self.stream)
            .0;
        let s0 = down.signs.device_ptr(&self.stream).0;
        let c0 = s0 + (r0 * std::mem::size_of::<f32>()) as u64;
        let xg = x_gate.device_ptr(&self.stream).0;
        let xu = x_up.device_ptr(&self.stream).0;
        let (rows0_i, cols_i, used_i, cps_i, splits_i) = (
            r0 as i32,
            cols as i32,
            used as i32,
            cps as i32,
            splits as i32,
        );

        if tokens == 1 {
            let mut b = self.stream.launch_builder(&kset.moe_b1_swiglu);
            b.arg(&t0).arg(&l0).arg(&sc0).arg(&c0).arg(&s0).arg(&y0);
            b.arg(&rows0_i)
                .arg(&xg)
                .arg(&xu)
                .arg(&ids_ptr)
                .arg(&cols_i)
                .arg(&used_i)
                .arg(&cps_i)
                .arg(&splits_i)
                .arg(&partials_ptr);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (total_rb as u32, used as u32, splits as u32),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        } else {
            let ge_ptr = self.moe_group_experts.device_ptr(&self.stream).0;
            let go_ptr = self.moe_group_offsets.device_ptr(&self.stream).0;
            let ga_ptr = self.moe_group_assigns.device_ptr(&self.stream).0;
            let ng_ptr = self.moe_num_groups.device_ptr(&self.stream).0;
            let mut b = self.stream.launch_builder(&kset.moe_swiglu);
            b.arg(&t0).arg(&l0).arg(&sc0).arg(&c0).arg(&s0).arg(&y0);
            b.arg(&rows0_i)
                .arg(&xg)
                .arg(&xu)
                .arg(&ge_ptr)
                .arg(&go_ptr)
                .arg(&ga_ptr)
                .arg(&ng_ptr)
                .arg(&cols_i)
                .arg(&used_i)
                .arg(&cps_i)
                .arg(&splits_i)
                .arg(&partials_ptr)
                .arg(&total_assigns_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (total_rb as u32, total_assigns as u32, splits as u32),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }
        if splits > 1 {
            self.launch_splitk_reduce(
                partials_ptr,
                y0,
                0u64,
                0u64,
                rows0_i,
                0i32,
                0i32,
                total_assigns,
                splits,
            )?;
        }
        Ok(())
    }

    fn ensure_splitk_scratch(&mut self, elements: usize) -> Result<u64> {
        if self.splitk_scratch.len() < elements {
            self.splitk_scratch = self
                .stream
                .alloc_zeros::<f32>(elements)
                .map_err(cuda_err)?;
        }
        Ok(self.splitk_scratch.device_ptr(&self.stream).0)
    }

    fn ensure_prefill_xr(&mut self, elements: usize) -> Result<u64> {
        if self.prefill_xr_f16.len() < elements {
            self.prefill_xr_f16 = self
                .stream
                .alloc_zeros::<u16>(elements)
                .map_err(cuda_err)?;
        }
        Ok(self.prefill_xr_f16.device_ptr(&self.stream).0)
    }

    fn ensure_prefill_xr_i8(&mut self, elements: usize, scale_elements: usize) -> Result<(u64, u64)> {
        if self.prefill_xr_i8.len() < elements {
            self.prefill_xr_i8 = self
                .stream
                .alloc_zeros::<i8>(elements)
                .map_err(cuda_err)?;
        }
        if self.prefill_xr_scales.len() < scale_elements {
            self.prefill_xr_scales = self
                .stream
                .alloc_zeros::<f32>(scale_elements)
                .map_err(cuda_err)?;
        }
        Ok((
            self.prefill_xr_i8.device_ptr(&self.stream).0,
            self.prefill_xr_scales.device_ptr(&self.stream).0,
        ))
    }

    /// Runs 1..=3 HYB Q=5 dense projections for large-M prefill (`tokens > 16`).
    /// Uses unthrottled `mma.m16n8k32.s32.s8.s8.s32` (`BN = 32 / 64 / 128`) when `use_imma`
    /// is enabled (`int8-prefill` / `int8-fast`), or exact FP16 `mma.m16n8k16` otherwise.
    pub fn run_dense_prefill_multi(
        &mut self,
        matrices: &[(&Plt1GpuTensor, &mut CudaSlice<f32>)],
        x: &CudaSlice<f32>,
        x_up: Option<&CudaSlice<f32>>,
        tokens: usize,
        use_imma: bool,
    ) -> Result<()> {
        let first = matrices[0].0;
        let cols = first.desc.cols as usize;
        let skip_in = (first.desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
        let skip_out = (first.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
        let sm_count = self.sm_count;

        let mut tiles = [0u64; 3];
        let mut luts = [0u64; 3];
        let mut row_signs = [0u64; 3];
        let mut ys = [0u64; 3];
        let mut scales = [0.0f32; 3];
        let mut rows_arr = [0i32; 3];
        let mut rbs = [0usize; 3];
        let mut total_rb = 0usize;

        for (i, (t, y)) in matrices.iter().enumerate() {
            let r = t.desc.rows as usize;
            tiles[i] = t.tiles.device_ptr(&self.stream).0;
            luts[i] = if use_imma {
                t.lut_i8.device_ptr(&self.stream).0
            } else {
                t.lut.device_ptr(&self.stream).0
            };
            row_signs[i] = t.signs.device_ptr(&self.stream).0;
            ys[i] = y.device_ptr(&self.stream).0;
            scales[i] = if use_imma { t.i8_scale } else { t.desc.scale };
            rows_arr[i] = r as i32;
            rbs[i] = r / 256;
            total_rb += rbs[i];
        }
        let col_signs0 = first.signs.device_ptr(&self.stream).0
            + (first.desc.rows as usize * std::mem::size_of::<f32>()) as u64;
        let x_ptr = x.device_ptr(&self.stream).0;
        let cols_i = cols as i32;
        let tokens_i = tokens as i32;
        let rb0 = rbs[0] as i32;
        let rb1 = if matrices.len() >= 2 {
            rbs[1] as i32
        } else {
            total_rb as i32
        };
        let prep_grid_x = (cols / 256).div_ceil(8) as u32;

        if use_imma {
            let (xr_ptr, xr_sc_ptr) = self.ensure_prefill_xr_i8(tokens * cols, tokens * (cols / 64))?;
            let kset = &self.kernels[&(first.desc.pair_bits, skip_in, skip_out)];

            if let Some(u) = x_up {
                let u_ptr = u.device_ptr(&self.stream).0;
                let mut bp = self.stream.launch_builder(&kset.prep_input_i8_swiglu);
                bp.arg(&x_ptr)
                    .arg(&u_ptr)
                    .arg(&col_signs0)
                    .arg(&xr_ptr)
                    .arg(&xr_sc_ptr)
                    .arg(&cols_i);
                unsafe {
                    bp.launch(LaunchConfig {
                        grid_dim: (prep_grid_x, tokens as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(cuda_err)?;
            } else {
                let mut bp = self.stream.launch_builder(&kset.prep_input_i8);
                bp.arg(&x_ptr)
                    .arg(&col_signs0)
                    .arg(&xr_ptr)
                    .arg(&xr_sc_ptr)
                    .arg(&cols_i);
                unsafe {
                    bp.launch(LaunchConfig {
                        grid_dim: (prep_grid_x, tokens as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(cuda_err)?;
            }

            let gy32 = tokens.div_ceil(32);
            let use_imma32 = tokens < 64 || total_rb * gy32 <= sm_count;
            let imma32_splits = if use_imma32 {
                let blocks = total_rb * gy32;
                let steps = cols / 64;
                let total_rows = (rows_arr[0] + rows_arr[1] + rows_arr[2]) as usize;
                let max_mem_splits = if tokens * total_rows > 0 {
                    (16_777_216usize / (tokens * total_rows)).max(1)
                } else {
                    1
                };
                if blocks < sm_count * 2 && steps >= 6 {
                    let max_k_splits = (steps / 3).max(1);
                    ((sm_count * 2) / blocks)
                        .clamp(1, max_k_splits.min(max_mem_splits))
                } else {
                    1
                }
            } else {
                1
            };
            if use_imma32 && imma32_splits > 1 {
                let total_rows = (rows_arr[0] + rows_arr[1] + rows_arr[2]) as usize;
                let partials_ptr =
                    self.ensure_splitk_scratch(imma32_splits * tokens * total_rows)?;
                let kset = &self.kernels[&(first.desc.pair_bits, skip_in, skip_out)];
                let mut b = self.stream.launch_builder(&kset.prefill_imma32_splitk);
                for g in [&tiles, &luts, &row_signs, &ys] {
                    b.arg(&g[0]).arg(&g[1]).arg(&g[2]);
                }
                b.arg(&scales[0]).arg(&scales[1]).arg(&scales[2]);
                b.arg(&rows_arr[0]).arg(&rows_arr[1]).arg(&rows_arr[2]);
                b.arg(&rb0)
                    .arg(&rb1)
                    .arg(&xr_ptr)
                    .arg(&xr_sc_ptr)
                    .arg(&cols_i)
                    .arg(&tokens_i)
                    .arg(&partials_ptr);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (total_rb as u32, gy32 as u32, imma32_splits as u32),
                        block_dim: (512, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(cuda_err)?;
                self.launch_splitk_reduce(
                    partials_ptr,
                    ys[0],
                    ys[1],
                    ys[2],
                    rows_arr[0],
                    rows_arr[1],
                    rows_arr[2],
                    tokens,
                    imma32_splits,
                )?;
                return Ok(());
            }

            let kset = &self.kernels[&(first.desc.pair_bits, skip_in, skip_out)];
            let (bn, func) = if use_imma32 {
                (32usize, &kset.prefill_imma32)
            } else if tokens < 128 || total_rb * tokens.div_ceil(64) <= sm_count {
                (64usize, &kset.prefill_imma64)
            } else {
                (128usize, &kset.prefill_imma128)
            };
            let mut b = self.stream.launch_builder(func);
            for g in [&tiles, &luts, &row_signs, &ys] {
                b.arg(&g[0]).arg(&g[1]).arg(&g[2]);
            }
            b.arg(&scales[0]).arg(&scales[1]).arg(&scales[2]);
            b.arg(&rows_arr[0]).arg(&rows_arr[1]).arg(&rows_arr[2]);
            b.arg(&rb0)
                .arg(&rb1)
                .arg(&xr_ptr)
                .arg(&xr_sc_ptr)
                .arg(&cols_i)
                .arg(&tokens_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (total_rb as u32, tokens.div_ceil(bn) as u32, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
            return Ok(());
        }

        let xr_ptr = self.ensure_prefill_xr(tokens * cols)?;
        let kset = &self.kernels[&(first.desc.pair_bits, skip_in, skip_out)];

        // 1. Prepare FP16 rotated input once for the fused projection group.
        if let Some(u) = x_up {
            let u_ptr = u.device_ptr(&self.stream).0;
            let mut bp = self.stream.launch_builder(&kset.prep_input_swiglu);
            bp.arg(&x_ptr)
                .arg(&u_ptr)
                .arg(&col_signs0)
                .arg(&xr_ptr)
                .arg(&cols_i);
            unsafe {
                bp.launch(LaunchConfig {
                    grid_dim: (prep_grid_x, tokens as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        } else {
            let mut bp = self.stream.launch_builder(&kset.prep_input);
            bp.arg(&x_ptr).arg(&col_signs0).arg(&xr_ptr).arg(&cols_i);
            unsafe {
                bp.launch(LaunchConfig {
                    grid_dim: (prep_grid_x, tokens as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        // 2. Launch Tensor-Core GEMM (BN=32 for 17..127, BN=64 for >=128).
        let (bn, func) = if tokens < 128 {
            (32usize, &kset.prefill_mma32)
        } else {
            (64usize, &kset.prefill_mma64)
        };
        let mut b = self.stream.launch_builder(func);
        for g in [&tiles, &luts, &row_signs, &ys] {
            b.arg(&g[0]).arg(&g[1]).arg(&g[2]);
        }
        b.arg(&scales[0]).arg(&scales[1]).arg(&scales[2]);
        b.arg(&rows_arr[0]).arg(&rows_arr[1]).arg(&rows_arr[2]);
        b.arg(&rb0)
            .arg(&rb1)
            .arg(&xr_ptr)
            .arg(&cols_i)
            .arg(&tokens_i);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (total_rb as u32, tokens.div_ceil(bn) as u32, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(cuda_err)?;
        Ok(())
    }

    /// Runs grouped MoE Gate+Up + SwiGLU + Down for large-M prefill (`tokens > 16`),
    /// consuming `groups` from `group_experts_fast32` (TILE_N=32) with no `MOE_MAX_ASSIGNS` cap.
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe_prefill(
        &mut self,
        layer_idx: usize,
        x_norm: &CudaSlice<f32>,
        groups: &CudaSlice<i32>,
        group_slots: u32,
        y_gate: &mut CudaSlice<f32>,
        y_up: &mut CudaSlice<f32>,
        y_down: &mut CudaSlice<f32>,
        tokens: usize,
        used: usize,
        use_imma: bool,
    ) -> Result<()> {
        let total_assigns = tokens * used;
        let (gu_cols, d_cols, gu_key, d_key) = {
            let pl = &self.layers[layer_idx];
            (
                pl.gate.desc.cols as usize,
                pl.down.desc.cols as usize,
                (
                    pl.gate.desc.pair_bits,
                    (pl.gate.desc.flags & tensor_flags::SKIP_IN_RHT) != 0,
                    (pl.gate.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0,
                ),
                (
                    pl.down.desc.pair_bits,
                    (pl.down.desc.flags & tensor_flags::SKIP_IN_RHT) != 0,
                    (pl.down.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0,
                ),
            )
        };

        if use_imma {
            let xr_needed = (tokens * gu_cols).max(total_assigns * d_cols);
            let sc_needed = (tokens * (gu_cols / 64)).max(total_assigns * (d_cols / 64));
            let (xr_ptr, xr_sc_ptr) = self.ensure_prefill_xr_i8(xr_needed, sc_needed)?;

            let pl = &self.layers[layer_idx];
            let gu_kset = &self.kernels[&gu_key];
            let d_kset = &self.kernels[&d_key];

            let x_ptr = x_norm.device_ptr(&self.stream).0;
            let g_r0 = pl.gate.desc.rows as usize;
            let u_r1 = pl.up.desc.rows as usize;
            let g_rs = pl.gate.signs.device_ptr(&self.stream).0;
            let u_rs = pl.up.signs.device_ptr(&self.stream).0;
            let g_cs = g_rs + (g_r0 * std::mem::size_of::<f32>()) as u64;
            let gu_cols_i = gu_cols as i32;
            {
                let mut bp = self.stream.launch_builder(&gu_kset.prep_input_i8);
                bp.arg(&x_ptr)
                    .arg(&g_cs)
                    .arg(&xr_ptr)
                    .arg(&xr_sc_ptr)
                    .arg(&gu_cols_i);
                unsafe {
                    bp.launch(LaunchConfig {
                        grid_dim: ((gu_cols / 256).div_ceil(8) as u32, tokens as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(cuda_err)?;
            }

            let t0 = pl.gate.tiles.device_ptr(&self.stream).0;
            let t1 = pl.up.tiles.device_ptr(&self.stream).0;
            let l0 = pl.gate.lut_i8.device_ptr(&self.stream).0;
            let l1 = pl.up.lut_i8.device_ptr(&self.stream).0;
            let sc0 = pl
                .gate
                .scales_i8
                .as_ref()
                .ok_or_else(|| Error::Invalid("MoE gate missing .scales".into()))?
                .device_ptr(&self.stream)
                .0;
            let sc1 = pl
                .up
                .scales_i8
                .as_ref()
                .ok_or_else(|| Error::Invalid("MoE up missing .scales".into()))?
                .device_ptr(&self.stream)
                .0;
            let yg_ptr = y_gate.device_ptr(&self.stream).0;
            let yu_ptr = y_up.device_ptr(&self.stream).0;
            let groups_ptr = groups.device_ptr(&self.stream).0;
            let (r0_i, r1_i, rb0_i, used_i) = (
                g_r0 as i32,
                u_r1 as i32,
                (g_r0 / 256) as i32,
                used as i32,
            );
            let gu_total_rb = (g_r0 + u_r1) / 256;
            {
                let mut b = self.stream.launch_builder(&gu_kset.moe_prefill_imma_gate_up);
                b.arg(&t0)
                    .arg(&t1)
                    .arg(&l0)
                    .arg(&l1)
                    .arg(&sc0)
                    .arg(&sc1)
                    .arg(&g_rs)
                    .arg(&u_rs)
                    .arg(&yg_ptr)
                    .arg(&yu_ptr)
                    .arg(&r0_i)
                    .arg(&r1_i)
                    .arg(&rb0_i)
                    .arg(&xr_ptr)
                    .arg(&xr_sc_ptr)
                    .arg(&groups_ptr)
                    .arg(&gu_cols_i)
                    .arg(&used_i);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (gu_total_rb as u32, group_slots, 1),
                        block_dim: (512, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(cuda_err)?;
            }

            let d_r0 = pl.down.desc.rows as usize;
            let d_rs = pl.down.signs.device_ptr(&self.stream).0;
            let d_cs = d_rs + (d_r0 * std::mem::size_of::<f32>()) as u64;
            let d_cols_i = d_cols as i32;
            {
                let mut bp = self.stream.launch_builder(&d_kset.prep_input_i8_swiglu);
                bp.arg(&yg_ptr)
                    .arg(&yu_ptr)
                    .arg(&d_cs)
                    .arg(&xr_ptr)
                    .arg(&xr_sc_ptr)
                    .arg(&d_cols_i);
                unsafe {
                    bp.launch(LaunchConfig {
                        grid_dim: (
                            (d_cols / 256).div_ceil(8) as u32,
                            total_assigns as u32,
                            1,
                        ),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(cuda_err)?;
            }

            let dt0 = pl.down.tiles.device_ptr(&self.stream).0;
            let dl0 = pl.down.lut_i8.device_ptr(&self.stream).0;
            let dsc0 = pl
                .down
                .scales_i8
                .as_ref()
                .ok_or_else(|| Error::Invalid("MoE down missing .scales".into()))?
                .device_ptr(&self.stream)
                .0;
            let yd_ptr = y_down.device_ptr(&self.stream).0;
            let d_r0_i = d_r0 as i32;
            {
                let mut b = self.stream.launch_builder(&d_kset.moe_prefill_imma_down);
                b.arg(&dt0)
                    .arg(&dl0)
                    .arg(&dsc0)
                    .arg(&d_rs)
                    .arg(&yd_ptr)
                    .arg(&d_r0_i)
                    .arg(&xr_ptr)
                    .arg(&xr_sc_ptr)
                    .arg(&groups_ptr)
                    .arg(&d_cols_i)
                    .arg(&used_i);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: ((d_r0 / 256) as u32, group_slots, 1),
                        block_dim: (512, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(cuda_err)?;
            }
            return Ok(());
        }

        let xr_needed = (tokens * gu_cols).max(total_assigns * d_cols);
        let xr_ptr = self.ensure_prefill_xr(xr_needed)?;

        let pl = &self.layers[layer_idx];
        let gu_kset = &self.kernels[&gu_key];
        let d_kset = &self.kernels[&d_key];

        // 1. Prep FP16 x_norm [tokens, gu_cols] once for Gate+Up.
        let x_ptr = x_norm.device_ptr(&self.stream).0;
        let g_r0 = pl.gate.desc.rows as usize;
        let u_r1 = pl.up.desc.rows as usize;
        let g_rs = pl.gate.signs.device_ptr(&self.stream).0;
        let u_rs = pl.up.signs.device_ptr(&self.stream).0;
        let g_cs = g_rs + (g_r0 * std::mem::size_of::<f32>()) as u64;
        let gu_cols_i = gu_cols as i32;
        {
            let mut bp = self.stream.launch_builder(&gu_kset.prep_input);
            bp.arg(&x_ptr).arg(&g_cs).arg(&xr_ptr).arg(&gu_cols_i);
            unsafe {
                bp.launch(LaunchConfig {
                    grid_dim: ((gu_cols / 256).div_ceil(8) as u32, tokens as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        // 2. Launch hyb_moe_mma32_gate_up.
        let t0 = pl.gate.tiles.device_ptr(&self.stream).0;
        let t1 = pl.up.tiles.device_ptr(&self.stream).0;
        let l0 = pl.gate.lut.device_ptr(&self.stream).0;
        let l1 = pl.up.lut.device_ptr(&self.stream).0;
        let sc0 = pl
            .gate
            .scales
            .as_ref()
            .ok_or_else(|| Error::Invalid("MoE gate missing .scales".into()))?
            .device_ptr(&self.stream)
            .0;
        let sc1 = pl
            .up
            .scales
            .as_ref()
            .ok_or_else(|| Error::Invalid("MoE up missing .scales".into()))?
            .device_ptr(&self.stream)
            .0;
        let yg_ptr = y_gate.device_ptr(&self.stream).0;
        let yu_ptr = y_up.device_ptr(&self.stream).0;
        let groups_ptr = groups.device_ptr(&self.stream).0;
        let (r0_i, r1_i, rb0_i, used_i) = (
            g_r0 as i32,
            u_r1 as i32,
            (g_r0 / 256) as i32,
            used as i32,
        );
        let gu_total_rb = (g_r0 + u_r1) / 256;
        {
            let mut b = self.stream.launch_builder(&gu_kset.moe_prefill_gate_up);
            b.arg(&t0)
                .arg(&t1)
                .arg(&l0)
                .arg(&l1)
                .arg(&sc0)
                .arg(&sc1)
                .arg(&g_rs)
                .arg(&u_rs)
                .arg(&yg_ptr)
                .arg(&yu_ptr)
                .arg(&r0_i)
                .arg(&r1_i)
                .arg(&rb0_i)
                .arg(&xr_ptr)
                .arg(&groups_ptr)
                .arg(&gu_cols_i)
                .arg(&used_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (gu_total_rb as u32, group_slots, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        // 3. Prep FP16 SwiGLU(y_gate, y_up) + col_signs + H_256/16 [total_assigns, d_cols].
        let d_r0 = pl.down.desc.rows as usize;
        let d_rs = pl.down.signs.device_ptr(&self.stream).0;
        let d_cs = d_rs + (d_r0 * std::mem::size_of::<f32>()) as u64;
        let d_cols_i = d_cols as i32;
        {
            let mut bp = self.stream.launch_builder(&d_kset.prep_input_swiglu);
            bp.arg(&yg_ptr)
                .arg(&yu_ptr)
                .arg(&d_cs)
                .arg(&xr_ptr)
                .arg(&d_cols_i);
            unsafe {
                bp.launch(LaunchConfig {
                    grid_dim: (
                        (d_cols / 256).div_ceil(8) as u32,
                        total_assigns as u32,
                        1,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        // 4. Launch hyb_moe_mma32_down.
        let dt0 = pl.down.tiles.device_ptr(&self.stream).0;
        let dl0 = pl.down.lut.device_ptr(&self.stream).0;
        let dsc0 = pl
            .down
            .scales
            .as_ref()
            .ok_or_else(|| Error::Invalid("MoE down missing .scales".into()))?
            .device_ptr(&self.stream)
            .0;
        let yd_ptr = y_down.device_ptr(&self.stream).0;
        let d_r0_i = d_r0 as i32;
        {
            let mut b = self.stream.launch_builder(&d_kset.moe_prefill_down);
            b.arg(&dt0)
                .arg(&dl0)
                .arg(&dsc0)
                .arg(&d_rs)
                .arg(&yd_ptr)
                .arg(&d_r0_i)
                .arg(&xr_ptr)
                .arg(&groups_ptr)
                .arg(&d_cols_i)
                .arg(&used_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: ((d_r0 / 256) as u32, group_slots, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::nvrtc::compile_ptx_with_opts;
    use crate::qtip::{
        hyb::{HybCodebook, HybQuantizer, decode_hyb_tile_mma_l, swizzle_tile_to_mma},
        incoherence::Incoherence,
    };

    #[test]
    fn hyb_small_k_multi_matches_cpu_with_folded_rht() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let (rows, cols) = (256usize, 256usize);
        let cb = HybCodebook::gaussian_for_q(5);
        let q = HybQuantizer::new(12, 4, cb.clone()).unwrap();
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 500.0)
            .collect();
        let rht = Incoherence::with_block(rows, cols, 42, Some(256)).unwrap();
        let w_rot = rht.forward(&w);
        let sigma = (w_rot.iter().map(|v| v * v).sum::<f32>() / w_rot.len() as f32).sqrt();

        let mut tiles_u32 = Vec::new();
        let mut recon_rot = vec![0.0f32; rows * cols];
        for g in 0..(rows / 16) {
            for k in 0..(cols / 16) {
                let mut tile = [0.0f32; 256];
                for r in 0..16 {
                    for c in 0..16 {
                        tile[r * 16 + c] = w_rot[(g * 16 + r) * cols + k * 16 + c];
                    }
                }
                let swz = swizzle_tile_to_mma(&tile);
                let norm: Vec<f32> = swz.iter().map(|&v| v / sigma).collect();
                let words = q.quantize_normalized(&norm).unwrap();
                let dec = decode_hyb_tile_mma_l(&words, 12, 4, &cb, sigma);
                for r in 0..16 {
                    for c in 0..16 {
                        recon_rot[(g * 16 + r) * cols + k * 16 + c] = dec[r * 16 + c];
                    }
                }
                tiles_u32.extend_from_slice(&words);
            }
        }
        let w_rec = rht.inverse(&recon_rot);

        // Compile hyb_small_k_multi with SKIP_IN=1, SKIP_OUT=0 (like QKV/GateUp).
        let src = format!(
            "#define HYB_L 12\n#define HYB_B 4\n#define HYB_Q 5\n#define HYB_UNROLL 4\n\
             #define HYB_SKIP_IN_RHT 1\n#define HYB_SKIP_OUT_RHT 0\n\
             #define HYB_MAX_K 8\n#define HYB_VEC_K 8\n{}",
            include_str!("../qtip/hyb_matvec.cu")
        );
        let ptx = compile_ptx_with_opts(
            src,
            CompileOptions {
                arch: Some("compute_120"),
                ..Default::default()
            },
        )
        .unwrap();
        let module = ctx.load_module(ptx).unwrap();
        let r1_enter = module.load_function("hyb_r1_enter").unwrap();
        let func = module.load_function("hyb_small_k_multi").unwrap();

        let x: Vec<f32> = (0..cols).map(|i| ((i * 31 % 200) as f32 - 100.0) / 100.0).collect();
        let mut d_x = stream.clone_htod(&x).unwrap();
        let d_r1 = stream.clone_htod(rht.col_signs()).unwrap();
        let cols_i = cols as i32;
        unsafe {
            let mut b = stream.launch_builder(&r1_enter);
            b.arg(&mut d_x).arg(&d_r1).arg(&cols_i);
            b.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        }

        let d_tiles = stream.clone_htod(&tiles_u32).unwrap();
        let d_lut = stream.clone_htod(&cb.lut_f16x2).unwrap();
        let d_rs = stream.clone_htod(rht.row_signs()).unwrap();
        let d_y = stream.alloc_zeros::<f32>(rows).unwrap();
        let t_ptr = d_tiles.device_ptr(&stream).0;
        let l_ptr = d_lut.device_ptr(&stream).0;
        let cs_ptr = d_r1.device_ptr(&stream).0;
        let rs_ptr = d_rs.device_ptr(&stream).0;
        let y_ptr = d_y.device_ptr(&stream).0;
        let x_ptr = d_x.device_ptr(&stream).0;
        let scale = sigma / 16.0;
        let (rows_i, rb0, tokens_i, cps_i, zero_u64, zero_i) = (rows as i32, 1i32, 1i32, 1i32, 0u64, 0i32);
        unsafe {
            let mut b = stream.launch_builder(&func);
            b.arg(&t_ptr).arg(&t_ptr).arg(&t_ptr);
            b.arg(&l_ptr).arg(&l_ptr).arg(&l_ptr);
            b.arg(&cs_ptr).arg(&cs_ptr).arg(&cs_ptr);
            b.arg(&rs_ptr).arg(&rs_ptr).arg(&rs_ptr);
            b.arg(&y_ptr).arg(&y_ptr).arg(&y_ptr);
            b.arg(&scale).arg(&scale).arg(&scale);
            b.arg(&rows_i).arg(&rows_i).arg(&rows_i);
            b.arg(&rb0).arg(&rb0).arg(&x_ptr).arg(&zero_u64);
            b.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64);
            b.arg(&zero_i).arg(&zero_i).arg(&zero_i);
            b.arg(&cols_i).arg(&tokens_i).arg(&cps_i).arg(&zero_u64);
            b.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        }
        let gpu_y = stream.clone_dtoh(&d_y).unwrap();
        let mut cpu_y = vec![0.0f32; rows];
        for r in 0..rows {
            cpu_y[r] = (0..cols).map(|c| w_rec[r * cols + c] * x[c]).sum();
        }
        let max_err = gpu_y
            .iter()
            .zip(&cpu_y)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_ref = cpu_y.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
        let rel = max_err / max_ref;
        assert!(rel < 2e-3, "hyb_small_k_multi mismatch: rel={rel:.4e} (gpu[0]={:.4}, cpu[0]={:.4})", gpu_y[0], cpu_y[0]);
    }

    #[test]
    fn hyb_small_k_multi_swiglu_and_skip_out_match_cpu() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let (rows, cols, tokens) = (256usize, 512usize, 6usize);
        let cb = HybCodebook::gaussian_for_q(5);
        let q = HybQuantizer::new(12, 4, cb.clone()).unwrap();
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 500.0)
            .collect();
        let rht = Incoherence::with_block(rows, cols, 99, Some(256)).unwrap();
        let w_rot = rht.forward(&w);
        let sigma = (w_rot.iter().map(|v| v * v).sum::<f32>() / w_rot.len() as f32).sqrt();

        let mut tiles_u32 = Vec::new();
        let mut recon_rot = vec![0.0f32; rows * cols];
        for g in 0..(rows / 16) {
            for k in 0..(cols / 16) {
                let mut tile = [0.0f32; 256];
                for r in 0..16 {
                    for c in 0..16 {
                        tile[r * 16 + c] = w_rot[(g * 16 + r) * cols + k * 16 + c];
                    }
                }
                let swz = swizzle_tile_to_mma(&tile);
                let norm: Vec<f32> = swz.iter().map(|&v| v / sigma).collect();
                let words = q.quantize_normalized(&norm).unwrap();
                let dec = decode_hyb_tile_mma_l(&words, 12, 4, &cb, sigma);
                for r in 0..16 {
                    for c in 0..16 {
                        recon_rot[(g * 16 + r) * cols + k * 16 + c] = dec[r * 16 + c];
                    }
                }
                tiles_u32.extend_from_slice(&words);
            }
        }
        let w_rec = rht.inverse(&recon_rot);

        // Compile hyb_small_k_multi_swiglu with SKIP_IN=0, SKIP_OUT=1 (like Down_proj).
        let src = format!(
            "#define HYB_L 12\n#define HYB_B 4\n#define HYB_Q 5\n#define HYB_UNROLL 4\n\
             #define HYB_SKIP_IN_RHT 0\n#define HYB_SKIP_OUT_RHT 1\n\
             #define HYB_MAX_K 8\n#define HYB_VEC_K 8\n{}",
            include_str!("../qtip/hyb_matvec.cu")
        );
        let ptx = compile_ptx_with_opts(
            src,
            CompileOptions {
                arch: Some("compute_120"),
                ..Default::default()
            },
        )
        .unwrap();
        let module = ctx.load_module(ptx).unwrap();
        let r1_exit = module.load_function("hyb_r1_exit").unwrap();
        let func = module.load_function("hyb_small_k_multi_swiglu").unwrap();

        let x_gate: Vec<f32> = (0..tokens * cols)
            .map(|i| ((i * 31 % 200) as f32 - 100.0) / 100.0)
            .collect();
        let x_up: Vec<f32> = (0..tokens * cols)
            .map(|i| ((i * 53 % 200) as f32 - 100.0) / 100.0)
            .collect();
        let d_xg = stream.clone_htod(&x_gate).unwrap();
        let d_xu = stream.clone_htod(&x_up).unwrap();
        let d_tiles = stream.clone_htod(&tiles_u32).unwrap();
        let d_lut = stream.clone_htod(&cb.lut_f16x2).unwrap();
        let d_cs = stream.clone_htod(rht.col_signs()).unwrap();
        let d_rs = stream.clone_htod(rht.row_signs()).unwrap();
        let mut d_y = stream.alloc_zeros::<f32>(tokens * rows).unwrap();

        let t_ptr = d_tiles.device_ptr(&stream).0;
        let l_ptr = d_lut.device_ptr(&stream).0;
        let cs_ptr = d_cs.device_ptr(&stream).0;
        let rs_ptr = d_rs.device_ptr(&stream).0;
        let y_ptr = d_y.device_ptr(&stream).0;
        let xg_ptr = d_xg.device_ptr(&stream).0;
        let xu_ptr = d_xu.device_ptr(&stream).0;
        let scale = sigma / 16.0;
        let (rows_i, cols_i, rb0, tokens_i, cps_i, zero_u64, zero_i) =
            (rows as i32, cols as i32, 1i32, tokens as i32, 1i32, 0u64, 0i32);
        unsafe {
            let mut b = stream.launch_builder(&func);
            b.arg(&t_ptr).arg(&t_ptr).arg(&t_ptr);
            b.arg(&l_ptr).arg(&l_ptr).arg(&l_ptr);
            b.arg(&cs_ptr).arg(&cs_ptr).arg(&cs_ptr);
            b.arg(&rs_ptr).arg(&rs_ptr).arg(&rs_ptr);
            b.arg(&y_ptr).arg(&y_ptr).arg(&y_ptr);
            b.arg(&scale).arg(&scale).arg(&scale);
            b.arg(&rows_i).arg(&rows_i).arg(&rows_i);
            b.arg(&rb0).arg(&rb0).arg(&xg_ptr).arg(&xu_ptr);
            b.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64);
            b.arg(&zero_i).arg(&zero_i).arg(&zero_i);
            b.arg(&cols_i).arg(&tokens_i).arg(&cps_i).arg(&zero_u64);
            b.launch(LaunchConfig {
                grid_dim: (1, 2, 1), // 2 splits!
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
            let mut b2 = stream.launch_builder(&r1_exit);
            b2.arg(&mut d_y).arg(&d_rs).arg(&rows_i);
            b2.launch(LaunchConfig {
                grid_dim: (1, tokens as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        }
        let gpu_y = stream.clone_dtoh(&d_y).unwrap();
        let mut cpu_y = vec![0.0f32; tokens * rows];
        for t in 0..tokens {
            for r in 0..rows {
                cpu_y[t * rows + r] = (0..cols)
                    .map(|c| {
                        let g = x_gate[t * cols + c];
                        let u = x_up[t * cols + c];
                        let act = g / (1.0 + (-g).exp()) * u;
                        w_rec[r * cols + c] * act
                    })
                    .sum();
            }
        }
        let max_err = gpu_y
            .iter()
            .zip(&cpu_y)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_ref = cpu_y.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
        let rel = max_err / max_ref;
        assert!(
            rel < 2e-3,
            "swiglu/skip_out mismatch: rel={rel:.4e} (gpu[0]={:.4}, cpu[0]={:.4})",
            gpu_y[0],
            cpu_y[0]
        );
    }

    /// The prepacked Down path (split-K reduce + SwiGLU + RHT + f16 packing once, then a
    /// plain copy per row-block) gives the bytes of the fused-SwiGLU kernel.
    #[test]
    fn prepacked_down_input_matches_fused_swiglu_bytes() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let (rows, cols) = (512usize, 1024usize);
        let cb = HybCodebook::gaussian_for_q(5);
        let src = format!(
            "#define HYB_L 10\n#define HYB_B 6\n#define HYB_Q 5\n#define HYB_UNROLL 4\n\
             #define HYB_SKIP_IN_RHT 0\n#define HYB_SKIP_OUT_RHT 1\n\
             #define HYB_MAX_K 16\n#define HYB_VEC_K 8\n{}",
            include_str!("../qtip/hyb_matvec.cu")
        );
        let ptx = compile_ptx_with_opts(
            src,
            CompileOptions {
                arch: Some("compute_120"),
                ..Default::default()
            },
        )
        .unwrap();
        let module = ctx.load_module(ptx).unwrap();
        let fused = module.load_function("hyb_small_k_multi_swiglu").unwrap();
        let prepacked = module.load_function("hyb_small_k_multi_prepacked").unwrap();
        let prep = module.load_function("hyb_splitk_swiglu_prep_b1").unwrap();

        let mut seed = 0x2545_f491_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let words = (rows / 16) * (cols / 16) * (128 * 6 / 32);
        let tiles: Vec<u32> = (0..words).map(|_| next()).collect();
        let signs: Vec<f32> = (0..rows + cols)
            .map(|_| if next() & 1 == 0 { 1.0 } else { -1.0 })
            .collect();
        let d_tiles = stream.clone_htod(&tiles).unwrap();
        let d_lut = stream.clone_htod(&cb.lut_f16x2).unwrap();
        let d_signs = stream.clone_htod(&signs).unwrap();
        let t_ptr = d_tiles.device_ptr(&stream).0;
        let l_ptr = d_lut.device_ptr(&stream).0;
        let rs_ptr = d_signs.device_ptr(&stream).0;
        let cs_ptr = rs_ptr + (rows * std::mem::size_of::<f32>()) as u64;
        let splits = 2usize;
        for tokens in [3usize, 9, 16] {
            let value = |i: usize, m: usize| ((i * m % 2000) as f32 - 1000.0) / 250.0;
            let gate: Vec<f32> = (0..tokens * cols).map(|i| value(i, 37)).collect();
            let up: Vec<f32> = (0..tokens * cols).map(|i| value(i, 59)).collect();
            // Gate+Up split-K partials as the multi kernel lays them out: [split][token][2 * cols],
            // all in split 0 (the prep kernel sums splits in order, from zero).
            let mut gu = vec![0.0f32; tokens * 2 * cols];
            for t in 0..tokens {
                gu[t * 2 * cols..t * 2 * cols + cols].copy_from_slice(&gate[t * cols..(t + 1) * cols]);
                gu[t * 2 * cols + cols..(t + 1) * 2 * cols].copy_from_slice(&up[t * cols..(t + 1) * cols]);
            }
            let d_gate = stream.clone_htod(&gate).unwrap();
            let d_up = stream.clone_htod(&up).unwrap();
            let d_gu = stream.clone_htod(&gu).unwrap();
            let d_xr = stream.alloc_zeros::<u32>(tokens * cols / 2).unwrap();
            let mut outs = Vec::new();
            for (func, x_ptr, x_up_ptr) in [
                (&fused, d_gate.device_ptr(&stream).0, d_up.device_ptr(&stream).0),
                (&prepacked, d_xr.device_ptr(&stream).0, 0u64),
            ] {
                if x_up_ptr == 0 {
                    let gu_ptr = d_gu.device_ptr(&stream).0;
                    let xr_ptr = d_xr.device_ptr(&stream).0;
                    let (cols_i, used, one, skip) = (cols as i32, tokens as i32, 1i32, 0i32);
                    let mut b = stream.launch_builder(&prep);
                    b.arg(&gu_ptr).arg(&cs_ptr).arg(&xr_ptr).arg(&cols_i).arg(&used).arg(&one).arg(&skip);
                    unsafe {
                        b.launch(LaunchConfig {
                            grid_dim: ((cols / 256) as u32, tokens as u32, 1),
                            block_dim: (32, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .unwrap();
                }
                let d_y = stream.alloc_zeros::<f32>(tokens * rows).unwrap();
                let d_partials = stream.alloc_zeros::<f32>(splits * tokens * rows).unwrap();
                let y_ptr = d_y.device_ptr(&stream).0;
                let p_ptr = d_partials.device_ptr(&stream).0;
                let scale = 0.37f32;
                let (rows_i, cols_i, rb, tokens_i, cps, zero_u64, zero_i) = (
                    rows as i32,
                    cols as i32,
                    (rows / 256) as i32,
                    tokens as i32,
                    (cols / 256 / splits) as i32,
                    0u64,
                    0i32,
                );
                let mut b = stream.launch_builder(func);
                b.arg(&t_ptr).arg(&t_ptr).arg(&t_ptr);
                b.arg(&l_ptr).arg(&l_ptr).arg(&l_ptr);
                b.arg(&cs_ptr).arg(&cs_ptr).arg(&cs_ptr);
                b.arg(&rs_ptr).arg(&rs_ptr).arg(&rs_ptr);
                b.arg(&y_ptr).arg(&y_ptr).arg(&y_ptr);
                b.arg(&scale).arg(&scale).arg(&scale);
                b.arg(&rows_i).arg(&rows_i).arg(&rows_i);
                b.arg(&rb).arg(&rb).arg(&x_ptr).arg(&x_up_ptr);
                b.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64);
                b.arg(&zero_i).arg(&zero_i).arg(&zero_i);
                b.arg(&cols_i).arg(&tokens_i).arg(&cps).arg(&p_ptr);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: ((rows / 256) as u32, splits as u32, 1),
                        block_dim: (512, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();
                outs.push(stream.clone_dtoh(&d_partials).unwrap());
            }
            let peak = outs[0].iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(peak > 1.0, "tokens {tokens}: degenerate output");
            let differing = outs[0]
                .iter()
                .zip(&outs[1])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(differing, 0, "tokens {tokens}: {differing} partials differ");
        }
    }

    #[test]
    fn hyb_small_k_multi_b6_l10_matches_cpu() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let (rows, cols, tokens) = (256usize, 512usize, 6usize);
        let cb = HybCodebook::gaussian_for_q(5);
        let q = HybQuantizer::new(10, 6, cb.clone()).unwrap();
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 500.0)
            .collect();
        let rht = Incoherence::with_block(rows, cols, 77, Some(256)).unwrap();
        let w_rot = rht.forward(&w);
        let sigma = (w_rot.iter().map(|v| v * v).sum::<f32>() / w_rot.len() as f32).sqrt();

        let mut tiles_u32 = Vec::new();
        let mut recon_rot = vec![0.0f32; rows * cols];
        for g in 0..(rows / 16) {
            for k in 0..(cols / 16) {
                let mut tile = [0.0f32; 256];
                for r in 0..16 {
                    for c in 0..16 {
                        tile[r * 16 + c] = w_rot[(g * 16 + r) * cols + k * 16 + c];
                    }
                }
                let swz = swizzle_tile_to_mma(&tile);
                let norm: Vec<f32> = swz.iter().map(|&v| v / sigma).collect();
                let words = q.quantize_normalized(&norm).unwrap();
                let dec = decode_hyb_tile_mma_l(&words, 10, 6, &cb, sigma);
                for r in 0..16 {
                    for c in 0..16 {
                        recon_rot[(g * 16 + r) * cols + k * 16 + c] = dec[r * 16 + c];
                    }
                }
                tiles_u32.extend_from_slice(&words);
            }
        }
        let w_rec = rht.inverse(&recon_rot);

        let src = format!(
            "#define HYB_L 10\n#define HYB_B 6\n#define HYB_Q 5\n#define HYB_UNROLL 4\n\
             #define HYB_SKIP_IN_RHT 1\n#define HYB_SKIP_OUT_RHT 0\n\
             #define HYB_MAX_K 8\n#define HYB_VEC_K 8\n{}",
            include_str!("../qtip/hyb_matvec.cu")
        );
        let ptx = compile_ptx_with_opts(
            src,
            CompileOptions {
                arch: Some("compute_120"),
                ..Default::default()
            },
        )
        .unwrap();
        let module = ctx.load_module(ptx).unwrap();
        let r1_enter = module.load_function("hyb_r1_enter").unwrap();
        let func = module.load_function("hyb_small_k_multi").unwrap();

        let x: Vec<f32> = (0..tokens * cols)
            .map(|i| ((i * 37 % 200) as f32 - 100.0) / 100.0)
            .collect();
        let mut d_x = stream.clone_htod(&x).unwrap();
        let d_r1 = stream.clone_htod(rht.col_signs()).unwrap();
        let cols_i = cols as i32;
        unsafe {
            let mut b = stream.launch_builder(&r1_enter);
            b.arg(&mut d_x).arg(&d_r1).arg(&cols_i);
            b.launch(LaunchConfig {
                grid_dim: ((cols / 256) as u32, tokens as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        }
        let d_tiles = stream.clone_htod(&tiles_u32).unwrap();
        let d_lut = stream.clone_htod(&cb.lut_f16x2).unwrap();
        let d_rs = stream.clone_htod(rht.row_signs()).unwrap();
        let d_y = stream.alloc_zeros::<f32>(tokens * rows).unwrap();
        let t_ptr = d_tiles.device_ptr(&stream).0;
        let l_ptr = d_lut.device_ptr(&stream).0;
        let cs_ptr = d_r1.device_ptr(&stream).0;
        let rs_ptr = d_rs.device_ptr(&stream).0;
        let y_ptr = d_y.device_ptr(&stream).0;
        let x_ptr = d_x.device_ptr(&stream).0;
        let scale = sigma / 16.0;
        let (rows_i, rb0, tokens_i, cps_i, zero_u64, zero_i) =
            (rows as i32, 1i32, tokens as i32, 1i32, 0u64, 0i32);
        unsafe {
            let mut b = stream.launch_builder(&func);
            b.arg(&t_ptr).arg(&t_ptr).arg(&t_ptr);
            b.arg(&l_ptr).arg(&l_ptr).arg(&l_ptr);
            b.arg(&cs_ptr).arg(&cs_ptr).arg(&cs_ptr);
            b.arg(&rs_ptr).arg(&rs_ptr).arg(&rs_ptr);
            b.arg(&y_ptr).arg(&y_ptr).arg(&y_ptr);
            b.arg(&scale).arg(&scale).arg(&scale);
            b.arg(&rows_i).arg(&rows_i).arg(&rows_i);
            b.arg(&rb0).arg(&rb0).arg(&x_ptr).arg(&zero_u64);
            b.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64);
            b.arg(&zero_i).arg(&zero_i).arg(&zero_i);
            b.arg(&cols_i).arg(&tokens_i).arg(&cps_i).arg(&zero_u64);
            b.launch(LaunchConfig {
                grid_dim: (1, 2, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        }
        let gpu_y = stream.clone_dtoh(&d_y).unwrap();
        let mut cpu_y = vec![0.0f32; tokens * rows];
        for t in 0..tokens {
            for r in 0..rows {
                cpu_y[t * rows + r] = (0..cols)
                    .map(|c| w_rec[r * cols + c] * x[t * cols + c])
                    .sum();
            }
        }
        let max_err = gpu_y
            .iter()
            .zip(&cpu_y)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_ref = cpu_y.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
        let rel = max_err / max_ref;
        assert!(rel < 2e-3, "B=6 L=10 mismatch: rel={rel:.4e}");
    }

    #[test]
    fn hyb_moe_small_k_and_swiglu_match_cpu() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let (n_experts, used, tokens, d_model, d_ff) = (4usize, 2usize, 3usize, 512usize, 256usize);
        let cb = HybCodebook::gaussian_for_q(5);
        let q = HybQuantizer::new(10, 6, cb.clone()).unwrap();

        let quant_moe = |rows: usize,
                         cols: usize,
                         seed: u64,
                         r1: Option<Vec<f32>>,
                         r1_is_col: bool| {
            let base = Incoherence::with_block(rows, cols, seed, Some(256)).unwrap();
            let rht = match r1 {
                Some(s) if r1_is_col => {
                    Incoherence::with_signs(rows, cols, base.row_signs().to_vec(), s, Some(256))
                        .unwrap()
                }
                Some(s) => {
                    Incoherence::with_signs(rows, cols, s, base.col_signs().to_vec(), Some(256))
                        .unwrap()
                }
                None => base,
            };
            let mut all_tiles = Vec::new();
            let mut scales = Vec::new();
            let mut recs = Vec::new();
            for e in 0..n_experts {
                let w: Vec<f32> = (0..rows * cols)
                    .map(|i| (((i * 7919 + e * 104729) % 1000) as f32 - 500.0) / 500.0)
                    .collect();
                let w_rot = rht.forward(&w);
                let sigma = (w_rot.iter().map(|v| v * v).sum::<f32>() / w_rot.len() as f32).sqrt();
                let mut recon_rot = vec![0.0f32; rows * cols];
                for g in 0..(rows / 16) {
                    for k in 0..(cols / 16) {
                        let mut tile = [0.0f32; 256];
                        for r in 0..16 {
                            for c in 0..16 {
                                tile[r * 16 + c] = w_rot[(g * 16 + r) * cols + k * 16 + c];
                            }
                        }
                        let swz = swizzle_tile_to_mma(&tile);
                        let norm: Vec<f32> = swz.iter().map(|&v| v / sigma).collect();
                        let words = q.quantize_normalized(&norm).unwrap();
                        let dec = decode_hyb_tile_mma_l(&words, 10, 6, &cb, sigma);
                        for r in 0..16 {
                            for c in 0..16 {
                                recon_rot[(g * 16 + r) * cols + k * 16 + c] = dec[r * 16 + c];
                            }
                        }
                        all_tiles.extend_from_slice(&words);
                    }
                }
                recs.push(rht.inverse(&recon_rot));
                scales.push(sigma / 16.0);
            }
            (rht, all_tiles, scales, recs)
        };

        let r1_signs = Incoherence::with_block(d_model, d_model, 111, Some(256))
            .unwrap()
            .col_signs()
            .to_vec();
        let (rht_g, tiles_g, sc_g, rec_g) =
            quant_moe(d_ff, d_model, 222, Some(r1_signs.clone()), true);
        let (rht_u, tiles_u, sc_u, rec_u) =
            quant_moe(d_ff, d_model, 333, Some(r1_signs.clone()), true);
        let (rht_d, tiles_d, sc_d, rec_d) =
            quant_moe(d_model, d_ff, 444, Some(r1_signs.clone()), false);

        let compile = |skip_in: usize, skip_out: usize| {
            let src = format!(
                "#define HYB_L 10\n#define HYB_B 6\n#define HYB_Q 5\n#define HYB_UNROLL 4\n\
                 #define HYB_SKIP_IN_RHT {skip_in}\n#define HYB_SKIP_OUT_RHT {skip_out}\n\
                 #define HYB_MAX_K 8\n#define HYB_VEC_K 8\n{}",
                include_str!("../qtip/hyb_matvec.cu")
            );
            let ptx = compile_ptx_with_opts(
                src,
                CompileOptions {
                    arch: Some("compute_120"),
                    ..Default::default()
                },
            )
            .unwrap();
            ctx.load_module(ptx).unwrap()
        };
        let mod_in = compile(1, 0);
        let mod_out = compile(0, 1);
        let r1_enter = mod_in.load_function("hyb_r1_enter").unwrap();
        let r1_exit = mod_out.load_function("hyb_r1_exit").unwrap();
        let f_group = mod_in.load_function("hyb_moe_group_assignments").unwrap();
        let f_gu = mod_in.load_function("hyb_moe_small_k").unwrap();
        let f_down = mod_out.load_function("hyb_moe_small_k_swiglu").unwrap();

        let x: Vec<f32> = (0..tokens * d_model)
            .map(|i| ((i * 29 % 200) as f32 - 100.0) / 100.0)
            .collect();
        let ids: Vec<i32> = vec![0, 2, 1, 3, 2, 0];
        let total_assigns = tokens * used;
        let mut d_x = stream.clone_htod(&x).unwrap();
        let d_r1 = stream.clone_htod(&r1_signs).unwrap();
        let d_ids = stream.clone_htod(&ids).unwrap();
        let d_lut = stream.clone_htod(&cb.lut_f16x2).unwrap();

        let d_ge = stream.alloc_zeros::<i32>(MOE_MAX_ASSIGNS).unwrap();
        let d_go = stream.alloc_zeros::<i32>(MOE_MAX_ASSIGNS + 1).unwrap();
        let d_ga = stream.alloc_zeros::<i32>(MOE_MAX_ASSIGNS).unwrap();
        let d_ng = stream.alloc_zeros::<i32>(1).unwrap();

        let d_tg = stream.clone_htod(&tiles_g).unwrap();
        let d_tu = stream.clone_htod(&tiles_u).unwrap();
        let d_td = stream.clone_htod(&tiles_d).unwrap();
        let d_sg = stream.clone_htod(&sc_g).unwrap();
        let d_su = stream.clone_htod(&sc_u).unwrap();
        let d_sd = stream.clone_htod(&sc_d).unwrap();
        let d_rg = stream.clone_htod(rht_g.row_signs()).unwrap();
        let d_ru = stream.clone_htod(rht_u.row_signs()).unwrap();
        let d_cd = stream.clone_htod(rht_d.col_signs()).unwrap();

        let d_yg = stream.alloc_zeros::<f32>(total_assigns * d_ff).unwrap();
        let d_yu = stream.alloc_zeros::<f32>(total_assigns * d_ff).unwrap();
        let mut d_yd = stream.alloc_zeros::<f32>(total_assigns * d_model).unwrap();

        let (d_model_i, d_ff_i, used_i, rb0_i, total_i) = (
            d_model as i32,
            d_ff as i32,
            used as i32,
            (d_ff / 256) as i32,
            total_assigns as i32,
        );
        unsafe {
            let mut b = stream.launch_builder(&r1_enter);
            b.arg(&mut d_x).arg(&d_r1).arg(&d_model_i);
            b.launch(LaunchConfig {
                grid_dim: ((d_model / 256) as u32, tokens as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();

            let (tg, tu, td) = (
                d_tg.device_ptr(&stream).0,
                d_tu.device_ptr(&stream).0,
                d_td.device_ptr(&stream).0,
            );
            let lut = d_lut.device_ptr(&stream).0;
            let (sg, su, sd) = (
                d_sg.device_ptr(&stream).0,
                d_su.device_ptr(&stream).0,
                d_sd.device_ptr(&stream).0,
            );
            let (rg, ru, cd, r1p) = (
                d_rg.device_ptr(&stream).0,
                d_ru.device_ptr(&stream).0,
                d_cd.device_ptr(&stream).0,
                d_r1.device_ptr(&stream).0,
            );
            let (yg, yu, yd) = (
                d_yg.device_ptr(&stream).0,
                d_yu.device_ptr(&stream).0,
                d_yd.device_ptr(&stream).0,
            );
            let (xp, idsp) = (d_x.device_ptr(&stream).0, d_ids.device_ptr(&stream).0);
            let (ge, go, ga, ng) = (
                d_ge.device_ptr(&stream).0,
                d_go.device_ptr(&stream).0,
                d_ga.device_ptr(&stream).0,
                d_ng.device_ptr(&stream).0,
            );

            let mut bg = stream.launch_builder(&f_group);
            bg.arg(&idsp)
                .arg(&total_i)
                .arg(&ge)
                .arg(&go)
                .arg(&ga)
                .arg(&ng);
            bg.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();

            // Gate+Up with splits=2 (d_model=512 -> 2 chunks, cps=1)
            let (cps_gu, splits_gu, null_u64, ta_i) = (1i32, 2i32, 0u64, total_assigns as i32);
            let mut b1 = stream.launch_builder(&f_gu);
            b1.arg(&tg).arg(&tu).arg(&lut).arg(&lut);
            b1.arg(&sg).arg(&su).arg(&r1p).arg(&r1p).arg(&rg).arg(&ru);
            b1.arg(&yg).arg(&yu).arg(&d_ff_i).arg(&d_ff_i).arg(&rb0_i);
            b1.arg(&xp)
                .arg(&ge)
                .arg(&go)
                .arg(&ga)
                .arg(&ng)
                .arg(&d_model_i)
                .arg(&used_i)
                .arg(&cps_gu)
                .arg(&splits_gu)
                .arg(&null_u64)
                .arg(&ta_i);
            b1.launch(LaunchConfig {
                grid_dim: ((2 * d_ff / 256) as u32, total_assigns as u32, splits_gu as u32),
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();

            // Down with splits=1 (d_ff=256 -> 1 chunk, cps=1)
            let (cps_d, splits_d) = (1i32, 1i32);
            let mut b2 = stream.launch_builder(&f_down);
            b2.arg(&td).arg(&lut).arg(&sd).arg(&cd).arg(&r1p).arg(&yd);
            b2.arg(&d_model_i)
                .arg(&yg)
                .arg(&yu)
                .arg(&ge)
                .arg(&go)
                .arg(&ga)
                .arg(&ng)
                .arg(&d_ff_i)
                .arg(&used_i)
                .arg(&cps_d)
                .arg(&splits_d)
                .arg(&null_u64)
                .arg(&ta_i);
            b2.launch(LaunchConfig {
                grid_dim: ((d_model / 256) as u32, total_assigns as u32, splits_d as u32),
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();

            let mut b3 = stream.launch_builder(&r1_exit);
            b3.arg(&mut d_yd).arg(&d_r1).arg(&d_model_i);
            b3.launch(LaunchConfig {
                grid_dim: ((d_model / 256) as u32, total_assigns as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        }
        let gpu_yd = stream.clone_dtoh(&d_yd).unwrap();
        let mut cpu_yd = vec![0.0f32; total_assigns * d_model];
        for assign in 0..total_assigns {
            let tok = assign / used;
            let e = ids[assign] as usize;
            let mut g_out = vec![0.0f32; d_ff];
            let mut u_out = vec![0.0f32; d_ff];
            for r in 0..d_ff {
                g_out[r] = (0..d_model)
                    .map(|c| rec_g[e][r * d_model + c] * x[tok * d_model + c])
                    .sum();
                u_out[r] = (0..d_model)
                    .map(|c| rec_u[e][r * d_model + c] * x[tok * d_model + c])
                    .sum();
            }
            for r in 0..d_model {
                cpu_yd[assign * d_model + r] = (0..d_ff)
                    .map(|c| {
                        let act = g_out[c] / (1.0 + (-g_out[c]).exp()) * u_out[c];
                        rec_d[e][r * d_ff + c] * act
                    })
                    .sum();
            }
        }
        let max_err = gpu_yd
            .iter()
            .zip(&cpu_yd)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_ref = cpu_yd.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
        let rel = max_err / max_ref;
        assert!(rel < 2e-3, "MoE HYB B=6 L=10 mismatch: rel={rel:.4e}");
    }

    #[test]
    fn hyb_moe_grouped_duplicates_and_split_k_match_cpu() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        // 12 experts, top-8, tokens=8 (64 assigns with heavy duplicates -> g_len up to 8)
        // plus a second check with tokens=12, used=4 (48 assigns where expert 0 appears 12 times -> sub-group split 8+4!).
        let (n_experts, d_model, d_ff) = (12usize, 1024usize, 512usize);
        let cb = HybCodebook::gaussian_for_q(5);
        let q = HybQuantizer::new(10, 6, cb.clone()).unwrap();

        let quant_moe = |rows: usize,
                         cols: usize,
                         seed: u64,
                         r1: Option<Vec<f32>>,
                         r1_is_col: bool| {
            let base = Incoherence::with_block(rows, cols, seed, Some(256)).unwrap();
            let rht = match r1 {
                Some(s) if r1_is_col => {
                    Incoherence::with_signs(rows, cols, base.row_signs().to_vec(), s, Some(256))
                        .unwrap()
                }
                Some(s) => {
                    Incoherence::with_signs(rows, cols, s, base.col_signs().to_vec(), Some(256))
                        .unwrap()
                }
                None => base,
            };
            let mut all_tiles = Vec::new();
            let mut scales = Vec::new();
            let mut recs = Vec::new();
            for e in 0..n_experts {
                let w: Vec<f32> = (0..rows * cols)
                    .map(|i| (((i * 6151 + e * 99991) % 1000) as f32 - 500.0) / 500.0)
                    .collect();
                let w_rot = rht.forward(&w);
                let sigma = (w_rot.iter().map(|v| v * v).sum::<f32>() / w_rot.len() as f32).sqrt();
                let mut recon_rot = vec![0.0f32; rows * cols];
                for g in 0..(rows / 16) {
                    for k in 0..(cols / 16) {
                        let mut tile = [0.0f32; 256];
                        for r in 0..16 {
                            for c in 0..16 {
                                tile[r * 16 + c] = w_rot[(g * 16 + r) * cols + k * 16 + c];
                            }
                        }
                        let swz = swizzle_tile_to_mma(&tile);
                        let norm: Vec<f32> = swz.iter().map(|&v| v / sigma).collect();
                        let words = q.quantize_normalized(&norm).unwrap();
                        let dec = decode_hyb_tile_mma_l(&words, 10, 6, &cb, sigma);
                        for r in 0..16 {
                            for c in 0..16 {
                                recon_rot[(g * 16 + r) * cols + k * 16 + c] = dec[r * 16 + c];
                            }
                        }
                        all_tiles.extend_from_slice(&words);
                    }
                }
                recs.push(rht.inverse(&recon_rot));
                scales.push(sigma / 16.0);
            }
            (rht, all_tiles, scales, recs)
        };

        let r1_signs = Incoherence::with_block(d_model, d_model, 555, Some(256))
            .unwrap()
            .col_signs()
            .to_vec();
        let (rht_g, tiles_g, sc_g, rec_g) =
            quant_moe(d_ff, d_model, 666, Some(r1_signs.clone()), true);
        let (rht_u, tiles_u, sc_u, rec_u) =
            quant_moe(d_ff, d_model, 777, Some(r1_signs.clone()), true);
        let (rht_d, tiles_d, sc_d, rec_d) =
            quant_moe(d_model, d_ff, 888, Some(r1_signs.clone()), false);

        let compile = |skip_in: usize, skip_out: usize| {
            let src = format!(
                "#define HYB_L 10\n#define HYB_B 6\n#define HYB_Q 5\n#define HYB_UNROLL 4\n\
                 #define HYB_SKIP_IN_RHT {skip_in}\n#define HYB_SKIP_OUT_RHT {skip_out}\n\
                 #define HYB_MAX_K 8\n#define HYB_VEC_K 8\n{}",
                include_str!("../qtip/hyb_matvec.cu")
            );
            let ptx = compile_ptx_with_opts(
                src,
                CompileOptions {
                    arch: Some("compute_120"),
                    ..Default::default()
                },
            )
            .unwrap();
            ctx.load_module(ptx).unwrap()
        };
        let mod_in = compile(1, 0);
        let mod_out = compile(0, 1);
        let r1_enter = mod_in.load_function("hyb_r1_enter").unwrap();
        let r1_exit = mod_out.load_function("hyb_r1_exit").unwrap();
        let f_group = mod_in.load_function("hyb_moe_group_assignments").unwrap();
        let f_gu = mod_in.load_function("hyb_moe_small_k").unwrap();
        let f_down = mod_out.load_function("hyb_moe_small_k_swiglu").unwrap();

        let d_r1 = stream.clone_htod(&r1_signs).unwrap();
        let d_lut = stream.clone_htod(&cb.lut_f16x2).unwrap();
        let d_ge = stream.alloc_zeros::<i32>(MOE_MAX_ASSIGNS).unwrap();
        let d_go = stream.alloc_zeros::<i32>(MOE_MAX_ASSIGNS + 1).unwrap();
        let d_ga = stream.alloc_zeros::<i32>(MOE_MAX_ASSIGNS).unwrap();
        let d_ng = stream.alloc_zeros::<i32>(1).unwrap();
        let d_tg = stream.clone_htod(&tiles_g).unwrap();
        let d_tu = stream.clone_htod(&tiles_u).unwrap();
        let d_td = stream.clone_htod(&tiles_d).unwrap();
        let d_sg = stream.clone_htod(&sc_g).unwrap();
        let d_su = stream.clone_htod(&sc_u).unwrap();
        let d_sd = stream.clone_htod(&sc_d).unwrap();
        let d_rg = stream.clone_htod(rht_g.row_signs()).unwrap();
        let d_ru = stream.clone_htod(rht_u.row_signs()).unwrap();
        let d_cd = stream.clone_htod(rht_d.col_signs()).unwrap();

        let run_case = |tokens: usize, used: usize, ids: &[i32], splits_gu: i32, splits_d: i32| {
            let total_assigns = tokens * used;
            let x: Vec<f32> = (0..tokens * d_model)
                .map(|i| ((i * 41 % 200) as f32 - 100.0) / 100.0)
                .collect();
            let mut d_x = stream.clone_htod(&x).unwrap();
            let d_ids = stream.clone_htod(ids).unwrap();
            // Pre-poison output buffers when splits == 1 to verify direct store overwrites!
            let init_gu = if splits_gu == 1 { 1234.5f32 } else { 0.0f32 };
            let init_d = if splits_d == 1 { -987.25f32 } else { 0.0f32 };
            let d_yg = stream.clone_htod(&vec![init_gu; total_assigns * d_ff]).unwrap();
            let d_yu = stream.clone_htod(&vec![init_gu; total_assigns * d_ff]).unwrap();
            let mut d_yd = stream.clone_htod(&vec![init_d; total_assigns * d_model]).unwrap();

            let (d_model_i, d_ff_i, used_i, rb0_i, total_i) = (
                d_model as i32,
                d_ff as i32,
                used as i32,
                (d_ff / 256) as i32,
                total_assigns as i32,
            );
            let cps_gu = ((d_model / 256) as i32 + splits_gu - 1) / splits_gu;
            let cps_d = ((d_ff / 256) as i32 + splits_d - 1) / splits_d;

            unsafe {
                let mut b = stream.launch_builder(&r1_enter);
                b.arg(&mut d_x).arg(&d_r1).arg(&d_model_i);
                b.launch(LaunchConfig {
                    grid_dim: ((d_model / 256) as u32, tokens as u32, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();

                let (tg, tu, td) = (
                    d_tg.device_ptr(&stream).0,
                    d_tu.device_ptr(&stream).0,
                    d_td.device_ptr(&stream).0,
                );
                let lut = d_lut.device_ptr(&stream).0;
                let (sg, su, sd) = (
                    d_sg.device_ptr(&stream).0,
                    d_su.device_ptr(&stream).0,
                    d_sd.device_ptr(&stream).0,
                );
                let (rg, ru, cd, r1p) = (
                    d_rg.device_ptr(&stream).0,
                    d_ru.device_ptr(&stream).0,
                    d_cd.device_ptr(&stream).0,
                    d_r1.device_ptr(&stream).0,
                );
                let (yg, yu, yd) = (
                    d_yg.device_ptr(&stream).0,
                    d_yu.device_ptr(&stream).0,
                    d_yd.device_ptr(&stream).0,
                );
                let (xp, idsp) = (d_x.device_ptr(&stream).0, d_ids.device_ptr(&stream).0);
                let (ge, go, ga, ng) = (
                    d_ge.device_ptr(&stream).0,
                    d_go.device_ptr(&stream).0,
                    d_ga.device_ptr(&stream).0,
                    d_ng.device_ptr(&stream).0,
                );

                let mut bg = stream.launch_builder(&f_group);
                bg.arg(&idsp)
                    .arg(&total_i)
                    .arg(&ge)
                    .arg(&go)
                    .arg(&ga)
                    .arg(&ng);
                bg.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();

                let (null_u64, ta_i) = (0u64, total_assigns as i32);
                let mut b1 = stream.launch_builder(&f_gu);
                b1.arg(&tg).arg(&tu).arg(&lut).arg(&lut);
                b1.arg(&sg).arg(&su).arg(&r1p).arg(&r1p).arg(&rg).arg(&ru);
                b1.arg(&yg).arg(&yu).arg(&d_ff_i).arg(&d_ff_i).arg(&rb0_i);
                b1.arg(&xp)
                    .arg(&ge)
                    .arg(&go)
                    .arg(&ga)
                    .arg(&ng)
                    .arg(&d_model_i)
                    .arg(&used_i)
                    .arg(&cps_gu)
                    .arg(&splits_gu)
                    .arg(&null_u64)
                    .arg(&ta_i);
                b1.launch(LaunchConfig {
                    grid_dim: (
                        (2 * d_ff / 256) as u32,
                        total_assigns as u32,
                        splits_gu as u32,
                    ),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();

                let mut b2 = stream.launch_builder(&f_down);
                b2.arg(&td).arg(&lut).arg(&sd).arg(&cd).arg(&r1p).arg(&yd);
                b2.arg(&d_model_i)
                    .arg(&yg)
                    .arg(&yu)
                    .arg(&ge)
                    .arg(&go)
                    .arg(&ga)
                    .arg(&ng)
                    .arg(&d_ff_i)
                    .arg(&used_i)
                    .arg(&cps_d)
                    .arg(&splits_d)
                    .arg(&null_u64)
                    .arg(&ta_i);
                b2.launch(LaunchConfig {
                    grid_dim: (
                        (d_model / 256) as u32,
                        total_assigns as u32,
                        splits_d as u32,
                    ),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();

                let mut b3 = stream.launch_builder(&r1_exit);
                b3.arg(&mut d_yd).arg(&d_r1).arg(&d_model_i);
                b3.launch(LaunchConfig {
                    grid_dim: ((d_model / 256) as u32, total_assigns as u32, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            }

            let gpu_yd = stream.clone_dtoh(&d_yd).unwrap();
            let mut cpu_yd = vec![0.0f32; total_assigns * d_model];
            for assign in 0..total_assigns {
                let tok = assign / used;
                let e = ids[assign] as usize;
                let mut g_out = vec![0.0f32; d_ff];
                let mut u_out = vec![0.0f32; d_ff];
                for r in 0..d_ff {
                    g_out[r] = (0..d_model)
                        .map(|c| rec_g[e][r * d_model + c] * x[tok * d_model + c])
                        .sum();
                    u_out[r] = (0..d_model)
                        .map(|c| rec_u[e][r * d_model + c] * x[tok * d_model + c])
                        .sum();
                }
                for r in 0..d_model {
                    cpu_yd[assign * d_model + r] = (0..d_ff)
                        .map(|c| {
                            let act = g_out[c] / (1.0 + (-g_out[c]).exp()) * u_out[c];
                            rec_d[e][r * d_ff + c] * act
                        })
                        .sum();
                }
            }
            let max_err = gpu_yd
                .iter()
                .zip(&cpu_yd)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_ref = cpu_yd.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let rel = max_err / max_ref;
            assert!(
                rel < 2e-3,
                "MoE grouped (tokens={tokens}, used={used}, splits_gu={splits_gu}, splits_d={splits_d}) mismatch: rel={rel:.4e}"
            );
        };

        // Case 1: tokens=8, used=8 with heavy duplicates across tokens (splits=1 and splits>1).
        let ids_8x8: Vec<i32> = (0..64)
            .map(|i| {
                let tok = i / 8;
                let slot = i % 8;
                // Experts 0, 1, 2 hit by all 8 tokens (g_len=8); others hit by 2..6 tokens.
                if slot < 3 {
                    slot as i32
                } else {
                    (3 + (tok + slot * 3) % (n_experts - 3)) as i32
                }
            })
            .collect();
        run_case(8, 8, &ids_8x8, 1, 1);
        run_case(8, 8, &ids_8x8, 4, 2);

        // Case 2: tokens=12, used=4 where expert 0 appears 12 times (> 8 -> splits into 8 + 4 sub-groups!).
        let ids_12x4: Vec<i32> = (0..48)
            .map(|i| {
                let tok = i / 4;
                let slot = i % 4;
                if slot == 0 {
                    0
                } else {
                    (1 + (tok + slot * 2) % (n_experts - 1)) as i32
                }
            })
            .collect();
        run_case(12, 4, &ids_12x4, 1, 1);
        run_case(12, 4, &ids_12x4, 2, 2);
    }

    #[test]
    #[ignore]
    fn bench_qwen3_30b_a3b_moe_hyb() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        // Qwen3-30B-A3B MoE FFN dimensions: 128 experts, top-8, d_model=2048, d_ff=768, B=6 L=10 Q=5.
        let (n_experts, used, d_model, d_ff) = (128usize, 8usize, 2048usize, 768usize);
        let words_per_tile = 24usize; // B=6 -> 128 * 6 / 32 = 24 u32/tile
        let gu_tiles_words = n_experts * (d_ff / 16) * (d_model / 16) * words_per_tile;
        let d_tiles_words = n_experts * (d_model / 16) * (d_ff / 16) * words_per_tile;

        let compile = |skip_in: usize, skip_out: usize| {
            let src = format!(
                "#define HYB_L 10\n#define HYB_B 6\n#define HYB_Q 5\n#define HYB_UNROLL 4\n\
                 #define HYB_SKIP_IN_RHT {skip_in}\n#define HYB_SKIP_OUT_RHT {skip_out}\n\
                 #define HYB_MAX_K 8\n#define HYB_VEC_K 8\n{}",
                include_str!("../qtip/hyb_matvec.cu")
            );
            let ptx = compile_ptx_with_opts(
                src,
                CompileOptions {
                    arch: Some("compute_120"),
                    ..Default::default()
                },
            )
            .unwrap();
            ctx.load_module(ptx).unwrap()
        };
        let mod_in = compile(1, 0);
        let mod_out = compile(0, 1);
        let f_group = mod_in.load_function("hyb_moe_group_assignments").unwrap();
        let f_gu = mod_in.load_function("hyb_moe_small_k").unwrap();
        let f_down = mod_out.load_function("hyb_moe_small_k_swiglu").unwrap();

        let cb = HybCodebook::gaussian_for_q(5);
        let d_lut = stream.clone_htod(&cb.lut_f16x2).unwrap();
        let d_tg = stream.alloc_zeros::<u32>(gu_tiles_words).unwrap();
        let d_tu = stream.alloc_zeros::<u32>(gu_tiles_words).unwrap();
        let d_td = stream.alloc_zeros::<u32>(d_tiles_words).unwrap();
        let d_sg = stream.clone_htod(&vec![0.01f32; n_experts]).unwrap();
        let d_su = stream.clone_htod(&vec![0.01f32; n_experts]).unwrap();
        let d_sd = stream.clone_htod(&vec![0.01f32; n_experts]).unwrap();
        let d_r1 = stream.clone_htod(&vec![1.0f32; d_model]).unwrap();
        let d_rg = stream.clone_htod(&vec![1.0f32; d_ff]).unwrap();
        let d_ru = stream.clone_htod(&vec![1.0f32; d_ff]).unwrap();
        let d_cd = stream.clone_htod(&vec![1.0f32; d_ff]).unwrap();
        let d_ge = stream.alloc_zeros::<i32>(MOE_MAX_ASSIGNS).unwrap();
        let d_go = stream.alloc_zeros::<i32>(MOE_MAX_ASSIGNS + 1).unwrap();
        let d_ga = stream.alloc_zeros::<i32>(MOE_MAX_ASSIGNS).unwrap();
        let d_ng = stream.alloc_zeros::<i32>(1).unwrap();

        for &(label, tokens, unique_pool) in &[
            ("B=1 (8 unique experts)", 1usize, 128usize),
            ("k=8 (uniform 128-pool, ~50 unique)", 8usize, 128usize),
            ("k=8 (realistic skewed, 32 unique)", 8usize, 32usize),
        ] {
            let total_assigns = tokens * used;
            // Deterministic pseudo-random top-8 expert IDs per token (distinct within each token).
            let mut ids = Vec::with_capacity(total_assigns);
            let mut rng = 0x1234_5678_9abc_def0u64 ^ (tokens as u64 * 17) ^ (unique_pool as u64);
            for _ in 0..tokens {
                let mut picked = Vec::with_capacity(used);
                while picked.len() < used {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let e = ((rng >> 33) as usize % unique_pool) as i32;
                    if !picked.contains(&e) {
                        picked.push(e);
                    }
                }
                ids.extend_from_slice(&picked);
            }
            let d_ids = stream.clone_htod(&ids).unwrap();
            let d_x = stream.clone_htod(&vec![0.1f32; tokens * d_model]).unwrap();
            let d_yg = stream.alloc_zeros::<f32>(total_assigns * d_ff).unwrap();
            let d_yu = stream.alloc_zeros::<f32>(total_assigns * d_ff).unwrap();
            let d_yd = stream.alloc_zeros::<f32>(total_assigns * d_model).unwrap();

            let rb_gu = 2 * (d_ff / 256);
            let ch_gu = d_model / 256;
            let splits_gu = (340usize / (rb_gu * total_assigns).max(1)).clamp(1, ch_gu);
            let cps_gu = ch_gu.div_ceil(splits_gu);
            let splits_gu = ch_gu.div_ceil(cps_gu);

            let rb_d = d_model / 256;
            let ch_d = d_ff / 256;
            let splits_d = (340usize / (rb_d * total_assigns).max(1)).clamp(1, ch_d);
            let cps_d = ch_d.div_ceil(splits_d);
            let splits_d = ch_d.div_ceil(cps_d);

            let (tg, tu, td) = (
                d_tg.device_ptr(&stream).0,
                d_tu.device_ptr(&stream).0,
                d_td.device_ptr(&stream).0,
            );
            let lut = d_lut.device_ptr(&stream).0;
            let (sg, su, sd) = (
                d_sg.device_ptr(&stream).0,
                d_su.device_ptr(&stream).0,
                d_sd.device_ptr(&stream).0,
            );
            let (rg, ru, cd, r1p) = (
                d_rg.device_ptr(&stream).0,
                d_ru.device_ptr(&stream).0,
                d_cd.device_ptr(&stream).0,
                d_r1.device_ptr(&stream).0,
            );
            let (yg, yu, yd) = (
                d_yg.device_ptr(&stream).0,
                d_yu.device_ptr(&stream).0,
                d_yd.device_ptr(&stream).0,
            );
            let (xp, idsp) = (d_x.device_ptr(&stream).0, d_ids.device_ptr(&stream).0);
            let (ge, go, ga, ng) = (
                d_ge.device_ptr(&stream).0,
                d_go.device_ptr(&stream).0,
                d_ga.device_ptr(&stream).0,
                d_ng.device_ptr(&stream).0,
            );
            let (d_model_i, d_ff_i, used_i, rb0_i, total_i) = (
                d_model as i32,
                d_ff as i32,
                used as i32,
                (d_ff / 256) as i32,
                total_assigns as i32,
            );
            let (cps_gu_i, splits_gu_i, cps_d_i, splits_d_i) =
                (cps_gu as i32, splits_gu as i32, cps_d as i32, splits_d as i32);

            let launch_once = || unsafe {
                let mut bg = stream.launch_builder(&f_group);
                bg.arg(&idsp)
                    .arg(&total_i)
                    .arg(&ge)
                    .arg(&go)
                    .arg(&ga)
                    .arg(&ng);
                bg.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();

                if splits_gu > 1 {
                    cudarc::driver::result::memset_d8_async(
                        yg,
                        0,
                        total_assigns * d_ff * std::mem::size_of::<f32>(),
                        stream.cu_stream(),
                    )
                    .unwrap();
                    cudarc::driver::result::memset_d8_async(
                        yu,
                        0,
                        total_assigns * d_ff * std::mem::size_of::<f32>(),
                        stream.cu_stream(),
                    )
                    .unwrap();
                }
                let (null_u64, ta_i) = (0u64, total_assigns as i32);
                let mut b1 = stream.launch_builder(&f_gu);
                b1.arg(&tg).arg(&tu).arg(&lut).arg(&lut);
                b1.arg(&sg).arg(&su).arg(&r1p).arg(&r1p).arg(&rg).arg(&ru);
                b1.arg(&yg).arg(&yu).arg(&d_ff_i).arg(&d_ff_i).arg(&rb0_i);
                b1.arg(&xp)
                    .arg(&ge)
                    .arg(&go)
                    .arg(&ga)
                    .arg(&ng)
                    .arg(&d_model_i)
                    .arg(&used_i)
                    .arg(&cps_gu_i)
                    .arg(&splits_gu_i)
                    .arg(&null_u64)
                    .arg(&ta_i);
                b1.launch(LaunchConfig {
                    grid_dim: (rb_gu as u32, total_assigns as u32, splits_gu as u32),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();

                if splits_d > 1 {
                    cudarc::driver::result::memset_d8_async(
                        yd,
                        0,
                        total_assigns * d_model * std::mem::size_of::<f32>(),
                        stream.cu_stream(),
                    )
                    .unwrap();
                }
                let mut b2 = stream.launch_builder(&f_down);
                b2.arg(&td).arg(&lut).arg(&sd).arg(&cd).arg(&r1p).arg(&yd);
                b2.arg(&d_model_i)
                    .arg(&yg)
                    .arg(&yu)
                    .arg(&ge)
                    .arg(&go)
                    .arg(&ga)
                    .arg(&ng)
                    .arg(&d_ff_i)
                    .arg(&used_i)
                    .arg(&cps_d_i)
                    .arg(&splits_d_i)
                    .arg(&null_u64)
                    .arg(&ta_i);
                b2.launch(LaunchConfig {
                    grid_dim: (rb_d as u32, total_assigns as u32, splits_d as u32),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            };

            // Warmup
            for _ in 0..20 {
                launch_once();
            }
            stream.synchronize().unwrap();
            let ng_host = stream.clone_dtoh(&d_ng).unwrap()[0];

            let iters = 200usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                launch_once();
            }
            stream.synchronize().unwrap();
            let us_per_layer = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let ms_48_layers = us_per_layer * 48.0 / 1000.0;
            println!(
                "[MoE HYB Q=5] {label}: groups={ng_host}, splits=(gu:{splits_gu}, d:{splits_d}) -> {us_per_layer:.2} us/layer, 48-layer={ms_48_layers:.3} ms"
            );
        }
    }

    #[test]
    fn hyb_imma_prefill_matches_hmma_across_b4_b6_and_rht_modes() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let cb = HybCodebook::gaussian_for_q(5);
        let (lut_i8_words, lut_i8_scale) = pack_lut_i8(&cb.lut_f16x2);
        let d_lut_f16 = stream.clone_htod(&cb.lut_f16x2).unwrap();
        let d_lut_i8 = stream.clone_htod(&lut_i8_words).unwrap();

        let (rows, cols) = (512usize, 512usize);
        let rht = Incoherence::with_block(rows, cols, 20261208, Some(256)).unwrap();
        let d_cs = stream.clone_htod(rht.col_signs()).unwrap();
        let d_rs = stream.clone_htod(rht.row_signs()).unwrap();
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 500.0)
            .collect();
        let w_rot = rht.forward(&w);
        let sigma = (w_rot.iter().map(|v| v * v).sum::<f32>() / w_rot.len() as f32).sqrt();

        for &pair_bits in &[4u32, 6u32] {
            let state_bits = if pair_bits == 6 { 12u32 } else { 12u32 };
            let q = HybQuantizer::new(state_bits, pair_bits, cb.clone()).unwrap();
            let mut tiles_u32 = Vec::new();
            for g in 0..(rows / 16) {
                for k in 0..(cols / 16) {
                    let mut tile = [0.0f32; 256];
                    for r in 0..16 {
                        for c in 0..16 {
                            tile[r * 16 + c] = w_rot[(g * 16 + r) * cols + k * 16 + c];
                        }
                    }
                    let swz = swizzle_tile_to_mma(&tile);
                    let norm: Vec<f32> = swz.iter().map(|&v| v / sigma).collect();
                    tiles_u32.extend_from_slice(&q.quantize_normalized(&norm).unwrap());
                }
            }
            let d_tiles = stream.clone_htod(&tiles_u32).unwrap();

            for &(skip_in, skip_out, swiglu) in &[
                (true, false, false),
                (false, true, false),
                (false, true, true),
                (false, false, false),
                (true, true, false),
            ] {
                let src = format!(
                    "#define HYB_L {state_bits}\n#define HYB_B {pair_bits}\n#define HYB_Q 5\n\
                     #define HYB_UNROLL 4\n#define HYB_SKIP_IN_RHT {}\n#define HYB_SKIP_OUT_RHT {}\n\
                     #define HYB_MAX_K 8\n#define HYB_VEC_K 8\n{}",
                    usize::from(skip_in),
                    usize::from(skip_out),
                    include_str!("../qtip/hyb_matvec.cu")
                );
                let ptx = compile_ptx_with_opts(
                    src,
                    CompileOptions {
                        arch: Some("compute_120"),
                        ..Default::default()
                    },
                )
                .unwrap();
                let module = ctx.load_module(ptx).unwrap();
                let prep_f16 = module.load_function("hyb_prep_input_f16").unwrap();
                let prep_f16_sw = module.load_function("hyb_prep_input_f16_swiglu").unwrap();
                let mma32 = module.load_function("hyb_matmul_mma32_multi").unwrap();
                let mma64 = module.load_function("hyb_matmul_mma64_multi").unwrap();
                let prep_i8 = module.load_function("hyb_prep_input_i8").unwrap();
                let prep_i8_sw = module.load_function("hyb_prep_input_i8_swiglu").unwrap();
                let imma32 = module.load_function("hyb_matmul_imma32_multi").unwrap();
                let imma32_splitk = module
                    .load_function("hyb_matmul_imma32_splitk_multi")
                    .unwrap();
                let splitk_reduce = module.load_function("hyb_splitk_reduce_multi").unwrap();
                let imma64 = module.load_function("hyb_matmul_imma64_multi").unwrap();
                let imma128 = module.load_function("hyb_matmul_imma128_multi").unwrap();

                for &tokens in &[32usize, 64, 128, 300] {
                    let x: Vec<f32> = (0..tokens * cols)
                        .map(|i| ((i * 41 % 251) as f32 - 125.0) / 100.0)
                        .collect();
                    let x_up: Vec<f32> = (0..tokens * cols)
                        .map(|i| ((i * 67 % 251) as f32 - 125.0) / 100.0)
                        .collect();
                    let d_x = stream.clone_htod(&x).unwrap();
                    let d_xu = stream.clone_htod(&x_up).unwrap();
                    let d_xr_f16 = stream.alloc_zeros::<u16>(tokens * cols).unwrap();
                    let d_xr_i8 = stream.alloc_zeros::<i8>(tokens * cols).unwrap();
                    let d_xr_sc = stream.alloc_zeros::<f32>(tokens * (cols / 64)).unwrap();
                    let d_y_hmma = stream.alloc_zeros::<f32>(tokens * rows).unwrap();

                    let (t_ptr, lf_ptr, li_ptr) = (
                        d_tiles.device_ptr(&stream).0,
                        d_lut_f16.device_ptr(&stream).0,
                        d_lut_i8.device_ptr(&stream).0,
                    );
                    let (cs_ptr, rs_ptr) = (d_cs.device_ptr(&stream).0, d_rs.device_ptr(&stream).0);
                    let (x_ptr, xu_ptr) = (d_x.device_ptr(&stream).0, d_xu.device_ptr(&stream).0);
                    let (xrf_ptr, xri_ptr, xrs_ptr) = (
                        d_xr_f16.device_ptr(&stream).0,
                        d_xr_i8.device_ptr(&stream).0,
                        d_xr_sc.device_ptr(&stream).0,
                    );
                    let yh_ptr = d_y_hmma.device_ptr(&stream).0;
                    let scale = sigma / 16.0;
                    let scale_i8 = scale * lut_i8_scale;
                    let (rows_i, cols_i, tokens_i, rb0) =
                        (rows as i32, cols as i32, tokens as i32, (rows / 256) as i32);
                    let prep_gx = (cols / 256).div_ceil(8) as u32;

                    unsafe {
                        if swiglu {
                            let mut bp = stream.launch_builder(&prep_f16_sw);
                            bp.arg(&x_ptr).arg(&xu_ptr).arg(&cs_ptr).arg(&xrf_ptr).arg(&cols_i);
                            bp.launch(LaunchConfig {
                                grid_dim: (prep_gx, tokens as u32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                            .unwrap();
                        } else {
                            let mut bp = stream.launch_builder(&prep_f16);
                            bp.arg(&x_ptr).arg(&cs_ptr).arg(&xrf_ptr).arg(&cols_i);
                            bp.launch(LaunchConfig {
                                grid_dim: (prep_gx, tokens as u32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                            .unwrap();
                        }
                        let (bn_h, fn_h) = if tokens < 128 {
                            (32usize, &mma32)
                        } else {
                            (64usize, &mma64)
                        };
                        let mut bm = stream.launch_builder(fn_h);
                        bm.arg(&t_ptr).arg(&t_ptr).arg(&t_ptr);
                        bm.arg(&lf_ptr).arg(&lf_ptr).arg(&lf_ptr);
                        bm.arg(&rs_ptr).arg(&rs_ptr).arg(&rs_ptr);
                        bm.arg(&yh_ptr).arg(&yh_ptr).arg(&yh_ptr);
                        bm.arg(&scale).arg(&scale).arg(&scale);
                        bm.arg(&rows_i).arg(&rows_i).arg(&rows_i);
                        bm.arg(&rb0).arg(&rb0).arg(&xrf_ptr).arg(&cols_i).arg(&tokens_i);
                        bm.launch(LaunchConfig {
                            grid_dim: ((rows / 256) as u32, tokens.div_ceil(bn_h) as u32, 1),
                            block_dim: (512, 1, 1),
                            shared_mem_bytes: 0,
                        })
                        .unwrap();

                        if swiglu {
                            let mut bp = stream.launch_builder(&prep_i8_sw);
                            bp.arg(&x_ptr)
                                .arg(&xu_ptr)
                                .arg(&cs_ptr)
                                .arg(&xri_ptr)
                                .arg(&xrs_ptr)
                                .arg(&cols_i);
                            bp.launch(LaunchConfig {
                                grid_dim: (prep_gx, tokens as u32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                            .unwrap();
                        } else {
                            let mut bp = stream.launch_builder(&prep_i8);
                            bp.arg(&x_ptr)
                                .arg(&cs_ptr)
                                .arg(&xri_ptr)
                                .arg(&xrs_ptr)
                                .arg(&cols_i);
                            bp.launch(LaunchConfig {
                                grid_dim: (prep_gx, tokens as u32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                            .unwrap();
                        }
                    }
                    let y_hmma = stream.clone_dtoh(&d_y_hmma).unwrap();

                    // Check all applicable BN variants (32, 64, 128) on the same input.
                    for &(bn_i, fn_i) in &[(32usize, &imma32), (64, &imma64), (128, &imma128)] {
                        let d_y_imma = stream.clone_htod(&vec![-777.0f32; tokens * rows]).unwrap();
                        let yi_ptr = d_y_imma.device_ptr(&stream).0;
                        unsafe {
                            let mut bi = stream.launch_builder(fn_i);
                            bi.arg(&t_ptr).arg(&t_ptr).arg(&t_ptr);
                            bi.arg(&li_ptr).arg(&li_ptr).arg(&li_ptr);
                            bi.arg(&rs_ptr).arg(&rs_ptr).arg(&rs_ptr);
                            bi.arg(&yi_ptr).arg(&yi_ptr).arg(&yi_ptr);
                            bi.arg(&scale_i8).arg(&scale_i8).arg(&scale_i8);
                            bi.arg(&rows_i).arg(&rows_i).arg(&rows_i);
                            bi.arg(&rb0)
                                .arg(&rb0)
                                .arg(&xri_ptr)
                                .arg(&xrs_ptr)
                                .arg(&cols_i)
                                .arg(&tokens_i);
                            bi.launch(LaunchConfig {
                                grid_dim: ((rows / 256) as u32, tokens.div_ceil(bn_i) as u32, 1),
                                block_dim: (512, 1, 1),
                                shared_mem_bytes: 0,
                            })
                            .unwrap();
                        }
                        let y_imma = stream.clone_dtoh(&d_y_imma).unwrap();
                        let mut dot = 0.0f64;
                        let mut na = 0.0f64;
                        let mut nb = 0.0f64;
                        let mut max_err = 0.0f32;
                        let mut max_ref = 1e-6f32;
                        for (&a, &b) in y_hmma.iter().zip(&y_imma) {
                            dot += (a as f64) * (b as f64);
                            na += (a as f64) * (a as f64);
                            nb += (b as f64) * (b as f64);
                            max_err = max_err.max((a - b).abs());
                            max_ref = max_ref.max(a.abs());
                        }
                        let cos = dot / (na.sqrt() * nb.sqrt());
                        let rel = max_err / max_ref;
                        assert!(
                            cos >= 0.9995 && rel < 0.03,
                            "IMMA vs HMMA mismatch (B={pair_bits}, skip_in={skip_in}, skip_out={skip_out}, swiglu={swiglu}, tokens={tokens}, BN={bn_i}): cos={cos:.6}, rel={rel:.4e}"
                        );
                        if bn_i == 32 && tokens == 32 {
                            let splits = 3usize;
                            let d_part = stream
                                .alloc_zeros::<f32>(splits * tokens * rows)
                                .unwrap();
                            let d_ys = stream
                                .clone_htod(&vec![-777.0f32; tokens * rows])
                                .unwrap();
                            let part_ptr = d_part.device_ptr(&stream).0;
                            let ys_ptr = d_ys.device_ptr(&stream).0;
                            let zero_u64 = 0u64;
                            let zero_i = 0i32;
                            let splits_i = splits as i32;
                            unsafe {
                                let mut bs = stream.launch_builder(&imma32_splitk);
                                bs.arg(&t_ptr).arg(&t_ptr).arg(&t_ptr);
                                bs.arg(&li_ptr).arg(&li_ptr).arg(&li_ptr);
                                bs.arg(&rs_ptr).arg(&rs_ptr).arg(&rs_ptr);
                                bs.arg(&ys_ptr).arg(&zero_u64).arg(&zero_u64);
                                bs.arg(&scale_i8).arg(&scale_i8).arg(&scale_i8);
                                bs.arg(&rows_i).arg(&zero_i).arg(&zero_i);
                                bs.arg(&rb0)
                                    .arg(&rb0)
                                    .arg(&xri_ptr)
                                    .arg(&xrs_ptr)
                                    .arg(&cols_i)
                                    .arg(&tokens_i)
                                    .arg(&part_ptr);
                                bs.launch(LaunchConfig {
                                    grid_dim: (
                                        (rows / 256) as u32,
                                        tokens.div_ceil(32) as u32,
                                        splits as u32,
                                    ),
                                    block_dim: (512, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                                .unwrap();
                                let mut br = stream.launch_builder(&splitk_reduce);
                                br.arg(&part_ptr)
                                    .arg(&ys_ptr)
                                    .arg(&zero_u64)
                                    .arg(&zero_u64)
                                    .arg(&rows_i)
                                    .arg(&zero_i)
                                    .arg(&zero_i)
                                    .arg(&tokens_i)
                                    .arg(&splits_i);
                                br.launch(LaunchConfig {
                                    grid_dim: ((rows as u32).div_ceil(128), tokens as u32, 1),
                                    block_dim: (32, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                                .unwrap();
                            }
                            let y_sk = stream.clone_dtoh(&d_ys).unwrap();
                            for (i, (&a, &b)) in y_imma.iter().zip(&y_sk).enumerate() {
                                assert!(
                                    (a - b).abs() <= 1e-3 + a.abs() * 1e-4,
                                    "IMMA32 splitk mismatch (B={pair_bits}, skip_in={skip_in}, skip_out={skip_out})[{i}]: imma32={a} splitk={b}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hyb_moe_imma32_prefill_matches_hmma32() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let (n_experts, used, tokens, d_model, d_ff) = (6usize, 2usize, 40usize, 512usize, 256usize);
        let total_assigns = tokens * used;
        let cb = HybCodebook::gaussian_for_q(5);
        let (lut_i8_words, lut_i8_scale) = pack_lut_i8(&cb.lut_f16x2);
        let q = HybQuantizer::new(12, 6, cb.clone()).unwrap();

        let quant_moe = |rows: usize, cols: usize, seed: u64| {
            let rht = Incoherence::with_block(rows, cols, seed, Some(256)).unwrap();
            let mut all_tiles = Vec::new();
            let mut sc = Vec::new();
            let mut sc_i8 = Vec::new();
            for e in 0..n_experts {
                let w: Vec<f32> = (0..rows * cols)
                    .map(|i| (((i * 7919 + e * 99991) % 1000) as f32 - 500.0) / 500.0)
                    .collect();
                let w_rot = rht.forward(&w);
                let sigma = (w_rot.iter().map(|v| v * v).sum::<f32>() / w_rot.len() as f32).sqrt();
                for g in 0..(rows / 16) {
                    for k in 0..(cols / 16) {
                        let mut tile = [0.0f32; 256];
                        for r in 0..16 {
                            for c in 0..16 {
                                tile[r * 16 + c] = w_rot[(g * 16 + r) * cols + k * 16 + c];
                            }
                        }
                        let swz = swizzle_tile_to_mma(&tile);
                        let norm: Vec<f32> = swz.iter().map(|&v| v / sigma).collect();
                        all_tiles.extend_from_slice(&q.quantize_normalized(&norm).unwrap());
                    }
                }
                let s = sigma / 16.0;
                sc.push(s);
                sc_i8.push(s * lut_i8_scale);
            }
            (rht, all_tiles, sc, sc_i8)
        };

        let (rht_g, tg, sc_g, sci_g) = quant_moe(d_ff, d_model, 101);
        let (rht_u, tu, sc_u, sci_u) = quant_moe(d_ff, d_model, 202);
        let (rht_d, td, sc_d, sci_d) = quant_moe(d_model, d_ff, 303);

        let compile = |skip_in: usize, skip_out: usize| {
            let src = format!(
                "#define HYB_L 12\n#define HYB_B 6\n#define HYB_Q 5\n#define HYB_UNROLL 4\n\
                 #define HYB_SKIP_IN_RHT {skip_in}\n#define HYB_SKIP_OUT_RHT {skip_out}\n\
                 #define HYB_MAX_K 8\n#define HYB_VEC_K 8\n{}",
                include_str!("../qtip/hyb_matvec.cu")
            );
            let ptx = compile_ptx_with_opts(
                src,
                CompileOptions {
                    arch: Some("compute_120"),
                    ..Default::default()
                },
            )
            .unwrap();
            ctx.load_module(ptx).unwrap()
        };
        let mod_gu = compile(1, 0);
        let mod_d = compile(0, 1);

        // Build TILE_N=32 descriptors: 3 slots covering 80 assignments across 6 experts.
        let mut groups = Vec::new();
        let mut cur_a = 0i32;
        for &(exp, cnt) in &[(0i32, 32usize), (2, 27), (5, 21)] {
            groups.push(exp);
            for s in 0..32 {
                if s < cnt {
                    groups.push(cur_a);
                    cur_a += 1;
                } else {
                    groups.push(-1);
                }
            }
        }
        assert_eq!(cur_a as usize, total_assigns);
        let slots = 3u32;

        let x: Vec<f32> = (0..tokens * d_model)
            .map(|i| ((i * 37 % 211) as f32 - 105.0) / 100.0)
            .collect();
        let d_x = stream.clone_htod(&x).unwrap();
        let d_groups = stream.clone_htod(&groups).unwrap();
        let d_lf = stream.clone_htod(&cb.lut_f16x2).unwrap();
        let d_li = stream.clone_htod(&lut_i8_words).unwrap();
        let d_tg = stream.clone_htod(&tg).unwrap();
        let d_tu = stream.clone_htod(&tu).unwrap();
        let d_td = stream.clone_htod(&td).unwrap();
        let d_sg = stream.clone_htod(&sc_g).unwrap();
        let d_su = stream.clone_htod(&sc_u).unwrap();
        let d_sd = stream.clone_htod(&sc_d).unwrap();
        let d_sig = stream.clone_htod(&sci_g).unwrap();
        let d_siu = stream.clone_htod(&sci_u).unwrap();
        let d_sid = stream.clone_htod(&sci_d).unwrap();
        let d_rg = stream.clone_htod(rht_g.row_signs()).unwrap();
        let d_ru = stream.clone_htod(rht_u.row_signs()).unwrap();
        let d_csg = stream.clone_htod(rht_g.col_signs()).unwrap();
        let d_rd = stream.clone_htod(rht_d.row_signs()).unwrap();
        let d_csd = stream.clone_htod(rht_d.col_signs()).unwrap();

        let xr_elems = (tokens * d_model).max(total_assigns * d_ff);
        let d_xrf = stream.alloc_zeros::<u16>(xr_elems).unwrap();
        let d_xri = stream.alloc_zeros::<i8>(xr_elems).unwrap();
        let d_xrs = stream.alloc_zeros::<f32>(xr_elems / 64).unwrap();

        let d_yg_h = stream.alloc_zeros::<f32>(total_assigns * d_ff).unwrap();
        let d_yu_h = stream.alloc_zeros::<f32>(total_assigns * d_ff).unwrap();
        let d_yd_h = stream.alloc_zeros::<f32>(total_assigns * d_model).unwrap();
        let d_yg_i = stream.alloc_zeros::<f32>(total_assigns * d_ff).unwrap();
        let d_yu_i = stream.alloc_zeros::<f32>(total_assigns * d_ff).unwrap();
        let d_yd_i = stream.alloc_zeros::<f32>(total_assigns * d_model).unwrap();

        let (dm_i, dff_i, rb0_i, used_i) =
            (d_model as i32, d_ff as i32, (d_ff / 256) as i32, used as i32);
        unsafe {
            // HMMA reference
            let pf = mod_gu.load_function("hyb_prep_input_f16").unwrap();
            let guf = mod_gu.load_function("hyb_moe_mma32_gate_up").unwrap();
            let pfs = mod_d.load_function("hyb_prep_input_f16_swiglu").unwrap();
            let df = mod_d.load_function("hyb_moe_mma32_down").unwrap();

            let (xp, csg, xrf, gp) = (
                d_x.device_ptr(&stream).0,
                d_csg.device_ptr(&stream).0,
                d_xrf.device_ptr(&stream).0,
                d_groups.device_ptr(&stream).0,
            );
            let mut bp = stream.launch_builder(&pf);
            bp.arg(&xp).arg(&csg).arg(&xrf).arg(&dm_i);
            bp.launch(LaunchConfig {
                grid_dim: (1, tokens as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();

            let (tgp, tup, lfp, sgp, sup, rgp, rup, ygh, yuh) = (
                d_tg.device_ptr(&stream).0,
                d_tu.device_ptr(&stream).0,
                d_lf.device_ptr(&stream).0,
                d_sg.device_ptr(&stream).0,
                d_su.device_ptr(&stream).0,
                d_rg.device_ptr(&stream).0,
                d_ru.device_ptr(&stream).0,
                d_yg_h.device_ptr(&stream).0,
                d_yu_h.device_ptr(&stream).0,
            );
            let mut bgu = stream.launch_builder(&guf);
            bgu.arg(&tgp)
                .arg(&tup)
                .arg(&lfp)
                .arg(&lfp)
                .arg(&sgp)
                .arg(&sup)
                .arg(&rgp)
                .arg(&rup)
                .arg(&ygh)
                .arg(&yuh)
                .arg(&dff_i)
                .arg(&dff_i)
                .arg(&rb0_i)
                .arg(&xrf)
                .arg(&gp)
                .arg(&dm_i)
                .arg(&used_i);
            bgu.launch(LaunchConfig {
                grid_dim: ((2 * d_ff / 256) as u32, slots, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();

            let csd = d_csd.device_ptr(&stream).0;
            let mut bps = stream.launch_builder(&pfs);
            bps.arg(&ygh).arg(&yuh).arg(&csd).arg(&xrf).arg(&dff_i);
            bps.launch(LaunchConfig {
                grid_dim: (1, total_assigns as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();

            let (tdp, sdp, rdp, ydh) = (
                d_td.device_ptr(&stream).0,
                d_sd.device_ptr(&stream).0,
                d_rd.device_ptr(&stream).0,
                d_yd_h.device_ptr(&stream).0,
            );
            let mut bd = stream.launch_builder(&df);
            bd.arg(&tdp)
                .arg(&lfp)
                .arg(&sdp)
                .arg(&rdp)
                .arg(&ydh)
                .arg(&dm_i)
                .arg(&xrf)
                .arg(&gp)
                .arg(&dff_i)
                .arg(&used_i);
            bd.launch(LaunchConfig {
                grid_dim: ((d_model / 256) as u32, slots, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();

            // IMMA candidate
            let pi = mod_gu.load_function("hyb_prep_input_i8").unwrap();
            let gui = mod_gu.load_function("hyb_moe_imma32_gate_up").unwrap();
            let pis = mod_d.load_function("hyb_prep_input_i8_swiglu").unwrap();
            let di = mod_d.load_function("hyb_moe_imma32_down").unwrap();
            let (xri, xrs, lip, sigp, siup, sidp, ygi, yui, ydi) = (
                d_xri.device_ptr(&stream).0,
                d_xrs.device_ptr(&stream).0,
                d_li.device_ptr(&stream).0,
                d_sig.device_ptr(&stream).0,
                d_siu.device_ptr(&stream).0,
                d_sid.device_ptr(&stream).0,
                d_yg_i.device_ptr(&stream).0,
                d_yu_i.device_ptr(&stream).0,
                d_yd_i.device_ptr(&stream).0,
            );

            let mut bp = stream.launch_builder(&pi);
            bp.arg(&xp).arg(&csg).arg(&xri).arg(&xrs).arg(&dm_i);
            bp.launch(LaunchConfig {
                grid_dim: (1, tokens as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();

            let mut bgu = stream.launch_builder(&gui);
            bgu.arg(&tgp)
                .arg(&tup)
                .arg(&lip)
                .arg(&lip)
                .arg(&sigp)
                .arg(&siup)
                .arg(&rgp)
                .arg(&rup)
                .arg(&ygi)
                .arg(&yui)
                .arg(&dff_i)
                .arg(&dff_i)
                .arg(&rb0_i)
                .arg(&xri)
                .arg(&xrs)
                .arg(&gp)
                .arg(&dm_i)
                .arg(&used_i);
            bgu.launch(LaunchConfig {
                grid_dim: ((2 * d_ff / 256) as u32, slots, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();

            let mut bps = stream.launch_builder(&pis);
            bps.arg(&ygi)
                .arg(&yui)
                .arg(&csd)
                .arg(&xri)
                .arg(&xrs)
                .arg(&dff_i);
            bps.launch(LaunchConfig {
                grid_dim: (1, total_assigns as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();

            let mut bd = stream.launch_builder(&di);
            bd.arg(&tdp)
                .arg(&lip)
                .arg(&sidp)
                .arg(&rdp)
                .arg(&ydi)
                .arg(&dm_i)
                .arg(&xri)
                .arg(&xrs)
                .arg(&gp)
                .arg(&dff_i)
                .arg(&used_i);
            bd.launch(LaunchConfig {
                grid_dim: ((d_model / 256) as u32, slots, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        }

        let yd_h = stream.clone_dtoh(&d_yd_h).unwrap();
        let yd_i = stream.clone_dtoh(&d_yd_i).unwrap();
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in yd_h.iter().zip(&yd_i) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos >= 0.9995, "MoE IMMA32 vs HMMA32 cos={cos:.6}");
    }

    #[test]
    fn b1_split_plan_matches_qwen3_30b_and_bounds_counters() {
        // Qwen3-30B-A3B: Gate/Up 768x2048, Down 2048x768, 8 experts per token; O 2048x4096.
        let plan = plan_moe_b1((768, 2048), (768, 2048), (2048, 768), 8).unwrap();
        assert_eq!(plan.gate_up_splits, (8, 1));
        assert_eq!(plan.down_splits, (3, 1));
        assert_eq!(b1_splits(2048 / 256, 4096 / 256), (16, 1));

        for blocks in 1..=600 {
            for chunks in 1..=64 {
                let (splits, cps) = b1_splits(blocks, chunks);
                // Every split owns a chunk and together they cover all of them.
                assert!((splits - 1) * cps < chunks && splits * cps >= chunks);
                assert!(splits == 1 || splits * blocks <= 510);
            }
        }
        for d_model in [512, 1024, 2048, 4096] {
            for d_ff in [256, 512, 768, 1024, 2048] {
                for used in 1..=32 {
                    let gate = (d_ff, d_model);
                    if plan_moe_b1(gate, gate, (d_model, d_ff), used).is_some() {
                        assert!((d_ff / 256) * used <= B1_FUSED_COUNTERS);
                        assert!((d_model / 256) * used < B1_FUSED_COUNTERS);
                    }
                }
            }
        }
    }

    #[test]
    fn b1_fused_moe_plan_rejects_unsupported_shapes() {
        let (gate, down) = ((768, 2048), (2048, 768));
        assert!(plan_moe_b1(gate, gate, down, 0).is_none());
        assert!(plan_moe_b1(gate, (512, 2048), down, 8).is_none());
        assert!(plan_moe_b1(gate, gate, (2048, 512), 8).is_none());
        assert!(plan_moe_b1((700, 2048), (700, 2048), (2048, 700), 8).is_none());
        // One Down chunk: nothing to reduce, the separate launches already do this directly.
        assert!(plan_moe_b1((256, 2048), (256, 2048), (2048, 256), 8).is_none());
        // Too many experts for split-K.
        assert!(plan_moe_b1(gate, gate, down, 64).is_none());
    }

    /// One MoE layer with Qwen3-30B-A3B shapes and random tiles, opened through the loader.
    fn synthetic_moe_runtime(ctx: &Arc<CudaContext>, n_experts: usize) -> Plt1HybRuntime {
        use crate::plt1::{PLT1_VERSION, Plt1Header, Plt1Writer, SectionKind};
        let mut seed = 0x2545_f491_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let header = Plt1Header {
            version: PLT1_VERSION,
            target_sm: 1200,
            flags: flags::FOLDED_RMSNORM | flags::FOLDED_RESIDUAL_RHT,
            num_sections: 0,
            section_dir_offset: 0,
            n_layers: 1,
            d_model: 2048,
            d_ff: 768,
            vocab_size: 256,
        };
        let lut = HybCodebook::gaussian_for_q(5).lut_f16x2.to_vec();
        let mut writer = Plt1Writer::new(header);
        writer.add_section(SectionKind::MetadataJson, 0, br#"{"state_bits":10}"#.to_vec());
        let (skip_in, skip_out) = (tensor_flags::SKIP_IN_RHT, tensor_flags::SKIP_OUT_RHT);
        for (name, rows, cols, skip, experts) in [
            ("attn_q", 4096usize, 2048usize, skip_in, 1usize),
            ("attn_k", 512, 2048, skip_in, 1),
            ("attn_v", 512, 2048, skip_in, 1),
            ("attn_output", 2048, 4096, skip_out, 1),
            ("ffn_gate_exps", 768, 2048, skip_in, n_experts),
            ("ffn_up_exps", 768, 2048, skip_in, n_experts),
            ("ffn_down_exps", 2048, 768, skip_out, n_experts),
        ] {
            let desc = |name: String, codec, scale| TensorDesc {
                name,
                rows: rows as u32,
                cols: cols as u32,
                codec,
                flags: skip | tensor_flags::MMA_SWIZZLED,
                pair_bits: 6,
                lut_bits: 5,
                scale,
                teal_thresholds: [0.0; 4],
                data_offset: 0,
                data_size: 0,
                lut_offset: 0,
            };
            let words = experts * (rows / 16) * (cols / 16) * (128 * 6 / 32);
            let tiles = (0..words).flat_map(|_| next().to_le_bytes()).collect();
            let name = format!("blk.0.{name}.weight");
            writer.add_tensor(
                desc(name.clone(), Codec::QtipHybQ5, 0.0037),
                tiles,
                Some(lut.clone()),
            );
            let signs = (0..rows + cols)
                .flat_map(|_| if next() & 1 == 0 { 1.0f32 } else { -1.0 }.to_le_bytes())
                .collect();
            writer.add_tensor(desc(format!("{name}.signs"), Codec::F16, 0.0), signs, None);
            if experts > 1 {
                let scales = (0..experts)
                    .flat_map(|e| (0.002f32 + 0.0003 * e as f32).to_le_bytes())
                    .collect();
                writer.add_tensor(desc(format!("{name}.scales"), Codec::F16, 0.0), scales, None);
            }
        }
        let path = std::env::temp_dir().join(format!("palito-b1-fused-{}.palito", std::process::id()));
        writer.write_to(&mut File::create(&path).unwrap()).unwrap();
        let runtime = Plt1HybRuntime::open(&path, ctx, ctx.default_stream(), (12, 0), None);
        std::fs::remove_file(&path).unwrap();
        runtime.unwrap()
    }

    /// The fused B=1 `O` and MoE MLP launches, with and without the residual + unit norm,
    /// give the bytes of the separate launches, on every replay of the same counters.
    #[test]
    fn b1_fused_launches_match_separate_bits() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let mut rt = synthetic_moe_runtime(&ctx, 12);
        let norms = ctx
            .load_module(
                compile_ptx_with_opts(
                    format!("#define CUDA_PACKED_DECODE 1\n{}", include_str!("kernels.cu")),
                    CompileOptions {
                        arch: Some("compute_120"),
                        fmad: Some(false),
                        ..Default::default()
                    },
                )
                .unwrap(),
            )
            .unwrap();
        let residual = norms.load_function("residual_unit_norm").unwrap();
        let combine = norms.load_function("combine_unit_norm").unwrap();
        let unit_norm = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        let (width, width_i, epsilon) = (2048usize, 2048i32, 1e-6f32);
        let bits = |s: &CudaSlice<f32>| -> Vec<u32> {
            stream.clone_dtoh(s).unwrap().iter().map(|v| v.to_bits()).collect()
        };
        let wave = |n: usize, m: usize, amp: f32| -> Vec<f32> {
            (0..n).map(|i| ((i * m % 2003) as f32 - 1001.0) / 1001.0 * amp).collect()
        };

        for round in 0..4usize {
            let x0 = wave(width, 37 + round, 3.0);
            let xr: Vec<f32> = wave(4096, 61 + round, 2.0)
                .chunks_exact(2)
                .map(|p| {
                    let pack = |v: f32| u32::from(half::f16::from_f32(v).to_bits());
                    f32::from_bits(pack(p[0]) | (pack(p[1]) << 16))
                })
                .collect();
            let d_xr = stream.clone_htod(&xr).unwrap();
            let new = |n: usize| stream.alloc_zeros::<f32>(n).unwrap();

            // O: separate reduction, fused reduction, fused reduction + residual + norm.
            let (mut y_sep, mut y_fused) = (new(width), new(width));
            rt.b1_fusion = false;
            rt.run_o_b1_prepacked(&rt.layers[0].o, &mut y_sep, &d_xr).unwrap();
            rt.b1_fusion = true;
            rt.run_o_b1_prepacked(&rt.layers[0].o, &mut y_fused, &d_xr).unwrap();
            let reference = bits(&y_sep);
            assert!(reference.iter().any(|b| f32::from_bits(*b).abs() > 1e-3), "degenerate O");
            assert_eq!(reference, bits(&y_fused), "round {round}: O");

            let mut x_sep = stream.clone_htod(&x0).unwrap();
            let mut x_fused = stream.clone_htod(&x0).unwrap();
            let (mut n_sep, mut n_fused) = (new(width), new(width));
            let mut b = stream.launch_builder(&residual);
            b.arg(&mut x_sep).arg(&y_sep).arg(&mut n_sep).arg(&width_i).arg(&epsilon);
            unsafe { b.launch(unit_norm) }.unwrap();
            let o = &rt.layers[0].o;
            assert!(
                rt.run_o_b1_prepacked_norm(o, &d_xr, &mut x_fused, &mut n_fused, epsilon)
                    .unwrap()
            );
            assert_eq!(bits(&x_sep), bits(&x_fused), "round {round}: O residual");
            assert_eq!(bits(&n_sep), bits(&n_fused), "round {round}: O norm");

            // MoE MLP on the normalized stream, for two expert counts.
            for used in [8usize, 3] {
                let ids: Vec<i32> = (0..used).map(|i| ((i * 5 + round) % 12) as i32).collect();
                let weights: Vec<f32> = (0..used).map(|i| 0.31 / (1.0 + i as f32)).collect();
                let d_ids = stream.clone_htod(&ids).unwrap();
                let d_w = stream.clone_htod(&weights).unwrap();
                let (mut y_sep, mut y_fused) = (new(used * width), new(used * width));
                for (fusion, y) in [(false, &mut y_sep), (true, &mut y_fused)] {
                    rt.b1_fusion = fusion;
                    let l = &rt.layers[0];
                    let (mut xr, mut up) = (new(used * 768), new(used * 768));
                    rt.run_moe_mlp_b1(
                        &l.gate, &l.up, &l.down, &n_sep, &d_ids, &mut xr, &mut up, y, used,
                    )
                    .unwrap();
                }
                let reference = bits(&y_sep);
                assert!(
                    reference.iter().any(|b| f32::from_bits(*b).abs() > 1e-6),
                    "degenerate MLP"
                );
                assert_eq!(reference, bits(&y_fused), "round {round}, {used} experts: MLP");

                let mut x_ref = stream.clone_htod(&stream.clone_dtoh(&x_sep).unwrap()).unwrap();
                let mut x_new = stream.clone_htod(&stream.clone_dtoh(&x_sep).unwrap()).unwrap();
                let mut n_ref = new(width);
                // In place: the MLP input buffer receives the next layer's input.
                let mut n_new = stream.clone_htod(&stream.clone_dtoh(&n_sep).unwrap()).unwrap();
                let used_i = used as i32;
                let mut b = stream.launch_builder(&combine);
                b.arg(&mut x_ref)
                    .arg(&y_sep)
                    .arg(&d_w)
                    .arg(&mut n_ref)
                    .arg(&width_i)
                    .arg(&used_i)
                    .arg(&epsilon);
                unsafe { b.launch(unit_norm) }.unwrap();
                let mut xr = new(used * 768);
                assert!(
                    rt.run_moe_mlp_b1_norm(
                        &rt.layers[0], &mut n_new, &d_ids, &d_w, &mut xr, &mut x_new, used, epsilon,
                    )
                    .unwrap()
                );
                assert_eq!(bits(&x_ref), bits(&x_new), "round {round}, {used} experts: residual");
                assert_eq!(bits(&n_ref), bits(&n_new), "round {round}, {used} experts: norm");
            }
        }
        let counters = stream.clone_dtoh(&rt.b1_fused_counters).unwrap();
        assert!(counters.iter().all(|c| *c == 0), "counters must wrap to zero");
    }
}
