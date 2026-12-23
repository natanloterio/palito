//! Native CUDA EAGLE-3 single-layer speculative draft head loaded from PLT1 (`.palito`).
//!
//! Reuses Palito's existing vectorized `Q8_0` `matvec_packed_rows`, `normalize_warp`,
//! `rotary`, `cache_kv`, `attention_fused`, `swiglu`, `residual`, `embedding`, and
//! `greedy_batch_argmax` kernels, plus one small Top-2 kernel of its own ([`EAGLE3_TOP2_CU`]).

use super::{
    ATTENTION_ROW_CHUNKS, CudaBackend, CudaMatmul, DeviceTensor, FUSED_NORM_MAX_WIDTH,
    attention_chunks, attention_splits, failure, invalid, kv, matvec_grid, sys,
};

fn vector(n: i32) -> (u32, u32, u32) {
    ((n as u32).div_ceil(256), 1, 1)
}
use crate::{
    Result,
    plt1::{Plt1Index, SectionKind},
    speculative::DraftLevel,
};
use cudarc::{
    driver::{CudaGraph, CudaSlice, PushKernelArg},
    nvrtc::CompileOptions,
};
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

/// Slots per section of `Eagle3State::draft_chain_dev`.
const DRAFT_SLOTS: usize = 16;

/// Chosen over `verify_graphs` chain keys (`2..=16`) for graphs of `n`-node trees.
const TREE_GRAPH_KEY: usize = 1 << 16;

/// Single-launch Top-2 over draft logits (or any logits: `d2t` may be null for identity), mapped to target token IDs, so that no draft
/// step waits for the host. `out` has four sections of 16 slots: main token, second token,
/// and the two probabilities of each slot interleaved (float bits). The main token is the
/// argmax with the lowest ID on ties, like `greedy_batch_argmax`. Without finite logits the
/// probabilities are zero and the token is 0: drafts are only hints, verification decides.
/// `control[1]` (the K/V position of graphed draft steps) advances when `control` is set.
/// Grid: (rows, 1, 1), block: 256 threads; row `r` of `logits` goes to slot `slot + r`.
const EAGLE3_TOP2_CU: &str = r#"
struct Top2 { float v1, v2; int i1, i2; };

__device__ __forceinline__ void top2_push(Top2 &t, float v, int i) {
    if (i < 0) return;
    if (t.i1 < 0 || v > t.v1 || (v == t.v1 && i < t.i1)) {
        t.v2 = t.v1; t.i2 = t.i1;
        t.v1 = v; t.i1 = i;
    } else if (t.i2 < 0 || v > t.v2 || (v == t.v2 && i < t.i2)) {
        t.v2 = v; t.i2 = i;
    }
}

extern "C" __global__ void eagle3_top2_d2t(const float *logits, int vocab, const int *d2t,
                                           int *out, int slot, int *control) {
    __shared__ float values[2][256];
    __shared__ int indices[2][256];
    __shared__ float mass[256];
    const int lane = threadIdx.x;
    logits += (unsigned long long)blockIdx.x * vocab;
    slot += blockIdx.x;
    Top2 t;
    t.v1 = t.v2 = 0.0f;
    t.i1 = t.i2 = -1;
    for (int i = lane; i < vocab; i += 256) {
        float v = logits[i];
        if (isfinite(v)) top2_push(t, v, i);
    }
    for (int stride = 128; stride; stride >>= 1) {
        values[0][lane] = t.v1; values[1][lane] = t.v2;
        indices[0][lane] = t.i1; indices[1][lane] = t.i2;
        __syncthreads();
        if (lane < stride) {
            top2_push(t, values[0][lane + stride], indices[0][lane + stride]);
            top2_push(t, values[1][lane + stride], indices[1][lane + stride]);
        }
        __syncthreads();
    }
    if (lane == 0) {
        values[0][0] = t.v1; values[1][0] = t.v2;
        indices[0][0] = t.i1; indices[1][0] = t.i2;
    }
    __syncthreads();
    const float best = values[0][0];
    float sum = 0.0f;
    for (int i = lane; i < vocab; i += 256) {
        float v = logits[i];
        if (isfinite(v)) sum += expf(v - best);
    }
    mass[lane] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (lane < stride) mass[lane] += mass[lane + stride];
        __syncthreads();
    }
    if (lane == 0) {
        const int i1 = indices[0][0], i2 = indices[1][0];
        const int main = i1 < 0 ? 0 : d2t ? i1 + d2t[i1] : i1;
        out[slot] = main;
        out[16 + slot] = i2 < 0 ? main : d2t ? i2 + d2t[i2] : i2;
        out[32 + 2 * slot] = __float_as_int(i1 < 0 ? 0.0f : 1.0f / mass[0]);
        out[33 + 2 * slot] = __float_as_int(i2 < 0 ? 0.0f : expf(values[1][0] - best) / mass[0]);
        if (control && blockIdx.x == 0) control[1]++;
    }
}
"#;

pub(super) struct Eagle3State {
    pub(super) draft_graphs: HashMap<(usize, bool), CudaGraph>,
    control: CudaSlice<i32>,
    pub(super) tap_layers: [usize; 3],
    pub(super) tap_hidden: [CudaSlice<f32>; 3],
    draft_vocab: usize,
    d2t: Vec<i32>,
    d_d2t: CudaSlice<i32>,
    /// Drafted tokens, second candidates and probabilities, see [`EAGLE3_TOP2_CU`].
    draft_chain_dev: CudaSlice<i32>,
    rope_theta: f32,
    eps: f32,
    // Q8_0 (kind=8) projections
    fc: DeviceTensor,
    q_proj: DeviceTensor,
    k_proj: DeviceTensor,
    v_proj: DeviceTensor,
    o_proj: DeviceTensor,
    gate_proj: DeviceTensor,
    up_proj: DeviceTensor,
    down_proj: DeviceTensor,
    lm_head: DeviceTensor,
    // F32 RMSNorm weights (raw bytes)
    input_layernorm: CudaSlice<u8>,
    hidden_norm: CudaSlice<u8>,
    post_attention_layernorm: CudaSlice<u8>,
    norm: CudaSlice<u8>,
    // 1-layer EAGLE-3 KV cache
    keys: kv::KvBuffer,
    values: kv::KvBuffer,
    // Scratch buffers
    fc_in: CudaSlice<f32>,
    g: CudaSlice<f32>,
    emb: CudaSlice<f32>,
    inp_cat: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    norm_buf: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    draft_logits: CudaSlice<f32>,
    batch_toks: CudaSlice<i32>,
}

/// Decodes the first `count` slots of `draft_chain_dev`.
fn draft_levels(
    host: &[i32; 4 * DRAFT_SLOTS],
    count: usize,
) -> Vec<DraftLevel> {
    (0..count)
        .map(|slot| DraftLevel {
            main: host[slot] as u32,
            alt: host[DRAFT_SLOTS + slot] as u32,
            p_main: f32::from_bits(host[2 * DRAFT_SLOTS + 2 * slot] as u32),
            p_alt: f32::from_bits(host[2 * DRAFT_SLOTS + 2 * slot + 1] as u32),
        })
        .collect()
}

fn read_bytes(file: &mut File, offset: u64, size: u64) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; size as usize];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

impl CudaBackend {
    fn ensure_top2_kernel(&mut self) -> Result<()> {
        if self.functions.contains_key("eagle3_top2_d2t") {
            return Ok(());
        }
        let ptx = super::cache::compile(
            self.kernel_cache_dir.as_deref(),
            EAGLE3_TOP2_CU,
            CompileOptions {
                fmad: Some(false),
                options: vec![super::cache::nvrtc_arch_flag(self.compute_cap, false)],
                ..Default::default()
            },
        )?;
        let module = self.stream.context().load_module(ptx).map_err(failure)?;
        let function = module.load_function("eagle3_top2_d2t").map_err(failure)?;
        self.functions.insert("eagle3_top2_d2t", function);
        Ok(())
    }

    /// The two best tokens after each of the `rows` nodes of the last batched verification.
    pub(super) fn verified_top2(&mut self, rows: usize) -> Result<Vec<DraftLevel>> {
        let vocab = self.weights.spec.info.vocab_tokens as usize;
        if rows == 0 || rows > DRAFT_SLOTS {
            return Err(invalid("Top-2 needs between 1 and 16 rows"));
        }
        self.ensure_top2_kernel()?;
        let function = self.functions["eagle3_top2_d2t"].clone();
        let logits = self
            .work
            .batch_logits
            .as_ref()
            .filter(|l| l.len() >= rows * vocab)
            .ok_or_else(|| failure("no batched verification logits"))?;
        let mut out = self
            .stream
            .alloc_zeros::<i32>(4 * DRAFT_SLOTS)
            .map_err(failure)?;
        let (vocab_i, slot, null) = (vocab as i32, 0i32, 0u64);
        let mut b = self.stream.launch_builder(&function);
        b.arg(logits)
            .arg(&vocab_i)
            .arg(&null)
            .arg(&mut out)
            .arg(&slot)
            .arg(&null);
        unsafe {
            b.launch(cudarc::driver::LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let mut host = [0i32; 4 * DRAFT_SLOTS];
        self.stream.memcpy_dtoh(&out, &mut host).map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        Ok(draft_levels(&host, rows))
    }

    /// Loads an EAGLE-3 draft head from a PLT1 (`.palito`) file containing an
    /// `Eagle3SpecHead` section and Q8_0 projections, enabling 3-layer hidden-state
    /// tapping on the target model.
    pub fn load_eagle3(&mut self, path: &Path) -> Result<()> {
        let mut uploader = super::DoublePinnedStaging::new(&self.stream);
        self.load_eagle3_with_uploader(path, &mut uploader)
    }

    pub(super) fn load_eagle3_with_uploader(
        &mut self,
        path: &Path,
        uploader: &mut super::DoublePinnedStaging,
    ) -> Result<()> {
        if let Some(def) = self.deferred_embedding.take() {
            self.weights.embedding =
                DeviceTensor::upload_with_pinned(def.into_tensor(), &self.stream, uploader, None)?;
        }
        let mut file = File::open(path)?;
        let index = Plt1Index::read_from(&mut file)?;
        let sec = index
            .sections
            .iter()
            .find(|s| s.kind == SectionKind::Eagle3SpecHead)
            .ok_or_else(|| invalid("PLT1 file has no Eagle3SpecHead section"))?;
        let sec_bytes = read_bytes(&mut file, sec.offset, sec.size)?;
        if sec_bytes.len() < 24 {
            return Err(invalid("Eagle3SpecHead section too short"));
        }
        let u32_at = |o: usize| u32::from_le_bytes(sec_bytes[o..o + 4].try_into().unwrap());
        let f32_at = |o: usize| f32::from_le_bytes(sec_bytes[o..o + 4].try_into().unwrap());
        let tap_layers = [u32_at(0) as usize, u32_at(4) as usize, u32_at(8) as usize];
        let draft_vocab = u32_at(12) as usize;
        let rope_theta = f32_at(16);
        let eps = f32_at(20);
        if sec_bytes.len() < 24 + draft_vocab * 4 {
            return Err(invalid("Eagle3SpecHead d2t table truncated"));
        }
        let d2t: Vec<i32> = sec_bytes[24..24 + draft_vocab * 4]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        drop(sec_bytes);

        let load_proj =
            |file: &File, uploader: &mut super::DoublePinnedStaging, name: &str| -> Result<DeviceTensor> {
                let desc = index
                    .tensors
                    .iter()
                    .find(|t| t.name == name)
                    .ok_or_else(|| invalid(format!("missing EAGLE-3 tensor {name}")))?;
                let bytes = uploader.upload_file_slice(
                    &self.stream,
                    file,
                    desc.data_offset,
                    desc.data_size as usize,
                    None,
                    1,
                    name,
                )?;
                let kind = match desc.codec {
                    crate::plt1::Codec::Q8_0 => 8,
                    crate::plt1::Codec::Q6K => 14,
                    crate::plt1::Codec::Q4K => 12,
                    _ => 8,
                };
                Ok(DeviceTensor {
                    bytes,
                    kind,
                    width: desc.cols as i32,
                    rows: desc.rows as i32,
                    #[cfg(feature = "qtip-research")]
                    qtip: None,
                })
            };
        let load_norm =
            |file: &File, uploader: &mut super::DoublePinnedStaging, name: &str| -> Result<CudaSlice<u8>> {
                let desc = index
                    .tensors
                    .iter()
                    .find(|t| t.name == name)
                    .ok_or_else(|| invalid(format!("missing EAGLE-3 norm {name}")))?;
                uploader.upload_file_slice(
                    &self.stream,
                    file,
                    desc.data_offset,
                    desc.data_size as usize,
                    None,
                    1,
                    name,
                )
            };

        let fc = load_proj(&file, uploader, "fc.weight")?;
        let q_proj = load_proj(&file, uploader, "midlayer.self_attn.q_proj.weight")?;
        let k_proj = load_proj(&file, uploader, "midlayer.self_attn.k_proj.weight")?;
        let v_proj = load_proj(&file, uploader, "midlayer.self_attn.v_proj.weight")?;
        let o_proj = load_proj(&file, uploader, "midlayer.self_attn.o_proj.weight")?;
        let gate_proj = load_proj(&file, uploader, "midlayer.mlp.gate_proj.weight")?;
        let up_proj = load_proj(&file, uploader, "midlayer.mlp.up_proj.weight")?;
        let down_proj = load_proj(&file, uploader, "midlayer.mlp.down_proj.weight")?;
        let lm_head = load_proj(&file, uploader, "lm_head.weight")?;

        let input_layernorm =
            load_norm(&file, uploader, "midlayer.input_layernorm.weight")?;
        let hidden_norm = load_norm(&file, uploader, "midlayer.hidden_norm.weight")?;
        let post_attention_layernorm = load_norm(
            &file,
            uploader,
            "midlayer.post_attention_layernorm.weight",
        )?;
        let norm = load_norm(&file, uploader, "norm.weight")?;

        let s = &self.weights.spec;
        let width = s.width;
        let q_width = q_proj.rows as usize;
        let kv_width = k_proj.rows as usize;
        let inter = gate_proj.rows as usize;
        let context = s.info.context_tokens as usize;
        let batch_cap = self.work.x.len() / width;

        self.ensure_top2_kernel()?;
        let alloc = |n: usize| self.stream.alloc_zeros::<f32>(n).map_err(failure);
        let tap_hidden = [
            alloc(batch_cap * width)?,
            alloc(batch_cap * width)?,
            alloc(batch_cap * width)?,
        ];

        let d_d2t = self.stream.clone_htod(&d2t).map_err(failure)?;
        let draft_chain_dev = self
            .stream
            .alloc_zeros::<i32>(4 * DRAFT_SLOTS)
            .map_err(failure)?;
        let control = self.stream.alloc_zeros::<i32>(3).map_err(failure)?;

        self.eagle3 = Some(Eagle3State {
            draft_graphs: HashMap::new(),
            control,
            tap_layers,
            tap_hidden,
            draft_vocab,
            d2t,
            d_d2t,
            draft_chain_dev,
            rope_theta,
            eps,
            fc,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
            lm_head,
            input_layernorm,
            hidden_norm,
            post_attention_layernorm,
            norm,
            keys: kv::KvBuffer::zeros(&self.stream, context * kv_width, self.kv_format)?,
            values: kv::KvBuffer::zeros(&self.stream, context * kv_width, self.kv_format)?,
            fc_in: alloc(8 * 3 * width)?,
            g: alloc(8 * width)?,
            emb: alloc(8 * width)?,
            inp_cat: alloc(8 * 2 * width)?,
            q: alloc(8 * q_width)?,
            k: alloc(8 * kv_width)?,
            v: alloc(8 * kv_width)?,
            attn: alloc(8 * q_width)?,
            proj: alloc(8 * width)?,
            norm_buf: alloc(8 * width)?,
            gate: alloc(8 * inter)?,
            up: alloc(8 * inter)?,
            draft_logits: alloc(draft_vocab)?,
            batch_toks: self.stream.alloc_zeros::<i32>(8).map_err(failure)?,
        });
        self.ensure_tree_attention_partials()?;
        self.verify_graphs.clear();
        if self.decode.as_ref().is_some_and(|d| d.has_graph()) {
            self.capture_decode_graph()?;
        }
        Ok(())
    }

    /// Runs one single-token EAGLE-3 midlayer step using `eagle.g` and `token`,
    /// writing KV at `pos` (or `eagle.control[1]` when `graph_long_ctx.is_some()`)
    /// and updating `eagle.g` in-place.
    /// When `fuse_final_norm` is true, also fuses `norm(eagle.g)` into `eagle.norm_buf`
    /// inside the final residual add so `lm_head` can run immediately with zero extra launch.
    fn eagle3_midlayer_step_impl(
        &mut self,
        token: i32,
        dev_token_slot: Option<usize>,
        pos: usize,
        graph_long_ctx: Option<bool>,
        fuse_final_norm: bool,
    ) -> Result<()> {
        let s = &self.weights.spec;
        let width = s.width;
        let width_i = width as i32;
        let heads = s.heads as i32;
        let kv_heads = s.kv_heads as i32;
        let dim = s.dim as i32;
        let qw = (s.heads * s.dim) as i32;
        let kw = (s.kv_heads * s.dim) as i32;
        let pos_i = pos as i32;
        let count_i = (pos + 1) as i32;
        let neox = 1i32;

        // 1. Embedding lookup into eagle.emb (reusing target embed_tokens).
        {
            let e = self.eagle3.as_mut().unwrap();
            let emb_w = &self.weights.embedding;
            if let Some(slot) = dev_token_slot {
                let func = self.functions["prefill_embedding"].clone();
                let tok_slice = e.draft_chain_dev.slice(slot..slot + 1);
                let mut b = self.stream.launch_builder(&func);
                b.arg(&emb_w.bytes)
                    .arg(&emb_w.kind)
                    .arg(&tok_slice)
                    .arg(&mut e.emb)
                    .arg(&width_i);
                unsafe {
                    b.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (vector(width_i).0, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            } else {
                let func = self.functions["embedding"].clone();
                let mut b = self.stream.launch_builder(&func);
                b.arg(&emb_w.bytes)
                    .arg(&emb_w.kind)
                    .arg(&mut e.emb)
                    .arg(&width_i)
                    .arg(&token);
                unsafe {
                    b.launch(cudarc::driver::LaunchConfig {
                        grid_dim: vector(width_i),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
        }

        // 2. Fused input_layernorm(emb) + hidden_norm(g) -> inp_cat in 1 single launch!
        {
            let e = self.eagle3.as_mut().unwrap();
            let norm_cat_fn = self.functions["eagle3_norm_cat"].clone();
            let eps = e.eps;
            let mut b = self.stream.launch_builder(&norm_cat_fn);
            b.arg(&e.emb)
                .arg(&e.g)
                .arg(&e.input_layernorm)
                .arg(&e.hidden_norm)
                .arg(&mut e.inp_cat)
                .arg(&width_i)
                .arg(&eps);
            unsafe {
                b.launch(cudarc::driver::LaunchConfig {
                    grid_dim: (1, 2, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        // 3. Q, K, V projections (fused into 1 launch via matvec_packed_qkv_rows for Q8_0 / Q4_K / Q5_K / Q6_K!).
        let matvec_fn = self.functions["matvec"].clone();
        let matmul = self.matmul;
        {
            let e = self.eagle3.as_mut().unwrap();
            let qkv_aligned = match e.q_proj.kind {
                8 => e.q_proj.width % 32 == 0,
                12 | 13 | 14 => e.q_proj.width % 256 == 0,
                _ => false,
            };
            if matmul.f32_tiled()
                && qkv_aligned
                && e.q_proj.kind == e.k_proj.kind
                && e.k_proj.kind == e.v_proj.kind
            {
                let qkv_fn = self.functions["matvec_packed_qkv_rows"].clone();
                let total_rows = e.q_proj.rows + e.k_proj.rows + e.v_proj.rows;
                let mut b = self.stream.launch_builder(&qkv_fn);
                b.arg(&e.q_proj.bytes)
                    .arg(&e.q_proj.kind)
                    .arg(&e.q_proj.rows)
                    .arg(&mut e.q)
                    .arg(&e.k_proj.bytes)
                    .arg(&e.k_proj.kind)
                    .arg(&e.k_proj.rows)
                    .arg(&mut e.k)
                    .arg(&e.v_proj.bytes)
                    .arg(&e.v_proj.kind)
                    .arg(&e.v_proj.rows)
                    .arg(&mut e.v)
                    .arg(&e.inp_cat)
                    .arg(&e.q_proj.width);
                unsafe {
                    b.launch(cudarc::driver::LaunchConfig {
                        grid_dim: matvec_grid(matmul, e.q_proj.kind, total_rows, 1, e.q_proj.width),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            } else {
                let zero = 0i32;
                for (proj, out) in [
                    (&e.q_proj, &mut e.q),
                    (&e.k_proj, &mut e.k),
                    (&e.v_proj, &mut e.v),
                ] {
                    let mut b = self.stream.launch_builder(&matvec_fn);
                    b.arg(&proj.bytes)
                        .arg(&proj.kind)
                        .arg(&e.inp_cat)
                        .arg(out)
                        .arg(&proj.width)
                        .arg(&proj.rows)
                        .arg(&self.work.ids)
                        .arg(&zero)
                        .arg(&zero);
                    unsafe {
                        b.launch(cudarc::driver::LaunchConfig {
                            grid_dim: matvec_grid(matmul, proj.kind, proj.rows, 1, proj.width),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                }
            }
        }

        // 4. Fused RoPE (Q+K) + cache_kv in 1 launch, then single-layer EAGLE-3 attention.
        {
            let e = self.eagle3.as_mut().unwrap();
            let theta = e.rope_theta;
            let null_factors = 0u64;
            let mag = 1.0f32;
            let k_threads = if self.kv_format.is_block_quantized() {
                kw as u32
            } else {
                (kw / 2) as u32
            };
            let total_pairs = (((qw / 2) as u32).div_ceil(32) * 32 + k_threads).div_ceil(256);
            if graph_long_ctx.is_some() {
                let fused_rk = self.functions["rotary_factored_cache_kv_batch_graph"].clone();
                let mut b = self.stream.launch_builder(&fused_rk);
                b.arg(&mut e.q)
                    .arg(&qw)
                    .arg(&mut e.k)
                    .arg(&e.v)
                    .arg(&mut e.keys)
                    .arg(&mut e.values)
                    .arg(&kw)
                    .arg(&dim)
                    .arg(&e.control)
                    .arg(&theta)
                    .arg(&neox)
                    .arg(&null_factors)
                    .arg(&mag);
                unsafe {
                    b.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (total_pairs, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            } else {
                let fused_rk = self.functions["rotary_factored_cache_kv_batch"].clone();
                let mut b = self.stream.launch_builder(&fused_rk);
                b.arg(&mut e.q)
                    .arg(&qw)
                    .arg(&mut e.k)
                    .arg(&e.v)
                    .arg(&mut e.keys)
                    .arg(&mut e.values)
                    .arg(&kw)
                    .arg(&dim)
                    .arg(&pos_i)
                    .arg(&theta)
                    .arg(&neox)
                    .arg(&null_factors)
                    .arg(&mag);
                unsafe {
                    b.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (total_pairs, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            let group = (heads / kv_heads) as u32;
            let long_ctx = graph_long_ctx.unwrap_or(count_i >= 512);
            let can_split = long_ctx
                && self.work.attention_partials.is_some()
                && dim == 128
                && kv_heads > 0
                && heads % kv_heads == 0
                && (2..=8).contains(&group);
            if can_split {
                let splits = attention_splits(&self.weights.spec) as i32;
                let use_mma = matmul == CudaMatmul::Int8Fast
                    && self.kv_format.is_sub_f32()
                    && self.functions.contains_key("attention_decode_mma");
                let partials = self.work.attention_partials.as_mut().unwrap();
                if use_mma {
                    let row_chunks = splits.min(ATTENTION_ROW_CHUNKS);
                    let (split_name, comb_name) = if graph_long_ctx.is_some() {
                        (
                            "attention_decode_mma_decode",
                            "attention_combine_rows_decode",
                        )
                    } else {
                        ("attention_decode_mma", "attention_combine_rows")
                    };
                    let split_fn = self.functions[split_name].clone();
                    let mut b = self.stream.launch_builder(&split_fn);
                    b.arg(&e.q)
                        .arg(&e.keys)
                        .arg(&e.values)
                        .arg(&mut *partials)
                        .arg(&dim)
                        .arg(&heads)
                        .arg(&kv_heads);
                    if graph_long_ctx.is_some() {
                        b.arg(&e.control);
                    } else {
                        b.arg(&count_i);
                    }
                    unsafe {
                        b.launch(cudarc::driver::LaunchConfig {
                            grid_dim: (kv_heads as u32, row_chunks as u32, 1),
                            block_dim: (32, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                    let comb_fn = self.functions[comb_name].clone();
                    let mut b2 = self.stream.launch_builder(&comb_fn);
                    b2.arg(&*partials)
                        .arg(&mut e.attn)
                        .arg(&dim)
                        .arg(&row_chunks);
                    if graph_long_ctx.is_some() {
                        b2.arg(&e.control);
                    } else {
                        b2.arg(&count_i);
                    }
                    unsafe {
                        b2.launch(cudarc::driver::LaunchConfig {
                            grid_dim: (heads as u32, 1, 1),
                            block_dim: (1024, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                } else {
                    let chunks = splits.min(attention_chunks(&self.weights.spec) as i32);
                    let (split_name, comb_name) = if graph_long_ctx.is_some() {
                        (
                            "attention_split_group_decode",
                            "attention_combine_group_decode",
                        )
                    } else {
                        ("attention_split_group", "attention_combine_group")
                    };
                    let split_fn = self.functions[split_name].clone();
                    let mut b = self.stream.launch_builder(&split_fn);
                    b.arg(&e.q)
                        .arg(&e.keys)
                        .arg(&e.values)
                        .arg(&mut *partials)
                        .arg(&dim)
                        .arg(&heads)
                        .arg(&kv_heads);
                    if graph_long_ctx.is_some() {
                        b.arg(&e.control);
                    } else {
                        b.arg(&count_i);
                    }
                    unsafe {
                        b.launch(cudarc::driver::LaunchConfig {
                            grid_dim: (kv_heads as u32, chunks as u32, 1),
                            block_dim: (32 * group, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                    let comb_fn = self.functions[comb_name].clone();
                    let mut b2 = self.stream.launch_builder(&comb_fn);
                    b2.arg(&*partials).arg(&mut e.attn).arg(&dim).arg(&chunks);
                    if graph_long_ctx.is_some() {
                        b2.arg(&e.control);
                    } else {
                        b2.arg(&count_i);
                    }
                    unsafe {
                        b2.launch(cudarc::driver::LaunchConfig {
                            grid_dim: (heads as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                }
            } else if graph_long_ctx.is_some() {
                let attn_fn = self.functions["attention_warp128_decode"].clone();
                let mut b = self.stream.launch_builder(&attn_fn);
                b.arg(&e.q)
                    .arg(&e.keys)
                    .arg(&e.values)
                    .arg(&mut e.attn)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&e.control);
                unsafe {
                    b.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            } else {
                let attn_fn = self.functions["attention_warp128"].clone();
                let mut b = self.stream.launch_builder(&attn_fn);
                b.arg(&e.q)
                    .arg(&e.keys)
                    .arg(&e.values)
                    .arg(&mut e.attn)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&count_i);
                unsafe {
                    b.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (heads as u32, 1, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
        }

        // 5. O_proj + fused residual + post_attention_layernorm -> gate/up+swiglu -> down + residual.
        let can_fuse_norm = matmul.f32_tiled()
            && width <= FUSED_NORM_MAX_WIDTH
            && self.functions.contains_key("residual_rmsnorm");
        {
            let e = self.eagle3.as_mut().unwrap();
            let zero = 0i32;
            let eps = e.eps;
            let mut b = self.stream.launch_builder(&matvec_fn);
            b.arg(&e.o_proj.bytes)
                .arg(&e.o_proj.kind)
                .arg(&e.attn)
                .arg(&mut e.proj)
                .arg(&e.o_proj.width)
                .arg(&e.o_proj.rows)
                .arg(&self.work.ids)
                .arg(&zero)
                .arg(&zero);
            unsafe {
                b.launch(cudarc::driver::LaunchConfig {
                    grid_dim: matvec_grid(matmul, e.o_proj.kind, e.o_proj.rows, 1, e.o_proj.width),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;

            if can_fuse_norm {
                let rn_fn = self.functions["residual_rmsnorm"].clone();
                let mut rb = self.stream.launch_builder(&rn_fn);
                rb.arg(&mut e.g)
                    .arg(&e.proj)
                    .arg(&e.post_attention_layernorm)
                    .arg(&mut e.norm_buf)
                    .arg(&width_i)
                    .arg(&eps);
                unsafe {
                    rb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            } else {
                let res_fn = self.functions["residual"].clone();
                let mut rb = self.stream.launch_builder(&res_fn);
                rb.arg(&mut e.g).arg(&e.proj).arg(&width_i);
                unsafe {
                    rb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: vector(width_i),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;

                let norm_fn = self.functions["normalize"].clone();
                let mut nb = self.stream.launch_builder(&norm_fn);
                nb.arg(&e.g)
                    .arg(&e.post_attention_layernorm)
                    .arg(&mut e.norm_buf)
                    .arg(&width_i)
                    .arg(&eps);
                unsafe {
                    nb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            let gu_aligned = match e.gate_proj.kind {
                8 => e.gate_proj.width % 32 == 0,
                12 | 13 | 14 => e.gate_proj.width % 256 == 0,
                _ => false,
            };
            if matmul.f32_tiled()
                && gu_aligned
                && e.gate_proj.kind == e.up_proj.kind
                && e.gate_proj.rows == e.up_proj.rows
                && e.gate_proj.width == e.up_proj.width
                && self.functions.contains_key("matvec_packed_gate_up_rows")
            {
                let gu_fn = self.functions["matvec_packed_gate_up_rows"].clone();
                let mut gb = self.stream.launch_builder(&gu_fn);
                gb.arg(&e.gate_proj.bytes)
                    .arg(&e.gate_proj.kind)
                    .arg(&e.up_proj.bytes)
                    .arg(&e.up_proj.kind)
                    .arg(&e.norm_buf)
                    .arg(&mut e.gate)
                    .arg(&e.gate_proj.width)
                    .arg(&e.gate_proj.rows)
                    .arg(&self.work.ids)
                    .arg(&zero);
                unsafe {
                    gb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: matvec_grid(
                            matmul,
                            e.gate_proj.kind,
                            e.gate_proj.rows,
                            1,
                            e.gate_proj.width,
                        ),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            } else {
                for (proj, out) in [(&e.gate_proj, &mut e.gate), (&e.up_proj, &mut e.up)] {
                    let mut b = self.stream.launch_builder(&matvec_fn);
                    b.arg(&proj.bytes)
                        .arg(&proj.kind)
                        .arg(&e.norm_buf)
                        .arg(out)
                        .arg(&proj.width)
                        .arg(&proj.rows)
                        .arg(&self.work.ids)
                        .arg(&zero)
                        .arg(&zero);
                    unsafe {
                        b.launch(cudarc::driver::LaunchConfig {
                            grid_dim: matvec_grid(matmul, proj.kind, proj.rows, 1, proj.width),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                }
                let inter_i = e.gate_proj.rows;
                let swiglu_fn = self.functions["swiglu"].clone();
                let mut sb = self.stream.launch_builder(&swiglu_fn);
                sb.arg(&mut e.gate).arg(&e.up).arg(&inter_i);
                unsafe {
                    sb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: vector(inter_i),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            let mut db = self.stream.launch_builder(&matvec_fn);
            db.arg(&e.down_proj.bytes)
                .arg(&e.down_proj.kind)
                .arg(&e.gate)
                .arg(&mut e.proj)
                .arg(&e.down_proj.width)
                .arg(&e.down_proj.rows)
                .arg(&self.work.ids)
                .arg(&zero)
                .arg(&zero);
            unsafe {
                db.launch(cudarc::driver::LaunchConfig {
                    grid_dim: matvec_grid(
                        matmul,
                        e.down_proj.kind,
                        e.down_proj.rows,
                        1,
                        e.down_proj.width,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;

            if fuse_final_norm && can_fuse_norm {
                let rn_fn = self.functions["residual_rmsnorm"].clone();
                let mut rb = self.stream.launch_builder(&rn_fn);
                rb.arg(&mut e.g)
                    .arg(&e.proj)
                    .arg(&e.norm)
                    .arg(&mut e.norm_buf)
                    .arg(&width_i)
                    .arg(&eps);
                unsafe {
                    rb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            } else {
                let res_fn = self.functions["residual"].clone();
                let mut rb = self.stream.launch_builder(&res_fn);
                rb.arg(&mut e.g).arg(&e.proj).arg(&width_i);
                unsafe {
                    rb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: vector(width_i),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
        }

        Ok(())
    }

    fn eagle3_midlayer_step(&mut self, token: i32, pos: usize) -> Result<()> {
        self.eagle3_midlayer_step_impl(token, None, pos, None, false)
    }

    /// Projects `eagle.g` -> `norm` -> `lm_head (32k)` -> `eagle3_top2_d2t`
    /// directly into `eagle.draft_chain_dev[slot]` on GPU with ZERO CPU sync!
    fn eagle3_sample_greedy_to_slot_inner(
        &mut self,
        slot: usize,
        norm_already_fused: bool,
        step_control: bool,
    ) -> Result<()> {
        let width_i = self.weights.spec.width as i32;
        let matvec_fn = self.functions["matvec"].clone();
        let matmul = self.matmul;
        let draft_vocab = self
            .eagle3
            .as_ref()
            .ok_or_else(|| invalid("EAGLE-3 not loaded"))?
            .draft_vocab;

        if !norm_already_fused {
            let norm_fn = self.functions["normalize"].clone();
            let e = self.eagle3.as_mut().unwrap();
            let eps = e.eps;
            let mut nb = self.stream.launch_builder(&norm_fn);
            nb.arg(&e.g)
                .arg(&e.norm)
                .arg(&mut e.norm_buf)
                .arg(&width_i)
                .arg(&eps);
            unsafe {
                nb.launch(cudarc::driver::LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        let e = self.eagle3.as_mut().unwrap();
        let zero = 0i32;
        let mut lb = self.stream.launch_builder(&matvec_fn);
        lb.arg(&e.lm_head.bytes)
            .arg(&e.lm_head.kind)
            .arg(&e.norm_buf)
            .arg(&mut e.draft_logits)
            .arg(&e.lm_head.width)
            .arg(&e.lm_head.rows)
            .arg(&self.work.ids)
            .arg(&zero)
            .arg(&zero);
        unsafe {
            lb.launch(cudarc::driver::LaunchConfig {
                grid_dim: matvec_grid(matmul, e.lm_head.kind, e.lm_head.rows, 1, e.lm_head.width),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;

        let count = draft_vocab as i32;
        let slot_i = slot as i32;
        let no_control = 0u64;
        let top2_fn = self.functions["eagle3_top2_d2t"].clone();
        let mut ab = self.stream.launch_builder(&top2_fn);
        ab.arg(&e.draft_logits)
            .arg(&count)
            .arg(&e.d_d2t)
            .arg(&mut e.draft_chain_dev)
            .arg(&slot_i);
        if step_control {
            ab.arg(&mut e.control);
        } else {
            ab.arg(&no_control);
        }
        unsafe {
            ab.launch(cudarc::driver::LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        Ok(())
    }

    fn eagle3_sample_greedy_to_slot(&mut self, slot: usize) -> Result<()> {
        self.eagle3_sample_greedy_to_slot_inner(slot, false, false)
    }

    /// Projects `eagle.g` through `norm` -> `lm_head (32k)` -> device argmax,
    /// mapping `draft_id -> draft_id + d2t[draft_id]` into target vocab ID.
    fn eagle3_sample_greedy(&mut self) -> Result<i32> {
        let width_i = self.weights.spec.width as i32;
        let matvec_fn = self.functions["matvec"].clone();
        let norm_fn = self.functions["normalize"].clone();
        let matmul = self.matmul;
        let draft_vocab = self
            .eagle3
            .as_ref()
            .ok_or_else(|| invalid("EAGLE-3 not loaded"))?
            .draft_vocab;

        {
            let e = self.eagle3.as_mut().unwrap();
            let eps = e.eps;
            let mut nb = self.stream.launch_builder(&norm_fn);
            nb.arg(&e.g)
                .arg(&e.norm)
                .arg(&mut e.norm_buf)
                .arg(&width_i)
                .arg(&eps);
            unsafe {
                nb.launch(cudarc::driver::LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;

            let zero = 0i32;
            let mut lb = self.stream.launch_builder(&matvec_fn);
            lb.arg(&e.lm_head.bytes)
                .arg(&e.lm_head.kind)
                .arg(&e.norm_buf)
                .arg(&mut e.draft_logits)
                .arg(&e.lm_head.width)
                .arg(&e.lm_head.rows)
                .arg(&self.work.ids)
                .arg(&zero)
                .arg(&zero);
            unsafe {
                lb.launch(cudarc::driver::LaunchConfig {
                    grid_dim: matvec_grid(
                        matmul,
                        e.lm_head.kind,
                        e.lm_head.rows,
                        1,
                        e.lm_head.width,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        // Single-launch device argmax over 32k draft_logits (0 H2D copies!).
        let draft_id = {
            if self.work.batch_tokens.is_none() {
                self.work.batch_tokens = Some(self.stream.alloc_zeros(16).map_err(failure)?);
            }
            let e = self.eagle3.as_ref().unwrap();
            let count = draft_vocab as i32;
            let f = self.functions["greedy_batch_argmax"].clone();
            let out_tok = self.work.batch_tokens.as_mut().unwrap();
            let mut b1 = self.stream.launch_builder(&f);
            b1.arg(&e.draft_logits)
                .arg(&count)
                .arg(out_tok)
                .arg(&mut self.work.status);
            unsafe {
                b1.launch(cudarc::driver::LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            let mut res = [0i32; 1];
            self.stream
                .memcpy_dtoh(
                    &self.work.batch_tokens.as_ref().unwrap().slice(0..1),
                    &mut res,
                )
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
            res[0] as usize
        };
        let offset = self.eagle3.as_ref().unwrap().d2t[draft_id];
        Ok(draft_id as i32 + offset)
    }

    /// Drafts a 16-node tree (chain of 8 plus the second candidate of the first 7 depths)
    /// from `eagle.g`, as left by `eagle3_ingest_tapped_opt`.
    pub fn eagle3_draft_tree(
        &mut self,
        root: i32,
        start_pos: usize,
    ) -> Result<crate::speculative::SpecTree> {
        self.eagle3_draft_fixed_tree(root, start_pos, 8, 7)
    }

    /// Drafts an 8-node tree (chain of 4 plus the second candidate of the first 3 depths)
    /// from `eagle.g`, as left by `eagle3_ingest_tapped_opt`.
    pub fn eagle3_draft_tree_8(
        &mut self,
        root: i32,
        start_pos: usize,
    ) -> Result<crate::speculative::SpecTree> {
        self.eagle3_draft_fixed_tree(root, start_pos, 4, 3)
    }

    fn eagle3_draft_fixed_tree(
        &mut self,
        root: i32,
        start_pos: usize,
        chain: usize,
        alts: usize,
    ) -> Result<crate::speculative::SpecTree> {
        self.eagle3_sample_greedy_to_slot(0)?;
        let levels = self.eagle3_draft_levels_from_slot0(start_pos, chain)?;
        let mut nodes = vec![(root as u32, -1i8)];
        nodes.extend(levels.iter().enumerate().map(|(d, l)| (l.main, d as i8)));
        nodes.extend(levels.iter().enumerate().take(alts).map(|(d, l)| (l.alt, d as i8)));
        Ok(crate::speculative::SpecTree::from_nodes(&nodes))
    }

    /// Batched EAGLE-3 midlayer pass for `2 <= n <= 8` Q4_K tokens already loaded
    /// into `eagle.g[0..n*H]`, writing KV at `start_pos..start_pos+n` and copying
    /// the last token's output `g[n-1]` into `eagle.g[0..H]`.
    fn eagle3_midlayer_batch(&mut self, tokens: &[i32], start_pos: usize) -> Result<()> {
        let n = tokens.len();
        let n_i = n as i32;
        let s = &self.weights.spec;
        let width = s.width;
        let width_i = width as i32;
        let heads = s.heads as i32;
        let kv_heads = s.kv_heads as i32;
        let dim = s.dim as i32;
        let qw = (s.heads * s.dim) as i32;
        let kw = (s.kv_heads * s.dim) as i32;
        let pos_i = start_pos as i32;
        let count_i = (start_pos + 1) as i32;
        let neox = 1i32;

        // 1. Embeddings for all `n` tokens via prefill_embedding (reusing pre-allocated batch_toks).
        {
            let e = self.eagle3.as_mut().unwrap();
            self.stream
                .memcpy_htod(tokens, &mut e.batch_toks.slice_mut(0..n))
                .map_err(failure)?;
            let emb_w = &self.weights.embedding;
            let func = self.functions["prefill_embedding"].clone();
            let mut b = self.stream.launch_builder(&func);
            b.arg(&emb_w.bytes)
                .arg(&emb_w.kind)
                .arg(&e.batch_toks)
                .arg(&mut e.emb)
                .arg(&width_i);
            unsafe {
                b.launch(cudarc::driver::LaunchConfig {
                    grid_dim: ((width as u32).div_ceil(256), n as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        // 2. Fused normalize(emb) + normalize(g) -> inp_cat[t * 2H ..] in 1 single launch!
        {
            let e = self.eagle3.as_mut().unwrap();
            let norm_cat_fn = self.functions["eagle3_norm_cat"].clone();
            let eps = e.eps;
            let mut b = self.stream.launch_builder(&norm_cat_fn);
            b.arg(&e.emb)
                .arg(&e.g)
                .arg(&e.input_layernorm)
                .arg(&e.hidden_norm)
                .arg(&mut e.inp_cat)
                .arg(&width_i)
                .arg(&eps);
            unsafe {
                b.launch(cudarc::driver::LaunchConfig {
                    grid_dim: (n as u32, 2, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        // 3. Q, K, V projections (single weight read across all `n` tokens via matvec_q4k_multi8!).
        let q4k_fn = self.functions["matvec_q4k_multi8"].clone();
        {
            let e = self.eagle3.as_mut().unwrap();
            for (proj, out) in [
                (&e.q_proj, &mut e.q),
                (&e.k_proj, &mut e.k),
                (&e.v_proj, &mut e.v),
            ] {
                let mut b = self.stream.launch_builder(&q4k_fn);
                b.arg(&proj.bytes)
                    .arg(&e.inp_cat)
                    .arg(out)
                    .arg(&proj.width)
                    .arg(&proj.rows)
                    .arg(&n_i);
                unsafe {
                    b.launch(cudarc::driver::LaunchConfig {
                        grid_dim: ((proj.rows as u32).div_ceil(2), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
        }

        // 4. Fused batched RoPE (Q+K) + cache_kv in 1 launch, then causal attention_fused.
        {
            let e = self.eagle3.as_mut().unwrap();
            let theta = e.rope_theta;
            let null_factors = 0u64;
            let mag = 1.0f32;
            let k_threads = if self.kv_format.is_block_quantized() {
                kw as u32
            } else {
                (kw / 2) as u32
            };
            let total_pairs = (((qw / 2) as u32).div_ceil(32) * 32 + k_threads).div_ceil(256);
            let fused_rk = self.functions["rotary_factored_cache_kv_batch"].clone();
            {
                let mut b = self.stream.launch_builder(&fused_rk);
                b.arg(&mut e.q)
                    .arg(&qw)
                    .arg(&mut e.k)
                    .arg(&e.v)
                    .arg(&mut e.keys)
                    .arg(&mut e.values)
                    .arg(&kw)
                    .arg(&dim)
                    .arg(&pos_i)
                    .arg(&theta)
                    .arg(&neox)
                    .arg(&null_factors)
                    .arg(&mag);
                unsafe {
                    b.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (total_pairs, n as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
            let group = (heads / kv_heads) as u32;
            let use_split_shared = count_i >= 512
                && self.work.attention_partials.is_some()
                && dim == 128
                && kv_heads > 0
                && heads % kv_heads == 0
                && (2..=8).contains(&group);
            if use_split_shared {
                let chunks = attention_splits(&self.weights.spec)
                    .min(attention_chunks(&self.weights.spec)) as i32;
                let need = n * (heads as usize) * (chunks as usize) * (dim as usize + 2);
                let partials = self.work.attention_partials.as_mut().unwrap();
                if partials.len() < need {
                    *partials = self.stream.alloc_zeros(need).map_err(failure)?;
                }
                let prefix_i = start_pos as i32;
                let n_i = n as i32;
                let tok_tiles = (n as u32).div_ceil(8);
                let split_fn = self.functions["attention_split_group_shared"].clone();
                let mut b = self.stream.launch_builder(&split_fn);
                b.arg(&e.q)
                    .arg(&e.keys)
                    .arg(&e.values)
                    .arg(&mut *partials)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&n_i)
                    .arg(&prefix_i);
                unsafe {
                    b.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (kv_heads as u32, chunks as u32, tok_tiles),
                        block_dim: (32 * group, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
                let comb_fn = self.functions["attention_combine_group_shared"].clone();
                let mut b2 = self.stream.launch_builder(&comb_fn);
                b2.arg(&*partials)
                    .arg(&mut e.attn)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&chunks)
                    .arg(&n_i)
                    .arg(&prefix_i);
                unsafe {
                    b2.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (heads as u32, 1, n as u32),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            } else {
                let attn_fn = self.functions["attention_warp128"].clone();
                let mut b = self.stream.launch_builder(&attn_fn);
                b.arg(&e.q)
                    .arg(&e.keys)
                    .arg(&e.values)
                    .arg(&mut e.attn)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&count_i);
                unsafe {
                    b.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (heads as u32, n as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
        }

        // 5. O_proj + residual + post_attention_layernorm + MLP (gate/up/swiglu/down) + residual.
        let total_w = (n * width) as i32;
        {
            let e = self.eagle3.as_mut().unwrap();
            let mut ob = self.stream.launch_builder(&q4k_fn);
            ob.arg(&e.o_proj.bytes)
                .arg(&e.attn)
                .arg(&mut e.proj)
                .arg(&e.o_proj.width)
                .arg(&e.o_proj.rows)
                .arg(&n_i);
            unsafe {
                ob.launch(cudarc::driver::LaunchConfig {
                    grid_dim: ((e.o_proj.rows as u32).div_ceil(2), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;

            let res_fn = self.functions["residual"].clone();
            {
                let mut rb = self.stream.launch_builder(&res_fn);
                rb.arg(&mut e.g).arg(&e.proj).arg(&total_w);
                unsafe {
                    rb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: vector(total_w),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            let norm_fn = self.functions["normalize"].clone();
            let eps = e.eps;
            {
                let mut nb = self.stream.launch_builder(&norm_fn);
                nb.arg(&e.g)
                    .arg(&e.post_attention_layernorm)
                    .arg(&mut e.norm_buf)
                    .arg(&width_i)
                    .arg(&eps);
                unsafe {
                    nb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (n as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            for (proj, out) in [(&e.gate_proj, &mut e.gate), (&e.up_proj, &mut e.up)] {
                let mut b = self.stream.launch_builder(&q4k_fn);
                b.arg(&proj.bytes)
                    .arg(&e.norm_buf)
                    .arg(out)
                    .arg(&proj.width)
                    .arg(&proj.rows)
                    .arg(&n_i);
                unsafe {
                    b.launch(cudarc::driver::LaunchConfig {
                        grid_dim: ((proj.rows as u32).div_ceil(2), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            let total_inter = (n * e.gate_proj.rows as usize) as i32;
            let swiglu_fn = self.functions["swiglu"].clone();
            {
                let mut sb = self.stream.launch_builder(&swiglu_fn);
                sb.arg(&mut e.gate).arg(&e.up).arg(&total_inter);
                unsafe {
                    sb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: vector(total_inter),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            {
                let mut db = self.stream.launch_builder(&q4k_fn);
                db.arg(&e.down_proj.bytes)
                    .arg(&e.gate)
                    .arg(&mut e.proj)
                    .arg(&e.down_proj.width)
                    .arg(&e.down_proj.rows)
                    .arg(&n_i);
                unsafe {
                    db.launch(cudarc::driver::LaunchConfig {
                        grid_dim: ((e.down_proj.rows as u32).div_ceil(2), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            {
                let mut rb = self.stream.launch_builder(&res_fn);
                rb.arg(&mut e.g).arg(&e.proj).arg(&total_w);
                unsafe {
                    rb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: vector(total_w),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            // Copy last token's hidden state g[n-1] into g[0] for subsequent drafting.
            let last_off = (n - 1) * width;
            let (mut left, right) = e.g.split_at_mut(last_off);
            let src = right.slice(0..width);
            let mut dst = left.slice_mut(0..width);
            self.stream.memcpy_dtod(&src, &mut dst).map_err(failure)?;
        }

        Ok(())
    }

    /// Tiled GEMM + Tensor-Core FlashAttention prompt prefill for EAGLE-3 (`9 <= n <= 256`).
    /// Reuses idle target workspace buffers (`self.work.{gate,up,q,k,v,attended,projected,normalized}`)
    /// without touching `self.work.x` and with zero extra VRAM allocation.
    fn eagle3_prefill_chunk(
        &mut self,
        tokens: &[i32],
        tap_offset: usize,
        start_pos: usize,
    ) -> Result<()> {
        let n = tokens.len();
        let n_i = n as i32;
        let s = &self.weights.spec;
        let width = s.width;
        let width_i = width as i32;
        let heads = s.heads as i32;
        let kv_heads = s.kv_heads as i32;
        let dim = s.dim as i32;
        let qw = (s.heads * s.dim) as i32;
        let kw = (s.kv_heads * s.dim) as i32;
        let pos_i = start_pos as i32;
        let count_i = (start_pos + 1) as i32;
        let neox = 1i32;
        let total_w = (n * width) as i32;
        let matmul = self.matmul;

        let gemm_fn = self.functions["gemm_packed_dense"].clone();
        let concat_fn = self.functions["eagle3_concat3"].clone();
        let emb_fn = self.functions["prefill_embedding"].clone();
        let norm_cat_fn = self.functions["eagle3_norm_cat"].clone();
        let fused_rk = self.functions["rotary_factored_cache_kv_batch"].clone();
        let res_fn = self.functions["residual"].clone();
        let norm_fn = self.functions["normalize"].clone();
        let swiglu_fn = self.functions["swiglu"].clone();

        let max_in = (3 * width)
            .max(2 * width)
            .max(self.eagle3.as_ref().unwrap().down_proj.width as usize);
        let use_mmq = matmul == CudaMatmul::Int8Fast
            && n >= 32
            && self
                .work
                .residual_mma3
                .as_ref()
                .is_some_and(|w| w.values.len() >= n * max_in)
            && self.functions.contains_key("quantize32_q8")
            && self.functions.contains_key("mmq_c1_pipe32");
        let q8_fn = use_mmq.then(|| self.functions["quantize32_q8"].clone());
        let pipe32_fn = use_mmq.then(|| self.functions["mmq_c1_pipe32"].clone());
        let pipe128_fn = use_mmq
            .then(|| self.functions.get("mmq_c1_pipe128").cloned())
            .flatten();
        let pipe128_smem = self
            .dynamic_shared
            .get("mmq_c1_pipe128")
            .copied()
            .unwrap_or(0);

        macro_rules! quantize_if_mmq {
            ($x:expr, $cols:expr) => {
                if let Some(qf) = &q8_fn {
                    let elems = (n * ($cols as usize)) as i32;
                    let mma3 = self.work.residual_mma3.as_mut().unwrap();
                    let mut b = self.stream.launch_builder(qf);
                    b.arg($x)
                        .arg(&mut mma3.values)
                        .arg(&mut mma3.scales)
                        .arg(&mut mma3.sums)
                        .arg(&elems)
                        .arg(&mut self.work.status);
                    unsafe {
                        b.launch(cudarc::driver::LaunchConfig {
                            grid_dim: ((elems as u32).div_ceil(256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                }
            };
        }

        macro_rules! proj_batch {
            ($proj:expr, $x:expr, $out:expr) => {{
                let proj: &DeviceTensor = $proj;
                if use_mmq {
                    let row_tiles = (proj.rows as u32).div_ceil(128);
                    let tiles64 = (n as u32).div_ceil(64);
                    let use_128 = pipe128_fn.is_some() && row_tiles * tiles64 >= 100;
                    let (func, cols_tiles, smem) = if use_128 {
                        (
                            pipe128_fn.as_ref().unwrap(),
                            (n as u32).div_ceil(128),
                            pipe128_smem,
                        )
                    } else {
                        (pipe32_fn.as_ref().unwrap(), (n as u32).div_ceil(32), 0u32)
                    };
                    let mma3 = self.work.residual_mma3.as_ref().unwrap();
                    let one = 1i32;
                    let zero = 0i32;
                    let mut b = self.stream.launch_builder(func);
                    b.arg(&proj.bytes)
                        .arg(&proj.kind)
                        .arg(&mma3.values)
                        .arg(&mma3.scales)
                        .arg(&mma3.sums)
                        .arg($out)
                        .arg(&proj.width)
                        .arg(&proj.rows)
                        .arg(&n_i)
                        .arg(&self.work.ids)
                        .arg(&one)
                        .arg(&zero)
                        .arg(&zero)
                        .arg(&mut self.work.status);
                    unsafe {
                        b.launch(cudarc::driver::LaunchConfig {
                            grid_dim: (row_tiles, cols_tiles, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: smem,
                        })
                    }
                    .map_err(failure)?;
                } else {
                    let mut b = self.stream.launch_builder(&gemm_fn);
                    b.arg(&proj.bytes)
                        .arg(&proj.kind)
                        .arg($x)
                        .arg($out)
                        .arg(&proj.width)
                        .arg(&proj.rows)
                        .arg(&n_i);
                    unsafe {
                        b.launch(cudarc::driver::LaunchConfig {
                            grid_dim: ((proj.rows as u32).div_ceil(64), (n as u32).div_ceil(64), 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                }
            }};
        }

        // 1. Concat [tap0, tap1, tap2] into work.gate -> fc -> work.normalized (g_batch).
        {
            let fc_width = self.eagle3.as_ref().unwrap().fc.width;
            {
                let e = self.eagle3.as_ref().unwrap();
                let t0 = e.tap_hidden[0].slice(tap_offset * width..(tap_offset + n) * width);
                let t1 = e.tap_hidden[1].slice(tap_offset * width..(tap_offset + n) * width);
                let t2 = e.tap_hidden[2].slice(tap_offset * width..(tap_offset + n) * width);
                let mut cb = self.stream.launch_builder(&concat_fn);
                cb.arg(&t0)
                    .arg(&t1)
                    .arg(&t2)
                    .arg(&mut self.work.gate)
                    .arg(&width_i);
                unsafe {
                    cb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: ((width as u32).div_ceil(256), n as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
            quantize_if_mmq!(&self.work.gate, fc_width);
            let e = self.eagle3.as_ref().unwrap();
            proj_batch!(&e.fc, &self.work.gate, &mut self.work.normalized);
        }

        // 2. Embeddings for `n` tokens into work.attended (emb_batch).
        {
            let ids = self.work.tokens.as_mut().unwrap();
            self.stream
                .memcpy_htod(tokens, &mut ids.slice_mut(0..n))
                .map_err(failure)?;
            let emb_w = &self.weights.embedding;
            let mut b = self.stream.launch_builder(&emb_fn);
            b.arg(&emb_w.bytes)
                .arg(&emb_w.kind)
                .arg(&*ids)
                .arg(&mut self.work.attended)
                .arg(&width_i);
            unsafe {
                b.launch(cudarc::driver::LaunchConfig {
                    grid_dim: ((width as u32).div_ceil(256), n as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        // 3. eagle3_norm_cat(emb=work.attended, g=work.normalized) -> work.up (inp_cat).
        {
            let e = self.eagle3.as_ref().unwrap();
            let eps = e.eps;
            let mut b = self.stream.launch_builder(&norm_cat_fn);
            b.arg(&self.work.attended)
                .arg(&self.work.normalized)
                .arg(&e.input_layernorm)
                .arg(&e.hidden_norm)
                .arg(&mut self.work.up)
                .arg(&width_i)
                .arg(&eps);
            unsafe {
                b.launch(cudarc::driver::LaunchConfig {
                    grid_dim: (n as u32, 2, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        // 4. Q, K, V projections -> work.q, work.k, work.v (1 shared INT8 input quantization!).
        {
            let q_in_w = self.eagle3.as_ref().unwrap().q_proj.width;
            quantize_if_mmq!(&self.work.up, q_in_w);
            let e = self.eagle3.as_ref().unwrap();
            proj_batch!(&e.q_proj, &self.work.up, &mut self.work.q);
            proj_batch!(&e.k_proj, &self.work.up, &mut self.work.k);
            proj_batch!(&e.v_proj, &self.work.up, &mut self.work.v);
        }

        // 5. Fused batched RoPE + KV cache + Tensor-Core causal FlashAttention -> work.attended.
        {
            let e = self.eagle3.as_mut().unwrap();
            let theta = e.rope_theta;
            let null_factors = 0u64;
            let mag = 1.0f32;
            let k_threads = if self.kv_format.is_block_quantized() {
                kw as u32
            } else {
                (kw / 2) as u32
            };
            let total_pairs = (((qw / 2) as u32).div_ceil(32) * 32 + k_threads).div_ceil(256);
            let mut b = self.stream.launch_builder(&fused_rk);
            b.arg(&mut self.work.q)
                .arg(&qw)
                .arg(&mut self.work.k)
                .arg(&self.work.v)
                .arg(&mut e.keys)
                .arg(&mut e.values)
                .arg(&kw)
                .arg(&dim)
                .arg(&pos_i)
                .arg(&theta)
                .arg(&neox)
                .arg(&null_factors)
                .arg(&mag);
            unsafe {
                b.launch(cudarc::driver::LaunchConfig {
                    grid_dim: (total_pairs, n as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;

            let mma_fast = matmul == CudaMatmul::Int8Fast && self.kv_format.is_sub_f32();
            let (attn_name, grid_y, threads) = if dim == 128
                && mma_fast
                && heads == 4 * kv_heads
                && self
                    .functions
                    .contains_key("attention_prefill_mma_fast4_g4d128")
            {
                (
                    "attention_prefill_mma_fast4_g4d128",
                    (n as u32).div_ceil(16),
                    128u32,
                )
            } else if dim == 128
                && mma_fast
                && heads == 8 * kv_heads
                && self.functions.contains_key("attention_prefill_mma_fast4")
            {
                (
                    "attention_prefill_mma_fast4",
                    (n as u32).div_ceil(8),
                    128u32,
                )
            } else {
                ("attention_prefill_flash4", (n as u32).div_ceil(4), 512u32)
            };
            let attn_fn = self.functions[attn_name].clone();
            let mut ab = self.stream.launch_builder(&attn_fn);
            ab.arg(&self.work.q)
                .arg(&e.keys)
                .arg(&e.values)
                .arg(&mut self.work.attended)
                .arg(&heads)
                .arg(&kv_heads)
                .arg(&n_i)
                .arg(&count_i);
            unsafe {
                ab.launch(cudarc::driver::LaunchConfig {
                    grid_dim: (kv_heads as u32, grid_y, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        // 6. O_proj + residual + post_attention_layernorm + MLP + residual.
        {
            let o_in_w = self.eagle3.as_ref().unwrap().o_proj.width;
            quantize_if_mmq!(&self.work.attended, o_in_w);
            {
                let e = self.eagle3.as_ref().unwrap();
                proj_batch!(&e.o_proj, &self.work.attended, &mut self.work.projected);
            }

            {
                let mut rb = self.stream.launch_builder(&res_fn);
                rb.arg(&mut self.work.normalized)
                    .arg(&self.work.projected)
                    .arg(&total_w);
                unsafe {
                    rb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: vector(total_w),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            {
                let e = self.eagle3.as_ref().unwrap();
                let eps = e.eps;
                let mut nb = self.stream.launch_builder(&norm_fn);
                nb.arg(&self.work.normalized)
                    .arg(&e.post_attention_layernorm)
                    .arg(&mut self.work.projected)
                    .arg(&width_i)
                    .arg(&eps);
                unsafe {
                    nb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (n as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            let gu_in_w = self.eagle3.as_ref().unwrap().gate_proj.width;
            quantize_if_mmq!(&self.work.projected, gu_in_w);
            let total_inter = {
                let e = self.eagle3.as_ref().unwrap();
                proj_batch!(&e.gate_proj, &self.work.projected, &mut self.work.gate);
                proj_batch!(&e.up_proj, &self.work.projected, &mut self.work.up);
                (n * e.gate_proj.rows as usize) as i32
            };

            {
                let mut sb = self.stream.launch_builder(&swiglu_fn);
                sb.arg(&mut self.work.gate)
                    .arg(&self.work.up)
                    .arg(&total_inter);
                unsafe {
                    sb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: vector(total_inter),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            let down_in_w = self.eagle3.as_ref().unwrap().down_proj.width;
            quantize_if_mmq!(&self.work.gate, down_in_w);
            {
                let e = self.eagle3.as_ref().unwrap();
                proj_batch!(&e.down_proj, &self.work.gate, &mut self.work.projected);
            }

            {
                let mut rb = self.stream.launch_builder(&res_fn);
                rb.arg(&mut self.work.normalized)
                    .arg(&self.work.projected)
                    .arg(&total_w);
                unsafe {
                    rb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: vector(total_w),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            let e = self.eagle3.as_mut().unwrap();
            let last_src = self.work.normalized.slice((n - 1) * width..n * width);
            let mut dst = e.g.slice_mut(0..width);
            self.stream
                .memcpy_dtod(&last_src, &mut dst)
                .map_err(failure)?;
        }

        Ok(())
    }

    /// Ingests `tokens.len()` accepted tokens paired with the target's tapped
    /// 3-layer hidden states (`tap_hidden[0..3][0..tokens.len()]`) starting at
    /// EAGLE-3 KV position `start_pos`, returning the first drafted token.
    pub fn eagle3_ingest_tapped(&mut self, tokens: &[i32], start_pos: usize) -> Result<i32> {
        Ok(self
            .eagle3_ingest_tapped_opt(tokens, start_pos, true)?
            .expect("sample_next=true always returns a token"))
    }

    /// Same as `eagle3_ingest_tapped`, but skips `lm_head` + GPU sync when
    /// `sample_next == false` (used by hybrid mode when SuffixDecoding handles
    /// the next step).
    pub fn eagle3_pending_start(&self) -> usize {
        self.eagle3_pending_start
    }

    pub fn eagle3_ingest_tapped_opt(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        sample_next: bool,
    ) -> Result<Option<i32>> {
        let width = self.weights.spec.width;
        // When target runs in the PLT1 R_1-rotated residual basis, unrotate the
        // 3 tapped hidden states back to the standard basis before EAGLE-3's `fc`.
        #[cfg(feature = "qtip-research")]
        if let Some(plt1) = &self.plt1_hyb
            && plt1.r1_signs.is_some()
        {
            let e = self.eagle3.as_mut().unwrap();
            for slot in 0..3 {
                plt1.r1_exit(&mut e.tap_hidden[slot], width, tokens.len())?;
            }
        }

        let is_q4k = self.eagle3.as_ref().is_some_and(|e| e.fc.kind == 12);

        if is_q4k {
            let max_prefill_chunk = {
                let s = &self.weights.spec;
                let e = self.eagle3.as_ref().unwrap();
                let qw = e.q_proj.rows as usize;
                let kw = e.k_proj.rows as usize;
                let inter = e.gate_proj.rows as usize;
                let group = if s.kv_heads > 0 {
                    s.heads / s.kv_heads
                } else {
                    0
                };
                let can_gemm = self.matmul.f32_tiled()
                    && self.functions.contains_key("gemm_packed_dense")
                    && self.functions.contains_key("attention_prefill_flash4")
                    && s.dim == 128
                    && s.kv_heads > 0
                    && s.heads % s.kv_heads == 0
                    && (1..=8).contains(&group)
                    && e.fc.width % 256 == 0
                    && e.q_proj.width % 256 == 0
                    && e.gate_proj.width % 256 == 0
                    && e.down_proj.width % 256 == 0;
                if can_gemm {
                    (self.work.gate.len() / (3 * width).max(inter))
                        .min(self.work.up.len() / inter.max(2 * width))
                        .min(self.work.q.len() / qw.max(width))
                        .min(self.work.k.len() / kw)
                        .min(self.work.v.len() / kw)
                        .min(self.work.attended.len() / qw.max(width))
                        .min(self.work.projected.len() / width)
                        .min(self.work.normalized.len() / width)
                        .min(self.work.tokens.as_ref().map_or(0, |t| t.len()))
                        .min(512)
                } else {
                    8
                }
            };
            let q4k_fn = self.functions["matvec_q4k_multi8"].clone();
            let mut offset = 0usize;
            while offset < tokens.len() {
                let rem = tokens.len() - offset;
                if rem > 8 && max_prefill_chunk > 8 {
                    let chunk_len = rem.min(max_prefill_chunk);
                    self.eagle3_prefill_chunk(
                        &tokens[offset..offset + chunk_len],
                        offset,
                        start_pos + offset,
                    )?;
                    offset += chunk_len;
                    continue;
                }
                let chunk_len = rem.min(8);
                if chunk_len == 1 {
                    let j = offset;
                    let matvec_fn = self.functions["matvec"].clone();
                    let matmul = self.matmul;
                    {
                        let e = self.eagle3.as_mut().unwrap();
                        for slot in 0..3 {
                            let src = e.tap_hidden[slot].slice(j * width..(j + 1) * width);
                            let mut dst = e.fc_in.slice_mut(slot * width..(slot + 1) * width);
                            self.stream.memcpy_dtod(&src, &mut dst).map_err(failure)?;
                        }
                        let zero = 0i32;
                        let mut fb = self.stream.launch_builder(&matvec_fn);
                        fb.arg(&e.fc.bytes)
                            .arg(&e.fc.kind)
                            .arg(&e.fc_in)
                            .arg(&mut e.g)
                            .arg(&e.fc.width)
                            .arg(&e.fc.rows)
                            .arg(&self.work.ids)
                            .arg(&zero)
                            .arg(&zero);
                        unsafe {
                            fb.launch(cudarc::driver::LaunchConfig {
                                grid_dim: matvec_grid(matmul, e.fc.kind, e.fc.rows, 1, e.fc.width),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    }
                    self.eagle3_midlayer_step(tokens[j], start_pos + j)?;
                } else {
                    {
                        let e = self.eagle3.as_mut().unwrap();
                        let concat_fn = self.functions["eagle3_concat3"].clone();
                        let t0 =
                            e.tap_hidden[0].slice(offset * width..(offset + chunk_len) * width);
                        let t1 =
                            e.tap_hidden[1].slice(offset * width..(offset + chunk_len) * width);
                        let t2 =
                            e.tap_hidden[2].slice(offset * width..(offset + chunk_len) * width);
                        let width_i = width as i32;
                        let mut cb = self.stream.launch_builder(&concat_fn);
                        cb.arg(&t0)
                            .arg(&t1)
                            .arg(&t2)
                            .arg(&mut e.fc_in)
                            .arg(&width_i);
                        unsafe {
                            cb.launch(cudarc::driver::LaunchConfig {
                                grid_dim: ((width as u32).div_ceil(256), chunk_len as u32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                        let n_i = chunk_len as i32;
                        let mut fb = self.stream.launch_builder(&q4k_fn);
                        fb.arg(&e.fc.bytes)
                            .arg(&e.fc_in)
                            .arg(&mut e.g)
                            .arg(&e.fc.width)
                            .arg(&e.fc.rows)
                            .arg(&n_i);
                        unsafe {
                            fb.launch(cudarc::driver::LaunchConfig {
                                grid_dim: ((e.fc.rows as u32).div_ceil(2), 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    }
                    self.eagle3_midlayer_batch(
                        &tokens[offset..offset + chunk_len],
                        start_pos + offset,
                    )?;
                }
                offset += chunk_len;
            }
            return if sample_next {
                Ok(Some(self.eagle3_sample_greedy()?))
            } else {
                Ok(None)
            };
        }

        let matvec_fn = self.functions["matvec"].clone();
        let matmul = self.matmul;
        for (j, &tok) in tokens.iter().enumerate() {
            // Concatenate [tap0[j], tap1[j], tap2[j]] into eagle.fc_in -> fc -> eagle.g.
            {
                let e = self.eagle3.as_mut().unwrap();
                for slot in 0..3 {
                    let src = e.tap_hidden[slot].slice(j * width..(j + 1) * width);
                    let mut dst = e.fc_in.slice_mut(slot * width..(slot + 1) * width);
                    self.stream.memcpy_dtod(&src, &mut dst).map_err(failure)?;
                }
                let zero = 0i32;
                let mut fb = self.stream.launch_builder(&matvec_fn);
                fb.arg(&e.fc.bytes)
                    .arg(&e.fc.kind)
                    .arg(&e.fc_in)
                    .arg(&mut e.g)
                    .arg(&e.fc.width)
                    .arg(&e.fc.rows)
                    .arg(&self.work.ids)
                    .arg(&zero)
                    .arg(&zero);
                unsafe {
                    fb.launch(cudarc::driver::LaunchConfig {
                        grid_dim: matvec_grid(matmul, e.fc.kind, e.fc.rows, 1, e.fc.width),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
            self.eagle3_midlayer_step(tok, start_pos + j)?;
        }
        if sample_next {
            Ok(Some(self.eagle3_sample_greedy()?))
        } else {
            Ok(None)
        }
    }

    /// Zero-sync device-chained ingest: ingests `tokens` paired with tapped hidden
    /// states and writes the first drafted token into `draft_chain_dev[0]` on GPU
    /// (zero CPU-GPU sync!). Pair with `eagle3_draft_chain_from_slot0`.
    pub fn eagle3_ingest_tapped_to_dev(&mut self, tokens: &[i32], start_pos: usize) -> Result<()> {
        self.eagle3_ingest_tapped_opt(tokens, start_pos, false)?;
        self.eagle3_sample_greedy_to_slot(0)
    }

    fn capture_eagle3_draft_graph(&mut self, count: usize, long_ctx: bool) -> Result<()> {
        let can_fuse_norm = self.matmul.f32_tiled()
            && self.weights.spec.width <= FUSED_NORM_MAX_WIDTH
            && self.functions.contains_key("residual_rmsnorm");
        self.stream.synchronize().map_err(failure)?;
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(failure)?;
        let submitted = (|| -> Result<()> {
            for step in 0..(count - 1) {
                self.eagle3_midlayer_step_impl(0, Some(step), 0, Some(long_ctx), can_fuse_norm)?;
                self.eagle3_sample_greedy_to_slot_inner(step + 1, can_fuse_norm, true)?;
            }
            Ok(())
        })();
        let captured = self.stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        submitted?;
        let graph = captured
            .map_err(failure)?
            .ok_or_else(|| failure("EAGLE-3 draft graph capture was empty"))?;
        self.eagle3
            .as_mut()
            .ok_or_else(|| invalid("EAGLE-3 not loaded"))?
            .draft_graphs
            .insert((count, long_ctx), graph);
        Ok(())
    }

    /// Greedy tokens of [`Self::eagle3_draft_levels_from_slot0`].
    pub fn eagle3_draft_chain_from_slot0(
        &mut self,
        start_pos: usize,
        count: usize,
    ) -> Result<Vec<i32>> {
        let levels = self.eagle3_draft_levels_from_slot0(start_pos, count)?;
        Ok(levels.iter().map(|l| l.main as i32).collect())
    }

    /// Generates `count` (`<= 16`) greedy draft tokens, each with the second-best candidate
    /// of its depth, starting from `draft_chain_dev[0]`
    /// (written by `eagle3_ingest_tapped_to_dev`) with ZERO intermediate syncs
    /// and a single captured CUDA Graph across all `count - 1` draft steps!
    pub(super) fn eagle3_draft_levels_from_slot0(
        &mut self,
        start_pos: usize,
        count: usize,
    ) -> Result<Vec<DraftLevel>> {
        if count > DRAFT_SLOTS {
            return Err(invalid("EAGLE-3 drafts at most 16 tokens per step"));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        if count >= 2 {
            let long_ctx = (start_pos + count) >= 512;
            let can_graph = self.matmul.f32_tiled()
                && self
                    .functions
                    .contains_key("rotary_factored_cache_kv_batch_graph");
            if can_graph {
                let key = (count, long_ctx);
                if !self
                    .eagle3
                    .as_ref()
                    .unwrap()
                    .draft_graphs
                    .contains_key(&key)
                {
                    self.capture_eagle3_draft_graph(count, long_ctx)?;
                }
                let e = self.eagle3.as_mut().unwrap();
                self.stream
                    .memcpy_htod(&[0i32, start_pos as i32, 0], &mut e.control)
                    .map_err(failure)?;
                e.draft_graphs[&key].launch().map_err(failure)?;
            } else {
                let can_fuse_norm = self.matmul.f32_tiled()
                    && self.weights.spec.width <= FUSED_NORM_MAX_WIDTH
                    && self.functions.contains_key("residual_rmsnorm");
                for step in 0..(count - 1) {
                    self.eagle3_midlayer_step_impl(
                        0,
                        Some(step),
                        start_pos + step,
                        None,
                        can_fuse_norm,
                    )?;
                    self.eagle3_sample_greedy_to_slot_inner(step + 1, can_fuse_norm, false)?;
                }
            }
        }
        let mut host = [0i32; 4 * DRAFT_SLOTS];
        {
            let e = self.eagle3.as_ref().unwrap();
            self.stream
                .memcpy_dtoh(&e.draft_chain_dev, &mut host)
                .map_err(failure)?;
        }
        self.stream.synchronize().map_err(failure)?;
        Ok(draft_levels(&host, count))
    }

    /// Generates `count` greedy draft tokens starting from `first_draft` (which
    /// was returned by `eagle3_ingest_tapped`) at EAGLE-3 KV positions
    /// `start_pos .. start_pos + count - 1`.
    /// Runs all `count - 1` steps back-to-back on the GPU with ZERO intermediate
    /// CPU-GPU syncs (1 single D2H read at the end!).
    pub fn eagle3_draft_chain(
        &mut self,
        first_draft: i32,
        start_pos: usize,
        count: usize,
    ) -> Result<Vec<i32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if count == 1 {
            return Ok(vec![first_draft]);
        }
        let can_fuse_norm = self.matmul.f32_tiled()
            && self.weights.spec.width <= FUSED_NORM_MAX_WIDTH
            && self.functions.contains_key("residual_rmsnorm");
        // Step 0 uses `first_draft` (host scalar); steps 1..count-1 read their
        // input token directly from `eagle.draft_chain_dev[step - 1]` on GPU!
        self.eagle3_midlayer_step_impl(first_draft, None, start_pos, None, can_fuse_norm)?;
        self.eagle3_sample_greedy_to_slot_inner(0, can_fuse_norm, false)?;
        for step in 1..(count - 1) {
            self.eagle3_midlayer_step_impl(
                0,
                Some(step - 1),
                start_pos + step,
                None,
                can_fuse_norm,
            )?;
            self.eagle3_sample_greedy_to_slot_inner(step, can_fuse_norm, false)?;
        }
        let mut tail = vec![0i32; count - 1];
        {
            let e = self.eagle3.as_ref().unwrap();
            self.stream
                .memcpy_dtoh(&e.draft_chain_dev.slice(0..count - 1), &mut tail)
                .map_err(failure)?;
        }
        self.stream.synchronize().map_err(failure)?;
        let mut drafted = Vec::with_capacity(count);
        drafted.push(first_draft);
        drafted.extend_from_slice(&tail);
        Ok(drafted)
    }

    /// Whether `verify_tree_greedy` can be replayed as a CUDA graph: the chain conditions of
    /// `verify_chain_greedy` plus those of the shared-prefix tree attention, the only tree
    /// attention that reads its position from the device.
    fn can_graph_tree(&self) -> bool {
        #[cfg(feature = "qtip-research")]
        {
            let s = &self.weights.spec;
            self.plt1_hyb.is_some()
                && self.decode.is_some()
                && self.matmul.f32_tiled()
                && self.diagnostic.is_none()
                && !self.force_prefill_path
                && self.deferred_embedding.is_none()
                && self.weights.gemma.is_none()
                && self.weights.embedding_norm.is_none()
                && self.weights.position_embedding.is_none()
                && s.rotary_dim == s.dim
                && s.dim <= 128
                && s.dim % 4 == 0
                && s.kv_heads > 0
                && s.heads % s.kv_heads == 0
                && (1..=8).contains(&(s.heads / s.kv_heads))
                && self.work.tokens.is_some()
                && self.work.attention_partials.is_some()
                && self.functions.contains_key("greedy_batch_argmax")
        }
        #[cfg(not(feature = "qtip-research"))]
        false
    }

    fn capture_tree_graph(&mut self, n: usize) -> Result<()> {
        let (Some(positions), Some(mask)) = (self.work.tree_pos.take(), self.work.tree_mask.take())
        else {
            return Err(failure("tree buffers missing"));
        };
        let captured = (|| {
            self.stream.synchronize().map_err(failure)?;
            self.stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .map_err(failure)?;
            let submitted = self
                .batched_prefill_inner(
                    &vec![0i32; n],
                    0,
                    false,
                    Some((&positions, &mask)),
                    true,
                    false,
                )
                .and_then(|()| self.verify_chain_tail(n));
            let captured = self.stream.end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            );
            submitted?;
            captured
                .map_err(failure)?
                .ok_or_else(|| failure("tree graph capture was empty"))
        })();
        // The graph holds the addresses of these two buffers, so they must stay allocated.
        self.work.tree_pos = Some(positions);
        self.work.tree_mask = Some(mask);
        self.verify_graphs.insert(TREE_GRAPH_KEY + n, captured?);
        Ok(())
    }

    /// `verify_tree_greedy` replayed from a CUDA graph per node count. The first tree of each
    /// size, and every tree on unsupported models, runs through `verify_tree_greedy` itself.
    pub(super) fn verify_tree_greedy_graphed(
        &mut self,
        tree: &crate::speculative::SpecTree,
        position: u32,
    ) -> Result<Vec<i32>> {
        let n = tree.len();
        if !(2..=16).contains(&n) || !self.can_graph_tree() {
            return self.verify_tree_greedy(tree, position);
        }
        // May reallocate, which drops the graphs.
        self.ensure_tree_attention_partials()?;
        let key = TREE_GRAPH_KEY + n;
        if !self.verify_graphs.contains_key(&key) {
            let out = self.verify_tree_greedy(tree, position)?;
            if let Err(e) = self.capture_tree_graph(n) {
                eprintln!("tree graph({n}) capture skipped: {e}");
            }
            return Ok(out);
        }

        self.quest_built_pages = self.quest_built_pages.min(position as usize / 64);
        self.ensure_quest_bounds(position as usize)?;
        let tokens: Vec<i32> = tree.tokens.iter().map(|&t| t as i32).collect();
        self.state
            .begin(&tokens, position, &self.weights.spec.info)?;
        if let Some(prefix) = &mut self.prefix {
            prefix.overwrite(position as usize);
        }
        if let Some(decode) = &mut self.decode {
            decode.sampled = None;
        }
        let positions: Vec<i32> = tree
            .depths
            .iter()
            .map(|&d| position as i32 + i32::from(d))
            .collect();
        let missing = || failure("tree verification workspace missing");
        let ids = self.work.tokens.as_mut().ok_or_else(missing)?;
        self.stream
            .memcpy_htod(&tokens, &mut ids.slice_mut(0..n))
            .map_err(failure)?;
        let d_positions = self.work.tree_pos.as_mut().ok_or_else(missing)?;
        self.stream
            .memcpy_htod(&positions, &mut d_positions.slice_mut(0..n))
            .map_err(failure)?;
        let d_mask = self.work.tree_mask.as_mut().ok_or_else(missing)?;
        self.stream
            .memcpy_htod(&tree.attn_mask[..n], &mut d_mask.slice_mut(0..n))
            .map_err(failure)?;
        self.stream
            .memcpy_htod(
                &[0i32, position as i32, 0, self.state.rope_delta],
                &mut self.verify_control,
            )
            .map_err(failure)?;
        self.verify_graphs[&key].launch().map_err(failure)?;
        let mut out = vec![0i32; n];
        let batch_tokens = self.work.batch_tokens.as_ref().ok_or_else(missing)?;
        self.stream
            .memcpy_dtoh(&batch_tokens.slice(0..n), &mut out)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        self.state.finish(n);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_levels_decode_the_four_kernel_sections() {
        let mut host = [0i32; 4 * DRAFT_SLOTS];
        host[0] = 11;
        host[1] = 12;
        host[DRAFT_SLOTS] = 21;
        host[DRAFT_SLOTS + 1] = 22;
        for (i, p) in [0.5f32, 0.25, 0.75, 0.125].into_iter().enumerate() {
            host[2 * DRAFT_SLOTS + i] = p.to_bits() as i32;
        }
        let levels = draft_levels(&host, 2);
        assert_eq!(levels.len(), 2);
        let l = levels[0];
        assert_eq!((l.main, l.alt, l.p_main, l.p_alt), (11, 21, 0.5, 0.25));
        let l = levels[1];
        assert_eq!((l.main, l.alt, l.p_main, l.p_alt), (12, 22, 0.75, 0.125));
    }

    #[test]
    #[ignore = "requires CUDA 13; run serially in release mode"]
    fn eagle3_top2_matches_host_reference() -> Result<()> {
        let context = cudarc::driver::CudaContext::new(0).map_err(failure)?;
        let stream = context.default_stream();
        let module = context
            .load_module(super::super::cache::compile(
                None,
                EAGLE3_TOP2_CU,
                CompileOptions {
                    fmad: Some(false),
                    ..Default::default()
                },
            )?)
            .map_err(failure)?;
        let function = module.load_function("eagle3_top2_d2t").map_err(failure)?;
        for vocab in [1usize, 2, 255, 257, 32_000] {
            for case in 0..4 {
                let mut logits: Vec<f32> = (0..vocab)
                    .map(|i| ((i * 7919 + case * 31) % 1009) as f32 / 100.0)
                    .collect();
                match case {
                    1 => logits.fill(1.0),
                    2 => logits[0] = f32::NAN,
                    3 => logits.fill(f32::NAN),
                    _ => {}
                }
                let d2t: Vec<i32> = (0..vocab as i32).map(|i| 3 * i).collect();
                let mut order: Vec<usize> =
                    (0..vocab).filter(|&i| logits[i].is_finite()).collect();
                order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
                let mass: f64 = order
                    .iter()
                    .map(|&i| f64::from(logits[i] - logits[order[0]]).exp())
                    .sum();

                let d_logits = stream.clone_htod(&logits).map_err(failure)?;
                let d_d2t = stream.clone_htod(&d2t).map_err(failure)?;
                let mut out = stream
                    .alloc_zeros::<i32>(4 * DRAFT_SLOTS)
                    .map_err(failure)?;
                let mut control = stream.clone_htod(&[0i32, 41, 0]).map_err(failure)?;
                let (count, slot) = (vocab as i32, 1i32);
                let mut b = stream.launch_builder(&function);
                b.arg(&d_logits)
                    .arg(&count)
                    .arg(&d_d2t)
                    .arg(&mut out)
                    .arg(&slot)
                    .arg(&mut control);
                unsafe {
                    b.launch(cudarc::driver::LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
                let mut host = [0i32; 4 * DRAFT_SLOTS];
                stream.memcpy_dtoh(&out, &mut host).map_err(failure)?;
                let control = stream.clone_dtoh(&control).map_err(failure)?;
                stream.synchronize().map_err(failure)?;
                assert_eq!(control, [0, 42, 0]);
                let got = draft_levels(&host, 2)[1];
                let token = |rank: usize| order.get(rank).map(|&i| 4 * i as u32);
                let p = |rank: usize| {
                    order.get(rank).map_or(0.0, |&i| {
                        (f64::from(logits[i] - logits[order[0]]).exp() / mass) as f32
                    })
                };
                assert_eq!(got.main, token(0).unwrap_or(0), "vocab {vocab} case {case}");
                assert_eq!(got.alt, token(1).unwrap_or(got.main));
                assert!((got.p_main - p(0)).abs() <= 1e-4 * p(0));
                assert!((got.p_alt - p(1)).abs() <= 1e-4 * p(1));
            }
        }
        Ok(())
    }

    /// Set `PALITO_TEST_EAGLE3_BUNDLE` to a `.palito` file with an EAGLE-3 head.
    #[test]
    #[ignore = "requires CUDA 13 and PALITO_TEST_EAGLE3_BUNDLE; run serially in release mode"]
    fn eagle3_tree_decode_matches_token_by_token_decode() -> Result<()> {
        use crate::{
            Config, GenerationMode,
            backend::Backend,
            cuda::CudaOptions,
            speculative::{SpecTree, TreeSpeculator},
        };
        let path = std::path::PathBuf::from(
            std::env::var("PALITO_TEST_EAGLE3_BUNDLE").map_err(failure)?,
        );
        let open = |context_tokens: u32, prefix_cache: bool| {
            CudaBackend::open(
                &path,
                &Config {
                    context_tokens,
                    batch_tokens: context_tokens.min(512),
                    prefill_chunk: context_tokens.min(512),
                    threads: 4,
                },
                CudaOptions {
                    matmul: CudaMatmul::Int8Fast,
                    decode_graph: true,
                    prefix_cache,
                    ..Default::default()
                },
            )
        };
        // Emits `count` tokens one forward pass at a time after `prompt` at `position`.
        fn step_by_step(
            b: &mut CudaBackend,
            prompt: &[i32],
            position: usize,
            count: usize,
        ) -> Result<Vec<i32>> {
            b.evaluate_for_sampling(prompt, position as u32)?;
            let mut position = position + prompt.len();
            let mut out = vec![b.sample_greedy()?];
            while out.len() < count {
                b.evaluate_for_sampling(&out[out.len() - 1..], position as u32)?;
                position += 1;
                out.push(b.sample_greedy()?);
            }
            Ok(out)
        }
        let mut b = open(1024, true)?;
        assert!(b.eagle3.is_some(), "the bundle has no EAGLE-3 head");
        let prompt = b.tokenize("The three main causes of the French Revolution were")?;
        let reference = step_by_step(&mut b, &prompt, 0, 160)?;

        // 1. Two consecutive turns through the automatic speculative path.
        b.reset()?;
        b.evaluate_for_sampling(&prompt, 0)?;
        let first = b.sample_tokens(96, GenerationMode::FixedLength)?;
        assert_eq!(first, reference[..96]);
        assert_eq!(b.state.position, prompt.len() + 95);
        assert_eq!(b.prompt_history.len(), b.state.position);
        assert_eq!(b.prompt_history[prompt.len()..], reference[..95]);
        b.evaluate_for_sampling(&first[95..], b.state.position as u32)?;
        assert_eq!(b.sample_tokens(64, GenerationMode::FixedLength)?, reference[96..]);

        // 2. Eager tree, graphed tree and chain verification agree on the chain rows.
        let position = prompt.len();
        let root = reference[0] as u32;
        let right: Vec<u32> = reference[1..].iter().map(|&t| t as u32).collect();
        let wrong = |d: usize| if right[d] == 100 { 101 } else { 100 };
        let nodes = [
            (root, -1),
            (right[0], 0),
            (right[1], 1),
            (right[2], 2),
            (wrong(0), 0),
            (wrong(1), 1),
        ];
        let tree = SpecTree::from_nodes(&nodes);
        let chain: Vec<i32> = reference[..4].to_vec();
        let mut outputs = Vec::new();
        for _ in 0..3 {
            b.reset()?;
            b.evaluate_for_sampling(&prompt, 0)?;
            outputs.push(b.verify_tree_greedy_graphed(&tree, position as u32)?);
        }
        assert!(b.verify_graphs.contains_key(&(TREE_GRAPH_KEY + nodes.len())));
        assert_eq!(outputs[0], outputs[1]);
        assert_eq!(outputs[1], outputs[2]);
        b.reset()?;
        b.evaluate_for_sampling(&prompt, 0)?;
        let chain_output = b.verify_chain_greedy(&chain, position as u32)?;
        assert_eq!(outputs[0][..4], chain_output[..]);

        // 3. Accepting a second branch moves its K/V row, rounds its logits identically to
        // chain verification of the same path (tests `s3-attention-tree-rank.patch`), and
        // decoding continues exactly.
        let vocab = b.weights.spec.info.vocab_tokens as usize;
        let read_batch_logits_row = |b: &CudaBackend, row: usize| -> Result<Vec<f32>> {
            let logits = b
                .work
                .batch_logits
                .as_ref()
                .ok_or_else(|| failure("batch_logits missing"))?;
            let mut host = vec![0.0f32; vocab];
            b.stream
                .memcpy_dtoh(&logits.slice(row * vocab..(row + 1) * vocab), &mut host)
                .map_err(failure)?;
            b.stream.synchronize().map_err(failure)?;
            Ok(host)
        };
        b.reset()?;
        b.evaluate_for_sampling(&prompt, 0)?;
        let _ = b.verify_chain_greedy(&reference[..3], position as u32)?;
        let chain_branch_logits = read_batch_logits_row(&b, 2)?;

        b.reset()?;
        b.evaluate_for_sampling(&prompt, 0)?;
        let nodes = [(root, -1), (right[0], 0), (wrong(1), 1), (wrong(2), 2), (right[1], 1)];
        let tree = SpecTree::from_nodes(&nodes);
        let target = TreeSpeculator::verify_tree(&mut b, &tree, position)?;
        let tree_branch_logits = read_batch_logits_row(&b, 4)?;
        assert_eq!(
            tree_branch_logits, chain_branch_logits,
            "branch node 4 logits diverged from chain node 2 at the same prefix_len"
        );
        let accepted = tree.accept_greedy(&target, 9, |_| false);
        assert_eq!(accepted.path_nodes, [0, 1, 4]);
        assert_eq!(accepted.tokens, right[..3]);
        b.commit(&tree, &accepted, position)?;
        let rest = step_by_step(&mut b, &reference[3..4], position + 3, 40)?;
        assert_eq!(rest, reference[4..44]);

        // 4. Repeated identical prompt with prefix_cache enabled: both plain decode
        // (chunk-invariant exact prefix cache leaving 1 token) and EAGLE-3 must emit the
        // same tokens on the cached second request as on the uncached first request.
        let run_cached_pair = |b: &mut CudaBackend, prompt: &[i32]| -> Result<(Vec<i32>, Vec<i32>)> {
            if let Some(prefix) = &mut b.prefix {
                prefix.overwrite(0);
            }
            let expect = if b.prompt_chunk_invariant() {
                prompt.len().saturating_sub(1)
            } else {
                0
            };
            let mut one = |expect_restored: usize| -> Result<Vec<i32>> {
                b.reset()?;
                let restored = b.restore_prefix(prompt)?;
                assert_eq!(restored, expect_restored);
                b.evaluate_for_sampling(&prompt[restored..], restored as u32)?;
                b.store_prefix(prompt)?;
                b.sample_tokens(64, GenerationMode::FixedLength)
            };
            let first = one(0)?;
            let second = one(expect)?;
            Ok((first, second))
        };
        let (spec_a, spec_b) = run_cached_pair(&mut b, &prompt)?;
        assert_eq!(spec_a, spec_b, "EAGLE-3 cached repeat diverged");
        let saved_eagle = b.eagle3.take();
        let plain_pair = run_cached_pair(&mut b, &prompt);
        b.eagle3 = saved_eagle;
        let (plain_a, plain_b) = plain_pair?;
        assert_eq!(
            plain_a, plain_b,
            "plain exact-prefix repeat diverged (check device_sample on 1-token invariant tail)"
        );
        drop(b);

        // 5. Generation may fill the context to its last row.
        let context = prompt.len() + 40;
        let mut b = open(context as u32, false)?;
        b.evaluate_for_sampling(&prompt, 0)?;
        let full = b.sample_tokens(1000, GenerationMode::FixedLength)?;
        assert_eq!(full, reference[..41]);
        assert_eq!(b.state.position, context);
        Ok(())
    }

    /// Greedy output with the EAGLE-3 head must equal greedy output of the same backend
    /// with the head removed (what `PALITO_NO_EAGLE3=1` loads). Short prompts (16 tokens
    /// or fewer) once took another prefill path whenever the head was loaded, so
    /// Llama-3.1-8B diverged from the first token. Set `PALITO_TEST_EAGLE3_BUNDLE`.
    #[test]
    #[ignore = "requires CUDA 13 and PALITO_TEST_EAGLE3_BUNDLE; run serially in release mode"]
    fn eagle3_greedy_matches_backend_without_head() -> Result<()> {
        use crate::{Config, GenerationMode, backend::Backend, cuda::CudaOptions};
        let path =
            std::path::PathBuf::from(std::env::var("PALITO_TEST_EAGLE3_BUNDLE").map_err(failure)?);
        let mut b = CudaBackend::open(
            &path,
            &Config {
                context_tokens: 1024,
                batch_tokens: 128,
                prefill_chunk: 64,
                threads: 4,
            },
            CudaOptions {
                matmul: CudaMatmul::Int8Fast,
                decode_graph: true,
                ..Default::default()
            },
        )?;
        assert!(b.eagle3.is_some(), "the bundle has no EAGLE-3 head");
        let prompts = [
            "Here is a Rust function that implements an LRU cache:",
            "Question: A train travels 120 km in 1.5 hours, then 200 km in 2.5 hours. \
             What is its average speed for the whole trip? Show each step.\nAnswer:",
        ];
        let run = |b: &mut CudaBackend, prompt: &[i32]| -> Result<Vec<i32>> {
            b.reset()?;
            b.restore_prefix(prompt)?;
            b.evaluate_for_sampling(prompt, 0)?;
            b.store_prefix(prompt)?;
            b.sample_tokens(128, GenerationMode::FixedLength)
        };
        for text in prompts {
            let prompt = b.tokenize(text)?;
            let with_head = run(&mut b, &prompt)?;
            let head = b.eagle3.take();
            let without_head = run(&mut b, &prompt);
            b.eagle3 = head;
            let without_head = without_head?;
            assert_eq!(
                with_head, without_head,
                "EAGLE-3 greedy output differs from plain greedy output for {text:?}"
            );
        }
        Ok(())
    }

    /// Set `PALITO_TEST_RECYCLING_MODEL` to a dense `.palito` file without a draft head.
    #[test]
    #[ignore = "requires CUDA 13 and PALITO_TEST_RECYCLING_MODEL; run serially in release mode"]
    fn token_recycling_matches_plain_decode() -> Result<()> {
        use crate::{Config, GenerationMode, backend::Backend, cuda::CudaOptions};
        let path = std::path::PathBuf::from(
            std::env::var("PALITO_TEST_RECYCLING_MODEL").map_err(failure)?,
        );
        let mut b = CudaBackend::open(
            &path,
            &Config {
                context_tokens: 1024,
                batch_tokens: 512,
                prefill_chunk: 512,
                threads: 4,
            },
            CudaOptions {
                matmul: CudaMatmul::Int8Fast,
                decode_graph: true,
                ..Default::default()
            },
        )?;
        for text in [
            "The three main causes of the French Revolution were",
            "Count: 1, 2, 3, 4, 5, 6, 7, 8,",
        ] {
            let prompt = b.tokenize(text)?;
            let mut run = |enabled: &str| -> Result<(Vec<i32>, usize)> {
                // SAFETY: the test runs serially (see `ignore`).
                unsafe { std::env::set_var("PALITO_TOKEN_RECYCLING", enabled) };
                assert_eq!(b.token_recycling_enabled(), enabled == "1");
                b.reset()?;
                b.evaluate_for_sampling(&prompt, 0)?;
                let tokens = b.sample_tokens(256, GenerationMode::FixedLength)?;
                Ok((tokens, b.state.position))
            };
            let plain = run("0")?;
            let recycled = run("1")?;
            unsafe { std::env::remove_var("PALITO_TOKEN_RECYCLING") };
            assert_eq!(plain.1, prompt.len() + 255);
            assert_eq!(recycled, plain);
        }
        Ok(())
    }
}
