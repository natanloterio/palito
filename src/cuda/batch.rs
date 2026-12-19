use super::*;
use cudarc::driver::{DevicePtr, DevicePtrMut};

/// Runs `$fallback` unless `$t` is QTIP3, which takes the batched tensor-core
/// path (`qtip::QtipKernel::matmul`) instead: int8 under int8-fast, exact
/// weights with FP16 inputs otherwise.
macro_rules! qtip_or {
    ($self:ident, $t:expr, $x:expr, $y:expr, $n:expr, $fallback:block) => {{
        #[cfg(feature = "qtip-research")]
        if $t.is_qtip() {
            $self
                .qtip
                .as_mut()
                .ok_or_else(|| failure("QTIP3 kernels are not loaded"))?
                .matmul(
                    &$self.stream,
                    $t,
                    $x,
                    $y,
                    $n as usize,
                    $self.matmul == CudaMatmul::Int8Fast,
                )?;
        } else $fallback
        #[cfg(not(feature = "qtip-research"))]
        $fallback
    }};
}

fn reference_dense_shape(
    matmul: CudaMatmul,
    kind: i32,
    width: i32,
    rows: i32,
    tokens: i32,
) -> bool {
    matmul.f32_tiled()
        && tokens >= 256
        && matches!(kind, 12 | 14)
        && matches!((width, rows), (2048, 4096) | (4096, 2048) | (2048, 512))
}

/// Register-blocked packed GEMM (gemm.cu): tiled profile, K-quant rows, enough
/// tokens to fill 64-token tiles.
fn packed_gemm_shape(matmul: CudaMatmul, tensor: &DeviceTensor, tokens: i32) -> bool {
    matmul.f32_tiled() && tokens >= 64 && matches!(tensor.kind, 12 | 14) && tensor.width % 256 == 0
}

/// FP16 / BF16 tensor-core GEMM (gemm_f16.cu) for F16 or BF16 weights in the relaxed
/// tensor-core profiles (`tokens >= 128`).
fn f16_tensor_shape(matmul: CudaMatmul, tensor: &DeviceTensor, tokens: i32) -> bool {
    matmul.tensor_prefill()
        && tokens >= 128
        && matches!(tensor.kind, 1 | 30)
        && tensor.width % 32 == 0
}

/// Small-M (`2 <= tokens < 128`) FP16 / BF16 64x32 Tensor-Core GEMM with Split-K.
fn f16_small_tensor_shape(matmul: CudaMatmul, tensor: &DeviceTensor, tokens: i32) -> bool {
    matmul.tensor_prefill()
        && (2..128).contains(&tokens)
        && matches!(tensor.kind, 1 | 30)
        && tensor.width % 32 == 0
}

fn f16_small_bk64_shape(matmul: CudaMatmul, tensor: &DeviceTensor, tokens: i32) -> bool {
    matmul.tensor_prefill()
        && (2..128).contains(&tokens)
        && matches!(tensor.kind, 1 | 30)
        && tensor.width % 64 == 0
}

/// Small-M (`2 <= tokens <= 64`) Q8_0 INT8 Tensor-Core GEMM (`BM=64, BN=32|64, BK=64`) with Split-K.
fn q8_0_small_params_ok(matmul: CudaMatmul, kind: i32, width: i32, tokens: i32) -> bool {
    matmul == CudaMatmul::Int8Fast
        && (2..=64).contains(&tokens)
        && kind == 8
        && width >= 256
        && width % 256 == 0
}

fn q8_0_small_shape(matmul: CudaMatmul, tensor: &DeviceTensor, tokens: i32) -> bool {
    q8_0_small_params_ok(matmul, tensor.kind, tensor.width, tokens)
}

fn f16_small_splits(width: i32, rows: i32, tokens: i32, blocks: u32, scratch_floats: usize) -> u32 {
    let max_blocks: u32 = 340;
    let mut splits = 1u32;
    while width > 0
        && (width as u32) % (splits * 2 * 64) == 0
        && blocks * splits * 2 <= max_blocks
        && (splits as usize * 2) * tokens.max(0) as usize * rows.max(0) as usize <= scratch_floats
    {
        splits *= 2;
    }
    splits
}

fn f16_small_bk64_splits(
    width: i32,
    total_rows: i32,
    tokens: i32,
    blocks: u32,
    scratch_floats: usize,
) -> u32 {
    if width < 64 || total_rows <= 0 || tokens <= 0 || blocks == 0 {
        return 1;
    }
    let chunks = (width as u32) / 64;
    let max_k_splits = (chunks / 4).max(1);
    let per_split = (tokens as usize).saturating_mul(total_rows as usize);
    let max_mem_splits = if per_split > 0 {
        (scratch_floats / per_split) as u32
    } else {
        1
    };
    let cap = max_k_splits.min(max_mem_splits).max(1);
    if blocks >= 680 {
        return 1;
    }
    let mut target = (680 / blocks).max(1);
    if target == 1 && blocks < 510 {
        target = (1360 / blocks).clamp(1, 3);
    }
    target.min(cap).max(1)
}

macro_rules! launch_f16_small_or {
    ($backend:ident, $tensor:expr, $input:expr, $output:expr, $tokens:expr, $scratch:expr, $fallback:block) => {{
        let t = $tensor;
        let n_tok: i32 = $tokens;
        if t.kind == crate::gguf::FP8_BLOCK128_KIND as i32 {
            let fp8 = $backend
                .fp8
                .as_ref()
                .ok_or_else(|| failure("FP8 kernels missing"))?;
            if n_tok == 1 {
                fp8.launch_matvec(
                    &$backend.stream,
                    &t.bytes,
                    $input,
                    $output,
                    t.rows,
                    t.width,
                    &mut $backend.work.status,
                )?;
            } else {
                let fp8_q = $backend
                    .work
                    .fp8_q
                    .as_mut()
                    .ok_or_else(|| failure("FP8 activation workspace missing"))?;
                let fp8_scales = $backend
                    .work
                    .fp8_scales
                    .as_mut()
                    .ok_or_else(|| failure("FP8 scale workspace missing"))?;
                fp8.launch_quantize_128(
                    &$backend.stream,
                    $input,
                    fp8_q,
                    fp8_scales,
                    n_tok * t.width,
                    &mut $backend.work.status,
                )?;
                let w_ptr = t.bytes.device_ptr(&$backend.stream).0;
                let y_ptr = ($output).device_ptr_mut(&$backend.stream).0;
                fp8.launch_prompt_multi(
                    &$backend.stream,
                    &[(w_ptr, y_ptr, t.rows)],
                    fp8_q,
                    fp8_scales,
                    t.width,
                    n_tok,
                    None,
                    &mut $backend.work.status,
                )?;
            }
        } else if t.kind == crate::gguf::NVFP4_KIND as i32 {
            let (kname, grid, threads) =
                super::nvfp4::nvfp4_matmul_launch(t.rows as u32, n_tok as u32);
            launch!(
                $backend,
                kname,
                grid; threads,
                &t.bytes,
                &t.kind,
                $input,
                $output,
                &t.width,
                &t.rows,
                &n_tok
            );
        } else if f16_small_bk64_shape($backend.matmul, t, n_tok) {
            let gx = (t.rows as u32).div_ceil(64);
            let gy = (n_tok as u32).div_ceil(32);
            let scratch_opt: Option<&mut CudaSlice<f32>> = $scratch;
            let scratch_len = scratch_opt.as_ref().map_or(0, |b| b.len());
            let splits = f16_small_bk64_splits(t.width, t.rows, n_tok, gx * gy, scratch_len);
            if splits > 1 {
                let partials = scratch_opt.unwrap();
                let splits_i32 = splits as i32;
                let count = (n_tok as usize) * (t.rows as usize);
                let count_i32 = count as i32;
                launch!(
                    $backend,
                    "gemm_f16_small_bk64",
                    (gx, gy, splits); 128,
                    &t.bytes,
                    &t.kind,
                    $input,
                    &mut *partials,
                    &t.width,
                    &t.rows,
                    &n_tok
                );
                launch!(
                    $backend,
                    "mmq_splitk_reduce",
                    ((count as u32).div_ceil(256), 1, 1); 256,
                    &*partials,
                    $output,
                    &count_i32,
                    &splits_i32,
                    &mut $backend.work.status
                );
            } else {
                launch!(
                    $backend,
                    "gemm_f16_small_bk64",
                    (gx, gy, 1); 128,
                    &t.bytes,
                    &t.kind,
                    $input,
                    $output,
                    &t.width,
                    &t.rows,
                    &n_tok
                );
            }
        } else if f16_small_tensor_shape($backend.matmul, t, n_tok) {
            let gx = (t.rows as u32).div_ceil(64);
            let gy = (n_tok as u32).div_ceil(32);
            let scratch_opt: Option<&mut CudaSlice<f32>> = $scratch;
            let scratch_len = scratch_opt.as_ref().map_or(0, |b| b.len());
            let splits = f16_small_splits(t.width, t.rows, n_tok, gx * gy, scratch_len);
            if splits > 1 {
                let partials = scratch_opt.unwrap();
                let splits_i32 = splits as i32;
                let count = (n_tok as usize) * (t.rows as usize);
                let count_i32 = count as i32;
                launch!(
                    $backend,
                    "gemm_f16_small",
                    (gx, gy, splits); 128,
                    &t.bytes,
                    &t.kind,
                    $input,
                    &mut *partials,
                    &t.width,
                    &t.rows,
                    &n_tok
                );
                launch!(
                    $backend,
                    "mmq_splitk_reduce",
                    ((count as u32).div_ceil(256), 1, 1); 256,
                    &*partials,
                    $output,
                    &count_i32,
                    &splits_i32,
                    &mut $backend.work.status
                );
            } else {
                launch!(
                    $backend,
                    "gemm_f16_small",
                    (gx, gy, 1); 128,
                    &t.bytes,
                    &t.kind,
                    $input,
                    $output,
                    &t.width,
                    &t.rows,
                    &n_tok
                );
            }
        } else $fallback
    }};
}

fn residual_projection(matmul: CudaMatmul, tensor: &DeviceTensor, tokens: i32) -> bool {
    if tensor.kind == 140 {
        return matmul == CudaMatmul::Int8Fast && tokens >= 1 && tensor.width % 256 == 0;
    }
    matmul.residual_components() > 0
        && tokens >= matmul.residual_min_tokens() as i32
        && (matches!(tensor.kind, 12 | 14)
            || (matches!(matmul, CudaMatmul::Int8Prefill | CudaMatmul::Int8Fast)
                && matches!(tensor.kind, 8 | 13)))
        && tensor.width % 256 == 0
}

fn dense_mma3_splits(width: i32, rows: i32, tokens: i32, scratch_floats: usize) -> u32 {
    if width <= 0 || rows <= 0 || tokens <= 0 {
        return 1;
    }
    let base_ctas = (rows as u32).div_ceil(32) * (tokens as u32).div_ceil(32);
    let mut splits = 1u32;
    while (width as u32) % (splits * 2 * 128) == 0
        && base_ctas * (splits * 2) <= 1024
        && (splits as usize * 2)
            .saturating_mul(tokens as usize)
            .saturating_mul(rows as usize)
            <= scratch_floats
    {
        splits *= 2;
    }
    splits
}

// int8-prefill quantizes attention-projection inputs as the S16 pair and FFN
// inputs (expert gate/up/down) as three components: the pair's ~16-bit
// activations flip Qwen3-30B expert routing on a 2.9k prompt (logit max_abs 0.73,
// first token changed), three components on the FFN keep F32 tokens.
macro_rules! prepare_residual {
    ($backend:ident,$input:expr,$count:expr) => {
        prepare_residual!($backend, $input, $count, false)
    };
    ($backend:ident,$input:expr,$count:expr,$pair:expr) => {
        prepare_residual!($backend, $input, $count, $pair, false)
    };
    // $q8w: a Q8_0 projection reads this input, so the S16 pair caps its factor at
    // 4096 (quantize32_residual_pair_q8w): K * dot1 with |dot1| <= 32 * 127 * 127
    // overflows the int32 MMQ accumulator at the generic 32768.
    ($backend:ident,$input:expr,$count:expr,$pair:expr,$q8w:expr) => {{
        let count: i32 = $count;
        if $backend.matmul.integer_mma() {
            let format = match $backend.matmul {
                CudaMatmul::Int8Fast => ResidualFormat::Single,
                CudaMatmul::Int8Prefill if $pair => ResidualFormat::Pair,
                _ => ResidualFormat::Three,
            };
            let work = $backend
                .work
                .residual_mma3
                .as_mut()
                .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
            work.format = format;
            launch!(
                $backend,
                match format {
                    ResidualFormat::Single => "quantize32_q8",
                    ResidualFormat::Pair if $q8w => "quantize32_residual_pair_q8w",
                    ResidualFormat::Pair => "quantize32_residual_pair",
                    ResidualFormat::Three => "residual_quantize32_precise3",
                },
                ((count as u32).div_ceil(256), 1, 1),
                $input,
                &mut work.values,
                &mut work.scales,
                &mut work.sums,
                &count,
                &mut $backend.work.status
            );
        } else {
            let work = $backend
                .work
                .residual_int8
                .as_mut()
                .ok_or_else(|| failure("residual INT8 workspace missing"))?;
            launch!(
                $backend,
                "residual_quantize32",
                ((count as u32).div_ceil(256), 1, 1),
                $input,
                &mut work.q0,
                &mut work.q1,
                &mut work.scales,
                &mut work.sums,
                &count,
                &mut $backend.work.status
            );
        }
    }};
}

macro_rules! project_residual {
    ($backend:ident,$tensor:expr,$input:expr,$output:expr,$tokens:expr,$grouped:expr,$major:expr,$used:expr,$slots:expr,$scratch:expr) => {{
        let tensor = $tensor;
        let tokens:i32 = $tokens;
        let grouped = i32::from($grouped);
        let major:i32 = $major;
        let used:i32 = $used;
        let mut scratch: Option<&mut CudaSlice<f32>> = $scratch;
        let groups = $backend.work.groups.as_ref().unwrap_or(&$backend.work.ids);
        let grid = ((tensor.rows as u32).div_ceil(32),
            if grouped!=0 {$slots}
            else {(tokens as u32).div_ceil(32)},1);
        #[cfg(test)]
        let fp16 = $backend.functions.contains_key("projection_fp16_packed");
        #[cfg(not(test))]
        let fp16 = false;
        if fp16 {
            launch!($backend,"projection_fp16_packed",grid;128,
                &tensor.bytes,&tensor.kind,$input,$output,&tensor.width,&tensor.rows,
                &tokens,groups,&used,&grouped,&major,&mut $backend.work.status);
        } else if let (true, Some(mix)) = (grouped != 0, $backend.work.group_mix) {
            // int8-fast mixed expert tiles: one high-occupancy v2 MMQ per descriptor region.
            let work = $backend.work.residual_mma3.as_ref()
                .ok_or_else(||failure("residual MMA3 workspace missing"))?;
            let row_tiles = (tensor.rows as u32).div_ceil(128);
            if tensor.kind == 12 {
                for (kernel, (slots, offset)) in
                    ["moe_q4_v2_128", "moe_q4_v2_64", "moe_q4_v2_32"].into_iter().zip(mix)
                {
                    if slots == 0 {
                        continue;
                    }
                    let region = groups.slice(offset..);
                    launch!($backend,kernel,(row_tiles, slots, 1);256,
                        &tensor.bytes,&work.values,&work.scales,&work.sums,
                        $output,&tensor.width,&tensor.rows,&tokens,&region,&used,&grouped,&major,
                        &mut $backend.work.status);
                }
            } else if tensor.kind == 14 {
                for (kernel, (slots, offset)) in
                    ["moe_q6_v2_128", "moe_q6_v2_64", "moe_q6_v2_32"].into_iter().zip(mix)
                {
                    if slots == 0 {
                        continue;
                    }
                    let region = groups.slice(offset..);
                    launch!($backend,kernel,(row_tiles, slots, 1);256,
                        &tensor.bytes,&work.values,&work.scales,
                        $output,&tensor.width,&tensor.rows,&tokens,&region,&used,&grouped,&major,
                        &mut $backend.work.status);
                }
            } else {
                for (kernel, (slots, offset)) in
                    ["mmq_c1_pipe128", "mmq_c1_pipe64", "mmq_c1_pipe32"].into_iter().zip(mix)
                {
                    if slots == 0 {
                        continue;
                    }
                    let region = groups.slice(offset..);
                    launch_shared!($backend,kernel,(row_tiles, slots, 1);256,
                        &tensor.bytes,&tensor.kind,&work.values,&work.scales,&work.sums,
                        $output,&tensor.width,&tensor.rows,&tokens,&region,&used,&grouped,&major,
                        &mut $backend.work.status);
                }
            }
        } else if $backend.matmul.integer_mma() {
            let work = $backend.work.residual_mma3.as_ref()
                .ok_or_else(||failure("residual MMA3 workspace missing"))?;
            let splits = if cfg!(feature = "cuda-mma3-splitk-research") && grouped == 0 {
                dense_mma3_splits(
                    tensor.width,
                    tensor.rows,
                    tokens,
                    scratch.as_ref().map_or(0, |buf| buf.len()),
                )
            } else {
                1
            };
            if splits > 1 {
                let partials = scratch.as_deref_mut()
                    .ok_or_else(||failure("residual MMA3 split-k scratch missing"))?;
                let splits_i32 = splits as i32;
                let count = (tokens as usize) * (tensor.rows as usize);
                let count_i32 = count as i32;
                launch!($backend,"residual_matmul_mma3_splitk",(grid.0, grid.1, splits);128,
                    &tensor.bytes,&tensor.kind,&work.values,&work.scales,&work.sums,
                    &mut *partials,&tensor.width,&tensor.rows,&tokens,&splits_i32,
                    &mut $backend.work.status);
                launch!($backend,"residual_splitk_reduce",((count as u32).div_ceil(256), 1, 1);256,
                    &*partials,$output,&count_i32,&splits_i32,&mut $backend.work.status);
            } else if grouped == 0
                && work.format == ResidualFormat::Single
                && q8_0_small_shape($backend.matmul, tensor, tokens)
            {
                let gx = (tensor.rows as u32).div_ceil(64);
                let kname = if tokens <= 32 {
                    "gemm_q8_0_small_32"
                } else {
                    "gemm_q8_0_small_64"
                };
                let scratch_floats = scratch.as_ref().map_or(0, |buf| buf.len());
                let splits = f16_small_bk64_splits(
                    tensor.width,
                    tensor.rows,
                    tokens,
                    gx,
                    scratch_floats,
                );
                if splits > 1 {
                    let partials = scratch.as_deref_mut()
                        .ok_or_else(||failure("Q8_0 small-M split-k scratch missing"))?;
                    let splits_i32 = splits as i32;
                    let count = (tokens as usize) * (tensor.rows as usize);
                    let count_i32 = count as i32;
                    launch!($backend,kname,(gx, 1, splits);128,
                        &tensor.bytes,&work.values,&work.scales,
                        &mut *partials,&tensor.width,&tensor.rows,&tokens);
                    launch!($backend,"mmq_splitk_reduce",((count as u32).div_ceil(256), 1, 1);256,
                        &*partials,$output,&count_i32,&splits_i32,&mut $backend.work.status);
                } else {
                    launch!($backend,kname,(gx, 1, 1);128,
                        &tensor.bytes,&work.values,&work.scales,
                        $output,&tensor.width,&tensor.rows,&tokens);
                }
            } else if $backend.matmul.tensor_prefill()
                && work.format == ResidualFormat::Single
                && matches!(tensor.kind, 12 | 14)
            {
                let row_tiles = (tensor.rows as u32).div_ceil(128);
                let tiles = |bn: u32| (tokens as u32).div_ceil(bn);
                let (v2_kernel, cols, use_wave) = if grouped != 0 {
                    (if tensor.kind == 12 { "moe_q4_v2_32" } else { "moe_q6_v2_32" }, $slots, false)
                } else if tokens >= 128 && row_tiles * tiles(128) >= 128 {
                    (if tensor.kind == 12 { "moe_q4_v2_128" } else { "moe_q6_v2_128" }, tiles(128), true)
                } else if tokens >= 48 {
                    (if tensor.kind == 12 { "moe_q4_v2_64" } else { "moe_q6_v2_64" }, tiles(64), false)
                } else {
                    (if tensor.kind == 12 { "moe_q4_v2_32" } else { "moe_q6_v2_32" }, tiles(32), false)
                };
                let scratch_floats = scratch.as_ref().map_or(0, |buf| buf.len());
                let v2_splits = if grouped != 0 {
                    1
                } else if use_wave {
                    wave_splits(tensor.width, tensor.rows, tokens, row_tiles * cols, scratch_floats)
                } else {
                    fast_splits(tensor.width, tensor.rows, tokens, row_tiles * cols, scratch_floats)
                };
                if v2_splits > 1 {
                    let partials = scratch.as_deref_mut()
                        .ok_or_else(||failure("MMQ split-k scratch missing"))?;
                    let splits_i32 = v2_splits as i32;
                    let count = (tokens as usize) * (tensor.rows as usize);
                    let count_i32 = count as i32;
                    if tensor.kind == 12 {
                        launch!($backend,v2_kernel,(row_tiles, cols, v2_splits);256,
                            &tensor.bytes,&work.values,&work.scales,&work.sums,
                            &mut *partials,&tensor.width,&tensor.rows,&tokens,groups,&used,&grouped,
                            &major,&mut $backend.work.status);
                    } else {
                        launch!($backend,v2_kernel,(row_tiles, cols, v2_splits);256,
                            &tensor.bytes,&work.values,&work.scales,
                            &mut *partials,&tensor.width,&tensor.rows,&tokens,groups,&used,&grouped,
                            &major,&mut $backend.work.status);
                    }
                    launch!($backend,"mmq_splitk_reduce",((count as u32).div_ceil(256), 1, 1);256,
                        &*partials,$output,&count_i32,&splits_i32,&mut $backend.work.status);
                } else if tensor.kind == 12 {
                    launch!($backend,v2_kernel,(row_tiles, cols, 1);256,
                        &tensor.bytes,&work.values,&work.scales,&work.sums,
                        $output,&tensor.width,&tensor.rows,&tokens,groups,&used,&grouped,&major,
                        &mut $backend.work.status);
                } else {
                    launch!($backend,v2_kernel,(row_tiles, cols, 1);256,
                        &tensor.bytes,&work.values,&work.scales,
                        $output,&tensor.width,&tensor.rows,&tokens,groups,&used,&grouped,&major,
                        &mut $backend.work.status);
                }
            } else {
                let (kernel, grid, threads) = if $backend.matmul.tensor_prefill() {
                    let format = $backend
                        .work
                        .residual_mma3
                        .as_ref()
                        .map_or(ResidualFormat::Three, |w| w.format);
                    let tiles = |bn: u32| (tokens as u32).div_ceil(bn);
                    if format == ResidualFormat::Single && tensor.kind == 140 && grouped == 0 {
                        let scratch_cap = scratch.as_ref().map_or(0, |b| b.len());
                        let out_elems = (tokens.max(0) as usize) * (tensor.rows.max(0) as usize);
                        let b128 = (tensor.rows as u32).div_ceil(128) * tiles(128);
                        if tokens >= 128 && (b128 >= 170 || (b128 >= 128 && scratch_cap >= 2 * out_elems)) {
                            let row_tiles = (tensor.rows as u32).div_ceil(128);
                            ("mmq_q6k_soa_128", (row_tiles, tiles(128), 1), 256)
                        } else if tokens > 48 {
                            let row_tiles = (tensor.rows as u32).div_ceil(64);
                            ("mmq_q6k_soa_64", (row_tiles, tiles(64), 1), 256)
                        } else {
                            let row_tiles = (tensor.rows as u32).div_ceil(64);
                            ("mmq_q6k_soa_32", (row_tiles, tiles(32), 1), 256)
                        }
                    } else if format == ResidualFormat::Single && tensor.kind == 14 {
                        let row_tiles = (tensor.rows as u32).div_ceil(64);
                        let columns = if grouped != 0 { $slots } else { tiles(32) };
                        ("mmq_q6k_pipe32", (row_tiles, columns, 1), 256)
                    } else {
                        let row_tiles = (tensor.rows as u32).div_ceil(128);
                        let (name, columns) = match format {
                            ResidualFormat::Single if grouped != 0 => ("mmq_c1_pipe32", $slots),
                            ResidualFormat::Single if row_tiles * tiles(64) >= 100 => {
                                ("mmq_c1_pipe128", tiles(128))
                            }
                            ResidualFormat::Single => ("mmq_c1_pipe32", tiles(32)),
                            ResidualFormat::Pair if grouped != 0 => ("mmq_s16_grouped", $slots),
                            ResidualFormat::Three if grouped != 0 => ("mmq_c3_grouped", $slots),
                            ResidualFormat::Pair if row_tiles * tiles(64) >= 256 => ("mmq_s16", tiles(64)),
                            ResidualFormat::Three if row_tiles * tiles(64) >= 256 => ("mmq_c3", tiles(64)),
                            ResidualFormat::Pair => ("mmq_s16_rows32", tiles(32)),
                            ResidualFormat::Three => ("mmq_c3_rows32", tiles(32)),
                        };
                        (name, (row_tiles, columns, 1), 256)
                    }
                } else if cfg!(feature = "cuda-mma3-wide-rows-research")
                    && tokens == 512
                    && (grouped != 0 || cfg!(feature = "cuda-mma3-dense-wide-rows-research"))
                {
                    ("residual_matmul_mma3_rows64", ((tensor.rows as u32).div_ceil(64), grid.1, 1), 256)
                } else {
                    ("residual_matmul_mma3", grid, 128)
                };
                let scratch_floats = scratch.as_ref().map_or(0, |buf| buf.len());
                let splits = match kernel {
                    "mmq_c1_pipe32"
                    | "mmq_q6k_pipe32"
                    | "mmq_q6k_soa_32"
                    | "mmq_q6k_soa_64"
                        if grouped == 0 =>
                    {
                        fast_splits(
                            tensor.width,
                            tensor.rows,
                            tokens,
                            grid.0 * grid.1,
                            scratch_floats,
                        )
                    }
                    "mmq_c1_pipe128" | "mmq_q6k_soa_128" if grouped == 0 => {
                        wave_splits(
                            tensor.width,
                            tensor.rows,
                            tokens,
                            grid.0 * grid.1,
                            scratch_floats,
                        )
                    }
                    _ => 1,
                };
                let split_kernel = match kernel {
                    "mmq_c1_pipe128" => "mmq_c1_pipe128_splitk",
                    "mmq_q6k_pipe32" => "mmq_q6k_pipe32_splitk",
                    "mmq_q6k_soa_128" => "mmq_q6k_soa_128_splitk",
                    "mmq_q6k_soa_64" => "mmq_q6k_soa_64_splitk",
                    "mmq_q6k_soa_32" => "mmq_q6k_soa_32_splitk",
                    _ => "mmq_c1_pipe32_splitk",
                };
                if splits > 1 {
                    let partials = scratch.as_deref_mut()
                        .ok_or_else(||failure("MMQ split-k scratch missing"))?;
                    let splits_i32 = splits as i32;
                    let count = (tokens as usize) * (tensor.rows as usize);
                    let count_i32 = count as i32;
                    launch_shared!($backend,split_kernel,(grid.0, grid.1, splits);threads,
                        &tensor.bytes,&tensor.kind,&work.values,&work.scales,&work.sums,
                        &mut *partials,&tensor.width,&tensor.rows,&tokens,groups,&used,&grouped,
                        &major,&mut $backend.work.status);
                    launch!($backend,"mmq_splitk_reduce",((count as u32).div_ceil(256), 1, 1);256,
                        &*partials,$output,&count_i32,&splits_i32,&mut $backend.work.status);
                } else {
                    launch_shared!($backend,kernel,grid;threads,
                        &tensor.bytes,&tensor.kind,&work.values,&work.scales,&work.sums,
                        $output,&tensor.width,&tensor.rows,&tokens,groups,&used,&grouped,&major,
                        &mut $backend.work.status);
                }
            }
        } else {
            let work = $backend.work.residual_int8.as_ref()
                .ok_or_else(||failure("residual INT8 workspace missing"))?;
            launch!($backend,"residual_matmul32",grid;128,
                &tensor.bytes,&tensor.kind,&work.q0,&work.q1,&work.scales,&work.sums,
                $output,&tensor.width,&tensor.rows,&tokens,groups,&used,&grouped,&major,
                &mut $backend.work.status);
        }
    }};
}

macro_rules! capture_projection {
    ($backend:ident, $layer:expr, $position:expr, $tokens:expr, $stage:literal, $source:expr, $width:expr) => {
        if let Some(capture) = &mut $backend.diagnostic {
            capture.projection(
                &$backend.stream,
                ($layer, $position, $tokens),
                $stage,
                $source,
                $width,
            )?;
        }
    };
}

impl CudaBackend {
    pub(super) fn batched_prefill(
        &mut self,
        tokens: &[i32],
        position: usize,
        output_logits: bool,
    ) -> Result<()> {
        self.batched_prefill_inner(tokens, position, output_logits, None, false, false)
    }

    pub(super) fn batched_prefill_graph(&mut self, n_tokens: usize) -> Result<()> {
        let dummy = vec![0i32; n_tokens];
        self.batched_prefill_inner(&dummy, 0, false, None, true, false)
    }

    pub(super) fn batched_prefill_tree(
        &mut self,
        tokens: &[i32],
        position: usize,
        tree_pos: &CudaSlice<i32>,
        tree_mask: &CudaSlice<u64>,
    ) -> Result<()> {
        self.batched_prefill_inner(tokens, position, false, Some((tree_pos, tree_mask)), false, false)
    }

    pub(super) fn batched_prefill_inner(
        &mut self,
        tokens: &[i32],
        position: usize,
        output_logits: bool,
        tree: Option<(&CudaSlice<i32>, &CudaSlice<u64>)>,
        device_pos: bool,
        slots: bool,
    ) -> Result<()> {
        // Multi-slot decode (`decode_slots`): row r is the next token of its own slot,
        // at its own position, with its own K/V cache (pointer tables in `slot_batch`).
        let mut slot_batch = if slots {
            Some(
                self.slot_batch
                    .take()
                    .ok_or_else(|| failure("slot batch state missing"))?,
            )
        } else {
            None
        };
        // Batched prompt chunks of several slots (`prefill_slots`): rows are grouped by
        // slot, each segment at its own position with its own K/V cache.
        let slot_prefill = self.slot_prefill.take();
        if slot_prefill.as_ref().is_some_and(|p| p.rows != tokens.len()) {
            return Err(failure("slot prompt batch rows do not match the tokens"));
        }
        let solo_paged_seg = if self.paged_kv.is_some()
            && slot_prefill.is_none()
            && slot_batch.is_none()
            && tokens.len() > 1
        {
            let seg = [0i32, tokens.len() as i32, position as i32 + 1, 0];
            Some(self.stream.clone_htod(&seg).map_err(failure)?)
        } else {
            None
        };
        let per_row = tree.is_some() || slot_batch.is_some();
        let s = &self.weights.spec;
        let n = tokens.len() as i32;
        let (projection, grouped_projection, row_tile, token_tile, group_row_tile) = match self
            .matmul
        {
            CudaMatmul::F32 => ("prefill_matmul", "grouped_matmul", 1u32, 4u32, 1u32),
            CudaMatmul::Tf32 => ("prefill_matmul_tf32", "grouped_matmul_tf32", 128, 8, 128),
            CudaMatmul::Tf32x3 => (
                "prefill_matmul_tf32x3",
                "grouped_matmul_tf32x3",
                128,
                8,
                128,
            ),
            CudaMatmul::F32Tiled
            | CudaMatmul::ResidualInt8Research
            | CudaMatmul::ResidualMma3Research
            | CudaMatmul::Int8Prefill
            | CudaMatmul::Int8Fast => ("prefill_matmul", "grouped_matmul_tiled", 1, 4, 32),
            CudaMatmul::Tf32x3Tiled => ("prefill_matmul", "grouped_matmul_tf32x3_tiled", 1, 4, 128),
        };
        let matmul = self.matmul;
        let dense_projection = |t: &DeviceTensor| {
            if f16_tensor_shape(matmul, t, n) {
                ("gemm_f16", 128, 128)
            } else if packed_gemm_shape(matmul, t, n) {
                ("gemm_packed_dense", 64, 64)
            } else if reference_dense_shape(matmul, t.kind, t.width, t.rows, n) {
                ("prefill_matmul_ref2x16", 2, 16)
            } else {
                (projection, row_tile, token_tile)
            }
        };
        let w = s.width as i32;
        let qw = (s.heads * s.dim) as i32;
        let kw = (s.kv_heads * s.dim) as i32;
        let dim = s.dim as i32;
        let heads = s.heads as i32;
        let kv_heads = s.kv_heads as i32;
        let context = s.info.context_tokens as i32;
        let pos = position as i32;
        let count = pos + 1;
        let neox = i32::from(s.neox);
        let total_width = w * n;
        let used = s.used as i32;
        let experts = s.experts as i32;
        let activated = s.hidden as i32 * used * n;
        let assignments = tokens.len() * s.used;
        let vector = |size: i32| ((size as u32).div_ceil(256), 1, 1);
        if let Some(def) = self.deferred_embedding.as_mut().filter(|_| !device_pos) {
            def.upload_batch(&self.stream, tokens, &mut self.work.x)?;
        } else {
            if !device_pos {
                let ids = self
                    .work
                    .tokens
                    .as_mut()
                    .ok_or_else(|| failure("batched prefill token workspace missing"))?;
                self.stream.memcpy_htod(tokens, ids).map_err(failure)?;
            }
            let t = &self.weights.embedding;
            launch!(
                self,
                "prefill_embedding",
                ((w as u32).div_ceil(256), n as u32, 1),
                &t.bytes,
                &t.kind,
                self.work.tokens.as_ref().unwrap(),
                &mut self.work.x,
                &w
            );
        }
        let embedding_norm = self.weights.embedding_norm.as_ref();
        if let Some([weight, bias]) = embedding_norm {
            transformer_norm!(
                self,
                &self.work.x,
                Some(weight),
                Some(bias),
                n,
                w,
                s.epsilon
            );
            std::mem::swap(&mut self.work.x, &mut self.work.normalized);
        }
        let position_embedding = self.weights.position_embedding.as_ref();
        if let Some(t) = position_embedding {
            launch!(
                self,
                "add_position_embedding",
                ((w as u32).div_ceil(256), n as u32, 1),
                &mut self.work.x,
                &t.bytes,
                &t.kind,
                &w,
                &pos
            );
        }
        let gemma = self.weights.gemma.as_ref();
        if gemma.is_some() {
            let scale = (w as f32).sqrt();
            launch!(
                self,
                "gemma_embedding_scale",
                vector(total_width),
                &mut self.work.x,
                &total_width,
                &scale
            );
        } else if s.embedding_scale != 1.0 {
            launch!(
                self,
                "gemma_embedding_scale",
                vector(total_width),
                &mut self.work.x,
                &total_width,
                &s.embedding_scale
            );
        }
        #[cfg(feature = "qtip-research")]
        if let Some(plt1) = &self.plt1_hyb {
            plt1.r1_enter(&mut self.work.x, s.width, tokens.len())?;
        }
        let n_layers = self
            .dense_offload
            .as_ref()
            .map_or(self.weights.layers.len(), |o| o.total_layers);
        let alias_attn = tokens.len() > 16 && super::can_alias_attn_into_ffn(s);
        let mut plt1_attn_normed = false;
        if let Some(off) = &mut self.dense_offload
            && off.gpu_layers == 0
        {
            off.prefetch_layer(0)?;
        }
        for index in 0..n_layers {
            if let Some(off) = &mut self.dense_offload {
                if index + 1 == off.gpu_layers {
                    off.prefetch_layer(off.gpu_layers)?;
                } else if index >= off.gpu_layers {
                    off.bind_layer(index, &self.stream)?;
                    if index + 1 < n_layers {
                        off.prefetch_layer(index + 1)?;
                    }
                }
            }
            let l = if index < self.weights.layers.len() {
                &self.weights.layers[index]
            } else {
                self.dense_offload.as_ref().unwrap().bound_layer(index)
            };
            if alias_attn {
                std::mem::swap(&mut self.work.q, &mut self.work.gate);
                std::mem::swap(&mut self.work.attended, &mut self.work.up);
            }
            if let Some(eagle) = &mut self.eagle3
                && let Some(slot) = eagle.tap_layers.iter().position(|&tl| tl == index)
            {
                let count = tokens.len() * s.width;
                let src = self.work.x.slice(0..count);
                let mut dst = eagle.tap_hidden[slot].slice_mut(0..count);
                self.stream.memcpy_dtod(&src, &mut dst).map_err(failure)?;
            }
            let gate = l.gate.as_ref();
            let affine = l.affine.as_ref();
            let gemma_attention = gemma.map(|g| g.attention(s, index));
            let rope_base = gemma_attention.map_or(s.rope_base, |(_, base, _)| base);
            let integer_groups = s.experts > 0
                && gate.is_some_and(|gate| {
                    [gate, &l.up, &l.down]
                        .iter()
                        .all(|t| residual_projection(matmul, t, n))
                });
            let register_groups = register_group_shape(s, matmul, tokens.len())
                && gate.is_some_and(|gate| {
                    [gate, &l.up, &l.down]
                        .iter()
                        .all(|t| matches!(t.kind, 12 | 14))
                });
            #[cfg(feature = "qtip-research")]
            let plt1_active = self.plt1_hyb.is_some();
            #[cfg(not(feature = "qtip-research"))]
            let plt1_active = false;
            let (grouped_projection, group_row_tile, group_tile, group_threads) =
                if plt1_active && tokens.len() > 16 && s.experts > 0 {
                    ("grouped_matmul_unroll8", 32, 32, 128)
                } else if register_groups {
                    ("gemm_packed_grouped", 64, 32, 128)
                } else if register_groups || integer_groups {
                    ("grouped_matmul_unroll8", 32, 32, 128)
                } else {
                    (grouped_projection, group_row_tile, matmul.group_tile(), 256)
                };
            // int8-fast: mixed 128/64/32 (avg >= 60) or 64/32 (avg 24..59) expert tiles.
            let group_mix = if !plt1_active && integer_groups && matmul == CudaMatmul::Int8Fast {
                if mixed_expert_tiles(s, n) {
                    Some(super::mixed_group_regions(assignments, s.experts, MIX_SMALL, MIX_LARGE).0)
                } else if mixed_expert_tiles64(s, n) {
                    Some(mixed_group_regions64(assignments, s.experts, MIX_SMALL).0)
                } else {
                    None
                }
            } else {
                None
            };
            let group_slots = if s.experts > 0 {
                assignments.min(assignments.div_ceil(group_tile) + s.experts - 1) as u32
            } else {
                0
            };
            let olmo2 = s.info.architecture == "olmo2";
            let olmoe = s.info.architecture == "olmoe";
            if std::mem::take(&mut plt1_attn_normed) {
            } else if olmo2 {
                self.stream
                    .memcpy_dtod(
                        &self.work.x.slice(..total_width as usize),
                        &mut self.work.normalized.slice_mut(..total_width as usize),
                    )
                    .map_err(failure)?;
            } else {
                transformer_norm!(
                    self,
                    &self.work.x,
                    l.norm.as_ref(),
                    affine.map(|b| &b.norm),
                    n,
                    w,
                    s.epsilon
                );
            }
            capture_projection!(
                self,
                index,
                position,
                tokens.len(),
                "attn_norm",
                &self.work.normalized,
                s.width
            );
            if !plt1_active
                && [&l.q, &l.k, &l.v]
                    .iter()
                    .any(|t| residual_projection(matmul, t, n))
            {
                let q8w = [&l.q, &l.k, &l.v].iter().any(|t| t.kind == 8);
                prepare_residual!(self, &self.work.normalized, n * w, true, q8w);
            }
            #[cfg(feature = "qtip-research")]
            let ran_plt1_qkv = if let Some(plt1) = &mut self.plt1_hyb {
                let nt = tokens.len();
                if nt <= 16 && !self.force_prefill_path {
                    let pl = &plt1.layers[index];
                    let zero_self = index == 0 || plt1.layers[index - 1].moe_ffn;
                    plt1.run_multi(
                        &[
                            (&pl.q, &mut self.work.q),
                            (&pl.k, &mut self.work.k),
                            (&pl.v, &mut self.work.v),
                        ],
                        &self.work.normalized,
                        None,
                        nt,
                        &[(&mut self.work.projected, nt * pl.o.desc.rows as usize)],
                        zero_self,
                    )?;
                } else {
                    // Safety: we only borrow `layers[index]` fields inside a dedicated helper below.
                    let (q_ptr, k_ptr, v_ptr) = {
                        let pl = &plt1.layers[index];
                        (&pl.q as *const _, &pl.k as *const _, &pl.v as *const _)
                    };
                    // `run_dense_prefill_multi` only mutates prefill scratch, never `layers`.
                    let use_imma = self.matmul.tensor_prefill();
                    unsafe {
                        plt1.run_dense_prefill_multi(
                            &[
                                (&*q_ptr, &mut self.work.q),
                                (&*k_ptr, &mut self.work.k),
                                (&*v_ptr, &mut self.work.v),
                            ],
                            &self.work.normalized,
                            None,
                            nt,
                            use_imma,
                        )?;
                    }
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "qtip-research"))]
            let ran_plt1_qkv = false;
            #[cfg(feature = "qtip-research")]
            let fused_small_qkv = !ran_plt1_qkv
                && self.qtip_chain
                && (2..=16).contains(&tokens.len())
                && l.qkv_bias.is_none()
                && self.qtip.is_some()
                && l.q.kind == l.k.kind
                && l.k.kind == l.v.kind;
            #[cfg(not(feature = "qtip-research"))]
            let fused_small_qkv = false;
            let fused_f16_qkv = !ran_plt1_qkv
                && !fused_small_qkv
                && l.qkv_bias.is_none()
                && self.diagnostic.is_none()
                && l.q.kind == l.k.kind
                && l.k.kind == l.v.kind
                && l.q.width == l.k.width
                && l.k.width == l.v.width
                && f16_small_bk64_shape(matmul, &l.q, n);
            let fused_fp8_qkv = !ran_plt1_qkv
                && !fused_small_qkv
                && !fused_f16_qkv
                && l.qkv_bias.is_none()
                && self.diagnostic.is_none()
                && self.fp8.is_some()
                && l.q.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                && l.k.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                && l.v.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                && l.q.width == l.k.width
                && l.k.width == l.v.width
                && fp8::fp8_shape_ok(l.q.width, l.q.rows)
                && fp8::fp8_shape_ok(l.k.width, l.k.rows)
                && fp8::fp8_shape_ok(l.v.width, l.v.rows);
            let fused_q8_0_qkv = !ran_plt1_qkv
                && !fused_small_qkv
                && !fused_f16_qkv
                && !fused_fp8_qkv
                && l.qkv_bias.is_none()
                && self.diagnostic.is_none()
                && l.q.kind == 8
                && l.k.kind == 8
                && l.v.kind == 8
                && l.q.width == l.k.width
                && l.k.width == l.v.width
                && q8_0_small_shape(matmul, &l.q, n);
            if ran_plt1_qkv {
            } else if fused_fp8_qkv {
                let fp8 = self.fp8.as_ref().unwrap();
                if n == 1 {
                    fp8.launch_matvec_qkv(
                        &self.stream,
                        &l.q.bytes,
                        &l.k.bytes,
                        &l.v.bytes,
                        &self.work.normalized,
                        &mut self.work.q,
                        &mut self.work.k,
                        &mut self.work.v,
                        l.q.rows,
                        l.k.rows,
                        l.v.rows,
                        l.q.width,
                        &mut self.work.status,
                    )?;
                } else {
                    let fp8_q = self
                        .work
                        .fp8_q
                        .as_mut()
                        .ok_or_else(|| failure("FP8 activation workspace missing"))?;
                    let fp8_scales = self
                        .work
                        .fp8_scales
                        .as_mut()
                        .ok_or_else(|| failure("FP8 scale workspace missing"))?;
                    fp8.launch_quantize_128(
                        &self.stream,
                        &self.work.normalized,
                        fp8_q,
                        fp8_scales,
                        n * l.q.width,
                        &mut self.work.status,
                    )?;
                    let targets = [
                        (
                            l.q.bytes.device_ptr(&self.stream).0,
                            self.work.q.device_ptr_mut(&self.stream).0,
                            l.q.rows,
                        ),
                        (
                            l.k.bytes.device_ptr(&self.stream).0,
                            self.work.k.device_ptr_mut(&self.stream).0,
                            l.k.rows,
                        ),
                        (
                            l.v.bytes.device_ptr(&self.stream).0,
                            self.work.v.device_ptr_mut(&self.stream).0,
                            l.v.rows,
                        ),
                    ];
                    fp8.launch_prompt_multi(
                        &self.stream,
                        &targets,
                        fp8_q,
                        fp8_scales,
                        l.q.width,
                        n,
                        None,
                        &mut self.work.status,
                    )?;
                }
            } else if fused_small_qkv {
                #[cfg(feature = "qtip-research")]
                self.qtip.as_ref().unwrap().matmul_small_k_multi(
                    &self.stream,
                    &[
                        (&l.q, &mut self.work.q),
                        (&l.k, &mut self.work.k),
                        (&l.v, &mut self.work.v),
                    ],
                    &self.work.normalized,
                    None,
                    tokens.len(),
                )?;
            } else if fused_q8_0_qkv {
                let gx_q = (l.q.rows as u32).div_ceil(64);
                let gx_k = (l.k.rows as u32).div_ceil(64);
                let gx_v = (l.v.rows as u32).div_ceil(64);
                let gx = gx_q + gx_k + gx_v;
                let total_rows = l.q.rows + l.k.rows + l.v.rows;
                let kname = if n <= 32 {
                    "gemm_q8_0_small_qkv_32"
                } else {
                    "gemm_q8_0_small_qkv_64"
                };
                let work = self
                    .work
                    .residual_mma3
                    .as_ref()
                    .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                let partials = if alias_attn {
                    &mut self.work.attended
                } else {
                    &mut self.work.up
                };
                let splits = f16_small_bk64_splits(
                    l.q.width,
                    total_rows,
                    n,
                    gx,
                    partials.len(),
                );
                launch!(
                    self,
                    kname,
                    (gx, 1, splits); 128,
                    &l.q.bytes,
                    &l.q.rows,
                    &mut self.work.q,
                    &l.k.bytes,
                    &l.k.rows,
                    &mut self.work.k,
                    &l.v.bytes,
                    &l.v.rows,
                    &mut self.work.v,
                    &mut *partials,
                    &work.values,
                    &work.scales,
                    &l.q.width,
                    &n
                );
                if splits > 1 {
                    let q_count = n * l.q.rows;
                    let k_count = n * l.k.rows;
                    let v_count = n * l.v.rows;
                    let total_count = (q_count + k_count + v_count) as u32;
                    let splits_i32 = splits as i32;
                    launch!(
                        self,
                        "f16_splitk_reduce_qkv",
                        (total_count.div_ceil(256), 1, 1); 256,
                        &*partials,
                        &mut self.work.q,
                        &mut self.work.k,
                        &mut self.work.v,
                        &q_count,
                        &k_count,
                        &v_count,
                        &splits_i32
                    );
                }
            } else if fused_f16_qkv {
                let gx_q = (l.q.rows as u32).div_ceil(64);
                let gx_k = (l.k.rows as u32).div_ceil(64);
                let gx_v = (l.v.rows as u32).div_ceil(64);
                let gx = gx_q + gx_k + gx_v;
                let gy = (n as u32).div_ceil(32);
                let total_rows = l.q.rows + l.k.rows + l.v.rows;
                let partials = if alias_attn {
                    &mut self.work.attended
                } else {
                    &mut self.work.up
                };
                let splits = f16_small_bk64_splits(
                    l.q.width,
                    total_rows,
                    n,
                    gx * gy,
                    partials.len(),
                );
                launch!(
                    self,
                    "gemm_f16_small_bk64_qkv",
                    (gx, gy, splits); 128,
                    &l.q.bytes,
                    &l.q.rows,
                    &mut self.work.q,
                    &l.k.bytes,
                    &l.k.rows,
                    &mut self.work.k,
                    &l.v.bytes,
                    &l.v.rows,
                    &mut self.work.v,
                    &mut *partials,
                    &l.q.kind,
                    &self.work.normalized,
                    &l.q.width,
                    &n
                );
                if splits > 1 {
                    let q_count = n * l.q.rows;
                    let k_count = n * l.k.rows;
                    let v_count = n * l.v.rows;
                    let total_count = (q_count + k_count + v_count) as u32;
                    let splits_i32 = splits as i32;
                    launch!(
                        self,
                        "f16_splitk_reduce_qkv",
                        (total_count.div_ceil(256), 1, 1); 256,
                        &*partials,
                        &mut self.work.q,
                        &mut self.work.k,
                        &mut self.work.v,
                        &q_count,
                        &k_count,
                        &v_count,
                        &splits_i32
                    );
                }
            } else {
                for (component, (tensor, output, stage)) in [
                    (&l.q, &mut self.work.q, "Qproj"),
                    (&l.k, &mut self.work.k, "Kproj"),
                    (&l.v, &mut self.work.v, "Vproj"),
                ]
                .into_iter()
                .enumerate()
                {
                    let (projection, row_tile, token_tile) = dense_projection(tensor);
                    if residual_projection(matmul, tensor, n) {
                        project_residual!(
                            self,
                            tensor,
                            &self.work.normalized,
                            &mut *output,
                            n,
                            false,
                            0i32,
                            used,
                            group_slots,
                            if alias_attn {
                                Some(&mut self.work.attended)
                            } else {
                                Some(&mut self.work.down)
                            }
                        );
                    } else {
                        qtip_or!(self, tensor, &self.work.normalized, &mut *output, n, {
                            launch_f16_small_or!(
                                self,
                                tensor,
                                &self.work.normalized,
                                &mut *output,
                                n,
                                if alias_attn {
                                    Some(&mut self.work.attended)
                                } else {
                                    Some(&mut self.work.up)
                                },
                                {
                                    launch!(
                                        self,
                                        projection,
                                        (
                                            (tensor.rows as u32).div_ceil(row_tile),
                                            (n as u32).div_ceil(token_tile),
                                            1
                                        ),
                                        &tensor.bytes,
                                        &tensor.kind,
                                        &self.work.normalized,
                                        &mut *output,
                                        &tensor.width,
                                        &tensor.rows,
                                        &n
                                    );
                                }
                            );
                        });
                    }
                    if let Some(biases) = &l.qkv_bias {
                        let bias = &biases[component];
                        launch!(
                            self,
                            "add_row_bias",
                            ((bias.width as u32).div_ceil(256), n as u32, 1),
                            &mut *output,
                            &bias.bytes,
                            &bias.width
                        );
                    }
                    if let Some(capture) = &mut self.diagnostic {
                        capture.projection(
                            &self.stream,
                            (index, position, tokens.len()),
                            stage,
                            output,
                            tensor.rows as usize,
                        )?;
                    }
                }
            }
            let has_mrope = s.mrope_sections.is_some();
            let fused_rope_kv = !per_row
                && !has_mrope
                && self.paged_kv.is_none()
                && self.diagnostic.is_none()
                && l.q_norm.is_none()
                && l.k_norm.is_none()
                && position_embedding.is_none()
                && embedding_norm.is_none()
                && s.rotary_dim == s.dim;
            let fused_qwen_head_rope_kv = !per_row
                && !has_mrope
                && self.paged_kv.is_none()
                && self.diagnostic.is_none()
                && !olmo2
                && !olmoe
                && l.q_norm.is_some()
                && l.k_norm.is_some()
                && position_embedding.is_none()
                && embedding_norm.is_none()
                && s.rotary_dim == s.dim
                && dim == 128
                && self.weights.rope_factors.is_none()
                && self
                    .functions
                    .contains_key("qkv_head_norm_rope_cache_batch");
            if let Some(p) = &slot_prefill {
                if let Some(paged_p) = &p.paged {
                    let qn = l.q_norm.as_ref().unwrap();
                    let kn = l.k_norm.as_ref().unwrap();
                    for (norm, values, size) in [
                        (qn, &mut self.work.q, qw),
                        (kn, &mut self.work.k, kw),
                    ] {
                        launch!(
                            self,
                            "head_norm",
                            ((size / dim * n) as u32, 1, 1),
                            &mut *values,
                            &norm.bytes,
                            &dim,
                            &s.epsilon
                        );
                        let grid = (((size / 2) as u32).div_ceil(256), n as u32, 1);
                        launch!(
                            self,
                            "rotary_tree",
                            grid,
                            values,
                            &size,
                            &dim,
                            &p.positions,
                            &rope_base,
                            &neox
                        );
                    }
                    let arena = self
                        .paged_kv
                        .as_ref()
                        .ok_or_else(|| failure("paged KV arena missing"))?;
                    arena.append_slots_fp16(
                        index,
                        &self.work.k,
                        &self.work.v,
                        &paged_p.block_tables,
                        &paged_p.row_slot_idx,
                        &p.positions,
                        n as usize,
                    )?;
                } else {
                    if !fused_qwen_head_rope_kv {
                        return Err(failure("slot prompt batch needs the fused Q/K norm RoPE path"));
                    }
                    let qn = l.q_norm.as_ref().unwrap();
                    let kn = l.k_norm.as_ref().unwrap();
                    let rows = n as usize;
                    let (key_table, value_table) = (
                        p.row_keys.slice(index * rows..(index + 1) * rows),
                        p.row_values.slice(index * rows..(index + 1) * rows),
                    );
                    launch!(
                        self,
                        "qkv_rope_cache_slots",
                        ((heads + kv_heads) as u32, n as u32, 1),
                        &mut self.work.q,
                        &qn.bytes,
                        &heads,
                        &mut self.work.k,
                        &kn.bytes,
                        &self.work.v,
                        &key_table,
                        &value_table,
                        &kv_heads,
                        &s.epsilon,
                        &p.positions,
                        &rope_base,
                        &neox
                    );
                }
            } else if fused_rope_kv {
                let k_threads = if self.kv_format.is_block_quantized() {
                    kw as u32
                } else {
                    (kw / 2) as u32
                };
                let total_pairs = (((qw / 2) as u32).div_ceil(32) * 32 + k_threads).div_ceil(256);
                let null_factors = 0u64;
                let unit_mag = 1.0f32;
                if device_pos {
                    let control = &self.verify_control;
                    if let Some(factors) = &self.weights.rope_factors {
                        launch!(
                            self,
                            "rotary_factored_cache_kv_batch_graph",
                            (total_pairs, n as u32, 1),
                            &mut self.work.q,
                            &qw,
                            &mut self.work.k,
                            &self.work.v,
                            &mut self.keys[index],
                            &mut self.values[index],
                            &kw,
                            &dim,
                            control,
                            &rope_base,
                            &neox,
                            &factors.bytes,
                            &s.rope_attn_factor
                        );
                    } else {
                        launch!(
                            self,
                            "rotary_factored_cache_kv_batch_graph",
                            (total_pairs, n as u32, 1),
                            &mut self.work.q,
                            &qw,
                            &mut self.work.k,
                            &self.work.v,
                            &mut self.keys[index],
                            &mut self.values[index],
                            &kw,
                            &dim,
                            control,
                            &rope_base,
                            &neox,
                            &null_factors,
                            &unit_mag
                        );
                    }
                } else if let Some(factors) = &self.weights.rope_factors {
                    launch!(
                        self,
                        "rotary_factored_cache_kv_batch",
                        (total_pairs, n as u32, 1),
                        &mut self.work.q,
                        &qw,
                        &mut self.work.k,
                        &self.work.v,
                        &mut self.keys[index],
                        &mut self.values[index],
                        &kw,
                        &dim,
                        &pos,
                        &rope_base,
                        &neox,
                        &factors.bytes,
                        &s.rope_attn_factor
                    );
                } else {
                    launch!(
                        self,
                        "rotary_factored_cache_kv_batch",
                        (total_pairs, n as u32, 1),
                        &mut self.work.q,
                        &qw,
                        &mut self.work.k,
                        &self.work.v,
                        &mut self.keys[index],
                        &mut self.values[index],
                        &kw,
                        &dim,
                        &pos,
                        &rope_base,
                        &neox,
                        &null_factors,
                        &unit_mag
                    );
                }
            } else if fused_qwen_head_rope_kv {
                let qn = l.q_norm.as_ref().unwrap();
                let kn = l.k_norm.as_ref().unwrap();
                let grid = ((heads + kv_heads) as u32, n as u32, 1);
                if device_pos {
                    let control = &self.verify_control;
                    launch!(
                        self,
                        "qkv_head_norm_rope_cache_batch_graph",
                        grid,
                        &mut self.work.q,
                        &qn.bytes,
                        &heads,
                        &mut self.work.k,
                        &kn.bytes,
                        &self.work.v,
                        &mut self.keys[index],
                        &mut self.values[index],
                        &kv_heads,
                        &s.epsilon,
                        control,
                        &rope_base,
                        &neox
                    );
                } else {
                    launch!(
                        self,
                        "qkv_head_norm_rope_cache_batch",
                        grid,
                        &mut self.work.q,
                        &qn.bytes,
                        &heads,
                        &mut self.work.k,
                        &kn.bytes,
                        &self.work.v,
                        &mut self.keys[index],
                        &mut self.values[index],
                        &kv_heads,
                        &s.epsilon,
                        &pos,
                        &rope_base,
                        &neox
                    );
                }
            } else {
                for (norm, values, size) in [
                    (&l.q_norm, &mut self.work.q, qw),
                    (&l.k_norm, &mut self.work.k, kw),
                ] {
                    if let (Some(norm), true) = (
                        norm,
                        !per_row
                            && !has_mrope
                            && matmul == CudaMatmul::Int8Fast
                            && !(olmo2 || olmoe)
                            && position_embedding.is_none()
                            && embedding_norm.is_none()
                            && s.rotary_dim == s.dim
                            && self.weights.rope_factors.is_none()
                            && dim % 64 == 0
                            && dim <= 2048,
                    ) {
                        launch!(
                            self,
                            "head_norm_rotary",
                            ((size / dim * n) as u32, 1, 1); (dim / 2) as u32,
                            &mut *values,
                            &norm.bytes,
                            &dim,
                            &s.epsilon,
                            &size,
                            &pos,
                            &rope_base,
                            &neox
                        );
                        continue;
                    }
                    if let Some(norm) = norm {
                        let norm_width = if olmo2 || olmoe { size } else { dim };
                        launch!(
                            self,
                            "head_norm",
                            ((size / norm_width * n) as u32, 1, 1),
                            &mut *values,
                            &norm.bytes,
                            &norm_width,
                            &s.epsilon
                        );
                    }
                    if position_embedding.is_some() || embedding_norm.is_some() {
                        continue;
                    }
                    let grid = (((size / 2) as u32).div_ceil(256), n as u32, 1);
                    if let Some(tree_pos) =
                        tree.map(|(p, _)| p).or(slot_batch.as_ref().map(|b| &b.positions))
                    {
                        if let Some(factors) = &self.weights.rope_factors {
                            launch!(self, "rotary_factored_tree", grid;
                            256, values, &size, &dim, tree_pos, &rope_base, &neox, &factors.bytes, &s.rope_attn_factor);
                        } else {
                            launch!(
                                self,
                                "rotary_tree",
                                grid,
                                values,
                                &size,
                                &dim,
                                tree_pos,
                                &rope_base,
                                &neox
                            );
                        }
                    } else if s.rotary_dim != s.dim {
                        let rotary_dim = s.rotary_dim as i32;
                        let rope_pos = if has_mrope {
                            (pos + self.state.rope_delta).max(0)
                        } else {
                            pos
                        };
                        launch!(self, "rotary_partial_neox", grid;
                        256, values, &size, &dim, &rope_pos, &rope_base, &rotary_dim);
                    } else if let Some(factors) = &self.weights.rope_factors {
                        if device_pos && has_mrope {
                            let control = &self.verify_control;
                            launch!(self, "rotary_factored_offset_decode", grid;
                            256, values, &size, &dim, control, &rope_base, &neox, &factors.bytes, &s.rope_attn_factor);
                        } else {
                            let rope_pos = if has_mrope {
                                (pos + self.state.rope_delta).max(0)
                            } else {
                                pos
                            };
                            launch!(self, "rotary_factored", grid;
                            256, values, &size, &dim, &rope_pos, &rope_base, &neox, &factors.bytes, &s.rope_attn_factor);
                        }
                    } else if device_pos {
                        let control = &self.verify_control;
                        let kernel = if has_mrope {
                            "rotary_offset_decode"
                        } else {
                            "rotary_decode"
                        };
                        launch!(
                            self,
                            kernel,
                            grid,
                            values,
                            &size,
                            &dim,
                            control,
                            &rope_base,
                            &neox
                        );
                    } else {
                        let rope_pos = if has_mrope {
                            (pos + self.state.rope_delta).max(0)
                        } else {
                            pos
                        };
                        launch!(
                            self, "rotary", grid, values, &size, &dim, &rope_pos, &rope_base, &neox
                        );
                    }
                }
                capture_projection!(
                    self,
                    index,
                    position,
                    tokens.len(),
                    "Qcur",
                    &self.work.q,
                    qw as usize
                );
                capture_projection!(
                    self,
                    index,
                    position,
                    tokens.len(),
                    "Kcur",
                    &self.work.k,
                    kw as usize
                );
                capture_projection!(
                    self,
                    index,
                    position,
                    tokens.len(),
                    "Vcur",
                    &self.work.v,
                    kw as usize
                );
                if let Some(b) = &slot_batch {
                    if let Some(paged) = &b.paged {
                        let arena = self
                            .paged_kv
                            .as_ref()
                            .ok_or_else(|| failure("paged KV arena missing"))?;
                        arena.append_slots_fp16(
                            index,
                            &self.work.k,
                            &self.work.v,
                            &paged.block_tables,
                            &paged.row_slot_idx,
                            &b.positions,
                            n as usize,
                        )?;
                    } else {
                        let rows = n as usize;
                        let (key_table, value_table) = (
                            b.keys.slice(index * rows..(index + 1) * rows),
                            b.values.slice(index * rows..(index + 1) * rows),
                        );
                        launch!(
                            self,
                            "cache_kv_slots",
                            ((kw as u32).div_ceil(256), n as u32, 1),
                            &self.work.k,
                            &self.work.v,
                            &key_table,
                            &value_table,
                            &kw,
                            &b.positions
                        );
                    }
                } else if let (Some(arena), Some(seq), Some(plan)) = (
                    &self.paged_kv,
                    &self.paged_seq,
                    &self.active_paged_append,
                ) {
                    arena.append_layer_f32(index, seq, plan, &self.work.k, &self.work.v)?;
                } else if device_pos {
                    let control = &self.verify_control;
                    launch!(
                        self,
                        "cache_kv_decode",
                        ((kw as u32).div_ceil(256), n as u32, 1),
                        &self.work.k,
                        &self.work.v,
                        &mut self.keys[index],
                        &mut self.values[index],
                        &kw,
                        control
                    );
                } else {
                    launch!(
                        self,
                        "cache_kv",
                        ((kw as u32).div_ceil(256), n as u32, 1),
                        &self.work.k,
                        &self.work.v,
                        &mut self.keys[index],
                        &mut self.values[index],
                        &kw,
                        &pos
                    );
                }
            }
            if let Some(attn_scale) = s.attention_scale {
                let q_scale = attn_scale * (s.dim as f32).sqrt();
                let q_total = qw * n;
                launch!(
                    self,
                    "gemma_embedding_scale",
                    vector(q_total),
                    &mut self.work.q,
                    &q_total,
                    &q_scale
                );
            }
            // Score rows exist per prefill token only without flash attention
            // (flash_prefill_attention sizes the workspace).
            if (embedding_norm.is_some() || gemma_attention.is_some())
                && self.work.scores.len() < heads as usize * context as usize * n as usize
            {
                return Err(invalid("prefill score workspace too small for this chunk"));
            }
            // Future KV rows are already written; each query can only see its prefix.
            #[cfg(feature = "qtip-research")]
            let plt1_active = self.plt1_hyb.is_some();
            #[cfg(not(feature = "qtip-research"))]
            let plt1_active = false;
            let can_shared_tree_attn = tokens.len() <= 16
                && !self.force_prefill_path
                && self.matmul.f32_tiled()
                && self.work.attention_partials.is_some()
                && embedding_norm.is_none()
                && gemma_attention.is_none()
                && dim <= 128
                && dim % 4 == 0
                && kv_heads > 0
                && heads % kv_heads == 0
                && (1..=8).contains(&(heads / kv_heads));
            if let Some(p) = &slot_prefill {
                if let Some(paged_p) = &p.paged {
                    let arena = self
                        .paged_kv
                        .as_ref()
                        .ok_or_else(|| failure("paged KV arena missing"))?;
                    arena.attention_prefill_slots_fp16(
                        index,
                        &self.work.q,
                        &paged_p.block_tables,
                        &p.segments,
                        &mut self.work.attended,
                        p.count,
                        paged_p.max_q_tiles_8,
                    )?;
                } else {
                    let segments = p.count;
                    let (key_table, value_table) = (
                        p.segment_keys.slice(index * segments..(index + 1) * segments),
                        p.segment_values.slice(index * segments..(index + 1) * segments),
                    );
                    launch!(
                        self,
                        "attention_prefill_slots",
                        (kv_heads as u32, p.tiles, segments as u32); 128,
                        &self.work.q,
                        &key_table,
                        &value_table,
                        &mut self.work.attended,
                        &heads,
                        &kv_heads,
                        &p.segments
                    );
                }
            } else if slot_batch.as_ref().is_some_and(|b| b.paged.is_some()) {
                let b = slot_batch.as_mut().unwrap();
                let paged = b.paged.as_mut().unwrap();
                let arena = self
                    .paged_kv
                    .as_ref()
                    .ok_or_else(|| failure("paged KV arena missing"))?;
                arena.attention_decode_slots_fp16(
                    index,
                    &self.work.q,
                    &paged.block_tables,
                    &b.positions,
                    &mut paged.part_o,
                    &mut paged.part_m,
                    &mut paged.part_l,
                    &mut self.work.attended,
                    n as usize,
                    b.chunks as usize,
                )?;
            } else if self.paged_kv.is_some() && slot_batch.is_none() {
                let arena = self.paged_kv.as_mut().unwrap();
                let seq = self
                    .paged_seq
                    .as_ref()
                    .ok_or_else(|| failure("active slot paged KV state missing"))?;
                if let Some(seg_d) = &solo_paged_seg {
                    arena.attention_prefill_slots_fp16(
                        index,
                        &self.work.q,
                        &seq.block_table_d,
                        seg_d,
                        &mut self.work.attended,
                        1,
                        (n as u32).div_ceil(8),
                    )?;
                } else {
                    arena.flash_decode_layer(
                        index,
                        seq,
                        &self.work.q,
                        &mut self.work.attended,
                        n as usize,
                        false,
                    )?;
                }
            } else if let Some(b) = slot_batch.as_ref().filter(|b| b.prefix_len > 0) {
                // Cascade: the shared prefix once for all rows (row 0's cache), then
                // each row's own suffix, merged per row.
                let rows = n as usize;
                let (key_table, value_table) = (
                    b.keys.slice(index * rows..(index + 1) * rows),
                    b.values.slice(index * rows..(index + 1) * rows),
                );
                let group = (heads / kv_heads) as u32;
                let stride = b.prefix_chunks + b.chunks;
                launch!(
                    self,
                    "attention_slots_prefix",
                    (
                        kv_heads as u32,
                        b.prefix_chunks as u32,
                        (n as u32 * group).div_ceil(64)
                    ); 128,
                    &self.work.q,
                    &key_table,
                    &value_table,
                    &b.partials,
                    &heads,
                    &kv_heads,
                    &n,
                    &b.prefix_len,
                    &stride
                );
                launch!(
                    self,
                    "attention_slots_suffix",
                    (kv_heads as u32, b.chunks as u32, n as u32); 32,
                    &self.work.q,
                    &key_table,
                    &value_table,
                    &b.partials,
                    &heads,
                    &kv_heads,
                    &b.positions,
                    &b.prefix_len,
                    &b.prefix_chunks
                );
                launch!(
                    self,
                    "attention_combine_rows_slots_cascade",
                    (heads as u32, n as u32, 1); (dim as u32).max(32),
                    &b.partials,
                    &mut self.work.attended,
                    &heads,
                    &b.prefix_chunks,
                    &b.chunks,
                    &b.prefix_len,
                    &b.positions
                );
            } else if let Some(b) = slot_batch.as_ref() {
                let rows = n as usize;
                let chunks = b.chunks;
                let (key_table, value_table) = (
                    b.keys.slice(index * rows..(index + 1) * rows),
                    b.values.slice(index * rows..(index + 1) * rows),
                );
                launch!(
                    self,
                    "attention_decode_mma_slots",
                    (kv_heads as u32, chunks as u32, n as u32); 32,
                    &self.work.q,
                    &key_table,
                    &value_table,
                    &b.partials,
                    &heads,
                    &kv_heads,
                    &b.positions
                );
                launch!(
                    self,
                    "attention_combine_rows_slots",
                    (heads as u32, n as u32, 1); (dim as u32).max(32),
                    &b.partials,
                    &mut self.work.attended,
                    &heads,
                    &chunks,
                    &b.positions
                );
            } else if can_shared_tree_attn && (tree.is_some() || plt1_active) {
                let splits = attention_splits(s) as i32;
                let row_chunks = splits.min(ATTENTION_ROW_CHUNKS);
                let group = (heads / kv_heads) as u32;
                let need = 16 * s.heads * (row_chunks as usize) * (s.dim + 2);
                let partials = self.work.attention_partials.as_mut().unwrap();
                if !device_pos && partials.len() < need {
                    *partials = self.stream.alloc_zeros(need).map_err(failure)?;
                }
                let tree_mask_ptr: u64 = tree.map_or(0u64, |(_, m)| m.device_ptr(&self.stream).0);
                let total_rows = (n as u32) * group;
                let use_mma_prefix = self.matmul == CudaMatmul::Int8Fast
                    && self.kv_format.is_sub_f32()
                    && dim == 128
                    && self.functions.contains_key("attention_tree_prefix_mma");
                let sparse_budget = self.sparse_kv_tokens.filter(|_| {
                    !self.k_bounds.is_empty()
                        && self.work.quest_pages.is_some()
                        && self.work.quest_scores.is_some()
                });
                if let Some(budget_u32) = sparse_budget {
                    let budget_i32 = budget_u32 as i32;
                    if device_pos || pos > 0 {
                        {
                            let quest_scores = self.work.quest_scores.as_mut().unwrap();
                            if device_pos {
                                launch!(
                                    self,
                                    "quest_score_pages_tree_graph",
                                    (kv_heads as u32, super::QUEST_SCORE_SPLITS, 1); 256,
                                    &self.work.q,
                                    &self.k_bounds[index],
                                    quest_scores,
                                    &dim,
                                    &heads,
                                    &kv_heads,
                                    &n,
                                    &self.verify_control,
                                    &budget_i32
                                );
                            } else {
                                launch!(
                                    self,
                                    "quest_score_pages",
                                    (kv_heads as u32, super::QUEST_SCORE_SPLITS, 1); 256,
                                    &self.work.q,
                                    &self.k_bounds[index],
                                    quest_scores,
                                    &dim,
                                    &heads,
                                    &kv_heads,
                                    &n,
                                    &pos,
                                    &budget_i32
                                );
                            }
                        }
                        {
                            let quest_scores = self.work.quest_scores.as_ref().unwrap();
                            let quest_pages = self.work.quest_pages.as_mut().unwrap();
                            if device_pos {
                                launch!(
                                    self,
                                    "quest_topk_pages_tree_graph",
                                    (kv_heads as u32, 1, 1); 256,
                                    quest_scores,
                                    quest_pages,
                                    &kv_heads,
                                    &self.verify_control,
                                    &budget_i32
                                );
                            } else {
                                launch!(
                                    self,
                                    "quest_topk_pages",
                                    (kv_heads as u32, 1, 1); 256,
                                    quest_scores,
                                    quest_pages,
                                    &kv_heads,
                                    &pos,
                                    &budget_i32
                                );
                            }
                        }
                        let partials = self.work.attention_partials.as_mut().unwrap();
                        let quest_pages = self.work.quest_pages.as_ref().unwrap();
                        let (prefix_name, grid_z) = match (use_mma_prefix, device_pos) {
                            (true, true) => (
                                "attention_tree_prefix_mma_sparse_graph",
                                total_rows.div_ceil(64),
                            ),
                            (true, false) => {
                                ("attention_tree_prefix_mma_sparse", total_rows.div_ceil(64))
                            }
                            (false, true) => (
                                "attention_tree_prefix_shared_sparse_graph",
                                total_rows.div_ceil(16),
                            ),
                            (false, false) => (
                                "attention_tree_prefix_shared_sparse",
                                total_rows.div_ceil(16),
                            ),
                        };
                        let prefix_fn = self.functions[prefix_name].clone();
                        let mut b = self.stream.launch_builder(&prefix_fn);
                        b.arg(&self.work.q)
                            .arg(&self.keys[index])
                            .arg(&self.values[index])
                            .arg(&mut *partials)
                            .arg(quest_pages)
                            .arg(&dim)
                            .arg(&heads)
                            .arg(&kv_heads)
                            .arg(&n);
                        if device_pos {
                            b.arg(&self.verify_control);
                        } else {
                            b.arg(&pos);
                        }
                        b.arg(&budget_i32);
                        unsafe {
                            b.launch(LaunchConfig {
                                grid_dim: (kv_heads as u32, row_chunks as u32, grid_z),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    }
                    let partials = self.work.attention_partials.as_ref().unwrap();
                    let comb_name = if device_pos {
                        "attention_tree_combine_sparse_graph"
                    } else {
                        "attention_tree_combine_sparse"
                    };
                    let comb_fn = self.functions[comb_name].clone();
                    let mut b2 = self.stream.launch_builder(&comb_fn);
                    b2.arg(&self.work.q)
                        .arg(&self.keys[index])
                        .arg(&self.values[index])
                        .arg(partials)
                        .arg(&mut self.work.attended)
                        .arg(&dim)
                        .arg(&heads)
                        .arg(&kv_heads)
                        .arg(&row_chunks);
                    if device_pos {
                        b2.arg(&self.verify_control);
                    } else {
                        b2.arg(&pos);
                    }
                    b2.arg(&n).arg(&tree_mask_ptr).arg(&budget_i32);
                    unsafe {
                        b2.launch(LaunchConfig {
                            grid_dim: (heads as u32, n as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                } else {
                    if device_pos || pos > 0 {
                        let (prefix_name, grid_z) = match (use_mma_prefix, device_pos) {
                            (true, true) => {
                                ("attention_tree_prefix_mma_graph", total_rows.div_ceil(64))
                            }
                            (true, false) => ("attention_tree_prefix_mma", total_rows.div_ceil(64)),
                            (false, true) => (
                                "attention_tree_prefix_shared_graph",
                                total_rows.div_ceil(16),
                            ),
                            (false, false) => {
                                ("attention_tree_prefix_shared", total_rows.div_ceil(16))
                            }
                        };
                        let prefix_fn = self.functions[prefix_name].clone();
                        let mut b = self.stream.launch_builder(&prefix_fn);
                        b.arg(&self.work.q)
                            .arg(&self.keys[index])
                            .arg(&self.values[index])
                            .arg(&mut *partials)
                            .arg(&dim)
                            .arg(&heads)
                            .arg(&kv_heads)
                            .arg(&n);
                        if device_pos {
                            b.arg(&self.verify_control);
                        } else {
                            b.arg(&pos);
                        }
                        unsafe {
                            b.launch(LaunchConfig {
                                grid_dim: (kv_heads as u32, row_chunks as u32, grid_z),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    }
                    let comb_name = if device_pos {
                        "attention_tree_combine_graph"
                    } else {
                        "attention_tree_combine"
                    };
                    let comb_fn = self.functions[comb_name].clone();
                    let mut b2 = self.stream.launch_builder(&comb_fn);
                    b2.arg(&self.work.q)
                        .arg(&self.keys[index])
                        .arg(&self.values[index])
                        .arg(&*partials)
                        .arg(&mut self.work.attended)
                        .arg(&dim)
                        .arg(&heads)
                        .arg(&kv_heads)
                        .arg(&row_chunks);
                    if device_pos {
                        b2.arg(&self.verify_control);
                    } else {
                        b2.arg(&pos);
                    }
                    b2.arg(&n).arg(&tree_mask_ptr);
                    unsafe {
                        b2.launch(LaunchConfig {
                            grid_dim: (heads as u32, n as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                }
            } else if let Some((_, tree_mask)) = tree {
                let func = self.functions["attention_tree"].clone();
                let mut b = self.stream.launch_builder(&func);
                b.arg(&self.work.q)
                    .arg(&self.keys[index])
                    .arg(&self.values[index])
                    .arg(&mut self.work.attended)
                    .arg(&dim)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&pos)
                    .arg(&n)
                    .arg(tree_mask);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (heads as u32, n as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            } else if embedding_norm.is_some() {
                alibi_attention!(self, index, heads, kv_heads, dim, context, count, n);
            } else if let Some((window, _, scale)) = gemma_attention {
                gemma_attention!(
                    self,
                    index,
                    heads,
                    kv_heads,
                    dim,
                    context,
                    count,
                    n,
                    window,
                    scale,
                    gemma.unwrap().attention_softcap
                );
            } else if cfg!(feature = "cuda-attention-query-pair-research")
                && self.matmul == CudaMatmul::ResidualMma3Research
                && fused_attention_supported(s)
                && dim == 128
                && (n == 512
                    || (cfg!(feature = "cuda-attention-query-pair-even-research")
                        && n >= 32
                        && n % 2 == 0))
            {
                launch!(
                    self,
                    "attention_fused_query_pair",
                    (heads as u32, n as u32 / 2, 1),
                    &self.work.q,
                    &self.keys[index],
                    &self.values[index],
                    &mut self.work.attended,
                    &heads,
                    &kv_heads,
                    &count
                );
            } else if let (Some(halves), true) = (
                self.work.attention_half.as_mut(),
                self.matmul == CudaMatmul::Int8Prefill
                    && self.kv_format == kv::KvFormat::F32
                    && dim == 128
                    && heads == 8 * kv_heads,
            ) {
                // int8-prefill: split K/V into FP16 hi/lo planes once per layer, then
                // FP16 tensor-core attention, 16 tokens x 8 heads per block.
                let positions = count + n;
                let stride = attention_half_stride(s) as i32;
                launch!(
                    self,
                    "attention_half_kv",
                    ((positions as u32).div_ceil(32), kv_heads as u32, 1); 256,
                    &self.keys[index],
                    &self.values[index],
                    &mut *halves,
                    &kv_heads,
                    &positions,
                    &stride
                );
                // 8 warps (16 tokens) per block: 4 warps measured equal, 2 slower.
                launch!(
                    self,
                    "attention_prefill_mma_half",
                    (kv_heads as u32, (n as u32).div_ceil(16), 1); 256,
                    &self.work.q,
                    &*halves,
                    &mut self.work.attended,
                    &heads,
                    &kv_heads,
                    &n,
                    &count,
                    &stride
                );
            } else if self.matmul.f32_tiled()
                && dim <= 128
                && dim % 4 == 0
                && kv_heads > 0
                && heads % kv_heads == 0
                && heads / kv_heads <= 8
            {
                let mma_fast = self.matmul == CudaMatmul::Int8Fast && self.kv_format.is_sub_f32();
                if dim == 128 {
                    let (name, grid_y, threads) = if mma_fast && heads == 8 * kv_heads {
                        // int8-fast: 4 warps (8 tokens/block), 32 KB swizzled SMEM => 3 CTAs/SM
                        // (12 warps/SM) on sm_120, eliminating wave stragglers on 4-KV-head MoE.
                        ("attention_prefill_mma_fast4", (n as u32).div_ceil(8), 128)
                    } else if mma_fast && heads == 4 * kv_heads {
                        // GQA group 4, head_dim 128 (Llama 3.1 8B, Qwen 3 8B): 16 tokens/block, 3 CTAs/SM.
                        (
                            "attention_prefill_mma_fast4_g4d128",
                            (n as u32).div_ceil(16),
                            128,
                        )
                    } else if mma_fast && heads == kv_heads {
                        // MHA (heads == kv_heads): 64 tokens per block on FP16 tensor cores.
                        (
                            "attention_prefill_mma_fast_mha",
                            (n as u32).div_ceil(64),
                            128,
                        )
                    } else if self.matmul.tensor_prefill()
                        && self.kv_format == kv::KvFormat::F32
                        && heads == 8 * kv_heads
                    {
                        ("attention_prefill_mma", (n as u32).div_ceil(8), 128)
                    } else {
                        ("attention_prefill_flash4", (n as u32).div_ceil(4), 512)
                    };
                    launch!(
                        self,
                        name,
                        (kv_heads as u32, grid_y, 1); threads,
                        &self.work.q,
                        &self.keys[index],
                        &self.values[index],
                        &mut self.work.attended,
                        &heads,
                        &kv_heads,
                        &n,
                        &count
                    );
                } else if mma_fast && dim == 64 && heads == 4 * kv_heads {
                    // int8-fast GQA group 4, head_dim 64: 16 tokens x 4 heads per block.
                    launch!(
                        self,
                        "attention_prefill_mma_fast_g4d64",
                        (kv_heads as u32, (n as u32).div_ceil(16), 1); 128,
                        &self.work.q,
                        &self.keys[index],
                        &self.values[index],
                        &mut self.work.attended,
                        &heads,
                        &kv_heads,
                        &n,
                        &count
                    );
                } else if mma_fast && dim == 96 && heads == kv_heads {
                    launch!(
                        self,
                        "attention_prefill_mma_fast_mha96",
                        (kv_heads as u32, (n as u32).div_ceil(64), 1); 128,
                        &self.work.q,
                        &self.keys[index],
                        &self.values[index],
                        &mut self.work.attended,
                        &heads,
                        &kv_heads,
                        &n,
                        &count
                    );
                } else {
                    launch!(
                        self,
                        "attention_prefill_flash4_dim",
                        (kv_heads as u32, (n as u32).div_ceil(4), 1); 512,
                        &self.work.q,
                        &self.keys[index],
                        &self.values[index],
                        &mut self.work.attended,
                        &dim,
                        &heads,
                        &kv_heads,
                        &n,
                        &count
                    );
                }
            } else if fused_attention_supported(s) {
                launch!(
                    self,
                    "attention_fused",
                    (heads as u32, n as u32, 1),
                    &self.work.q,
                    &self.keys[index],
                    &self.values[index],
                    &mut self.work.attended,
                    &dim,
                    &heads,
                    &kv_heads,
                    &count
                );
            } else {
                launch!(
                    self,
                    "attention_scores",
                    (heads as u32, (pos + n) as u32, n as u32),
                    &self.work.q,
                    &self.keys[index],
                    &mut self.work.scores,
                    &dim,
                    &heads,
                    &kv_heads,
                    &context,
                    &count
                );
                launch!(
                    self,
                    "attention_values",
                    (heads as u32, n as u32, 1),
                    &mut self.work.scores,
                    &self.values[index],
                    &mut self.work.attended,
                    &dim,
                    &heads,
                    &kv_heads,
                    &context,
                    &count
                );
            }
            if alias_attn {
                std::mem::swap(&mut self.work.q, &mut self.work.projected);
            }
            let t = &l.output;
            let (output_projection, output_rows, output_tokens) = dense_projection(t);
            capture_projection!(
                self,
                index,
                position,
                tokens.len(),
                "attn_attended",
                &self.work.attended,
                t.width as usize
            );
            #[cfg(feature = "qtip-research")]
            let ran_plt1_o = if let Some(plt1) = &mut self.plt1_hyb {
                let nt = tokens.len();
                if nt <= 16 && !self.force_prefill_path {
                    let pl = &plt1.layers[index];
                    if pl.moe_ffn {
                        plt1.run_multi(
                            &[(&pl.o, &mut self.work.projected)],
                            &self.work.attended,
                            None,
                            nt,
                            &[],
                            false,
                        )?;
                    } else {
                        plt1.run_multi(
                            &[(&pl.o, &mut self.work.projected)],
                            &self.work.attended,
                            None,
                            nt,
                            &[
                                (&mut self.work.gate, nt * pl.gate.desc.rows as usize),
                                (&mut self.work.up, nt * pl.up.desc.rows as usize),
                            ],
                            false,
                        )?;
                    }
                } else {
                    let o_ptr = &plt1.layers[index].o as *const _;
                    let use_imma = self.matmul.tensor_prefill();
                    unsafe {
                        plt1.run_dense_prefill_multi(
                            &[(&*o_ptr, &mut self.work.projected)],
                            &self.work.attended,
                            None,
                            nt,
                            use_imma,
                        )?;
                    }
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "qtip-research"))]
            let ran_plt1_o = false;
            if ran_plt1_o {
            } else if residual_projection(matmul, t, n) {
                prepare_residual!(self, &self.work.attended, n * t.width, true, t.kind == 8);
                project_residual!(
                    self,
                    t,
                    &self.work.attended,
                    &mut self.work.projected,
                    n,
                    false,
                    0i32,
                    used,
                    group_slots,
                    Some(&mut self.work.normalized)
                );
            } else {
                qtip_or!(self, t, &self.work.attended, &mut self.work.projected, n, {
                    launch_f16_small_or!(
                        self,
                        t,
                        &self.work.attended,
                        &mut self.work.projected,
                        n,
                        Some(&mut self.work.normalized),
                        {
                            launch!(
                                self,
                                output_projection,
                                (
                                    (t.rows as u32).div_ceil(output_rows),
                                    (n as u32).div_ceil(output_tokens),
                                    1
                                ),
                                &t.bytes,
                                &t.kind,
                                &self.work.attended,
                                &mut self.work.projected,
                                &t.width,
                                &t.rows,
                                &n
                            );
                        }
                    );
                });
            }
            capture_projection!(
                self,
                index,
                position,
                tokens.len(),
                "attn_output",
                &self.work.projected,
                t.rows as usize
            );
            if let Some(b) = affine {
                launch!(
                    self,
                    "add_row_bias",
                    ((w as u32).div_ceil(256), n as u32, 1),
                    &mut self.work.projected,
                    &b.attention.bytes,
                    &w
                );
            }
            #[cfg(feature = "qtip-research")]
            let plt1_fused_norm = self.plt1_hyb.as_ref().is_some_and(|p| p.folded_rmsnorm)
                && s.residual_scale == 1.0
                && self.functions.contains_key("residual_unit_norm")
                && !olmo2
                && affine.is_none()
                && l.post_norms.is_none()
                && !s.parallel_residual;
            #[cfg(not(feature = "qtip-research"))]
            let plt1_fused_norm = false;
            let unit_norm_threads = if s.width % 4 == 0 && s.width <= 4096 {
                ((s.width / 4).next_power_of_two().clamp(32, 1024)) as u32
            } else {
                256
            };
            if plt1_fused_norm {
                launch!(
                    self,
                    "residual_unit_norm",
                    (n as u32, 1, 1); unit_norm_threads,
                    &mut self.work.x,
                    &self.work.projected,
                    &mut self.work.normalized,
                    &w,
                    &s.epsilon
                );
            } else {
                if let Some([post_attn, _]) = &l.post_norms {
                    gemma_post_norm!(self, projected, post_attn, n, w, s.epsilon);
                } else if !s.parallel_residual {
                    if s.residual_scale != 1.0 {
                        launch!(
                            self,
                            "gemma_embedding_scale",
                            vector(total_width),
                            &mut self.work.projected,
                            &total_width,
                            &s.residual_scale
                        );
                    }
                    launch!(
                        self,
                        "residual",
                        vector(total_width),
                        &mut self.work.x,
                        &self.work.projected,
                        &total_width
                    );
                }
                capture_projection!(
                    self,
                    index,
                    position,
                    tokens.len(),
                    "ffn_inp",
                    &self.work.x,
                    s.width
                );
                if olmo2 {
                    self.stream
                        .memcpy_dtod(
                            &self.work.x.slice(..total_width as usize),
                            &mut self.work.normalized.slice_mut(..total_width as usize),
                        )
                        .map_err(failure)?;
                } else {
                    transformer_norm!(
                        self,
                        &self.work.x,
                        l.ffn_norm.as_ref(),
                        affine.map(|b| &b.ffn_norm),
                        n,
                        w,
                        s.epsilon
                    );
                }
            }
            capture_projection!(
                self,
                index,
                position,
                tokens.len(),
                "ffn_norm",
                &self.work.normalized,
                s.width
            );
            if alias_attn {
                std::mem::swap(&mut self.work.projected, &mut self.work.gate);
                std::mem::swap(&mut self.work.attended, &mut self.work.up);
            }
            if let Some(b) = affine {
                affine_ffn!(self, l, b, n, w, s.parallel_residual);
                capture_projection!(
                    self,
                    index,
                    position,
                    tokens.len(),
                    "l_out",
                    &self.work.x,
                    s.width
                );
                continue;
            }
            let gate = gate.expect("gated CUDA layer");
            if let Some(t) = &l.router {
                // int8-fast routes in TF32 tensor cores as llama.cpp (cuBLAS TF32).
                // F32 router weights: 64x16 cp.async tiles, Qwen3-30B per prefill 1.4k
                // 5.3 -> ~0.5 ms, 0.55k (F32 before) 3.5 -> ~0.3 ms; F32 is faster
                // below ~64 tokens. Other kinds: one warp (16 rows) per block.
                let tiled = t.kind == 0 && t.width % 32 == 0;
                let wide = (t.rows as u32).div_ceil(64) * (n as u32).div_ceil(16);
                let (name, grid, threads) =
                    if self.matmul == CudaMatmul::Int8Fast && n >= 64 && tiled {
                        // Few 64x16 tiles leave SMs idle: 32x8 tiles with a deeper pipeline
                        // (same per-output K order, so identical results; 0.5k 33 -> 21 us).
                        if wide >= ROUTER_WIDE_BLOCKS {
                            (
                                "router_tf32_tiled",
                                ((t.rows as u32).div_ceil(64), (n as u32).div_ceil(16), 1),
                                256,
                            )
                        } else {
                            (
                                "router_tf32_small",
                                ((t.rows as u32).div_ceil(32), (n as u32).div_ceil(8), 1),
                                64,
                            )
                        }
                    } else if self.matmul == CudaMatmul::Int8Fast && n >= 1024 {
                        (
                            "prefill_matmul_tf32",
                            ((t.rows as u32).div_ceil(16), (n as u32).div_ceil(8), 1),
                            32,
                        )
                    } else {
                        (
                            "prefill_matmul",
                            (t.rows as u32, (n as u32).div_ceil(4), 1),
                            256,
                        )
                    };
                #[cfg(feature = "qtip-research")]
                let plt1_exact_router = self.plt1_hyb.is_some() && tokens.len() <= 16;
                #[cfg(not(feature = "qtip-research"))]
                let plt1_exact_router = false;
                if plt1_exact_router {
                    let warps_1 = matvec_warps_per_row(t.kind, t.rows as u32, 1, t.width as u32);
                    let warps_n =
                        matvec_warps_per_row(t.kind, t.rows as u32, n as u32, t.width as u32);
                    if warps_1 == warps_n {
                        launch!(
                            self,
                            "matvec",
                            matvec_grid(self.matmul, t.kind, t.rows, n as u32, t.width),
                            &t.bytes,
                            &t.kind,
                            &self.work.normalized,
                            &mut self.work.router,
                            &t.width,
                            &t.rows,
                            &self.work.ids,
                            &0i32,
                            &1i32
                        );
                    } else {
                        let grid = matvec_grid(self.matmul, t.kind, t.rows, 1, t.width);
                        let width_u = s.width;
                        let experts_u = s.experts;
                        for tok in 0..tokens.len() {
                            let x_tok = self
                                .work
                                .normalized
                                .slice(tok * width_u..(tok + 1) * width_u);
                            let mut r_tok = self
                                .work
                                .router
                                .slice_mut(tok * experts_u..(tok + 1) * experts_u);
                            launch!(
                                self,
                                "matvec",
                                grid,
                                &t.bytes,
                                &t.kind,
                                &x_tok,
                                &mut r_tok,
                                &t.width,
                                &t.rows,
                                &self.work.ids,
                                &0i32,
                                &0i32
                            );
                        }
                    }
                } else {
                    launch!(
                        self,
                        name,
                        grid; threads,
                        &t.bytes,
                        &t.kind,
                        &self.work.normalized,
                        &mut self.work.router,
                        &t.width,
                        &t.rows,
                        &n
                    );
                }
                capture_projection!(
                    self,
                    index,
                    position,
                    tokens.len(),
                    "ffn_moe_logits",
                    &self.work.router,
                    s.experts
                );
                let warp_router = (self.matmul.f32_tiled() && !olmoe)
                    || (cfg!(feature = "cuda-decode-fusion-research")
                        && matmul == CudaMatmul::ResidualMma3Research);
                if warp_router && experts == 128 && used <= 32 {
                    launch!(
                        self,
                        "router_warp128",
                        (n as u32, 1, 1); 32,
                        &self.work.router,
                        &used,
                        &mut self.work.ids,
                        &mut self.work.probabilities,
                        &mut self.work.status
                    );
                } else {
                    launch!(
                        self,
                        if olmoe {
                            "router_full_softmax"
                        } else {
                            "router"
                        },
                        (n as u32, 1, 1),
                        &self.work.router,
                        &experts,
                        &used,
                        &mut self.work.ids,
                        &mut self.work.probabilities,
                        &mut self.work.status
                    );
                }
                capture_projection!(
                    self,
                    index,
                    position,
                    tokens.len(),
                    "ffn_moe_weights_norm",
                    &self.work.probabilities,
                    s.used
                );
                if let Some(capture) = &mut self.diagnostic {
                    capture.routing(
                        &self.stream,
                        (index, position, tokens.len()),
                        s.experts,
                        s.used,
                        &self.work.ids,
                        &self.work.router,
                    )?;
                }
                // Skip GGUF expert grouping when PLT1 handles small-batch MoE via hyb_moe_group_assignments.
                if !(plt1_active && tokens.len() <= 16) {
                    let groups = self
                        .work
                        .groups
                        .as_mut()
                        .ok_or_else(|| failure("expert group workspace missing"))?;
                    let slots = group_slots as i32;
                    self.work.group_mix = group_mix;
                    if cfg!(feature = "cuda-parallel-grouping-research")
                        && integer_groups
                        && matmul == CudaMatmul::ResidualMma3Research
                    {
                        let counts =
                            self.work.group_counts.as_mut().ok_or_else(|| {
                                failure("parallel expert count workspace missing")
                            })?;
                        let assignments = assignments as i32;
                        launch!(self, "group_parallel_count32", (experts as u32, 1, 1);32,
                            &self.work.ids, &mut *counts, &assignments);
                        launch!(self, "group_parallel_emit32", (experts as u32 + 1, 1, 1);32,
                            &self.work.ids, &*counts, &mut *groups, &assignments, &experts, &slots);
                    } else if let Some(mix) = group_mix {
                        // GROUP_FAST_EXPERTS in gemm.cu / MOE_GROUP_MAX_EXPERTS in moe_prefill.cu.
                        let (small, large) = (MIX_SMALL as i32, MIX_LARGE as i32);
                        let (s128, s64, s32) = (mix[0].0 as i32, mix[1].0 as i32, mix[2].0 as i32);
                        if s128 > 0 {
                            launch!(self, "group_experts_mixed", (1, 1, 1); 1024,
                                &self.work.ids, &mut *groups, &experts, &used, &n,
                                &s128, &s64, &s32, &small, &large);
                        } else {
                            launch!(self, "group_experts_mixed64", (1, 1, 1); 1024,
                                &self.work.ids, &mut *groups, &experts, &used, &n,
                                &s64, &s32, &small);
                        }
                    } else {
                        let (name, threads) = match group_tile {
                            32 if experts <= 256 => ("group_experts_fast32", 1024),
                            32 => ("group_experts_reg32", 256),
                            8 => ("group_experts_tiled", 256),
                            _ => ("group_experts", 256),
                        };
                        launch!(
                            self,
                            name,
                            (1, 1, 1); threads,
                            &self.work.ids,
                            &mut *groups,
                            &experts,
                            &used,
                            &n,
                            &slots
                        );
                    }
                }
            }
            if !plt1_active
                && (integer_groups
                    || (s.experts == 0
                        && [gate, &l.up]
                            .iter()
                            .any(|t| residual_projection(matmul, t, n))))
            {
                prepare_residual!(self, &self.work.normalized, n * w);
            }
            #[cfg(feature = "qtip-research")]
            let ran_plt1_ffn = if let Some(plt1) = &mut self.plt1_hyb {
                let nt = tokens.len();
                let is_moe = plt1.layers[index].moe_ffn;
                if nt <= 16 && !self.force_prefill_path {
                    let pl = &plt1.layers[index];
                    if is_moe {
                        plt1.run_moe_gate_up(
                            &pl.gate,
                            &pl.up,
                            &self.work.normalized,
                            &self.work.ids,
                            &mut self.work.gate,
                            &mut self.work.up,
                            nt,
                            s.used,
                        )?;
                        plt1.run_moe_down(
                            &pl.down,
                            &self.work.gate,
                            &self.work.up,
                            &self.work.ids,
                            &mut self.work.down,
                            nt,
                            s.used,
                        )?;
                    } else {
                        plt1.run_dense_mlp_multi(
                            &pl.gate,
                            &pl.up,
                            &pl.down,
                            &self.work.normalized,
                            &mut self.work.gate,
                            &mut self.work.up,
                            &mut self.work.down,
                            nt,
                        )?;
                    }
                } else if is_moe {
                    let groups = self
                        .work
                        .groups
                        .as_ref()
                        .ok_or_else(|| failure("expert group workspace missing"))?;
                    let use_imma = self.matmul.tensor_prefill();
                    plt1.run_moe_prefill(
                        index,
                        &self.work.normalized,
                        groups,
                        group_slots,
                        &mut self.work.gate,
                        &mut self.work.up,
                        &mut self.work.down,
                        nt,
                        s.used,
                        use_imma,
                    )?;
                } else {
                    let (g_ptr, u_ptr, d_ptr) = {
                        let pl = &plt1.layers[index];
                        (
                            &pl.gate as *const _,
                            &pl.up as *const _,
                            &pl.down as *const _,
                        )
                    };
                    let use_imma = self.matmul.tensor_prefill();
                    unsafe {
                        plt1.run_dense_prefill_multi(
                            &[(&*g_ptr, &mut self.work.gate), (&*u_ptr, &mut self.work.up)],
                            &self.work.normalized,
                            None,
                            nt,
                            use_imma,
                        )?;
                        plt1.run_dense_prefill_multi(
                            &[(&*d_ptr, &mut self.work.down)],
                            &self.work.gate,
                            Some(&self.work.up),
                            nt,
                            use_imma,
                        )?;
                    }
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "qtip-research"))]
            let ran_plt1_ffn = false;
            #[cfg(feature = "qtip-research")]
            let fused_small_ffn = !ran_plt1_ffn
                && self.qtip_chain
                && (2..=16).contains(&tokens.len())
                && gemma.is_none()
                && self.work.groups.is_none()
                && self.qtip.is_some()
                && gate.kind == l.up.kind;
            #[cfg(not(feature = "qtip-research"))]
            let fused_small_ffn = false;
            let fused_f16_gate_up = !ran_plt1_ffn
                && !fused_small_ffn
                && s.experts == 0
                && gemma.is_none()
                && self.diagnostic.is_none()
                && self.work.groups.is_none()
                && gate.kind == l.up.kind
                && gate.width == l.up.width
                && gate.rows == l.up.rows
                && f16_small_bk64_shape(matmul, gate, n);
            let fused_fp8_gate_up = !ran_plt1_ffn
                && !fused_small_ffn
                && !fused_f16_gate_up
                && s.experts == 0
                && gemma.is_none()
                && self.diagnostic.is_none()
                && self.work.groups.is_none()
                && self.fp8.is_some()
                && gate.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                && l.up.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                && gate.width == l.up.width
                && gate.rows == l.up.rows
                && fp8::fp8_shape_ok(gate.width, gate.rows);
            let fused_q8_0_gate_up = !ran_plt1_ffn
                && !fused_small_ffn
                && !fused_f16_gate_up
                && !fused_fp8_gate_up
                && s.experts == 0
                && gemma.is_none()
                && self.diagnostic.is_none()
                && self.work.groups.is_none()
                && gate.kind == 8
                && l.up.kind == 8
                && gate.width == l.up.width
                && gate.rows == l.up.rows
                && q8_0_small_shape(matmul, gate, n);
            let mut swapped_down = false;
            if ran_plt1_ffn {
            } else if fused_small_ffn {
                #[cfg(feature = "qtip-research")]
                {
                    let qtip = self.qtip.as_ref().unwrap();
                    qtip.matmul_small_k_multi(
                        &self.stream,
                        &[(gate, &mut self.work.gate), (&l.up, &mut self.work.up)],
                        &self.work.normalized,
                        None,
                        tokens.len(),
                    )?;
                    qtip.matmul_small_k_multi(
                        &self.stream,
                        &[(&l.down, &mut self.work.down)],
                        &self.work.gate,
                        Some(&self.work.up),
                        tokens.len(),
                    )?;
                }
            } else {
                let mut f16_swiglu_done = false;
                let mut q8_swiglu_quantized = false;
                let fused_moe_gate_up = integer_groups
                    && matmul == CudaMatmul::Int8Fast
                    && gate.kind == l.up.kind
                    && matches!(gate.kind, 12 | 14)
                    && gate.rows == l.up.rows
                    && gate.width == l.up.width
                    && self
                        .work
                        .residual_mma3
                        .as_ref()
                        .is_some_and(|w| w.format == ResidualFormat::Single);
                if fused_moe_gate_up {
                    let work = self
                        .work
                        .residual_mma3
                        .as_ref()
                        .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                    let groups = self.work.groups.as_ref().unwrap_or(&self.work.ids);
                    let row_tiles = (gate.rows as u32).div_ceil(128);
                    let grouped_i = 1i32;
                    let major_i = 0i32;
                    if let Some(mix) = self.work.group_mix {
                        let names = if gate.kind == 12 {
                            [
                                "moe_q4_v2_gate_up_128",
                                "moe_q4_v2_gate_up_64",
                                "moe_q4_v2_gate_up_32",
                            ]
                        } else {
                            [
                                "moe_q6_v2_gate_up_128",
                                "moe_q6_v2_gate_up_64",
                                "moe_q6_v2_gate_up_32",
                            ]
                        };
                        for (kernel, (slots, offset)) in names.into_iter().zip(mix) {
                            if slots == 0 {
                                continue;
                            }
                            let region = groups.slice(offset..);
                            if gate.kind == 12 {
                                launch!(
                                    self,
                                    kernel,
                                    (row_tiles * 2, slots, 1); 256,
                                    &gate.bytes,
                                    &l.up.bytes,
                                    &work.values,
                                    &work.scales,
                                    &work.sums,
                                    &mut self.work.gate,
                                    &mut self.work.up,
                                    &gate.width,
                                    &gate.rows,
                                    &n,
                                    &region,
                                    &used,
                                    &grouped_i,
                                    &major_i,
                                    &mut self.work.status
                                );
                            } else {
                                launch!(
                                    self,
                                    kernel,
                                    (row_tiles * 2, slots, 1); 256,
                                    &gate.bytes,
                                    &l.up.bytes,
                                    &work.values,
                                    &work.scales,
                                    &mut self.work.gate,
                                    &mut self.work.up,
                                    &gate.width,
                                    &gate.rows,
                                    &n,
                                    &region,
                                    &used,
                                    &grouped_i,
                                    &major_i,
                                    &mut self.work.status
                                );
                            }
                        }
                    } else if gate.kind == 12 {
                        launch!(
                            self,
                            "moe_q4_v2_gate_up_32",
                            (row_tiles * 2, group_slots, 1); 256,
                            &gate.bytes,
                            &l.up.bytes,
                            &work.values,
                            &work.scales,
                            &work.sums,
                            &mut self.work.gate,
                            &mut self.work.up,
                            &gate.width,
                            &gate.rows,
                            &n,
                            groups,
                            &used,
                            &grouped_i,
                            &major_i,
                            &mut self.work.status
                        );
                    } else {
                        launch!(
                            self,
                            "moe_q6_v2_gate_up_32",
                            (row_tiles * 2, group_slots, 1); 256,
                            &gate.bytes,
                            &l.up.bytes,
                            &work.values,
                            &work.scales,
                            &mut self.work.gate,
                            &mut self.work.up,
                            &gate.width,
                            &gate.rows,
                            &n,
                            groups,
                            &used,
                            &grouped_i,
                            &major_i,
                            &mut self.work.status
                        );
                    }
                } else if fused_fp8_gate_up {
                    let fp8 = self.fp8.as_ref().unwrap();
                    if n == 1 {
                        fp8.launch_matvec_gate_up_swiglu(
                            &self.stream,
                            &gate.bytes,
                            &l.up.bytes,
                            &self.work.normalized,
                            &mut self.work.gate,
                            gate.rows,
                            gate.width,
                            &mut self.work.status,
                        )?;
                        f16_swiglu_done = true;
                    } else {
                        let fp8_q = self
                            .work
                            .fp8_q
                            .as_mut()
                            .ok_or_else(|| failure("FP8 activation workspace missing"))?;
                        let fp8_scales = self
                            .work
                            .fp8_scales
                            .as_mut()
                            .ok_or_else(|| failure("FP8 scale workspace missing"))?;
                        fp8.launch_quantize_128(
                            &self.stream,
                            &self.work.normalized,
                            fp8_q,
                            fp8_scales,
                            n * gate.width,
                            &mut self.work.status,
                        )?;
                        let targets = [
                            (
                                gate.bytes.device_ptr(&self.stream).0,
                                self.work.gate.device_ptr_mut(&self.stream).0,
                                gate.rows,
                            ),
                            (
                                l.up.bytes.device_ptr(&self.stream).0,
                                self.work.up.device_ptr_mut(&self.stream).0,
                                l.up.rows,
                            ),
                        ];
                        fp8.launch_prompt_multi(
                            &self.stream,
                            &targets,
                            fp8_q,
                            fp8_scales,
                            gate.width,
                            n,
                            None,
                            &mut self.work.status,
                        )?;
                    }
                } else if fused_q8_0_gate_up {
                    let gx = (gate.rows as u32).div_ceil(64);
                    let kname = if n <= 32 {
                        "gemm_q8_0_small_gate_up_32"
                    } else {
                        "gemm_q8_0_small_gate_up_64"
                    };
                    let splits = f16_small_bk64_splits(
                        gate.width,
                        gate.rows * 2,
                        n,
                        2 * gx,
                        self.work.up.len(),
                    );
                    let work = self
                        .work
                        .residual_mma3
                        .as_ref()
                        .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                    if splits > 1 {
                        launch!(
                            self,
                            kname,
                            (2 * gx, 1, splits); 128,
                            &gate.bytes,
                            &l.up.bytes,
                            &work.values,
                            &work.scales,
                            &mut self.work.gate,
                            &mut self.work.down,
                            &mut self.work.up,
                            &gate.width,
                            &gate.rows,
                            &n
                        );
                        let count = n * gate.rows;
                        let splits_i32 = splits as i32;
                        if residual_projection(matmul, &l.down, n) && count % 32 == 0 {
                            let work_mut = self
                                .work
                                .residual_mma3
                                .as_mut()
                                .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                            work_mut.format = ResidualFormat::Single;
                            launch!(
                                self,
                                "q8_splitk_reduce_swiglu_q8",
                                ((count as u32).div_ceil(256), 1, 1); 256,
                                &self.work.up,
                                &mut work_mut.values,
                                &mut work_mut.scales,
                                &mut work_mut.sums,
                                &count,
                                &splits_i32,
                                &mut self.work.status
                            );
                            q8_swiglu_quantized = true;
                        } else {
                            let reduce_items = if count % 4 == 0 {
                                (count / 4) as u32
                            } else {
                                count as u32
                            };
                            launch!(
                                self,
                                "f16_splitk_reduce_swiglu",
                                (reduce_items.div_ceil(256), 1, 1); 256,
                                &self.work.up,
                                &mut self.work.gate,
                                &count,
                                &splits_i32
                            );
                        }
                        f16_swiglu_done = true;
                    } else {
                        launch!(
                            self,
                            kname,
                            (2 * gx, 1, 1); 128,
                            &gate.bytes,
                            &l.up.bytes,
                            &work.values,
                            &work.scales,
                            &mut self.work.gate,
                            &mut self.work.up,
                            &mut self.work.down,
                            &gate.width,
                            &gate.rows,
                            &n
                        );
                    }
                } else if fused_f16_gate_up {
                    let gx = (gate.rows as u32).div_ceil(64);
                    let gy = (n as u32).div_ceil(32);
                    let splits = f16_small_bk64_splits(
                        gate.width,
                        gate.rows * 2,
                        n,
                        2 * gx * gy,
                        self.work.up.len(),
                    );
                    if splits > 1 {
                        launch!(
                            self,
                            "gemm_f16_small_bk64_gate_up",
                            (2 * gx, gy, splits); 128,
                            &gate.bytes,
                            &l.up.bytes,
                            &gate.kind,
                            &self.work.normalized,
                            &mut self.work.gate,
                            &mut self.work.down,
                            &mut self.work.up,
                            &gate.width,
                            &gate.rows,
                            &n
                        );
                        let count = n * gate.rows;
                        let splits_i32 = splits as i32;
                        let reduce_items = if count % 4 == 0 {
                            (count / 4) as u32
                        } else {
                            count as u32
                        };
                        launch!(
                            self,
                            "f16_splitk_reduce_swiglu",
                            (reduce_items.div_ceil(256), 1, 1); 256,
                            &self.work.up,
                            &mut self.work.gate,
                            &count,
                            &splits_i32
                        );
                        f16_swiglu_done = true;
                    } else {
                        launch!(
                            self,
                            "gemm_f16_small_bk64_gate_up",
                            (2 * gx, gy, 1); 128,
                            &gate.bytes,
                            &l.up.bytes,
                            &gate.kind,
                            &self.work.normalized,
                            &mut self.work.gate,
                            &mut self.work.up,
                            &mut self.work.down,
                            &gate.width,
                            &gate.rows,
                            &n
                        );
                    }
                } else {
                    for (t, out) in [(gate, &mut self.work.gate), (&l.up, &mut self.work.up)] {
                        if integer_groups || (s.experts == 0 && residual_projection(matmul, t, n)) {
                            project_residual!(
                                self,
                                t,
                                &self.work.normalized,
                                &mut *out,
                                n,
                                integer_groups,
                                0i32,
                                used,
                                group_slots,
                                if integer_groups {
                                    None
                                } else {
                                    Some(&mut self.work.down)
                                }
                            );
                        } else if let Some(groups) = &self.work.groups {
                            launch!(
                                self,
                                grouped_projection,
                                ((t.rows as u32).div_ceil(group_row_tile), group_slots, 1); group_threads,
                                &t.bytes,
                                &t.kind,
                                &self.work.normalized,
                                out,
                                &t.width,
                                &t.rows,
                                groups,
                                &used,
                                &0i32
                            );
                        } else {
                            let (projection, row_tile, token_tile) = dense_projection(t);
                            qtip_or!(self, t, &self.work.normalized, &mut *out, n, {
                                launch_f16_small_or!(
                                    self,
                                    t,
                                    &self.work.normalized,
                                    &mut *out,
                                    n,
                                    if self.work.k.len() > self.work.down.len() {
                                        Some(&mut self.work.k)
                                    } else {
                                        Some(&mut self.work.down)
                                    },
                                    {
                                        launch!(
                                            self,
                                            projection,
                                            (
                                                (t.rows as u32).div_ceil(row_tile),
                                                (n as u32).div_ceil(token_tile),
                                                1
                                            ),
                                            &t.bytes,
                                            &t.kind,
                                            &self.work.normalized,
                                            out,
                                            &t.width,
                                            &t.rows,
                                            &n
                                        );
                                    }
                                );
                            });
                        }
                    }
                }
                capture_projection!(
                    self,
                    index,
                    position,
                    tokens.len(),
                    "ffn_gate",
                    &self.work.gate,
                    s.hidden * s.used
                );
                capture_projection!(
                    self,
                    index,
                    position,
                    tokens.len(),
                    "ffn_up",
                    &self.work.up,
                    s.hidden * s.used
                );
                let t = &l.down;
                let quantized_down =
                    integer_groups || (s.experts == 0 && residual_projection(matmul, t, n));
                // int8-fast: SwiGLU writes the q8 down-projection input directly.
                let fused_down = quantized_down
                    && !f16_swiglu_done
                    && matmul == CudaMatmul::Int8Fast
                    && gemma.is_none()
                    && self.diagnostic.is_none()
                    && activated % 32 == 0;
                let fp8_swiglu_quantized = !f16_swiglu_done
                    && !fused_down
                    && s.experts == 0
                    && gemma.is_none()
                    && self.diagnostic.is_none()
                    && self.fp8.is_some()
                    && t.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                    && n >= 2
                    && activated % 128 == 0
                    && fp8::fp8_shape_ok(t.width, t.rows);
                if f16_swiglu_done {
                } else if fp8_swiglu_quantized {
                    let fp8 = self.fp8.as_ref().unwrap();
                    let fp8_q = self
                        .work
                        .fp8_q
                        .as_mut()
                        .ok_or_else(|| failure("FP8 activation workspace missing"))?;
                    let fp8_scales = self
                        .work
                        .fp8_scales
                        .as_mut()
                        .ok_or_else(|| failure("FP8 scale workspace missing"))?;
                    fp8.launch_swiglu_quant_128(
                        &self.stream,
                        &self.work.gate,
                        &self.work.up,
                        fp8_q,
                        fp8_scales,
                        activated,
                        &mut self.work.status,
                    )?;
                } else if fused_down {
                    let work = self
                        .work
                        .residual_mma3
                        .as_mut()
                        .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                    work.format = ResidualFormat::Single;
                    launch!(
                        self,
                        "swiglu_quantize32_q8",
                        vector(activated),
                        &self.work.gate,
                        &self.work.up,
                        &mut work.values,
                        &mut work.scales,
                        &mut work.sums,
                        &activated,
                        &mut self.work.status
                    );
                } else {
                    launch!(
                        self,
                        if gemma.is_some() {
                            "gemma_geglu"
                        } else {
                            "swiglu"
                        },
                        vector(activated),
                        &mut self.work.gate,
                        &self.work.up,
                        &activated
                    );
                    capture_projection!(
                        self,
                        index,
                        position,
                        tokens.len(),
                        "ffn_down_inp",
                        &self.work.gate,
                        s.hidden * s.used
                    );
                }
                let alias_down = !plt1_active
                    && alias_attn
                    && s.experts == 0
                    && s.hidden >= s.width;
                if alias_down {
                    std::mem::swap(&mut self.work.down, &mut self.work.up);
                    swapped_down = true;
                }
                if fp8_swiglu_quantized {
                    let fp8 = self.fp8.as_ref().unwrap();
                    let fp8_q = self
                        .work
                        .fp8_q
                        .as_ref()
                        .ok_or_else(|| failure("FP8 activation workspace missing"))?;
                    let fp8_scales = self
                        .work
                        .fp8_scales
                        .as_ref()
                        .ok_or_else(|| failure("FP8 scale workspace missing"))?;
                    let w_ptr = t.bytes.device_ptr(&self.stream).0;
                    let y_ptr = self.work.down.device_ptr_mut(&self.stream).0;
                    fp8.launch_prompt_multi(
                        &self.stream,
                        &[(w_ptr, y_ptr, t.rows)],
                        fp8_q,
                        fp8_scales,
                        t.width,
                        n,
                        None,
                        &mut self.work.status,
                    )?;
                } else if quantized_down {
                    if !fused_down && !q8_swiglu_quantized {
                        prepare_residual!(
                            self,
                            &self.work.gate,
                            n * t.width * if integer_groups { used } else { 1 }
                        );
                    }
                    project_residual!(
                        self,
                        t,
                        &self.work.gate,
                        &mut self.work.down,
                        n,
                        integer_groups,
                        1i32,
                        used,
                        group_slots,
                        if integer_groups {
                            None
                        } else if !alias_down && self.work.up.len() >= self.work.normalized.len() {
                            Some(&mut self.work.up)
                        } else {
                            Some(&mut self.work.normalized)
                        }
                    );
                } else if let Some(groups) = &self.work.groups {
                    launch!(
                        self,
                        grouped_projection,
                        ((t.rows as u32).div_ceil(group_row_tile), group_slots, 1); group_threads,
                        &t.bytes,
                        &t.kind,
                        &self.work.gate,
                        &mut self.work.down,
                        &t.width,
                        &t.rows,
                        groups,
                        &used,
                        &1i32
                    );
                } else {
                    let (projection, row_tile, token_tile) = dense_projection(t);
                    qtip_or!(self, t, &self.work.gate, &mut self.work.down, n, {
                        launch_f16_small_or!(
                            self,
                            t,
                            &self.work.gate,
                            &mut self.work.down,
                            n,
                            if !alias_down && self.work.up.len() >= self.work.normalized.len() {
                                Some(&mut self.work.up)
                            } else {
                                Some(&mut self.work.normalized)
                            },
                            {
                                launch!(
                                    self,
                                    projection,
                                    (
                                        (t.rows as u32).div_ceil(row_tile),
                                        (n as u32).div_ceil(token_tile),
                                        1
                                    ),
                                    &t.bytes,
                                    &t.kind,
                                    &self.work.gate,
                                    &mut self.work.down,
                                    &t.width,
                                    &t.rows,
                                    &n
                                );
                            }
                        );
                    });
                }
            }

            capture_projection!(
                self,
                index,
                position,
                tokens.len(),
                "ffn_down",
                &self.work.down,
                s.width * s.used
            );
            if plt1_fused_norm && s.used == 1 && index + 1 < n_layers {
                launch!(
                    self,
                    "residual_unit_norm",
                    (n as u32, 1, 1); unit_norm_threads,
                    &mut self.work.x,
                    &self.work.down,
                    &mut self.work.normalized,
                    &w,
                    &s.epsilon
                );
                plt1_attn_normed = true;
            } else if plt1_fused_norm
                && s.used > 1
                && index + 1 < n_layers
                && self.functions.contains_key("combine_unit_norm")
            {
                launch!(
                    self,
                    "combine_unit_norm",
                    (n as u32, 1, 1); unit_norm_threads,
                    &mut self.work.x,
                    &self.work.down,
                    &self.work.probabilities,
                    &mut self.work.normalized,
                    &w,
                    &used,
                    &s.epsilon
                );
                plt1_attn_normed = true;
            } else if let Some([_, post_ffn]) = &l.post_norms {
                gemma_post_norm!(self, down, post_ffn, n, w, s.epsilon);
            } else {
                if s.residual_scale != 1.0 {
                    let down_elems = n * w * used;
                    launch!(
                        self,
                        "gemma_embedding_scale",
                        vector(down_elems),
                        &mut self.work.down,
                        &down_elems,
                        &s.residual_scale
                    );
                }
                launch!(
                    self,
                    "combine_batch",
                    ((w as u32).div_ceil(256), n as u32, 1),
                    &mut self.work.x,
                    &self.work.down,
                    &self.work.probabilities,
                    &w,
                    &used
                );
            }
            capture_projection!(
                self,
                index,
                position,
                tokens.len(),
                "l_out",
                &self.work.x,
                s.width
            );
            if swapped_down {
                std::mem::swap(&mut self.work.down, &mut self.work.up);
            }
            if let Some(off) = &mut self.dense_offload
                && index >= off.gpu_layers
            {
                off.mark_layer_done(index, &self.stream)?;
            }
        }
        #[cfg(feature = "qtip-research")]
        if let Some(plt1) = &self.plt1_hyb {
            plt1.r1_exit(&mut self.work.x, s.width, tokens.len())?;
        }
        launch!(
            self,
            "check_finite",
            vector(total_width),
            &self.work.x,
            &total_width,
            &mut self.work.status
        );
        if output_logits {
            self.project_logits((tokens.len() - 1) * s.width)?;
        }
        if slot_batch.is_some() {
            self.slot_batch = slot_batch;
        }
        drop(slot_prefill);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_dense_dispatch_keeps_unmeasured_modes_formats_shapes_and_small_chunks() {
        let selected = CudaMatmul::F32Tiled;
        for kind in [12, 14] {
            for (width, rows) in [(2048, 4096), (4096, 2048), (2048, 512)] {
                assert!(!reference_dense_shape(selected, kind, width, rows, 255));
                assert!(reference_dense_shape(selected, kind, width, rows, 256));
                assert!(reference_dense_shape(selected, kind, width, rows, 512));
                for mode in [
                    CudaMatmul::F32,
                    CudaMatmul::Tf32,
                    CudaMatmul::Tf32x3,
                    CudaMatmul::Tf32x3Tiled,
                ] {
                    assert!(!reference_dense_shape(mode, kind, width, rows, 512));
                }
            }
        }
        for kind in [0, 1, 6, 8] {
            assert!(!reference_dense_shape(selected, kind, 2048, 4096, 512));
        }
        for (width, rows) in [(2048, 128), (2048, 768), (768, 2048), (576, 1536)] {
            assert!(!reference_dense_shape(selected, 12, width, rows, 512));
        }
    }
    #[test]
    fn mixed_group_regions64_fits_reserved_workspace() {
        for &experts in &[8usize, 64, 128, 256] {
            for avg in 24..MIX_MIN_AVERAGE {
                let assignments = avg * experts;
                let (regions, elems64) = mixed_group_regions64(assignments, experts, MIX_SMALL);
                let reserved = super::mixed_group_regions(assignments, experts, 0, 64).1;
                assert_eq!(regions[0], (0, 0));
                assert!(
                    elems64 <= reserved,
                    "experts={experts} avg={avg}: 64/32 elements {elems64} > reserved {reserved}"
                );
            }
        }
    }

    #[test]
    fn f16_small_bk64_splits_saturates_waves_within_scratch() {
        // Llama-3.1-8B F16 short prompt (32 tokens, gy=1):
        assert_eq!(f16_small_bk64_splits(4096, 6144, 32, 96, 14_680_064), 7);
        assert_eq!(f16_small_bk64_splits(4096, 4096, 32, 64, 4_194_304), 10);
        assert_eq!(f16_small_bk64_splits(4096, 28672, 32, 448, 14_680_064), 3);
        assert_eq!(f16_small_bk64_splits(14336, 4096, 32, 64, 4_194_304), 10);
        // Tiny scratch must safely cap splits at 1.
        assert_eq!(f16_small_bk64_splits(4096, 4096, 32, 64, 65_536), 1);
        // Large block count (>= 680) needs no Split-K.
        assert_eq!(f16_small_bk64_splits(4096, 28672, 64, 896, 14_680_064), 1);
    }

    #[test]
    fn q8_0_small_shape_covers_short_prompts_only() {
        assert!(q8_0_small_params_ok(CudaMatmul::Int8Fast, 8, 4096, 2));
        assert!(q8_0_small_params_ok(CudaMatmul::Int8Fast, 8, 4096, 18));
        assert!(q8_0_small_params_ok(CudaMatmul::Int8Fast, 8, 12288, 49));
        assert!(q8_0_small_params_ok(CudaMatmul::Int8Fast, 8, 4096, 64));
        assert!(!q8_0_small_params_ok(CudaMatmul::Int8Fast, 8, 4096, 1));
        assert!(!q8_0_small_params_ok(CudaMatmul::Int8Fast, 8, 4096, 65));
        assert!(!q8_0_small_params_ok(CudaMatmul::Int8Prefill, 8, 4096, 32));
        assert!(!q8_0_small_params_ok(CudaMatmul::Int8Fast, 14, 4096, 32));
        assert!(!q8_0_small_params_ok(CudaMatmul::Int8Fast, 8, 128, 32));
    }
}

/// int8-fast expert remainder tiles (group_experts_mixed): after whole 128-tiles, an
/// expert's last r <= MIX_SMALL assignments take a 32-tile, r <= 64 a 64-tile, r <=
/// MIX_LARGE a 64- and a 32-tile, more another 128-tile.
const MIX_SMALL: usize = 32;
const MIX_LARGE: usize = 96;

/// int8-fast router: 64x16-tile blocks below which router_tf32_small is used.
const ROUTER_WIDE_BLOCKS: u32 = 512;

/// Mixed 128/64/32 expert tiles once experts average >= MIX_MIN_AVERAGE assignments
/// (with static-SMEM 2-CTA/SM moe_q*_v2_128, this pays off starting at avg 60, i.e.
/// n >= 960 on 128-expert top-8 MoE).
const MIX_MIN_AVERAGE: usize = 60;

/// 2-region (64, 32) expert tiles for medium batches (avg 24..59, e.g. n = 512 on
/// Qwen3-30B-A3B where avg = 32): avoids a near-empty 128-tile launch while halving
/// weight DRAM reads for hot experts (> 32 tokens) at 3 CTAs/SM.
const MIX_MIN_AVERAGE_64: usize = 24;

fn mixed_expert_tiles(s: &Spec, tokens: i32) -> bool {
    s.experts <= 256 && tokens as usize * s.used / s.experts.max(1) >= MIX_MIN_AVERAGE
}

fn mixed_expert_tiles64(s: &Spec, tokens: i32) -> bool {
    let avg = tokens as usize * s.used / s.experts.max(1);
    s.experts <= 256 && avg >= MIX_MIN_AVERAGE_64 && avg < MIX_MIN_AVERAGE
}

/// Slot bounds of group_experts_mixed64 for `assignments` routed to `experts`:
/// each 64-tile holds > `small` assignments and each expert has at most one 32-tile.
fn mixed_group_regions64(
    assignments: usize,
    experts: usize,
    small: usize,
) -> ([(u32, usize); 3], usize) {
    let slots64 = assignments / (small + 1);
    let slots32 = experts.min(assignments);
    let offset32 = slots64 * 65;
    let elements = offset32 + slots32 * 33;
    ([(0, 0), (slots64 as u32, 0), (slots32 as u32, offset32)], elements)
}

/// K splits for int8-fast few-block dense MMQ (short prompts): double while the grid
/// stays under two waves of 170 SMs, each split keeps whole 256-value Q4_K/Q6_K
/// blocks, and the partials fit the scratch buffer.
fn fast_splits(width: i32, rows: i32, tokens: i32, blocks: u32, scratch_floats: usize) -> u32 {
    let max_blocks: u32 = 340;
    let mut splits = 1u32;
    while width > 0
        && (width as u32) % (splits * 2 * 256) == 0
        && blocks * splits * 2 <= max_blocks
        && (splits as usize * 2) * tokens.max(0) as usize * rows.max(0) as usize <= scratch_floats
    {
        splits *= 2;
    }
    splits
}

/// K splits that fill the last wave of 1-block/SM 128-token MMQ tiles (RTX 5090:
/// 170 SMs; the 2.9k-prompt O projection has 368 blocks = 2.2 waves): the split
/// count minimizing waves / splits, ties to fewer splits, partials in scratch.
fn wave_splits(width: i32, rows: i32, tokens: i32, blocks: u32, scratch_floats: usize) -> u32 {
    let sms: u32 = 170;
    let mut best = (blocks.div_ceil(sms) as f32, 1u32);
    for splits in [2u32, 4] {
        if width <= 0
            || (width as u32) % (splits * 256) != 0
            || splits as usize * tokens.max(0) as usize * rows.max(0) as usize > scratch_floats
        {
            continue;
        }
        let cost = (blocks * splits).div_ceil(sms) as f32 / splits as f32 * 1.05;
        if cost < best.0 {
            best = (cost, splits);
        }
    }
    best.1
}
