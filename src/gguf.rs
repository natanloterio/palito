use crate::{Error, Result};
use half::f16;
use std::{collections::HashMap, fs, path::Path};

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(format!("GGUF: {}", message.into()))
}

#[derive(Debug)]
pub(crate) enum Value {
    Text(String),
    Integer(u64),
    Float(f32),
    Bool(bool),
    Bools(Vec<bool>),
    Strings(Vec<String>),
    Integers(Vec<u64>),
    Floats(Vec<f32>),
}

pub(crate) struct Tensor {
    pub dims: Vec<usize>,
    pub storage: Storage,
    pub accelerated: bool,
    pub int8_kernels: bool,
    pub block_elements: usize,
}

pub(crate) enum Storage {
    F32(Vec<f32>),
    Packed { kind: u32, bytes: Vec<u8> },
    #[allow(dead_code)]
    DeferredPacked {
        file: std::sync::Arc<std::sync::Mutex<fs::File>>,
        kind: u32,
        offset: u64,
        length: usize,
        name: String,
    },
}

impl Tensor {
    /// Tiny 4-byte placeholder tensor for PLT1 bundles whose layer projections
    /// live in `LayerSlabs` (HYB Q=5) rather than the embedded `BaseGguf`.
    pub(crate) fn plt1_placeholder(dims: &[usize]) -> Self {
        Self {
            dims: dims.to_vec(),
            storage: Storage::F32(vec![0.0f32; 1]),
            accelerated: false,
            int8_kernels: false,
            block_elements: 1,
        }
    }

    pub fn split_vector(mut self, count: usize) -> Result<(Self, Self)> {
        let [total] = self.dims[..] else {
            return Err(invalid("vector split requires one dimension"));
        };
        if count == 0 || count >= total {
            return Err(invalid("invalid vector split"));
        };
        let Storage::F32(values) = &mut self.storage else {
            return Err(invalid("vector split requires F32 storage"));
        };
        let tail = values.split_off(count);
        values.shrink_to_fit();
        self.dims[0] = count;
        let right = Self {
            dims: vec![total - count],
            storage: Storage::F32(tail),
            accelerated: self.accelerated,
            int8_kernels: self.int8_kernels,
            block_elements: self.block_elements,
        };
        Ok((self, right))
    }

    pub(crate) fn supports_autotune(&self) -> bool {
        match &self.storage {
            Storage::F32(_) => true,
            Storage::Packed { kind, .. } => qtip_symbol_bits(*kind).is_none(),
            Storage::DeferredPacked { .. } => false,
        }
    }

    pub(crate) fn to_f32_vec(&self) -> Result<Vec<f32>> {
        let elements: usize = self.dims.iter().product();
        match &self.storage {
            Storage::F32(values) => Ok(values.clone()),
            Storage::Packed { kind, bytes } => {
                let (block, size, _) = layout(*kind)?;
                let mut out = vec![0.0f32; elements];
                for (inp, dst) in bytes.chunks_exact(size).zip(out.chunks_exact_mut(block)) {
                    decode(*kind, inp, dst);
                }
                Ok(out)
            }
            Storage::DeferredPacked { .. } => Err(invalid(
                "cannot decode deferred packed tensor into host F32 vector",
            )),
        }
    }

    /// Partition a matrix along its output dimension without unpacking or requantizing rows.
    pub fn split_rows(mut self, rows: usize) -> Result<(Self, Self)> {
        let [_, total] = self.dims[..] else {
            return Err(invalid("row split requires a matrix"));
        };
        if rows == 0 || rows >= total {
            return Err(invalid("invalid matrix row split"));
        }
        let tail = match &mut self.storage {
            Storage::F32(values) => {
                let tail = values.split_off(values.len() / total * rows);
                values.shrink_to_fit();
                Storage::F32(tail)
            }
            Storage::Packed { kind, bytes } => {
                let tail = bytes.split_off(bytes.len() / total * rows);
                bytes.shrink_to_fit();
                Storage::Packed {
                    kind: *kind,
                    bytes: tail,
                }
            }
            Storage::DeferredPacked {
                file,
                kind,
                offset,
                length,
                name,
            } => {
                let head_len = *length / total * rows;
                let tail_offset = *offset + head_len as u64;
                let tail_len = *length - head_len;
                let tail = Storage::DeferredPacked {
                    file: std::sync::Arc::clone(file),
                    kind: *kind,
                    offset: tail_offset,
                    length: tail_len,
                    name: name.clone(),
                };
                *length = head_len;
                tail
            }
        };
        let right = Self {
            dims: vec![self.dims[0], total - rows],
            storage: tail,
            accelerated: self.accelerated,
            int8_kernels: self.int8_kernels,
            block_elements: self.block_elements,
        };
        self.dims[1] = rows;
        Ok((self, right))
    }

    /// Extracts the specified contiguous `block_cols`-wide column blocks along `dims[0]`
    /// from a 2D `F32` or `Packed` tensor without unpacking or requantizing packed blocks.
    #[allow(dead_code)]
    pub(crate) fn extract_col_blocks(&self, blocks: &[u16], block_cols: usize) -> Result<Self> {
        let [width, rows] = self.dims[..] else {
            return Err(invalid("extract_col_blocks requires a 2D matrix"));
        };
        if block_cols == 0 || !width.is_multiple_of(block_cols) {
            return Err(invalid(format!(
                "extract_col_blocks requires width ({width}) divisible by block_cols ({block_cols})"
            )));
        }
        if blocks.is_empty() {
            return Err(invalid("extract_col_blocks requires at least one block"));
        }
        let total_blocks = width / block_cols;
        for &b in blocks {
            if (b as usize) >= total_blocks {
                return Err(invalid(format!(
                    "column block index {b} out of bounds (total_blocks={total_blocks})"
                )));
            }
        }
        let new_width = blocks
            .len()
            .checked_mul(block_cols)
            .ok_or_else(|| invalid("extract_col_blocks width overflow"))?;

        match &self.storage {
            Storage::F32(values) => {
                let expected = width
                    .checked_mul(rows)
                    .ok_or_else(|| invalid("extract_col_blocks size overflow"))?;
                if values.len() != expected {
                    return Err(invalid("F32 tensor storage length mismatch"));
                }
                let out_elems = new_width
                    .checked_mul(rows)
                    .ok_or_else(|| invalid("extract_col_blocks output size overflow"))?;
                let mut out = Vec::with_capacity(out_elems);
                for r in 0..rows {
                    let row = &values[r * width..(r + 1) * width];
                    for &b in blocks {
                        let start = (b as usize) * block_cols;
                        out.extend_from_slice(&row[start..start + block_cols]);
                    }
                }
                out.shrink_to_fit();
                Ok(Self {
                    dims: vec![new_width, rows],
                    storage: Storage::F32(out),
                    accelerated: self.accelerated,
                    int8_kernels: self.int8_kernels,
                    block_elements: out_elems,
                })
            }
            Storage::Packed { kind, bytes } => {
                if qtip_symbol_bits(*kind).is_some() {
                    return Err(invalid("extract_col_blocks does not support QTIP tensors"));
                }
                let (gguf_block, gguf_size, _) = layout(*kind)?;
                if !block_cols.is_multiple_of(gguf_block) {
                    return Err(invalid(format!(
                        "block_cols ({block_cols}) must be a multiple of GGUF block size ({gguf_block})"
                    )));
                }
                let bytes_per_col_block = (block_cols / gguf_block)
                    .checked_mul(gguf_size)
                    .ok_or_else(|| invalid("extract_col_blocks block byte size overflow"))?;
                let row_bytes = (width / gguf_block)
                    .checked_mul(gguf_size)
                    .ok_or_else(|| invalid("extract_col_blocks row byte size overflow"))?;
                let expected = row_bytes
                    .checked_mul(rows)
                    .ok_or_else(|| invalid("extract_col_blocks size overflow"))?;
                if bytes.len() != expected {
                    return Err(invalid("packed tensor storage length mismatch"));
                }
                let new_row_bytes = blocks
                    .len()
                    .checked_mul(bytes_per_col_block)
                    .ok_or_else(|| invalid("extract_col_blocks output row size overflow"))?;
                let out_bytes = new_row_bytes
                    .checked_mul(rows)
                    .ok_or_else(|| invalid("extract_col_blocks output size overflow"))?;
                let mut out = Vec::with_capacity(out_bytes);
                for r in 0..rows {
                    let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
                    for &b in blocks {
                        let start = (b as usize) * bytes_per_col_block;
                        out.extend_from_slice(&row[start..start + bytes_per_col_block]);
                    }
                }
                out.shrink_to_fit();
                Ok(Self {
                    dims: vec![new_width, rows],
                    storage: Storage::Packed {
                        kind: *kind,
                        bytes: out,
                    },
                    accelerated: self.accelerated,
                    int8_kernels: self.int8_kernels,
                    block_elements: gguf_block,
                })
            }
            Storage::DeferredPacked { .. } => Err(invalid(
                "cannot extract column blocks from deferred packed tensor",
            )),
        }
    }

    /// Extracts a single MoE expert slice `expert` from a 3D `[width, rows, experts]`
    /// `F32` or `Packed` tensor as a 2D `[width, rows]` tensor.
    #[allow(dead_code)]
    pub(crate) fn slice_expert(&self, expert: usize) -> Result<Self> {
        let [width, rows, experts] = self.dims[..] else {
            return Err(invalid("slice_expert requires a 3D [width, rows, experts] tensor"));
        };
        if expert >= experts {
            return Err(invalid(format!(
                "expert index {expert} out of bounds (experts={experts})"
            )));
        }
        let expert_elems = width
            .checked_mul(rows)
            .ok_or_else(|| invalid("slice_expert size overflow"))?;

        match &self.storage {
            Storage::F32(values) => {
                let total_elems = expert_elems
                    .checked_mul(experts)
                    .ok_or_else(|| invalid("slice_expert total size overflow"))?;
                if values.len() != total_elems {
                    return Err(invalid("F32 MoE tensor storage length mismatch"));
                }
                let start = expert * expert_elems;
                let mut out = Vec::with_capacity(expert_elems);
                out.extend_from_slice(&values[start..start + expert_elems]);
                out.shrink_to_fit();
                Ok(Self {
                    dims: vec![width, rows],
                    storage: Storage::F32(out),
                    accelerated: self.accelerated,
                    int8_kernels: self.int8_kernels,
                    block_elements: expert_elems,
                })
            }
            Storage::Packed { kind, bytes } => {
                if qtip_symbol_bits(*kind).is_some() {
                    return Err(invalid("slice_expert does not support QTIP tensors"));
                }
                let (gguf_block, gguf_size, _) = layout(*kind)?;
                if !width.is_multiple_of(gguf_block) {
                    return Err(invalid(format!(
                        "MoE tensor width ({width}) is not divisible by GGUF block size ({gguf_block})"
                    )));
                }
                let expert_bytes = (expert_elems / gguf_block)
                    .checked_mul(gguf_size)
                    .ok_or_else(|| invalid("slice_expert byte size overflow"))?;
                let total_bytes = expert_bytes
                    .checked_mul(experts)
                    .ok_or_else(|| invalid("slice_expert total byte size overflow"))?;
                if bytes.len() != total_bytes {
                    return Err(invalid("packed MoE tensor storage length mismatch"));
                }
                let start = expert * expert_bytes;
                let mut out = Vec::with_capacity(expert_bytes);
                out.extend_from_slice(&bytes[start..start + expert_bytes]);
                out.shrink_to_fit();
                Ok(Self {
                    dims: vec![width, rows],
                    storage: Storage::Packed {
                        kind: *kind,
                        bytes: out,
                    },
                    accelerated: self.accelerated,
                    int8_kernels: self.int8_kernels,
                    block_elements: gguf_block,
                })
            }
            Storage::DeferredPacked { .. } => Err(invalid(
                "cannot slice expert from deferred packed tensor",
            )),
        }
    }
}

/// Absolute file location and layout of a single tensor in a read-only GGUF Vault.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct VaultTensorLoc {
    pub file_offset: u64,
    pub byte_len: usize,
    pub kind: u32,
    pub dims: Vec<usize>,
}

pub(crate) struct Gguf {
    pub metadata: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
    pub tensor_types: Vec<String>,
    pub file_bytes: u64,
    pub parameters: u64,
    /// Absolute file offset and GGUF type of each tensor's data.
    #[cfg_attr(not(feature = "qtip-research"), allow(dead_code))]
    pub data_locations: HashMap<String, (usize, u32)>,
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
    total_len: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            position: 0,
            total_len: bytes.len(),
        }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(count)
            .ok_or_else(|| invalid("offset overflow"))?;
        let value = self
            .bytes
            .get(self.position..end)
            .ok_or_else(|| invalid("truncated file"))?;
        self.position = end;
        Ok(value)
    }

    fn integer(&mut self, count: usize) -> Result<u64> {
        let mut bytes = [0; 8];
        bytes[..count].copy_from_slice(self.take(count)?);
        Ok(u64::from_le_bytes(bytes))
    }

    fn count(&mut self) -> Result<usize> {
        usize::try_from(self.integer(8)?).map_err(|_| invalid("count exceeds address space"))
    }

    fn string(&mut self) -> Result<String> {
        let size = self.count()?;
        String::from_utf8(self.take(size)?.to_vec()).map_err(|_| invalid("invalid UTF-8 string"))
    }

    fn value(&mut self, kind: u64, depth: usize, keep_float_array: bool) -> Result<Option<Value>> {
        if depth > 4 {
            return Err(invalid("metadata nesting exceeds limit"));
        }
        Ok(match kind {
            0 | 1 => Some(Value::Integer(self.integer(1)?)),
            7 => Some(Value::Bool(match self.integer(1)? {
                0 => false,
                1 => true,
                _ => return Err(invalid("invalid boolean")),
            })),
            2 | 3 => Some(Value::Integer(self.integer(2)?)),
            4 | 5 => Some(Value::Integer(self.integer(4)?)),
            6 => Some(Value::Float(f32::from_bits(self.integer(4)? as u32))),
            8 => Some(Value::Text(self.string()?)),
            9 => {
                let element = self.integer(4)?;
                let count = self.count()?;
                if count > self.total_len {
                    return Err(invalid("metadata array count exceeds file size"));
                }
                if element == 8 {
                    if count > (self.bytes.len() - self.position) / 8 {
                        return Err(invalid("truncated string array"));
                    }
                    return Ok(Some(Value::Strings(
                        (0..count).map(|_| self.string()).collect::<Result<_>>()?,
                    )));
                }
                if element == 0 || element == 1 {
                    let values = self.take(count)?;
                    return Ok(Some(Value::Integers(
                        values.iter().map(|&v| u64::from(v)).collect(),
                    )));
                }
                if element == 2 || element == 3 {
                    if count > (self.bytes.len() - self.position) / 2 {
                        return Err(invalid("truncated integer array"));
                    }
                    return Ok(Some(Value::Integers(
                        (0..count).map(|_| self.integer(2)).collect::<Result<_>>()?,
                    )));
                }
                if element == 4 || element == 5 {
                    if count > (self.bytes.len() - self.position) / 4 {
                        return Err(invalid("truncated integer array"));
                    }
                    return Ok(Some(Value::Integers(
                        (0..count).map(|_| self.integer(4)).collect::<Result<_>>()?,
                    )));
                }
                if element == 10 || element == 11 {
                    if count > (self.bytes.len() - self.position) / 8 {
                        return Err(invalid("truncated integer array"));
                    }
                    return Ok(Some(Value::Integers(
                        (0..count).map(|_| self.integer(8)).collect::<Result<_>>()?,
                    )));
                }
                if element == 6 && keep_float_array {
                    if count > (self.bytes.len() - self.position) / 4 {
                        return Err(invalid("truncated float array"));
                    }
                    return Ok(Some(Value::Floats(
                        (0..count)
                            .map(|_| self.integer(4).map(|bits| f32::from_bits(bits as u32)))
                            .collect::<Result<_>>()?,
                    )));
                }
                if element == 7 {
                    let values = self.take(count)?;
                    if values.iter().any(|&value| value > 1) {
                        return Err(invalid("invalid boolean array"));
                    }
                    return Ok(Some(Value::Bools(
                        values.iter().map(|&value| value != 0).collect(),
                    )));
                }
                for _ in 0..count {
                    self.value(element, depth + 1, false)?;
                }
                None
            }
            10 | 11 => Some(Value::Integer(self.integer(8)?)),
            12 => Some(Value::Float(f64::from_bits(self.integer(8)?) as f32)),
            _ => return Err(invalid(format!("unsupported metadata type {kind}"))),
        })
    }

    fn skip_value(&mut self, kind: u64, depth: usize) -> Result<()> {
        if depth > 4 {
            return Err(invalid("metadata nesting exceeds limit"));
        }
        match kind {
            0 | 1 => {
                self.take(1)?;
            }
            7 => {
                if self.integer(1)? > 1 {
                    return Err(invalid("invalid boolean"));
                }
            }
            2 | 3 => {
                self.take(2)?;
            }
            4 | 5 | 6 => {
                self.take(4)?;
            }
            8 => {
                let size = self.count()?;
                self.take(size)?;
            }
            9 => {
                let element = self.integer(4)?;
                let count = self.count()?;
                if count > self.total_len {
                    return Err(invalid("metadata array count exceeds file size"));
                }
                match element {
                    0 | 1 | 7 => {
                        self.take(count)?;
                    }
                    2 | 3 => {
                        let bytes = count
                            .checked_mul(2)
                            .ok_or_else(|| invalid("offset overflow"))?;
                        self.take(bytes)?;
                    }
                    4 | 5 | 6 => {
                        let bytes = count
                            .checked_mul(4)
                            .ok_or_else(|| invalid("offset overflow"))?;
                        self.take(bytes)?;
                    }
                    10 | 11 | 12 => {
                        let bytes = count
                            .checked_mul(8)
                            .ok_or_else(|| invalid("offset overflow"))?;
                        self.take(bytes)?;
                    }
                    8 => {
                        if count > (self.bytes.len() - self.position) / 8 {
                            return Err(invalid("truncated string array"));
                        }
                        for _ in 0..count {
                            let size = self.count()?;
                            self.take(size)?;
                        }
                    }
                    _ => {
                        for _ in 0..count {
                            self.skip_value(element, depth + 1)?;
                        }
                    }
                }
            }
            10 | 11 | 12 => {
                self.take(8)?;
            }
            _ => return Err(invalid(format!("unsupported metadata type {kind}"))),
        }
        Ok(())
    }

    fn header(&mut self) -> Result<(usize, HashMap<String, Value>)> {
        self.header_filtered(|_, _| true)
    }

    fn header_filtered(
        &mut self,
        mut keep: impl FnMut(&str, u64) -> bool,
    ) -> Result<(usize, HashMap<String, Value>)> {
        if self.take(4)? != b"GGUF" || self.integer(4)? != 3 {
            return Err(invalid("require little-endian GGUF v3"));
        }
        let tensor_count = self.count()?;
        let metadata_count = self.count()?;
        if tensor_count > self.total_len / 24 || metadata_count > self.total_len / 12 {
            return Err(invalid("impossible directory counts"));
        }
        let mut metadata = HashMap::new();
        let mut keys = std::collections::HashSet::new();
        for _ in 0..metadata_count {
            let key = self.string()?;
            if !keys.insert(key.clone()) {
                return Err(invalid("duplicate metadata key"));
            }
            let kind = self.integer(4)?;
            if !keep(&key, kind) {
                self.skip_value(kind, 0)?;
                continue;
            }
            if let Some(value) = self.value(
                kind,
                0,
                key == "tokenizer.ggml.scores" || !key.starts_with("tokenizer."),
            )? {
                metadata.insert(key, value);
            } else if key == "gemma3.attention.sliding_window_pattern" {
                return Err(invalid("unsupported Gemma 3 window pattern array"));
            }
        }
        Ok((tensor_count, metadata))
    }
}

/// QTIP research tensors (feature `qtip-research`): 16 x 16 trellis tiles
/// (L = 12, K = 3 for QTIP3 with 25 words each, K = 2 for QTIP2 with 17;
/// layout in qtip::packed) in row-group order,
/// for a rotated matrix with 256-blocks of Hadamard on both sides. Its bytes
/// are followed in memory by its companion `<name>.qtip` F32 vector
/// `[sigma, row signs.., column signs..]`, which `parse` folds into it.
pub(crate) const QTIP3_KIND: u32 = 200;
pub(crate) const QTIP3_TILE_BYTES: usize = 100;
pub(crate) const QTIP2_KIND: u32 = 201;
pub(crate) const QTIP2_TILE_BYTES: usize = 68;

/// Trellis bits per weight (K) of a QTIP tensor type, or None for others.
pub(crate) fn qtip_symbol_bits(kind: u32) -> Option<u32> {
    match kind {
        QTIP3_KIND => Some(3),
        QTIP2_KIND => Some(2),
        _ => None,
    }
}

/// Bytes per 16 x 16 tile of a QTIP tensor type.
#[cfg_attr(not(feature = "qtip-research"), allow(dead_code))]
pub(crate) fn qtip_tile_bytes(kind: u32) -> Option<usize> {
    match kind {
        QTIP3_KIND => Some(QTIP3_TILE_BYTES),
        QTIP2_KIND => Some(QTIP2_TILE_BYTES),
        _ => None,
    }
}
/// Native `NVFP4` projections written by the safetensors loader (`palito` only, not ggml): row
/// superblocks of 256 `E2M1` nibbles, 16 `UE4M3` scales and the tensor's `f32` global scale.
pub(crate) const NVFP4_KIND: u32 = 150;

/// Native 128×128 block-`FP8` (`E4M3FN`) projections written by the safetensors loader (`palito`
/// only, not ggml): row superblocks of 128 raw `E4M3FN` bytes followed by a 4-byte LE `f32`
/// `weight_scale_inv`.
pub(crate) const FP8_BLOCK128_KIND: u32 = 151;

/// Suffix of the companion vector of a QTIP3 tensor.
pub(crate) const QTIP3_COMPANION: &str = ".qtip";

/// Projection matrices that may be QTIP3.
fn qtip3_allowed(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((layer, suffix)) = rest.split_once('.') else {
        return false;
    };
    layer.parse::<usize>().is_ok()
        && matches!(
            suffix,
            "attn_q.weight"
                | "attn_k.weight"
                | "attn_v.weight"
                | "attn_output.weight"
                | "ffn_gate.weight"
                | "ffn_up.weight"
                | "ffn_down.weight"
        )
}

/// GGML quantization type identifiers for IQ-family formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum GgufType {
    Iq2Xxs = 16,
    Iq1S = 19,
    Iq4Nl = 20,
}

impl GgufType {
    pub(crate) const fn kind(self) -> u32 {
        self as u32
    }

    pub(crate) const fn from_kind(kind: u32) -> Option<Self> {
        match kind {
            16 => Some(Self::Iq2Xxs),
            19 => Some(Self::Iq1S),
            20 => Some(Self::Iq4Nl),
            _ => None,
        }
    }

    pub(crate) const fn layout(self) -> (usize, usize, &'static str) {
        match self {
            Self::Iq2Xxs => (256, 66, "IQ2_XXS"),
            Self::Iq1S => (256, 50, "IQ1_S"),
            Self::Iq4Nl => (32, 18, "IQ4_NL"),
        }
    }
}

pub(crate) fn layout(kind: u32) -> Result<(usize, usize, &'static str)> {
    match kind {
        QTIP3_KIND if cfg!(feature = "qtip-research") => Ok((256, QTIP3_TILE_BYTES, "QTIP3")),
        QTIP2_KIND if cfg!(feature = "qtip-research") => Ok((256, QTIP2_TILE_BYTES, "QTIP2")),
        NVFP4_KIND => Ok((256, crate::nvfp4::NVFP4_SUPERBLOCK_BYTES, "NVFP4")),
        FP8_BLOCK128_KIND => Ok((
            crate::fp8::FP8_BLOCK,
            crate::fp8::FP8_BLOCK_BYTES,
            "FP8_B128",
        )),
        0 => Ok((1, 4, "F32")),
        1 => Ok((1, 2, "F16")),
        2 => Ok((32, 18, "Q4_0")),
        3 => Ok((32, 20, "Q4_1")),
        6 => Ok((32, 22, "Q5_0")),
        7 => Ok((32, 24, "Q5_1")),
        8 => Ok((32, 34, "Q8_0")),
        10 => Ok((256, 84, "Q2_K")),
        11 => Ok((256, 110, "Q3_K")),
        12 => Ok((256, 144, "Q4_K")),
        13 => Ok((256, 176, "Q5_K")),
        14 => Ok((256, 210, "Q6_K")),
        16 => Ok((256, 66, "IQ2_XXS")),
        19 => Ok((256, 50, "IQ1_S")),
        20 => Ok((32, 18, "IQ4_NL")),
        23 => Ok((256, 136, "IQ4_XS")),
        30 => Ok((1, 2, "BF16")),
        39 => Ok((32, 17, "MXFP4")),
        42 => Ok((64, 18, "Q2_0")),
        _ => Err(invalid(format!("unsupported tensor type {kind}"))),
    }
}

#[inline(always)]
pub(crate) fn half(bytes: &[u8], offset: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])).to_f32()
}

#[inline(always)]
fn half_bits_finite(bytes: &[u8], offset: usize) -> bool {
    (u16::from_le_bytes([bytes[offset], bytes[offset + 1]]) & 0x7c00) != 0x7c00
}

#[inline(always)]
pub(crate) fn finite_packed(kind: u32, bytes: &[u8]) -> bool {
    if qtip_symbol_bits(kind).is_some() {
        // Trellis bits only; the scale is checked with the companion vector.
        return true;
    }
    if kind == 30 {
        return (u16::from_le_bytes([bytes[0], bytes[1]]) & 0x7f80) != 0x7f80;
    }
    if kind == 39 {
        return bytes[0] != 0xff;
    }
    if kind == NVFP4_KIND {
        return crate::nvfp4::superblock_finite(bytes);
    }
    if kind == FP8_BLOCK128_KIND {
        return crate::fp8::block_finite(bytes);
    }
    // Integer quants/scales are bounded: finite F16 scales cannot overflow F32 products.
    half_bits_finite(
        bytes,
        match kind {
            10 => 80,
            11 => 108,
            14 => 208,
            _ => 0,
        },
    ) && (!matches!(kind, 3 | 7 | 12 | 13) || half_bits_finite(bytes, 2))
        && (kind != 10 || half_bits_finite(bytes, 82))
}

/// Validates that every `block_bytes`-sized block in `bytes` has finite scale/elements.
/// Uses SWAR 64-bit integer lane checks for dense `F16` (`kind == 1`) and `BF16` (`kind == 30`)
/// (~50+ GB/s/core vs ~0.8 GB/s scalar `chunks_exact(2)`), and constant-stride loops for
/// quantized block formats.
pub(crate) fn all_finite_packed(kind: u32, bytes: &[u8], block_bytes: usize) -> bool {
    if qtip_symbol_bits(kind).is_some() {
        return true;
    }
    match kind {
        1 => {
            let (chunks, rem) = bytes.as_chunks::<8>();
            let mut bad = 0u64;
            for chunk in chunks {
                let w = u64::from_le_bytes(*chunk);
                bad |= ((w & 0x7c00_7c00_7c00_7c00u64) + 0x0400_0400_0400_0400u64)
                    & 0x8000_8000_8000_8000u64;
            }
            if bad != 0 {
                return false;
            }
            rem.chunks_exact(2).all(|b| half_bits_finite(b, 0))
        }
        30 => {
            let (chunks, rem) = bytes.as_chunks::<8>();
            let mut bad = 0u64;
            for chunk in chunks {
                let w = u64::from_le_bytes(*chunk);
                bad |= ((w & 0x7f80_7f80_7f80_7f80u64) + 0x0080_0080_0080_0080u64)
                    & 0x8000_8000_8000_8000u64;
            }
            if bad != 0 {
                return false;
            }
            rem.chunks_exact(2)
                .all(|b| (u16::from_le_bytes([b[0], b[1]]) & 0x7f80) != 0x7f80)
        }
        2 | 20 | 42 => bytes.chunks_exact(18).all(|b| half_bits_finite(b, 0)),
        8 => bytes.chunks_exact(34).all(|b| half_bits_finite(b, 0)),
        12 => bytes
            .chunks_exact(144)
            .all(|b| half_bits_finite(b, 0) && half_bits_finite(b, 2)),
        13 => bytes
            .chunks_exact(176)
            .all(|b| half_bits_finite(b, 0) && half_bits_finite(b, 2)),
        14 => bytes.chunks_exact(210).all(|b| half_bits_finite(b, 208)),
        16 => bytes.chunks_exact(66).all(|b| half_bits_finite(b, 0)),
        19 => bytes.chunks_exact(50).all(|b| half_bits_finite(b, 0)),
        39 => bytes.chunks_exact(17).all(|b| b[0] != 0xff),
        FP8_BLOCK128_KIND => crate::fp8::validate_fp8_bytes(bytes).is_ok(),
        _ => bytes
            .chunks_exact(block_bytes)
            .all(|b| finite_packed(kind, b)),
    }
}

#[inline(always)]
fn bf16(bytes: &[u8]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16)
}

#[inline(always)]
pub(crate) fn decode(kind: u32, bytes: &[u8], output: &mut [f32]) {
    match kind {
        0 => output[0] = f32::from_le_bytes(bytes.try_into().expect("validated F32 block")),
        1 => output[0] = half(bytes, 0),
        30 => output[0] = bf16(bytes),
        NVFP4_KIND => crate::nvfp4::decode_superblock(bytes, output),
        FP8_BLOCK128_KIND => {
            crate::fp8::decode_block(bytes, output).expect("validated FP8_B128 block")
        }
        2 => {
            let scale = half(bytes, 0);
            for (i, value) in output.iter_mut().enumerate() {
                let quant = (bytes[2 + i % 16] >> (4 * (i / 16))) & 15;
                *value = scale * (i32::from(quant) - 8) as f32;
            }
        }
        3 | 7 => {
            let scale = half(bytes, 0);
            let offset = half(bytes, 2);
            let (high, low_offset) = if kind == 7 {
                (
                    u32::from_le_bytes(bytes[4..8].try_into().expect("Q5 high bits")),
                    8,
                )
            } else {
                (0, 4)
            };
            for (i, value) in output.iter_mut().enumerate() {
                let low = (bytes[low_offset + i % 16] >> (4 * (i / 16))) & 15;
                let quant = u32::from(low) | (((high >> i) & 1) << 4);
                *value = scale * quant as f32 + offset;
            }
        }
        6 => {
            let scale = half(bytes, 0);
            let high = u32::from_le_bytes(bytes[2..6].try_into().expect("Q5 high bits"));
            for (i, value) in output.iter_mut().enumerate() {
                let low = (bytes[6 + i % 16] >> (4 * (i / 16))) & 15;
                let quant = i32::from(low) + (((high >> i) & 1) as i32) * 16 - 16;
                *value = scale * quant as f32;
            }
        }
        8 => {
            let scale = half(bytes, 0);
            for (value, &quant) in output.iter_mut().zip(&bytes[2..]) {
                *value = scale * (quant as i8) as f32;
            }
        }
        10 => {
            let scale = half(bytes, 80);
            let minimum = half(bytes, 82);
            for (i, value) in output.iter_mut().enumerate() {
                let group = bytes[i / 16];
                let shift = 2 * ((i % 128) / 32);
                let quant = (bytes[16 + (i / 128) * 32 + i % 32] >> shift) & 3;
                *value = scale * f32::from(group & 15) * f32::from(quant)
                    - minimum * f32::from(group >> 4);
            }
        }
        11 => {
            let scale = half(bytes, 108);
            for (i, value) in output.iter_mut().enumerate() {
                let group = i / 16;
                let low_scale = (bytes[96 + group % 8] >> (4 * (group / 8))) & 15;
                let high_scale = (bytes[104 + group % 4] >> (2 * (group / 4))) & 3;
                let multiplier = i32::from(low_scale | (high_scale << 4)) - 32;
                let shift = i / 32;
                let low = (bytes[32 + (i / 128) * 32 + i % 32] >> (2 * (shift % 4))) & 3;
                let subtract = if bytes[i % 32] & (1 << shift) == 0 {
                    4
                } else {
                    0
                };
                *value = scale * multiplier as f32 * (i32::from(low) - subtract) as f32;
            }
        }
        12 | 13 => {
            let scale = half(bytes, 0);
            let minimum = half(bytes, 2);
            let scales = &bytes[4..16];
            for (i, value) in output.iter_mut().enumerate() {
                let group = i / 32;
                let (s, m) = if group < 4 {
                    (scales[group] & 63, scales[group + 4] & 63)
                } else {
                    (
                        (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
                        (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
                    )
                };
                let low_offset = if kind == 13 { 48 } else { 16 };
                let low = (bytes[low_offset + (i / 64) * 32 + i % 32] >> (4 * (group % 2))) & 15;
                let high = if kind == 13 {
                    ((bytes[16 + i % 32] >> group) & 1) << 4
                } else {
                    0
                };
                let quant = low | high;
                *value = scale * f32::from(s) * f32::from(quant) - minimum * f32::from(m);
            }
        }
        14 => {
            let scale = half(bytes, 208);
            for (i, value) in output.iter_mut().enumerate() {
                let half_block = i / 128;
                let lane = i % 32;
                let quarter = (i % 128) / 32;
                let low = (bytes[half_block * 64 + lane + (quarter % 2) * 32]
                    >> (4 * (quarter / 2)))
                    & 15;
                let high = (bytes[128 + half_block * 32 + lane] >> (2 * quarter)) & 3;
                let quant = i32::from(low | (high << 4)) - 32;
                *value = scale * (bytes[192 + i / 16] as i8) as f32 * quant as f32;
            }
        }
        16 => {
            // IQ2_XXS: 256 elems / 66 bytes (f16 d + 32 x u16 qs).
            // Each of 8 sub-blocks of 32 elems uses 8 bytes (2 x u32 LE):
            //   aux8[0..4] = grid indices into IQ2XXS_GRID
            //   aux32[1]   = 4 x 7-bit sign indices into KSIGNS_IQ2XS + 4-bit scale in bits 28..31
            let d = half(bytes, 0);
            for ib32 in 0..8usize {
                let sub = &bytes[2 + ib32 * 8..2 + (ib32 + 1) * 8];
                let aux32_1 = u32::from_le_bytes([sub[4], sub[5], sub[6], sub[7]]);
                let db = d * (0.5 + (aux32_1 >> 28) as f32) * 0.25;
                let dst_sb = &mut output[ib32 * 32..(ib32 + 1) * 32];
                for l in 0..4usize {
                    let grid = IQ2XXS_GRID[usize::from(sub[l])];
                    let signs = KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
                    let dst = &mut dst_sb[l * 8..(l + 1) * 8];
                    for j in 0..8usize {
                        let g = ((grid >> (8 * j)) & 0xff) as u8;
                        let sign = if (signs & KMASK_IQ2XS[j]) != 0 {
                            -1.0f32
                        } else {
                            1.0f32
                        };
                        dst[j] = db * f32::from(g) * sign;
                    }
                }
            }
        }
        19 => {
            // IQ1_S: 256 elems / 50 bytes (f16 d + 32B qs + 8 x u16 qh).
            const IQ1S_DELTA: f32 = 0.125;
            let d = half(bytes, 0);
            for ib in 0..8usize {
                let qh = u16::from_le_bytes([bytes[34 + ib * 2], bytes[35 + ib * 2]]);
                let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                let delta = if (qh & 0x8000) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                };
                let dst_sb = &mut output[ib * 32..(ib + 1) * 32];
                for l in 0..4usize {
                    let qs_l = usize::from(bytes[2 + ib * 4 + l]);
                    let hi = usize::from((qh >> (3 * l)) & 7);
                    let grid = IQ1S_GRID[qs_l | (hi << 8)];
                    let dst = &mut dst_sb[l * 8..(l + 1) * 8];
                    for j in 0..8usize {
                        let g = ((grid >> (8 * j)) & 0xff) as u8 as i8;
                        dst[j] = dl * (f32::from(g) + delta);
                    }
                }
            }
        }
        20 => {
            let scale = half(bytes, 0);
            for (i, value) in output.iter_mut().enumerate() {
                let code = (bytes[2 + i % 16] >> (4 * (i / 16))) & 15;
                *value = scale * f32::from(KVALUES_IQ4NL[usize::from(code)]);
            }
        }
        23 => {
            const CODEBOOK: [i8; 16] = [
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
            ];
            let d = half(bytes, 0);
            let scales_h = u16::from_le_bytes([bytes[2], bytes[3]]);
            for ib in 0..8usize {
                let lo = (bytes[4 + ib / 2] >> (4 * (ib % 2))) & 0x0f;
                let hi = ((scales_h >> (2 * ib)) & 0x03) as u8;
                let ls = i32::from(lo | (hi << 4)) - 32;
                let dl = d * ls as f32;
                let qs = &bytes[8 + ib * 16..8 + (ib + 1) * 16];
                let dst = &mut output[ib * 32..(ib + 1) * 32];
                for j in 0..16usize {
                    let b = qs[j];
                    dst[j] = dl * f32::from(CODEBOOK[usize::from(b & 0x0f)]);
                    dst[16 + j] = dl * f32::from(CODEBOOK[usize::from(b >> 4)]);
                }
            }
        }
        39 => {
            const KVALUES_MXFP4: [i8; 16] = [
                0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
            ];
            let e = bytes[0];
            let bits: u32 = if e < 2 {
                0x0020_0000u32 << e
            } else {
                (u32::from(e) - 1) << 23
            };
            let scale = f32::from_bits(bits);
            for j in 0..16usize {
                let b = bytes[1 + j];
                output[j] = scale * f32::from(KVALUES_MXFP4[usize::from(b & 0x0f)]);
                output[16 + j] = scale * f32::from(KVALUES_MXFP4[usize::from(b >> 4)]);
            }
        }
        42 => {
            let scale = half(bytes, 0);
            for (i, value) in output.iter_mut().enumerate() {
                let quant = (bytes[2 + i / 4] >> (2 * (i % 4))) & 3;
                *value = scale * (i32::from(quant) - 1) as f32;
            }
        }
        _ => unreachable!("tensor type checked before decoding"),
    }
}

/// Appends each QTIP3 tensor's companion `[sigma, row signs, column signs]`
/// (little-endian f32) to its bytes and drops the companion entry.
fn fold_qtip3_companions(tensors: &mut HashMap<String, Tensor>) -> Result<()> {
    let names: Vec<String> = tensors
        .iter()
        .filter(|(_, t)| {
            matches!(
                t.storage,
                Storage::Packed { kind, .. } if qtip_symbol_bits(kind).is_some()
            )
        })
        .map(|(name, _)| name.clone())
        .collect();
    for name in names {
        let companion = tensors
            .remove(&format!("{name}{QTIP3_COMPANION}"))
            .ok_or_else(|| invalid(format!("{name}: missing QTIP3 companion vector")))?;
        let tensor = tensors.get_mut(&name).expect("listed above");
        let (cols, rows) = (tensor.dims[0], tensor.dims[1]);
        let Storage::F32(values) = companion.storage else {
            return Err(invalid(format!("{name}: QTIP3 companion must be F32")));
        };
        let sigma = values.first().copied().unwrap_or(0.0);
        if values.len() != 1 + rows + cols
            || !(sigma.is_finite() && sigma > 0.0)
            || values[1..].iter().any(|&v| v != 1.0 && v != -1.0)
        {
            return Err(invalid(format!("{name}: invalid QTIP3 companion vector")));
        }
        let Storage::Packed { bytes, .. } = &mut tensor.storage else {
            unreachable!("filtered on packed QTIP3");
        };
        // Exact capacity: device budgets count Vec capacity.
        bytes.reserve_exact(4 * values.len());
        bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    }
    if let Some(orphan) = tensors.keys().find(|n| n.ends_with(QTIP3_COMPANION)) {
        return Err(invalid(format!(
            "{orphan}: QTIP3 companion without its tensor"
        )));
    }
    Ok(())
}

/// A tensor's entry in a GGUF directory, with its absolute data range.
#[cfg(feature = "qtip-research")]
pub(crate) struct DirectoryEntry {
    pub name: String,
    pub dims: Vec<usize>,
    pub kind: u32,
    pub data: std::ops::Range<usize>,
}

/// The raw layout of a GGUF file, so a tool can rewrite its tensors and keep
/// the metadata bytes verbatim.
#[cfg(feature = "qtip-research")]
pub(crate) struct Directory {
    pub metadata_count: u64,
    /// Byte range of the metadata key-value section.
    pub metadata: std::ops::Range<usize>,
    pub alignment: usize,
    pub tensors: Vec<DirectoryEntry>,
}

#[cfg(feature = "qtip-research")]
impl Directory {
    pub fn read(bytes: &[u8]) -> Result<Self> {
        let mut reader = Reader::new(bytes);
        let (tensor_count, metadata) = reader.header()?;
        let metadata_count = u64::from_le_bytes(bytes[16..24].try_into().expect("header read"));
        let metadata_range = 24..reader.position;
        let alignment = match metadata.get("general.alignment") {
            Some(Value::Integer(value)) => *value as usize,
            _ => 32,
        };
        if !alignment.is_power_of_two() {
            return Err(invalid("alignment must be a positive power of two"));
        }
        let mut raw = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = reader.string()?;
            let rank = reader.integer(4)?;
            if !(1..=4).contains(&rank) {
                return Err(invalid(
                    "only 1D to 4D tensors are supported",
                ));
            }
            let dims = (0..rank)
                .map(|_| reader.count())
                .collect::<Result<Vec<_>>>()?;
            let kind = reader.integer(4)? as u32;
            let offset = reader.count()?;
            raw.push((name, dims, kind, offset));
        }
        let start = (reader.position + alignment - 1) & !(alignment - 1);
        let tensors = raw
            .into_iter()
            .map(|(name, dims, kind, offset)| {
                let (block, size, _) = layout(kind)?;
                let elements: usize = dims.iter().product();
                let begin = start + offset;
                let end = begin + elements / block * size;
                if end > bytes.len() {
                    return Err(invalid(format!("{name} extends beyond file")));
                }
                Ok(DirectoryEntry {
                    name,
                    dims,
                    kind,
                    data: begin..end,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            metadata_count,
            metadata: metadata_range,
            alignment,
            tensors,
        })
    }
}

/// Writes a GGUF v3 file with `original`'s metadata bytes and the given
/// tensors (name, dims, type, data) in order.
#[cfg(feature = "qtip-research")]
pub(crate) fn write_gguf(
    path: &Path,
    original: &[u8],
    directory: &Directory,
    tensors: &[(String, Vec<usize>, u32, &[u8])],
) -> Result<()> {
    use std::io::Write;
    let align = |n: usize| (n + directory.alignment - 1) & !(directory.alignment - 1);
    let mut header = b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend((tensors.len() as u64).to_le_bytes());
    header.extend(directory.metadata_count.to_le_bytes());
    header.extend(&original[directory.metadata.clone()]);
    let mut offset = 0usize;
    for (name, dims, kind, data) in tensors {
        let (block, size, _) = layout(*kind)?;
        if dims.iter().product::<usize>() / block * size != data.len() {
            return Err(invalid(format!(
                "{name}: data size does not match its shape"
            )));
        }
        header.extend((name.len() as u64).to_le_bytes());
        header.extend(name.as_bytes());
        header.extend((dims.len() as u32).to_le_bytes());
        dims.iter()
            .for_each(|&d| header.extend((d as u64).to_le_bytes()));
        header.extend(kind.to_le_bytes());
        header.extend((offset as u64).to_le_bytes());
        offset = align(offset + data.len());
    }
    header.resize(align(header.len()), 0);
    let mut file = std::io::BufWriter::new(
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?,
    );
    file.write_all(&header)?;
    for (_, _, _, data) in tensors {
        file.write_all(data)?;
        file.write_all(&vec![0u8; align(data.len()) - data.len()])?;
    }
    file.flush()?;
    Ok(())
}

struct ParsedTensorEntry {
    name: String,
    dims: Vec<usize>,
    elements: usize,
    kind: u32,
    offset: usize,
    length: usize,
    label: &'static str,
}

struct ParsedDirectory {
    metadata: HashMap<String, Value>,
    entries: Vec<ParsedTensorEntry>,
    start: usize,
    parameters: u64,
}

fn parse_directory(
    reader: &mut Reader<'_>,
    section_len: usize,
    expand: bool,
) -> Result<ParsedDirectory> {
    let (tensor_count, metadata) = reader.header()?;
    let alignment = match metadata.get("general.alignment") {
        Some(Value::Integer(value)) => {
            usize::try_from(*value).map_err(|_| invalid("alignment exceeds address space"))?
        }
        None => 32,
        _ => return Err(invalid("invalid alignment type")),
    };
    if !alignment.is_power_of_two() {
        return Err(invalid("alignment must be a positive power of two"));
    }
    let mut entries = Vec::with_capacity(tensor_count);
    let mut names = std::collections::HashSet::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = reader.string()?;
        if !names.insert(name.clone()) {
            return Err(invalid("duplicate tensor name"));
        }
        let rank = reader.integer(4)?;
        if !(1..=4).contains(&rank) {
            return Err(invalid(
                "only 1D to 4D tensors are supported",
            ));
        }
        let mut dims = Vec::with_capacity(rank as usize);
        let mut elements = 1usize;
        for _ in 0..rank {
            let dim = reader.count()?;
            if dim == 0 {
                return Err(invalid("zero tensor dimension"));
            }
            elements = elements
                .checked_mul(dim)
                .ok_or_else(|| invalid("tensor size overflow"))?;
            dims.push(dim);
        }
        let kind = reader.integer(4)? as u32;
        let offset = reader.count()?;
        let (block, size, label) = layout(kind)?;
        if dims[0] % block != 0 || offset % alignment != 0 {
            return Err(invalid("unaligned tensor or quantization block"));
        }
        if qtip_symbol_bits(kind).is_some()
            && (expand || dims.len() != 2 || dims[1] % 256 != 0 || !qtip3_allowed(&name))
        {
            return Err(invalid(format!(
                "{name}: QTIP needs a 256-aligned projection matrix and packed weights"
            )));
        }
        let length = (elements / block)
            .checked_mul(size)
            .ok_or_else(|| invalid("tensor size overflow"))?;
        entries.push(ParsedTensorEntry {
            name,
            dims,
            elements,
            kind,
            offset,
            length,
            label,
        });
    }
    let start = reader
        .position
        .checked_add(alignment - 1)
        .ok_or_else(|| invalid("alignment overflow"))?
        & !(alignment - 1);
    let mut ranges = Vec::with_capacity(entries.len());
    let mut parameters = 0u64;
    for entry in &entries {
        let begin = start
            .checked_add(entry.offset)
            .ok_or_else(|| invalid("tensor offset overflow"))?;
        let end = begin
            .checked_add(entry.length)
            .ok_or_else(|| invalid("tensor end overflow"))?;
        if end > section_len {
            return Err(invalid("tensor extends beyond file"));
        }
        ranges.push((begin, end));
        parameters = parameters
            .checked_add(entry.elements as u64)
            .ok_or_else(|| invalid("parameter count overflow"))?;
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err(invalid("overlapping tensor data"));
    }
    Ok(ParsedDirectory {
        metadata,
        entries,
        start,
        parameters,
    })
}

/// Detects standard `llama.cpp` split-GGUF naming (`<prefix>-00001-of-0000N.gguf`)
/// and returns all shard paths in order `1..=N` when `N > 1`.
fn split_gguf_paths(path: &Path, metadata: &HashMap<String, Value>) -> Option<Vec<std::path::PathBuf>> {
    let file_name = path.file_name()?.to_str()?;
    let stem = file_name.strip_suffix(".gguf")?;
    let (prefix_and_idx, total_str) = stem.rsplit_once("-of-")?;
    let (prefix, idx_str) = prefix_and_idx.rsplit_once('-')?;
    if idx_str.is_empty()
        || total_str.is_empty()
        || !idx_str.bytes().all(|b| b.is_ascii_digit())
        || !total_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let idx: usize = idx_str.parse().ok()?;
    let mut total: usize = total_str.parse().ok()?;
    if let Some(meta_count) = metadata.get("split.count").and_then(|v| match *v {
        Value::Integer(n) => usize::try_from(n).ok(),
        _ => None,
    }) {
        if meta_count > total {
            total = meta_count;
        }
    }
    if total <= 1 || idx == 0 || idx > total {
        return None;
    }
    let width = total_str.len();
    let parent = path.parent().unwrap_or_else(|| Path::new(""));
    let paths = (1..=total)
        .map(|i| parent.join(format!("{prefix}-{i:0width$}-of-{total:0width$}.gguf")))
        .collect();
    Some(paths)
}

impl Gguf {
    /// Whether any tensor is QTIP3 or QTIP2, which only the CUDA backend executes.
    pub fn has_qtip3(&self) -> bool {
        self.tensors.values().any(|t| {
            matches!(
                t.storage,
                Storage::Packed { kind, .. } if qtip_symbol_bits(kind).is_some()
            )
        })
    }

    pub fn open(path: &Path, expand: bool) -> Result<Self> {
        Self::open_inner(path, expand, false, false)
    }

    /// Opens a GGUF keeping `per_layer_token_embd.weight` as `Storage::DeferredPacked`
    /// for O(1) `pread` row gathers while loading regular trunk tensors into host memory.
    pub fn open_lazy_ple(path: &Path) -> Result<Self> {
        Self::open_inner(path, false, false, true)
    }

    /// Opens a GGUF or `.palito` `BaseGguf` keeping 2D/3D packed matrices as
    /// zero-RAM `Storage::DeferredPacked` file slices so GPU backends can stream
    /// them directly to VRAM through a bounded L3-resident staging buffer.
    #[cfg_attr(
        not(any(
            feature = "cuda",
            feature = "vulkan",
            all(feature = "metal", target_os = "macos")
        )),
        allow(dead_code)
    )]
    pub fn open_deferred(path: &Path) -> Result<Self> {
        Self::open_inner(path, false, true, true)
    }

    fn open_inner(
        path: &Path,
        expand: bool,
        mut defer_packed: bool,
        defer_ple: bool,
    ) -> Result<Self> {
        let is_plt1 = crate::plt1::is_plt1_file(path);
        let first_file_bytes = fs::metadata(path)?.len();
        let (base_offset, section_len_u64) = if is_plt1 {
            let (offset, size) = crate::plt1::base_gguf_range(path)?;
            let end = offset
                .checked_add(size)
                .ok_or_else(|| invalid("offset overflow"))?;
            if end > first_file_bytes {
                return Err(Error::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "truncated BaseGguf section",
                )));
            }
            (offset, size)
        } else {
            (0, first_file_bytes)
        };
        let section_len = usize::try_from(section_len_u64)
            .map_err(|_| invalid("count exceeds address space"))?;
        let first_dir = Self::read_prefix_range(path, base_offset, section_len_u64, |reader| {
            parse_directory(reader, section_len, expand)
        })?;

        // Multi-shard split GGUF (`<prefix>-00001-of-0000N.gguf`): if the caller passed
        // a non-primary shard, redirect to shard 1 so metadata comes from shard 1.
        let extra_shard_paths: Vec<std::path::PathBuf> = if !is_plt1 {
            if let Some(shard_paths) = split_gguf_paths(path, &first_dir.metadata) {
                if shard_paths[0] != path {
                    if !shard_paths[0].exists() {
                        return Err(invalid(format!(
                            "missing split GGUF shard: {}",
                            shard_paths[0].display()
                        )));
                    }
                    return Self::open_inner(&shard_paths[0], expand, defer_packed, defer_ple);
                }
                shard_paths.into_iter().skip(1).collect()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let mut total_file_bytes = first_file_bytes;
        let mut total_parameters = first_dir.parameters;
        let mut shards: Vec<(std::path::PathBuf, u64, usize, Vec<ParsedTensorEntry>)> =
            Vec::with_capacity(1 + extra_shard_paths.len());
        shards.push((
            path.to_path_buf(),
            base_offset,
            first_dir.start,
            first_dir.entries,
        ));

        for shard_path in extra_shard_paths {
            let shard_len_u64 = fs::metadata(&shard_path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    invalid(format!(
                        "missing split GGUF shard: {}",
                        shard_path.display()
                    ))
                } else {
                    Error::Io(e)
                }
            })?.len();
            let shard_len = usize::try_from(shard_len_u64)
                .map_err(|_| invalid("count exceeds address space"))?;
            let shard_dir = Self::read_prefix_range(&shard_path, 0, shard_len_u64, |reader| {
                parse_directory(reader, shard_len, expand)
            })?;
            total_file_bytes = total_file_bytes.saturating_add(shard_len_u64);
            total_parameters = total_parameters.saturating_add(shard_dir.parameters);
            shards.push((shard_path, 0, shard_dir.start, shard_dir.entries));
        }

        if defer_packed
            && shards.iter().any(|(_, _, _, entries)| {
                entries.iter().any(|e| {
                    qtip_symbol_bits(e.kind).is_some() || e.name.ends_with(QTIP3_COMPANION)
                })
            })
        {
            defer_packed = false;
        }

        let total_entries: usize = shards.iter().map(|(_, _, _, e)| e.len()).sum();
        let mut decode_buf: Vec<u8> = Vec::new();
        let mut tensors = HashMap::with_capacity(total_entries);
        let mut tensor_types = Vec::with_capacity(total_entries);
        let mut data_locations = HashMap::with_capacity(total_entries);

        for (shard_path, shard_base_offset, shard_start, entries) in shards {
            Self::load_shard_entries(
                &shard_path,
                shard_base_offset,
                shard_start,
                entries,
                expand,
                defer_packed,
                defer_ple,
                &mut decode_buf,
                &mut tensors,
                &mut tensor_types,
                &mut data_locations,
            )?;
        }
        drop(decode_buf);
        fold_qtip3_companions(&mut tensors)?;
        tensor_types.sort();
        tensor_types.dedup();
        Ok(Self {
            metadata: first_dir.metadata,
            tensors,
            tensor_types,
            file_bytes: total_file_bytes,
            parameters: total_parameters,
            data_locations,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_shard_entries(
        path: &Path,
        base_offset: u64,
        dir_start: usize,
        entries: Vec<ParsedTensorEntry>,
        expand: bool,
        defer_packed: bool,
        defer_ple: bool,
        decode_buf: &mut Vec<u8>,
        tensors: &mut HashMap<String, Tensor>,
        tensor_types: &mut Vec<String>,
        data_locations: &mut HashMap<String, (usize, u32)>,
    ) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        if entries.is_empty() {
            return Ok(());
        }
        let mut file = fs::File::open(path)?;
        let shared_file = if defer_packed || defer_ple {
            Some(std::sync::Arc::new(std::sync::Mutex::new(fs::File::open(
                path,
            )?)))
        } else {
            None
        };

        for entry in entries {
            let ParsedTensorEntry {
                name,
                dims,
                elements,
                kind,
                offset,
                length,
                label,
            } = entry;
            if tensors.contains_key(&name) {
                return Err(invalid(format!("duplicate tensor {name}")));
            }
            data_locations.insert(name.clone(), (dir_start + offset, kind));
            let abs_offset = base_offset + (dir_start + offset) as u64;
            let (block, size, _) = layout(kind)?;

            let storage = if expand || kind == 0 || dims.len() == 1 {
                let mut values = Vec::new();
                values.reserve_exact(elements);
                values.resize(elements, 0.0f32);
                file.seek(SeekFrom::Start(abs_offset))?;
                if kind == 0 {
                    #[cfg(target_endian = "little")]
                    {
                        // SAFETY: f32 has size 4, no invalid bit patterns, and `values` holds
                        // `elements` initialized f32s (`length == elements * 4`).
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), length)
                        };
                        file.read_exact(dst)?;
                    }
                    #[cfg(target_endian = "big")]
                    {
                        let blocks_per_chunk = ((1usize << 20) / 4).max(1);
                        let needed = blocks_per_chunk.min(elements) * 4;
                        if decode_buf.len() < needed {
                            decode_buf.resize(needed, 0u8);
                        }
                        for out_chunk in values.chunks_mut(blocks_per_chunk) {
                            let buf_slice = &mut decode_buf[..out_chunk.len() * 4];
                            file.read_exact(buf_slice)?;
                            for (inp, out) in buf_slice.chunks_exact(4).zip(out_chunk.iter_mut()) {
                                *out = f32::from_le_bytes(inp.try_into().unwrap());
                            }
                        }
                    }
                } else {
                    let blocks_per_chunk = ((1usize << 20) / size).max(1);
                    let total_blocks = elements / block;
                    let needed = blocks_per_chunk.min(total_blocks) * size;
                    if decode_buf.len() < needed {
                        decode_buf.resize(needed, 0u8);
                    }
                    for out_chunk in values.chunks_mut(blocks_per_chunk * block) {
                        let chunk_blocks = out_chunk.len() / block;
                        let buf_slice = &mut decode_buf[..chunk_blocks * size];
                        file.read_exact(buf_slice)?;
                        for (inp, out) in buf_slice
                            .chunks_exact(size)
                            .zip(out_chunk.chunks_exact_mut(block))
                        {
                            decode(kind, inp, out);
                        }
                    }
                }
                if values.iter().any(|value| !value.is_finite()) {
                    return Err(invalid(format!("non-finite weights in {name}")));
                }
                Storage::F32(values)
            } else if let Some(shared) = shared_file
                .as_ref()
                .filter(|_| defer_packed || (defer_ple && name == "per_layer_token_embd.weight"))
            {
                Storage::DeferredPacked {
                    file: std::sync::Arc::clone(shared),
                    kind,
                    offset: abs_offset,
                    length,
                    name: name.clone(),
                }
            } else {
                let mut packed = Vec::new();
                packed.reserve_exact(length);
                packed.resize(length, 0u8);
                file.seek(SeekFrom::Start(abs_offset))?;
                file.read_exact(&mut packed)?;
                if !all_finite_packed(kind, &packed, size) {
                    return Err(invalid(format!("non-finite weights in {name}")));
                }
                Storage::Packed {
                    kind,
                    bytes: packed,
                }
            };

            tensor_types.push(label.to_owned());
            tensors.insert(
                name,
                Tensor {
                    dims,
                    storage,
                    accelerated: crate::kernels::avx2_available(),
                    int8_kernels: false,
                    block_elements: if kind == 0 { elements } else { block },
                },
            );
        }
        Ok(())
    }

    /// Parses only the GGUF directory without reading tensor weights and returns
    /// each tensor's absolute file offset, byte length, GGUF type, and dimensions.
    #[allow(dead_code)]
    pub(crate) fn read_vault_locations(path: &Path) -> Result<HashMap<String, VaultTensorLoc>> {
        let total_file_bytes = fs::metadata(path)?.len();
        let (base_offset, section_len_u64) = if crate::plt1::is_plt1_file(path) {
            let (offset, size) = crate::plt1::base_gguf_range(path)?;
            let end = offset
                .checked_add(size)
                .ok_or_else(|| invalid("offset overflow"))?;
            if end > total_file_bytes {
                return Err(Error::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "truncated BaseGguf section",
                )));
            }
            (offset, size)
        } else {
            (0, total_file_bytes)
        };
        let section_len = usize::try_from(section_len_u64)
            .map_err(|_| invalid("count exceeds address space"))?;
        let dir = Self::read_prefix_range(path, base_offset, section_len_u64, |reader| {
            parse_directory(reader, section_len, false)
        })?;

        let mut locations = HashMap::with_capacity(dir.entries.len());
        for entry in dir.entries {
            let rel_offset = dir
                .start
                .checked_add(entry.offset)
                .ok_or_else(|| invalid("tensor offset overflow"))?;
            let file_offset = base_offset
                .checked_add(rel_offset as u64)
                .ok_or_else(|| invalid("tensor file offset overflow"))?;
            locations.insert(
                entry.name,
                VaultTensorLoc {
                    file_offset,
                    byte_len: entry.length,
                    kind: entry.kind,
                    dims: entry.dims,
                },
            );
        }
        Ok(locations)
    }

    /// Header metadata only: reads a growing file prefix (16 MiB first) instead of
    /// the whole model, retrying with more bytes while the header is truncated.
    pub fn read_metadata(path: &Path) -> Result<HashMap<String, Value>> {
        Self::read_prefix(path, |reader| Ok(reader.header()?.1))
    }

    /// Scalar header metadata only (skips all GGUF array values such as 150K+ vocab
    /// tokens and 280K+ BPE merge strings without allocating).
    pub fn read_scalar_metadata(path: &Path) -> Result<HashMap<String, Value>> {
        Self::read_prefix(path, |reader| {
            Ok(reader.header_filtered(|_, kind| kind != 9)?.1)
        })
    }

    /// Header metadata excluding the named keys (skips their bytes without allocating).
    pub fn read_metadata_excluding(
        path: &Path,
        excluded: &[&str],
    ) -> Result<HashMap<String, Value>> {
        Self::read_prefix(path, |reader| {
            Ok(reader
                .header_filtered(|key, _| !excluded.contains(&key))?
                .1)
        })
    }

    /// Header metadata and tensor names, without reading tensor data.
    pub fn read_layout(path: &Path) -> Result<(HashMap<String, Value>, Vec<String>)> {
        Self::read_layout_filtered(path, |_, _| true)
    }

    fn read_layout_filtered(
        path: &Path,
        keep: impl Fn(&str, u64) -> bool,
    ) -> Result<(HashMap<String, Value>, Vec<String>)> {
        let read_shard_names = |reader: &mut Reader<'_>, tensor_count: usize| -> Result<Vec<String>> {
            let mut names = Vec::with_capacity(tensor_count);
            for _ in 0..tensor_count {
                names.push(reader.string()?);
                let rank = reader.integer(4)?;
                if !(1..=4).contains(&rank) {
                    return Err(invalid(
                        "only 1D to 4D tensors are supported",
                    ));
                }
                for _ in 0..rank {
                    reader.count()?;
                }
                reader.integer(4)?;
                reader.count()?;
            }
            Ok(names)
        };

        let (metadata, mut names) = Self::read_prefix(path, |reader| {
            let (tensor_count, metadata) = reader.header_filtered(|k, kind| keep(k, kind))?;
            let names = read_shard_names(reader, tensor_count)?;
            Ok((metadata, names))
        })?;

        if !crate::plt1::is_plt1_file(path) {
            if let Some(shard_paths) = split_gguf_paths(path, &metadata) {
                if shard_paths[0] != path {
                    if !shard_paths[0].exists() {
                        return Err(invalid(format!(
                            "missing split GGUF shard: {}",
                            shard_paths[0].display()
                        )));
                    }
                    return Self::read_layout_filtered(&shard_paths[0], keep);
                }
                for shard_path in shard_paths.into_iter().skip(1) {
                    if !shard_path.exists() {
                        return Err(invalid(format!(
                            "missing split GGUF shard: {}",
                            shard_path.display()
                        )));
                    }
                    let shard_names = Self::read_prefix(&shard_path, |reader| {
                        let (tensor_count, _) = reader.header_filtered(|_, _| false)?;
                        read_shard_names(reader, tensor_count)
                    })?;
                    names.extend(shard_names);
                }
            }
        }

        Ok((metadata, names))
    }

    fn read_prefix<T>(
        path: &Path,
        read: impl Fn(&mut Reader<'_>) -> Result<T>,
    ) -> Result<T> {
        let (base_offset, length) = if crate::plt1::is_plt1_file(path) {
            crate::plt1::base_gguf_range(path)?
        } else {
            (0, fs::metadata(path)?.len())
        };
        Self::read_prefix_range(path, base_offset, length, read)
    }

    fn read_prefix_range<T>(
        path: &Path,
        base_offset: u64,
        length: u64,
        read: impl Fn(&mut Reader<'_>) -> Result<T>,
    ) -> Result<T> {
        use std::io::{Read, Seek, SeekFrom};
        let total_len = usize::try_from(length).unwrap_or(usize::MAX);
        let mut size: u64 = 16 << 20;
        loop {
            let take = size.min(length);
            let mut bytes = Vec::with_capacity(take as usize);
            let mut file = fs::File::open(path)?;
            if base_offset > 0 {
                file.seek(SeekFrom::Start(base_offset))?;
            }
            file.take(take).read_to_end(&mut bytes)?;
            let mut reader = Reader {
                bytes: &bytes,
                position: 0,
                total_len: if take == length {
                    bytes.len()
                } else {
                    total_len
                },
            };
            match read(&mut reader) {
                Err(Error::Invalid(message)) if message.contains("truncated") && take < length => {
                    size = size.saturating_mul(4);
                }
                result => return result,
            }
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn parse(bytes: &[u8], expand: bool) -> Result<Self> {
        let mut reader = Reader::new(bytes);
        let dir = parse_directory(&mut reader, bytes.len(), expand)?;
        let mut tensors = HashMap::with_capacity(dir.entries.len());
        let mut tensor_types = Vec::with_capacity(dir.entries.len());
        let mut data_locations = HashMap::with_capacity(dir.entries.len());
        for entry in dir.entries {
            let ParsedTensorEntry {
                name,
                dims,
                elements,
                kind,
                offset,
                length,
                label,
            } = entry;
            data_locations.insert(name.clone(), (dir.start + offset, kind));
            let (block, size, _) = layout(kind)?;
            let input = &bytes[dir.start + offset..dir.start + offset + length];
            let storage = if expand || kind == 0 || dims.len() == 1 {
                let mut values = vec![0.0; elements];
                for (input, output) in input.chunks_exact(size).zip(values.chunks_exact_mut(block))
                {
                    decode(kind, input, output);
                }
                if values.iter().any(|value| !value.is_finite()) {
                    return Err(invalid(format!("non-finite weights in {name}")));
                }
                Storage::F32(values)
            } else {
                if !all_finite_packed(kind, input, size) {
                    return Err(invalid(format!("non-finite weights in {name}")));
                }
                Storage::Packed {
                    kind,
                    bytes: input.to_vec(),
                }
            };
            tensor_types.push(label.to_owned());
            tensors.insert(
                name,
                Tensor {
                    dims,
                    storage,
                    accelerated: crate::kernels::avx2_available(),
                    int8_kernels: false,
                    block_elements: if kind == 0 { elements } else { block },
                },
            );
        }
        fold_qtip3_companions(&mut tensors)?;
        tensor_types.sort();
        tensor_types.dedup();
        Ok(Self {
            metadata: dir.metadata,
            tensors,
            tensor_types,
            file_bytes: bytes.len() as u64,
            parameters: dir.parameters,
            data_locations,
        })
    }

    pub fn integer(&self, key: &str) -> Result<usize> {
        match self.metadata.get(key) {
            Some(Value::Integer(value)) => {
                usize::try_from(*value).map_err(|_| invalid(format!("{key} exceeds address space")))
            }
            _ => Err(invalid(format!("missing integer {key}"))),
        }
    }

    pub fn float(&self, key: &str) -> Result<f32> {
        match self.metadata.get(key) {
            Some(Value::Float(value)) if value.is_finite() && *value > 0.0 => Ok(*value),
            _ => Err(invalid(format!("missing positive float {key}"))),
        }
    }

    pub fn text(&self, key: &str) -> Result<&str> {
        match self.metadata.get(key) {
            Some(Value::Text(value)) => Ok(value),
            _ => Err(invalid(format!("missing text {key}"))),
        }
    }

    pub fn tensor(&mut self, name: &str, dims: &[usize]) -> Result<Tensor> {
        let tensor = self
            .tensors
            .remove(name)
            .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
        if tensor.dims != dims {
            return Err(invalid(format!(
                "{name}: expected shape {dims:?}, got {:?}",
                tensor.dims
            )));
        }
        Ok(tensor)
    }

    pub fn tensor_optional(&mut self, name: &str, dims: &[usize]) -> Result<Option<Tensor>> {
        if !self.tensors.contains_key(name) {
            return Ok(None);
        }
        self.tensor(name, dims).map(Some)
    }

    pub fn has_vision_encoder(path: &Path) -> bool {
        let Ok((meta, names)) = Self::read_layout_filtered(path, |_, kind| kind != 9) else {
            return false;
        };
        let has_proj_type = meta.contains_key("clip.projector_type")
            || meta.contains_key("clip.vision.projector_type");
        let has_patch = names.iter().any(|n| n == "v.patch_embd.weight");
        has_proj_type && has_patch
    }
}

pub(crate) const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub(crate) const KMASK_IQ2XS: [u8; 8] = [
    1, 2, 4, 8, 16, 32, 64, 128,
];

pub(crate) const KSIGNS_IQ2XS: [u8; 128] = [
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
];

pub(crate) const IQ2XXS_GRID: [u64; 256] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
];

pub(crate) const IQ1S_GRID: [u64; 2048] = [
    0xffffffffffffffff, 0xffffffffffffff01, 0xffffffffffff0000, 0xffffffffffff01ff,
    0xffffffffffff0101, 0xffffffffff00ff00, 0xffffffffff000000, 0xffffffffff01ffff,
    0xffffffffff01ff01, 0xffffffffff0101ff, 0xffffffffff010101, 0xffffffff00ff0000,
    0xffffffff0000ff00, 0xffffffff000000ff, 0xffffffff00000001, 0xffffffff00010000,
    0xffffffff01ffffff, 0xffffffff01ffff01, 0xffffffff01ff01ff, 0xffffffff01ff0101,
    0xffffffff01000000, 0xffffffff0101ffff, 0xffffffff0101ff01, 0xffffffff010101ff,
    0xffffffff01010101, 0xffffff00ffff00ff, 0xffffff00ffff0000, 0xffffff00ff00ff00,
    0xffffff00ff0000ff, 0xffffff00ff000001, 0xffffff00ff000100, 0xffffff00ff000101,
    0xffffff00ff010000, 0xffffff0000ffff00, 0xffffff0000ff0001, 0xffffff0000ff0100,
    0xffffff000000ff01, 0xffffff0000000000, 0xffffff0000000101, 0xffffff000001ff00,
    0xffffff00000100ff, 0xffffff0000010001, 0xffffff00000101ff, 0xffffff0001ff0000,
    0xffffff000100ff00, 0xffffff00010000ff, 0xffffff0001000001, 0xffffff0001010000,
    0xffffff01ffffffff, 0xffffff01ffffff01, 0xffffff01ffff01ff, 0xffffff01ffff0101,
    0xffffff01ff000000, 0xffffff01ff01ffff, 0xffffff01ff01ff01, 0xffffff01ff0101ff,
    0xffffff01ff010101, 0xffffff0100ff0000, 0xffffff010000ff00, 0xffffff0100000100,
    0xffffff01000100ff, 0xffffff0100010100, 0xffffff0101ffffff, 0xffffff0101ffff01,
    0xffffff0101ff01ff, 0xffffff0101ff0101, 0xffffff010100ff00, 0xffffff0101000000,
    0xffffff0101000100, 0xffffff010101ffff, 0xffffff010101ff01, 0xffffff01010101ff,
    0xffffff0101010101, 0xffff00ffff00ff00, 0xffff00ffff0000ff, 0xffff00ffff000001,
    0xffff00ffff010000, 0xffff00ff00ffff00, 0xffff00ff00ff0100, 0xffff00ff00000000,
    0xffff00ff00000101, 0xffff00ff000100ff, 0xffff00ff00010000, 0xffff00ff0100ff00,
    0xffff00ff01000100, 0xffff00ff01010000, 0xffff0000ffffff00, 0xffff0000ffff00ff,
    0xffff0000ffff0000, 0xffff0000ffff0001, 0xffff0000ff000000, 0xffff0000ff0001ff,
    0xffff0000ff000101, 0xffff0000ff010100, 0xffff000000ffffff, 0xffff000000ff0000,
    0xffff000000ff0101, 0xffff00000000ffff, 0xffff00000000ff00, 0xffff0000000000ff,
    0xffff000000000000, 0xffff000000000001, 0xffff000000000100, 0xffff00000001ffff,
    0xffff00000001ff01, 0xffff000000010000, 0xffff0000000101ff, 0xffff000000010101,
    0xffff000001ffff00, 0xffff00000100ff00, 0xffff000001000000, 0xffff0000010001ff,
    0xffff000001000101, 0xffff00000101ff00, 0xffff0000010100ff, 0xffff000001010000,
    0xffff000001010001, 0xffff000001010100, 0xffff0001ff0000ff, 0xffff0001ff000100,
    0xffff000100ffff00, 0xffff000100ff00ff, 0xffff00010000ffff, 0xffff00010000ff01,
    0xffff000100000000, 0xffff0001000001ff, 0xffff00010001ffff, 0xffff00010001ff00,
    0xffff000100010001, 0xffff000100010100, 0xffff000101ff0000, 0xffff00010100ff00,
    0xffff0001010000ff, 0xffff000101000100, 0xffff01ffffffffff, 0xffff01ffffffff01,
    0xffff01ffffff01ff, 0xffff01ffffff0101, 0xffff01ffff000000, 0xffff01ffff01ffff,
    0xffff01ffff01ff01, 0xffff01ffff0101ff, 0xffff01ffff010101, 0xffff01ff00ff0000,
    0xffff01ff0000ff00, 0xffff01ff00000001, 0xffff01ff00010000, 0xffff01ff01ffffff,
    0xffff01ff01ffff01, 0xffff01ff01ff01ff, 0xffff01ff01ff0101, 0xffff01ff01000000,
    0xffff01ff0101ffff, 0xffff01ff0101ff01, 0xffff01ff010101ff, 0xffff01ff01010101,
    0xffff0100ffff0000, 0xffff0100ff00ff00, 0xffff0100ff0000ff, 0xffff0100ff000100,
    0xffff0100ff0100ff, 0xffff0100ff010000, 0xffff010000ffff00, 0xffff01000000ffff,
    0xffff01000000ff00, 0xffff010000000000, 0xffff01000001ff00, 0xffff0100000100ff,
    0xffff010000010100, 0xffff01000100ff00, 0xffff0100010000ff, 0xffff010001000001,
    0xffff010001000100, 0xffff010001010000, 0xffff0101ffffffff, 0xffff0101ffffff01,
    0xffff0101ffff01ff, 0xffff0101ffff0101, 0xffff0101ff000000, 0xffff0101ff01ffff,
    0xffff0101ff01ff01, 0xffff0101ff0101ff, 0xffff0101ff010101, 0xffff010100ff0000,
    0xffff01010000ff00, 0xffff010100000100, 0xffff01010001ff00, 0xffff010100010000,
    0xffff010101ffffff, 0xffff010101ffff01, 0xffff010101ff0000, 0xffff010101ff01ff,
    0xffff010101ff0101, 0xffff010101000000, 0xffff01010101ffff, 0xffff01010101ff01,
    0xffff0101010101ff, 0xffff010101010101, 0xff00ffffff00ffff, 0xff00ffffff00ff00,
    0xff00ffffff0000ff, 0xff00ffffff000100, 0xff00ffffff0100ff, 0xff00ffffff010000,
    0xff00ffff00ffff00, 0xff00ffff00ff00ff, 0xff00ffff0000ffff, 0xff00ffff00000000,
    0xff00ffff000001ff, 0xff00ffff0001ff00, 0xff00ffff000100ff, 0xff00ffff00010000,
    0xff00ffff00010100, 0xff00ffff0100ff00, 0xff00ffff010000ff, 0xff00ffff01000001,
    0xff00ffff0101ff00, 0xff00ffff01010000, 0xff00ff00ffffff00, 0xff00ff00ffff00ff,
    0xff00ff00ffff0001, 0xff00ff00ffff0100, 0xff00ff00ff00ffff, 0xff00ff00ff00ff01,
    0xff00ff00ff000000, 0xff00ff00ff0001ff, 0xff00ff00ff01ff00, 0xff00ff00ff0100ff,
    0xff00ff00ff010100, 0xff00ff0000ff0000, 0xff00ff0000ff0101, 0xff00ff000000ffff,
    0xff00ff000000ff00, 0xff00ff000000ff01, 0xff00ff00000000ff, 0xff00ff0000000000,
    0xff00ff0000000001, 0xff00ff0000000100, 0xff00ff000001ffff, 0xff00ff0000010000,
    0xff00ff0001ff00ff, 0xff00ff000100ff01, 0xff00ff0001000000, 0xff00ff000101ff00,
    0xff00ff00010100ff, 0xff00ff01ff00ff00, 0xff00ff01ff0000ff, 0xff00ff01ff000001,
    0xff00ff01ff010000, 0xff00ff0100ffffff, 0xff00ff0100ff0001, 0xff00ff0100ff0100,
    0xff00ff010000ff01, 0xff00ff0100000000, 0xff00ff01000001ff, 0xff00ff0100000101,
    0xff00ff01000100ff, 0xff00ff0100010001, 0xff00ff0101ff0000, 0xff00ff010100ff00,
    0xff00ff01010000ff, 0xff00ff0101000001, 0xff00ff0101010000, 0xff0000ffffffff00,
    0xff0000ffffff0001, 0xff0000ffffff0100, 0xff0000ffff0000ff, 0xff0000ffff000000,
    0xff0000ffff0001ff, 0xff0000ffff000100, 0xff0000ffff01ff00, 0xff0000ffff010001,
    0xff0000ff00ffff00, 0xff0000ff00ff0000, 0xff0000ff00ff0001, 0xff0000ff00ff01ff,
    0xff0000ff00ff0101, 0xff0000ff0000ff00, 0xff0000ff000000ff, 0xff0000ff00000000,
    0xff0000ff00000001, 0xff0000ff00000100, 0xff0000ff0001ff01, 0xff0000ff00010000,
    0xff0000ff000101ff, 0xff0000ff01ff00ff, 0xff0000ff01ff0100, 0xff0000ff0100ffff,
    0xff0000ff010000ff, 0xff0000ff01000000, 0xff0000ff010001ff, 0xff0000ff01000100,
    0xff0000ff01000101, 0xff0000ff0101ff00, 0xff0000ff010100ff, 0xff0000ff01010000,
    0xff0000ff01010100, 0xff000000ffffff01, 0xff000000ffff0000, 0xff000000ffff0101,
    0xff000000ff00ff00, 0xff000000ff0000ff, 0xff000000ff000000, 0xff000000ff000001,
    0xff000000ff000100, 0xff000000ff01ffff, 0xff000000ff01ff01, 0xff000000ff010000,
    0xff000000ff0101ff, 0xff000000ff010101, 0xff00000000ffff00, 0xff00000000ff00ff,
    0xff00000000ff0000, 0xff00000000ff0001, 0xff0000000000ff00, 0xff0000000000ff01,
    0xff000000000000ff, 0xff00000000000000, 0xff00000000000001, 0xff00000000000100,
    0xff00000000000101, 0xff0000000001ff00, 0xff000000000100ff, 0xff00000000010000,
    0xff00000000010001, 0xff00000000010100, 0xff00000001ffffff, 0xff00000001ffff01,
    0xff00000001ff00ff, 0xff00000001ff0000, 0xff00000001ff01ff, 0xff00000001ff0101,
    0xff0000000100ffff, 0xff0000000100ff00, 0xff000000010000ff, 0xff00000001000000,
    0xff00000001000001, 0xff00000001000100, 0xff00000001000101, 0xff0000000101ffff,
    0xff0000000101ff01, 0xff00000001010000, 0xff000001ffffff00, 0xff000001ffff00ff,
    0xff000001ffff0000, 0xff000001ffff0001, 0xff000001ff000000, 0xff000001ff000001,
    0xff000001ff0001ff, 0xff000001ff000101, 0xff000001ff01ff00, 0xff000001ff010001,
    0xff00000100ffffff, 0xff00000100ffff01, 0xff00000100ff00ff, 0xff00000100ff0000,
    0xff00000100ff01ff, 0xff00000100ff0101, 0xff0000010000ff00, 0xff00000100000000,
    0xff00000100000001, 0xff000001000001ff, 0xff00000100000100, 0xff0000010001ff00,
    0xff000001000100ff, 0xff00000100010000, 0xff000001000101ff, 0xff00000100010100,
    0xff00000100010101, 0xff00000101ff0001, 0xff00000101ff0101, 0xff0000010100ff01,
    0xff00000101000000, 0xff000001010100ff, 0xff00000101010100, 0xff0001ffff00ff00,
    0xff0001ffff000001, 0xff0001ffff010000, 0xff0001ff00ffff00, 0xff0001ff00ff00ff,
    0xff0001ff00ff0001, 0xff0001ff00ff0100, 0xff0001ff0000ffff, 0xff0001ff00000000,
    0xff0001ff000001ff, 0xff0001ff00000101, 0xff0001ff0001ffff, 0xff0001ff0001ff00,
    0xff0001ff000100ff, 0xff0001ff00010001, 0xff0001ff00010100, 0xff0001ff01ff0000,
    0xff0001ff0100ff00, 0xff0001ff010000ff, 0xff0001ff01010000, 0xff000100ff00ffff,
    0xff000100ff00ff01, 0xff000100ff000000, 0xff000100ff000101, 0xff000100ff01ff00,
    0xff000100ff010000, 0xff00010000ffff01, 0xff00010000ff00ff, 0xff00010000ff0000,
    0xff00010000ff01ff, 0xff0001000000ff00, 0xff000100000000ff, 0xff00010000000000,
    0xff00010000000001, 0xff00010000000100, 0xff00010000000101, 0xff0001000001ffff,
    0xff00010000010000, 0xff00010000010101, 0xff00010001ff0100, 0xff0001000100ff00,
    0xff0001000100ff01, 0xff00010001000000, 0xff000100010001ff, 0xff0001000101ff00,
    0xff00010001010001, 0xff00010001010100, 0xff000101ffff0100, 0xff000101ff000001,
    0xff000101ff0100ff, 0xff000101ff010001, 0xff00010100ff00ff, 0xff00010100ff0001,
    0xff00010100ff0100, 0xff0001010000ffff, 0xff0001010000ff01, 0xff00010100000000,
    0xff000101000001ff, 0xff0001010001ff00, 0xff00010100010001, 0xff00010100010100,
    0xff00010101ff0000, 0xff0001010100ff00, 0xff00010101000001, 0xff00010101000101,
    0xff01ffffffffffff, 0xff01ffffffffff01, 0xff01ffffffff01ff, 0xff01ffffffff0101,
    0xff01ffffff000000, 0xff01ffffff01ffff, 0xff01ffffff01ff01, 0xff01ffffff010000,
    0xff01ffffff0101ff, 0xff01ffffff010101, 0xff01ffff00ff0000, 0xff01ffff0000ff00,
    0xff01ffff00000100, 0xff01ffff0001ff00, 0xff01ffff00010000, 0xff01ffff01ffffff,
    0xff01ffff01ffff01, 0xff01ffff01ff01ff, 0xff01ffff01ff0101, 0xff01ffff01000000,
    0xff01ffff0101ffff, 0xff01ffff0101ff01, 0xff01ffff01010000, 0xff01ffff010101ff,
    0xff01ffff01010101, 0xff01ff00ffff0000, 0xff01ff00ff00ff00, 0xff01ff00ff0000ff,
    0xff01ff00ff000100, 0xff01ff00ff010000, 0xff01ff0000ffff01, 0xff01ff0000ff00ff,
    0xff01ff0000ff0100, 0xff01ff0000000000, 0xff01ff00000001ff, 0xff01ff0000000101,
    0xff01ff000001ff00, 0xff01ff00000100ff, 0xff01ff0000010000, 0xff01ff0000010001,
    0xff01ff0001ff0000, 0xff01ff000100ffff, 0xff01ff0001000001, 0xff01ff0001000100,
    0xff01ff0001010000, 0xff01ff01ffffff00, 0xff01ff01ffff01ff, 0xff01ff01ffff0101,
    0xff01ff01ff00ff00, 0xff01ff01ff000000, 0xff01ff01ff01ffff, 0xff01ff01ff01ff01,
    0xff01ff01ff0101ff, 0xff01ff01ff010101, 0xff01ff0100ff0000, 0xff01ff010000ff00,
    0xff01ff0100000001, 0xff01ff0100000100, 0xff01ff0100010000, 0xff01ff0101ffff00,
    0xff01ff0101ff01ff, 0xff01ff0101ff0101, 0xff01ff010100ff00, 0xff01ff0101000000,
    0xff01ff010101ffff, 0xff01ff010101ff01, 0xff01ff01010101ff, 0xff01ff0101010101,
    0xff0100ffffff0000, 0xff0100ffff0000ff, 0xff0100ffff000001, 0xff0100ffff000100,
    0xff0100ffff010000, 0xff0100ff00ff00ff, 0xff0100ff00ff0000, 0xff0100ff00ff0001,
    0xff0100ff00ff0100, 0xff0100ff0000ff01, 0xff0100ff00000000, 0xff0100ff000001ff,
    0xff0100ff00000101, 0xff0100ff00010001, 0xff0100ff01ff0000, 0xff0100ff0100ff00,
    0xff0100ff010000ff, 0xff0100ff01000100, 0xff0100ff0101ff00, 0xff0100ff01010000,
    0xff010000ffff0100, 0xff010000ff000000, 0xff010000ff01ff00, 0xff010000ff010100,
    0xff01000000ffffff, 0xff01000000ff0000, 0xff01000000ff01ff, 0xff0100000000ff00,
    0xff010000000000ff, 0xff01000000000000, 0xff01000000000100, 0xff0100000001ff01,
    0xff01000000010000, 0xff010000000101ff, 0xff01000001ff0100, 0xff0100000100ffff,
    0xff010000010000ff, 0xff01000001000000, 0xff010000010001ff, 0xff01000001000101,
    0xff0100000101ff00, 0xff010000010100ff, 0xff01000001010001, 0xff01000001010100,
    0xff010001ffff0000, 0xff010001ff00ffff, 0xff010001ff00ff01, 0xff010001ff000100,
    0xff010001ff010000, 0xff01000100ffff00, 0xff01000100ff0100, 0xff01000100000000,
    0xff0100010001ffff, 0xff0100010001ff00, 0xff01000100010100, 0xff01000101ff00ff,
    0xff01000101ff0001, 0xff0100010100ffff, 0xff01000101000101, 0xff0101ffffffffff,
    0xff0101ffffffff01, 0xff0101ffffff01ff, 0xff0101ffffff0101, 0xff0101ffff000000,
    0xff0101ffff01ffff, 0xff0101ffff01ff01, 0xff0101ffff0101ff, 0xff0101ffff010101,
    0xff0101ff00ff0000, 0xff0101ff0000ff00, 0xff0101ff000000ff, 0xff0101ff00010000,
    0xff0101ff01ffffff, 0xff0101ff01ffff01, 0xff0101ff01ff01ff, 0xff0101ff01ff0101,
    0xff0101ff0101ffff, 0xff0101ff0101ff01, 0xff0101ff010101ff, 0xff0101ff01010101,
    0xff010100ffff0100, 0xff010100ff00ff00, 0xff010100ff0000ff, 0xff010100ff000100,
    0xff010100ff010000, 0xff01010000ff0001, 0xff01010000ff0100, 0xff0101000000ff01,
    0xff01010000000000, 0xff0101000001ff00, 0xff010100000100ff, 0xff01010000010001,
    0xff01010000010100, 0xff01010001ff0000, 0xff0101000100ffff, 0xff01010001000001,
    0xff01010001000100, 0xff010100010100ff, 0xff01010001010000, 0xff010101ffffffff,
    0xff010101ffffff01, 0xff010101ffff01ff, 0xff010101ffff0101, 0xff010101ff01ffff,
    0xff010101ff01ff01, 0xff010101ff0101ff, 0xff010101ff010101, 0xff01010100ff0000,
    0xff0101010000ff00, 0xff01010100000001, 0xff01010100000100, 0xff01010100010000,
    0xff01010101ffffff, 0xff01010101ffff01, 0xff01010101ff01ff, 0xff01010101ff0101,
    0xff01010101000000, 0xff0101010101ffff, 0xff0101010101ff01, 0xff010101010101ff,
    0xff01010101010101, 0x00ffffffffff0000, 0x00ffffffff00ff00, 0x00ffffffff000001,
    0x00ffffffff010000, 0x00ffffff00ff0100, 0x00ffffff0000ff01, 0x00ffffff00000000,
    0x00ffffff000001ff, 0x00ffffff00000101, 0x00ffffff0001ff00, 0x00ffffff000100ff,
    0x00ffffff00010001, 0x00ffffff010000ff, 0x00ffffff01000100, 0x00ffffff0101ff00,
    0x00ffffff01010001, 0x00ffff00ffffffff, 0x00ffff00ffffff00, 0x00ffff00ffff00ff,
    0x00ffff00ffff0001, 0x00ffff00ffff0100, 0x00ffff00ff00ff01, 0x00ffff00ff000000,
    0x00ffff00ff000001, 0x00ffff00ff0001ff, 0x00ffff00ff000101, 0x00ffff00ff01ff00,
    0x00ffff00ff010001, 0x00ffff00ff010100, 0x00ffff0000ff0000, 0x00ffff0000ff01ff,
    0x00ffff0000ff0101, 0x00ffff000000ff00, 0x00ffff00000000ff, 0x00ffff0000000000,
    0x00ffff0000000001, 0x00ffff0000000100, 0x00ffff0000000101, 0x00ffff0000010000,
    0x00ffff00000101ff, 0x00ffff0000010101, 0x00ffff0001ffff00, 0x00ffff0001ff00ff,
    0x00ffff0001ff0001, 0x00ffff000100ffff, 0x00ffff000100ff01, 0x00ffff0001000000,
    0x00ffff000101ffff, 0x00ffff000101ff00, 0x00ffff000101ff01, 0x00ffff01ffff0000,
    0x00ffff01ff00ff00, 0x00ffff01ff0000ff, 0x00ffff01ff000001, 0x00ffff01ff010000,
    0x00ffff0100ffff00, 0x00ffff010000ff01, 0x00ffff0100000000, 0x00ffff0100000101,
    0x00ffff01000100ff, 0x00ffff0100010100, 0x00ffff0101ff0100, 0x00ffff01010000ff,
    0x00ffff0101010000, 0x00ff00ffffffff00, 0x00ff00ffff000000, 0x00ff00ffff000100,
    0x00ff00ffff010100, 0x00ff00ff00ff0000, 0x00ff00ff00ff01ff, 0x00ff00ff00ff0101,
    0x00ff00ff0000ff00, 0x00ff00ff000000ff, 0x00ff00ff00000000, 0x00ff00ff00000001,
    0x00ff00ff0001ff00, 0x00ff00ff0001ff01, 0x00ff00ff00010000, 0x00ff00ff000101ff,
    0x00ff00ff00010101, 0x00ff00ff01ffff00, 0x00ff00ff01ff0001, 0x00ff00ff01ff0100,
    0x00ff00ff0100ffff, 0x00ff00ff0100ff01, 0x00ff00ff01000000, 0x00ff00ff0101ffff,
    0x00ff00ff0101ff00, 0x00ff00ff01010100, 0x00ff0000ffffff00, 0x00ff0000ffffff01,
    0x00ff0000ffff0000, 0x00ff0000ffff0101, 0x00ff0000ff00ff00, 0x00ff0000ff0000ff,
    0x00ff0000ff000000, 0x00ff0000ff000001, 0x00ff0000ff000100, 0x00ff0000ff01ffff,
    0x00ff0000ff010000, 0x00ff0000ff010101, 0x00ff000000ffff00, 0x00ff000000ff00ff,
    0x00ff000000ff0000, 0x00ff000000ff0001, 0x00ff000000ff0100, 0x00ff00000000ffff,
    0x00ff00000000ff00, 0x00ff0000000000ff, 0x00ff000000000000, 0x00ff000000000001,
    0x00ff0000000001ff, 0x00ff000000000100, 0x00ff00000001ff00, 0x00ff0000000100ff,
    0x00ff000000010000, 0x00ff000000010001, 0x00ff000000010100, 0x00ff000001ffff01,
    0x00ff000001ff00ff, 0x00ff000001ff0000, 0x00ff000001ff01ff, 0x00ff00000100ff00,
    0x00ff0000010000ff, 0x00ff000001000000, 0x00ff000001000001, 0x00ff000001000100,
    0x00ff000001000101, 0x00ff000001010000, 0x00ff0000010101ff, 0x00ff000001010101,
    0x00ff0001ffffff00, 0x00ff0001ffff0000, 0x00ff0001ffff0100, 0x00ff0001ff0000ff,
    0x00ff0001ff000000, 0x00ff0001ff0001ff, 0x00ff0001ff000101, 0x00ff0001ff01ff00,
    0x00ff0001ff0100ff, 0x00ff0001ff010100, 0x00ff000100ffffff, 0x00ff000100ffff01,
    0x00ff000100ff0000, 0x00ff000100ff01ff, 0x00ff00010000ffff, 0x00ff00010000ff00,
    0x00ff00010000ff01, 0x00ff000100000000, 0x00ff000100000001, 0x00ff000100000100,
    0x00ff00010001ff01, 0x00ff000100010000, 0x00ff0001000101ff, 0x00ff000101ffff00,
    0x00ff000101ff0000, 0x00ff000101ff0101, 0x00ff0001010000ff, 0x00ff000101000000,
    0x00ff00010101ff00, 0x00ff0001010100ff, 0x00ff000101010001, 0x00ff01ffffff0000,
    0x00ff01ffff00ff00, 0x00ff01ffff000000, 0x00ff01ffff000101, 0x00ff01ffff010000,
    0x00ff01ff00ffff01, 0x00ff01ff00ff0100, 0x00ff01ff0000ffff, 0x00ff01ff00000000,
    0x00ff01ff000001ff, 0x00ff01ff0001ff00, 0x00ff01ff000100ff, 0x00ff01ff00010001,
    0x00ff01ff00010100, 0x00ff01ff01ff0000, 0x00ff01ff0100ff00, 0x00ff01ff010000ff,
    0x00ff01ff01000001, 0x00ff01ff01000100, 0x00ff01ff01010000, 0x00ff0100ffffff00,
    0x00ff0100ffff0000, 0x00ff0100ffff0001, 0x00ff0100ffff0101, 0x00ff0100ff00ffff,
    0x00ff0100ff0000ff, 0x00ff0100ff000000, 0x00ff0100ff0001ff, 0x00ff0100ff01ff00,
    0x00ff0100ff0100ff, 0x00ff0100ff010001, 0x00ff010000ffffff, 0x00ff010000ff0000,
    0x00ff010000ff0101, 0x00ff01000000ff00, 0x00ff01000000ff01, 0x00ff0100000000ff,
    0x00ff010000000000, 0x00ff010000000001, 0x00ff010000000100, 0x00ff01000001ffff,
    0x00ff01000001ff01, 0x00ff010000010000, 0x00ff010000010001, 0x00ff010000010101,
    0x00ff010001ff0001, 0x00ff010001ff0100, 0x00ff01000100ff01, 0x00ff010001000000,
    0x00ff010001000001, 0x00ff0100010001ff, 0x00ff01000101ff00, 0x00ff0100010100ff,
    0x00ff010001010001, 0x00ff010001010100, 0x00ff0101ff000001, 0x00ff010100ff00ff,
    0x00ff010100ff0001, 0x00ff010100ff0100, 0x00ff010100000000, 0x00ff0101000001ff,
    0x00ff010100000101, 0x00ff0101000100ff, 0x00ff010100010100, 0x00ff0101010000ff,
    0x00ff010101010000, 0x0000ffffffffff00, 0x0000ffffffff00ff, 0x0000ffffffff0000,
    0x0000ffffffff0001, 0x0000ffffffff0100, 0x0000ffffff00ff01, 0x0000ffffff000000,
    0x0000ffffff000101, 0x0000ffffff01ff00, 0x0000ffffff0100ff, 0x0000ffffff010100,
    0x0000ffff00ffffff, 0x0000ffff00ff0000, 0x0000ffff00ff01ff, 0x0000ffff0000ff00,
    0x0000ffff000000ff, 0x0000ffff00000000, 0x0000ffff00000001, 0x0000ffff00000100,
    0x0000ffff00010000, 0x0000ffff000101ff, 0x0000ffff01ff0001, 0x0000ffff01ff0100,
    0x0000ffff01000000, 0x0000ffff010001ff, 0x0000ffff0101ffff, 0x0000ffff0101ff00,
    0x0000ffff01010001, 0x0000ffff01010100, 0x0000ff00ffff0000, 0x0000ff00ffff01ff,
    0x0000ff00ffff0100, 0x0000ff00ffff0101, 0x0000ff00ff00ff00, 0x0000ff00ff0000ff,
    0x0000ff00ff000000, 0x0000ff00ff000001, 0x0000ff00ff0001ff, 0x0000ff00ff000100,
    0x0000ff00ff01ffff, 0x0000ff00ff010000, 0x0000ff00ff010001, 0x0000ff00ff0101ff,
    0x0000ff00ff010101, 0x0000ff0000ffff00, 0x0000ff0000ff00ff, 0x0000ff0000ff0000,
    0x0000ff0000ff0001, 0x0000ff0000ff0100, 0x0000ff000000ffff, 0x0000ff000000ff00,
    0x0000ff000000ff01, 0x0000ff00000000ff, 0x0000ff0000000000, 0x0000ff0000000001,
    0x0000ff00000001ff, 0x0000ff0000000100, 0x0000ff0000000101, 0x0000ff000001ff00,
    0x0000ff00000100ff, 0x0000ff0000010000, 0x0000ff0000010001, 0x0000ff0000010100,
    0x0000ff0001ffff01, 0x0000ff0001ff0000, 0x0000ff000100ff00, 0x0000ff00010000ff,
    0x0000ff0001000000, 0x0000ff0001000001, 0x0000ff0001000100, 0x0000ff000101ffff,
    0x0000ff0001010000, 0x0000ff0001010101, 0x0000ff01ffffff00, 0x0000ff01ffff0001,
    0x0000ff01ff00ff01, 0x0000ff01ff000000, 0x0000ff01ff000101, 0x0000ff01ff01ff00,
    0x0000ff01ff0100ff, 0x0000ff0100ffff01, 0x0000ff0100ff0000, 0x0000ff0100ff0101,
    0x0000ff010000ff00, 0x0000ff01000000ff, 0x0000ff0100000000, 0x0000ff0100000001,
    0x0000ff0100000100, 0x0000ff010001ff01, 0x0000ff0100010000, 0x0000ff0101ff0000,
    0x0000ff010100ffff, 0x0000ff010100ff01, 0x0000ff0101000000, 0x0000ff0101000100,
    0x0000ff0101000101, 0x0000ff01010100ff, 0x000000ffffff00ff, 0x000000ffffff0000,
    0x000000ffff00ff00, 0x000000ffff0000ff, 0x000000ffff000000, 0x000000ffff000001,
    0x000000ffff0001ff, 0x000000ffff000100, 0x000000ffff01ff00, 0x000000ffff010000,
    0x000000ffff0101ff, 0x000000ffff010101, 0x000000ff00ffff00, 0x000000ff00ff00ff,
    0x000000ff00ff0000, 0x000000ff00ff0001, 0x000000ff00ff0100, 0x000000ff00ff0101,
    0x000000ff0000ffff, 0x000000ff0000ff00, 0x000000ff000000ff, 0x000000ff00000000,
    0x000000ff00000001, 0x000000ff000001ff, 0x000000ff00000100, 0x000000ff00000101,
    0x000000ff0001ff00, 0x000000ff0001ff01, 0x000000ff000100ff, 0x000000ff00010000,
    0x000000ff00010001, 0x000000ff00010100, 0x000000ff01ffffff, 0x000000ff01ff01ff,
    0x000000ff01ff0101, 0x000000ff0100ff00, 0x000000ff010000ff, 0x000000ff01000000,
    0x000000ff01000001, 0x000000ff01000100, 0x000000ff0101ff00, 0x000000ff010100ff,
    0x000000ff01010000, 0x000000ff01010101, 0x00000000ffffff00, 0x00000000ffffff01,
    0x00000000ffff00ff, 0x00000000ffff0000, 0x00000000ffff0001, 0x00000000ffff0100,
    0x00000000ff00ffff, 0x00000000ff00ff00, 0x00000000ff00ff01, 0x00000000ff0000ff,
    0x00000000ff000000, 0x00000000ff000001, 0x00000000ff000100, 0x00000000ff000101,
    0x00000000ff01ff00, 0x00000000ff0100ff, 0x00000000ff010000, 0x00000000ff010001,
    0x00000000ff010100, 0x0000000000ffffff, 0x0000000000ffff00, 0x0000000000ffff01,
    0x0000000000ff00ff, 0x0000000000ff0000, 0x0000000000ff0001, 0x0000000000ff01ff,
    0x0000000000ff0100, 0x000000000000ffff, 0x000000000000ff00, 0x000000000000ff01,
    0x00000000000000ff, 0x0000000000000000, 0x0000000000000001, 0x00000000000001ff,
    0x0000000000000100, 0x0000000000000101, 0x000000000001ffff, 0x000000000001ff00,
    0x00000000000100ff, 0x0000000000010000, 0x0000000000010001, 0x00000000000101ff,
    0x0000000000010100, 0x0000000000010101, 0x0000000001ffff00, 0x0000000001ff00ff,
    0x0000000001ff0000, 0x0000000001ff0100, 0x0000000001ff0101, 0x000000000100ffff,
    0x000000000100ff00, 0x00000000010000ff, 0x0000000001000000, 0x0000000001000001,
    0x00000000010001ff, 0x0000000001000100, 0x000000000101ff00, 0x00000000010100ff,
    0x0000000001010000, 0x0000000001010001, 0x0000000001010100, 0x00000001ffffffff,
    0x00000001ffffff00, 0x00000001ffffff01, 0x00000001ffff00ff, 0x00000001ffff0001,
    0x00000001ffff01ff, 0x00000001ffff0100, 0x00000001ff00ff00, 0x00000001ff0000ff,
    0x00000001ff000000, 0x00000001ff0001ff, 0x00000001ff000100, 0x00000001ff01ffff,
    0x00000001ff01ff00, 0x00000001ff01ff01, 0x00000001ff0100ff, 0x00000001ff010000,
    0x00000001ff010001, 0x00000001ff0101ff, 0x00000001ff010100, 0x0000000100ffff00,
    0x0000000100ff0000, 0x0000000100ff0001, 0x0000000100ff01ff, 0x0000000100ff0100,
    0x0000000100ff0101, 0x000000010000ffff, 0x000000010000ff00, 0x000000010000ff01,
    0x00000001000000ff, 0x0000000100000000, 0x0000000100000001, 0x00000001000001ff,
    0x0000000100000100, 0x0000000100000101, 0x000000010001ff00, 0x00000001000100ff,
    0x0000000100010000, 0x0000000100010100, 0x0000000101ffff01, 0x0000000101ff0000,
    0x0000000101ff0001, 0x0000000101ff01ff, 0x0000000101ff0100, 0x0000000101ff0101,
    0x000000010100ff00, 0x0000000101000000, 0x0000000101000101, 0x000000010101ff01,
    0x0000000101010000, 0x0000000101010001, 0x00000001010101ff, 0x0000000101010100,
    0x000001ffffff00ff, 0x000001ffffff0000, 0x000001ffffff0001, 0x000001ffffff0100,
    0x000001ffff00ffff, 0x000001ffff000000, 0x000001ffff0001ff, 0x000001ffff01ff00,
    0x000001ffff010101, 0x000001ff00ff0000, 0x000001ff00ff01ff, 0x000001ff00ff0101,
    0x000001ff0000ff00, 0x000001ff000000ff, 0x000001ff00000000, 0x000001ff00000001,
    0x000001ff000001ff, 0x000001ff00000100, 0x000001ff0001ffff, 0x000001ff0001ff01,
    0x000001ff000100ff, 0x000001ff00010000, 0x000001ff01ffff01, 0x000001ff01ff0100,
    0x000001ff0100ffff, 0x000001ff0100ff01, 0x000001ff01000000, 0x000001ff010001ff,
    0x000001ff0101ff00, 0x000001ff01010100, 0x00000100ffffff00, 0x00000100ffffff01,
    0x00000100ffff0000, 0x00000100ffff0101, 0x00000100ff00ff00, 0x00000100ff0000ff,
    0x00000100ff000000, 0x00000100ff000001, 0x00000100ff000100, 0x00000100ff010000,
    0x0000010000ffff00, 0x0000010000ff00ff, 0x0000010000ff0000, 0x0000010000ff0001,
    0x0000010000ff0100, 0x000001000000ffff, 0x000001000000ff00, 0x000001000000ff01,
    0x00000100000000ff, 0x0000010000000000, 0x0000010000000001, 0x00000100000001ff,
    0x0000010000000100, 0x0000010000000101, 0x000001000001ff00, 0x00000100000100ff,
    0x0000010000010000, 0x0000010000010001, 0x0000010000010100, 0x0000010001ffff00,
    0x0000010001ff0000, 0x0000010001ff0100, 0x000001000100ff00, 0x00000100010000ff,
    0x0000010001000000, 0x0000010001000001, 0x00000100010001ff, 0x0000010001000100,
    0x0000010001010000, 0x00000101ffff00ff, 0x00000101ffff01ff, 0x00000101ff000000,
    0x00000101ff000101, 0x00000101ff01ffff, 0x00000101ff010000, 0x00000101ff010001,
    0x00000101ff010100, 0x0000010100ff0000, 0x0000010100ff01ff, 0x0000010100ff0100,
    0x000001010000ff00, 0x0000010100000000, 0x0000010100000001, 0x00000101000001ff,
    0x0000010100000100, 0x000001010001ff01, 0x0000010100010000, 0x00000101000101ff,
    0x0000010100010101, 0x0000010101ffff00, 0x0000010101ff0101, 0x000001010100ff01,
    0x0000010101000000, 0x0000010101000001, 0x00000101010001ff, 0x0000010101000101,
    0x000001010101ff00, 0x0001ffffffff0000, 0x0001ffffff0000ff, 0x0001ffffff000001,
    0x0001ffffff000100, 0x0001ffffff010000, 0x0001ffff00ff00ff, 0x0001ffff0000ffff,
    0x0001ffff00000000, 0x0001ffff00000001, 0x0001ffff000001ff, 0x0001ffff00000101,
    0x0001ffff0001ff00, 0x0001ffff000100ff, 0x0001ffff00010001, 0x0001ffff00010100,
    0x0001ffff01ffff00, 0x0001ffff01000001, 0x0001ffff01010000, 0x0001ff00ffffff00,
    0x0001ff00ffff00ff, 0x0001ff00ffff0001, 0x0001ff00ffff0100, 0x0001ff00ff00ff01,
    0x0001ff00ff000000, 0x0001ff00ff01ff00, 0x0001ff00ff01ff01, 0x0001ff00ff010001,
    0x0001ff00ff010100, 0x0001ff0000ff0000, 0x0001ff0000ff0100, 0x0001ff000000ff00,
    0x0001ff0000000000, 0x0001ff0000000001, 0x0001ff0000000100, 0x0001ff0000010000,
    0x0001ff0000010001, 0x0001ff0000010101, 0x0001ff0001ff00ff, 0x0001ff0001ff0101,
    0x0001ff000100ff01, 0x0001ff0001000000, 0x0001ff000101ff00, 0x0001ff0001010001,
    0x0001ff0001010100, 0x0001ff01ff00ff00, 0x0001ff01ff000001, 0x0001ff01ff000100,
    0x0001ff0100ffffff, 0x0001ff0100ffff00, 0x0001ff0100ff0001, 0x0001ff0100000000,
    0x0001ff0100000001, 0x0001ff01000001ff, 0x0001ff010001ffff, 0x0001ff0101ff0000,
    0x0001ff010100ff00, 0x0001ff0101000001, 0x0001ff0101010000, 0x000100ffff00ff00,
    0x000100ffff00ff01, 0x000100ffff000000, 0x000100ffff000001, 0x000100ffff000101,
    0x000100ffff01ff00, 0x000100ffff010001, 0x000100ffff010100, 0x000100ff00ffffff,
    0x000100ff00ffff01, 0x000100ff00ff0000, 0x000100ff00ff01ff, 0x000100ff00ff0101,
    0x000100ff0000ff00, 0x000100ff000000ff, 0x000100ff00000000, 0x000100ff00000001,
    0x000100ff00000100, 0x000100ff00000101, 0x000100ff0001ffff, 0x000100ff0001ff01,
    0x000100ff00010000, 0x000100ff01ff00ff, 0x000100ff01ff0000, 0x000100ff01ff0100,
    0x000100ff0100ffff, 0x000100ff0100ff01, 0x000100ff010000ff, 0x000100ff01000000,
    0x000100ff01000001, 0x000100ff010001ff, 0x000100ff01000101, 0x000100ff0101ff00,
    0x000100ff010100ff, 0x000100ff01010100, 0x00010000ffff0000, 0x00010000ffff01ff,
    0x00010000ffff0101, 0x00010000ff00ff00, 0x00010000ff000000, 0x00010000ff000001,
    0x00010000ff000100, 0x0001000000ff00ff, 0x0001000000ff0000, 0x0001000000ff0001,
    0x0001000000ff0100, 0x000100000000ffff, 0x000100000000ff00, 0x00010000000000ff,
    0x0001000000000000, 0x0001000000000001, 0x0001000000000100, 0x000100000001ff00,
    0x00010000000100ff, 0x0001000000010000, 0x0001000000010001, 0x0001000000010100,
    0x0001000001ff0001, 0x0001000001ff0100, 0x0001000001ff0101, 0x000100000100ff00,
    0x0001000001000000, 0x0001000001000001, 0x0001000001000100, 0x0001000001000101,
    0x000100000101ff01, 0x0001000001010000, 0x0001000001010001, 0x00010000010101ff,
    0x00010001ffffff01, 0x00010001ffff0100, 0x00010001ff000000, 0x00010001ff01ffff,
    0x00010001ff010001, 0x00010001ff0101ff, 0x00010001ff010100, 0x0001000100ffffff,
    0x0001000100ff0000, 0x0001000100ff01ff, 0x0001000100ff0101, 0x000100010000ff00,
    0x00010001000000ff, 0x0001000100000000, 0x0001000100000001, 0x00010001000001ff,
    0x0001000100000101, 0x000100010001ffff, 0x0001000100010000, 0x00010001000101ff,
    0x0001000101ffffff, 0x0001000101ffff01, 0x0001000101ff0000, 0x0001000101ff0101,
    0x00010001010000ff, 0x0001000101000001, 0x00010001010001ff, 0x0001000101000100,
    0x000100010101ffff, 0x00010001010100ff, 0x0001000101010001, 0x0001000101010101,
    0x000101ffff000001, 0x000101ffff000100, 0x000101ffff010000, 0x000101ff00ffff00,
    0x000101ff0000ff01, 0x000101ff00000000, 0x000101ff00000101, 0x000101ff0001ff00,
    0x000101ff00010100, 0x000101ff01ff0000, 0x000101ff0100ff00, 0x000101ff010001ff,
    0x000101ff01010001, 0x00010100ffffff00, 0x00010100ffff00ff, 0x00010100ff00ffff,
    0x00010100ff000000, 0x00010100ff01ff00, 0x00010100ff0100ff, 0x00010100ff010001,
    0x00010100ff010100, 0x0001010000ffffff, 0x0001010000ffff00, 0x0001010000ff0000,
    0x0001010000ff0001, 0x0001010000ff01ff, 0x000101000000ff00, 0x00010100000000ff,
    0x0001010000000000, 0x0001010000000001, 0x0001010000000100, 0x000101000001ffff,
    0x0001010000010000, 0x0001010000010101, 0x0001010001ffff01, 0x0001010001ff00ff,
    0x0001010001ff0101, 0x0001010001000000, 0x000101000101ff00, 0x00010100010100ff,
    0x0001010001010000, 0x0001010001010100, 0x00010101ff00ff00, 0x00010101ff000001,
    0x00010101ff0001ff, 0x0001010100ffff00, 0x0001010100ff00ff, 0x0001010100ff0100,
    0x000101010000ffff, 0x0001010100000000, 0x00010101000001ff, 0x0001010100000101,
    0x00010101000100ff, 0x0001010100010000, 0x0001010100010100, 0x0001010101ff0001,
    0x00010101010000ff, 0x00010101010001ff, 0x0001010101000101, 0x0001010101010001,
    0x01ffffffffffffff, 0x01ffffffffffff01, 0x01ffffffffff01ff, 0x01ffffffffff0101,
    0x01ffffffff01ffff, 0x01ffffffff01ff01, 0x01ffffffff0101ff, 0x01ffffffff010101,
    0x01ffffff00ff0000, 0x01ffffff0000ffff, 0x01ffffff0000ff00, 0x01ffffff000000ff,
    0x01ffffff00000001, 0x01ffffff00000100, 0x01ffffff00010000, 0x01ffffff01ffffff,
    0x01ffffff01ffff01, 0x01ffffff01ff01ff, 0x01ffffff01ff0101, 0x01ffffff01000000,
    0x01ffffff0101ffff, 0x01ffffff0101ff01, 0x01ffffff010101ff, 0x01ffffff01010101,
    0x01ffff00ffff0000, 0x01ffff00ff00ff00, 0x01ffff00ff0000ff, 0x01ffff00ff000001,
    0x01ffff00ff000100, 0x01ffff00ff010000, 0x01ffff0000ffff00, 0x01ffff0000ff00ff,
    0x01ffff0000ff0100, 0x01ffff000000ffff, 0x01ffff000000ff01, 0x01ffff0000000000,
    0x01ffff0000000001, 0x01ffff00000001ff, 0x01ffff0000000100, 0x01ffff00000100ff,
    0x01ffff0000010001, 0x01ffff0000010100, 0x01ffff0001ff0000, 0x01ffff0001ff0100,
    0x01ffff00010000ff, 0x01ffff0001000001, 0x01ffff0001000100, 0x01ffff0001010000,
    0x01ffff01ffffffff, 0x01ffff01ffffff01, 0x01ffff01ffff01ff, 0x01ffff01ffff0101,
    0x01ffff01ff000000, 0x01ffff01ff01ffff, 0x01ffff01ff01ff01, 0x01ffff01ff0101ff,
    0x01ffff01ff010101, 0x01ffff010000ff00, 0x01ffff01000000ff, 0x01ffff0100000100,
    0x01ffff0100010000, 0x01ffff0101ffffff, 0x01ffff0101ffff01, 0x01ffff0101ff01ff,
    0x01ffff0101ff0101, 0x01ffff0101000000, 0x01ffff010101ffff, 0x01ffff010101ff01,
    0x01ffff01010101ff, 0x01ffff0101010101, 0x01ff00ffff0000ff, 0x01ff00ffff000100,
    0x01ff00ff00ffff00, 0x01ff00ff00ff00ff, 0x01ff00ff0000ff00, 0x01ff00ff00000000,
    0x01ff00ff00000101, 0x01ff00ff0001ff00, 0x01ff00ff000100ff, 0x01ff00ff00010100,
    0x01ff00ff010000ff, 0x01ff00ff01000100, 0x01ff0000ffffff00, 0x01ff0000ffff0100,
    0x01ff0000ff00ff01, 0x01ff0000ff000000, 0x01ff0000ff000101, 0x01ff0000ff010001,
    0x01ff0000ff010100, 0x01ff000000ffffff, 0x01ff000000ffff00, 0x01ff000000ff0000,
    0x01ff000000ff01ff, 0x01ff00000000ff00, 0x01ff0000000000ff, 0x01ff000000000000,
    0x01ff000000000001, 0x01ff000000000100, 0x01ff000000000101, 0x01ff000000010000,
    0x01ff000000010001, 0x01ff0000000101ff, 0x01ff000000010101, 0x01ff000001ffff00,
    0x01ff000001ff00ff, 0x01ff000001ff0001, 0x01ff000001ff0100, 0x01ff00000100ffff,
    0x01ff00000100ff01, 0x01ff000001000000, 0x01ff0000010001ff, 0x01ff000001010001,
    0x01ff0001ff00ff00, 0x01ff0001ff000001, 0x01ff0001ff000100, 0x01ff0001ff010000,
    0x01ff000100ffff00, 0x01ff000100ff00ff, 0x01ff000100ff0100, 0x01ff000100ff0101,
    0x01ff00010000ffff, 0x01ff000100000000, 0x01ff000100000100, 0x01ff000100000101,
    0x01ff00010001ff00, 0x01ff000100010001, 0x01ff000100010101, 0x01ff000101ff0000,
    0x01ff00010100ff00, 0x01ff000101000101, 0x01ff0001010100ff, 0x01ff01ffffffffff,
    0x01ff01ffffffff01, 0x01ff01ffffff01ff, 0x01ff01ffffff0101, 0x01ff01ffff000000,
    0x01ff01ffff01ffff, 0x01ff01ffff01ff01, 0x01ff01ffff0101ff, 0x01ff01ffff010101,
    0x01ff01ff00ffff00, 0x01ff01ff00ff0000, 0x01ff01ff0000ff00, 0x01ff01ff000000ff,
    0x01ff01ff00000100, 0x01ff01ff00010000, 0x01ff01ff00010100, 0x01ff01ff01ffffff,
    0x01ff01ff01ffff01, 0x01ff01ff01ff01ff, 0x01ff01ff01ff0101, 0x01ff01ff01000000,
    0x01ff01ff0101ffff, 0x01ff01ff0101ff01, 0x01ff01ff010101ff, 0x01ff01ff01010101,
    0x01ff0100ffff0000, 0x01ff0100ffff0001, 0x01ff0100ff00ff00, 0x01ff0100ff0000ff,
    0x01ff0100ff000001, 0x01ff0100ff010000, 0x01ff010000ffff00, 0x01ff010000ff00ff,
    0x01ff010000ff0001, 0x01ff010000ff0100, 0x01ff01000000ffff, 0x01ff01000000ff01,
    0x01ff010000000000, 0x01ff010000000101, 0x01ff01000001ff00, 0x01ff0100000100ff,
    0x01ff010001ff0000, 0x01ff010001000001, 0x01ff010001000100, 0x01ff010001010000,
    0x01ff0101ffffffff, 0x01ff0101ffffff01, 0x01ff0101ffff01ff, 0x01ff0101ffff0101,
    0x01ff0101ff000000, 0x01ff0101ff01ffff, 0x01ff0101ff01ff01, 0x01ff0101ff0101ff,
    0x01ff0101ff010101, 0x01ff010100ff0000, 0x01ff01010000ff00, 0x01ff0101000000ff,
    0x01ff010100000001, 0x01ff010101ffffff, 0x01ff010101ffff01, 0x01ff010101ff01ff,
    0x01ff010101ff0101, 0x01ff010101000000, 0x01ff01010101ffff, 0x01ff01010101ff01,
    0x01ff0101010101ff, 0x01ff010101010101, 0x0100ffffffff0000, 0x0100ffffff00ff00,
    0x0100ffffff000001, 0x0100ffffff0001ff, 0x0100ffffff000100, 0x0100ffffff010000,
    0x0100ffff00ffff00, 0x0100ffff00ff0001, 0x0100ffff00ff0100, 0x0100ffff00000000,
    0x0100ffff000001ff, 0x0100ffff00000101, 0x0100ffff00010100, 0x0100ffff00010101,
    0x0100ffff01ff0000, 0x0100ffff0100ff00, 0x0100ffff010000ff, 0x0100ffff01000001,
    0x0100ffff01000100, 0x0100ffff01010000, 0x0100ff00ffffff00, 0x0100ff00ffff00ff,
    0x0100ff00ffff0001, 0x0100ff00ffff0100, 0x0100ff00ff00ffff, 0x0100ff00ff000000,
    0x0100ff00ff0001ff, 0x0100ff00ff000101, 0x0100ff00ff01ff00, 0x0100ff00ff0100ff,
    0x0100ff00ff010001, 0x0100ff00ff010100, 0x0100ff0000ffffff, 0x0100ff0000ff0000,
    0x0100ff000000ffff, 0x0100ff000000ff00, 0x0100ff00000000ff, 0x0100ff0000000000,
    0x0100ff0000000001, 0x0100ff0000000100, 0x0100ff000001ff01, 0x0100ff0000010000,
    0x0100ff0001ff00ff, 0x0100ff0001ff0001, 0x0100ff000100ff01, 0x0100ff0001000000,
    0x0100ff00010001ff, 0x0100ff000101ff00, 0x0100ff00010100ff, 0x0100ff0001010001,
    0x0100ff0001010100, 0x0100ff01ffff0000, 0x0100ff01ff00ff00, 0x0100ff01ff0000ff,
    0x0100ff01ff000100, 0x0100ff01ff010000, 0x0100ff0100ff00ff, 0x0100ff0100ff0001,
    0x0100ff0100ff0100, 0x0100ff010000ffff, 0x0100ff010000ff01, 0x0100ff0100000000,
    0x0100ff01000001ff, 0x0100ff0100010001, 0x0100ff0100010100, 0x0100ff0101ff0000,
    0x0100ff01010000ff, 0x0100ff0101000001, 0x0100ff0101010100, 0x010000ffffffff00,
    0x010000ffffff00ff, 0x010000ffffff0001, 0x010000ffff00ffff, 0x010000ffff000000,
    0x010000ffff0001ff, 0x010000ffff010001, 0x010000ff00ffffff, 0x010000ff00ff0101,
    0x010000ff0000ff00, 0x010000ff000000ff, 0x010000ff00000000, 0x010000ff00000001,
    0x010000ff000001ff, 0x010000ff00000100, 0x010000ff0001ffff, 0x010000ff0001ff00,
    0x010000ff0001ff01, 0x010000ff00010000, 0x010000ff01ff00ff, 0x010000ff01ff0001,
    0x010000ff0100ff01, 0x010000ff010000ff, 0x010000ff01000000, 0x010000ff010001ff,
    0x010000ff0101ff00, 0x010000ff01010100, 0x01000000ffffffff, 0x01000000ffff0000,
    0x01000000ffff01ff, 0x01000000ffff0101, 0x01000000ff00ffff, 0x01000000ff00ff00,
    0x01000000ff0000ff, 0x01000000ff000000, 0x01000000ff000001, 0x01000000ff000100,
    0x01000000ff01ff00, 0x01000000ff010000, 0x01000000ff010100, 0x01000000ff010101,
    0x0100000000ffff00, 0x0100000000ff00ff, 0x0100000000ff0000, 0x0100000000ff0001,
    0x0100000000ff0100, 0x010000000000ffff, 0x010000000000ff00, 0x010000000000ff01,
    0x01000000000000ff, 0x0100000000000000, 0x0100000000000001, 0x01000000000001ff,
    0x0100000000000100, 0x0100000000000101, 0x010000000001ff00, 0x01000000000100ff,
    0x0100000000010000, 0x0100000000010001, 0x0100000000010100, 0x0100000001ffff00,
    0x0100000001ff0000, 0x0100000001ff01ff, 0x010000000100ff00, 0x010000000100ff01,
    0x01000000010000ff, 0x0100000001000000, 0x0100000001000001, 0x0100000001000100,
    0x0100000001000101, 0x010000000101ffff, 0x010000000101ff01, 0x0100000001010000,
    0x01000000010101ff, 0x0100000001010101, 0x01000001ffffff00, 0x01000001ffff00ff,
    0x01000001ff00ffff, 0x01000001ff000000, 0x01000001ff000100, 0x01000001ff01ffff,
    0x01000001ff010001, 0x01000001ff010100, 0x0100000100ff0000, 0x0100000100ff01ff,
    0x0100000100ff0100, 0x010000010000ff00, 0x010000010000ff01, 0x0100000100000000,
    0x0100000100000001, 0x0100000100000100, 0x0100000100010000, 0x01000001000101ff,
    0x0100000101ffff01, 0x0100000101ff00ff, 0x0100000101ff0100, 0x0100000101ff0101,
    0x010000010100ff01, 0x01000001010000ff, 0x0100000101000000, 0x01000001010100ff,
    0x0100000101010001, 0x0100000101010100, 0x010001ffffff0000, 0x010001ffff000001,
    0x010001ffff000100, 0x010001ffff010000, 0x010001ff00ffff00, 0x010001ff00ff0001,
    0x010001ff0000ffff, 0x010001ff0000ff01, 0x010001ff00000000, 0x010001ff00000001,
    0x010001ff00000101, 0x010001ff000100ff, 0x010001ff00010000, 0x010001ff01ff0000,
    0x010001ff0100ff00, 0x010001ff01000001, 0x010001ff01000100, 0x010001ff01010000,
    0x01000100ffff00ff, 0x01000100ffff0001, 0x01000100ffff0100, 0x01000100ff00ffff,
    0x01000100ff00ff01, 0x01000100ff000000, 0x01000100ff0001ff, 0x01000100ff000101,
    0x01000100ff01ffff, 0x01000100ff01ff00, 0x01000100ff0100ff, 0x01000100ff010001,
    0x0100010000ffffff, 0x0100010000ffff01, 0x0100010000ff0000, 0x0100010000ff01ff,
    0x0100010000ff0101, 0x010001000000ff00, 0x01000100000000ff, 0x0100010000000000,
    0x0100010000000001, 0x0100010000000100, 0x010001000001ff01, 0x0100010000010000,
    0x0100010000010001, 0x0100010000010101, 0x0100010001ffff00, 0x0100010001ff00ff,
    0x010001000100ffff, 0x010001000100ff01, 0x0100010001000000, 0x0100010001000101,
    0x010001000101ff00, 0x0100010001010001, 0x01000101ffff0000, 0x01000101ff000000,
    0x01000101ff010000, 0x0100010100ff00ff, 0x0100010100ff0001, 0x0100010100ff0100,
    0x010001010000ffff, 0x0100010100000000, 0x01000101000001ff, 0x010001010001ff00,
    0x0100010101ff0000, 0x010001010100ff00, 0x01000101010000ff, 0x0100010101000000,
    0x0100010101000001, 0x0101ffffffffffff, 0x0101ffffffffff01, 0x0101ffffffff01ff,
    0x0101ffffffff0101, 0x0101ffffff000000, 0x0101ffffff01ffff, 0x0101ffffff01ff01,
    0x0101ffffff0101ff, 0x0101ffffff010101, 0x0101ffff00ff0000, 0x0101ffff0000ff00,
    0x0101ffff000000ff, 0x0101ffff00000001, 0x0101ffff00000100, 0x0101ffff01ffffff,
    0x0101ffff01ffff01, 0x0101ffff01ff01ff, 0x0101ffff01ff0101, 0x0101ffff01000000,
    0x0101ffff0101ffff, 0x0101ffff0101ff01, 0x0101ffff010101ff, 0x0101ffff01010101,
    0x0101ff00ffff0000, 0x0101ff00ffff0100, 0x0101ff00ff00ff00, 0x0101ff00ff0000ff,
    0x0101ff00ff000001, 0x0101ff00ff000100, 0x0101ff00ff000101, 0x0101ff0000ff0001,
    0x0101ff0000ff0100, 0x0101ff000000ff00, 0x0101ff0000000000, 0x0101ff00000001ff,
    0x0101ff0000000101, 0x0101ff000001ff00, 0x0101ff00000100ff, 0x0101ff0001ff0000,
    0x0101ff000100ffff, 0x0101ff000100ff01, 0x0101ff0001000001, 0x0101ff0001000100,
    0x0101ff01ffffff01, 0x0101ff01ffff01ff, 0x0101ff01ffff0101, 0x0101ff01ff00ffff,
    0x0101ff01ff000100, 0x0101ff01ff01ff01, 0x0101ff01ff0101ff, 0x0101ff01ff010101,
    0x0101ff0100ff0000, 0x0101ff010000ff00, 0x0101ff0100000001, 0x0101ff0100000100,
    0x0101ff0100010000, 0x0101ff0101ffffff, 0x0101ff0101ffff01, 0x0101ff0101ff01ff,
    0x0101ff0101ff0101, 0x0101ff0101000000, 0x0101ff010101ffff, 0x0101ff010101ff01,
    0x0101ff01010101ff, 0x0101ff0101010101, 0x010100ffff000100, 0x010100ffff010000,
    0x010100ff00ffff00, 0x010100ff00ff00ff, 0x010100ff0000ffff, 0x010100ff000000ff,
    0x010100ff00000000, 0x010100ff000001ff, 0x010100ff00000101, 0x010100ff0001ff00,
    0x010100ff00010000, 0x010100ff00010001, 0x010100ff000101ff, 0x010100ff00010100,
    0x010100ff01ff0000, 0x01010000ffff0001, 0x01010000ffff0100, 0x01010000ff00ffff,
    0x01010000ff00ff01, 0x01010000ff000000, 0x01010000ff0001ff, 0x01010000ff010001,
    0x01010000ff010100, 0x0101000000ffff01, 0x0101000000ff0000, 0x010100000000ff00,
    0x01010000000000ff, 0x0101000000000000, 0x0101000000000001, 0x0101000000000100,
    0x0101000000010000, 0x0101000000010101, 0x0101000001ffff00, 0x0101000001ff00ff,
    0x0101000001ff0000, 0x0101000001ff0001, 0x0101000001ff0100, 0x010100000100ff01,
    0x0101000001000000, 0x01010000010001ff, 0x01010001ffff0000, 0x01010001ff00ff00,
    0x01010001ff000001, 0x01010001ff000101, 0x01010001ff01ff00, 0x01010001ff010000,
    0x0101000100ff00ff, 0x0101000100ff0001, 0x0101000100ff0101, 0x010100010000ff01,
    0x0101000100000000, 0x0101000100000001, 0x01010001000001ff, 0x010100010001ffff,
    0x010100010001ff01, 0x0101000101ff0001, 0x010100010100ffff, 0x0101000101000000,
    0x0101000101000001, 0x0101000101000100, 0x010100010101ff00, 0x01010001010100ff,
    0x0101000101010001, 0x010101ffffffffff, 0x010101ffffffff01, 0x010101ffffff01ff,
    0x010101ffffff0101, 0x010101ffff01ffff, 0x010101ffff01ff01, 0x010101ffff0101ff,
    0x010101ffff010101, 0x010101ff0000ff00, 0x010101ff000000ff, 0x010101ff00000001,
    0x010101ff00000100, 0x010101ff01ffffff, 0x010101ff01ffff01, 0x010101ff01ff01ff,
    0x010101ff01ff0101, 0x010101ff01000000, 0x010101ff0101ffff, 0x010101ff0101ff01,
    0x010101ff010101ff, 0x010101ff01010101, 0x01010100ffff0000, 0x01010100ff0000ff,
    0x01010100ff000100, 0x01010100ff01ff00, 0x01010100ff010000, 0x0101010000ffff00,
    0x010101000000ffff, 0x0101010000000000, 0x0101010000000101, 0x010101000001ff00,
    0x0101010000010001, 0x0101010000010100, 0x010101000100ffff, 0x0101010001000001,
    0x01010101ffffffff, 0x01010101ffffff01, 0x01010101ffff01ff, 0x01010101ffff0101,
    0x01010101ff01ffff, 0x01010101ff01ff01, 0x01010101ff0101ff, 0x01010101ff010101,
    0x010101010000ff00, 0x01010101000000ff, 0x0101010100000001, 0x0101010101ffffff,
    0x0101010101ffff01, 0x0101010101ff01ff, 0x0101010101ff0101, 0x0101010101000000,
    0x010101010101ffff, 0x010101010101ff01, 0x01010101010101ff, 0x0101010101010101,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_prefix_grows_past_large_headers_and_rejects_truncation() {
        fn text(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend((value.len() as u64).to_le_bytes());
            bytes.extend(value.as_bytes());
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        text(&mut bytes, "general.architecture");
        bytes.extend(8u32.to_le_bytes());
        text(&mut bytes, "llama");
        // Larger than the first 16 MiB read, before the key that matters.
        text(&mut bytes, "test.blob");
        bytes.extend(8u32.to_le_bytes());
        text(&mut bytes, &"x".repeat(20 << 20));
        text(&mut bytes, "llama.context_length");
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(8192u32.to_le_bytes());
        let path = std::env::temp_dir().join(format!("li-metadata-{}.gguf", std::process::id()));
        fs::write(&path, &bytes).unwrap();
        let metadata = Gguf::read_metadata(&path);
        assert_eq!(crate::model_context_tokens(&path).unwrap(), 8192);
        fs::write(&path, &bytes[..bytes.len() - 2]).unwrap();
        let truncated = Gguf::read_metadata(&path);
        fs::remove_file(&path).unwrap();
        assert!(matches!(
            metadata.unwrap().get("llama.context_length"),
            Some(Value::Integer(8192))
        ));
        assert!(truncated.is_err());
    }

    #[test]
    fn scalar_and_excluded_metadata_skip_large_arrays_identically() {
        fn text(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend((value.len() as u64).to_le_bytes());
            bytes.extend(value.as_bytes());
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(5u64.to_le_bytes());
        text(&mut bytes, "general.architecture");
        bytes.extend(8u32.to_le_bytes());
        text(&mut bytes, "qwen3");
        // String array (merges)
        text(&mut bytes, "tokenizer.ggml.merges");
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        text(&mut bytes, "a b");
        text(&mut bytes, "c d");
        text(&mut bytes, "e f");
        // Float array (scores)
        text(&mut bytes, "tokenizer.ggml.scores");
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(6u32.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        bytes.extend(1.0f32.to_le_bytes());
        bytes.extend(2.0f32.to_le_bytes());
        // String array (tokens)
        text(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        text(&mut bytes, "<bos>");
        text(&mut bytes, "<eos>");
        // Trailing scalar after arrays
        text(&mut bytes, "qwen3.context_length");
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(40960u32.to_le_bytes());

        let path = std::env::temp_dir().join(format!("li-scalar-meta-{}.gguf", std::process::id()));
        fs::write(&path, &bytes).unwrap();
        let scalar = Gguf::read_scalar_metadata(&path).unwrap();
        let chat = Gguf::read_metadata_excluding(
            &path,
            &["tokenizer.ggml.merges", "tokenizer.ggml.scores"],
        )
        .unwrap();
        fs::remove_file(&path).unwrap();

        assert!(matches!(scalar.get("general.architecture"), Some(Value::Text(s)) if s == "qwen3"));
        assert!(matches!(scalar.get("qwen3.context_length"), Some(Value::Integer(40960))));
        assert!(!scalar.contains_key("tokenizer.ggml.merges"));
        assert!(!scalar.contains_key("tokenizer.ggml.tokens"));
        assert!(!chat.contains_key("tokenizer.ggml.merges"));
        assert!(!chat.contains_key("tokenizer.ggml.scores"));
        assert!(matches!(chat.get("tokenizer.ggml.tokens"), Some(Value::Strings(v)) if v.len() == 2));
        assert!(matches!(chat.get("qwen3.context_length"), Some(Value::Integer(40960))));
    }

    #[cfg(feature = "qtip-research")]
    fn qtip3_file(name: &str, companion: &[f32]) -> Result<Gguf> {
        qtip_file(name, companion, QTIP3_KIND)
    }

    #[cfg(feature = "qtip-research")]
    fn qtip_file(name: &str, companion: &[f32], kind: u32) -> Result<Gguf> {
        let empty = Directory {
            metadata_count: 0,
            metadata: 24..24,
            alignment: 32,
            tensors: Vec::new(),
        };
        let tiles = vec![7u8; 256 * 512 / 256 * qtip_tile_bytes(kind).expect("a QTIP kind")];
        let companion: Vec<u8> = companion.iter().flat_map(|v| v.to_le_bytes()).collect();
        let path = std::env::temp_dir().join(format!(
            "li-qtip{kind}-{}-{}.gguf",
            std::process::id(),
            name.len() + companion.len()
        ));
        let _ = fs::remove_file(&path);
        write_gguf(
            &path,
            &[0; 24],
            &empty,
            &[
                (name.into(), vec![256, 512], kind, &tiles),
                (
                    format!("{name}{QTIP3_COMPANION}"),
                    vec![companion.len() / 4],
                    0,
                    &companion,
                ),
            ],
        )?;
        let parsed = Gguf::open(&path, false);
        fs::remove_file(&path)?;
        parsed
    }

    #[cfg(feature = "qtip-research")]
    #[test]
    fn qtip3_folds_its_companion_and_rejects_bad_ones() {
        let mut companion = vec![0.5f32];
        companion.extend((0..512 + 256).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }));
        let model = qtip3_file("blk.0.attn_q.weight", &companion).unwrap();
        assert!(model.has_qtip3());
        assert_eq!(model.tensors.len(), 1);
        let Storage::Packed { kind, bytes } = &model.tensors["blk.0.attn_q.weight"].storage else {
            panic!("QTIP3 stays packed");
        };
        assert_eq!(*kind, QTIP3_KIND);
        let tiles = 256 * 512 / 256 * QTIP3_TILE_BYTES;
        assert_eq!(bytes.len(), tiles + 4 * companion.len());
        assert_eq!(bytes[tiles..tiles + 4], 0.5f32.to_le_bytes());
        // Wrong length, a non-sign entry, a bad scale, a non-projection name.
        let mut bad = companion.clone();
        bad.pop();
        assert!(qtip3_file("blk.0.attn_q.weight", &bad).is_err());
        let mut bad = companion.clone();
        bad[3] = 0.5;
        assert!(qtip3_file("blk.0.attn_q.weight", &bad).is_err());
        let mut bad = companion.clone();
        bad[0] = f32::NAN;
        assert!(qtip3_file("blk.0.attn_q.weight", &bad).is_err());
        assert!(qtip3_file("token_embd.weight", &companion).is_err());
    }

    #[cfg(feature = "qtip-research")]
    #[test]
    fn qtip2_uses_17_word_tiles_and_the_same_companion() {
        let mut companion = vec![0.5f32];
        companion.extend((0..512 + 256).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }));
        let model = qtip_file("blk.0.ffn_up.weight", &companion, QTIP2_KIND).unwrap();
        assert!(model.has_qtip3());
        let Storage::Packed { kind, bytes } = &model.tensors["blk.0.ffn_up.weight"].storage else {
            panic!("QTIP2 stays packed");
        };
        assert_eq!(*kind, QTIP2_KIND);
        assert_eq!(QTIP2_TILE_BYTES, 4 * crate::qtip::packed::tile_words(12, 2));
        assert_eq!(QTIP3_TILE_BYTES, 4 * crate::qtip::packed::tile_words(12, 3));
        assert_eq!(bytes.len(), 512 * QTIP2_TILE_BYTES + 4 * companion.len());
        assert!(qtip_file("token_embd.weight", &companion, QTIP2_KIND).is_err());
    }

    #[test]
    fn split_packed_matrix_preserves_whole_rows() {
        let tensor = Tensor {
            dims: vec![256, 3],
            storage: Storage::Packed {
                kind: 12,
                bytes: [1, 2, 3].into_iter().flat_map(|b| [b; 144]).collect(),
            },
            accelerated: true,
            int8_kernels: false,
            block_elements: 256,
        };
        let (first, tail) = tensor.split_rows(1).unwrap();
        let (second, third) = tail.split_rows(1).unwrap();
        for (tensor, byte) in [first, second, third].into_iter().zip([1, 2, 3]) {
            assert_eq!(tensor.dims, [256, 1]);
            assert!(tensor.accelerated);
            assert_eq!(tensor.block_elements, 256);
            assert!(
                matches!(tensor.storage, Storage::Packed { kind: 12, bytes } if bytes == [byte; 144])
            );
        }
    }

    #[test]
    fn q5_k_uses_one_high_bit_per_group_and_lane() {
        let mut packed = [0; 176];
        packed[..2].copy_from_slice(&f16::ONE.to_bits().to_le_bytes());
        packed[2..4].copy_from_slice(&f16::ONE.to_bits().to_le_bytes());
        packed[4..8].fill(2);
        packed[8..12].fill(3);
        packed[12..16].fill(0x32);
        packed[16..24]
            .iter_mut()
            .enumerate()
            .for_each(|(group, byte)| *byte = 1 << group);
        packed[48..].fill(0x41);
        let mut output = [0.0; 256];
        decode(13, &packed, &mut output);
        for (group, values) in output.chunks_exact(32).enumerate() {
            let baseline = if group % 2 == 0 { -1.0 } else { 5.0 };
            for (lane, &value) in values.iter().enumerate() {
                assert_eq!(value, baseline + if lane == group { 32.0 } else { 0.0 });
            }
        }
    }

    #[test]
    fn packed_validation_rejects_nonfinite_scales_and_accepts_extreme_finite_products() {
        for kind in [1, 6, 8, 12, 13, 14, 42] {
            let (block, size, _) = layout(kind).unwrap();
            let mut bytes = vec![255; size];
            let offset = if kind == 14 { 208 } else { 0 };
            bytes[offset..offset + 2].copy_from_slice(&f16::MAX.to_bits().to_le_bytes());
            if matches!(kind, 12 | 13) {
                bytes[2..4].copy_from_slice(&f16::MAX.to_bits().to_le_bytes());
            }
            assert!(finite_packed(kind, &bytes));
            let mut values = vec![0.0; block];
            decode(kind, &bytes, &mut values);
            assert!(values.iter().all(|v| v.is_finite()));
            for value in [f16::INFINITY, f16::NAN] {
                bytes[offset..offset + 2].copy_from_slice(&value.to_bits().to_le_bytes());
                assert!(!finite_packed(kind, &bytes));
            }
            if matches!(kind, 12 | 13) {
                bytes[..2].copy_from_slice(&f16::MAX.to_bits().to_le_bytes());
                bytes[2..4].copy_from_slice(&f16::INFINITY.to_bits().to_le_bytes());
                assert!(!finite_packed(kind, &bytes));
            }
        }
    }

    #[test]
    fn rejects_truncated_tokenizer_arrays_and_invalid_boolean_metadata() {
        for element in [4u32, 8] {
            let mut bytes = element.to_le_bytes().to_vec();
            bytes.extend_from_slice(&3u64.to_le_bytes());
            bytes.extend_from_slice(&[0; 5]);
            let mut reader = Reader::new(&bytes);
            assert!(reader.value(9, 0, false).is_err());
        }
        let mut reader = Reader::new(&[2]);
        assert!(reader.value(7, 0, false).is_err());
    }

    #[test]
    fn bf16_preserves_subnormals_and_rejects_nonfinite_weights() {
        for bits in [0x8000u16, 0x0001, 0x7f7f] {
            let block = bits.to_le_bytes();
            let mut output = [0.0];
            assert!(finite_packed(30, &block));
            decode(30, &block, &mut output);
            assert_eq!(output[0].to_bits(), u32::from(bits) << 16);
        }
        for bits in [0x7f80u16, 0xff81] {
            assert!(!finite_packed(30, &bits.to_le_bytes()));
        }
    }

    #[test]
    fn decodes_q2_k_planes_and_subgroup_minima() {
        let mut block = [0; 84];
        block[0] = 0x21;
        block[2] = 0x43;
        block[8] = 0x65;
        block[16] = 0x0b;
        block[48] = 0x02;
        block[80..82].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        block[82..84].copy_from_slice(&f16::from_f32(0.25).to_bits().to_le_bytes());
        assert!(finite_packed(10, &block));
        let mut output = [0.0; 256];
        decode(10, &block, &mut output);
        assert_eq!((output[0], output[32], output[128]), (1.0, 2.0, 3.5));
        block[82..84].copy_from_slice(&f16::INFINITY.to_bits().to_le_bytes());
        assert!(!finite_packed(10, &block));
    }

    #[test]
    fn decodes_q2_0_scale_and_2bit_codes() {
        assert_eq!(layout(42).unwrap(), (64, 18, "Q2_0"));
        let mut block = [0u8; 18];
        block[0..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        // Byte 0: codes (0, 1, 2, 3) -> (-1, 0, +1, +2) * 0.5
        block[2] = 0b11_10_01_00;
        // Byte 15 (elements 60..63): codes (3, 2, 1, 0) -> (+2, +1, 0, -1) * 0.5
        block[17] = 0b00_01_10_11;
        assert!(finite_packed(42, &block));
        let mut output = [0.0f32; 64];
        decode(42, &block, &mut output);
        assert_eq!(&output[0..4], &[-0.5, 0.0, 0.5, 1.0]);
        assert_eq!(&output[60..64], &[1.0, 0.5, 0.0, -0.5]);
        // Remaining bytes are 0 -> code 0 -> -1 * 0.5 = -0.5
        assert!(output[4..60].iter().all(|&v| v == -0.5));
    }

    #[test]
    fn decodes_q3_k_planes_and_signed_subgroup_scales() {
        let mut block = [0; 110];
        block[0] = 0x11;
        block[32] = 3;
        block[64] = 2;
        block[96] = 0x61;
        block[104] = 0x12;
        block[108..].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        let mut output = [0.0; 256];
        decode(11, &block, &mut output);
        assert_eq!(
            (output[0], output[1], output[128], output[129]),
            (1.5, -2.0, -10.0, 20.0)
        );
        block[108..].copy_from_slice(&f16::INFINITY.to_bits().to_le_bytes());
        assert!(!finite_packed(11, &block));
    }

    #[test]
    fn decodes_iq4_nl_nonuniform_nibbles() {
        let mut block = [0; 18];
        block[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        block[2] = 0xf0;
        block[17] = 0x87;
        let mut output = [0.0; 32];
        decode(20, &block, &mut output);
        assert_eq!(
            (output[0], output[15], output[16], output[31]),
            (-63.5, -5.0, 56.5, 0.5)
        );
    }

    #[test]
    fn decodes_q4_0_split_nibbles_with_signed_scale() {
        let mut block = [0; 18];
        block[..2].copy_from_slice(&f16::from_f32(-0.5).to_bits().to_le_bytes());
        block[2] = 0xf1;
        block[17] = 0x28;
        let mut output = [0.0; 32];
        decode(2, &block, &mut output);
        assert_eq!(
            (output[0], output[15], output[16], output[31]),
            (3.5, 0.0, -3.5, 3.0)
        );
    }

    #[test]
    fn decodes_q4_1_split_nibbles_with_affine_offset() {
        let mut block = [0; 20];
        block[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(-3.0).to_bits().to_le_bytes());
        block[4] = 0xf1;
        block[19] = 0x28;
        let mut output = [0.0; 32];
        assert!(finite_packed(3, &block));
        decode(3, &block, &mut output);
        assert_eq!(
            (output[0], output[15], output[16], output[31]),
            (-2.5, 1.0, 4.5, -2.0)
        );
        block[2..4].copy_from_slice(&f16::INFINITY.to_bits().to_le_bytes());
        assert!(!finite_packed(3, &block));
    }

    #[test]
    fn decodes_q5_1_high_bits_with_affine_offset() {
        let mut block = [0; 24];
        block[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(-3.0).to_bits().to_le_bytes());
        block[4..8].copy_from_slice(&0x8000_0001u32.to_le_bytes());
        block[8] = 0xf1;
        block[23] = 0x28;
        let mut output = [0.0; 32];
        assert!(finite_packed(7, &block));
        decode(7, &block, &mut output);
        assert_eq!(
            (output[0], output[15], output[16], output[31]),
            (5.5, 1.0, 4.5, 6.0)
        );
        block[2..4].copy_from_slice(&f16::INFINITY.to_bits().to_le_bytes());
        assert!(!finite_packed(7, &block));
    }

    #[test]
    fn decodes_signed_q5_high_bits_and_q8_scale() {
        let mut q5 = [0; 22];
        q5[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        q5[2..6].copy_from_slice(&0x8000_0001u32.to_le_bytes());
        q5[6] = 0x31;
        q5[21] = 0x70;
        let mut output = [0.0; 32];
        decode(6, &q5, &mut output);
        assert_eq!((output[0], output[16], output[31]), (0.5, -6.5, 3.5));
        let mut q8 = [0; 34];
        q8[..2].copy_from_slice(&f16::from_f32(2.0).to_bits().to_le_bytes());
        q8[2] = 128;
        q8[33] = 127;
        decode(8, &q8, &mut output);
        assert_eq!((output[0], output[31]), (-256.0, 254.0));
    }

    #[test]
    fn decodes_k_quant_subgroup_scales_and_high_bits() {
        let mut q4 = [0; 144];
        q4[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        q4[2..4].copy_from_slice(&f16::from_f32(0.25).to_bits().to_le_bytes());
        q4[4] = 0x81;
        q4[8] = 0x43;
        q4[12] = 0x25;
        q4[80] = 7;
        let mut output = [0.0; 256];
        decode(12, &q4, &mut output);
        assert_eq!(output[0], -0.75);
        assert_eq!(output[128], 0.5 * 37.0 * 7.0 - 0.25 * 18.0);
        let mut q6 = [0; 210];
        q6[208..].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        q6[0] = 0x71;
        q6[128] = 0b10_00_00_01;
        q6[192] = (-2i8) as u8;
        q6[196] = 3;
        q6[198] = 4;
        decode(14, &q6, &mut output);
        assert_eq!(output[0], 15.0);
        assert_eq!(output[64], -37.5);
        assert_eq!(output[96], 0.0);
    }

    #[test]
    fn rejects_truncated_and_impossible_gguf_directories() {
        for bytes in [
            vec![],
            b"GGUF\x03\0\0\0".to_vec(),
            [
                b"GGUF\x03\0\0\0".as_slice(),
                &u64::MAX.to_le_bytes(),
                &[0; 8],
            ]
            .concat(),
        ] {
            assert!(Gguf::parse(&bytes, false).is_err());
        }
    }

    #[test]
    fn streaming_open_and_deferred_preserve_bytes_capacities_and_validation() {
        let mut raw = b"GGUF".to_vec();
        raw.extend(3u32.to_le_bytes());
        raw.extend(2u64.to_le_bytes()); // 2 tensors
        raw.extend(0u64.to_le_bytes()); // 0 metadata

        // Tensor 0: 1D F32 norm [32] at offset 0 (128 bytes)
        let name0 = "output_norm.weight";
        raw.extend((name0.len() as u64).to_le_bytes());
        raw.extend(name0.as_bytes());
        raw.extend(1u32.to_le_bytes());
        raw.extend(32u64.to_le_bytes());
        raw.extend(0u32.to_le_bytes());
        raw.extend(0u64.to_le_bytes());

        // Tensor 1: 2D Q8_0 [32, 4] at offset 128 (4 * 34 = 136 bytes)
        let name1 = "blk.0.attn_qkv.weight";
        raw.extend((name1.len() as u64).to_le_bytes());
        raw.extend(name1.as_bytes());
        raw.extend(2u32.to_le_bytes());
        raw.extend(32u64.to_le_bytes());
        raw.extend(4u64.to_le_bytes());
        raw.extend(8u32.to_le_bytes());
        raw.extend(128u64.to_le_bytes());

        let aligned_start = (raw.len() + 31) & !31;
        raw.resize(aligned_start, 0);
        for i in 0..32u32 {
            raw.extend(((i as f32) * 0.25 + 1.0).to_le_bytes());
        }
        let q8_start = raw.len();
        for r in 0..4u8 {
            let mut block = [0u8; 34];
            block[..2].copy_from_slice(&f16::from_f32(0.5 * f32::from(r + 1)).to_bits().to_le_bytes());
            for (j, b) in block[2..].iter_mut().enumerate() {
                *b = ((j as i8) - 8 + (r as i8)) as u8;
            }
            raw.extend_from_slice(&block);
        }

        let path = std::env::temp_dir().join(format!("li-stream-gguf-{}.gguf", std::process::id()));
        fs::write(&path, &raw).unwrap();

        let ref_packed = Gguf::parse(&raw, false).unwrap();
        let stream_packed = Gguf::open(&path, false).unwrap();
        assert_eq!(ref_packed.parameters, stream_packed.parameters);
        assert_eq!(ref_packed.file_bytes, stream_packed.file_bytes);
        assert_eq!(ref_packed.data_locations, stream_packed.data_locations);
        for name in [name0, name1] {
            assert_eq!(
                ref_packed.tensors[name].allocated_bytes(),
                stream_packed.tensors[name].allocated_bytes()
            );
        }
        match (&ref_packed.tensors[name1].storage, &stream_packed.tensors[name1].storage) {
            (Storage::Packed { bytes: a, .. }, Storage::Packed { bytes: b, .. }) => {
                assert_eq!(a, b);
                assert_eq!(a.capacity(), b.capacity());
            }
            _ => panic!("expected packed Q8_0"),
        }

        let ref_expanded = Gguf::parse(&raw, true).unwrap();
        let stream_expanded = Gguf::open(&path, true).unwrap();
        for name in [name0, name1] {
            assert_eq!(
                ref_expanded.tensors[name].allocated_bytes(),
                stream_expanded.tensors[name].allocated_bytes()
            );
            assert_eq!(
                ref_expanded.tensors[name].floats(),
                stream_expanded.tensors[name].floats()
            );
        }

        let mut deferred = Gguf::open_deferred(&path).unwrap();
        assert_eq!(
            deferred.tensors[name1].allocated_bytes(),
            ref_packed.tensors[name1].allocated_bytes()
        );
        let qkv = deferred.tensor(name1, &[32, 4]).unwrap();
        let (head, tail) = qkv.split_rows(1).unwrap();
        assert_eq!(head.allocated_bytes(), 34);
        assert_eq!(tail.allocated_bytes(), 3 * 34);

        // Corrupt Q8_0 scale with NaN -> must fail identically.
        let mut nan_raw = raw.clone();
        nan_raw[q8_start..q8_start + 2].copy_from_slice(&f16::NAN.to_bits().to_le_bytes());
        fs::write(&path, &nan_raw).unwrap();
        assert_eq!(
            Gguf::parse(&nan_raw, false).err().unwrap().to_string(),
            Gguf::open(&path, false).err().unwrap().to_string()
        );
        assert_eq!(
            Gguf::parse(&nan_raw, true).err().unwrap().to_string(),
            Gguf::open(&path, true).err().unwrap().to_string()
        );

        // Truncate payload by 1 byte -> must fail identically.
        fs::write(&path, &raw[..raw.len() - 1]).unwrap();
        assert_eq!(
            Gguf::parse(&raw[..raw.len() - 1], false).err().unwrap().to_string(),
            Gguf::open(&path, false).err().unwrap().to_string()
        );
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn split_gguf_loads_all_shards_including_deferred_ple() {
        let make_shard = |meta_arch: Option<&str>, tensor_name: &str, kind: u32, dims: &[u64], payload: &[u8]| {
            let mut raw = b"GGUF".to_vec();
            raw.extend(3u32.to_le_bytes());
            raw.extend(1u64.to_le_bytes()); // 1 tensor
            raw.extend((meta_arch.is_some() as u64).to_le_bytes());
            if let Some(arch) = meta_arch {
                let k = "general.architecture";
                raw.extend((k.len() as u64).to_le_bytes());
                raw.extend(k.as_bytes());
                raw.extend(8u32.to_le_bytes()); // GGUF_TYPE_STRING
                raw.extend((arch.len() as u64).to_le_bytes());
                raw.extend(arch.as_bytes());
            }
            raw.extend((tensor_name.len() as u64).to_le_bytes());
            raw.extend(tensor_name.as_bytes());
            raw.extend((dims.len() as u32).to_le_bytes());
            for &d in dims {
                raw.extend(d.to_le_bytes());
            }
            raw.extend(kind.to_le_bytes());
            raw.extend(0u64.to_le_bytes());
            let aligned = (raw.len() + 31) & !31;
            raw.resize(aligned, 0);
            raw.extend_from_slice(payload);
            raw
        };

        let mut norm_bytes = Vec::new();
        for i in 0..32u32 {
            norm_bytes.extend(((i as f32) + 1.0).to_le_bytes());
        }
        let mut q8_bytes = Vec::new();
        for r in 0..2u8 {
            let mut block = [0u8; 34];
            block[..2].copy_from_slice(&f16::from_f32(0.5 * f32::from(r + 1)).to_bits().to_le_bytes());
            for (j, b) in block[2..].iter_mut().enumerate() {
                *b = ((j as i8) - 4 + (r as i8)) as u8;
            }
            q8_bytes.extend_from_slice(&block);
        }

        let shard1_raw = make_shard(Some("qwen4exp"), "output_norm.weight", 0, &[32], &norm_bytes);
        let shard2_raw = make_shard(None, "per_layer_token_embd.weight", 8, &[32, 2], &q8_bytes);

        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let p1 = dir.join(format!("li-split-{pid}-00001-of-00002.gguf"));
        let p2 = dir.join(format!("li-split-{pid}-00002-of-00002.gguf"));
        fs::write(&p1, &shard1_raw).unwrap();
        fs::write(&p2, &shard2_raw).unwrap();

        // Opening shard 1 via open_lazy_ple loads shard 1's tensor and keeps shard 2's PLE deferred.
        let g1 = Gguf::open_lazy_ple(&p1).unwrap();
        assert_eq!(g1.text("general.architecture").unwrap(), "qwen4exp");
        assert!(g1.tensors.contains_key("output_norm.weight"));
        assert!(matches!(
            g1.tensors["per_layer_token_embd.weight"].storage,
            Storage::DeferredPacked { .. }
        ));
        assert_eq!(g1.file_bytes, (shard1_raw.len() + shard2_raw.len()) as u64);

        // Opening shard 2 directly redirects to shard 1 and preserves metadata + both tensors.
        let g2 = Gguf::open(&p2, false).unwrap();
        assert_eq!(g2.text("general.architecture").unwrap(), "qwen4exp");
        assert!(g2.tensors.contains_key("output_norm.weight"));
        assert!(g2.tensors.contains_key("per_layer_token_embd.weight"));

        // Missing shard 2 returns a clear error.
        fs::remove_file(&p2).unwrap();
        let err = Gguf::open(&p1, false).err().unwrap().to_string();
        assert!(err.contains("missing split GGUF shard"), "unexpected err: {err}");
        let _ = fs::remove_file(&p1);
    }

    #[test]
    fn exhaustive_f16_and_bf16_swar_finite_matches_ieee754() {
        for bits in 0u16..=u16::MAX {
            let b = bits.to_le_bytes();
            assert_eq!(
                finite_packed(1, &b),
                f16::from_bits(bits).to_f32().is_finite(),
                "f16 bits {bits:#06x}"
            );
            assert_eq!(
                finite_packed(30, &b),
                bf16(&b).is_finite(),
                "bf16 bits {bits:#06x}"
            );
            let mut pad = [0u8; 10];
            for pos in 0..5 {
                pad.fill(0);
                pad[pos * 2..pos * 2 + 2].copy_from_slice(&b);
                assert_eq!(
                    all_finite_packed(1, &pad, 2),
                    f16::from_bits(bits).to_f32().is_finite()
                );
                assert_eq!(all_finite_packed(30, &pad, 2), bf16(&b).is_finite());
            }
        }
    }

    #[test]
    fn fp8_block128_layout_validation_and_decode() {
        assert_eq!(layout(FP8_BLOCK128_KIND).unwrap(), (128, 132, "FP8_B128"));
        let codes: Vec<u8> = (0..128u8)
            .map(|i| if (i & 0x7f) == 0x7f { 0x7e } else { i })
            .collect();
        let mut blk = vec![0u8; crate::fp8::FP8_BLOCK_BYTES];
        crate::fp8::encode_row_from_raw(&codes, &[0.5f32], &mut blk).unwrap();
        assert!(finite_packed(FP8_BLOCK128_KIND, &blk));
        assert!(all_finite_packed(FP8_BLOCK128_KIND, &blk, 132));

        let mut out = vec![0.0f32; 128];
        decode(FP8_BLOCK128_KIND, &blk, &mut out);
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v.to_bits(), (crate::fp8::e4m3_to_f32(codes[i]) * 0.5).to_bits());
        }

        let mut bad_nan = blk.clone();
        bad_nan[7] = 0x7f;
        assert!(!finite_packed(FP8_BLOCK128_KIND, &bad_nan));
        assert!(!all_finite_packed(FP8_BLOCK128_KIND, &bad_nan, 132));

        let mut bad_scale = blk;
        bad_scale[128..132].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(!finite_packed(FP8_BLOCK128_KIND, &bad_scale));
        assert!(!all_finite_packed(FP8_BLOCK128_KIND, &bad_scale, 132));
    }

    #[test]
    fn deepseek41_metadata_and_zero_tensor_shard1() {
        use crate::transformer::{Arch, DeepSeek41Config};

        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend((s.len() as u64).to_le_bytes());
            buf.extend(s.as_bytes());
        };
        let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
            push_str(buf, k);
            buf.extend(8u32.to_le_bytes());
            push_str(buf, v);
        };
        let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            push_str(buf, k);
            buf.extend(4u32.to_le_bytes());
            buf.extend(v.to_le_bytes());
        };
        let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
            push_str(buf, k);
            buf.extend(6u32.to_le_bytes());
            buf.extend(v.to_le_bytes());
        };
        let push_kv_u32_arr = |buf: &mut Vec<u8>, k: &str, vals: &[u32]| {
            push_str(buf, k);
            buf.extend(9u32.to_le_bytes()); // ARRAY
            buf.extend(4u32.to_le_bytes()); // UINT32
            buf.extend((vals.len() as u64).to_le_bytes());
            for &v in vals {
                buf.extend(v.to_le_bytes());
            }
        };
        let push_kv_u64_arr = |buf: &mut Vec<u8>, k: &str, vals: &[u64]| {
            push_str(buf, k);
            buf.extend(9u32.to_le_bytes()); // ARRAY
            buf.extend(10u32.to_le_bytes()); // UINT64
            buf.extend((vals.len() as u64).to_le_bytes());
            for &v in vals {
                buf.extend(v.to_le_bytes());
            }
        };

        // Shard 1: n_tensors = 0 (KV metadata only, mirroring real DeepSeek-V4.1-Flash-1214 shard 1).
        let mut kv = Vec::new();
        let mut kv_count = 0u64;
        macro_rules! add_kv {
            ($call:expr) => {{
                $call;
                kv_count += 1;
            }};
        }
        add_kv!(push_kv_str(&mut kv, "general.architecture", "deepseek41"));
        add_kv!(push_kv_u32(&mut kv, "split.count", 5));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.block_count", 40));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.context_length", 163840));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.embedding_length", 4096));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.feed_forward_length", 12288));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.leading_dense_block_count", 1));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.attention.head_count", 32));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.attention.head_count_kv", 32));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.attention.key_length", 192));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.attention.value_length", 128));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.attention.q_lora_rank", 1536));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.attention.kv_lora_rank", 512));
        add_kv!(push_kv_f32(&mut kv, "deepseek41.attention.layer_norm_rms_epsilon", 1e-20));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.attention.sliding_window", 128));
        add_kv!(push_kv_u32_arr(&mut kv, "deepseek41.attention.kv_source_layers", &[2, 8, 14, 20]));
        add_kv!(push_kv_u32_arr(&mut kv, "deepseek41.attention.indexer_source_layers", &[2, 8, 14, 20]));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.attention.indexer.head_count", 64));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.attention.indexer.key_length", 128));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.attention.indexer.top_k", 512));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.rope.dimension_count", 64));
        add_kv!(push_kv_f32(&mut kv, "deepseek41.rope.freq_base", 10000.0));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.expert_count", 384));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.expert_used_count", 6));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.expert_shared_count", 1));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.expert_feed_forward_length", 1536));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.expert_shared_feed_forward_length", 1536));
        add_kv!(push_kv_f32(&mut kv, "deepseek41.swiglu_clamp_exp", 7.0));
        add_kv!(push_kv_f32(&mut kv, "deepseek41.swiglu_clamp_shexp", 7.0));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.hyper_connection.count", 4));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.hyper_connection.sinkhorn_iterations", 20));
        add_kv!(push_kv_f32(&mut kv, "deepseek41.hyper_connection.sinkhorn_epsilon", 1e-6));
        add_kv!(push_kv_u32_arr(&mut kv, "deepseek41.ple.layers", &[1, 14]));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.embedding_length_per_layer_input", 128));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.ple.ngram_size", 3));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.ple.heads_per_ngram", 8));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.ple.conv_kernel", 4));
        add_kv!(push_kv_u32(&mut kv, "deepseek41.ple.eos_token_id", 1));
        add_kv!(push_kv_u64_arr(&mut kv, "deepseek41.ple.layer_multipliers", &[1, 3, 5]));
        add_kv!(push_kv_u64_arr(&mut kv, "deepseek41.ple.head_offsets", &[0, 100, 200, 300]));
        add_kv!(push_kv_u64_arr(&mut kv, "deepseek41.ple.head_vocab_sizes", &[100, 100, 100, 100]));
        add_kv!(push_kv_u32_arr(&mut kv, "deepseek41.engram.token_map", &[0, 1, 2, 3]));

        let mut shard1 = b"GGUF".to_vec();
        shard1.extend(3u32.to_le_bytes());
        shard1.extend(0u64.to_le_bytes()); // n_tensors = 0!
        shard1.extend(kv_count.to_le_bytes());
        shard1.extend(&kv);

        let make_tensor_shard = |name: &str, kind: u32, dims: &[u64], payload: &[u8]| {
            let mut raw = b"GGUF".to_vec();
            raw.extend(3u32.to_le_bytes());
            raw.extend(1u64.to_le_bytes());
            raw.extend(0u64.to_le_bytes());
            raw.extend((name.len() as u64).to_le_bytes());
            raw.extend(name.as_bytes());
            raw.extend((dims.len() as u32).to_le_bytes());
            for &d in dims {
                raw.extend(d.to_le_bytes());
            }
            raw.extend(kind.to_le_bytes());
            raw.extend(0u64.to_le_bytes());
            let aligned = (raw.len() + 31) & !31;
            raw.resize(aligned, 0);
            raw.extend_from_slice(payload);
            raw
        };

        let mut norm_bytes = Vec::new();
        for i in 0..32u32 {
            norm_bytes.extend(((i as f32) + 1.0).to_le_bytes());
        }
        let iq4_nl_row = vec![0u8; 18 * 2]; // [32, 2]
        let iq2_xxs_row = vec![0u8; 66 * 2]; // [256, 2]
        let iq1_s_row = vec![0u8; 50 * 2]; // [256, 2]

        let shard2 = make_tensor_shard("output_norm.weight", 0, &[32], &norm_bytes);
        let shard3 = make_tensor_shard("per_layer_token_embd.weight", GgufType::Iq4Nl as u32, &[32, 2], &iq4_nl_row);
        let shard4 = make_tensor_shard("blk.1.ffn_gate_exps.weight", GgufType::Iq2Xxs as u32, &[256, 2], &iq2_xxs_row);
        let shard5 = make_tensor_shard("blk.2.ffn_down_exps.weight", GgufType::Iq1S as u32, &[256, 2], &iq1_s_row);

        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let paths: Vec<_> = (1..=5)
            .map(|i| dir.join(format!("li-ds41-{pid}-0000{i}-of-00005.gguf")))
            .collect();
        fs::write(&paths[0], &shard1).unwrap();
        fs::write(&paths[1], &shard2).unwrap();
        fs::write(&paths[2], &shard3).unwrap();
        fs::write(&paths[3], &shard4).unwrap();
        fs::write(&paths[4], &shard5).unwrap();

        // read_layout must follow split shards even when shard 1 has 0 tensors.
        let (meta, names) = Gguf::read_layout(&paths[0]).unwrap();
        assert_eq!(Arch::from_metadata(&meta).unwrap(), Arch::DeepSeek41);
        assert_eq!(names.len(), 4);

        // open_deferred from shard 1 (0 tensors) loads metadata + all 4 tensors across shards 2-5.
        let g1 = Gguf::open_deferred(&paths[0]).unwrap();
        assert_eq!(Arch::from_metadata(&g1.metadata).unwrap(), Arch::DeepSeek41);
        assert_eq!(g1.tensors.len(), 4);
        assert!(matches!(g1.tensors["output_norm.weight"].storage, Storage::F32(_)));
        assert!(matches!(
            g1.tensors["per_layer_token_embd.weight"].storage,
            Storage::DeferredPacked { kind: 20, .. }
        ));
        assert!(matches!(
            g1.tensors["blk.1.ffn_gate_exps.weight"].storage,
            Storage::DeferredPacked { kind: 16, .. }
        ));
        assert!(matches!(
            g1.tensors["blk.2.ffn_down_exps.weight"].storage,
            Storage::DeferredPacked { kind: 19, .. }
        ));

        // Opening shard 3 directly redirects to shard 1 and preserves metadata + all 4 tensors.
        let g3 = Gguf::open_deferred(&paths[2]).unwrap();
        assert_eq!(g3.tensors.len(), 4);

        let cfg = DeepSeek41Config::from_metadata(&g1.metadata).unwrap();
        assert_eq!(cfg.block_count, 40);
        assert_eq!(cfg.context_length, 163840);
        assert_eq!(cfg.embedding_length, 4096);
        assert_eq!(cfg.expert_count, 384);
        assert_eq!(cfg.expert_used_count, 6);
        assert_eq!(cfg.expert_shared_count, 1);
        assert_eq!(cfg.kv_source_layers, vec![2, 8, 14, 20]);
        assert_eq!(cfg.indexer_source_layers, vec![2, 8, 14, 20]);
        assert_eq!(cfg.ple_layers, vec![1, 14]);
        assert_eq!(cfg.engram_token_map, vec![0, 1, 2, 3]);
        assert_eq!(cfg.swiglu_clamp_exp, 7.0);
        assert_eq!(cfg.swiglu_clamp_shexp, 7.0);
        assert_eq!(cfg.hyper_connection_count, 4);
        assert_eq!(cfg.sinkhorn_iterations, 20);
        assert!((cfg.sinkhorn_epsilon - 1e-6).abs() < 1e-12);
        assert!((cfg.layer_norm_rms_epsilon - 1e-20).abs() < 1e-25);
        assert_eq!(cfg.sliding_window, 128);
        assert_eq!(cfg.indexer_top_k, 512);

        for p in paths {
            let _ = fs::remove_file(p);
        }
    }

    #[test]
    fn deepseek41_config_validation_rejects_bad_metadata() {
        use crate::transformer::{Arch, DeepSeek41Config};

        let mut meta = HashMap::new();
        meta.insert("general.architecture".into(), Value::Text("llama".into()));
        assert_eq!(Arch::from_metadata(&meta).unwrap(), Arch::Llama);
        assert!(DeepSeek41Config::from_metadata(&meta).is_err());

        meta.insert("general.architecture".into(), Value::Text("deepseek41".into()));
        meta.insert("deepseek41.block_count".into(), Value::Integer(40));
        meta.insert("deepseek41.context_length".into(), Value::Integer(4096));
        meta.insert("deepseek41.embedding_length".into(), Value::Integer(4096));
        meta.insert("deepseek41.attention.head_count".into(), Value::Integer(32));
        meta.insert("deepseek41.expert_count".into(), Value::Integer(384));
        meta.insert("deepseek41.expert_used_count".into(), Value::Integer(6));
        // Valid minimal metadata uses defaults (hyper_connection_count=4, sinkhorn_iterations=20, rms_eps=1e-20).
        let cfg = DeepSeek41Config::from_metadata(&meta).unwrap();
        assert_eq!(cfg.hyper_connection_count, 4);
        assert_eq!(cfg.sinkhorn_iterations, 20);
        assert!((cfg.layer_norm_rms_epsilon - 1e-20).abs() < 1e-25);

        // Out-of-range kv_source_layers must fail.
        meta.insert(
            "deepseek41.attention.kv_source_layers".into(),
            Value::Integers(vec![2, 40]),
        );
        assert!(DeepSeek41Config::from_metadata(&meta).is_err());
        meta.remove("deepseek41.attention.kv_source_layers");

        // expert_used_count > expert_count must fail.
        meta.insert("deepseek41.expert_used_count".into(), Value::Integer(385));
        assert!(DeepSeek41Config::from_metadata(&meta).is_err());
    }

    #[test]
    fn deepseek41_real_5shard_gguf_header() {
        use crate::transformer::{Arch, DeepSeek41Config};

        let path = Path::new(
            "/mnt/nas/personal_folder/models/DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf",
        );
        if !path.exists() {
            return;
        }
        let (meta, names) = Gguf::read_layout(path).unwrap();
        assert_eq!(Arch::from_metadata(&meta).unwrap(), Arch::DeepSeek41);
        let cfg = DeepSeek41Config::from_metadata(&meta).unwrap();
        assert_eq!(cfg.block_count, 40);
        assert_eq!(cfg.expert_count, 384);
        assert_eq!(cfg.kv_source_layers, vec![2, 8, 14, 20]);
        assert_eq!(cfg.ple_layers, vec![1, 14]);
        assert_eq!(names.len(), 1043);
    }
}
