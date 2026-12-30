use crate::{Error, Result};
use half::f16;
use std::{collections::HashMap, fs, path::Path};

mod iq;
pub(crate) mod iq_tables;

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
        path: std::sync::Arc<std::path::PathBuf>,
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
                path,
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
                    path: std::sync::Arc::clone(path),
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
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum GgufType {
    Iq2Xxs = 16,
    Iq1S = 19,
    Iq4Nl = 20,
}

#[cfg_attr(not(test), allow(dead_code))]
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
        _ => iq::layout(kind).ok_or_else(|| invalid(format!("unsupported tensor type {kind}"))),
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
    if kind == iq::IQ1_M {
        return (iq::iq1m_scale_bits(bytes) & 0x7c00) != 0x7c00;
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

#[inline(always)]
fn half_nonfinite_bit(bytes: &[u8], offset: usize) -> u16 {
    (u16::from_le_bytes([bytes[offset], bytes[offset + 1]]) & 0x7c00)
        .wrapping_add(0x0400)
        & 0x8000
}

#[inline(always)]
fn all_finite_single_half_stride<const STRIDE: usize, const OFF: usize>(bytes: &[u8]) -> bool {
    let mut bad = 0u16;
    let blocks = bytes.chunks_exact(STRIDE);
    let mut iter = blocks;
    while iter.len() >= 4 {
        let b0 = iter.next().unwrap();
        let b1 = iter.next().unwrap();
        let b2 = iter.next().unwrap();
        let b3 = iter.next().unwrap();
        bad |= half_nonfinite_bit(b0, OFF)
            | half_nonfinite_bit(b1, OFF)
            | half_nonfinite_bit(b2, OFF)
            | half_nonfinite_bit(b3, OFF);
    }
    for b in iter {
        bad |= half_nonfinite_bit(b, OFF);
    }
    bad == 0
}

#[inline(always)]
fn all_finite_pair_half_stride<const STRIDE: usize>(bytes: &[u8]) -> bool {
    let mut bad = 0u16;
    let mut iter = bytes.chunks_exact(STRIDE);
    while iter.len() >= 4 {
        let b0 = iter.next().unwrap();
        let b1 = iter.next().unwrap();
        let b2 = iter.next().unwrap();
        let b3 = iter.next().unwrap();
        bad |= half_nonfinite_bit(b0, 0)
            | half_nonfinite_bit(b0, 2)
            | half_nonfinite_bit(b1, 0)
            | half_nonfinite_bit(b1, 2)
            | half_nonfinite_bit(b2, 0)
            | half_nonfinite_bit(b2, 2)
            | half_nonfinite_bit(b3, 0)
            | half_nonfinite_bit(b3, 2);
    }
    for b in iter {
        bad |= half_nonfinite_bit(b, 0) | half_nonfinite_bit(b, 2);
    }
    bad == 0
}

/// Validates that every `block_bytes`-sized block in `bytes` has finite scale/elements.
/// Uses SWAR 64-bit integer lane checks for dense `F16` (`kind == 1`) and `BF16` (`kind == 30`)
/// (~50+ GB/s/core vs ~0.8 GB/s scalar `chunks_exact(2)`), and branchless 4x-unrolled
/// constant-stride loops for quantized block formats.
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
        2 | 20 | 42 => all_finite_single_half_stride::<18, 0>(bytes),
        8 => all_finite_single_half_stride::<34, 0>(bytes),
        12 => all_finite_pair_half_stride::<144>(bytes),
        13 => all_finite_pair_half_stride::<176>(bytes),
        14 => all_finite_single_half_stride::<210, 208>(bytes),
        16 => all_finite_single_half_stride::<66, 0>(bytes),
        19 => all_finite_single_half_stride::<50, 0>(bytes),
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
        iq::IQ2_XXS | iq::IQ2_XS | iq::IQ1_S | iq::IQ3_S | iq::IQ1_M => iq::decode(kind, bytes, output),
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

    /// Opens `path`; `open_single` follows split-GGUF siblings (`-00001-of-0000N.gguf`).
    fn open_inner(path: &Path, expand: bool, defer_packed: bool, defer_ple: bool) -> Result<Self> {
        Self::open_single(path, expand, defer_packed, defer_ple)
    }

    fn open_single(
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
            Some((
                std::sync::Arc::new(std::sync::Mutex::new(fs::File::open(path)?)),
                std::sync::Arc::new(path.to_path_buf()),
            ))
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
            } else if let Some((shared, shared_path)) = shared_file
                .as_ref()
                .filter(|_| defer_packed || (defer_ple && name == "per_layer_token_embd.weight"))
            {
                Storage::DeferredPacked {
                    file: std::sync::Arc::clone(shared),
                    path: std::sync::Arc::clone(shared_path),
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
