use crate::autotune::bit1::Bit1Matrix;
use crate::autotune::{BIT1_BLOCK_COLS, VaultFingerprint};
use crate::gguf::{Gguf, Storage, Tensor, VaultTensorLoc};
use crate::plt1::PAYLOAD_ALIGN;
use crate::{Error, Result};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const OVERLAY_MAGIC: &[u8; 8] = b"PLTOVL01";
const OVERLAY_VERSION: u32 = 1;
const ENTRY_TAG_DENSE_BLOCKS: u8 = 0;
const ENTRY_TAG_MOE_EXPERTS: u8 = 1;

/// A single tuned tensor entry stored inside a `PLTOVL01` overlay sidecar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OverlayEntry {
    DenseBlocks {
        tensor_name: String,
        width: u32,
        rows: u32,
        cold_blocks: Vec<u16>,
        bit1: Bit1Matrix,
    },
    MoeExperts {
        tensor_name: String,
        width: u32,
        rows: u32,
        total_experts: u32,
        cold_experts: Vec<(u16, Bit1Matrix)>,
    },
}

/// Binary overlay sidecar (`.autotune.overlay`) holding rank-1 scaled 1-bit slabs
/// bound to a read-only `.gguf` Vault via `VaultFingerprint`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlayFile {
    pub fingerprint: VaultFingerprint,
    pub tuned_after_tokens: u64,
    pub entries: Vec<OverlayEntry>,
}

fn pad_to_align(out: &mut Vec<u8>, align: usize) {
    let rem = out.len() % align;
    if rem != 0 {
        out.resize(out.len() + (align - rem), 0u8);
    }
}

impl OverlayFile {
    /// Atomically writes this overlay to `path` via `<path>.tmp.<pid>` + `fs::rename`.
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        let bytes = self.serialize()?;

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(format!(".tmp.{}", std::process::id()));
        let tmp_path = PathBuf::from(tmp_os);

        if let Err(err) = fs::write(&tmp_path, &bytes) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        if let Err(err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        Ok(())
    }

    /// Loads and validates a `PLTOVL01` overlay sidecar, rejecting magic/version
    /// mismatches, fingerprint mismatches, truncation, or trailing garbage.
    pub fn load_verified(path: &Path, expected: &VaultFingerprint) -> Result<Self> {
        let bytes = fs::read(path)?;
        let mut cursor = BinaryCursor::new(&bytes);

        let magic = cursor.read_exact::<8>()?;
        if &magic != OVERLAY_MAGIC {
            return Err(Error::Invalid(format!(
                "invalid overlay sidecar magic in {}",
                path.display()
            )));
        }

        let version = cursor.read_u32()?;
        if version != OVERLAY_VERSION {
            return Err(Error::Invalid(format!(
                "unsupported overlay sidecar version {version} (expected {OVERLAY_VERSION})"
            )));
        }

        let file_bytes = cursor.read_u64()?;
        let header_hash = cursor.read_u64()?;
        let found = VaultFingerprint {
            file_bytes,
            header_hash,
        };
        if found != *expected {
            return Err(Error::Invalid(format!(
                "Vault fingerprint mismatch in {}: expected (bytes={}, hash={:016x}), found (bytes={}, hash={:016x})",
                path.display(),
                expected.file_bytes,
                expected.header_hash,
                found.file_bytes,
                found.header_hash,
            )));
        }

        let tuned_after_tokens = cursor.read_u64()?;
        let entry_count = cursor.read_u32()? as usize;

        // Every entry has at least tag(1) + name_len(4) + width(4) + rows(4) + count(4) = 17 bytes.
        let min_entry_bytes = (entry_count as u64).saturating_mul(17);
        if min_entry_bytes > cursor.remaining() as u64 {
            return Err(Error::Invalid("overlay sidecar is truncated".into()));
        }

        let mut entries = Vec::with_capacity(entry_count);
        for _ in 0..entry_count {
            let tag = cursor.read_u8()?;
            let name_len = cursor.read_u32()? as usize;
            let name_bytes = cursor.read_slice(name_len)?;
            let tensor_name = String::from_utf8(name_bytes.to_vec())
                .map_err(|_| Error::Invalid("invalid UTF-8 tensor name in overlay".into()))?;
            let width = cursor.read_u32()?;
            let rows = cursor.read_u32()?;

            match tag {
                ENTRY_TAG_DENSE_BLOCKS => {
                    let width_usize = width as usize;
                    let rows_usize = rows as usize;
                    if width_usize == 0
                        || !width_usize.is_multiple_of(BIT1_BLOCK_COLS)
                        || rows_usize == 0
                    {
                        return Err(Error::Invalid(format!(
                            "invalid DenseBlocks dimensions ({width}x{rows}) for {tensor_name}"
                        )));
                    }
                    let total_blocks = width_usize / BIT1_BLOCK_COLS;
                    let cold_count = cursor.read_u32()? as usize;
                    if cold_count == 0 {
                        return Err(Error::Invalid(format!(
                            "DenseBlocks entry {tensor_name} has zero cold blocks"
                        )));
                    }
                    if cold_count > total_blocks {
                        return Err(Error::Invalid(format!(
                            "DenseBlocks entry {tensor_name} cold_blocks count ({cold_count}) exceeds total blocks ({total_blocks})"
                        )));
                    }
                    let cold_blocks = cursor.read_u16_vec(cold_count)?;
                    let mut seen_blocks = vec![false; total_blocks];
                    for &b in &cold_blocks {
                        if (b as usize) >= total_blocks {
                            return Err(Error::Invalid(format!(
                                "DenseBlocks entry {tensor_name} block {b} out of bounds (total={total_blocks})"
                            )));
                        }
                        if seen_blocks[b as usize] {
                            return Err(Error::Invalid(format!(
                                "DenseBlocks entry {tensor_name} contains duplicate cold block index {b}"
                            )));
                        }
                        seen_blocks[b as usize] = true;
                    }
                    cursor.align_to(PAYLOAD_ALIGN)?;
                    let bit1_cols = cold_blocks
                        .len()
                        .checked_mul(BIT1_BLOCK_COLS)
                        .ok_or_else(|| Error::Invalid("overlay DenseBlocks cols overflow".into()))?;
                    let (bit1, used) =
                        Bit1Matrix::decode(cursor.remaining_slice(), bit1_cols, rows_usize)?;
                    cursor.advance(used)?;
                    entries.push(OverlayEntry::DenseBlocks {
                        tensor_name,
                        width,
                        rows,
                        cold_blocks,
                        bit1,
                    });
                }
                ENTRY_TAG_MOE_EXPERTS => {
                    let width_usize = width as usize;
                    let rows_usize = rows as usize;
                    if width_usize == 0
                        || !width_usize.is_multiple_of(BIT1_BLOCK_COLS)
                        || rows_usize == 0
                    {
                        return Err(Error::Invalid(format!(
                            "invalid MoeExperts dimensions ({width}x{rows}) for {tensor_name}"
                        )));
                    }
                    let total_experts = cursor.read_u32()?;
                    let cold_count = cursor.read_u32()? as usize;
                    if cold_count > total_experts as usize {
                        return Err(Error::Invalid(format!(
                            "MoeExperts entry {tensor_name} cold_experts count ({cold_count}) exceeds total experts ({total_experts})"
                        )));
                    }
                    if (cold_count as u64).saturating_mul(2) > cursor.remaining() as u64 {
                        return Err(Error::Invalid("overlay sidecar is truncated".into()));
                    }
                    let mut cold_experts = Vec::with_capacity(cold_count);
                    let mut seen_experts = HashSet::with_capacity(cold_count);
                    for _ in 0..cold_count {
                        let expert_idx = cursor.read_u16()?;
                        if u32::from(expert_idx) >= total_experts {
                            return Err(Error::Invalid(format!(
                                "MoeExperts entry {tensor_name} expert {expert_idx} out of bounds (total={total_experts})"
                            )));
                        }
                        if !seen_experts.insert(expert_idx) {
                            return Err(Error::Invalid(format!(
                                "MoeExperts entry {tensor_name} contains duplicate cold expert index {expert_idx}"
                            )));
                        }
                        cursor.align_to(PAYLOAD_ALIGN)?;
                        let (bit1, used) =
                            Bit1Matrix::decode(cursor.remaining_slice(), width_usize, rows_usize)?;
                        cursor.advance(used)?;
                        cold_experts.push((expert_idx, bit1));
                    }
                    entries.push(OverlayEntry::MoeExperts {
                        tensor_name,
                        width,
                        rows,
                        total_experts,
                        cold_experts,
                    });
                }
                _ => {
                    return Err(Error::Invalid(format!(
                        "unsupported overlay entry tag {tag}"
                    )));
                }
            }
        }

        if cursor.remaining() != 0 {
            return Err(Error::Invalid(format!(
                "overlay sidecar has {} trailing bytes",
                cursor.remaining()
            )));
        }

        Ok(Self {
            fingerprint: found,
            tuned_after_tokens,
            entries,
        })
    }

    fn serialize(&self) -> Result<Vec<u8>> {
        let entry_count = u32::try_from(self.entries.len())
            .map_err(|_| Error::Invalid("overlay entry count exceeds u32::MAX".into()))?;

        let mut out = Vec::with_capacity(40 + self.entries.len() * 64);
        out.extend_from_slice(OVERLAY_MAGIC);
        out.extend_from_slice(&OVERLAY_VERSION.to_le_bytes());
        out.extend_from_slice(&self.fingerprint.file_bytes.to_le_bytes());
        out.extend_from_slice(&self.fingerprint.header_hash.to_le_bytes());
        out.extend_from_slice(&self.tuned_after_tokens.to_le_bytes());
        out.extend_from_slice(&entry_count.to_le_bytes());

        for entry in &self.entries {
            match entry {
                OverlayEntry::DenseBlocks {
                    tensor_name,
                    width,
                    rows,
                    cold_blocks,
                    bit1,
                } => {
                    let width_usize = *width as usize;
                    let rows_usize = *rows as usize;
                    if width_usize == 0
                        || !width_usize.is_multiple_of(BIT1_BLOCK_COLS)
                        || rows_usize == 0
                    {
                        return Err(Error::Invalid(format!(
                            "invalid DenseBlocks dimensions ({width}x{rows}) for {tensor_name}"
                        )));
                    }
                    if cold_blocks.is_empty() {
                        return Err(Error::Invalid(format!(
                            "DenseBlocks entry {tensor_name} has zero cold blocks"
                        )));
                    }
                    let total_blocks = width_usize / BIT1_BLOCK_COLS;
                    if cold_blocks.len() > total_blocks {
                        return Err(Error::Invalid(format!(
                            "DenseBlocks entry {tensor_name} cold_blocks count ({}) exceeds total blocks ({total_blocks})",
                            cold_blocks.len()
                        )));
                    }
                    let mut seen_blocks = vec![false; total_blocks];
                    for &b in cold_blocks {
                        if (b as usize) >= total_blocks {
                            return Err(Error::Invalid(format!(
                                "DenseBlocks entry {tensor_name} block {b} out of bounds (total={total_blocks})"
                            )));
                        }
                        if seen_blocks[b as usize] {
                            return Err(Error::Invalid(format!(
                                "DenseBlocks entry {tensor_name} contains duplicate cold block index {b}"
                            )));
                        }
                        seen_blocks[b as usize] = true;
                    }
                    let expected_cols = cold_blocks.len() * BIT1_BLOCK_COLS;
                    if bit1.cols() != expected_cols || bit1.rows() != rows_usize {
                        return Err(Error::Invalid(format!(
                            "DenseBlocks entry {tensor_name} Bit1Matrix shape ({}x{}) does not match expected ({expected_cols}x{rows_usize})",
                            bit1.cols(),
                            bit1.rows()
                        )));
                    }

                    let name_len = u32::try_from(tensor_name.len())
                        .map_err(|_| Error::Invalid("tensor name exceeds u32::MAX".into()))?;
                    let cold_count = u32::try_from(cold_blocks.len())
                        .map_err(|_| Error::Invalid("cold_blocks count exceeds u32::MAX".into()))?;

                    out.push(ENTRY_TAG_DENSE_BLOCKS);
                    out.extend_from_slice(&name_len.to_le_bytes());
                    out.extend_from_slice(tensor_name.as_bytes());
                    out.extend_from_slice(&width.to_le_bytes());
                    out.extend_from_slice(&rows.to_le_bytes());
                    out.extend_from_slice(&cold_count.to_le_bytes());
                    for &b in cold_blocks {
                        out.extend_from_slice(&b.to_le_bytes());
                    }
                    pad_to_align(&mut out, PAYLOAD_ALIGN);
                    bit1.encode(&mut out);
                }
                OverlayEntry::MoeExperts {
                    tensor_name,
                    width,
                    rows,
                    total_experts,
                    cold_experts,
                } => {
                    let width_usize = *width as usize;
                    let rows_usize = *rows as usize;
                    if width_usize == 0
                        || !width_usize.is_multiple_of(BIT1_BLOCK_COLS)
                        || rows_usize == 0
                    {
                        return Err(Error::Invalid(format!(
                            "invalid MoeExperts dimensions ({width}x{rows}) for {tensor_name}"
                        )));
                    }
                    let name_len = u32::try_from(tensor_name.len())
                        .map_err(|_| Error::Invalid("tensor name exceeds u32::MAX".into()))?;
                    let cold_count = u32::try_from(cold_experts.len())
                        .map_err(|_| Error::Invalid("cold_experts count exceeds u32::MAX".into()))?;

                    out.push(ENTRY_TAG_MOE_EXPERTS);
                    out.extend_from_slice(&name_len.to_le_bytes());
                    out.extend_from_slice(tensor_name.as_bytes());
                    out.extend_from_slice(&width.to_le_bytes());
                    out.extend_from_slice(&rows.to_le_bytes());
                    out.extend_from_slice(&total_experts.to_le_bytes());
                    out.extend_from_slice(&cold_count.to_le_bytes());

                    if cold_experts.len() > *total_experts as usize {
                        return Err(Error::Invalid(format!(
                            "MoeExperts entry {tensor_name} cold_experts count ({}) exceeds total experts ({total_experts})",
                            cold_experts.len()
                        )));
                    }
                    let mut seen_experts = HashSet::with_capacity(cold_experts.len());
                    for (expert_idx, bit1) in cold_experts {
                        if u32::from(*expert_idx) >= *total_experts {
                            return Err(Error::Invalid(format!(
                                "MoeExperts entry {tensor_name} expert {expert_idx} out of bounds (total={total_experts})"
                            )));
                        }
                        if !seen_experts.insert(*expert_idx) {
                            return Err(Error::Invalid(format!(
                                "MoeExperts entry {tensor_name} contains duplicate cold expert index {expert_idx}"
                            )));
                        }
                        if bit1.cols() != width_usize || bit1.rows() != rows_usize {
                            return Err(Error::Invalid(format!(
                                "MoeExperts entry {tensor_name} expert {expert_idx} Bit1Matrix shape ({}x{}) does not match expected ({width_usize}x{rows_usize})",
                                bit1.cols(),
                                bit1.rows()
                            )));
                        }
                        out.extend_from_slice(&expert_idx.to_le_bytes());
                        pad_to_align(&mut out, PAYLOAD_ALIGN);
                        bit1.encode(&mut out);
                    }
                }
            }
        }

        Ok(out)
    }
}

/// Surgical read-only reader for a base `.gguf` Vault.
///
/// Intentionally stores only `model_path`, `fingerprint`, and directory offsets without
/// holding a persistent open `File`, re-verifying the Vault fingerprint on every surgical
/// read so unlinked or replaced Vaults are immediately detected.
#[allow(dead_code)]
pub(crate) struct VaultReader {
    model_path: PathBuf,
    fingerprint: VaultFingerprint,
    locations: HashMap<String, VaultTensorLoc>,
}

#[allow(dead_code)]
impl VaultReader {
    /// Opens a read-only Vault by computing its `VaultFingerprint` and parsing only
    /// its GGUF tensor directory (without loading tensor weights).
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let fingerprint = VaultFingerprint::from_file(path)?;
        let locations = Gguf::read_vault_locations(path)?;
        Ok(Self {
            model_path: path.to_path_buf(),
            fingerprint,
            locations,
        })
    }

    pub(crate) fn fingerprint(&self) -> VaultFingerprint {
        self.fingerprint
    }

    /// Reads an entire 2D or 3D tensor from the verified read-only `.gguf` Vault.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn read_full_tensor(&self, tensor_name: &str) -> Result<Tensor> {
        let loc = self
            .locations
            .get(tensor_name)
            .ok_or_else(|| Error::Invalid(format!("missing Vault tensor {tensor_name}")))?;
        if crate::gguf::qtip_symbol_bits(loc.kind).is_some() {
            return Err(Error::Invalid(format!(
                "surgical Vault read does not support QTIP tensor {tensor_name}"
            )));
        }
        let (gguf_block, gguf_size, _) = crate::gguf::layout(loc.kind)?;
        let elems: usize = loc
            .dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Invalid("Vault tensor element count overflow".into()))?;
        let mut file = self.open_verified()?;
        file.seek(SeekFrom::Start(loc.file_offset))?;
        let storage = if loc.kind == 0 {
            let values = read_f32_exact(&mut file, elems, tensor_name)?;
            Storage::F32(values)
        } else {
            let mut bytes = Vec::new();
            bytes.reserve_exact(loc.byte_len);
            bytes.resize(loc.byte_len, 0u8);
            file.read_exact(&mut bytes)?;
            if !crate::gguf::all_finite_packed(loc.kind, &bytes, gguf_size) {
                return Err(Error::Invalid(format!(
                    "non-finite packed weights in Vault tensor {tensor_name}"
                )));
            }
            Storage::Packed {
                kind: loc.kind,
                bytes,
            }
        };
        Ok(Tensor {
            dims: loc.dims.clone(),
            storage,
            accelerated: crate::kernels::avx2_available(),
            int8_kernels: false,
            block_elements: if loc.kind == 0 { elems } else { gguf_block },
        })
    }

    fn open_verified(&self) -> Result<File> {
        let current = VaultFingerprint::from_file(&self.model_path)?;
        if current != self.fingerprint {
            return Err(Error::Invalid(format!(
                "Vault fingerprint mismatch for {}: expected (bytes={}, hash={:016x}), found (bytes={}, hash={:016x})",
                self.model_path.display(),
                self.fingerprint.file_bytes,
                self.fingerprint.header_hash,
                current.file_bytes,
                current.header_hash,
            )));
        }
        Ok(File::open(&self.model_path)?)
    }

    /// Surgically seeks and reads a single 2D `[width, rows]` MoE expert slice from
    /// a 3D `[width, rows, experts]` Vault tensor without loading sibling experts.
    pub(crate) fn read_moe_expert(&self, tensor_name: &str, expert: usize) -> Result<Tensor> {
        let loc = self
            .locations
            .get(tensor_name)
            .ok_or_else(|| Error::Invalid(format!("missing Vault tensor {tensor_name}")))?;
        let [width, rows, experts] = loc.dims[..] else {
            return Err(Error::Invalid(format!(
                "Vault tensor {tensor_name} is not 3D [width, rows, experts]: {:?}",
                loc.dims
            )));
        };
        if expert >= experts {
            return Err(Error::Invalid(format!(
                "expert index {expert} out of bounds for {tensor_name} (experts={experts})"
            )));
        }
        if crate::gguf::qtip_symbol_bits(loc.kind).is_some() {
            return Err(Error::Invalid(format!(
                "surgical Vault read does not support QTIP tensor {tensor_name}"
            )));
        }
        let (gguf_block, gguf_size, _) = crate::gguf::layout(loc.kind)?;
        if !width.is_multiple_of(gguf_block) {
            return Err(Error::Invalid(format!(
                "Vault tensor {tensor_name} width ({width}) not divisible by GGUF block size ({gguf_block})"
            )));
        }
        let expert_elems = width
            .checked_mul(rows)
            .ok_or_else(|| Error::Invalid("Vault expert element count overflow".into()))?;
        let expert_bytes = (expert_elems / gguf_block)
            .checked_mul(gguf_size)
            .ok_or_else(|| Error::Invalid("Vault expert byte length overflow".into()))?;
        if expert_bytes.checked_mul(experts) != Some(loc.byte_len) {
            return Err(Error::Invalid(format!(
                "Vault tensor {tensor_name} byte length mismatch"
            )));
        }

        let offset = (expert as u64)
            .checked_mul(expert_bytes as u64)
            .and_then(|rel| loc.file_offset.checked_add(rel))
            .ok_or_else(|| Error::Invalid("Vault expert seek offset overflow".into()))?;

        let mut file = self.open_verified()?;
        file.seek(SeekFrom::Start(offset))?;

        let storage = if loc.kind == 0 {
            let values = read_f32_exact(&mut file, expert_elems, tensor_name)?;
            Storage::F32(values)
        } else {
            let mut bytes = Vec::new();
            bytes.reserve_exact(expert_bytes);
            bytes.resize(expert_bytes, 0u8);
            file.read_exact(&mut bytes)?;
            if !crate::gguf::all_finite_packed(loc.kind, &bytes, gguf_size) {
                return Err(Error::Invalid(format!(
                    "non-finite packed weights in Vault tensor {tensor_name} expert {expert}"
                )));
            }
            Storage::Packed {
                kind: loc.kind,
                bytes,
            }
        };

        Ok(Tensor {
            dims: vec![width, rows],
            storage,
            accelerated: crate::kernels::avx2_available(),
            int8_kernels: false,
            block_elements: if loc.kind == 0 {
                expert_elems
            } else {
                gguf_block
            },
        })
    }

    /// Surgically reads the requested `BIT1_BLOCK_COLS` (256-column) blocks of a 2D
    /// `[width, rows]` Vault tensor into a compact `[blocks.len() * 256, rows]` `Tensor`
    /// without allocating the full matrix.
    pub(crate) fn read_dense_col_blocks(
        &self,
        tensor_name: &str,
        blocks: &[u16],
    ) -> Result<Tensor> {
        let loc = self
            .locations
            .get(tensor_name)
            .ok_or_else(|| Error::Invalid(format!("missing Vault tensor {tensor_name}")))?;
        let [width, rows] = loc.dims[..] else {
            return Err(Error::Invalid(format!(
                "Vault tensor {tensor_name} is not 2D [width, rows]: {:?}",
                loc.dims
            )));
        };
        if blocks.is_empty() {
            return Err(Error::Invalid(
                "read_dense_col_blocks requires at least one block".into(),
            ));
        }
        if !width.is_multiple_of(BIT1_BLOCK_COLS) {
            return Err(Error::Invalid(format!(
                "Vault tensor {tensor_name} width ({width}) is not divisible by {BIT1_BLOCK_COLS}"
            )));
        }
        let total_blocks = width / BIT1_BLOCK_COLS;
        for &b in blocks {
            if (b as usize) >= total_blocks {
                return Err(Error::Invalid(format!(
                    "column block {b} out of bounds for {tensor_name} (total_blocks={total_blocks})"
                )));
            }
        }
        if crate::gguf::qtip_symbol_bits(loc.kind).is_some() {
            return Err(Error::Invalid(format!(
                "surgical Vault read does not support QTIP tensor {tensor_name}"
            )));
        }
        let (gguf_block, gguf_size, _) = crate::gguf::layout(loc.kind)?;
        if !BIT1_BLOCK_COLS.is_multiple_of(gguf_block) {
            return Err(Error::Invalid(format!(
                "BIT1_BLOCK_COLS ({BIT1_BLOCK_COLS}) is not divisible by GGUF block size ({gguf_block})"
            )));
        }

        let bytes_per_col_block = (BIT1_BLOCK_COLS / gguf_block)
            .checked_mul(gguf_size)
            .ok_or_else(|| Error::Invalid("Vault block byte size overflow".into()))?;
        let row_bytes = (width / gguf_block)
            .checked_mul(gguf_size)
            .ok_or_else(|| Error::Invalid("Vault row byte size overflow".into()))?;
        if row_bytes.checked_mul(rows) != Some(loc.byte_len) {
            return Err(Error::Invalid(format!(
                "Vault tensor {tensor_name} byte length mismatch"
            )));
        }

        let new_width = blocks
            .len()
            .checked_mul(BIT1_BLOCK_COLS)
            .ok_or_else(|| Error::Invalid("Vault extracted width overflow".into()))?;
        let new_row_bytes = blocks
            .len()
            .checked_mul(bytes_per_col_block)
            .ok_or_else(|| Error::Invalid("Vault extracted row byte size overflow".into()))?;
        let out_bytes_len = new_row_bytes
            .checked_mul(rows)
            .ok_or_else(|| Error::Invalid("Vault extracted byte size overflow".into()))?;

        // Coalesce consecutive ascending block indices into contiguous file runs.
        let mut runs: Vec<(usize, usize)> = Vec::with_capacity(blocks.len());
        for &b in blocks {
            let b = b as usize;
            if let Some((start, len)) = runs.last_mut()
                && *start + *len == b
            {
                *len += 1;
                continue;
            }
            runs.push((b, 1));
        }

        let full_contiguous = runs.len() == 1 && runs[0] == (0, total_blocks);
        let mut file = self.open_verified()?;

        let storage = if loc.kind == 0 {
            let out_elems = new_width
                .checked_mul(rows)
                .ok_or_else(|| Error::Invalid("Vault extracted element count overflow".into()))?;
            let values = if full_contiguous {
                file.seek(SeekFrom::Start(loc.file_offset))?;
                read_f32_exact(&mut file, out_elems, tensor_name)?
            } else {
                let mut values = Vec::new();
                values.reserve_exact(out_elems);
                values.resize(out_elems, 0.0f32);
                let mut dst_elem = 0usize;
                for r in 0..rows {
                    let row_file_offset = loc
                        .file_offset
                        .checked_add((r as u64) * (row_bytes as u64))
                        .ok_or_else(|| Error::Invalid("Vault row seek offset overflow".into()))?;
                    for &(start_block, run_len) in &runs {
                        let seek_pos = row_file_offset
                            .checked_add((start_block * bytes_per_col_block) as u64)
                            .ok_or_else(|| {
                                Error::Invalid("Vault block seek offset overflow".into())
                            })?;
                        let run_elems = run_len * BIT1_BLOCK_COLS;
                        file.seek(SeekFrom::Start(seek_pos))?;
                        read_f32_into(
                            &mut file,
                            &mut values[dst_elem..dst_elem + run_elems],
                            tensor_name,
                        )?;
                        dst_elem += run_elems;
                    }
                }
                values
            };
            Storage::F32(values)
        } else {
            let mut bytes = Vec::new();
            bytes.reserve_exact(out_bytes_len);
            bytes.resize(out_bytes_len, 0u8);
            if full_contiguous {
                file.seek(SeekFrom::Start(loc.file_offset))?;
                file.read_exact(&mut bytes)?;
            } else {
                let mut dst_byte = 0usize;
                for r in 0..rows {
                    let row_file_offset = loc
                        .file_offset
                        .checked_add((r as u64) * (row_bytes as u64))
                        .ok_or_else(|| Error::Invalid("Vault row seek offset overflow".into()))?;
                    for &(start_block, run_len) in &runs {
                        let seek_pos = row_file_offset
                            .checked_add((start_block * bytes_per_col_block) as u64)
                            .ok_or_else(|| {
                                Error::Invalid("Vault block seek offset overflow".into())
                            })?;
                        let run_bytes = run_len * bytes_per_col_block;
                        file.seek(SeekFrom::Start(seek_pos))?;
                        file.read_exact(&mut bytes[dst_byte..dst_byte + run_bytes])?;
                        dst_byte += run_bytes;
                    }
                }
            }
            if !crate::gguf::all_finite_packed(loc.kind, &bytes, gguf_size) {
                return Err(Error::Invalid(format!(
                    "non-finite packed weights in Vault tensor {tensor_name}"
                )));
            }
            Storage::Packed {
                kind: loc.kind,
                bytes,
            }
        };

        Ok(Tensor {
            dims: vec![new_width, rows],
            storage,
            accelerated: crate::kernels::avx2_available(),
            int8_kernels: false,
            block_elements: if loc.kind == 0 {
                new_width * rows
            } else {
                gguf_block
            },
        })
    }
}

fn read_f32_exact(file: &mut File, count: usize, tensor_name: &str) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    values.reserve_exact(count);
    values.resize(count, 0.0f32);
    read_f32_into(file, &mut values, tensor_name)?;
    Ok(values)
}

fn read_f32_into(file: &mut File, dst: &mut [f32], tensor_name: &str) -> Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f32` has size 4 and no invalid bit patterns; `dst` is initialized.
        let raw = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len() * 4)
        };
        file.read_exact(raw)?;
    }
    #[cfg(target_endian = "big")]
    {
        let mut raw = vec![0u8; dst.len() * 4];
        file.read_exact(&mut raw)?;
        for (chunk, out) in raw.chunks_exact(4).zip(dst.iter_mut()) {
            *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
    }
    if dst.iter().any(|v| !v.is_finite()) {
        return Err(Error::Invalid(format!(
            "non-finite F32 weights in Vault tensor {tensor_name}"
        )));
    }
    Ok(())
}

struct BinaryCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinaryCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn remaining_slice(&self) -> &'a [u8] {
        &self.bytes[self.pos..]
    }

    fn advance(&mut self, n: usize) -> Result<()> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| Error::Invalid("overlay sidecar offset overflow".into()))?;
        if end > self.bytes.len() {
            return Err(Error::Invalid("overlay sidecar is truncated".into()));
        }
        self.pos = end;
        Ok(())
    }

    fn read_slice(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| Error::Invalid("overlay sidecar offset overflow".into()))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| Error::Invalid("overlay sidecar is truncated".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_exact<const N: usize>(&mut self) -> Result<[u8; N]> {
        let slice = self.read_slice(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact::<1>()?[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact::<8>()?))
    }

    fn read_u16_vec(&mut self, count: usize) -> Result<Vec<u16>> {
        let byte_len = count
            .checked_mul(2)
            .ok_or_else(|| Error::Invalid("overlay sidecar u16 array overflow".into()))?;
        let slice = self.read_slice(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for chunk in slice.chunks_exact(2) {
            out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(out)
    }

    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_exact::<2>()?))
    }

    fn align_to(&mut self, align: usize) -> Result<()> {
        let rem = self.pos % align;
        if rem != 0 {
            let pad = align - rem;
            self.read_slice(pad)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use std::fs;

    fn write_synthetic_gguf(path: &Path) {
        // Build a valid GGUF v3 file with one 2D F32 tensor [512, 4] and one 3D F32 MoE tensor [256, 4, 3].
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
        bytes.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
        let k = b"general.architecture";
        bytes.extend_from_slice(&(k.len() as u64).to_le_bytes());
        bytes.extend_from_slice(k);
        bytes.extend_from_slice(&8u32.to_le_bytes());
        let v = b"qwen3moe";
        bytes.extend_from_slice(&(v.len() as u64).to_le_bytes());
        bytes.extend_from_slice(v);

        let specs: [(&str, &[u64]); 2] = [
            ("blk.0.attn_q.weight", &[512, 4]),
            ("blk.0.ffn_up_exps.weight", &[256, 4, 3]),
        ];
        let mut data = Vec::<u8>::new();
        for (name, dims) in specs {
            while !data.len().is_multiple_of(32) {
                data.push(0);
            }
            bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                bytes.extend_from_slice(&d.to_le_bytes());
            }
            bytes.extend_from_slice(&0u32.to_le_bytes()); // F32
            bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
            let elems: u64 = dims.iter().product();
            for i in 0..elems {
                data.extend_from_slice(&((i as f32) * 0.25 - 3.0).to_le_bytes());
            }
        }
        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        bytes.extend_from_slice(&data);
        fs::write(path, bytes).unwrap();
    }

    fn write_synthetic_packed_q4_0_gguf(path: &Path) {
        // Build a valid GGUF v3 file with a 2D Q4_0 tensor [768, 4] and a 3D Q4_0 MoE tensor [256, 4, 3].
        // Q4_0 (kind = 2): block = 32 elements, size = 18 bytes (2-byte f16 scale + 16 nibble bytes).
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        let k = b"general.architecture";
        bytes.extend_from_slice(&(k.len() as u64).to_le_bytes());
        bytes.extend_from_slice(k);
        bytes.extend_from_slice(&8u32.to_le_bytes());
        let v = b"qwen3moe";
        bytes.extend_from_slice(&(v.len() as u64).to_le_bytes());
        bytes.extend_from_slice(v);

        let specs: [(&str, &[u64]); 2] = [
            ("blk.0.attn_q.weight", &[768, 4]),
            ("blk.0.ffn_up_exps.weight", &[256, 4, 3]),
        ];
        let mut data = Vec::<u8>::new();
        let mut block_counter = 0u16;
        for (name, dims) in specs {
            while !data.len().is_multiple_of(32) {
                data.push(0);
            }
            bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                bytes.extend_from_slice(&d.to_le_bytes());
            }
            bytes.extend_from_slice(&2u32.to_le_bytes()); // Q4_0
            bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
            let elems: u64 = dims.iter().product();
            let n_blocks = (elems / 32) as usize;
            for _ in 0..n_blocks {
                let scale = half::f16::from_f32(0.05 + (block_counter % 13) as f32 * 0.01);
                data.extend_from_slice(&scale.to_bits().to_le_bytes());
                for j in 0..16u8 {
                    let lo = ((block_counter as u8).wrapping_add(j)) & 0x0f;
                    let hi = ((block_counter as u8).wrapping_mul(3).wrapping_add(j)) & 0x0f;
                    data.push(lo | (hi << 4));
                }
                block_counter = block_counter.wrapping_add(1);
            }
        }
        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        bytes.extend_from_slice(&data);
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn overlay_roundtrips_and_vault_reader_surgically_reads_blocks_and_experts() {
        let vault_path =
            std::env::temp_dir().join(format!("palito-ovl-{}.gguf", std::process::id()));
        let ovl_path = vault_path.with_extension("gguf.autotune.overlay");
        write_synthetic_gguf(&vault_path);

        let full = Gguf::open(&vault_path, false).unwrap();
        let reader = VaultReader::open(&vault_path).unwrap();

        // Verify surgical MoE expert 2 read matches full tensor slice_expert(2)
        let exp2_from_mem = full.tensors["blk.0.ffn_up_exps.weight"]
            .slice_expert(2)
            .unwrap();
        let exp2_from_disk = reader
            .read_moe_expert("blk.0.ffn_up_exps.weight", 2)
            .unwrap();
        assert_eq!(
            exp2_from_mem.to_f32_vec().unwrap(),
            exp2_from_disk.to_f32_vec().unwrap()
        );

        // Verify surgical dense block [1] read matches extract_col_blocks(&[1], 256)
        let blk1_from_mem = full.tensors["blk.0.attn_q.weight"]
            .extract_col_blocks(&[1], 256)
            .unwrap();
        let blk1_from_disk = reader
            .read_dense_col_blocks("blk.0.attn_q.weight", &[1])
            .unwrap();
        assert_eq!(
            blk1_from_mem.to_f32_vec().unwrap(),
            blk1_from_disk.to_f32_vec().unwrap()
        );

        // Verify OverlayFile atomic roundtrip
        let b1 = Bit1Matrix::quantize(&blk1_from_mem.to_f32_vec().unwrap(), 256, 4, &[1.0; 256])
            .unwrap();
        let e1 = Bit1Matrix::quantize(&exp2_from_mem.to_f32_vec().unwrap(), 256, 4, &[1.0; 256])
            .unwrap();
        let overlay = OverlayFile {
            fingerprint: reader.fingerprint(),
            tuned_after_tokens: 2048,
            entries: vec![
                OverlayEntry::DenseBlocks {
                    tensor_name: "blk.0.attn_q.weight".into(),
                    width: 512,
                    rows: 4,
                    cold_blocks: vec![1],
                    bit1: b1.clone(),
                },
                OverlayEntry::MoeExperts {
                    tensor_name: "blk.0.ffn_up_exps.weight".into(),
                    width: 256,
                    rows: 4,
                    total_experts: 3,
                    cold_experts: vec![(2, e1.clone())],
                },
            ],
        };
        overlay.save_atomic(&ovl_path).unwrap();
        let loaded = OverlayFile::load_verified(&ovl_path, &reader.fingerprint()).unwrap();
        assert_eq!(loaded.tuned_after_tokens, 2048);
        assert_eq!(loaded.entries.len(), 2);
        assert_eq!(loaded, overlay);

        let _ = fs::remove_file(&vault_path);
        let _ = fs::remove_file(&ovl_path);
    }

    #[test]
    fn rejects_truncated_overlay_header_and_scales() {
        let vault_path =
            std::env::temp_dir().join(format!("palito-ovl-bad-{}.gguf", std::process::id()));
        let ovl_path = vault_path.with_extension("gguf.autotune.overlay");
        write_synthetic_gguf(&vault_path);
        let fp = VaultFingerprint::from_file(&vault_path).unwrap();

        fs::write(&ovl_path, b"PLTOVL01\x01\x00").unwrap();
        let err = OverlayFile::load_verified(&ovl_path, &fp).unwrap_err();
        assert!(err.to_string().contains("truncated"), "{err}");

        // Also test truncating mid-Bit1Matrix payload (inside scales).
        let b1 = Bit1Matrix::quantize(&vec![0.5f32; 256 * 4], 256, 4, &[1.0; 256]).unwrap();
        let valid = OverlayFile {
            fingerprint: fp,
            tuned_after_tokens: 100,
            entries: vec![OverlayEntry::DenseBlocks {
                tensor_name: "blk.0.attn_q.weight".into(),
                width: 512,
                rows: 4,
                cold_blocks: vec![0],
                bit1: b1,
            }],
        };
        valid.save_atomic(&ovl_path).unwrap();
        let raw = fs::read(&ovl_path).unwrap();
        fs::write(&ovl_path, &raw[..raw.len() - 10]).unwrap();
        let err = OverlayFile::load_verified(&ovl_path, &fp).unwrap_err();
        assert!(err.to_string().contains("truncated"), "{err}");

        let _ = fs::remove_file(&vault_path);
        let _ = fs::remove_file(&ovl_path);
    }

    #[test]
    fn packed_q4_0_surgical_reads_preserve_packed_bytes_and_shrink_capacity() {
        let vault_path =
            std::env::temp_dir().join(format!("palito-ovl-q4-{}.gguf", std::process::id()));
        write_synthetic_packed_q4_0_gguf(&vault_path);

        let full = Gguf::open(&vault_path, false).unwrap();
        let reader = VaultReader::open(&vault_path).unwrap();

        // Dense blocks [0, 2] (non-contiguous) from a 3-block [768, 4] Q4_0 tensor.
        let mem_blocks = full.tensors["blk.0.attn_q.weight"]
            .extract_col_blocks(&[0, 2], 256)
            .unwrap();
        let disk_blocks = reader
            .read_dense_col_blocks("blk.0.attn_q.weight", &[0, 2])
            .unwrap();
        assert_eq!(mem_blocks.dims, vec![512, 4]);
        assert_eq!(disk_blocks.dims, vec![512, 4]);
        // Q4_0: 512 / 32 * 18 * 4 = 1152 bytes exact.
        assert_eq!(mem_blocks.allocated_bytes(), 1152);
        assert_eq!(disk_blocks.allocated_bytes(), 1152);
        match (&mem_blocks.storage, &disk_blocks.storage) {
            (Storage::Packed { kind: k1, bytes: b1 }, Storage::Packed { kind: k2, bytes: b2 }) => {
                assert_eq!(*k1, 2);
                assert_eq!(*k2, 2);
                assert_eq!(b1, b2);
            }
            _ => panic!("expected Packed Q4_0 storage without unpacking"),
        }

        // MoE expert 1 from a [256, 4, 3] Q4_0 tensor.
        let mem_exp = full.tensors["blk.0.ffn_up_exps.weight"]
            .slice_expert(1)
            .unwrap();
        let disk_exp = reader
            .read_moe_expert("blk.0.ffn_up_exps.weight", 1)
            .unwrap();
        assert_eq!(mem_exp.dims, vec![256, 4]);
        assert_eq!(disk_exp.dims, vec![256, 4]);
        // Q4_0: 256 / 32 * 18 * 4 = 576 bytes exact.
        assert_eq!(mem_exp.allocated_bytes(), 576);
        assert_eq!(disk_exp.allocated_bytes(), 576);
        match (&mem_exp.storage, &disk_exp.storage) {
            (Storage::Packed { kind: k1, bytes: b1 }, Storage::Packed { kind: k2, bytes: b2 }) => {
                assert_eq!(*k1, 2);
                assert_eq!(*k2, 2);
                assert_eq!(b1, b2);
            }
            _ => panic!("expected Packed Q4_0 storage without unpacking"),
        }

        let _ = fs::remove_file(&vault_path);
    }

    #[test]
    fn vault_reader_detects_modified_or_unlinked_vault_on_surgical_read() {
        let vault_path =
            std::env::temp_dir().join(format!("palito-ovl-mut-{}.gguf", std::process::id()));
        write_synthetic_gguf(&vault_path);

        let reader = VaultReader::open(&vault_path).unwrap();
        assert!(reader.read_moe_expert("blk.0.ffn_up_exps.weight", 0).is_ok());

        // Replace Vault with different content -> fingerprint mismatch error.
        let mut modified = fs::read(&vault_path).unwrap();
        modified.push(0x42);
        fs::write(&vault_path, modified).unwrap();
        let err = reader
            .read_moe_expert("blk.0.ffn_up_exps.weight", 0)
            .err()
            .expect("expected fingerprint mismatch");
        assert!(err.to_string().contains("Vault fingerprint mismatch"), "{err}");

        // Unlink Vault -> I/O error (not hidden by a stale open FD).
        fs::remove_file(&vault_path).unwrap();
        let err = reader
            .read_dense_col_blocks("blk.0.attn_q.weight", &[0])
            .err()
            .expect("expected missing Vault error");
        assert!(matches!(err, Error::Io(_)), "expected Error::Io, got {err}");
    }

    #[test]
    fn overlay_rejects_fingerprint_mismatch_and_aligns_bit1_payloads() {
        let vault_path =
            std::env::temp_dir().join(format!("palito-ovl-align-{}.gguf", std::process::id()));
        let ovl_path = vault_path.with_extension("gguf.autotune.overlay");
        write_synthetic_gguf(&vault_path);
        let fp = VaultFingerprint::from_file(&vault_path).unwrap();

        let b1 = Bit1Matrix::quantize(&vec![0.25f32; 256 * 4], 256, 4, &[1.0; 256]).unwrap();
        let overlay = OverlayFile {
            fingerprint: fp,
            tuned_after_tokens: 512,
            entries: vec![OverlayEntry::DenseBlocks {
                tensor_name: "blk.0.attn_q.weight".into(),
                width: 512,
                rows: 4,
                cold_blocks: vec![1],
                bit1: b1.clone(),
            }],
        };
        overlay.save_atomic(&ovl_path).unwrap();

        // Check that the Bit1Matrix payload starts on a 128-byte aligned offset.
        let raw = fs::read(&ovl_path).unwrap();
        let mut encoded_bit1 = Vec::new();
        b1.encode(&mut encoded_bit1);
        let payload_offset = raw.len() - encoded_bit1.len();
        assert_eq!(payload_offset % PAYLOAD_ALIGN, 0);
        assert_eq!(&raw[payload_offset..], encoded_bit1.as_slice());

        // Check fingerprint mismatch rejection.
        let wrong_fp = VaultFingerprint {
            file_bytes: fp.file_bytes,
            header_hash: fp.header_hash ^ 1,
        };
        let err = OverlayFile::load_verified(&ovl_path, &wrong_fp).unwrap_err();
        assert!(err.to_string().contains("Vault fingerprint mismatch"), "{err}");

        let _ = fs::remove_file(&vault_path);
        let _ = fs::remove_file(&ovl_path);
    }

    #[test]
    fn rejects_non_finite_f16_scales_in_overlay() {
        let vault_path =
            std::env::temp_dir().join(format!("palito-ovl-nan-{}.gguf", std::process::id()));
        let ovl_path = vault_path.with_extension("gguf.autotune.overlay");
        write_synthetic_gguf(&vault_path);
        let fp = VaultFingerprint::from_file(&vault_path).unwrap();

        let b1 = Bit1Matrix::quantize(&vec![0.25f32; 256 * 4], 256, 4, &[1.0; 256]).unwrap();
        let overlay = OverlayFile {
            fingerprint: fp,
            tuned_after_tokens: 512,
            entries: vec![OverlayEntry::DenseBlocks {
                tensor_name: "blk.0.attn_q.weight".into(),
                width: 512,
                rows: 4,
                cold_blocks: vec![1],
                bit1: b1.clone(),
            }],
        };
        overlay.save_atomic(&ovl_path).unwrap();

        let raw = fs::read(&ovl_path).unwrap();
        let mut encoded_bit1 = Vec::new();
        b1.encode(&mut encoded_bit1);
        let payload_offset = raw.len() - encoded_bit1.len();

        // Corrupt col_scales[0] to +Inf (0x7c00).
        let mut inf_raw = raw.clone();
        inf_raw[payload_offset..payload_offset + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
        fs::write(&ovl_path, &inf_raw).unwrap();
        let err = OverlayFile::load_verified(&ovl_path, &fp).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "expected Invalid, got {err}");
        assert!(err.to_string().contains("non-finite"), "{err}");

        // Corrupt row_block_scales[0] (at offset 256 * 2 = 512) to NaN (0x7e00).
        let mut nan_raw = raw.clone();
        nan_raw[payload_offset + 512..payload_offset + 514]
            .copy_from_slice(&0x7e00u16.to_le_bytes());
        fs::write(&ovl_path, &nan_raw).unwrap();
        let err = OverlayFile::load_verified(&ovl_path, &fp).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "expected Invalid, got {err}");
        assert!(err.to_string().contains("non-finite"), "{err}");

        let _ = fs::remove_file(&vault_path);
        let _ = fs::remove_file(&ovl_path);
    }

    #[test]
    fn rejects_duplicate_cold_blocks_and_cold_experts() {
        let vault_path =
            std::env::temp_dir().join(format!("palito-ovl-dup-{}.gguf", std::process::id()));
        let ovl_path = vault_path.with_extension("gguf.autotune.overlay");
        write_synthetic_gguf(&vault_path);
        let fp = VaultFingerprint::from_file(&vault_path).unwrap();

        let b2 = Bit1Matrix::quantize(&vec![0.25f32; 512 * 4], 512, 4, &[1.0; 512]).unwrap();
        let dup_dense = OverlayFile {
            fingerprint: fp,
            tuned_after_tokens: 100,
            entries: vec![OverlayEntry::DenseBlocks {
                tensor_name: "blk.0.attn_q.weight".into(),
                width: 512,
                rows: 4,
                cold_blocks: vec![0, 0],
                bit1: b2.clone(),
            }],
        };
        let err = dup_dense.save_atomic(&ovl_path).unwrap_err();
        assert!(err.to_string().contains("duplicate"), "{err}");

        // Also test load_verified rejecting duplicate cold_blocks from a patched file on disk.
        let valid_dense = OverlayFile {
            fingerprint: fp,
            tuned_after_tokens: 100,
            entries: vec![OverlayEntry::DenseBlocks {
                tensor_name: "blk.0.attn_q.weight".into(),
                width: 512,
                rows: 4,
                cold_blocks: vec![0, 1],
                bit1: b2,
            }],
        };
        valid_dense.save_atomic(&ovl_path).unwrap();
        let mut raw = fs::read(&ovl_path).unwrap();
        // Locate the [0u16, 1u16] cold_blocks sequence right after cold_count=2u32.
        let needle = [2u8, 0, 0, 0, 0, 0, 1, 0];
        let pos = raw
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("cold_blocks header");
        raw[pos + 6..pos + 8].copy_from_slice(&0u16.to_le_bytes()); // [0, 0]
        fs::write(&ovl_path, &raw).unwrap();
        let err = OverlayFile::load_verified(&ovl_path, &fp).unwrap_err();
        assert!(err.to_string().contains("duplicate"), "{err}");

        // Duplicate cold_experts on serialize and load_verified.
        let e1 = Bit1Matrix::quantize(&vec![0.25f32; 256 * 4], 256, 4, &[1.0; 256]).unwrap();
        let dup_moe = OverlayFile {
            fingerprint: fp,
            tuned_after_tokens: 100,
            entries: vec![OverlayEntry::MoeExperts {
                tensor_name: "blk.0.ffn_up_exps.weight".into(),
                width: 256,
                rows: 4,
                total_experts: 3,
                cold_experts: vec![(1, e1.clone()), (1, e1.clone())],
            }],
        };
        let err = dup_moe.save_atomic(&ovl_path).unwrap_err();
        assert!(err.to_string().contains("duplicate"), "{err}");

        let valid_moe = OverlayFile {
            fingerprint: fp,
            tuned_after_tokens: 100,
            entries: vec![OverlayEntry::MoeExperts {
                tensor_name: "blk.0.ffn_up_exps.weight".into(),
                width: 256,
                rows: 4,
                total_experts: 3,
                cold_experts: vec![(1, e1.clone()), (2, e1.clone())],
            }],
        };
        valid_moe.save_atomic(&ovl_path).unwrap();
        let mut raw_moe = fs::read(&ovl_path).unwrap();
        let mut encoded_e1 = Vec::new();
        e1.encode(&mut encoded_e1);
        // Second expert_idx (2u16) sits immediately before the alignment padding for the second Bit1Matrix.
        // Specifically: first Bit1Matrix ends right before the second expert_idx.
        let first_payload_pos = raw_moe
            .windows(encoded_e1.len())
            .position(|w| w == encoded_e1.as_slice())
            .expect("first expert payload");
        let second_idx_pos = first_payload_pos + encoded_e1.len();
        assert_eq!(
            u16::from_le_bytes([raw_moe[second_idx_pos], raw_moe[second_idx_pos + 1]]),
            2
        );
        raw_moe[second_idx_pos..second_idx_pos + 2].copy_from_slice(&1u16.to_le_bytes());
        fs::write(&ovl_path, &raw_moe).unwrap();
        let err = OverlayFile::load_verified(&ovl_path, &fp).unwrap_err();
        assert!(err.to_string().contains("duplicate"), "{err}");

        let _ = fs::remove_file(&vault_path);
        let _ = fs::remove_file(&ovl_path);
    }
}
