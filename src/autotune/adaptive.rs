use crate::autotune::BIT1_BLOCK_COLS;
use crate::autotune::bit1::Bit1Matrix;
use crate::autotune::overlay::{OverlayEntry, VaultReader};
use crate::gguf::Tensor;
use crate::{Error, Result};

/// Adaptive 2D dense projection: zero-overhead pass-through when `Untuned`,
/// or a contiguous hot `Tensor` + cold `Bit1Matrix` split at 256-column boundaries when `Tuned`.
pub(crate) enum AdaptiveDense {
    Untuned(Tensor),
    Tuned {
        hot: Option<Tensor>,
        hot_blocks: Vec<u16>,
        cold: Bit1Matrix,
        cold_blocks: Vec<u16>,
        width: usize,
        rows: usize,
    },
}

impl AdaptiveDense {
    pub(crate) fn from_tensor(tensor: Tensor) -> Self {
        Self::Untuned(tensor)
    }

    pub(crate) fn as_untuned(&self) -> Option<&Tensor> {
        match self {
            Self::Untuned(t) => Some(t),
            Self::Tuned { .. } => None,
        }
    }

    pub(crate) fn supports_autotune(&self) -> bool {
        match self {
            Self::Untuned(t) => t.supports_autotune(),
            Self::Tuned { .. } => false,
        }
    }

    pub(crate) fn dims(&self) -> (usize, usize) {
        match self {
            Self::Untuned(t) => (t.dims[0], t.dims[1]),
            Self::Tuned { width, rows, .. } => (*width, *rows),
        }
    }

    pub(crate) fn cold_blocks(&self) -> &[u16] {
        match self {
            Self::Untuned(_) => &[],
            Self::Tuned { cold_blocks, .. } => cold_blocks,
        }
    }

    pub(crate) fn multiply(
        &self,
        input: &[f32],
        count: usize,
        output: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        match self {
            Self::Untuned(t) => t.multiply_direct(input, count, output),
            Self::Tuned {
                hot,
                hot_blocks,
                cold,
                cold_blocks,
                width,
                rows,
            } => {
                if count == 0 {
                    return;
                }
                let out_len = count * *rows;
                output[..out_len].fill(0.0);

                if let Some(hot_tensor) = hot
                    && !hot_blocks.is_empty()
                {
                    let hot_cols = hot_blocks.len() * BIT1_BLOCK_COLS;
                    let needed = count * hot_cols;
                    if scratch.len() < needed {
                        scratch.resize(needed, 0.0);
                    }
                    gather_col_blocks(input, *width, count, hot_blocks, &mut scratch[..needed]);
                    hot_tensor.multiply_direct(&scratch[..needed], count, &mut output[..out_len]);
                }

                if !cold_blocks.is_empty() {
                    let cold_cols = cold_blocks.len() * BIT1_BLOCK_COLS;
                    let needed = count * cold_cols;
                    if scratch.len() < needed {
                        scratch.resize(needed, 0.0);
                    }
                    gather_col_blocks(input, *width, count, cold_blocks, &mut scratch[..needed]);
                    cold.multiply_add(&scratch[..needed], count, &mut output[..out_len]);
                }
            }
        }
    }

    pub(crate) fn apply_cold_blocks(
        &mut self,
        cold_blocks: Vec<u16>,
        bit1: Bit1Matrix,
    ) -> Result<()> {
        let tensor = match self {
            Self::Untuned(t) => t,
            Self::Tuned { .. } => {
                return Err(Error::Invalid(
                    "cannot apply cold blocks to an already-tuned dense projection".into(),
                ));
            }
        };
        let [width, rows] = tensor.dims[..] else {
            return Err(Error::Invalid(
                "AdaptiveDense::apply_cold_blocks requires a 2D tensor".into(),
            ));
        };
        if width < 512 || !width.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 {
            return Err(Error::Invalid(format!(
                "AdaptiveDense::apply_cold_blocks unsupported shape ({width}x{rows})"
            )));
        }
        if cold_blocks.is_empty() {
            return Err(Error::Invalid(
                "AdaptiveDense::apply_cold_blocks requires at least one cold block".into(),
            ));
        }
        let total_blocks = width / BIT1_BLOCK_COLS;
        let mut is_cold = vec![false; total_blocks];
        for &b in &cold_blocks {
            if (b as usize) >= total_blocks {
                return Err(Error::Invalid(format!(
                    "cold block {b} out of bounds (total_blocks={total_blocks})"
                )));
            }
            if is_cold[b as usize] {
                return Err(Error::Invalid(format!(
                    "duplicate cold block index {b}"
                )));
            }
            is_cold[b as usize] = true;
        }
        let expected_cols = cold_blocks.len() * BIT1_BLOCK_COLS;
        if bit1.cols() != expected_cols || bit1.rows() != rows {
            return Err(Error::Invalid(format!(
                "Bit1Matrix shape ({}x{}) does not match expected ({expected_cols}x{rows})",
                bit1.cols(),
                bit1.rows()
            )));
        }

        let hot_blocks: Vec<u16> = (0..total_blocks)
            .filter(|&b| !is_cold[b])
            .map(|b| b as u16)
            .collect();
        let hot = if hot_blocks.is_empty() {
            None
        } else {
            Some(tensor.extract_col_blocks(&hot_blocks, BIT1_BLOCK_COLS)?)
        };

        *self = Self::Tuned {
            hot,
            hot_blocks,
            cold: bit1,
            cold_blocks,
            width,
            rows,
        };
        Ok(())
    }

    pub(crate) fn demote_blocks(
        &mut self,
        cold_blocks: &[u16],
        col_energy: &[f64],
    ) -> Result<(Vec<u16>, Bit1Matrix)> {
        let tensor = match self {
            Self::Untuned(t) => t,
            Self::Tuned { .. } => {
                return Err(Error::Invalid(
                    "cannot demote blocks on an already-tuned dense projection".into(),
                ));
            }
        };
        let [width, rows] = tensor.dims[..] else {
            return Err(Error::Invalid(
                "AdaptiveDense::demote_blocks requires a 2D tensor".into(),
            ));
        };
        if width < 512 || !width.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 {
            return Err(Error::Invalid(format!(
                "AdaptiveDense::demote_blocks unsupported shape ({width}x{rows})"
            )));
        }
        if col_energy.len() != width {
            return Err(Error::Invalid(format!(
                "AdaptiveDense::demote_blocks col_energy length ({}) != width ({width})",
                col_energy.len()
            )));
        }
        if cold_blocks.is_empty() {
            return Err(Error::Invalid(
                "AdaptiveDense::demote_blocks requires at least one cold block".into(),
            ));
        }

        let cold_tensor = tensor.extract_col_blocks(cold_blocks, BIT1_BLOCK_COLS)?;
        let weights_f32 = cold_tensor.to_f32_vec()?;
        drop(cold_tensor);

        let mut cold_energy = Vec::with_capacity(cold_blocks.len() * BIT1_BLOCK_COLS);
        for &b in cold_blocks {
            let start = (b as usize) * BIT1_BLOCK_COLS;
            cold_energy.extend_from_slice(&col_energy[start..start + BIT1_BLOCK_COLS]);
        }

        let bit1 = Bit1Matrix::quantize(
            &weights_f32,
            cold_blocks.len() * BIT1_BLOCK_COLS,
            rows,
            &cold_energy,
        )?;
        let cold_vec = cold_blocks.to_vec();
        self.apply_cold_blocks(cold_vec.clone(), bit1.clone())?;
        Ok((cold_vec, bit1))
    }

    pub(crate) fn heal_blocks(
        &mut self,
        heal: &[u16],
        vault: &VaultReader,
        tensor_name: &str,
    ) -> Result<usize> {
        let (hot, hot_blocks, cold, cold_blocks, width, rows) = match self {
            Self::Untuned(_) => return Ok(0),
            Self::Tuned {
                hot,
                hot_blocks,
                cold,
                cold_blocks,
                width,
                rows,
            } => (hot, hot_blocks, cold, cold_blocks, *width, *rows),
        };

        let mut remaining_positions = Vec::with_capacity(cold_blocks.len());
        let mut remaining_cold = Vec::with_capacity(cold_blocks.len());
        let mut healed_blocks = Vec::new();
        for (pos, &b) in cold_blocks.iter().enumerate() {
            if heal.contains(&b) {
                healed_blocks.push(b);
            } else {
                remaining_positions.push(pos);
                remaining_cold.push(b);
            }
        }
        if healed_blocks.is_empty() {
            return Ok(0);
        }

        let mut new_hot_blocks = hot_blocks.clone();
        new_hot_blocks.extend_from_slice(&healed_blocks);
        new_hot_blocks.sort_unstable();
        new_hot_blocks.dedup();

        let (accelerated, int8_kernels) = hot
            .as_ref()
            .map(|t| (t.accelerated, t.int8_kernels))
            .unwrap_or_else(|| (crate::kernels::avx2_available(), false));

        // Surgical Vault read BEFORE mutating `self` so an I/O or fingerprint failure
        // leaves existing cold Bit1Matrix weights completely intact.
        let mut new_hot = vault.read_dense_col_blocks(tensor_name, &new_hot_blocks)?;
        new_hot.accelerated = accelerated;
        new_hot.int8_kernels = int8_kernels;

        let healed_count = healed_blocks.len();
        if remaining_cold.is_empty() {
            debug_assert_eq!(new_hot.dims, vec![width, rows]);
            *self = Self::Untuned(new_hot);
        } else {
            let new_cold = cold.extract_subblocks(&remaining_positions);
            *hot = Some(new_hot);
            *hot_blocks = new_hot_blocks;
            *cold = new_cold;
            *cold_blocks = remaining_cold;
        }
        Ok(healed_count)
    }

    pub(crate) fn to_overlay_entry(&self, tensor_name: &str) -> Option<OverlayEntry> {
        match self {
            Self::Untuned(_) => None,
            Self::Tuned {
                cold,
                cold_blocks,
                width,
                rows,
                ..
            } => {
                if cold_blocks.is_empty() {
                    return None;
                }
                Some(OverlayEntry::DenseBlocks {
                    tensor_name: tensor_name.to_string(),
                    width: *width as u32,
                    rows: *rows as u32,
                    cold_blocks: cold_blocks.clone(),
                    bit1: cold.clone(),
                })
            }
        }
    }

    pub(crate) fn allocated_bytes(&self) -> u64 {
        match self {
            Self::Untuned(t) => t.allocated_bytes(),
            Self::Tuned { hot, cold, .. } => {
                hot.as_ref().map_or(0, Tensor::allocated_bytes) + cold.allocated_bytes()
            }
        }
    }
}

pub(crate) enum ExpertSlot {
    Hot(Tensor),
    Cold(Bit1Matrix),
}

/// Adaptive 3D MoE projection: zero-overhead pass-through when `Untuned`,
/// or per-expert `Hot(Tensor)` / `Cold(Bit1Matrix)` slots when `Tuned`.
pub(crate) enum AdaptiveMoe {
    Untuned(Tensor),
    Tuned {
        experts: Vec<ExpertSlot>,
        width: usize,
        rows: usize,
    },
}

impl AdaptiveMoe {
    pub(crate) fn from_tensor(tensor: Tensor) -> Self {
        Self::Untuned(tensor)
    }

    pub(crate) fn as_untuned(&self) -> Option<&Tensor> {
        match self {
            Self::Untuned(t) => Some(t),
            Self::Tuned { .. } => None,
        }
    }

    pub(crate) fn supports_autotune(&self) -> bool {
        match self {
            Self::Untuned(t) => t.supports_autotune(),
            Self::Tuned { .. } => false,
        }
    }

    pub(crate) fn dims(&self) -> (usize, usize, usize) {
        match self {
            Self::Untuned(t) => (t.dims[0], t.dims[1], t.dims[2]),
            Self::Tuned {
                experts,
                width,
                rows,
            } => (*width, *rows, experts.len()),
        }
    }

    pub(crate) fn has_cold_experts(&self) -> bool {
        match self {
            Self::Untuned(_) => false,
            Self::Tuned { experts, .. } => {
                experts.iter().any(|s| matches!(s, ExpertSlot::Cold(_)))
            }
        }
    }

    pub(crate) fn multiply_expert(&self, expert: usize, input: &[f32], output: &mut [f32]) {
        match self {
            Self::Untuned(t) => t.multiply_expert(expert, input, output),
            Self::Tuned { experts, .. } => match &experts[expert] {
                ExpertSlot::Hot(t) => t.multiply_direct(input, 1, output),
                ExpertSlot::Cold(b) => b.multiply(input, 1, output),
            },
        }
    }

    pub(crate) fn apply_cold_experts(&mut self, cold_experts: Vec<(u16, Bit1Matrix)>) -> Result<()> {
        if cold_experts.is_empty() {
            return Ok(());
        }
        let tensor = match self {
            Self::Untuned(t) => t,
            Self::Tuned { .. } => {
                return Err(Error::Invalid(
                    "cannot apply cold experts to an already-tuned MoE projection".into(),
                ));
            }
        };
        let [width, rows, total_experts] = tensor.dims[..] else {
            return Err(Error::Invalid(
                "AdaptiveMoe::apply_cold_experts requires a 3D tensor".into(),
            ));
        };
        if width == 0 || !width.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 || total_experts < 2 {
            return Err(Error::Invalid(format!(
                "AdaptiveMoe::apply_cold_experts unsupported shape ({width}x{rows}x{total_experts})"
            )));
        }

        let mut cold_map: Vec<Option<Bit1Matrix>> = vec![None; total_experts];
        for (idx, bit1) in cold_experts {
            let e = idx as usize;
            if e >= total_experts {
                return Err(Error::Invalid(format!(
                    "cold expert {idx} out of bounds (total_experts={total_experts})"
                )));
            }
            if cold_map[e].is_some() {
                return Err(Error::Invalid(format!(
                    "duplicate cold expert index {idx}"
                )));
            }
            if bit1.cols() != width || bit1.rows() != rows {
                return Err(Error::Invalid(format!(
                    "Bit1Matrix shape ({}x{}) does not match expert shape ({width}x{rows})",
                    bit1.cols(),
                    bit1.rows()
                )));
            }
            cold_map[e] = Some(bit1);
        }

        let mut experts = Vec::with_capacity(total_experts);
        for (e, slot) in cold_map.into_iter().enumerate() {
            if let Some(bit1) = slot {
                experts.push(ExpertSlot::Cold(bit1));
            } else {
                experts.push(ExpertSlot::Hot(tensor.slice_expert(e)?));
            }
        }

        *self = Self::Tuned {
            experts,
            width,
            rows,
        };
        Ok(())
    }

    pub(crate) fn demote_experts(
        &mut self,
        cold: &[usize],
        col_energy: &[f64],
    ) -> Result<Vec<(u16, Bit1Matrix)>> {
        let tensor = match self {
            Self::Untuned(t) => t,
            Self::Tuned { .. } => {
                return Err(Error::Invalid(
                    "cannot demote experts on an already-tuned MoE projection".into(),
                ));
            }
        };
        let [width, rows, total_experts] = tensor.dims[..] else {
            return Err(Error::Invalid(
                "AdaptiveMoe::demote_experts requires a 3D tensor".into(),
            ));
        };
        if width == 0 || !width.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 || total_experts < 2 {
            return Err(Error::Invalid(format!(
                "AdaptiveMoe::demote_experts unsupported shape ({width}x{rows}x{total_experts})"
            )));
        }
        if col_energy.len() != width {
            return Err(Error::Invalid(format!(
                "AdaptiveMoe::demote_experts col_energy length ({}) != width ({width})",
                col_energy.len()
            )));
        }
        if cold.is_empty() {
            return Ok(Vec::new());
        }

        let mut is_cold = vec![false; total_experts];
        for &e in cold {
            if e >= total_experts {
                return Err(Error::Invalid(format!(
                    "cold expert {e} out of bounds (total_experts={total_experts})"
                )));
            }
            is_cold[e] = true;
        }

        let mut experts = Vec::with_capacity(total_experts);
        let mut cold_entries = Vec::with_capacity(cold.len());
        for (e, &demote) in is_cold.iter().enumerate() {
            let exp_tensor = tensor.slice_expert(e)?;
            if demote {
                let weights_f32 = exp_tensor.to_f32_vec()?;
                drop(exp_tensor);
                let bit1 = Bit1Matrix::quantize(&weights_f32, width, rows, col_energy)?;
                let exp_u16 = u16::try_from(e)
                    .map_err(|_| Error::Invalid(format!("expert index {e} exceeds u16::MAX")))?;
                cold_entries.push((exp_u16, bit1.clone()));
                experts.push(ExpertSlot::Cold(bit1));
            } else {
                experts.push(ExpertSlot::Hot(exp_tensor));
            }
        }

        *self = Self::Tuned {
            experts,
            width,
            rows,
        };
        Ok(cold_entries)
    }

    pub(crate) fn heal_experts(
        &mut self,
        heal: &[usize],
        vault: &VaultReader,
        tensor_name: &str,
    ) -> Result<usize> {
        let experts = match self {
            Self::Untuned(_) => return Ok(0),
            Self::Tuned { experts, .. } => experts,
        };

        let to_heal: Vec<usize> = heal
            .iter()
            .copied()
            .filter(|&e| e < experts.len() && matches!(experts[e], ExpertSlot::Cold(_)))
            .collect();
        if to_heal.is_empty() {
            return Ok(0);
        }

        let (accelerated, int8_kernels) = experts
            .iter()
            .find_map(|s| match s {
                ExpertSlot::Hot(t) => Some((t.accelerated, t.int8_kernels)),
                ExpertSlot::Cold(_) => None,
            })
            .unwrap_or_else(|| (crate::kernels::avx2_available(), false));

        // Read all requested experts from Vault first so a failure leaves `self` intact.
        let mut restored = Vec::with_capacity(to_heal.len());
        for &e in &to_heal {
            let mut t = vault.read_moe_expert(tensor_name, e)?;
            t.accelerated = accelerated;
            t.int8_kernels = int8_kernels;
            restored.push((e, t));
        }

        let healed_count = restored.len();
        for (e, t) in restored {
            experts[e] = ExpertSlot::Hot(t);
        }
        Ok(healed_count)
    }

    pub(crate) fn to_overlay_entry(&self, tensor_name: &str) -> Option<OverlayEntry> {
        match self {
            Self::Untuned(_) => None,
            Self::Tuned {
                experts,
                width,
                rows,
            } => {
                let cold_experts: Vec<(u16, Bit1Matrix)> = experts
                    .iter()
                    .enumerate()
                    .filter_map(|(i, slot)| match slot {
                        ExpertSlot::Cold(b) => Some((i as u16, b.clone())),
                        ExpertSlot::Hot(_) => None,
                    })
                    .collect();
                if cold_experts.is_empty() {
                    return None;
                }
                Some(OverlayEntry::MoeExperts {
                    tensor_name: tensor_name.to_string(),
                    width: *width as u32,
                    rows: *rows as u32,
                    total_experts: experts.len() as u32,
                    cold_experts,
                })
            }
        }
    }

    pub(crate) fn allocated_bytes(&self) -> u64 {
        match self {
            Self::Untuned(t) => t.allocated_bytes(),
            Self::Tuned { experts, .. } => experts
                .iter()
                .map(|slot| match slot {
                    ExpertSlot::Hot(t) => t.allocated_bytes(),
                    ExpertSlot::Cold(b) => b.allocated_bytes(),
                })
                .sum(),
        }
    }
}

fn gather_col_blocks(
    input: &[f32],
    width: usize,
    count: usize,
    blocks: &[u16],
    dst: &mut [f32],
) {
    let dst_cols = blocks.len() * BIT1_BLOCK_COLS;
    for t in 0..count {
        let src_row = &input[t * width..(t + 1) * width];
        let dst_row = &mut dst[t * dst_cols..(t + 1) * dst_cols];
        for (i, &b) in blocks.iter().enumerate() {
            let src_start = (b as usize) * BIT1_BLOCK_COLS;
            let dst_start = i * BIT1_BLOCK_COLS;
            dst_row[dst_start..dst_start + BIT1_BLOCK_COLS]
                .copy_from_slice(&src_row[src_start..src_start + BIT1_BLOCK_COLS]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{QTIP2_KIND, QTIP3_KIND, Storage};
    use std::sync::{Arc, Mutex};

    fn dummy_tensor(dims: Vec<usize>, storage: Storage) -> Tensor {
        Tensor {
            dims,
            storage,
            accelerated: false,
            int8_kernels: false,
            block_elements: 32,
        }
    }

    #[test]
    fn supports_autotune_accepts_f32_and_q4_0_and_rejects_qtip_and_deferred() {
        let f32_dense = AdaptiveDense::from_tensor(dummy_tensor(
            vec![512, 4],
            Storage::F32(vec![0.0; 512 * 4]),
        ));
        assert!(f32_dense.supports_autotune());

        let q4_0_dense = AdaptiveDense::from_tensor(dummy_tensor(
            vec![512, 4],
            Storage::Packed {
                kind: 2, // GGML_TYPE_Q4_0
                bytes: vec![0u8; 64],
            },
        ));
        assert!(q4_0_dense.supports_autotune());

        let qtip3_dense = AdaptiveDense::from_tensor(dummy_tensor(
            vec![512, 4],
            Storage::Packed {
                kind: QTIP3_KIND,
                bytes: vec![0u8; 64],
            },
        ));
        assert!(!qtip3_dense.supports_autotune());

        let qtip2_moe = AdaptiveMoe::from_tensor(dummy_tensor(
            vec![256, 4, 2],
            Storage::Packed {
                kind: QTIP2_KIND,
                bytes: vec![0u8; 64],
            },
        ));
        assert!(!qtip2_moe.supports_autotune());

        let tmp = std::env::temp_dir().join(format!(
            "palito-adaptive-deferred-{}.bin",
            std::process::id()
        ));
        std::fs::write(&tmp, [0u8; 16]).unwrap();
        let file = Arc::new(Mutex::new(std::fs::File::open(&tmp).unwrap()));
        let deferred_dense = AdaptiveDense::from_tensor(dummy_tensor(
            vec![512, 4],
            Storage::DeferredPacked {
                file: Arc::clone(&file),
                kind: 2,
                offset: 0,
                length: 16,
                name: "blk.0.attn_q.weight".into(),
            },
        ));
        assert!(!deferred_dense.supports_autotune());

        let deferred_moe = AdaptiveMoe::from_tensor(dummy_tensor(
            vec![256, 4, 2],
            Storage::DeferredPacked {
                file,
                kind: 2,
                offset: 0,
                length: 16,
                name: "blk.0.ffn_gate_exps.weight".into(),
            },
        ));
        assert!(!deferred_moe.supports_autotune());

        let _ = std::fs::remove_file(&tmp);
    }
}
