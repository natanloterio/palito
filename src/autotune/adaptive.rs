use crate::autotune::BIT1_BLOCK_COLS;
use crate::autotune::bit1::Bit1Matrix;
use crate::autotune::overlay::{OverlayEntry, VaultReader};
use crate::gguf::{Storage, Tensor};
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

    pub(crate) fn supports_autotune_or_tuned(&self) -> bool {
        match self {
            Self::Untuned(t) => t.supports_autotune(),
            Self::Tuned { .. } => true,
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

    /// Progressively demotes any blocks in `target_cold` that are not already cold.
    /// When `self` is `Untuned`, transitions to `Tuned`. When `self` is already `Tuned`,
    /// extracts only the newly cold blocks from `hot`, quantizes them, merges with the
    /// existing `cold` `Bit1Matrix` without re-quantizing, and shrinks `hot` to fit.
    /// Returns the number of newly demoted blocks (`0` if all targets are already cold).
    pub(crate) fn demote_additional_blocks(
        &mut self,
        target_cold: &[u16],
        col_energy: &[f64],
    ) -> Result<usize> {
        if target_cold.is_empty() {
            return Ok(0);
        }
        let mut sorted_target = target_cold.to_vec();
        sorted_target.sort_unstable();
        sorted_target.dedup();

        match self {
            Self::Untuned(_) => {
                self.demote_blocks(&sorted_target, col_energy)?;
                Ok(sorted_target.len())
            }
            Self::Tuned {
                hot,
                hot_blocks,
                cold,
                cold_blocks,
                width,
                rows,
            } => {
                if col_energy.len() != *width {
                    return Err(Error::Invalid(format!(
                        "AdaptiveDense::demote_additional_blocks col_energy length ({}) != width ({width})",
                        col_energy.len()
                    )));
                }
                let total_blocks = *width / BIT1_BLOCK_COLS;
                let mut newly_cold = Vec::new();
                for &b in &sorted_target {
                    if (b as usize) >= total_blocks {
                        return Err(Error::Invalid(format!(
                            "cold block {b} out of bounds (total_blocks={total_blocks})"
                        )));
                    }
                    if !cold_blocks.contains(&b) {
                        newly_cold.push(b);
                    }
                }
                if newly_cold.is_empty() {
                    return Ok(0);
                }

                let hot_tensor = hot.as_ref().ok_or_else(|| {
                    Error::Invalid(
                        "AdaptiveDense::demote_additional_blocks missing hot tensor".into(),
                    )
                })?;

                let mut added_local_blocks = Vec::with_capacity(newly_cold.len());
                for &b in &newly_cold {
                    let pos = hot_blocks.iter().position(|&hb| hb == b).ok_or_else(|| {
                        Error::Invalid(format!(
                            "AdaptiveDense::demote_additional_blocks block {b} not present in hot_blocks"
                        ))
                    })?;
                    let pos_u16 = u16::try_from(pos).map_err(|_| {
                        Error::Invalid(format!("hot block position {pos} exceeds u16::MAX"))
                    })?;
                    added_local_blocks.push(pos_u16);
                }

                let added_tensor =
                    hot_tensor.extract_col_blocks(&added_local_blocks, BIT1_BLOCK_COLS)?;
                let weights_f32 = added_tensor.to_f32_vec()?;
                drop(added_tensor);

                let mut added_energy = Vec::with_capacity(newly_cold.len() * BIT1_BLOCK_COLS);
                for &b in &newly_cold {
                    let start = (b as usize) * BIT1_BLOCK_COLS;
                    added_energy.extend_from_slice(&col_energy[start..start + BIT1_BLOCK_COLS]);
                }
                let added_bit1 = Bit1Matrix::quantize(
                    &weights_f32,
                    newly_cold.len() * BIT1_BLOCK_COLS,
                    *rows,
                    &added_energy,
                )?;

                let (merged_cold_blocks, merged_cold) =
                    Bit1Matrix::merge_sorted_blocks(cold_blocks, cold, &newly_cold, &added_bit1)?;

                let mut remaining_hot_local =
                    Vec::with_capacity(hot_blocks.len().saturating_sub(newly_cold.len()));
                let mut remaining_hot_blocks =
                    Vec::with_capacity(hot_blocks.len().saturating_sub(newly_cold.len()));
                for (pos, &hb) in hot_blocks.iter().enumerate() {
                    if !newly_cold.contains(&hb) {
                        remaining_hot_local.push(pos as u16);
                        remaining_hot_blocks.push(hb);
                    }
                }
                let new_hot = if remaining_hot_local.is_empty() {
                    None
                } else {
                    Some(hot_tensor.extract_col_blocks(&remaining_hot_local, BIT1_BLOCK_COLS)?)
                };

                *hot = new_hot;
                *hot_blocks = remaining_hot_blocks;
                *cold = merged_cold;
                *cold_blocks = merged_cold_blocks;
                Ok(newly_cold.len())
            }
        }
    }

    /// Surgically heals every currently cold block from `vault`, restoring `Untuned` state.
    pub(crate) fn heal_all(&mut self, vault: &VaultReader, tensor_name: &str) -> Result<usize> {
        let all_cold = match self {
            Self::Untuned(_) => return Ok(0),
            Self::Tuned { cold_blocks, .. } => {
                if cold_blocks.is_empty() {
                    return Ok(0);
                }
                cold_blocks.clone()
            }
        };
        self.heal_blocks(&all_cold, vault, tensor_name)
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

    pub(crate) fn supports_autotune_or_tuned(&self) -> bool {
        match self {
            Self::Untuned(t) => t.supports_autotune(),
            Self::Tuned { .. } => true,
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

    pub(crate) fn is_expert_cold(&self, idx: usize) -> bool {
        match self {
            Self::Untuned(_) => false,
            Self::Tuned { experts, .. } => matches!(experts.get(idx), Some(ExpertSlot::Cold(_))),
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

    /// Progressively demotes any experts in `target_cold` that are not already `Cold`.
    /// Returns the indices of newly demoted experts.
    pub(crate) fn demote_additional_experts(
        &mut self,
        target_cold: &[usize],
        col_energy: &[f64],
    ) -> Result<Vec<usize>> {
        if target_cold.is_empty() {
            return Ok(Vec::new());
        }
        let mut sorted_target = target_cold.to_vec();
        sorted_target.sort_unstable();
        sorted_target.dedup();

        match self {
            Self::Untuned(_) => {
                let entries = self.demote_experts(&sorted_target, col_energy)?;
                Ok(entries.into_iter().map(|(idx, _)| idx as usize).collect())
            }
            Self::Tuned {
                experts,
                width,
                rows,
            } => {
                if col_energy.len() != *width {
                    return Err(Error::Invalid(format!(
                        "AdaptiveMoe::demote_additional_experts col_energy length ({}) != width ({width})",
                        col_energy.len()
                    )));
                }
                let mut newly_cold = Vec::new();
                for &e in &sorted_target {
                    if e >= experts.len() {
                        return Err(Error::Invalid(format!(
                            "cold expert {e} out of bounds (total_experts={})",
                            experts.len()
                        )));
                    }
                    if matches!(experts[e], ExpertSlot::Hot(_)) {
                        newly_cold.push(e);
                    }
                }
                if newly_cold.is_empty() {
                    return Ok(Vec::new());
                }

                let mut quantized = Vec::with_capacity(newly_cold.len());
                for &e in &newly_cold {
                    let ExpertSlot::Hot(exp_tensor) = &experts[e] else {
                        continue;
                    };
                    let weights_f32 = exp_tensor.to_f32_vec()?;
                    let bit1 = Bit1Matrix::quantize(&weights_f32, *width, *rows, col_energy)?;
                    quantized.push((e, bit1));
                }
                for (e, bit1) in quantized {
                    experts[e] = ExpertSlot::Cold(bit1);
                }
                Ok(newly_cold)
            }
        }
    }

    /// Surgically heals every currently cold expert from `vault`, returning the healed indices.
    pub(crate) fn heal_all(&mut self, vault: &VaultReader, tensor_name: &str) -> Result<Vec<usize>> {
        let cold_indices: Vec<usize> = match self {
            Self::Untuned(_) => return Ok(Vec::new()),
            Self::Tuned { experts, .. } => experts
                .iter()
                .enumerate()
                .filter_map(|(i, s)| matches!(s, ExpertSlot::Cold(_)).then_some(i))
                .collect(),
        };
        if cold_indices.is_empty() {
            if let Self::Tuned {
                experts,
                width,
                rows,
            } = self
            {
                let merged = reassemble_moe_tensor(experts, *width, *rows)?;
                *self = Self::Untuned(merged);
            }
            return Ok(Vec::new());
        }
        self.heal_experts(&cold_indices, vault, tensor_name)?;
        Ok(cold_indices)
    }

    pub(crate) fn heal_experts(
        &mut self,
        heal: &[usize],
        vault: &VaultReader,
        tensor_name: &str,
    ) -> Result<usize> {
        let (experts, width, rows) = match self {
            Self::Untuned(_) => return Ok(0),
            Self::Tuned {
                experts,
                width,
                rows,
            } => (experts, *width, *rows),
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

        let all_hot = experts.iter().all(|s| matches!(s, ExpertSlot::Hot(_)));
        if all_hot {
            let merged = reassemble_moe_tensor(experts, width, rows)?;
            *self = Self::Untuned(merged);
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

fn reassemble_moe_tensor(experts: &[ExpertSlot], width: usize, rows: usize) -> Result<Tensor> {
    let num_experts = experts.len();
    let Some(ExpertSlot::Hot(first)) = experts.first() else {
        return Err(Error::Invalid(
            "cannot reassemble MoE tensor without hot experts".into(),
        ));
    };
    let accelerated = first.accelerated;
    let int8_kernels = first.int8_kernels;
    let expert_elems = width
        .checked_mul(rows)
        .ok_or_else(|| Error::Invalid("MoE tensor reassembly element count overflow".into()))?;

    match &first.storage {
        Storage::F32(_) => {
            let total_elems = expert_elems
                .checked_mul(num_experts)
                .ok_or_else(|| Error::Invalid("MoE tensor reassembly total size overflow".into()))?;
            let mut values = Vec::with_capacity(total_elems);
            for slot in experts {
                let ExpertSlot::Hot(t) = slot else {
                    return Err(Error::Invalid(
                        "cannot reassemble MoE tensor with cold expert".into(),
                    ));
                };
                if t.dims != [width, rows] {
                    return Err(Error::Invalid(format!(
                        "MoE expert shape mismatch: expected [{width}, {rows}], got {:?}",
                        t.dims
                    )));
                }
                let Storage::F32(v) = &t.storage else {
                    return Err(Error::Invalid(
                        "MoE expert storage variant mismatch during F32 reassembly".into(),
                    ));
                };
                if v.len() != expert_elems {
                    return Err(Error::Invalid(
                        "F32 MoE expert storage length mismatch during reassembly".into(),
                    ));
                }
                values.extend_from_slice(v);
            }
            values.shrink_to_fit();
            Ok(Tensor {
                dims: vec![width, rows, num_experts],
                storage: Storage::F32(values),
                accelerated,
                int8_kernels,
                block_elements: total_elems,
            })
        }
        Storage::Packed { kind, .. } => {
            let kind = *kind;
            let (gguf_block, gguf_size, _) = crate::gguf::layout(kind)?;
            if !width.is_multiple_of(gguf_block) {
                return Err(Error::Invalid(format!(
                    "MoE tensor width ({width}) is not divisible by GGUF block size ({gguf_block})"
                )));
            }
            let expert_bytes = (expert_elems / gguf_block)
                .checked_mul(gguf_size)
                .ok_or_else(|| Error::Invalid("MoE tensor reassembly byte size overflow".into()))?;
            let total_bytes = expert_bytes
                .checked_mul(num_experts)
                .ok_or_else(|| {
                    Error::Invalid("MoE tensor reassembly total byte size overflow".into())
                })?;
            let mut bytes = Vec::with_capacity(total_bytes);
            for slot in experts {
                let ExpertSlot::Hot(t) = slot else {
                    return Err(Error::Invalid(
                        "cannot reassemble MoE tensor with cold expert".into(),
                    ));
                };
                if t.dims != [width, rows] {
                    return Err(Error::Invalid(format!(
                        "MoE expert shape mismatch: expected [{width}, {rows}], got {:?}",
                        t.dims
                    )));
                }
                let Storage::Packed { kind: k, bytes: b } = &t.storage else {
                    return Err(Error::Invalid(
                        "MoE expert storage variant mismatch during Packed reassembly".into(),
                    ));
                };
                if *k != kind || b.len() != expert_bytes {
                    return Err(Error::Invalid(
                        "packed MoE expert kind or byte length mismatch during reassembly".into(),
                    ));
                }
                bytes.extend_from_slice(b);
            }
            bytes.shrink_to_fit();
            Ok(Tensor {
                dims: vec![width, rows, num_experts],
                storage: Storage::Packed { kind, bytes },
                accelerated,
                int8_kernels,
                block_elements: gguf_block,
            })
        }
        Storage::DeferredPacked { .. } => Err(Error::Invalid(
            "cannot reassemble deferred packed MoE tensor".into(),
        )),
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
    use crate::gguf::{QTIP2_KIND, QTIP3_KIND};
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
        let path = Arc::new(tmp.clone());
        let deferred_dense = AdaptiveDense::from_tensor(dummy_tensor(
            vec![512, 4],
            Storage::DeferredPacked {
                file: Arc::clone(&file),
                path: Arc::clone(&path),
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
                path,
                kind: 2,
                offset: 0,
                length: 16,
                name: "blk.0.ffn_gate_exps.weight".into(),
            },
        ));
        assert!(!deferred_moe.supports_autotune());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn adaptive_dense_progressive_demotion_preserves_existing_cold_and_shrinks_hot() {
        let width = 1024usize;
        let rows = 8usize;
        let weights: Vec<f32> = (0..rows * width)
            .map(|i| ((i as f32) * 0.023).sin() * 0.4)
            .collect();
        let energy1: Vec<f64> = (0..width).map(|c| 1.0 + (c % 11) as f64).collect();
        let mut dense = AdaptiveDense::from_tensor(dummy_tensor(
            vec![width, rows],
            Storage::F32(weights),
        ));
        let b0 = dense.allocated_bytes();

        // Demote block 3 first.
        assert_eq!(dense.demote_additional_blocks(&[3], &energy1).unwrap(), 1);
        assert_eq!(dense.cold_blocks(), &[3]);
        let b25 = dense.allocated_bytes();
        assert!(b25 < b0);
        let cold_after_step1 = match &dense {
            AdaptiveDense::Tuned { cold, .. } => cold.clone(),
            AdaptiveDense::Untuned(_) => panic!("expected Tuned"),
        };

        // Demote [1, 3] with different energy; block 3 must NOT be re-quantized.
        let energy2: Vec<f64> = (0..width).map(|c| 10.0 + (c % 7) as f64).collect();
        assert_eq!(dense.demote_additional_blocks(&[1, 3], &energy2).unwrap(), 1);
        assert_eq!(dense.cold_blocks(), &[1, 3]);
        let b50 = dense.allocated_bytes();
        assert!(b50 < b25);
        match &dense {
            AdaptiveDense::Tuned {
                cold,
                hot_blocks,
                cold_blocks,
                ..
            } => {
                assert_eq!(cold_blocks, &[1, 3]);
                assert_eq!(hot_blocks, &[0, 2]);
                // Position 1 in merged cold is block 3, which must match cold_after_step1 verbatim.
                assert_eq!(cold.extract_subblocks(&[1]), cold_after_step1);
            }
            AdaptiveDense::Untuned(_) => panic!("expected Tuned"),
        }

        // Calling with subset [3] is a no-op.
        assert_eq!(dense.demote_additional_blocks(&[3], &energy2).unwrap(), 0);
        assert_eq!(dense.allocated_bytes(), b50);
    }

    fn write_moe_vault_gguf(path: &std::path::Path) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes()); // version 3
        bytes.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
        bytes.extend_from_slice(&0u64.to_le_bytes()); // 0 metadata

        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };

        let dims: [u64; 3] = [256, 256, 4];
        let elems = (dims[0] * dims[1] * dims[2]) as usize;
        let mut data = Vec::new();

        // Tensor 0: F32 [256, 256, 4]
        push_str(&mut bytes, "blk.0.ffn_gate_exps.weight");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        for d in dims {
            bytes.extend_from_slice(&d.to_le_bytes());
        }
        bytes.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
        for i in 0..elems {
            let v = (((i * 7 + 3) % 29) as f32 - 14.0) * 0.01;
            data.extend_from_slice(&v.to_le_bytes());
        }

        // Tensor 1: Q4_0 [256, 256, 4]
        while !data.len().is_multiple_of(32) {
            data.push(0);
        }
        push_str(&mut bytes, "blk.0.ffn_up_exps.weight");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        for d in dims {
            bytes.extend_from_slice(&d.to_le_bytes());
        }
        bytes.extend_from_slice(&2u32.to_le_bytes()); // GGML_TYPE_Q4_0
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
        let n_blocks = elems / 32;
        for b in 0..n_blocks {
            let scale = half::f16::from_f32(0.05 + (b % 13) as f32 * 0.01);
            data.extend_from_slice(&scale.to_bits().to_le_bytes());
            for j in 0..16u8 {
                let lo = ((b as u8).wrapping_add(j)) & 0x0f;
                let hi = ((b as u8).wrapping_mul(3).wrapping_add(j)) & 0x0f;
                data.push(lo | (hi << 4));
            }
        }

        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        bytes.extend_from_slice(&data);
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn adaptive_moe_collapses_back_to_untuned_when_all_cold_experts_are_healed() {
        let vault_path = std::env::temp_dir().join(format!(
            "palito-adaptive-moe-collapse-{}.gguf",
            std::process::id()
        ));
        write_moe_vault_gguf(&vault_path);

        let mut full = crate::gguf::Gguf::open(&vault_path, false).unwrap();
        let vault = VaultReader::open(&vault_path).unwrap();
        let energy = vec![1.0f64; 256];

        let input: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.031).sin() * 0.5).collect();
        let active_experts = [0usize, 2usize];
        let expert_offsets = [0usize, 1usize, 1usize, 2usize, 2usize];
        let assign_tokens = [0u32, 0u32];

        // Case 1: F32 tensor healed via `heal_experts` with all cold indices
        {
            let name = "blk.0.ffn_gate_exps.weight";
            let orig = full.tensors.remove(name).unwrap();
            let orig_dims = orig.dims.clone();
            let orig_block_elements = orig.block_elements;
            let orig_accelerated = orig.accelerated;
            let orig_int8_kernels = orig.int8_kernels;
            let mut expected_inter = vec![0.0f32; 2 * 256];
            let mut expected_down = vec![0.0f32; 2 * 256];
            let mut q_scratch =
                crate::kernels::MoeQuantScratch::new(true, true, true, true, 1, 2, 256, 256);
            Tensor::multiply_experts_grouped(
                &orig,
                &orig,
                &orig,
                &input,
                1,
                &active_experts,
                &expert_offsets,
                &assign_tokens,
                false,
                &mut expected_inter,
                &mut expected_down,
                &mut q_scratch,
            );

            let mut moe = AdaptiveMoe::from_tensor(orig);
            moe.demote_experts(&[1, 3], &energy).unwrap();
            assert!(moe.as_untuned().is_none());
            assert!(!moe.supports_autotune());

            assert_eq!(moe.heal_experts(&[1, 3], &vault, name).unwrap(), 2);
            assert!(moe.as_untuned().is_some());
            assert!(moe.supports_autotune());

            let collapsed = moe.as_untuned().unwrap();
            assert_eq!(collapsed.dims, orig_dims);
            assert_eq!(collapsed.block_elements, orig_block_elements);
            assert_eq!(collapsed.accelerated, orig_accelerated);
            assert_eq!(collapsed.int8_kernels, orig_int8_kernels);

            let mut actual_inter = vec![0.0f32; 2 * 256];
            let mut actual_down = vec![0.0f32; 2 * 256];
            Tensor::multiply_experts_grouped(
                collapsed,
                collapsed,
                collapsed,
                &input,
                1,
                &active_experts,
                &expert_offsets,
                &assign_tokens,
                false,
                &mut actual_inter,
                &mut actual_down,
                &mut q_scratch,
            );
            assert_eq!(actual_down, expected_down);
        }

        // Case 2: Packed Q4_0 tensor healed via `heal_all`
        {
            let name = "blk.0.ffn_up_exps.weight";
            let orig = full.tensors.remove(name).unwrap();
            let orig_dims = orig.dims.clone();
            let orig_block_elements = orig.block_elements;
            let orig_accelerated = orig.accelerated;
            let orig_int8_kernels = orig.int8_kernels;
            let mut expected_inter = vec![0.0f32; 2 * 256];
            let mut expected_down = vec![0.0f32; 2 * 256];
            let mut q_scratch =
                crate::kernels::MoeQuantScratch::new(true, true, true, true, 1, 2, 256, 256);
            Tensor::multiply_experts_grouped(
                &orig,
                &orig,
                &orig,
                &input,
                1,
                &active_experts,
                &expert_offsets,
                &assign_tokens,
                false,
                &mut expected_inter,
                &mut expected_down,
                &mut q_scratch,
            );

            let mut moe = AdaptiveMoe::from_tensor(orig);
            moe.demote_experts(&[0, 2], &energy).unwrap();
            assert!(moe.as_untuned().is_none());
            assert!(!moe.supports_autotune());

            assert_eq!(moe.heal_all(&vault, name).unwrap(), vec![0, 2]);
            assert!(moe.as_untuned().is_some());
            assert!(moe.supports_autotune());

            let collapsed = moe.as_untuned().unwrap();
            assert_eq!(collapsed.dims, orig_dims);
            assert_eq!(collapsed.block_elements, orig_block_elements);
            assert_eq!(collapsed.accelerated, orig_accelerated);
            assert_eq!(collapsed.int8_kernels, orig_int8_kernels);

            let mut actual_inter = vec![0.0f32; 2 * 256];
            let mut actual_down = vec![0.0f32; 2 * 256];
            Tensor::multiply_experts_grouped(
                collapsed,
                collapsed,
                collapsed,
                &input,
                1,
                &active_experts,
                &expert_offsets,
                &assign_tokens,
                false,
                &mut actual_inter,
                &mut actual_down,
                &mut q_scratch,
            );
            assert_eq!(actual_down, expected_down);
        }

        let _ = std::fs::remove_file(&vault_path);
    }
}
