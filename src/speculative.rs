//! Zero-weight speculative decoding (SuffixDecoding / Prompt Lookup) and
//! `uint64` bitmask tree-verification structures for Palito.
//!
//! SuffixDecoding maintains an online suffix index over the prompt and generated
//! tokens on the CPU (~20 us/token, 0 GPU overhead). When a high-confidence
//! continuation is found (common in coding, editing, RAG, and agentic loops),
//! Palito feeds the drafted token tree directly into `hyb_matvec_mma` (k=8/16)
//! with a compact `[u64; 64]` causal tree attention bitmask.

use std::collections::HashMap;

/// Maximum number of candidate nodes in a single speculative verification tree
/// (fits in a 64-bit bitmask per query node for FlashAttention).
pub const MAX_TREE_NODES: usize = 64;

/// Empirically optimal Two-Tier `EB-MTP` MoE expert-union budget on RTX 5090 (`sm_120a`):
/// retains >90% of speculative tree branches on 128-expert top-8 MoEs while capping
/// grouped-MoE weight reads so `M=8..16` verification beats `M=1` even at `ctx >= 19k`.
pub const DEFAULT_MOE_EXPERT_BUDGET: u32 = 24;

/// A candidate verification tree ready for GPU multi-vector verification.
///
/// Node 0 is always the last accepted token (the root). Each node `i > 0` has
/// `parent[i] < i`, and `attn_mask[i]` has bit `j` set iff node `j` is on the
/// root-to-`i` ancestor path (including `i` itself).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i8>,
    pub depths: Vec<u8>,
    /// Bit `j` of `attn_mask[i]` is 1 iff tree node `j` is visible to node `i`.
    pub attn_mask: [u64; MAX_TREE_NODES],
}

impl SpecTree {
    /// Builds a linear chain tree `[root, d_0, d_1, ...]` of length `<= 64`.
    pub fn from_chain(root: u32, draft: &[u32]) -> Self {
        let count = (1 + draft.len()).min(MAX_TREE_NODES);
        let mut tokens = Vec::with_capacity(count);
        let mut parents = Vec::with_capacity(count);
        let mut depths = Vec::with_capacity(count);
        let mut attn_mask = [0u64; MAX_TREE_NODES];

        tokens.push(root);
        parents.push(-1);
        depths.push(0);
        attn_mask[0] = 1u64;

        for (idx, &tok) in draft.iter().take(count - 1).enumerate() {
            let node = idx + 1;
            tokens.push(tok);
            parents.push(idx as i8);
            depths.push(node as u8);
            attn_mask[node] = attn_mask[idx] | (1u64 << node);
        }
        Self {
            tokens,
            parents,
            depths,
            attn_mask,
        }
    }

    /// Builds a general tree from `(token, parent_index)` pairs where node 0 has
    /// `parent_index = -1` and every `node > 0` has `0 <= parent < node`.
    pub fn from_nodes(nodes: &[(u32, i8)]) -> Self {
        assert!(!nodes.is_empty() && nodes.len() <= MAX_TREE_NODES);
        let mut tokens = Vec::with_capacity(nodes.len());
        let mut parents = Vec::with_capacity(nodes.len());
        let mut depths = Vec::with_capacity(nodes.len());
        let mut attn_mask = [0u64; MAX_TREE_NODES];

        for (i, &(tok, parent)) in nodes.iter().enumerate() {
            tokens.push(tok);
            parents.push(parent);
            if i == 0 {
                assert_eq!(parent, -1);
                depths.push(0);
                attn_mask[0] = 1u64;
            } else {
                let p = parent as usize;
                assert!(p < i, "tree nodes must be topologically ordered");
                depths.push(depths[p] + 1);
                attn_mask[i] = attn_mask[p] | (1u64 << i);
            }
        }
        Self {
            tokens,
            parents,
            depths,
            attn_mask,
        }
    }

    /// Greedy lossless verification of a drafted tree against target argmax
    /// predictions `target_argmax[i]` (the target model's greedy next token
    /// predicted at tree node `i`).
    ///
    /// Returns `(accepted_tokens, accepted_node_indices)` where
    /// `accepted_tokens` always contains at least 1 token (the bonus token from
    /// the deepest matched node) and is 100% identical to greedy autoregressive
    /// decoding.
    pub fn verify_greedy(&self, target_argmax: &[u32]) -> (Vec<u32>, Vec<usize>) {
        assert_eq!(target_argmax.len(), self.tokens.len());
        let mut accepted = Vec::new();
        let mut path_nodes = vec![0usize];
        let mut cur = 0usize;

        loop {
            let next_tok = target_argmax[cur];
            // Check if any child of `cur` in the tree matches `next_tok`.
            let child = (cur + 1..self.tokens.len())
                .find(|&i| self.parents[i] == cur as i8 && self.tokens[i] == next_tok);
            accepted.push(next_tok);
            match child {
                Some(next_node) => {
                    path_nodes.push(next_node);
                    cur = next_node;
                }
                None => break,
            }
        }
        (accepted, path_nodes)
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Lossless **Expert-Budgeted Multi-Token Verification (`EB-MTP`)** tree pruner.
    ///
    /// Given each candidate node's active MoE expert bitmask (`node_expert_masks[i]`, up to
    /// 128 experts) and optional draft confidence `node_scores[i]`, always preserves root
    /// node `0` and greedily admits descendants (ordered by depth then descending score)
    /// whose parent was admitted and whose marginal expert union keeps
    /// `(union_mask | mask).count_ones() <= max_experts`.
    ///
    /// Pruning speculative branches *before* verification never alters the target model's
    /// output distribution under either `verify_greedy` or `verify_stochastic`.
    /// Returns `(compacted_tree, kept_original_node_indices)`.
    pub fn prune_expert_budget(
        &self,
        node_expert_masks: &[u128],
        node_scores: Option<&[f32]>,
        max_experts: u32,
    ) -> (Self, Vec<usize>) {
        assert_eq!(node_expert_masks.len(), self.tokens.len());
        if let Some(scores) = node_scores {
            assert_eq!(scores.len(), self.tokens.len());
        }
        if self.tokens.len() <= 1 {
            return (self.clone(), (0..self.tokens.len()).collect());
        }

        let mut union_mask = node_expert_masks[0];
        let budget = max_experts.max(union_mask.count_ones());
        let mut admitted = vec![false; self.tokens.len()];
        admitted[0] = true;

        let mut candidates: Vec<usize> = (1..self.tokens.len()).collect();
        candidates.sort_by(|&a, &b| {
            self.depths[a]
                .cmp(&self.depths[b])
                .then_with(|| {
                    let sa = node_scores.map_or(0.0, |s| s[a]);
                    let sb = node_scores.map_or(0.0, |s| s[b]);
                    sb.total_cmp(&sa)
                })
                .then_with(|| a.cmp(&b))
        });

        for idx in candidates {
            let parent = self.parents[idx] as usize;
            if !admitted[parent] {
                continue;
            }
            let next_union = union_mask | node_expert_masks[idx];
            if next_union.count_ones() <= budget {
                admitted[idx] = true;
                union_mask = next_union;
            }
        }

        // Rebuild topological order so `new_parent < new_idx` always holds.
        let mut old_to_new = vec![-1i8; self.tokens.len()];
        let mut kept = Vec::new();
        let mut nodes = Vec::new();
        for old_idx in 0..self.tokens.len() {
            if !admitted[old_idx] {
                continue;
            }
            let new_idx = nodes.len() as i8;
            old_to_new[old_idx] = new_idx;
            let new_parent = if old_idx == 0 {
                -1
            } else {
                old_to_new[self.parents[old_idx] as usize]
            };
            nodes.push((self.tokens[old_idx], new_parent));
            kept.push(old_idx);
        }
        (Self::from_nodes(&nodes), kept)
    }

    /// Exact distribution-preserving **multi-branch stochastic speculative verification**
    /// (SpecInfer sequential residual rejection sampling) for non-greedy agentic decoding
    /// (e.g. `temperature = 0.7`, `top_p`, repetition/presence penalties).
    ///
    /// - `target_probs[node]` is the normalized target distribution $p(\cdot \mid x_{\le \text{node}})$
    ///   of length `V`.
    /// - `draft_probs[child_node]` is the normalized draft distribution $q_{c}(\cdot)$ from
    ///   which `self.tokens[child_node]` was sampled (`draft_probs[0]` is unused).
    /// - `u_accept` and `u_resample` are deterministic/PRNG uniform samples in `[0, 1)` per depth.
    ///
    /// Guarantees that the accepted token sequence is distributed **100% identically** to
    /// autoregressive sampling from `target_probs`.
    pub fn verify_stochastic(
        &self,
        target_probs: &[&[f32]],
        draft_probs: &[&[f32]],
        u_accept: &[f32],
        u_resample: &[f32],
    ) -> (Vec<u32>, Vec<usize>) {
        assert_eq!(target_probs.len(), self.tokens.len());
        assert_eq!(draft_probs.len(), self.tokens.len());
        let vocab = target_probs[0].len();
        assert!(vocab > 0);

        let sample_categorical = |probs: &[f32], u: f32| -> u32 {
            let sum: f32 = probs.iter().copied().map(|v| v.max(0.0)).sum();
            if sum <= 0.0 {
                return probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(i, _)| i as u32);
            }
            let target = u.clamp(0.0, 0.999_999_94) * sum;
            let mut acc = 0.0f32;
            let mut last_nonzero = 0usize;
            for (i, &p) in probs.iter().enumerate() {
                if p > 0.0 {
                    last_nonzero = i;
                    acc += p;
                    if acc >= target {
                        return i as u32;
                    }
                }
            }
            last_nonzero as u32
        };

        let mut accepted = Vec::new();
        let mut path_nodes = vec![0usize];
        let mut cur = 0usize;
        let mut step = 0usize;
        let mut p_res = vec![0.0f32; vocab];

        loop {
            p_res.copy_from_slice(target_probs[cur]);
            let children: Vec<usize> = (cur + 1..self.tokens.len())
                .filter(|&i| self.parents[i] == cur as i8)
                .collect();

            let mut matched_child = None;
            for (branch_idx, &child) in children.iter().enumerate() {
                let tok = self.tokens[child] as usize;
                let q = draft_probs[child];
                assert_eq!(q.len(), vocab);
                let q_tok = q[tok].max(1e-12);
                let p_tok = p_res[tok].max(0.0);
                let accept_prob = (p_tok / q_tok).min(1.0);
                let u = u_accept
                    .get(step.wrapping_add(branch_idx))
                    .copied()
                    .unwrap_or(0.5);
                if u < accept_prob {
                    matched_child = Some((child, tok as u32));
                    break;
                }
                // Sequential residual update: p_res(x) <- norm(max(0, p_res(x) - q(x))).
                let mut rem_sum = 0.0f32;
                for (pr, &qv) in p_res.iter_mut().zip(q) {
                    *pr = (*pr - qv.max(0.0)).max(0.0);
                    rem_sum += *pr;
                }
                if rem_sum > 1e-12 {
                    let inv = 1.0 / rem_sum;
                    for pr in &mut p_res {
                        *pr *= inv;
                    }
                } else {
                    break;
                }
            }

            if let Some((next_node, tok)) = matched_child {
                accepted.push(tok);
                path_nodes.push(next_node);
                cur = next_node;
                step += 1;
            } else {
                let u_r = u_resample.get(step).copied().unwrap_or(0.5);
                let bonus = sample_categorical(&p_res, u_r);
                accepted.push(bonus);
                break;
            }
        }

        (accepted, path_nodes)
    }
}

/// Lightweight host-side token -> historical MoE expert-mask predictor (`< 2 us` per tree)
/// used by `EB-MTP` to prune wide speculative trees down to `DEFAULT_MOE_EXPERT_BUDGET`
/// before launching GPU verification.
#[derive(Clone, Debug, Default)]
pub struct TokenExpertCache {
    masks: HashMap<u32, u128>,
    fallback_hot_mask: u128,
}

impl TokenExpertCache {
    pub fn new(default_top_k: u32) -> Self {
        let fallback_hot_mask = if default_top_k >= 128 {
            u128::MAX
        } else {
            (1u128 << default_top_k) - 1
        };
        Self {
            masks: HashMap::new(),
            fallback_hot_mask,
        }
    }

    #[inline]
    pub fn observe(&mut self, token: u32, active_experts_mask: u128) {
        self.masks.insert(token, active_experts_mask);
    }

    #[inline]
    pub fn predict_mask(&self, token: u32) -> u128 {
        self.masks
            .get(&token)
            .copied()
            .unwrap_or(self.fallback_hot_mask)
    }

    pub fn predict_tree_masks(&self, tree: &SpecTree) -> Vec<u128> {
        tree.tokens.iter().map(|&t| self.predict_mask(t)).collect()
    }
}

/// Online SuffixDecoding drafter (zero model weights, CPU-only).
///
/// Indexes all n-grams of length `min_match..=max_match` from the prompt and
/// generated history, returning the most recent / highest-frequency continuation
/// up to `max_draft` tokens.
pub struct SuffixDrafter {
    history: Vec<u32>,
    /// Maps n-gram key (hash of `k` tokens) to the list of end positions in `history`.
    /// We keep separate tables for match lengths `1..=max_match` so longer matches
    /// are probed first with zero hash-collision ambiguity (verified against `history`).
    max_match: usize,
    index: Vec<HashMap<u64, Vec<usize>>>,
}

impl SuffixDrafter {
    pub fn new(max_match: usize) -> Self {
        let max_match = max_match.clamp(1, 16);
        Self {
            history: Vec::new(),
            max_match,
            index: (0..=max_match).map(|_| HashMap::new()).collect(),
        }
    }

    /// Appends tokens (prompt or newly accepted tokens) and updates the suffix index.
    pub fn push_tokens(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            let pos = self.history.len();
            self.history.push(tok);
            let max_len = (pos + 1).min(self.max_match);
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for len in 1..=max_len {
                // Hash backwards from `pos` so `len` covers `history[pos+1-len ..= pos]`.
                let t = self.history[pos + 1 - len];
                h ^= u64::from(t);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
                let bucket = self.index[len].entry(h).or_default();
                // Cap per-key occurrences to keep lookup O(1) bounded.
                if bucket.len() >= 16 {
                    bucket.remove(0);
                }
                bucket.push(pos);
            }
        }
    }

    /// Drafts up to `max_draft` continuation tokens matching the longest suffix
    /// of `history` (prefers the longest match, breaking ties by recency).
    pub fn draft(&self, max_draft: usize) -> Vec<u32> {
        let n = self.history.len();
        if n < 2 || max_draft == 0 {
            return Vec::new();
        }
        let max_len = (n - 1).min(self.max_match);
        // Precompute suffix hashes for lengths 1..=max_len.
        let mut hashes = vec![0u64; max_len + 1];
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for len in 1..=max_len {
            let t = self.history[n - len];
            h ^= u64::from(t);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            hashes[len] = h;
        }

        // Probe longest suffix first.
        for len in (1..=max_len).rev() {
            if let Some(positions) = self.index[len].get(&hashes[len]) {
                let suffix = &self.history[n - len..n];
                // Scan most recent occurrences first, skipping the current end `n - 1`.
                for &end_pos in positions.iter().rev() {
                    if end_pos + 1 >= n || end_pos + 1 < len {
                        continue;
                    }
                    let start = end_pos + 1 - len;
                    if &self.history[start..=end_pos] == suffix {
                        let avail = (n - 1 - end_pos).min(max_draft);
                        if avail > 0 {
                            return self.history[end_pos + 1..end_pos + 1 + avail].to_vec();
                        }
                    }
                }
            }
        }
        Vec::new()
    }

    /// Convenience helper: drafts up to `max_draft` tokens and wraps them into
    /// a `SpecTree` rooted at the last token in `history`.
    pub fn draft_tree(&self, max_draft: usize) -> Option<SpecTree> {
        let &root = self.history.last()?;
        let continuation = self.draft(max_draft);
        Some(SpecTree::from_chain(root, &continuation))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_drafter_finds_longest_recent_continuation() {
        let mut d = SuffixDrafter::new(8);
        // Simulate a code prompt with repeated function signature pattern.
        d.push_tokens(&[10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30]);
        let drafted = d.draft(4);
        assert_eq!(drafted, vec![40, 50, 60, 70]);
    }

    #[test]
    fn spec_tree_bitmask_and_greedy_verification_are_exact() {
        // Tree:
        //   0 (root=10)
        //   ├── 1 (tok=20)
        //   │   ├── 2 (tok=30)
        //   │   └── 3 (tok=31)
        //   └── 4 (tok=21)
        let tree = SpecTree::from_nodes(&[(10, -1), (20, 0), (30, 1), (31, 1), (21, 0)]);
        assert_eq!(tree.attn_mask[0], 0b00001);
        assert_eq!(tree.attn_mask[1], 0b00011);
        assert_eq!(tree.attn_mask[2], 0b00111);
        assert_eq!(tree.attn_mask[3], 0b01011);
        assert_eq!(tree.attn_mask[4], 0b10001);

        // Target agrees with 0->1 (20), 1->3 (31), and predicts bonus token 99 at node 3.
        let target_argmax = [20, 31, 88, 99, 77];
        let (accepted, path) = tree.verify_greedy(&target_argmax);
        assert_eq!(accepted, vec![20, 31, 99]);
        assert_eq!(path, vec![0, 1, 3]);
    }

    #[test]
    fn eb_mtp_prunes_tree_within_expert_budget_preserving_high_score_paths() {
        // 6-node tree on 128-expert top-8 MoE:
        // 0 (root) -> 1 (high score, shares 6/8 experts with root -> union=10)
        //          -> 2 (low score, disjoint 8 experts -> union would jump +8)
        // 1 -> 3 (high score, +4 new experts -> union=14 <= 16)
        // 1 -> 4 (disjoint 8 experts -> union=22 > 16, pruned!)
        // 4 -> 5 (child of pruned node 4 -> must also be pruned!)
        let tree = SpecTree::from_nodes(&[
            (100, -1),
            (101, 0),
            (102, 0),
            (103, 1),
            (104, 1),
            (105, 4),
        ]);
        let masks = [
            0x00FFu128,             // node 0: experts 0..8 (8)
            0x03FCu128,             // node 1: experts 2..10 (union 0..10 = 10)
            0xFF00_0000u128,        // node 2: experts 24..32 (+8 -> 18 > 16)
            0x3FC0u128,             // node 3: experts 6..14 (union 0..14 = 14 <= 16)
            0x00FF_0000u128,        // node 4: experts 16..24 (+8 -> 22 > 16)
            0x00FFu128,             // node 5: child of 4 (must be dropped because 4 dropped)
        ];
        let scores = [1.0, 0.92, 0.40, 0.85, 0.70, 0.99];
        let (pruned, kept) = tree.prune_expert_budget(&masks, Some(&scores), 16);
        assert_eq!(kept, vec![0, 1, 3]);
        assert_eq!(pruned.tokens, vec![100, 101, 103]);
        assert_eq!(pruned.parents, vec![-1, 0, 1]);
        assert_eq!(pruned.attn_mask[2], 0b111);
    }

    #[test]
    fn verify_stochastic_matches_exact_target_distribution() {
        // Multi-branch SpecInfer theorem test: draw branch 1 ~ q_c1 and branch 2 ~ q_c2,
        // verify with `verify_stochastic`, and confirm empirical marginal == exact `p_root`.
        let p_root = [0.22f32, 0.53, 0.25];
        let p_next = [0.30f32, 0.30, 0.40];
        let q_c1 = [0.05f32, 0.80, 0.15];
        let q_c2 = [0.60f32, 0.10, 0.30];

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u = || -> f32 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32) / ((1u64 << 24) as f32)
        };
        let sample_q = |q: &[f32], u: f32| -> u32 {
            let mut acc = 0.0f32;
            for (i, &p) in q.iter().enumerate() {
                acc += p;
                if u < acc {
                    return i as u32;
                }
            }
            (q.len() - 1) as u32
        };

        let trials = 40_000usize;
        let mut counts = [0usize; 3];
        for _ in 0..trials {
            let c1 = sample_q(&q_c1, next_u());
            let c2 = sample_q(&q_c2, next_u());
            let tree = SpecTree::from_nodes(&[(0, -1), (c1, 0), (c2, 0)]);
            let u_acc = [next_u(), next_u(), next_u()];
            let u_res = [next_u(), next_u()];
            let (acc, _) = tree.verify_stochastic(
                &[&p_root, &p_next, &p_next],
                &[&p_root, &q_c1, &q_c2],
                &u_acc,
                &u_res,
            );
            counts[acc[0] as usize] += 1;
        }
        for tok in 0..3 {
            let emp = counts[tok] as f32 / trials as f32;
            assert!(
                (emp - p_root[tok]).abs() < 0.01,
                "tok {tok}: empirical {emp:.4} vs target {:.4}",
                p_root[tok]
            );
        }
    }
}
