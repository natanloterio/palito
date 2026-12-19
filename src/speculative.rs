//! Zero-weight speculative decoding (SuffixDecoding / Prompt Lookup) and
//! `uint64` bitmask tree-verification structures for Palito.
//!
//! SuffixDecoding maintains an online suffix index over the prompt and generated
//! tokens on the CPU (~20 us/token, 0 GPU overhead). When a high-confidence
//! continuation is found (common in coding, editing, RAG, and agentic loops),
//! Palito feeds the drafted token tree directly into `hyb_matvec_mma` (k=8/16)
//! with a compact `[u64; 64]` causal tree attention bitmask.

use crate::Result;
use std::collections::HashMap;

/// Maximum number of candidate nodes in a single speculative verification tree
/// (fits in a 64-bit bitmask per query node for FlashAttention).
pub const MAX_TREE_NODES: usize = 64;

/// Empirically optimal Two-Tier `EB-MTP` MoE expert-union budget on RTX 5090 (`sm_120a`):
/// retains >90% of speculative tree branches on 128-384 expert top-8 MoEs while capping
/// grouped-MoE weight reads so `M=8..16` verification beats `M=1` even at `ctx >= 19k`.
pub const DEFAULT_MOE_EXPERT_BUDGET: u32 = 24;

/// Number of `u64` words in a 384-bit MoE expert bitmask (`6 * 64 = 384` experts).
pub const EXPERT_MASK_WORDS: usize = 6;

/// Population count of a 384-bit expert bitmask `[u64; 6]`.
#[inline]
pub const fn mask384_popcount(m: [u64; 6]) -> u32 {
    m[0].count_ones()
        + m[1].count_ones()
        + m[2].count_ones()
        + m[3].count_ones()
        + m[4].count_ones()
        + m[5].count_ones()
}

/// Bitwise OR of two 384-bit expert bitmasks.
#[inline]
pub const fn mask384_or(a: [u64; 6], b: [u64; 6]) -> [u64; 6] {
    [
        a[0] | b[0],
        a[1] | b[1],
        a[2] | b[2],
        a[3] | b[3],
        a[4] | b[4],
        a[5] | b[5],
    ]
}

/// Bitwise `a & !b` of two 384-bit expert bitmasks (e.g., `mask_m & !resident_mask`).
#[inline]
pub const fn mask384_and_not(a: [u64; 6], b: [u64; 6]) -> [u64; 6] {
    [
        a[0] & !b[0],
        a[1] & !b[1],
        a[2] & !b[2],
        a[3] & !b[3],
        a[4] & !b[4],
        a[5] & !b[5],
    ]
}

/// Returns `true` iff all 384 bits of `m` are zero.
#[inline]
pub const fn mask384_is_zero(m: [u64; 6]) -> bool {
    (m[0] | m[1] | m[2] | m[3] | m[4] | m[5]) == 0
}

/// Widens a 128-bit expert mask into a 384-bit `[u64; 6]` mask.
#[inline]
pub const fn mask384_from_u128(m: u128) -> [u64; 6] {
    [m as u64, (m >> 64) as u64, 0, 0, 0, 0]
}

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

    /// Drafted nodes `1..=chain_len()` that form a chain below the root.
    pub fn chain_len(&self) -> usize {
        (1..self.parents.len())
            .take_while(|&i| self.parents[i] == i as i8 - 1)
            .count()
    }

    /// Whether the nodes form a single chain (every node the child of the previous one).
    pub fn is_chain(&self) -> bool {
        self.chain_len() + 1 == self.len()
    }

    /// [`Self::verify_greedy`] cut to what may be emitted: at most `remaining` tokens,
    /// ending at the first token for which `is_stop` holds (that token is included).
    ///
    /// `path_nodes[i]` is the tree node whose K/V row belongs at `position + i`; the last
    /// emitted token is the next root and has no row yet.
    pub fn accept_greedy(
        &self,
        target_argmax: &[u32],
        remaining: usize,
        is_stop: impl Fn(u32) -> bool,
    ) -> AcceptedPath {
        let (mut tokens, mut path_nodes) = self.verify_greedy(target_argmax);
        let stop = tokens.iter().take(remaining).position(|&t| is_stop(t));
        let keep = stop.map_or(remaining.min(tokens.len()), |i| i + 1);
        tokens.truncate(keep);
        path_nodes.truncate(keep);
        AcceptedPath {
            tokens,
            path_nodes,
            stopped: stop.is_some(),
        }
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
    /// 384 experts) and optional draft confidence `node_scores[i]`, always preserves root
    /// node `0` and greedily admits descendants (ordered by depth then descending score)
    /// whose parent was admitted and whose marginal expert union keeps
    /// `popcount(union_mask | mask) <= max_experts`.
    ///
    /// Pruning speculative branches *before* verification never alters the target model's
    /// output distribution under either `verify_greedy` or `verify_stochastic`.
    /// Returns `(compacted_tree, kept_original_node_indices)`.
    pub fn prune_expert_budget(
        &self,
        node_expert_masks: &[[u64; 6]],
        node_scores: Option<&[f32]>,
        max_experts: u32,
    ) -> (Self, Vec<usize>) {
        self.prune_expert_budget_cache_aware(
            node_expert_masks,
            node_scores,
            &[u64::MAX; 6],
            384,
            max_experts,
        )
    }

    /// Cache-aware 384-bit lossless `EB-MTP` tree pruner gating draft admission on both the
    /// cold-miss union budget `e_cold_max` (experts not in `resident_mask`) and the total
    /// active-expert union budget `e_total_max`.
    ///
    /// Root node `0` is ALWAYS unconditionally admitted even if its cold misses exceed
    /// `e_cold_max` (100% lossless target distribution guarantee). Hot experts (in
    /// `resident_mask`) add 0 to the cold union and are admitted for free up to `e_total_max`.
    pub fn prune_expert_budget_cache_aware(
        &self,
        node_expert_masks: &[[u64; 6]],
        node_scores: Option<&[f32]>,
        resident_mask: &[u64; 6],
        e_cold_max: usize,
        e_total_max: u32,
    ) -> (Self, Vec<usize>) {
        assert_eq!(node_expert_masks.len(), self.tokens.len());
        if let Some(scores) = node_scores {
            assert_eq!(scores.len(), self.tokens.len());
        }
        if self.tokens.len() <= 1 {
            return (self.clone(), (0..self.tokens.len()).collect());
        }

        let mut total_union = node_expert_masks[0];
        let mut cold_union = mask384_and_not(node_expert_masks[0], *resident_mask);
        let eff_total_budget = e_total_max.max(mask384_popcount(total_union));
        let eff_cold_budget = (e_cold_max.min(384) as u32).max(mask384_popcount(cold_union));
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
            let next_total = mask384_or(total_union, node_expert_masks[idx]);
            let cold_m = mask384_and_not(node_expert_masks[idx], *resident_mask);
            let next_cold = mask384_or(cold_union, cold_m);
            if mask384_popcount(next_cold) <= eff_cold_budget
                && mask384_popcount(next_total) <= eff_total_budget
            {
                admitted[idx] = true;
                total_union = next_total;
                cold_union = next_cold;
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
    /// - `u_accept` holds uniform samples in `[0, 1)`, one consumed per accept test in
    ///   traversal order; every non-root node is tested at most once, so `len() - 1`
    ///   samples always suffice. `u_resample` holds one sample per depth.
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
        // Sharing a uniform between a sibling test and the next depth would correlate
        // the two decisions and skew the joint distribution.
        let mut accept_tests = 0usize;
        let mut p_res = vec![0.0f32; vocab];

        loop {
            p_res.copy_from_slice(target_probs[cur]);
            let children: Vec<usize> = (cur + 1..self.tokens.len())
                .filter(|&i| self.parents[i] == cur as i8)
                .collect();

            let mut matched_child = None;
            for &child in &children {
                let tok = self.tokens[child] as usize;
                let q = draft_probs[child];
                assert_eq!(q.len(), vocab);
                let q_tok = q[tok].max(1e-12);
                let p_tok = p_res[tok].max(0.0);
                let accept_prob = (p_tok / q_tok).min(1.0);
                let u = u_accept.get(accept_tests).copied().unwrap_or(0.5);
                accept_tests += 1;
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

/// Tokens emitted by one verification step, see [`SpecTree::accept_greedy`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcceptedPath {
    pub tokens: Vec<u32>,
    /// Same length as `tokens`, starting at the root node 0.
    pub path_nodes: Vec<usize>,
    pub stopped: bool,
}

/// The two best draft candidates at one depth, with their draft probabilities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftLevel {
    pub main: u32,
    pub alt: u32,
    pub p_main: f32,
    pub p_alt: f32,
}

/// Relative verification cost used to pick a tree shape. One root-only step costs 1.
#[derive(Clone, Copy, Debug)]
pub struct TreeCost {
    /// Added per verified node.
    pub node: f32,
    /// Added once if the tree branches (trees need more launches per layer than chains).
    pub branch: f32,
    pub max_nodes: usize,
}

impl TreeCost {
    /// Estimated from the exp-006 breakdown of Qwen3-8B PLT1 on an RTX 5090: drafting takes
    /// about 0.6 ms and verification 3.9 ms at about 5 nodes and 4.5 ms at 8. The small-batch
    /// PLT1 kernels switch from 8- to 16-token variants past 8 nodes, hence `max_nodes`.
    pub const PLT1_DENSE: Self = Self {
        node: 0.06,
        branch: 0.05,
        max_nodes: 8,
    };
}

/// Builds the verification tree with the best expected tokens per unit of cost: a prefix of
/// the greedy draft chain plus the second-best candidate at some of its depths.
///
/// Second candidates come from logits the chain computes anyway, so they need no extra draft
/// step and never enter the draft K/V cache. The chain takes nodes `0..=m`, so its rows use
/// the same attention layout as [`SpecTree::from_chain`], and accepting it moves no K/V row.
pub fn plan_draft_tree(root: u32, levels: &[DraftLevel], cost: TreeCost) -> SpecTree {
    let max_drafted = cost.max_nodes.clamp(1, MAX_TREE_NODES) - 1;
    let levels = &levels[..levels.len().min(max_drafted)];
    let probability = |p: f32| if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.0 };

    let mut best_rate = f32::NEG_INFINITY;
    let mut best_chain = 0usize;
    let mut best_alts: Vec<usize> = Vec::new();
    let mut expected_chain = 1.0f32;
    let mut reach = 1.0f32;
    // Depths whose second candidate is usable, most likely first.
    let mut alts: Vec<(f32, usize)> = Vec::new();
    for (depth, level) in levels.iter().enumerate() {
        if level.alt != level.main {
            alts.push((reach * probability(level.p_alt), depth));
            alts.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        }
        reach *= probability(level.p_main);
        expected_chain += reach;
        let chain = depth + 1;
        let mut expected = expected_chain;
        for used in 0..=alts.len().min(max_drafted - chain) {
            if used > 0 {
                expected += alts[used - 1].0;
            }
            let branch = if used > 0 { cost.branch } else { 0.0 };
            let rate = expected / (1.0 + branch + cost.node * (chain + used) as f32);
            if rate > best_rate {
                best_rate = rate;
                best_chain = chain;
                best_alts = alts[..used].iter().map(|&(_, d)| d).collect();
            }
        }
    }
    best_alts.sort_unstable();

    let mut nodes: Vec<(u32, i8)> = vec![(root, -1)];
    nodes.extend((0..best_chain).map(|d| (levels[d].main, d as i8)));
    nodes.extend(best_alts.iter().map(|&d| (levels[d].alt, d as i8)));
    SpecTree::from_nodes(&nodes)
}

/// Next draft chain length after `accepted` of the `planned` verified chain tokens matched
/// (`planned <= drafted`).
pub fn next_draft_len(drafted: usize, planned: usize, accepted: usize, max: usize) -> usize {
    let min = max.min(3);
    if accepted < planned {
        (accepted + 2).clamp(min, max)
    } else if planned < drafted {
        // The shape was cut for low confidence, so a longer draft would not be used.
        drafted.clamp(min, max)
    } else {
        (drafted + 2).clamp(min, max)
    }
}

/// Device side of the speculative loop [`speculate`].
///
/// Rows `0..position` of the target and draft K/V caches always hold the same committed
/// tokens; the current root is the first token without a row.
pub trait TreeSpeculator {
    /// Up to `count` draft levels continuing the root at `position`.
    fn draft_levels(&mut self, position: usize, count: usize) -> Result<Vec<DraftLevel>>;
    /// Evaluates `tree` with its root at `position`; returns the target argmax of every node.
    fn verify_tree(&mut self, tree: &SpecTree, position: usize) -> Result<Vec<u32>>;
    /// Keeps only the rows of `accepted.path_nodes`, moved to `position..`.
    fn commit(&mut self, tree: &SpecTree, accepted: &AcceptedPath, position: usize) -> Result<()>;
    /// Feeds committed tokens to the drafter. `draft_next` tells whether the next step drafts.
    fn ingest(&mut self, accepted: &[u32], position: usize, draft_next: bool) -> Result<()>;
}

/// Limits and shape policy of one [`speculate`] run.
pub struct SpeculateOptions {
    /// Longest drafted chain per step (`1..=15`).
    pub max_draft: usize,
    /// Tokens still to emit. The caller keeps `position + remaining <= context`.
    pub remaining: usize,
    /// `None` verifies the whole greedy chain; `Some` lets [`plan_draft_tree`] pick the shape.
    pub tree: Option<TreeCost>,
    /// Stops speculating when the last window of steps emitted too few tokens.
    pub give_up: Option<GiveUp>,
}

/// Ends [`speculate`] early when `steps` consecutive steps average fewer than
/// `min_tokens_per_step` tokens, so the caller can continue without speculation.
#[derive(Clone, Copy, Debug)]
pub struct GiveUp {
    pub steps: usize,
    pub min_tokens_per_step: f32,
}

/// Shortest suffix-index continuation preferred over the draft model.
const MIN_SUFFIX_DRAFT: usize = 3;

/// Greedy speculative decoding after `root`, whose K/V row would be `position`. `sink`
/// receives exactly the tokens that token-by-token greedy decoding emits. Returns how many of
/// `options.remaining` were not emitted because of `options.give_up`; 0 after a stop token.
pub fn speculate<D: TreeSpeculator>(
    device: &mut D,
    suffix: &mut SuffixDrafter,
    mut root: u32,
    mut position: usize,
    options: &SpeculateOptions,
    is_stop: impl Fn(u32) -> bool,
    sink: &mut dyn FnMut(u32) -> Result<()>,
) -> Result<usize> {
    let max_draft = options.max_draft.clamp(1, 15);
    let mut remaining = options.remaining;
    let mut draft_len = max_draft.min(4);
    // The last token of a step is the target's own, so drafting `remaining - 1` is enough
    // and the tree never needs more K/V rows than there are tokens left.
    let budget = |remaining: usize| max_draft.min(remaining.saturating_sub(1));
    let mut continuation = suffix.draft(budget(remaining));
    let (mut window_steps, mut window_tokens) = (0usize, 0usize);
    while remaining > 0 {
        let from_suffix = continuation.len() >= MIN_SUFFIX_DRAFT;
        let mut drafted = 0usize;
        let tree = if from_suffix {
            SpecTree::from_chain(root, &continuation)
        } else {
            drafted = draft_len.min(budget(remaining));
            let levels = if drafted > 0 {
                device.draft_levels(position, drafted)?
            } else {
                Vec::new()
            };
            match options.tree {
                Some(cost) => {
                    let cost = TreeCost {
                        max_nodes: cost.max_nodes.min(remaining),
                        ..cost
                    };
                    plan_draft_tree(root, &levels, cost)
                }
                None => {
                    let chain: Vec<u32> = levels.iter().map(|l| l.main).collect();
                    SpecTree::from_chain(root, &chain)
                }
            }
        };
        let target = device.verify_tree(&tree, position)?;
        let accepted = tree.accept_greedy(&target, remaining, &is_stop);
        device.commit(&tree, &accepted, position)?;
        if !from_suffix && drafted > 0 {
            let chain = tree.chain_len();
            let matched = accepted.path_nodes[1..]
                .iter()
                .filter(|&&node| node <= chain)
                .count();
            draft_len = next_draft_len(drafted, chain, matched, max_draft);
        }
        suffix.push_tokens(&accepted.tokens);
        remaining -= accepted.tokens.len();
        let done = accepted.stopped || remaining == 0;
        if !done {
            continuation = suffix.draft(budget(remaining));
            let draft_next = continuation.len() < MIN_SUFFIX_DRAFT;
            // Queued before `sink` so the device works while the host streams.
            device.ingest(&accepted.tokens, position, draft_next)?;
        }
        for &token in &accepted.tokens {
            sink(token)?;
        }
        if done {
            return Ok(0);
        }
        position += accepted.tokens.len();
        root = *accepted.tokens.last().expect("every step emits a token");
        if let Some(limit) = options.give_up {
            window_steps += 1;
            window_tokens += accepted.tokens.len();
            if window_steps >= limit.steps {
                if (window_tokens as f32) < limit.min_tokens_per_step * window_steps as f32 {
                    return Ok(remaining);
                }
                (window_steps, window_tokens) = (0, 0);
            }
        }
    }
    Ok(remaining)
}

/// Token Recycling (arXiv 2408.08696) reduced to the two best successors per token: the
/// candidates the target model computed the last time it saw a token predict what follows it
/// now. Needs no draft model; the table grows by at most one entry per distinct token.
#[derive(Clone, Debug)]
pub struct TokenRecycler {
    successors: HashMap<u32, DraftLevel>,
    /// Moving averages of the predicted and observed first-draft hit rates. A successor seen
    /// in another context is less likely than its stored probability.
    predicted: f32,
    observed: f32,
}

impl Default for TokenRecycler {
    fn default() -> Self {
        Self {
            successors: HashMap::new(),
            predicted: 1.0,
            observed: 0.5,
        }
    }
}

impl TokenRecycler {
    /// Below this estimated hit rate a draft does not pay for a multi-token verification.
    const MIN_HIT: f32 = 0.2;
    /// Assumed probability of a successor known only from the text.
    const TEXT_SUCCESSOR: f32 = 0.5;

    /// Records the target's candidates after `token`.
    pub fn observe(&mut self, token: u32, candidates: DraftLevel) {
        self.successors.insert(token, candidates);
    }

    /// Records the successors in `tokens`, for text without known probabilities.
    pub fn observe_text(&mut self, tokens: &[u32]) {
        for pair in tokens.windows(2) {
            let next = pair[1];
            let entry = self.successors.entry(pair[0]).or_insert(DraftLevel {
                main: next,
                alt: next,
                p_main: Self::TEXT_SUCCESSOR,
                p_alt: 0.0,
            });
            if entry.main != next {
                *entry = DraftLevel {
                    main: next,
                    alt: entry.main,
                    p_main: Self::TEXT_SUCCESSOR,
                    p_alt: entry.p_main.min(1.0 - Self::TEXT_SUCCESSOR) * 0.5,
                };
            }
        }
    }

    fn trust(&self) -> f32 {
        (self.observed / self.predicted.max(1e-3)).clamp(0.05, 1.0)
    }

    /// Follows the best successors from `root`, with probabilities scaled by past accuracy.
    /// Empty if the first one is unknown or too unlikely.
    pub fn draft(&self, root: u32, count: usize) -> Vec<DraftLevel> {
        let trust = self.trust();
        let mut levels = Vec::with_capacity(count);
        let mut token = root;
        while levels.len() < count {
            let Some(next) = self.successors.get(&token) else {
                break;
            };
            token = next.main;
            levels.push(DraftLevel {
                p_main: next.p_main * trust,
                p_alt: next.p_alt * trust,
                ..*next
            });
        }
        if levels.first().is_some_and(|l| l.p_main < Self::MIN_HIT) {
            levels.clear();
        }
        levels
    }

    /// Compares the stored best successor of `root` with the token that followed.
    pub fn score(&mut self, root: u32, next: u32) {
        if let Some(known) = self.successors.get(&root) {
            let hit = if known.main == next { 1.0 } else { 0.0 };
            self.predicted += 0.05 * (known.p_main - self.predicted);
            self.observed += 0.05 * (hit - self.observed);
        }
    }
}

/// Lightweight host-side token -> historical 384-bit MoE expert-mask predictor (`< 2 us` per tree)
/// used by `EB-MTP` to prune wide speculative trees down to `DEFAULT_MOE_EXPERT_BUDGET` / `e_cold_max`
/// before launching GPU verification.
#[derive(Clone, Debug, Default)]
pub struct TokenExpertCache {
    masks: HashMap<u32, [u64; 6]>,
    fallback_hot_mask: [u64; 6],
}

impl TokenExpertCache {
    pub fn new(default_top_k: u32) -> Self {
        let mut fallback_hot_mask = [0u64; 6];
        let count = (default_top_k as usize).min(384);
        for e in 0..count {
            fallback_hot_mask[e / 64] |= 1u64 << (e % 64);
        }
        Self {
            masks: HashMap::new(),
            fallback_hot_mask,
        }
    }

    #[inline]
    pub fn observe(&mut self, token: u32, active_experts_mask: [u64; 6]) {
        self.masks.insert(token, active_experts_mask);
    }

    #[inline]
    pub fn predict_mask(&self, token: u32) -> [u64; 6] {
        self.masks
            .get(&token)
            .copied()
            .unwrap_or(self.fallback_hot_mask)
    }

    pub fn predict_tree_masks(&self, tree: &SpecTree) -> Vec<[u64; 6]> {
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
            mask384_from_u128(0x00FFu128),      // node 0: experts 0..8 (8)
            mask384_from_u128(0x03FCu128),      // node 1: experts 2..10 (union 0..10 = 10)
            mask384_from_u128(0xFF00_0000u128), // node 2: experts 24..32 (+8 -> 18 > 16)
            mask384_from_u128(0x3FC0u128),      // node 3: experts 6..14 (union 0..14 = 14 <= 16)
            mask384_from_u128(0x00FF_0000u128), // node 4: experts 16..24 (+8 -> 22 > 16)
            mask384_from_u128(0x00FFu128),      // node 5: child of 4 (must be dropped because 4 dropped)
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

    fn level(main: u32, p_main: f32, alt: u32, p_alt: f32) -> DraftLevel {
        DraftLevel { main, alt, p_main, p_alt }
    }

    #[test]
    fn second_branch_acceptance_returns_its_own_bonus_token_and_path() {
        // 0 -> 1 -> 2 is the chain; 3 and 4 are the second candidates of depths 0 and 1.
        let tree = SpecTree::from_nodes(&[(10, -1), (20, 0), (30, 1), (21, 0), (31, 1)]);
        assert_eq!(tree.chain_len(), 2);
        assert!(!tree.is_chain());
        assert!(SpecTree::from_chain(1, &[2, 3]).is_chain());
        assert!(SpecTree::from_chain(1, &[]).is_chain());
        // Second candidate at the root.
        let a = tree.accept_greedy(&[21, 0, 0, 77, 0], 9, |_| false);
        assert_eq!((a.tokens, a.path_nodes), (vec![21, 77], vec![0, 3]));
        // Second candidate one level down.
        let a = tree.accept_greedy(&[20, 31, 0, 0, 78], 9, |_| false);
        assert_eq!((a.tokens, a.path_nodes), (vec![20, 31, 78], vec![0, 1, 4]));
        // Full rejection still emits the target's token.
        let a = tree.accept_greedy(&[99, 0, 0, 0, 0], 9, |_| false);
        assert_eq!((a.tokens, a.path_nodes), (vec![99], vec![0]));
    }

    #[test]
    fn acceptance_is_cut_at_stop_tokens_and_at_the_remaining_budget() {
        let tree = SpecTree::from_chain(10, &[20, 30, 40]);
        let target = [20, 30, 40, 50];
        let a = tree.accept_greedy(&target, 9, |t| t == 30);
        assert_eq!((a.tokens, a.path_nodes), (vec![20, 30], vec![0, 1]));
        assert!(a.stopped);
        let a = tree.accept_greedy(&target, 1, |t| t == 30);
        assert_eq!((a.tokens, a.path_nodes), (vec![20], vec![0]));
        assert!(!a.stopped, "a stop token past the budget was not emitted");
    }

    #[test]
    fn plan_prefers_chains_when_confident_and_branches_when_split() {
        let cost = TreeCost::PLT1_DENSE;
        let sure: Vec<_> = (0..7).map(|d| level(d, 0.98, 100 + d, 0.01)).collect();
        let tree = plan_draft_tree(1, &sure, cost);
        assert!(tree.is_chain());
        assert_eq!(tree.len(), 8);

        let split: Vec<_> = (0..4).map(|d| level(d, 0.5, 100 + d, 0.45)).collect();
        let tree = plan_draft_tree(1, &split, cost);
        assert!(tree.len() <= cost.max_nodes);
        let chain = tree.chain_len();
        assert!(chain + 1 < tree.len());
        for node in chain + 1..tree.len() {
            let depth = tree.parents[node] as usize;
            assert_eq!(tree.tokens[node], 100 + depth as u32);
        }

        // An unsure drafter gets the shortest useful tree, not a long one.
        let unsure: Vec<_> = (0..7).map(|d| level(d, 0.1, 100 + d, 0.02)).collect();
        assert_eq!(plan_draft_tree(1, &unsure, cost).len(), 2);
        // Bad probabilities and duplicated candidates are harmless.
        let odd = [level(5, f32::NAN, 5, 7.0), level(6, f32::INFINITY, 7, -1.0)];
        let tree = plan_draft_tree(1, &odd, cost);
        assert_eq!((tree.tokens, tree.parents), (vec![1, 5], vec![-1, 0]));
        assert_eq!(plan_draft_tree(1, &[], cost).len(), 1);
        let one = TreeCost { max_nodes: 1, ..cost };
        assert_eq!(plan_draft_tree(1, &sure, one).len(), 1);
    }

    #[test]
    fn plan_is_the_best_shape_among_all_chain_and_sibling_subsets() {
        let mut rng = 7u64;
        let mut unit = || {
            rng = rng.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            (rng >> 40) as f32 / (1u64 << 24) as f32
        };
        let cost = TreeCost::PLT1_DENSE;
        for _ in 0..200 {
            let levels: Vec<_> = (0..5u32)
                .map(|d| {
                    let p = unit();
                    level(d, p, 100 + d, (1.0 - p).min(p) * unit())
                })
                .collect();
            let rate = |chain: usize, alts: u32| {
                let mut reach = 1.0f32;
                let mut expected = 1.0f32;
                for (d, l) in levels[..chain].iter().enumerate() {
                    if alts >> d & 1 == 1 {
                        expected += reach * l.p_alt;
                    }
                    reach *= l.p_main;
                    expected += reach;
                }
                let drafted = chain + alts.count_ones() as usize;
                let branch = if alts != 0 { cost.branch } else { 0.0 };
                expected / (1.0 + branch + cost.node * drafted as f32)
            };
            let best = (1..=5usize)
                .flat_map(|chain| (0..1u32 << chain).map(move |alts| (chain, alts)))
                .filter(|&(chain, alts)| 1 + chain + alts.count_ones() as usize <= cost.max_nodes)
                .map(|(chain, alts)| rate(chain, alts))
                .fold(0.0f32, f32::max);
            let tree = plan_draft_tree(1, &levels, cost);
            let chain = tree.chain_len();
            let alts = (chain + 1..tree.len()).fold(0u32, |m, i| m | 1 << tree.parents[i]);
            assert!((rate(chain, alts) - best).abs() < 1e-5);
        }
    }

    #[test]
    fn draft_length_follows_acceptance() {
        assert_eq!(next_draft_len(4, 4, 4, 7), 6);
        assert_eq!(next_draft_len(6, 6, 6, 7), 7);
        assert_eq!(next_draft_len(7, 7, 0, 7), 3);
        assert_eq!(next_draft_len(7, 7, 4, 7), 6);
        assert_eq!(next_draft_len(5, 2, 2, 7), 5);
        assert_eq!(next_draft_len(1, 1, 0, 2), 2);
    }

    /// Host model of the device: every cache row stores the token it was computed from and
    /// its position id, and predictions read only rows that the tree mask makes visible.
    struct MockDevice {
        context: usize,
        target_rows: Vec<Option<(u32, usize)>>,
        position: usize,
        /// Row `p` holds the token at position `p + 1` (EAGLE-3 pairs hidden `p` with it).
        draft_rows: Vec<Option<u32>>,
        committed: Vec<u32>,
        draft_seed: u64,
        hits: (u32, u32),
        branch_accepts: usize,
        full_rejections: usize,
    }

    fn mix(tokens: &[u32], salt: u64) -> u64 {
        tokens.iter().fold(salt ^ 0x9E37_79B9_7F4A_7C15, |h, &t| {
            let h = (h ^ u64::from(t)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^ (h >> 29)
        })
    }

    fn target_next(tokens: &[u32]) -> u32 {
        (mix(tokens, 1) % 50) as u32
    }

    impl TreeSpeculator for MockDevice {
        fn draft_levels(&mut self, position: usize, count: usize) -> Result<Vec<DraftLevel>> {
            assert_eq!(position, self.position);
            // All draft rows up to the root must describe the committed sequence.
            for (p, row) in self.draft_rows[..position].iter().enumerate() {
                assert_eq!(*row, Some(self.committed[p + 1]), "draft row {p}");
            }
            let mut tokens = self.committed.clone();
            let mut levels = Vec::new();
            for step in 0..count {
                let right = target_next(&tokens);
                let dice = (mix(&tokens, self.draft_seed) % 100) as u32;
                let (main, alt) = if dice < self.hits.0 {
                    (right, right + 1)
                } else if dice < self.hits.0 + self.hits.1 {
                    (right + 1, right)
                } else {
                    (right + 1, right + 2)
                };
                let (p, q) = (self.hits.0 as f32 / 100.0, self.hits.1 as f32 / 100.0);
                levels.push(DraftLevel { main, alt, p_main: p, p_alt: q });
                if step + 1 < count {
                    self.draft_rows[position + step] = Some(main);
                }
                tokens.push(main);
            }
            Ok(levels)
        }

        fn verify_tree(&mut self, tree: &SpecTree, position: usize) -> Result<Vec<u32>> {
            assert_eq!(position, self.position);
            assert!(position + tree.len() <= self.context, "context overflow");
            for i in 0..tree.len() {
                let id = position + usize::from(tree.depths[i]);
                self.target_rows[position + i] = Some((tree.tokens[i], id));
            }
            Ok((0..tree.len())
                .map(|i| {
                    let visible = (0..position)
                        .chain((0..tree.len()).filter(|&j| tree.attn_mask[i] >> j & 1 == 1).map(|j| position + j));
                    let tokens: Vec<u32> = visible
                        .enumerate()
                        .map(|(id, row)| {
                            let (token, stored_id) = self.target_rows[row].expect("row written");
                            assert_eq!(stored_id, id, "position id of row {row}");
                            token
                        })
                        .collect();
                    target_next(&tokens)
                })
                .collect())
        }

        fn commit(&mut self, tree: &SpecTree, accepted: &AcceptedPath, position: usize) -> Result<()> {
            assert_eq!(accepted.tokens.len(), accepted.path_nodes.len());
            for (i, &node) in accepted.path_nodes.iter().enumerate() {
                assert!(node >= i);
                self.target_rows[position + i] = self.target_rows[position + node];
            }
            if accepted.path_nodes.iter().enumerate().any(|(i, &n)| i != n) {
                assert!(!tree.is_chain());
                self.branch_accepts += 1;
            }
            self.full_rejections += usize::from(accepted.path_nodes.len() == 1 && tree.len() > 1);
            self.position = position + accepted.path_nodes.len();
            self.committed.extend_from_slice(&accepted.tokens);
            Ok(())
        }

        fn ingest(&mut self, accepted: &[u32], position: usize, _draft_next: bool) -> Result<()> {
            for (i, &token) in accepted.iter().enumerate() {
                self.draft_rows[position + i] = Some(token);
            }
            Ok(())
        }
    }

    #[test]
    fn speculative_loop_emits_the_autoregressive_tokens_and_keeps_both_caches_exact() {
        let mut branch_accepts = 0;
        let mut full_rejections = 0;
        for seed in 0..60u64 {
            for hits in [(0, 0), (45, 25), (20, 70), (100, 0)] {
                for tree in [None, Some(TreeCost::PLT1_DENSE)] {
                    // Large vocabulary prompts; the last case fills the context exactly.
                    let prompt: Vec<u32> = (0..5).map(|i| 1000 + (seed as u32) * 7 + i).collect();
                    let remaining = [1usize, 2, 9, 60][seed as usize % 4];
                    let root = target_next(&prompt);
                    let position = prompt.len();
                    let context = position + remaining;
                    let stop = |t: u32| t == 13;

                    let mut sequence = prompt.clone();
                    sequence.push(root);
                    let mut expected = Vec::new();
                    while expected.len() < remaining {
                        let next = target_next(&sequence);
                        sequence.push(next);
                        expected.push(next);
                        if stop(next) {
                            break;
                        }
                    }

                    let mut device = MockDevice {
                        context,
                        target_rows: vec![None; context],
                        position,
                        draft_rows: vec![None; context],
                        committed: prompt.iter().copied().chain([root]).collect(),
                        draft_seed: seed + 100,
                        hits,
                        branch_accepts: 0,
                        full_rejections: 0,
                    };
                    for p in 0..position {
                        device.target_rows[p] = Some((prompt[p], p));
                        device.draft_rows[p] = Some(device.committed[p + 1]);
                    }
                    let mut suffix = SuffixDrafter::new(8);
                    suffix.push_tokens(&device.committed);
                    let mut emitted = Vec::new();
                    speculate(
                        &mut device,
                        &mut suffix,
                        root,
                        position,
                        &SpeculateOptions { max_draft: 7, remaining, tree, give_up: None },
                        stop,
                        &mut |t| {
                            emitted.push(t);
                            Ok(())
                        },
                    )
                    .unwrap();
                    assert_eq!(emitted, expected, "seed {seed} hits {hits:?}");
                    // All but the last emitted token have a committed target row.
                    assert_eq!(device.position, position + emitted.len());
                    for p in 0..device.position {
                        assert_eq!(device.target_rows[p], Some((device.committed[p], p)));
                    }
                    if tree.is_none() {
                        assert_eq!(device.branch_accepts, 0);
                    }
                    branch_accepts += device.branch_accepts;
                    full_rejections += device.full_rejections;
                }
            }
        }
        assert!(branch_accepts > 50 && full_rejections > 50);
    }

    #[test]
    fn verify_stochastic_preserves_the_joint_distribution_below_a_second_branch() {
        // The second sibling is accepted with probability 0.625 when it draws token 0, so
        // sharing its uniform with the next depth's test would bias the second token.
        let p_root = [0.4f32, 0.4, 0.2];
        let p_next = [0.2f32, 0.3, 0.5];
        let q_first = [0.1f32, 0.1, 0.8];
        let q_second = [0.8f32, 0.1, 0.1];
        let q_next = [0.6f32, 0.3, 0.1];
        let mut rng = 0xABCD_EF01_2345_6789u64;
        let mut unit = || {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
        };
        let draw = |q: &[f32; 3], u: f32| match u {
            u if u < q[0] => 0u32,
            u if u < q[0] + q[1] => 1,
            _ => 2,
        };
        let sample_next = |u: f32| draw(&p_next, u);
        let trials = 200_000usize;
        let mut joint = [[0usize; 3]; 3];
        for _ in 0..trials {
            let nodes = [
                (0, -1),
                (draw(&q_first, unit()), 0),
                (draw(&q_second, unit()), 0),
                (draw(&q_next, unit()), 1),
                (draw(&q_next, unit()), 2),
            ];
            let tree = SpecTree::from_nodes(&nodes);
            let accept = [unit(), unit(), unit(), unit()];
            let resample = [unit(), unit(), unit()];
            let (tokens, _) = tree.verify_stochastic(
                &[&p_root, &p_next, &p_next, &p_next, &p_next],
                &[&p_root, &q_first, &q_second, &q_next, &q_next],
                &accept,
                &resample,
            );
            // A step that stopped at depth 1 continues with a plain target sample.
            let second = tokens.get(1).copied().unwrap_or_else(|| sample_next(unit()));
            joint[tokens[0] as usize][second as usize] += 1;
        }
        for (a, row) in joint.iter().enumerate() {
            for (b, &count) in row.iter().enumerate() {
                let got = count as f32 / trials as f32;
                let want = p_root[a] * p_next[b];
                assert!((got - want).abs() < 0.006, "({a},{b}): {got:.4} vs {want:.4}");
            }
        }
    }

    #[test]
    fn speculation_gives_up_on_poor_acceptance_and_reports_what_is_left() {
        let prompt = [1000u32, 1001, 1002];
        let root = target_next(&prompt);
        for (hits, gives_up) in [((0, 0), true), ((100, 0), false)] {
            let mut device = MockDevice {
                context: 200,
                target_rows: vec![None; 200],
                position: 3,
                draft_rows: vec![None; 200],
                committed: prompt.iter().copied().chain([root]).collect(),
                draft_seed: 3,
                hits,
                branch_accepts: 0,
                full_rejections: 0,
            };
            for p in 0..3 {
                device.target_rows[p] = Some((prompt[p], p));
                device.draft_rows[p] = Some(device.committed[p + 1]);
            }
            let mut emitted = Vec::new();
            let left = speculate(
                &mut device,
                &mut SuffixDrafter::new(8),
                root,
                3,
                &SpeculateOptions {
                    max_draft: 7,
                    remaining: 100,
                    tree: Some(TreeCost::PLT1_DENSE),
                    give_up: Some(GiveUp { steps: 16, min_tokens_per_step: 1.4 }),
                },
                |_| false,
                &mut |t| {
                    emitted.push(t);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(left + emitted.len(), 100);
            assert_eq!(left > 0, gives_up);
            assert_eq!(device.committed[4..], emitted);
            assert_eq!(device.position, 3 + emitted.len());
        }
    }

    #[test]
    fn token_recycler_follows_successors_and_learns_to_distrust_them() {
        let mut table = TokenRecycler::default();
        assert!(table.draft(1, 4).is_empty());
        table.observe_text(&[1, 2, 3, 1, 5]);
        let levels = table.draft(1, 3);
        // The newest successor of 1 wins and the previous one becomes the alternative.
        assert_eq!((levels[0].main, levels[0].alt), (5, 2));
        assert_eq!(levels.len(), 1, "5 has no known successor");
        table.observe(1, level(2, 0.9, 5, 0.05));
        let tokens: Vec<u32> = table.draft(1, 4).iter().map(|l| l.main).collect();
        assert_eq!(tokens, [2, 3, 1, 2]);
        for _ in 0..200 {
            table.score(1, 99);
        }
        assert!(table.draft(1, 4).is_empty());
        for _ in 0..200 {
            table.score(1, 2);
        }
        assert!(table.draft(1, 1)[0].p_main > 0.85);
    }
}
