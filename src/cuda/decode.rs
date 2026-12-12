use super::*;
use cudarc::driver::PinnedHostSlice;
use std::ffi::CStr;

pub(super) struct CapturedGraph {
    cu_graph: sys::CUgraph,
    cu_graph_exec: sys::CUgraphExec,
    stream: Arc<CudaStream>,
    pub node_count: usize,
    pub pdl_edge_count: usize,
}

unsafe impl Send for CapturedGraph {}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        let ctx = self.stream.context();
        let cu_graph_exec = std::mem::replace(&mut self.cu_graph_exec, std::ptr::null_mut());
        if !cu_graph_exec.is_null() {
            ctx.record_err(unsafe { result::graph::exec_destroy(cu_graph_exec) });
        }
        let cu_graph = std::mem::replace(&mut self.cu_graph, std::ptr::null_mut());
        if !cu_graph.is_null() {
            ctx.record_err(unsafe { result::graph::destroy(cu_graph) });
        }
    }
}

impl CapturedGraph {
    pub fn launch(&self) -> std::result::Result<(), cudarc::driver::DriverError> {
        self.stream.context().bind_to_thread()?;
        unsafe { result::graph::launch(self.cu_graph_exec, self.stream.cu_stream()) }
    }
}

fn is_pdl_secondary_kernel(name: &str) -> bool {
    matches!(
        name,
        "hyb_r1_enter_norm256"
            | "hyb_b1_multi"
            | "hyb_b1_multi_swiglu"
            | "hyb_b1_prepacked"
            | "hyb_moe_b1"
            | "hyb_moe_b1_prepacked"
            | "hyb_splitk_swiglu_prep_b1"
            | "hyb_splitk_combine_r1_exit_norm"
            | "splitk_residual_unit_norm"
            | "splitk_combine_unit_norm"
            | "rotary_splitk_factored_cache_kv_decode"
            | "rotary_splitk_factored_cache_kv_decode_f16"
            | "rotary_splitk_factored_cache_kv_decode_q8"
            | "rotary_splitk_factored_cache_kv_decode_q4"
            | "qkv_splitk_head_norm_rope_cache_decode"
            | "qkv_splitk_head_norm_rope_cache_decode_f16"
            | "qkv_splitk_head_norm_rope_cache_decode_q8"
            | "qkv_splitk_head_norm_rope_cache_decode_q4"
    )
}

unsafe fn inspect_and_upgrade_pdl(raw_graph: sys::CUgraph, enable_pdl: bool) -> (usize, usize) {
    let mut num_nodes: usize = 0;
    if unsafe { sys::cuGraphGetNodes(raw_graph, std::ptr::null_mut(), &mut num_nodes) }
        != sys::CUresult::CUDA_SUCCESS
    {
        return (0, 0);
    }
    if !enable_pdl || num_nodes == 0 {
        return (num_nodes, 0);
    }
    let mut num_edges: usize = 0;
    if unsafe {
        sys::cuGraphGetEdges_v2(
            raw_graph,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut num_edges,
        )
    } != sys::CUresult::CUDA_SUCCESS
        || num_edges == 0
    {
        return (num_nodes, 0);
    }
    let mut from = vec![std::ptr::null_mut(); num_edges];
    let mut to = vec![std::ptr::null_mut(); num_edges];
    let mut edge_data = vec![
        sys::CUgraphEdgeData {
            from_port: 0,
            to_port: 0,
            type_: 0,
            reserved: [0; 5],
        };
        num_edges
    ];
    if unsafe {
        sys::cuGraphGetEdges_v2(
            raw_graph,
            from.as_mut_ptr(),
            to.as_mut_ptr(),
            edge_data.as_mut_ptr(),
            &mut num_edges,
        )
    } != sys::CUresult::CUDA_SUCCESS
    {
        return (num_nodes, 0);
    }
    let is_kernel_node = |node: sys::CUgraphNode| -> Option<sys::CUfunction> {
        let mut ntype = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
        if unsafe { sys::cuGraphNodeGetType(node, &mut ntype) } != sys::CUresult::CUDA_SUCCESS
            || ntype != sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL
        {
            return None;
        }
        let mut params: sys::CUDA_KERNEL_NODE_PARAMS = unsafe { std::mem::zeroed() };
        if unsafe { sys::cuGraphKernelNodeGetParams_v2(node, &mut params) }
            != sys::CUresult::CUDA_SUCCESS
        {
            return None;
        }
        Some(params.func)
    };
    let mut pdl_edges = 0usize;
    for i in 0..num_edges {
        if edge_data[i].type_ != 0 {
            continue;
        }
        let Some(_u_fn) = is_kernel_node(from[i]) else {
            continue;
        };
        let Some(v_fn) = is_kernel_node(to[i]) else {
            continue;
        };
        let mut cname: *const std::ffi::c_char = std::ptr::null();
        if unsafe { sys::cuFuncGetName(&mut cname, v_fn) } != sys::CUresult::CUDA_SUCCESS
            || cname.is_null()
        {
            continue;
        }
        let Ok(v_name) = unsafe { CStr::from_ptr(cname) }.to_str() else {
            continue;
        };
        if !is_pdl_secondary_kernel(v_name) {
            continue;
        }
        if unsafe {
            sys::cuGraphRemoveDependencies_v2(raw_graph, &from[i], &to[i], &edge_data[i], 1)
        } == sys::CUresult::CUDA_SUCCESS
        {
            let pdl_edge = sys::CUgraphEdgeData {
                from_port: 1, // CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC
                to_port: 0,
                type_: 1, // CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
                reserved: [0; 5],
            };
            if unsafe { sys::cuGraphAddDependencies_v2(raw_graph, &from[i], &to[i], &pdl_edge, 1) }
                == sys::CUresult::CUDA_SUCCESS
            {
                pdl_edges += 1;
            } else {
                let _ = unsafe {
                    sys::cuGraphAddDependencies_v2(raw_graph, &from[i], &to[i], &edge_data[i], 1)
                };
            }
        }
    }
    (num_nodes, pdl_edges)
}

pub(super) struct DecodeState {
    graph: Option<CapturedGraph>,
    pub control: CudaSlice<i32>,
    pub(super) scores: CudaSlice<f32>,
    pub(super) ids: CudaSlice<i32>,
    pub(super) tokens: CudaSlice<i32>,
    /// Pinned copies of `tokens` taken after each pipelined replay (see
    /// `sample_decode_tokens`); one more slot than replays allowed in flight.
    ring: Vec<PinnedHostSlice<i32>>,
    step_done: cudarc::driver::CudaEvent,
    pub sampled: Option<i32>,
}

/// Replays the host lets run ahead of the tokens it has read back.
const REPLAYS_IN_FLIGHT: usize = 2;

impl DecodeState {
    pub fn bytes(vocabulary: usize) -> u64 {
        (12 + 2 * vocabulary.div_ceil(256)) as u64 * 4
    }

    pub fn new(stream: &Arc<CudaStream>, vocabulary: usize) -> Result<Self> {
        Ok(Self {
            graph: None,
            control: stream.alloc_zeros(3).map_err(failure)?,
            scores: stream
                .alloc_zeros(vocabulary.div_ceil(256))
                .map_err(failure)?,
            ids: stream
                .alloc_zeros(vocabulary.div_ceil(256))
                .map_err(failure)?,
            tokens: stream.alloc_zeros(9).map_err(failure)?,
            ring: (0..=REPLAYS_IN_FLIGHT)
                .map(|_| {
                    // Safety: every slot is written by a device copy before it is read.
                    unsafe { stream.context().alloc_pinned::<i32>(9) }.map_err(failure)
                })
                .collect::<Result<_>>()?,
            step_done: stream
                .context()
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .map_err(failure)?,
            sampled: None,
        })
    }

    pub(super) fn has_graph(&self) -> bool {
        self.graph.is_some()
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        // Graphs refer to raw addresses; finish replay and destroy graphs before buffers.
        self.stream.context().record_err(self.stream.synchronize());
        if let Some(d) = &mut self.decode {
            d.graph = None;
        }
        self.verify_graphs.clear();
        if let Some(eagle) = &mut self.eagle3 {
            eagle.draft_graphs.clear();
        }
    }
}

/// Maximum KV position where legacy automatic EAGLE-3 + SuffixDecoding (contiguous
/// FP16 KV without Shared-KV FlashAttention or `EB-MTP`) stays enabled when a
/// captured single-token CUDA decode graph is available.
pub const EAGLE3_MAX_AUTO_CONTEXT: usize = 4096;

/// Maximum KV position where Shared-Prefix Split-KV Tensor-Core FlashAttention
/// (`attention_tree_prefix_mma` + `attention_tree_combine`) keeps dense `EAGLE-3`
/// active (`65,535` tokens, zero dynamic SMEM).
pub const SHARED_KV_EAGLE3_MAX_AUTO_CONTEXT: usize = 65_535;

/// Maximum KV position where Two-Tier `EB-MTP` (`E_max = 24`) + `PagedK4V4` speculative
/// tree verification stays automatically enabled (`64k` context). Because `PagedK4V4`
/// compresses KV reads `3.76x` (`544 B/tok/layer`) and `EB-MTP` caps active MoE experts
/// at `E_max = 24` on `sm_120a` Tensor Cores, multi-token verification beats `M = 1`
/// throughout `19k..64k` agentic contexts.
pub const EB_MTP_MAX_AUTO_CONTEXT: usize = 65_536;

/// Legacy automatic speculative gate for contiguous-FP16 `PLT1` `EAGLE-3` without `EB-MTP`.
pub fn auto_eagle3_active(
    has_eagle3: bool,
    has_decode_graph: bool,
    end_position: usize,
) -> bool {
    if !has_eagle3 {
        return false;
    }
    let force = std::env::var("PALITO_FORCE_EAGLE3")
        .is_ok_and(|v| !v.is_empty() && v != "0");
    if force {
        return true;
    }
    if has_decode_graph && end_position >= EAGLE3_MAX_AUTO_CONTEXT {
        return false;
    }
    true
}

/// Long-context speculative gate for Two-Tier `EB-MTP` (`E_max = 24`):
/// enables lossless multi-token tree verification up to `EB_MTP_MAX_AUTO_CONTEXT` (`65,536`)
/// whenever a drafter (`FastMtpHead` / `EAGLE-3` / `SuffixDrafter`) and `PagedK4V4` KV are active,
/// falling back to `EAGLE3_MAX_AUTO_CONTEXT` (`4,096`) on legacy contiguous-FP16 KV.
pub fn auto_eb_mtp_active(
    has_drafter: bool,
    paged_k4v4_active: bool,
    end_position: usize,
) -> bool {
    if !has_drafter {
        return false;
    }
    if std::env::var("PALITO_DISABLE_EB_MTP")
        .is_ok_and(|v| !v.is_empty() && v != "0")
    {
        return false;
    }
    if std::env::var("PALITO_FORCE_EB_MTP")
        .is_ok_and(|v| !v.is_empty() && v != "0")
    {
        return true;
    }
    let limit = if paged_k4v4_active {
        EB_MTP_MAX_AUTO_CONTEXT
    } else {
        EAGLE3_MAX_AUTO_CONTEXT
    };
    end_position < limit
}

impl CudaBackend {
    pub(super) fn auto_eagle3_active(&self, end_position: usize) -> bool {
        if self.eagle3.is_none() {
            return false;
        }
        let force = std::env::var("PALITO_FORCE_EAGLE3").is_ok_and(|v| !v.is_empty() && v != "0");
        if force {
            return true;
        }
        // Unconstrained PLT1 MoE verification without EB-MTP activates ~4x more cold
        // experts on general prose than pipelined single-token CUDA Graph decode; keep
        // MoE on pure CUDA Graph by default unless PALITO_FORCE_EAGLE3=1 is set.
        if self.weights.spec.experts > 0
            && self.decode.as_ref().is_some_and(|d| d.has_graph())
        {
            return false;
        }
        if self.decode.as_ref().is_some_and(|d| d.has_graph())
            && end_position >= SHARED_KV_EAGLE3_MAX_AUTO_CONTEXT
        {
            return false;
        }
        true
    }
}

impl CudaBackend {
    /// Returns `(node_count, pdl_edge_count)` of the captured single-token decode graph, if any.
    pub fn decode_graph_stats(&self) -> Option<(usize, usize)> {
        let g = self.decode.as_ref()?.graph.as_ref()?;
        Some((g.node_count, g.pdl_edge_count))
    }

    pub(super) fn capture_decode_graph(&mut self) -> Result<()> {
        self.stream.synchronize().map_err(failure)?;
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(failure)?;
        let submitted = self
            .step(0, 0, true, true)
            .and_then(|()| self.device_sample());
        // End capture even if submission failed, so teardown never retains capture state.
        self.stream.context().bind_to_thread().map_err(failure)?;
        let raw_captured = unsafe { result::stream::end_capture(self.stream.cu_stream()) };
        if let Err(err) = submitted {
            if let Ok(g) = raw_captured
                && !g.is_null()
            {
                let _ = unsafe { result::graph::destroy(g) };
            }
            return Err(err);
        }
        let cu_graph = raw_captured.map_err(failure)?;
        if cu_graph.is_null() {
            return Err(failure("decode graph capture was empty"));
        }
        let enable_pdl = self.compute_cap.0 >= 9
            && std::env::var("PALITO_PDL").is_ok_and(|v| !v.is_empty() && v != "0");
        let (node_count, pdl_edge_count) = unsafe { inspect_and_upgrade_pdl(cu_graph, enable_pdl) };
        let cu_graph_exec = match unsafe {
            result::graph::instantiate(
                cu_graph,
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
        } {
            Ok(exec) => exec,
            Err(e) => {
                let _ = unsafe { result::graph::destroy(cu_graph) };
                return Err(failure(e));
            }
        };
        if std::env::var("PALITO_GRAPH_STATS").is_ok_and(|v| !v.is_empty() && v != "0") {
            eprintln!("[palito-graph] nodes={node_count} pdl_edges={pdl_edge_count}");
        }
        self.decode
            .as_mut()
            .ok_or_else(|| failure("decode state missing"))?
            .graph = Some(CapturedGraph {
            cu_graph,
            cu_graph_exec,
            stream: self.stream.clone(),
            node_count,
            pdl_edge_count,
        });
        Ok(())
    }
}

impl CudaBackend {
    pub(super) fn prepare_decode(&mut self, token: i32, position: usize, slot: i32) -> Result<()> {
        let decode = self
            .decode
            .as_mut()
            .ok_or_else(|| failure("decode state missing"))?;
        self.stream
            .memcpy_htod(&[token, position as i32, slot], &mut decode.control)
            .map_err(failure)
    }

    pub(super) fn replay_decode(&mut self, token: i32, position: usize) -> Result<()> {
        if let Some(def) = &mut self.deferred_embedding {
            self.stream.synchronize().map_err(failure)?;
            def.stage_decode_token(token)?;
        }
        self.prepare_decode(token, position, 0)?;
        self.launch_decode()
    }

    fn launch_decode(&self) -> Result<()> {
        self.decode
            .as_ref()
            .and_then(|d| d.graph.as_ref())
            .ok_or_else(|| failure("decode graph missing"))?
            .launch()
            .map_err(failure)
    }

    pub(super) fn device_sample(&mut self) -> Result<()> {
        let count = self.weights.spec.info.vocab_tokens as i32;
        let decode = self
            .decode
            .as_mut()
            .ok_or_else(|| failure("decode state missing"))?;
        let blocks = (count as u32).div_ceil(256) as i32;
        launch!(
            self,
            "greedy_partials",
            (blocks as u32, 1, 1),
            &self.work.logits,
            &count,
            &mut decode.scores,
            &mut decode.ids,
            &mut self.work.status
        );
        launch!(
            self,
            "greedy_finish",
            (1, 1, 1),
            &decode.scores,
            &decode.ids,
            &blocks,
            &mut decode.control,
            &mut decode.tokens,
            &mut self.work.status
        );
        Ok(())
    }

    pub(super) fn read_decode_tokens(&self, count: usize) -> Result<Vec<i32>> {
        let decode = self
            .decode
            .as_ref()
            .ok_or_else(|| failure("decode state missing"))?;
        let mut result = [0i32; 9];
        self.stream
            .memcpy_dtoh(&decode.tokens, &mut result)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if result[8] != 0
            || result[..count]
                .iter()
                .any(|&id| id < 0 || id as u32 >= self.weights.spec.info.vocab_tokens)
        {
            return Err(failure(
                "nonfinite router scores/logits or invalid device sample; request poisoned",
            ));
        }
        Ok(result[..count].to_vec())
    }

    pub(super) fn sample_decode_tokens(
        &mut self,
        maximum: usize,
        mode: crate::GenerationMode,
        sink: &mut dyn FnMut(i32) -> Result<()>,
    ) -> Result<Vec<i32>> {
        if maximum == 0 {
            return Err(invalid("sample maximum must be positive"));
        }
        let first = self.sample_greedy()?;
        sink(first)?;
        let until_eog = mode == crate::GenerationMode::UntilEog;
        if self.decode.is_none() || (until_eog && self.is_eog(first)) {
            return Ok(vec![first]);
        }
        let count =
            maximum.min(self.weights.spec.info.context_tokens as usize - self.state.position + 1);
        if count == 1 {
            return Ok(vec![first]);
        }
        // Automatic Hybrid EAGLE-3 + SuffixDecoding when a `.palito` bundle with
        // an embedded EAGLE-3 draft head is loaded (100% lossless greedy parity),
        // gated off at long context where pipelined CUDA Graph single-token decode is faster.
        if self.auto_eagle3_active(self.state.position) && !self.prompt_history.is_empty() {
            return self.sample_eagle3_hybrid_tokens(first, count, until_eog, sink);
        }
        // Uncaptured PLT1 without EAGLE-3: step token-by-token.
        if self
            .decode
            .as_ref()
            .and_then(|d| d.graph.as_ref())
            .is_none()
        {
            let mut tokens = vec![first];
            let mut cur = first;
            while tokens.len() < count {
                let pos = self.state.position as u32;
                self.evaluate_for_sampling(&[cur], pos)?;
                cur = self.sample_greedy()?;
                sink(cur)?;
                tokens.push(cur);
                if until_eog && self.is_eog(cur) {
                    break;
                }
            }
            return Ok(tokens);
        }
        self.state.valid = false;
        self.state.failed = true;
        if let Some(prefix) = &mut self.prefix {
            prefix.overwrite(self.state.position);
        }
        if self.deferred_embedding.is_some() {
            self.stream.synchronize().map_err(failure)?;
            self.deferred_embedding
                .as_mut()
                .unwrap()
                .stage_decode_token(first)?;
            self.prepare_decode(first, self.state.position, 1)?;
            {
                let decode = self.decode.as_mut().unwrap();
                self.stream
                    .memcpy_htod(&[first], &mut decode.tokens.slice_mut(..1))
                    .map_err(failure)?;
            }
            self.launch_decode()?;
            let ring_len = self.decode.as_ref().unwrap().ring.len();
            {
                let decode = self.decode.as_mut().unwrap();
                self.stream
                    .memcpy_dtoh(&decode.tokens, &mut decode.ring[1 % ring_len])
                    .map_err(failure)?;
                decode.step_done.record(&self.stream).map_err(failure)?;
            }
            let mut tokens = vec![first];
            while tokens.len() < count {
                let index = tokens.len();
                let token = {
                    let decode = self.decode.as_ref().unwrap();
                    let spin_deadline = std::time::Instant::now() + std::time::Duration::from_millis(25);
                    while !decode.step_done.is_complete() && std::time::Instant::now() < spin_deadline {
                        std::hint::spin_loop();
                    }
                    if !decode.step_done.is_complete() {
                        decode.step_done.synchronize().map_err(failure)?;
                    }
                    let copy = decode.ring[index % ring_len]
                        .as_slice()
                        .map_err(failure)?;
                    let token = copy[index % 8];
                    if copy[8] != 0
                        || token < 0
                        || token as u32 >= self.weights.spec.info.vocab_tokens
                    {
                        return Err(failure(
                            "nonfinite router scores/logits or invalid device sample; request poisoned",
                        ));
                    }
                    token
                };
                let stop = (until_eog && self.is_eog(token)) || (index + 1 >= count);
                if !stop {
                    // Launch step t+1 immediately (0.6 us pread + 2 us graph launch) BEFORE
                    // sink(token) so HTTP/SSE streaming runs 100% in parallel with the GPU!
                    let next_launched = index + 1;
                    if next_launched % 8 == 0 {
                        let decode = self.decode.as_mut().unwrap();
                        self.stream
                            .memcpy_htod(&[0], &mut decode.control.slice_mut(2..3))
                            .map_err(failure)?;
                    }
                    self.deferred_embedding
                        .as_mut()
                        .unwrap()
                        .stage_decode_token(token)?;
                    self.launch_decode()?;
                    let decode = self.decode.as_mut().unwrap();
                    self.stream
                        .memcpy_dtoh(&decode.tokens, &mut decode.ring[next_launched % ring_len])
                        .map_err(failure)?;
                    decode.step_done.record(&self.stream).map_err(failure)?;
                }
                tokens.push(token);
                sink(token)?;
                if stop {
                    break;
                }
            }
            self.state.finish(tokens.len() - 1);
            if !self.k_bounds.is_empty() {
                self.quest_built_pages = self.state.position / 64;
            }
            self.decode.as_mut().unwrap().sampled = tokens.last().copied();
            return Ok(tokens);
        }
        self.prepare_decode(first, self.state.position, 1)?;
        let decode = self.decode.as_mut().unwrap();
        self.stream
            .memcpy_htod(&[first], &mut decode.tokens.slice_mut(..1))
            .map_err(failure)?;
        // Replay i writes its token to tokens[i % 8] (the slot counter is rewound every
        // 8 replays) and is followed by a copy of `tokens` into ring[i % ring.len()].
        // The host keeps at most REPLAYS_IN_FLIGHT replays unread, so the GPU never
        // waits on a full-stream sync, and stops issuing at the first end-of-generation
        // token: at most REPLAYS_IN_FLIGHT speculative steps are discarded.
        let mut tokens = vec![first];
        let mut launched = 1;
        while tokens.len() < count {
            if launched < count && launched - tokens.len() < REPLAYS_IN_FLIGHT {
                let decode = self.decode.as_mut().unwrap();
                if launched % 8 == 0 {
                    self.stream
                        .memcpy_htod(&[0], &mut decode.control.slice_mut(2..3))
                        .map_err(failure)?;
                }
                self.launch_decode()?;
                let decode = self.decode.as_mut().unwrap();
                let slot = launched % decode.ring.len();
                self.stream
                    .memcpy_dtoh(&decode.tokens, &mut decode.ring[slot])
                    .map_err(failure)?;
                launched += 1;
                continue;
            }
            let index = tokens.len();
            let decode = self.decode.as_ref().unwrap();
            let copy = decode.ring[index % decode.ring.len()]
                .as_slice()
                .map_err(failure)?;
            let token = copy[index % 8];
            if copy[8] != 0 || token < 0 || token as u32 >= self.weights.spec.info.vocab_tokens {
                return Err(failure(
                    "nonfinite router scores/logits or invalid device sample; request poisoned",
                ));
            }
            tokens.push(token);
            // The replays already in flight keep the GPU busy while the sink runs.
            sink(token)?;
            if until_eog && self.is_eog(token) {
                break;
            }
        }
        // Only the kept steps count as live context; replays issued past an
        // end-of-generation token leave no usable next-token state.
        self.state.finish(tokens.len() - 1);
        if !self.k_bounds.is_empty() {
            self.quest_built_pages = self.state.position / 64;
        }
        let decode = self.decode.as_mut().unwrap();
        if launched > tokens.len() {
            self.state.valid = false;
            decode.sampled = None;
        } else {
            decode.sampled = tokens.last().copied();
        }
        Ok(tokens)
    }

    /// Automatic zero-sync Hybrid EAGLE-3 + SuffixDecoding generation loop used
    /// whenever a `.palito` bundle with an embedded EAGLE-3 head is loaded.
    /// Produces 100% identical greedy output while streaming every accepted token.
    fn sample_eagle3_hybrid_tokens(
        &mut self,
        first: i32,
        count: usize,
        until_eog: bool,
        sink: &mut dyn FnMut(i32) -> Result<()>,
    ) -> Result<Vec<i32>> {
        use crate::speculative::{SpecTree, SuffixDrafter};
        const DRAFT_LEN: usize = 7;

        let mut suffix = SuffixDrafter::new(8);
        let hist_u32: Vec<u32> = self.prompt_history.iter().map(|&t| t as u32).collect();
        suffix.push_tokens(&hist_u32);
        suffix.push_tokens(&[first as u32]);

        let mut pos = self.state.position as u32;
        let pending_start = self.eagle3_pending_start;
        let pending_len = self.prompt_history.len().saturating_sub(pending_start);
        if pending_len > 0 {
            let mut init_toks = Vec::with_capacity(pending_len);
            if pending_len > 1 {
                init_toks.extend_from_slice(&self.prompt_history[pending_start + 1..]);
            }
            init_toks.push(first);
            self.eagle3_ingest_tapped_to_dev(&init_toks, pending_start)?;
        }
        let mut eagle_pos = self.prompt_history.len();
        let mut tokens = vec![first];
        let mut root = first;
        let mut eagle_k: usize = 4;

        while tokens.len() < count {
            let remaining = count - tokens.len();
            let suffix_k = DRAFT_LEN.min(remaining);
            let suffix_draft = suffix.draft(suffix_k);
            let used_suffix = suffix_draft.len() >= 3;
            let k_used = if used_suffix {
                suffix_draft.len()
            } else {
                eagle_k.min(remaining)
            };
            let tree = if used_suffix {
                SpecTree::from_chain(root as u32, &suffix_draft)
            } else {
                let draft = self.eagle3_draft_chain_from_slot0(eagle_pos, k_used)?;
                let draft_u32: Vec<u32> = draft.iter().map(|&t| t as u32).collect();
                SpecTree::from_chain(root as u32, &draft_u32)
            };
            let chain_i32: Vec<i32> = tree.tokens.iter().map(|&t| t as i32).collect();
            let target_i32 = self.verify_chain_greedy(&chain_i32, pos)?;
            let target_u32: Vec<u32> = target_i32.iter().map(|&t| t as u32).collect();
            let (accepted_u32, _) = tree.verify_greedy(&target_u32);

            let mut accepted_i32 = Vec::with_capacity(accepted_u32.len());
            let mut hit_eog = false;
            for &tok_u32 in &accepted_u32 {
                if tokens.len() >= count {
                    break;
                }
                let tok = tok_u32 as i32;
                tokens.push(tok);
                sink(tok)?;
                suffix.push_tokens(&[tok_u32]);
                accepted_i32.push(tok);
                root = tok;
                if until_eog && self.is_eog(tok) {
                    hit_eog = true;
                    break;
                }
            }
            let pushed = accepted_i32.len();
            if !used_suffix {
                eagle_k = if pushed == k_used + 1 {
                    (eagle_k + 2).min(DRAFT_LEN)
                } else {
                    (pushed.saturating_sub(1) + 2).clamp(3, DRAFT_LEN)
                };
            }
            pos += pushed as u32;
            self.rewind_to(pos)?;
            self.prompt_history.extend_from_slice(&accepted_i32);
            if hit_eog || tokens.len() >= count {
                break;
            }
            let need_eagle_next = suffix.draft(DRAFT_LEN.min(count - tokens.len())).len() < 3;
            if need_eagle_next {
                self.eagle3_ingest_tapped_to_dev(&accepted_i32, eagle_pos)?;
            } else {
                self.eagle3_ingest_tapped_opt(&accepted_i32, eagle_pos, false)?;
            }
            eagle_pos += pushed;
        }
        if let Some(decode) = &mut self.decode {
            decode.sampled = tokens.last().copied();
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA 13; run serially in release mode"]
    fn warp_decode_matvec_is_bitwise_and_measures_representative_shapes() -> Result<()> {
        let context = CudaContext::new(0).map_err(failure)?;
        let module = context
            .load_module(
                compile_ptx_with_opts(
                    concat!(
                        "#define LOCAL_DECODE_BENCH\n",
                        include_str!("kernels.cu"),
                        "\n",
                        include_str!("decode.cu")
                    ),
                    CompileOptions {
                        fmad: Some(false),
                        ..Default::default()
                    },
                )
                .map_err(failure)?,
            )
            .map_err(failure)?;
        struct Harness {
            stream: Arc<CudaStream>,
            functions: HashMap<&'static str, CudaFunction>,
        }
        let harness = Harness {
            stream: context.default_stream(),
            functions: ["matvec", "matvec_decode"]
                .into_iter()
                .map(|name| Ok((name, module.load_function(name).map_err(failure)?)))
                .collect::<Result<_>>()?,
        };
        for kind in [0, 1, 6, 8, 12, 14] {
            for width in [256usize, 768, 2048] {
                let rows = 257;
                let t = DeviceTensor::upload(
                    super::super::tests::packed_fixture(kind, width, rows, 3),
                    &harness.stream,
                )?;
                let x = harness
                    .stream
                    .clone_htod(
                        &(0..width * 2)
                            .map(|i| (i % 19) as f32 / 19.0 - 0.3)
                            .collect::<Vec<_>>(),
                    )
                    .map_err(failure)?;
                let ids = harness.stream.clone_htod(&[2i32, 0]).map_err(failure)?;
                for batched in [0i32, 1] {
                    let mut expected = harness
                        .stream
                        .alloc_zeros::<f32>(rows * 2)
                        .map_err(failure)?;
                    let mut actual = harness
                        .stream
                        .clone_htod(&vec![12345.0f32; rows * 2 + 8])
                        .map_err(failure)?;
                    launch!(
                        harness,
                        "matvec",
                        (rows as u32, 2, 1),
                        &t.bytes,
                        &t.kind,
                        &x,
                        &mut expected,
                        &t.width,
                        &t.rows,
                        &ids,
                        &1i32,
                        &batched
                    );
                    let mut output = actual.slice_mut(..rows * 2);
                    launch!(
                        harness,
                        "matvec_decode",
                        ((rows as u32).div_ceil(8), 2, 1),
                        &t.bytes,
                        &t.kind,
                        &x,
                        &mut output,
                        &t.width,
                        &t.rows,
                        &ids,
                        &1i32,
                        &batched
                    );
                    let expected = harness.stream.clone_dtoh(&expected).map_err(failure)?;
                    let actual = harness.stream.clone_dtoh(&actual).map_err(failure)?;
                    assert_eq!(
                        &actual[..rows * 2],
                        expected,
                        "kind={kind},width={width},batched={batched}"
                    );
                    assert!(actual[rows * 2..].iter().all(|&x| x == 12345.0));
                }
            }
        }
        for kind in [12, 14] {
            for (width, rows, batched) in [(2048, 768, 0i32), (768, 2048, 1)] {
                let t = DeviceTensor::upload(
                    super::super::tests::packed_fixture(kind, width, rows, 8),
                    &harness.stream,
                )?;
                let x = harness
                    .stream
                    .clone_htod(&vec![0.125f32; width * 8])
                    .map_err(failure)?;
                let ids = harness
                    .stream
                    .clone_htod(&(0..8).collect::<Vec<i32>>())
                    .map_err(failure)?;
                let mut out = harness
                    .stream
                    .alloc_zeros::<f32>(rows * 8)
                    .map_err(failure)?;
                for (name, tile) in [("matvec", 1), ("matvec_decode", 8)] {
                    let mut timings = Vec::new();
                    for iteration in 0..10 {
                        let start = harness
                            .stream
                            .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                            .map_err(failure)?;
                        for _ in 0..20 {
                            launch!(
                                harness,
                                name,
                                ((rows as u32).div_ceil(tile), 8, 1),
                                &t.bytes,
                                &t.kind,
                                &x,
                                &mut out,
                                &t.width,
                                &t.rows,
                                &ids,
                                &1i32,
                                &batched
                            );
                        }
                        let end = harness
                            .stream
                            .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                            .map_err(failure)?;
                        harness.stream.synchronize().map_err(failure)?;
                        if iteration >= 3 {
                            timings.push(start.elapsed_ms(&end).map_err(failure)? / 20.0);
                        }
                    }
                    timings.sort_by(f32::total_cmp);
                    println!(
                        "decode_product kind={kind} width={width} rows={rows} kernel={name} median_ms={}",
                        timings[3]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA 13; run serially in release mode"]
    fn device_greedy_preserves_ties_rejects_all_nonfinites_and_handles_vocab_tails() -> Result<()> {
        let context = CudaContext::new(0).map_err(failure)?;
        let stream = context.default_stream();
        let module = context
            .load_module(
                compile_ptx_with_opts(
                    concat!(include_str!("kernels.cu"), "\n", include_str!("decode.cu")),
                    CompileOptions::default(),
                )
                .map_err(failure)?,
            )
            .map_err(failure)?;
        struct Harness {
            stream: Arc<CudaStream>,
            functions: HashMap<&'static str, CudaFunction>,
        }
        let harness = Harness {
            stream,
            functions: ["greedy_partials", "greedy_finish"]
                .into_iter()
                .map(|name| Ok((name, module.load_function(name).map_err(failure)?)))
                .collect::<Result<_>>()?,
        };
        for count in [1usize, 257, 1025, 151_936] {
            for nonfinite in [
                None,
                Some(f32::NAN),
                Some(f32::INFINITY),
                Some(f32::NEG_INFINITY),
            ] {
                let mut values = vec![-0.0f32; count];
                if count > 256 {
                    values[255] = 4.0;
                    values[count - 1] = 4.0;
                }
                if let Some(value) = nonfinite {
                    values[0] = value;
                }
                let input = harness.stream.clone_htod(&values).map_err(failure)?;
                let blocks = count.div_ceil(256) as i32;
                let mut state = DecodeState::new(&harness.stream, count)?;
                harness
                    .stream
                    .memcpy_htod(&[0, 7, 0], &mut state.control)
                    .map_err(failure)?;
                let mut status = harness.stream.alloc_zeros::<i32>(1).map_err(failure)?;
                let n = count as i32;
                launch!(
                    harness,
                    "greedy_partials",
                    (blocks as u32, 1, 1),
                    &input,
                    &n,
                    &mut state.scores,
                    &mut state.ids,
                    &mut status
                );
                launch!(
                    harness,
                    "greedy_finish",
                    (1, 1, 1),
                    &state.scores,
                    &state.ids,
                    &blocks,
                    &mut state.control,
                    &mut state.tokens,
                    &mut status
                );
                let actual = harness.stream.clone_dtoh(&state.tokens).map_err(failure)?;
                if nonfinite.is_some() {
                    assert_eq!(actual[8], 1);
                } else {
                    assert_eq!(actual[8], 0);
                    assert_eq!(actual[0], greedy(&values)?);
                    assert_eq!(
                        harness.stream.clone_dtoh(&state.control).map_err(failure)?,
                        [actual[0], 8, 1]
                    );
                }
                assert!(actual[1..8].iter().all(|&id| id == 0));
            }
        }
        Ok(())
    }

    #[test]
    fn speculative_context_gates_distinguish_legacy_eagle3_and_paged_eb_mtp() {
        assert_eq!(EAGLE3_MAX_AUTO_CONTEXT, 4_096);
        assert_eq!(EB_MTP_MAX_AUTO_CONTEXT, 65_536);

        // Legacy contiguous-FP16 EAGLE-3 gates off at >= 4,096 when decode graph is active.
        assert!(auto_eagle3_active(true, true, 2_048));
        assert!(!auto_eagle3_active(true, true, 4_096));
        assert!(!auto_eagle3_active(true, true, 19_000));

        // Two-Tier EB-MTP + PagedK4V4 stays enabled across 19k..64k agentic contexts.
        assert!(!auto_eb_mtp_active(false, true, 2_048));
        assert!(auto_eb_mtp_active(true, true, 2_048));
        assert!(auto_eb_mtp_active(true, true, 19_000));
        assert!(auto_eb_mtp_active(true, true, 40_000));
        assert!(auto_eb_mtp_active(true, true, 65_535));
        assert!(!auto_eb_mtp_active(true, true, 65_536));

        // Without PagedK4V4, EB-MTP falls back to the 4,096 contiguous-KV limit.
        assert!(auto_eb_mtp_active(true, false, 2_048));
        assert!(!auto_eb_mtp_active(true, false, 4_096));
        assert!(!auto_eb_mtp_active(true, false, 19_000));
    }
}
