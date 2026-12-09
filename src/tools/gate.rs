//! Decides, token by token, when a reply is free text and when it is a call.
//!
//! Supports single-token `<tool_call>`/`</tool_call>` (Qwen2.5, Qwen3, Qwen3.5),
//! EOG-closed single-token prefixes (`<|python_tag|>` on Llama 3.x with optional
//! bare-JSON auto entry, `[TOOL_CALLS]` on Mistral), and multi-token `<tool_call>`
//! byte-prefix detection + Lark constraints for models without dedicated tool tokens.

use super::ToolMode;
use crate::{
    Error, Result,
    grammar::{Constraint, LogitConstraint, MASKED_LOGIT},
};
use std::sync::Arc;

/// Whitespace tokens allowed in a row where only a call or the end may follow.
/// Without a limit, a model can emit newlines until the budget runs out.
const MAX_GAP_TOKENS: u8 = 2;
const XML_OPEN_TAG: &[u8] = b"<tool_call>";

/// The vocabulary entries the gate needs.
#[derive(Clone, Debug)]
pub struct ToolTokens {
    pub call_open: i32,
    pub call_close: i32,
    pub think_open: Option<i32>,
    pub think_close: Option<i32>,
    pub eog: Vec<i32>,
    /// Per token: its text is only whitespace.
    pub whitespace: Vec<bool>,
    /// Per token: its text starts with `{` after any whitespace.
    pub opens_brace: Vec<bool>,
}

/// Whether `text` starts with `{` once leading whitespace is skipped.
pub fn starts_with_brace(text: &[u8]) -> bool {
    text.iter().find(|byte| !byte.is_ascii_whitespace()) == Some(&b'{')
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatePhase {
    Free,
    Reasoning,
    Call,
    AfterCall,
}

/// What the last sampled token is in the reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenRole {
    Text,
    CallOpen,
    /// Opens a call AND carries the first body slice (bare-JSON or multi-token Required).
    CallOpenWithBody,
    CallBody,
    CallClose,
}

#[derive(Clone)]
enum GateWire {
    /// `<tool_call>` ... `</tool_call>` as single vocabulary tokens.
    SingleTags { open: i32, close: i32 },
    /// Single open token (`<|python_tag|>` or `[TOOL_CALLS]`), closed by EOG.
    OpenToEog {
        open: i32,
        /// When non-empty (Llama 3.x), valid initial brace tokens in `Auto` mode
        /// open the call directly and consume the token as the first body slice.
        valid_bare_open: Vec<bool>,
    },
    /// Multi-token `<tool_call>` ... `</tool_call>`, closed by EOG.
    MultiTokenXml {
        pieces: Arc<[Option<Box<[u8]>>]>,
        has_single_overshoot: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TagStep {
    Pending(usize),
    Completed { after: usize },
}

/// Advances KMP prefix match of `tag` across `piece`.
pub(crate) fn advance_tag_prefix(mut matched: usize, piece: &[u8], tag: &[u8]) -> TagStep {
    for (index, &byte) in piece.iter().enumerate() {
        while matched > 0 && tag[matched] != byte {
            matched = fallback_prefix(tag, matched, byte);
        }
        if tag[matched] == byte {
            matched += 1;
            if matched == tag.len() {
                return TagStep::Completed { after: index + 1 };
            }
        }
    }
    TagStep::Pending(matched)
}

fn fallback_prefix(tag: &[u8], matched: usize, next_byte: u8) -> usize {
    for candidate in (1..=matched).rev() {
        if tag[candidate - 1] == next_byte
            && tag[..candidate - 1] == tag[matched + 1 - candidate..matched]
        {
            return candidate - 1;
        }
    }
    0
}

pub struct ToolGate {
    tokens: ToolTokens,
    wire: GateWire,
    /// Unused grammar state, copied for every call. None only when forbidden.
    grammar: Option<Constraint>,
    active: Option<Constraint>,
    mode: ToolMode,
    parallel: bool,
    phase: GatePhase,
    role: TokenRole,
    started: bool,
    /// First token sampled inside `GatePhase::Call` must emit `CallOpenWithBody`.
    emit_open_with_body: bool,
    /// Matched prefix length of `<tool_call>` in `MultiTokenXml` free text (`0..11`).
    pending_open: usize,
    /// Only whitespace so far, so `<think>` can still open the reasoning.
    leading: bool,
    /// Only whitespace since the reply (or the answer after `</think>`)
    /// began. A bare `{` here is a call written without `<tool_call>`:
    /// it would stream as text, so in auto mode it is masked unless `valid_bare_open`.
    answer_start: bool,
    /// Whitespace tokens since the last other token.
    gap: u8,
    masked: Vec<f32>,
}

impl ToolGate {
    /// `call` is the grammar of one call (None only with `ToolMode::Forbidden`).
    pub fn new(
        tokens: ToolTokens,
        call: Option<Constraint>,
        mode: ToolMode,
        parallel: bool,
        prompt_opens_reasoning: bool,
    ) -> Self {
        let wire = GateWire::SingleTags {
            open: tokens.call_open,
            close: tokens.call_close,
        };
        Self::with_wire(tokens, wire, call, mode, parallel, prompt_opens_reasoning)
    }

    /// Single open token (`<|python_tag|>` or `[TOOL_CALLS]`) closed by EOG.
    pub(crate) fn new_open_to_eog(
        tokens: ToolTokens,
        open: i32,
        mut call: Option<Constraint>,
        mode: ToolMode,
        prompt_opens_reasoning: bool,
        allow_bare_json_auto: bool,
    ) -> Result<Self> {
        let valid_bare_open = match (&mut call, allow_bare_json_auto && mode == ToolMode::Auto) {
            (Some(grammar), true) => {
                let mut probe = grammar.fresh();
                let initial = probe.initial_allowed(tokens.opens_brace.len())?;
                tokens
                    .opens_brace
                    .iter()
                    .zip(initial)
                    .map(|(&brace, ok)| brace && ok)
                    .collect()
            }
            _ => Vec::new(),
        };
        let wire = GateWire::OpenToEog { open, valid_bare_open };
        Ok(Self::with_wire(tokens, wire, call, mode, false, prompt_opens_reasoning))
    }

    /// Multi-token `<tool_call>` ... `</tool_call>` closed by EOG.
    pub(crate) fn new_multi_token_xml(
        tokens: ToolTokens,
        pieces: Arc<[Option<Box<[u8]>>]>,
        call: Option<Constraint>,
        mode: ToolMode,
        prompt_opens_reasoning: bool,
    ) -> Result<Self> {
        let has_single_overshoot = pieces.iter().any(|piece| {
            piece
                .as_deref()
                .is_some_and(|b| b.windows(XML_OPEN_TAG.len()).any(|w| w == XML_OPEN_TAG))
        });
        let wire = GateWire::MultiTokenXml { pieces, has_single_overshoot };
        let mut gate = Self::with_wire(tokens, wire, call, mode, false, prompt_opens_reasoning);
        let must_call = matches!(gate.mode, ToolMode::Required | ToolMode::Named(_));
        if must_call && !prompt_opens_reasoning {
            gate.enter_immediate_call()?;
        }
        Ok(gate)
    }

    fn with_wire(
        tokens: ToolTokens,
        wire: GateWire,
        call: Option<Constraint>,
        mode: ToolMode,
        parallel: bool,
        prompt_opens_reasoning: bool,
    ) -> Self {
        Self {
            tokens,
            wire,
            grammar: call,
            active: None,
            mode,
            parallel,
            phase: if prompt_opens_reasoning { GatePhase::Reasoning } else { GatePhase::Free },
            role: TokenRole::Text,
            started: false,
            emit_open_with_body: false,
            pending_open: 0,
            leading: !prompt_opens_reasoning,
            answer_start: !prompt_opens_reasoning,
            gap: 0,
            masked: Vec::new(),
        }
    }

    pub fn phase(&self) -> GatePhase {
        self.phase
    }

    /// Whether a call has started in this reply.
    pub fn call_started(&self) -> bool {
        self.started
    }

    /// The role of the last sampled token.
    pub fn last_role(&self) -> TokenRole {
        self.role
    }

    fn is_space(&self, token: i32) -> bool {
        usize::try_from(token)
            .ok()
            .and_then(|index| self.tokens.whitespace.get(index))
            .copied()
            .unwrap_or(false)
    }

    fn opens_brace(&self, token: i32) -> bool {
        usize::try_from(token)
            .ok()
            .and_then(|index| self.tokens.opens_brace.get(index))
            .copied()
            .unwrap_or(false)
    }

    fn valid_bare_open(&self, token: i32) -> bool {
        match &self.wire {
            GateWire::OpenToEog { valid_bare_open, .. } => usize::try_from(token)
                .ok()
                .and_then(|index| valid_bare_open.get(index))
                .copied()
                .unwrap_or(false),
            _ => false,
        }
    }

    /// Auto mode at the start of the answer: a call must use `<tool_call>` (or valid bare JSON on Llama).
    fn guards_bare_call(&self) -> bool {
        self.mode == ToolMode::Auto && self.phase == GatePhase::Free && self.answer_start
    }

    fn gap_allows(&self, token: i32) -> bool {
        self.gap < MAX_GAP_TOKENS && self.is_space(token)
    }

    fn single_open(&self) -> Option<i32> {
        match &self.wire {
            GateWire::SingleTags { open, .. } | GateWire::OpenToEog { open, .. } => Some(*open),
            GateWire::MultiTokenXml { .. } => None,
        }
    }

    fn single_close(&self) -> Option<i32> {
        match &self.wire {
            GateWire::SingleTags { close, .. } => Some(*close),
            GateWire::OpenToEog { .. } | GateWire::MultiTokenXml { .. } => None,
        }
    }

    fn multi_xml_allows_outside(&self, token: i32) -> bool {
        let GateWire::MultiTokenXml { pieces, .. } = &self.wire else {
            return true;
        };
        let Some(bytes) = usize::try_from(token)
            .ok()
            .and_then(|id| pieces.get(id))
            .and_then(Option::as_deref)
        else {
            return true;
        };
        match advance_tag_prefix(self.pending_open, bytes, XML_OPEN_TAG) {
            TagStep::Pending(_) => true,
            TagStep::Completed { after } => {
                self.mode != ToolMode::Forbidden
                    && bytes[after..].iter().all(u8::is_ascii_whitespace)
            }
        }
    }

    /// Whether `token` may come next, outside a call.
    fn allows(&self, token: i32) -> bool {
        let tokens = &self.tokens;
        if self.mode == ToolMode::Forbidden {
            if Some(token) == self.single_open() {
                return false;
            }
            if !self.multi_xml_allows_outside(token) {
                return false;
            }
        }
        let must_call = matches!(self.mode, ToolMode::Required | ToolMode::Named(_)) && !self.started;
        match self.phase {
            GatePhase::Reasoning => !(must_call && tokens.eog.contains(&token)),
            GatePhase::Free if must_call => {
                Some(token) == self.single_open()
                    || self.gap_allows(token)
                    || (self.leading && Some(token) == tokens.think_open)
            }
            GatePhase::Free => {
                if self.guards_bare_call() && self.opens_brace(token) && !self.valid_bare_open(token) {
                    return false;
                }
                self.multi_xml_allows_outside(token)
            }
            GatePhase::AfterCall => {
                self.gap_allows(token)
                    || tokens.eog.contains(&token)
                    || (self.parallel && Some(token) == self.single_open())
            }
            GatePhase::Call => false,
        }
    }

    fn needs_outside_mask(&self) -> bool {
        let multi_needs_mask = match &self.wire {
            GateWire::MultiTokenXml { has_single_overshoot, .. } => {
                self.pending_open > 0 || *has_single_overshoot
            }
            _ => false,
        };
        !(self.mode == ToolMode::Auto
            && matches!(self.phase, GatePhase::Free | GatePhase::Reasoning)
            && !self.guards_bare_call()
            && !multi_needs_mask)
    }

    fn sample_outside_call(
        &mut self,
        logits: &[f32],
        pick: &mut dyn FnMut(&[f32]) -> Result<i32>,
    ) -> Result<i32> {
        if !self.needs_outside_mask() {
            return pick(logits);
        }
        let mut masked = std::mem::take(&mut self.masked);
        masked.clear();
        masked.extend(logits.iter().enumerate().map(|(index, &logit)| {
            if self.allows(index as i32) { logit } else { MASKED_LOGIT }
        }));
        let picked = pick(&masked);
        let token = picked.and_then(|token| {
            if self.allows(token) && (token as usize) < masked.len() {
                Ok(token)
            } else {
                best_allowed(&masked)
            }
        });
        self.masked = masked;
        token
    }

    fn advance(&mut self, token: i32) -> Result<()> {
        self.role = TokenRole::Text;
        self.gap = if self.is_space(token) { self.gap.saturating_add(1) } else { 0 };
        match self.phase {
            GatePhase::Reasoning => {
                if Some(token) == self.tokens.think_close {
                    self.phase = GatePhase::Free;
                    self.answer_start = true;
                    let must_call =
                        matches!(self.mode, ToolMode::Required | ToolMode::Named(_)) && !self.started;
                    if must_call && matches!(self.wire, GateWire::MultiTokenXml { .. }) {
                        self.enter_immediate_call()?;
                        self.role = TokenRole::Text;
                    }
                }
            }
            GatePhase::Free | GatePhase::AfterCall => {
                if Some(token) == self.single_open() && self.mode != ToolMode::Forbidden {
                    self.open_call()?;
                } else if self.phase == GatePhase::Free
                    && self.mode == ToolMode::Auto
                    && self.answer_start
                    && self.valid_bare_open(token)
                {
                    self.open_call_with_token(token)?;
                } else if self.phase == GatePhase::Free
                    && self.leading
                    && Some(token) == self.tokens.think_open
                {
                    self.phase = GatePhase::Reasoning;
                } else if let GateWire::MultiTokenXml { pieces, .. } = &self.wire {
                    let bytes = usize::try_from(token)
                        .ok()
                        .and_then(|id| pieces.get(id))
                        .and_then(Option::as_deref)
                        .unwrap_or_default();
                    match advance_tag_prefix(self.pending_open, bytes, XML_OPEN_TAG) {
                        TagStep::Completed { .. } if self.mode != ToolMode::Forbidden => {
                            self.pending_open = 0;
                            self.open_call()?;
                        }
                        TagStep::Completed { .. } => self.pending_open = 0,
                        TagStep::Pending(next) => self.pending_open = next,
                    }
                }
                self.leading = self.leading && self.is_space(token);
                self.answer_start = self.answer_start && self.is_space(token);
            }
            GatePhase::Call => {}
        }
        Ok(())
    }

    fn enter_immediate_call(&mut self) -> Result<()> {
        let grammar = self
            .grammar
            .as_ref()
            .ok_or_else(|| Error::Backend("tool call without a grammar".into()))?;
        self.active = Some(grammar.fresh());
        self.phase = GatePhase::Call;
        self.started = true;
        self.emit_open_with_body = true;
        Ok(())
    }

    fn open_call(&mut self) -> Result<()> {
        let grammar = self
            .grammar
            .as_ref()
            .ok_or_else(|| Error::Backend("tool call without a grammar".into()))?;
        self.active = Some(grammar.fresh());
        self.phase = GatePhase::Call;
        self.role = TokenRole::CallOpen;
        self.started = true;
        self.emit_open_with_body = false;
        Ok(())
    }

    fn open_call_with_token(&mut self, token: i32) -> Result<()> {
        let grammar = self
            .grammar
            .as_ref()
            .ok_or_else(|| Error::Backend("tool call without a grammar".into()))?;
        let mut active = grammar.fresh();
        active.consume_initial(token)?;
        self.active = Some(active);
        self.phase = GatePhase::Call;
        self.role = TokenRole::CallOpenWithBody;
        self.started = true;
        self.emit_open_with_body = false;
        Ok(())
    }

    fn sample_call(
        &mut self,
        logits: &[f32],
        pick: &mut dyn FnMut(&[f32]) -> Result<i32>,
    ) -> Result<i32> {
        let close = self.single_close();
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| Error::Backend("tool call state missing".into()))?;
        let (token, closed) = active.sample_call(logits, close, pick)?;
        self.apply_call_step(closed);
        Ok(token)
    }

    fn forced_call_next(&mut self) -> Result<Option<i32>> {
        let close = self.single_close();
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| Error::Backend("tool call state missing".into()))?;
        let Some((token, closed)) = active.forced_call_next(close)? else {
            return Ok(None);
        };
        self.apply_call_step(closed);
        Ok(Some(token))
    }

    fn apply_call_step(&mut self, closed: bool) {
        if closed {
            self.active = None;
            self.gap = 0;
            self.phase = GatePhase::AfterCall;
            self.role = TokenRole::CallClose;
            self.emit_open_with_body = false;
        } else if self.emit_open_with_body {
            self.emit_open_with_body = false;
            self.role = TokenRole::CallOpenWithBody;
        } else {
            self.role = TokenRole::CallBody;
        }
    }
}

impl LogitConstraint for ToolGate {
    fn sample(
        &mut self,
        logits: &[f32],
        pick: &mut dyn FnMut(&[f32]) -> Result<i32>,
    ) -> Result<i32> {
        if self.phase == GatePhase::Call {
            return self.sample_call(logits, pick);
        }
        let token = self.sample_outside_call(logits, pick)?;
        self.advance(token)?;
        Ok(token)
    }

    fn forced_next(&mut self) -> Result<Option<i32>> {
        if self.phase == GatePhase::Call {
            return self.forced_call_next();
        }
        Ok(None)
    }
}

fn best_allowed(masked: &[f32]) -> Result<i32> {
    masked
        .iter()
        .enumerate()
        .filter(|&(_, &logit)| logit != MASKED_LOGIT)
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index as i32)
        .ok_or_else(|| Error::Backend("tool gate allows no token".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        grammar::JsonDecoder,
        tools::{ToolDef, call_grammar::call_grammar},
    };
    use serde_json::json;

    const CALL_OPEN: i32 = 256;
    const CALL_CLOSE: i32 = 257;
    const THINK_OPEN: i32 = 258;
    const THINK_CLOSE: i32 = 259;
    const WORD: i32 = 260;
    const EOG: i32 = 261;
    const VOCAB: usize = 262;
    const NEWLINE: i32 = b'\n' as i32;
    const CALL: &str = "{\"name\": \"a\", \"arguments\": {}}";

    fn bytes(id: usize) -> Option<&'static [u8]> {
        static SINGLE: [u8; 256] = {
            let mut all = [0u8; 256];
            let mut i = 0;
            while i < 256 {
                all[i] = i as u8;
                i += 1;
            }
            all
        };
        match id {
            0..256 => Some(&SINGLE[id..id + 1]),
            256 => Some(b"<tool_call>"),
            257 => Some(b"</tool_call>"),
            258 => Some(b"<think>"),
            259 => Some(b"</think>"),
            260 => Some(b"hello"),
            _ => None,
        }
    }

    fn tokens() -> ToolTokens {
        let whitespace = (0..VOCAB)
            .map(|id| bytes(id).is_some_and(|b| b.iter().all(u8::is_ascii_whitespace)))
            .collect();
        let opens_brace = (0..VOCAB).map(|id| bytes(id).is_some_and(starts_with_brace)).collect();
        ToolTokens {
            call_open: CALL_OPEN,
            call_close: CALL_CLOSE,
            think_open: Some(THINK_OPEN),
            think_close: Some(THINK_CLOSE),
            eog: vec![EOG],
            whitespace,
            opens_brace,
        }
    }

    fn build(mode: ToolMode, parallel: bool, opened: bool) -> ToolGate {
        let decoder = JsonDecoder::new(VOCAB, bytes, |id| id == EOG).unwrap();
        let defs = [ToolDef { name: "a".into(), parameters: json!({"type": "object"}) }];
        let call = (mode != ToolMode::Forbidden)
            .then(|| decoder.lark_constraint(&call_grammar(&defs, &mode)).unwrap());
        ToolGate::new(tokens(), call, mode, parallel, opened)
    }

    fn gate(mode: ToolMode, parallel: bool) -> ToolGate {
        build(mode, parallel, false)
    }

    fn allowed(gate: &ToolGate) -> Vec<i32> {
        (0..VOCAB as i32).filter(|&token| gate.allows(token)).collect()
    }

    fn feed(gate: &mut ToolGate, token: i32) -> i32 {
        gate.sample(&[0.0; VOCAB], &mut |_| Ok(token)).unwrap()
    }

    fn feed_text(gate: &mut ToolGate, text: &str) {
        for byte in text.bytes() {
            assert_eq!(feed(gate, i32::from(byte)), i32::from(byte));
        }
    }

    fn gate_after_one_call(mode: ToolMode, parallel: bool) -> ToolGate {
        let mut gate = gate(mode, parallel);
        feed(&mut gate, CALL_OPEN);
        feed_text(&mut gate, CALL);
        feed(&mut gate, CALL_CLOSE);
        gate
    }

    #[test]
    fn auto_is_free_until_the_call_token_and_reasoning_ignores_it() {
        let mut gate = gate(ToolMode::Auto, true);
        assert!(allowed(&gate).contains(&WORD));
        feed(&mut gate, THINK_OPEN);
        assert_eq!(gate.phase(), GatePhase::Reasoning);
        feed(&mut gate, CALL_OPEN);
        assert_eq!(gate.phase(), GatePhase::Reasoning);
        assert_eq!(gate.last_role(), TokenRole::Text);
        feed(&mut gate, THINK_CLOSE);
        feed(&mut gate, CALL_OPEN);
        assert_eq!(gate.phase(), GatePhase::Call);
        assert_eq!(gate.last_role(), TokenRole::CallOpen);
        assert!(gate.call_started());
    }

    #[test]
    fn think_token_after_text_is_plain_text() {
        let mut gate = gate(ToolMode::Auto, true);
        feed(&mut gate, WORD);
        feed(&mut gate, THINK_OPEN);
        assert_eq!(gate.phase(), GatePhase::Free);
    }

    #[test]
    fn after_a_call_only_space_another_call_or_the_end() {
        let gate = gate_after_one_call(ToolMode::Auto, true);
        assert_eq!(gate.phase(), GatePhase::AfterCall);
        assert_eq!(gate.last_role(), TokenRole::CallClose);
        let next = allowed(&gate);
        assert!(next.contains(&CALL_OPEN) && next.contains(&EOG) && next.contains(&NEWLINE));
        assert!(!next.contains(&WORD));
    }

    #[test]
    fn without_parallel_a_second_call_is_forbidden() {
        let gate = gate_after_one_call(ToolMode::Auto, false);
        assert!(!allowed(&gate).contains(&CALL_OPEN));
    }

    #[test]
    fn a_second_parallel_call_is_constrained_from_a_fresh_grammar() {
        let mut gate = gate_after_one_call(ToolMode::Auto, true);
        feed(&mut gate, NEWLINE);
        feed(&mut gate, CALL_OPEN);
        feed_text(&mut gate, CALL);
        feed(&mut gate, CALL_CLOSE);
        assert_eq!(gate.phase(), GatePhase::AfterCall);
    }

    #[test]
    fn required_forbids_the_end_and_text_before_the_call() {
        let mut gate = gate(ToolMode::Required, true);
        let first = allowed(&gate);
        assert!(first.contains(&THINK_OPEN) && first.contains(&CALL_OPEN));
        assert!(!first.contains(&EOG) && !first.contains(&WORD));
        feed(&mut gate, THINK_OPEN);
        let inside = allowed(&gate);
        assert!(inside.contains(&WORD) && !inside.contains(&EOG));
        feed(&mut gate, THINK_CLOSE);
        let after = allowed(&gate);
        assert!(after.contains(&CALL_OPEN) && !after.contains(&EOG) && !after.contains(&WORD));
        assert!(!after.contains(&THINK_OPEN));
    }

    #[test]
    fn required_cannot_loop_on_whitespace_before_the_call() {
        let mut gate = gate(ToolMode::Required, true);
        feed(&mut gate, THINK_OPEN);
        feed(&mut gate, WORD);
        feed(&mut gate, THINK_CLOSE);
        feed(&mut gate, NEWLINE);
        assert!(allowed(&gate).contains(&NEWLINE));
        feed(&mut gate, NEWLINE);
        assert_eq!(allowed(&gate), vec![CALL_OPEN]);
    }

    #[test]
    fn whitespace_after_a_call_is_limited() {
        let mut gate = gate_after_one_call(ToolMode::Auto, true);
        feed(&mut gate, NEWLINE);
        feed(&mut gate, NEWLINE);
        assert_eq!(allowed(&gate), vec![CALL_OPEN, EOG]);
    }

    #[test]
    fn a_forbidden_pick_is_replaced_by_an_allowed_token() {
        let mut gate = gate(ToolMode::Required, true);
        let mut logits = [0.0; VOCAB];
        logits[CALL_OPEN as usize] = 5.0;
        let token = gate.sample(&logits, &mut |_| Ok(WORD)).unwrap();
        assert_eq!(token, CALL_OPEN);
    }

    #[test]
    fn pick_only_sees_allowed_logits() {
        let mut gate = gate(ToolMode::Required, true);
        let mut logits = [1.0; VOCAB];
        logits[WORD as usize] = 100.0;
        let mut seen = 0.0;
        gate.sample(&logits, &mut |masked| {
            seen = masked[WORD as usize];
            Ok(CALL_OPEN)
        })
        .unwrap();
        assert!(seen < -1e30);
    }

    #[test]
    fn forbidden_only_masks_the_call_token() {
        let mut gate = gate(ToolMode::Forbidden, true);
        let free = allowed(&gate);
        assert!(!free.contains(&CALL_OPEN) && free.contains(&WORD) && free.contains(&EOG));
        feed(&mut gate, THINK_OPEN);
        assert!(!allowed(&gate).contains(&CALL_OPEN));
    }

    #[test]
    fn a_prompt_that_opens_reasoning_starts_in_reasoning() {
        assert_eq!(build(ToolMode::Auto, true, true).phase(), GatePhase::Reasoning);
    }

    #[test]
    fn close_token_ends_a_call_only_when_the_json_is_complete() {
        let mut gate = gate(ToolMode::Auto, true);
        feed(&mut gate, CALL_OPEN);
        feed_text(&mut gate, "{\"name\": \"a\", \"arguments\": {\"x\": \"");
        assert_eq!(feed(&mut gate, CALL_CLOSE), CALL_CLOSE);
        assert_eq!(gate.phase(), GatePhase::Call);
        assert_eq!(gate.last_role(), TokenRole::CallBody);
        feed_text(&mut gate, "\"}}");
        feed(&mut gate, NEWLINE);
        assert_eq!(gate.phase(), GatePhase::Call);
        assert_eq!(feed(&mut gate, CALL_CLOSE), CALL_CLOSE);
        assert_eq!(gate.phase(), GatePhase::AfterCall);
    }

    const BRACE: i32 = b'{' as i32;

    #[test]
    fn auto_masks_a_bare_brace_at_the_start_of_the_reply() {
        let mut gate = gate(ToolMode::Auto, true);
        let first = allowed(&gate);
        assert!(!first.contains(&BRACE));
        assert!(first.contains(&CALL_OPEN) && first.contains(&WORD) && first.contains(&EOG));
        feed(&mut gate, NEWLINE);
        assert!(!allowed(&gate).contains(&BRACE));
    }

    #[test]
    fn a_brace_after_text_is_plain_text() {
        let mut gate = gate(ToolMode::Auto, true);
        feed(&mut gate, WORD);
        assert!(allowed(&gate).contains(&BRACE));
        feed(&mut gate, NEWLINE);
        assert!(allowed(&gate).contains(&BRACE));
    }

    #[test]
    fn the_answer_after_reasoning_cannot_open_with_a_bare_brace() {
        let mut gate = build(ToolMode::Auto, true, true);
        assert!(allowed(&gate).contains(&BRACE));
        feed(&mut gate, BRACE);
        feed(&mut gate, THINK_CLOSE);
        feed(&mut gate, NEWLINE);
        assert!(!allowed(&gate).contains(&BRACE));
        assert!(allowed(&gate).contains(&CALL_OPEN));
    }

    #[test]
    fn forbidden_mode_lets_the_reply_open_with_a_brace() {
        assert!(allowed(&gate(ToolMode::Forbidden, true)).contains(&BRACE));
    }

    #[test]
    fn a_likely_bare_brace_gives_way_to_the_call_token() {
        let mut gate = gate(ToolMode::Auto, true);
        let mut logits = [0.0; VOCAB];
        logits[BRACE as usize] = 10.0;
        logits[CALL_OPEN as usize] = 9.0;
        let token = gate.sample(&logits, &mut |masked| Ok(best_allowed(masked).unwrap())).unwrap();
        assert_eq!(token, CALL_OPEN);
        assert_eq!(gate.phase(), GatePhase::Call);
    }

    #[test]
    fn brace_detection_skips_leading_whitespace() {
        assert!(starts_with_brace(b"{\""));
        assert!(starts_with_brace(b" \n{"));
        assert!(!starts_with_brace(b"x{"));
        assert!(!starts_with_brace(b"  "));
        assert!(!starts_with_brace(b""));
    }

    #[test]
    fn the_end_of_generation_is_masked_while_a_call_is_complete() {
        let mut gate = gate(ToolMode::Auto, true);
        feed(&mut gate, CALL_OPEN);
        feed_text(&mut gate, CALL);
        let mut logits = [0.0; VOCAB];
        logits[CALL_CLOSE as usize] = 1.0;
        assert_eq!(gate.sample(&logits, &mut |_| Ok(EOG)).unwrap(), CALL_CLOSE);
    }

    #[test]
    fn llama_open_to_eog_supports_python_tag_and_valid_bare_brace() {
        use crate::tools::call_grammar::{CallGrammarShape, call_grammar_for};
        let decoder = JsonDecoder::new(VOCAB, bytes, |id| id == EOG).unwrap();
        let defs = [ToolDef { name: "a".into(), parameters: json!({"type": "object"}) }];
        let shape = CallGrammarShape::Single { parameters_key: true };
        let call = decoder
            .lark_constraint(&call_grammar_for(&defs, &ToolMode::Auto, shape))
            .unwrap();
        // Via open tag (<|python_tag|>):
        let mut gate =
            ToolGate::new_open_to_eog(tokens(), CALL_OPEN, Some(call.fresh()), ToolMode::Auto, false, true)
                .unwrap();
        assert_eq!(feed(&mut gate, CALL_OPEN), CALL_OPEN);
        assert_eq!(gate.last_role(), TokenRole::CallOpen);
        feed_text(&mut gate, "{\"name\": \"a\", \"parameters\": {}}");
        assert_eq!(feed(&mut gate, EOG), EOG);
        assert_eq!(gate.last_role(), TokenRole::CallClose);
        assert_eq!(gate.phase(), GatePhase::AfterCall);

        // Via bare `{` at answer_start:
        let mut bare_gate =
            ToolGate::new_open_to_eog(tokens(), CALL_OPEN, Some(call), ToolMode::Auto, false, true)
                .unwrap();
        assert!(allowed(&bare_gate).contains(&BRACE));
        assert_eq!(feed(&mut bare_gate, BRACE), BRACE);
        assert_eq!(bare_gate.last_role(), TokenRole::CallOpenWithBody);
        assert_eq!(bare_gate.phase(), GatePhase::Call);
        feed_text(&mut bare_gate, "\"name\": \"a\", \"parameters\": {}}");
        assert_eq!(feed(&mut bare_gate, EOG), EOG);
        assert_eq!(bare_gate.last_role(), TokenRole::CallClose);
    }

    #[test]
    fn multi_token_xml_handles_required_auto_and_forbidden() {
        use crate::tools::call_grammar::{CallGrammarShape, call_grammar_for};
        let mut toks = tokens();
        toks.call_open = -1;
        toks.call_close = -1;
        toks.think_open = None;
        toks.think_close = None;
        let pieces: Arc<[Option<Box<[u8]>>]> = (0..VOCAB)
            .map(|id| bytes(id).map(Box::from))
            .collect::<Vec<_>>()
            .into();
        let decoder = JsonDecoder::new(VOCAB, bytes, |id| id == EOG).unwrap();
        let defs = [ToolDef { name: "a".into(), parameters: json!({"type": "object"}) }];

        // Required starts immediately in Call phase with CallOpenWithBody on token 0.
        let req_grammar = call_grammar_for(
            &defs,
            &ToolMode::Required,
            CallGrammarShape::TaggedXml { open_already_emitted: false },
        );
        let req_call = decoder.lark_constraint(&req_grammar).unwrap();
        let mut req = ToolGate::new_multi_token_xml(
            toks.clone(),
            pieces.clone(),
            Some(req_call),
            ToolMode::Required,
            false,
        )
        .unwrap();
        assert_eq!(req.phase(), GatePhase::Call);
        assert_eq!(feed(&mut req, b'<' as i32), b'<' as i32);
        assert_eq!(req.last_role(), TokenRole::CallOpenWithBody);
        feed_text(&mut req, "tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>");
        assert_eq!(feed(&mut req, EOG), EOG);
        assert_eq!(req.last_role(), TokenRole::CallClose);

        // Auto stays Free on `<topic>`, enters Call on `<tool_call>`.
        let auto_grammar = call_grammar_for(
            &defs,
            &ToolMode::Auto,
            CallGrammarShape::TaggedXml { open_already_emitted: true },
        );
        let auto_call = decoder.lark_constraint(&auto_grammar).unwrap();
        let mut auto = ToolGate::new_multi_token_xml(
            toks.clone(),
            pieces.clone(),
            Some(auto_call),
            ToolMode::Auto,
            false,
        )
        .unwrap();
        feed_text(&mut auto, "<topic>ok ");
        assert_eq!(auto.phase(), GatePhase::Free);
        feed_text(&mut auto, "<tool_call>");
        assert_eq!(auto.phase(), GatePhase::Call);
        assert_eq!(auto.last_role(), TokenRole::CallOpen);
        feed_text(&mut auto, "{\"name\": \"a\", \"arguments\": {}}\n</tool_call>");
        assert_eq!(feed(&mut auto, EOG), EOG);
        assert_eq!(auto.last_role(), TokenRole::CallClose);

        // Forbidden masks the closing `>` of `<tool_call>`.
        let mut forb = ToolGate::new_multi_token_xml(toks, pieces, None, ToolMode::Forbidden, false).unwrap();
        feed_text(&mut forb, "<tool_call");
        assert!(!allowed(&forb).contains(&(b'>' as i32)));
    }

    #[test]
    fn forced_next_splices_call_body_and_close_tag_without_raw_eog() {
        use crate::tools::call_grammar::{CallGrammarShape, call_grammar_for};
        let decoder = JsonDecoder::new(VOCAB, bytes, |id| id == EOG).unwrap();
        let defs = [ToolDef {
            name: "weather".into(),
            parameters: json!({
                "type": "object",
                "properties": {"city": {"const": "Tokyo"}},
                "required": ["city"],
                "additionalProperties": false
            }),
        }];
        let single_grammar = call_grammar_for(
            &defs,
            &ToolMode::Named("weather".into()),
            CallGrammarShape::Single { parameters_key: false },
        );
        let call = decoder.lark_constraint(&single_grammar).unwrap();
        let mut gate = ToolGate::new(tokens(), Some(call.fresh()), ToolMode::Named("weather".into()), false, false);

        // Outside Call phase, forced_next returns None.
        assert_eq!(gate.forced_next().unwrap(), None);
        assert_eq!(feed(&mut gate, CALL_OPEN), CALL_OPEN);
        assert_eq!(gate.phase(), GatePhase::Call);

        // Choose `{` (skipping optional leading SPACE), then `forced_next` must splice `"name": "weather", "arguments": {`!
        assert_eq!(feed(&mut gate, b'{' as i32), b'{' as i32);
        let mut spliced = Vec::new();
        while let Some(tok) = gate.forced_next().unwrap() {
            assert_eq!(gate.last_role(), TokenRole::CallBody);
            spliced.push(tok as u8);
        }
        assert_eq!(
            std::str::from_utf8(&spliced).unwrap(),
            "\"name\": \"weather\", \"arguments\": {"
        );

        // Pick `"` to open the `"city"` key; `forced_next` splices `city"` (stopping before optional whitespace around `:`)!
        assert_eq!(feed(&mut gate, b'"' as i32), b'"' as i32);
        let mut key_tail = Vec::new();
        while let Some(tok) = gate.forced_next().unwrap() {
            key_tail.push(tok as u8);
        }
        assert_eq!(std::str::from_utf8(&key_tail).unwrap(), "city\"");
        feed_text(&mut gate, ": \"");
        let mut val_tail = Vec::new();
        while let Some(tok) = gate.forced_next().unwrap() {
            val_tail.push(tok as u8);
        }
        assert_eq!(std::str::from_utf8(&val_tail).unwrap(), "Tokyo\"");
        feed_text(&mut gate, "}}\n\n");
        // After exhausting trailing SPACE(1..2), CALL_CLOSE itself is uniquely forced!
        assert_eq!(gate.forced_next().unwrap(), Some(CALL_CLOSE));
        assert_eq!(gate.last_role(), TokenRole::CallClose);
        assert_eq!(gate.phase(), GatePhase::AfterCall);
        assert_eq!(gate.forced_next().unwrap(), None);

        // OpenToEog (`close == None`): never fast-forwards raw EOG when complete.
        let mut eog_gate = ToolGate::new_open_to_eog(
            tokens(),
            CALL_OPEN,
            Some(call),
            ToolMode::Named("weather".into()),
            false,
            false,
        )
        .unwrap();
        feed(&mut eog_gate, CALL_OPEN);
        feed_text(&mut eog_gate, "{\"name\": \"weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n\n");
        assert_eq!(eog_gate.forced_next().unwrap(), None);
        assert_eq!(feed(&mut eog_gate, EOG), EOG);
        assert_eq!(eog_gate.last_role(), TokenRole::CallClose);
    }
}
