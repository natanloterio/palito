//! Splits model reasoning blocks from the final answer, for the
//! `reasoning_content` field (OpenAI/vLLM/llama.cpp) and Anthropic `thinking`
//! blocks.
//!
//! Supported reasoning tag pairs:
//! - `<think>…</think>` (Qwen3/3.5/3.6/4, DeepSeek-R1, Nemotron, Inkling-2)
//! - `<|channel>thought…<channel|>` (Gemma 4, MedGemma 2)
//! - `<thought>…</thought>` (thought-tagged reasoning models)
//! - `<|thought|>…<|/thought|>` (token-delimited thought models)
//!
//! Works on streamed pieces: a tag split across pieces is held until it is
//! complete. Whitespace around the reasoning and at the start of the answer is
//! dropped. The result does not depend on where the pieces are cut.

const TAG_PAIRS: &[(&str, &str)] = &[
    ("<think>", "</think>"),
    ("<|channel>thought", "<channel|>"),
    ("<thought>", "</thought>"),
    ("<|thought|>", "<|/thought|>"),
];

/// Returns the matching closing tag if `prompt` already opens a reasoning block
/// at its end (e.g. `<think>` or `<|channel>thought`).
pub fn prompt_opened_close_tag(prompt: &str) -> Option<&'static str> {
    let trimmed = prompt.trim_end();
    TAG_PAIRS
        .iter()
        .find_map(|&(open, close)| trimmed.ends_with(open).then_some(close))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Reasoning,
    Content,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// Before any text: an opening tag may follow.
    Start,
    Reasoning(&'static str),
    Content,
}

pub struct ReasoningSplitter {
    state: State,
    held: String,
    reasoning_started: bool,
    /// Trailing reasoning whitespace, released only if more reasoning follows.
    reasoning_space: String,
    content_started: bool,
}

impl ReasoningSplitter {
    /// `opened_close`: if `Some(close)`, the prompt already ends with the
    /// matching open tag, so generation starts inside reasoning waiting for `close`.
    pub fn with_open_close(opened_close: Option<&'static str>) -> Self {
        Self {
            state: match opened_close {
                Some(close) => State::Reasoning(close),
                None => State::Start,
            },
            held: String::new(),
            reasoning_started: false,
            reasoning_space: String::new(),
            content_started: false,
        }
    }

    /// `opened`: the prompt already ends with `<think>`, so generation starts
    /// inside the reasoning.
    #[cfg(test)]
    pub fn new(opened: bool) -> Self {
        Self::with_open_close(opened.then_some("</think>"))
    }

    pub fn push(&mut self, piece: &str) -> Vec<(Part, String)> {
        self.held.push_str(piece);
        let mut out = Vec::new();
        self.drain(&mut out, false);
        out
    }

    pub fn finish(&mut self) -> Vec<(Part, String)> {
        let mut out = Vec::new();
        self.drain(&mut out, true);
        out
    }

    fn drain(&mut self, out: &mut Vec<(Part, String)>, last: bool) {
        loop {
            match self.state {
                State::Start => {
                    let text = self.held.trim_start();
                    if let Some((rest, close)) = TAG_PAIRS
                        .iter()
                        .find_map(|&(open, close)| text.strip_prefix(open).map(|r| (r, close)))
                    {
                        self.held = rest.to_owned();
                        self.state = State::Reasoning(close);
                    } else if !last && TAG_PAIRS.iter().any(|&(open, _)| open.starts_with(text)) {
                        return;
                    } else {
                        self.state = State::Content;
                    }
                }
                State::Reasoning(close) => {
                    if let Some(index) = self.held.find(close) {
                        let reasoning = self.held[..index].to_owned();
                        self.held.drain(..index + close.len());
                        self.reasoning(out, &reasoning);
                        self.reasoning_space.clear();
                        self.state = State::Content;
                        continue;
                    }
                    let keep = if last { 0 } else { partial_close(&self.held, close) };
                    let rest = self.held.split_off(self.held.len() - keep);
                    let reasoning = std::mem::replace(&mut self.held, rest);
                    self.reasoning(out, &reasoning);
                    return;
                }
                State::Content => {
                    let text = std::mem::take(&mut self.held);
                    let text = if self.content_started {
                        text.as_str()
                    } else {
                        text.trim_start()
                    };
                    if !text.is_empty() {
                        self.content_started = true;
                        out.push((Part::Content, text.to_owned()));
                    }
                    return;
                }
            }
        }
    }

    fn reasoning(&mut self, out: &mut Vec<(Part, String)>, text: &str) {
        let text = if self.reasoning_started {
            text
        } else {
            text.trim_start()
        };
        if text.is_empty() {
            return;
        }
        self.reasoning_started = true;
        let body = text.trim_end();
        if !body.is_empty() {
            let piece = std::mem::take(&mut self.reasoning_space) + body;
            out.push((Part::Reasoning, piece));
        }
        self.reasoning_space.push_str(&text[body.len()..]);
    }
}

/// Length of the longest suffix of `text` that starts `close`.
fn partial_close(text: &str, close: &str) -> usize {
    (1..close.len())
        .rev()
        .find(|&n| close.is_char_boundary(n) && text.ends_with(&close[..n]))
        .unwrap_or(0)
}

/// (reasoning, answer) of a complete reply.
pub fn split_with_open_close(text: &str, opened_close: Option<&'static str>) -> (String, String) {
    let mut splitter = ReasoningSplitter::with_open_close(opened_close);
    let mut parts = splitter.push(text);
    parts.extend(splitter.finish());
    let mut reasoning = String::new();
    let mut content = String::new();
    for (part, piece) in parts {
        match part {
            Part::Reasoning => reasoning.push_str(&piece),
            Part::Content => content.push_str(&piece),
        }
    }
    (reasoning, content)
}

#[cfg(test)]
pub fn split(text: &str, opened: bool) -> (String, String) {
    split_with_open_close(text, opened.then_some("</think>"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn streamed(text: &str, opened: bool, cut: usize) -> (String, String) {
        let mut splitter = ReasoningSplitter::new(opened);
        let mut parts = Vec::new();
        let mut start = 0;
        while start < text.len() {
            let mut end = (start + cut).min(text.len());
            while !text.is_char_boundary(end) {
                end += 1;
            }
            parts.extend(splitter.push(&text[start..end]));
            start = end;
        }
        parts.extend(splitter.finish());
        let pick = |want: Part| {
            parts
                .iter()
                .filter(|(part, _)| *part == want)
                .map(|(_, piece)| piece.as_str())
                .collect::<String>()
        };
        (pick(Part::Reasoning), pick(Part::Content))
    }

    #[test]
    fn splits_qwen3_reasoning_from_the_answer() {
        let reply = "<think>\nThe user greets.\n\nReply briefly. </think>\n\nOlá! Tudo bem? 😊";
        let expected = ("The user greets.\n\nReply briefly.".to_owned(), "Olá! Tudo bem? 😊".to_owned());
        assert_eq!(split(reply, false), expected);
        for cut in 1..12 {
            assert_eq!(streamed(reply, false, cut), expected, "cut {cut}");
        }
    }

    #[test]
    fn empty_reasoning_plain_answers_and_open_prompts() {
        assert_eq!(split("<think>\n\n</think>\n\nHi", false), (String::new(), "Hi".into()));
        assert_eq!(split("Just text <think> here", false), (String::new(), "Just text <think> here".into()));
        assert_eq!(split("weighing it</think>Answer", true), ("weighing it".into(), "Answer".into()));
        assert_eq!(streamed("weighing it</think>Answer", true, 3), ("weighing it".into(), "Answer".into()));
    }

    #[test]
    fn truncated_reasoning_and_partial_tags() {
        // max_tokens hit inside the reasoning: everything is reasoning.
        assert_eq!(split("<think>still going </th", false), ("still going </th".into(), String::new()));
        assert_eq!(split("<thi", false), (String::new(), "<thi".into()));
        for cut in 1..6 {
            assert_eq!(streamed("<think>a</think>b", false, cut), ("a".into(), "b".into()));
        }
    }

    #[test]
    fn splits_gemma4_thought_and_token_delimited_dialects_across_all_cuts() {
        let cases = [
            (
                "<|channel>thought\nStep 1: recall Paris.\n<channel|>Paris is the capital of France.",
                None,
                "Step 1: recall Paris.",
                "Paris is the capital of France.",
            ),
            (
                "Step 1: recall Paris.\n<channel|>Paris.",
                prompt_opened_close_tag("<|turn>model\n<|channel>thought\n"),
                "Step 1: recall Paris.",
                "Paris.",
            ),
            (
                "<thought>\nCheck math.\n</thought>\n42",
                None,
                "Check math.",
                "42",
            ),
            (
                "<|thought|>Reasoned.\n<|/thought|>\nDone.",
                None,
                "Reasoned.",
                "Done.",
            ),
        ];
        for (reply, open_close, want_r, want_c) in cases {
            assert_eq!(
                split_with_open_close(reply, open_close),
                (want_r.to_owned(), want_c.to_owned())
            );
            for cut in 1..15 {
                let mut splitter = ReasoningSplitter::with_open_close(open_close);
                let mut parts = Vec::new();
                let mut start = 0;
                while start < reply.len() {
                    let mut end = (start + cut).min(reply.len());
                    while !reply.is_char_boundary(end) {
                        end += 1;
                    }
                    parts.extend(splitter.push(&reply[start..end]));
                    start = end;
                }
                parts.extend(splitter.finish());
                let r: String = parts.iter().filter(|(p, _)| *p == Part::Reasoning).map(|(_, s)| s.as_str()).collect();
                let c: String = parts.iter().filter(|(p, _)| *p == Part::Content).map(|(_, s)| s.as_str()).collect();
                assert_eq!((r.as_str(), c.as_str()), (want_r, want_c), "cut {cut} on {reply}");
            }
        }
        assert_eq!(prompt_opened_close_tag("foo <think>\n"), Some("</think>"));
        assert_eq!(prompt_opened_close_tag("foo <|channel>thought\n"), Some("<channel|>"));
        assert_eq!(prompt_opened_close_tag("foo <thought>"), Some("</thought>"));
        assert_eq!(prompt_opened_close_tag("foo <|thought|>"), Some("<|/thought|>"));
        assert_eq!(prompt_opened_close_tag("foo"), None);
    }
}
