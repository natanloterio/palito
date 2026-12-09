//! Native CPU reference execution for Cycle 19 Wave-4 architectures:
//! - `general.architecture = "nemotron_h_moe"` / `"nemotron_h"` (`nemotron-3.5-lightning:30b`)
//! - `general.architecture = "inkling2_loop"` / `"inkling2"` (`inkling-2-mini`)
//! - `general.architecture = "qwen4exp"` (`qwen4`)
//!
//! Every equation is verified 1:1 against upstream `llama.cpp`
//! (`src/models/nemotron-h.cpp`, `src/models/nemotron-h-moe.cpp`, `src/models/mamba-base.cpp`,
//! `src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`, `src/models/qwen4exp.cpp`).

pub(crate) mod inkling2;
pub(crate) mod nemotron_h;
pub(crate) mod qwen4exp;

use crate::{
    Config, Result,
    backend::{ModelInfo, l2_normalize},
    gguf::{Gguf, Value},
    tokenizer::Tokenizer,
    transformer::invalid,
};
use inkling2::Inkling2;
use nemotron_h::NemotronH;
use qwen4exp::Qwen4Exp;

pub(crate) enum Wave4 {
    NemotronH(Box<NemotronH>),
    Inkling2(Box<Inkling2>),
    Qwen4Exp(Box<Qwen4Exp>),
}

impl Wave4 {
    pub fn load(gguf: Gguf, config: &Config, host_state: bool) -> Result<Self> {
        let arch = gguf.text("general.architecture")?;
        match arch {
            "nemotron_h" | "nemotron_h_moe" => {
                Ok(Self::NemotronH(Box::new(NemotronH::load(gguf, config, host_state)?)))
            }
            "inkling2" | "inkling2_loop" => {
                Ok(Self::Inkling2(Box::new(Inkling2::load(gguf, config, host_state)?)))
            }
            "qwen4exp" => Ok(Self::Qwen4Exp(Box::new(Qwen4Exp::load(
                gguf, config, host_state,
            )?))),
            other => Err(invalid(format!("unsupported Wave-4 architecture {other}"))),
        }
    }

    pub fn info(&self) -> &ModelInfo {
        match self {
            Self::NemotronH(m) => &m.info,
            Self::Inkling2(m) => &m.info,
            Self::Qwen4Exp(m) => &m.info,
        }
    }

    pub fn tokenizer(&self) -> &Result<Tokenizer> {
        match self {
            Self::NemotronH(m) => &m.tokenizer,
            Self::Inkling2(m) => &m.tokenizer,
            Self::Qwen4Exp(m) => &m.tokenizer,
        }
    }

    pub fn eog(&self) -> &[i32] {
        match self {
            Self::NemotronH(m) => &m.eog,
            Self::Inkling2(m) => &m.eog,
            Self::Qwen4Exp(m) => &m.eog,
        }
    }

    pub fn width(&self) -> usize {
        match self {
            Self::NemotronH(m) => m.params.width,
            Self::Inkling2(m) => m.params.width,
            Self::Qwen4Exp(m) => m.params.width,
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::NemotronH(m) => m.reset(),
            Self::Inkling2(m) => m.reset(),
            Self::Qwen4Exp(m) => m.reset(),
        }
    }

    pub fn evaluate_batch(&mut self, tokens: &[i32], pos: usize, logits: &mut [f32]) -> Result<()> {
        match self {
            Self::NemotronH(m) => m.evaluate_batch(tokens, pos, logits),
            Self::Inkling2(m) => m.evaluate_batch(tokens, pos, logits),
            Self::Qwen4Exp(m) => m.evaluate_batch(tokens, pos, logits),
        }
    }

    pub fn evaluate_hidden_last(
        &mut self,
        tokens: &[i32],
        pos: usize,
        out_hidden: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::NemotronH(m) => m.evaluate_hidden_last(tokens, pos, out_hidden),
            Self::Inkling2(m) => m.evaluate_hidden_last(tokens, pos, out_hidden),
            Self::Qwen4Exp(m) => m.evaluate_hidden_last(tokens, pos, out_hidden),
        }
    }

    pub fn embed_sequence(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.width()];
        self.evaluate_hidden_last(tokens, 0, &mut out)?;
        l2_normalize(&mut out);
        Ok(out)
    }
}

pub(crate) fn collect_wave4_eog(gguf: &Gguf, arch: &str, vocab: usize) -> Result<Vec<i32>> {
    let eos = gguf.integer("tokenizer.ggml.eos_token_id")?;
    if eos >= vocab {
        return Err(invalid(format!("{arch} EOS exceeds vocabulary")));
    }
    let mut eog = vec![eos as i32];
    if let Some(Value::Integers(extra_eos)) = gguf.metadata.get("tokenizer.ggml.eos_token_ids") {
        for &id in extra_eos {
            if (id as usize) < vocab && !eog.contains(&(id as i32)) {
                eog.push(id as i32);
            }
        }
    }
    for key in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
        if let Some(Value::Integer(id)) = gguf.metadata.get(key)
            && (*id as usize) < vocab
            && !eog.contains(&(*id as i32))
        {
            eog.push(*id as i32);
        }
    }
    if let (Some(Value::Strings(tokens)), Some(Value::Integers(types))) = (
        gguf.metadata.get("tokenizer.ggml.tokens"),
        gguf.metadata.get("tokenizer.ggml.token_type"),
    ) {
        for (id, (text, kind)) in tokens.iter().enumerate().map(|(i, t)| (i, (t, &types[i]))) {
            if id < vocab
                && *kind == 3
                && !eog.contains(&(id as i32))
                && matches!(
                    text.as_str(),
                    "<|eot_id|>"
                        | "<|eot|>"
                        | "<|im_end|>"
                        | "<|end|>"
                        | "<end_of_turn>"
                        | "<|endoftext|>"
                        | "</s>"
                        | "<|eom_id|>"
                        | "<|end_of_text|>"
                        | "<|fim_pad|>"
                        | "<|content_model_end_sampling|>"
                )
            {
                eog.push(id as i32);
            }
        }
    }
    Ok(eog)
}
