//! Lark grammars for constrained tool-call generation across model dialects.
//!
//! The tool name and the argument key (`"arguments"` or `"parameters"`) are
//! literals, so their order is fixed and only declared names are possible.
//! Arguments are a nested `%json` schema.

use super::{ToolDef, ToolMode};
use crate::grammar::json_compile_options;
use serde_json::Value;

const OPTIONS_KEYWORD: &str = "x-guidance";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallGrammarShape {
    /// One JSON call object `{"name": ..., "arguments"|"parameters": ...}`.
    Single { parameters_key: bool },
    /// Mistral `[TOOL_CALLS]` JSON array of one or more call objects.
    JsonArray { parallel: bool, parameters_key: bool },
    /// Multi-token `<tool_call>...</tool_call>` wrapper.
    TaggedXml {
        /// True in `Auto` mode when `<tool_call>` was already matched in text.
        open_already_emitted: bool,
    },
}

/// Grammar for `{"name": <tool>, "arguments": <schema>}` with up to two
/// spaces or newlines around it (Qwen writes one newline on each side).
#[cfg(test)]
pub(crate) fn call_grammar(defs: &[ToolDef], mode: &ToolMode) -> String {
    call_grammar_for(defs, mode, CallGrammarShape::Single { parameters_key: false })
}

pub(crate) fn call_grammar_for(
    defs: &[ToolDef],
    mode: &ToolMode,
    shape: CallGrammarShape,
) -> String {
    let parameters_key = match shape {
        CallGrammarShape::Single { parameters_key }
        | CallGrammarShape::JsonArray { parameters_key, .. } => parameters_key,
        CallGrammarShape::TaggedXml { .. } => false,
    };
    let alternatives: Vec<String> = defs
        .iter()
        .filter(|def| !matches!(mode, ToolMode::Named(name) if *name != def.name))
        .map(|def| alternative(def, parameters_key))
        .collect();
    let call_rule = alternatives.join("\n    | ");
    match shape {
        CallGrammarShape::Single { .. } => {
            format!("start: SPACE? call SPACE?\ncall: {call_rule}\nSPACE: /[ \\n]{{1,2}}/\n")
        }
        CallGrammarShape::JsonArray { parallel: false, .. } => format!(
            "start: SPACE? \"[\" SPACE? call SPACE? \"]\" SPACE?\ncall: {call_rule}\nSPACE: /[ \\r\\n\\t]{{1,3}}/\n"
        ),
        CallGrammarShape::JsonArray { parallel: true, .. } => format!(
            "start: SPACE? \"[\" SPACE? call (SPACE? \",\" SPACE? call){{0,7}} SPACE? \"]\" SPACE?\ncall: {call_rule}\nSPACE: /[ \\r\\n\\t]{{1,3}}/\n"
        ),
        CallGrammarShape::TaggedXml {
            open_already_emitted: false,
            ..
        } => format!(
            "start: SPACE? \"<tool_call>\" SPACE? call SPACE? \"</tool_call>\"\ncall: {call_rule}\nSPACE: /[ \\r\\n\\t]{{1,3}}/\n"
        ),
        CallGrammarShape::TaggedXml {
            open_already_emitted: true,
            ..
        } => format!(
            "start: SPACE? call SPACE? \"</tool_call>\"\ncall: {call_rule}\nSPACE: /[ \\r\\n\\t]{{1,3}}/\n"
        ),
    }
}

fn alternative(def: &ToolDef, parameters_key: bool) -> String {
    let name = Value::String(def.name.clone()).to_string();
    let key = if parameters_key { "parameters" } else { "arguments" };
    let open = format!("{{\"name\": {name}, \"{key}\": ");
    let mut schema = def.parameters.clone();
    if let Some(object) = schema.as_object_mut() {
        object.insert(OPTIONS_KEYWORD.into(), json_compile_options());
    }
    format!("{} %json {schema} \"}}\"", Value::String(open))
}
