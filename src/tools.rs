//! Multi-dialect OpenAI-style tool calling.

pub(crate) mod call_grammar;
pub mod gate;
pub mod spec;
pub mod stream;

pub use gate::{GatePhase, TokenRole, ToolGate, ToolTokens};
pub use spec::{ToolDef, ToolMode, ToolSpec};
pub use stream::{ToolCall, ToolEvent, ToolStream};
