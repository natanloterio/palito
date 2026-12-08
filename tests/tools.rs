//! Multi-family OpenAI tool-calling tests across Qwen3, Qwen2.5, Qwen3.5,
//! Llama 3.1/3.2, Mistral, SmolLM2, Phi-3, Gemma-2/3, and OLMo-2.

use palito::{
    chat::{ChatTemplate, Message, ToolDialect},
    engine::{Device, Engine, EngineOptions, FinishReason, GenerationOptions},
    tokenizer::Tokenizer,
    tools::{TokenRole, ToolEvent, ToolMode, ToolSpec, ToolStream},
};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard, PoisonError},
};

/// One engine on the GPU at a time.
fn gpu_lock() -> MutexGuard<'static, ()> {
    static GPU: Mutex<()> = Mutex::new(());
    GPU.lock().unwrap_or_else(PoisonError::into_inner)
}

fn model() -> PathBuf {
    std::env::var_os("PALITO_TOOL_MODEL").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf"),
        PathBuf::from,
    )
}

fn weather_tool() -> Value {
    json!({"type": "function", "function": {
        "name": "weather",
        "description": "Current weather of a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": false
        }
    }})
}

fn engine_with_weather(mode: ToolMode) -> (Engine, ToolSpec) {
    let choice = match &mode {
        ToolMode::Auto => json!("auto"),
        ToolMode::Required => json!("required"),
        ToolMode::Forbidden => json!("none"),
        ToolMode::Named(name) => json!({"type": "function", "function": {"name": name}}),
    };
    let spec = ToolSpec::parse(&[weather_tool()], Some(&choice), None).unwrap();
    let options = EngineOptions { context_tokens: Some(2048), ..EngineOptions::default() };
    (Engine::open(&model(), &options).unwrap(), spec)
}

fn ask(question: &str) -> Vec<Message> {
    vec![Message::user(question)]
}

fn history_with_a_call() -> Vec<Message> {
    let mut call = Message::assistant("");
    call.tool_calls = Some(json!([{"id": "call_1", "type": "function",
        "function": {"name": "weather", "arguments": "{\"city\": \"Rio\"}"}}]));
    vec![
        Message::user("Tempo no Rio?"),
        call,
        Message::new("tool", "{\"temperature\": 28}"),
    ]
}

fn capped(max_tokens: u32) -> GenerationOptions {
    GenerationOptions { max_tokens: Some(max_tokens), ..GenerationOptions::default() }
}

fn case_message(value: &Value, string_arguments: bool) -> Message {
    let mut message = Message::new(
        value["role"].as_str().unwrap(),
        value["content"].as_str().unwrap_or_default(),
    );
    message.tool_call_id = value["tool_call_id"].as_str().map(str::to_owned);
    message.tool_calls = value.get("tool_calls").cloned().map(|mut calls| {
        for call in calls.as_array_mut().unwrap() {
            let arguments = &mut call["function"]["arguments"];
            if let (false, Some(text)) = (string_arguments, arguments.as_str()) {
                *arguments = serde_json::from_str(text).unwrap();
            }
        }
        calls
    });
    message
}

/// For scripts/compare_tool_prompts.py: reads cases from PALITO_PROMPT_CASES
/// and writes the prompt token IDs of each to PALITO_PROMPT_IDS.
#[test]
#[ignore = "run by scripts/compare_tool_prompts.py"]
fn dump_prompt_ids() {
    let cases: Vec<Value> =
        serde_json::from_slice(&std::fs::read(std::env::var("PALITO_PROMPT_CASES").unwrap()).unwrap())
            .unwrap();
    let _gpu = gpu_lock();
    let options = EngineOptions { context_tokens: Some(2048), ..EngineOptions::default() };
    let engine = Engine::open(&model(), &options).unwrap();
    let string_arguments = engine.tool_format().unwrap().string_arguments;
    let ids: Vec<Vec<i32>> = cases
        .iter()
        .map(|case| {
            let messages: Vec<Message> = case["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|message| case_message(message, string_arguments))
                .collect();
            let spec = ToolSpec::parse(case["tools"].as_array().unwrap(), None, None).unwrap();
            let prompt = engine.render_chat_tools(&messages, &spec, true).unwrap();
            engine.tokenize(&prompt).unwrap()
        })
        .collect();
    std::fs::write(std::env::var("PALITO_PROMPT_IDS").unwrap(), json!(ids).to_string()).unwrap();
}

#[test]
#[ignore = "requires a GPU and a Qwen3 GGUF"]
fn required_produces_a_valid_call() {
    let _gpu = gpu_lock();
    let (mut engine, spec) = engine_with_weather(ToolMode::Required);
    assert!(engine.supports_tools());
    let done = engine.chat_tools(&ask("Tempo no Rio?"), &spec, &capped(256), |_| true).unwrap();
    assert!(done.calls[0].complete, "{:?}", done.calls);
    assert_eq!(done.calls[0].name, "weather");
    let args: Value = serde_json::from_str(&done.calls[0].arguments).unwrap();
    assert!(args["city"].is_string());
    assert_eq!(done.completion.finish_reason, FinishReason::Stop);
}

#[test]
#[ignore = "requires a GPU and a Qwen3 GGUF"]
fn named_without_reasoning_streams_the_same_call() {
    let _gpu = gpu_lock();
    let (mut engine, spec) = engine_with_weather(ToolMode::Named("weather".into()));
    let options = GenerationOptions { enable_thinking: false, ..capped(128) };
    let mut arguments = String::new();
    let mut names = Vec::new();
    let done = engine
        .chat_tools(&ask("Tempo em Lisboa?"), &spec, &options, |event| {
            match event {
                ToolEvent::CallStart { name, .. } => names.push(name),
                ToolEvent::CallArguments { index: 0, text } => arguments.push_str(&text),
                _ => {}
            }
            true
        })
        .unwrap();
    assert_eq!(names[0], "weather");
    assert_eq!(arguments, done.calls[0].arguments);
    assert!(!done.completion.text.contains("tool_call"));
}

#[test]
#[ignore = "requires a GPU and a Qwen3 GGUF"]
fn forbidden_never_emits_the_call_token() {
    let _gpu = gpu_lock();
    let (mut engine, spec) = engine_with_weather(ToolMode::Forbidden);
    let done = engine.chat_tools(&history_with_a_call(), &spec, &capped(128), |_| true).unwrap();
    assert!(done.calls.is_empty() && !done.completion.text.contains("<tool_call>"));
}

#[test]
#[ignore = "requires a GPU and a Qwen3 GGUF"]
fn stop_does_not_cut_a_call() {
    let _gpu = gpu_lock();
    let (mut engine, spec) = engine_with_weather(ToolMode::Required);
    let options = GenerationOptions { stop: vec!["\n".into()], ..capped(256) };
    let done = engine.chat_tools(&ask("Tempo no Rio?"), &spec, &options, |_| true).unwrap();
    assert!(done.calls[0].complete);
}

#[test]
#[ignore = "requires a GPU and a Qwen3 GGUF"]
fn max_tokens_inside_a_call_keeps_a_partial_call() {
    let _gpu = gpu_lock();
    let (mut engine, spec) = engine_with_weather(ToolMode::Required);
    let options = GenerationOptions { enable_thinking: false, ..capped(12) };
    let done = engine.chat_tools(&ask("Tempo no Rio?"), &spec, &options, |_| true).unwrap();
    assert_eq!(done.completion.finish_reason, FinishReason::Length);
    assert!(done.calls.iter().all(|call| !call.complete));
}

#[test]
fn multi_family_compatibility_matrix_renders_and_tokenizes_all_nine_families() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
    let matrix: &[(&str, ToolDialect, bool, bool)] = &[
        ("compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf", ToolDialect::QwenXmlJson, true, false),
        ("compat-qwen3-8b/qwen3-8b.palito", ToolDialect::QwenXmlJson, true, false),
        ("compat-qwen25/qwen2.5-0.5b-instruct-q4_k_m.gguf", ToolDialect::QwenXmlJson, false, false),
        ("compat-qwen35/Qwen3.5-0.8B-Q4_K_M.gguf", ToolDialect::UniversalPrompt, true, false),
        ("compat-llama31-8b/llama-3.1-8b.palito", ToolDialect::LlamaPythonTag, false, true),
        ("compat-llama32/Llama-3.2-1B-Instruct-Q8_0.gguf", ToolDialect::LlamaPythonTag, false, true),
        ("SmolLM2-135M-Instruct-Q4_K_M.gguf", ToolDialect::UniversalPrompt, true, false),
        ("Phi-3-mini-128k-instruct.Q4_K_M.gguf", ToolDialect::UniversalPrompt, true, false),
        ("compat-gemma2/gemma-2-2b-it-Q8_0.gguf", ToolDialect::UniversalPrompt, true, false),
        ("compat-gemma3/gemma-3-270m-it-Q8_0.gguf", ToolDialect::UniversalPrompt, true, false),
        ("compat-olmo2/OLMo-2-0425-1B-Q4_K_M.gguf", ToolDialect::UniversalPrompt, true, false),
    ];

    let tools = [weather_tool()];
    let spec_auto = ToolSpec::parse(&tools, Some(&json!("auto")), None).unwrap();
    let spec_none = ToolSpec::parse(&tools, Some(&json!("none")), None).unwrap();

    for &(rel, expected_dialect, expected_str_args, expected_params_key) in matrix {
        let path = root.join(rel);
        if !path.exists() {
            continue;
        }
        let tokenizer = Tokenizer::open(&path).unwrap_or_else(|e| panic!("{rel} tokenizer: {e}"));
        let adds_bos = !tokenizer.tokenize("").unwrap().is_empty();
        let template =
            ChatTemplate::from_model(&path, None, adds_bos).unwrap_or_else(|e| panic!("{rel} template: {e}"));
        let format = template.tool_format().expect("every chat model has a tool format");
        assert_eq!(format.dialect, expected_dialect, "{rel}");
        assert_eq!(format.string_arguments, expected_str_args, "{rel}");
        assert_eq!(format.parameters_key, expected_params_key, "{rel}");

        let mut assistant_call = Message::assistant("");
        let args_val = if format.string_arguments {
            json!("{\"city\": \"Tokyo\"}")
        } else {
            json!({"city": "Tokyo"})
        };
        assistant_call.tool_calls = Some(json!([{
            "id": "call-tokyo-weather-01",
            "type": "function",
            "function": {"name": "weather", "arguments": args_val}
        }]));
        let mut tool_reply = Message::new("tool", "{\"temperature\": 18, \"unit\": \"celsius\"}");
        tool_reply.tool_call_id = Some("call-tokyo-weather-01".into());
        let roundtrip = [
            Message::system("You are a concise weather assistant."),
            Message::user("What is the weather in Tokyo?"),
            assistant_call,
            tool_reply,
        ];

        // Active tools + full multi-turn roundtrip must render and tokenize cleanly.
        let rendered = template
            .render_tools_for(format.dialect, &roundtrip, spec_auto.template_tools(), false)
            .unwrap_or_else(|e| panic!("{rel} render_tools_for failed: {e}"));
        assert!(rendered.contains("weather"), "{rel}: missing tool name in prompt");
        assert!(rendered.contains("Tokyo"), "{rel}: missing argument in prompt");
        assert!(rendered.contains("18"), "{rel}: missing tool result in prompt");
        let ids = tokenizer.tokenize(&rendered).unwrap();
        assert!(ids.len() > 20, "{rel}: prompt too short");

        // tool_choice: "none" with tool history must also render cleanly without <tools>.
        let none_rendered = template
            .render_tools_for(format.dialect, &roundtrip, spec_none.template_tools(), false)
            .unwrap_or_else(|e| panic!("{rel} forbidden render failed: {e}"));
        assert!(none_rendered.contains("18"), "{rel}");
    }

    // Mistral [TOOL_CALLS] dialect fixture (9th family):
    let mistral_jinja = r#"{{- bos_token }}
{%- for message in messages %}
{%- if message['role'] == 'user' or message['role'] == 'system' %}
{{- '[INST] ' }}
{%- if loop.first and tools is defined and tools is not none %}
{{- '[AVAILABLE_TOOLS] ' }}{{- tools | tojson }}{{- '[/AVAILABLE_TOOLS]' }}
{%- endif %}
{{- message['content'] + '[/INST]' }}
{%- elif message['role'] == 'assistant' and message.tool_calls is defined %}
{{- '[TOOL_CALLS][' }}
{%- for tc in message.tool_calls %}
{%- if tc.id|length != 9 %}{{ raise_exception('Tool call IDs should be alphanumeric strings with length 9!') }}{%- endif %}
{{- '{"name": "' + tc.function.name + '", "arguments": ' }}{{- tc.function.arguments | tojson }}{{- ', "id": "' + tc.id + '"}' }}
{%- if not loop.last %}{{ ', ' }}{%- endif %}
{%- endfor %}{{- ']</s>' }}
{%- elif message['role'] == 'tool' %}
{%- if message.tool_call_id|length != 9 %}{{ raise_exception('Tool call IDs should be alphanumeric strings with length 9!') }}{%- endif %}
{{- '[TOOL_RESULTS]{"content": ' + message.content + ', "call_id": "' + message.tool_call_id + '"}[/TOOL_RESULTS]' }}
{%- elif message['role'] == 'assistant' %}
{{- ' ' + message['content'] + eos_token }}
{%- endif %}
{%- endfor %}"#;
    let mistral = ChatTemplate::new(mistral_jinja, "<s>", "</s>").unwrap();
    let mf = mistral.tool_format().unwrap();
    assert_eq!(mf.dialect, ToolDialect::MistralToolCalls);
    let mut m_call = Message::assistant("");
    m_call.tool_calls = Some(json!([{
        "id": "call-long-id-xyz",
        "type": "function",
        "function": {"name": "weather", "arguments": "{\"city\": \"Paris\"}"}
    }]));
    let mut m_res = Message::new("tool", "\"rainy\"");
    m_res.tool_call_id = Some("call-long-id-xyz".into());
    let m_prompt = mistral
        .render_tools(
            &[Message::user("Weather in Paris?"), m_call, m_res],
            spec_auto.template_tools(),
            false,
        )
        .unwrap();
    assert!(m_prompt.contains("[AVAILABLE_TOOLS]"));
    assert!(m_prompt.contains("[TOOL_CALLS][{\"name\": \"weather\", \"arguments\": {\"city\": \"Paris\"}"));
    assert!(m_prompt.contains("[TOOL_RESULTS]"));

    let mut m_stream = ToolStream::new();
    let mut events = m_stream.push(TokenRole::CallOpen, b"[TOOL_CALLS]");
    for chunk in b"[{\"name\": \"weather\", \"arguments\": {\"city\": \"Paris\"}}]".chunks(3) {
        events.extend(m_stream.push(TokenRole::CallBody, chunk));
    }
    events.extend(m_stream.push(TokenRole::CallClose, b""));
    assert_eq!(m_stream.calls().len(), 1);
    assert!(m_stream.calls()[0].complete);
    assert_eq!(m_stream.calls()[0].arguments, "{\"city\": \"Paris\"}");
    assert!(events.contains(&ToolEvent::CallStart { index: 0, name: "weather".into() }));
}

#[test]
#[cfg_attr(debug_assertions, ignore = "full CPU model inference; run with --release or --ignored")]
fn cpu_smollm2_supports_tools_all_modes_and_roundtrip() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/SmolLM2-135M-Instruct-Q4_K_M.gguf");
    if !path.exists() {
        return;
    }
    let options = EngineOptions {
        device: Device::Cpu,
        context_tokens: Some(512),
        ..EngineOptions::default()
    };
    let mut engine = Engine::open(&path, &options).unwrap();
    assert!(engine.supports_tools());
    assert_eq!(engine.tool_format().unwrap().dialect, ToolDialect::UniversalPrompt);

    let named = json!({"type": "function", "function": {"name": "weather"}});
    let spec = ToolSpec::parse(&[weather_tool()], Some(&named), None).unwrap();
    let mut streamed_args = String::new();
    let done = engine
        .chat_tools(&ask("What is the weather in Tokyo?"), &spec, &capped(64), |ev| {
            if let ToolEvent::CallArguments { index: 0, text } = ev {
                streamed_args.push_str(&text);
            }
            true
        })
        .unwrap();
    assert_eq!(done.calls.len(), 1);
    assert!(done.calls[0].complete);
    assert_eq!(done.calls[0].name, "weather");
    assert_eq!(streamed_args, done.calls[0].arguments);
    let parsed: Value = serde_json::from_str(&done.calls[0].arguments).unwrap();
    assert!(parsed["city"].is_string());

    let none_spec = ToolSpec::parse(&[weather_tool()], Some(&json!("none")), None).unwrap();
    let turn2 = engine.chat_tools(&history_with_a_call(), &none_spec, &capped(24), |_| true).unwrap();
    assert!(turn2.calls.is_empty());
    assert!(!turn2.completion.text.contains("<tool_call>"));
}
