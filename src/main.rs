use clap::{ArgGroup, Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueHint};
use palito::{
    Executor, GenerationMode, Result,
    backend::Backend,
    tokenizer::Tokenizer,
};
use serde_json::json;
use std::{ffi::OsString, io::Write, path::PathBuf, time::Instant};

mod banner;
mod chat_repl;
mod cli_ui;
mod convert;
mod help_text;
use palito::hub;
#[cfg(feature = "cuda")]
mod jit_cache;
mod runtime_args;
mod server;
mod tune_cmd;

use help_text::*;
pub(crate) use runtime_args::RuntimeArgs;

#[derive(Parser)]
#[command(
    version,
    about = "Fast local LLM inference in Rust (.palito GPU-native format & GGUF) with CUDA, Vulkan, and Metal",
    after_help = ROOT_EXAMPLES
)]
struct Cli {
    /// When to color output: auto, always or never (NO_COLOR also disables it).
    #[arg(long, global = true, value_name = "WHEN", default_value = "auto", hide_short_help = true)]
    color: clap::ColorChoice,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Whole-request KTransformers service; not Rust token-step/KV execution.
    #[cfg(feature = "ktransformers")]
    Remote {
        #[command(flatten)]
        args: RemoteArgs,
    },
    /// Run a model interactively or answer a prompt (pulls if needed).
    #[command(after_help = RUN_EXAMPLES)]
    Run {
        #[command(flatten)]
        args: chat_repl::RunArgs,
    },
    /// Interactive multi-turn chat using the model's chat template (supports .palito & GGUF).
    #[command(after_help = CHAT_EXAMPLES)]
    Chat {
        #[command(flatten)]
        args: chat_repl::ChatArgs,
    },
    /// OpenAI- and Anthropic-compatible HTTP/UDS server (--model or --config).
    #[command(after_help = SERVE_EXAMPLES)]
    Serve {
        #[command(flatten)]
        args: server::ServeArgs,
    },
    /// Download a ready-made model from Hugging Face (e.g. qwen3-8b).
    #[command(after_help = PULL_EXAMPLES)]
    Pull {
        #[command(flatten)]
        args: hub::commands::PullArgs,
    },
    /// List downloaded models (--available: every model you can pull).
    #[command(visible_alias = "ls", after_help = LIST_EXAMPLES)]
    List {
        #[command(flatten)]
        args: hub::commands::ListArgs,
    },
    /// Delete downloaded models.
    #[command(visible_alias = "remove", after_help = RM_EXAMPLES)]
    Rm {
        #[command(flatten)]
        args: hub::commands::RmArgs,
    },
    /// Convert a GGUF model into a single self-contained `.palito` (`PLT1`) file.
    #[command(after_help = CONVERT_EXAMPLES)]
    Convert {
        #[command(flatten)]
        args: convert::ConvertArgs,
    },
    /// Compress cold dense blocks and MoE experts to 1-bit using usage telemetry.
    #[command(after_help = TUNE_EXAMPLES)]
    Tune {
        #[command(flatten)]
        args: tune_cmd::TuneArgs,
    },
    /// Remove auto-tune overlay (and optionally telemetry) to restore the Vault.
    #[command(after_help = RESET_EXAMPLES)]
    Reset {
        #[command(flatten)]
        args: tune_cmd::ResetArgs,
    },
    /// Greedy completion, stopping at EOG. No chat template is applied.
    #[command(after_help = GENERATE_EXAMPLES)]
    #[command(override_usage = "palito generate --model <MODEL> --prompt <TEXT> [OPTIONS]\n       palito generate --model <MODEL> --prompt-file <FILE> [OPTIONS]\n       palito generate --model <MODEL> --input-tokens-file <FILE> [OPTIONS]")]
    Generate {
        #[command(flatten)]
        model: ModelArgs,
        /// Constrain output to JSON matching this JSON Schema (inline JSON or file).
        #[arg(long, value_name = "SCHEMA", help_heading = "Output")]
        json_schema: Option<String>,
        /// Print the completion as plain text token by token.
        #[arg(long, conflicts_with = "json", help_heading = "Output")]
        stream: bool,
        /// Print one JSON object with the completion, timings and memory at the end
        /// (the current default; pass it explicitly in scripts).
        #[arg(long, help_heading = "Output")]
        json: bool,
    },
    /// Tokenize text offline without loading model weights.
    #[command(after_help = TOKENIZE_EXAMPLES)]
    Tokenize {
        /// Model whose tokenizer to use: a .gguf/.palito file or a downloaded model name.
        #[arg(long, env = "PALITO_MODEL", value_name = "MODEL", value_hint = ValueHint::FilePath)]
        model: PathBuf,
        #[command(flatten)]
        text: TextArgs,
    },
    /// Decode IDs offline, omitting control tokens.
    #[command(after_help = DETOKENIZE_EXAMPLES)]
    #[command(group(ArgGroup::new("ids").required(true).multiple(false)
        .args(["input_tokens_file", "tokens"])))]
    Detokenize {
        /// Model whose tokenizer to use: a .gguf/.palito file or a downloaded model name.
        #[arg(long, env = "PALITO_MODEL", value_name = "MODEL", value_hint = ValueHint::FilePath)]
        model: PathBuf,
        /// JSON array of token IDs; `-` reads standard input.
        #[arg(long, value_name = "FILE", value_hint = ValueHint::FilePath)]
        input_tokens_file: Option<PathBuf>,
        /// Comma-separated token IDs, e.g. 9906,1917.
        #[arg(long, value_delimiter = ',', value_name = "IDS")]
        tokens: Vec<i32>,
    },
    /// Fixed-length generation with per-phase timing and full state reset per sample.
    #[command(after_help = BENCH_EXAMPLES)]
    #[command(override_usage = "palito bench --model <MODEL> --prompt <TEXT> [OPTIONS]\n       palito bench --model <MODEL> --prompt-file <FILE> [OPTIONS]\n       palito bench --model <MODEL> --input-tokens-file <FILE> [OPTIONS]")]
    Bench {
        #[command(flatten)]
        model: ModelArgs,
        /// Untimed runs before measuring.
        #[arg(long, default_value_t = 1, help_heading = "Benchmark")]
        warmups: u32,
        /// Timed runs reported as samples.
        #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..), help_heading = "Benchmark")]
        repetitions: u32,
    },
    /// Evaluate input IDs and emit F32 next-token logits for differential validation.
    #[command(after_help = LOGITS_EXAMPLES)]
    #[command(override_usage = "palito logits --model <MODEL> --prompt <TEXT> [OPTIONS]\n       palito logits --model <MODEL> --prompt-file <FILE> [OPTIONS]\n       palito logits --model <MODEL> --input-tokens-file <FILE> [OPTIONS]")]
    #[command(mut_arg("tokens", |arg| arg.hide(true)))]
    #[cfg_attr(feature = "cuda", command(mut_arg("no_prefix_cache", |arg| arg.hide(true))))]
    Logits {
        #[command(flatten)]
        model: ModelArgs,
    },
    /// Validate a palito.toml manifest and run a pre-flight VRAM dry-run check.
    Check {
        /// Estimate VRAM usage and validate hardware fit without loading model weights.
        #[arg(long)]
        dry_run: bool,
        /// Path to a palito.toml manifest (defaults to ./palito.toml if present, else embedded default).
        #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath)]
        manifest: Option<PathBuf>,
        /// Override hardware profile selection (e.g. compact_8gb, dual_24gb).
        #[arg(long, value_name = "NAME")]
        profile: Option<String>,
    },
    /// Print a shell completion script (bash, zsh, fish, powershell, elvish).
    #[command(after_help = "Examples:\n  palito completions bash > ~/.local/share/bash-completion/completions/palito\n  palito completions zsh > \"${fpath[1]}/_palito\"\n  palito completions fish > ~/.config/fish/completions/palito.fish")]
    Completions {
        shell: clap_complete::Shell,
    },
}

#[derive(Args)]
#[command(group(ArgGroup::new("input").required(true).multiple(false)
    .args(["input_tokens_file", "prompt", "prompt_file"])))]
struct ModelArgs {
    #[command(flatten)]
    runtime: RuntimeArgs,
    /// JSON array of prompt token IDs; `-` reads standard input.
    #[arg(long, value_name = "FILE", value_hint = ValueHint::FilePath, help_heading = "Input")]
    input_tokens_file: Option<PathBuf>,
    /// Prompt text.
    #[arg(long, allow_hyphen_values = true, value_name = "TEXT", help_heading = "Input")]
    prompt: Option<String>,
    /// Read the prompt from a file; `-` reads standard input.
    #[arg(long, value_name = "FILE", value_hint = ValueHint::FilePath, help_heading = "Input")]
    prompt_file: Option<PathBuf>,
}

impl std::ops::Deref for ModelArgs {
    type Target = RuntimeArgs;
    fn deref(&self) -> &RuntimeArgs {
        &self.runtime
    }
}

impl std::ops::DerefMut for ModelArgs {
    fn deref_mut(&mut self) -> &mut RuntimeArgs {
        &mut self.runtime
    }
}

#[derive(Args)]
#[group(required = true, multiple = false)]
struct TextArgs {
    /// Text to tokenize.
    #[arg(long, allow_hyphen_values = true, value_name = "TEXT")]
    prompt: Option<String>,
    /// Read the text from a file; `-` reads standard input.
    #[arg(long, value_name = "FILE", value_hint = ValueHint::FilePath)]
    prompt_file: Option<PathBuf>,
}

#[cfg(feature = "ktransformers")]
#[derive(Args)]
#[command(group(ArgGroup::new("remote_input").required(true).multiple(false)
    .args(["input_tokens_file", "prompt", "prompt_file"])))]
struct RemoteArgs {
    #[arg(long, default_value = "http://127.0.0.1:30000")]
    endpoint: String,
    /// Expected --served-model-name, not a local GGUF filename.
    #[arg(long)]
    model: String,
    #[arg(long)]
    kt_method: String,
    #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u64).range(1..))]
    timeout_seconds: u64,
    #[arg(long)]
    allow_expert_deferral: bool,
    #[arg(long)]
    input_tokens_file: Option<PathBuf>,
    #[arg(long, allow_hyphen_values = true)]
    prompt: Option<String>,
    #[arg(long)]
    prompt_file: Option<PathBuf>,
    #[arg(long, default_value_t = 32)]
    tokens: u32,
    #[arg(long)]
    fixed_length: bool,
}

#[cfg(feature = "ktransformers")]
fn remote(args: RemoteArgs) -> Result<()> {
    use palito::{
        backend::{CompletionRequest, GenerationInput, RequestBackend},
        ktransformers::{KTransformersBackend, KTransformersConfig},
    };
    let input = match args.input_tokens_file {
        Some(path) => GenerationInput::TokenIds(cli_ui::read_token_ids(&path)?),
        None => GenerationInput::Text(text_input(&args.prompt, &args.prompt_file)?),
    };
    let mut backend = KTransformersBackend::connect(KTransformersConfig {
        endpoint: args.endpoint,
        expected_model: args.model,
        expected_method: args.kt_method,
        timeout: std::time::Duration::from_secs(args.timeout_seconds),
        allow_expert_deferral: args.allow_expert_deferral,
    })?;
    let completion = backend.generate(&CompletionRequest {
        input,
        max_tokens: args.tokens,
        mode: if args.fixed_length {
            GenerationMode::FixedLength
        } else {
            GenerationMode::UntilEog
        },
    })?;
    println!(
        "{}",
        serde_json::to_string(&json!({
            "runner": "rust-ktransformers-http", "model": backend.info(), "completion": completion,
            "execution_scope": "SGLang/KT owns token steps, experts and KV; elapsed includes HTTP and scheduling",
        }))?
    );
    Ok(())
}

fn text_input(prompt: &Option<String>, file: &Option<PathBuf>) -> Result<String> {
    match (prompt, file) {
        (Some(text), None) => Ok(text.clone()),
        (None, Some(path)) => cli_ui::read_text(path),
        _ => Err(palito::Error::Invalid(
            "supply exactly one of --prompt and --prompt-file".into(),
        )),
    }
}

impl ModelArgs {
    fn input(&self, backend: &dyn Backend) -> Result<Vec<i32>> {
        match &self.input_tokens_file {
            Some(path) => cli_ui::read_token_ids(path),
            None => backend.tokenize(&text_input(&self.prompt, &self.prompt_file)?),
        }
    }
}

/// Rewrites llama-server's `-np` for `serve`: clap has no two-letter short flags.
fn normalize_args(args: impl Iterator<Item = OsString>) -> Vec<OsString> {
    let args: Vec<OsString> = args.collect();
    if args.get(1).is_none_or(|command| command != "serve") {
        return args;
    }
    args.into_iter()
        .map(|arg| match arg.to_str() {
            Some("-np") => "--parallel".into(),
            Some(text) => match text.strip_prefix("-np=") {
                Some(value) => format!("--parallel={value}").into(),
                None => arg,
            },
            None => arg,
        })
        .collect()
}

/// `--version` lists the backends and features compiled in, since they change
/// which options exist.
fn long_version() -> String {
    let backends: Vec<&str> = [
        ("cpu", true),
        ("cuda", cfg!(feature = "cuda")),
        ("vulkan", cfg!(feature = "vulkan")),
        ("metal", cfg!(all(feature = "metal", target_os = "macos"))),
    ]
    .into_iter()
    .filter_map(|(name, built)| built.then_some(name))
    .collect();
    let features: Vec<&str> = [
        ("qtip-research", cfg!(feature = "qtip-research")),
        ("ktransformers", cfg!(feature = "ktransformers")),
    ]
    .into_iter()
    .filter_map(|(name, built)| built.then_some(name))
    .collect();
    let features = if features.is_empty() {
        String::new()
    } else {
        format!("; features: {}", features.join(", "))
    };
    format!("{} (backends: {}{features})", env!("CARGO_PKG_VERSION"), backends.join(", "))
}

fn parse_cli() -> Cli {
    let args = normalize_args(std::env::args_os());
    let color = cli_ui::color_choice(&args);
    cli_ui::init_color(color);
    let matches = Cli::command()
        .color(color)
        .long_version(&*Box::leak(long_version().into_boxed_str()))
        .get_matches_from(args);
    Cli::from_arg_matches(&matches).unwrap_or_else(|error| error.exit())
}

fn run_check(dry_run: bool, manifest_path: Option<PathBuf>, profile: Option<String>) -> Result<()> {
    use palito::manager::manifest::{
        DefaultMetadataResolver, HardwareProbe, Manifest, PreflightStatus, estimate_vram,
    };

    let _ = dry_run;
    let manifest = match manifest_path {
        Some(path) => {
            let text = std::fs::read_to_string(&path)?;
            Manifest::from_toml_str(&text)?
        }
        None => {
            let default_path = std::path::Path::new("palito.toml");
            if default_path.is_file() {
                let text = std::fs::read_to_string(default_path)?;
                Manifest::from_toml_str(&text)?
            } else {
                Manifest::embedded_default()
            }
        }
    };

    let device = manifest.runtime.device.unwrap_or(0);
    let hw = HardwareProbe::detect(manifest.runtime.backend.as_deref(), device);
    let resolved = manifest.resolve_profile(&hw, profile.as_deref())?;
    let report = estimate_vram(&resolved, &hw, &DefaultMetadataResolver);
    print!("{}", report.format_table());

    if report.status == PreflightStatus::Fail {
        return Err(palito::Error::Invalid(
            "pre-flight VRAM check failed".into(),
        ));
    }
    Ok(())
}

fn execute() -> Result<()> {
    match parse_cli().command {
        Command::Check {
            dry_run,
            manifest,
            profile,
        } => run_check(dry_run, manifest, profile)?,
        Command::Completions { shell } => {
            clap_complete::generate(shell, &mut Cli::command(), "palito", &mut std::io::stdout());
        }
        #[cfg(feature = "ktransformers")]
        Command::Remote { args } => remote(args)?,
        Command::Run { args } => chat_repl::run_cmd(args)?,
        Command::Chat { args } => chat_repl::run(args)?,
        Command::Serve { args } => server::run(args)?,
        Command::Convert { args } => convert::run(args)?,
        Command::Tune { args } => tune_cmd::tune(args)?,
        Command::Reset { args } => tune_cmd::reset(args)?,
        Command::Pull { args } => hub::commands::pull(args)?,
        Command::List { args } => hub::commands::list(args)?,
        Command::Rm { args } => hub::commands::rm(args)?,
        Command::Tokenize { mut model, text } => {
            hub::commands::resolve_model(&mut model, false)?;
            cli_ui::check_model(&model)?;
            let tokenizer = Tokenizer::open(&model)?;
            let input = text_input(&text.prompt, &text.prompt_file)?;
            let tokens = tokenizer.tokenize(&input)?;
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "prompt_token_ids": tokens,
                    "decoded_text": tokenizer.detokenize(&tokens)?,
                }))?
            );
        }
        Command::Detokenize {
            mut model,
            input_tokens_file,
            tokens,
        } => {
            hub::commands::resolve_model(&mut model, false)?;
            cli_ui::check_model(&model)?;
            let tokenizer = Tokenizer::open(&model)?;
            let tokens = match input_tokens_file {
                Some(path) => cli_ui::read_token_ids(&path)?,
                None => tokens,
            };
            println!(
                "{}",
                serde_json::to_string(&json!({"text": tokenizer.detokenize(&tokens)?}))?
            );
        }
        Command::Generate {
            mut model,
            json_schema,
            stream: true,
            ..
        } => {
            let schema = json_schema
                .as_deref()
                .map(cli_ui::read_json_schema)
                .transpose()?;
            model.check_model()?;
            let config = model.config();
            let backend = model.open()?;
            let input = model.input(backend.as_ref())?;
            let tokenizer = std::sync::Arc::new(Tokenizer::open(&model.model)?);
            let mut executor = Executor::new(backend, config)?;
            executor.detokenize(&[])?;
            let mut text = palito::stream::TextStream::new();
            let mut stdout = std::io::stdout().lock();
            let tok_ref = tokenizer.clone();
            let detokenize = |tokens: &[i32]| tok_ref.detokenize(tokens);
            let result = match schema {
                None => executor.generate_streaming(
                    &input,
                    model.tokens(),
                    GenerationMode::UntilEog,
                    |token| {
                        stdout.write_all(text.push(token, detokenize)?.as_bytes())?;
                        Ok(stdout.flush()?)
                    },
                ),
                Some(schema) => {
                    let vocab = executor.info().vocab_tokens as usize;
                    let decoder = palito::grammar::JsonDecoder::with_tokenizer(
                        vocab,
                        tokenizer.clone(),
                        |id| executor.is_eog(id),
                    )?;
                    let mut constraint = decoder.constraint(&schema)?;
                    let mut sampler =
                        palito::sampling::Sampler::new(palito::sampling::Sampling::GREEDY)?;
                    executor.generate_constrained(
                        &input,
                        model.tokens(),
                        GenerationMode::UntilEog,
                        &mut sampler,
                        Some(&mut constraint),
                        |token| {
                            stdout.write_all(text.push(token, detokenize)?.as_bytes())?;
                            Ok(stdout.flush()?)
                        },
                    )
                }
            };
            writeln!(stdout, "{}", text.finish(detokenize)?)?;
            result?;
        }
        Command::Generate {
            mut model,
            json_schema,
            stream: false,
            ..
        } => {
            let schema = json_schema
                .as_deref()
                .map(cli_ui::read_json_schema)
                .transpose()?;
            model.check_model()?;
            let config = model.config();
            let start = Instant::now();
            let backend = model.open()?;
            let load_ns = start.elapsed().as_nanos();
            let input = model.input(backend.as_ref())?;
            let mut executor = Executor::new(backend, config)?;
            // Check text support before any numerical execution, including ID inputs.
            executor.detokenize(&[])?;
            let sample = match schema {
                None => executor.generate(&input, model.tokens(), GenerationMode::UntilEog)?,
                Some(schema) => {
                    let tokenizer = std::sync::Arc::new(Tokenizer::open(&model.model)?);
                    let vocab = executor.info().vocab_tokens as usize;
                    let decoder = palito::grammar::JsonDecoder::with_tokenizer(
                        vocab,
                        tokenizer,
                        |id| executor.is_eog(id),
                    )?;
                    let mut constraint = decoder.constraint(&schema)?;
                    let mut sampler =
                        palito::sampling::Sampler::new(palito::sampling::Sampling::GREEDY)?;
                    executor.generate_constrained(
                        &input,
                        model.tokens(),
                        GenerationMode::UntilEog,
                        &mut sampler,
                        Some(&mut constraint),
                        |_| Ok(()),
                    )?
                }
            };
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "runner": "rust-independent",
                    "load_ns": load_ns,
                    "prompt_token_ids": input,
                    "text": executor.detokenize(&sample.generated_tokens)?,
                    "sample": sample,
                    "memory": executor.memory_usage(),
                }))?
            );
        }
        Command::Bench {
            mut model,
            warmups,
            repetitions,
        } => {
            model.check_model()?;
            let config = model.config();
            let start = Instant::now();
            let backend = model.open()?;
            let load_ns = start.elapsed().as_nanos();
            let kv_precision = backend.kv_precision();
            let input = model.input(backend.as_ref())?;
            let mut executor = Executor::new(backend, config.clone())?;
            for _ in 0..warmups {
                executor.generate(&input, model.tokens(), GenerationMode::FixedLength)?;
            }
            let mut samples = Vec::new();
            for _ in 0..repetitions {
                samples.push(executor.generate(
                    &input,
                    model.tokens(),
                    GenerationMode::FixedLength,
                )?);
            }
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "schema_version": 1, "runner": "rust-independent",
                    "load_ns": load_ns, "model": executor.info(), "config": config,
                    "execution": model.execution(executor.info(), kv_precision),
                    "memory": executor.memory_usage(),
                    "expanded_weight_bytes": model.f32_weights.then_some(executor.info().parameters * 4),
                    "prompt_tokens": input.len(), "prompt_token_ids": input, "samples": samples,
                }))?
            );
        }
        Command::Logits { mut model } => {
            model.check_model()?;
            let config = model.config();
            config.validate()?;
            let mut backend = model.open()?;
            let input = model.input(backend.as_ref())?;
            if input.is_empty() || input.len() > config.context_tokens as usize {
                return Err(palito::Error::Invalid(
                    "invalid prompt length".into(),
                ));
            }
            for (i, chunk) in input.chunks(config.prefill_chunk as usize).enumerate() {
                backend.evaluate(chunk, (i * config.prefill_chunk as usize) as u32)?;
            }
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "model": backend.info(), "prompt_token_ids": input, "logits": backend.logits()?,
                }))?
            );
        }
    }
    Ok(())
}

fn main() {
    #[cfg(feature = "cuda")]
    jit_cache::configure();
    if let Err(error) = execute() {
        cli_ui::report(&error);
        std::process::exit(cli_ui::exit_code());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn np_is_an_alias_of_parallel() {
        let parsed = |a: &[&str]| normalize_args(a.iter().map(OsString::from));
        assert_eq!(
            parsed(&["palito", "serve", "-np", "4"]),
            ["palito", "serve", "--parallel", "4"]
        );
        assert_eq!(
            parsed(&["palito", "serve", "-np=4"]),
            ["palito", "serve", "--parallel=4"]
        );
        assert_eq!(
            parsed(&["palito", "chat", "-np", "4"]),
            ["palito", "chat", "-np", "4"]
        );
    }

    #[test]
    fn json_and_stream_are_exclusive() {
        let base = ["palito", "generate", "--model", "m.gguf", "--prompt", "x"];
        assert!(Cli::try_parse_from([&base[..], &["--json"]].concat()).is_ok());
        assert!(Cli::try_parse_from([&base[..], &["--json", "--stream"]].concat()).is_err());
    }

    #[test]
    fn sizes_accept_units_and_short_aliases() {
        let base = ["palito", "bench", "--model", "m.gguf", "--prompt", "x"];
        let parsed = Cli::try_parse_from([&base[..], &["--memory-limit", "2GiB"]].concat()).unwrap();
        let Command::Bench { model, .. } = parsed.command else { unreachable!() };
        assert_eq!(model.memory_limit_bytes, Some(2 << 30));
        assert!(Cli::try_parse_from([&base[..], &["--prefix-cache-bytes", "lots"]].concat()).is_err());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_device_is_an_alias_of_gpu_device() {
        let base = ["palito", "chat", "--model", "m.gguf", "--backend", "cuda"];
        for flag in ["--gpu-device", "--cuda-device"] {
            assert!(Cli::try_parse_from([&base[..], &[flag, "1"]].concat()).is_ok());
        }
    }

    #[test]
    fn detokenize_takes_a_file_or_inline_ids() {
        let base = ["palito", "detokenize", "--model", "m.gguf"];
        assert!(Cli::try_parse_from(base).is_err());
        assert!(Cli::try_parse_from([&base[..], &["--tokens", "1,2,3"]].concat()).is_ok());
        assert!(Cli::try_parse_from([&base[..], &["--input-tokens-file", "-"]].concat()).is_ok());
        assert!(
            Cli::try_parse_from([&base[..], &["--tokens", "1", "--input-tokens-file", "-"]].concat())
                .is_err()
        );
    }

    #[test]
    fn negative_temperature_reaches_validation() {
        let args = ["palito", "chat", "--model", "m.gguf", "--temperature", "-1"];
        assert!(Cli::try_parse_from(args).is_ok());
    }

    #[test]
    fn check_subcommand_accepts_dry_run_manifest_and_profile() {
        let parsed = Cli::try_parse_from([
            "palito",
            "check",
            "--dry-run",
            "--manifest",
            "palito.toml",
            "--profile",
            "compact_8gb",
        ])
        .expect("palito check --dry-run should parse");
        let Command::Check {
            dry_run,
            manifest,
            profile,
        } = parsed.command
        else {
            unreachable!()
        };
        assert!(dry_run);
        assert_eq!(manifest, Some(PathBuf::from("palito.toml")));
        assert_eq!(profile.as_deref(), Some("compact_8gb"));
    }

    #[test]
    fn cli_definition_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn parallel_is_limited_to_64() {
        let base = ["palito", "serve", "--model", "m.gguf", "--parallel"];
        assert!(Cli::try_parse_from([&base[..], &["64"]].concat()).is_ok());
        assert!(Cli::try_parse_from([&base[..], &["0"]].concat()).is_err());
        assert!(Cli::try_parse_from([&base[..], &["65"]].concat()).is_err());
    }

    #[test]
    fn serve_accepts_config_and_uds_or_single_model() {
        assert!(
            Cli::try_parse_from([
                "palito",
                "serve",
                "--config",
                "palito.toml",
                "--uds",
                "/tmp/palito.sock",
                "--profile",
                "compact_8gb",
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["palito", "serve", "--model", "m.gguf"]).is_ok());
        // Neither --model nor --config should fail (unless PALITO_MODEL is set; use env-safe check via conflicts).
        assert!(
            Cli::try_parse_from([
                "palito",
                "serve",
                "--model",
                "m.gguf",
                "--config",
                "palito.toml",
            ])
            .is_err()
        );
    }

    #[test]
    fn model_commands_require_exactly_one_input_source() {
        for command in ["generate", "bench", "logits"] {
            let args = ["palito", command, "--model", "unused.gguf"];
            assert!(Cli::try_parse_from(args).is_err());
            for source in ["--input-tokens-file", "--prompt", "--prompt-file"] {
                assert!(
                    Cli::try_parse_from([args.as_slice(), &[source, "input"]].concat()).is_ok()
                );
                for other in ["--input-tokens-file", "--prompt", "--prompt-file"] {
                    if source != other {
                        assert!(
                            Cli::try_parse_from(
                                [args.as_slice(), &[source, "input", other, "input"]].concat()
                            )
                            .is_err()
                        );
                    }
                }
            }
        }
        let args = ["palito", "tokenize", "--model", "unused.gguf"];
        assert!(Cli::try_parse_from(args).is_err());
        assert!(Cli::try_parse_from([args.as_slice(), &["--prompt", ""]].concat()).is_ok());
        assert!(
            Cli::try_parse_from(
                [
                    args.as_slice(),
                    &["--prompt", "text", "--prompt-file", "input"]
                ]
                .concat()
            )
            .is_err()
        );
    }
}
