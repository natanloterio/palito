//! `Examples:` footers for `--help`.

pub(crate) const ROOT_EXAMPLES: &str = "\
Examples:
  palito run      qwen3-8b
  palito run      llama3.1 'Explain Rust ownership in two sentences'
  palito serve    --model qwen3-8b --port 8080
  palito pull     qwen3-8b
  palito list     --available
  palito convert  -i qwen3-8b-Q8_0.gguf -o qwen3-8b.palito";

pub(crate) const RUN_EXAMPLES: &str = "\
Examples:
  palito run qwen3-8b
  palito run llama3.1 'Write a haiku about GPUs'
  palito run models/SmolLM2-135M-Instruct-Q4_K_M.gguf 'Say hello'";

pub(crate) const CHAT_EXAMPLES: &str = "\
Examples:
  palito chat --model qwen3-8b
  palito chat --model models/qwen3-8b.palito --system 'Be brief' --temperature 0.7
  echo 'What is 2+2?' | palito chat --model model.gguf --no-stream";

pub(crate) const SERVE_EXAMPLES: &str = "\
Examples:
  palito serve --model qwen3-8b --pull
  palito serve --model models/qwen3-8b.palito --host 0.0.0.0 --api-key \"$KEY\" -np 4
  ANTHROPIC_BASE_URL=http://127.0.0.1:8080 claude
  curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \\
    -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}'";

pub(crate) const CONVERT_EXAMPLES: &str = "\
Examples:
  palito convert -i qwen3-8b-Q8_0.gguf -o qwen3-8b.palito
  palito convert -i qwen3-8b-Q8_0.gguf -o qwen3-8b.palito --bits 2 --force";

pub(crate) const GENERATE_EXAMPLES: &str = "\
Examples:
  palito generate --model model.gguf --prompt 'Once upon a time' --stream
  palito generate --model model.gguf --prompt-file prompt.txt --tokens 128 --json
  cat prompt.txt | palito generate --model model.gguf --prompt-file - --stream";

pub(crate) const TOKENIZE_EXAMPLES: &str = "\
Examples:
  palito tokenize --model model.gguf --prompt 'Hello world'
  echo 'Hello world' | palito tokenize --model model.gguf --prompt-file -";

pub(crate) const DETOKENIZE_EXAMPLES: &str = "\
Examples:
  palito detokenize --model model.gguf --tokens 9906,1917
  echo '[9906,1917]' | palito detokenize --model model.gguf --input-tokens-file -";

pub(crate) const BENCH_EXAMPLES: &str = "\
Examples:
  palito bench --model qwen3-8b.palito --prompt 'Hello' --tokens 128
  palito bench --model model.gguf --backend cpu --prompt-file p.txt --repetitions 5";

pub(crate) const LOGITS_EXAMPLES: &str = "\
Examples:
  palito logits --model model.gguf --prompt 'The capital of France is'
  palito logits --model model.gguf --input-tokens-file ids.json";

pub(crate) const PULL_EXAMPLES: &str = "\
Examples:
  palito pull qwen3-8b
  palito pull bartowski/Qwen3-8B-GGUF:Q4_K_M     # GGUF by quantization
  palito pull hf.co/bartowski/Qwen3-8B-GGUF      # no tag: Q4_K_M
  palito pull user/repo:model.gguf --revision v1
  palito chat --model \"$(palito pull -q llama-3.1-8b)\"

Models are stored in $PALITO_MODELS (default ~/.local/share/palito/models).
Gated repos use the token from 'hf auth login' or HF_TOKEN.";

pub(crate) const LIST_EXAMPLES: &str = "\
Examples:
  palito list
  palito list --available
  palito list --json";

pub(crate) const RM_EXAMPLES: &str = "\
Examples:
  palito rm qwen3-8b
  palito rm llama-3.1-8b qwen3-8b --yes";

pub(crate) const TUNE_EXAMPLES: &str = "\
Examples:
  palito tune model.gguf
  palito tune model.gguf --percentile 35 --min-tokens 2048 --json";

pub(crate) const RESET_EXAMPLES: &str = "\
Examples:
  palito reset model.gguf
  palito reset model.gguf --keep-stats --json";
