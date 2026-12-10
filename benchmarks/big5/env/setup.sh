#!/usr/bin/env bash
# Reproducible environment setup for Palito vs The Big 5 benchmarks.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
VENV_DIR="$ROOT/target/big5-venvs"
MODEL_DIR="$ROOT/target/big5-models"
mkdir -p "$VENV_DIR" "$MODEL_DIR"

echo "1. Verify Palito, llama.cpp CUDA 13, Ollama, and vLLM"
palito --version
ollama --version || true
vllm --version || true
LD_LIBRARY_PATH="$ROOT/target/benchmark-llama-cuda13/bin:$ROOT/.venv-cuda-bench/lib/python3.11/site-packages/nvidia/cu13/lib" \
  "$ROOT/target/benchmark-llama-cuda13/bin/llama-server" --version

echo "2. Stage ExLlamaV3 (isolated uv venv inheriting system PyTorch cu130)"
export UV_HTTP_TIMEOUT=300
if [ ! -x "$VENV_DIR/exl3/bin/python" ]; then
  uv venv "$VENV_DIR/exl3" --python "$(which python3)" --system-site-packages
  uv pip install --python "$VENV_DIR/exl3/bin/python" --no-deps exllamav3
  uv pip install --python "$VENV_DIR/exl3/bin/python" marisa-trie formatron || true
fi

echo "3. Stage SGLang (isolated uv venv inheriting system PyTorch cu130)"
if [ ! -x "$VENV_DIR/sglang/bin/python" ]; then
  uv venv "$VENV_DIR/sglang" --python "$(which python3)" --system-site-packages
  uv pip install --python "$VENV_DIR/sglang/bin/python" sglang || true
fi

echo "4. Stage matched HuggingFace checkpoints (EXL3 3.0bpw & Qwen3-8B-FP8)"
python3 - <<PY
from huggingface_hub import snapshot_download
import os
base = "$MODEL_DIR"
snapshot_download("turboderp/Llama-3.1-8B-Instruct-exl3", revision="3.0bpw", local_dir=os.path.join(base, "Llama-3.1-8B-Instruct-exl3-3.0bpw"))
snapshot_download("Qwen/Qwen3-8B-FP8", local_dir=os.path.join(base, "Qwen3-8B-FP8"))
PY

echo "Setup complete."
