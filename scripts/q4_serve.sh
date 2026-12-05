#!/bin/sh
# Start the Qwen4 server (OpenAI API at /v1, Ollama API at /api) on port 8082.
#   scripts/q4_serve.sh                  # defaults: kernels, MTP k=2, 6-bit dense matrices, thinking off
#   scripts/q4_serve.sh --think          # any `mlx_spec serve-q4` option
# opencode:  opencode -m qwen4-local/qwen4          (provider in ~/.config/opencode/opencode.jsonc)
# ollama:    OLLAMA_HOST=127.0.0.1:8082 ollama run qwen4
cd "$(dirname "$0")/.." || exit 1
exec scripts/gpu.py .venv/bin/python -m mlx_spec serve-q4 "$@"
