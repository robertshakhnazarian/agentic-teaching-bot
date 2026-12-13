#!/usr/bin/env bash
# Starts the local LLM with llama.cpp + Metal (Apple GPU).
#   bash scripts/start_llm.sh            -> Qwen2.5-7B-Instruct Q4_K_M  (fast, ~4.7 GB)
#   MODEL=14b bash scripts/start_llm.sh  -> Qwen2.5-14B-Instruct Q4_K_M (better, ~9 GB, fine on 32 GB RAM)
set -euo pipefail
case "${MODEL:-7b}" in
  14b) HF="bartowski/Qwen2.5-14B-Instruct-GGUF:Q4_K_M" ;;
  3b)  HF="bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M" ;;
  *)   HF="bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M" ;;
esac
echo "Starting llama-server with $HF on http://localhost:8080/v1"
# -c context length, -ngl 99 = all layers on the Apple GPU (Metal), --jinja = use the model's chat template
exec llama-server -hf "$HF" -c 16384 -ngl 99 --jinja --port 8080 --host 127.0.0.1
