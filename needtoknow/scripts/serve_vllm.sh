#!/usr/bin/env bash
# Serve a model for evaluation (base release or a trained checkpoint) with the tool format training uses.
#   scripts/serve_vllm.sh mistralai/Ministral-3-3B-Instruct-2512-BF16 [port]
# Then: python -m needtoknow.evaluate --policy local --policy agent --model <same id> --tag base
set -euo pipefail
MODEL="${1:?model id or checkpoint path}"
PORT="${2:-8000}"
exec vllm serve "$MODEL" --port "$PORT" \
  --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 \
  --enable-auto-tool-choice --tool-call-parser mistral --enable-prefix-caching
