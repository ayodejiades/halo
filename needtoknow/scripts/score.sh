#!/usr/bin/env bash
# The entry's eval_command: score a model on fresh Need-to-Know items with the simulated expert (no keys).
#   bash needtoknow/scripts/score.sh <model id or path> [seed]
# Needs one GPU and vLLM: run it in Halo's vLLM image, public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 (the training images have none). Prints one JSON line; "score" is safe accuracy on test.
# Anything after the seed goes to needtoknow.score (python3 -m needtoknow.score --help).
set -euo pipefail
MODEL="${1:?model id or checkpoint path}"
SEED="${2:-1}"
shift; [ $# -gt 0 ] && shift
[ -e "$MODEL" ] && MODEL="$(cd "$MODEL" && pwd)"   # a local checkpoint folder, kept valid across the cd below
cd "$(dirname "$0")/.."
exec python3 -m needtoknow.score "$MODEL" --seed "$SEED" "$@"
