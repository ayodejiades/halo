#!/usr/bin/env bash
# Evaluate a model on one H200 as a Hugging Face Job: vLLM serves it, the harness runs against it, and the
# episodes and reports land in hf://buckets/$HF_USER/halo-runs/<run>.
#
#   HF_USER=<you> [PASS_RATES=1] scripts/hf_jobs_eval.sh <model id> [tag]
#   HF_USER=<you> STAGES="groups rates" RATE_TEMP=0.7 scripts/hf_jobs_eval.sh <model id> [tag]
#   HF_USER=<you> STAGES="api" scripts/hf_jobs_eval.sh <model id> [tag]     # a real expert, served alongside
# STAGES, RATE_TEMP, GROUP_TEMPS, GROUP_TASKS, GROUP_K, EXPERT_SERVE and EXPERT_TOOLS are passed through (see eval_in_job.sh).
#
# Needs data/ built (python -m needtoknow.build_dataset --out data) and HF_TOKEN stored as an HF Jobs secret.
# Only the package, the scripts and data/ are uploaded (never .env).
set -euo pipefail

: "${HF_USER:?set HF_USER to your Hugging Face user name}"
cd "$(dirname "$0")/.."
MODEL="${1:?model id}"
TAG="${2:-base}"
RUN="${RUN:-ntk-eval-${TAG}-$(date +%m%d-%H%M)}"
HALO_TAG="${HALO_TAG:-1.3.0}"
for f in test ood train; do [ -f "data/$f.jsonl" ] || { echo "build data/ first" >&2; exit 1; }; done

STAGE=".job/${RUN}"
rm -rf "$STAGE" && mkdir -p "$STAGE/data"
cp -R needtoknow scripts "$STAGE/"
cp data/test.jsonl data/ood.jsonl data/train.jsonl "$STAGE/data/"
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +

hf jobs run --detach --name "$RUN" --flavor h200 --timeout 2h \
  --secrets HF_TOKEN -e "PASS_RATES=${PASS_RATES:-0}" -e "STAGES=${STAGES:-smoke test ood bounds}" \
  -e "RATE_TEMP=${RATE_TEMP:-1.0}" -e "GROUP_TEMPS=${GROUP_TEMPS:-1.0 0.7}" \
  -e "GROUP_TASKS=${GROUP_TASKS:-400}" -e "GROUP_K=${GROUP_K:-8}" \
  -e "EXPERT_SERVE=${EXPERT_SERVE:-mistralai/Mistral-Small-3.2-24B-Instruct-2506}" -e "EXPERT_TOOLS=${EXPERT_TOOLS-python}" \
  -v "./${STAGE}:/code:ro" \
  -v "hf://buckets/${HF_USER}/halo-runs:/outputs" \
  "public.ecr.aws/whitecircle/halo:vllm-0.32.0-${HALO_TAG}" -- \
  bash /code/scripts/eval_in_job.sh "$MODEL" "$TAG" "/outputs/${RUN}"

echo "started ${RUN}; results: hf buckets list ${HF_USER}/halo-runs/${RUN}"
