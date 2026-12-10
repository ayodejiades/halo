#!/usr/bin/env bash
# General regression check: the base model and a trained checkpoint on two of Halo's own environments, through
# Halo's eval_env.py (training's own episode loop), to show what fine-tuning did outside Need-to-Know:
#   simpleqa  qa_search on SimpleQA with Tavily web search: factual QA and tool use; SIMPLEQA_N rows (100)
#   mmlu      exam_qa on MMLU, closed book, every subject: knowledge; MMLU_N rows (0 = all 14,042)
# Both models get the same command, temperature 0 and seed 0, and are served under one name.
#
#   HF_USER=<you> scripts/hf_jobs_regression.sh <checkpoint, e.g. /outputs/<run>/checkpoint-125> [run name]
#
# Two jobs in one network group, the layout training used: a vLLM job on one H200 serving both models side by side
# (the base on port 8000, the checkpoint on 8001), and an eval job that runs this checkout's Halo, the code that
# trained the model, against them. HF Jobs refuses CPU and small-GPU flavors next to an H200 in a network group,
# so the eval job runs on an A100 (EVAL_FLAVOR), the cheapest flavor it accepted. Results land in hf://buckets/$HF_USER/halo-runs/<run>.
#
# TAVILY_API_KEY comes from the environment or .env and reaches the job only as an HF Jobs secret. Each search is
# one Tavily credit: SIMPLEQA_N=100 at MAX_TURNS=5 spends at most about 400 per model, usually far fewer.
# The vLLM job does not stop by itself: cancel it once the eval job ends. Its timeout (JOB_TIMEOUT, 90m) bounds it.
# EVAL_ONLY=1 with the same run name starts only the eval job, against a vLLM job of that run that is still up.
set -euo pipefail

: "${HF_USER:?set HF_USER to your Hugging Face user name}"
cd "$(dirname "$0")/.."
CKPT="${1:?checkpoint path or model id}"
RUN="${2:-ntk-regression-$(date +%m%d-%H%M)}"
BASE="${BASE_MODEL:-mistralai/Ministral-3-3B-Instruct-2512-BF16}"
HALO_TAG="${HALO_TAG:-1.3.0}"
GROUP="${RUN}"

env_value() { [ -f .env ] && sed -n "s/^$1=//p" .env | tail -1 | sed -e 's/[[:space:]]*#.*$//' -e 's/[[:space:]]*$//' -e 's/^["'"'"']//' -e 's/["'"'"']$//'; }
: "${TAVILY_API_KEY:=$(env_value TAVILY_API_KEY)}"
[ -n "$TAVILY_API_KEY" ] || { echo "SimpleQA needs TAVILY_API_KEY (in .env or the environment)" >&2; exit 1; }
export TAVILY_API_KEY

STAGE=".job/${RUN}"
rm -rf "$STAGE" && mkdir -p "$STAGE"
cp -R ../halo ../scripts ../jinja-templates "$STAGE/"
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +

# shellcheck disable=SC2016
SERVE='mkdir -p "/outputs/$RUN"
up() { python3 - "$1" <<EOF
import sys, time, urllib.request
for _ in range(360):
    try:
        if urllib.request.urlopen(f"http://localhost:{sys.argv[1]}/health", timeout=5).status == 200:
            raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        time.sleep(5)
raise SystemExit(1)
EOF
}
serve() { VLLM_SERVER_DEV_MODE=0 vllm serve "$1" --port "$2" --served-model-name "$NAME" \
  --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser mistral --gpu-memory-utilization 0.42 > "/outputs/$RUN/vllm-$3.log" 2>&1 & }
serve "$BASE" 8000 base; up 8000 || { echo "base server never came up"; exit 1; }
serve "$CKPT" 8001 ckpt; up 8001 || { echo "checkpoint server never came up"; exit 1; }
echo "both servers up"; wait'

# shellcheck disable=SC2016
EVAL='set -u; cp -R /code /tmp/run; cd /tmp/run; O="/outputs/$RUN"; mkdir -p "$O"
H="http://${HF_NETWORK_GROUP_PREFIX}vllm"
python3 - "$H" <<EOF || { echo "servers never came up"; exit 1; }
import sys, time, urllib.request
for port in (8000, 8001):
    for _ in range(360):
        try:
            if urllib.request.urlopen(f"{sys.argv[1]}:{port}/health", timeout=5).status == 200:
                print(f"server on {port} up", flush=True); break
        except Exception:
            time.sleep(5)
    else:
        raise SystemExit(1)
EOF
run() {  # run <side> <port>
  E="env PYTHONPATH=/tmp/run python3 scripts/environments/inference/eval_env.py --base_url $H:$2/v1 --model $NAME --temperature 0 --seed 0"
  $E --env_type qa_search --dataset basicv8vc/SimpleQA --split test --prompt_field problem --answer_field answer \
    --num_examples "$SIMPLEQA_N" --max_turns "$MAX_TURNS" --max_workers 16 --max_tokens 4096 \
    --env_kwargs "{\"search_backend\": \"tavily\"}" --output_path "$O/simpleqa-$1.json" > "$O/simpleqa-$1.log" 2>&1
  echo "simpleqa $1 exit $?"
  $E --env_type exam_qa --dataset cais/mmlu --config all --split test --prompt_field question --answer_field answer \
    --context_fields choices --group_by subject --num_examples "$MMLU_N" --max_workers 64 --max_tokens 2048 \
    --output_path "$O/mmlu-$1.json" > "$O/mmlu-$1.log" 2>&1
  echo "mmlu $1 exit $?"
}
run base 8000 & run ckpt 8001 & wait; echo "=== done"'

COMMON=(-e "RUN=${RUN}" -e "NAME=${BASE}" -v "hf://buckets/${HF_USER}/halo-runs:/outputs")
[ "${EVAL_ONLY:-0}" = 1 ] || hf jobs run --detach --name "${RUN}-vllm" --flavor h200 --timeout "${JOB_TIMEOUT:-90m}" \
  --network-group "$GROUP" --network-alias vllm --secrets HF_TOKEN \
  -e "BASE=${BASE}" -e "CKPT=${CKPT}" "${COMMON[@]}" \
  "public.ecr.aws/whitecircle/halo:vllm-0.32.0-${HALO_TAG}" -- bash -c "$SERVE"

hf jobs run --detach --name "${RUN}-eval" --flavor "${EVAL_FLAVOR:-a100-large}" --timeout "${JOB_TIMEOUT:-90m}" \
  --network-group "$GROUP" --network-alias eval --secrets HF_TOKEN --secrets TAVILY_API_KEY \
  -e "SIMPLEQA_N=${SIMPLEQA_N:-100}" -e "MAX_TURNS=${MAX_TURNS:-5}" -e "MMLU_N=${MMLU_N:-0}" "${COMMON[@]}" \
  -v "./${STAGE}:/code:ro" \
  "public.ecr.aws/whitecircle/halo:hopper-${HALO_TAG}" -- bash -c "$EVAL"

echo "started ${RUN}: the vLLM job and the eval job; results: hf buckets list ${HF_USER}/halo-runs/${RUN}"
