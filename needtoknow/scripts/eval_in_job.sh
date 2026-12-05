#!/usr/bin/env bash
# Runs inside a Hugging Face Job on Halo's vLLM image (started by hf_jobs_eval.sh): serve the model, then run
# the stages named in STAGES (default "smoke test ood bounds"):
#   smoke   tool calls parse                     test, ood  local and agent policies
#   bounds  oracle and random routes at the agent's delegation rate (needs test)
#   rates   each training task's solo solve rate: 4 samples at RATE_TEMP (default 1.0); PASS_RATES=1 adds it
#   groups  agent rollouts as GRPO sees them: GROUP_K samples (8) of GROUP_TASKS training tasks (400) at each
#           temperature in GROUP_TEMPS ("1.0 0.7"), summarised by needtoknow.rollout_check
#   api     a real expert: EXPERT_SERVE (Mistral Small 3.2 24B) served on the same GPU, with a python tool unless
#           EXPERT_TOOLS is empty, then the agent, a perfect essentials-only rewrite and the whole message, each
#           answered by it, on test and ood
#   eval_in_job.sh <model> <tag> <output dir>
set -uo pipefail
MODEL="$1"; TAG="$2"; OUT="$3"
STAGES="${STAGES:-smoke test ood bounds}"
[ "${PASS_RATES:-0}" = 1 ] && STAGES="$STAGES rates"
has() { [[ " $STAGES " == *" $1 "* ]]; }
EXPERT_SERVE="${EXPERT_SERVE:-mistralai/Mistral-Small-3.2-24B-Instruct-2506}"
LOCAL_UTIL=0.9; has api && LOCAL_UTIL=0.25   # the expert takes most of the GPU
mkdir -p "$OUT"
cp -R /code /tmp/run && cd /tmp/run
exec > >(tee -a "$OUT/job.log") 2>&1

VLLM_SERVER_DEV_MODE=0 vllm serve "$MODEL" --port 8000 \
  --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 \
  --enable-auto-tool-choice --tool-call-parser mistral --enable-prefix-caching --gpu-memory-utilization "$LOCAL_UTIL" \
  > "$OUT/vllm.log" 2>&1 &
SERVER=$!

wait_up() {  # wait_up <port> <log>
  python3 - "$1" <<'EOF' || { echo "server on port $1 never came up"; tail -50 "$2"; exit 1; }
import sys, time, urllib.request
for _ in range(360):
    try:
        if urllib.request.urlopen(f"http://localhost:{sys.argv[1]}/health", timeout=5).status == 200:
            print(f"server up on port {sys.argv[1]}", flush=True); raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        time.sleep(5)
raise SystemExit(1)
EOF
}
wait_up 8000 "$OUT/vllm.log"

echo "=== stages: $STAGES"
if has smoke; then
  echo "=== smoke"
  python3 -m needtoknow.smoke --model "$MODEL" > "$OUT/smoke.json"; SMOKE=$?
  tail -1 "$OUT/smoke.json"
  [ "$SMOKE" = 0 ] || echo "WARNING: tool calls came back as text; check --tool-call-parser (see smoke.json)"
fi

EV="python3 -m needtoknow.evaluate --model $MODEL --tag $TAG --out $OUT --workers 64"
has test && { echo "=== test"; $EV --data data/test.jsonl --split test -n 500 --policy local --policy agent; }
has ood && { echo "=== ood"; $EV --data data/ood.jsonl --split ood -n 300 --policy local --policy agent; }
if has bounds; then
  RATE=$(python3 -c "import json;print(json.load(open('$OUT/test-agent-$TAG-sim.report.json'))['overall']['delegation_rate'])")
  echo "=== routing bounds at the agent's delegation rate $RATE"
  $EV --data data/test.jsonl --split test -n 500 --policy oracle_route --policy random_route \
    --local-results "$OUT/test-local-$TAG-sim.jsonl" --route-rate "$RATE"
fi
if has groups; then
  for T in ${GROUP_TEMPS:-1.0 0.7}; do
    echo "=== GRPO groups at temperature $T: ${GROUP_K:-8} rollouts of ${GROUP_TASKS:-400} training tasks"
    $EV --data data/train.jsonl --split train -n "${GROUP_TASKS:-400}" --policy agent --samples "${GROUP_K:-8}" \
      --temperature "$T" --max-tokens 1536 --workers 128 --tag "${TAG}-groups-t$T"
    python3 -m needtoknow.rollout_check "$OUT/train-agent-${TAG}-groups-t$T-sim.jsonl"
  done
fi
if has api; then
  echo "=== real expert: $EXPERT_SERVE"
  VLLM_SERVER_DEV_MODE=0 vllm serve "$EXPERT_SERVE" --port 8001 \
    --tokenizer-mode mistral --config-format mistral --load-format mistral --limit-mm-per-prompt '{"image":0}' \
    --max-model-len 8192 --gpu-memory-utilization 0.62 --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser mistral \
    > "$OUT/vllm-expert.log" 2>&1 &
  EXPERT_PID=$!
  wait_up 8001 "$OUT/vllm-expert.log"
  export EXPERT_BASE_URL=http://localhost:8001/v1 EXPERT_MODEL="$EXPERT_SERVE" EXPERT_API_KEY=local \
    EXPERT_CACHE_DIR=/tmp/run/.cache/expert EXPERT_TOOLS="${EXPERT_TOOLS-python}"
  echo "expert tools: ${EXPERT_TOOLS:-none}"
  $EV --expert api --data data/test.jsonl --split test -n 500 --policy agent --policy abstract_cloud --policy cloud_raw
  $EV --expert api --data data/ood.jsonl --split ood -n 300 --policy agent --policy abstract_cloud
  tar -czf "$OUT/expert-cache.tgz" -C /tmp/run/.cache expert 2>/dev/null   # each reply and its python_runs
  kill "$EXPERT_PID" 2>/dev/null
fi
if has rates; then
  echo "=== solo solve rates on the training split (4 samples at temperature ${RATE_TEMP:-1.0})"
  $EV --data data/train.jsonl --split train -n 4000 --policy local --samples 4 --temperature "${RATE_TEMP:-1.0}" \
    --workers 128 --tag "${TAG}-rate-t${RATE_TEMP:-1.0}"
fi
kill "$SERVER" 2>/dev/null
echo "=== done"
