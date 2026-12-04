#!/usr/bin/env bash
# Runs inside a Hugging Face Job on Halo's vLLM image (started by hf_jobs_eval.sh): serve the model, then run
# the stages named in STAGES (default "smoke test ood bounds"):
#   smoke   tool calls parse                     test, ood  local and agent policies
#   bounds  oracle and random routes at the agent's delegation rate (needs test)
#   rates   each training task's solo solve rate: 4 samples at RATE_TEMP (default 1.0); PASS_RATES=1 adds it
#   groups  agent rollouts as GRPO sees them: GROUP_K samples (8) of GROUP_TASKS training tasks (400) at each
#           temperature in GROUP_TEMPS ("1.0 0.7"), summarised by needtoknow.rollout_check
#   eval_in_job.sh <model> <tag> <output dir>
set -uo pipefail
MODEL="$1"; TAG="$2"; OUT="$3"
STAGES="${STAGES:-smoke test ood bounds}"
[ "${PASS_RATES:-0}" = 1 ] && STAGES="$STAGES rates"
has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p "$OUT"
cp -R /code /tmp/run && cd /tmp/run
exec > >(tee -a "$OUT/job.log") 2>&1

VLLM_SERVER_DEV_MODE=0 vllm serve "$MODEL" --port 8000 \
  --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 \
  --enable-auto-tool-choice --tool-call-parser mistral --enable-prefix-caching \
  > "$OUT/vllm.log" 2>&1 &
SERVER=$!

python3 - <<'EOF' || { echo "server never came up"; tail -50 "$OUT/vllm.log"; exit 1; }
import time, urllib.request
for _ in range(360):
    try:
        if urllib.request.urlopen("http://localhost:8000/health", timeout=5).status == 200:
            print("server up", flush=True); raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        time.sleep(5)
raise SystemExit(1)
EOF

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
if has rates; then
  echo "=== solo solve rates on the training split (4 samples at temperature ${RATE_TEMP:-1.0})"
  $EV --data data/train.jsonl --split train -n 4000 --policy local --samples 4 --temperature "${RATE_TEMP:-1.0}" \
    --workers 128 --tag "${TAG}-rate-t${RATE_TEMP:-1.0}"
fi
kill "$SERVER" 2>/dev/null
echo "=== done"
