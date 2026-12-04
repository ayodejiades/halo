#!/usr/bin/env bash
# Runs inside a Hugging Face Job on Halo's vLLM image (started by hf_jobs_eval.sh): serve the model, check its
# tool calls, evaluate it, and with PASS_RATES=1 measure each training task's solo solve rate.
#   eval_in_job.sh <model> <tag> <output dir>
set -uo pipefail
MODEL="$1"; TAG="$2"; OUT="$3"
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

echo "=== smoke"
python3 -m needtoknow.smoke --model "$MODEL" > "$OUT/smoke.json"; SMOKE=$?
tail -1 "$OUT/smoke.json"
[ "$SMOKE" = 0 ] || echo "WARNING: tool calls came back as text; check --tool-call-parser (see smoke.json)"

EV="python3 -m needtoknow.evaluate --model $MODEL --tag $TAG --out $OUT --workers 64"
echo "=== test";  $EV --data data/test.jsonl --split test -n 500 --policy local --policy agent
echo "=== ood";   $EV --data data/ood.jsonl --split ood -n 300 --policy local --policy agent
RATE=$(python3 -c "import json;print(json.load(open('$OUT/test-agent-$TAG-sim.report.json'))['overall']['delegation_rate'])")
echo "=== routing bounds at the agent's delegation rate $RATE"
$EV --data data/test.jsonl --split test -n 500 --policy oracle_route --policy random_route \
  --local-results "$OUT/test-local-$TAG-sim.jsonl" --route-rate "$RATE"
if [ "${PASS_RATES:-0}" = 1 ]; then
  echo "=== solo solve rates on the training split (4 samples at temperature 1)"
  $EV --data data/train.jsonl --split train -n 4000 --policy local --samples 4 --temperature 1.0 \
    --workers 128 --tag "${TAG}-rate"
fi
kill "$SERVER" 2>/dev/null
echo "=== done"
