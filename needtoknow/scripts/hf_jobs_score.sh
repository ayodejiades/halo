#!/usr/bin/env bash
# Run the eval_command (scripts/score.sh) as a Hugging Face Job, once per seed, the way the judges run it: on one
# H200 with Halo's vLLM image, vLLM started afresh for each seed. Results land in
# hf://buckets/$HF_USER/halo-runs/<run>/seed<seed>/score.json.
#
#   HF_USER=<you> [SEEDS="1 2 3"] scripts/hf_jobs_score.sh <model id or /outputs/... checkpoint> <tag>
#
# Only the package and the scripts are uploaded: the items are made from the seed, and the expert is simulated,
# so the job needs no key beyond HF_TOKEN (an HF Jobs secret) for the model download.
set -euo pipefail

: "${HF_USER:?set HF_USER to your Hugging Face user name}"
cd "$(dirname "$0")/.."
MODEL="${1:?model id}"
TAG="${2:?tag, e.g. base or the checkpoint}"
SEEDS="${SEEDS:-1 2 3}"
RUN="${RUN:-ntk-score-${TAG}-$(date +%m%d-%H%M)}"
HALO_TAG="${HALO_TAG:-1.3.0}"

STAGE=".job/${RUN}"
rm -rf "$STAGE" && mkdir -p "$STAGE/needtoknow"
cp -R needtoknow scripts "$STAGE/needtoknow/"
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +

# shellcheck disable=SC2016
JOB='cp -R /code /tmp/repo && cd /tmp/repo && mkdir -p "$OUT" && for s in $SEEDS; do
  bash needtoknow/scripts/score.sh "$MODEL" "$s" --out "$OUT/seed$s" 2> >(tee "$OUT/seed$s.log" >&2) || echo "seed $s failed"
done'
hf jobs run --detach --name "$RUN" --flavor h200 --timeout "${JOB_TIMEOUT:-1h}" \
  --secrets HF_TOKEN -e "MODEL=$MODEL" -e "SEEDS=$SEEDS" -e "OUT=/outputs/${RUN}" \
  -v "./${STAGE}:/code:ro" \
  -v "hf://buckets/${HF_USER}/halo-runs:/outputs" \
  "public.ecr.aws/whitecircle/halo:vllm-0.32.0-${HALO_TAG}" -- bash -c "$JOB"

echo "started ${RUN}; results: hf buckets list ${HF_USER}/halo-runs/${RUN}"
