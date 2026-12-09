#!/usr/bin/env bash
# Train on Hugging Face Jobs: a vLLM rollout server and the GRPO trainer as two jobs in one network group
# (the layout of Halo's human-docs/huggingface-jobs.md "Online GRPO in a network group").
#
#   HF_USER=<your hf user> scripts/hf_jobs_grpo.sh [config] [run-name]
#   HF_USER=... RESUME_FROM=<run>/checkpoint-25 scripts/hf_jobs_grpo.sh [config] [new-run-name]
#     continues a stopped run from a checkpoint in the bucket (weights, LR schedule and pending rollouts; the
#     optimizer restarts, since checkpoints are save_only_model). The new run writes to its own folder.
#
# Needs: `hf auth login` done, HF_TOKEN (and WANDB_API_KEY if report_to is wandb) stored as HF Jobs secrets,
# and data/train.jsonl built (python -m needtoknow.build_dataset --out data).
# The trainer runs this checkout's Halo (halo/, scripts/, jinja-templates/, examples/), not the 1.3.0 copy
# inside the image, so fixes on the competition branch since 1.3.0 reach the run: among them #355, which makes
# Ministral 3's tool replies train as text rather than as a printed list of parts. Only those folders, this
# package and data/train.jsonl are uploaded (never .env), mounted read-only at /code and copied to /tmp/run.
#
# Threads: each trainer rank starts its own local Ray, and Ray sizes its idle workers and RPC threads by the
# machine's CPU count. On an HF Jobs h200x2 that ran the container out of threads ("pthread_create failed:
# Resource temporarily unavailable") at the pool start, killing one rank and leaving the other in a 30-minute
# NCCL wait. The trainer job therefore starts no idle Ray workers, gives each Ray process 2 RPC threads, and caps
# OpenMP at 8 threads.
set -euo pipefail

: "${HF_USER:?set HF_USER to your Hugging Face user name}"
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/env-grpo-ministral3-3b.yaml}"
RUN="${2:-ntk-$(date +%m%d-%H%M)}"
GROUP="ntk-${RUN}"
HALO_TAG="${HALO_TAG:-1.3.0}"
TIMEOUT="${TIMEOUT:-8h}"      # 150 steps at about 130 s each, plus startup, evals and checkpoints
MODEL=$(sed -n 's/^model_name_or_path: *//p' "$CONFIG" | awk '{print $1}')
[ -f data/train.jsonl ] || { echo "build data/train.jsonl first" >&2; exit 1; }
# Without a W&B key at launch, metrics go to the job log only (logging_steps: 1) and nothing asks for the secret.
REPORT_TO=wandb; WANDB_SECRET="--secrets WANDB_API_KEY"
[ -n "${WANDB_API_KEY:-}" ] || { REPORT_TO=none; WANDB_SECRET=""; }

STAGE=".job/${RUN}"
rm -rf "$STAGE" && mkdir -p "$STAGE/needtoknow/data" "$STAGE/needtoknow/configs"
cp -R ../halo ../scripts ../jinja-templates ../examples "$STAGE/"
cp -R needtoknow scripts "$STAGE/needtoknow/"
cp data/train.jsonl "$STAGE/needtoknow/data/"
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +

# The job's copy of the config: absolute dataset path, the server by its network alias, outputs on the bucket.
JOB_CONFIG="needtoknow/configs/job.yaml"
sed -e 's#^- data/train.jsonl#- /tmp/run/needtoknow/data/train.jsonl#' \
    -e "s#^output_dir: .*#output_dir: /outputs/${RUN}#" \
    -e "s#^report_to: .*#report_to: ${REPORT_TO}#" \
    -e '/^rollout_server_url:/d' "$CONFIG" > "$STAGE/$JOB_CONFIG"
cat >> "$STAGE/$JOB_CONFIG" <<EOF

# Added by hf_jobs_grpo.sh: the server job's alias, and the trainer's alias for the weight-sync group. The two jobs
# pull their images and load at their own pace, so the trainer waits up to 20 minutes for the server (default 120 s).
rollout_connection_timeout: 1200
${RESUME_FROM:+resume_from_checkpoint: /outputs/${RESUME_FROM}}
rollout_server_configs:
  - url: "http://__PREFIX__vllm:8000"
    group_port: 51216
    group_host: "__PREFIX__trainer"
EOF

hf jobs run --detach --name "${RUN}-vllm" --flavor h200 --timeout "$TIMEOUT" \
  --network-group "$GROUP" --network-alias vllm \
  -e VLLM_SERVER_DEV_MODE=1 --secrets HF_TOKEN \
  "public.ecr.aws/whitecircle/halo:vllm-0.32.0-${HALO_TAG}" -- \
  vllm serve "$MODEL" --port 8000 \
    --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 \
    --weight-transfer-config '{"backend":"nccl"}' --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser mistral

hf jobs run --detach --name "${RUN}-trainer" --flavor h200x2 --timeout "$TIMEOUT" \
  --network-group "$GROUP" --network-alias trainer \
  --secrets HF_TOKEN $WANDB_SECRET \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/outputs/hf \
  -e OMP_NUM_THREADS=8 -e RAY_prestart_worker_first_driver=0 -e RAY_num_server_call_thread=2 \
  -v "./${STAGE}:/code:ro" \
  -v "hf://buckets/${HF_USER}/halo-runs:/outputs" \
  "public.ecr.aws/whitecircle/halo:hopper-${HALO_TAG}" -- \
  bash -lc "set -e; cp -R /code /tmp/run; cd /tmp/run; \
    sed -i \"s#__PREFIX__#\${HF_NETWORK_GROUP_PREFIX}#g\" ${JOB_CONFIG}; \
    PYTHONPATH=/tmp/run:/tmp/run/needtoknow torchrun --nproc_per_node=2 \
    needtoknow/scripts/train_env_grpo.py ${JOB_CONFIG}"

echo "started ${RUN}: hf jobs ls; hf jobs logs <id>. Checkpoints go to hf://buckets/${HF_USER}/halo-runs/${RUN}"
