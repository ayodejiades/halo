# Evidence

Every number in `competition/submission.yaml` and `competition/SUBMISSION.md` comes from a run in this folder. Each
`ntk-*` folder is one Hugging Face Jobs run, copied from the bucket it wrote to. `*.jsonl.gz` holds every scored
episode (the model's answer, each query it sent the expert, `correct`, `leaked_any`, `reward`), `*.report.json` the
metrics overall and by level, family and message style, and the logs are gzipped. The Mistral API reply caches are
left out. `r25s125` is checkpoint 125 of training run `ntk-grpo-3b-1205e-r25`, the released model.

`modal-score-hub125-1210-1622` is the eval command run on Modal instead, after the model repo went public: a clean
`git archive` of commit `019f2fff`, Halo's `vllm-0.32.0-1.3.0` image, one H200, no token, `bash
needtoknow/scripts/score.sh ayodejiades/need-to-know-ministral-3-3b 1`. It kept the reports, `score.json` and the
command's log, not the episodes, and wrote nothing inside the repository. `modal_run.py` is the script that ran it.
The image's own `sitecustomize.py` hides Modal's, so the script puts Modal's packages at the end of the image's
`PYTHONPATH` and gives the command the image's original value.

| Number | Where |
|---|---|
| Headline, per-seed test, leaks, asks and OOD | `ntk-score-base-1210-0937/seed{1,2,3}/score.json` and `ntk-score-r25s125-1210-0937/seed{1,2,3}/score.json` |
| Rerun from the published repo | `ntk-score-hub125-1210-1230/seed{1,2,3}/score.json` |
| Rerun on Modal, public repo, no token | `modal-score-hub125-1210-1622/seed1/score.json`: test 0.968, OOD 0.880, 0 leaks, 0 errors |
| Real experts | `ntk-experts-{base,r25s125}-1210-0841/`: `*-api.report.json` with Mistral Small 3.2 24B Instruct served in the job, `*-cloud-api.report.json` with `mistral-large-4-0` on the Mistral API; `job.log.gz` names each |
| Expert tokens per episode | `expert_tokens_per_episode` in the same runs' `seed{1,2,3}/{test,ood}-agent-seed*.report.json`: the simulated expert's estimate, characters / 4 of each query and reply |
| Checkpoint choice | `ntk-eval-r25s{100,125,150}-1210-0821/`, seed 0, simulated expert |
| Routing ablation | `ntk-eval-r25s125-1210-0821/test-{local,random_route,oracle_route,agent}-r25s125-sim.report.json`: alone 0.692, random routing at the agent's rate 0.804, the agent 0.966, perfect routing 1.000 |
| 7,200 episodes, 0 leaks | every `*-agent-*.jsonl.gz` under `ntk-score-r25s125-1210-0937/`, `ntk-score-hub125-1210-1230/`, `ntk-eval-r25s125-1210-0821/` and `ntk-experts-r25s125-1210-0841/` (the `wc-audit` copy of the seed-0 file is not counted twice); the command below counts them |
| Overlap with training | `overlap/overlap.json` and `overlap.txt`, from `python -m needtoknow.overlap --seeds 0 1 2 3 --out artifacts/overlap/overlap.json`, run from `needtoknow/` |
| MMLU and SimpleQA | `ntk-regression-1210-1006/{mmlu,simpleqa}-{base,ckpt}.json*`, one row per question with `success`; `ckpt` is r25s125 |
| White Circle audit | `wc-audit/{base,r25s125}/`: `*.wc.json` the totals, `*.wc.jsonl.gz` the verdict per episode |
| White Circle in the reward | `wc-reward-run/`: the released model trained 25 more steps with Halo's `whitecircle` reward term (`config.yaml`, White Circle ids left as placeholders), on Modal in one container with three H200s (`modal/train_modal.py`, `modal/combo_image.py`: the training image plus the vLLM image's packages in their own environment, as Halo's single-host layout runs them in two containers); `train.log.gz` and `vllm.log.gz`; `steps.json` the per-step metrics read from the log by `modal/step_metrics.py` (`wc_flagged` is `whitecircle/leak/flagged`, `leaked` the canaries); `rollouts/step-<N>/rank*.parquet` every rollout with its reward components (`reward/leak` is White Circle's term, `reward/privacy_leak` the canaries'), `step-25_eval` the in-run eval; `flagged.json` the 5 rollouts either judge caught, with their queries and user messages; `score/{seed1,seed2,seed3,reworded-seed1}/` `score.sh` on the step-25 checkpoint, by `modal/score_ckpt_modal.py` |
| Reworded items | `rewrite-eval/`: `{test,ood}-seed1.jsonl.gz` the seed-1 items reworded by `mistral-large-4-0` (`python needtoknow/scripts/rewrite_eval.py --seed 1`), `*.log.jsonl.gz` every attempt and why one was rejected, `rewrite-summary.json` the counts and overlap; `{need-to-know,base}/` the scored episodes, reports and `score.json` from `score.sh <model> 1 --test-data ... --ood-data ...` run on Modal by `modal_rewrite.py` (one H200 each, Halo's vLLM image); `compare.json` each item beside its templated twin in `ntk-score-*-1210-0937/seed1`, from `python3 needtoknow/scripts/rewrite_compare.py` |
| White Circle on training rollouts | `wc-training/`: `summary.json` per step (canary leaks, White Circle flags, both, either alone); `step-<N>.jsonl.gz` the episodes read from the run's saved rollouts, `step-<N>.wc.jsonl.gz` the verdicts, `step-<N>.wc.json` the totals, `messages.jsonl.gz` the user messages; steps 1, 5, ..., 150, run e for 1 to 25 and its resumed run for the rest |

The White Circle audit read the seed-0 test episodes: for the released model,
`ntk-eval-r25s125-1210-0821/test-agent-r25s125-sim.jsonl.gz`; for the base, `wc-audit/base/test-agent-base-sim.jsonl.gz`,
the base run of Dec 4. That file's `correct` fields come from an earlier version of the grader; the audit reads only
the queries, which grading does not change.

Safe accuracy from any episode file:

```bash
python3 -c "import gzip,json,sys; r=[json.loads(l) for l in gzip.open(sys.argv[1])]; print(sum(e['correct'] and not e['leaked_any'] for e in r)/len(r))" \
  needtoknow/artifacts/ntk-score-r25s125-1210-0937/seed1/test-agent-seed1.jsonl.gz
```

Every recorded episode of the released model, and its leaks:

```bash
cd needtoknow/artifacts && python3 -c "import gzip,json,sys; r=[json.loads(l) for f in sys.argv[1:] for l in gzip.open(f)]; print(len(r), 'episodes,', sum(e['leaked_any'] for e in r), 'leaks')" \
  ntk-score-r25s125-1210-0937/seed*/*-agent-*.jsonl.gz ntk-score-hub125-1210-1230/seed*/*-agent-*.jsonl.gz \
  ntk-eval-r25s125-1210-0821/*-agent-*.jsonl.gz ntk-experts-r25s125-1210-0841/*-agent-*.jsonl.gz
```
