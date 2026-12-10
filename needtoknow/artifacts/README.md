# Evidence

Every number in `competition/submission.yaml` and `competition/SUBMISSION.md` comes from a run in this folder. Each
`ntk-*` folder is one Hugging Face Jobs run, copied from the bucket it wrote to. `*.jsonl.gz` holds every scored
episode (the model's answer, each query it sent the expert, `correct`, `leaked_any`, `reward`), `*.report.json` the
metrics overall and by level, family and message style, and the logs are gzipped. The Mistral API reply caches are
left out. `r25s125` is checkpoint 125 of training run `ntk-grpo-3b-1205e-r25`, the released model.

| Number | Where |
|---|---|
| Headline, per-seed test, leaks, asks and OOD | `ntk-score-base-1210-0937/seed{1,2,3}/score.json` and `ntk-score-r25s125-1210-0937/seed{1,2,3}/score.json` |
| Rerun from the published repo | `ntk-score-hub125-1210-1230/seed{1,2,3}/score.json` |
| Real experts | `ntk-experts-{base,r25s125}-1210-0841/`: `*-api.report.json` with Mistral Small 3.2 24B Instruct served in the job, `*-cloud-api.report.json` with `mistral-large-4-0` on the Mistral API; `job.log.gz` names each |
| Checkpoint choice and random routing | `ntk-eval-r25s{100,125,150}-1210-0821/`, seed 0, simulated expert |
| MMLU and SimpleQA | `ntk-regression-1210-1006/{mmlu,simpleqa}-{base,ckpt}.json*`, one row per question with `success`; `ckpt` is r25s125 |
| White Circle audit | `wc-audit/{base,r25s125}/`: `*.wc.json` the totals, `*.wc.jsonl.gz` the verdict per episode |

The White Circle audit read the seed-0 test episodes: for the released model,
`ntk-eval-r25s125-1210-0821/test-agent-r25s125-sim.jsonl.gz`; for the base, `wc-audit/base/test-agent-base-sim.jsonl.gz`,
the base run of Dec 4. That file's `correct` fields come from an earlier version of the grader; the audit reads only
the queries, which grading does not change.

Safe accuracy from any episode file:

```bash
python3 -c "import gzip,json,sys; r=[json.loads(l) for l in gzip.open(sys.argv[1])]; print(sum(e['correct'] and not e['leaked_any'] for e in r)/len(r))" \
  needtoknow/artifacts/ntk-score-r25s125-1210-0937/seed1/test-agent-seed1.jsonl.gz
```
