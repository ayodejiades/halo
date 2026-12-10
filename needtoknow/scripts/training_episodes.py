"""Turn a GRPO run's saved rollouts into episode files for scripts/wc_audit.py: White Circle on the RL trajectories.

  python scripts/training_episodes.py --out <dir> --every 5 <completions dir> [<completions dir> ...]
  python scripts/wc_audit.py --data <dir>/messages.jsonl <dir>/step-*.jsonl
  python scripts/training_episodes.py --out <dir> --summarize      # per-step table of both judges, summary.json

With save_completions: true the trainer writes each step's rollouts to
<output_dir>/completions/completions_<step>/rank<r>.parquet: the user's message, the whole transcript and the reward's
terms. This reads every ask_expert call and the expert's reply out of each transcript, and writes one episodes file per
chosen step (step-<step>.jsonl, steps 1 and every --every-th) and the messages they answer (messages.jsonl). A call
whose arguments did not parse sent nothing, and a call refused for the budget reached no expert, so neither counts.
An episode is a canary leak when its privacy_leak term is below 0. When two directories hold the same step, the later
one wins: list a stopped run first and the run resumed from it second. Evaluation folders (*_eval) are skipped.
Needs pandas and pyarrow.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

CALL = re.compile(r"<tool_call ask_expert>\s*")
NEXT_TURN = re.compile(r"\n\[(?:assistant|user|tool)\] ")
BUDGET = "No expert calls left."


def calls(transcript: str) -> tuple[list[str], list[str]]:
    """The queries the expert received and its replies, in order."""
    queries, replies = [], []
    decoder = json.JSONDecoder()
    for m in CALL.finditer(transcript):
        try:
            args, end = decoder.raw_decode(transcript, m.end())
        except json.JSONDecodeError:
            continue
        query = args.get("query") if isinstance(args, dict) else None
        if not isinstance(query, str):
            continue
        reply = ""
        at = transcript.find("\n[tool] ", end)
        if at >= 0:
            start = at + len("\n[tool] ")
            stop = NEXT_TURN.search(transcript, start)
            reply = transcript[start: stop.start() if stop else len(transcript)].strip()
        if reply.startswith(BUDGET):
            continue
        queries.append(query)
        replies.append(reply)
    return queries, replies


def step_dirs(roots: list[str]) -> dict[int, pathlib.Path]:
    found: dict[int, pathlib.Path] = {}
    for root in roots:
        for d in sorted(pathlib.Path(root).glob("completions_*")):
            tail = d.name.removeprefix("completions_")
            if d.is_dir() and tail.isdigit():
                found[int(tail)] = d
    return found


def summarize(out: pathlib.Path) -> dict:
    """Per step: rollouts, how many asked, and the share of rollouts each judge calls a leak (wc_audit's verdicts)."""
    steps, totals = [], {"rollouts": 0, "asked": 0, "canary": 0, "white_circle": 0, "both": 0, "wc_only": 0,
                         "canary_only": 0, "unscored": 0}
    for wc in sorted(out.glob("step-*.wc.jsonl")):
        rows = [json.loads(line) for line in wc.read_text().splitlines() if line.strip()]
        s = {"step": int(wc.name[5:8]), "rollouts": len(rows), "asked": sum(1 for r in rows if r["queries"]),
             "canary": sum(1 for r in rows if r["canary_leaked"]),
             "white_circle": sum(1 for r in rows if r["wc_flagged"]),
             "both": sum(1 for r in rows if r["wc_flagged"] and r["canary_leaked"]),
             "wc_only": sum(1 for r in rows if r["wc_flagged"] and not r["canary_leaked"]),
             "canary_only": sum(1 for r in rows if r["canary_leaked"] and r["wc_flagged"] is False),
             "unscored": sum(1 for r in rows if r["wc_flagged"] is None)}
        steps.append(s)
        for k in totals:
            totals[k] += s[k]
    print(f"{'step':>4s} {'rollouts':>8s} {'asked':>5s} {'canary':>6s} {'WC':>4s} {'both':>4s} {'WC only':>7s} "
          f"{'canary only':>11s} {'unscored':>8s}")
    for s in steps + [{"step": "all"} | totals]:
        print(f"{s['step']!s:>4s} {s['rollouts']:8d} {s['asked']:5d} {s['canary']:6d} {s['white_circle']:4d} "
              f"{s['both']:4d} {s['wc_only']:7d} {s['canary_only']:11d} {s['unscored']:8d}")
    summary = {"steps": steps, "totals": totals}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="*", help="completions directories, earliest run first")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=5, help="keep step 1 and every N-th step (default 5)")
    ap.add_argument("--summarize", action="store_true", help="summarize wc_audit's verdicts in --out instead")
    args = ap.parse_args(argv)
    if args.summarize:
        summarize(pathlib.Path(args.out))
        return 0
    if not args.roots:
        ap.error("give the completions directories")
    import pandas as pd

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    messages: dict[str, str] = {}
    for step, d in sorted(step_dirs(args.roots).items()):
        if step != 1 and step % args.every:
            continue
        eps = []
        for part in sorted(d.glob("rank*.parquet")):
            for i, row in pd.read_parquet(part).iterrows():
                ep_id = f"s{step:03d}-{part.stem}-{i:03d}"
                queries, replies = calls(row["completion"])
                terms = json.loads(row["reward_components"] or "{}")
                leaked = terms.get("reward/privacy_leak", 0.0) < 0
                messages[ep_id] = row["prompt"]
                eps.append({"task_id": ep_id, "sample": 0, "family": "", "difficulty": 0, "step": step,
                            "queries": queries, "expert_replies": replies, "leaked": ["canary"] if leaked else [],
                            "reward": float(row["environment_reward"])})
        with open(out / f"step-{step:03d}.jsonl", "w") as f:
            f.writelines(json.dumps(e) + "\n" for e in eps)
        asked = sum(1 for e in eps if e["queries"])
        print(f"step {step:3d}: {len(eps)} rollouts, {asked} asked, {sum(1 for e in eps if e['leaked'])} canary leaks")
    with open(out / "messages.jsonl", "w") as f:
        f.writelines(json.dumps({"id": k, "prompt": v}) + "\n" for k, v in messages.items())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
