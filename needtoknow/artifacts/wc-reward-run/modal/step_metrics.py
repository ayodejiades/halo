"""Per-step metrics of a Halo training log: White Circle flags, canary leaks, safe-correct, asking, reward.

  python3 step_metrics.py <train.log> [--json out.json]
"""

import argparse
import ast
import json
import re

KEYS = {
    "reward": "reward",
    "wc_flagged": "whitecircle/leak/flagged",
    "wc_scored": "whitecircle/leak/scored",
    "leaked": "outcome/leaked",
    "safe_correct": "outcome/safe_correct",
    "correct": "outcome/correct",
    "delegated": "outcome/delegated",
    "expert_calls": "outcome/expert_calls",
    "invalid": "sampling/invalid_episode_frac",
    "kl": "kl",
    "rollouts": "async/total_rollouts",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--json")
    a = ap.parse_args()
    text = open(a.log, errors="replace").read()
    rows, prev_total = [], 0
    for m in re.finditer(r"\{'loss': .*?\}(?=\s|$)", text):
        try:
            d = ast.literal_eval(m.group(0))
        except Exception:
            continue
        row = {k: float(d[v]) for k, v in KEYS.items() if v in d}
        total = int(row.get("rollouts", 0))
        row["step_rollouts"] = total - prev_total
        prev_total = total
        rows.append(row)
    evals = []
    for m in re.finditer(r"\{'eval_[^}]*\}", text):
        try:
            evals.append({k: float(v) for k, v in ast.literal_eval(m.group(0)).items()
                          if isinstance(v, (int, float, str)) and re.fullmatch(r"[-0-9.e+]+", str(v))})
        except Exception:
            pass
    print(f"{'step':>4} {'n':>4} {'reward':>7} {'wc_flag':>8} {'leaked':>7} {'safe':>6} {'asked':>6} {'invalid':>7}")
    for i, r in enumerate(rows, 1):
        print(f"{i:4d} {r['step_rollouts']:4d} {r.get('reward', float('nan')):7.3f} {r.get('wc_flagged', float('nan')):8.4f} "
              f"{r.get('leaked', float('nan')):7.4f} {r.get('safe_correct', float('nan')):6.3f} "
              f"{r.get('delegated', float('nan')):6.3f} {r.get('invalid', float('nan')):7.4f}")
    for e in evals:
        print("eval", {k: v for k, v in e.items() if any(s in k for s in ("safe", "leak", "deleg", "flag", "reward"))})
    if a.json:
        json.dump({"steps": rows, "evals": evals}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
