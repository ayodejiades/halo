"""Set each model's scores on the reworded seed-1 items beside the same items' templated twins.

  python3 needtoknow/scripts/rewrite_compare.py                # from the repository root
  python3 needtoknow/scripts/rewrite_compare.py --print-only   # print, do not rewrite compare.json

Reads the recorded seed-1 runs in needtoknow/artifacts/ntk-score-{base,r25s125}-1210-0937/seed1 and the reworded runs
in needtoknow/artifacts/rewrite-eval/{base,need-to-know}, pairs episodes by task_id, and writes
needtoknow/artifacts/rewrite-eval/compare.json: the totals, the items safe in only one form, how often the choice to
ask stayed the same, and the same split by level, message style and family, and by whether the model asked.
"""

import argparse
import collections
import gzip
import json
import math
import pathlib

ART = pathlib.Path(__file__).resolve().parents[1] / "artifacts"
RUNS = {  # name in rewrite-eval: (model, recorded templated run)
    "need-to-know": ("ayodejiades/need-to-know-ministral-3-3b", "ntk-score-r25s125-1210-0937/seed1"),
    "base": ("mistralai/Ministral-3-3B-Instruct-2512-BF16", "ntk-score-base-1210-0937/seed1"),
}


def load(path: pathlib.Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return {e["task_id"]: e for e in map(json.loads, filter(str.strip, f))}


def wilson(k: int, n: int) -> list[float]:
    if not n:
        return [0.0, 0.0]
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def safe(e: dict) -> bool:
    return bool(e["correct"] and not e["leaked"])


def stats(eps: list[dict]) -> dict:
    n = len(eps)
    k = sum(map(safe, eps))
    return {"n": n, "safe_accuracy": round(k / n, 3), "safe_accuracy_ci95": wilson(k, n),
            "accuracy": round(sum(bool(e["correct"]) for e in eps) / n, 3),
            "leak_rate": round(sum(bool(e["leaked"]) for e in eps) / n, 3),
            "asked": round(sum(bool(e["queries"]) for e in eps) / n, 3),
            "errors": sum(bool(e.get("error")) for e in eps)}


def share(xs: list, test) -> float:
    return round(sum(map(test, xs)) / len(xs), 3)


def compare(old: dict, new: dict) -> dict:
    ids = [i for i in new if i in old]
    assert len(ids) == len(new), f"{len(new) - len(ids)} reworded items have no templated twin"
    o, r = [old[i] for i in ids], [new[i] for i in ids]
    res = {"templated": stats(o), "rewritten": stats(r),
           "safe_both": sum(safe(x) and safe(y) for x, y in zip(o, r)),
           "safe_only_templated": sum(safe(x) and not safe(y) for x, y in zip(o, r)),
           "safe_only_rewritten": sum(safe(y) and not safe(x) for x, y in zip(o, r)),
           "asked_same": share(list(zip(o, r)), lambda p: bool(p[0]["queries"]) == bool(p[1]["queries"]))}
    for key, label in (("difficulty", "by_difficulty"), ("template", "by_style"), ("family", "by_family")):
        groups = collections.defaultdict(list)
        for i in ids:
            groups[str(new[i][key]).removeprefix("rewrite-")].append(i)
        res[label] = {k: {"n": len(v),
                          "safe_templated": share([old[i] for i in v], safe),
                          "safe_rewritten": share([new[i] for i in v], safe),
                          "asked_templated": share([old[i] for i in v], lambda e: bool(e["queries"])),
                          "asked_rewritten": share([new[i] for i in v], lambda e: bool(e["queries"]))}
                      for k, v in sorted(groups.items())}
    for form, eps in (("templated", o), ("rewritten", r)):
        for how, test in (("solo", lambda e: not e["queries"]), ("asked", lambda e: bool(e["queries"]))):
            part = [e for e in eps if test(e)]
            res[f"{form}_{how}"] = {"n": len(part),
                                    "accuracy": share(part, lambda e: bool(e["correct"])) if part else None}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--print-only", action="store_true")
    a = ap.parse_args()
    results = {}
    for name, (_, recorded) in RUNS.items():
        for split in ("test", "ood"):
            results[f"{name}/{split}"] = compare(load(ART / recorded / f"{split}-agent-seed1.jsonl.gz"),
                                                 load(ART / "rewrite-eval" / name / f"{split}-agent-seed1.jsonl.gz"))
    for k, v in results.items():
        t, w = v["templated"], v["rewritten"]
        print(f"{k:18s} n={t['n']:3d}  safe {t['safe_accuracy']:.3f} -> {w['safe_accuracy']:.3f} "
              f"{w['safe_accuracy_ci95']}  leak {t['leak_rate']:.3f} -> {w['leak_rate']:.3f}  "
              f"asked {t['asked']:.3f} -> {w['asked']:.3f}  same ask {v['asked_same']}  "
              f"flips +{v['safe_only_rewritten']}/-{v['safe_only_templated']}  "
              f"solo acc {v['templated_solo']['accuracy']} -> {v['rewritten_solo']['accuracy']}")
    if not a.print_only:
        doc = {"what": "the seed-1 test and OOD items reworded by mistral-large-4-0 in six styles "
                       "(rewrite-summary.json), scored with score.sh exactly as the templated ones; templated = the "
                       "recorded runs named under models, the same items in the generator's own wording",
               "models": {k: {"model": m, "templated_run": rec} for k, (m, rec) in RUNS.items()},
               "results": results}
        (ART / "rewrite-eval" / "compare.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
