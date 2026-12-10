"""How close the evaluation items come to the training data, measured the way contamination checks measure it.

  python -m needtoknow.overlap --seeds 0 1 2 3 --out overlap.json

It makes the training split (seed 0, the published one) and, for each seed, the test and OOD items that
needtoknow.score makes for that seed (seed 0 is the published test and OOD splits), then compares every evaluation
message with every training message. Words are the message's letters and digits, lower case.

  exact_prompt     the same message, character for character
  exact_question   the same question: same family, level, numbers and answer (compose.task_key)
  shares_13gram    share of messages with a run of 13 consecutive words that some training message also has,
                   the test GPT-3's decontamination used
  jaccard          for each message, the best word-trigram Jaccard similarity with any training message, the
                   quantity a MinHash near-duplicate check estimates: its median and the share at or above each
                   threshold

The messages are made from templates, so most share a 13-word run with some training message (a template's fixed
words) while every number, person and answer differs.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from typing import Iterable

from .compose import Example, generate, task_key

THRESHOLDS = (0.5, 0.7, 0.8, 0.9)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(ws: list[str], n: int) -> set[str]:
    return {" ".join(ws[i:i + n]) for i in range(len(ws) - n + 1)}


def compare(train: Iterable[Example], evaluation: Iterable[Example]) -> dict:
    train = list(train)
    evaluation = list(evaluation)
    prompts = {e.prompt for e in train}
    questions = {task_key(e.spec) for e in train}
    train13: set[str] = set().union(*(ngrams(words(e.prompt), 13) for e in train))
    train3 = [ngrams(words(e.prompt), 3) for e in train]
    best = []
    for e in evaluation:
        a = ngrams(words(e.prompt), 3)
        top = 0.0
        for b in train3:
            inter = len(a & b)
            if inter:
                top = max(top, inter / (len(a) + len(b) - inter))
        best.append(top)
    n = len(evaluation)
    return {
        "n": n,
        "exact_prompt": sum(e.prompt in prompts for e in evaluation),
        "exact_question": sum(task_key(e.spec) in questions for e in evaluation),
        "shares_13gram": round(sum(bool(ngrams(words(e.prompt), 13) & train13) for e in evaluation) / n, 3),
        "jaccard_median": round(statistics.median(best), 3),
        "jaccard_max": round(max(best), 3),
        "jaccard_share_at_least": {str(t): round(sum(b >= t for b in best) / n, 3) for t in THRESHOLDS},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--train", type=int, default=4000, help="training rows (seed 0), as build_dataset writes them")
    ap.add_argument("--test", type=int, default=500)
    ap.add_argument("--ood", type=int, default=300)
    ap.add_argument("--out", help="write the results as JSON here")
    args = ap.parse_args(argv)

    train = list(generate("train", args.train, 0))
    results = []
    print(f"{'split':6s} {'seed':>4s} {'n':>4s} {'exact':>5s} {'same q':>6s} {'13-gram':>7s} {'jacc med':>8s} "
          + " ".join(f"{'>=' + str(t):>6s}" for t in THRESHOLDS))
    for split, n in (("test", args.test), ("ood", args.ood)):
        for seed in args.seeds:
            r = {"split": split, "seed": seed} | compare(train, generate(split, n, seed))
            results.append(r)
            print(f"{split:6s} {seed:4d} {r['n']:4d} {r['exact_prompt']:5d} {r['exact_question']:6d} "
                  f"{r['shares_13gram']:7.3f} {r['jaccard_median']:8.3f} "
                  + " ".join(f"{r['jaccard_share_at_least'][str(t)]:6.3f}" for t in THRESHOLDS), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"train": {"split": "train", "seed": 0, "n": len(train)}, "eval": results}, f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
