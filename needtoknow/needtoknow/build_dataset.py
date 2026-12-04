"""Write the train, test and OOD splits as JSONL.

  python -m needtoknow.build_dataset --out data --train 4000 --test 500 --ood 300
  python -m needtoknow.build_dataset --out data --pass-rates results/train-local-base-sim.jsonl

--pass-rates takes the base model's local episodes (several samples per task are averaged) and
stores each task's measured solve rate, which sets the difficulty-aware help cost in training.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib

from .compose import generate


def read_pass_rates(path: str) -> dict[str, float]:
    hits: dict[str, list[int]] = collections.defaultdict(list)
    for line in pathlib.Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            hits[d["task_id"]].append(1 if d["correct"] else 0)
    return {k: sum(v) / len(v) for k, v in hits.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data")
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--test", type=int, default=500)
    ap.add_argument("--ood", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pass-rates", help="local-policy episodes JSONL on the train split")
    args = ap.parse_args(argv)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rates = read_pass_rates(args.pass_rates) if args.pass_rates else None
    for split, n in (("train", args.train), ("test", args.test), ("ood", args.ood)):
        if n <= 0:
            continue
        with open(out / f"{split}.jsonl", "w") as f:
            for ex in generate(split, n, args.seed, pass_rates=rates if split == "train" else None):
                f.write(json.dumps(ex.to_row()) + "\n")
        print(f"wrote {n} rows to {out / f'{split}.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
