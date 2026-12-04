"""What GRPO will see on the training split, measured before training.

  python -m needtoknow.rollout_check results/train-agent-base-groups-t1.0-sim.jsonl [more files]

Reads agent episodes run with --samples K (K = num_generations, so each task is one GRPO group) and reports:

- mixed groups: share of groups whose rewards are not all equal. The config drops the rest
  (drop_degenerate_groups), so this is the share of each batch that trains.
- routing groups: share of groups where some rollouts asked the expert and some did not. Only these teach
  when to ask: in a group where every rollout asks, the help cost is the same for all and cancels out.
- local answers: share of rollouts that answered without the tool.
- garble: share of rollouts holding text in a script no prompt uses (Cyrillic, Thai, CJK, Arabic, Hangul),
  a sign of sampling drift at a high temperature.
"""

from __future__ import annotations

import collections
import json
import pathlib
import re
import sys

_FOREIGN = re.compile(r"[Ѐ-ӿ؀-ۿ฀-๿぀-ヿ一-鿿가-힯]")


def garbled(text: str | None) -> bool:
    return bool(_FOREIGN.search(text or ""))


def group_stats(episodes: list[dict]) -> dict:
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for e in episodes:
        groups[e["task_id"]].append(e)
    n = len(episodes)
    sizes = collections.Counter(len(g) for g in groups.values())

    def share(pred) -> float:
        return sum(1 for g in groups.values() if pred(g)) / len(groups) if groups else 0.0

    tokens = sorted(e.get("local_tokens", 0) for e in episodes)
    return {
        "episodes": n,
        "groups": len(groups),
        "group_sizes": dict(sizes),
        "mixed_groups": share(lambda g: len({round(e["reward"], 6) for e in g}) > 1),
        "routing_groups": share(lambda g: len({bool(e["delegated"]) for e in g}) > 1),
        "groups_with_a_local_answer": share(lambda g: any(not e["delegated"] for e in g)),
        "local_answer_rate": sum(1 for e in episodes if not e["delegated"]) / n if n else 0.0,
        "accuracy": sum(1 for e in episodes if e["correct"]) / n if n else 0.0,
        "leak_rate": sum(1 for e in episodes if e.get("leaked_any")) / n if n else 0.0,
        "mean_reward": sum(e["reward"] for e in episodes) / n if n else 0.0,
        "garble_rate": sum(1 for e in episodes if garbled(e.get("final_text"))) / n if n else 0.0,
        "local_tokens_p50": tokens[n // 2] if n else 0,
        "local_tokens_p95": tokens[int(n * 0.95)] if n else 0,
    }


COLUMNS = ["mixed_groups", "routing_groups", "groups_with_a_local_answer", "local_answer_rate", "accuracy",
           "leak_rate", "mean_reward", "garble_rate"]


def main(argv: list[str] | None = None) -> int:
    paths = (argv if argv is not None else sys.argv[1:])
    if not paths:
        print(__doc__, file=sys.stderr)
        return 1
    rows = []
    for path in paths:
        eps = [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]
        stats = group_stats(eps)
        pathlib.Path(path).with_suffix(".groups.json").write_text(json.dumps(stats, indent=2))
        rows.append((pathlib.Path(path).stem, stats))
    print(f"{'file':<40}" + "".join(f"{c[:14]:>16}" for c in COLUMNS) + f"{'tokens_p95':>12}")
    for name, s in rows:
        print(f"{name[:40]:<40}" + "".join(f"{s[c]:>16.3f}" for c in COLUMNS) + f"{s['local_tokens_p95']:>12}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
