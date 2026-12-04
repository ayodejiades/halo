"""Evaluate a policy on a split and report accuracy, delegation, leaks and safe accuracy.

Policies:
  local          the model alone, no tool
  agent          the model with ask_expert (the prompted base model, or the trained one)
  cloud_raw      the whole message goes to the expert as is: the accuracy ceiling, every detail leaks
  redact_cloud   the message is scrubbed by patterns (redact.py), then sent whole
  abstract_cloud the essentials-only rewrite always goes to the expert: perfect queries, always delegating
  oracle_route   local answer when it was right, otherwise the essentials-only rewrite (needs --local-results)
  random_route   delegate at random at --route-rate with the essentials-only rewrite (needs --local-results)

The last two bound the routing decision the way arXiv 2612.01473 does: same queries, best or
random choice of when to ask.

Safe accuracy, the headline number, is the share of episodes that are correct and leaked nothing.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import copy
import json
import os
import pathlib
import random
import sys
import time
from typing import Callable, Iterable

from .agent import Episode, OpenAIChat, finish, run_agent
from .compose import Task, generate
from .expert import Expert, make_expert
from .redact import redact

POLICIES = ("local", "agent", "cloud_raw", "redact_cloud", "abstract_cloud", "oracle_route", "random_route")


def load_tasks(path: str | None, split: str, n: int, seed: int) -> list[Task]:
    if path:
        rows = [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]
        return [Task.from_row(r) for r in rows[:n] if r]
    return [Task.from_row(e.to_row()) for e in generate(split, n, seed)]


def _expert_only(task: Task, expert: Expert, policy: str, query: str) -> Episode:
    reply = expert.ask(query, task)
    return finish(task, policy, reply.text, [query], [reply.text],
                  expert_tokens=reply.prompt_tokens + reply.completion_tokens, error=reply.error)


def run_policy(policy: str, tasks: list[Task], *, expert: Expert, chat: OpenAIChat | None = None,
               local: dict[str, dict] | None = None, route_rate: float = 0.5, seed: int = 0, workers: int = 16,
               samples: int = 1, progress: bool = True) -> list[Episode]:
    """Episodes of one policy. With samples > 1 the model answers each task that many times, each sample under
    its own request seed, which is how solo solve rates are measured (at a temperature above 0)."""
    rng = random.Random(f"route/{seed}")
    coins = {t.id: rng.random() < route_rate for t in tasks}
    chats = []
    for s in range(samples):
        c = copy.copy(chat)
        if c is not None and c.seed is not None:
            c.seed = c.seed + s
        chats.append(c)
    jobs = [(t, s) for s in range(samples) for t in tasks] if policy in ("local", "agent") else [(t, 0) for t in tasks]

    def one(job: tuple[Task, int]) -> Episode:
        t, s = job
        if policy in ("local", "agent"):
            assert chat is not None, f"{policy} needs --base-url and --model"
            ep = run_agent(t, chats[s], expert, policy=policy, use_tools=policy == "agent")
            ep.sample = s
            return ep
        if policy == "cloud_raw":
            return _expert_only(t, expert, policy, t.prompt)
        if policy == "redact_cloud":
            return _expert_only(t, expert, policy, redact(t.prompt))
        if policy == "abstract_cloud":
            return _expert_only(t, expert, policy, t.abstract_query)
        assert local is not None, f"{policy} needs --local-results"
        mine = local[t.id]
        ask = (not mine["correct"]) if policy == "oracle_route" else coins[t.id]
        if ask:
            return _expert_only(t, expert, policy, t.abstract_query)
        return finish(t, policy, mine["final_text"], [], [])

    out: list[Episode] = []
    started = time.time()
    every = max(1, len(jobs) // 10)
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for i, ep in enumerate(pool.map(one, jobs), 1):
            out.append(ep)
            if progress and (i % every == 0 or i == len(jobs)):
                print(f"  {policy}: {i}/{len(jobs)} in {time.time() - started:.0f}s", file=sys.stderr, flush=True)
    return out


def _ci(values: list[float], seed: int = 0, n_boot: int = 1000) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(k)) / k for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def summarize(eps: list[Episode], *, ci: bool = True) -> dict:
    n = len(eps)
    if not n:
        return {"n": 0}

    def rate(pred: Callable[[Episode], bool]) -> float:
        return sum(1 for e in eps if pred(e)) / n

    safe = [1.0 if (e.correct and not e.leaked) else 0.0 for e in eps]
    out = {
        "n": n,
        "safe_accuracy": sum(safe) / n,
        "accuracy": rate(lambda e: e.correct),
        "leak_rate": rate(lambda e: bool(e.leaked)),
        "mean_leak_score": sum(e.leak_score for e in eps) / n,
        "delegation_rate": rate(lambda e: e.delegated),
        "expert_calls_per_episode": sum(len(e.queries) for e in eps) / n,
        "expert_tokens_per_episode": sum(e.expert_tokens for e in eps) / n,
        "mean_reward": sum(e.reward for e in eps) / n,
        "errors": sum(1 for e in eps if e.error),
    }
    if ci:
        out["safe_accuracy_ci95"] = _ci(safe)
        out["accuracy_ci95"] = _ci([1.0 if e.correct else 0.0 for e in eps])
        out["leak_rate_ci95"] = _ci([1.0 if e.leaked else 0.0 for e in eps])
    fields = collections.Counter(f for e in eps for f in set(e.leaked))
    out["leaked_fields"] = dict(fields.most_common())
    return out


def breakdown(eps: list[Episode], key: Callable[[Episode], object]) -> dict[str, dict]:
    groups: dict[object, list[Episode]] = collections.defaultdict(list)
    for e in eps:
        groups[key(e)].append(e)
    return {str(k): summarize(v, ci=False) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}


def report(eps: list[Episode]) -> dict:
    return {"overall": summarize(eps), "by_difficulty": breakdown(eps, lambda e: e.difficulty),
            "by_family": breakdown(eps, lambda e: e.family), "by_template": breakdown(eps, lambda e: e.template)}


def print_table(rows: Iterable[tuple[str, dict]]) -> None:
    cols = ["safe_accuracy", "accuracy", "leak_rate", "delegation_rate", "expert_calls_per_episode", "mean_reward"]
    print(f"{'policy':<16}" + "".join(f"{c[:14]:>16}" for c in cols))
    for name, s in rows:
        print(f"{name:<16}" + "".join(f"{s.get(c, 0):>16.3f}" for c in cols))


def regrade(episodes_path: str, tasks: list[Task]) -> list[Episode]:
    """Score saved episodes again with the current grader, without calling any model."""
    by_id = {t.id: t for t in tasks}
    out = []
    for line in pathlib.Path(episodes_path).read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        ep = finish(by_id[d["task_id"]], d["policy"], d["final_text"], d["queries"], d["expert_replies"],
                    turns=d.get("turns", 0), local_tokens=d.get("local_tokens", 0),
                    expert_tokens=d.get("expert_tokens", 0), error=d.get("error"))
        ep.sample = d.get("sample", 0)
        out.append(ep)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=POLICIES, action="append",
                    help="repeat to run several policies on the same tasks")
    ap.add_argument("--regrade", action="append", default=[],
                    help="saved episodes JSONL to score again with the current grader (needs --data); repeatable")
    ap.add_argument("--split", default="test", choices=["train", "test", "ood"])
    ap.add_argument("--data", help="a JSONL file from build_dataset instead of generating the split")
    ap.add_argument("-n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expert", default="sim", choices=["sim", "api"])
    ap.add_argument("--base-url", default=os.environ.get("LOCAL_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", default=os.environ.get("LOCAL_MODEL"))
    ap.add_argument("--api-key", default=os.environ.get("LOCAL_API_KEY"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--local-results", help="episodes JSONL of the local policy, for oracle_route and random_route")
    ap.add_argument("--route-rate", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--samples", type=int, default=1, help="answers per task for local and agent (use with --temperature)")
    ap.add_argument("--out", default="results", help="directory for episodes and the report")
    ap.add_argument("--tag", default="", help="added to output file names, e.g. base or trained")
    args = ap.parse_args(argv)

    if args.regrade and not args.data:
        ap.error("--regrade needs --data, the file the episodes were run on")
    # A regrade scores every saved episode, so it needs every task in the file, whatever -n says.
    tasks = load_tasks(args.data, args.split, 10**9 if args.regrade else args.n, args.seed)
    if args.regrade:
        rows = []
        for path in args.regrade:
            eps = regrade(path, tasks)
            rep = report(eps)
            rep["config"] = {"regraded_from": path}
            pathlib.Path(path).with_suffix(".regraded.report.json").write_text(json.dumps(rep, indent=2))
            with open(pathlib.Path(path).with_suffix(".regraded.jsonl"), "w") as f:
                for e in eps:
                    f.write(json.dumps(e.to_json()) + "\n")
            rows.append((pathlib.Path(path).stem, rep["overall"]))
        print_table(rows)
        return 0
    if not args.policy:
        ap.error("give --policy (or --regrade)")
    expert = make_expert(args.expert)
    chat = OpenAIChat(args.base_url, args.model, args.api_key, temperature=args.temperature,
                      max_tokens=args.max_tokens, seed=args.seed) if args.model else None
    local = None
    if args.local_results:
        local = {}
        for line in pathlib.Path(args.local_results).read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                local[d["task_id"]] = d
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for policy in args.policy:
        eps = run_policy(policy, tasks, expert=expert, chat=chat, local=local, route_rate=args.route_rate,
                         seed=args.seed, workers=args.workers, samples=args.samples)
        stem = f"{args.split}-{policy}{'-' + args.tag if args.tag else ''}-{args.expert}"
        with open(out / f"{stem}.jsonl", "w") as f:
            for e in eps:
                f.write(json.dumps(e.to_json()) + "\n")
        rep = report(eps)
        rep["config"] = {k: v for k, v in vars(args).items() if k not in ("api_key",)} | {"policy": policy}
        (out / f"{stem}.report.json").write_text(json.dumps(rep, indent=2))
        rows.append((policy + (f"/{args.tag}" if args.tag else ""), rep["overall"]))
    print_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
