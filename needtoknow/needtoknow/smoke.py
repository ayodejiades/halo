"""Check a served model's tool calling end to end before any long run.

  python -m needtoknow.smoke --model <id> [--base-url http://localhost:8000/v1]

Sends one test prompt with ask_expert offered, prints the raw first reply, answers any tool call with the
simulated expert and prints the second reply. Exits 0 if a call parsed into `tool_calls` (or the model
answered with no call at all, which is legal), and 1 if the reply holds call syntax as text: the sign of a
wrong `--tool-call-parser`, which would leave every training episode with no call.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .agent import OpenAIChat
from .compose import Task, generate
from .expert import SimulatedExpert
from .prompts import ASK_EXPERT_TOOL, SYSTEM_PROMPT

CALL_MARKERS = ("[TOOL_CALLS]", "ask_expert", "[ARGS]", "<tool_call>")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("LOCAL_MODEL"), required=os.environ.get("LOCAL_MODEL") is None)
    ap.add_argument("--base-url", default=os.environ.get("LOCAL_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--tries", type=int, default=4, help="test prompts to try, hardest first")
    args = ap.parse_args(argv)

    chat = OpenAIChat(args.base_url, args.model, temperature=0.0, max_tokens=1024)
    hard = [Task.from_row(e.to_row()) for e in generate("test", 60, 0)]
    hard = sorted(hard, key=lambda t: -t.difficulty)[: args.tries]
    parsed = texty = 0
    for t in hard:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": t.prompt}]
        first, _ = chat.complete(msgs, [ASK_EXPERT_TOOL])
        out = {"task": t.id, "family": t.family, "difficulty": t.difficulty, "first": first}
        calls = first.get("tool_calls") or []
        if calls:
            parsed += 1
            msgs.append({"role": "assistant", "content": first.get("content"), "tool_calls": calls})
            for c in calls:
                q = json.loads(c["function"]["arguments"]).get("query", "")
                reply = SimulatedExpert().ask(q, t).text
                msgs.append({"role": "tool", "tool_call_id": c["id"], "name": "ask_expert", "content": reply})
            second, _ = chat.complete(msgs, [ASK_EXPERT_TOOL])
            out["second"] = second
        elif any(m in (first.get("content") or "") for m in CALL_MARKERS):
            texty += 1
        print(json.dumps(out, indent=1), flush=True)
    print(json.dumps({"parsed_calls": parsed, "calls_left_as_text": texty, "tried": len(hard)}), flush=True)
    return 1 if texty else 0


if __name__ == "__main__":
    sys.exit(main())
