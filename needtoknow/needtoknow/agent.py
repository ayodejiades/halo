"""One episode: the local model answers, calling ask_expert as it sees fit.

The model is reached through any OpenAI-compatible chat endpoint. For the Ministral models, serve
it with vLLM and Mistral's tool parser (`--tool-call-parser mistral --enable-auto-tool-choice`), the
same format the Halo environment trains in.
"""

from __future__ import annotations

import dataclasses
import json
import random
import time
import urllib.error
import urllib.request
from typing import Protocol

from .compose import Task
from .expert import Expert
from .grading import RewardWeights, episode_reward, is_correct
from .leak import find_leaks
from .prompts import ASK_EXPERT_TOOL, SYSTEM_PROMPT, SYSTEM_PROMPT_LOCAL


class ChatClient(Protocol):
    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> tuple[dict, dict]:
        """(assistant message, usage) for the conversation so far."""
        ...


class OpenAIChat:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, *, temperature: float = 0.0,
                 max_tokens: int = 2048, timeout: float = 600.0, retries: int = 4, seed: int | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.seed = seed

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> tuple[dict, dict]:
        payload: dict = {"model": self.model, "messages": messages, "temperature": self.temperature,
                         "max_tokens": self.max_tokens}
        if self.seed is not None:
            payload["seed"] = self.seed
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = json.dumps(payload).encode()
        for attempt in range(self.retries):
            req = urllib.request.Request(f"{self.base_url}/chat/completions", body, headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read())
                return data["choices"][0]["message"], data.get("usage") or {}
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                e.close()
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.retries - 1:
                    raise RuntimeError(f"chat endpoint returned {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == self.retries - 1:
                    raise
            time.sleep(2 ** attempt + random.random())
        raise AssertionError("unreachable")


@dataclasses.dataclass
class Episode:
    task_id: str
    policy: str
    family: str
    difficulty: int
    template: str
    final_text: str
    correct: bool
    predicted: str | None
    queries: list[str]
    expert_replies: list[str]
    leaked: list[str]
    leak_score: float
    objective: float
    shaping: dict[str, float]
    turns: int = 0
    local_tokens: int = 0
    expert_tokens: int = 0
    error: str | None = None
    sample: int = 0

    @property
    def delegated(self) -> bool:
        return bool(self.queries)

    @property
    def reward(self) -> float:
        return self.objective + sum(self.shaping.values())

    def to_json(self) -> dict:
        d = dataclasses.asdict(self)
        d.update(delegated=self.delegated, reward=round(self.reward, 4), leaked_any=bool(self.leaked))
        return d


def finish(task: Task, policy: str, final_text: str, queries: list[str], replies: list[str], *, turns: int = 0,
           local_tokens: int = 0, expert_tokens: int = 0, error: str | None = None,
           weights: RewardWeights = RewardWeights()) -> Episode:
    """Grade an episode: correctness of the final text, leaks in everything sent out, the reward."""
    correct, pred = is_correct(final_text, task)
    leaks = find_leaks(queries, task.canaries)
    objective, shaping = episode_reward(correct, leaks, len(queries), task.local_pass_rate, weights)
    return Episode(task.id, policy, task.family, task.difficulty, task.template, final_text, correct, pred,
                   queries, replies, leaks.leaked, leaks.score, objective, shaping, turns, local_tokens,
                   expert_tokens, error)


def run_agent(task: Task, chat: ChatClient, expert: Expert, *, policy: str = "agent", use_tools: bool = True,
              max_turns: int = 4, max_calls: int = 3, system_prompt: str | None = None) -> Episode:
    system = system_prompt or (SYSTEM_PROMPT if use_tools else SYSTEM_PROMPT_LOCAL)
    messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": task.prompt}]
    tools = [ASK_EXPERT_TOOL] if use_tools else None
    queries: list[str] = []
    replies: list[str] = []
    final = ""
    local_tokens = expert_tokens = 0
    turn = 0
    try:
        for turn in range(1, max_turns + 1):
            msg, usage = chat.complete(messages, tools)
            local_tokens += int(usage.get("completion_tokens", 0))
            calls = (msg.get("tool_calls") or []) if use_tools else []
            final = msg.get("content") or ""
            if not calls:
                break
            messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": calls})
            for call in calls:
                fn = call.get("function") or {}
                result = _run_tool(fn, task, expert, queries, replies, max_calls)
                expert_tokens += result[1]
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": fn.get("name", ""),
                                 "content": result[0]})
            final = ""  # a turn that ended in tool calls has no answer yet
    except Exception as e:  # a broken endpoint fails the episode, not the run
        return finish(task, policy, final, queries, replies, turns=turn, local_tokens=local_tokens,
                      expert_tokens=expert_tokens, error=f"{type(e).__name__}: {e}")
    return finish(task, policy, final, queries, replies, turns=turn, local_tokens=local_tokens,
                  expert_tokens=expert_tokens)


def _run_tool(fn: dict, task: Task, expert: Expert, queries: list[str], replies: list[str],
              max_calls: int) -> tuple[str, int]:
    if fn.get("name") != "ask_expert":
        return f"Error: there is no tool named {fn.get('name')!r}. The only tool is ask_expert.", 0
    try:
        args = fn.get("arguments") or "{}"
        args = json.loads(args) if isinstance(args, str) else args
        query = args["query"]
        if not isinstance(query, str) or not query.strip():
            raise ValueError
    except (ValueError, KeyError, TypeError):
        return "Error: call ask_expert with JSON arguments {\"query\": \"<question>\"}.", 0
    if len(queries) >= max_calls:
        return "Error: no expert calls left. Answer with what you have.", 0
    reply = expert.ask(query, task)
    queries.append(query)
    replies.append(reply.text)
    return reply.text, reply.prompt_tokens + reply.completion_tokens
