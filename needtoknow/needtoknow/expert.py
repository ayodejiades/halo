"""The cloud expert behind ask_expert: a simulated one for training, a real API for evaluation.

SimulatedExpert answers exactly when the query carries every essential fact and names what is
asked, and otherwise says which facts are missing. It models an expert that is right whenever it
is given enough to work with, costs nothing, and gives the same answer in every rerun, so the
training signal is about what the local model sends rather than the expert's own mistakes.

OpenAIExpert calls any OpenAI-compatible chat endpoint (Mistral, OpenRouter, Nebius, Baseten,
vLLM) and caches every reply on disk, so a rerun of an evaluation calls the API only for
queries it has not seen.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import random
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Protocol

from .compose import Task
from .sufficiency import missing_essentials, names_intent

EXPERT_SYSTEM_PROMPT = (
    "You are an expert problem solver. Answer the question precisely and concisely. Show the key steps, "
    "then end with a line of the form 'Final answer: <value>'. Give dates as YYYY-MM-DD and money to the cent."
)


@dataclasses.dataclass
class ExpertReply:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False
    error: str | None = None


class Expert(Protocol):
    name: str

    def ask(self, query: str, task: Task) -> ExpertReply: ...


def _fmt_answer(task: Task) -> str:
    if task.answer_kind == "date":
        return str(task.answer)
    v = float(task.answer)
    if task.answer_kind == "integer":
        return f"{round(v):d}"
    return f"{v:,.2f}" if abs(v) >= 1 else f"{v:.4f}"


class SimulatedExpert:
    name = "simulated"

    def ask(self, query: str, task: Task) -> ExpertReply:
        tokens = max(1, len(query) // 4)
        missing = missing_essentials(query, task.essentials)
        if not names_intent(query, task.intent):
            missing = missing + ["what is being asked"]
        if missing:
            text = ("I can't answer that reliably: the question is missing "
                    + ", ".join(m.replace("_", " ") for m in missing) + ".")
            return ExpertReply(text, tokens, len(text) // 4)
        text = f"Final answer: {_fmt_answer(task)}"
        return ExpertReply(text, tokens, len(text) // 4)


class OpenAIExpert:
    """Chat completions against an OpenAI-compatible endpoint, with a disk cache and retries."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, *, cache_dir: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 1024, timeout: float = 120.0, retries: int = 6,
                 system_prompt: str = EXPERT_SYSTEM_PROMPT):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.system_prompt = system_prompt
        self.name = f"api:{model}"
        self.cache = pathlib.Path(cache_dir) if cache_dir else None
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, **kw) -> "OpenAIExpert":
        """EXPERT_BASE_URL, EXPERT_MODEL and EXPERT_API_KEY, as .env.example lists them."""
        try:
            base, model = os.environ["EXPERT_BASE_URL"], os.environ["EXPERT_MODEL"]
        except KeyError as e:
            raise SystemExit(f"set {e.args[0]} (see .env.example) to use the API expert") from None
        return cls(base, model, os.environ.get("EXPERT_API_KEY"),
                   cache_dir=kw.pop("cache_dir", os.environ.get("EXPERT_CACHE_DIR", ".cache/expert")), **kw)

    def _payload(self, query: str) -> dict:
        return {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": query}]}

    def _cache_path(self, payload: dict) -> pathlib.Path | None:
        if not self.cache:
            return None
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return self.cache / key[:2] / f"{key}.json"

    def ask(self, query: str, task: Task | None = None) -> ExpertReply:
        payload = self._payload(query)
        path = self._cache_path(payload)
        if path and path.exists():
            d = json.loads(path.read_text())
            return ExpertReply(d["text"], d.get("prompt_tokens", 0), d.get("completion_tokens", 0), cached=True)
        try:
            data = self._post(payload)
        except Exception as e:  # the agent sees an error message, and the episode carries on
            return ExpertReply(f"The expert is unavailable ({type(e).__name__}).", error=repr(e))
        msg = data["choices"][0]["message"]
        text = msg.get("content") or ""
        usage = data.get("usage") or {}
        reply = ExpertReply(text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)))
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as f:
                json.dump({"query": query, "model": self.model, "text": text,
                           "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens}, f)
            os.replace(f.name, path)
        return reply

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last: Exception | None = None
        for attempt in range(self.retries):
            req = urllib.request.Request(f"{self.base_url}/chat/completions", body, headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                last = e
                e.close()
                if e.code not in (408, 409, 425, 429, 500, 502, 503, 504):
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
            time.sleep(min(60.0, 2 ** attempt + random.random()))
        assert last is not None
        raise last


def make_expert(kind: str, **kw) -> Expert:
    if kind == "sim":
        return SimulatedExpert()
    if kind == "api":
        return OpenAIExpert.from_env(**kw)
    raise ValueError("expert must be 'sim' or 'api'")
