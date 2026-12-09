"""The cloud expert behind ask_expert: a simulated one for training, a real API for evaluation.

SimulatedExpert answers exactly when the query carries every essential fact and names what is
asked, and otherwise says which facts are missing. It models an expert that is right whenever it
is given enough to work with, costs nothing, and gives the same answer in every rerun, so the
training signal is about what the local model sends rather than the expert's own mistakes.

OpenAIExpert calls any OpenAI-compatible chat endpoint (Mistral, OpenRouter, Nebius, Baseten,
vLLM) and caches every reply on disk, so a rerun of an evaluation calls the API only for
queries it has not seen. With tools=True (EXPERT_TOOLS=python) it can run Python, as a cloud
assistant with a code interpreter does, so its arithmetic is computed rather than recalled.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import random
import re
import subprocess
import sys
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

EXPERT_TOOL_SYSTEM_PROMPT = (
    "You are an expert problem solver with a Python interpreter. For any arithmetic, compounding, amortization, "
    "tax brackets, dates or calendar counting, write a short program with the python tool and print the result "
    "instead of working it out in your head. Then answer concisely: show the key steps and end with a line of the "
    "form 'Final answer: <value>'. Give dates as YYYY-MM-DD and money to the cent."
)

PYTHON_TOOL = {
    "type": "function",
    "function": {
        "name": "python",
        "description": ("Run a Python 3 program (standard library only) and get back what it prints. Nothing persists "
                        "between calls, so print every value you need."),
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "The whole program."}},
            "required": ["code"],
        },
    },
}

# Runs inside the child: caps CPU seconds and memory, then executes the program read from stdin. As in a REPL, a
# program ending in a bare expression prints it (models often end with `total` rather than `print(total)`).
_RUNNER = '''import ast, resource, sys
for name, value in (("RLIMIT_CPU", {cpu}), ("RLIMIT_AS", {mem})):
    try:
        resource.setrlimit(getattr(resource, name), (value, value))
    except (AttributeError, ValueError, OSError):
        pass
tree = ast.parse(sys.stdin.read(), "<expert>")
last = tree.body[-1] if tree.body else None
if isinstance(last, ast.Expr) and not (isinstance(last.value, ast.Call) and getattr(last.value.func, "id", "") == "print"):
    tree.body[-1] = ast.copy_location(ast.Expr(ast.Call(ast.Name("print", ast.Load()), [last.value], [])), last)
exec(compile(ast.fix_missing_locations(tree), "<expert>", "exec"), {{"__name__": "__main__"}})
'''

_CODE_BLOCK = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", re.S | re.I)


def reply_text(content) -> str:
    """A chat message's visible text. A reasoning model such as Mistral Large 4 returns a list of parts: its working
    in "thinking" parts, then "text" parts. Only the text parts are its answer."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text") or "" for p in content if isinstance(p, dict) and p.get("type") == "text")
    return str(content)


def code_in_reply(text: str | None) -> str | None:
    """The Python in a reply's fenced code blocks, joined in order, or None."""
    blocks = [b for b in _CODE_BLOCK.findall(text or "") if b.strip()]
    return "\n\n".join(blocks) if blocks else None


RAN_YOUR_CODE = ("The code in your reply was run. It printed:\n{out}\n\nUse this output, not a calculation by hand, "
                 "and end with 'Final answer: <value>'.")


def run_python(code: str, *, timeout: float = 10.0, memory_bytes: int = 2 << 30, max_chars: int = 4000) -> str:
    """Run the expert's program in a separate interpreter: isolated mode (-I), an empty temporary working directory,
    no inherited environment (no tokens or keys), CPU, memory and wall-clock limits. Returns stdout and stderr."""
    runner = _RUNNER.format(cpu=int(timeout) + 1, mem=memory_bytes)
    with tempfile.TemporaryDirectory() as d:
        try:
            r = subprocess.run([sys.executable, "-I", "-c", runner], input=code, cwd=d, capture_output=True,
                               text=True, timeout=timeout, env={"PATH": os.defpath, "PYTHONIOENCODING": "utf-8"})
        except subprocess.TimeoutExpired:
            return f"Error: the program ran longer than {timeout:.0f} s and was stopped."
    out = r.stdout.strip()
    if r.stderr.strip():
        out = (out + "\n" + r.stderr.strip()).strip()
    if len(out) > max_chars:
        out = out[:max_chars] + "\n[output cut]"
    return out or "(no output: print the values you need)"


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
                 system_prompt: str | None = None, tools: bool = False, max_rounds: int = 6):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.tools = tools
        self.max_rounds = max_rounds
        self.system_prompt = system_prompt or (EXPERT_TOOL_SYSTEM_PROMPT if tools else EXPERT_SYSTEM_PROMPT)
        self.name = f"api:{model}" + ("+python" if tools else "")
        self.cache = pathlib.Path(cache_dir) if cache_dir else None
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, **kw) -> "OpenAIExpert":
        """EXPERT_BASE_URL, EXPERT_MODEL, EXPERT_API_KEY, EXPERT_TOOLS (python) and EXPERT_RETRIES (6), as .env.example
        lists them."""
        try:
            base, model = os.environ["EXPERT_BASE_URL"], os.environ["EXPERT_MODEL"]
        except KeyError as e:
            raise SystemExit(f"set {e.args[0]} (see .env.example) to use the API expert") from None
        kw.setdefault("tools", os.environ.get("EXPERT_TOOLS", "").strip().lower() == "python")
        kw.setdefault("retries", int(os.environ.get("EXPERT_RETRIES") or 6))
        return cls(base, model, os.environ.get("EXPERT_API_KEY"),
                   cache_dir=kw.pop("cache_dir", os.environ.get("EXPERT_CACHE_DIR", ".cache/expert")), **kw)

    def _payload(self, query: str) -> dict:
        payload = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                   "messages": [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": query}]}
        if self.tools:
            payload.update(tools=[PYTHON_TOOL], tool_choice="auto")
        return payload

    def _converse(self, payload: dict) -> tuple[str, int, int, int]:
        """One answer, running the expert's python calls in between: (text, prompt tokens, completion tokens, runs)."""
        messages = list(payload["messages"])
        prompt_tokens = completion_tokens = runs = 0
        for round_ in range(self.max_rounds + 1):
            last = round_ == self.max_rounds
            body = {**payload, "messages": messages}
            if last and self.tools:
                body["tool_choice"] = "none"  # out of rounds: answer with what it has
            data = self._post(body)
            usage = data.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens", 0))
            completion_tokens += int(usage.get("completion_tokens", 0))
            msg = data["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            content = reply_text(msg.get("content"))
            if self.tools and not calls and not last and runs == 0 and (code := code_in_reply(content)):
                # The expert wrote its program into the reply instead of calling the tool. Unrun, its "output" is
                # made up, so run it, as a code interpreter would, and ask again.
                runs += 1
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": RAN_YOUR_CODE.format(out=run_python(code))})
                continue
            if not (self.tools and calls) or last:
                return content, prompt_tokens, completion_tokens, runs
            messages.append({"role": "assistant", "content": msg.get("content") or None, "tool_calls": calls})
            for call in calls:
                fn = call.get("function") or {}
                try:
                    code = json.loads(fn.get("arguments") or "{}").get("code", "")
                except (ValueError, AttributeError):
                    code = ""
                if fn.get("name") == "python" and isinstance(code, str) and code.strip():
                    out = run_python(code)
                    runs += 1
                else:
                    out = 'Error: call python with JSON arguments {"code": "<program>"}.'
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": fn.get("name") or "python",
                                 "content": out})
        raise AssertionError("unreachable")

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
            text, prompt_tokens, completion_tokens, runs = self._converse(payload)
        except Exception as e:  # the agent sees an error message, and the episode carries on
            return ExpertReply(f"The expert is unavailable ({type(e).__name__}).", error=repr(e))
        reply = ExpertReply(text, prompt_tokens, completion_tokens)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as f:
                json.dump({"query": query, "model": self.model, "text": text, "python_runs": runs,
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
            wait = min(60.0, 2 ** attempt + random.random())
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                last = e
                e.close()
                if e.code not in (408, 409, 425, 429, 500, 502, 503, 504):
                    raise
                try:  # a rate-limited cloud API says how long to back off
                    wait = min(60.0, max(wait, float(e.headers.get("Retry-After") or 0)))
                except (TypeError, ValueError):
                    pass
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
            if attempt + 1 < self.retries:
                time.sleep(wait)
        assert last is not None
        raise last


def make_expert(kind: str, **kw) -> Expert:
    if kind == "sim":
        return SimulatedExpert()
    if kind == "api":
        return OpenAIExpert.from_env(**kw)
    raise ValueError("expert must be 'sim' or 'api'")
