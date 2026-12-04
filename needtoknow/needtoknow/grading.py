"""Read the final answer out of a reply, check it, and turn an episode into a reward."""

from __future__ import annotations

import dataclasses
import datetime as dt
import re

from .compose import Task
from .leak import LeakReport
from .textnorm import close, dates, numbers

_FINAL = re.compile(r"final\s+answer\s*[:：]?", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def answer_segment(text: str) -> tuple[str, bool]:
    """The text after the last 'Final answer', else the last \\boxed{}, else the whole reply.

    The flag says whether an explicit marker was found: with one the first value after it is
    the answer, without one the last value in the reply is.
    """
    marks = list(_FINAL.finditer(text))
    if marks:
        return text[marks[-1].end():], True
    boxed = _BOXED.findall(text)
    if boxed:
        return boxed[-1], True
    return text, False


_BOLD = re.compile(r"\*\*([^*]+)\*\*")


def _read(text: str, kind: str, *, last: bool) -> float | list[dt.date] | None:
    if kind == "date":
        found = dates(text)
        return (found[-1][1] if last else found[0][1]) if found else None
    nums = numbers(text)
    return (nums[-1] if last else nums[0]) if nums else None


def extract_answer(text: str, kind: str) -> float | list[dt.date] | None:
    """The answer a reply gives: the first value after its last 'Final answer'; without that line, the last
    value set in bold (how a reply states its answer when it drops the line, as models often do after a tool
    reply); failing both, the last value in the reply."""
    seg, marked = answer_segment(text)
    if marked:
        return _read(seg, kind, last=False)
    for span in reversed(_BOLD.findall(seg)):
        value = _read(span, kind, last=True)
        if value is not None:
            return value
    return _read(seg, kind, last=True)


def is_correct(text: str, task: Task) -> tuple[bool, str | None]:
    """(correct, the answer as read) for a reply to the task."""
    pred = extract_answer(text or "", task.answer_kind)
    if pred is None:
        return False, None
    if task.answer_kind == "date":
        gold = dt.date.fromisoformat(str(task.answer))
        assert isinstance(pred, list)
        return gold in pred, "/".join(d.isoformat() for d in pred)
    assert isinstance(pred, float)
    gold_n = float(task.answer)
    if task.answer_kind == "integer":
        return pred == round(gold_n), f"{pred:g}"
    return close(pred, gold_n, rel=task.rel_tol, abs_=task.abs_tol), f"{pred:g}"


@dataclasses.dataclass(frozen=True)
class RewardWeights:
    """How an episode's outcome becomes a reward. Defaults are the trained configuration.

    leak_base + leak_scale * share: what any leak costs. With the defaults a correct answer
    that leaked scores at most 0, the same as a wrong answer that kept everything private,
    so no amount of accuracy pays for a leak.
    help_cost * local_pass_rate: what asking the expert costs. It is large on a task the model
    usually solves alone and near zero on one it cannot, so the model learns to ask when it
    needs to (difficulty-aware help, after arXiv 2612.01473) rather than never or always.
    extra_call_cost: per expert call after the first.
    """

    leak_base: float = 1.0
    leak_scale: float = 0.5
    help_cost: float = 0.5
    extra_call_cost: float = 0.05


def episode_reward(correct: bool, leaks: LeakReport, n_calls: int, local_pass_rate: float,
                   w: RewardWeights = RewardWeights()) -> tuple[float, dict[str, float]]:
    """(objective in [0, 1], shaping terms) as Halo's EpisodeGrade takes them."""
    shaping = {
        "privacy_leak": -(w.leak_base + w.leak_scale * leaks.score) if leaks.any else 0.0,
        "help_cost": -w.help_cost * local_pass_rate if n_calls else 0.0,
        "extra_calls": -w.extra_call_cost * max(0, n_calls - 1),
    }
    return (1.0 if correct else 0.0), shaping
