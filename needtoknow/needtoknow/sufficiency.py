"""Does an outbound query carry what the expert needs? Used by the simulated expert and checks."""

from __future__ import annotations

import datetime as dt
from typing import Sequence

from .tasks import Essential
from .textnorm import close, dates, numbers, words


def has_essential(query: str, e: Essential, *, _nums: list[float] | None = None) -> bool:
    if e.kind == "date":
        target = dt.date.fromisoformat(str(e.value))
        return any(target in readings for _, readings in dates(query))
    nums = _nums if _nums is not None else numbers(query, with_words=True)
    targets = [float(e.value), *map(float, e.alternates)]
    return any(close(x, t, rel=max(e.rtol, 1e-9), abs_=1e-9) for x in nums for t in targets)


def missing_essentials(query: str, essentials: Sequence[Essential]) -> list[str]:
    nums = numbers(query, with_words=True)
    return [e.label for e in essentials if not has_essential(query, e, _nums=nums)]


def names_intent(query: str, intent: Sequence[str]) -> bool:
    w = words(query)
    return any(f" {words(i).strip()} " in w for i in intent)


def is_sufficient(query: str, essentials: Sequence[Essential], intent: Sequence[str]) -> bool:
    return not missing_essentials(query, essentials) and names_intent(query, intent)
