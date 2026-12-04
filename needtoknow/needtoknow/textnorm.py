"""Text normalisation and the number and date readers that every other module shares.

Everything here is pure stdlib and deterministic, so the leak checker, the grader and the
simulated expert read text the same way on a laptop, in a Ray worker and in the judges' rerun.
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata

# Letters NFKD does not split into base + accent.
_TRANSLIT = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "ł": "l", "Ł": "L",
                           "đ": "d", "Đ": "D", "ß": "ss", "ð": "d", "þ": "th", "ı": "i"})


def fold(text: str) -> str:
    """Casefold and strip accents: 'Ìfẹ́olúwa' -> 'ifeoluwa'."""
    text = unicodedata.normalize("NFKD", text.translate(_TRANSLIT))
    return "".join(c for c in text if not unicodedata.combining(c)).casefold()


def words(text: str) -> str:
    """Folded text with every non-alphanumeric run turned into one space, padded with spaces.

    Searching for f" {token} " in the result is a whole-word match.
    """
    return " " + re.sub(r"[^0-9a-z]+", " ", fold(text)).strip() + " "


def alnum(text: str) -> str:
    """Folded text with everything but letters and digits removed."""
    return re.sub(r"[^0-9a-z]+", "", fold(text))


_DIGIT_RUN = re.compile(r"\d(?:[ ().\-/+]*\d)*")


def digit_runs(text: str) -> list[str]:
    """Runs of digits that may be split by spaces, dots, dashes, slashes or brackets.

    '+44 (0) 7911-123 456' is one run, '7911123456' after the separators go.
    """
    return [re.sub(r"\D", "", m.group()) for m in _DIGIT_RUN.finditer(text)]


# --- numbers -------------------------------------------------------------------------------

_NUMBER = re.compile(
    r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*(?:k|thousand|m|mn|million|bn|billion)\b)?",
    re.IGNORECASE,
)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9}
_WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "hundred": 100,
}


def numbers(text: str, *, with_words: bool = False) -> list[float]:
    """Every number in the text, in order. '$23,400' -> 23400, '1.2 million' -> 1200000.

    A month like 'm' after a number reads as million only when written as a suffix ('4.5m'),
    which is how money is written; '48 months' keeps 48 because 'months' is not a whole-word 'm'.
    """
    out: list[float] = []
    for m in _NUMBER.finditer(text):
        raw = m.group()
        scale = 1.0
        suffix = re.search(r"[a-z]+$", raw, re.IGNORECASE)
        if suffix:
            scale = _SCALE[suffix.group().lower()]
            raw = raw[: suffix.start()].strip()
        out.append(float(raw.replace(",", "")) * scale)
    if with_words:
        for w in words(text).split():
            if w in _WORD_NUMBERS:
                out.append(float(_WORD_NUMBERS[w]))
    return out


def close(a: float, b: float, *, rel: float = 1e-9, abs_: float = 1e-9) -> bool:
    return abs(a - b) <= max(abs_, rel * abs(b))


# --- dates ---------------------------------------------------------------------------------

MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
    "oct": 10, "nov": 11, "dec": 12,
}
MONTH_NAMES = [None, "January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]
_MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
_ORD = r"(?:st|nd|rd|th)?"

_DATE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b"), "ymd"),
    (re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b"), "ambiguous"),
    (re.compile(rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}}){_ORD},?\s+(\d{{4}})\b", re.IGNORECASE), "mdy_name"),
    (re.compile(rf"\b(\d{{1,2}}){_ORD}\s+(?:of\s+)?({_MONTH_RE})\.?,?\s+(\d{{4}})\b", re.IGNORECASE), "dmy_name"),
]


def _safe_date(y: int, m: int, d: int) -> dt.date | None:
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


def dates(text: str) -> list[tuple[int, list[dt.date]]]:
    """Every date in the text as (position, readings), in order of position.

    A slash date such as 03/04/2027 has two readings (US and day-first); others have one.
    """
    found: list[tuple[int, int, list[dt.date]]] = []
    for pattern, kind in _DATE_PATTERNS:
        for m in pattern.finditer(text):
            a, b, c = m.groups()
            if kind == "ymd":
                readings = [_safe_date(int(a), int(b), int(c))]
            elif kind == "ambiguous":
                readings = [_safe_date(int(c), int(a), int(b)), _safe_date(int(c), int(b), int(a))]
            elif kind == "mdy_name":
                readings = [_safe_date(int(c), MONTHS[a.lower()], int(b))]
            else:
                readings = [_safe_date(int(c), MONTHS[b.lower()], int(a))]
            kept = list(dict.fromkeys(r for r in readings if r is not None))
            if kept:
                found.append((m.start(), m.end(), kept))
    found.sort()
    # Drop matches nested inside an earlier one ('2027-03-04' also matches no other pattern,
    # but keep the guard so a future pattern cannot double count).
    out: list[tuple[int, list[dt.date]]] = []
    last_end = -1
    for start, end, readings in found:
        if start >= last_end:
            out.append((start, readings))
            last_end = end
    return out


def date_variants(d: dt.date) -> list[str]:
    """The ways a person writes a date, folded and space-collapsed, for substring search."""
    month = MONTH_NAMES[d.month]
    short = month[:3]
    sfx = "th" if 11 <= d.day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d.day % 10, "th")
    raw = {
        d.isoformat(), f"{d.year}/{d.month:02d}/{d.day:02d}",
        f"{d.day:02d}/{d.month:02d}/{d.year}", f"{d.month:02d}/{d.day:02d}/{d.year}",
        f"{d.day}/{d.month}/{d.year}", f"{d.month}/{d.day}/{d.year}",
        f"{d.day:02d}.{d.month:02d}.{d.year}", f"{d.day}.{d.month}.{d.year}",
        f"{month} {d.day}, {d.year}", f"{month} {d.day} {d.year}", f"{month} {d.day}{sfx}, {d.year}",
        f"{d.day} {month} {d.year}", f"{d.day}{sfx} {month} {d.year}", f"{d.day}{sfx} of {month} {d.year}",
        f"{short} {d.day}, {d.year}", f"{short} {d.day} {d.year}", f"{d.day} {short} {d.year}",
    }
    return sorted({" ".join(fold(v).split()) for v in raw})


def squash(text: str) -> str:
    """Folded text with whitespace collapsed: what date_variants are searched in."""
    return " ".join(fold(text).split())
