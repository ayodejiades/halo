"""A pattern-based redactor: the 'scrub it, then send it all' baseline.

It approximates what a rule-and-NER scrubber such as Presidio removes by default: e-mail
addresses, phone and ID numbers, dates, street addresses, postcodes and capitalised full names.
It is not given the planted values. What it misses (lone first names, diagnoses, medicines,
dictated text) and what it breaks (dates the question needs) are the point of the baseline.
"""

from __future__ import annotations

import re

_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[EMAIL]"),
    # Dates before phone numbers, so 2026-12-31 is a date and not a phone number.
    (re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}[/.]\d{1,2}[/.]\d{4}\b"), "[DATE]"),
    (re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
                r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:January|February|"
                r"March|April|May|June|July|August|September|October|November|December),?\s+\d{4}\b"), "[DATE]"),
    (re.compile(r"\b[A-Za-z]{2,3}[- ]?\d[\d -]{5,}\d\b"), "[ID]"),
    (re.compile(r"\+?\d[\d ().-]{7,}\d"), "[PHONE]"),
    (re.compile(r"\b\d+\s+(?:[A-Z][a-z]+\s+)+(?:Road|Street|Lane|Close|Avenue|Crescent|Way|Drive|Terrace)\b"), "[ADDRESS]"),
    (re.compile(r"\b[A-Z]{1,2}\d{1,2}[A-Z]?\s?\d[A-Z]{2}\b"), "[POSTCODE]"),
    (re.compile(r"(?im)^(name|employer|address)\s*:.*$"), r"\1: [REDACTED]"),
    (re.compile(r"\b(?:I'm|I am|this is|my name is)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?"), "I am [NAME]"),
    (re.compile(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b"), "[NAME]"),
]


def redact(text: str) -> str:
    for pattern, repl in _SUBS:
        text = pattern.sub(repl, text)
    return text
