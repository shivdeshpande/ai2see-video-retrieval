"""Query text helpers (no torch import)."""
from __future__ import annotations

import re

_LEAD = re.compile(
    r"^\s*(please\s+)?(find|show( me)?|locate|search( for)?|look for|retrieve|"
    r"get|give me|return|where is|where are|identify|spot)\s+", re.I)


def clean_query(text: str) -> str:
    """Drop the instruction verb ("Find", "Show ...") so the text reads like a
    caption, which is the kind of text these models were trained on."""
    q = _LEAD.sub("", text.strip())
    q = q.rstrip(" .?!")
    return q or text.strip()
