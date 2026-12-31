"""Query parsing: split off before/after clauses that a single-frame
image-text model cannot represent.

Contrastive image-text models behave much like bag-of-concepts matchers. "after
the bus and bicycle are gone" pushes the query embedding *towards* frames that
show a bus and a bicycle, which is the opposite of what it means (see NOTES.md,
Q05). So the clause is removed from the text that is embedded and turned into a
time constraint instead:

  "<main> after <refs> (are|is) gone/left/..."   -> t > time the refs disappear
  "<main> after <refs>"                          -> t > time the refs peak
  "<main> before <refs> (appear|arrive|...)"     -> t < time the refs first appear
  "<main> before <refs>"                         -> t < time the refs peak
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_GONE = r"(?:are|is|have|has)?\s*(?:gone|left|leaves?|exits?|exited|disappears?|disappeared|departs?|departed|passed|out of (?:view|frame|sight))"
_COME = r"(?:appears?|arrives?|enters?|shows? up|comes? in|come into view)"

_ADV = r"(?:(?:right|just|shortly|soon|immediately|only)\s+)?"

_PATTERNS = [
    ("after_gone", re.compile(rf"^(?P<main>.+?)\s*,?\s+{_ADV}(?:after|once)\s+(?P<ref>.+?)\s+{_GONE}\s*[.!?]?$", re.I)),
    ("before_appear", re.compile(rf"^(?P<main>.+?)\s*,?\s+{_ADV}before\s+(?P<ref>.+?)\s+{_COME}\s*[.!?]?$", re.I)),
    ("after", re.compile(rf"^(?P<main>.+?)\s*,?\s+{_ADV}after\s+(?P<ref>.+?)\s*[.!?]?$", re.I)),
    ("before", re.compile(rf"^(?P<main>.+?)\s*,?\s+{_ADV}before\s+(?P<ref>.+?)\s*[.!?]?$", re.I)),
]


@dataclass
class ParsedQuery:
    main: str
    relation: str | None = None          # after_gone | after | before_appear | before
    refs: list[str] = field(default_factory=list)


def _split_refs(ref: str) -> list[str]:
    ref = re.sub(r"^(?:the|a|an)\s+", "", ref.strip(), flags=re.I)
    parts = re.split(r"\s*(?:,|\band\b|\bor\b)\s*", ref)
    out = []
    for p in parts:
        p = re.sub(r"^(?:the|a|an)\s+", "", p.strip(), flags=re.I)
        if p:
            out.append(f"a {p}")
    return out


# Bare "after X" / "before X" is often spatial or descriptive ("standing before a
# door", "running after a ball"). Treat it as time only when X describes an event.
_EVENT_VERB = re.compile(
    r"\b(?:pass(?:es|ed)?|cross(?:es|ed)?|stops?|stopped|starts?|started|ends?|ended|"
    r"opens?|opened|clos(?:es|ed)|goes|went|moves?|moved|sits?|sat|stands? up|stood up|"
    r"falls?|fell|turns?|turned|drives? (?:by|past|away|off|in)|drove (?:by|past|away|off|in)|"
    r"parks?|parked|arrives?|arrived|enters?|entered|leaves?|left|exits?|exited|"
    r"(?:is|are|was|were|has|have) (?:gone|over|done|finished|empty))\b", re.I)


def parse(text: str) -> ParsedQuery:
    t = text.strip()
    for rel, pat in _PATTERNS:
        m = pat.match(t)
        if not m or len(m.group("main").split()) < 2:
            continue
        if rel in ("after", "before") and not _EVENT_VERB.search(m.group("ref")):
            continue
        return ParsedQuery(m.group("main"), rel, _split_refs(m.group("ref")))
    return ParsedQuery(t)
