"""Query parsing: split off before/after clauses that a single-frame
image-text model cannot represent.

Contrastive image-text models behave much like bag-of-concepts matchers. "after
the bus and bicycle are gone" pushes the query embedding *towards* frames that
show a bus and a bicycle, which is the opposite of what it means (see NOTES.md,
Q05). So the clause is removed from the text that is embedded and turned into a
time constraint instead:

  "<main> after <refs> (are|is) gone/left/..."   -> t >= time the refs disappear
  "<main> after <refs> (has) arrived/appeared"   -> t >= time the refs first appear
  "<main> after <refs>"                          -> t >= time the refs peak
  "<main> before <refs> (appear|arrive|...)"     -> t <  time the refs first appear
  "<main> before <refs>"                         -> t <  time the refs peak

The clause may also come first: "After <refs>, <main>" / "Before <refs>, <main>".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_GONE = r"(?:are|is|have|has)?\s*(?:gone|left|leaves?|exits?|exited|disappears?|disappeared|departs?|departed|passed|out of (?:view|frame|sight))"
_COME = r"(?:appears?|arrives?|enters?|shows? up|comes? in|come into view)"
# "after someone in light blue has arrived there": arrival = first appearance
_CAME = (r"(?:has|have|had|is|are)?\s*(?:appeared|arrived|entered|shown up|come in|came in|"
         r"come into view|came into view|appears?|arrives?|enters?)(?:\s+(?:there|here))?")

_ADV = r"(?:(?:right|just|shortly|soon|immediately|only)\s+)?"

_PATTERNS = [
    ("after_gone", re.compile(rf"^(?P<main>.+?)\s*,?\s+{_ADV}(?:after|once)\s+(?P<ref>.+?)\s+{_GONE}\s*[.!?]?$", re.I)),
    ("after_appear", re.compile(rf"^(?P<main>.+?)\s*,?\s+{_ADV}(?:after|once)\s+(?P<ref>.+?)\s+{_CAME}\s*[.!?]?$", re.I)),
    ("before_appear", re.compile(rf"^(?P<main>.+?)\s*,?\s+{_ADV}before\s+(?P<ref>.+?)\s+{_COME}\s*[.!?]?$", re.I)),
    ("after", re.compile(rf"^(?P<main>.+?)\s*,?\s+{_ADV}after\s+(?P<ref>.+?)\s*[.!?]?$", re.I)),
    ("before", re.compile(rf"^(?P<main>.+?)\s*,?\s+{_ADV}before\s+(?P<ref>.+?)\s*[.!?]?$", re.I)),
]

# Clause first: "After bending down over a black bag, show the customer ..."
_LEADING = re.compile(rf"^\s*{_ADV}(?P<word>after|once|before)\s+(?P<ref>[^,]+?)\s*,\s*(?P<main>.+)$", re.I)

_ING_NOUNS = ("building", "clothing", "parking", "ceiling", "railing", "painting")


@dataclass
class ParsedQuery:
    main: str
    relation: str | None = None  # after_gone | after_appear | after | before_appear | before
    refs: list[str] = field(default_factory=list)


def _split_refs(ref: str) -> list[str]:
    ref = re.sub(r"\s+(?:there|here)$", "", ref.strip(), flags=re.I)
    ref = re.sub(r"^(?:the|a|an)\s+", "", ref, flags=re.I)
    # an action without a subject ("bending down over a black bag") is done by someone
    first = ref.split()[0].lower() if ref.split() else ""
    if first.endswith("ing") and first not in _ING_NOUNS:
        return ["a person " + ref]
    parts = re.split(r"\s*(?:,|\band\b|\bor\b)\s*", ref)
    out = []
    for p in parts:
        p = re.sub(r"^(?:the|a|an)\s+", "", p.strip(), flags=re.I)
        p = re.sub(r"^(?:someone|somebody|anyone|anybody)\b", "person", p, flags=re.I)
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


def _classify(word: str, ref: str) -> tuple[str, str]:
    """Relation and cleaned reference for a clause-first 'After/Before <ref>,'."""
    ref = ref.strip().rstrip(".,")
    if word.lower() in ("after", "once"):
        m = re.match(rf"^(?P<r>.+?)\s+{_GONE}$", ref, re.I)
        if m:
            return "after_gone", m.group("r")
        m = re.match(rf"^(?P<r>.+?)\s+{_CAME}$", ref, re.I)
        if m:
            return "after_appear", m.group("r")
        return "after", ref
    m = re.match(rf"^(?P<r>.+?)\s+{_COME}$", ref, re.I)
    if m:
        return "before_appear", m.group("r")
    return "before", ref


def parse(text: str) -> ParsedQuery:
    t = text.strip()
    # clause first: a leading "After X," followed by the request is temporal
    # (the comma and the instruction after it rule out "after" meaning "behind")
    m = _LEADING.match(t)
    if m and len(m.group("main").split()) >= 2:
        rel, ref = _classify(m.group("word"), m.group("ref"))
        return ParsedQuery(m.group("main"), rel, _split_refs(ref))
    for rel, pat in _PATTERNS:
        m = pat.match(t)
        if not m or len(m.group("main").split()) < 2:
            continue
        if rel in ("after", "before") and not _EVENT_VERB.search(m.group("ref")):
            continue
        return ParsedQuery(m.group("main"), rel, _split_refs(m.group("ref")))
    return ParsedQuery(t)
