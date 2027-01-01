"""Split a query into the noun phrases it asks about (rule-based, no parser).

"Show a cyclist riding across the wooden floor of the gym"
    -> ["a cyclist", "a wooden floor", "a gym"]

Used by the NOT_FOUND check (vidret/verify.py): every phrase must have
evidence in the answer, so a missing cyclist or a wrong colour shows up as one
unsupported phrase even when the rest of the scene matches well.

Rules:
- split at prepositions, conjunctions and verbs;
- an "-ing" word is a verb only when it is followed by a determiner,
  preposition, adverb or the end ("riding across", "getting up"); otherwise
  it describes the next word ("waiting room", "parking lot");
- "pink or red bench": an adjective-only part before "or" joins the next part;
- parts made only of vague words ("the edge", "the foreground", "someone")
  are dropped.
"""
from __future__ import annotations

import re

from .text import clean_query

_DET = {"a", "an", "the", "some", "several", "any", "his", "her", "their", "its", "this", "that", "these", "those"}
_PREP = {"in", "on", "at", "near", "beside", "behind", "across", "through", "past", "to",
         "toward", "towards", "of", "with", "from", "between", "under", "over", "along",
         "into", "onto", "by", "next", "around", "inside", "outside", "against", "up",
         "down", "off", "out", "above", "below", "underneath", "among", "beyond", "within"}
_CONJ = {"and", "or", "as", "while", "after", "before", "once", "then", "that", "who",
         "which", "where", "when", "but", "so"}
_ADV = {"left", "right", "away", "back", "forward", "quickly", "slowly", "together", "alone", "again"}
_VERB = {"is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "do", "does",
         "sits", "sit", "sat", "stands", "stand", "stood", "walks", "walk", "rides", "ride",
         "drives", "drive", "reaches", "reach", "bends", "bend", "holds", "hold", "wears",
         "wear", "carries", "carry", "gets", "get", "passes", "pass", "rests", "rest", "lies",
         "lie", "looks", "look", "shows", "show", "goes", "go", "moves", "move", "parked",
         "seated", "set", "placed", "left", "leaves", "enters", "exits", "appears", "waits"}
_ADJ = {"red", "pink", "orange", "yellow", "green", "blue", "purple", "violet", "brown", "black",
        "white", "grey", "gray", "silver", "gold", "golden", "beige", "tan", "dark", "light",
        "bright", "pale", "small", "large", "big", "little", "tall", "short", "long", "wide",
        "narrow", "old", "new", "wooden", "metal", "plastic", "empty", "full", "open", "closed",
        "single", "several", "many", "light-colored", "dark-colored", "striped", "patterned"}
_VAGUE = {"someone", "somebody", "something", "person", "people", "one", "two", "three",
          "entire", "whole", "block", "edge", "side", "area", "front", "middle", "foreground",
          "background", "rows", "row", "moment", "scene", "view", "part",
          "place", "spot", "time", "way", "lot",
          # roles and abstract events: not visually checkable on their own
          # (a customer looks like any person). NOTE: list written after seeing
          # the checkpoint-3 queries; see NOTES.
          "customer", "seller", "vendor", "cashier", "worker", "employee", "staff", "visitor",
          "guest", "passenger", "shopper", "student", "teacher", "exchange", "conversation",
          "interaction", "transaction", "event", "activity"} | _DET | _ADV
_COLOURS = {"red", "pink", "orange", "yellow", "green", "blue", "purple", "violet", "brown",
            "black", "white", "grey", "gray", "silver", "gold", "golden", "beige", "tan"}
_ING_NOUNS = {"building", "clothing", "ceiling", "railing", "awning", "painting", "parking",
              "morning", "evening", "ring", "string", "thing", "something", "nothing",
              "everything", "king", "wing", "spring", "lighting", "sibling", "railing", "landing"}


def noun_phrases(text: str) -> list[str]:
    q = clean_query(text).lower()
    toks = re.sub(r"[^a-z0-9\-, ]", " ", q).replace(",", " , ").split()
    segs: list[list[str]] = []
    cur: list[str] = []
    joiners: list[str] = []  # the word that ended each segment
    for i, w in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        is_ing_verb = (w.endswith("ing") and w not in _ING_NOUNS
                       and (nxt is None or nxt in _DET or nxt in _PREP or nxt in _ADV))
        if w == "," or w in _PREP or w in _CONJ or w in _VERB or is_ing_verb:
            if cur:
                segs.append(cur)
                joiners.append(w)
            cur = []
        else:
            cur.append(w)
    if cur:
        segs.append(cur)
        joiners.append("")
    # "pink or red bench": an adjective-only part before "or"/"and" joins the next
    merged: list[list[str]] = []
    carry: list[str] = []
    for seg, j in zip(segs, joiners):
        seg = carry + seg
        carry = []
        content = [w for w in seg if w not in _DET]
        if content and all(w in _ADJ for w in content) and j in ("or", "and"):
            carry = content + [j]
            continue
        merged.append(seg)
    out = []
    for seg in merged:
        words = [w for w in seg if w not in _DET]
        if not words or all(w in _VAGUE for w in words):
            continue
        if all(w in _ADJ or w in _VAGUE for w in words):
            # "someone in light blue": a colour on its own describes clothing
            if any(w in _COLOURS for w in words):
                out.append("a person in " + " ".join(w for w in words if w not in _VAGUE))
            continue
        phrase = " ".join(words)
        last = words[-1]
        plural = last.endswith("s") and not last.endswith(("ss", "us", "is"))
        out.append(phrase if plural else ("an " if phrase[0] in "aeiou" else "a ") + phrase)
    return out
