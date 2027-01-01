"""NOT_FOUND check: is there evidence for *every part* of the query at the
chosen answer?

Whole-sentence similarity cannot reject on its own. The scene words dominate
the embedding, so "a cyclist riding across the wooden floor of the gym" scores
a gym frame highly (0.131, higher than many genuine answers) although there is
no cyclist, while a genuine small detail (the camouflage backpack, −0.006)
scores very low. Absolute thresholds on the score, or on SigLIP's own
sigmoid probability, therefore reject real answers before they reject false
ones (NOTES, checkpoint 3). This module checks the parts instead, with two
*relative* tests that need no absolute calibration:

1. Agreement. Split the query into noun phrases (vidret/phrases.py). Each
   phrase's best match anywhere in the collection must not beat its best match
   in the answer's video by more than `gap_max`. "a cyclist" matches the
   parking-lot video (where a real cyclist is) better than the gym, so
   "cyclist in the gym" is rejected.
2. Colour. For a phrase that states one colour, swap in each other colour and
   score all variants on the views within ±`window_s` of the answer. The
   stated colour must not lose to another by more than `-colour_min`, as in
   "a yellow school bus" against the white coach.

Thresholds were chosen on a labelled calibration set as the strictest values
that keep every genuine calibration query FOUND, plus a margin (NOTES,
checkpoint 3; dev/thresholds.json).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .phrases import noun_phrases
from .query import parse

COLOURS = ["red", "pink", "orange", "yellow", "green", "blue", "purple", "brown",
           "black", "white", "grey", "silver", "beige"]
_COLOUR_ALIASES = {"gray": "grey"}


@dataclass
class Verdict:
    found: bool
    phrases: list[str] = field(default_factory=list)
    gaps: dict[str, float] = field(default_factory=dict)
    colour_margins: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


def colour_variants(phrase: str):
    """(stated colour, [phrase with each colour]) for a phrase naming exactly one
    colour, else None. "pink or red bench" is skipped: either colour is fine."""
    if " or " in phrase:
        return None
    words = [_COLOUR_ALIASES.get(w, w) for w in phrase.split()]
    stated = [w for w in words if w in COLOURS]
    if len(stated) != 1:
        return None
    c0 = stated[0]
    return c0, [re.sub(rf"\b{c0}\b", c, " ".join(words)) for c in COLOURS]


def texts_needed(text: str) -> list[str]:
    """Every text verify() will embed for this query (for one batched call)."""
    main = parse(text).main
    phrases = noun_phrases(main) or [main]
    out = list(phrases)
    for ph in phrases:
        cv = colour_variants(ph)
        if cv:
            out += cv[1]
    return out


def verify(searcher, text: str, frame: int, gap_max: float = 0.06,
           colour_min: float = -0.049, window_s: float = 2.0) -> Verdict:
    idx = searcher.index
    video, t = idx.frames[frame]
    main = parse(text).main
    phrases = noun_phrases(main) or [main]
    v = Verdict(found=True, phrases=phrases)

    # 1. agreement: every phrase must be best matched in the answer's video
    vix = idx.video_frames[video]
    for ph, e in zip(phrases, searcher.encode(phrases)):
        fs = idx.frame_scores(e)
        gap = float(fs.max() - fs[vix].max())
        v.gaps[ph] = round(gap, 4)
        if gap > gap_max:
            v.found = False
            best_vid = idx.frames[int(np.argmax(fs))][0]
            v.reasons.append(f"'{ph}' matches {best_vid} better than {video} by {gap:.3f}")

    # 2. colour: a stated colour must not clearly lose to another colour
    near = [i for i in vix if abs(idx.frames[i][1] - t) <= window_s]
    rows = np.where(np.isin(idx.row_frame, near))[0]
    for ph in phrases:
        cv = colour_variants(ph)
        if cv is None:
            continue
        c0, variants = cv
        sc = (idx.emb[rows] @ searcher.encode(variants).T).max(axis=0)
        own = sc[COLOURS.index(c0)]
        others = np.delete(sc, COLOURS.index(c0))
        margin = float(own - others.max())
        v.colour_margins[ph] = round(margin, 4)
        if margin < colour_min:
            v.found = False
            rival = [c for c in COLOURS if c != c0][int(np.argmax(others))]
            v.reasons.append(f"'{ph}': '{rival}' fits better than '{c0}' by {-margin:.3f}")
    return v
