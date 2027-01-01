"""Dev prototype: verify each noun phrase of a query separately (weakest link)."""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from vidret.searcher import Searcher, clean_query
from vidret.query import parse
PREP = r"in|on|at|near|beside|behind|across|through|past|to|toward|towards|of|with|from|between|under|over|along|into|onto|by|next|around|inside|outside|against|up|down"
CONJ = r"and|or|as|while|after|before|once|then|that|who|which|where"
VERB = r"is|are|was|were|be|being|has|have|sits?|stands?|walks?|rides?|drives?|reaches?|bends?|holds?|wears?|carries?|gets?|passes?|rests?|lies?|looks?|shows?|goes|moves?|parked|seated|set|lined"
ING_NOUNS = {"building", "clothing", "ceiling", "railing", "awning", "painting", "parking", "morning", "evening", "ring", "string", "thing", "something", "nothing", "everything", "king", "wing", "ping", "spring", "lighting"}
STOP = {"a", "an", "the", "some", "several", "someone", "somebody", "person", "people", "one", "two", "three", "entire", "block", "edge", "side", "area", "left", "right", "front", "back", "middle", "foreground", "background", "top", "bottom", "rows", "row"}
def phrases(text):
    q = clean_query(text).lower()
    q = re.sub(r"[^a-z0-9\- ]", " ", q)
    toks = q.split(); segs, cur = [], []
    for w in toks:
        brk = re.fullmatch(f"(?:{PREP}|{CONJ}|{VERB})", w) or (w.endswith("ing") and w not in ING_NOUNS)
        if brk:
            if cur: segs.append(cur); cur = []
        else:
            cur.append(w)
    if cur: segs.append(cur)
    out = []
    for s in segs:
        if all(w in STOP for w in s): continue
        words = [w for w in s if w not in ("a", "an", "the", "some")]
        out.append("a " + " ".join(words) if words else None)
    return [o for o in out if o]
if __name__ == "__main__":
    s = Searcher(Path("index")); m = s.enc.model
    scale = float(m.logit_scale.exp().detach()); bias = float(m.logit_bias.detach())
    sig = lambda x: 1 / (1 + np.exp(-(scale * x + bias)))
    cal = json.load(open("dev/calibration_queries.json")); off = json.load(open("queries.json")); lab = json.load(open("dev/labels.json"))
    for set_, qs in (("cal", cal), ("official", off)):
        for q in qs:
            raw, rk = s.rank(q["text"]); sc = np.where(np.isfinite(rk), raw, -np.inf); b = int(np.argmax(sc))
            v = s.index.frames[b][0]
            nps = phrases(parse(q["text"]).main)
            rows_f = np.where(s.index.row_frame == b)[0]           # views of the chosen frame
            rows_v = np.where(np.isin(s.index.row_frame, s.index.video_frames[v]))[0]  # all views of its video
            E = s.enc.encode_texts(nps)
            p_f = [float(sig((s.index.emb[rows_f] @ e).max())) for e in E]
            p_v = [float(sig((s.index.emb[rows_v] @ e).max())) for e in E]
            present = q["present"] if set_ == "cal" else not lab[q["id"]].get("absent", False)
            print(f"{set_:8s} {q['id']} {'PRESENT' if present else 'absent '} minP_frame={min(p_f):.3f} minP_video={min(p_v):.3f}  " +
                  " | ".join(f"{n}:{pf:.2f}/{pv:.2f}" for n, pf, pv in zip(nps, p_f, p_v)))
