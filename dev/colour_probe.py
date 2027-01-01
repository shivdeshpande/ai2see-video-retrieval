"""Dev: colour check. For each phrase that states a colour, swap in every other
colour and compare on the views near the answer. margin = stated - best other."""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from vidret.searcher import Searcher
from vidret.query import parse
from vidret.phrases import noun_phrases
COL = ["red", "pink", "orange", "yellow", "green", "blue", "purple", "brown", "black", "white", "grey", "silver", "beige"]
W = 2.0
s = Searcher(Path("index"))
cal = json.load(open("dev/calibration_queries.json")); off = json.load(open("queries.json")); lab = json.load(open("dev/labels.json"))
res = []
for set_, qs in (("cal", cal), ("official", off)):
    for q in qs:
        raw, rk = s.rank(q["text"]); sc = np.where(np.isfinite(rk), raw, -np.inf); b = int(np.argmax(sc))
        v, t = s.index.frames[b]
        near = [i for i in s.index.video_frames[v] if abs(s.index.frames[i][1] - t) <= W]
        rows = np.where(np.isin(s.index.row_frame, near))[0]
        worst = None; det = []
        for ph in noun_phrases(parse(q["text"]).main):
            words = ph.split()
            stated = [w for w in words if w in COL]
            if not stated or " or " in ph:
                continue
            c0 = stated[0]
            variants = [re.sub(rf"\b{c0}\b", c, ph) for c in COL]
            E = s.enc.encode_texts(variants)
            sc_v = (s.index.emb[rows] @ E.T).max(0)   # best view per colour
            own = sc_v[COL.index(c0)]; other = np.delete(sc_v, COL.index(c0)).max()
            best_c = COL[int(np.argmax(sc_v))]
            m = float(own - other); det.append(f"{ph}: best={best_c} m={m:+.4f}")
            worst = m if worst is None else min(worst, m)
        present = q["present"] if set_ == "cal" else not lab[q["id"]].get("absent", False)
        res.append(dict(set=set_, id=q["id"], present=present, colour_margin=worst))
        if det:
            print(f"{set_:8s} {q['id']} {'PRESENT' if present else 'absent '} worst={worst:+.4f}  " + " | ".join(det))
json.dump(res, open("dev/colour_signals.json", "w"), indent=1)
