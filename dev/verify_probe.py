"""Dev: relative NOT_FOUND signals per query (calibration + official).
gap = max over phrases of (best score of the phrase in ANY video - best in the answer video)
ev  = min over phrases of (max over views within +-W s of the answer of cos(phrase) - cos(null))"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from vidret.searcher import Searcher
from vidret.query import parse
from vidret.phrases import noun_phrases
W = 2.0
NULL = ["a photo", "an image", "a picture of something", "a scene", "a surveillance camera image"]
s = Searcher(Path("index"))
null = s.enc.encode_texts(NULL).mean(0); null /= np.linalg.norm(null)
null_row = s.index.emb @ null
cal = json.load(open("dev/calibration_queries.json")); off = json.load(open("queries.json")); lab = json.load(open("dev/labels.json"))
out = []
for set_, qs in (("cal", cal), ("official", off)):
    for q in qs:
        raw, rk = s.rank(q["text"]); sc = np.where(np.isfinite(rk), raw, -np.inf); b = int(np.argmax(sc))
        v, t = s.index.frames[b]
        nps = noun_phrases(parse(q["text"]).main) or [parse(q["text"]).main]
        vix = s.index.video_frames[v]
        near = [i for i in vix if abs(s.index.frames[i][1] - t) <= W]
        rows_near = np.where(np.isin(s.index.row_frame, near))[0]
        gaps, evs = [], []
        for ph in nps:
            e = s.enc.encode_texts([ph])[0]
            fs = s.index.frame_scores(e)
            gaps.append(float(fs.max() - fs[vix].max()))
            row = s.index.emb[rows_near] @ e
            evs.append(float((row - null_row[rows_near]).max()))
        present = q["present"] if set_ == "cal" else not lab[q["id"]].get("absent", False)
        out.append(dict(set=set_, id=q["id"], present=present, gap=max(gaps), ev=min(evs), phrases=nps,
                        gaps=gaps, evs=evs, video=v, t=t, score=float(sc[b])))
        print(f"{set_:8s} {q['id']} {'PRESENT' if present else 'absent '} gap={max(gaps):.3f} ev={min(evs):+.3f}  " +
              " | ".join(f"{p}: g{g:.3f} e{e_:+.3f}" for p, g, e_ in zip(nps, gaps, evs)))
json.dump(out, open("dev/verify_signals.json", "w"), indent=1)
