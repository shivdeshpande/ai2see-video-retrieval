"""Dev: candidate NOT_FOUND signals per query, for the calibration set and the
official queries. Prints a table and saves dev/rejection_features.json."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
from vidret.searcher import Searcher
s = Searcher(Path(sys.argv[1] if len(sys.argv) > 1 else "index"))
m = s.enc.model
scale = float(m.logit_scale.exp()); bias = float(m.logit_bias) if getattr(m, "logit_bias", None) is not None else 0.0
print(f"SigLIP logit scale {scale:.2f}, bias {bias:.2f} -> p=0.5 at cos {-bias/scale:.4f}")
sig = lambda x: 1 / (1 + np.exp(-(scale * x + bias)))
cal = json.load(open("dev/calibration_queries.json"))
lab = json.load(open("dev/labels.json"))
off = json.load(open("queries.json"))
rows = []
for set_, qs in (("cal", cal), ("official", off)):
    for q in qs:
        raw, rk = s.rank(q["text"])
        sc = np.where(np.isfinite(rk), raw, -np.inf)
        b = int(np.argmax(sc)); v, t = s.index.frames[b]
        fin = sc[np.isfinite(sc)]
        z = (sc[b] - np.median(fin)) / (fin.std() + 1e-9)
        per_v = {vv: float(sc[ix][np.isfinite(sc[ix])].max()) for vv, ix in s.index.video_frames.items() if np.isfinite(sc[ix]).any()}
        top = sorted(per_v.values(), reverse=True)
        gap = top[0] - top[1] if len(top) > 1 else 0.0
        # best single-view cosine of the chosen frame
        qv = s.embed_query(q["text"] if set_ == "cal" else __import__("vidret.query", fromlist=["parse"]).parse(q["text"]).main)
        rows_b = np.where(s.index.row_frame == b)[0]
        cos_best = float((s.index.emb[rows_b] @ qv).max())
        if set_ == "cal":
            present = q["present"]; right_vid = (v == q["video_id"]) if present else None
        else:
            lb = lab[q["id"]]; present = not lb.get("absent", False)
            right_vid = (v == lb["video_id"] and any(a <= t <= b_ for a, b_ in lb["windows"])) if present else None
        rows.append(dict(set=set_, id=q["id"], present=present, video=v, t=t, right=right_vid,
                         score=float(sc[b]), cos=cos_best, p=float(sig(cos_best)), z=float(z), gap=gap, text=q["text"]))
json.dump(rows, open("dev/rejection_features.json", "w"), indent=1)
for r in rows:
    tag = "PRESENT" if r["present"] else "absent "
    ok = "" if r["right"] is None else ("right" if r["right"] else "WRONG")
    print(f"{r['set']:8s} {r['id']:4s} {tag} {r['video']}@{r['t']:5.1f} {ok:5s} score={r['score']:+.3f} p={r['p']:.4f} z={r['z']:5.2f} gap={r['gap']:+.3f}  {r['text'][:60]}")
