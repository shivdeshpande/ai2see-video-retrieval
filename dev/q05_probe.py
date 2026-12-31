"""Q05 diagnosis: which part of the query text drives the ranking?"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, ".")
from vidret.searcher import Searcher, Index
idx = Path(sys.argv[1]); views = sys.argv[2].split(",")
s = Searcher(idx, views=views, temporal=False)  # embed the raw text
variants = {
  "full": "Show a pedestrian walking left across the foreground after the bus and bicycle are gone.",
  "no_clause": "a pedestrian walking left across the foreground",
  "clause_only": "the bus and bicycle",
  "pedestrian": "a pedestrian",
}
fr = s.index.frames
v2 = [i for i,(v,t) in enumerate(fr) if v=="V2"]
for name, text in variants.items():
    raw,_ = s.rank(text)
    b = int(np.argmax(raw)); top3 = np.argsort(raw)[::-1][:3]
    # per-segment max inside V2
    seg = lambda a,b_: max(raw[i] for i in v2 if a<=fr[i][1]<=b_)
    print(f"{name:12s} top1={fr[b]} s={raw[b]:.3f} top3={[fr[i] for i in top3]} | V2 max: bus14-21={seg(14,21):.3f} bike29-38={seg(29,38.5):.3f} walk47-60={seg(47,60):.3f}")
