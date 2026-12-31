"""Dev: try ways of combining scene-level views (pad, tiles) with close-up grid
views, reusing one all-views index. Scores against dev/labels.json."""
import copy, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from vidret.searcher import Index, Searcher
from vidret.views import view_group
LAB = json.load(open("dev/labels.json"))
def ins(w, t): return any(a <= t <= b for a, b in w)
idx = Path(sys.argv[1]); grid = sys.argv[2] if len(sys.argv) > 2 else "grid540"
base = Searcher(idx)
qs = json.load(open("queries.json"))
full = Index(idx, ["pad", "tiles", grid])
groups = np.array([view_group(it["view"]) for it in full.items])
is_ctx = np.isin(groups, ["pad", "tiles"])
def make_scorer(kind, w):
    def frame_scores(q):
        row = full.emb @ q
        g = np.full(len(full.frames), -np.inf, np.float32); l = g.copy()
        np.maximum.at(g, full.row_frame[is_ctx], row[is_ctx])
        np.maximum.at(l, full.row_frame[~is_ctx], row[~is_ctx])
        if kind == "max": return np.maximum(g, l)
        if kind == "mix": return (1 - w) * g + w * l
        if kind == "bonus": return g + w * np.maximum(l - g, 0)
    return frame_scores
for kind, w in [("max", 0), ("mix", .3), ("mix", .5), ("mix", .7), ("bonus", .3), ("bonus", .5), ("bonus", .7)]:
    s = copy.copy(base); s.index = copy.copy(full); s.index.frame_scores = make_scorer(kind, w)
    L = S = 0; marks = []
    for q in qs:
        a = s.search_one(q["id"], q["text"]); lb = LAB[q["id"]]
        lo = a["video_id"] == lb["video_id"] and ins(lb["windows"], a["time_s"])
        st = a["video_id"] == lb["video_id"] and ins(lb.get("strict", lb["windows"]), a["time_s"])
        L += lo; S += st; marks.append(f"{q['id'][1:]}:{'Y' if st else ('~' if lo else '✗')}")
    print(f"{grid} {kind:5s} w={w:.1f}  lenient {L}/13 strict {S}/13  " + " ".join(marks))
