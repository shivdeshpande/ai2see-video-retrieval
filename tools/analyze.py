#!/usr/bin/env python3
"""Stricter comparison of saved experiment indexes (development only).

For each model index in dev/idx and each view set, with the temporal parser on:
  strict_hits   top-1 inside the *strict* window from dev/labels.json
                (falls back to the lenient window when none is given)
  loc_margin    mean over localised queries (window shorter than the video) of
                best in-window score minus best out-of-window score *within the
                same video*: how sharply the right moment beats the rest of
                its own clip
  vid_margin    mean over all queries of best score in the right video minus
                best score in any other video

  python tools/analyze.py --work dev/idx --out results/analysis.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidret.searcher import PROMPT_SETS, Index, Searcher  # noqa: E402

VIEW_SETS = {"center": ["center"], "pad": ["pad"],
             "tiles": ["tile0", "tile1", "tile2"],
             "pad+tiles": ["pad", "tile0", "tile1", "tile2"]}


def inside(wins, t):
    return any(a <= t <= b for a, b in wins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="dev/idx")
    ap.add_argument("--queries", default="queries.json")
    ap.add_argument("--labels", default="dev/labels.json")
    ap.add_argument("--out", default="results/analysis.json")
    a = ap.parse_args()
    queries = json.loads(Path(a.queries).read_text())
    labels = json.loads(Path(a.labels).read_text())
    rows = []
    for idx in sorted(Path(a.work).iterdir()):
        if not (idx / "manifest.json").exists():
            continue
        base = Searcher(idx)
        key = f"{base.index.manifest['model']['name']}:{base.index.manifest['model']['pretrained']}"
        for vs, views in VIEW_SETS.items():
            for prompts in ("plain", "ensemble"):
                s = copy.copy(base)
                s.index, s.prompts = Index(idx, views), PROMPT_SETS[prompts]
                frames = s.index.frames
                strict, loc, vid, detail = 0, [], [], {}
                for q in queries:
                    lb = labels[q["id"]]
                    wins = lb.get("strict", lb["windows"])
                    ans = s.search_one(q["id"], q["text"])
                    ok = ans["video_id"] == lb["video_id"] and inside(wins, ans["time_s"])
                    strict += ok
                    raw, rk = s.rank(q["text"])
                    rk = np.where(np.isfinite(rk), raw, -np.inf)  # respect the constraint
                    same = np.array([v == lb["video_id"] for v, _ in frames])
                    inw = np.array([v == lb["video_id"] and inside(wins, t) for v, t in frames])
                    vid.append(float(raw[same].max() - raw[~same].max()))
                    if (same & ~inw).any():
                        o = rk[same & ~inw]
                        o = o[np.isfinite(o)]
                        loc.append(float(rk[inw].max() - (o.max() if len(o) else raw[same & ~inw].min())))
                    detail[q["id"]] = {"t": ans["time_s"], "v": ans["video_id"], "ok": bool(ok)}
                row = {"model": key, "views": vs, "prompts": prompts,
                       "strict_hits": strict, "loc_margin": round(float(np.mean(loc)), 4),
                       "vid_margin": round(float(np.mean(vid)), 4), "answers": detail}
                rows.append(row)
                print(f"{key:34s} {vs:9s} {prompts:8s} strict={strict}/5 "
                      f"loc={row['loc_margin']:+.4f} vid={row['vid_margin']:+.4f} "
                      + " ".join(f"{k}:{d['v']}@{d['t']}{'' if d['ok'] else '✗'}"
                                 for k, d in detail.items()), flush=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
