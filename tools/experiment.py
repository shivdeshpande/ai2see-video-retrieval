#!/usr/bin/env python3
"""Compare models, frame views, prompt sets and temporal smoothing against the
hand labels in dev/labels.json (development only).

Each model is indexed once with every view stored ("all"); view subsets are
then scored by masking rows, so one indexing pass serves every view variant.

Metrics per configuration:
  hits     top-1 answer falls inside a labelled window (video and time)
  margin   best in-window frame score minus best out-of-window frame score,
           averaged over queries. >0 means the right moment wins; it moves
           continuously, so it separates configs that tie on hits.

  python tools/experiment.py --videos videos --queries queries.json \
      --labels dev/labels.json --work dev/idx --out results/experiments.json
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidret.indexer import build_index  # noqa: E402
from vidret.searcher import PROMPT_SETS, Index, Searcher  # noqa: E402

MODELS = [
    ("ViT-B-32", "openai"),
    ("ViT-L-14", "openai"),
    ("ViT-B-16-SigLIP", "webli"),
    ("ViT-SO400M-14-SigLIP-384", "webli"),
]
VIEW_SETS = {
    "center": ["center"],
    "pad": ["pad"],
    "tiles": ["tile0", "tile1", "tile2"],
    "pad+tiles": ["pad", "tile0", "tile1", "tile2"],
}


def in_window(lbl, vid, t):
    return vid == lbl["video_id"] and any(a <= t <= b for a, b in lbl["windows"])


def evaluate(s: Searcher, queries, labels):
    hits, margins, per_q = 0, [], {}
    frames = s.index.frames
    for q in queries:
        lbl = labels[q["id"]]
        ans = s.search_one(q["id"], q["text"])
        raw, _ = s.rank(q["text"])
        mask = np.array([in_window(lbl, v, t) for v, t in frames])
        m = float(raw[mask].max() - raw[~mask].max()) if (~mask).any() else 0.0
        ok = in_window(lbl, ans["video_id"], ans["time_s"])
        hits += ok
        margins.append(m)
        per_q[q["id"]] = {"video_id": ans["video_id"], "time_s": ans["time_s"],
                          "score": ans["score"], "hit": bool(ok), "margin": round(m, 4)}
    return hits, float(np.mean(margins)), per_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--queries", default="queries.json")
    ap.add_argument("--labels", default="dev/labels.json")
    ap.add_argument("--work", default="dev/idx")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--models", nargs="*", help="name:pretrained (default: built-in list)")
    ap.add_argument("--out", default="results/experiments.json")
    a = ap.parse_args()
    queries = json.loads(Path(a.queries).read_text())
    labels = json.loads(Path(a.labels).read_text())
    models = [tuple(m.split(":")) for m in a.models] if a.models else MODELS

    out_path = Path(a.out)
    results = json.loads(out_path.read_text()) if out_path.exists() else {"runs": [], "index": {}}
    for name, pre in models:
        key = f"{name}:{pre}"
        idx = Path(a.work) / f"{name}_{pre}_fps{a.fps:g}"
        if not (idx / "manifest.json").exists():
            print(f"[index] {key}", file=sys.stderr, flush=True)
            try:
                build_index(Path(a.videos), idx, name, pre, a.fps, "all", 32, "auto")
            except Exception as e:  # keep going with the other models
                print(f"[skip] {key}: {e!r}", file=sys.stderr, flush=True)
                continue
        man = json.loads((idx / "manifest.json").read_text())
        results["index"][key] = man["stats"] | {"device": man["device"]}
        results["runs"] = [r for r in results["runs"] if r["model"] != key]
        base = Searcher(idx)  # loads the model once per model
        indexes = {vs: Index(idx, v) for vs, v in VIEW_SETS.items()}
        for vs, prompts, smooth, temporal in itertools.product(
                VIEW_SETS, ["plain", "ensemble"], [0, 2], [False, True]):
            s = copy.copy(base)
            s.index, s.prompts, s.smooth = indexes[vs], PROMPT_SETS[prompts], smooth
            s.temporal = temporal
            t0 = time.perf_counter()
            hits, margin, per_q = evaluate(s, queries, labels)
            ms = 1000 * (time.perf_counter() - t0) / len(queries) / 2
            row = {"model": key, "views": vs, "prompts": prompts, "smooth": smooth,
                   "temporal": temporal,
                   "hits": hits, "mean_margin": round(margin, 4),
                   "ms_per_query": round(ms, 1), "per_query": per_q}
            results["runs"].append(row)
            print(f"{key:34s} {vs:9s} {prompts:8s} sm={smooth} tmp={int(temporal)} hits={hits}/5 "
                  f"margin={margin:+.4f}  " +
                  " ".join(f"{k}:{'Y' if v['hit'] else 'n'}" for k, v in per_q.items()),
                  flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
