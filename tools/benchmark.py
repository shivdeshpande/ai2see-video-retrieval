#!/usr/bin/env python3
"""Timing protocol for checkpoint 4 (same device, same query list, same inputs).

  python tools/benchmark.py --videos videos --queries queries.json \
      --out results/cp4/benchmark.json --builds 2 --cold 3 --passes 3

For each configuration (baseline vs final):
  index   build the index in a fresh process (--builds times): wall time,
          indexing time, encoded/reused views, frames, on-disk size, peak RSS
  cold    fresh process: interpreter start -> imports -> model + index load ->
          first query answered (verification included); --cold runs
  warm    one process: one warm-up pass over all queries, then --passes timed
          passes; every query timed on its own, GPU synchronised before the
          clock is read; median / p95 / mean / max

Caching (disclosed): no embeddings are cached between queries. Within one query
all its texts are encoded in one batch (final) or separately (baseline). Model
weights come from the local Hugging Face cache, and the index files and the
model are in the OS page cache after the first run. Each fresh process starts
with empty GPU kernel caches.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

CONFIGS = {
    # checkpoint-3 behaviour: every view encoded, texts encoded call by call
    "baseline": {"reuse": "none", "batch_text": False},
    # checkpoint 4: strict change-gated reuse + one text batch per query
    "final": {"reuse": "strict", "batch_text": True},
}

COLD_SNIPPET = r"""
import time; t0 = time.perf_counter()
import json, sys
sys.path.insert(0, {root!r})
from pathlib import Path
from vidret.searcher import Searcher
q = json.load(open({queries!r}))[0]
s = Searcher(Path({index!r}), reject=True,
             reject_params={{"gap_max": 0.06, "colour_min": -0.049}}, batch_text={batch})
t_loaded = time.perf_counter()
a = s.search_one(q["id"], q["text"]); s.enc.sync()
t_done = time.perf_counter()
print(json.dumps({{"imports_and_load_s": t_loaded - t0, "first_query_s": t_done - t_loaded,
                   "in_process_total_s": t_done - t0}}))
"""


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def build(videos, out, reuse):
    cmd = ["/usr/bin/time", "-l", PY, str(ROOT / "main.py"), "index", "--videos", videos,
           "--out", str(out), "--reuse", reuse]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    wall = time.perf_counter() - t0
    if r.returncode != 0:
        raise SystemExit(r.stderr[-2000:])
    rss = next((int(line.split()[0]) for line in r.stderr.splitlines()
                if "maximum resident set size" in line), None)
    man = json.loads((Path(out) / "manifest.json").read_text())
    size = sum(f.stat().st_size for f in Path(out).iterdir() if f.is_file())
    return {"wall_s": round(wall, 2), "indexing_time_s": man["stats"]["indexing_time_s"],
            "encode_s": man["stats"]["encode_s"], "decode_and_views_s": man["stats"]["decode_and_views_s"],
            "model_load_s": man["stats"]["model_load_s"], "frames": man["stats"]["frames_processed"],
            "embeddings": man["stats"]["embeddings"], "encoded_views": man["reuse"]["encoded_views"],
            "reused_views": man["reuse"]["reused_views"], "disk_bytes_total": size,
            "peak_rss_gb": round(rss / 1e9, 3) if rss else None, "device": man["device"]}


def cold(index, queries, batch):
    code = COLD_SNIPPET.format(root=str(ROOT), queries=str(queries), index=str(index), batch=batch)
    t0 = time.perf_counter()
    r = subprocess.run([PY, "-c", code], capture_output=True, text=True, cwd=ROOT)
    wall = time.perf_counter() - t0
    if r.returncode != 0:
        raise SystemExit(r.stderr[-2000:])
    inner = json.loads(r.stdout.strip().splitlines()[-1])
    return {"wall_s": round(wall, 3), **{k: round(v, 3) for k, v in inner.items()}}


def warm(index, queries, batch, passes):
    sys.path.insert(0, str(ROOT))
    from vidret.searcher import Searcher
    qs = json.loads(Path(queries).read_text())
    s = Searcher(Path(index), reject=True,
                 reject_params={"gap_max": 0.06, "colour_min": -0.049}, batch_text=batch)
    for q in qs:                        # warm-up pass (not timed)
        s.search_one(q["id"], q["text"])
    s.enc.sync()
    times, calls0 = [], s.text_calls
    answers = None
    for _ in range(passes):
        cur = []
        for q in qs:
            t0 = time.perf_counter()
            a = s.search_one(q["id"], q["text"])
            s.enc.sync()                # GPU synchronised before reading the clock
            times.append(time.perf_counter() - t0)
            cur.append(a)
        answers = answers or cur
        assert cur == answers, "answers changed between passes"
    ms = [1000 * t for t in times]
    return {"queries": len(qs), "passes": passes, "timed_queries": len(ms),
            "median_ms": round(statistics.median(ms), 2), "p95_ms": round(pct(ms, 95), 2),
            "mean_ms": round(statistics.mean(ms), 2), "max_ms": round(max(ms), 2),
            "text_encoder_calls_per_pass": (s.text_calls - calls0) / passes,
            "device": s.enc.device}, answers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--queries", default="queries.json")
    ap.add_argument("--work", default="/tmp/vidret_bench")
    ap.add_argument("--builds", type=int, default=2)
    ap.add_argument("--cold", type=int, default=3)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--out", default="results/cp4/benchmark.json")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    report = {"protocol": __doc__.strip().splitlines()[2:], "configs": CONFIGS}
    for name, cfg in CONFIGS.items():
        print(f"== {name} {cfg}", flush=True)
        idx = work / f"index_{name}"
        builds = [build(a.videos, idx, cfg["reuse"]) for _ in range(a.builds)]
        print("   builds:", [b["indexing_time_s"] for b in builds], flush=True)
        colds = [cold(idx, a.queries, cfg["batch_text"]) for _ in range(a.cold)]
        print("   cold wall:", [c["wall_s"] for c in colds], flush=True)
        w, answers = warm(idx, a.queries, cfg["batch_text"], a.passes)
        print(f"   warm median {w['median_ms']} ms, p95 {w['p95_ms']} ms", flush=True)
        report[name] = {
            "index": {"runs": builds,
                      "indexing_time_s_median": statistics.median(b["indexing_time_s"] for b in builds),
                      "build_wall_s_median": statistics.median(b["wall_s"] for b in builds),
                      "frames": builds[0]["frames"], "embeddings": builds[0]["embeddings"],
                      "encoded_views": builds[0]["encoded_views"], "reused_views": builds[0]["reused_views"],
                      "disk_bytes_total": builds[0]["disk_bytes_total"],
                      "peak_rss_gb": max(b["peak_rss_gb"] or 0 for b in builds)},
            "cold_start": {"runs": colds, "wall_s_median": statistics.median(c["wall_s"] for c in colds)},
            "warm": w,
        }
        (work / f"answers_{name}.json").write_text(json.dumps(answers, indent=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
