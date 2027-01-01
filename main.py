#!/usr/bin/env python3
"""Semantic video retrieval.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vidret.views import VIEW_MODES

# Defaults chosen from the experiments in NOTES.md.
DEFAULT_MODEL = "ViT-B-16-SigLIP"
DEFAULT_PRETRAINED = "webli"
DEFAULT_FPS = 2.0
DEFAULT_VIEWS = "pad+tiles+grid640"
DEFAULT_PROMPTS = "plain"
DEFAULT_SMOOTH = 0
DEFAULT_LOCAL_WEIGHT = 0.5
DEFAULT_REUSE = "strict"  # checkpoint 4: see NOTES
# NOT_FOUND thresholds (checkpoint 3): strictest values that keep every genuine
# calibration query FOUND, plus a margin. See NOTES / dev/thresholds.json.
DEFAULT_REJECT_GAP = 0.06
DEFAULT_REJECT_COLOUR = -0.049


def cmd_index(a):
    from vidret.indexer import build_index
    m = build_index(Path(a.videos), Path(a.out), a.model, a.pretrained,
                    a.fps, a.views, a.batch_size, a.device, reuse=a.reuse)
    print(json.dumps({"device": m["device"], **m["stats"], **m["reuse"]}, indent=2), file=sys.stderr)


def cmd_search(a):
    from vidret.searcher import Searcher
    queries = json.loads(Path(a.queries).read_text())
    s = Searcher(Path(a.index), a.device, a.prompts, a.smooth,
                 temporal=not a.no_temporal, local_weight=a.local_weight,
                 reject=not a.no_reject,
                 reject_params={"gap_max": a.reject_gap, "colour_min": a.reject_colour},
                 batch_text=not a.no_batch_text)
    answers, stats = s.search(queries, measure=bool(a.report))
    if a.explain:
        Path(a.explain).parent.mkdir(parents=True, exist_ok=True)
        Path(a.explain).write_text(json.dumps(
            {qid: {"found": v.found, "reasons": v.reasons, "phrases": v.phrases,
                   "gaps": v.gaps, "colour_margins": v.colour_margins}
             for qid, v in s.verdicts.items()}, indent=2))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(answers, indent=2))
    print(json.dumps(stats, indent=2), file=sys.stderr)
    if a.report:
        Path(a.report).write_text(json.dumps(stats, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="sample, embed and save every video once")
    pi.add_argument("--videos", required=True)
    pi.add_argument("--out", required=True)
    pi.add_argument("--model", default=DEFAULT_MODEL)
    pi.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    pi.add_argument("--fps", type=float, default=DEFAULT_FPS)
    pi.add_argument("--views", default=DEFAULT_VIEWS, choices=list(VIEW_MODES))
    pi.add_argument("--batch-size", type=int, default=32)
    pi.add_argument("--reuse", default=DEFAULT_REUSE, choices=["strict", "mean2", "none"],
                    help="skip re-encoding crops that have not changed since their last encode")
    pi.add_argument("--device", default="auto")
    pi.set_defaults(func=cmd_index)

    ps = sub.add_parser("search", help="answer queries from a saved index")
    ps.add_argument("--index", required=True)
    ps.add_argument("--queries", required=True)
    ps.add_argument("--out", required=True)
    ps.add_argument("--prompts", default=DEFAULT_PROMPTS, choices=["plain", "ensemble"])
    ps.add_argument("--smooth", type=int, default=DEFAULT_SMOOTH,
                    help="temporal smoothing half-window, in sampled frames")
    ps.add_argument("--no-temporal", action="store_true",
                    help="embed the whole query; ignore before/after clauses")
    ps.add_argument("--local-weight", type=float, default=DEFAULT_LOCAL_WEIGHT,
                    help="weight of close-up grid evidence on top of the scene score "
                         "(0 = ignore grid views, 1 = plain max over all views)")
    ps.add_argument("--no-reject", action="store_true",
                    help="always answer FOUND (checkpoint-2 behaviour)")
    ps.add_argument("--reject-gap", type=float, default=DEFAULT_REJECT_GAP,
                    help="NOT_FOUND if a query phrase fits another video better by more than this")
    ps.add_argument("--reject-colour", type=float, default=DEFAULT_REJECT_COLOUR,
                    help="NOT_FOUND if a stated colour loses to another colour by more than -this")
    ps.add_argument("--explain", help="optional path: per-query NOT_FOUND evidence as JSON")
    ps.add_argument("--no-batch-text", action="store_true",
                    help="encode texts in separate calls (checkpoint-3 behaviour; for benchmarking)")
    ps.add_argument("--device", default="auto")
    ps.add_argument("--report", help="optional path for latency stats JSON")
    ps.set_defaults(func=cmd_search)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
