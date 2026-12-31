#!/usr/bin/env python3
"""Score answers.json against the development hand labels (dev only).

  python tools/score_answers.py results/answers.json [more answers files ...]

Lenient = top-1 frame inside a labelled window of the right video.
Strict  = inside the tighter 'strict' window when one is given.
"""
import json
import sys
from pathlib import Path

LABELS = Path(__file__).resolve().parents[1] / "dev" / "labels.json"


def inside(wins, t):
    return any(a <= t <= b for a, b in wins)


def score(answers, labels):
    rows = []
    for a in answers:
        lb = labels.get(a["id"])
        if lb is None:
            continue
        ok_v = a.get("video_id") == lb["video_id"]
        len_ok = ok_v and inside(lb["windows"], a["time_s"])
        str_ok = ok_v and inside(lb.get("strict", lb["windows"]), a["time_s"])
        rows.append((a["id"], a.get("video_id"), a.get("time_s"), a.get("score"), len_ok, str_ok))
    return rows


def main():
    labels = json.loads(LABELS.read_text())
    for f in sys.argv[1:]:
        rows = score(json.loads(Path(f).read_text()), labels)
        print(f"== {f}")
        for r in rows:
            print(f"  {r[0]}  {r[1]} @ {r[2]:>5}  s={r[3]:+.4f}  lenient={'Y' if r[4] else 'n'}  strict={'Y' if r[5] else 'n'}")
        print(f"  lenient {sum(r[4] for r in rows)}/{len(rows)}   strict {sum(r[5] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
