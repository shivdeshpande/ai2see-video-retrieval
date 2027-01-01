#!/usr/bin/env python3
"""Score answers.json files against the development hand labels (dev only).

  python tools/score_answers.py results/cp2_baseline/answers.json results/answers.json

Every answer falls into one outcome:
  present query  + FOUND in the labelled window  -> correct      (strict: tighter window)
  present query  + FOUND elsewhere                -> wrong moment
  present query  + NOT_FOUND                      -> genuine lost
  absent query   + FOUND                          -> false match
  absent query   + NOT_FOUND                      -> correct rejection
"""
import json
import sys
from pathlib import Path

LABELS = Path(__file__).resolve().parents[1] / "dev" / "labels.json"


def inside(wins, t):
    return any(a <= t <= b for a, b in wins)


def outcome(a, lb):
    found = a.get("status") == "FOUND"
    if lb.get("absent"):
        return ("false match", False) if found else ("correct rejection", True)
    if not found:
        return ("genuine lost", False)
    if a.get("video_id") != lb["video_id"] or not inside(lb["windows"], a["time_s"]):
        return ("wrong moment", False)
    strict = inside(lb.get("strict", lb["windows"]), a["time_s"])
    return ("correct" if strict else "correct (lenient only)", True)


def score(answers, labels):
    return [(a["id"], a, *outcome(a, labels[a["id"]])) for a in answers if a["id"] in labels]


def main():
    labels = json.loads(LABELS.read_text())
    for f in sys.argv[1:]:
        rows = score(json.loads(Path(f).read_text()), labels)
        print(f"== {f}")
        for qid, a, name, ok in rows:
            where = f"{a['video_id']} @ {a['time_s']:>5}" if a.get("status") == "FOUND" else "NOT_FOUND    "
            print(f"  {qid}  {where}  {'Y' if ok else '✗'}  {name}")
        counts = {}
        for *_, name, ok in rows:
            counts[name] = counts.get(name, 0) + 1
        print(f"  right {sum(r[3] for r in rows)}/{len(rows)}   " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
