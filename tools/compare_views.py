#!/usr/bin/env python3
"""Compare view/model variants on the same queries (development tool).

Each variant is NAME=INDEX_DIR[:group,group,...]. Groups select a subset of
the views stored in the index (see vidret/views.py), so one index built with
--views all serves several variants.

Prints lenient/strict hits against dev/labels.json, writes each variant's
answers, and with --sheet draws the top-k ranked evidence frames of the
first two variants side by side for every query (before | after).

  python tools/compare_views.py --queries queries.json \
      base=dev/idx2/B16_all:pad,tiles grid540=dev/idx2/B16_all:pad,tiles,grid540 \
      --out-dir results/cp2/variants --sheet results/cp2/before_after_top3.jpg
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vidret.sampling import frame_at  # noqa: E402
from vidret.searcher import Index, Searcher  # noqa: E402

LABELS = json.loads((ROOT / "dev" / "labels.json").read_text())


def inside(w, t):
    return any(a <= t <= b for a, b in w)


def judge(qid, vid, t):
    lb = LABELS.get(qid)
    if not lb or vid != lb["video_id"]:
        return False, False
    return inside(lb["windows"], t), inside(lb.get("strict", lb["windows"]), t)


def topk(s: Searcher, text: str, k: int, gap: float = 3.0):
    raw, rk = s.rank(text)
    order = np.argsort(np.where(np.isfinite(rk), rk, -1e9))[::-1]
    out = []
    for i in order:
        v, t = s.index.frames[i]
        if all(v != pv or abs(t - pt) >= gap for pv, pt, _ in out):
            out.append((v, t, float(raw[i])))
        if len(out) == k:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--queries", default="queries.json")
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--out-dir")
    ap.add_argument("--sheet")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    queries = json.loads(Path(a.queries).read_text())

    loaded: dict[str, Searcher] = {}
    searchers = {}
    for spec in a.variants:
        name, rest = spec.split("=", 1)
        idx, _, groups = rest.partition(":")
        groups = groups.split(",") if groups else None
        if idx not in loaded:
            loaded[idx] = Searcher(Path(idx))
        s = copy.copy(loaded[idx])
        s.index = Index(Path(idx), groups)
        searchers[name] = s

    results = {}
    for name, s in searchers.items():
        answers = [s.search_one(q["id"], q["text"]) for q in queries]
        marks = [judge(x["id"], x["video_id"], x["time_s"]) for x in answers]
        results[name] = answers
        nv = len({it["view"] for it in s.index.items})
        print(f"{name:14s} views/frame={nv:2d}  lenient {sum(m[0] for m in marks)}/{len(marks)}"
              f"  strict {sum(m[1] for m in marks)}/{len(marks)}   "
              + " ".join(f"{x['id']}:{x['video_id']}@{x['time_s']}{'' if m[1] else ('~' if m[0] else '✗')}"
                         for x, m in zip(answers, marks)))
        if a.out_dir:
            Path(a.out_dir).mkdir(parents=True, exist_ok=True)
            (Path(a.out_dir) / f"{name}.json").write_text(json.dumps(answers, indent=2))

    if a.sheet:
        names = list(searchers)[:2]
        font = ImageFont.load_default(size=15)
        fontb = ImageFont.load_default(size=17)
        tw, th = 300, 169
        k = a.k
        W = 230 + 2 * k * (tw + 4) + 20
        rows = []
        for q in queries:
            row = Image.new("RGB", (W, th + 26), "white")
            d = ImageDraw.Draw(row)
            d.text((6, 4), q["id"], fill="black", font=fontb)
            words, line, y = q["text"].split(), "", 26
            for w_ in words:
                if len(line) + len(w_) > 26:
                    d.text((6, y), line, fill=(60, 60, 60), font=font); y += 17; line = ""
                line += w_ + " "
            d.text((6, y), line, fill=(60, 60, 60), font=font)
            x = 230
            for side, n in enumerate(names):
                for rank, (v, t, sc) in enumerate(topk(searchers[n], q["text"], k)):
                    _, im = frame_at(Path(a.videos) / f"{v}.mp4", t)
                    im = im.resize((tw, th))
                    ok_len, ok_str = judge(q["id"], v, t)
                    col = (0, 150, 0) if ok_str else ((200, 140, 0) if ok_len else (200, 0, 0))
                    row.paste(im, (x, 22))
                    ImageDraw.Draw(row).rectangle((x, 22, x + tw - 1, 22 + th - 1), outline=col, width=4)
                    d.text((x + 2, 3), f"{n} #{rank + 1} {v}@{t:.1f}s {sc:+.3f}", fill=col, font=font)
                    x += tw + 4
                x += 20 if side == 0 else 0
            rows.append(row)
        sheet = Image.new("RGB", (W, sum(r.size[1] for r in rows) + 4 * len(rows)), (180, 180, 180))
        y = 0
        for r in rows:
            sheet.paste(r, (0, y)); y += r.size[1] + 4
        Path(a.sheet).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(a.sheet, quality=85)
        print("wrote", a.sheet, "(green = strict window, amber = lenient only, red = wrong)")


if __name__ == "__main__":
    main()
