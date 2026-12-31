#!/usr/bin/env python3
"""Contact sheet: re-decode the chosen frame for every answer straight from the
MP4 (by timestamp, not from the index) and label it with query ID, video,
time and score. Re-decoding checks that reported timestamps really point at the
frame that was scored.

  python tools/contact_sheet.py --videos videos --queries queries.json \
      --answers results/answers.json --out results/contact_sheet.jpg

With --topk N it instead draws the N best distinct moments per query from an
index (a debugging view: what else did the model like?).
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidret.sampling import frame_at  # noqa: E402

TILE_W = 480
FONT = ImageFont.load_default(size=15)
FONT_B = ImageFont.load_default(size=18)


def tile(img: Image.Image, header: str, body: str) -> Image.Image:
    w, h = img.size
    th = int(TILE_W * h / w)
    img = img.resize((TILE_W, th))
    lines = textwrap.wrap(body, 58)[:3]
    cap_h = 30 + 19 * len(lines) + 6
    out = Image.new("RGB", (TILE_W, th + cap_h), "white")
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    d.text((6, th + 5), header, fill="black", font=FONT_B)
    for i, ln in enumerate(lines):
        d.text((6, th + 28 + 19 * i), ln, fill=(60, 60, 60), font=FONT)
    return out


def grid(tiles: list[Image.Image], cols: int) -> Image.Image:
    rows = (len(tiles) + cols - 1) // cols
    th = max(t.size[1] for t in tiles)
    sheet = Image.new("RGB", (cols * (TILE_W + 6) + 6, rows * (th + 6) + 6), (200, 200, 200))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t, (6 + c * (TILE_W + 6), 6 + r * (th + 6)))
    return sheet


def find_video(videos: Path, vid: str) -> Path:
    for p in videos.iterdir():
        if p.stem == vid:
            return p
    raise FileNotFoundError(vid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--answers")
    ap.add_argument("--index", help="with --topk: index to rank from")
    ap.add_argument("--topk", type=int, default=0)
    ap.add_argument("--min-gap", type=float, default=3.0,
                    help="--topk: seconds between moments from the same video")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    videos = Path(a.videos)
    queries = json.loads(Path(a.queries).read_text())
    texts = {q["id"]: q["text"] for q in queries}

    tiles, cols = [], 3
    if a.topk:
        from vidret.searcher import Searcher
        s = Searcher(Path(a.index))
        cols = a.topk
        for q in queries:
            raw, _ = s.rank(q["text"])
            picked = []
            for i in raw.argsort()[::-1]:
                v, t = s.index.frames[i]
                if all(v != pv or abs(t - pt) >= a.min_gap for pv, pt in picked):
                    picked.append((v, t))
                    real_t, img = frame_at(find_video(videos, v), t)
                    tiles.append(tile(img, f"{q['id']} #{len(picked)}  {v} @ {real_t:.2f}s  "
                                           f"s={raw[i]:.3f}", q["text"]))
                if len(picked) == a.topk:
                    break
    else:
        answers = json.loads(Path(a.answers).read_text())
        for ans in answers:
            if ans.get("status") != "FOUND":
                continue
            real_t, img = frame_at(find_video(videos, ans["video_id"]), ans["time_s"])
            hdr = f"{ans['id']}  {ans['video_id']} @ {ans['time_s']:.2f}s  score={ans['score']:.3f}"
            if abs(real_t - ans["time_s"]) > 0.05:
                hdr += f"  (decoded {real_t:.2f}s!)"
            tiles.append(tile(img, hdr, texts.get(ans["id"], "")))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    grid(tiles, cols).save(a.out, quality=88)
    print(f"wrote {a.out} ({len(tiles)} tiles)")


if __name__ == "__main__":
    main()
