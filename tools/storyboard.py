#!/usr/bin/env python3
"""Storyboard: every Nth second of a video as a labelled grid. Used only during
development, to look at the footage and write the hand labels in dev/; the
retrieval code never reads those labels.

  python tools/storyboard.py --video videos/V1.mp4 --every 2 --out dev/V1_storyboard.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidret.sampling import sample_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--every", type=float, default=2.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    font = ImageFont.load_default(size=20)
    tiles = []
    for t, img in sample_frames(Path(a.video), 1.0 / a.every):
        if t < a.start or t > a.end:
            continue
        h = int(a.width * img.size[1] / img.size[0])
        im = img.resize((a.width, h))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 82, 24), fill="black")
        d.text((4, 2), f"{t:.1f}s", fill="yellow", font=font)
        tiles.append(im)
    cols = a.cols
    rows = (len(tiles) + cols - 1) // cols
    w, h = tiles[0].size
    sheet = Image.new("RGB", (cols * (w + 4), rows * (h + 4)), "gray")
    for i, im in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(im, (c * (w + 4), r * (h + 4)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out, quality=85)
    print(f"wrote {a.out}: {len(tiles)} frames, {sheet.size}")


if __name__ == "__main__":
    main()
