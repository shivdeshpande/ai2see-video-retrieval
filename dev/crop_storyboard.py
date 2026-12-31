"""Dev-only: timestamped storyboard of a cropped region (to label small details)."""
import argparse, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vidret.sampling import sample_frames
ap = argparse.ArgumentParser()
ap.add_argument("--video"); ap.add_argument("--box", help="x0,y0,x1,y1")
ap.add_argument("--every", type=float, default=1.0); ap.add_argument("--start", type=float, default=0)
ap.add_argument("--end", type=float, default=1e9); ap.add_argument("--cols", type=int, default=6)
ap.add_argument("--width", type=int, default=330); ap.add_argument("--out")
a = ap.parse_args()
box = tuple(int(v) for v in a.box.split(","))
font = ImageFont.load_default(size=18); tiles = []
for t, img in sample_frames(Path(a.video), 1 / a.every):
    if not a.start <= t <= a.end: continue
    c = img.crop(box); h = int(a.width * c.size[1] / c.size[0]); c = c.resize((a.width, h))
    d = ImageDraw.Draw(c); d.rectangle((0, 0, 70, 22), fill="black"); d.text((3, 1), f"{t:.1f}s", fill="yellow", font=font)
    tiles.append(c)
w, h = tiles[0].size; rows = (len(tiles) + a.cols - 1) // a.cols
s = Image.new("RGB", (a.cols * (w + 3), rows * (h + 3)), "gray")
for i, t in enumerate(tiles): s.paste(t, ((i % a.cols) * (w + 3), (i // a.cols) * (h + 3)))
s.save(a.out, quality=85); print("wrote", a.out, len(tiles))
