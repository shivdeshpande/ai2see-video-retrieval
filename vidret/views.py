"""Frame views: which crops of a frame get embedded (pure PIL, no torch).

Kept separate from encoder.py so the CLI can list view modes without importing
PyTorch.
"""
from __future__ import annotations

from PIL import Image

# A view mode is a list of view *groups*; each group yields one or more crops.
#   center   stock preprocess (centre square)        1 view
#   pad      whole frame letterboxed                  1 view
#   tiles    3 squares of side = short edge           3 views  (tile0..tile2)
#   grid540  squares of 540 px covering the frame     8 views on 1920x1080
#   grid640  squares of 640 px covering the frame     6 views on 1920x1080
VIEW_MODES = {
    "center": ["center"],
    "pad": ["pad"],
    "pad+tiles": ["pad", "tiles"],
    "pad+tiles+grid540": ["pad", "tiles", "grid540"],
    "pad+tiles+grid640": ["pad", "tiles", "grid640"],
    "all": ["center", "pad", "tiles", "grid540", "grid640"],  # for experiments
}


def view_group(name: str) -> str:
    """Group of a stored view name: 'tile1' -> 'tiles', 'g540_1_2' -> 'grid540'."""
    if name.startswith("tile"):
        return "tiles"
    if name.startswith("g") and "_" in name:
        return "grid" + name[1:name.index("_")]
    return name


def _pad_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def _tiles(img: Image.Image) -> list[Image.Image]:
    """Three overlapping squares along the long side (start / middle / end)."""
    w, h = img.size
    side = min(w, h)
    if w >= h:
        xs = [0, (w - side) // 2, w - side]
        return [img.crop((x, 0, x + side, side)) for x in xs]
    ys = [0, (h - side) // 2, h - side]
    return [img.crop((0, y, side, y + side)) for y in ys]


def _positions(length: int, side: int) -> list[int]:
    """Evenly spaced start offsets so squares of `side` cover [0, length)."""
    if length <= side:
        return [0]
    n = -(-length // side)  # ceil
    return [round(i * (length - side) / (n - 1)) for i in range(n)]


def _grid(img: Image.Image, side: int) -> list[tuple[str, Image.Image]]:
    """Squares of `side` px tiling the whole frame (slight overlap where the
    frame is not a multiple of `side`). Small objects keep more pixels: a
    540-px square is shrunk 2.4x to 224 px, against 4.8x for a 1080-px tile."""
    w, h = img.size
    name, side = side, min(side, w, h)  # keep the nominal size in the name
    return [(f"g{name}_{r}_{c}", img.crop((x, y, x + side, y + side)))
            for r, y in enumerate(_positions(h, side))
            for c, x in enumerate(_positions(w, side))]


def make_views(img: Image.Image, mode: str) -> list[tuple[str, Image.Image]]:
    groups = VIEW_MODES[mode]
    out: list[tuple[str, Image.Image]] = []
    if "center" in groups:
        out.append(("center", img))  # stock preprocess does the centre crop
    if "pad" in groups:
        out.append(("pad", _pad_square(img)))
    if "tiles" in groups:
        out += [(f"tile{i}", t) for i, t in enumerate(_tiles(img))]
    for g in groups:
        if g.startswith("grid"):
            out += _grid(img, int(g[4:]))
    return out
