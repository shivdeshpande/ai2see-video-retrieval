"""Image/text encoder wrapper around OpenCLIP (https://github.com/mlfoundations/open_clip).

View modes control what part of each frame the model sees:
  center     - the model's stock preprocess: resize short side, centre crop.
               On a 16:9 frame this throws away ~44% of the width.
  pad        - letterbox the whole frame into a square, so nothing is cut off.
  pad+tiles  - `pad` plus three square crops (left / centre / right) at
               higher effective resolution, for small objects in wide shots.
A frame's score is the maximum over its views (see searcher.py).
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import open_clip
import torch
from PIL import Image

VIEW_MODES = {
    "center": ["center"],
    "pad": ["pad"],
    "pad+tiles": ["pad", "tile0", "tile1", "tile2"],
    "all": ["center", "pad", "tile0", "tile1", "tile2"],  # for experiments
}


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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


def make_views(img: Image.Image, mode: str) -> list[tuple[str, Image.Image]]:
    names = VIEW_MODES[mode]
    out: list[tuple[str, Image.Image]] = []
    if "center" in names:
        out.append(("center", img))  # stock preprocess does the centre crop
    if "pad" in names:
        out.append(("pad", _pad_square(img)))
    if any(n.startswith("tile") for n in names):
        out += [(f"tile{i}", t) for i, t in enumerate(_tiles(img))]
    return out


class Encoder:
    def __init__(self, model_name: str, pretrained: str, device: str = "auto"):
        self.model_name, self.pretrained = model_name, pretrained
        self.device = pick_device(device)
        t0 = time.perf_counter()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.load_s = time.perf_counter() - t0

    @torch.no_grad()
    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        x = torch.stack([self.preprocess(im) for im in images]).to(self.device)
        f = self.model.encode_image(x)
        f = f / f.norm(dim=-1, keepdim=True)
        return f.float().cpu().numpy()

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        tok = self.tokenizer(list(texts)).to(self.device)
        f = self.model.encode_text(tok)
        f = f / f.norm(dim=-1, keepdim=True)
        return f.float().cpu().numpy()

    def sync(self):
        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device == "cuda":
            torch.cuda.synchronize()
