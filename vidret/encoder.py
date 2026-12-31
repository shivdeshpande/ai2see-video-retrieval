"""Image/text encoder wrapper around OpenCLIP (https://github.com/mlfoundations/open_clip).

View modes (which crops of a frame are embedded) live in views.py:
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

from .views import VIEW_MODES, make_views, view_group  # noqa: F401  (re-export)


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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
