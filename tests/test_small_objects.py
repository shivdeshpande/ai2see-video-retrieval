"""Regression tests for the Q06 miss (checkpoint 2): small objects must stay
large enough in at least one view for the model to recognise them.

Finding (results/cp2/PREDICTION.md): the camouflage backpack in V1 is ~90x110 px
in a 1920x1080 frame. SigLIP B/16 only scored it above the wrong answer once it
was >= ~38 px tall in the 224-px model input. With only `pad` and 1080-px
`tiles` it was ~13 px / ~23 px tall, and the query went to the wrong video.

    python -m pytest tests -q        (or: python tests/test_small_objects.py)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import DEFAULT_VIEWS  # noqa: E402
from vidret.views import make_views  # noqa: E402

MODEL_INPUT = 224          # SigLIP / CLIP B/16 input side
# Measured on V1 at 20/30/40 s (NOTES, checkpoint 2): centred crops scoring the
# backpack above the wrong baseline answer (-0.022) needed it >= ~38 px tall
# (36 px: -0.027 at 30 s; 38.5 px: -0.003..+0.014; 45.6 px: +0.04..+0.05).
MIN_RECOGNISED_PX = 38
BOX = (1450, 290, 1540, 400)  # 90 x 110 px, where the real backpack sits in V1


def _best_object_height(mode: str, box=BOX, frame=(1920, 1080)) -> float:
    """Largest on-screen height (px in the model input) of a fully visible
    object across all views produced by `mode`."""
    img = Image.new("RGB", frame, (128, 128, 128))
    ImageDraw.Draw(img).rectangle(box, fill=(255, 0, 255))
    true_h = box[3] - box[1] + 1
    true_w = box[2] - box[0] + 1
    best = 0.0
    for _, view in make_views(img, mode):
        # views are unscaled crops (the model's preprocess resizes later), so
        # the object is fully inside a view iff its full size appears there
        a = np.asarray(view)
        mask = (a[..., 0] == 255) & (a[..., 1] == 0) & (a[..., 2] == 255)
        h_in, w_in = int(mask.any(axis=1).sum()), int(mask.any(axis=0).sum())
        if h_in == true_h and w_in == true_w:
            best = max(best, true_h * MODEL_INPUT / max(view.size))
    return best


def test_baseline_views_shrink_backpack_below_threshold():
    # documents the failure: the checkpoint-1 views make it too small
    assert _best_object_height("pad+tiles") < MIN_RECOGNISED_PX


def test_default_views_keep_backpack_recognisable():
    # the fix: the default views (pad + tiles + 640-px grid) keep it >= the
    # measured threshold. 640 px gives ~38.9 px, only just over it; 540 px would
    # give ~46 px but hurt context-dependent queries (see NOTES, checkpoint 2).
    assert DEFAULT_VIEWS == "pad+tiles+grid640"
    assert _best_object_height(DEFAULT_VIEWS) >= MIN_RECOGNISED_PX
    assert _best_object_height("pad+tiles+grid540") >= MIN_RECOGNISED_PX


def test_grid_covers_every_pixel():
    # a small object anywhere in the frame must land in some grid view
    for frame in [(1920, 1080), (1920, 1072), (1280, 720)]:
        for x0, y0 in [(0, 0), (frame[0] - 60, frame[1] - 60), (frame[0] // 2, frame[1] // 2)]:
            for mode in ("pad+tiles+grid540", "pad+tiles+grid640"):
                assert _best_object_height(mode, (x0, y0, x0 + 40, y0 + 50), frame) > 0


def test_q06_answer_in_v1_with_local_index():
    """End-to-end check, run only when a local index of the footage exists
    (footage is not in the repository): Q06 must be answered in V1."""
    idx = Path(os.environ.get("VIDRET_INDEX", ROOT / "index"))
    if not (idx / "manifest.json").exists():
        print("skip: no local index")
        return
    from vidret.searcher import Searcher
    q = "Find a camouflage-pattern backpack resting on a black bench."
    ans = Searcher(idx).search_one("Q06", q)
    assert ans["video_id"] == "V1", ans


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
