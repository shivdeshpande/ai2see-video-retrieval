"""Checkpoint 4: change-gated embedding reuse during indexing.

Investigated failure: with the loose "mean2" policy (reuse a crop when the mean
pixel change is < 2 grey levels), Q13 ("a person getting up from the chair")
went from correct to wrong. A person is a small part of a 640-px crop, so even
a large local change barely moves the *mean*, and the crop that shows the
person rising was never re-encoded. The strict policy counts strongly changed
pixels instead, so a small moving object forces a fresh encode.

    python tests/test_reuse.py
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vidret.indexer import _signature, _unchanged  # noqa: E402


def _crop_with_person(x: int, y: int = 300, noise_seed: int = 0) -> Image.Image:
    """A 640-px grey crop with a 30x60 px dark 'person' at (x, y)."""
    import numpy as np
    rng = np.random.default_rng(noise_seed)
    base = (np.full((640, 640), 150, np.float32) + rng.normal(0, 2, (640, 640))).clip(0, 255)
    img = Image.fromarray(base.astype("uint8")).convert("RGB")
    ImageDraw.Draw(img).rectangle((x, y, x + 30, y + 60), fill=(30, 30, 30))
    return img


def test_sensor_noise_alone_is_reused_by_both_policies():
    a, b = _crop_with_person(100, noise_seed=1), _crop_with_person(100, noise_seed=2)
    for policy in ("strict", "mean2"):
        assert _unchanged(_signature(b), _signature(a), policy), policy


def test_small_moving_person_forces_reencode_under_strict():
    # the person moves 40 px: a real event that must be re-encoded
    before, after = _crop_with_person(100), _crop_with_person(140)
    assert not _unchanged(_signature(after), _signature(before), "strict")


def test_mean2_misses_the_small_moving_person():
    # documents why mean2 was rejected: the same real change looks "unchanged"
    before, after = _crop_with_person(100), _crop_with_person(140)
    assert _unchanged(_signature(after), _signature(before), "mean2")


def test_policy_none_never_reuses():
    a = _crop_with_person(100)
    assert not _unchanged(_signature(a), _signature(a), "none")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
