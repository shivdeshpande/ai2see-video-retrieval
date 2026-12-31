"""Build an on-disk index: one L2-normalised embedding per (frame, view).

index/
  manifest.json    model, weights, sampling, device, timings, per-video info
  items.json       one row per embedding: video_id, time_s, view
  embeddings.npy   float16 [N, D], rows aligned with items.json
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from .encoder import Encoder
from .views import make_views
from .sampling import probe, sample_frames

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}


def build_index(videos_dir: Path, out_dir: Path, model: str, pretrained: str,
                fps: float, views: str, batch_size: int, device: str) -> dict:
    videos = sorted(p for p in Path(videos_dir).iterdir()
                    if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise SystemExit(f"no videos found in {videos_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    enc = Encoder(model, pretrained, device)
    t_start = time.perf_counter()
    t_decode = t_encode = 0.0
    feats: list[np.ndarray] = []
    items: list[dict] = []
    infos = []
    n_frames = 0

    for vp in videos:
        info = probe(vp)
        infos.append(info.__dict__)
        buf_imgs, buf_meta = [], []

        def flush():
            nonlocal t_encode
            if not buf_imgs:
                return
            t0 = time.perf_counter()
            feats.append(enc.encode_images(buf_imgs))
            enc.sync()
            t_encode += time.perf_counter() - t0
            items.extend(buf_meta)
            buf_imgs.clear()
            buf_meta.clear()

        t0 = time.perf_counter()
        for t, img in sample_frames(vp, fps):
            n_frames += 1
            for vname, vimg in make_views(img, views):
                buf_imgs.append(vimg)
                buf_meta.append({"video_id": info.video_id, "time_s": t, "view": vname})
            if len(buf_imgs) >= batch_size:
                t_decode += time.perf_counter() - t0
                flush()
                t0 = time.perf_counter()
        t_decode += time.perf_counter() - t0
        flush()

    emb = np.concatenate(feats).astype(np.float16)
    total_s = time.perf_counter() - t_start
    np.save(out_dir / "embeddings.npy", emb)
    (out_dir / "items.json").write_text(json.dumps(items))

    manifest = {
        "format_version": 1,
        "model": {"library": "open_clip", "name": model, "pretrained": pretrained,
                  "weights": (__import__("open_clip").get_pretrained_cfg(model, pretrained)
                              or {}).get("hf_hub", "").rstrip("/") or None,
                  "open_clip_version": __import__("open_clip").__version__,
                  "torch_version": __import__("torch").__version__},
        "sampling": {"fps": fps, "timestamps": "PTS seconds from first frame"},
        "views": views,
        "device": enc.device,
        "host": f"{platform.system()} {platform.machine()} py{platform.python_version()}",
        "videos": infos,
        "stats": {
            "frames_processed": n_frames,
            "embeddings": int(emb.shape[0]),
            "dim": int(emb.shape[1]),
            "model_load_s": round(enc.load_s, 2),
            "decode_and_views_s": round(t_decode, 2),
            "encode_s": round(t_encode, 2),
            "indexing_time_s": round(total_s, 2),
            "video_seconds": round(sum(i["duration_s"] for i in infos), 2),
        },
    }
    size = sum((out_dir / f).stat().st_size for f in ("embeddings.npy", "items.json"))
    manifest["stats"]["index_bytes"] = size  # data files only; manifest is ~1 KB more
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
