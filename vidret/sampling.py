"""Frame sampling with timestamps taken from the MP4's own presentation timestamps.

Strategy: decode every frame (H.264 needs this anyway, since inter frames depend on
earlier ones), but keep only the first frame at or after each multiple of
1/fps seconds. Timestamps come from each frame's PTS, not from a counter times a
nominal frame rate, so variable frame rate or dropped frames cannot shift them.
They are measured from the stream's first PTS, so the first frame is t = 0.0,
which matches what a media player shows for the clip.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import av
from PIL import Image


@dataclass
class VideoInfo:
    video_id: str
    path: str
    width: int
    height: int
    duration_s: float
    avg_fps: float
    start_pts_s: float  # raw start offset that was subtracted


def probe(path: Path) -> VideoInfo:
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        tb = float(s.time_base)
        start = (s.start_time or 0) * tb
        if s.duration is not None:
            dur = s.duration * tb
        else:
            dur = (c.duration or 0) / av.time_base
        fps = float(s.average_rate) if s.average_rate else 0.0
        return VideoInfo(path.stem, str(path), s.codec_context.width,
                         s.codec_context.height, dur, fps, start)


def sample_frames(path: Path, fps: float) -> Iterator[tuple[float, Image.Image]]:
    """Yield (time_s, RGB PIL image) at roughly `fps` frames per second."""
    step = 1.0 / fps
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        tb = s.time_base
        start = s.start_time or 0
        next_t = 0.0
        for frame in c.decode(s):
            if frame.pts is None:
                continue
            t = float((frame.pts - start) * tb)
            if t + 1e-6 < next_t:
                continue
            yield round(t, 3), frame.to_image()
            while next_t <= t + 1e-6:
                next_t += step


def frame_at(path: Path, time_s: float) -> tuple[float, Image.Image]:
    """Return the first frame whose timestamp is >= time_s, using the same
    convention as sample_frames, so the contact sheet checks the time mapping."""
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        tb = s.time_base
        start = s.start_time or 0
        target_pts = int(time_s / tb) + start
        c.seek(max(target_pts, start), stream=s, backward=True, any_frame=False)
        last = None
        for frame in c.decode(s):
            if frame.pts is None:
                continue
            t = float((frame.pts - start) * tb)
            last = (round(t, 3), frame)
            if t + 1e-3 >= time_s:
                break
        if last is None:
            raise ValueError(f"no frame near {time_s}s in {path}")
        return last[0], last[1].to_image()
