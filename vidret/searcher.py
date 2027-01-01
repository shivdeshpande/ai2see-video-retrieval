"""Query an index built by indexer.py.

Ranking score (the `score` field in answers.json):
  built from cosine similarities between the L2-normalised query text embedding
  and the frame's view embeddings:  scene + w * max(local - scene, 0), where
  scene = best whole-frame / large-tile view, local = best close-up grid view,
  w = --local-weight (0.5). Without grid views it is simply the best view's
  cosine similarity (checkpoint 1). Range about [-1, 1]. It only ranks frames
  for one query with one model; it is not a probability and is not
  comparable across models.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from .encoder import Encoder
from .views import view_group
from .query import ParsedQuery, parse
from .text import clean_query  # noqa: F401  (re-export)

PROMPT_SETS = {
    "plain": ["{}"],
    "ensemble": ["{}", "a photo of {}", "a surveillance camera image of {}",
                 "a CCTV frame showing {}"],
}


class Index:
    def __init__(self, index_dir: Path, views: list[str] | None = None):
        self.dir = Path(index_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        self.items = json.loads((self.dir / "items.json").read_text())
        self.emb = np.load(self.dir / "embeddings.npy").astype(np.float32)
        if views is not None:  # experiments: score with a subset of the stored views
            keep = [i for i, it in enumerate(self.items)
                    if it["view"] in views or view_group(it["view"]) in views]
            self.items = [self.items[i] for i in keep]
            self.emb = self.emb[keep]
        # group embedding rows into frames (video_id, time_s)
        keys = [(it["video_id"], it["time_s"]) for it in self.items]
        uniq = sorted(set(keys))
        pos = {k: i for i, k in enumerate(uniq)}
        self.frames = uniq
        self.row_frame = np.array([pos[k] for k in keys])
        # frame indices per video, in time order, for temporal smoothing
        self.video_frames: dict[str, np.ndarray] = {}
        for i, (v, _) in enumerate(uniq):
            self.video_frames.setdefault(v, []).append(i)
        self.video_frames = {v: np.array(ix) for v, ix in self.video_frames.items()}
        # scene-level views (whole frame, big tiles) vs close-up grid views
        self.is_local = np.array([view_group(it["view"]).startswith("grid")
                                  for it in self.items], dtype=bool)
        self.local_weight = 0.5

    def _max_per_frame(self, row: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = np.full(len(self.frames), -np.inf, dtype=np.float32)
        np.maximum.at(out, self.row_frame[mask], row[mask])
        return out

    def frame_scores(self, q: np.ndarray) -> np.ndarray:
        """Per-frame score for a query vector.

        scene = best scene-level view (pad / tiles), local = best close-up grid
        view. score = scene + w * max(local - scene, 0): close-ups can only add
        evidence, at weight w, on top of a frame whose whole scene already fits.
        Plain max-pooling over close-ups (w = 1) let a tight crop of the wrong
        scene win (Q08 -> V4's snack table, results/cp2). Indexes without grid
        views score exactly as in checkpoint 1 (max over views).
        """
        row = self.emb @ q
        if not self.is_local.any() or self.is_local.all():
            return self._max_per_frame(row, np.ones(len(row), dtype=bool))
        scene = self._max_per_frame(row, ~self.is_local)
        local = self._max_per_frame(row, self.is_local)
        return scene + self.local_weight * np.maximum(local - scene, 0.0)


class Searcher:
    def __init__(self, index_dir: Path, device: str = "auto",
                 prompts: str = "plain", smooth: int = 0, views: list[str] | None = None,
                 temporal: bool = True, local_weight: float = 0.5,
                 reject: bool = False, reject_params: dict | None = None,
                 batch_text: bool = True):
        self.index = Index(index_dir, views)
        self.index.local_weight = local_weight
        m = self.index.manifest["model"]
        self.enc = Encoder(m["name"], m["pretrained"], device)
        self.prompts = PROMPT_SETS[prompts]
        self.smooth = smooth
        self.temporal = temporal
        self.last_constraint = None
        self.reject = reject                      # NOT_FOUND check (verify.py)
        self.reject_params = reject_params or {}
        self.verdicts: dict = {}
        self.batch_text = batch_text              # checkpoint 4: batch text encodes
        self._tcache: dict = {}
        self.text_calls = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        """Text embeddings. Texts prefetched for the current query (one batched
        encoder call, see search_one) are served from a per-query dict; anything
        else is encoded now. Nothing is kept between queries."""
        missing = [t for t in dict.fromkeys(texts) if t not in self._tcache]
        if missing:
            for t, e in zip(missing, self.enc.encode_texts(missing)):
                self._tcache[t] = e
            self.text_calls += 1
        return np.stack([self._tcache[t] for t in texts])

    def texts_for(self, text: str) -> list[str]:
        """All texts one query needs: the main clause (per prompt), the
        before/after references, and the NOT_FOUND phrases and colour variants."""
        pq = parse(text) if self.temporal else ParsedQuery(text)
        fmt = lambda x: [p.format(clean_query(x)) for p in self.prompts]  # noqa: E731
        out = fmt(pq.main)
        if pq.relation:
            for r in pq.refs:
                out += fmt(r)
        if self.reject:
            from .verify import texts_needed
            out += texts_needed(text)
        return out

    def embed_query(self, text: str) -> np.ndarray:
        q = clean_query(text)
        f = self.encode([p.format(q) for p in self.prompts]).mean(0)
        return f / np.linalg.norm(f)

    def _smooth(self, raw: np.ndarray, half: int) -> np.ndarray:
        if half <= 0:
            return raw
        sm = raw.copy()
        k = np.ones(2 * half + 1) / (2 * half + 1)
        for ix in self.index.video_frames.values():
            sm[ix] = np.convolve(np.pad(raw[ix], half, mode="edge"), k, mode="valid")
        return sm

    def rank(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (raw per-frame scores, scores used for ranking). Ranking scores
        are smoothed (if enabled) and set to -inf outside any before/after
        constraint parsed from the query."""
        pq = parse(text) if self.temporal else ParsedQuery(text)
        raw = self.index.frame_scores(self.embed_query(pq.main))
        sm = self._smooth(raw, self.smooth)
        allowed = self.constraint_mask(pq)
        if allowed is not None:
            sm = np.where(allowed, sm, -np.inf)
        return raw, sm

    def constraint_mask(self, pq: ParsedQuery) -> np.ndarray | None:
        """Per video, find when the referenced things appear/disappear and allow
        only frames on the requested side of that event.

        A reference's presence curve is its per-frame score, lightly smoothed.
        Its peak marks when it is most visible; "present" means above half way
        between the curve's median (background level) and its peak.
        """
        self.last_constraint = None
        if not pq.relation or not pq.refs:
            return None
        frames = self.index.frames
        curves = [self._smooth(self.index.frame_scores(self.embed_query(r)), 1)
                  for r in pq.refs]
        allowed = np.zeros(len(frames), dtype=bool)
        events = {}
        for v, ix in self.index.video_frames.items():
            times = np.array([frames[i][1] for i in ix])
            ev = []
            for c in curves:
                s = c[ix]
                p = int(np.argmax(s))
                half = np.median(s) + 0.5 * (s[p] - np.median(s))
                if pq.relation == "after_gone":
                    below = np.where(s[p:] < half)[0]
                    ev.append(times[p + below[0]] if len(below) else times[-1] + 1)
                elif pq.relation in ("before_appear", "after_appear"):
                    above = np.where(s[:p + 1] >= half)[0]
                    ev.append(times[above[0]])
                else:  # plain after / before: the reference's peak
                    ev.append(times[p])
            if pq.relation.startswith("after"):
                e = max(ev)
                allowed[ix] = times >= e
            else:
                e = min(ev)
                allowed[ix] = times < e
            events[v] = float(e)
        self.last_constraint = {"relation": pq.relation, "refs": pq.refs, "event_s": events}
        return allowed if allowed.any() else None

    def search_one(self, qid, text: str) -> dict:
        self._tcache = {}                      # per query only
        if self.batch_text:                    # one encoder call for the whole query
            self.encode(self.texts_for(text))
        raw, sm = self.rank(text)
        best = int(np.argmax(sm))
        if self.smooth > 0:  # within the winning window, report the sharpest frame
            v = self.index.frames[best][0]
            ix = self.index.video_frames[v]
            p = int(np.where(ix == best)[0][0])
            win = ix[max(0, p - self.smooth): p + self.smooth + 1]
            win = win[np.isfinite(sm[win])]  # stay inside the allowed time range
            best = int(win[np.argmax(raw[win])])
        vid, t = self.index.frames[best]
        if self.reject:
            from .verify import verify
            verdict = verify(self, text, best, **self.reject_params)
            self.verdicts[qid] = verdict
            if not verdict.found:
                return {"id": qid, "status": "NOT_FOUND"}
        return {"id": qid, "status": "FOUND", "video_id": vid,
                "time_s": round(float(t), 2), "score": round(float(raw[best]), 4)}

    def search(self, queries: list[dict], measure: bool = False) -> tuple[list[dict], dict]:
        """Answer every query once. With measure=True, time a second (warm)
        pass as a quick check; tools/benchmark.py does the full protocol."""
        answers, lat = [], []
        for q in queries:
            t0 = time.perf_counter()
            answers.append(self.search_one(q["id"], str(q["text"])))  # echo id as given
            lat.append(time.perf_counter() - t0)
        # warm latency: re-run every query once the model and kernels are hot
        warm = []
        for q in (queries if measure else []):
            t0 = time.perf_counter()
            self.search_one(q["id"], str(q["text"]))
            warm.append(time.perf_counter() - t0)
        stats = {"model_load_s": round(self.enc.load_s, 2),
                 "first_query_s": round(lat[0], 4) if lat else None,
                 "warm_query_ms_mean": round(1000 * float(np.mean(warm)), 2) if warm else None,
                 "warm_query_ms_max": round(1000 * float(np.max(warm)), 2) if warm else None,
                 "device": self.enc.device, "prompts": self.prompts, "smooth": self.smooth,
                 "temporal": self.temporal, "local_weight": self.index.local_weight,
                 "reject": self.reject, "reject_params": self.reject_params,
                 "not_found": sum(a["status"] == "NOT_FOUND" for a in answers),
                 "batch_text": self.batch_text, "text_encoder_calls": self.text_calls,
                 "queries": len(queries)}
        return answers, stats
