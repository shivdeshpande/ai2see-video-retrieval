# Semantic video retrieval — find the moment

Natural-language search over a folder of silent videos. Each video is indexed
once (sampled frames → image embeddings saved to disk), and each question
returns the single best frame: video ID + timestamp in seconds from the start
of that MP4.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ (tested on 3.12). GPU is used automatically when present
(CUDA, or Apple MPS); otherwise CPU. Model weights are downloaded from the
Hugging Face Hub on first use and cached.

## Run

```bash
python main.py index  --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

`search` loads the saved index and the model (to encode the query text); it
never opens the videos. Videos are found by extension (`.mp4 .mov .mkv .avi .m4v .webm`)
and the file stem is the `video_id`.

Input: JSON array of `{"id", "text"}`. Output: one item per input, same order.
Genuine matches are `FOUND`; requests with no matching evidence are
`{"id": ..., "status": "NOT_FOUND"}` (see NOTES, checkpoint 3):

```json
[{"id": "Q02", "status": "FOUND", "video_id": "V2", "time_s": 17.5, "score": 0.1123}]
```

**`score`** is built from cosine similarities between the query's text
embedding and the frame's view embeddings: `scene + 0.5 * max(local - scene, 0)`,
where `scene` is the best whole-frame / large-tile view and `local` the best
close-up view (about [-1, 1]). It only ranks
frames for one query under one model; it is not a probability, and absolute
values differ by model (SigLIP scores are lower than CLIP's for an equally good
match).

Optional flags: `index --model/--pretrained/--fps/--views/--reuse strict|none|mean2/--device`,
`search --prompts plain|ensemble --smooth N --local-weight W --no-temporal --no-reject --reject-gap G --reject-colour C --no-batch-text --explain why.json --report stats.json`. See
`python main.py index -h`.

## What is in the repo

| Path | What |
|---|---|
| `main.py` | the two commands |
| `vidret/sampling.py` | decoding + timestamped frame sampling (PyAV) |
| `vidret/encoder.py` | OpenCLIP model wrapper |
| `vidret/views.py` | frame views: whole frame, large tiles, close-up grid |
| `vidret/indexer.py` | builds the on-disk index + manifest with timings |
| `vidret/query.py` | splits before/after clauses off a query |
| `vidret/searcher.py` | scene/close-up score fusion, temporal constraint, answer selection |
| `vidret/verify.py` | NOT_FOUND check: noun-phrase agreement + colour check |
| `vidret/phrases.py`, `vidret/text.py` | noun-phrase splitter, query cleaning |
| `tools/contact_sheet.py` | contact sheet of answers, or top-k per query |
| `tools/storyboard.py` | timestamped storyboard used to hand-label dev data |
| `tools/experiment.py`, `tools/analyze.py` | checkpoint-1 model / config comparison |
| `tools/compare_views.py`, `tools/score_answers.py` | checkpoint-2 variant comparison, before/after sheet, scoring |
| `tests/test_query.py` | parser and query-cleaning checks |
| `tests/test_small_objects.py` | checkpoint-2 failure test (small objects must stay visible) |
| `tests/test_not_found.py` | checkpoint-3 failure test (cyclist-in-gym false match) and phrase splitter |
| `tests/test_reuse.py` | checkpoint-4 failure test (small moving person must force a re-encode) |
| `tools/benchmark.py` | checkpoint-4 timing protocol (build, cold start, warm median/p95) |
| `dev/q05_probe.py` | the Q05 diagnosis in NOTES §7 |
| `dev/labels.json` | development-only hand labels (never read by `main.py`) |
| `dev/calibration_queries.json`, `dev/thresholds.json` | checkpoint-3 calibration set and selected thresholds |
| `results/` | current answers and sheets; `cp1_baseline/`, `cp2_baseline/` = frozen earlier checkpoints; `cp2/`, `cp3/` = per-checkpoint analysis |
| `REPORT.md` | final short report (checkpoint 4) |
| `NOTES.md` | design choices, measurements, failure analysis per checkpoint |
| `AGENT_LOG.md` | how the coding agent was directed and checked |
| `CHANGELOG.md` | changes per checkpoint |

## Tests

```bash
python tests/test_query.py
python tests/test_small_objects.py   # last check uses ./index if present
python tests/test_not_found.py       # end-to-end checks use ./index if present
python tests/test_reuse.py
```

## Reproduce the submitted results

```bash
python main.py index  --videos videos --out index
python main.py search --index index --queries queries.json --out results/answers.json \
    --explain results/cp4/explain.json
python tools/benchmark.py --out results/cp4/benchmark.json   # baseline vs final timings
python tools/contact_sheet.py --videos videos --queries queries.json \
    --answers results/answers.json --out results/contact_sheet.jpg
python tools/contact_sheet.py --videos videos --queries queries.json \
    --index index --topk 3 --out results/topk_sheet.jpg
```

Frozen baselines: `results/cp1_baseline/` = commit `c166c9d`, `results/cp2_baseline/` =
commit `71617be`, each checked out in a separate worktree and run with the same two
commands on all queries (or run `search --no-reject` on the current code, which
reproduces checkpoint 2 exactly).

Checkpoint-3 comparison: `python tools/score_answers.py results/cp2_baseline/answers.json results/answers.json`.
Before/after comparison (`results/cp2/before_after_top3.jpg`):

```bash
python main.py index --videos videos --out index_before --views pad+tiles
python tools/compare_views.py --queries queries.json before=index_before after=index \
    --sheet results/cp2/before_after_top3.jpg
```

## Credits

- Footage: MEVA (Kitware / IARPA), CC BY 4.0 — see `CREDIT.txt`. Clips are not
  included in this repository.
- Models and code: [OpenCLIP](https://github.com/mlfoundations/open_clip)
  (MIT); SigLIP weights from Google (`webli`), distributed via OpenCLIP / the
  Hugging Face Hub; [PyAV](https://github.com/PyAV-Org/PyAV) for decoding.
- Method background: Radford et al., *Learning Transferable Visual Models From
  Natural Language Supervision* (CLIP), 2021; Zhai et al., *Sigmoid Loss for
  Language Image Pre-Training* (SigLIP), 2023.
- No code was copied from other projects; library usage follows their docs.
