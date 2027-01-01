# Changelog

## Checkpoint 4 — repeated search

- `queries.json` = all 24 public queries; frozen checkpoint-3 results in
  `results/cp3_baseline/`.
- Parser: clause-first "After/Before X, …" and "after X has arrived"
  (first appearance); actions without a subject become "a person …".
- Indexing: change-gated embedding reuse (`index --reuse strict`, default;
  `none` reproduces checkpoint 3; `mean2` kept for the documented
  experiment). The manifest records encoded/reused views.
- Search: all texts for one query encoded in one batch (`--no-batch-text` for
  the baseline); the extra warm pass only runs with `--report`.
- `tools/benchmark.py` (build / cold / warm protocol); `tests/test_reuse.py`;
  new parser tests.
- `REPORT.md` (final report); `results/cp4/`.

## Checkpoint 3 — when should search return nothing?

- Queries Q14–Q20 added (20 in total); frozen checkpoint-2 results on all 20
  in `results/cp2_baseline/`.
- NOT_FOUND check (`vidret/verify.py`): noun-phrase agreement across videos
  plus a colour-swap check; on by default, `--no-reject` restores checkpoint 2.
  `--reject-gap`, `--reject-colour` and `--explain` flags added.
- Rule-based noun-phrase splitter (`vidret/phrases.py`); query text helpers
  moved to `vidret/text.py` (no torch import).
- Calibration set `dev/calibration_queries.json` (31 queries) and thresholds
  in `dev/thresholds.json`; labels for Q14–Q20 in `dev/labels.json`.
- `tools/score_answers.py` now grades NOT_FOUND (correct rejection, false
  match, genuine lost).
- Tests: `tests/test_not_found.py`.
- Results: `results/answers.json` (20), `results/cp3/` (comparison,
  calibration evaluation, explanations, absent-query frames).

## Checkpoint 2 — search for details

- Added V3, V4 and queries Q06–Q13; `queries.json` now holds all 13.
- Frozen checkpoint-1 results on all 13 queries: `results/cp1_baseline/`.
- New view group `grid640` (close-up squares) and `vidret/views.py`, which
  holds view logic without a torch import. Default views:
  `pad+tiles+grid640`.
- Scene/close-up score fusion (`--local-weight`, default 0.5); indexes without
  grid views score exactly as before.
- Tests: `tests/test_small_objects.py` (Q06 failure). Tools:
  `tools/compare_views.py` (variants + before/after sheet),
  `tools/score_answers.py`.
- Results: `results/answers.json` (13 queries), `results/cp2/` (prediction,
  comparison, margins, before/after sheet, variant answers).
- Hand labels for Q06–Q13 in `dev/labels.json`.

## Checkpoint 1 — find the moment

- `main.py index` / `main.py search` with the required interface.
- Uniform 2 fps sampling with PTS-based timestamps (PyAV).
- Frame views: letterboxed full frame + three square tiles, max-pooled.
- Model: OpenCLIP `ViT-B-16-SigLIP` / `webli`, chosen against CLIP ViT-B/32
  and ViT-L/14 (see `results/experiments.md`).
- On-disk index: float16 embeddings, per-row metadata, manifest with model IDs
  and timings.
- Query cleaning (drop "Find / Show …") and a before/after clause parser that
  turns "after X is gone" into a time constraint instead of embedding it.
- Contact sheet, top-k sheet, experiment harness, dev-only hand labels and
  parser tests.
