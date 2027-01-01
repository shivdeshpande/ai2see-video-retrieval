# Semantic video retrieval: final report (checkpoint 4)

**System.** Each video is sampled at 2 fps (PTS timestamps). Every frame is
embedded once with SigLIP ViT-B/16 as 10 views: the whole frame, 3 large tiles
and 6 close-up 640-px tiles. The index is written to disk. A query is cleaned,
any before/after clause is turned into a time constraint across frames, and
frames are ranked by a scene score plus close-up evidence. The best frame is
then checked phrase by phrase, and fails to NOT_FOUND. Commands:
`python main.py index --videos videos --out index` and
`python main.py search --index index --queries queries.json --out answers.json`.

## Results on the 24 public queries (`results/answers.json`)

Graded against hand labels made by viewing the footage (`dev/labels.json`;
never read by `main.py`).

| | right | correct match | correct NOT_FOUND | false match | wrong moment |
|---|---|---|---|---|---|
| checkpoint 3, frozen (`results/cp3_baseline/`) | 20/24 | 17 | 3 | 1 (Q16) | 3 (Q10, Q11, Q19) |
| checkpoint 4 (final) | 20/24 | 17 | 3 | 1 | 3 |

**Event order (Q21–Q24).** All four were answered correctly and checked on the
contact sheet: Q21 V2 46.5 s, Q22 V2 19.0 s, Q23 V4 37.5 s, Q24 V3 52.0 s.
Before this checkpoint, two of them were parsed wrongly although the answers
were right: Q23's clause-first "After bending down …, show …" was ignored,
and Q24's "after … has arrived" was read as "after the peak". The parser now handles clause-first forms and
arrival (first appearance). Each referenced event is located by the rise and
fall of its own similarity curve across frames, and the answer is restricted
to the right side of it (`vidret/query.py`, `Searcher.constraint_mask`).

## Bottleneck and the one measured improvement

**Profile first.** In repeated search, 98% of warm time was the text encoder
(71 calls and 330 texts per pass). The agent predicted that batching each
query's texts into one call would cut 65 → ~25 ms. Measured: 61.6 → 56.4 ms
only. Text encoding on MPS costs a flat ~4.1 ms per text, so the cost is the
number of texts, not the number of calls. Batching was kept (identical
answers), but indexing was chosen as the bottleneck to fix: it costs ~88 s
against ~1.3 s for all 24 queries, and it is what runs on the unseen
collection.

**Change: change-gated embedding reuse while indexing** (`--reuse strict`, the
default). Cameras are fixed, so many crops do not change between frames 0.5 s
apart. A crop is not re-encoded when fewer than 3 pixels of a 96×96 grey
thumbnail differ by more than 24 levels from the last *encoded* version of the
same crop (no drift). A small moving person changes many pixels strongly, so it
forces a fresh encode.

**Measurements** (Apple M4, MPS, torch 2.16, same 4 videos, same 24 queries,
same 2 fps and 10-view policy, same session; `tools/benchmark.py`,
`results/cp4/benchmark.json`):

| | baseline (no reuse, per-call text) | final (strict reuse, batched text) |
|---|---|---|
| frames indexed / views stored | 480 / 4,800 | 480 / 4,800 (3,497 encoded, 1,303 reused) |
| index build, median of 2 (excl. model load) | 88.0 s | **70.4 s (−20%)** |
| build process wall time, median of 2 | 108.7 s | 77.3 s |
| on-disk size | 7.64 MB | 7.64 MB (same format) |
| cold start: fresh process → first answer, median of 3 | 5.88 s | 5.73 s |
| warm median / p95, 3 passes × 24 queries after 1 warm-up | 72.0 / 125.6 ms | 66.3 / 116.6 ms |
| peak RSS (build) | 1.24 GB | 1.24 GB |

Warm and cold timings include text encoding, the time constraint and the
NOT_FOUND verification. The GPU is synchronised before every clock read.
**Caching:** no embeddings are cached between queries (only a per-query dict
for the batched texts). Model weights are read from the local HF cache, and
files are in the OS page cache after the first run.

**Evidence-quality trade-off** (same inputs, `results/cp4/reuse_tradeoff.md`):

| reuse policy | views reused | index time | answers moved | outcome changes | min cosine, reused vs true |
|---|---|---|---|---|---|
| none | 0% | 85.3 s | — | — | — |
| **strict** | 27% | 69.9 s | 2 (Q07, Q08, both static objects still in window) | **0** | 0.970 |
| mean2 (mean change < 2) | 74% | 28.9 s | 15 | 3: **Q13 lost**, Q06 less precise, Q10 right by chance | 0.900 |

## Failure analysis 1: Q19, wrong moment (V4 @ 37.5 s; truth 51–55 s)

*"…exchange across the snack table as the customer in dark sunglasses reaches
toward the seller."* At 37.5 s the customer stands at the table facing the
seller, but no one is reaching. The score curve is flat over 30–58 s
(0.047–0.074). The answer beats the true exchange by only 0.0012.

- **Hypothesis 1, too small: refuted.** Tight 300-px crops on the hands barely
  separate the moments: +0.003 for 53 s with one phrasing, −0.013 with
  another.
- **Hypothesis 2, the cue is motion, not appearance: partly supported.** The
  fraction of strongly changed pixels in the table region between frames
  0.25 s apart is 0.105 at 51–55 s against 0.074 at 36–39 s. But it also peaks
  at 39–41 s and 46–47 s, when other people arrive.

An exchange needs localised arm motion between the two people, which a
per-frame embedding cannot represent.

## Failure analysis 2: Q16, false match (V2 @ 20.0 s, the white coach)

*"…a bright yellow school bus…"* There is no yellow anywhere in V2: an HSV scan
finds 0 bright-yellow pixels in any frame. The colour check did fire
("white" beats "yellow" by 0.043), but the threshold is −0.049, loosened so
that genuine *indoor* colours under fluorescent light pass (Q12 "light blue"
−0.044, Q13 "blue shirt" −0.031).

Outdoors, genuine colour margins on calibration never fall below −0.014
(Q02, Q07, C02, C05, C09). **Testable prediction:** a per-lighting threshold
(outdoor about −0.024) rejects Q16 and the calibration near-miss "green bus"
without losing any genuine outdoor colour. It was not shipped, because it
would be tuned on Q16 itself.

## AI suggestions: accepted, changed, rejected

- **Rejected: mean-change reuse.** The agent first proposed it from a
  statistic (76% of crops reusable, ~3× faster builds). A 30 × 60 px person is
  < 0.5% of a 640-px crop, so the *mean* barely moves. Evidence: 15/24
  answers moved and Q13 ("getting up") was lost. Replaced by the strict
  local-change test (0 outcome changes). `tests/test_reuse.py` pins this down.
- **Changed: text batching.** Predicted 2.5× faster, measured 8%. The
  follow-up profile (linear 4.1 ms/text) moved the effort to indexing.
  Batching was kept because it is correct and free.
- **Accepted: clause-first / arrival parsing.** Tests include negatives
  ("a dog running after a ball" stays non-temporal).

## Limits

Single-frame embeddings miss interactions and fine motion (Q19, Q13, Q23's
event located at 16 s instead of 30–35 s). NOT_FOUND only catches "right scene,
missing or mis-coloured object" (2/16 on my own calibration negatives). All
thresholds were tuned on ≤ 44 labelled queries. Details: `NOTES.md`,
`AGENT_LOG.md`.
