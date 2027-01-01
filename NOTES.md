# Notes

Newest checkpoint first. Checkpoint 1's notes are kept unchanged below.

## Checkpoint 4: repeated search

The final short report is **`REPORT.md`**: results on all 24 queries, the
bottleneck and the measured improvement, the evidence trade-off, two
timestamped failure analyses and the accepted/changed/rejected AI suggestions.
Supporting files are in `results/cp4/`:
- `benchmark.json`: baseline vs final timings (`tools/benchmark.py`);
- `reuse_tradeoff.md`: reuse policy vs evidence quality;
- `compare_24.txt`: frozen checkpoint 3 vs final, per query;
- `explain.json`: NOT_FOUND evidence.

In short: the frozen checkpoint 3 (`results/cp3_baseline/`) already answered
the four event-order queries; the parser now also reads clause-first
"After X, …" and "after X has arrived" correctly. Indexing was the chosen
bottleneck: change-gated reuse of unchanged crops cut index build time by 20%
with no answer outcome changes. A looser gate (74% reuse, 3× faster) was
rejected because it lost Q13.

## Checkpoint 3: when should search return nothing?

**Result on all 20 queries:** 13 → **16** right. 3 of 4 false matches rejected
(Q14, Q18, Q20), **0 genuine matches lost**, Q16 still a false match. Cost: warm
query 9 → 69 ms. Details: `results/cp3/`.

### Order of work

1. Saved the previous system's results first: the frozen checkpoint-2 commit
   `71617be` was run from a separate worktree on all 20 queries →
   `results/cp2_baseline/`. It answers FOUND for everything.
2. Checked the seven new queries in the footage (labels in `dev/labels.json`):
   - Absent: Q14 (no bicycle in the gym), Q16 (the only bus is the white
     coach; a 1 fps HSV scan finds **zero** bright-yellow pixels in any V2
     frame), Q18 (at most 2 yellow pixels in any V4 frame, so no helmet),
     Q20 (no bicycle in V1).
   - Present: Q15 (sign on a pole), Q17 (beige handbag by the woman in the
     light top), Q19 (the customer in dark sunglasses and the seller reach
     across the table at about 51–55 s).
3. Measured candidate signals, chose a rule on the calibration subset, then
   evaluated it once on the held-out queries.

### Why a score threshold cannot work

Whole-sentence similarity is dominated by the scene words. *"Show a cyclist
riding across the wooden floor of the gym"* scores **+0.131** on a gym frame
with no cyclist, higher than most genuine answers, while the genuine
camouflage backpack (Q06) scores **−0.006**. Any threshold that keeps Q06
accepts Q14. SigLIP's own sigmoid probability (the model is trained with a
per-pair yes/no loss, so this is its native confidence) fails the same way:
Q06 p = 0.0001, absent Q14 p = 0.989.

Using the same selection rule as below (strictest threshold that keeps every
genuine calibration query), a score threshold or a probability threshold
rejects **0 of the 4** held-out absent queries (`results/cp3/simple_thresholds.txt`).

### The rejection rule (`vidret/verify.py`)

Check the *parts* of the query, with two relative tests that need no absolute
calibration:

1. **Agreement.** Split the query into noun phrases (`vidret/phrases.py`, rule
   based: *"a cyclist"*, *"a wooden floor"*, *"a gym"*). For each phrase,
   compare its best match anywhere with its best match in the answer's video.
   **NOT_FOUND if any phrase fits another video better by more than 0.06.**
   This catches "right scene, missing object": *"a cyclist"* fits the
   parking-lot video (where a real cyclist is) better than the gym.
2. **Colour.** For a phrase stating one colour, swap in 12 other colours and
   score each variant on the views within ±2 s of the answer.
   **NOT_FOUND if another colour beats the stated one by more than 0.049.**
   This is CLIP's zero-shot classification, used as a check.

Each rejection is explained (`--explain`, `results/cp3/explain.json`):

| query | reason |
|---|---|
| Q14 | 'a cyclist' matches V2 better than V3 by 0.069 |
| Q18 | 'a bright yellow motorcycle helmet': 'grey' fits better than 'yellow' by 0.057 |
| Q20 | 'a red bicycle' matches V2 better than V1 by 0.069 |

### How the thresholds were selected (calibration subset)

**Calibration subset (tuned on):**
- Q01–Q13: all genuine, labelled at checkpoints 1–2, in the official style.
- 31 queries I wrote and labelled by looking at the footage
  (`dev/calibration_queries.json`): 15 present and 16 absent, including
  near-misses in the official style (*a green bus*, *a blue hydrant*, *a
  yellow backpack*, *a cyclist in the waiting room*).

In total: 28 genuine, 16 absent.

**Held out (not tuned on):** Q14–Q20.

**Selection rule:** use the *strictest* thresholds that still keep **every**
genuine calibration query FOUND, plus a margin. Losing a genuine match costs a
retrieval point, so the rule is built to lose none.
- The worst genuine agreement gap is 0.050 (Q11), so the threshold is 0.06.
- The worst genuine colour margin is −0.044 (Q12, "light blue" under indoor
  light), so the threshold is −0.049.

`dev/thresholds.json` holds the values; `dev/verify_probe.py` and
`dev/colour_probe.py` hold the measurements.

An earlier calibration set of only short queries was **not representative**.
Official queries have more phrases ("a pale wall", "a chair") that naturally
also appear in other videos, so their gaps are larger. The same rule applied to
the short queries alone gives G = 0.034 and C = −0.036, which would have
rejected **5 genuine official answers** (Q08, Q11, Q12, Q13, Q15). Adding
Q01–Q13 to the calibration set fixed that.

### Evaluation, separately

| | absent rejected | genuine lost | genuine: right video |
|---|---|---|---|
| calibration (44) | **2/16** (green bus, cyclist in waiting room) | 0/28 | 27/28 |
| held-out Q14–Q20 (7) | **3/4** (Q14, Q18, Q20) | 0/3 | 2/3 (Q19 wrong moment, not rejected) |

Calibration detail: `results/cp3/calibration_eval.txt`.

### Baseline vs improved, all 20 (`results/cp3/compare_20.txt`)

| | right | correct match | correct rejection | false match | wrong moment | genuine lost |
|---|---|---|---|---|---|---|
| checkpoint 2 (`results/cp2_baseline/`) | 13/20 | 13 | 0 | 4 | 3 | 0 |
| checkpoint 3 (`results/answers.json`) | **16/20** | 13 | **3** | 1 (Q16) | 3 | **0** |

- **False matches rejected:** Q14, Q18, Q20. Their would-be frames are in
  `results/cp3/absent_queries_baseline_frames.jpg`; none shows the requested
  object.
- **Genuine matches lost:** none.
- **Not caught:** Q16 (yellow school bus). "white" beats "yellow" by 0.043, just
  inside the 0.049 allowed by the genuine "light blue" case.
- **Unchanged:** Q10, Q11 and Q19 are genuine queries answered at the wrong
  moment. The check does not (and should not) reject them.

### Honest limits

- **Weak on unrelated absent objects.** On calibration, a dog, a pool, a
  skateboard or a Christmas tree are all still FOUND. The agreement test only
  fires when the missing thing exists *somewhere else*, or has a testable
  colour. The held-out 3/4 is flattered by the official negatives being
  exactly "misplaced object" near-misses.
- **Small held-out set.** Four absent queries is a very uncertain estimate.
- **Colour check is noisy** on small objects under indoor light (genuine blue
  shirt → "grey"). That forced a loose threshold, which is why Q16 passes.
- **Partial leakage.** The exploratory probes printed signal values for
  Q14–Q20, and the vague-word list in `phrases.py` ("customer", "seller",
  "exchange") was written after reading Q19. The thresholds themselves come
  mechanically from the calibration subset.
- **Latency:** 9 → 69 ms warm per query (phrase and colour-variant text
  encodes). The index is unchanged.

### Tried and dropped

- Thresholds on the score or on SigLIP's probability: 0/4 held-out rejected
  (above).
- SigLIP probabilities per phrase on close-ups: about 0 for nearly everything,
  present or absent (ATM 0.00, woman 0.00). The web-photo calibration does
  not transfer to small CCTV crops.
- Phrase evidence over a "null caption" baseline: present and absent overlap
  completely on calibration.

### Tests

`tests/test_not_found.py`:
- The phrase splitter separates object from scene, keeps "waiting room" and
  "parking lot", handles "pink or red", clothing colours and comma lists, and
  drops vague words.
- With a local index: **Q14 → NOT_FOUND** for the cyclist reason, while the
  real cyclist (Q03) and the handbag (Q17) stay FOUND.

All earlier tests still pass.

## Checkpoint 2: search for details

**Change:** a finer grid of 640-px close-up views per frame, fused with the
scene score. **Result:** 8 → 11 of 13 correct moments (strict labels); 10 → 11
lenient. **Cost:** 2.2× indexing time, 2.5× index size. The gains are real but
thin, and one is luck (Q13). Details: `results/cp2/comparison.md`.

### Order of work

1. Froze checkpoint 1 (`c166c9d`) and ran it, unchanged, from a separate
   checkout on V1–V4 with Q01–Q13 → `results/cp1_baseline/` (answers, stats,
   manifest, contact sheet, top-4 sheet). 10/13 lenient, 8/13 strict.
2. Looked at the original footage for the misses and wrote hand labels for
   Q06–Q13 (`dev/labels.json`, development only).
3. Examined one miss, Q06, and wrote the explanation and prediction **before
   changing code**: `results/cp2/PREDICTION.md`.
4. Built, evaluated and compared variants; chose one; added tests.

### The miss: Q06 and the prediction

*Find a camouflage-pattern backpack resting on a black bench.* The baseline
answered V2 @ 14 s (parking lot, score −0.022). The backpack is on the back-right
black bench in **V1** the whole minute (≈ 90 × 110 px of 1920 × 1080). After the
checkpoint-1 views shrink it to 224 px it is about 13 px (whole frame) or 23 px
(1080 tile) tall, about one ViT patch, so the camouflage texture that
identifies it is gone.

Test before building anything: embed crops of V1 around the backpack and
compare with the query. The score rises steadily with the backpack's size in
the model input. It first beats the wrong answer reliably at about **38 px**
(36 px: −0.027 at 30 s; 38.5 px: −0.003 to +0.014; 46 px: +0.04 to +0.05,
checked at 20, 30 and 40 s).

Prediction (written first): adding close-up views will move Q06 to V1. Q11
and Q07 may gain. Q13 (an action) will not be fixed. Max-pooling over more
crops risks regressions on scene-level queries, at about 3× indexing cost.

**Outcome against the prediction:**

| predicted | observed |
|---|---|
| Q06 moves to V1 | ✓ with every grid variant (all top 3 in V1 after the change) |
| Q11 may move to V4 | ✗ still V2: the person is large enough, but "green shoes, high bun" are each a few pixels |
| Q13 not fixed | ✓ in substance: the chosen 9.5 s frame is mid-rise, but it beats a *seated* frame by 0.001, which is luck |
| regressions from max-pooling | ✓ and worse than expected: with the 540 grid, Q08 jumped to V4 (a close-up of V4's snack table with cans matched "drink dispensers on a table" better than the real V3 table, because the crop had lost "near the gym bleachers"); Q10 and Q12 also broke |
| ≈3× cost | 2.2× indexing time (10 views instead of 4, not 12) |

### What was built

- `vidret/views.py`: views are now groups. `grid640` adds about 6 squares of
  640 px tiling the frame (2 rows × 3 on 1920 × 1080). The backpack becomes
  about 39 px tall, just over the 38 px threshold. 540 px would give about 46 px
  but caused the context regressions above, even with fusion (10/8).
- **Fusion** (`Index.frame_scores`): `score = scene + w · max(local − scene, 0)`,
  w = 0.5, where scene = best of whole frame / 1080 tiles and local = best
  close-up. A close-up can add evidence to a frame whose scene already fits,
  but it can no longer win on its own. This is what removed the Q08
  regression. An index without grid views scores exactly as in checkpoint 1
  (checked: identical answers).
- `--local-weight` flag (0 = ignore close-ups, 1 = plain max), and
  `--views pad+tiles+grid640` as the new default. The interface is unchanged.

### Before / after

`results/cp2/before_after_top3.jpg` shows, per query, the same top-3 ranked
evidence frames from the old views (left) and new views (right), re-decoded
from the MP4s (green = strict window, amber = lenient only, red = wrong).

| | lenient | strict | fixed | broken |
|---|---|---|---|---|
| before | 10/13 | 8/13 | | |
| after | 11/13 | 11/13 | Q06, Q12, Q13 | Q10 (lenient hit at 0.0 s lost) |

**Regressions on the earlier queries (Q01–Q05):** none in the top-1 answers.
Margins shrank slightly (Q04 0.068 → 0.063, Q05 0.023 → 0.020): the close-up
bonus adds some noise to every frame. **Q10** ("red top … to the left of the
entire block of chairs") now picks frames where the person is *among* the
chairs. Close-ups find "red top + chairs" and ignore "to the left of", a
spatial relation that one crop cannot check.

### Cost

| | before | after |
|---|---|---|
| indexing (4 videos, 240 s video) | 40.9 s | 90.8 s |
| index size | 3.05 MB | 7.63 MB |
| peak RAM (RSS) index / search | 1.24 / 1.23 GB | 1.24 / 1.24 GB |
| warm query | 7.8 ms | 8.1 ms |

Apple M4, MPS. RAM is dominated by the model weights. Query cost barely moves
(4,800 vs 1,920 dot products).

### Alternative that failed: a higher-resolution model

SigLIP B/16 at **384 px** input with the old 4 views: **8/13 lenient, 7/13
strict**, worse than the baseline, at 2.7× the encode time (99 s). Q06 stayed
in V2: at 384 px the backpack is still only about 36 px in a tile. Close-up
views beat a bigger input, both on accuracy and on cost.

### Caveats

- **Tuned on the test set.** 14 fusion/grid settings and 7 variants were tried
  on only 13 queries, with hand labels written during development. The neighbours of the chosen setting
  (w = 0.3 / 0.7) score 10/10, so it is not a single spike, but expect less on
  unseen queries.
- **Thin margins.** Q06 +0.001 (strict), Q12 +0.005, Q13 +0.002: one frame's
  noise away from flipping. Q13 especially should be treated as unsolved.
- **The 640 grid is at the edge** of the measured recognition size for an
  object like Q06's backpack. Smaller objects (or a lower-resolution camera)
  would need the 540 grid or detector-guided crops.

### Tests

- `tests/test_small_objects.py` (the investigated failure). With a synthetic
  frame and a 90 × 110 px object where the backpack is: the checkpoint-1 views
  keep it under the measured 38 px (documents the miss), the default views
  keep it ≥ 38 px, and every pixel of 1920×1080, 1920×1072 and 1280×720
  frames is covered by some grid view. An end-to-end check (Q06 → V1) runs
  when a local index exists. It **failed on the checkpoint-1 index and passes
  on the new one**.
- `tests/test_query.py` (checkpoint 1's parser tests), still passing.

### Next

Q10/Q11/Q13 need things a single global embedding per crop does not give:
spatial relations, small attributes and motion. Natural next steps are a person
detector to crop each person at full resolution (Q11), relative-position checks
between detected objects (Q10), and comparing a frame with frames 1–2 s later
for actions such as "getting up" (Q13).

## Checkpoint 1: find the moment

(Unchanged from the checkpoint-1 submission; numbers refer to V1–V2 only.)

### Result

| id | answer | checked by eye on the contact sheet |
|---|---|---|
| Q01 | V1 @ 16.0 s | waiting room, several rows of black benches ✓ |
| Q02 | V2 @ 17.5 s | white coach mid-crossing, foreground of the lot ✓ |
| Q03 | V2 @ 35.5 s | cyclist riding beside the red SUV / parked cars ✓ |
| Q04 | V1 @ 14.0 s | people seated on the pink bench by the back windows ✓ (low score, see below) |
| Q05 | V2 @ 56.5 s | single pedestrian walking left in the foreground; bus and cyclist gone ✓ |

`results/contact_sheet.jpg` shows these frames. They are re-decoded from the MP4
at the reported timestamp, not taken from the index, so the sheet also checks
the timestamps. `results/topk_sheet.jpg` shows the 4 best distinct moments per
query (at least 3 s apart), for inspecting near-misses.

### Pipeline

```
MP4 ──PyAV decode──► frame every 0.5 s (PTS time) ──► 4 views ──► SigLIP image encoder ──► L2-normalised
                                                                                         float16 [N×768] ─┐
query ──strip "Find/Show"──► split before/after clause ──► SigLIP text encoder ──► cosine ◄───────────────┘
      ──► frame score = max over its views ──► (optional time constraint) ──► argmax ──► video_id, time_s
```

### 1. Sampling strategy and timestamps

**2 frames per second, uniform, using each frame's presentation timestamp.**

- *Why uniform:* these are fixed surveillance cameras. Shot-change or
  keyframe sampling would return almost nothing, because the scene never cuts;
  what matters is small things entering and leaving. Uniform sampling has no
  blind spots and costs a known amount per minute.
- *Why 2 fps:* the shortest events here last 7–10 s (bus in the foreground
  14–21 s, cyclist 29–38.5 s). At 2 fps each event gets ≥ 14 samples, and the
  reported time is at most 0.5 s from the best possible frame. 1 fps would
  still catch them; 2 fps leaves room for faster events in unseen clips, and
  indexing stays under 20 s for 2 minutes of video. Cost is linear in fps.
- *Timestamps:* every frame is decoded (H.264 inter-frames need that anyway),
  and the first frame at or after each 0.5 s mark is kept. `time_s` is
  `(pts − stream.start_time) × time_base`, which is exact even under variable
  frame rate, rather than `frame_index / fps`. Both supplied clips have
  `start_time = 0`, 30 fps, 1920×1080 and 60.0 s, so times equal player time.
  The contact sheet seeks to each reported time and re-decodes the frame; all
  five matched (any mismatch over 0.05 s would be flagged on the tile).
- *Alternatives considered:* motion-triggered sampling (frame differencing)
  would spend compute only when something moves, which would be good for long
  static footage but adds a threshold to tune. Keyframe-only decoding is fast
  but the GOP spacing is uncontrolled. Video-native encoders (e.g. X-CLIP,
  VideoCLIP) model motion but return clip-level, not frame-level, answers.

### 2. What the model sees: views

The stock CLIP/SigLIP preprocessing resizes the short side to 224 and then
**centre-crops**. On a 1920×1080 frame that keeps the middle 1080×1080 and
discards 44 % of the width. In V2 the bus enters from the left edge and the
pedestrian leaves at the left edge, exactly the parts that get cut.

Each sampled frame is therefore embedded as 4 views:

- `pad`: the whole frame letterboxed to a square, so nothing is cut.
- `tile0/1/2`: left, centre and right squares of side 1080 (overlapping),
  giving small objects 1.8× more pixels than in `pad`. The cyclist is about
  120 px tall in the 1080p source, which becomes about 25 px in a tile and
  only 14 px in `pad`.

The frame score is the max over views. Measured effect (strict windows,
`results/experiments.md`): for SigLIP, `center` 4/5 and `pad` 4/5, while
`tiles` and `pad+tiles` 5/5. The effect depends on the model: for CLIP B/32,
the stock `center` crop happened to score best (5/5 vs 4/5), which is one more
reason the final choice was made per model, not per view. `pad` is kept
alongside the tiles as a guard for objects that straddle tile borders or fill
the frame. Cost: 4× the image encodes.

### 3. Model choice

Candidates, all via OpenCLIP, all scored against hand labels I made by
watching the storyboards (`dev/labels.json`, development-only, never read by
`main.py`):

| model (weights) | strict hits, pad+tiles | video margin | encode time, 1200 imgs |
|---|---|---|---|
| CLIP ViT-B/32 (`openai`) | 4/5 | +0.072 | 11.7 s |
| CLIP ViT-L/14 (`openai`) | 4/5 | +0.088 | 78.2 s |
| **SigLIP ViT-B/16 (`webli`)** | **5/5** | **+0.122** | 25.7 s |

"Video margin" is the best score in the correct video minus the best score in
the other video, averaged over queries. It measures how decisively the model
separates scenes. SigLIP B/16 wins on both accuracy and margin, at a third of
L/14's cost, so it is the default. SigLIP SO400M was planned, but its 3.5 GB
download stalled twice and I dropped it rather than spend the time. Full tables:
`results/experiments.md`.

Why SigLIP plausibly does better here: it is trained with a per-pair sigmoid
loss instead of CLIP's batch softmax, and on WebLI, a far larger web image–text
corpus than CLIP's 400 M pairs. That is a hypothesis, not something tested
here. Both encoders are otherwise used exactly as in the CLIP paper: two
towers, a shared space, cosine similarity.

Also tried, and not adopted:

- **Prompt ensembling** (averaging the query in 4 templates such as "a CCTV
  frame showing …"): it lowered the margin for every model and cost SigLIP one
  strict hit. These queries are already full sentences, so templates mostly
  add noise. Off.
- **Temporal smoothing** of scores (5-frame moving average): it moved the
  chosen frame within the same event, but total hits were identical with and
  without it across all 48 configurations. Off.

### 4. Index on disk

`index/manifest.json` (model, weights ID, library versions, sampling, device,
timings), `index/items.json` (`video_id`, `time_s` and view per row), and
`index/embeddings.npy` (float16, L2-normalised). The search process loads only
these files plus the model. Exact brute-force search is used: 960 × 768
vectors is ≈ 0.7 M multiply-adds per query. An ANN index (FAISS / HNSW)
only becomes worthwhile around 10⁶ frames.

### 5. Score

`score` is the cosine similarity between the query text embedding and the
chosen frame's best view, in [−1, 1]. It ranks frames for one query under one
model. It is **not** a probability, and SigLIP's raw cosines are small (the
sigmoid's learned bias is not applied), so 0.09 vs 0.19 means "weaker match",
not "9 % sure". It is not yet calibrated for a NOT_FOUND threshold. Every query
here is answerable, so every status is `FOUND`.

### 6. Measurements (final config)

| | value |
|---|---|
| model / weights | OpenCLIP `ViT-B-16-SigLIP`, pretrained `webli`, HF `timm/ViT-B-16-SigLIP` (revision `41f57576…`) |
| libraries | open_clip 4.3.0, torch 2.16.0, PyAV 19.1.0, Python 3.12 |
| device | Apple M4, 16 GB, PyTorch MPS backend |
| frames processed | 240 (2 videos × 60 s × 2 fps), 960 embeddings (4 views each) |
| index size | 1.52 MB (embeddings 1.47 MB float16 + items 50 KB + manifest 1 KB) |
| indexing time | 19.94 s (decode + views 2.2 s, encode 17.69 s); model load 4.69 s extra |
| warm query latency | 9.69 ms mean, 20.31 ms max (MPS); incl. text encoding and, for Q05, 2 extra reference encodings |
| same on CPU only | indexing 32.2 s, warm query 23.7 ms, identical answers |

Source (in the checkpoint-1 snapshot `c166c9d`): `results/index_manifest.json` and `results/search_stats.json`. CPU
numbers from `--device cpu` on the same machine.

### 7. A weak / surprising result: Q05, and a testable explanation

> *Show a pedestrian walking left across the foreground after the bus and bicycle are gone.*

**Observation.** With the whole sentence embedded, CLIP B/32 picks **V2 @
35.5 s**, a frame with the *cyclist*. That is the opposite of the question.

**Hypothesis.** Contrastive image–text encoders behave largely as
bag-of-concepts matchers. They have no notion of "after … gone" (negation and
time order), so naming the bus and bicycle *adds* similarity to frames that
contain them.

**Test.** Embed the parts separately and compare V2's best score inside each
event window (`dev/q05_probe.py <index> pad,tile0,tile1,tile2`):

| text embedded | CLIP B/32: bus / bike / walk windows | SigLIP B/16: bus / bike / walk |
|---|---|---|
| full sentence | 0.236 / **0.251** / 0.248 → picks 35.5 s ✗ | 0.121 / 0.128 / **0.130** → 58.5 s, margin 0.002 |
| without the clause | 0.225 / 0.235 / **0.249** → 56.0 s ✓ | 0.076 / 0.089 / **0.119** → 56.5 s, margin 0.030 |
| clause only ("the bus and bicycle") | **0.258** / 0.253 / 0.223 → 17.5 s | **0.095** / 0.091 / 0.061 → 19.0 s |

The prediction holds for both models. Adding the clause raises the bus and
bike windows (SigLIP: +0.045 and +0.039) far more than the walking window
(+0.011). On B/32 that flips the answer; on SigLIP the right answer survives
only by 0.002 instead of 0.030.

**Fix (generic, not answer-specific).** `vidret/query.py` splits off
`after/before … (gone|left|appears|…)` clauses with regular expressions. Only
the main clause is embedded. Each referenced thing ("a bus", "a bicycle")
gets its own score curve per video; the frame where that curve falls back
below halfway between its median and its peak counts as "gone". Answers are
restricted to after the latest such time. Bare "after X" / "before X" is only treated as time
when X contains an event verb ("after the bus *passes*"), so "standing before
a door" or "running after a ball" are left alone (`tests/test_query.py`). For V2 this estimates "gone" at
36.0 s (the cyclist actually leaves at about 39 s: early, but on the right side
of the walk). With it, B/32 goes 4/5 → 5/5 and SigLIP keeps 56.5 s with the
clause no longer pulling towards the distractors. `--no-temporal` turns it off.

**Known limits of this fix:** the "gone" estimate is a heuristic on similarity
curves. It will be wrong if the referenced object is never visible, or if it
returns later. "Walking *left*" is still not verified. A single frame has no
direction, so a pedestrian walking right would score the same. A motion check
(track the person's x-position across neighbouring frames) is the natural next
step.

### 8. Other things the inspection showed

- **Q04 has the weakest evidence.** Its score is 0.093, and the top 4 moments
  are flat (0.086–0.093), because the pink bench is a small, distant region and
  people sit on it for the whole clip. The answer is right, but the model is
  mostly matching "indoor room with benches". Test: a crop of only the
  back-window region should score far higher for this query than the full
  frame. A region-level index (more, smaller tiles, or detector boxes) would
  make "pink bench" a first-class match.
- **Q03 confuses walking with cycling at small scale.** The 3rd-best moment is a
  plain pedestrian (49 s, score 0.125 vs 0.152 for the real cyclist). At
  about 25 px tall even in a tile, the bicycle is only a few pixels thick.
- **Q01/Q04 are not discriminated *within* V1.** The whole clip matches,
  which is correct for these questions, but the chosen second (16 s vs 14 s) is
  essentially arbitrary.

### 9. Limitations / next steps

- `status` is always `FOUND`. A calibrated threshold (or a per-query
  comparison against a "nothing relevant" baseline) is needed for NOT_FOUND.
- No motion or direction reasoning; one frame per decision.
- Small objects are the main accuracy risk; finer tiling or a detector-guided
  crop index would help at proportional cost.
- Hand labels exist only for these 5 queries, so model selection on 5 queries
  is a weak signal. The margins are reported so the choice is not purely
  hit-count based.
