# Notes — Checkpoint 1: find the moment

## Result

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

## Pipeline

```
MP4 ──PyAV decode──► frame every 0.5 s (PTS time) ──► 4 views ──► SigLIP image encoder ──► L2-normalised
                                                                                         float16 [N×768] ─┐
query ──strip "Find/Show"──► split before/after clause ──► SigLIP text encoder ──► cosine ◄───────────────┘
      ──► frame score = max over its views ──► (optional time constraint) ──► argmax ──► video_id, time_s
```

## 1. Sampling strategy and timestamps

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

## 2. What the model sees: views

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

## 3. Model choice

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

## 4. Index on disk

`index/manifest.json` (model, weights ID, library versions, sampling, device,
timings), `index/items.json` (`video_id`, `time_s` and view per row), and
`index/embeddings.npy` (float16, L2-normalised). The search process loads only
these files plus the model. Exact brute-force search is used: 960 × 768
vectors is ≈ 0.7 M multiply-adds per query. An ANN index (FAISS / HNSW)
only becomes worthwhile around 10⁶ frames.

## 5. Score

`score` is the cosine similarity between the query text embedding and the
chosen frame's best view, in [−1, 1]. It ranks frames for one query under one
model. It is **not** a probability, and SigLIP's raw cosines are small (the
sigmoid's learned bias is not applied), so 0.09 vs 0.19 means "weaker match",
not "9 % sure". It is not yet calibrated for a NOT_FOUND threshold. Every query
here is answerable, so every status is `FOUND`.

## 6. Measurements (final config)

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

Source: `results/index_manifest.json` and `results/search_stats.json`. CPU
numbers from `--device cpu` on the same machine.

## 7. A weak / surprising result: Q05, and a testable explanation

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

## 8. Other things the inspection showed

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

## 9. Limitations / next steps

- `status` is always `FOUND`. A calibrated threshold (or a per-query
  comparison against a "nothing relevant" baseline) is needed for NOT_FOUND.
- No motion or direction reasoning; one frame per decision.
- Small objects are the main accuracy risk; finer tiling or a detector-guided
  crop index would help at proportional cost.
- Hand labels exist only for these 5 queries, so model selection on 5 queries
  is a weak signal. The margins are reported so the choice is not purely
  hit-count based.
