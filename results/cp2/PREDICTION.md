# Checkpoint 2 — miss analysis and prediction (written before changing any code)

## Frozen baseline on all 13 queries

Commit `c166c9d` (checkpoint 1), unchanged, run on V1–V4:
`results/cp1_baseline/` (answers, stats, manifest, contact sheet, top-4 sheet).
Against the dev hand labels: **10/13 lenient, 8/13 strict**. Outright misses:
Q06 (wrong video), Q11 (wrong video), Q13 (seated frame, not getting up).

## The miss examined: Q06

> *Find a camouflage-pattern backpack resting on a black bench.*

Baseline answer: **V2 @ 14.0 s, score −0.022**, a parking-lot frame. There is no
bench or backpack anywhere in V2. In the original footage the backpack sits on
the black bench at the back right of **V1** (centre ≈ (1495, 345) px, about
90 × 110 px of a 1920 × 1080 frame). It is visible for the whole minute and
only briefly blocked by passers-by.

**Why it was missed (hypothesis): it is too small in what the model sees.**
The index embeds the whole frame (1920 → 224 px) and three 1080-px tiles
(1080 → 224 px). The backpack becomes about 12 px and 21 px tall, roughly one
ViT patch (16 px), so the camouflage texture, which is the distinctive part of
the query, cannot be represented. With no real match anywhere, the
highest-scoring frame is effectively noise: a negative score in the wrong video.

**Check already run (crops of V1 @ 30 s around the backpack, same model):**

| backpack height in model input | sim(Q06) |
|---|---|
| 12 px (pad) | −0.060 |
| 21 px (1080 tile) | −0.068 |
| 31 px (720 crop) | −0.027 |
| 41 px (540 crop) | **+0.048** |
| 62 px (360 crop) | +0.113 |
| 93 px (240 crop) | +0.165 |

The score rises monotonically with object size and crosses the baseline
winner (−0.022) between 31 and 41 px.

## Prediction for one change

**Change:** add a finer grid of 540-px tiles (2 rows × 4 columns) to the views
of every frame, keeping the existing pad + 3 tiles. Score a frame as the max
over all its views, as before.

**Predicted effect:**
1. Q06 moves to **V1**, at a frame where the backpack is unblocked, with a
   score of about +0.03 to +0.06. That is lower than the clean crop above,
   because a grid tile is not centred on the backpack and holds other clutter.
2. Q11 (small person details: bun, green shoes) and Q07 (hydrant, about 40 px)
   should gain score; Q11 may move to V4.
3. Q13 ("getting up from the chair") will **not** be fixed. It is an action
   that one frame cannot separate from "sitting" or "standing next to the
   chair", so more pixels do not help.
4. Risk: 12 views instead of 4 gives max-pooling 3× more chances to find a
   spurious match, so a regression on Q01–Q05 is possible, most likely on
   scene-level queries (Q01, Q04), where a crop can look like a different
   scene. Index cost should grow about 3× (encode time scales with the image
   count).

## Erratum (added after the experiment)

The "backpack height in model input" column above assumed the backpack is
100 px tall. The measured box is 110 px (y 290–400), so each value is 10 %
higher (for example 41 → 45 px for the 540-px crop). The similarity scores are
unaffected. A finer re-measurement (NOTES, checkpoint 2) puts the point where
the backpack beats the wrong answer at about 38 px.
