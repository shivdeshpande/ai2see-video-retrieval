# Agent log

I used a coding agent for implementation and experiments. I gave it the
assessment brief and steered it through the steps below. Each entry gives the
instruction, the check that was run, and the decision that followed. Private
chat transcripts are not included.

## Required entry

- **Instruction:** "Build a semantic retrieval baseline that indexes each video
  once and returns one frame per query; choose the model yourself."
- **Check:** before trusting any model ranking, the agent rendered 2-second and
  1-second storyboards of both clips (`tools/storyboard.py`) and wrote
  time-window labels by looking at them (`dev/labels.json`). Every configuration was then scored
  against those labels (`tools/experiment.py`, `tools/analyze.py`). The final
  five answers were also checked by eye on `results/contact_sheet.jpg`. Its
  frames are re-decoded from the MP4 at the reported timestamp, which also
  checks the time mapping.
- **Decision:** the lenient labels saturated (every config 5/5 once the
  temporal fix was in), so they could not separate models. I added stricter
  windows and margin metrics. Those picked SigLIP ViT-B/16 + pad+tiles views
  (only config at 5/5 strict, largest video margin) over CLIP ViT-L/14, which
  was also 3× slower to index.

## Other checks that changed the outcome

| # | What looked off | Check run | Decision |
|---|---|---|---|
| 1 | Stock CLIP preprocessing centre-crops, dropping 44 % of a 16:9 frame; the bus and pedestrian enter and exit at the edges | Compared `center` / `pad` / `tiles` / `pad+tiles` views on the same index | Use `pad+tiles` (4 views, max-pooled); the effect depends on the model, so it was chosen jointly with the model |
| 2 | Q05 returned the *cyclist* frame (35.5 s) with CLIP B/32 | Probe: embed the full query, the query without "after … gone", and the clause alone (`dev/q05_probe.py`) | Confirmed the clause pulls toward bus/bike frames; added a generic before/after parser that turns it into a time constraint |
| 3 | After the change, `plain` vs `ensemble` margins were identical to 4 decimals for one view | Printed per-query values | Coincidence of averages; per-query values differed, so the harness was fine |
| 4 | Agent's first write-up said "smoothing never changes an answer" | Counted per-config answer changes | It changed the chosen frame in 38/48 configs but never correctness (232/240 lenient, 184/240 strict, both ways). Text corrected; smoothing left off |
| 5 | The Q05 probe reported the clause made no difference on SigLIP | Noticed the probe used the searcher's default temporal parsing, so "full" was already parsed | Fixed the probe to embed raw text. Real result: the clause cuts SigLIP's margin 15× (0.030 → 0.002) and flips CLIP B/32. NOTES now says the parser is a robustness fix, not what makes Q05 correct on SigLIP |
| 6 | Notes claimed the cyclist was "~60 px tall" | Cropped the full-resolution frame and measured | ~120 px in source, ~25 px per tile, ~14 px in `pad`; numbers fixed |
| 7 | Parser review: bare "after/before X" would fire on "standing before a door" | Wrote `tests/test_query.py` with spatial and descriptive negatives | Bare after/before now requires an event verb; tests pass |
| 8 | Output `id` was always cast to a string | Ran a query file with an integer id | IDs are now echoed exactly as given |

## Checkpoint 2

- **Instruction:** "Run the frozen baseline on the new queries before editing
  any code, examine one miss in the original footage, predict the effect of
  one change, then build and evaluate it."
- **Check:** the frozen commit `c166c9d` was run from a separate git worktree
  (not the working copy), so the baseline could not pick up any edits. For the
  Q06 miss, crops of the original frame around the backpack were embedded at
  six sizes to test "too small to see" *before* any code changed. The score
  rose steadily with size. The prediction was written to
  `results/cp2/PREDICTION.md` before the change was built.
- **Decision:** add close-up views. Then, because plain max-pooling over
  close-ups broke Q08 (a crop of the wrong scene won), fuse close-ups with the
  scene score instead of letting them win on their own.

| # | What looked off | Check run | Decision |
|---|---|---|---|
| 9 | New code might not reproduce the baseline | Ran the new code with checkpoint-1 views on all 4 videos and diffed against the frozen answers | Identical, so before/after compare only the change |
| 10 | 540 grid fixed Q06 but dropped to 8/13 | Looked at the new Q08 answer: a close-up of V4's snack table with cans | Diagnosed lost scene context; tried fusion rules (`dev/fusion_probe.py`) |
| 11 | Best fusion setting looked too good (11/11) | Checked its neighbours (w = 0.3 / 0.7 → 10/10) and per-query margins | Kept it, but documented thin margins and the tuning-on-test-set risk |
| 12 | Q13 counted as "fixed" | Read the before/after sheet: the #2/#3 frames are seated, 0.001 behind | Reported as luck, not a fix (matches the prediction) |
| 13 | Test threshold (40 px) was failing the chosen 640 grid (38.9 px) | Re-measured the recognition size at 7 crop sizes × 3 times | Threshold set from data (~38 px) instead of bending the test; 640 grid noted as "at the edge" |
| 14 | Prediction table assumed a 100 px backpack | Measured the box: 110 px | Added an erratum to PREDICTION.md rather than editing it after the fact |
| 15 | Shell mangled `$I:grid540` (a zsh modifier) | Error showed path `B16_allid540` | Quoted as `${I}`; not a code bug |
| 16 | Higher-resolution model looked like the obvious fix | Indexed SigLIP B/16-384 and scored it | Worse (8/7) and slower; recorded as a negative result |

## Infrastructure decisions

- A remote A100 server was tried for speed. The Mac-to-server link was about
  170 KB/s and pip hit a transient DNS failure, so it was cancelled.
  Everything ran locally on an Apple M4 (MPS); CPU-only timing was also
  measured.
- SigLIP SO400M was planned, but its 3.5 GB download stalled twice. Dropped and
  recorded in NOTES rather than retried indefinitely.
