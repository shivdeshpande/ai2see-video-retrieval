# Reuse policy trade-off (checkpoint 4)

Same session, device (Apple M4, MPS), videos V1–V4, 2 fps, 10 views per frame,
24 public queries. One index per policy; answers scored with
`tools/score_answers.py`.

| policy | encoded / reused views | indexing time | right (24) | answers moved vs none | outcome changes vs none | reused-embedding cosine to the true one |
|---|---|---|---|---|---|---|
| none | 4800 / 0 | 85.3 s | 20 | — | — | — |
| strict | 3497 / 1303 (27%) | 69.9 s | 20 | 2: Q07 8.5→44.0 s, Q08 30.5→12.0 s (static objects, both still in window) | 0 | min 0.970, median 0.994 |
| mean2 | 1266 / 3534 (74%) | 28.9 s | 20 | 15 | Q13 correct→wrong, Q06 correct→lenient only, Q10 wrong→correct | min 0.900, median 0.992; 33 rows < 0.95 |

"Right" hides the damage from mean2: the total stays 20 only because Q10
became right by chance while Q13 was lost. Q13 ("getting up from the chair")
depends on a small body movement, which a mean-difference gate does not see.

Files: `tradeoff_answers_{none,strict,mean2}.json`,
`tradeoff_manifest_{none,strict,mean2}.json`.

Timing runs for the final baseline/final comparison are in `benchmark.json`
(`tools/benchmark.py`). Its repeated builds measured 88.0 s (none) and 70.4 s
(strict), medians of 2.
