# Checkpoint 2 — variant comparison (13 queries, V1–V4)

All variants use SigLIP ViT-B/16 (`webli`), 2 fps, the temporal parser and plain
prompts, scored against `dev/labels.json` (hand labels; development only).
Lenient = right video and inside the labelled window. Strict = inside the
tighter window. `~` = lenient only, `✗` = wrong. All view variants were scored
from one index that stored every view (`--views all`), so they share the same
frames and embeddings.

## Views and fusion

| variant | views/frame | lenient | strict | Q06 | Q08 | Q10 | Q11 | Q12 | Q13 |
|---|---|---|---|---|---|---|---|---|---|
| **before**: pad + tiles (checkpoint 1) | 4 | 10 | 8 | ✗ V2 | ✓ | ~ | ✗ | ~ | ✗ |
| centre crop only | 1 | 9 | 7 | ✗ | ✓ | ✗ | ✗ | ~ | ✗ |
| + 540 grid, max over views | 12 | 8 | 7 | ✓ | ✗ V4 | ✗ | ✗ | ✗ | ✗ |
| + 640 grid, max over views | 10 | 10 | 9 | ~ | ✓ | ✗ | ✗ | ✓ | ✗ |
| + 540 grid, fused w=0.5 | 12 | 10 | 8 | ✓ | ✓ | ✗ | ✗ | ~ | ✗ |
| **after**: + 640 grid, fused w=0.5 | 10 | **11** | **11** | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ |
| SigLIP B/16-**384**, pad + tiles | 4 | 8 | 7 | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ |

Fusion: `score = scene + w · max(local − scene, 0)`, where scene = best of
pad/tiles and local = best grid view. Fusion weight sweep (640 grid): w = 0.3
→ 10/10, **0.5 → 11/11**, 0.7 → 10/10, 1.0 (= max) → 10/9. Full sweep in
`dev/fusion_probe.py`. Q01–Q05 stay correct in every fused setting.

## Margins (best frame in the strict window − best frame elsewhere)

From `margins.txt`. Positive means the right moment ranks first; the size
shows how safely.

| id | before | after | |
|---|---|---|---|
| Q01 | +0.057 | +0.057 | |
| Q02 | +0.016 | +0.015 | |
| Q03 | +0.002 | +0.002 | |
| Q04 | +0.068 | +0.063 | small erosion |
| Q05 | +0.023 | +0.020 | small erosion |
| Q06 | −0.019 | +0.001 | fixed (all top 3 now in V1) |
| Q07 | +0.185 | +0.177 | |
| Q08 | +0.027 | +0.022 | |
| Q09 | +0.069 | +0.069 | |
| Q10 | −0.009 | −0.007 | still wrong; lenient hit lost |
| Q11 | −0.018 | −0.019 | still wrong video |
| Q12 | −0.001 | +0.005 | fixed |
| Q13 | −0.001 | +0.002 | "fixed" by 0.001 over a seated frame: luck |

## Cost (4 videos, 240 s of video, Apple M4 / MPS, measured)

| | before (4 views) | after (10 views) |
|---|---|---|
| indexing time | 40.9 s | 90.8 s (2.2×) |
| encode time | 36.4 s | 86.0 s |
| index size | 3.05 MB | 7.63 MB (2.5×) |
| peak RAM, index / search | 1.24 / 1.23 GB | 1.24 / 1.24 GB |
| warm query latency | 7.8 ms | 8.1 ms |

Peak RAM is process RSS (`/usr/bin/time -l`) and is dominated by the model
weights. GPU (MPS) allocations are not included. SigLIP-384 with only 4 views
cost more than the chosen variant (99 s encode) and scored worse.
