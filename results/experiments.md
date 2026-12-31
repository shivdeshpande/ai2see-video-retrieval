# Experiment tables

Generated from `results/experiments.json` (tools/experiment.py) and `results/analysis.json` (tools/analyze.py).
All runs: 2 fps, Apple M4 (MPS), temporal parser on, plain prompts unless stated. Labels: `dev/labels.json` (hand-made, dev only).

## Model x view (strict windows)

| model | views | strict hits | loc. margin | video margin | answers (✗ = outside strict window) |
|---|---|---|---|---|---|
| ViT-B-16-SigLIP:webli | center | 4/5 | +0.0171 | +0.1186 | Q01:V1@11.5 Q02:V2@17.5 Q03:V2@34.0✗ Q04:V1@14.5 Q05:V2@51.5 |
| ViT-B-16-SigLIP:webli | pad | 4/5 | +0.0098 | +0.1047 | Q01:V1@9.5 Q02:V2@17.5 Q03:V2@32.5✗ Q04:V1@24.0 Q05:V2@49.5 |
| ViT-B-16-SigLIP:webli | tiles | 5/5 | +0.0134 | +0.1250 | Q01:V1@16.0 Q02:V2@17.5 Q03:V2@35.5 Q04:V1@14.0 Q05:V2@56.5 |
| ViT-B-16-SigLIP:webli | pad+tiles | 5/5 | +0.0134 | +0.1221 | Q01:V1@16.0 Q02:V2@17.5 Q03:V2@35.5 Q04:V1@14.0 Q05:V2@56.5 |
| ViT-B-32:openai | center | 5/5 | +0.0109 | +0.0714 | Q01:V1@50.5 Q02:V2@18.0 Q03:V2@35.5 Q04:V1@18.5 Q05:V2@52.0 |
| ViT-B-32:openai | pad | 4/5 | +0.0100 | +0.0682 | Q01:V1@25.5 Q02:V2@18.5 Q03:V2@30.5✗ Q04:V1@3.0 Q05:V2@49.0 |
| ViT-B-32:openai | tiles | 4/5 | +0.0034 | +0.0715 | Q01:V1@47.0 Q02:V2@18.0 Q03:V2@31.5✗ Q04:V1@27.5 Q05:V2@56.0 |
| ViT-B-32:openai | pad+tiles | 4/5 | +0.0034 | +0.0715 | Q01:V1@47.0 Q02:V2@18.0 Q03:V2@31.5✗ Q04:V1@27.5 Q05:V2@56.0 |
| ViT-L-14:openai | center | 4/5 | +0.0149 | +0.0896 | Q01:V1@27.5 Q02:V2@18.0 Q03:V2@34.0✗ Q04:V1@10.5 Q05:V2@51.0 |
| ViT-L-14:openai | pad | 4/5 | +0.0147 | +0.0820 | Q01:V1@57.5 Q02:V2@20.5✗ Q03:V2@35.5 Q04:V1@37.5 Q05:V2@52.0 |
| ViT-L-14:openai | tiles | 4/5 | +0.0150 | +0.0888 | Q01:V1@43.0 Q02:V2@17.0 Q03:V2@34.0✗ Q04:V1@9.5 Q05:V2@51.0 |
| ViT-L-14:openai | pad+tiles | 4/5 | +0.0134 | +0.0875 | Q01:V1@57.5 Q02:V2@17.0 Q03:V2@34.0✗ Q04:V1@9.5 Q05:V2@51.0 |

## Prompt ensembling (pad+tiles, strict hits / video margin)

| model | plain | ensemble |
|---|---|---|
| ViT-B-16-SigLIP:webli | 5/5, +0.1221 | 4/5, +0.1116 |
| ViT-B-32:openai | 4/5, +0.0715 | 3/5, +0.0609 |
| ViT-L-14:openai | 4/5, +0.0875 | 4/5, +0.0847 |

## Temporal parser on/off (lenient windows, top-1 hits, pad+tiles, plain, no smoothing)

| model | off | on |
|---|---|---|
| ViT-B-16-SigLIP:webli | 5/5 (Q05 @ 58.5s) | 5/5 (Q05 @ 56.5s) |
| ViT-B-32:openai | 4/5 (Q05 @ 35.5s) | 5/5 (Q05 @ 56.0s) |
| ViT-L-14:openai | 5/5 (Q05 @ 51.0s) | 5/5 (Q05 @ 51.0s) |

## Indexing cost (all 5 views stored, 240 frames = 1200 images)

| model | dim | encode s | index bytes |
|---|---|---|---|
| ViT-B-32:openai | 512 | 11.73 | 1,292,088 |
| ViT-B-16-SigLIP:webli | 768 | 25.71 | 1,906,488 |
| ViT-L-14:openai | 768 | 78.15 | 1,906,488 |

Temporal smoothing (`--smooth 2`, a 5-frame moving average) moved the chosen frame in 38 of 48 configurations, but only within the same event: total hits were identical with and without it (lenient 232/240, strict 184/240 over all 48 configs). It adds no accuracy here, so it is off by default.
SigLIP SO400M-14-384 was planned but not run: its 3.5 GB weight download stalled twice on this connection.
