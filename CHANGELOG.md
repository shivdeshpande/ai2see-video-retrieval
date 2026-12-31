# Changelog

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
