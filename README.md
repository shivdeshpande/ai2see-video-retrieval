# Semantic video retrieval — find the moment

Natural-language search over a folder of silent videos. Each video is indexed
once (sampled frames → image embeddings saved to disk), and each question
returns the single best frame: video ID + timestamp in seconds from the start
of that MP4.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ (tested on 3.12). GPU is used automatically when present
(CUDA, or Apple MPS); otherwise CPU. Model weights are downloaded from the
Hugging Face Hub on first use and cached.

## Run

```bash
python main.py index  --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

`search` loads the saved index and the model (to encode the query text); it
never opens the videos. Videos are found by extension (`.mp4 .mov .mkv .avi .m4v .webm`)
and the file stem is the `video_id`.

Input: JSON array of `{"id", "text"}`. Output: one item per input, same order:

```json
[{"id": "Q02", "status": "FOUND", "video_id": "V2", "time_s": 17.5, "score": 0.1123}]
```

**`score`** is the cosine similarity between the query's text embedding and the
chosen frame's best view embedding (max over views), in [-1, 1]. It only ranks
frames for one query under one model; it is not a probability, and absolute
values differ by model (SigLIP scores are lower than CLIP's for an equally good
match).

Optional flags: `index --model/--pretrained/--fps/--views/--device`,
`search --prompts plain|ensemble --smooth N --report stats.json`. See
`python main.py index -h`.

## What is in the repo

| Path | What |
|---|---|
| `main.py` | the two commands |
| `vidret/sampling.py` | decoding + timestamped frame sampling (PyAV) |
| `vidret/encoder.py` | OpenCLIP model wrapper, frame views (pad / tiles) |
| `vidret/indexer.py` | builds the on-disk index + manifest with timings |
| `vidret/query.py` | splits before/after clauses off a query |
| `vidret/searcher.py` | scoring, temporal constraint, answer selection |
| `tools/contact_sheet.py` | contact sheet of answers, or top-k per query |
| `tools/storyboard.py` | timestamped storyboard used to hand-label dev data |
| `tools/experiment.py`, `tools/analyze.py` | model / config comparison |
| `tests/test_query.py` | parser and query-cleaning checks (`python tests/test_query.py`) |
| `dev/q05_probe.py` | the Q05 diagnosis in NOTES §7 |
| `dev/labels.json` | development-only hand labels (never read by `main.py`) |
| `results/` | answers, contact sheets, experiment tables |
| `NOTES.md` | design choices, measurements, failure analysis |
| `AGENT_LOG.md` | how the coding agent was directed and checked |
| `CHANGELOG.md` | changes per checkpoint |

## Reproduce the submitted results

```bash
python main.py index  --videos videos --out index
python main.py search --index index --queries queries.json --out results/answers.json --report results/search_stats.json
python tools/contact_sheet.py --videos videos --queries queries.json \
    --answers results/answers.json --out results/contact_sheet.jpg
python tools/contact_sheet.py --videos videos --queries queries.json \
    --index index --topk 4 --out results/topk_sheet.jpg
```

## Credits

- Footage: MEVA (Kitware / IARPA), CC BY 4.0 — see `CREDIT.txt`. Clips are not
  included in this repository.
- Models and code: [OpenCLIP](https://github.com/mlfoundations/open_clip)
  (MIT); SigLIP weights from Google (`webli`), distributed via OpenCLIP / the
  Hugging Face Hub; [PyAV](https://github.com/PyAV-Org/PyAV) for decoding.
- Method background: Radford et al., *Learning Transferable Visual Models From
  Natural Language Supervision* (CLIP), 2021; Zhai et al., *Sigmoid Loss for
  Language Image Pre-Training* (SigLIP), 2023.
- No code was copied from other projects; library usage follows their docs.
