# Visual Search for Videos

Natural-language search over video content. This repository currently implements **frame extraction**, **CLIP ViT-B/32 embeddings** (512-d), **FAISS indexing**, and **clip-level search** that returns time ranges within videos. YOLO detection and the Streamlit UI are not included yet.

The pipeline has three steps:

1. **extract**: sample frames from each video and record their metadata in SQLite.
2. **index**: encode the frames with CLIP, add the vectors to the FAISS index, then delete the frame images.
3. **search**: encode a text query with CLIP, score every indexed frame, and group matching frames into clips.

## Requirements

- Python 3.10 or later
- FFmpeg is not required; videos are read with OpenCV

## Setup

From the project root:

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Input videos

Place files in `data/videos/`. Supported formats: **MP4**, **AVI**, **MOV**.

```
data/videos/
  clip_a.mp4
  clip_b.mov
```

## Extract frames

Process every supported video in the input directory (one frame every 2 seconds by default):

```bash
python -m src.main extract --input-dir data/videos --output-dir data/processed --interval 2
```

(`python -m src.main --input-dir ...` still works; a missing subcommand is treated as `extract`.)

Process a single file:

```bash
python -m src.main extract --video data/videos/clip_a.mp4 --output-dir data/processed --interval 2
```

Arguments:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--input-dir` | `data/videos` | Directory of videos when `--video` is not set |
| `--output-dir` | `data/processed` | Directory for `frames/` |
| `--interval` | `2` | Seconds between sampled frames (must be > 0) |
| `--video` | unset | Optional path to one video file |

The CLI prints per-video progress and a summary of processed, skipped, and failed videos. Unreadable or corrupted videos are skipped; other videos still process.

Re-running `extract` only processes new videos. A video is skipped if it is already indexed, or if it is already extracted and all its frame images are still on disk. A video whose frame images are missing is extracted again.

### Output

```
data/processed/
  frames/                       # temporary: deleted after indexing
    <video_id>_f00000000.jpg
    <video_id>_f00000060.jpg
    ...
  metadata.db                   # SQLite frame metadata
```

Frame filenames include the `video_id` so two source videos cannot overwrite each other.

`metadata.db` has two tables:

- `frames`: one row per frame. `faiss_id` is the frame's row in the FAISS index.
- `indexed_videos`: the videos whose frames are already in the FAISS index.

Each frame row stores these fields:

| Field | Description |
| --- | --- |
| `frame_id` | Unique row key: `{video_id}_{frame_number}` |
| `video_id` | Stable ID from filename + path hash |
| `video_filename` | Original file name |
| `video_path` | Absolute path to the source video |
| `frame_filename` | Extracted JPEG name |
| `frame_path` | Absolute path to the JPEG |
| `frame_number` | 0-based source frame index |
| `timestamp_sec` | `frame_number / fps` |
| `duration_sec` | Source video length in seconds |
| `fps` | Original frame rate |
| `width`, `height` | Original resolution |
| `interval_sec` | Sampling interval used for this run |

## CLIP embeddings and FAISS index

Each extracted frame is encoded with **CLIP ViT-B/32** into a **512-dimensional** L2-normalized vector. Vectors are stored in a FAISS inner-product index (`IndexFlatIP`), which is cosine similarity on normalized vectors.

Build the index after extracting frames:

```bash
python -m src.main index --output-dir data/processed --index-dir data/index
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--output-dir` | `data/processed` | Directory containing `frames/` |
| `--index-dir` | `data/index` | Where the FAISS index and embeddings are written |
| `--batch-size` | `32` | Frames per CLIP batch |

This writes:

```
data/index/
  frames.faiss          # FAISS index
  frame_embeddings.npy  # (N, 512) float32 matrix, row i matches FAISS id i
  index_config.json
```

Indexing is incremental:

- **New videos:** only frames of videos that are not yet indexed are encoded and appended to the index.
- **Frame images:** after their embeddings are saved, the frame images are deleted. If encoding or saving fails, the images are kept so you can retry.
- **Removed videos:** if a source video has been deleted from disk, its vectors are removed from the index and its rows are removed from `metadata.db`. Moving or renaming a video counts as removing it and adding a new one.

To add videos, put them in `data/videos/` and run `extract` then `index` again.

To rebuild everything from scratch (for example, to re-sample with a different `--interval`), delete `data/index/` and `data/processed/metadata.db`, then run `extract` and `index`.

## Search

Encode a natural-language query with the CLIP text encoder and retrieve the best-matching videos and the clips within them:

```bash
python -m src.main search --query "a person riding a bicycle" --index-dir data/index --top-k 5
```

If `--query` is omitted, the CLI prompts for text. `--top-k` is the number of videos to return.

Every indexed frame is scored against the query. Frames scoring at least the similarity threshold are grouped into clips within each video: matching frames up to 4 seconds apart join the same clip, so one missed frame does not split it. Clips need at least 2 matching frames, and a clip's score is the average score of its frames. Videos are ranked by their best clip, and each video lists all its clips in time order.

```
Top 1 videos for "a person riding a bicycle":

1. sample.mp4  score=0.2734  clips=2
   Video: C:\videos\sample.mp4
   - clip=00:00:11–00:00:19  score=0.2734  duration=8.00s  matching frames=4
   - clip=00:01:03–00:01:07  score=0.2412  duration=4.00s  matching frames=2
```

### Similarity threshold

The threshold depends on how detailed the query is. CLIP gives short, general queries lower scores even on frames they match, and long, specific queries higher scores, so one fixed threshold misses hits for short queries and lets in false hits for long ones.

A query's complexity is its number of content words: words left after dropping filler words such as "a", "in", "the", and "with" (`STOPWORDS` in `src/search.py`).

| Complexity | Content words | Threshold | Example |
| --- | --- | --- | --- |
| simple | 1–2 | `0.22` | "trees", "construction site" |
| moderate | 3–4 | `0.25` | "man in a black jacket" |
| complex | 5+ | `0.28` | "dump truck driving through a construction site" |

Each threshold is the one with the best F1 for its complexity level in the evaluation below. To change them, edit `COMPLEXITY_THRESHOLDS` in `src/search.py`. In code, `search_query(..., threshold=0.3)` overrides the threshold for one search.

Search reads the index without changing it. If a video was deleted from disk, run `index` to drop it from search results.

You can also run the modules directly:

```bash
python -m src.index_builder
python -m src.search --query "a person riding a bicycle"
```

## Evaluation

`src/evaluate.py` measures search precision and recall against hand-annotated time ranges on a video from the [FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo) dataset. Everything is written to `data/eval/`, so the main index and `metadata.db` are never touched.

```bash
python -m src.evaluate --skip 0
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--skip` | `0` | Index of the FineVideo sample to download |
| `--eval-dir` | `data/eval` | Directory for the eval video, index, and results |
| `--no-frames` | off | Do not save each query's hit, false-alarm, and miss frame images |
| `--no-clips` | off | Do not save each query's predicted and expected video clips |

The first run downloads the video, indexes it, and writes `data/eval/queries_<skip>.json`, prefilled with the video's annotated props and blank slots. Fill in each query's text and the time ranges where it appears (`HH:MM:SS.mmm`), then run again.

Each run prints, for every query, its complexity level, the threshold used, and its frame-level precision, recall, F1, average precision, and temporal IoU, followed by macro averages, the same scores at a fixed `0.25` threshold for comparison, and a random baseline. It then tries thresholds from `0.15` to `0.35` for each complexity level and reports the best-F1 one, noting any level whose best threshold differs from `COMPLEXITY_THRESHOLDS`.

Results are saved to `data/eval/results/`:

```
data/eval/results/
  results.json                      # all scores and threshold curves
  per_query_precision_recall.png
  per_query_ap_iou.png
  precision_recall_curve.png        # one curve per complexity level
  f1_by_threshold.png               # F1 vs. threshold per complexity level
  frames/                           # tp / fp / fn frame images per query
  clips/                            # predicted / expected clips per query
```

## Tests

```bash
python -m pytest tests -q
```

The tests cover every module except `video_download.py` and `evaluate.py`. They use a fake CLIP encoder, so CLIP weights are not downloaded, and each test uses its own temporary SQLite database, so `data/processed/metadata.db` is never touched.

Indexing real frames requires `torch`, `openai-clip`, and `faiss-cpu` (see `requirements.txt`). The first CLIP run downloads ViT-B/32 weights.

## Project layout

```
data/videos/                 # put source videos here
data/processed/frames/       # extracted JPEGs (deleted after indexing)
data/processed/metadata.db   # SQLite frame metadata
data/index/                  # FAISS index + 512-d embeddings
data/eval/                   # evaluation video, index, queries, and results
src/video_processor.py       # OpenCV ingest and sampling
src/database.py              # SQLite frame metadata
src/clip_encoder.py          # CLIP ViT-B/32 image/text embeddings
src/index_builder.py         # FAISS index construction and cleanup
src/clip_grouping.py         # group matching frames into clips
src/search.py                # query → CLIP text → frame scores → clips (complexity-based threshold)
src/evaluate.py              # precision / recall evaluation and threshold tuning on FineVideo
src/main.py                  # CLI (extract | index | search)
src/video_download.py        # downloads a sample video from Hugging Face FineVideo
tests/
requirements.txt
README.md
```
