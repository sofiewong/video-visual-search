# Visual Search for Videos

Natural-language search over video content. This repository currently implements **frame extraction**, **CLIP ViT-B/32 embeddings** (512-d), **FAISS indexing**, **YOLO object detection**, and **clip-level search** that returns time ranges within videos, ranked by a mix of CLIP and YOLO scores. The Streamlit UI is not included yet.

The pipeline has three steps:

1. **extract**: sample frames from each video and record their metadata in SQLite.
2. **index**: encode the frames with CLIP, detect objects in them with YOLO, add the vectors to the FAISS index and the detections to SQLite, then delete the frame images.
3. **search**: encode a text query with CLIP, score every indexed frame, boost frames where YOLO found an object the query names, and group matching frames into clips.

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

`metadata.db` has four tables:

- `frames`: one row per frame. `faiss_id` is the frame's row in the FAISS index.
- `indexed_videos`: the videos whose frames are already in the FAISS index.
- `detections`: one row per YOLO object: `frame_id`, `video_id`, `class_name`, `confidence`, and the box corners `x1, y1, x2, y2` normalized to 0–1. Rows are keyed by `frame_id`, since `faiss_id` is renumbered when videos are removed.
- `detected_videos`: the videos already run through YOLO, and the weights used.

Tables added in a newer version are created automatically in an existing `metadata.db`.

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
| `--batch-size` | `32` | Frames per CLIP and YOLO batch |
| `--yolo-model` | `yolo11s.pt` | YOLO weights for object detection |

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

### Object detection

While the frame images still exist, `index` runs **YOLO11** (Ultralytics, `yolo11s.pt` by default) on every frame and saves each detected object to the `detections` table in `metadata.db`. It detects the 80 COCO classes (person, car, truck, dog, chair, …). Detections down to confidence `0.10` are saved; search applies its own, higher cutoff. The first run downloads the weights to `data/models/`.

Detections are saved before the index is updated, so if YOLO fails the video stays unindexed and its frames stay on disk for a retry.

Videos indexed before YOLO was added, or with different `--yolo-model` weights, are detected again on the next `index` run. Their frame images are already deleted, so the frames are read again from the source video by frame number, without re-extracting or re-encoding with CLIP.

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
| moderate | 3–4 | `0.26` | "man in a black jacket" |
| complex | 5+ | `0.305` | "dump truck driving through a construction site" |

The thresholds and `YOLO_WEIGHT` were tuned together for the best macro F1 over the queries of both evaluation videos (see the evaluation below). To change them, edit `COMPLEXITY_THRESHOLDS` in `src/search.py`. In code, `search_query(..., threshold=0.3)` overrides the threshold for one search.

### CLIP + YOLO score

When the query names a COCO object, each frame's score is its CLIP similarity plus a small YOLO bonus:

```
yolo_score  = mean over the named classes of the class's highest confidence in the frame (0 if absent)
frame score = clip_score + YOLO_WEIGHT * yolo_score        (YOLO_WEIGHT = 0.04)
```

Only detections with confidence of at least `YOLO_MIN_CONFIDENCE` (`0.25`) count. Averaging over the classes ranks frames containing every named object ("kids riding bikes" → person and bicycle) above frames with only one. Queries that name no COCO object ("trees", "construction site") are scored by CLIP alone.

Query words are matched to classes by name, plural, and a short synonym list (`CLASS_SYNONYMS` in `src/search.py`): "women", "man", and "kids" map to person, "bike" to bicycle, "phone" to cell phone. Two-word classes such as "stop sign" are matched as phrases. "orange" counts as the fruit only as "oranges", since in a query it is usually a color.

The YOLO score is a bonus, not a filter, because YOLO misses small or hidden objects that CLIP still matches. The weight is small because CLIP scores span only about 0.15–0.35: a large bonus lifts frames over the complexity thresholds on the detection alone, which lowers F1 (see the evaluation). Matched classes are listed under each video in the CLI output. In code, `search_query(..., yolo_weight=0)` searches with CLIP alone.

Search reads the index without changing it. If a video was deleted from disk, run `index` to drop it from search results.

You can also run the modules directly:

```bash
python -m src.index_builder
python -m src.search --query "a person riding a bicycle"
```

## Evaluation

`src/evaluate.py` measures search precision and recall against hand-annotated time ranges on videos from the [FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo) dataset. Everything is written to `data/eval/`, so the main index and `metadata.db` are never touched.

```bash
python -m src.evaluate --skip 0 1063
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--skip` | `0` | Indexes of the FineVideo samples to evaluate together |
| `--eval-dir` | `data/eval` | Directory for the eval videos, index, and results |
| `--no-frames` | off | Do not save each query's hit, false-alarm, and miss frame images |
| `--no-clips` | off | Do not save each query's predicted and expected video clips |
| `--yolo-model` | `yolo11s.pt` | YOLO weights; the sample is detected again if they change |
| `--yolo-weight` | `0.04` | Weight of the YOLO score in search (`0` for CLIP only) |

The first run for a sample downloads its video, indexes it, and writes `data/eval/queries_<skip>.json`, prefilled with the video's annotated props and blank slots. Only the Parquet shard holding the sample is downloaded (about 500 MB), however large `--skip` is. Fill in each query's text and the time ranges where it appears (`HH:MM:SS.mmm`), then run again.

Each run prints, for every query of every video, its complexity level, the threshold used, and its frame-level precision, recall, F1, average precision, and temporal IoU, next to the F1 and AP of the same query searched with CLIP alone and the YOLO classes it names. Each video gets a macro F1 and mAP line; then come macro averages over all videos, the same scores at a fixed `0.25` threshold for comparison, and a random baseline.

It then compares CLIP + YOLO against CLIP alone, over all queries and over the queries that name a COCO object, tries YOLO weights from `0` to `0.15` at the current thresholds, and shows each complexity level's precision and recall at thresholds from `0.15` to `0.35`.

**Joint tuning.** For each YOLO weight, it picks the threshold of each complexity level with the best mean F1 over that level's queries from all videos. Each query's F1 depends only on its own level's threshold, so together these maximize macro F1. The weight with the best macro F1 wins, and the report says when it differs from `YOLO_WEIGHT` and `COMPLEXITY_THRESHOLDS`.

**Cross-video check.** With several videos, it tunes on all videos but one and scores the one left out, next to the current settings and settings tuned on that video itself. Settings tuned on other videos show how well tuning carries over to a new video.

### Results

Two FineVideo samples, 25 hand-annotated queries in all:

- **Sample 0**: a 208 s video about training heavy equipment operators (105 frames, 12 queries).
- **Sample 1063**: a 264 s first-person video of a husky on a street, in a dog park, on a skateboard, and on park paths (133 frames, 13 queries).

Each row is tuned jointly on both videos (weight and thresholds):

| | Macro F1 | mAP |
| --- | --- | --- |
| CLIP only (weight 0; thresholds 0.195 / 0.26 / 0.27) | 0.487 | 0.683 |
| **CLIP + YOLO** (weight 0.04; thresholds 0.22 / 0.26 / 0.305) | **0.531** | 0.683 |

With these settings, sample 0 scores F1 0.639 and sample 1063 scores 0.431, up from 0.585 and 0.401 with the earlier settings (weight 0.02; thresholds 0.22 / 0.25 / 0.28, tuned on sample 0 alone).

YOLO raises F1 but not ranking: mAP does not change, because YOLO helps some queries and hurts others about equally. It helps when its class is rare in the video and detected reliably: car (19 of 133 frames), bench, and truck. It does little or harms when the class is everywhere (a person in 63 of 105 frames of sample 0) or often missed (YOLO finds a dog in only 43 of the 133 frames of sample 1063, missing the husky seen from behind at the frame edge).

The cross-video check shows the tuned values do not carry over well between these two videos:

| Video | Current settings | Tuned on the other video | Tuned on itself |
| --- | --- | --- | --- |
| 0 | 0.639 | 0.426 | 0.639 |
| 1063 | 0.431 | 0.431 | 0.491 |

The simple-prompt threshold is the least stable: 0.22 on sample 0 against 0.27 on sample 1063, which has only two simple queries. With 25 queries on two videos, treat the tuned values as a reasonable default, not a general result; more annotated videos would make them more reliable.

Results are saved to `data/eval/results/`:

```
data/eval/results/
  results.json                      # all scores, sweeps, joint tuning, cross-video check
  per_query_precision_recall.png
  per_query_ap_iou.png
  precision_recall_curve.png        # one curve per complexity level
  f1_by_threshold.png               # F1 vs. threshold per complexity level
  yolo_weight_sweep.png             # macro F1 and mAP vs. YOLO weight
  frames/                           # tp / fp / fn frame images per query
  clips/                            # predicted / expected clips per query
```

## Tests

```bash
python -m pytest tests -q
```

The tests cover every module except `video_download.py` and `evaluate.py`. They use a fake CLIP encoder and a fake YOLO detector, so no model weights are downloaded, and each test uses its own temporary SQLite database, so `data/processed/metadata.db` is never touched.

Indexing real frames requires `torch`, `openai-clip`, `faiss-cpu`, and `ultralytics` (see `requirements.txt`). The first CLIP run downloads ViT-B/32 weights, and the first YOLO run downloads `yolo11s.pt` to `data/models/`.

## Project layout

```
data/videos/                 # put source videos here
data/processed/frames/       # extracted JPEGs (deleted after indexing)
data/processed/metadata.db   # SQLite frame metadata
data/index/                  # FAISS index + 512-d embeddings
data/models/                 # downloaded YOLO weights
data/eval/                   # evaluation videos, index, queries, and results
src/video_processor.py       # OpenCV ingest and sampling
src/database.py              # SQLite frame metadata
src/clip_encoder.py          # CLIP ViT-B/32 image/text embeddings
src/object_detector.py       # YOLO object detection and frame re-reading
src/index_builder.py         # FAISS index construction and cleanup
src/clip_grouping.py         # group matching frames into clips
src/search.py                # query → CLIP text + YOLO classes → frame scores → clips (complexity-based threshold)
src/evaluate.py              # precision / recall evaluation and threshold tuning on FineVideo
src/main.py                  # CLI (extract | index | search)
src/video_download.py        # downloads a sample video from Hugging Face FineVideo
tests/
requirements.txt
README.md
```
