# Visual Search for Videos

A local, training-free system for finding specific scenes in a library of unlabelled videos with natural-language queries. Videos are processed on your own machine, with no cloud APIs or manual annotation, and results are returned as clips with start and end timestamps. The program can be run from the command line or with a Streamlit GUI.

The pipeline has three steps:

1. **extract**: sample one frame every 2 seconds from each video (at least 5 frames, so short videos can be searched) and record their metadata in SQLite.
2. **index**: encode the frames with CLIP ViT-B/32, detect objects in them with YOLO11 (80 COCO classes), add the vectors to the FAISS index and the detections to SQLite, then delete the frame images. New videos are appended to the index, and videos already indexed are skipped.
3. **search**: encode a text query with CLIP, score every indexed frame, add a small bonus to frames where YOLO found an object the query names, and group matching frames into clips.

A frame's score is its CLIP similarity plus a small YOLO bonus:

```
frame score = cos(frame embedding, query embedding) + YOLO_WEIGHT * yolo_score
```

where `yolo_score` (0 to 1) is the mean YOLO confidence of the COCO objects the query names. Frames within `MATCH_MARGIN` of their video's best frame (and above `SCORE_FLOOR`) match, and clips grow into neighbouring frames that score a little lower, so a scene is returned whole. A stand-out check and a video margin keep unrelated videos out of the results (see [Search](#search)).

**Results.** On six held-out videos never used for tuning, search reaches an mAP of 0.71 (random ranking: 0.10), a frame-level F1 of 0.45, and a temporal IoU of 0.37. On the four tuning videos it reaches F1 0.69 and mAP 0.82, and on QVHighlights (122 queries on 120 videos) F1 0.63 and mAP 0.71. CLIP ranks the right frames well; deciding which frames to return and where a clip starts and stops is the harder part. Most remaining errors come from very short moments, look-alike content, objects outside YOLO's classes, and near misses (see [Evaluation](#evaluation)).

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

The reference frame embeddings for search's stand-out check (`data/reference/`, 0.7 MB) are included in the repository. To rebuild them, run `python -m src.reference` (downloads about 1.1 GB, which is deleted afterwards).

The Streamlit GUI needs Streamlit 1.67 or later.

## Run the GUI

With the virtual environment active, from the project root:

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. Add videos on the **Add videos** page, then search them on the **Search** page. See [GUI](#gui) for details on each page. To use the command line instead, follow the steps below.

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
| `--interval` | `2` | Seconds between sampled frames (must be > 0). Videos too short to give 5 frames at this interval are sampled more often so they get 5 (`MIN_SAMPLES_PER_VIDEO` in `src/video_processor.py`). |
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
| `interval_sec` | Sampling interval used for this video (shorter than `--interval` for short videos) |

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

`index` runs **YOLO11** (Ultralytics, `yolo11s.pt` by default) on every frame and saves each detected object to the `detections` table in `metadata.db`. It detects the 80 COCO classes (person, car, truck, dog, chair, …). Detections down to confidence `0.10` are saved. An open-vocabulary detector with about 1,200 classes was tried instead and not adopted (see "Open-vocabulary detection" in the evaluation). The first run downloads the weights to `data/models/`.

Detections are saved before the index is updated, so if YOLO fails the video stays unindexed and its frames stay on disk for a retry.

Videos indexed before YOLO was added, or with different `--yolo-model` weights, are detected again on the next `index` run. Their frame images are already deleted, so the frames are read again from the source video by frame number, without re-extracting or re-encoding with CLIP.

To rebuild everything from scratch (for example, to re-sample with a different `--interval`), delete `data/index/` and `data/processed/metadata.db`, then run `extract` and `index`.

## Search

Encode a natural-language query with the CLIP text encoder and retrieve the best-matching videos and all related clips:

```bash
python -m src.main search --query "a person riding a bicycle" --index-dir data/index --top-k 5
```

If `--query` is omitted, the CLI prompts for text. `--top-k` is the number of videos to return.

Every indexed frame is scored against the query. Frames that pass the match cutoff (below) are grouped into clips within each video (see [Clip grouping](#clip-grouping)). Videos are ranked by their best clip, and each video lists all its clips in time order.

```
Top 1 videos for "a person riding a bicycle":

1. sample.mp4  score=0.2734  clips=2
   Video: C:\videos\sample.mp4
   - clip=00:00:11–00:00:19  score=0.2734  duration=8.00s  matching frames=4
   - clip=00:01:03–00:01:07  score=0.2412  duration=4.00s  matching frames=2
```

The settings were tuned on the four tuning videos and QVHighlights, and checked on six held-out videos and on controls (prompts a video does not show):

| Setting | Value | What it does | Why |
|---|---|---|---|
| `MATCH_MARGIN` | 0.040 | A frame matches within this of its video's best frame | CLIP scores sit on a different scale for every query, so a fixed threshold does not fit; a wider margin returns more frames from the wrong videos |
| `SCORE_FLOOR` | 0.25 | Frames below this threshold will not be returned | Every query has a best frame in every video across a library, minimum threshold is added to reduce system returning unrelated clips if no clip matches the query|
| `VIDEO_MARGIN` | 0.02 | A video must be within this compared to the best video | Some videos clear the floor by chance; without it, precision across a library falls to 0.43 |
| `MIN_STAND_OUT` | 2.5 | A video's best frame must stand out from fixed reference frames | Rejects near misses the floor cannot; 3.0 wrongly rejected 10.7% of real queries |
| `EXTEND_MARGIN` | 0.06 | Clips grow into neighbouring frames within this of the best frame | Returns a full, unbroken clip; more recall than a wider margin at less cost in precision |
| `YOLO_WEIGHT` | 0.03 | Bonus for frames with the named COCO objects | CLIP does most of the work; larger weights lower F1 |
| `min_frames` | 2 | Minimum matching frames to be grouped into clip | Drops stray single frames; 3 lost short real clips |
| `merge_gap_sec` | 2 s | Frames this close (one missed frame) join one clip | One weak frame does not split a scene |
| `OBJECT_SEARCH_MIN_CONFIDENCE` | 0.5 | Objects mode's detection cutoff | Detections are shown directly, so a wrong object costs more than a missed frame |

### Prompt templates

The query is placed in one of the five caption templates and encoded into CLIP embeddings (`PROMPT_TEMPLATES` in `src/search.py`):

```
a photo of {query}.            a video frame of {query}.        a blurry photo of {query}.
a first-person photo of {query}.                                a low resolution photo of {query}.
```

CLIP was trained on image captions, so a caption-like query matches better than bare keywords. Evaluation shows this helps with short or vague queries: average precision for "women" rose from 0.14 to 0.41 and for "exterior of WorkBC building" from 0.27 to 0.50.

### Match cutoff

A frame matches when its score is **within `MATCH_MARGIN` (`0.040`) of the best frame in its video**, and at least `SCORE_FLOOR` (`0.25`):

```
cutoff(video) = max(SCORE_FLOOR, best frame score in the video - MATCH_MARGIN)
```

CLIP scores can vary widely with query complexity, so a fixed threshold is not suitable. A cutoff relative to the best frame is used as a threshold. The floor(minimum threshold) is used to ensures no clips will be returned if there are no valid matches. Cutoff is different for each video, so a video where the query only appears briefly still returns its best clip.

Matching frames are then grown into neighbouring frames that score a little lower (see [Clip grouping](#clip-grouping)).

**Compared with fixed thresholds.** The current cutoff against one fixed threshold for every query, and a fixed threshold per complexity level (simple, moderate, complex; see below). The fixed thresholds were tuned the same way as the current settings, on the tuning videos and QVHighlights together. Every method keeps the stand-out check and 2-frame clips, and each query is scored on its own video:

| Method | Tuning videos: P / R / F1 | QVHighlights: P / R / F1 | Held-out: P / R / F1 | Controls returning nothing (tuning, held-out) |
|---|---|---|---|---|
| **Relative to the best frame, clips grown** (current) | 0.684 / 0.793 / **0.695** | 0.637 / 0.756 / **0.629** | 0.484 / 0.633 / **0.455** | 16/20, 14/28 |
| Fixed 0.25 (the floor alone) | 0.356 / 0.871 / 0.440 | 0.433 / 0.901 / 0.535 | 0.274 / 0.805 / 0.321 | 16/20, 14/28 |
| Fixed 0.28 (tuned) | 0.551 / 0.754 / 0.592 | 0.588 / 0.694 / 0.567 | 0.398 / 0.629 / 0.400 | **19/20, 24/28** |
| Fixed per complexity: 0.285 / 0.28 / 0.285 (tuned) | 0.564 / 0.748 / 0.598 | 0.570 / 0.656 / 0.549 | 0.404 / 0.609 / 0.405 | **19/20, 24/28** |

The current method has the best F1 on every set. Against the tuned fixed threshold it gains 0.103 F1 on the tuning videos (95% interval +0.043 to +0.167), 0.062 on QVHighlights (+0.029 to +0.096), and 0.055 held-out (+0.002 to +0.108). A fixed threshold returns too many frames for queries whose scores run high and nothing for queries whose scores run low: at 0.28, 8 tuning queries and 15 held-out queries return nothing (4 and 9 with the current method). That is also why it rejects more controls: it rejects everything that scores low, real or not. Tuning a threshold per complexity level does not help, because the tuned levels land within 0.005 of each other.

The floor (`0.25`) and margin (`0.040`) are chosen for precision across a library rather than for the most recall (see "Precision across videos" in the evaluation below), and `YOLO_WEIGHT` (`0.03`) is kept small so CLIP does most of the work. A grid search over all three (floor 0.18–0.30, margin 0.005–0.080, weight 0.00–0.15; 3,328 combinations) puts the chosen setting within 0.03 macro F1 of the grid's best on both the tuning videos and QVHighlights, with equal or higher mAP and two more controls returning nothing on the tuning videos. Before clips grew, QVHighlights (122 human-labelled queries on 120 videos, see "QVHighlights" below) preferred a margin of 0.055 (F1 0.566 → 0.617), but lowered precision across the four hand-annotated videos from 0.734 to 0.627. Growing clips gets more of that recall (QVHighlights F1 0.629) at less cost in precision (0.646). The stand-out cutoff (`2.5`, below) is tuned on QVHighlights. In code, `search_query(..., floor=0.2, margin=0.06, extend_margin=0.08)` changes them for one search, and `search_query(..., threshold=0.3)` uses one fixed cutoff instead.

**Stand-out check.** Many frames can score very high for unrelated prompts: "man riding a bicycle" reaches 0.308 on a husky video, above many real matches. CLIP score alone is not sufficient to determine whether a frame is a real match or not. What differs is whether the best frame stands out. Each query is also scored on a fixed **reference set** of 660 frames (10 from each of 66 varied FineVideo videos, none of them in the library or the evaluation set; `src/reference.py`), and a video is only returned when its best CLIP score is at least `MIN_STAND_OUT` (`2.5`) standard deviations above the query's mean on those frames:

```
stand-out(video) = (best CLIP score in the video - mean over reference frames) / std over reference frames
```

A fixed set is used rather than the library itself, since in a library of similar videos (say, all dog videos) the library's own content would not stand out. The reference set is included in the repository (see [Setup](#setup)); without it, search skips the check.

A query's complexity (simple: 1–2 content words, moderate: 3–4, complex: 5+, after dropping filler words such as "a" and "the"; `STOPWORDS` in `src/search.py`) does not change search: every query uses the same floor, margin, and YOLO weight. Earlier versions used a fixed threshold per complexity level; the relative cutoff replaced them (see the comparison above), and every level's F1 peaks at about the same margin (0.045, 0.040, and 0.060 for simple, moderate, and complex queries on the four evaluation videos). The evaluation still breaks results down by complexity.
### CLIP + YOLO score

When the query names a COCO object, each frame's score is its CLIP similarity plus a small YOLO bonus:

```
yolo_score  = mean over the named classes of the class's highest confidence in the frame (0 if absent)
frame score = clip_score + YOLO_WEIGHT * yolo_score        (YOLO_WEIGHT = 0.03)
```

Only detections with confidence of at least `YOLO_MIN_CONFIDENCE` (`0.25`) count. Averaging over the classes ranks frames containing every named object ("kids riding bikes" → person and bicycle) above frames with only one. Queries that name no COCO object ("trees", "construction site") are scored by CLIP alone.

Query words are matched to classes by name, plural, and a short synonym list (`CLASS_SYNONYMS` in `src/search.py`): "women", "man", and "kids" map to person, "bike" to bicycle, "phone" to cell phone. Two-word classes such as "stop sign" are matched as phrases. "orange" counts as the fruit only as "oranges", since in a query it is usually a color.

The YOLO score is a bonus, not a filter, because YOLO misses small or hidden objects that CLIP still matches. The weight is small because CLIP scores span only about 0.15–0.35: a large bonus lifts frames into the match margin on the detection alone, which lowers F1 (see the evaluation). Matched classes are listed under each video in the CLI output. In code, `search_query(..., yolo_weight=0)` searches with CLIP alone.

### Clip grouping

Matching frames are turned into clips separately for each video (`group_matching_frames` in `src/clip_grouping.py`):

1. **Keep the matching frames.** Frames scoring at least the video's match cutoff are kept, in time order.
2. **Grow them.** Every run of back-to-back frames scoring at least the video's extension cutoff (see "Growing clips" below) that contains a matching frame is kept whole. A run stops at a frame below the extension or at a gap in time of more than 1.5 sampling intervals.
3. **Join nearby frames.** A frame joins the current clip when it is at most one sampling interval plus `merge_gap_sec` (2 s) after the previous matching frame. With the default 2 s sampling that is 4 s, so a single missed frame in the middle of a scene does not split it into two clips. A longer gap starts a new clip.
4. **Drop clips that are too small.** A clip needs at least 2 matching frames (`min_frames`), so one stray frame in a long video is not returned. Short videos need fewer: one matching frame per three sampled frames, at least 1. A video with fewer than 6 sampled frames can therefore match on a single frame. Requiring 3 frames lowered precision across a library to about 0.52, because short real moments disappear; the cost of 2 is that a moment shown in only one sampled frame cannot be found (see [Held-out videos](#held-out-videos)).
5. **Set the start and end.** Each clip runs from half a sampling interval before its first frame to half an interval after its last, clamped to the video's length. A frame stands for the time around it, so 4 matching frames sampled 2 s apart (11 s to 17 s) make the clip 10–18 s.
6. **Score the clip.** A clip's score is the average score of its frames, and its peak is its best frame.

The sampling interval is read from each video's frame records. It is 2 s by default, but shorter for videos too short to give 5 frames at 2 s (see `--interval` under [Extract frames](#extract-frames)), so steps 2, 3, and 5 stay accurate for short videos.

Example: a 30 s video sampled every 2 s whose frames at 4, 6, 10, and 24 s match, with no other frame above the extension. Frames 4, 6, and 10 s join one clip (gaps of 2 s and 4 s), giving 3–11 s. The frame at 24 s is alone, and the video has 15 frames, so it needs 2 matching frames and is dropped. If the frame at 26 s scored above the extension, it would grow the 24 s frame into a 2-frame clip, 23–27 s.

**Growing clips.** The trade-off of a narrow margin is recall on broad queries: a scene that stays on screen, such as "cemetery" or "Lake", kept only the frames close to its best one, and a clip split wherever a frame in the middle dipped below the cutoff. So each clip then grows into its neighbouring frames that score within `EXTEND_MARGIN` (`0.06`) of the best frame (and at least the floor):

```
extend(video) = max(SCORE_FLOOR, best frame score in the video - EXTEND_MARGIN)
```

In short: frames above the cutoff start a clip, and the clip then spreads outward, one neighbouring frame at a time, as long as each next frame is above the lower extension cutoff. It stops at the first frame below it. For example, with a best frame of 0.34 the cutoff is 0.30 and the extension 0.28:

```
time (s)   0     2     4     6     8     10    12    14
score     0.26  0.29  0.32  0.34  0.29  0.26  0.29  0.27
          -     grow  match match grow  -     -     -
```

The clip covers 1–9 s instead of 3–7 s. The frame at 12 s scores above the extension but is not next to the clip, so it is left out.

Frames elsewhere in the video still need the cutoff, so an unrelated scene that happens to score a little lower is not pulled in, and a video with no matching frame returns nothing. Chosen on the tuning videos and QVHighlights together, it raised F1 on QVHighlights by 0.063 (95% interval +0.030 to +0.097; recall 0.593 → 0.756, precision 0.670 → 0.637) and on the tuning videos by 0.012 (not measurable), and it keeps more precision than widening the margin to the same recall (see "Precision across videos" below). `search_query(..., extend_margin=None)` turns it off.

Search reads the index without changing it. If a video was deleted from disk, run `index` to drop it from search results.

You can also run the modules directly:

```bash
python -m src.index_builder
python -m src.search --query "a person riding a bicycle"
```

## GUI

A Streamlit app (`app.py`) does the same steps in the browser:

```bash
streamlit run app.py
```

The sidebar on the left switches between four pages:

- **Home** (the first page): a **Start Searching** button that opens the Search page, the number of indexed videos and frames, and the most recently added videos.
- **Search:** a toggle next to the title picks one of two ways to search (switching clears the results):
  - **Sentence:** type a description and click **Search**. Frames are scored by CLIP, with the small YOLO bonus when the query names a COCO object (`search_query` in `src/search.py`).
  - **Objects:** pick one or more objects YOLO found in your videos and click **Search** to get every clip where all selected objects were detected ordered by confidence score (`search_objects`). Only detections with confidence of at least `0.5` are shown (`OBJECT_SEARCH_MIN_CONFIDENCE`, higher than the `0.25` used by the sentence search's YOLO bonus).

  Matching videos are shown as cards with a choice of 3 or 8 cards per page; each card shows the number of clips, the best score, and a time bar with the matched clips highlighted. Clicking a thumbnail opens a pop-up player (plain HTML5, `PLAYER_HTML` in `app.py`) that starts at the first clip with a **Next clip** button, clickable clip blocks on the time bar, and mute and full-screen buttons.
- **Add videos:** upload `.mp4`, `.avi`, or `.mov` files and click **Index**. Uploads are saved to `data/videos/`, then frames are extracted, encoded with CLIP, and detected with YOLO, the same as `extract` followed by `index`.
- **Library:** every indexed video (including ones indexed from the command line) are shown in a grid of thumbnails with its frame count. Videos are shown in a grid of 4 per row and 8 per page (`LIBRARY_COLUMNS` and `LIBRARY_PER_PAGE` in `app.py`). Videos can also be deleted at this page. Only files in `data/videos/` are deleted; a video indexed from another folder is removed from the index instead.

It uses the same `data/` folders as the command line, so videos indexed in either place are searchable in both. CLIP and YOLO are loaded once. CLIP starts loading in a background thread when the app opens; YOLO is loaded when first needed (indexing). Uploads are limited to 200 MB per file by default; raise it with `streamlit run app.py --server.maxUploadSize 1000` (in MB). Browsers play `.mp4` (H.264) reliably, but may not play `.avi` or some `.mov` files, which can still be indexed and searched.

The page layout is all in `app.py`, one `if page == ...` block per page.

## Evaluation

`src/evaluate.py` measures search precision and recall against hand-annotated time ranges on videos from the [FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo) dataset. Everything is written to `data/eval/`, so the main index and `metadata.db` are never touched.

```bash
python -m src.evaluate --skip 0 1063 609 1735
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--skip` | `0` | Indexes of the FineVideo samples to evaluate together |
| `--eval-dir` | `data/eval` | Directory for the eval videos, index, and results |
| `--no-frames` | off | Do not save each query's hit, false-alarm, and miss frame images |
| `--no-clips` | off | Do not save each query's predicted and expected video clips |
| `--yolo-model` | `yolo11s.pt` | YOLO weights; the sample is detected again if they change |
| `--yolo-weight` | `0.03` | Weight of the YOLO score in search (`0` for CLIP only) |
| `--retime-index` | off | Time the indexing of every sample again instead of reusing `data/eval/index_times.json` |

The first run for a sample downloads its video, indexes it, and writes `data/eval/queries_<skip>.json`, prefilled with the video's annotated props and blank slots. Only the Parquet shard holding the sample is downloaded (about 500 MB), however large `--skip` is. Fill in each query's text and the time ranges where it appears (`HH:MM:SS.mmm`), then run again.

**Annotating a video.** `src/contact_sheet.py` shows every sampled frame of a video as a grid of timestamped thumbnails, so ranges can be written from the sheet:

```bash
python -m src.contact_sheet --skip 1735                 # sheets in data/eval/sheets/
python -m src.contact_sheet path/to/video.mp4           # any video
```

A range runs from the first to the last thumbnail showing the query, padded by half a second. Queries were written before searching, and every range where the query is visible was marked.

**Held-out videos.** Every sample passed to `--skip` is used for tuning, so a video meant to test the final settings goes in its own directory and is never evaluated together with the tuning videos:

```bash
python -m src.evaluate --skip 3328 3312 3483 3494 3923 3383 --eval-dir data/eval_holdout
```

Read only its current-settings scores; its joint-tuning suggestions are tuned on the held-out videos themselves. Only the queries, controls, and object label files of `data/eval/` and `data/eval_holdout/` are committed; their videos, index, sheets, and results are not.

**Index time.** Each sample's indexing is timed by stage: frame extraction, CLIP encoding, and YOLO detection. The timing run extracts frames to a temporary folder and saves nothing to the index. The models are loaded and warmed up on one frame first, so model load time is not counted. Times are stored in `data/eval/index_times.json` and reused, so a sample is timed again only with `--retime-index` or a different `--yolo-model`.

A query with `"ranges": []` is a **control**: something the video never shows, such as "chocolate cake". Search should return nothing for it. Controls are reported separately as pass (no clip returned) or fail. They are left out of precision, recall, F1, and mAP, and are not used for tuning.

Each run prints, for every query of every video, its complexity level, the cutoff search used, and its frame-level precision, recall, F1, average precision, and temporal IoU, next to the F1 and AP of the same query searched with CLIP alone and the YOLO classes it names. Temporal IoU compares the returned clips with the relevant frames grouped into spans the same way search builds clips (each run of consecutive relevant frames, padded by half the sampling interval), so a perfect match scores 1. Comparing against the annotated ranges directly would cap it near 0.83, since they are padded by only 0.5 s. Each video gets a macro F1 and mAP line; then come macro averages over all videos, the same scores with one fixed `0.25` cutoff for comparison, and a random baseline.

It then compares CLIP + YOLO against CLIP alone, over all queries and over the queries that name a COCO object, tries YOLO weights from `0` to `0.15` at the current floor and margin, and shows each complexity level's precision, recall, and F1 at the current settings.

**Joint tuning.** For each YOLO weight, it tries floors from `0.18` to `0.30` and margins from `0.005` to `0.08`, and keeps the pair with the best macro F1 over all queries of all videos. The weight with the best macro F1 wins, and the report says when it differs from `YOLO_WEIGHT`, `SCORE_FLOOR`, and `MATCH_MARGIN`.

Controls appear under each video, in the summary ("Controls returning nothing"), and in a `ctrl` column of the joint tuning table. The frames of a failed control are saved in its `fp` folder.

**Global controls.** `data/eval/controls_all.json` lists prompts that no evaluation video shows. Each is searched across all the videos with every cutoff on, exactly as the app searches a library, and passes when search returns nothing. The per-video controls are only 5 prompts repeated, and the floor and stand-out cutoff were chosen with them in view; the global controls were not used for any tuning, so they measure false positives on prompts search has never been fitted to. Each was checked against the videos by eye (a contact sheet of every video, and each prompt's best-matching frames), and prompts that were too close to call, such as "a birthday cake" next to the food video's cake slices, were left out. They are marked `"kind": "near"` when close to something a video does show (a crane next to the excavators, sushi next to the food) and `"far"` otherwise. Do not tune on them; once a setting is chosen to pass them, they stop measuring anything new.

**Confidence intervals.** Every macro score comes with a 95% bootstrap interval, computed two ways. *By query* resamples the queries with replacement 10,000 times. *By video* resamples the four videos first and then the queries within each chosen video, because queries of one video share its footage and are not independent; with only four videos this interval is much wider, and it is the honest one. Comparisons (CLIP + YOLO against CLIP alone, with against without the stand-out check) are intervals of the per-query difference, so each query is compared with itself: an interval containing 0 means no measurable effect. Control pass rates use a Wilson score interval, which stays honest when every control passes.

### Results

Four FineVideo samples, 57 hand-annotated queries and 20 controls in all:

- **Sample 0**: a 208 s video about training heavy equipment operators (105 frames, 12 queries).
- **Sample 1063**: a 264 s first-person video of a husky on a street, in a dog park, on a skateboard, and on park paths (133 frames, 13 queries).
- **Sample 609**: a 202 s list of unhealthy foods: ice cream, pizza, fries, burgers, candy, soda, bread, chips, steak, beer, baked goods, and apples, mostly stock footage (101 frames, 17 queries).
- **Sample 1735**: a 221 s travel vlog, John Green's trip through Indianapolis to Crown Hill Cemetery: talking to the camera in his office, a dashcam drive, the cemetery gate, mausoleums and obelisks, old portrait photos, and wide shots of graves (111 frames, 15 queries).

Each video has controls ("man riding a bicycle", "chocolate cake", "a cat sleeping on a sofa", "people swimming in a pool") plus content from another video ("a husky on a leash", "excavator digging dirt"). "chocolate cake" is left out for sample 609, which shows chocolate brownies.

With the current settings (YOLO weight 0.03, floor 0.25, margin 0.040, clips grown to 0.06, stand-out 2.5), per video:

| Video | Macro F1 | mAP | CLIP only: F1 / mAP | Index time (extract + CLIP + YOLO) | Per frame |
| --- | --- | --- | --- | --- | --- |
| 0 (heavy equipment) | 0.547 | 0.735 | 0.589 / 0.694 | 5.2 s (1.7 + 2.2 + 1.3) | 50 ms |
| 1063 (husky) | 0.499 | 0.682 | 0.499 / 0.701 | 5.8 s (1.9 + 2.5 + 1.4) | 44 ms |
| 609 (food) | 0.872 | 0.927 | 0.873 / 0.894 | 4.4 s (1.5 + 1.8 + 1.1) | 43 ms |
| 1735 (travel vlog) | 0.783 | 0.880 | 0.788 / 0.853 | 4.8 s (1.5 + 2.1 + 1.2) | 43 ms |
| **All four** | **0.695** | **0.818** | 0.706 / 0.797 | **20.2 s** for 450 frames | **45 ms** |

Macro precision over all four videos is 0.684 and recall 0.793. Mean temporal IoU is 0.617: ranking is good (mAP 0.818), and the IoU gap comes mostly from clips that grow past the labelled moment into similar neighbouring frames, and from broad queries whose scene is split by frames scoring below the extension. These scores are the same at stand-out 2.5 and 3.0: no real query here has a stand-out score between the two that changes its result.

Index times were measured on an NVIDIA GeForce RTX 3050 Laptop GPU, with one frame sampled every 2 s. That indexes about 45 times faster than real time. YOLO adds about a quarter of the index time (1.1–1.4 s per video) for its −0.011 F1 and +0.021 mAP, neither measurable (see the intervals below). Search time is not included.

The food video is the easiest. Its segments are short, each shows one food up close, and the narration's topics change cleanly. It is also where YOLO helps most: its food classes appear in few frames each (pizza in 9 of 101, cake in 13) and are detected reliably. "slice of carrot cake on a plate" goes from AP 0.81 with CLIP alone to 1.00, and "potato chips in a glass bowl" from AP 0.64 to 1.00.

On the travel vlog, distinct scenes such as "man in a plaid shirt" and "glass office building with a dinosaur sculpture" score F1 1.00, while look-alikes do poorly: "large granite monument with four stone columns" scores F1 0.30, since every cemetery frame shows grey stone and CLIP does not count columns. Growing clips helps broad queries ("cemetery" returns 56% of the video, up from 31%) but costs precision on short moments next to similar footage ("dog drinking from a water fountain" F1 1.00 → 0.50).

"man sitting on a bench" scores 0. The man is small and at the edge of the frame, and neither CLIP nor YOLO ranks those frames high.

YOLO does little or harms when its class is everywhere (a person in 63 of 105 frames of sample 0) or often missed (a dog in only 43 of 133 frames of sample 1063, missing the husky seen from behind). Query words are matched to classes by keyword, so "gummy bears" maps to YOLO's `bear` (the animal); YOLO found no bears in sample 609, so it did no harm there.

**Controls: 16 of 20 return nothing** (18 at the earlier stand-out cutoff of 3.0, which also rejected "man riding a bicycle" on the travel vlog and on sample 0; at 2.5 both pass the check). The failures are near misses:

- "man riding a bicycle" on the husky video: 53 frames, best score 0.308, stand-out 4.2. The first-person shots moving along streets and paths look like riding to CLIP.
- "man riding a bicycle" on the travel vlog (11 frames, 0.271) and on sample 0 (2 frames, 0.260).
- "excavator digging dirt" on the husky video: 4 frames, 0.281, stand-out 3.2. The dog park and field are bare dirt.

The stand-out check also drops "man in a black jacket" (stand-out 2.0) in its own video, so four real queries return nothing: that one, plus the three lost to the floor below.

**Global controls: 11 of 18 return nothing** (95% interval 0.39–0.80). This is lower than the per-video controls' 16 of 20, but more honest, since these prompts were never used for tuning and are searched across all videos as in the app. Four of the seven failures land on the husky video, whose shaky outdoor shots look like many scenes to CLIP:

| Prompt | Kind | Returned |
|---|---|---|
| a dog catching a frisbee | near | husky video, 16 clips, best 0.292 |
| an airplane taking off from a runway | far | husky video, 6 clips, best 0.294 (paved paths) |
| a horse galloping on a beach | far | husky video, 3 clips, best 0.269 |
| a giraffe eating leaves from a tree | far | husky video, 1 clip, best 0.265 |
| a snowboarder riding down a snowy mountain | near | heavy equipment, 1 clip, best 0.282 (snowy mountains behind the site) |
| a crane lifting steel beams | near | heavy equipment, 1 clip, best 0.258 |
| sushi on a wooden plate | near | food, 1 clip, best 0.256 |

The stand-out check rejects only one of them, because in these videos the prompt's best frame really does stand out from the reference frames: the closest thing to an airplane on a runway in a varied set of videos is not as close as a long paved path. Rejecting prompts like these needs more than a cutoff on CLIP scores.

**Confidence intervals** (95%, 10,000 bootstrap resamples):

| Score | Mean | By query | By video |
|---|---|---|---|
| Precision | 0.684 | 0.589–0.775 | 0.496–0.831 |
| Recall | 0.793 | 0.710–0.868 | 0.599–0.938 |
| F1 | 0.695 | 0.612–0.774 | 0.499–0.845 |
| mAP | 0.818 | 0.757–0.874 | 0.688–0.917 |
| IoU | 0.617 | 0.526–0.706 | 0.401–0.787 |

| Paired difference | Mean | By query | By video |
|---|---|---|---|
| F1, CLIP + YOLO minus CLIP alone | −0.011 | −0.055 to +0.029 | −0.064 to +0.032 |
| AP, CLIP + YOLO minus CLIP alone | +0.021 | −0.003 to +0.048 | −0.015 to +0.051 |
| F1, with minus without the stand-out check | −0.006 | −0.017 to 0.000 | −0.025 to 0.000 |

With four videos, F1 could plausibly be anywhere from about 0.50 to 0.85 on new videos of this kind: which videos are in the set matters more than which queries. YOLO's effect is not measurable in F1 (its interval spans 0 on both sides) and only borderline in AP, so it is best described as a small, uncertain improvement in ranking. The stand-out check costs at most about 0.02 F1 on real queries. Differences of 0.01 or so between settings elsewhere in this README, such as between the floors and margins in the tuning tables, are well inside these intervals and are not evidence that one setting is better.

No floor separates real queries from controls: the weakest real queries' best frames score about 0.25–0.28, while controls reach 0.308. At weight 0.03, margin 0.040, and clips grown to 0.06, each query scored on its own video (without the stand-out check; the evaluation's sweeps and tuning leave it out):

| Floor | Precision | F1, real queries | Controls returning nothing | Real queries that return nothing |
| --- | --- | --- | --- | --- |
| 0.24 | 0.710 | 0.711 | 14/20 | 0 |
| **0.25** (current) | 0.687 | 0.701 | 16/20 | 3 |
| 0.26 | 0.681 | 0.692 | 17/20 | 5 |
| 0.28 | 0.696 | 0.685 | 19/20 | 7 |
| 0.30 | 0.668 | 0.604 | 20/20 | 13 |

Scored on its own video, a higher floor removes results from the weakest queries, and a query that returns nothing counts as precision 0, so F1 falls as the floor rises. The three queries lost at 0.25 are one-word ones whose best frames score close to the floor: "women" (0.258), "trees" (0.249), and "tunnel" (0.281, where the margin leaves a single frame, too few for a clip). Across a library the floor pays off, as the next section shows.

**Precision across videos.** The app searches every indexed video at once, which the per-video scores above do not measure: a query can also return frames from a video that never shows it. Searching each query over all four videos together, with every frame outside the query's own video counted as a false positive (strict, since a few generic queries such as "trees" do appear in more than one video), and the video margin (`VIDEO_MARGIN`, `0.02`) on:

| Floor | Margin | Clips grown to | Stand-out | Precision | Recall | F1 | Real queries that return nothing | Controls that return clips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.24 | 0.045 | 0.06 | off | 0.626 | **0.813** | 0.653 | 0 | 16/20 |
| 0.25 | 0.040 | 0.06 | off | 0.647 | 0.791 | 0.668 | 0 | 12/20 |
| **0.25** | **0.040** | **0.06** | **2.5** (current) | 0.646 | 0.776 | 0.666 | 0 | 12/20 |
| 0.25 | 0.040 | 0.06 | 3.0 | 0.661 | 0.776 | **0.678** | 2 | 12/20 |
| 0.25 | 0.030 | 0.06 | 2.5 | 0.675 | 0.740 | 0.671 | 0 | 12/20 |
| 0.25 | 0.020 | 0.06 | 2.5 | 0.692 | 0.699 | 0.660 | 1 | 12/20 |
| 0.25 | 0.040 | — (before) | 2.5 | **0.734** | 0.667 | 0.653 | 0 | 12/20 |
| 0.25 | 0.055 | — | off | 0.628 | 0.781 | 0.647 | 0 | 12/20 |
| 0.25 | 0.055 | — | 2.5 | 0.627 | 0.766 | 0.645 | 0 | 12/20 |

**What this shows.** A wider margin (0.055) finds more of each moment but also more frames from the wrong videos (precision 0.734 → 0.627), while growing clips gets similar recall (0.776) at higher precision (0.646), so it replaced the wider margin. Floor 0.25 lets four fewer controls through than 0.24 at a higher F1; turning the video margin off drops precision to 0.43, and requiring 3 frames per clip to about 0.52. Stand-out 3.0 gives slightly higher precision (0.661) but wrongly rejects about one real query in nine on QVHighlights. Controls stay at 12/20 because some are content from another evaluation video (such as "excavator digging dirt"), where finding them is correct.

Joint tuning within each video prefers weight 0.04, floor 0.24, and margin 0.020 (F1 0.729 against 0.701 for the current settings, but 14/20 controls against 16/20). Across a library that narrower margin gives about the same F1, so search keeps the current settings. With only 57 queries on four videos, treat them as a reasonable default; QVHighlights is the larger check.

Results are saved to `data/eval/results/`:

```
data/eval/results/
  results.json                      # all scores, sweeps, joint tuning, index times,
                                    #   global controls, and confidence intervals
  per_query_precision_recall.png
  per_query_ap_iou.png
  precision_recall_curve.png        # one curve per complexity level, over match margins
  f1_by_margin.png                  # F1 vs. match margin per complexity level
  yolo_weight_sweep.png             # macro F1 and mAP vs. YOLO weight
  frames/                           # tp / fp / fn frame images per query
  clips/                            # predicted / expected clips per query
```

### Held-out videos

Six videos from FineVideo shard 100 were annotated after every setting was chosen and have never been used for tuning. The first two are instructional; the other four are vlogs and home videos, chosen for animals and food:

| Sample | Video | Length, frames | Queries, controls |
|---|---|---|---|
| 3328 | Pond management: fish, a measuring board, a gate, a truck | 7:13, 217 | 12, 4 |
| 3312 | Making rosemary tea | 4:14, 127 | 10, 4 |
| 3483 | A new calf on a family farm: cows, a pig, chickens, children | 6:46, 203 | 13, 5 |
| 3494 | Hammocking, whittling, and cooking in the woods | 7:52, 236 | 16, 5 |
| 3923 | Family vlog: meals, a birthday, a water lantern festival | 8:18, 250 | 16, 5 |
| 3383 | A mountain hike | 9:45, 293 | 17, 5 |

The 84 queries and 28 controls are searched together, each query scored on its own video, with the current settings:

| | Pond | Tea | Farm | Woods | Family | Hike | All six | Tuning videos |
|---|---|---|---|---|---|---|---|---|
| Macro F1 | 0.211 | 0.577 | 0.179 | 0.519 | 0.521 | 0.642 | **0.455** (0.382–0.528) | 0.695 |
| mAP | 0.495 | 0.761 | 0.786 | 0.690 | 0.770 | 0.759 | **0.714** (0.657–0.769) | 0.818 |
| Precision / recall | | | | | | | 0.484 / 0.633 | 0.684 / 0.793 |
| IoU | | | | | | | 0.366 | 0.617 |
| Controls returning nothing | 3/4 | 1/4 | 3/5 | 3/5 | 2/5 | 2/5 | 14/28 | 16/20 |

(95% intervals by query; by video they are wider, F1 0.289–0.593 and mAP 0.615–0.795.) This is the fairest estimate of how search does on new videos, and it is well below the tuning set. Growing clips changed it little: F1 0.449 → 0.455 (+0.006, −0.030 to +0.043), recall 0.532 → 0.633, precision 0.534 → 0.484. Ranking still works (mAP 0.714 against 0.101 for random frames). Most failures fall into three types:

- **Short clips.** Two matching frames are required for each clip, so moments shorter than about 2 seconds are not returned. Eight testing queries are like this, mostly from the farm video's quick montages ("pig", "chickens", "putting on boots", "family posing for a photo"). All eight rank the correct frame first (AP 1.00) but score F1 0. The two-frame minimum is a deliberate trade-off: allowing one-frame clips would return these moments, but would also return stray single frames in long videos, which lowered precision in earlier tests.
- **Look-alike objects.** CLIP compares the query with the whole frame, so a visually similar object can outrank the correct one. For "pig", the top match is a close-up of a calf, a pinkish-brown farm animal in the same setting, and YOLO cannot correct this since pig is not one of its 80 COCO classes. The same confusion explains most failed controls: "tomato soup" matches brewing tea, "a bowl of cereal with milk" matches chopped rosemary floating in a pot, and "a dog running in a field" matches the calf. Only 14 of 28 testing controls correctly return nothing.
- **Near misses.** CLIP scores for visually similar scenes are very close. "barn with red wooden doors" returns the barn's interior, which starts 5 seconds after the shot of the doors; the two shots share the building, lighting, and wood, and the interior happens to score higher. The result is F1 0 even though the returned clip is next to the correct one; frame-level metrics count this as a complete miss, though a user would likely find the doors by looking back a few seconds.
- **The stand-out check** costs 0.008 F1 (it rejected "Gate" and "Truck" on the pond video, which would score 0.15 and 0.53 without it).
- **YOLO** again changes little: F1 −0.007 (−0.039 to +0.016) and AP +0.014 (+0.001 to +0.028).

Tuned on these six videos, the best settings would be weight 0.02, floor 0.18, and margin 0.020 (F1 0.540), with none of the 28 controls returning nothing: the same trade as before, recall bought with controls. Search keeps its settings; the held-out scores are reported as they are.

Results are saved to `data/eval_holdout/results/`, in the same layout as `data/eval/results/`.

### QVHighlights

`src/evaluate_qvh.py` evaluates and tunes search on [QVHighlights](https://github.com/jayleicn/moment_detr), a human-annotated moment retrieval dataset: natural-language queries ("Woman holds up a green bottle."), each labelled with the moments of a 150-second YouTube clip where it happens, in 2-second steps (the same spacing search samples frames at). Unlike FineVideo's machine-made annotations, which cover only 44% of the frames where an object is visible, these labels are checked by people, so they are good enough to tune on. FineVideo's annotations are used only to prefill the hand-annotation templates.

```bash
python -m src.evaluate_qvh                 # 120 videos, about 1.2 GB
python -m src.evaluate_qvh --videos 200
```

Videos are streamed from the start of the official 144 GB archive (in random order) until `--videos` with published labels (train and val splits) are saved, then indexed together in `data/qvh/`. Each query is scored on its own video as in the hand-annotated evaluation, and also with QVHighlights' standard **R1@0.5 / R1@0.7**: whether the top clip overlaps a labelled moment with IoU of at least 0.5 or 0.7. Since every query appears in its video, the stand-out check is measured by how many real queries it wrongly rejects. The dataset is for research use only (annotations CC BY-NC-SA 4.0).

On 120 videos (8,956 frames, 122 queries; 95% bootstrap intervals by query), with the current settings (margin 0.040, clips grown to 0.06, stand-out 2.5):

| Score | Current | 95% interval |
|---|---|---|
| Precision | 0.637 | 0.579–0.692 |
| Recall | 0.756 | 0.704–0.806 |
| F1 | 0.629 | 0.580–0.676 |
| mAP | 0.707 | 0.662–0.751 |
| IoU | 0.516 | 0.464–0.567 |
| R1@0.5 | 0.451 | 0.361–0.541 |
| R1@0.7 | 0.311 | 0.230–0.393 |

Growing clips raised F1 by 0.063 (95% interval +0.030 to +0.097) while keeping the narrow margin that precision across a library needs. The queries are longer and more specific than the hand-annotated ones (98 of 122 are complex, such as "A girl and her mother cooked while talking with each other on facetime."), and complex queries are the hardest (F1 0.614 and R1@0.5 0.418, against 0.689 and 0.583 for moderate). Across the library of 120 videos, the query's own video is ranked first for 47% of queries (a random pick: 0.8%) and returned for 77%, with 3.74 other videos returned per query (unlabelled, so not all wrong).

What it showed about the settings, on far more independent videos than the hand-annotated set:

- **The stand-out check at 3.0 cost measurable F1.** It wrongly rejects 10.7% of real queries (2.5 rejects 3.3%), and 2.5 raises F1 by 0.035 (95% interval +0.012 to +0.063). Both reject the same global controls (11 of 18), so search uses 2.5, though 3.0 rejects two more per-video controls on the hand-annotated videos.
- **YOLO makes no measurable difference.** F1 stays within 0.624–0.650 for weights 0 to 0.06, and its AP gain is +0.006 (−0.003 to +0.014), as on the hand-annotated videos.

Results are saved to `data/qvh/results/results.json`, with every query's scores.

### Objects mode

`src/evaluate_objects.py` measures Objects mode, which shows YOLO detections directly. It has its own labels, `objects_<sample>.json`, marking every range where each object is visible.

```bash
python -m src.evaluate_objects --skip 0 1063 609 1735                            # tuning videos
python -m src.evaluate_objects --eval-dir data/eval_holdout --skip 3328 3312 3483 3494 3923 3383   # held-out
```

Objects were labelled by hand from the contact sheets, marking every time range where each COCO object is visible, with absent objects (`"ranges": []`) as controls. Each object is searched on its own video at cutoffs from 0.25 to 0.70 and scored frame by frame; results go to `results/objects_results.json`.

**Results.** Tuning videos: 29 objects, 35 controls. Held-out videos: 31 objects, 53 controls.

| | Cutoff | Precision | Recall | F1 (95% interval) | Objects returning nothing | Controls returning nothing |
|---|---|---|---|---|---|---|
| Tuning | 0.25 | 0.582 | 0.650 | 0.588 (0.420–0.773) | 5 | 20/35 |
| Tuning | 0.30 (best F1) | 0.601 | 0.646 | 0.600 (0.426–0.783) | 6 | 21/35 |
| **Tuning** | **0.50** (current) | 0.635 | 0.532 | 0.549 (0.364–0.715) | 8 | **30/35** |
| Held-out | 0.25 (best F1) | 0.742 | 0.697 | 0.675 (0.553–0.860) | 1 | 28/53 |
| Held-out | 0.30 | 0.749 | 0.673 | 0.666 (0.550–0.852) | 1 | 31/53 |
| **Held-out** | **0.50** (current) | 0.693 | 0.523 | 0.559 (0.415–0.787) | 5 | **42/53** |

Objects mode keeps 0.5: lower cutoffs gain some F1 but let 9–14 more controls through, and a wrong object costs more than a missed frame. Large objects such as people and cows are found well; misses are mostly small or partly hidden objects, and false detections are look-alikes (a horse for the husky, a dog for the calf).

### TAO (Objects mode on a public dataset)

`src/evaluate_tao.py` evaluates Objects mode on [TAO](https://taodataset.org) (Tracking Any Object), a public dataset that labels objects in video once per second.

```bash
python -m src.evaluate_tao                 # 120 videos, about 180 MB
python -m src.evaluate_tao --videos 60
```

The script downloads a random sample of TAO's everyday videos (labelled frames only), rebuilds them as 1 fps videos, and indexes them in `data/tao/`. COCO classes are mapped to TAO's LVIS categories (`COCO_TO_TAO`). TAO labels only moving objects, so precision is a lower bound, and its controls are random absent classes, so they are easier than the hand-picked ones. The data is for research use only.

**Results.** 120 videos, 2,208 frames, 108 labelled (video, class) pairs over 17 COCO classes, and 129 controls. Person is 61 of the pairs, so scores are also given without it:

| Cutoff | P | R | F1 (95% interval) | Pairs returning nothing | Controls returning nothing | F1 without person |
|---|---|---|---|---|---|---|
| 0.25 (best F1) | 0.824 | 0.731 | 0.756 (0.677–0.832) | 18 | 126/129 | 0.455 |
| 0.30 | 0.824 | 0.724 | 0.751 (0.671–0.827) | 18 | 127/129 | 0.443 |
| **0.50** (current) | 0.769 | 0.672 | 0.702 (0.615–0.786) | 24 | **129/129** | 0.354 |

Person is found almost everywhere (recall 0.95); other classes are harder in these often dim indoor scenes, where small held objects such as phones and books are mostly missed. A lower cutoff gains a little F1, but not enough to move it from 0.5. Results are saved to `data/tao/results/results.json`.

### Open-vocabulary detection (YOLO-World)

YOLO11 knows only the 80 COCO classes, so it cannot help queries such as "bucket" or "fishing rod". As an experiment, YOLO-World v2 (`yolov8s-worldv2.pt`) was run on the same frames with the 1,203 LVIS classes, with query words matched to LVIS class names. The sentence-search comparisons here and in the next section were made before clips grew, so their YOLO11 rows show the scores of that time.

**Search (F1 / mAP):**

| | Held-out (6 videos) | Tuning videos | QVHighlights |
|---|---|---|---|
| CLIP only | 0.454 / 0.701 | 0.660 / 0.797 | 0.572 / 0.702 |
| YOLO11, COCO (current detector) | 0.449 / **0.714** | 0.683 / **0.818** | 0.566 / 0.707 |
| YOLO-World, LVIS | **0.463** / 0.710 | **0.685** / 0.804 | **0.572** / **0.708** |
| Queries with a detector class (COCO → LVIS) | 33 → 55 of 84 | 31 → 37 of 57 | 98 → 102 of 122 |

No set changes measurably (held-out F1 +0.015, 95% interval −0.004 to +0.044). Many failing queries have no LVIS class ("Gate", "Lake") or match the wrong one ("Fish trap" → fish), and controls gain classes too ("tomato soup" → tomato, soup).

**Objects mode.** YOLO-World's detections were scored with the same hand labels, renamed to COCO names. Its confidences are much lower, so it returns almost nothing at 0.5 and is compared at its own cutoffs:

| Objects mode | Cutoff | F1 (95% interval) | Controls returning nothing |
|---|---|---|---|
| Tuning, YOLO11 (current) | 0.50 | **0.549** (0.364–0.715) | 30/35 |
| Tuning, YOLO-World | 0.20 | 0.323 (0.143–0.470) | 30/35 |
| Tuning, YOLO-World, best F1 | 0.05 | 0.467 (0.311–0.616) | 25/35 |
| Held-out (6 videos), YOLO11 (current) | 0.50 | 0.559 (0.415–0.787) | 42/53 |
| Held-out (6 videos), YOLO-World | 0.10 | **0.604** (0.478–0.742) | 43/53 |
| Held-out (6 videos), YOLO-World, best F1 | 0.05 | 0.604 (0.482–0.748) | 40/53 |

The two sets disagree: YOLO-World is far behind on the tuning videos, and ahead by 0.045 F1 on the held-out videos, within a wide interval and mostly from household objects in one video. On TAO, which labels LVIS classes, it was also scored on the classes only it knows:

| TAO, Objects mode | Cutoff | F1 (95% interval) | F1 without person | Controls returning nothing |
|---|---|---|---|---|
| COCO classes, YOLO11 (current) | 0.50 | **0.702** (0.615–0.786) | 0.354 | 129/129 |
| COCO classes, YOLO11 | 0.20 | 0.763 (0.683–0.838) | 0.468 | 124/129 |
| COCO classes, YOLO-World | 0.20 | 0.630 (0.545–0.716) | 0.345 | 124/129 |
| COCO classes, YOLO-World, best F1 | 0.05 | 0.745 (0.665–0.824) | 0.464 | 114/129 |
| LVIS-only classes, YOLO-World | 0.05 | 0.305 (0.191–0.427), recall 0.278 | | 476/520 |
| LVIS-only classes, YOLO-World | 0.25 | 0.143 (0.056–0.246), recall 0.116 | | 510/520 |

YOLO11 is ahead on the COCO classes at every cutoff, and on the LVIS-only classes YOLO-World finds only about a quarter of the labelled frames. With a vocabulary this large, each class is detected less accurately.

**Verdict.** YOLO11 stays the detector. YOLO-World makes no measurable difference in sentence search, is weaker in Objects mode on two of three sets, and costs about 60% more detection time (17.3 vs 11.0 ms per frame) and three times the detection storage.

### More classes without open vocabulary (Open Images)

A second option is a fixed-vocabulary detector trained on a larger dataset: YOLOv8s trained on Open Images V7 (`yolov8s-oiv7.pt`, 600 classes, including pig, chicken, tent, and cowboy hat). It was compared the same way as YOLO-World, with query words matched to its class names by CLIP text similarity.

**Search (F1; difference from the current YOLO11 with its 95% interval):**

| | Held-out (6 videos) | Tuning videos | QVHighlights |
|---|---|---|---|
| YOLO11, COCO (current detector) | 0.449 | 0.683 | 0.566 |
| YOLOv8s, Open Images | 0.456 | 0.705 | 0.578 |
| Difference | +0.007 (−0.017 to +0.038) | +0.022 (−0.007 to +0.056) | +0.013 (−0.005 to +0.031) |
| Queries with a detector class | 33 → 82 of 84 | 31 → 54 of 57 | 98 → 122 of 122 |

It is slightly ahead on all three sets, but no difference is measurable. Many queries match loosely ("chopping herbs" → weapon, juice), and the good matches ("pig", "tents in a forest") add only a small bonus to frames CLIP already ranks well.

**Objects mode:**

| Objects mode | Cutoff | F1 (95% interval) | Controls returning nothing |
|---|---|---|---|
| Tuning, YOLO11 (current) | 0.50 | **0.549** (0.364–0.715) | 30/35 |
| Tuning, Open Images, best F1 | 0.05 | 0.252 (0.104–0.461) | 30/35 |
| Held-out (6 videos), YOLO11 (current) | 0.50 | **0.559** (0.415–0.787) | 42/53 |
| Held-out (6 videos), Open Images, best F1 | 0.05 | 0.427 (0.265–0.604) | 46/53 |
| TAO, COCO classes, YOLO11 (current) | 0.50 | **0.702** (0.615–0.786) | 129/129 |
| TAO, COCO classes, Open Images, best F1 | 0.05 | 0.628 (0.535–0.721) | 128/129 |

It is the weakest of the three detectors in Objects mode, often answering with a parent class (a bowl as "food", a truck as "land vehicle"). Neither larger vocabulary pays off: both find COCO's classes less reliably, and their extra classes add little to sentence search, where CLIP already recognises them. Adding specific new objects would more likely need fine-tuning YOLO11 on them.

## Tests

```bash
python -m pytest tests -q
```

The tests cover every module except `video_download.py`; of `evaluate.py`, only the confidence intervals and the controls file are tested, as are the label helpers of `evaluate_qvh.py`, the label files and templates of `evaluate_objects.py`, and the class mapping, labels, video sample, and remote zip reading of `evaluate_tao.py`. They use a fake CLIP encoder and a fake YOLO detector, so no model weights are downloaded, and each test uses its own temporary SQLite database, so `data/processed/metadata.db` is never touched.

Indexing real frames requires `torch`, `openai-clip`, `faiss-cpu`, and `ultralytics` (see `requirements.txt`). The first CLIP run downloads ViT-B/32 weights, and the first YOLO run downloads `yolo11s.pt` to `data/models/`.

## Project layout

```
data/videos/                 # put source videos here
data/processed/frames/       # extracted JPEGs (deleted after indexing)
data/processed/metadata.db   # SQLite frame metadata
data/index/                  # FAISS index + 512-d embeddings
data/models/                 # downloaded YOLO weights
data/eval/                   # evaluation videos, index, queries, object labels, and results
data/eval_holdout/           # held-out evaluation videos, never used for tuning
data/qvh/                    # QVHighlights videos, annotations, index, and results
data/tao/                    # TAO videos (rebuilt from labelled frames), labels, index, and results
data/reference/              # reference frame embeddings for the stand-out check
app.py                       # Streamlit GUI: upload, index, search, and play clips
src/video_processor.py       # OpenCV ingest and sampling
src/database.py              # SQLite frame metadata
src/clip_encoder.py          # CLIP ViT-B/32 image/text embeddings
src/object_detector.py       # YOLO object detection and frame re-reading
src/index_builder.py         # FAISS index construction and cleanup
src/clip_grouping.py         # group matching frames into clips
src/search.py                # query → CLIP text (prompt templates) + YOLO classes → frame scores → clips (relative cutoff)
src/reference.py             # builds and loads the reference frames for the stand-out check
src/evaluate.py              # precision / recall evaluation and floor / margin / YOLO weight tuning on FineVideo
src/contact_sheet.py         # timestamped contact sheets of a video's sampled frames, for annotation
src/evaluate_qvh.py          # evaluation and tuning on QVHighlights (human-annotated moments)
src/evaluate_objects.py      # Objects mode evaluation against hand labels of where each object is visible
src/evaluate_tao.py          # Objects mode evaluation on TAO videos (labels once per second)
src/main.py                  # CLI (extract | index | search)
src/video_download.py        # downloads a sample video from Hugging Face FineVideo
tests/
requirements.txt
README.md
```
