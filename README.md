# Visual Search for Videos

Video visual search system to perform Natural-language search over video content. The program can be run from bash or with Streamlit GUI.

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

The reference frame embeddings for search's stand-out check (`data/reference/`, 0.7 MB) are included in the repository. To rebuild them, run `python -m src.reference` (downloads about 1.1 GB, which is deleted afterwards).

The Streamlit GUI needs Streamlit 1.67 or later.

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

While the frame images still exist, `index` runs **YOLO11** (Ultralytics, `yolo11s.pt` by default) on every frame and saves each detected object to the `detections` table in `metadata.db`. It detects the 80 COCO classes (person, car, truck, dog, chair, …). Detections down to confidence `0.10` are saved; search applies its own, higher cutoff. The first run downloads the weights to `data/models/`.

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

CLIP scores can vary widely with query complexity, so a fixed threshold will let dozens of frames through for some queries and almost none for others. A cutoff relative to the best frame is used as a threshold. The floor ensures no clips will be returned if there are no valid matches. Each video gets its own cutoff, so a video where the query only appears briefly still returns its best clip.

The trade-off is recall on broad queries. A query that matches much of a video, such as "trees" or "construction site", keeps only the frames close to its best one.

The floor (`0.25`) and margin (`0.040`) were chosen for precision across a library rather than for the best F1 within one video (see "Precision across videos" in the evaluation below), and `YOLO_WEIGHT` (`0.03`) for the best macro F1. In code, `search_query(..., floor=0.2, margin=0.06)` changes them for one search, and `search_query(..., threshold=0.3)` uses one fixed cutoff instead.

**Stand-out check.** Every prompt has a best frame in every video, even one the video never shows ("a cat sleeping on a sofa"), and CLIP's raw scores cannot tell the two apart: "man riding a bicycle" reaches 0.308 on a husky video, above many real matches. What differs is whether the best frame stands out. Each query is also scored on a fixed **reference set** of 660 frames (10 from each of 66 varied FineVideo videos, none of them in the library or the evaluation set; `src/reference.py`), and a video is only returned when its best CLIP score is at least `MIN_STAND_OUT` (`3.0`) standard deviations above the query's mean on those frames:

```
stand-out(video) = (best CLIP score in the video - mean over reference frames) / std over reference frames
```

The comparison is against a fixed set rather than the library, because a library of similar videos would make its own content look ordinary: in a library that is mostly dog videos, "a dog" stands out from the reference frames by 3.6–4.7 in every dog video, but by under 2 compared with the library itself. The reference set is built once with `python -m src.reference` (it downloads two FineVideo shards, about 1.1 GB, and keeps only `data/reference/reference_embeddings.npy`, 0.7 MB, with the source videos listed in `reference_sources.json`). Without it, search skips the check. `search_query(..., min_stand_out=None)` turns it off for one search.

A query's complexity (simple: 1–2 content words, moderate: 3–4, complex: 5+, after dropping filler words such as "a" and "the"; `STOPWORDS` in `src/search.py`) does not change search: every query uses the same floor, margin, and YOLO weight. Earlier versions used a fixed threshold per complexity level; the relative cutoff replaced them because every level's F1 peaks at about the same margin (0.045, 0.040, and 0.060 for simple, moderate, and complex queries on the four evaluation videos). The evaluation still breaks results down by complexity.

Two settings for complex queries alone were tried and dropped. On the 11 complex queries, measured with the earlier floor 0.24 and margin 0.045:

| Complex queries | Precision | Recall | F1 | mAP |
| --- | --- | --- | --- | --- |
| **margin 0.045, YOLO weight 0.03** (same for every query) | 0.765 | 0.742 | **0.713** | 0.748 |
| margin 0.045, YOLO weight 0.015 (dropped) | 0.741 | 0.767 | 0.709 | **0.758** |
| margin 0.030, YOLO weight 0.015 (dropped) | **0.834** | 0.604 | 0.663 | **0.758** |

- **Smaller margin.** On the first three videos (6 complex queries) margin 0.030 looked best, but with the fourth video it lost F1: it buys precision with more recall than it is worth.
- **Smaller YOLO weight.** Halving it for complex queries, which describe more than the objects YOLO detects, made no measurable difference: from no YOLO at all to 1.5 times the weight, their F1 stays within 0.702–0.715.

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
2. **Join nearby frames.** A frame joins the current clip when it is at most one sampling interval plus `merge_gap_sec` (2 s) after the previous matching frame. With the default 2 s sampling that is 4 s, so a single missed frame in the middle of a scene does not split it into two clips. A longer gap starts a new clip.
3. **Drop clips that are too small.** A clip needs at least 2 matching frames (`min_frames`), so one stray frame in a long video is not returned. Short videos need fewer: one matching frame per three sampled frames, at least 1. A video with fewer than 6 sampled frames can therefore match on a single frame.
4. **Set the start and end.** Each clip runs from half a sampling interval before its first frame to half an interval after its last, clamped to the video's length. A frame stands for the time around it, so 4 matching frames sampled 2 s apart (11 s to 17 s) make the clip 10–18 s.
5. **Score the clip.** A clip's score is the average score of its frames, and its peak is its best frame.

The sampling interval is read from each video's frame records. It is 2 s by default, but shorter for videos too short to give 5 frames at 2 s (see `--interval` under [Extract frames](#extract-frames)), so steps 2 and 4 stay accurate for short videos.

Example: a 30 s video sampled every 2 s whose frames at 4, 6, 10, and 24 s match. Frames 4, 6, and 10 s join one clip (gaps of 2 s and 4 s), giving 3–11 s. The frame at 24 s is alone, and the video has 15 frames, so it needs 2 matching frames and is dropped.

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
  - **Objects:** no prompt; choose one or more objects from the ones YOLO found in your videos (each listed with how many frames it appears in) and click **Search**. It returns every moment where YOLO detected all of them with a confidence of at least `0.5` (`OBJECT_SEARCH_MIN_CONFIDENCE`), most confident first (`search_objects`). The sentence search's YOLO bonus counts detections from `0.25`, but here detections are the whole result, so less certain ones are left out to avoid false positives; the frame counts in the list use the same `0.5`. This is a separate mode rather than a bigger YOLO weight in sentence search: on the evaluation set, raising the weight for one-word object queries lowered F1, because YOLO's classes are broad ("women" → person) and it misses objects.

  Matching videos are shown as cards like the Library's, best match first. A toggle next to **Search Results** switches between one row of 3 per page and two rows of 4 per page (`SEARCH_LAYOUTS` in `app.py`); switching keeps the first video that was on screen in view. When there is more than one page, arrows and the page number below the results move between pages; a new search starts on page 1. Each card has a time bar under its thumbnail with the matched clips highlighted (hover over a block for its times), and a caption with the number of matching clips and the best score (for example "8 clips · best 0.284"; in Objects mode, the YOLO confidence). Clicking a thumbnail opens a large pop-up player whose time bar also highlights the clips: it starts at the first clip, **Next clip** jumps to the next one (after the last, back to the first), clicking a highlighted block jumps to that clip, and clicking elsewhere on the bar seeks. The player is plain HTML5 in `PLAYER_HTML` in `app.py`, and the video is streamed by Streamlit the same way `st.video` streams files.
- **Add videos:** upload `.mp4`, `.avi`, or `.mov` files and click **Index**. Uploads are saved to `data/videos/`, then frames are extracted, encoded with CLIP, and detected with YOLO, the same as `extract` followed by `index`.
- **Library:** every indexed video (including ones indexed from the command line) in a grid of thumbnails with its frame count, 4 per row and 8 per page (`LIBRARY_COLUMNS` and `LIBRARY_PER_PAGE` in `app.py`). When there is more than one page, arrows and the page number below the grid move between pages. Clicking a thumbnail (it has a play icon on top) opens the video in a large pop-up player; this works the same on the Home page. The **✕** at the top right of a video's card asks for confirmation, then removes its embeddings, frame metadata, and YOLO detections from the index and deletes the video file. Deleted videos cannot be restored. Only files in `data/videos/` are deleted; a video indexed from another folder is removed from the index but its file is left in place.

It uses the same `data/` folders as the command line, so videos indexed in either place are searchable in both. CLIP and YOLO are loaded once, when first needed. Uploads are limited to 200 MB per file by default; raise it with `streamlit run app.py --server.maxUploadSize 1000` (in MB). Browsers play `.mp4` (H.264) reliably, but may not play `.avi` or some `.mov` files, which can still be indexed and searched.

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

**Index time.** Each sample's indexing is timed by stage: frame extraction, CLIP encoding, and YOLO detection. The timing run extracts frames to a temporary folder and saves nothing to the index. The models are loaded and warmed up on one frame first, so model load time is not counted. Times are stored in `data/eval/index_times.json` and reused, so a sample is timed again only with `--retime-index` or a different `--yolo-model`.

A query with `"ranges": []` is a **control**: something the video never shows, such as "chocolate cake". Search should return nothing for it. Controls are reported separately as pass (no clip returned) or fail. They are left out of precision, recall, F1, and mAP, and are not used for tuning.

Each run prints, for every query of every video, its complexity level, the cutoff search used, and its frame-level precision, recall, F1, average precision, and temporal IoU, next to the F1 and AP of the same query searched with CLIP alone and the YOLO classes it names. Temporal IoU compares the returned clips with the relevant frames grouped into spans the same way search builds clips (each run of consecutive relevant frames, padded by half the sampling interval), so a perfect match scores 1. Comparing against the annotated ranges directly would cap it near 0.83, since they are padded by only 0.5 s. Each video gets a macro F1 and mAP line; then come macro averages over all videos, the same scores with one fixed `0.25` cutoff for comparison, and a random baseline.

It then compares CLIP + YOLO against CLIP alone, over all queries and over the queries that name a COCO object, tries YOLO weights from `0` to `0.15` at the current floor and margin, and shows each complexity level's precision, recall, and F1 at the current settings.

**Joint tuning.** For each YOLO weight, it tries floors from `0.18` to `0.30` and margins from `0.005` to `0.08`, and keeps the pair with the best macro F1 over all queries of all videos. The weight with the best macro F1 wins, and the report says when it differs from `YOLO_WEIGHT`, `SCORE_FLOOR`, and `MATCH_MARGIN`.

Controls appear under each video, in the summary ("Controls returning nothing"), in a `ctrl` column of the joint tuning table, and in the cross-video check. The frames of a failed control are saved in its `fp` folder.

**Cross-video check.** With several videos, it tunes on all videos but one and scores the one left out, next to the current settings and settings tuned on that video itself. Settings tuned on other videos show how well tuning carries over to a new video.

### Results

Four FineVideo samples, 57 hand-annotated queries and 20 controls in all:

- **Sample 0**: a 208 s video about training heavy equipment operators (105 frames, 12 queries).
- **Sample 1063**: a 264 s first-person video of a husky on a street, in a dog park, on a skateboard, and on park paths (133 frames, 13 queries).
- **Sample 609**: a 202 s list of unhealthy foods: ice cream, pizza, fries, burgers, candy, soda, bread, chips, steak, beer, baked goods, and apples, mostly stock footage (101 frames, 17 queries).
- **Sample 1735**: a 221 s travel vlog, John Green's trip through Indianapolis to Crown Hill Cemetery: talking to the camera in his office, a dashcam drive, the cemetery gate, mausoleums and obelisks, old portrait photos, and wide shots of graves (111 frames, 15 queries).

Each video has controls ("man riding a bicycle", "chocolate cake", "a cat sleeping on a sofa", "people swimming in a pool") plus content from another video ("a husky on a leash", "excavator digging dirt"). "chocolate cake" is left out for sample 609, which shows chocolate brownies.

Every combination of prompt and cutoff, each with its own settings tuned jointly on the first three videos (measured before sample 1735 was added):

| Prompt | Cutoff | Macro F1 | mAP | Controls returning nothing |
| --- | --- | --- | --- | --- |
| query as typed | threshold per complexity level | 0.614 | 0.784 | 14/15 |
| query as typed | relative (floor + margin) | 0.694 | 0.784 | 3/15 |
| templates | threshold per complexity level | 0.628 | 0.777 | 14/15 |
| **templates** | **relative (floor + margin)** — used | **0.705** | **0.799** | 10/15 |

Templates help under either cutoff. The relative cutoff finds more, while the per-complexity thresholds reject more controls because they tune high (0.270–0.285). At the same rejection rate the relative cutoff still wins: with floor 0.28 it rejects 14/15 controls at F1 0.655, against 0.628.

With the current settings (YOLO weight 0.03, floor 0.25, margin 0.040, stand-out 3.0), per video:

| Video | Macro F1 | mAP | CLIP only: F1 / mAP | Index time (extract + CLIP + YOLO) | Per frame |
| --- | --- | --- | --- | --- | --- |
| 0 (heavy equipment) | 0.525 | 0.735 | 0.591 / 0.694 | 5.2 s (1.7 + 2.2 + 1.3) | 50 ms |
| 1063 (husky) | 0.501 | 0.682 | 0.482 / 0.701 | 5.8 s (1.9 + 2.5 + 1.4) | 44 ms |
| 609 (food) | 0.877 | 0.927 | 0.877 / 0.894 | 4.4 s (1.5 + 1.8 + 1.1) | 43 ms |
| 1735 (travel vlog) | 0.746 | 0.880 | 0.681 / 0.853 | 4.8 s (1.5 + 2.1 + 1.2) | 43 ms |
| **All four** | **0.683** | **0.818** | 0.675 / 0.797 | **20.2 s** for 450 frames | **45 ms** |

Macro precision over all four videos is 0.772 and recall 0.685. Mean temporal IoU is 0.597: ranking is good (mAP 0.818), and the IoU gap comes from broad queries keeping only the frames near their best one, and from clips splitting where a frame in the middle of a scene dips below the cutoff.

Index times were measured on an NVIDIA GeForce RTX 3050 Laptop GPU, with one frame sampled every 2 s. That indexes about 45 times faster than real time. YOLO adds about a quarter of the index time (1.1–1.4 s per video) for its +0.008 F1 and +0.021 mAP. Search time is not included.

The food video is the easiest. Its segments are short, each shows one food up close, and the narration's topics change cleanly. It is also where YOLO helps most: its food classes appear in few frames each (pizza in 9 of 101, cake in 13) and are detected reliably. "slice of carrot cake on a plate" goes from AP 0.81 with CLIP alone to 1.00, and "potato chips in a glass bowl" from AP 0.64 to 1.00.

On the travel vlog, distinct scenes are found exactly: "man in a plaid shirt", "man wearing a blue beanie", "glass office building with a dinosaur sculpture", and "black and white photo of two men sitting" all score F1 1.00, and YOLO's traffic light class lifts "traffic lights" from F1 0.46 to 0.86. Its weak spot is look-alikes in a video full of similar stone. "large granite monument with four stone columns" scores F1 0.33 (AP 0.18): every frame of the cemetery shows grey stone monuments, and CLIP does not count columns. Broad queries lose recall as on the other videos: "cemetery" covers most of the video but returns 31% of it.

Compared with the per-complexity thresholds, the gain on the first two videos mostly goes to queries whose frames ranked well but were swamped at a fixed threshold:

- "dog drinking from a water fountain": 0.07 → 1.00
- "woman putting on a hard hat": 0.33 → 1.00
- "skateboard": 0.15 → 0.71
- "women": 0.24 → 0.62
- "exterior of WorkBC building": 0.00 → 0.40

The cost is recall on queries whose matches are spread over much of the video, because only frames near the best one are kept:

- "man in a black jacket": 0.67 → 0.30
- "people standing in the dog park": 0.57 → 0.36
- "trees": 0.63 → 0.45

"man sitting on a bench" still scores 0. The man is small and at the edge of the frame, and neither CLIP nor YOLO ranks those frames high.

YOLO does little or harms when its class is everywhere (a person in 63 of 105 frames of sample 0) or often missed (a dog in only 43 of 133 frames of sample 1063, missing the husky seen from behind). Query words are matched to classes by keyword, so "gummy bears" maps to YOLO's `bear` (the animal); YOLO found no bears in sample 609, so it did no harm there.

**Controls: 18 of 20 return nothing** (16 without the stand-out check, which rejects "man riding a bicycle" on the travel vlog and on sample 0). The two that still fail are near misses on the husky video, where the prompt really does stand out:

- "man riding a bicycle": 28 frames, best score 0.308, stand-out 4.2. The first-person shots moving along streets and paths look like riding to CLIP.
- "excavator digging dirt": 4 frames, 0.281, stand-out 3.2. The dog park and field are bare dirt.

The stand-out check also drops "man in a black jacket" and "man sitting on a bench" (which was never found, F1 0) in their own videos, so five real queries return nothing: those two, plus the three lost to the floor below.

No floor separates real queries from controls: the weakest real queries' best frames score about 0.25–0.28, while controls reach 0.308. At weight 0.03 and margin 0.040, each query scored on its own video (without the stand-out check; the evaluation's sweeps and tuning leave it out):

| Floor | Precision | F1, real queries | Controls returning nothing | Real queries that return nothing |
| --- | --- | --- | --- | --- |
| 0.24 | 0.797 | 0.697 | 14/20 | 0 |
| **0.25** (current) | 0.776 | 0.688 | 16/20 | 3 |
| 0.26 | 0.762 | 0.675 | 17/20 | 5 |
| 0.28 | 0.748 | 0.652 | 19/20 | 7 |
| 0.30 | 0.680 | 0.567 | 20/20 | 13 |

Scored on its own video, a higher floor only removes results, so precision falls too: a query that returns nothing counts as precision 0. The three queries lost at 0.25 are one-word ones whose best frames score close to the floor: "women" (0.258), "trees" (0.249), and "tunnel" (0.281, where the narrower margin leaves a single frame, too few for a clip). Across a library the floor pays off, as the next section shows.

**Precision across videos.** The app searches every indexed video at once, which the per-video scores above do not measure: a query can also return frames from a video that never shows it. Searching each query over all four videos together, with every frame outside the query's own video counted as a false positive (strict, since a few generic queries such as "trees" do appear in more than one video), and the video margin (`VIDEO_MARGIN`, `0.02`) on:

| Floor | Margin | Precision | Recall | F1 | Real queries that return nothing | Controls that return clips |
| --- | --- | --- | --- | --- | --- | --- |
| 0.24 | 0.045 | 0.693 | 0.720 | 0.653 | 0 | 16/20 |
| **0.25** | **0.040** (current) | **0.736** | 0.682 | **0.657** | 0 | **12/20** |
| 0.25 | 0.035 | 0.748 | 0.653 | 0.647 | 1 | 12/20 |
| 0.26 | 0.040 | 0.720 | 0.665 | 0.641 | 2 | 12/20 |

With the stand-out check added, precision rises to 0.749 and F1 to 0.666 (recall 0.667; two real queries return nothing). Stand-out 2.5 changes nothing measurable and 3.5 drops six real queries (F1 0.617), so search uses 3.0. Controls that return clips stay at 12/20 in this table because several controls are, by design, content from another evaluation video ("excavator digging dirt" is a control for the husky video but appears in the heavy-equipment video), and finding them there is correct.

On a separate check of every (query, video) pair, whether the video's best frame passes, the stand-out check at 3.0 keeps 53 of 57 real matches while the wrong videos that pass fall from 84 of 191 (floor only) to 27, and controls from 6 of 20 to 2.

Floor 0.25 and margin 0.040 cut false positives across videos (precision 0.693 → 0.736, four fewer controls returning clips) at the same F1, which is why search uses them; the F1-tuned 0.24 and 0.045 find a little more within a single video. Higher floors reject no more controls, and requiring 3 frames per clip instead of 2 drops precision to about 0.52, because short real moments disappear. Turning the video margin off drops precision to 0.43, and tightening it to 0.01 drops the right video for more queries.

The cross-video check (macro F1; settings tuned on the other three videos, scored on the one left out):

| Video | Current settings | Tuned on the other videos | Tuned on itself |
| --- | --- | --- | --- |
| 0 | 0.525 | 0.568 | 0.666 |
| 1063 | 0.501 | 0.345 | 0.556 |
| 609 | 0.877 | 0.853 | 0.930 |
| 1735 | 0.746 | 0.698 | 0.814 |

Tuned for F1 on any three videos, the floor and margin stay close together (0.24–0.25 and 0.045–0.050). The YOLO weight is not stable: tuned without sample 1063 it lands on 0.15, which drops sample 1063 to 0.345, since YOLO misses the husky in most of its frames.

Joint tuning for F1 within each video finds weight 0.06, floor 0.25, margin 0.050 (F1 0.709, mAP 0.814, 13/20 controls), against 0.688, 0.818, and 16/20 for the current floor and margin (without the stand-out check), which are chosen for precision across videos instead. With 57 queries on four videos, treat the tuned values as a reasonable default rather than a general result.

Results are saved to `data/eval/results/`:

```
data/eval/results/
  results.json                      # all scores, sweeps, joint tuning, cross-video check, index times
  per_query_precision_recall.png
  per_query_ap_iou.png
  precision_recall_curve.png        # one curve per complexity level, over match margins
  f1_by_margin.png                  # F1 vs. match margin per complexity level
  yolo_weight_sweep.png             # macro F1 and mAP vs. YOLO weight
  frames/                           # tp / fp / fn frame images per query
  clips/                            # predicted / expected clips per query
```

### Shard evaluation

`src/evaluate_auto.py` checks search on many more videos, with queries taken from FineVideo's own annotations instead of written by hand:

```bash
python -m src.evaluate_auto              # shard 100 (33 videos)
python -m src.evaluate_auto --shard 200
```

It downloads one FineVideo shard (33 videos, about 540 MB), saves each video with its annotations in `data/eval_auto/videos/`, and indexes them all together in `data/eval_auto/`, so every query is searched across the whole shard as in the app. FineVideo describes each video in timestamped scenes: the **props** seen in each part ("Construction site in the background with excavator, dump truck, and bulldozer.") and the **activities** ("Sara explains her prior exposure to heavy equipment."). Every prop becomes a query, and so does every activity that describes something visible: activities about speech ("explains", "talks about", "monologue") are dropped, and character names are replaced with "a person" ("Johnny and Danny put on ties" → "two people put on ties"), since CLIP cannot know who Danny is. The frames inside an annotation's time span are its relevant frames. Shards holding the hand-annotated samples (0, 18, 32, 52) or the reference frames (144, 149) are refused.

These labels are machine-made and coarse: a span covers a whole activity, so the prop may only be on screen for part of it, and a prop seen outside its span, or in another video, is not labelled there. Generic props ("Cell phone", "Microphone", "Marker") appear in many videos of a shard but are labelled in one. Precision against them understates search, so the report leads with ranking metrics, and the thresholds are still tuned on the hand-annotated videos only.

On shard 100 (33 videos in 8 categories, 4,842 frames, 351 queries: 189 props and 162 activities):

| Queries | n | Own video ranked first | Own video in top 5 | mAP in own video | Random mAP |
|---|---|---|---|---|---|
| All | 351 | **0.675** | 0.855 | 0.309 | 0.123 |
| Props | 189 | 0.556 | 0.778 | 0.384 | |
| Activities | 162 | 0.815 | 0.944 | 0.222 | |
| Simple | 92 | 0.500 | 0.739 | 0.365 | |
| Moderate | 84 | 0.631 | 0.845 | 0.341 | |
| Complex | 175 | 0.789 | 0.920 | 0.264 | |

Choosing a random video would rank the right one first 3% of the time (1 of 33). Finding the right video is the strong part: the query's own video is ranked first for two thirds of the queries and is in the top five for 86%. Longer, more specific prompts find their video more often (complex 0.789 vs simple 0.500), because short props such as "Binder" or "White paper" also appear, unlabelled, in other videos. Locating the moment inside the video is weaker against these labels: mAP 0.309, 2.5 times random, and the best frame is inside the span for 31% of queries. CLIP alone gives nearly the same numbers (own video first for 0.672, mAP 0.307), since only 96 of the queries name a COCO object.

With every cutoff on (as the app runs), search returns the query's own video for 74% of queries and 1.1 other videos on average; frame-level F1 is 0.161 and IoU 0.116. These are far below the hand-annotated results (F1 0.683), largely because of the coarse spans and missing labels above, so read them as a lower bound rather than as search quality.

Results are saved to `data/eval_auto/results/results_shard0100.json`, with every query's scores.

## Tests

```bash
python -m pytest tests -q
```

The tests cover every module except `video_download.py` and `evaluate.py` (`evaluate_auto.py` is covered for its query generation only). They use a fake CLIP encoder and a fake YOLO detector, so no model weights are downloaded, and each test uses its own temporary SQLite database, so `data/processed/metadata.db` is never touched.

Indexing real frames requires `torch`, `openai-clip`, `faiss-cpu`, and `ultralytics` (see `requirements.txt`). The first CLIP run downloads ViT-B/32 weights, and the first YOLO run downloads `yolo11s.pt` to `data/models/`.

## Project layout

```
data/videos/                 # put source videos here
data/processed/frames/       # extracted JPEGs (deleted after indexing)
data/processed/metadata.db   # SQLite frame metadata
data/index/                  # FAISS index + 512-d embeddings
data/models/                 # downloaded YOLO weights
data/eval/                   # evaluation videos, index, queries, and results
data/eval_auto/              # shard evaluation: one FineVideo shard, its index, and results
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
src/evaluate_auto.py         # shard evaluation with queries generated from FineVideo's annotations
src/main.py                  # CLI (extract | index | search)
src/video_download.py        # downloads a sample video from Hugging Face FineVideo
tests/
requirements.txt
README.md
```
