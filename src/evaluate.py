"""
Evaluate search precision and recall on FineVideo samples.

Downloads each video from FineVideo, stores its annotations in SQLite, and
writes a queries file next to it, prefilled with the video's prop
annotations and blank slots for the rest. Edit or fill in each query's text
and the time ranges where it appears; those ranges are the ground truth.

A query whose ranges are an empty list ([]) is a control: something the
video never shows, so search should return nothing for it.

Several samples are evaluated together: thresholds and the YOLO weight are
tuned on the queries of all videos, and a cross-video check tunes on all
but one video and scores the one left out.

Everything is written to data/eval/, so the main index and metadata.db are
never touched.

Dataset: https://huggingface.co/datasets/HuggingFaceFV/finevideo
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

import src.database as database
from src.index_builder import (
    EMBEDDING_FILENAME,
    build_index,
    detect_indexed_videos,
    load_unindexed_records,
)
from src.object_detector import DEFAULT_MODEL
from src.search import (
    COMPLEXITY_LEVELS,
    EXTEND_MARGIN,
    MATCH_MARGIN,
    SCORE_FLOOR,
    YOLO_WEIGHT,
    combine_scores,
    encode_query,
    find_clips,
    load_faiss_index,
    prompt_complexity,
    query_classes,
    search_query,
    yolo_scores,
)
from src.video_processor import make_video_id, process_video

EVAL_DIR = Path("data/eval")
FINEVIDEO_REPO = "HuggingFaceFV/finevideo"
SAMPLE_INTERVAL_SEC = 2.0
# One fixed cutoff for every query, reported as the baseline the relative
# cutoff must beat
FIXED_THRESHOLD = 0.25
# Score floors and match margins tried when tuning the cutoff
SWEEP_FLOORS = np.round(np.arange(0.18, 0.301, 0.01), 3)
SWEEP_MARGINS = np.round(np.arange(0.005, 0.0801, 0.005), 3)
# Prompt complexity levels, simplest first
LEVELS = list(COMPLEXITY_LEVELS)
# YOLO weights tried when tuning how much detections add to CLIP scores
SWEEP_YOLO_WEIGHTS = np.round(np.arange(0.0, 0.151, 0.01), 3)
# Number of blank queries written for each downloaded video
NUM_QUERY_SLOTS = 15
# Queries that no evaluation video shows, searched across all of them
GLOBAL_CONTROLS_FILENAME = "controls_all.json"
# Bootstrap resamples behind each confidence interval, and the interval's level
BOOTSTRAP_SAMPLES = 10_000
CONFIDENCE_LEVEL = 0.95
# Per-query scores that get confidence intervals
CI_METRICS = {"precision": "Precision", "recall": "Recall", "f1": "F1", "ap": "AP", "iou": "IoU"}
# Paired per-query differences behind the README's comparisons: (score, baseline, label)
CI_DIFFERENCES = {
    "yolo_f1": ("f1", "clip_f1", "F1, CLIP + YOLO minus CLIP alone"),
    "yolo_ap": ("ap", "clip_ap", "AP, CLIP + YOLO minus CLIP alone"),
    "stand_out_f1": ("f1", "no_stand_out_f1", "F1, with minus without the stand-out check"),
}

# Categorical slots from the dataviz reference palette
COLORS = {
    "precision": "#4772a6",
    "recall": "#d06e47",
    "f1": "#1baf7a",
    "ap": "#4772a6",
    "iou": "#1baf7a",
    "surface": "#fcfcfb",
    "text": "#0b0b0b",
    "muted": "#52514e",
    "grid": "#e4e3df",
}
# One color per complexity level, in the palette's fixed order
LEVEL_COLORS = {"simple": "#4772a6", "moderate": "#d06e47", "complex": "#1baf7a"}


class CachedTextEncoder:
    """Wrap an encoder so each query is only encoded once."""

    def __init__(self, encoder) -> None:
        self.encoder = encoder
        self.cache: dict[str, np.ndarray] = {}

    def encode_text(self, query: str) -> np.ndarray:
        if query not in self.cache:
            self.cache[query] = self.encoder.encode_text(query)
        return self.cache[query]


def use_eval_database(eval_dir: Path) -> None:
    """Point the metadata DB at the eval directory and create the tables."""
    database.DB_PATH = eval_dir / "metadata.db"
    database.initialize_database()
    with database.get_connection() as conn:
        #table for the FineVideo annotations of each downloaded video
        conn.execute("""
            CREATE TABLE IF NOT EXISTS finevideo_metadata (
                video_id TEXT PRIMARY KEY,
                video_path TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            )
        """)


def save_finevideo_metadata(video_id: str, video_path: Path, metadata: dict) -> None:
    with database.get_connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO finevideo_metadata VALUES (?, ?, ?)",
            (video_id, str(video_path), json.dumps(metadata, ensure_ascii=False)),
        )


def load_finevideo_metadata() -> list[tuple[str, Path, dict]]:
    with database.get_connection() as conn:
        rows = conn.execute(
            "SELECT video_id, video_path, metadata_json FROM finevideo_metadata"
        ).fetchall()
    return [
        (row["video_id"], Path(row["video_path"]), json.loads(row["metadata_json"]))
        for row in rows
    ]


def download_sample(video_dir: Path, skip: int) -> tuple[Path, dict]:
    """
    Download one FineVideo sample and save its mp4. Returns the path and metadata.
    Only the Parquet row group holding the sample is downloaded: the shards
    are found from their footers, so earlier videos are never fetched.
    """
    import json as json_module

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    print("Connecting to FineVideo...", flush=True)
    fs = HfFileSystem()
    shards = sorted(fs.glob(f"datasets/{FINEVIDEO_REPO}/data/train-*.parquet"))
    print(f"Finding sample {skip}...", flush=True)
    start = 0
    for shard in shards:
        parquet = pq.ParquetFile(fs.open(shard))
        for group in range(parquet.metadata.num_row_groups):
            rows = parquet.metadata.row_group(group).num_rows
            if skip < start + rows:
                print(f"Fetching sample {skip} from {shard.split('/')[-1]}...", flush=True)
                table = parquet.read_row_group(group, columns=["mp4", "json"])
                sample = table.slice(skip - start, 1).to_pylist()[0]
                metadata = sample["json"]
                if isinstance(metadata, str):
                    metadata = json_module.loads(metadata)

                video_dir.mkdir(parents=True, exist_ok=True)
                video_path = (video_dir / f"finevideo_{skip:05d}.mp4").resolve()
                video_path.write_bytes(sample["mp4"])
                print(f"Saved video to {video_path}")
                return video_path, metadata
            start += rows
    raise ValueError(f"FineVideo has only {start} samples; --skip {skip} is out of range.")


def prepare_video(eval_dir: Path, skip: int, queries_path: Path,
                  yolo_model: str = DEFAULT_MODEL) -> tuple[str, dict]:
    """
    Download, extract, and index the sample unless it is already indexed.
    A blank queries file is written after the download if none exists yet.
    An indexed sample without detections from yolo_model is detected again.
    """
    video_path = (eval_dir / "videos" / f"finevideo_{skip:05d}.mp4").resolve()
    video_id = make_video_id(video_path)

    stored = {vid: meta for vid, _, meta in load_finevideo_metadata()}
    if video_id in stored and database.is_video_indexed(video_id) and video_path.is_file():
        print(f"Using indexed sample: {video_path.name}")
        detect_indexed_videos(model_name=yolo_model)
        return video_id, stored[video_id]

    video_path, metadata = download_sample(eval_dir / "videos", skip)
    save_finevideo_metadata(video_id, video_path, metadata)
    if not queries_path.is_file():
        create_query_template(queries_path, metadata)

    if not database.is_video_indexed(video_id):
        frames_dir = eval_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        video, records = process_video(video_path, frames_dir, SAMPLE_INTERVAL_SEC)
        database.replace_video_metadata(video.video_id, records)
        print(f"Extracted {len(records)} frames ({video.duration_sec:.1f}s video)")
        build_index(
            records=load_unindexed_records(),
            index_dir=eval_dir / "index",
            frames_dir=frames_dir,
            yolo_model=yolo_model,
        )
    return video_id, metadata


INDEX_TIMES_FILENAME = "index_times.json"


def _sync_cuda() -> None:
    #GPU work is asynchronous; wait for it so a stage's time includes it
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def measure_index_time(video_path: Path, encoder, detector, batch_size: int = 32) -> dict:
    """
    Time each indexing stage of one video: frame extraction, CLIP encoding,
    and YOLO detection. Frames go to a temporary folder and nothing is saved
    to the eval index or database. Models are loaded before timing, and one
    warm-up frame is run through each, so load time is not counted.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        video, records = process_video(Path(video_path), Path(tmp), SAMPLE_INTERVAL_SEC)
        extract_sec = time.perf_counter() - start
        paths = [record.frame_path for record in records]
        if not paths:
            raise RuntimeError(f"No frames extracted from {video_path}")

        encoder.encode_images(paths[:1], batch_size=1)
        detector.detect_images(paths[:1], batch_size=1)
        _sync_cuda()

        start = time.perf_counter()
        encoder.encode_images(paths, batch_size=batch_size)
        _sync_cuda()
        clip_sec = time.perf_counter() - start

        start = time.perf_counter()
        detector.detect_images(paths, batch_size=batch_size)
        _sync_cuda()
        yolo_sec = time.perf_counter() - start

    total = extract_sec + clip_sec + yolo_sec
    device = getattr(encoder, "device", "cpu")
    if device == "cuda":
        import torch
        device = f"cuda ({torch.cuda.get_device_name(0)})"
    return {
        "num_frames": len(paths),
        "duration_sec": video.duration_sec,
        "extract_sec": round(extract_sec, 3),
        "clip_sec": round(clip_sec, 3),
        "yolo_sec": round(yolo_sec, 3),
        "total_sec": round(total, 3),
        "ms_per_frame": round(1000 * total / len(paths), 1),
        "realtime_factor": round(video.duration_sec / total, 1) if total else None,
        "device": device,
        "yolo_model": detector.model_name,
    }


def index_times(eval_dir: Path, samples: list[int], yolo_model: str = DEFAULT_MODEL,
                retime: bool = False) -> dict[int, dict]:
    """
    Index time of each sample, read from index_times.json. Samples not timed
    yet with this YOLO model (or every sample, with retime) are timed now and
    the file is updated.
    """
    path = eval_dir / INDEX_TIMES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    pending = [
        s for s in samples
        if retime or stored.get(str(s), {}).get("yolo_model") != Path(yolo_model).name
    ]
    if pending:
        from src.clip_encoder import CLIPEncoder
        from src.object_detector import YOLODetector

        encoder, detector = CLIPEncoder(), YOLODetector(yolo_model)
        for sample in pending:
            video_path = eval_dir / "videos" / f"finevideo_{sample:05d}.mp4"
            print(f"Timing indexing of {video_path.name}...")
            stored[str(sample)] = measure_index_time(video_path, encoder, detector)
        path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
    return {s: stored[str(s)] for s in samples}


def parse_timestamp(text: str) -> float:
    """Convert HH:MM:SS.mmm to seconds."""
    hours, minutes, seconds = text.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def props_to_queries(metadata: dict) -> list[dict]:
    """
    Turn the timestamped props of each scene into queries.
    Identical prop names are merged so their ground truth is every range they cover.
    """
    queries: dict[str, dict] = {}
    for scene in metadata.get("content_metadata", {}).get("scenes", []):
        for prop in scene.get("props", []):
            name = prop.get("name", "").strip()
            #skip placeholders such as "No specific props."
            if not name or name.lower().startswith(("no ", "none")):
                continue
            #some annotations have no timestamp, or null values in it
            timestamp = prop.get("timestamp") or {}
            start = timestamp.get("start_timestamp") or ""
            end = timestamp.get("end_timestamp") or ""
            try:
                if parse_timestamp(end) <= parse_timestamp(start):
                    continue
            except ValueError:
                continue
            queries.setdefault(name, {"query": name, "ranges": []})["ranges"].append([start, end])
    return list(queries.values())


def create_query_template(path: Path, metadata: dict) -> None:
    """
    Write a queries file to fill in by hand. The first slots hold the
    video's props, and the rest are left blank.
    """
    template = props_to_queries(metadata)[:NUM_QUERY_SLOTS]
    filled = len(template)
    template += [{"query": "", "ranges": [["", ""]]} for _ in range(NUM_QUERY_SLOTS - filled)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(template, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote queries file with {filled} props and "
          f"{NUM_QUERY_SLOTS - filled} blank slots: {path.resolve()}")


def load_queries(path: Path) -> list[dict]:
    """
    Read the filled-in queries. Slots with no query text are skipped, and so
    are range pairs left blank. A query with "ranges": [] is a control that
    should match nothing.
    """
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        queries = []
        for item in items:
            text = item["query"].strip()
            if not text:
                continue
            if item["ranges"] == []:
                queries.append({"query": text, "ranges": [], "control": True})
                continue
            ranges = [
                (parse_timestamp(start), parse_timestamp(end))
                for start, end in item["ranges"]
                if start.strip() or end.strip()
            ]
            if not ranges:
                raise ValueError(f'query "{text}" has no time ranges '
                                 '(use "ranges": [] for a control query)')
            queries.append({"query": text, "ranges": ranges})
        return queries
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid queries file {path}: {exc}") from exc


def in_ranges(t: float, ranges: list[tuple[float, float]]) -> bool:
    return any(start <= t <= end for start, end in ranges)


def precision_recall(predicted: np.ndarray, relevant: np.ndarray) -> tuple[float, float, float]:
    """Frame-level precision, recall, and F1 from boolean masks."""
    tp = int(np.sum(predicted & relevant))
    precision = tp / int(predicted.sum()) if predicted.any() else 0.0
    recall = tp / int(relevant.sum()) if relevant.any() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def average_precision(scores: np.ndarray, relevant: np.ndarray) -> float:
    """Average of the precision at each relevant frame when frames are ranked by score."""
    if not relevant.any():
        return 0.0
    ranked = relevant[np.argsort(-scores, kind="stable")]
    hits = np.cumsum(ranked)
    precision_at_k = hits / np.arange(1, len(ranked) + 1)
    return float(precision_at_k[ranked].mean())


def _merge_intervals(intervals) -> list[tuple[float, float]]:
    merged = []
    for start, end in sorted((float(s), float(e)) for s, e in intervals if e > s):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def temporal_iou(predicted, expected) -> float:
    """Seconds covered by both predicted clips and expected ranges over seconds covered by either."""
    predicted, expected = _merge_intervals(predicted), _merge_intervals(expected)
    intersection = sum(
        max(0.0, min(p_end, e_end) - max(p_start, e_start))
        for p_start, p_end in predicted
        for e_start, e_end in expected
    )
    union = sum(e - s for s, e in predicted) + sum(e - s for s, e in expected) - intersection
    return intersection / union if union > 0 else 0.0


def relevant_spans(video_records: list[dict], timestamps: np.ndarray,
                   relevant: np.ndarray) -> list[tuple[float, float]]:
    """
    Expected time ranges for temporal IoU, built the way search builds clips:
    each run of consecutive relevant frames, padded by half the sampling
    interval on both sides and kept inside the video. The annotated ranges
    themselves are only padded by about 0.5 s, so comparing clips with them
    would cap a perfect match below an IoU of 1.
    """
    if not relevant.any():
        return []
    interval = float(video_records[0].get("interval_sec") or SAMPLE_INTERVAL_SEC)
    duration = float(video_records[0]["duration_sec"])
    spans = []
    start = prev = None
    for i in np.flatnonzero(relevant):
        if prev is not None and i == prev + 1:
            prev = i
            continue
        if start is not None:
            spans.append((start, prev))
        start = prev = i
    spans.append((start, prev))
    return [(max(0.0, float(timestamps[a]) - interval / 2),
             min(duration, float(timestamps[b]) + interval / 2)) for a, b in spans]


def evaluate(eval_dir: Path, videos: list[dict], encoder,
             yolo_weight: float = YOLO_WEIGHT,
             global_controls: list[dict] | None = None) -> dict:
    """
    Run every query of every video through search_query and score the
    returned clips against the annotated time ranges, one sampled frame at a
    time. Each query is also scored with CLIP alone, to measure what YOLO adds.

    videos: one dict per sample with "sample", "video_id", "metadata", and "queries"
    global_controls: queries that no evaluation video shows, searched across
    all of them as the app does (see load_global_controls)
    Threshold and YOLO weight sweeps pool the queries of all videos, and the
    cross-video check tunes on all but one video and scores the one left out.
    Every macro score gets a bootstrap confidence interval.
    """
    index_dir = eval_dir / "index"
    _, records = load_faiss_index(index_dir)
    embeddings = np.load(index_dir / EMBEDDING_FILENAME)

    results: list[dict] = []
    #per query: its frames and scores, for the sweeps
    cases: list[dict] = []
    #control queries, which should match nothing, and their cases
    controls: list[dict] = []
    control_cases: list[dict] = []
    video_info = []
    for video in videos:
        video_id = video["video_id"]
        #only score frames of this video
        rows = [i for i, record in enumerate(records) if record["video_id"] == video_id]
        if not rows:
            raise RuntimeError(f"Sample {video['sample']} has no indexed frames.")
        timestamps = np.array([float(records[i]["timestamp_sec"]) for i in rows])
        video_records = [records[i] for i in rows]
        video_embeddings = embeddings[rows]
        metadata = video["metadata"]
        video_info.append({
            "sample": video["sample"],
            "video_id": video_id,
            "video_path": records[rows[0]]["video_path"],
            "title": metadata.get("youtube_title") or metadata["content_metadata"].get("title"),
            "duration_sec": metadata.get("duration_seconds"),
            "num_frames": len(rows),
            "index_time": video.get("index_time"),
        })

        for query in video["queries"]:
            control = bool(query.get("control"))
            relevant = np.array([in_ranges(t, query["ranges"]) for t in timestamps], dtype=bool)
            if not control and not relevant.any():
                print(f'Skipped "{query["query"]}": its ranges contain no sampled frame '
                      f"(frames are {SAMPLE_INTERVAL_SEC:g}s apart)")
                continue

            #frames inside the clips returned by the search pipeline. Each query is
            #scored on its own video, so the filter that drops videos far below the
            #best one (VIDEO_MARGIN) is turned off: other videos must not hide it
            hits = search_query(query["query"], index_dir=index_dir, top_k=100, encoder=encoder,
                                yolo_weight=yolo_weight, video_margin=float("inf"))
            clips = [clip for hit in hits if hit["video_id"] == video_id for clip in hit["clips"]]
            predicted = np.array([
                any(clip["start_sec"] <= t <= clip["end_sec"] for clip in clips)
                for t in timestamps
            ])
            precision, recall, f1 = precision_recall(predicted, relevant)

            #the same search without the stand-out check, to measure what it adds
            plain_hits = search_query(query["query"], index_dir=index_dir, top_k=100,
                                      encoder=encoder, yolo_weight=yolo_weight,
                                      video_margin=float("inf"), min_stand_out=None)
            plain_clips = [clip for hit in plain_hits if hit["video_id"] == video_id
                           for clip in hit["clips"]]
            plain_predicted = np.array([
                any(clip["start_sec"] <= t <= clip["end_sec"] for clip in plain_clips)
                for t in timestamps
            ])
            no_stand_out_f1 = precision_recall(plain_predicted, relevant)[2]

            #frame scores as search computes them, for the sweeps
            clip_scores = video_embeddings @ encode_query(encoder, query["query"])
            classes = query_classes(query["query"])
            object_scores = yolo_scores(classes, len(records))[rows]
            scores = combine_scores(clip_scores, object_scores, yolo_weight)
            complexity = prompt_complexity(query["query"])
            #search's cutoff for this video
            threshold = max(SCORE_FLOOR, float(scores.max()) - MATCH_MARGIN)
            cases.append({
                "sample": video["sample"],
                "complexity": complexity,
                "clip": clip_scores,
                "objects": object_scores,
                "relevant": relevant,
                "records": video_records,
                "timestamps": timestamps,
            })

            #the same query searched with CLIP alone
            clip_cutoff = max(SCORE_FLOOR, float(clip_scores.max()) - MATCH_MARGIN)
            clip_predicted = clip_frames(video_records, timestamps, clip_scores, clip_cutoff,
                                         extend_cutoff(clip_scores, clip_cutoff, SCORE_FLOOR))
            clip_precision, clip_recall, clip_f1 = precision_recall(clip_predicted, relevant)

            #which frames were hits, false alarms, and misses
            outcomes = {"tp": predicted & relevant, "fp": predicted & ~relevant, "fn": ~predicted & relevant}
            frames = {
                outcome: [
                    {
                        "timestamp_sec": float(timestamps[j]),
                        "frame_number": int(video_records[j]["frame_number"]),
                        "score": float(scores[j]),
                    }
                    for j in np.flatnonzero(mask)
                ]
                for outcome, mask in outcomes.items()
            }

            if control:
                control_cases.append(cases.pop())
                controls.append({
                    "query": query["query"],
                    "ranges": [],
                    "sample": video["sample"],
                    "video_id": video_id,
                    "video_path": video_records[0]["video_path"],
                    "objects": classes,
                    "cutoff": threshold,
                    "max_score": float(scores.max()),
                    "predicted_frames": int(predicted.sum()),
                    "clips": [(clip["start_sec"], clip["end_sec"]) for clip in clips],
                    "passed": not clips,
                    "frames": {"fp": frames["fp"]},
                })
                continue

            results.append({
                **query,
                "sample": video["sample"],
                "video_id": video_id,
                "video_path": video_records[0]["video_path"],
                "complexity": complexity,
                "threshold": threshold,
                "objects": classes,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "ap": average_precision(scores, relevant),
                "clip_precision": clip_precision,
                "clip_recall": clip_recall,
                "clip_f1": clip_f1,
                "clip_ap": average_precision(clip_scores, relevant),
                "no_stand_out_f1": no_stand_out_f1,
                "frames_with_objects": int(np.count_nonzero(object_scores)),
                "iou": temporal_iou(
                    [(clip["start_sec"], clip["end_sec"]) for clip in clips],
                    relevant_spans(video_records, timestamps, relevant),
                ),
                "relevant_frames": int(relevant.sum()),
                "num_frames": len(rows),
                "predicted_frames": int(predicted.sum()),
                "clips": [(clip["start_sec"], clip["end_sec"]) for clip in clips],
                "max_score": float(scores.max()),
                "frames": frames,
            })

    if not results:
        raise RuntimeError("No query covers any sampled frame.")

    #controls are scored after the queries, at the end of the cache
    sweep = MaskCache(cases + control_cases)
    everything = list(range(len(cases)))
    control_idxs = list(range(len(cases), len(cases) + len(control_cases)))
    for info in video_info:
        idxs = [i for i in everything if cases[i]["sample"] == info["sample"]]
        info["summary"] = summarize([results[i] for i in idxs], sweep, idxs, yolo_weight)
        info["summary"]["controls_passed"] = sum(
            c["passed"] for c in controls if c["sample"] == info["sample"])
        info["summary"]["num_controls"] = sum(c["sample"] == info["sample"] for c in controls)

    #micro-averaged precision/recall of each complexity level over a sweep of margins
    curves = {}
    levels = {}
    for level in LEVELS:
        level_idxs = [i for i in everything if cases[i]["complexity"] == level]
        if not level_idxs:
            continue
        curves[level] = sweep.margin_curve(level_idxs, yolo_weight, SCORE_FLOOR)
        levels[level] = {
            "num_queries": len(level_idxs),
            "current": sweep.macro(level_idxs, yolo_weight, SCORE_FLOOR, MATCH_MARGIN),
            "best_margin": max(
                SWEEP_MARGINS,
                key=lambda m: sweep.macro(level_idxs, yolo_weight, SCORE_FLOOR, m)["macro_f1"],
            ).item(),
        }

    joint = joint_tuning(sweep, everything, control_idxs)
    summary = summarize(results, sweep, everything, yolo_weight)
    summary["controls_passed"] = sum(c["passed"] for c in controls)
    summary["num_controls"] = len(controls)
    samples = {info["video_id"]: info["sample"] for info in video_info}
    checked_controls = search_global_controls(global_controls or [], index_dir, encoder,
                                              yolo_weight, samples)
    return {
        "confidence": confidence_intervals(results, checked_controls, controls),
        "global_controls": checked_controls,
        "videos": video_info,
        "summary": summary,
        "queries": results,
        "controls": controls,
        "curves": curves,
        "levels": levels,
        "yolo_sweep": yolo_weight_curve(sweep, everything),
        "joint": joint,
        "cross_video": cross_video_check(sweep, cases, control_cases),
    }


def summarize(results: list[dict], sweep: "MaskCache", idxs: list[int],
              yolo_weight: float) -> dict:
    """Macro scores of these queries, searched with and without YOLO."""
    fixed = [
        precision_recall(sweep.mask_at(i, yolo_weight, FIXED_THRESHOLD), sweep.cases[i]["relevant"])
        for i in idxs
    ]
    relevant = np.concatenate([sweep.cases[i]["relevant"] for i in idxs])
    with_objects = [r for r in results if r["objects"]]

    def mean(key: str, rows=results) -> float:
        return float(np.mean([r[key] for r in rows]))

    summary = {
        "num_queries": len(results),
        "macro_precision": mean("precision"),
        "macro_recall": mean("recall"),
        "macro_f1": mean("f1"),
        "fixed_threshold": FIXED_THRESHOLD,
        "fixed_macro_precision": float(np.mean([f[0] for f in fixed])),
        "fixed_macro_recall": float(np.mean([f[1] for f in fixed])),
        "fixed_macro_f1": float(np.mean([f[2] for f in fixed])),
        "map": mean("ap"),
        "mean_iou": mean("iou"),
        #random baseline: precision of predicting every frame
        "baseline_precision": float(relevant.mean()),
        #a random ranking scores an AP of about the share of relevant frames
        "baseline_map": float(np.mean([r["relevant_frames"] / r["num_frames"] for r in results])),
        #CLIP-only scores, and the same split by whether YOLO applies to the query
        "yolo_weight": yolo_weight,
        "clip_macro_precision": mean("clip_precision"),
        "clip_macro_recall": mean("clip_recall"),
        "clip_macro_f1": mean("clip_f1"),
        "clip_map": mean("clip_ap"),
        "num_object_queries": len(with_objects),
    }
    if with_objects:
        summary.update({
            "object_macro_f1": mean("f1", with_objects),
            "object_map": mean("ap", with_objects),
            "object_clip_macro_f1": mean("clip_f1", with_objects),
            "object_clip_map": mean("clip_ap", with_objects),
        })
    return summary


class MaskCache:
    """
    Frames inside the returned clips for each query, YOLO weight, and cutoff,
    computed once and reused by every sweep. The frames above a cutoff fully
    decide the clips, so masks are cached by how many frames are above it.
    """

    def __init__(self, cases: list[dict]) -> None:
        self.cases = cases
        self._scores: dict[tuple[int, float], np.ndarray] = {}
        self._masks: dict[tuple[int, float, int], np.ndarray] = {}

    def scores(self, i: int, weight: float) -> np.ndarray:
        key = (i, round(float(weight), 6))
        if key not in self._scores:
            case = self.cases[i]
            self._scores[key] = combine_scores(case["clip"], case["objects"], weight)
        return self._scores[key]

    def cutoff(self, i: int, weight: float, floor: float, margin: float) -> float:
        """Search's cutoff for this query: within margin of its best frame, at least floor."""
        return max(floor, float(self.scores(i, weight).max()) - margin)

    def mask_at(self, i: int, weight: float, cutoff: float,
                extend: float | None = None) -> np.ndarray:
        """Predicted frames of query i at this cutoff, clips grown to extend."""
        scores = self.scores(i, weight)
        extend = cutoff if extend is None else min(extend, cutoff)
        key = (i, round(float(weight), 6), int(np.count_nonzero(scores >= cutoff)),
               int(np.count_nonzero(scores >= extend)))
        if key not in self._masks:
            case = self.cases[i]
            self._masks[key] = clip_frames(case["records"], case["timestamps"], scores, cutoff,
                                           extend)
        return self._masks[key]

    def mask(self, i: int, weight: float, floor: float, margin: float) -> np.ndarray:
        """Predicted frames of query i as search finds them at this floor and margin."""
        cutoff = self.cutoff(i, weight, floor, margin)
        return self.mask_at(i, weight, cutoff, extend_cutoff(self.scores(i, weight), cutoff, floor))

    def macro(self, idxs: list[int], weight: float, floor: float, margin: float) -> dict:
        """Macro precision, recall, F1, and mAP of these queries at these settings."""
        scores = [precision_recall(self.mask(i, weight, floor, margin), self.cases[i]["relevant"])
                  for i in idxs]
        aps = [average_precision(self.scores(i, weight), self.cases[i]["relevant"]) for i in idxs]
        return {
            "macro_precision": float(np.mean([s[0] for s in scores])),
            "macro_recall": float(np.mean([s[1] for s in scores])),
            "macro_f1": float(np.mean([s[2] for s in scores])),
            "map": float(np.mean(aps)),
        }

    def controls_passed(self, idxs: list[int], weight: float, floor: float, margin: float) -> int:
        """How many of these control queries return no clip at these settings."""
        return sum(not self.mask(i, weight, floor, margin).any() for i in idxs)

    def margin_curve(self, idxs: list[int], weight: float, floor: float) -> list[dict]:
        """
        Micro-averaged precision, recall, and F1 of these queries' predicted
        frames at every margin in SWEEP_MARGINS.
        """
        relevant = np.concatenate([self.cases[i]["relevant"] for i in idxs])
        curve = []
        for margin in SWEEP_MARGINS:
            predicted = np.concatenate([self.mask(i, weight, floor, margin) for i in idxs])
            precision, recall, f1 = precision_recall(predicted, relevant)
            curve.append({"margin": float(margin), "precision": precision,
                          "recall": recall, "f1": f1})
        return curve

    def tune(self, idxs: list[int], weight: float) -> dict:
        """Floor and margin with the best macro F1 on these queries at this YOLO weight."""
        best = None
        for floor in SWEEP_FLOORS:
            for margin in SWEEP_MARGINS:
                point = {"weight": float(weight), "floor": float(floor), "margin": float(margin),
                         **self.macro(idxs, weight, floor, margin)}
                if best is None or (round(point["macro_f1"], 6), point["map"]) > (
                        round(best["macro_f1"], 6), best["map"]):
                    best = point
        return best


def yolo_weight_curve(sweep: MaskCache, idxs: list[int]) -> list[dict]:
    """
    Macro F1 and mAP at every weight in SWEEP_YOLO_WEIGHTS, at the current
    floor and margin. Weight 0 is CLIP alone. The object_ scores cover only
    the queries that name a COCO class.
    """
    with_objects = [i for i in idxs if sweep.cases[i]["objects"].any()]
    curve = []
    for weight in SWEEP_YOLO_WEIGHTS:
        point = {"weight": float(weight), **sweep.macro(idxs, weight, SCORE_FLOOR, MATCH_MARGIN)}
        objects = (sweep.macro(with_objects, weight, SCORE_FLOOR, MATCH_MARGIN)
                   if with_objects else {"macro_f1": 0.0, "map": 0.0})
        point.update({"object_macro_f1": objects["macro_f1"], "object_map": objects["map"]})
        curve.append(point)
    return curve


def joint_tuning(sweep: MaskCache, idxs: list[int], control_idxs: list[int] = ()) -> dict:
    """
    For each YOLO weight, the floor and margin with the best macro F1 on
    these queries. The best weight has the highest macro F1. Each point
    also counts the control queries that return nothing at its settings.
    """
    curve = [sweep.tune(idxs, weight) for weight in SWEEP_YOLO_WEIGHTS]
    best = max(curve, key=lambda p: (round(p["macro_f1"], 6), p["map"]))
    current = {"weight": YOLO_WEIGHT, "floor": SCORE_FLOOR, "margin": MATCH_MARGIN,
               **sweep.macro(idxs, YOLO_WEIGHT, SCORE_FLOOR, MATCH_MARGIN)}
    for point in curve + [current]:
        point["controls_passed"] = sweep.controls_passed(
            list(control_idxs), point["weight"], point["floor"], point["margin"])
    return {"curve": curve, "best": best, "current": current,
            "num_controls": len(control_idxs)}


def cross_video_check(sweep: MaskCache, cases: list[dict],
                      control_cases: list[dict] = ()) -> list[dict]:
    """
    Tune the YOLO weight, floor, and margin on every other video, then score
    the video left out, to see whether tuned settings carry over to new
    videos. Also reports the current settings and settings tuned on the
    video itself (an upper bound, since it is tuned on its own answers).
    """
    samples = sorted({case["sample"] for case in cases})
    if len(samples) < 2:
        return []
    checks = []
    for sample in samples:
        test = [i for i, case in enumerate(cases) if case["sample"] == sample]
        train = [i for i, case in enumerate(cases) if case["sample"] != sample]
        test_controls = [len(cases) + j for j, case in enumerate(control_cases)
                         if case["sample"] == sample]
        others = joint_tuning(sweep, train)["best"]
        itself = joint_tuning(sweep, test)["best"]

        def passed(point: dict) -> int:
            return sweep.controls_passed(test_controls, point["weight"], point["floor"],
                                         point["margin"])

        current = {"weight": YOLO_WEIGHT, "floor": SCORE_FLOOR, "margin": MATCH_MARGIN}
        checks.append({
            "sample": sample,
            "num_queries": len(test),
            "num_controls": len(test_controls),
            "current": {**sweep.macro(test, YOLO_WEIGHT, SCORE_FLOOR, MATCH_MARGIN),
                        "controls_passed": passed(current)},
            "tuned_on_others": {**others, **sweep.macro(test, others["weight"],
                                                        others["floor"], others["margin"]),
                                "controls_passed": passed(others)},
            "tuned_on_itself": {**itself, "controls_passed": passed(itself)},
        })
    return checks


def load_global_controls(path: Path) -> list[dict]:
    """
    Read the global controls: queries that no evaluation video shows, as a
    JSON list of {"query": ..., "kind": "near" or "far"} (or plain strings).
    "near" marks a prompt close to something a video does show, such as a
    crane next to the excavators. A missing file means there are none.
    """
    if not path.is_file():
        return []
    try:
        controls = []
        for item in json.loads(path.read_text(encoding="utf-8")):
            if isinstance(item, str):
                item = {"query": item}
            text = item["query"].strip()
            if text:
                controls.append({"query": text, "kind": item.get("kind", "far")})
        return controls
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid controls file {path}: {exc}") from exc


def search_global_controls(controls: list[dict], index_dir: Path, encoder, yolo_weight: float,
                           samples: dict[str, int]) -> list[dict]:
    """
    Search each global control across all evaluation videos with every
    cutoff on, as the app does, and again without the stand-out check. A
    control passes when search returns nothing.
    samples: the sample number of each video ID
    """
    checked = []
    for control in controls:
        hits = search_query(control["query"], index_dir=index_dir, top_k=100, encoder=encoder,
                            yolo_weight=yolo_weight)
        plain = search_query(control["query"], index_dir=index_dir, top_k=100, encoder=encoder,
                             yolo_weight=yolo_weight, min_stand_out=None)
        checked.append({
            **control,
            "passed": not hits,
            "passed_without_stand_out": not plain,
            "returned": [
                {"sample": samples.get(hit["video_id"]), "score": float(hit["score"]),
                 "clips": [(clip["start_sec"], clip["end_sec"]) for clip in hit["clips"]]}
                for hit in hits
            ],
        })
    return checked


def bootstrap_ci(values, groups=None, samples: int = BOOTSTRAP_SAMPLES,
                 level: float = CONFIDENCE_LEVEL, seed: int = 0) -> tuple[float, float]:
    """
    Bootstrap confidence interval of the mean of values.

    Without groups, the values (one per query) are resampled with
    replacement. With groups (the video of each value), the videos are
    resampled first and then the queries within each chosen video, so
    queries of one video are not treated as independent: a cluster
    bootstrap, wider and more honest when there are only a few videos.
    """
    values = np.asarray(values, dtype=float)
    if not len(values):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    if groups is None:
        means = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(axis=1)
    else:
        groups = np.asarray(groups)
        members = [np.flatnonzero(groups == group) for group in dict.fromkeys(groups.tolist())]
        means = np.empty(samples)
        for s in range(samples):
            picked = rng.integers(0, len(members), size=len(members))
            drawn = np.concatenate([rng.choice(members[p], size=len(members[p])) for p in picked])
            means[s] = values[drawn].mean()
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def wilson_interval(successes: int, total: int,
                    level: float = CONFIDENCE_LEVEL) -> tuple[float, float]:
    """
    Confidence interval of a pass rate (Wilson score interval). Unlike a
    bootstrap, it stays honest at 0 or all passing: 18 of 18 still gives a
    lower bound well below 1.
    """
    if not total:
        return float("nan"), float("nan")
    from statistics import NormalDist

    z = NormalDist().inv_cdf(1 - (1 - level) / 2)
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    half = z * np.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def confidence_intervals(queries: list[dict], global_controls: list[dict] = (),
                         controls: list[dict] = ()) -> dict:
    """
    Bootstrap intervals of each macro score (by query and by video), of the
    paired per-query differences behind the README's comparisons, and
    Wilson intervals of the control pass rates.
    """
    groups = [query["sample"] for query in queries]

    def interval(values) -> dict:
        return {"mean": float(np.mean(values)), "by_query": bootstrap_ci(values),
                "by_video": bootstrap_ci(values, groups)}

    def pass_rate(items, key: str = "passed") -> dict:
        passed = sum(bool(item[key]) for item in items)
        return {"passed": passed, "total": len(items),
                "interval": wilson_interval(passed, len(items))}

    result = {
        "samples": BOOTSTRAP_SAMPLES,
        "level": CONFIDENCE_LEVEL,
        "num_videos": len(set(groups)),
        "metrics": {key: interval([query[key] for query in queries]) for key in CI_METRICS},
        "differences": {
            name: interval([query[a] - query[b] for query in queries])
            for name, (a, b, _) in CI_DIFFERENCES.items()
            if all(b in query for query in queries)
        },
    }
    if controls:
        result["controls"] = pass_rate(controls)
    if global_controls:
        result["global_controls"] = pass_rate(global_controls)
        result["global_controls_without_stand_out"] = pass_rate(
            global_controls, "passed_without_stand_out")
    return result


def extend_cutoff(scores: np.ndarray, cutoff: float, floor: float) -> float:
    """Score search grows clips into in one video: within EXTEND_MARGIN of its best frame."""
    return min(cutoff, max(floor, float(scores.max()) - EXTEND_MARGIN))


def clip_frames(records: list[dict], timestamps: np.ndarray, scores: np.ndarray,
                threshold: float, extend: float | None = None) -> np.ndarray:
    """Mask of the frames inside the clips search returns at this threshold."""
    clips = find_clips(records, scores, threshold, extend)
    return np.array([
        any(clip["start_sec"] <= t <= clip["end_sec"] for clip in clips) for t in timestamps
    ], dtype=bool)


def _style_axes(ax) -> None:
    ax.set_facecolor(COLORS["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLORS["grid"])
    ax.tick_params(colors=COLORS["muted"], labelsize=9)
    ax.grid(color=COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _shorten(text: str, width: int = 60) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


def _wrap_label(text: str, width: int = 40, max_lines: int = 3) -> str:
    """Split a long label into at most max_lines lines, shortening the last if needed."""
    lines = textwrap.wrap(text, width)
    if len(lines) <= 1:
        return text
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [_shorten(" ".join(lines[max_lines - 1:]), width)]
    return "\n".join(lines)


def _query_dir(out_dir: Path, number: int, query: dict) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "_", query["query"].lower()).strip("_")[:50]
    return out_dir / f"{query['sample']:05d}_{number:02d}_{slug}"


def _queries_by_video(results: dict) -> dict[str, list[tuple[int, dict]]]:
    """(number, query) pairs of each video path, numbered from 1 within each video."""
    by_video: dict[str, list[tuple[int, dict]]] = {}
    for query in results["queries"] + results.get("controls", []):
        pairs = by_video.setdefault(query["video_path"], [])
        pairs.append((len(pairs) + 1, query))
    return by_video


def save_query_frames(results: dict, out_dir: Path) -> int:
    """
    Save each query's frames as images, sorted into tp (hit), fp (false alarm),
    and fn (miss) folders. Returns the number of images written.
    """
    import cv2

    #clear images from earlier runs so removed queries do not linger
    shutil.rmtree(out_dir, ignore_errors=True)

    written = 0
    for video_path, queries in _queries_by_video(results).items():
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        #map each needed frame to every image path it is saved to
        destinations: dict[int, list[Path]] = {}
        for number, query in queries:
            query_dir = _query_dir(out_dir, number, query)
            for outcome, frames in query["frames"].items():
                for frame in frames:
                    destinations.setdefault(frame["frame_number"], []).append(
                        query_dir / outcome
                        / f"{frame['timestamp_sec']:07.2f}s_score{frame['score']:.3f}.jpg"
                    )

        #read sequentially, since seeking in H.264 can decode the wrong frame
        try:
            frame_idx = 0
            last = max(destinations, default=-1)
            while frame_idx <= last:
                #grab skips decoding frames that are not needed
                if not capture.grab():
                    break
                if frame_idx in destinations:
                    ok, image = capture.retrieve()
                    if ok:
                        for destination in destinations[frame_idx]:
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(destination), image)
                            written += 1
                frame_idx += 1
        finally:
            capture.release()
    return written


def save_query_clips(results: dict, out_dir: Path) -> int:
    """
    Cut each query's search clips (predicted) and annotated ranges (expected)
    out of its video as mp4 files. Returns the number of clips written.
    """
    import cv2

    #clear clips from earlier runs so removed queries do not linger
    shutil.rmtree(out_dir, ignore_errors=True)

    written = 0
    for video_path, queries in _queries_by_video(results).items():
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))

        #(first frame, last frame, output path) of every clip
        segments = []
        for number, query in queries:
            query_dir = _query_dir(out_dir, number, query)
            for kind, ranges in (("predicted", query["clips"]), ("expected", query["ranges"])):
                for start, end in ranges:
                    path = query_dir / kind / f"{start:07.2f}s-{end:07.2f}s.mp4"
                    segments.append((int(start * fps), int(end * fps), path))

        #read sequentially, since seeking in H.264 can decode the wrong frame
        writers = {}
        try:
            frame_idx = 0
            last = max((end for _, end, _ in segments), default=-1)
            while frame_idx <= last:
                active = [s for s in segments if s[0] <= frame_idx <= s[1]]
                if not active:
                    if not capture.grab():
                        break
                    frame_idx += 1
                    continue
                ok, image = capture.read()
                if not ok:
                    break
                for _, _, path in active:
                    if path not in writers:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        writers[path] = cv2.VideoWriter(
                            str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
                        )
                    writers[path].write(image)
                #close clips that just ended
                for _, end, path in active:
                    if end == frame_idx and path in writers:
                        writers[path].release()
                frame_idx += 1
        finally:
            capture.release()
            for writer in writers.values():
                writer.release()
        written += len(writers)
    return written


def _save_figure(fig, path: Path) -> bool:
    """Save and close a figure. Returns False if the file could not be written."""
    import matplotlib.pyplot as plt

    try:
        #retry, since an image viewer or antivirus can hold the file briefly on Windows
        for attempt in range(3):
            try:
                fig.savefig(path, dpi=150, facecolor=COLORS["surface"])
                return True
            except OSError as exc:
                error = exc
                time.sleep(0.5 * (attempt + 1))
        print(f"Could not save {path.resolve()}: {error}. "
              "Close the image if it is open elsewhere and run again.", file=sys.stderr)
        return False
    finally:
        plt.close(fig)


def plot_results(results: dict, out_dir: Path) -> list[Path]:
    """Save a per-query bar chart and a precision-recall curve. Returns the saved paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = results["summary"]
    queries = sorted(results["queries"], key=lambda r: r["f1"])
    paths = []

    #per-query bar charts, with extra room per row for multi-line labels
    several = len(results.get("videos", [])) > 1
    labels = [_wrap_label(f"[{r['sample']}] {r['query']}" if several else r["query"])
              for r in queries]
    row = 0.45 + 0.18 * max(label.count("\n") for label in labels) if labels else 0.45
    height = max(5.0, row * len(queries) + 2.0)

    def query_bars(metrics, xlabel, title, filename):
        fig, ax = plt.subplots(figsize=(13, height), facecolor=COLORS["surface"])
        _style_axes(ax)
        ax.tick_params(axis="x", labelsize=12)
        ax.grid(axis="y", visible=False)
        y = np.arange(len(queries))
        bar = 0.38
        #first metric on top of each pair
        for offset, (key, label, color) in zip((bar / 2, -bar / 2), metrics):
            ax.barh(y + offset, [r[key] for r in queries], height=bar,
                    color=color, label=label, edgecolor=COLORS["surface"], linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=12, color=COLORS["text"])
        ax.set_xlim(0, 1)
        ax.set_xlabel(xlabel, color=COLORS["muted"], fontsize=13)
        ax.set_title(title, loc="left", color=COLORS["text"], fontsize=15)
        ax.legend(loc="lower right", frameon=False, fontsize=12)
        fig.tight_layout()
        path = out_dir / filename
        if _save_figure(fig, path):
            paths.append(path)

    query_bars(
        [("precision", "Precision", COLORS["precision"]), ("recall", "Recall", COLORS["recall"])],
        "Score (frame level)",
        f"Per-query precision and recall  ·  macro P={summary['macro_precision']:.2f}  "
        f"R={summary['macro_recall']:.2f}  F1={summary['macro_f1']:.2f}",
        "per_query_precision_recall.png",
    )
    query_bars(
        [("ap", "Average precision (frame ranking)", COLORS["ap"]),
         ("iou", "IoU (predicted clips vs. ranges)", COLORS["iou"])],
        "Score",
        f"Per-query AP and IoU  ·  mAP={summary['map']:.2f}  "
        f"mean IoU={summary['mean_iou']:.2f}  (random mAP={summary['baseline_map']:.2f})",
        "per_query_ap_iou.png",
    )

    curves = results["curves"]
    levels = results["levels"]

    #precision-recall curve of each complexity level over the margin sweep
    fig, ax = plt.subplots(figsize=(6.5, 5), facecolor=COLORS["surface"])
    _style_axes(ax)
    for level, curve in curves.items():
        color = LEVEL_COLORS[level]
        ax.plot([p["recall"] for p in curve], [p["precision"] for p in curve],
                color=color, linewidth=2, label=f"{level.capitalize()} prompts")
        #mark the margin search uses
        point = min(curve, key=lambda p: abs(p["margin"] - MATCH_MARGIN))
        ax.scatter([point["recall"]], [point["precision"]], s=60, zorder=3,
                   color=color, edgecolor=COLORS["surface"], linewidth=2)
        ax.annotate(f"{level} @ {point['margin']:.3f}",
                    (point["recall"], point["precision"]), xytext=(6, 6),
                    textcoords="offset points", fontsize=8, color=COLORS["text"])
    ax.axhline(summary["baseline_precision"], color=COLORS["muted"], linewidth=1,
               linestyle="--", label=f"Random baseline ({summary['baseline_precision']:.2f})")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall", color=COLORS["muted"])
    ax.set_ylabel("Precision", color=COLORS["muted"])
    ax.set_title("Precision-recall by prompt complexity over match margins (dots: search)",
                 loc="left", color=COLORS["text"], fontsize=11)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    fig.tight_layout()
    path = out_dir / "precision_recall_curve.png"
    if _save_figure(fig, path):
        paths.append(path)

    #F1 at each margin, one line per complexity level
    fig, ax = plt.subplots(figsize=(6.5, 4.5), facecolor=COLORS["surface"])
    _style_axes(ax)
    for level, curve in curves.items():
        color = LEVEL_COLORS[level]
        ax.plot([p["margin"] for p in curve], [p["f1"] for p in curve],
                color=color, linewidth=2, label=f"{level.capitalize()} prompts")
        point = min(curve, key=lambda p: abs(p["margin"] - MATCH_MARGIN))
        ax.scatter([point["margin"]], [point["f1"]], s=60, zorder=3,
                   color=color, edgecolor=COLORS["surface"], linewidth=2)
        ax.annotate(f"F1={point['f1']:.2f}",
                    (point["margin"], point["f1"]), xytext=(6, 6),
                    textcoords="offset points", fontsize=8, color=COLORS["text"])
    ax.axvline(MATCH_MARGIN, color=COLORS["muted"], linewidth=1, linestyle=":")
    ax.annotate(f"search {MATCH_MARGIN:.3f}", (MATCH_MARGIN, 0.96), xytext=(6, 0),
                textcoords="offset points", fontsize=8, color=COLORS["muted"])
    ax.set_xlim(SWEEP_MARGINS[0], SWEEP_MARGINS[-1])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(f"Match margin below the best frame (floor {SCORE_FLOOR:.2f})",
                  color=COLORS["muted"])
    ax.set_ylabel("F1 (micro, per level)", color=COLORS["muted"])
    ax.set_title("F1 by match margin and prompt complexity",
                 loc="left", color=COLORS["text"], fontsize=11)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    path = out_dir / "f1_by_margin.png"
    if _save_figure(fig, path):
        paths.append(path)

    #macro F1 and mAP as the YOLO weight grows, from CLIP only at 0
    sweep = results.get("yolo_sweep", [])
    if sweep:
        fig, ax = plt.subplots(figsize=(6.5, 4.5), facecolor=COLORS["surface"])
        _style_axes(ax)
        weights = [p["weight"] for p in sweep]
        for key, label, color, style in (
            ("macro_f1", "Macro F1, all queries", COLORS["f1"], "-"),
            ("map", "mAP, all queries", COLORS["ap"], "-"),
            ("object_macro_f1", "Macro F1, object queries", COLORS["f1"], "--"),
            ("object_map", "mAP, object queries", COLORS["ap"], "--"),
        ):
            ax.plot(weights, [p[key] for p in sweep], color=color, linewidth=2,
                    linestyle=style, label=label)
        ax.axvline(summary["yolo_weight"], color=COLORS["muted"], linewidth=1, linestyle=":")
        ax.annotate(f"search {summary['yolo_weight']:.2f}", (summary["yolo_weight"], 0.96),
                    xytext=(6, 0), textcoords="offset points", fontsize=8,
                    color=COLORS["muted"])
        ax.set_xlim(weights[0], weights[-1])
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("YOLO weight (0 = CLIP only)", color=COLORS["muted"])
        ax.set_ylabel("Score", color=COLORS["muted"])
        ax.set_title("Search quality by YOLO weight", loc="left",
                     color=COLORS["text"], fontsize=11)
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        fig.tight_layout()
        path = out_dir / "yolo_weight_sweep.png"
        if _save_figure(fig, path):
            paths.append(path)

    return paths


def _format_settings(point: dict) -> str:
    return f"w={point['weight']:.2f} floor={point['floor']:.2f} margin={point['margin']:.3f}"


def _summary_lines(summary: dict) -> list[str]:
    lines = [
        f"Macro precision: {summary['macro_precision']:.3f}",
        f"Macro recall:    {summary['macro_recall']:.3f}",
        f"Macro F1:        {summary['macro_f1']:.3f}",
        f"Fixed {summary['fixed_threshold']:.2f} cutoff instead: "
        f"P={summary['fixed_macro_precision']:.3f} R={summary['fixed_macro_recall']:.3f} "
        f"F1={summary['fixed_macro_f1']:.3f}",
        f"mAP:             {summary['map']:.3f}",
        f"Mean IoU:        {summary['mean_iou']:.3f}",
        f"Random baseline precision: {summary['baseline_precision']:.3f}",
        f"Random baseline mAP:       {summary['baseline_map']:.3f}",
        "",
        f"CLIP + YOLO (weight {summary['yolo_weight']:.2f}) vs. CLIP only:",
        f"  All {summary['num_queries']} queries:      "
        f"F1 {summary['macro_f1']:.3f} vs {summary['clip_macro_f1']:.3f}   "
        f"mAP {summary['map']:.3f} vs {summary['clip_map']:.3f}",
    ]
    if summary["num_object_queries"]:
        lines.append(
            f"  {summary['num_object_queries']} queries naming COCO objects: "
            f"F1 {summary['object_macro_f1']:.3f} vs {summary['object_clip_macro_f1']:.3f}   "
            f"mAP {summary['object_map']:.3f} vs {summary['object_clip_map']:.3f}"
        )
    return lines


def _confidence_lines(confidence: dict | None) -> list[str]:
    if not confidence:
        return []
    level = round(100 * confidence["level"])
    lines = [
        "",
        f"Confidence intervals ({level}%, {confidence['samples']} bootstrap resamples; "
        f"by query resamples the queries, by video resamples the {confidence['num_videos']} "
        "videos and then the queries in each, which is wider and more honest when one "
        "video's queries are alike):",
        f"  {'':10} {'mean':>6}   {'by query':^15}   {'by video':^15}",
    ]
    for key, label in CI_METRICS.items():
        point = confidence["metrics"][key]
        lines.append(f"  {label:10} {point['mean']:6.3f}   "
                     f"{point['by_query'][0]:.3f} - {point['by_query'][1]:.3f}   "
                     f"{point['by_video'][0]:.3f} - {point['by_video'][1]:.3f}")
    if confidence["differences"]:
        lines += ["  Paired per-query differences (an interval containing 0 is no "
                  "measurable effect):"]
        for name, (_, _, label) in CI_DIFFERENCES.items():
            point = confidence["differences"].get(name)
            if point:
                lines.append(f"  {label:44} {point['mean']:+.3f}   "
                             f"{point['by_query'][0]:+.3f} - {point['by_query'][1]:+.3f}   "
                             f"{point['by_video'][0]:+.3f} - {point['by_video'][1]:+.3f}")
    controls = confidence.get("controls")
    if controls:
        low, high = controls["interval"]
        lines.append(f"  Per-video controls returning nothing: {controls['passed']}/"
                     f"{controls['total']} ({level}% interval {low:.2f} - {high:.2f})")
    return lines


def _global_control_lines(checked: list[dict], confidence: dict) -> list[str]:
    if not checked:
        return []
    rate = confidence.get("global_controls", {})
    plain = confidence.get("global_controls_without_stand_out", {})
    low, high = rate.get("interval", (float("nan"), float("nan")))
    lines = ["", f"Global controls (no evaluation video shows them; searched across all "
                 f"videos as the app does): {rate.get('passed')}/{rate.get('total')} returned "
                 f"nothing ({round(100 * confidence['level'])}% interval {low:.2f} - {high:.2f}); "
                 f"without the stand-out check {plain.get('passed')}/{plain.get('total')}"]
    for kind in ("near", "far"):
        group = [c for c in checked if c["kind"] == kind]
        if group:
            lines.append(f"  {kind}: {sum(c['passed'] for c in group)}/{len(group)} "
                         f"returned nothing (without the stand-out check "
                         f"{sum(c['passed_without_stand_out'] for c in group)}/{len(group)})")
    for control in checked:
        if control["passed"]:
            continue
        found = ", ".join(f"video {hit['sample']} ({len(hit['clips'])} clips, best "
                          f"{hit['score']:.3f})" for hit in control["returned"])
        lines.append(f"  FAIL {control['kind']:<4} {control['query']}  ->  {found}")
    return lines


def format_report(results: dict) -> str:
    lines = []
    for video in results["videos"]:
        lines += [
            f"Video {video['sample']}: {video['title']}  "
            f"({video['duration_sec']}s, {video['num_frames']} frames)",
            "",
            f"{'level':<9} {'thr':>5} {'P':>5} {'R':>5} {'F1':>5} {'AP':>5} {'IoU':>5}  "
            f"{'clipF1':>6} {'clipAP':>6}  {'yolo':<8} query",
        ]
        for r in results["queries"]:
            if r["sample"] != video["sample"]:
                continue
            lines.append(
                f"{r['complexity']:<9} {r['threshold']:5.3f} "
                f"{r['precision']:5.2f} {r['recall']:5.2f} {r['f1']:5.2f} "
                f"{r['ap']:5.2f} {r['iou']:5.2f}  "
                f"{r['clip_f1']:6.2f} {r['clip_ap']:6.2f}  "
                f"{','.join(r['objects']) or '-':<8} {_shorten(r['query'], 70)}"
            )
        summary = video["summary"]
        lines.append(
            f"  {summary['num_queries']} queries: macro F1 {summary['macro_f1']:.3f} "
            f"(CLIP only {summary['clip_macro_f1']:.3f})   "
            f"mAP {summary['map']:.3f} (CLIP only {summary['clip_map']:.3f})"
        )
        timing = video.get("index_time")
        if timing:
            lines.append(
                f"  Index time {timing['total_sec']:.1f}s "
                f"(extract {timing['extract_sec']:.1f}s, CLIP {timing['clip_sec']:.1f}s, "
                f"YOLO {timing['yolo_sec']:.1f}s; {timing['ms_per_frame']:.0f} ms/frame, "
                f"{timing['realtime_factor']:g}x real time, {timing['device']})"
            )
        video_controls = [c for c in results.get("controls", []) if c["sample"] == video["sample"]]
        if video_controls:
            lines += ["", f"  Controls (should match nothing): "
                          f"{summary['controls_passed']}/{summary['num_controls']} returned nothing",
                      f"  {'result':<6} {'cutoff':>6} {'max':>6} {'frames':>6}  query"]
            for c in video_controls:
                lines.append(
                    f"  {'pass' if c['passed'] else 'FAIL':<6} {c['cutoff']:6.3f} "
                    f"{c['max_score']:6.3f} {c['predicted_frames']:6d}  {c['query']}"
                )
        lines.append("")

    if len(results["videos"]) > 1:
        lines += [f"All {len(results['videos'])} videos together:"]
    timed = [v["index_time"] for v in results["videos"] if v.get("index_time")]
    if len(timed) > 1:
        total = sum(t["total_sec"] for t in timed)
        frames = sum(t["num_frames"] for t in timed)
        lines.append(f"Index time: {total:.1f}s for {frames} frames "
                     f"({1000 * total / frames:.0f} ms/frame)")
    lines += _summary_lines(results["summary"])
    if results["summary"].get("num_controls"):
        lines.append(f"Controls returning nothing: {results['summary']['controls_passed']}"
                     f"/{results['summary']['num_controls']}")
    lines += _confidence_lines(results.get("confidence"))
    lines += _global_control_lines(results.get("global_controls", []),
                                   results.get("confidence", {}))

    summary = results["summary"]
    sweep = results.get("yolo_sweep", [])
    if sweep:
        lines += ["", "YOLO weight sweep (floor and margin unchanged; 0 = CLIP only):",
                  f"  {'weight':>6} {'F1':>6} {'mAP':>6} {'objF1':>6} {'objmAP':>6}"]
        for point in sweep:
            mark = "  <- search" if abs(point["weight"] - summary["yolo_weight"]) < 1e-9 else ""
            lines.append(
                f"  {point['weight']:6.2f} {point['macro_f1']:6.3f} {point['map']:6.3f} "
                f"{point['object_macro_f1']:6.3f} {point['object_map']:6.3f}{mark}"
            )

    lines += ["", "By prompt complexity (current settings):"]
    for level, info in results["levels"].items():
        current = info["current"]
        lines.append(
            f"  {level:<9} {info['num_queries']:2d} queries  "
            f"P={current['macro_precision']:.2f} R={current['macro_recall']:.2f} "
            f"F1={current['macro_f1']:.2f}  |  best margin for this level alone: "
            f"{info['best_margin']:.3f}"
        )

    joint = results["joint"]
    num_controls = joint.get("num_controls", 0)
    lines += ["", "Joint tuning (best floor and margin at each YOLO weight, all queries; "
                  "ctrl = controls returning nothing):",
              f"  {'weight':>6} {'F1':>6} {'mAP':>6} {'floor':>6} {'margin':>6} {'ctrl':>6}"]
    for point in joint["curve"]:
        mark = "  <- best" if point == joint["best"] else ""
        lines.append(f"  {point['weight']:6.2f} {point['macro_f1']:6.3f} {point['map']:6.3f} "
                     f"{point['floor']:6.2f} {point['margin']:6.3f} "
                     f"{point['controls_passed']:>3}/{num_controls:<2}{mark}")
    best, current = joint["best"], joint["current"]
    lines.append(f"  Current settings ({_format_settings(current)}): "
                 f"F1 {current['macro_f1']:.3f}  mAP {current['map']:.3f}  "
                 f"controls {current['controls_passed']}/{num_controls}")
    if any(abs(best[k] - current[k]) > 1e-9 for k in ("weight", "floor", "margin")):
        lines.append(f"  Best: {_format_settings(best)} (update YOLO_WEIGHT, SCORE_FLOOR, "
                     "and MATCH_MARGIN in src/search.py to use them)")

    checks = results.get("cross_video", [])
    if checks:
        lines += ["", "Cross-video check (macro F1 on each video; settings tuned without it "
                      "show how well tuning carries over):"]
        for check in checks:
            others, itself = check["tuned_on_others"], check["tuned_on_itself"]
            ctrl = lambda point: (f", ctrl {point['controls_passed']}/{check['num_controls']}"
                                  if check.get("num_controls") else "")
            lines.append(
                f"  video {check['sample']} ({check['num_queries']} queries): "
                f"current {check['current']['macro_f1']:.3f}{ctrl(check['current'])}  |  "
                f"tuned on other videos {others['macro_f1']:.3f}{ctrl(others)} "
                f"({_format_settings(others)})  |  "
                f"tuned on itself {itself['macro_f1']:.3f}{ctrl(itself)} ({_format_settings(itself)})"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure search precision and recall on FineVideo samples.",
    )
    parser.add_argument(
        "--skip",
        type=int,
        nargs="+",
        default=[0],
        help="Indexes of the FineVideo samples to evaluate together (default: 0).",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=EVAL_DIR,
        help="Directory for the eval videos, index, and results (default: data/eval).",
    )
    parser.add_argument(
        "--no-frames",
        action="store_true",
        help="Do not save each query's tp/fp/fn frame images.",
    )
    parser.add_argument(
        "--no-clips",
        action="store_true",
        help="Do not save each query's predicted and expected video clips.",
    )
    parser.add_argument(
        "--yolo-model",
        default=DEFAULT_MODEL,
        help=f"YOLO weights for object detection (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--yolo-weight",
        type=float,
        default=YOLO_WEIGHT,
        help=f"Weight of the YOLO score in search (default: {YOLO_WEIGHT}; 0 for CLIP only).",
    )
    parser.add_argument(
        "--retime-index",
        action="store_true",
        help=f"Time indexing of every sample again instead of reusing {INDEX_TIMES_FILENAME}.",
    )
    args = parser.parse_args(argv)
    eval_dir = args.eval_dir

    try:
        use_eval_database(eval_dir)
        videos = []
        for skip in dict.fromkeys(args.skip):
            queries_path = eval_dir / f"queries_{skip:05d}.json"
            video_id, metadata = prepare_video(eval_dir, skip, queries_path, args.yolo_model)
            if not queries_path.is_file():
                create_query_template(queries_path, metadata)
            queries = load_queries(queries_path)
            if not queries:
                print(f"No queries yet for sample {skip}. "
                      f"Fill in {queries_path.resolve()} and run again.")
                return 0
            videos.append({"sample": skip, "video_id": video_id,
                           "metadata": metadata, "queries": queries})

        times = index_times(eval_dir, [v["sample"] for v in videos], args.yolo_model,
                            retime=args.retime_index)
        for video in videos:
            video["index_time"] = times[video["sample"]]

        from src.clip_encoder import CLIPEncoder

        encoder = CachedTextEncoder(CLIPEncoder())
        global_controls = load_global_controls(eval_dir / GLOBAL_CONTROLS_FILENAME)
        results = evaluate(eval_dir, videos, encoder, yolo_weight=args.yolo_weight,
                           global_controls=global_controls)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    out_dir = eval_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print()
    print(format_report(results))
    print()
    for path in plot_results(results, out_dir):
        print(f"Saved plot: {path.resolve()}")
    print(f"Saved results: {(out_dir / 'results.json').resolve()}")
    if not args.no_frames:
        frames_dir = out_dir / "frames"
        try:
            count = save_query_frames(results, frames_dir)
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Saved {count} frame images to {frames_dir.resolve()}")
    if not args.no_clips:
        clips_dir = out_dir / "clips"
        try:
            count = save_query_clips(results, clips_dir)
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Saved {count} video clips to {clips_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
