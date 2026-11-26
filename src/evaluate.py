"""
Evaluate search precision and recall on a FineVideo sample.

Downloads one video from FineVideo, stores its annotations in SQLite, and
writes a queries file next to it, prefilled with the video's prop
annotations and blank slots for the rest. Edit or fill in each query's text
and the time ranges where it appears; those ranges are the ground truth.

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
from src.index_builder import EMBEDDING_FILENAME, build_index, load_unindexed_records
from src.search import (
    COMPLEXITY_THRESHOLDS,
    find_clips,
    get_similarity_threshold,
    load_faiss_index,
    prompt_complexity,
    search_query,
)
from src.video_processor import make_video_id, process_video

EVAL_DIR = Path("data/eval")
SAMPLE_INTERVAL_SEC = 2.0
# Single threshold search used for every prompt before thresholds depended
# on complexity, reported as the baseline the dynamic thresholds must beat
FIXED_THRESHOLD = 0.25
# Thresholds tried when tuning each complexity level
SWEEP_THRESHOLDS = np.round(np.arange(0.15, 0.36, 0.005), 3)
# Prompt complexity levels, simplest first
LEVELS = list(COMPLEXITY_THRESHOLDS)
# Number of blank queries written for each downloaded video
NUM_QUERY_SLOTS = 15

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
    """Stream one FineVideo sample and save its mp4. Returns the path and metadata."""
    from datasets import load_dataset

    print("Connecting to FineVideo...", flush=True)
    dataset = load_dataset("HuggingFaceFV/finevideo", split="train", streaming=True)
    print(f"Fetching sample {skip}...", flush=True)
    sample = next(iter(dataset.skip(skip)))

    video_dir.mkdir(parents=True, exist_ok=True)
    video_path = (video_dir / f"finevideo_{skip:05d}.mp4").resolve()
    video_path.write_bytes(sample["mp4"])
    print(f"Saved video to {video_path}")
    return video_path, sample["json"]


def prepare_video(eval_dir: Path, skip: int, queries_path: Path) -> tuple[str, dict]:
    """
    Download, extract, and index the sample unless it is already indexed.
    A blank queries file is written after the download if none exists yet.
    """
    video_path = (eval_dir / "videos" / f"finevideo_{skip:05d}.mp4").resolve()
    video_id = make_video_id(video_path)

    stored = {vid: meta for vid, _, meta in load_finevideo_metadata()}
    if video_id in stored and database.is_video_indexed(video_id) and video_path.is_file():
        print(f"Using indexed sample: {video_path.name}")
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
        )
    return video_id, metadata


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
            timestamp = prop.get("timestamp", {})
            start = timestamp.get("start_timestamp", "")
            end = timestamp.get("end_timestamp", "")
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
    are range pairs left blank.
    """
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        queries = []
        for item in items:
            text = item["query"].strip()
            if not text:
                continue
            ranges = [
                (parse_timestamp(start), parse_timestamp(end))
                for start, end in item["ranges"]
                if start.strip() or end.strip()
            ]
            if not ranges:
                raise ValueError(f'query "{text}" has no time ranges')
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


def evaluate(eval_dir: Path, video_id: str, metadata: dict, queries: list[dict], encoder) -> dict:
    """
    Run every query through search_query and score the returned clips
    against the annotated time ranges, one sampled frame at a time.
    """
    index_dir = eval_dir / "index"
    _, records = load_faiss_index(index_dir)
    embeddings = np.load(index_dir / EMBEDDING_FILENAME)

    #only score frames of the evaluated video
    rows = [i for i, record in enumerate(records) if record["video_id"] == video_id]
    timestamps = np.array([float(records[i]["timestamp_sec"]) for i in rows])
    video_embeddings = embeddings[rows]

    if not queries:
        raise RuntimeError("No queries to evaluate.")

    video_records = [records[i] for i in rows]

    results = []
    #(complexity, frame scores, relevant mask) of each scored query
    scored = []
    for query in queries:
        relevant = np.array([in_ranges(t, query["ranges"]) for t in timestamps])
        if not relevant.any():
            print(f'Skipped "{query["query"]}": its ranges contain no sampled frame '
                  f"(frames are {SAMPLE_INTERVAL_SEC:g}s apart)")
            continue

        #frames inside the clips returned by the search pipeline
        hits = search_query(query["query"], index_dir=index_dir, top_k=100, encoder=encoder)
        clips = [clip for video in hits if video["video_id"] == video_id for clip in video["clips"]]
        predicted = np.array([
            any(clip["start_sec"] <= t <= clip["end_sec"] for clip in clips)
            for t in timestamps
        ])
        precision, recall, f1 = precision_recall(predicted, relevant)

        #raw frame scores for the threshold sweep
        text_vector = np.asarray(encoder.encode_text(query["query"]), dtype=np.float32).reshape(-1)
        scores = video_embeddings @ text_vector
        complexity = prompt_complexity(query["query"])
        scored.append((complexity, scores, relevant))

        #which frames were hits, false alarms, and misses
        outcomes = {"tp": predicted & relevant, "fp": predicted & ~relevant, "fn": ~predicted & relevant}
        frames = {
            outcome: [
                {
                    "timestamp_sec": float(timestamps[j]),
                    "frame_number": int(records[rows[j]]["frame_number"]),
                    "score": float(scores[j]),
                }
                for j in np.flatnonzero(mask)
            ]
            for outcome, mask in outcomes.items()
        }

        results.append({
            **query,
            "complexity": complexity,
            "threshold": get_similarity_threshold(query["query"]),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "ap": average_precision(scores, relevant),
            "iou": temporal_iou(
                [(clip["start_sec"], clip["end_sec"]) for clip in clips], query["ranges"]
            ),
            "relevant_frames": int(relevant.sum()),
            "predicted_frames": int(predicted.sum()),
            "clips": [(clip["start_sec"], clip["end_sec"]) for clip in clips],
            "max_score": float(scores.max()),
            "frames": frames,
        })

    if not results:
        raise RuntimeError("No query covers any sampled frame.")

    #micro-averaged precision/recall of each complexity level over a sweep of thresholds
    curves = {}
    for level in LEVELS:
        level_queries = [(s, r) for c, s, r in scored if c == level]
        if level_queries:
            curves[level] = threshold_curve(video_records, timestamps, level_queries)

    #search with one fixed threshold vs. the per-complexity thresholds
    fixed = [
        precision_recall(clip_frames(video_records, timestamps, s, FIXED_THRESHOLD), r)
        for _, s, r in scored
    ]
    relevant = np.concatenate([r for _, _, r in scored])
    #random baseline: precision of predicting every frame
    baseline = float(relevant.mean())

    summary = {
        "video_id": video_id,
        "video_path": records[rows[0]]["video_path"],
        "title": metadata.get("youtube_title") or metadata["content_metadata"].get("title"),
        "duration_sec": metadata.get("duration_seconds"),
        "num_frames": len(rows),
        "num_queries": len(results),
        "macro_precision": float(np.mean([r["precision"] for r in results])),
        "macro_recall": float(np.mean([r["recall"] for r in results])),
        "macro_f1": float(np.mean([r["f1"] for r in results])),
        "fixed_threshold": FIXED_THRESHOLD,
        "fixed_macro_precision": float(np.mean([f[0] for f in fixed])),
        "fixed_macro_recall": float(np.mean([f[1] for f in fixed])),
        "fixed_macro_f1": float(np.mean([f[2] for f in fixed])),
        "map": float(np.mean([r["ap"] for r in results])),
        "mean_iou": float(np.mean([r["iou"] for r in results])),
        "baseline_precision": baseline,
        #a random ranking scores an AP of about the share of relevant frames
        "baseline_map": float(np.mean([r["relevant_frames"] / len(rows) for r in results])),
    }
    levels = {}
    for level, curve in curves.items():
        threshold = COMPLEXITY_THRESHOLDS[level]
        levels[level] = {
            "threshold": threshold,
            "num_queries": sum(r["complexity"] == level for r in results),
            "current": point_at(curve, threshold),
            "fixed": point_at(curve, FIXED_THRESHOLD),
            "best": best_point(curve),
        }
    return {"summary": summary, "queries": results, "curves": curves, "levels": levels}


def clip_frames(records: list[dict], timestamps: np.ndarray, scores: np.ndarray,
                threshold: float) -> np.ndarray:
    """Mask of the frames inside the clips search returns at this threshold."""
    clips = find_clips(records, scores, threshold)
    return np.array([
        any(clip["start_sec"] <= t <= clip["end_sec"] for clip in clips) for t in timestamps
    ], dtype=bool)


def threshold_curve(records: list[dict], timestamps: np.ndarray,
                    queries: list[tuple[np.ndarray, np.ndarray]]) -> list[dict]:
    """
    Micro-averaged precision, recall, and F1 of the frames inside the
    returned clips, for every threshold in SWEEP_THRESHOLDS.
    """
    relevant = np.concatenate([r for _, r in queries])
    curve = []
    for threshold in SWEEP_THRESHOLDS:
        predicted = np.concatenate([
            clip_frames(records, timestamps, scores, threshold) for scores, _ in queries
        ])
        #precision is undefined when no clip is returned
        if not predicted.any():
            continue
        precision, recall, f1 = precision_recall(predicted, relevant)
        curve.append({"threshold": float(threshold), "precision": precision,
                      "recall": recall, "f1": f1})
    return curve


def point_at(curve: list[dict], threshold: float) -> dict:
    """Curve point at this threshold, or zeros if search returned nothing there."""
    for point in curve:
        if abs(point["threshold"] - threshold) < 1e-9:
            return point
    return {"threshold": threshold, "precision": 0.0, "recall": 0.0, "f1": 0.0}


def best_point(curve: list[dict]) -> dict:
    """Highest-F1 point, breaking ties by precision."""
    return max(curve, key=lambda point: (round(point["f1"], 6), point["precision"]))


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


def save_query_frames(results: dict, out_dir: Path) -> int:
    """
    Save each query's frames as images, sorted into tp (hit), fp (false alarm),
    and fn (miss) folders. Returns the number of images written.
    """
    import cv2

    #clear images from earlier runs so removed queries do not linger
    shutil.rmtree(out_dir, ignore_errors=True)

    capture = cv2.VideoCapture(results["summary"]["video_path"])
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {results['summary']['video_path']}")

    #map each needed frame to every image path it is saved to
    destinations: dict[int, list[Path]] = {}
    for number, query in enumerate(results["queries"], start=1):
        slug = re.sub(r"[^a-z0-9]+", "_", query["query"].lower()).strip("_")[:50]
        query_dir = out_dir / f"{number:02d}_{slug}"
        for outcome, frames in query["frames"].items():
            for frame in frames:
                destinations.setdefault(frame["frame_number"], []).append(
                    query_dir / outcome
                    / f"{frame['timestamp_sec']:07.2f}s_score{frame['score']:.3f}.jpg"
                )

    #read sequentially, since seeking in H.264 can decode the wrong frame
    written = 0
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
    out of the video as mp4 files. Returns the number of clips written.
    """
    import cv2

    #clear clips from earlier runs so removed queries do not linger
    shutil.rmtree(out_dir, ignore_errors=True)

    capture = cv2.VideoCapture(results["summary"]["video_path"])
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {results['summary']['video_path']}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    #(first frame, last frame, output path) of every clip
    segments = []
    for number, query in enumerate(results["queries"], start=1):
        slug = re.sub(r"[^a-z0-9]+", "_", query["query"].lower()).strip("_")[:50]
        query_dir = out_dir / f"{number:02d}_{slug}"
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
    return len(writers)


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
    labels = [_wrap_label(r["query"]) for r in queries]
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

    #precision-recall curve of each complexity level over the threshold sweep
    fig, ax = plt.subplots(figsize=(6.5, 5), facecolor=COLORS["surface"])
    _style_axes(ax)
    for level, curve in curves.items():
        color = LEVEL_COLORS[level]
        ax.plot([p["recall"] for p in curve], [p["precision"] for p in curve],
                color=color, linewidth=2, label=f"{level.capitalize()} prompts")
        #mark the threshold search uses for this level
        point = levels[level]["current"]
        ax.scatter([point["recall"]], [point["precision"]], s=60, zorder=3,
                   color=color, edgecolor=COLORS["surface"], linewidth=2)
        ax.annotate(f"{level} @ {point['threshold']:.2f}",
                    (point["recall"], point["precision"]), xytext=(6, 6),
                    textcoords="offset points", fontsize=8, color=COLORS["text"])
    ax.axhline(summary["baseline_precision"], color=COLORS["muted"], linewidth=1,
               linestyle="--", label=f"Random baseline ({summary['baseline_precision']:.2f})")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall", color=COLORS["muted"])
    ax.set_ylabel("Precision", color=COLORS["muted"])
    ax.set_title("Precision-recall by prompt complexity (dots: search thresholds)",
                 loc="left", color=COLORS["text"], fontsize=11)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    fig.tight_layout()
    path = out_dir / "precision_recall_curve.png"
    if _save_figure(fig, path):
        paths.append(path)

    #F1 at each threshold, one line per complexity level
    fig, ax = plt.subplots(figsize=(6.5, 4.5), facecolor=COLORS["surface"])
    _style_axes(ax)
    for level, curve in curves.items():
        color = LEVEL_COLORS[level]
        ax.plot([p["threshold"] for p in curve], [p["f1"] for p in curve],
                color=color, linewidth=2, label=f"{level.capitalize()} prompts")
        point = levels[level]["current"]
        ax.scatter([point["threshold"]], [point["f1"]], s=60, zorder=3,
                   color=color, edgecolor=COLORS["surface"], linewidth=2)
        ax.annotate(f"{point['threshold']:.2f}: F1={point['f1']:.2f}",
                    (point["threshold"], point["f1"]), xytext=(6, 6),
                    textcoords="offset points", fontsize=8, color=COLORS["text"])
    #the old single threshold, for comparison
    ax.axvline(FIXED_THRESHOLD, color=COLORS["muted"], linewidth=1, linestyle="--")
    ax.annotate(f"fixed {FIXED_THRESHOLD:.2f}", (FIXED_THRESHOLD, 0.02), xytext=(6, 0),
                textcoords="offset points", fontsize=8, color=COLORS["muted"])
    ax.set_xlim(SWEEP_THRESHOLDS[0], SWEEP_THRESHOLDS[-1])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Frame score threshold", color=COLORS["muted"])
    ax.set_ylabel("F1", color=COLORS["muted"])
    ax.set_title("F1 by threshold and prompt complexity (dots: search thresholds)",
                 loc="left", color=COLORS["text"], fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    path = out_dir / "f1_by_threshold.png"
    if _save_figure(fig, path):
        paths.append(path)

    return paths


def format_report(results: dict) -> str:
    summary = results["summary"]
    lines = [
        f"Video: {summary['title']}  ({summary['duration_sec']}s, {summary['num_frames']} frames)",
        f"Queries: {summary['num_queries']}",
        "",
        f"{'level':<9} {'thr':>5} {'P':>5} {'R':>5} {'F1':>5} {'AP':>5} {'IoU':>5}  query",
    ]
    for r in results["queries"]:
        lines.append(
            f"{r['complexity']:<9} {r['threshold']:5.3f} "
            f"{r['precision']:5.2f} {r['recall']:5.2f} {r['f1']:5.2f} "
            f"{r['ap']:5.2f} {r['iou']:5.2f}  {_shorten(r['query'], 80)}"
        )
    lines += [
        "",
        f"Macro precision: {summary['macro_precision']:.3f}",
        f"Macro recall:    {summary['macro_recall']:.3f}",
        f"Macro F1:        {summary['macro_f1']:.3f}",
        f"Fixed {summary['fixed_threshold']:.2f} threshold: "
        f"P={summary['fixed_macro_precision']:.3f} R={summary['fixed_macro_recall']:.3f} "
        f"F1={summary['fixed_macro_f1']:.3f}",
        f"mAP:             {summary['map']:.3f}",
        f"Mean IoU:        {summary['mean_iou']:.3f}",
        f"Random baseline precision: {summary['baseline_precision']:.3f}",
        f"Random baseline mAP:       {summary['baseline_map']:.3f}",
    ]
    lines += ["", "Thresholds by prompt complexity (micro-averaged over each level's queries):"]
    for level, info in results["levels"].items():
        current, fixed, best = info["current"], info["fixed"], info["best"]
        lines.append(
            f"  {level:<9} {info['num_queries']:2d} queries  "
            f"search {current['threshold']:.3f}: P={current['precision']:.2f} "
            f"R={current['recall']:.2f} F1={current['f1']:.2f}  |  "
            f"fixed {fixed['threshold']:.2f}: F1={fixed['f1']:.2f}  |  "
            f"best {best['threshold']:.3f}: P={best['precision']:.2f} "
            f"R={best['recall']:.2f} F1={best['f1']:.2f}"
        )
    retune = {
        level: info["best"]["threshold"]
        for level, info in results["levels"].items()
        if abs(info["best"]["threshold"] - info["threshold"]) > 1e-9
    }
    if retune:
        lines.append(f"  Best-F1 thresholds differ for: {retune} "
                     "(update COMPLEXITY_THRESHOLDS in src/search.py to use them)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure search precision and recall on a FineVideo sample.",
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=0,
        help="Index of the FineVideo sample to download (default: 0).",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=EVAL_DIR,
        help="Directory for the eval video, index, and results (default: data/eval).",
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
    args = parser.parse_args(argv)
    eval_dir = args.eval_dir
    queries_path = eval_dir / f"queries_{args.skip:05d}.json"

    try:
        use_eval_database(eval_dir)
        video_id, metadata = prepare_video(eval_dir, args.skip, queries_path)
        if not queries_path.is_file():
            create_query_template(queries_path, metadata)
        queries = load_queries(queries_path)
        if not queries:
            print(f"No queries yet. Fill in {queries_path.resolve()} and run again.")
            return 0

        from src.clip_encoder import CLIPEncoder

        encoder = CachedTextEncoder(CLIPEncoder())
        results = evaluate(eval_dir, video_id, metadata, queries, encoder)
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
