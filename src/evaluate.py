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
import time
from pathlib import Path

import numpy as np

import src.database as database
from src.index_builder import EMBEDDING_FILENAME, build_index, load_unindexed_records
from src.search import SIMILARITY_THRESHOLD, load_faiss_index, search_query
from src.video_processor import make_video_id, process_video

EVAL_DIR = Path("data/eval")
SAMPLE_INTERVAL_SEC = 2.0
# Frame threshold used by search_query, marked on the PR curve
SEARCH_THRESHOLD = SIMILARITY_THRESHOLD
# Thresholds always marked on the PR curve, each with its own color
MARKED_THRESHOLDS = {0.23: "#eb6834", 0.25: "#eda100", 0.27: "#e87ba4"}
# Number of blank queries written for each downloaded video
NUM_QUERY_SLOTS = 15

# Categorical slots from the dataviz reference palette
COLORS = {
    "precision": "#4772a6",
    "recall": "#d06e47",
    "f1": "#1baf7a",
    "surface": "#fcfcfb",
    "text": "#0b0b0b",
    "muted": "#52514e",
    "grid": "#e4e3df",
}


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

    results = []
    all_scores = []
    all_relevant = []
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
        all_scores.append(scores)
        all_relevant.append(relevant)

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
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "relevant_frames": int(relevant.sum()),
            "predicted_frames": int(predicted.sum()),
            "clips": [(clip["start_sec"], clip["end_sec"]) for clip in clips],
            "max_score": float(scores.max()),
            "frames": frames,
        })

    if not results:
        raise RuntimeError("No query covers any sampled frame.")

    #micro-averaged precision/recall over a sweep of frame thresholds
    scores = np.concatenate(all_scores)
    relevant = np.concatenate(all_relevant)
    thresholds = np.round(np.arange(0.15, 0.36, 0.005), 3)
    curve = []
    for threshold in thresholds:
        #precision is undefined when no frame passes the threshold
        if not np.any(scores >= threshold):
            continue
        precision, recall, f1 = precision_recall(scores >= threshold, relevant)
        curve.append({"threshold": float(threshold), "precision": precision,
                      "recall": recall, "f1": f1})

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
        "baseline_precision": baseline,
    }
    return {"summary": summary, "queries": results, "curve": curve}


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

    #per-query precision and recall
    height = max(4.0, 0.32 * len(queries) + 1.6)
    fig, ax = plt.subplots(figsize=(11, height), facecolor=COLORS["surface"])
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(queries))
    bar = 0.38
    ax.barh(y + bar / 2, [r["precision"] for r in queries], height=bar,
            color=COLORS["precision"], label="Precision", edgecolor=COLORS["surface"], linewidth=1)
    ax.barh(y - bar / 2, [r["recall"] for r in queries], height=bar,
            color=COLORS["recall"], label="Recall", edgecolor=COLORS["surface"], linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [_shorten(r["query"]) for r in queries],
        fontsize=8, color=COLORS["text"],
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score (frame level)", color=COLORS["muted"])
    ax.set_title(
        f"Per-query precision and recall  ·  macro P={summary['macro_precision']:.2f}  "
        f"R={summary['macro_recall']:.2f}  F1={summary['macro_f1']:.2f}",
        loc="left", color=COLORS["text"], fontsize=11,
    )
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    path = out_dir / "per_query_precision_recall.png"
    if _save_figure(fig, path):
        paths.append(path)

    #precision-recall curve over frame thresholds
    curve = results["curve"]
    fig, ax = plt.subplots(figsize=(6.5, 5), facecolor=COLORS["surface"])
    _style_axes(ax)
    recalls = [point["recall"] for point in curve]
    precisions = [point["precision"] for point in curve]
    ax.plot(recalls, precisions, color=COLORS["precision"], linewidth=2, label="CLIP frame scores")
    ax.axhline(summary["baseline_precision"], color=COLORS["muted"], linewidth=1,
               linestyle="--", label=f"Random baseline ({summary['baseline_precision']:.2f})")

    current = min(curve, key=lambda point: abs(point["threshold"] - SEARCH_THRESHOLD))

    #mark the fixed thresholds, skipping any where no frame passed
    by_threshold = {round(point["threshold"], 3): point for point in curve}
    for threshold, color in MARKED_THRESHOLDS.items():
        point = by_threshold.get(round(threshold, 3))
        if point is None:
            continue
        search = " (search)" if abs(threshold - SEARCH_THRESHOLD) < 1e-9 else ""
        ax.scatter([point["recall"]], [point["precision"]], s=60, zorder=3,
                   color=color, edgecolor=COLORS["surface"], linewidth=2,
                   label=f"Threshold {threshold:.2f}{search}: "
                         f"P={point['precision']:.2f} R={point['recall']:.2f}")
    best = max(curve, key=lambda point: point["f1"])

    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall", color=COLORS["muted"])
    ax.set_ylabel("Precision", color=COLORS["muted"])
    ax.set_title("Precision-recall over frame thresholds (micro-averaged)",
                 loc="left", color=COLORS["text"], fontsize=11)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.tight_layout()
    path = out_dir / "precision_recall_curve.png"
    if _save_figure(fig, path):
        paths.append(path)

    #F1 at each frame threshold
    fig, ax = plt.subplots(figsize=(6.5, 4.5), facecolor=COLORS["surface"])
    _style_axes(ax)
    thresholds = [point["threshold"] for point in curve]
    ax.plot(thresholds, [point["f1"] for point in curve], color=COLORS["f1"], linewidth=2)

    #mark the threshold search_query uses
    ax.axvline(SEARCH_THRESHOLD, color=COLORS["muted"], linewidth=1, linestyle="--")
    ax.annotate(f"search threshold {SEARCH_THRESHOLD:.2f}\nF1={current['f1']:.2f}",
                (SEARCH_THRESHOLD, 0.02), xytext=(6, 0), textcoords="offset points",
                fontsize=8, color=COLORS["muted"])
    ax.scatter([best["threshold"]], [best["f1"]], s=50, zorder=3,
               color=COLORS["f1"], edgecolor=COLORS["surface"], linewidth=2)
    #put the label on the side away from the search threshold line
    left = best["threshold"] <= SEARCH_THRESHOLD
    ax.annotate(f"best F1={best['f1']:.2f} @ {best['threshold']:.3f}",
                (best["threshold"], best["f1"]), xytext=(-6 if left else 6, 10),
                ha="right" if left else "left",
                textcoords="offset points", fontsize=8, color=COLORS["text"])

    ax.set_xlim(min(thresholds), max(thresholds))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Frame score threshold", color=COLORS["muted"])
    ax.set_ylabel("F1", color=COLORS["muted"])
    ax.set_title("F1 by frame threshold (micro-averaged)",
                 loc="left", color=COLORS["text"], fontsize=11)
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
        f"{'P':>5} {'R':>5} {'F1':>5}  query",
    ]
    for r in results["queries"]:
        lines.append(f"{r['precision']:5.2f} {r['recall']:5.2f} {r['f1']:5.2f}  {_shorten(r['query'], 80)}")
    lines += [
        "",
        f"Macro precision: {summary['macro_precision']:.3f}",
        f"Macro recall:    {summary['macro_recall']:.3f}",
        f"Macro F1:        {summary['macro_f1']:.3f}",
        f"Random baseline precision: {summary['baseline_precision']:.3f}",
    ]
    best = max(results["curve"], key=lambda point: point["f1"])
    lines.append(
        f"Best frame threshold: {best['threshold']:.3f} "
        f"(P={best['precision']:.3f} R={best['recall']:.3f} F1={best['f1']:.3f})"
    )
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
