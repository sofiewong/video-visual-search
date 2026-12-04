"""
Evaluate Objects mode (search_objects) against hand labels of where each
object is visible.

Sentence-search labels mark when a query's scene is visible, not every frame
with an object, so Objects mode gets its own labels: one file per video,
objects_<sample>.json next to queries_<sample>.json, listing COCO classes and
every time range where each is visible.

    python -m src.evaluate_objects --skip 0 1063 609 1735
    python -m src.evaluate_objects --eval-dir data/eval_holdout --skip 3328 3312

The first run for a video writes its template, prefilled with the classes
YOLO detected in it (most frames first) and a few suggested controls (classes
YOLO never detected there), and stops so the ranges can be filled in. A
detected class that is not really in the video is set to "ranges": [], so it
becomes a control that measures false detections. Each
object is then searched on its own video at every confidence in THRESHOLDS,
and scored frame by frame.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import src.database as database
from src.evaluate import (
    EVAL_DIR,
    bootstrap_ci,
    in_ranges,
    parse_timestamp,
    precision_recall,
    use_eval_database,
    wilson_interval,
)
from src.search import COCO_CLASSES, OBJECT_SEARCH_MIN_CONFIDENCE, load_faiss_index, search_objects
from src.video_processor import make_video_id

# Confidence cutoffs Objects mode is scored at
THRESHOLDS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
# A class goes in the template when YOLO detected it in at least this many
# frames at TEMPLATE_MIN_CONFIDENCE (below Objects mode's cutoff, so objects
# it finds only weakly are labelled and their misses counted)
TEMPLATE_MIN_FRAMES = 2
TEMPLATE_MIN_CONFIDENCE = 0.25
# Suggested controls: the first of these YOLO never detected in the video.
# Confirm on the contact sheet that each is really absent before keeping it.
CONTROL_CANDIDATES = ("horse", "airplane", "elephant", "umbrella", "sheep", "train",
                      "giraffe", "boat", "zebra", "bicycle", "cat", "skis")
NUM_CONTROLS = 3


def objects_path(eval_dir: Path, sample: int) -> Path:
    return eval_dir / f"objects_{sample:05d}.json"


def video_class_frames(video_id: str, min_confidence: float) -> dict[str, int]:
    """Frames of this video where YOLO detected each class at or above min_confidence."""
    with database.get_connection() as conn:
        rows = conn.execute("""
            SELECT class_name, COUNT(DISTINCT frame_id) AS frames
            FROM detections
            WHERE video_id = ? AND confidence >= ?
            GROUP BY class_name
        """, (video_id, float(min_confidence))).fetchall()
    return {row["class_name"]: int(row["frames"]) for row in rows}


def build_template(detected: dict[str, int], any_detection: set[str],
                   min_frames: int = TEMPLATE_MIN_FRAMES,
                   num_controls: int = NUM_CONTROLS) -> list[dict]:
    """
    Template entries: the classes detected in at least min_frames frames,
    most frames first, each with a blank range to fill in, then controls
    (classes never detected in the video, ranges []).
    """
    entries = [
        {"object": name, "detected_frames": frames, "ranges": [["", ""]]}
        for name, frames in sorted(detected.items(), key=lambda item: (-item[1], item[0]))
        if frames >= min_frames
    ]
    controls = [name for name in CONTROL_CANDIDATES if name not in any_detection][:num_controls]
    return entries + [{"object": name, "ranges": []} for name in controls]


def write_template(path: Path, video_id: str) -> None:
    detected = video_class_frames(video_id, TEMPLATE_MIN_CONFIDENCE)
    any_detection = set(video_class_frames(video_id, 0.0))
    template = build_template(detected, any_detection)
    path.write_text(json.dumps(template, indent=2), encoding="utf-8")
    objects = sum(bool(entry["ranges"]) for entry in template)
    print(f"Wrote {path} with {objects} detected objects and {len(template) - objects} "
          "suggested controls. Fill in every range where each object is visible "
          '(HH:MM:SS.mmm). Set "ranges": [] for a detected object that is not really in the '
          "video (a false detection becomes a control), delete objects you do not want to "
          "label, and check that each suggested control is really absent.")


def load_object_labels(path: Path) -> list[dict]:
    """
    The labelled objects of one video. Entries with no object, or whose
    ranges are all left blank, are skipped; "ranges": [] marks a control,
    an object that is not in the video.
    """
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        labels = []
        for item in items:
            name = item["object"].strip()
            if not name:
                continue
            if name not in COCO_CLASSES:
                raise ValueError(f'"{name}" is not a COCO class YOLO can detect')
            if item["ranges"] == []:
                labels.append({"object": name, "ranges": [], "control": True})
                continue
            ranges = [(parse_timestamp(start), parse_timestamp(end))
                      for start, end in item["ranges"] if start.strip() or end.strip()]
            if ranges:
                labels.append({"object": name, "ranges": ranges, "control": False})
        return labels
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid objects file {path}: {exc}") from exc


def predicted_frames(name: str, video_id: str, timestamps: np.ndarray, index_dir: Path,
                     threshold: float) -> np.ndarray:
    """Frames of this video inside the clips Objects mode returns for one class."""
    hits = search_objects([name], index_dir=index_dir, top_k=10_000, min_confidence=threshold)
    clips = [clip for hit in hits if hit["video_id"] == video_id for clip in hit["clips"]]
    return np.array([any(c["start_sec"] <= t <= c["end_sec"] for c in clips) for t in timestamps],
                    dtype=bool)


def evaluate_objects(eval_dir: Path, samples: list[int],
                     thresholds=THRESHOLDS) -> dict:
    """Score every labelled object and control of these samples at every threshold."""
    index_dir = eval_dir / "index"
    _, records = load_faiss_index(index_dir)
    rows = []
    for sample in samples:
        video_path = (eval_dir / "videos" / f"finevideo_{sample:05d}.mp4").resolve()
        video_id = make_video_id(video_path)
        frames = sorted((r for r in records if r["video_id"] == video_id),
                        key=lambda r: float(r["timestamp_sec"]))
        timestamps = np.array([float(r["timestamp_sec"]) for r in frames])
        for label in load_object_labels(objects_path(eval_dir, sample)):
            relevant = np.array([in_ranges(t, label["ranges"]) for t in timestamps], dtype=bool)
            if not label["control"] and not relevant.any():
                print(f'  Skipped "{label["object"]}" in {sample}: its ranges contain no sampled frame')
                continue
            row = {"sample": sample, "object": label["object"], "control": label["control"],
                   "relevant_frames": int(relevant.sum()), "num_frames": len(timestamps),
                   "by_threshold": {}}
            for threshold in thresholds:
                predicted = predicted_frames(label["object"], video_id, timestamps, index_dir, threshold)
                precision, recall, f1 = precision_recall(predicted, relevant)
                row["by_threshold"][f"{threshold:.2f}"] = {
                    "precision": precision, "recall": recall, "f1": f1,
                    "predicted_frames": int(predicted.sum()), "returned": bool(predicted.any()),
                }
            rows.append(row)
    return {"samples": samples, "thresholds": list(thresholds), "objects": rows,
            "summary": summarize(rows, thresholds)}


def summarize(rows: list[dict], thresholds) -> dict:
    """Macro precision, recall, and F1 of the real objects, and controls passed, per threshold."""
    real = [row for row in rows if not row["control"]]
    controls = [row for row in rows if row["control"]]
    summary = {}
    for threshold in thresholds:
        key = f"{threshold:.2f}"
        scores = [row["by_threshold"][key] for row in real]
        f1s = [s["f1"] for s in scores]
        passed = sum(not row["by_threshold"][key]["returned"] for row in controls)
        summary[key] = {
            "precision": float(np.mean([s["precision"] for s in scores])) if scores else float("nan"),
            "recall": float(np.mean([s["recall"] for s in scores])) if scores else float("nan"),
            "f1": float(np.mean(f1s)) if scores else float("nan"),
            "f1_interval": bootstrap_ci(f1s, [row["sample"] for row in real]),
            "objects_returning_nothing": sum(not s["returned"] for s in scores),
            "controls_passed": passed,
            "controls": len(controls),
            "controls_interval": wilson_interval(passed, len(controls)),
        }
    return summary


def format_report(results: dict) -> str:
    rows, summary = results["objects"], results["summary"]
    current = f"{OBJECT_SEARCH_MIN_CONFIDENCE:.2f}"
    real = [row for row in rows if not row["control"]]
    lines = [f"Objects mode on samples {', '.join(map(str, results['samples']))}: "
             f"{len(real)} labelled objects, {len(rows) - len(real)} controls", "",
             f"Each object at the current confidence cutoff ({current}):",
             f"  {'sample':>6}  {'object':16} {'labelled':>8} {'returned':>8}     P     R    F1"]
    for row in rows:
        s = row["by_threshold"].get(current)
        if s is None:
            continue
        if row["control"]:
            lines.append(f"  {row['sample']:>6}  {row['object']:16} {'control':>8} "
                         f"{s['predicted_frames']:>8}  {'pass' if not s['returned'] else 'FAIL'}")
        else:
            lines.append(f"  {row['sample']:>6}  {row['object']:16} {row['relevant_frames']:>8} "
                         f"{s['predicted_frames']:>8}  {s['precision']:.2f}  {s['recall']:.2f}  {s['f1']:.2f}")
    lines += ["", "By confidence cutoff (macro over objects; F1 interval resamples videos, then objects):",
              "  cutoff     P      R      F1   95% interval   objects with no result   controls passed"]
    best = max(summary, key=lambda key: (round(summary[key]["f1"], 6), float(key)))
    for key, s in summary.items():
        low, high = s["f1_interval"]
        mark = "  <- current" if key == current else ""
        mark += "  <- best F1" if key == best else ""
        lines.append(f"  {key}   {s['precision']:.3f}  {s['recall']:.3f}  {s['f1']:.3f}  "
                     f"{low:.3f}-{high:.3f}   {s['objects_returning_nothing']:>12}"
                     f"            {s['controls_passed']}/{s['controls']}{mark}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Objects mode against object labels.")
    parser.add_argument("--skip", type=int, nargs="+", default=[0],
                        help="FineVideo samples to evaluate (already indexed by src.evaluate).")
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR,
                        help="Directory with the samples' videos, index, and labels (default: data/eval).")
    args = parser.parse_args(argv)
    eval_dir = args.eval_dir
    use_eval_database(eval_dir)

    missing = []
    for sample in dict.fromkeys(args.skip):
        path = objects_path(eval_dir, sample)
        if path.is_file():
            continue
        video_path = (eval_dir / "videos" / f"finevideo_{sample:05d}.mp4").resolve()
        video_id = make_video_id(video_path)
        if not database.is_video_indexed(video_id):
            print(f"Sample {sample} is not indexed in {eval_dir}; run src.evaluate on it first.",
                  file=sys.stderr)
            return 1
        write_template(path, video_id)
        missing.append(sample)
    if missing:
        print("Fill in the new objects files, then run again.")
        return 0

    samples = list(dict.fromkeys(args.skip))
    if not any(load_object_labels(objects_path(eval_dir, s)) for s in samples):
        print("No labelled objects yet: fill in the ranges in the objects files.")
        return 0
    results = evaluate_objects(eval_dir, samples)
    print(format_report(results))
    out = eval_dir / "results" / "objects_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results: {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
