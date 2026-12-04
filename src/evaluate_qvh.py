"""
Evaluate and tune search on QVHighlights, a human-annotated moment retrieval
dataset: natural-language queries ("Woman holds up a green bottle."), each
with the moments of a 150-second YouTube clip where it happens, annotated in
2-second steps (the same spacing search samples frames at).

The official video archive is one 144 GB .tar.gz, which cannot be read from
the middle, so videos are streamed from its start and kept until --videos of
them have been saved; the archive is in random order, so these are a random
sample. Only videos with published labels (the train and val splits) are
kept. All of them are indexed together in data/qvh/, so search runs over a
library of them as in the app.

Each query is scored on its own video (as in src/evaluate.py), and with the
standard QVHighlights metric, R1@0.5 and R1@0.7: whether search's top clip
overlaps a labelled moment with an IoU of at least 0.5 or 0.7. The floor,
margin, and YOLO weight are tuned with the same sweeps as src/evaluate.py,
and a 2-fold check tunes on half of the videos and scores the other half.
Every query really appears in its video, so the stand-out check is measured
by how many real queries it rejects.

    python -m src.evaluate_qvh                # 120 videos
    python -m src.evaluate_qvh --videos 200

Dataset: https://github.com/jayleicn/moment_detr (annotations CC BY-NC-SA
4.0; videos for research use only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

import src.database as database
from src.evaluate import (
    SAMPLE_INTERVAL_SEC,
    SWEEP_YOLO_WEIGHTS,
    CachedTextEncoder,
    MaskCache,
    average_precision,
    bootstrap_ci,
    joint_tuning,
    precision_recall,
    relevant_spans,
    temporal_iou,
    use_eval_database,
)
from src.index_builder import EMBEDDING_FILENAME, build_index, load_unindexed_records
from src.object_detector import DEFAULT_MODEL
from src.reference import load_reference_embeddings
from src.search import (
    MATCH_MARGIN,
    MIN_STAND_OUT,
    SCORE_FLOOR,
    YOLO_WEIGHT,
    combine_scores,
    encode_query,
    load_faiss_index,
    prompt_complexity,
    query_classes,
    search_query,
    yolo_scores,
)
from src.video_processor import VideoProcessingError, make_video_id, process_video

QVH_DIR = Path("data/qvh")
DEFAULT_VIDEOS = 120
ANNOTATION_URL = ("https://raw.githubusercontent.com/jayleicn/moment_detr/main/data/"
                  "highlight_{split}_release.jsonl")
# The test split's labels are not published
SPLITS = ("train", "val")
VIDEO_ARCHIVE_URL = "https://nlp.cs.unc.edu/data/jielei/qvh/qvhilights_videos.tar.gz"
# QVHighlights labels 2-second clips; clip i covers [2i, 2i + 2) seconds
CLIP_SEC = 2.0
R1_THRESHOLDS = (0.5, 0.7)
STAND_OUT_SWEEP = (2.0, 2.5, 3.0, 3.5, 4.0)


def load_annotations(qvh_dir: Path = QVH_DIR) -> dict[str, list[dict]]:
    """Labelled queries of each video ID, downloading the annotation files once."""
    queries: dict[str, list[dict]] = {}
    for split in SPLITS:
        path = qvh_dir / "annotations" / f"highlight_{split}_release.jsonl"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading the {split} annotations...", flush=True)
            with urllib.request.urlopen(ANNOTATION_URL.format(split=split), timeout=60) as resp:
                path.write_bytes(resp.read())
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                queries.setdefault(row["vid"], []).append({**row, "split": split})
    return queries


def stream_videos(qvh_dir: Path, annotations: dict[str, list[dict]], count: int) -> list[Path]:
    """
    Save the first count labelled videos of the archive to qvh_dir/videos,
    reading the archive from its start and stopping as soon as there are
    enough. Videos already saved are kept and counted.
    """
    video_dir = qvh_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    saved = sorted(p for p in video_dir.glob("*.mp4") if p.stem in annotations)
    if len(saved) >= count:
        print(f"Using {count} downloaded videos")
        return saved[:count]
    have = {p.stem for p in saved}
    print(f"Streaming the QVHighlights archive until {count} labelled videos are saved...",
          flush=True)
    with urllib.request.urlopen(VIDEO_ARCHIVE_URL, timeout=60) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tar:
            for member in tar:
                vid = Path(member.name).stem
                if not member.isfile() or vid not in annotations or vid in have:
                    continue
                data = tar.extractfile(member).read()
                (video_dir / f"{vid}.mp4").write_bytes(data)
                have.add(vid)
                if len(have) % 20 == 0:
                    print(f"  {len(have)} videos", flush=True)
                if len(have) >= count:
                    break
    saved = sorted(p for p in video_dir.glob("*.mp4") if p.stem in annotations)
    return saved[:count]


def youtube_id(vid: str) -> str:
    """The YouTube video a clip ID comes from: several 150 s clips can share one."""
    return vid.rsplit("_", 2)[0]


def fold_of(vid: str) -> int:
    """0 or 1, fixed per YouTube video, so clips of one video stay in the same fold."""
    return hashlib.sha1(youtube_id(vid).encode()).digest()[0] % 2


def in_windows(t: float, windows: list[list[float]]) -> bool:
    """Whether a frame at t seconds lies in a labelled window ([start, end) in seconds)."""
    #a frame represents the 2 s clip it starts; allow for frame-time rounding
    return any(start - 0.1 <= t < end - 0.1 for start, end in windows)


def window_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    overlap = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - overlap
    return overlap / union if union > 0 else 0.0


def index_videos(eval_dir: Path, videos: list[tuple[Path, dict]],
                 yolo_model: str = DEFAULT_MODEL) -> list[tuple[Path, dict]]:
    """Extract and index every video not indexed yet. Returns the videos that are indexed."""
    frames_dir = eval_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    new = 0
    for path, _ in videos:
        if database.is_video_indexed(make_video_id(path)):
            continue
        try:
            video, records = process_video(path, frames_dir, SAMPLE_INTERVAL_SEC)
        except VideoProcessingError as exc:
            print(f"  Skipped {path.name}: {exc}")
            continue
        database.replace_video_metadata(video.video_id, records)
        new += len(records)
    if new:
        print(f"Extracted {new} frames; indexing...")
        build_index(records=load_unindexed_records(), index_dir=eval_dir / "index",
                    frames_dir=frames_dir, yolo_model=yolo_model)
    return [(path, meta) for path, meta in videos if database.is_video_indexed(make_video_id(path))]


def evaluate_qvh(qvh_dir: Path, videos: list[Path], annotations: dict[str, list[dict]],
                 encoder, yolo_weight: float = YOLO_WEIGHT) -> dict:
    """Score every labelled query of every indexed video, and tune on them."""
    index_dir = qvh_dir / "index"
    _, records = load_faiss_index(index_dir)
    embeddings = np.load(index_dir / EMBEDDING_FILENAME)
    reference = load_reference_embeddings()
    video_ids = np.array([record["video_id"] for record in records])
    all_videos = sorted(set(video_ids))
    position = {video_id: i for i, video_id in enumerate(all_videos)}
    frame_video = np.array([position[v] for v in video_ids])

    rows, cases = [], []
    for number, path in enumerate(videos, start=1):
        if number % 20 == 0:
            print(f"  video {number}/{len(videos)}", flush=True)
        own = make_video_id(path.resolve())
        frames = np.flatnonzero(video_ids == own)
        if not len(frames):
            continue
        own_records = [records[i] for i in frames]
        times = np.array([float(r["timestamp_sec"]) for r in own_records])
        for query in annotations[path.stem]:
            text = query["query"].strip()
            relevant = np.array([in_windows(t, query["relevant_windows"]) for t in times])
            if not relevant.any():
                continue
            vector = encode_query(encoder, text)
            clip_all = embeddings @ vector
            classes = query_classes(text)
            objects_all = yolo_scores(classes, len(records))
            scores_all = combine_scores(clip_all, objects_all, yolo_weight)
            clip, objects, scores = clip_all[frames], objects_all[frames], scores_all[frames]

            #search on its own video, as in src/evaluate.py
            hits = search_query(text, index_dir=index_dir, top_k=len(all_videos), encoder=encoder,
                                yolo_weight=yolo_weight, video_margin=float("inf"))
            clips = [c for hit in hits if hit["video_id"] == own for c in hit["clips"]]
            predicted = np.array([any(c["start_sec"] <= t <= c["end_sec"] for c in clips)
                                  for t in times])
            precision, recall, f1 = precision_recall(predicted, relevant)
            #R1: the top clip, as QVHighlights windows (a frame stands for its 2 s clip)
            top = max(clips, key=lambda c: c["score"]) if clips else None
            top_iou = max((window_iou((top["start_sec"], top["end_sec"] + CLIP_SEC), tuple(w))
                           for w in query["relevant_windows"]), default=0.0) if top else 0.0

            #search over the whole library, as the app runs it
            library = search_query(text, index_dir=index_dir, top_k=len(all_videos),
                                   encoder=encoder, yolo_weight=yolo_weight)
            best = np.full(len(all_videos), -np.inf)
            np.maximum.at(best, frame_video, scores_all)
            stand_out = (float((clip.max() - (reference @ vector).mean())
                               / (reference @ vector).std()) if reference is not None else None)

            rows.append({
                "qid": query["qid"],
                "query": text,
                "vid": path.stem,
                "split": query["split"],
                "sample": youtube_id(path.stem),
                "complexity": prompt_complexity(text),
                "objects": classes,
                "relevant_frames": int(relevant.sum()),
                "num_frames": len(frames),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "ap": average_precision(scores, relevant),
                "clip_ap": average_precision(clip, relevant),
                "iou": temporal_iou([(c["start_sec"], c["end_sec"]) for c in clips],
                                    relevant_spans(own_records, times, relevant)),
                "top_iou": top_iou,
                **{f"r1@{t}": top_iou >= t for t in R1_THRESHOLDS},
                "stand_out": stand_out,
                "video_rank": int((best > best[position[own]]).sum()) + 1,
                "library_returned_own": any(hit["video_id"] == own for hit in library),
                "library_other_videos": sum(hit["video_id"] != own for hit in library),
            })
            cases.append({"sample": path.stem, "clip": clip, "objects": objects,
                          "relevant": relevant, "records": own_records, "timestamps": times,
                          "complexity": rows[-1]["complexity"]})
    if not rows:
        raise RuntimeError("No labelled query covers a sampled frame.")

    print("Tuning floor, margin, and YOLO weight...", flush=True)
    sweep = MaskCache(cases)
    everything = list(range(len(cases)))
    folds = []
    for fold in (0, 1):
        test = [i for i in everything if fold_of(cases[i]["sample"]) == fold]
        train = [i for i in everything if fold_of(cases[i]["sample"]) != fold]
        if not test or not train:
            continue
        tuned = joint_tuning(sweep, train)["best"]
        folds.append({
            "fold": fold,
            "num_test_queries": len(test),
            "tuned_on_other_half": tuned,
            "current_on_this_half": sweep.macro(test, YOLO_WEIGHT, SCORE_FLOOR, MATCH_MARGIN),
            "tuned_on_this_half": sweep.macro(test, tuned["weight"], tuned["floor"],
                                              tuned["margin"]),
        })
    return {
        "num_videos": len(all_videos),
        "num_frames": len(records),
        "queries": rows,
        "joint": joint_tuning(sweep, everything),
        "yolo_sweep": [{"weight": float(w), **sweep.macro(everything, w, SCORE_FLOOR,
                                                           MATCH_MARGIN)}
                       for w in SWEEP_YOLO_WEIGHTS],
        "folds": folds,
    }


def summarize(rows: list[dict]) -> dict:
    groups = [row["sample"] for row in rows]

    def interval(key: str) -> dict:
        values = [float(row[key]) for row in rows]
        return {"mean": float(np.mean(values)), "by_query": bootstrap_ci(values),
                "by_video": bootstrap_ci(values, groups)}

    stand_outs = [row["stand_out"] for row in rows if row["stand_out"] is not None]
    return {
        "queries": len(rows),
        **{key: interval(key) for key in ("precision", "recall", "f1", "ap", "iou",
                                          "r1@0.5", "r1@0.7")},
        "clip_ap": float(np.mean([row["clip_ap"] for row in rows])),
        "yolo_ap_gain": interval_of([row["ap"] - row["clip_ap"] for row in rows], groups),
        "video_hit@1": float(np.mean([row["video_rank"] == 1 for row in rows])),
        "library_returned_own": float(np.mean([row["library_returned_own"] for row in rows])),
        "library_other_videos": float(np.mean([row["library_other_videos"] for row in rows])),
        "stand_out_pass": {str(c): float(np.mean([z >= c for z in stand_outs]))
                           for c in STAND_OUT_SWEEP} if stand_outs else {},
    }


def interval_of(values: list[float], groups: list[str]) -> dict:
    return {"mean": float(np.mean(values)), "by_query": bootstrap_ci(values),
            "by_video": bootstrap_ci(values, groups)}


def format_report(results: dict) -> str:
    rows = results["queries"]
    s = results["summary"]
    lines = [
        f"QVHighlights: {results['num_videos']} videos, {results['num_frames']} frames, "
        f"{len(rows)} queries ({sum(r['split'] == 'val' for r in rows)} val, "
        f"{sum(r['split'] == 'train' for r in rows)} train)",
        "",
        "Each query on its own video, current settings (95% intervals: by query | by YouTube video):",
    ]
    for key, label in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
                       ("ap", "AP"), ("iou", "IoU"), ("r1@0.5", "R1@0.5"), ("r1@0.7", "R1@0.7")):
        point = s[key]
        lines.append(f"  {label:10} {point['mean']:.3f}   {point['by_query'][0]:.3f} - "
                     f"{point['by_query'][1]:.3f}   {point['by_video'][0]:.3f} - "
                     f"{point['by_video'][1]:.3f}")
    gain = s["yolo_ap_gain"]
    lines += [
        f"  AP with CLIP alone {s['clip_ap']:.3f}; YOLO's AP gain {gain['mean']:+.3f} "
        f"({gain['by_query'][0]:+.3f} - {gain['by_query'][1]:+.3f} by query)",
        "",
        "By prompt complexity:",
    ]
    for level in ("simple", "moderate", "complex"):
        group = [r for r in rows if r["complexity"] == level]
        if group:
            lines.append(f"  {level:9} {len(group):4d} queries  F1 {np.mean([r['f1'] for r in group]):.3f}"
                         f"  AP {np.mean([r['ap'] for r in group]):.3f}"
                         f"  R1@0.5 {np.mean([r['r1@0.5'] for r in group]):.3f}")
    lines += [
        "",
        f"Across the library of {results['num_videos']} videos (all cutoffs on, as in the app):",
        f"  own video ranked first {s['video_hit@1']:.3f}; own video returned "
        f"{s['library_returned_own']:.3f}; other videos returned per query "
        f"{s['library_other_videos']:.2f} (unlabelled, so not all wrong)",
    ]
    if s["stand_out_pass"]:
        lines += ["", "Stand-out check: share of real queries whose own video passes "
                      "(every query is in its video):"]
        lines += [f"  cutoff {c}: {share:.3f}{'  <- search' if float(c) == MIN_STAND_OUT else ''}"
                  for c, share in s["stand_out_pass"].items()]
    lines += ["", "YOLO weight sweep (current floor and margin; 0 = CLIP only):",
              f"  {'weight':>6} {'F1':>6} {'mAP':>6}"]
    for point in results["yolo_sweep"]:
        mark = "  <- search" if abs(point["weight"] - YOLO_WEIGHT) < 1e-9 else ""
        lines.append(f"  {point['weight']:6.2f} {point['macro_f1']:6.3f} {point['map']:6.3f}{mark}")
    joint = results["joint"]
    best, current = joint["best"], joint["current"]
    lines += [
        "",
        "Joint tuning on all queries (without the stand-out check and video margin):",
        f"  current: weight {current['weight']:.2f}, floor {current['floor']:.2f}, margin "
        f"{current['margin']:.3f}: F1 {current['macro_f1']:.3f}, mAP {current['map']:.3f}",
        f"  best:    weight {best['weight']:.2f}, floor {best['floor']:.2f}, margin "
        f"{best['margin']:.3f}: F1 {best['macro_f1']:.3f}, mAP {best['map']:.3f}",
        "",
        "2-fold check (tuned on one half of the YouTube videos, scored on the other):",
    ]
    for fold in results["folds"]:
        tuned = fold["tuned_on_other_half"]
        lines.append(
            f"  half {fold['fold']} ({fold['num_test_queries']} queries): current F1 "
            f"{fold['current_on_this_half']['macro_f1']:.3f} | tuned on the other half "
            f"(weight {tuned['weight']:.2f}, floor {tuned['floor']:.2f}, margin "
            f"{tuned['margin']:.3f}) F1 {fold['tuned_on_this_half']['macro_f1']:.3f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate and tune search on QVHighlights.")
    parser.add_argument("--videos", type=int, default=DEFAULT_VIDEOS,
                        help=f"Number of labelled videos to use (default: {DEFAULT_VIDEOS}; "
                             "about 10 MB each).")
    parser.add_argument("--qvh-dir", type=Path, default=QVH_DIR,
                        help=f"Directory for the videos, index, and results (default: {QVH_DIR}).")
    parser.add_argument("--yolo-model", default=DEFAULT_MODEL)
    args = parser.parse_args(argv)

    qvh_dir = args.qvh_dir
    try:
        annotations = load_annotations(qvh_dir)
        use_eval_database(qvh_dir)
        videos = stream_videos(qvh_dir, annotations, args.videos)
        indexed = index_videos(qvh_dir, [(path.resolve(), None) for path in videos],
                               args.yolo_model)
        videos = [path for path, _ in indexed]

        from src.clip_encoder import CLIPEncoder

        print(f"Searching the queries of {len(videos)} videos...", flush=True)
        results = evaluate_qvh(qvh_dir, videos, annotations, CachedTextEncoder(CLIPEncoder()))
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    results["summary"] = summarize(results["queries"])
    out_dir = qvh_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float),
                        encoding="utf-8")
    print()
    print(format_report(results))
    print(f"\nSaved results: {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
