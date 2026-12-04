"""
Evaluate search on a whole FineVideo shard, with queries taken from the
dataset's own annotations instead of written by hand.

FineVideo describes each video in timestamped scenes: the props seen in each
part of a scene ("Construction site in the background with excavator, dump
truck, and bulldozer.") and the activities ("Sara explains her prior
exposure to heavy equipment."). Every prop becomes a query, and so does
every activity that describes something visible: activities about speech
("explains", "talks about") are dropped, and character names are replaced
with "a person", since CLIP cannot know who Sara is. The frames inside an
annotation's time span are its relevant frames.

The annotations are machine-made and coarse: a span covers a whole activity,
so the prop may only be on screen for part of it, and a prop seen outside its
span, or in another video, is not labelled there. Precision against these
labels therefore understates search, so the report leads with ranking
metrics (is the query's own video ranked first, is its best frame inside the
span, mAP), which hold up better to incomplete labels. Use the hand-annotated
evaluation (src/evaluate.py) to tune thresholds; this one checks that the
results hold on many more videos and queries.

All videos of the shard are indexed together in data/eval_auto/, so every
query is searched across the whole shard, as in the app. The main index and
the hand-annotated evaluation are never touched.

    python -m src.evaluate_auto                # shard 100
    python -m src.evaluate_auto --shard 200

Dataset: https://huggingface.co/datasets/HuggingFaceFV/finevideo
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import src.database as database
from src.evaluate import (
    FINEVIDEO_REPO,
    SAMPLE_INTERVAL_SEC,
    CachedTextEncoder,
    average_precision,
    in_ranges,
    parse_timestamp,
    precision_recall,
    props_to_queries,
    relevant_spans,
    temporal_iou,
    use_eval_database,
)
from src.index_builder import EMBEDDING_FILENAME, build_index, load_unindexed_records
from src.object_detector import DEFAULT_MODEL
from src.reference import DEFAULT_SHARDS as REFERENCE_SHARDS
from src.search import (
    COMPLEXITY_LEVELS,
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

AUTO_EVAL_DIR = Path("data/eval_auto")
DEFAULT_SHARD = 100
# Shards that must not be used: those holding the hand-annotated samples
# (0, 609, 1063, 1735; 33 videos per shard) and the stand-out reference set
EXCLUDED_SHARDS = frozenset({0, 18, 32, 52, *REFERENCE_SHARDS})
# Number of top frames, and of top videos, checked for a hit
HIT_AT = (1, 5)
# Activity queries longer than this are dropped: CLIP reads at most 77 tokens,
# and long activity descriptions are mostly narrative
MAX_QUERY_WORDS = 20

# Word stems of activities that are about what someone says rather than what
# is on screen
_SPEECH = re.compile(
    r"\b(?:(?:explain|talk|speak|describ|mention|discuss|introduc|ask|respond|narrat|thank"
    r"|encourag|remind|recommend|emphasi|express|highlight|conclud|invit|announc|comment"
    r"|reflect|defend|argu|interview|joke|promot|advis|summari|recap|claim|admit|suggest"
    r"|elaborat|outlin|clarif|epiphan)\w*"
    r"|say|says|said|saying|spoke|tell|tells|told|telling|reply|replies|replied|replying"
    r"|notes|noted|noting|quote|quotes|quoted|quoting|states|stated|stating|voiceover"
    r"|share|shares|sharing|monologue|conversation|lecture|lectures)\b",
    re.IGNORECASE,
)


def character_names(metadata: dict) -> list[str]:
    """Names of the video's characters, full names before their parts."""
    names: set[str] = set()
    for character in metadata.get("content_metadata", {}).get("characterList", []) or []:
        name = (character.get("name") or "").strip()
        if not name:
            continue
        names.add(name)
        names.update(part for part in name.split() if len(part) > 2 and part[0].isupper())
    return sorted(names, key=lambda name: (-len(name), name))


def anonymize(text: str, names: list[str]) -> str:
    """Replace character names with "a person" ("Sara and Tom" -> "two people")."""
    for name in names:
        text = re.sub(rf"\b{re.escape(name)}'s\b", "a person's", text)
        text = re.sub(rf"\b{re.escape(name)}\b", "a person", text)
    text = re.sub(r"\ba person(?:, a person)* and a person\b", "two people", text)
    text = re.sub(r"^a person", "A person", text)
    return text


def activity_queries(metadata: dict) -> list[dict]:
    """
    The video's activities that describe something visible, with character
    names replaced. Identical descriptions are merged.
    """
    names = character_names(metadata)
    queries: dict[str, dict] = {}
    for scene in metadata.get("content_metadata", {}).get("scenes", []) or []:
        for activity in scene.get("activities", []) or []:
            text = (activity.get("description") or "").strip().rstrip(".")
            if not text or _SPEECH.search(text):
                continue
            text = anonymize(text, names)
            if len(text.split()) > MAX_QUERY_WORDS:
                continue
            timestamp = activity.get("timestamp") or {}
            try:
                start = parse_timestamp(timestamp.get("start_timestamp") or "")
                end = parse_timestamp(timestamp.get("end_timestamp") or "")
            except ValueError:
                continue
            if end <= start:
                continue
            queries.setdefault(text, {"query": text, "ranges": []})["ranges"].append((start, end))
    return list(queries.values())


def video_queries(metadata: dict) -> list[dict]:
    """Prop and activity queries of one video, each tagged with its source."""
    queries = []
    for prop in props_to_queries(metadata):
        ranges = [(parse_timestamp(s), parse_timestamp(e)) for s, e in prop["ranges"]]
        queries.append({"query": prop["query"].rstrip("."), "ranges": ranges, "source": "prop"})
    for activity in activity_queries(metadata):
        queries.append({**activity, "source": "activity"})
    return queries


def download_shard(eval_dir: Path, shard: int) -> list[tuple[Path, dict]]:
    """
    Save every video of the shard to eval_dir/videos, each with its metadata
    in a .json file of the same name, and return (path, metadata) pairs. A
    shard already saved is not downloaded again, even if the index is rebuilt.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    video_dir = eval_dir / "videos"
    existing = sorted(video_dir.glob(f"finevideo_s{shard:04d}_*.mp4"))
    if existing and all(path.with_suffix(".json").is_file() for path in existing):
        print(f"Using {len(existing)} downloaded videos of shard {shard}")
        return [(path.resolve(), json.loads(path.with_suffix(".json").read_text(encoding="utf-8")))
                for path in existing]

    fs = HfFileSystem()
    names = sorted(fs.glob(f"datasets/{FINEVIDEO_REPO}/data/train-*.parquet"))
    if not 0 <= shard < len(names):
        raise ValueError(f"FineVideo has {len(names)} shards; --shard {shard} is out of range.")
    print(f"Downloading {names[shard].split('/')[-1]} (about 500 MB)...", flush=True)
    table = pq.ParquetFile(fs.open(names[shard])).read(columns=["mp4", "json"])
    video_dir.mkdir(parents=True, exist_ok=True)
    videos = []
    for row, sample in enumerate(table.to_pylist()):
        metadata = sample["json"] if isinstance(sample["json"], dict) else json.loads(sample["json"])
        path = (video_dir / f"finevideo_s{shard:04d}_{row:02d}.mp4").resolve()
        path.write_bytes(sample["mp4"])
        path.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False),
                                             encoding="utf-8")
        videos.append((path, metadata))
    print(f"Saved {len(videos)} videos to {video_dir.resolve()}")
    return videos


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


def _mean(values) -> float:
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def evaluate_shard(eval_dir: Path, videos: list[tuple[Path, dict]], encoder) -> dict:
    """
    Search every generated query across the whole shard and score it against
    its own video's annotated spans.
    """
    index_dir = eval_dir / "index"
    _, records = load_faiss_index(index_dir)
    embeddings = np.load(index_dir / EMBEDDING_FILENAME)
    video_ids = np.array([record["video_id"] for record in records])
    times = np.array([float(record["timestamp_sec"]) for record in records])
    all_videos = sorted(set(video_ids))
    video_index = {video_id: i for i, video_id in enumerate(all_videos)}
    frame_video = np.array([video_index[v] for v in video_ids])

    results = []
    skipped = 0
    total = sum(len(video_queries(metadata)) for _, metadata in videos)
    print(f"Searching {total} generated queries across {len(all_videos)} videos...", flush=True)
    for number, (path, metadata) in enumerate(videos, start=1):
        if number % 5 == 0:
            print(f"  video {number}/{len(videos)}, {len(results)} queries scored", flush=True)
        own = make_video_id(path)
        rows = np.flatnonzero(video_ids == own)
        own_records = [records[i] for i in rows]
        for query in video_queries(metadata):
            relevant_all = (video_ids == own) & np.array([in_ranges(t, query["ranges"]) for t in times])
            if not relevant_all.any():
                skipped += 1
                continue
            relevant = relevant_all[rows]

            #frame scores over the whole shard, as search computes them
            clip = embeddings @ encode_query(encoder, query["query"])
            classes = query_classes(query["query"])
            scores = clip
            if classes:
                scores = combine_scores(clip, yolo_scores(classes, len(records)), YOLO_WEIGHT)

            #rank of the query's own video by its best frame
            best = np.full(len(all_videos), -np.inf)
            np.maximum.at(best, frame_video, scores)
            video_rank = int((best > best[video_index[own]]).sum()) + 1
            best_clip = np.full(len(all_videos), -np.inf)
            np.maximum.at(best_clip, frame_video, clip)
            clip_video_rank = int((best_clip > best_clip[video_index[own]]).sum()) + 1

            #top frames over the whole shard
            order = np.argsort(-scores, kind="stable")
            frame_hits = {k: bool(relevant_all[order[:k]].any()) for k in HIT_AT}

            #search as the app runs it: all cutoffs on, across the whole shard
            hits = search_query(query["query"], index_dir=index_dir, top_k=len(all_videos),
                                encoder=encoder)
            clips = [clip_ for hit in hits if hit["video_id"] == own for clip_ in hit["clips"]]
            own_times = times[rows]
            predicted = np.array([any(c["start_sec"] <= t <= c["end_sec"] for c in clips)
                                  for t in own_times], dtype=bool)
            precision, recall, f1 = precision_recall(predicted, relevant)

            results.append({
                "query": query["query"],
                "source": query["source"],
                "complexity": prompt_complexity(query["query"]),
                "video": path.name,
                "category": f"{metadata.get('content_parent_category')} / "
                            f"{metadata.get('content_fine_category')}",
                "objects": classes,
                "relevant_frames": int(relevant.sum()),
                "num_frames": len(rows),
                "video_rank": video_rank,
                "clip_video_rank": clip_video_rank,
                "own_best_in_span": bool(relevant[int(np.argmax(scores[rows]))]),
                **{f"frame_hit@{k}": hit for k, hit in frame_hits.items()},
                "ap": average_precision(scores[rows], relevant),
                "clip_ap": average_precision(clip[rows], relevant),
                "random_ap": float(relevant.mean()),
                "returned_own": bool(clips),
                "other_videos_returned": sum(hit["video_id"] != own for hit in hits),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "iou": temporal_iou([(c["start_sec"], c["end_sec"]) for c in clips],
                                    relevant_spans(own_records, own_times, relevant)),
            })
    if not results:
        raise RuntimeError("No generated query covers any sampled frame.")
    return {"num_videos": len(all_videos), "num_frames": len(records),
            "skipped_queries": skipped, "queries": results}


def summarize(rows: list[dict], num_videos: int) -> dict:
    """Averages of one group of query results."""
    return {
        "queries": len(rows),
        **{f"video_hit@{k}": _mean(r["video_rank"] <= k for r in rows) for k in HIT_AT},
        "clip_video_hit@1": _mean(r["clip_video_rank"] <= 1 for r in rows),
        "video_mrr": _mean(1 / r["video_rank"] for r in rows),
        **{f"frame_hit@{k}": _mean(r[f"frame_hit@{k}"] for r in rows) for k in HIT_AT},
        "own_best_in_span": _mean(r["own_best_in_span"] for r in rows),
        "map": _mean(r["ap"] for r in rows),
        "clip_map": _mean(r["clip_ap"] for r in rows),
        "random_map": _mean(r["random_ap"] for r in rows),
        "returned_own": _mean(r["returned_own"] for r in rows),
        "other_videos_returned": _mean(r["other_videos_returned"] for r in rows),
        "precision": _mean(r["precision"] for r in rows),
        "recall": _mean(r["recall"] for r in rows),
        "f1": _mean(r["f1"] for r in rows),
        "iou": _mean(r["iou"] for r in rows),
        "random_video_hit@1": 1 / num_videos,
    }


def format_report(results: dict, shard: int) -> str:
    rows = results["queries"]
    n = results["num_videos"]
    groups = [("All queries", rows)]
    groups += [(f"  {label}", [r for r in rows if r["source"] == source])
               for source, label in (("prop", "props"), ("activity", "activities"))]
    groups += [(f"  {level}", [r for r in rows if r["complexity"] == level])
               for level in COMPLEXITY_LEVELS]
    groups += [("  naming a COCO object", [r for r in rows if r["objects"]])]
    lines = [
        f"FineVideo shard {shard}: {n} videos, {results['num_frames']} frames, "
        f"{len(rows)} generated queries ({results['skipped_queries']} skipped: "
        f"no sampled frame in their spans)",
        "Each query is searched across the whole shard; its own video's spans are the ground truth.",
        "",
        "Ranking (labels from FineVideo's annotations)",
        f"{'':26}{'n':>5}  {'video@1':>8}{'video@5':>8}{'MRR':>7}  {'frame@1':>8}{'frame@5':>8}"
        f"  {'best in span':>12}  {'mAP':>6}{'CLIP mAP':>9}",
    ]
    for name, group in groups:
        if not group:
            continue
        s = summarize(group, n)
        lines.append(
            f"{name:26}{s['queries']:5d}  {s['video_hit@1']:8.3f}{s['video_hit@5']:8.3f}"
            f"{s['video_mrr']:7.3f}  {s['frame_hit@1']:8.3f}{s['frame_hit@5']:8.3f}"
            f"  {s['own_best_in_span']:12.3f}  {s['map']:6.3f}{s['clip_map']:9.3f}")
    s = summarize(rows, n)
    lines += [
        f"{'random':26}{'':5}  {s['random_video_hit@1']:8.3f}{'':8}{'':7}  {'':8}{'':8}"
        f"  {'':12}  {s['random_map']:6.3f}",
        f"CLIP alone ranks the own video first for {s['clip_video_hit@1']:.3f} of queries "
        f"(CLIP + YOLO: {s['video_hit@1']:.3f}).",
        "",
        "Search with all cutoffs, across the shard (understated: spans are coarse and incomplete)",
        f"{'':26}{'n':>5}  {'own found':>9}  {'P':>6}{'R':>7}{'F1':>7}{'IoU':>7}  {'other videos':>12}",
    ]
    for name, group in groups:
        if not group:
            continue
        g = summarize(group, n)
        lines.append(
            f"{name:26}{g['queries']:5d}  {g['returned_own']:9.3f}  {g['precision']:6.3f}"
            f"{g['recall']:7.3f}{g['f1']:7.3f}{g['iou']:7.3f}  {g['other_videos_returned']:12.2f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate search on one FineVideo shard with queries from its annotations.",
    )
    parser.add_argument("--shard", type=int, default=DEFAULT_SHARD,
                        help=f"FineVideo shard to use, 33 videos (default: {DEFAULT_SHARD}).")
    parser.add_argument("--eval-dir", type=Path, default=AUTO_EVAL_DIR,
                        help=f"Directory for the videos, index, and results (default: {AUTO_EVAL_DIR}).")
    parser.add_argument("--yolo-model", default=DEFAULT_MODEL,
                        help=f"YOLO weights for object detection (default: {DEFAULT_MODEL}).")
    args = parser.parse_args(argv)
    if args.shard in EXCLUDED_SHARDS:
        print(f"Error: shard {args.shard} holds hand-annotated evaluation videos or reference "
              f"frames ({', '.join(map(str, sorted(EXCLUDED_SHARDS)))} are excluded).",
              file=sys.stderr)
        return 1

    eval_dir = args.eval_dir
    try:
        use_eval_database(eval_dir)
        videos = download_shard(eval_dir, args.shard)
        videos = index_videos(eval_dir, videos, args.yolo_model)

        from src.clip_encoder import CLIPEncoder

        results = evaluate_shard(eval_dir, videos, CachedTextEncoder(CLIPEncoder()))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    results["shard"] = args.shard
    results["summary"] = summarize(results["queries"], results["num_videos"])
    out_dir = eval_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"results_shard{args.shard:04d}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print(format_report(results, args.shard))
    print(f"\nSaved results: {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
