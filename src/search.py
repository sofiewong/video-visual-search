"""Natural-language search over indexed video frames."""

from __future__ import annotations
from src.clip_grouping import group_matching_frames

import json
import re
from pathlib import Path
from typing import Any, Protocol

import faiss
import numpy as np

from src.index_builder import INDEX_FILENAME
from src.database import get_all_frame_metadata, get_class_confidences

# A frame matches a query when its score is within MATCH_MARGIN of the best
# frame of its video, and at least SCORE_FLOOR. CLIP scores sit on a
# different scale for every query, so a cutoff relative to the best frame
# fits each query; the floor keeps a video that does not show the query at
# all from returning its least-bad frames. Tuned together with YOLO_WEIGHT
# for the best macro F1 over the four evaluation videos
# (`python -m src.evaluate --skip 0 1063 609 1735`; run it to retune).
SCORE_FLOOR = 0.24
MATCH_MARGIN = 0.045
# A video is only returned when its best frame is within VIDEO_MARGIN of the
# best frame across all videos. With many videos indexed, some clear the
# floor by chance; this drops them whenever another video matches clearly
# better, while a query no video matches well still returns its best videos.
# The evaluation scores each query on its own video, so it turns this off.
VIDEO_MARGIN = 0.02

# Templates the query is placed in before CLIP encodes it. Their averaged
# embedding matches frames better than the bare query, since CLIP was
# trained on captions rather than keywords. The last three describe how
# frames of real videos often look.
PROMPT_TEMPLATES = (
    "a photo of {}.",
    "a video frame of {}.",
    "a blurry photo of {}.",
    "a first-person photo of {}.",
    "a low resolution photo of {}.",
)

# Prompt complexity levels, used to break down evaluation results.
# Most content words a prompt can have and still count as each level
SIMPLE_MAX_WORDS = 2
MODERATE_MAX_WORDS = 4

COMPLEXITY_LEVELS = ("simple", "moderate", "complex")

# Words that add no visual detail, so they do not count toward complexity
STOPWORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "with", "and", "or", "for",
    "from", "by", "through", "into", "onto", "over", "under", "near", "is", "are",
    "was", "were", "be", "being", "its", "it", "this", "that", "some", "while",
})


# Weight of the YOLO score added to each frame's CLIP score when the query
# names a COCO object: final = clip + YOLO_WEIGHT * yolo. CLIP scores span
# about 0.15-0.35, so a small weight nudges frames that contain the object
# into the match margin without swamping CLIP. Tuned together with
# SCORE_FLOOR and MATCH_MARGIN for the best macro F1 over the four evaluation videos.
YOLO_WEIGHT = 0.03
# Share of YOLO_WEIGHT used for each prompt complexity level. A complex
# query describes more than the objects YOLO detects (actions, places,
# relations), so a frame that only contains the object should get less of
# a boost.
YOLO_WEIGHT_SCALE = {"simple": 1.0, "moderate": 1.0, "complex": 0.5}
# Lowest YOLO confidence that counts as the object being in a frame
YOLO_MIN_CONFIDENCE = 0.25

# Query words that name each COCO class YOLO detects. Classes not listed are
# matched by their own name and its plural. "orange" only matches as
# "oranges", since in a query it is far more often a color.
CLASS_SYNONYMS: dict[str, set[str]] = {
    "person": {
        "person", "persons", "people", "man", "men", "woman", "women", "boy", "boys",
        "girl", "girls", "child", "children", "kid", "kids", "worker", "workers",
        "pedestrian", "pedestrians", "guy", "guys", "lady", "ladies", "player",
        "players", "student", "students", "someone",
    },
    "bicycle": {"bicycle", "bicycles", "bike", "bikes", "cyclist", "cyclists"},
    "car": {"car", "cars", "sedan", "taxi"},
    "motorcycle": {"motorcycle", "motorcycles", "motorbike", "motorbikes", "scooter"},
    "airplane": {"airplane", "airplanes", "plane", "planes", "aircraft", "jet"},
    "bus": {"bus", "buses"},
    "train": {"train", "trains"},
    "truck": {"truck", "trucks", "lorry", "pickup"},
    "boat": {"boat", "boats", "ship", "ships"},
    "orange": {"oranges"},
    "couch": {"couch", "couches", "sofa", "sofas"},
    "tv": {"tv", "television", "monitor"},
    "laptop": {"laptop", "laptops"},
    "knife": {"knife", "knives"},
    "wine glass": {"wine glass", "wine glasses", "wineglass"},
    "cell phone": {"phone", "phones", "smartphone", "cellphone"},
    "dining table": {"table", "tables"},
    "potted plant": {"plant", "plants"},
    "sports ball": {"ball", "balls"},
}
COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)


def _phrase_to_class() -> dict[str, str]:
    """Map each query word or phrase to the COCO class it names."""
    mapping: dict[str, str] = {}
    for name in COCO_CLASSES:
        if name in CLASS_SYNONYMS:
            continue
        mapping[name] = name
        #names such as "skis" and "scissors" are already plural
        if not name.endswith("s"):
            mapping[name + ("es" if name.endswith(("sh", "ch")) else "s")] = name
    for name, words in CLASS_SYNONYMS.items():
        for word in words:
            mapping[word] = name
    return mapping


PHRASE_TO_CLASS = _phrase_to_class()


class TextEncoder(Protocol):
    def encode_text(self, query: str) -> np.ndarray: ...


def _default_encoder() -> TextEncoder:
    from src.clip_encoder import CLIPEncoder

    return CLIPEncoder()


def load_faiss_index(index_dir: Path) -> tuple[faiss.Index, list[dict[str, Any]]]:
    """
    Load the FAISS index and the metadata list aligned by vector id.
    Return FAISS index and list of metadata dictionaries
    """
    index_path = index_dir / INDEX_FILENAME
    #meta_path = index_dir / METADATA_FILENAME
    if not index_path.is_file():
        raise FileNotFoundError(
            f"FAISS index not found: {index_path}. Run: python -m src.main index"
        )
    # if not meta_path.is_file():
    #     raise FileNotFoundError(f"Index metadata not found: {meta_path}")
    #get faiss index matched and metadata

    index = faiss.read_index(str(index_path))
    #records = json.loads(meta_path.read_text(encoding="utf-8"))
    records = get_all_frame_metadata()
    if index.ntotal != len(records):
        raise RuntimeError(
            f"Index/metadata mismatch: {index.ntotal} vectors vs {len(records)} rows"
        )
    return index, records


def content_words(query: str) -> list[str]:
    """Words in the query that describe something visible (stopwords removed)."""
    return [w for w in re.findall(r"[a-z0-9']+", query.lower()) if w not in STOPWORDS]


def prompt_complexity(query: str) -> str:
    """Classify a query as "simple", "moderate", or "complex" by its content words."""
    count = len(content_words(query))
    if count <= SIMPLE_MAX_WORDS:
        return "simple"
    if count <= MODERATE_MAX_WORDS:
        return "moderate"
    return "complex"


def query_yolo_weight(query: str, base: float = YOLO_WEIGHT) -> float:
    """YOLO weight for this query: base scaled down for complex queries (YOLO_WEIGHT_SCALE)."""
    return base * YOLO_WEIGHT_SCALE[prompt_complexity(query)]


def encode_query(encoder: "TextEncoder", query: str) -> np.ndarray:
    """
    CLIP embedding of the query: the normalized mean of its embeddings in
    every PROMPT_TEMPLATES template. Returns a 1-D float32 vector.
    """
    vectors = []
    for template in PROMPT_TEMPLATES:
        vector = np.asarray(encoder.encode_text(template.format(query)), dtype=np.float32)
        vectors.append(vector.reshape(-1))
    mean = np.mean(vectors, axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm > 0 else mean


def match_thresholds(
    records: list[dict],
    scores: np.ndarray,
    floor: float = SCORE_FLOOR,
    margin: float = MATCH_MARGIN,
    video_margin: float = VIDEO_MARGIN,
) -> dict[str, float]:
    """
    Cutoff of each video: within margin of its best frame score, and never
    below floor. A video whose best frame is more than video_margin below
    the best frame of any video gets an infinite cutoff, so nothing in it
    matches.
    """
    best: dict[str, float] = {}
    for record, score in zip(records, scores):
        video_id = record["video_id"]
        best[video_id] = max(best.get(video_id, float("-inf")), float(score))
    overall = max(best.values(), default=float("-inf"))
    return {
        video_id: max(floor, top - margin) if top >= overall - video_margin else float("inf")
        for video_id, top in best.items()
    }


def query_classes(query: str) -> list[str]:
    """
    COCO classes named in the query, in order of appearance. Two-word
    phrases such as "stop sign" are matched before single words.
    """
    words = re.findall(r"[a-z0-9']+", query.lower())
    classes: list[str] = []
    i = 0
    while i < len(words):
        pair = " ".join(words[i:i + 2])
        if i + 1 < len(words) and pair in PHRASE_TO_CLASS:
            name, i = PHRASE_TO_CLASS[pair], i + 2
        elif words[i] in PHRASE_TO_CLASS:
            name, i = PHRASE_TO_CLASS[words[i]], i + 1
        else:
            i += 1
            continue
        if name not in classes:
            classes.append(name)
    return classes


def yolo_scores(
    classes: list[str],
    num_frames: int,
    min_confidence: float = YOLO_MIN_CONFIDENCE,
) -> np.ndarray:
    """
    Per-frame YOLO score in FAISS vector order: the mean over the classes of
    the highest confidence of that class in the frame (0 when absent), so
    frames with every named object score highest.
    """
    scores = np.zeros(num_frames, dtype=np.float32)
    if not classes:
        return scores
    for faiss_id, _, confidence in get_class_confidences(classes, min_confidence):
        if faiss_id < num_frames:
            scores[faiss_id] += confidence
    return scores / len(classes)


def combine_scores(clip_scores: np.ndarray, object_scores: np.ndarray, weight: float) -> np.ndarray:
    """Add the weighted YOLO score to each frame's CLIP score."""
    return clip_scores + weight * object_scores


def find_clips(
    records: list[dict],
    scores: np.ndarray,
    threshold: float | dict[str, float],
) -> list[dict]:
    """Group frames scoring at least threshold (one value, or one per video) into clips."""
    return group_matching_frames(
        records=records,
        scores=scores,
        threshold=threshold,
        sample_interval_sec=2.0,
        merge_gap_sec=2.0,
        min_frames=2,
    )


def search_query(
    query: str,
    index_dir: str | Path = "data/index",
    top_k: int = 5,
    encoder: TextEncoder | None = None,
    threshold: float | None = None,
    yolo_weight: float | None = None,
    floor: float = SCORE_FLOOR,
    margin: float = MATCH_MARGIN,
    video_margin: float = VIDEO_MARGIN,
) -> list[dict]:
    """
    Encode query with CLIP and return the top matching videos.

    Each result holds every matched clip in that video, and videos are
    ranked by their best clip score. A frame matches when its score is
    within margin of the best frame of its video and at least floor, and
    only videos whose best frame is within video_margin of the best frame
    overall are kept; a threshold, if given, replaces all of that with one
    fixed cutoff. When the query names COCO objects, each frame's score is
    its CLIP similarity plus yolo_weight times its YOLO score. yolo_weight
    defaults to YOLO_WEIGHT scaled by the query's complexity
    (query_yolo_weight); 0 is CLIP only.
    """
    if not query or not query.strip():
        raise ValueError("Query text must be non-empty.")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    #load FAISS index and metadata from index_dir
    index_dir = Path(index_dir)
    index, records = load_faiss_index(index_dir)
    encoder = encoder or _default_encoder()
    #convert query to CLIP embedding, averaged over the prompt templates
    text_vector = encode_query(encoder, query.strip()).reshape(1, -1)
    if text_vector.shape[1] != index.d:
        raise RuntimeError(
            f"Query dim {text_vector.shape[1]} does not match index dim {index.d}"
        )

    # Load embeddings for every indexed frame.
    embeddings_path = index_dir / "frame_embeddings.npy"
    if not embeddings_path.is_file():
        raise FileNotFoundError(
            f"Missing {embeddings_path}. "
            "Save the frame embeddings when building the index."
        )
    #load embeddings to numpy
    embeddings = np.load(embeddings_path)
    if embeddings.shape[0] != len(records):
        raise RuntimeError(
            "The number of frame embeddings does not match metadata."
        )

    if embeddings.shape[1] != index.d:
        raise RuntimeError(
            "The saved embedding dimensions do not match the FAISS index."
        )
    # Compute cosine similarity against every frame (inner product since embeddings are L2 normalized)
    scores = embeddings @ text_vector[0]

    #boost frames where YOLO found the objects the query names
    if yolo_weight is None:
        yolo_weight = query_yolo_weight(query)
    classes = query_classes(query)
    if classes and yolo_weight:
        scores = combine_scores(scores, yolo_scores(classes, len(records)), yolo_weight)

    #each video keeps the frames close to its best one
    cutoff = threshold if threshold is not None else match_thresholds(
        records, scores, floor, margin, video_margin)

    # Group high-scoring frames into time ranges
    clips = find_clips(records, scores, cutoff)

    videos = group_clips_by_video(clips)[:top_k]
    for video in videos:
        video["objects"] = classes if yolo_weight else []
    return videos


def group_clips_by_video(clips: list[dict]) -> list[dict]:
    """Group clips by video, ranked by each video's best clip score."""
    videos: dict[Any, dict] = {}
    for clip in clips:
        video = videos.setdefault(clip["video_id"], {
            "video_id": clip["video_id"],
            "video_filename": clip["video_filename"],
            "video_path": clip.get("video_path"),
            "score": clip["score"],
            "clips": [],
        })
        video["score"] = max(video["score"], clip["score"])
        video["clips"].append(clip)

    #show clips within a video in chronological order
    for video in videos.values():
        video["clips"].sort(key=lambda clip: clip["start_sec"])

    return sorted(videos.values(), key=lambda video: video["score"], reverse=True)


def format_hits(query: str, hits: list[dict]) -> str:
    """print search results for the CLI"""
    if not hits:
        return f'No matches for "{query}".'
    lines = [f'Top {len(hits)} videos for "{query}":', ""]
    for rank, video in enumerate(hits, start=1):
        clips = video["clips"]
        lines.append(
            f"{rank}. {video['video_filename']}  "
            f"score={video['score']:.4f}  clips={len(clips)}"
        )

        if video.get("video_path"):
            lines.append(f"   Video: {video['video_path']}")
        if video.get("objects"):
            lines.append(f"   YOLO objects: {', '.join(video['objects'])}")

        for clip in clips:
            start = clip["start_sec"]
            end = clip["end_sec"]
            lines.append(
                f"   - clip={format_timestamp(start)}–{format_timestamp(end)}  "
                f"score={clip['score']:.4f}  "
                f"duration={end - start:.2f}s  "
                f"matching frames={clip['matched_frames']}"
            )

    return "\n".join(lines)

def format_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS."""
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60

    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Search indexed frames with a natural-language query.",
    )
    parser.add_argument(
        "--query",
        "-q",
        default=None,
        help='Search text, e.g. "a person riding a bicycle".',
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("data/index"),
        help="Directory containing frames.faiss (default: data/index).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of matching videos to return (default: 5).",
    )
    args = parser.parse_args(argv)
    query = args.query if args.query is not None else input("Enter a search query: ")
    try:
        hits = search_query(query, index_dir=args.index_dir, top_k=args.top_k)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(format_hits(query.strip(), hits))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
