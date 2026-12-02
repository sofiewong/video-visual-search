"""
Reference frames for judging whether a search really found its query.

CLIP scores are on a different scale for every query, so a raw score cannot
tell "this video shows the query" from "this is just the closest thing it
has". The reference set is a fixed sample of frames from varied FineVideo
videos that are not in the library or the evaluation set. A video's best
frame for a query is compared with how that query scores on the reference
frames; a real match stands out from them, a prompt the video does not show
does not. Because the set is fixed, the comparison does not depend on what
else is in the library (a library full of dog videos would make every dog
query look ordinary against the library itself).

Build it once (downloads about 1.1 GB, keeps only the embeddings):

    python -m src.reference
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

REFERENCE_DIR = Path("data/reference")
REFERENCE_EMBEDDINGS = REFERENCE_DIR / "reference_embeddings.npy"
REFERENCE_SOURCES = REFERENCE_DIR / "reference_sources.json"
FINEVIDEO_REPO = "HuggingFaceFV/finevideo"
# FineVideo shards to take videos from: 33 videos each, chosen for the widest
# mix of categories, and holding none of the evaluation samples (0, 609,
# 1063, 1735)
DEFAULT_SHARDS = (149, 144)
FRAMES_PER_VIDEO = 10


@lru_cache(maxsize=1)
def load_reference_embeddings(path: str | Path = REFERENCE_EMBEDDINGS) -> np.ndarray | None:
    """The reference frame embeddings, or None when the set has not been built."""
    path = Path(path)
    if not path.is_file():
        return None
    return np.load(path).astype(np.float32)


def even_frames(video_path: Path, count: int) -> list[np.ndarray]:
    """count frames spread evenly over the video, as RGB arrays."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(count):
        # the middle of each of count equal parts, so the first and last
        # frames (often titles or black) are skipped
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / count))
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def build_reference(shards=DEFAULT_SHARDS, frames_per_video: int = FRAMES_PER_VIDEO,
                    out_dir: Path = REFERENCE_DIR) -> np.ndarray:
    """Download the shards, encode frames_per_video frames of each video, save the embeddings."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from PIL import Image

    from src.clip_encoder import CLIPEncoder

    fs = HfFileSystem()
    names = sorted(fs.glob(f"datasets/{FINEVIDEO_REPO}/data/train-*.parquet"))
    encoder = CLIPEncoder()
    work = Path(tempfile.mkdtemp(prefix="reference_"))
    embeddings, sources = [], []
    try:
        for shard in shards:
            print(f"Downloading {names[shard].split('/')[-1]}...", flush=True)
            table = pq.ParquetFile(fs.open(names[shard])).read(columns=["mp4", "json"])
            for row, sample in enumerate(table.to_pylist()):
                meta = sample["json"] if isinstance(sample["json"], dict) else json.loads(sample["json"])
                video_path = work / "video.mp4"
                video_path.write_bytes(sample["mp4"])
                image_paths = []
                for n, frame in enumerate(even_frames(video_path, frames_per_video)):
                    image_path = work / f"frame_{n}.jpg"
                    Image.fromarray(frame).save(image_path, quality=90)
                    image_paths.append(image_path)
                if not image_paths:
                    continue
                embeddings.append(encoder.encode_images(image_paths))
                sources.append({
                    "shard": shard, "row": row, "frames": len(image_paths),
                    "title": meta.get("youtube_title") or meta.get("content_metadata", {}).get("title"),
                    "category": f"{meta.get('content_parent_category')} / {meta.get('content_fine_category')}",
                })
            print(f"  {len(sources)} videos so far", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    stacked = np.concatenate(embeddings).astype(np.float16)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / REFERENCE_EMBEDDINGS.name, stacked)
    (out_dir / REFERENCE_SOURCES.name).write_text(
        json.dumps({"dataset": FINEVIDEO_REPO, "frames_per_video": frames_per_video,
                    "videos": sources}, indent=2, ensure_ascii=False), encoding="utf-8")
    load_reference_embeddings.cache_clear()
    print(f"Saved {len(stacked)} reference frames from {len(sources)} videos to {out_dir}")
    return stacked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the reference frame set from FineVideo.")
    parser.add_argument("--shards", type=int, nargs="+", default=list(DEFAULT_SHARDS),
                        help="FineVideo shards to take videos from (33 videos each).")
    parser.add_argument("--frames-per-video", type=int, default=FRAMES_PER_VIDEO)
    args = parser.parse_args(argv)
    build_reference(args.shards, args.frames_per_video)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
