"""Build a FAISS index of CLIP frame embeddings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from src.database import (
    delete_videos,
    get_frame_video_ids,
    get_undetected_videos,
    get_video_frame_records,
    get_video_paths,
    load_unindexed_frame_records,
    mark_video_indexed,
    save_detections,
    save_frame_metadata,
)
from src.object_detector import DEFAULT_MODEL, ObjectDetector, iter_video_frames
from src.video_processor import FrameRecord


INDEX_FILENAME = "frames.faiss"
CONFIG_FILENAME = "index_config.json"
EMBEDDING_FILENAME = "frame_embeddings.npy"


class ImageEncoder(Protocol):
    """Minimal encoder interface used by the index builder."""

    dim: int

    def encode_images(
        self,
        image_paths: list[str] | list[Path],
        batch_size: int = 32,
    ) -> np.ndarray: ...


def _default_encoder() -> ImageEncoder:
    from src.clip_encoder import CLIPEncoder

    return CLIPEncoder()


def _default_detector(model_name: str = DEFAULT_MODEL) -> ObjectDetector:
    from src.object_detector import YOLODetector

    return YOLODetector(model_name)


def save_index(
    index_dir: Path,
    embeddings: np.ndarray,
    records: list[FrameRecord],
    model_name: str = "ViT-B/32",
) -> faiss.Index:
    """
    Write FAISS index, aligned metadata, and embedding matrix.
    index_dir: directory to save the index to
    embeddings: image embeddings
    records: metadata of each frame
    model name: CLIP model
    """
    if embeddings.ndim != 2:
        raise ValueError(f"Embeddings must be 2-D, got shape {embeddings.shape}")
    if embeddings.shape[0] != len(records): 
        raise ValueError(
            f"Embedding count {embeddings.shape[0]} != metadata rows {len(records)}"
        )
    #convert to float
    if embeddings.dtype != np.float32:  
        embeddings = embeddings.astype(np.float32)

    #make output directory
    index_dir.mkdir(parents=True, exist_ok=True)

    index_path = index_dir / INDEX_FILENAME
    embeddings_path = index_dir / EMBEDDING_FILENAME
    config_path = index_dir / CONFIG_FILENAME
    #create index that search using cosine similarity (inner product of L2 norm vectors)
    if index_path.is_file():
        index = faiss.read_index(str(index_path))

        if index.d != embeddings.shape[1]:
            raise ValueError("Embedding dimension does not match existing index.")
        starting_id = index.ntotal

        if not embeddings_path.is_file():
            raise FileNotFoundError(
                f"Existing embeddings file not found: {embeddings_path}"
            )

        old_embeddings = np.load(embeddings_path)
        if old_embeddings.shape[0] != starting_id:
            raise ValueError(
                "Existing embedding count does not match FAISS index size."
            )
        
        # Append new vectors to the existing index.
        index.add(embeddings)

        # Preserve old embeddings and append new ones.
        all_embeddings = np.concatenate(
            [old_embeddings, embeddings],
            axis=0,
        )

    else:
        # First index build.
        starting_id = 0
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        all_embeddings = embeddings

    # Save metadata of frames aligned with their FAISS IDs.
    save_frame_metadata(records, starting_id=starting_id)

    # Save updated index and embeddings.
    faiss.write_index(index, str(index_path))
    np.save(embeddings_path, all_embeddings)

    # Mark each video as indexed after saving the embeddings.
    video_counts = {}

    for record in records:
        video_counts[record.video_id] = (
            video_counts.get(record.video_id, 0) + 1
        )

    for video_id, frame_count in video_counts.items():
        mark_video_indexed(video_id, frame_count)

    config = {
        "model_name": model_name,
        "embedding_dim": int(embeddings.shape[1]),
        "num_vectors": int(embeddings.shape[0]),
        "metric": "inner_product",
        "normalized": True,
    }
    (index_dir / CONFIG_FILENAME).write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )
    return index


def build_index(
    records: list[FrameRecord],
    index_dir: str | Path = "data/index",
    frames_dir: str | Path | None = None,
    batch_size: int = 32,
    encoder: ImageEncoder | None = None,
    delete_frames: bool = True,
    detector: ObjectDetector | None = None,
    detect_objects: bool = True,
    yolo_model: str = DEFAULT_MODEL,
) -> int:
    """
    Encode each frame to a 512-d CLIP vector and store them in FAISS, and
    save the frame's YOLO detections to SQLite.
    records: metadata of each frame to encode
    index_dir: directory to save the index to
    frames_dir: optional frame directory
    batch_size: size of batch to process
    delete_frames: delete frame images after their embeddings are saved
    detector: YOLO detector, the default model if not given
    detect_objects: run YOLO on the frames before they are deleted
    yolo_model: YOLO weights used when no detector is given
    Returns the number of indexed frames.
    """
    
    index_dir = Path(index_dir)
    frames_dir_path = (
        Path(frames_dir)
        if frames_dir is not None
        else None
    )

    #load metadata of frames
    valid_records = []
    paths = []
    skipped = []
    for record in records:
        path = Path(record.frame_path)

        # First try the path as stored in the record.
        if not path.is_file() and frames_dir_path is not None:
            path = frames_dir_path / path.name

        if not path.is_file():
            skipped.append(f"Missing frame: {record.frame_path}")
            continue

        valid_records.append(record)
        paths.append(path)

    for message in skipped:
        print(f"  Skipping {message}")

    if not valid_records:
        raise ValueError(
            "No valid frame images found. Run frame extraction first."
        )

    #encode frames
    encoder = encoder or _default_encoder()
    print(f"Encoding {len(paths)} frames with CLIP (batch_size={batch_size})...")
    embeddings = encoder.encode_images([str(path) for path in paths], batch_size=batch_size)
    if embeddings.shape[0] != len(valid_records):
        raise RuntimeError("Encoder returned a different number of vectors than frames.")

    #get model name
    model_name = getattr(encoder, "model_name", "ViT-B/32")
    dim = int(getattr(encoder, "dim", embeddings.shape[1]))
    if embeddings.shape[1] != dim:
        raise RuntimeError(f"Expected embedding dim {dim}, got {embeddings.shape[1]}")

    #detect objects while the frame images still exist. Saved before the
    #index, so a failure leaves the videos unindexed and the frames on disk.
    if detect_objects:
        detector = detector or _default_detector(yolo_model)
        print(f"Detecting objects in {len(paths)} frames with YOLO ({detector.model_name})...")
        detections = detector.detect_images([str(path) for path in paths], batch_size=batch_size)
        if len(detections) != len(valid_records):
            raise RuntimeError("Detector returned a different number of results than frames.")
        save_detections(valid_records, detections, detector.model_name)
        print(f"Saved {sum(len(d) for d in detections)} detections.")

    #save to index directory
    save_index(index_dir, embeddings, valid_records, model_name=str(model_name))
    print(f"Indexed {len(valid_records)} frames ({embeddings.shape[1]}-d).")
    print(f"Saved FAISS index to {index_dir / INDEX_FILENAME}")

    #delete frame images now that embeddings are saved
    if delete_frames:
        deleted = 0
        for path in paths:
            try:
                path.unlink()
                deleted += 1
            except OSError as exc:
                print(f"  Could not delete {path}: {exc}")
        print(f"Deleted {deleted} frame images.")

    return len(valid_records)


def remove_deleted_videos(index_dir: str | Path = "data/index") -> list[str]:
    """
    Delete embeddings and metadata of videos whose source files no longer exist.
    index_dir: directory containing the FAISS index
    Returns the paths of the removed videos.
    """
    missing = [
        video_id
        for video_id, video_path in get_video_paths().items()
        if video_path and not Path(video_path).is_file()
    ]
    return remove_videos(missing, index_dir)


def remove_videos(video_ids, index_dir: str | Path = "data/index") -> list[str]:
    """
    Delete the embeddings, metadata, and detections of the given videos.
    The source video files are left on disk.
    video_ids: ids of the videos to remove
    index_dir: directory containing the FAISS index
    Returns the paths of the removed videos.
    """
    paths = get_video_paths()
    removed = {video_id: paths[video_id] for video_id in video_ids if video_id in paths}
    if not removed:
        return []

    index_dir = Path(index_dir)
    index_path = index_dir / INDEX_FILENAME
    embeddings_path = index_dir / EMBEDDING_FILENAME
    if index_path.is_file():
        index = faiss.read_index(str(index_path))
        embeddings = np.load(embeddings_path)
        if embeddings.shape[0] != index.ntotal:
            raise ValueError(
                "Existing embedding count does not match FAISS index size."
            )

        #keep vectors of frames whose video still exists
        indexed_video_ids = get_frame_video_ids()[: index.ntotal]
        keep = np.array(
            [video_id not in removed for video_id in indexed_video_ids],
            dtype=bool,
        )
        kept_embeddings = embeddings[keep]

        #rebuild the index from the remaining vectors
        new_index = faiss.IndexFlatIP(index.d)
        new_index.add(kept_embeddings)
        faiss.write_index(new_index, str(index_path))
        np.save(embeddings_path, kept_embeddings)

    #delete metadata and any leftover frame images
    for frame_path in delete_videos(set(removed)):
        Path(frame_path).unlink(missing_ok=True)

    return sorted(removed.values())


def detect_indexed_videos(
    detector: ObjectDetector | None = None,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
) -> int:
    """
    Run YOLO on indexed videos that have no detections from this model yet,
    such as videos indexed before YOLO was added. Their frame images are
    deleted, so the frames are read again from the source video.
    Returns the number of videos detected.
    """
    if detector is not None:
        model_name = detector.model_name
    video_paths = get_video_paths()
    pending = [
        video_id for video_id in get_undetected_videos(Path(model_name).name)
        if Path(video_paths.get(video_id) or "").is_file()
    ]
    if not pending:
        return 0

    detector = detector or _default_detector(model_name)
    detected = 0
    for video_id in pending:
        records = get_video_frame_records(video_id)
        video_path = video_paths[video_id]
        print(f"Detecting objects in {Path(video_path).name} "
              f"({len(records)} frames, {detector.model_name})...")
        by_number = {int(r["frame_number"]): [] for r in records}

        #detect a batch at a time so a long video is never fully in memory
        batch_numbers: list[int] = []
        batch_images: list[np.ndarray] = []

        def flush() -> None:
            for number, found in zip(
                batch_numbers, detector.detect_images(batch_images, batch_size=batch_size)
            ):
                by_number[number] = found
            batch_numbers.clear()
            batch_images.clear()

        try:
            for number, image in iter_video_frames(video_path, list(by_number)):
                batch_numbers.append(number)
                batch_images.append(image)
                if len(batch_images) >= batch_size:
                    flush()
            if batch_images:
                flush()
        except RuntimeError as exc:
            #an unreadable video only loses its detections, not the whole run
            print(f"  Skipped: {exc}")
            continue

        detections = [by_number[int(r["frame_number"])] for r in records]
        save_detections(records, detections, detector.model_name)
        print(f"  Saved {sum(len(d) for d in detections)} detections.")
        detected += 1
    return detected


def load_unindexed_records() -> list[FrameRecord]:
    """Return frame records for extracted videos that are not indexed yet."""
    return [
        FrameRecord(**{
            key: value
            for key, value in item["record"].items()
            if key in FrameRecord.__dataclass_fields__
        })
        for item in load_unindexed_frame_records()
    ]


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Build a FAISS index from extracted frames.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Processed-data directory containing frames/.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("data/index"),
        help="Directory to write frames.faiss and sidecar metadata.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--yolo-model",
        default=DEFAULT_MODEL,
        help=f"YOLO weights for object detection (default: {DEFAULT_MODEL}).",
    )
    args = parser.parse_args(argv)
    try:
        for video_path in remove_deleted_videos(args.index_dir):
            print(f"Removed deleted video: {video_path}")

        detect_indexed_videos(model_name=args.yolo_model, batch_size=args.batch_size)

        records = load_unindexed_records()
        if not records:
            print("All videos are already indexed.")
            return 0

        build_index(
            records=records,
            index_dir=args.index_dir,
            frames_dir=args.output_dir / "frames",
            batch_size=args.batch_size,
            yolo_model=args.yolo_model,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
