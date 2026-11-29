"""YOLO object detection for indexed frames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol, Sequence, Union

import numpy as np

# Default YOLO weights, downloaded to MODEL_DIR on first use
DEFAULT_MODEL = "yolo11s.pt"
MODEL_DIR = Path("data/models")
# Lowest confidence saved at index time. Search applies its own, higher cutoff,
# so it can be tuned without detecting again.
INDEX_MIN_CONFIDENCE = 0.10

# A frame to detect on: an image path or a BGR image array
ImageSource = Union[str, Path, np.ndarray]


@dataclass(frozen=True)
class Detection:
    """One detected object. Box corners are normalized to 0-1."""

    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class ObjectDetector(Protocol):
    """Minimal detector interface used by the index builder."""

    model_name: str

    def detect_images(
        self,
        images: Sequence[ImageSource],
        batch_size: int = 32,
    ) -> list[list[Detection]]: ...


class YOLODetector:
    """Detect COCO objects with an Ultralytics YOLO model."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        min_confidence: float = INDEX_MIN_CONFIDENCE,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLO

        #keep downloaded weights in data/models instead of the working directory
        weights = Path(model_name)
        if not weights.is_file() and weights.parent == Path("."):
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            weights = MODEL_DIR / weights.name
        self.model = YOLO(str(weights))
        self.model_name = weights.name
        self.min_confidence = min_confidence
        self.device = device

    def detect_images(
        self,
        images: Sequence[ImageSource],
        batch_size: int = 32,
    ) -> list[list[Detection]]:
        """Return the detections of each image, in input order."""
        detections: list[list[Detection]] = []
        for start in range(0, len(images), batch_size):
            batch = [
                image if isinstance(image, np.ndarray) else str(image)
                for image in images[start:start + batch_size]
            ]
            results = self.model.predict(
                batch,
                conf=self.min_confidence,
                device=self.device,
                verbose=False,
            )
            for result in results:
                boxes = result.boxes
                names = result.names
                detections.append([
                    Detection(
                        class_name=names[int(cls)],
                        confidence=float(conf),
                        x1=float(box[0]),
                        y1=float(box[1]),
                        x2=float(box[2]),
                        y2=float(box[3]),
                    )
                    for box, conf, cls in zip(
                        boxes.xyxyn.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
                    )
                ])
        return detections


def iter_video_frames(
    video_path: str | Path,
    frame_numbers: Sequence[int],
) -> Iterator[tuple[int, np.ndarray]]:
    """
    Yield (frame_number, BGR image) for each requested frame, in order.
    Frames are read sequentially, since seeking in H.264 can decode the wrong frame.
    """
    import cv2

    wanted = set(int(n) for n in frame_numbers)
    if not wanted:
        return
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        last = max(wanted)
        frame_idx = 0
        while frame_idx <= last:
            #grab skips decoding frames that are not needed
            if not capture.grab():
                break
            if frame_idx in wanted:
                ok, image = capture.retrieve()
                if ok:
                    yield frame_idx, image
            frame_idx += 1
    finally:
        capture.release()
