"""Tests for YOLO detections: storage, indexing, backfill, and fused search (no YOLO download)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.database import (
    delete_videos,
    get_class_confidences,
    get_detected_classes,
    get_undetected_videos,
    mark_video_indexed,
    replace_video_metadata,
    save_detections,
    save_frame_metadata,
)
from src.index_builder import build_index, detect_indexed_videos, save_index
from src.object_detector import Detection, YOLODetector, iter_video_frames
from src.search import (
    combine_scores,
    format_hits,
    frames_with_classes,
    query_classes,
    search_objects,
    search_query,
    yolo_scores,
)
from tests.helpers import FakeDetector, FakeEncoder, make_record, touch_frame, unit, write_synthetic_video


def det(name: str, conf: float) -> Detection:
    return Detection(name, conf, 0.0, 0.0, 1.0, 1.0)


# database

def test_save_detections_and_class_confidences() -> None:
    records = [make_record("v", 0), make_record("v", 60)]
    save_frame_metadata(records)
    save_detections(records, [[det("person", 0.4), det("person", 0.8)], [det("dog", 0.6)]], "m.pt")

    #highest confidence per frame and class, mapped to faiss_id
    assert sorted(get_class_confidences(["person", "dog"])) == [(0, "person", 0.8), (1, "dog", 0.6)]
    assert get_class_confidences(["dog"], min_confidence=0.7) == []
    assert get_class_confidences([]) == []


def test_get_detected_classes_counts_frames() -> None:
    records = [make_record("v", 0), make_record("v", 60), make_record("v", 120)]
    save_frame_metadata(records)
    save_detections(records, [[det("person", 0.8), det("person", 0.7)],
                              [det("person", 0.9), det("dog", 0.5)],
                              [det("dog", 0.1)]], "m.pt")
    #each frame counts once per class, most frequent first
    assert get_detected_classes() == {"person": 2, "dog": 2}
    assert get_detected_classes(min_confidence=0.25) == {"person": 2, "dog": 1}
    assert list(get_detected_classes(min_confidence=0.25)) == ["person", "dog"]


def test_save_detections_replaces_earlier_rows() -> None:
    records = [make_record("v", 0)]
    save_frame_metadata(records)
    save_detections(records, [[det("person", 0.5)]], "m.pt")
    save_detections(records, [[det("person", 0.7)]], "m.pt")
    assert get_class_confidences(["person"]) == [(0, "person", 0.7)]


def test_save_detections_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="Detection lists"):
        save_detections([make_record("v", 0)], [], "m.pt")


def test_undetected_videos_tracks_model() -> None:
    records = [make_record("v", 0)]
    save_frame_metadata(records)
    mark_video_indexed("v", 1)
    assert get_undetected_videos("m.pt") == ["v"]

    save_detections(records, [[]], "m.pt")
    assert get_undetected_videos("m.pt") == []
    #other weights mean the video needs detecting again
    assert get_undetected_videos("other.pt") == ["v"]


def test_delete_videos_removes_detections() -> None:
    a, b = make_record("a", 0), make_record("b", 0)
    save_frame_metadata([a, b])
    save_detections([a, b], [[det("cat", 0.9)], [det("cat", 0.5)]], "m.pt")
    delete_videos({"a"})
    #b was renumbered to faiss_id 0 and keeps its detection
    assert get_class_confidences(["cat"]) == [(0, "cat", 0.5)]


def test_replace_video_metadata_clears_detections() -> None:
    record = make_record("v", 0)
    replace_video_metadata("v", [record])
    save_detections([record], [[det("cat", 0.9)]], "m.pt")
    replace_video_metadata("v", [record])
    assert get_class_confidences(["cat"]) == []


# build_index

def test_build_index_saves_detections(tmp_path: Path) -> None:
    records = [make_record("v", n, frame_path=touch_frame(tmp_path / f"{n}.jpg")) for n in (0, 60)]
    detector = FakeDetector([("truck", 0.7)])
    build_index(records, index_dir=tmp_path / "index", encoder=FakeEncoder(), detector=detector)

    assert len(detector.calls[0]) == 2
    assert sorted(get_class_confidences(["truck"])) == [(0, "truck", 0.7), (1, "truck", 0.7)]
    assert get_undetected_videos("fake-yolo.pt") == []


def test_build_index_can_skip_detection(tmp_path: Path) -> None:
    records = [make_record("v", 0, frame_path=touch_frame(tmp_path / "0.jpg"))]
    detector = FakeDetector()
    build_index(records, index_dir=tmp_path / "index", encoder=FakeEncoder(),
                detector=detector, detect_objects=False)
    assert detector.calls == []


def test_build_index_rejects_wrong_detection_count(tmp_path: Path) -> None:
    class ShortDetector(FakeDetector):
        def detect_images(self, images, batch_size=32):
            return super().detect_images(images)[:-1]

    frame = touch_frame(tmp_path / "0.jpg")
    with pytest.raises(RuntimeError, match="Detector"):
        build_index([make_record("v", 0, frame_path=frame)], index_dir=tmp_path / "index",
                    encoder=FakeEncoder(), detector=ShortDetector())
    #nothing indexed, so the frame stays for a retry
    assert frame.is_file()


# backfill of videos indexed before YOLO

def _index_without_detections(tmp_path: Path, video: Path, numbers: list[int]) -> None:
    records = [make_record("v", n, video_path=video, frame_path=touch_frame(tmp_path / f"{n}.jpg"))
               for n in numbers]
    build_index(records, index_dir=tmp_path / "index", encoder=FakeEncoder(), detect_objects=False)


def test_detect_indexed_videos_reads_frames_from_video(tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    write_synthetic_video(video, frame_count=30)
    _index_without_detections(tmp_path, video, [0, 10, 20])

    detector = FakeDetector([("car", 0.6)])
    assert detect_indexed_videos(detector=detector, batch_size=2) == 1
    #frames arrive as decoded images, in batches of at most batch_size
    assert [len(call) for call in detector.calls] == [2, 1]
    assert all(isinstance(image, np.ndarray) for call in detector.calls for image in call)
    assert len(get_class_confidences(["car"])) == 3

    #already detected with these weights, so nothing to do
    assert detect_indexed_videos(detector=detector) == 0


def test_detect_indexed_videos_skips_unreadable_video(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    video = tmp_path / "broken.mp4"
    video.write_bytes(b"not a video")
    _index_without_detections(tmp_path, video, [0])

    assert detect_indexed_videos(detector=FakeDetector()) == 0
    assert "Skipped" in capsys.readouterr().out


def test_iter_video_frames_yields_requested_frames(tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    write_synthetic_video(video, frame_count=10)
    assert [n for n, _ in iter_video_frames(video, [7, 2])] == [2, 7]
    assert list(iter_video_frames(video, [])) == []


def test_yolo_detector_parses_results(monkeypatch: pytest.MonkeyPatch) -> None:
    class Values(list):
        def tolist(self):
            return list(self)

    result = SimpleNamespace(
        names={0: "person", 7: "truck"},
        boxes=SimpleNamespace(
            xyxyn=Values([[0.1, 0.2, 0.3, 0.4]]), conf=Values([0.9]), cls=Values([7.0])
        ),
    )
    detector = YOLODetector.__new__(YOLODetector)
    detector.model = SimpleNamespace(predict=lambda batch, **kwargs: [result] * len(batch))
    detector.min_confidence = 0.1
    detector.device = None

    found = detector.detect_images(["a.jpg", np.zeros((4, 4, 3), np.uint8), "c.jpg"], batch_size=2)
    assert found == [[Detection("truck", 0.9, 0.1, 0.2, 0.3, 0.4)]] * 3


# query classes and fused scores

@pytest.mark.parametrize(("query", "classes"), [
    ("women", ["person"]),
    ("dump truck driving through a construction site", ["truck"]),
    ("kids riding bikes", ["person", "bicycle"]),
    ("a stop sign near two dogs", ["stop sign", "dog"]),
    ("man in an orange shirt", ["person"]),
    ("a bowl of oranges", ["bowl", "orange"]),
    ("trees", []),
    ("people and more people", ["person"]),
])
def test_query_classes(query: str, classes: list[str]) -> None:
    assert query_classes(query) == classes


def test_yolo_scores_average_over_classes() -> None:
    records = [make_record("v", 0), make_record("v", 60), make_record("v", 120)]
    save_frame_metadata(records)
    save_detections(records, [
        [det("person", 0.8), det("bicycle", 0.6)],
        [det("person", 0.9)],
        [det("person", 0.1)],  #below the confidence cutoff
    ], "m.pt")

    scores = yolo_scores(["person", "bicycle"], 3, min_confidence=0.25)
    np.testing.assert_allclose(scores, [0.7, 0.45, 0.0], rtol=1e-6)
    np.testing.assert_allclose(yolo_scores([], 3), [0, 0, 0])


def test_combine_scores_adds_weighted_yolo() -> None:
    np.testing.assert_allclose(combine_scores(np.array([0.2, 0.3]), np.array([1.0, 0.0]), 0.05),
                               [0.25, 0.3])


@pytest.fixture
def bicycle_index(tmp_path: Path) -> Path:
    """Four frames that all score 1.0 for "bicycle"; YOLO saw a bicycle in the first three."""
    records = [make_record("ride", n * 60, timestamp=n * 2.0) for n in range(4)]
    out = tmp_path / "index"
    save_index(out, np.stack([unit(0)] * 4), records)
    save_detections(records, [[det("bicycle", 0.9)]] * 3 + [[]], "m.pt")
    return out


def test_search_yolo_boost_lifts_frames_over_threshold(bicycle_index: Path) -> None:
    #CLIP alone scores 1.0, just under the threshold
    assert search_query("a bicycle", index_dir=bicycle_index, encoder=FakeEncoder(),
                        threshold=1.01, yolo_weight=0) == []

    hits = search_query("a bicycle", index_dir=bicycle_index, encoder=FakeEncoder(),
                        threshold=1.01, yolo_weight=0.02)
    assert hits[0]["objects"] == ["bicycle"]
    [clip] = hits[0]["clips"]
    #only the frames with a detected bicycle (t=0-4) match
    assert clip["matched_frames"] == 3
    assert clip["score"] == pytest.approx(1.018)
    assert "YOLO objects: bicycle" in format_hits("a bicycle", hits)


def test_frames_with_classes_needs_every_class() -> None:
    records = [make_record("v", 0), make_record("v", 60), make_record("v", 120)]
    save_frame_metadata(records)
    save_detections(records, [[det("person", 0.8), det("dog", 0.6)],
                              [det("person", 0.9)],
                              [det("dog", 0.1)]], "m.pt")
    assert frames_with_classes(["person", "dog"], 3).tolist() == [True, False, False]
    assert frames_with_classes(["dog"], 3).tolist() == [True, False, False]
    assert frames_with_classes([], 3).tolist() == [True, True, True]


def test_search_objects_returns_frames_with_the_object(bicycle_index: Path) -> None:
    #no text query: the three frames where YOLO saw a bicycle, scored by its confidence
    [video] = search_objects(["bicycle"], index_dir=bicycle_index)
    [clip] = video["clips"]
    assert clip["matched_frames"] == 3
    assert clip["score"] == pytest.approx(0.9)
    assert video["objects"] == ["bicycle"]

    #every class must be in the frame
    assert search_objects(["dog"], index_dir=bicycle_index) == []
    assert search_objects(["bicycle", "dog"], index_dir=bicycle_index) == []
    with pytest.raises(ValueError, match="at least one object"):
        search_objects([], index_dir=bicycle_index)


def test_search_without_coco_object_is_clip_only(bicycle_index: Path) -> None:
    #FakeEncoder scores every frame 0.0 for this query; no class, so no boost
    hits = search_query("mountain scenery", index_dir=bicycle_index, encoder=FakeEncoder(),
                        threshold=-0.5)
    assert hits[0]["objects"] == []
    assert hits[0]["clips"][0]["score"] == pytest.approx(0.0)
    assert "YOLO objects" not in format_hits("q", hits)


def test_database_made_before_yolo_gets_detection_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    import src.database as database

    #a metadata.db from before YOLO only has the frames tables
    old_db = tmp_path / "old.db"
    with sqlite3.connect(old_db) as conn:
        conn.execute("""
            CREATE TABLE frames (
                faiss_id INTEGER PRIMARY KEY, frame_id TEXT NOT NULL,
                video_id TEXT NOT NULL, frame_path TEXT NOT NULL,
                timestamp_sec REAL NOT NULL, frame_number INTEGER NOT NULL,
                metadata_json TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE indexed_videos (
                video_id TEXT PRIMARY KEY, indexed_at TEXT NOT NULL, frame_count INTEGER NOT NULL
            )
        """)
    monkeypatch.setattr(database, "DB_PATH", old_db)

    assert get_class_confidences(["person"]) == []
    assert get_undetected_videos("m.pt") == []
