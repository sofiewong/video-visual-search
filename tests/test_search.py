"""Tests for FAISS-backed clip search (no CLIP download)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import src.search as search
from src.index_builder import EMBEDDING_FILENAME, save_index
from src.search import (
    COMPLEXITY_THRESHOLDS,
    _default_encoder,
    get_similarity_threshold,
    prompt_complexity,
    format_hits,
    format_timestamp,
    group_clips_by_video,
    load_faiss_index,
    main,
    search_query,
)
from src.database import save_frame_metadata
from tests.helpers import FakeEncoder, make_record, unit


@pytest.fixture
def index_dir(tmp_path: Path) -> Path:
    """Index with a bicycle clip (t=0-4, e0) and a cat clip (t=20-22, e1)."""
    records = [
        make_record("ride", 0, timestamp=0.0),
        make_record("ride", 60, timestamp=2.0),
        make_record("ride", 120, timestamp=4.0),
        make_record("ride", 600, timestamp=20.0),
        make_record("ride", 660, timestamp=22.0),
    ]
    embeddings = np.stack([unit(0), unit(0), unit(0), unit(1), unit(1)])
    out = tmp_path / "index"
    save_index(out, embeddings, records)
    return out


def test_default_encoder_constructs_clip_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.clip_encoder as clip_encoder

    monkeypatch.setattr(clip_encoder, "CLIPEncoder", FakeEncoder)
    assert isinstance(_default_encoder(), FakeEncoder)


# load_faiss_index

def test_load_faiss_index(index_dir: Path) -> None:
    index, records = load_faiss_index(index_dir)
    assert index.ntotal == 5
    assert len(records) == 5


def test_load_faiss_index_requires_index(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="FAISS"):
        load_faiss_index(tmp_path)


def test_load_faiss_index_detects_metadata_mismatch(index_dir: Path) -> None:
    save_frame_metadata([make_record("ride", 0)])
    with pytest.raises(RuntimeError, match="mismatch"):
        load_faiss_index(index_dir)


# helpers

def test_format_timestamp() -> None:
    assert format_timestamp(0) == "00:00:00"
    assert format_timestamp(65.9) == "00:01:05"
    assert format_timestamp(3725) == "01:02:05"


def test_format_hits_empty() -> None:
    assert format_hits("cat", []) == 'No matches for "cat".'


def test_format_hits_renders_videos_with_clips() -> None:
    videos = [
        {"video_filename": "ride.mp4", "score": 0.5, "video_path": "/videos/ride.mp4", "clips": [
            {"start_sec": 0.0, "end_sec": 5.0, "score": 0.5, "matched_frames": 3},
            {"start_sec": 61.0, "end_sec": 63.0, "score": 0.25, "matched_frames": 2},
        ]},
        {"video_filename": "b.mp4", "score": 0.3, "clips": [
            {"start_sec": 10.0, "end_sec": 12.0, "score": 0.3, "matched_frames": 2},
        ]},
    ]
    text = format_hits("bicycle", videos)
    assert 'Top 2 videos for "bicycle":' in text
    assert "1. ride.mp4  score=0.5000  clips=2" in text
    assert "Video: /videos/ride.mp4" in text
    assert "- clip=00:00:00–00:00:05  score=0.5000  duration=5.00s  matching frames=3" in text
    assert "- clip=00:01:01–00:01:03  score=0.2500" in text
    assert "2. b.mp4  score=0.3000  clips=1" in text
    assert text.count("Video:") == 1


def test_group_clips_by_video_ranks_by_best_clip() -> None:
    clips = [
        {"video_id": "a", "video_filename": "a.mp4", "start_sec": 30.0, "score": 0.9},
        {"video_id": "b", "video_filename": "b.mp4", "start_sec": 0.0, "score": 0.7},
        {"video_id": "a", "video_filename": "a.mp4", "start_sec": 10.0, "score": 0.3},
    ]
    videos = group_clips_by_video(clips)
    assert [v["video_id"] for v in videos] == ["a", "b"]
    assert videos[0]["score"] == pytest.approx(0.9)
    assert [c["start_sec"] for c in videos[0]["clips"]] == [10.0, 30.0]


# search_query

def test_search_query_returns_matching_video(index_dir: Path) -> None:
    videos = search_query("a person riding a bicycle", index_dir=index_dir, encoder=FakeEncoder())
    assert len(videos) == 1
    video = videos[0]
    assert video["video_filename"] == "ride.mp4"
    assert video["score"] == pytest.approx(1.0)
    assert len(video["clips"]) == 1
    clip = video["clips"][0]
    assert clip["start_sec"] == 0.0
    assert clip["end_sec"] == pytest.approx(5.0)
    assert clip["matched_frames"] == 3
    assert clip["score"] == pytest.approx(1.0)


def test_search_query_returns_all_clips_in_video(index_dir: Path) -> None:
    class BothEncoder(FakeEncoder):
        def encode_text(self, query):
            return (unit(0) * 0.8 + unit(1) * 0.6).reshape(1, -1)

    videos = search_query("x", index_dir=index_dir, top_k=1, encoder=BothEncoder())
    assert len(videos) == 1
    assert videos[0]["score"] == pytest.approx(0.8)
    assert [c["start_sec"] for c in videos[0]["clips"]] == [0.0, pytest.approx(19.0)]


def test_search_query_respects_top_k(tmp_path: Path) -> None:
    records = [
        make_record("ride", 0, timestamp=0.0),
        make_record("ride", 60, timestamp=2.0),
        make_record("park", 0, timestamp=0.0, video_name="park.mp4"),
        make_record("park", 60, timestamp=2.0, video_name="park.mp4"),
    ]
    embeddings = np.stack([unit(0), unit(0), unit(1), unit(1)])
    out = tmp_path / "index"
    save_index(out, embeddings, records)

    class BothEncoder(FakeEncoder):
        def encode_text(self, query):
            return (unit(0) * 0.6 + unit(1) * 0.8).reshape(1, -1)

    videos = search_query("x", index_dir=out, top_k=1, encoder=BothEncoder())
    assert len(videos) == 1
    assert videos[0]["video_filename"] == "park.mp4"


def test_search_query_accepts_1d_text_vector(index_dir: Path) -> None:
    class FlatEncoder(FakeEncoder):
        def encode_text(self, query):
            return unit(1)

    videos = search_query("cat", index_dir=index_dir, encoder=FlatEncoder())
    assert videos[0]["clips"][0]["start_sec"] == pytest.approx(19.0)


def test_search_query_uses_default_encoder(index_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search, "_default_encoder", FakeEncoder)
    assert search_query("bicycle", index_dir=index_dir)


@pytest.mark.parametrize("query", ["", "   "])
def test_search_query_rejects_empty_query(index_dir: Path, query: str) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        search_query(query, index_dir=index_dir, encoder=FakeEncoder())


def test_search_query_rejects_bad_top_k(index_dir: Path) -> None:
    with pytest.raises(ValueError, match="top_k"):
        search_query("cat", index_dir=index_dir, top_k=0, encoder=FakeEncoder())


def test_search_query_requires_built_index(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="FAISS"):
        search_query("a cat", index_dir=tmp_path, encoder=FakeEncoder())


def test_search_query_rejects_query_dim_mismatch(index_dir: Path) -> None:
    class SmallEncoder(FakeEncoder):
        def encode_text(self, query):
            return np.ones((1, 8), dtype=np.float32)

    with pytest.raises(RuntimeError, match="Query dim"):
        search_query("cat", index_dir=index_dir, encoder=SmallEncoder())


@pytest.mark.parametrize("query, level", [
    ("trees", "simple"),
    ("a construction site", "simple"),
    ("man in a black jacket", "moderate"),
    ("woman putting on a hard hat", "moderate"),
    ("dump truck driving through a construction site", "complex"),
])
def test_prompt_complexity(query: str, level: str) -> None:
    assert prompt_complexity(query) == level


def test_get_similarity_threshold_rises_with_complexity() -> None:
    simple = get_similarity_threshold("trees")
    moderate = get_similarity_threshold("red safety helmet")
    complex_ = get_similarity_threshold("man with a beard wearing an orange polo shirt")
    assert simple == COMPLEXITY_THRESHOLDS["simple"]
    assert complex_ == COMPLEXITY_THRESHOLDS["complex"]
    assert simple < moderate < complex_


def test_search_query_uses_threshold_for_prompt_complexity(index_dir: Path) -> None:
    """A score between the simple and complex thresholds matches only the simple prompt."""
    middle = (COMPLEXITY_THRESHOLDS["simple"] + COMPLEXITY_THRESHOLDS["complex"]) / 2

    class MiddleEncoder(FakeEncoder):
        def encode_text(self, query):
            return (unit(0) * middle + unit(2) * np.sqrt(1 - middle**2)).reshape(1, -1)

    encoder = MiddleEncoder()
    assert search_query("bicycle", index_dir=index_dir, encoder=encoder)
    assert not search_query(
        "a person in a red helmet riding a bicycle", index_dir=index_dir, encoder=encoder
    )


def test_search_query_threshold_override(index_dir: Path) -> None:
    class WeakEncoder(FakeEncoder):
        def encode_text(self, query):
            return (unit(0) * 0.1 + unit(2) * np.sqrt(0.99)).reshape(1, -1)

    assert not search_query("bicycle", index_dir=index_dir, encoder=WeakEncoder())
    assert search_query("bicycle", index_dir=index_dir, encoder=WeakEncoder(), threshold=0.05)


def test_search_query_requires_embeddings_file(index_dir: Path) -> None:
    (index_dir / EMBEDDING_FILENAME).unlink()
    with pytest.raises(FileNotFoundError, match="frame_embeddings"):
        search_query("cat", index_dir=index_dir, encoder=FakeEncoder())


def test_search_query_detects_embedding_count_mismatch(index_dir: Path) -> None:
    np.save(index_dir / EMBEDDING_FILENAME, np.zeros((2, 512), dtype=np.float32))
    with pytest.raises(RuntimeError, match="does not match metadata"):
        search_query("cat", index_dir=index_dir, encoder=FakeEncoder())


def test_search_query_detects_embedding_dim_mismatch(index_dir: Path) -> None:
    np.save(index_dir / EMBEDDING_FILENAME, np.zeros((5, 8), dtype=np.float32))
    with pytest.raises(RuntimeError, match="dimensions"):
        search_query("cat", index_dir=index_dir, encoder=FakeEncoder())


# main

def test_main_prints_results(index_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(search, "_default_encoder", FakeEncoder)
    assert main(["-q", "bicycle", "--index-dir", str(index_dir)]) == 0
    assert "ride.mp4" in capsys.readouterr().out


def test_main_prompts_for_query(index_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(search, "_default_encoder", FakeEncoder)
    monkeypatch.setattr("builtins.input", lambda prompt: "  bicycle  ")
    assert main(["--index-dir", str(index_dir)]) == 0
    assert 'videos for "bicycle"' in capsys.readouterr().out


def test_main_reports_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["-q", "cat", "--index-dir", str(tmp_path)]) == 1
    assert "Error:" in capsys.readouterr().err
