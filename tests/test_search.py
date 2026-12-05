"""Tests for FAISS-backed clip search (no CLIP download)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

import src.search as search
from src.index_builder import EMBEDDING_FILENAME, save_index
from src.search import (
    PROMPT_TEMPLATES,
    SCORE_FLOOR,
    _default_encoder,
    encode_query,
    match_thresholds,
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

    #a fixed threshold low enough for both clips
    videos = search_query("x", index_dir=index_dir, top_k=1, encoder=BothEncoder(), threshold=0.5)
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


class BothEncoder(FakeEncoder):
    """Scores the bicycle clip 0.8 and the cat clip 0.6."""

    def encode_text(self, query):
        return (unit(0) * 0.8 + unit(1) * 0.6).reshape(1, -1)


def test_search_query_keeps_frames_near_the_best_one(index_dir: Path) -> None:
    #the cat clip (0.6) is more than MATCH_MARGIN below the best frame (0.8)
    [video] = search_query("x", index_dir=index_dir, encoder=BothEncoder())
    assert [c["start_sec"] for c in video["clips"]] == [0.0]

    #a wider margin keeps it
    [video] = search_query("x", index_dir=index_dir, encoder=BothEncoder(), margin=0.25)
    assert len(video["clips"]) == 2


def test_search_query_floor_drops_weak_videos(index_dir: Path) -> None:
    class WeakEncoder(FakeEncoder):
        def encode_text(self, query):
            score = SCORE_FLOOR - 0.01
            return (unit(0) * score + unit(2) * np.sqrt(1 - score**2)).reshape(1, -1)

    #the best frame is below the floor, so nothing matches
    assert search_query("bicycle", index_dir=index_dir, encoder=WeakEncoder()) == []
    assert search_query("bicycle", index_dir=index_dir, encoder=WeakEncoder(), floor=0.1)


def test_match_thresholds_are_per_video() -> None:
    records = [asdict(make_record("a", 0)), asdict(make_record("a", 60)), asdict(make_record("b", 0))]
    cutoffs = match_thresholds(records, np.array([0.30, 0.20, 0.26]), floor=0.24, margin=0.05,
                               video_margin=0.1)
    assert cutoffs == {"a": pytest.approx(0.25), "b": pytest.approx(0.24)}


def test_extension_thresholds_follow_each_videos_best_frame() -> None:
    records = [asdict(make_record(v, n * 60)) for v in "abc" for n in range(2)]
    scores = np.array([0.40, 0.30, 0.28, 0.20, 0.50, 0.10])
    cutoffs = {"a": 0.36, "b": 0.25, "c": float("inf")}
    extend = search.extension_thresholds(records, scores, cutoffs, floor=0.25, extend_margin=0.06)
    #a: best 0.40 - 0.06; b: held at the floor, never above its cutoff; c matches nothing
    assert extend == {"a": pytest.approx(0.34), "b": pytest.approx(0.25)}


def test_search_query_grows_clips_into_neighbouring_frames(index_dir: Path) -> None:
    class FadingEncoder(FakeEncoder):
        """Scores the bicycle frames 0.8 and the cat frames 0.75."""

        def encode_text(self, query):
            return (unit(0) * 0.8 + unit(1) * 0.75).reshape(1, -1)

    #the cat frames (16 s after the bicycle clip) are within EXTEND_MARGIN of the best frame
    #but not next to a match, so they still need MATCH_MARGIN on their own
    for extend_margin in (0.06, None):
        [video] = search_query("x", index_dir=index_dir, encoder=FadingEncoder(), margin=0.04,
                               extend_margin=extend_margin)
        assert [c["start_sec"] for c in video["clips"]] == [0.0]


def test_match_thresholds_drop_videos_far_below_the_best() -> None:
    records = [asdict(make_record("a", 0)), asdict(make_record("b", 0)), asdict(make_record("c", 0))]
    cutoffs = match_thresholds(records, np.array([0.30, 0.28, 0.26]), floor=0.24, margin=0.05,
                               video_margin=0.03)
    #b is within 0.03 of the best video; c is not, so nothing in it can match
    assert cutoffs["a"] == pytest.approx(0.25)
    assert cutoffs["b"] == pytest.approx(0.24)
    assert cutoffs["c"] == float("inf")


def test_search_query_cutoff_is_per_video(tmp_path: Path) -> None:
    """Each video keeps its own best frames, so a weaker video still returns its clip."""
    records = [
        make_record("ride", 0, timestamp=0.0),
        make_record("ride", 60, timestamp=2.0),
        make_record("park", 0, timestamp=0.0, video_name="park.mp4"),
        make_record("park", 60, timestamp=2.0, video_name="park.mp4"),
    ]
    out = tmp_path / "index"
    save_index(out, np.stack([unit(0), unit(0), unit(1), unit(1)]), records)
    videos = search_query("x", index_dir=out, encoder=BothEncoder(), video_margin=0.25)
    assert [v["video_filename"] for v in videos] == ["ride.mp4", "park.mp4"]

    #by default park (0.6) is too far below ride (0.8) to be returned
    videos = search_query("x", index_dir=out, encoder=BothEncoder())
    assert [v["video_filename"] for v in videos] == ["ride.mp4"]


def test_standing_out_compares_with_reference() -> None:
    records = [asdict(make_record("a", 0)), asdict(make_record("a", 60)), asdict(make_record("b", 0))]
    reference = np.array([0.1, 0.2, 0.3, 0.2, 0.1, 0.3])  #mean 0.2, std about 0.082
    #a's best (0.5) is about 3.7 std above; b's (0.3) about 1.2
    assert search.standing_out(records, np.array([0.5, 0.1, 0.3]), reference, 3.0) == {"a"}
    assert search.standing_out(records, np.array([0.5, 0.1, 0.3]), reference, 1.0) == {"a", "b"}


def test_search_query_drops_videos_that_do_not_stand_out(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    #"x" encodes to e1, so the query scores 1.0 on the cat frames
    assert search_query("x", index_dir=index_dir, encoder=FakeEncoder())

    #reference frames that score the query 0.0 and 0.2: 1.0 stands far out
    reference = np.stack([unit(2), unit(1) * 0.2 + unit(2) * np.sqrt(0.96)])
    monkeypatch.setattr(search, "load_reference_embeddings", lambda *args, **kwargs: reference)
    assert search_query("x", index_dir=index_dir, encoder=FakeEncoder())

    #reference frames that score it 1.0 and 0.98: nothing stands out
    reference = np.stack([unit(1), unit(1) * 0.98 + unit(2) * np.sqrt(1 - 0.98**2)])
    monkeypatch.setattr(search, "load_reference_embeddings", lambda *args, **kwargs: reference)
    assert search_query("x", index_dir=index_dir, encoder=FakeEncoder()) == []
    #the check can be turned off
    assert search_query("x", index_dir=index_dir, encoder=FakeEncoder(), min_stand_out=None)


def test_encode_query_averages_prompt_templates() -> None:
    class RecordingEncoder(FakeEncoder):
        def __init__(self):
            super().__init__()
            self.texts = []

        def encode_text(self, query):
            self.texts.append(query)
            #half the templates map to e0, the rest to e1
            return unit(len(self.texts) % 2).reshape(1, -1)

    encoder = RecordingEncoder()
    vector = encode_query(encoder, "a dog")
    assert encoder.texts == [template.format("a dog") for template in PROMPT_TEMPLATES]
    assert np.linalg.norm(vector) == pytest.approx(1.0)
    assert vector.ndim == 1
    assert vector[0] > 0 and vector[1] > 0


def test_search_query_threshold_override(index_dir: Path) -> None:
    class WeakEncoder(FakeEncoder):
        def encode_text(self, query):
            return (unit(0) * 0.1 + unit(2) * np.sqrt(0.99)).reshape(1, -1)

    #0.1 is below the floor; a fixed threshold replaces the floor and margin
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
