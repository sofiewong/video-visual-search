"""Tests for grouping matching frames into clip time ranges."""

from __future__ import annotations

from dataclasses import asdict

import pytest

from src.clip_grouping import group_matching_frames
from tests.helpers import make_record


def frame(video_id: str, t: float, duration: float = 60.0) -> dict:
    return {
        "video_id": video_id,
        "video_filename": f"{video_id}.mp4",
        "timestamp_sec": t,
        "duration_sec": duration,
    }


def test_rejects_mismatched_scores() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        group_matching_frames([frame("a", 0)], [0.5, 0.5])


def test_no_matches_returns_empty() -> None:
    records = [frame("a", 0), frame("a", 2)]
    assert group_matching_frames(records, [0.1, 0.1]) == []


def test_consecutive_frames_form_one_clip() -> None:
    records = [frame("a", 0), frame("a", 2), frame("a", 4)]
    clips = group_matching_frames(records, [0.3, 0.5, 0.4])
    assert len(clips) == 1
    clip = clips[0]
    assert clip["video_id"] == "a"
    assert clip["video_filename"] == "a.mp4"
    assert clip["start_sec"] == 0.0  # clamped at 0
    assert clip["end_sec"] == pytest.approx(5.0)
    assert clip["score"] == pytest.approx(0.4)
    assert clip["peak_score"] == pytest.approx(0.5)
    assert clip["matched_frames"] == 3


def test_single_missing_frame_does_not_split_clip() -> None:
    records = [frame("a", 0), frame("a", 2), frame("a", 4)]
    clips = group_matching_frames(records, [0.3, 0.1, 0.3])
    assert len(clips) == 1
    assert clips[0]["matched_frames"] == 2


def test_large_gap_splits_clips() -> None:
    records = [frame("a", 0), frame("a", 2), frame("a", 20), frame("a", 22)]
    clips = group_matching_frames(records, [0.3, 0.3, 0.5, 0.5])
    assert len(clips) == 2
    assert [c["start_sec"] for c in clips] == [pytest.approx(19.0), 0.0]


def test_groups_below_min_frames_are_dropped() -> None:
    # a long video (6+ frames) still needs 2 matching frames per clip
    records = [frame("a", t) for t in range(0, 40, 2)]
    scores = [0.9 if t in (0, 20) else 0.1 for t in range(0, 40, 2)]
    assert group_matching_frames(records, scores) == []
    assert len(group_matching_frames(records, scores, min_frames=1)) == 2


def test_short_video_matches_on_one_frame() -> None:
    # 5 frames: too few to require 2 matching frames
    records = [frame("a", t, duration=4.0) for t in (0, 1, 2, 3, 4)]
    clips = group_matching_frames(records, [0.1, 0.1, 0.9, 0.1, 0.1])
    assert len(clips) == 1
    assert clips[0]["matched_frames"] == 1


def test_single_frame_video_can_match() -> None:
    clips = group_matching_frames([frame("a", 0, duration=1.0)], [0.9])
    assert len(clips) == 1


def test_clip_padding_uses_the_videos_own_interval() -> None:
    records = [dict(frame("a", t, duration=4.0), interval_sec=1.0) for t in (0, 1, 2, 3, 4)]
    clips = group_matching_frames(records, [0.1, 0.9, 0.9, 0.1, 0.1])
    # padded by half of 1 s, not half of the default 2 s
    assert clips[0]["start_sec"] == pytest.approx(0.5)
    assert clips[0]["end_sec"] == pytest.approx(2.5)


def test_end_is_clamped_to_duration() -> None:
    records = [frame("a", 8, duration=9.0), frame("a", 10, duration=9.0)]
    clips = group_matching_frames(records, [0.5, 0.5])
    assert clips[0]["end_sec"] == pytest.approx(9.0)


def test_unsorted_input_and_multiple_videos() -> None:
    records = [frame("b", 2), frame("a", 2), frame("b", 0), frame("a", 0)]
    clips = group_matching_frames(records, [0.9, 0.3, 0.8, 0.3])
    assert [c["video_id"] for c in clips] == ["b", "a"]  # sorted by score
    assert clips[0]["start_sec"] == 0.0
    assert clips[0]["matched_frames"] == 2


def test_custom_threshold() -> None:
    records = [frame("a", 0), frame("a", 2)]
    assert group_matching_frames(records, [0.5, 0.5], threshold=0.6) == []


def test_threshold_per_video() -> None:
    records = [asdict(make_record(v, n * 60, timestamp=n * 2.0)) for v in "ab" for n in range(2)]
    clips = group_matching_frames(records, [0.5, 0.5, 0.3, 0.3], threshold={"a": 0.6, "b": 0.2})
    assert [clip["video_id"] for clip in clips] == ["b"]


def test_matches_grow_into_neighbouring_frames_above_the_extension() -> None:
    records = [frame("a", t) for t in range(0, 20, 2)]
    scores = [0.1, 0.32, 0.33, 0.4, 0.4, 0.31, 0.1, 0.35, 0.1, 0.1]
    #frames 3-4 match; 1-2 and 5 join them, the 0.35 frame at 14 s is not next to a match
    [clip] = group_matching_frames(records, scores, threshold=0.38, extend_threshold=0.3)
    assert (clip["start_sec"], clip["end_sec"]) == (pytest.approx(1.0), pytest.approx(11.0))
    assert clip["matched_frames"] == 5
    #without a match nothing grows, and an extension above the threshold adds nothing
    assert group_matching_frames(records, scores, threshold=0.5, extend_threshold=0.3) == []
    assert group_matching_frames(records, scores, threshold=0.38, extend_threshold=0.45)[0][
        "matched_frames"] == 2


def test_extension_stops_at_a_gap_in_time() -> None:
    #frames 4 s and 30 s are next to each other in the list but not in the video
    records = [frame("a", t) for t in (0, 2, 4, 30, 32)]
    [clip] = group_matching_frames(records, [0.4, 0.4, 0.33, 0.33, 0.33],
                                   threshold=0.38, extend_threshold=0.3)
    assert clip["matched_frames"] == 3
    assert clip["end_sec"] == pytest.approx(5.0)


def test_extension_lets_a_single_matching_frame_form_a_clip() -> None:
    records = [frame("a", t) for t in range(0, 20, 2)]
    scores = [0.1] * 10
    scores[4], scores[5] = 0.4, 0.33
    assert group_matching_frames(records, scores, threshold=0.38) == []
    assert len(group_matching_frames(records, scores, threshold=0.38,
                                     extend_threshold={"a": 0.3})) == 1


def test_clips_carry_the_video_duration() -> None:
    records = [frame("a", 0, duration=30.0), frame("a", 2, duration=30.0)]
    assert group_matching_frames(records, [0.5, 0.5])[0]["duration_sec"] == 30.0
