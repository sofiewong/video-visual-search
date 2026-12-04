"""Tests for the QVHighlights evaluation's label handling (no download)."""

from __future__ import annotations

import pytest

from src.evaluate_qvh import fold_of, in_windows, window_iou, youtube_id


def test_in_windows_uses_half_open_2s_clips() -> None:
    windows = [[36, 60]]
    #frames at 36 ... 58 s start the labelled clips 18 ... 29
    assert in_windows(36.0, windows)
    assert in_windows(58.0, windows)
    assert not in_windows(60.0, windows)
    assert not in_windows(34.0, windows)
    #frame times are rounded to the video's frame rate
    assert in_windows(35.97, windows)
    assert in_windows(10.0, [[0, 4], [10, 12]])


def test_window_iou() -> None:
    assert window_iou((36, 60), (36, 60)) == pytest.approx(1.0)
    assert window_iou((0, 10), (5, 15)) == pytest.approx(5 / 15)
    assert window_iou((0, 2), (4, 6)) == 0.0


def test_youtube_id_keeps_underscores_in_the_id() -> None:
    assert youtube_id("NUsG9BgSes0_210.0_360.0") == "NUsG9BgSes0"
    assert youtube_id("_i9qWLsZToY_660.0_810.0") == "_i9qWLsZToY"


def test_clips_of_one_youtube_video_share_a_fold() -> None:
    assert fold_of("NUsG9BgSes0_210.0_360.0") == fold_of("NUsG9BgSes0_60.0_210.0")
    assert fold_of("NUsG9BgSes0_210.0_360.0") in (0, 1)
