"""Tests for annotation contact sheets."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.contact_sheet import (
    format_time,
    main,
    make_contact_sheets,
    render_pages,
    sampled_frames,
)
from src.video_processor import process_video
from tests.helpers import write_synthetic_video


def test_format_time() -> None:
    assert format_time(0) == "0:00.0"
    assert format_time(112.0) == "1:52.0"
    assert format_time(59.96) == "1:00.0"
    assert format_time(3725.04) == "62:05.0"


def test_sampled_frames_match_indexing(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    write_synthetic_video(video, fps=10.0, frame_count=95, width=64, height=48)
    frames = sampled_frames(video, interval_sec=2.0, width=32)
    _, records = process_video(video, tmp_path / "frames", 2.0)
    assert [round(t, 3) for t, _ in frames] == [round(r.timestamp_sec, 3) for r in records]
    #thumbnails keep the video's shape
    assert frames[0][1].shape == (24, 32, 3)


def test_render_pages_splits_into_pages() -> None:
    frames = [(2.0 * i, np.zeros((24, 32, 3), np.uint8)) for i in range(5)]
    pages = render_pages("clip.mp4", frames, columns=2, rows=2)
    assert len(pages) == 2
    #the last page holds 1 frame in 1 line, so it is shorter
    assert pages[1].shape[0] < pages[0].shape[0]
    assert pages[0].shape[1] == pages[1].shape[1]


def test_make_contact_sheets_writes_images(tmp_path: Path) -> None:
    video = tmp_path / "videos" / "clip.mp4"
    write_synthetic_video(video, fps=10.0, frame_count=95, width=64, height=48)
    saved = make_contact_sheets(video, tmp_path / "sheets", columns=3, rows=1, width=32)
    assert [p.name for p in saved] == ["clip_sheet_01.jpg", "clip_sheet_02.jpg"]
    assert all(cv2.imread(str(p)) is not None for p in saved)


def test_main_defaults_to_sheets_next_to_videos(tmp_path: Path) -> None:
    video = tmp_path / "videos" / "finevideo_00007.mp4"
    write_synthetic_video(video, fps=10.0, frame_count=40)
    assert main(["--skip", "7", "--eval-dir", str(tmp_path)]) == 0
    assert list((tmp_path / "sheets").glob("finevideo_00007_sheet_*.jpg"))


def test_main_reports_missing_video(tmp_path: Path) -> None:
    assert main([str(tmp_path / "missing.mp4")]) == 1
    with pytest.raises(SystemExit):
        main([])
