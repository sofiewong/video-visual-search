"""
Contact sheets for hand annotation: every frame the evaluation samples from a
video, in a grid of timestamped thumbnails, so time ranges can be written
from the sheet instead of scrubbing through the video.

The frames are exactly the ones indexing samples (the same frame numbers),
so a range is right when it covers the right thumbnails. Write a range from
the first to the last thumbnail that shows the query, padded by half a
second on both sides, as in the existing queries files: thumbnails 1:52.0
to 2:00.0 give ["00:01:51.500", "00:02:00.500"].

    python -m src.contact_sheet --skip 3305 3312 --eval-dir data/eval_holdout
    python -m src.contact_sheet path/to/video.mp4

Sheets are saved to <eval dir>/sheets/ (for --skip) or next to the video's
folder, one image per page.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from src.video_processor import (
    MIN_SAMPLES_PER_VIDEO,
    VideoProcessingError,
    frame_number_to_timestamp,
    sample_frame_indices,
    validate_video,
)

# Same sampling interval as the evaluation (SAMPLE_INTERVAL_SEC in src/evaluate.py)
DEFAULT_INTERVAL_SEC = 2.0
DEFAULT_COLUMNS = 6
DEFAULT_ROWS = 8
DEFAULT_THUMB_WIDTH = 256
_LABEL_HEIGHT = 22
_HEADER_HEIGHT = 30
_GAP = 4


def format_time(seconds: float) -> str:
    """Seconds as m:ss.s, the label under each thumbnail."""
    #round first, so 59.96 s reads 1:00.0 rather than 0:60.0
    tenths = round(seconds * 10)
    minutes, rest = divmod(tenths, 600)
    return f"{minutes}:{rest / 10:04.1f}"


def sampled_frames(path: Path, interval_sec: float = DEFAULT_INTERVAL_SEC,
                   width: int = DEFAULT_THUMB_WIDTH) -> list[tuple[float, np.ndarray]]:
    """(timestamp, thumbnail) of every frame indexing samples, in order."""
    video = validate_video(path)
    wanted = set(sample_frame_indices(video.fps, video.frame_count, interval_sec,
                                      MIN_SAMPLES_PER_VIDEO))
    height = round(video.height * width / video.width)
    frames = []
    capture = cv2.VideoCapture(str(path))
    try:
        index = 0
        while wanted:
            ok, image = capture.read()
            if not ok:
                break
            if index in wanted:
                wanted.remove(index)
                frames.append((frame_number_to_timestamp(index, video.fps),
                               cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)))
            index += 1
    finally:
        capture.release()
    if not frames:
        raise VideoProcessingError(f"No frames could be read from video: {path}")
    return frames


def _tile(timestamp: float, image: np.ndarray) -> np.ndarray:
    label = np.full((_LABEL_HEIGHT, image.shape[1], 3), 255, np.uint8)
    cv2.putText(label, format_time(timestamp), (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([image, label])


def render_pages(title: str, frames: list[tuple[float, np.ndarray]],
                 columns: int = DEFAULT_COLUMNS, rows: int = DEFAULT_ROWS) -> list[np.ndarray]:
    """Lay the frames out in pages of columns x rows thumbnails, each with a header."""
    per_page = columns * rows
    pages = []
    count = (len(frames) + per_page - 1) // per_page
    for page in range(count):
        chunk = frames[page * per_page:(page + 1) * per_page]
        tiles = [_tile(t, image) for t, image in chunk]
        tile_h, tile_w = tiles[0].shape[:2]
        width = columns * tile_w + (columns + 1) * _GAP
        lines = (len(tiles) + columns - 1) // columns
        sheet = np.full((_HEADER_HEIGHT + lines * (tile_h + _GAP) + _GAP, width, 3), 235, np.uint8)
        header = (f"{title}   page {page + 1}/{count}   "
                  f"{format_time(chunk[0][0])} - {format_time(chunk[-1][0])}   "
                  "(range = first to last frame shown, +/- 0.5 s)")
        cv2.putText(sheet, header, (_GAP + 2, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1,
                    cv2.LINE_AA)
        for i, tile in enumerate(tiles):
            y = _HEADER_HEIGHT + (i // columns) * (tile_h + _GAP)
            x = _GAP + (i % columns) * (tile_w + _GAP)
            sheet[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
        pages.append(sheet)
    return pages


def make_contact_sheets(path: Path, out_dir: Path, interval_sec: float = DEFAULT_INTERVAL_SEC,
                        columns: int = DEFAULT_COLUMNS, rows: int = DEFAULT_ROWS,
                        width: int = DEFAULT_THUMB_WIDTH) -> list[Path]:
    """Save the contact sheets of one video as <stem>_sheet_<n>.jpg in out_dir."""
    frames = sampled_frames(path, interval_sec, width)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for number, page in enumerate(render_pages(path.name, frames, columns, rows), start=1):
        out = out_dir / f"{path.stem}_sheet_{number:02d}.jpg"
        if not cv2.imwrite(str(out), page, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            raise RuntimeError(f"Could not write {out}")
        saved.append(out)
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Make timestamped contact sheets of a video's sampled frames for annotation.",
    )
    parser.add_argument("videos", nargs="*", type=Path, help="Video files.")
    parser.add_argument("--skip", type=int, nargs="+", default=[],
                        help="FineVideo samples downloaded by src.evaluate (in --eval-dir).")
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"),
                        help="Evaluation directory holding videos/ (default: data/eval).")
    parser.add_argument("--out", type=Path,
                        help="Output directory (default: sheets/ next to the videos folder).")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_SEC,
                        help=f"Sampling interval in seconds (default: {DEFAULT_INTERVAL_SEC:g}, "
                             "as the evaluation).")
    parser.add_argument("--columns", type=int, default=DEFAULT_COLUMNS)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--width", type=int, default=DEFAULT_THUMB_WIDTH,
                        help="Thumbnail width in pixels.")
    args = parser.parse_args(argv)

    targets = list(args.videos) + [args.eval_dir / "videos" / f"finevideo_{skip:05d}.mp4"
                                   for skip in args.skip]
    if not targets:
        parser.error("give video files or --skip")
    failed = 0
    for path in targets:
        out_dir = args.out or path.resolve().parent.parent / "sheets"
        try:
            saved = make_contact_sheets(path, out_dir, args.interval, args.columns, args.rows,
                                        args.width)
        except (VideoProcessingError, RuntimeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            failed += 1
            continue
        print(f"{path.name}: {len(saved)} sheets in {out_dir.resolve()}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
