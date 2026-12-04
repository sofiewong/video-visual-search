"""Tests for the TAO evaluation's class mapping, labels, sampling, and remote zip reading."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pytest

import src.evaluate_tao as tao


def categories(*names: str) -> list[dict]:
    return [{"id": i, "name": name} for i, name in enumerate(names, start=1)]


def test_class_map_covers_subtypes_and_rejects_unknown_names() -> None:
    all_names = sorted({name for names in tao.COCO_TO_TAO.values() for name in names})
    class_map = tao.coco_class_map(categories(*all_names))
    ids = {name: i for i, name in enumerate(all_names, start=1)}
    assert class_map["bird"] >= {ids["bird"], ids["pigeon"]}
    assert class_map["person"] == {ids["baby"]}
    with pytest.raises(ValueError, match="Not TAO categories"):
        tao.coco_class_map(categories("bird"))


def test_video_labels_scores_labelled_classes_and_checked_absent_ones() -> None:
    #frames[k] is the labelled frame at k seconds
    frames = [{"id": 10 + k} for k in range(6)]
    annotations = [{"image_id": 10, "category_id": 1}, {"image_id": 12, "category_id": 1},
                   {"image_id": 14, "category_id": 3}]
    video = {"neg_category_ids": [2], "not_exhaustive_category_ids": [3]}
    class_map = {"dog": {1}, "horse": {2}, "cup": {3}, "kite": {4}}
    labels = tao.video_labels(video, frames, annotations, class_map, np.array([0.0, 2.0, 4.0]))
    assert [(l["object"], l["control"]) for l in labels] == [("dog", False), ("horse", True)]
    assert labels[0]["relevant"].tolist() == [True, True, False]
    #cup is skipped (not labelled exhaustively), kite is neither labelled nor checked absent


def test_choose_videos_is_seeded_and_filters_sources() -> None:
    labels = {"videos": [{"name": f"val/{source}/v{i}"} for source in ("YFCC100M", "LaSOT")
                         for i in range(10)]}
    first = tao.choose_videos(labels, 5, seed=1)
    assert first == tao.choose_videos(labels, 5, seed=1)
    assert all(tao.video_source(v) == "YFCC100M" for v in tao.choose_videos(labels, 50, sources=("YFCC100M",)))
    #a larger sample starts with the smaller one, so earlier downloads are reused
    assert tao.choose_videos(labels, 8, seed=1)[:5] == first


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_read_remote_member_reads_one_file_by_range(monkeypatch, compression) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=compression) as archive:
        archive.writestr("frames/a.jpg", b"first" * 100)
        archive.writestr("frames/b.jpg", b"second" * 300)
    data = buffer.getvalue()
    monkeypatch.setattr(tao, "http_range", lambda url, start, end: data[start:end + 1])
    infos = {info.filename: info for info in zipfile.ZipFile(io.BytesIO(data)).infolist()}
    assert tao.read_remote_member("url", infos["frames/b.jpg"]) == b"second" * 300
    assert tao.read_remote_member("url", infos["frames/a.jpg"]) == b"first" * 100
