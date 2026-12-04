"""Tests for the Objects mode evaluation's label files and template."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluate_objects import CONTROL_CANDIDATES, build_template, load_object_labels


def test_template_lists_detected_classes_then_controls() -> None:
    detected = {"person": 40, "dog": 12, "kite": 1}
    template = build_template(detected, any_detection={"person", "dog", "kite", "horse"},
                              min_frames=2, num_controls=2)
    assert [e["object"] for e in template[:2]] == ["person", "dog"]
    assert template[0]["ranges"] == [["", ""]]
    controls = [e["object"] for e in template if e["ranges"] == []]
    #controls are candidates never detected in the video, in order
    expected = [c for c in CONTROL_CANDIDATES if c != "horse"][:2]
    assert controls == expected


def test_load_object_labels_skips_blank_and_reads_controls(tmp_path: Path) -> None:
    path = tmp_path / "objects_00001.json"
    path.write_text(json.dumps([
        {"object": "dog", "detected_frames": 5, "ranges": [["00:00:02.000", "00:00:10.500"]]},
        {"object": "car", "ranges": [["", ""]]},
        {"object": "horse", "ranges": []},
        {"object": "", "ranges": [["00:00:01.000", "00:00:02.000"]]},
    ]), encoding="utf-8")
    labels = load_object_labels(path)
    assert labels == [
        {"object": "dog", "ranges": [(2.0, 10.5)], "control": False},
        {"object": "horse", "ranges": [], "control": True},
    ]


def test_load_object_labels_rejects_classes_yolo_cannot_detect(tmp_path: Path) -> None:
    path = tmp_path / "objects_00001.json"
    path.write_text(json.dumps([{"object": "gate", "ranges": []}]), encoding="utf-8")
    with pytest.raises(ValueError, match="not a COCO class"):
        load_object_labels(path)
