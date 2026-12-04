"""Tests for the evaluation's confidence intervals and global controls file."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluate import bootstrap_ci, confidence_intervals, load_global_controls, wilson_interval


def test_bootstrap_ci_contains_mean_and_shrinks_with_more_data() -> None:
    rng = np.random.default_rng(1)
    small = rng.uniform(0, 1, 20)
    large = rng.uniform(0, 1, 2000)
    low, high = bootstrap_ci(small, samples=2000)
    assert low < small.mean() < high
    big_low, big_high = bootstrap_ci(large, samples=2000)
    assert big_high - big_low < high - low


def test_bootstrap_ci_of_constant_values_is_a_point() -> None:
    assert bootstrap_ci([0.5] * 10, samples=500) == (0.5, 0.5)


def test_cluster_bootstrap_is_wider_when_videos_differ() -> None:
    #two videos with very different scores: resampling videos is much less certain
    values = [0.9] * 15 + [0.1] * 15
    groups = [0] * 15 + [1] * 15
    by_query = bootstrap_ci(values, samples=2000)
    by_video = bootstrap_ci(values, groups, samples=2000)
    assert by_video[1] - by_video[0] > by_query[1] - by_query[0]


def test_wilson_interval() -> None:
    low, high = wilson_interval(18, 18)
    assert high == pytest.approx(1.0)
    #all passing still leaves room for a real failure rate
    assert 0.8 < low < 0.85
    low, high = wilson_interval(9, 18)
    assert low < 0.5 < high
    assert all(np.isnan(wilson_interval(0, 0)))


def test_confidence_intervals_pair_differences() -> None:
    queries = [{"sample": s, "precision": p, "recall": p, "f1": p, "ap": p, "iou": p,
                "clip_f1": p - 0.1, "clip_ap": p, "no_stand_out_f1": p}
               for s, p in [(0, 0.5), (0, 0.7), (1, 0.6), (1, 0.8)]]
    result = confidence_intervals(queries)
    assert result["metrics"]["f1"]["mean"] == pytest.approx(0.65)
    #every query gains exactly 0.1, so the paired interval is exactly 0.1
    assert result["differences"]["yolo_f1"]["by_query"] == pytest.approx((0.1, 0.1))
    assert result["differences"]["stand_out_f1"]["by_video"] == pytest.approx((0.0, 0.0))


def test_load_global_controls(tmp_path: Path) -> None:
    path = tmp_path / "controls.json"
    assert load_global_controls(path) == []
    path.write_text(json.dumps([{"query": " a giraffe ", "kind": "far"}, "a crane", {"query": ""}]))
    assert load_global_controls(path) == [{"query": "a giraffe", "kind": "far"},
                                          {"query": "a crane", "kind": "far"}]
    path.write_text("[{}]")
    with pytest.raises(ValueError):
        load_global_controls(path)
