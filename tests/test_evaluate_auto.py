"""Tests for turning FineVideo annotations into evaluation queries (no download)."""

from __future__ import annotations

from src.evaluate_auto import (
    EXCLUDED_SHARDS,
    activity_queries,
    anonymize,
    character_names,
    main,
    summarize,
    video_queries,
)


def make_metadata() -> dict:
    return {
        "content_metadata": {
            "characterList": [{"name": "Danny Brown"}, {"name": "Johnny"}],
            "scenes": [
                {
                    "activities": [
                        {"description": "Danny answers a phone call.",
                         "timestamp": {"start_timestamp": "00:00:00.000", "end_timestamp": "00:00:09.000"}},
                        {"description": "Danny explains his business idea.",
                         "timestamp": {"start_timestamp": "00:00:09.000", "end_timestamp": "00:00:18.000"}},
                        {"description": "Johnny and Danny put on ties",
                         "timestamp": {"start_timestamp": "00:00:18.000", "end_timestamp": "00:00:25.000"}},
                        {"description": "Danny answers a phone call.",
                         "timestamp": {"start_timestamp": "00:01:00.000", "end_timestamp": "00:01:05.000"}},
                        {"description": "Broken span",
                         "timestamp": {"start_timestamp": "00:00:30.000", "end_timestamp": "00:00:20.000"}},
                    ],
                    "props": [
                        {"name": "Phone.",
                         "timestamp": {"start_timestamp": "00:00:00.000", "end_timestamp": "00:00:09.000"}},
                        {"name": "No specific props.",
                         "timestamp": {"start_timestamp": "00:00:09.000", "end_timestamp": "00:00:18.000"}},
                    ],
                }
            ],
        }
    }


def test_character_names_include_first_names() -> None:
    assert character_names(make_metadata()) == ["Danny Brown", "Johnny", "Brown", "Danny"]


def test_anonymize_replaces_names() -> None:
    names = ["Johnny", "Danny"]
    assert anonymize("Danny answers a phone call", names) == "A person answers a phone call"
    assert anonymize("Johnny and Danny put on ties", names) == "two people put on ties"
    assert anonymize("Johnny's dog barks", names) == "A person's dog barks"
    #names inside other words are left alone
    assert anonymize("Dannyboy waves", names) == "Dannyboy waves"


def test_activity_queries_drop_speech_and_merge_duplicates() -> None:
    queries = {q["query"]: q["ranges"] for q in activity_queries(make_metadata())}
    assert queries == {
        "A person answers a phone call": [(0.0, 9.0), (60.0, 65.0)],
        "two people put on ties": [(18.0, 25.0)],
    }


def test_video_queries_tag_their_source() -> None:
    queries = video_queries(make_metadata())
    assert [(q["query"], q["source"]) for q in queries] == [
        ("Phone", "prop"),
        ("A person answers a phone call", "activity"),
        ("two people put on ties", "activity"),
    ]
    assert queries[0]["ranges"] == [(0.0, 9.0)]


def test_summarize_ranking_metrics() -> None:
    rows = [
        {"video_rank": 1, "clip_video_rank": 2, "frame_hit@1": True, "frame_hit@5": True,
         "own_best_in_span": True, "ap": 1.0, "clip_ap": 0.5, "random_ap": 0.1,
         "returned_own": True, "other_videos_returned": 0, "precision": 1.0, "recall": 0.5,
         "f1": 2 / 3, "iou": 0.5},
        {"video_rank": 4, "clip_video_rank": 1, "frame_hit@1": False, "frame_hit@5": False,
         "own_best_in_span": False, "ap": 0.0, "clip_ap": 0.5, "random_ap": 0.3,
         "returned_own": False, "other_videos_returned": 2, "precision": 0.0, "recall": 0.0,
         "f1": 0.0, "iou": 0.0},
    ]
    s = summarize(rows, num_videos=10)
    assert s["video_hit@1"] == 0.5
    assert s["video_hit@5"] == 1.0
    assert s["clip_video_hit@1"] == 0.5
    assert s["video_mrr"] == (1 + 0.25) / 2
    assert s["map"] == 0.5
    assert s["random_video_hit@1"] == 0.1


def test_main_refuses_excluded_shards() -> None:
    assert main(["--shard", str(min(EXCLUDED_SHARDS))]) == 1
