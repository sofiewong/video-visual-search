
from collections import defaultdict


def video_min_frames(num_frames: int, min_frames: int) -> int:
    """
    Matching frames a clip needs in a video with num_frames sampled frames:
    min_frames, but fewer for short videos (one per three frames, at least 1).
    """
    return max(1, min(min_frames, num_frames // 3))


def group_matching_frames(
    records: list[dict],
    scores,
    threshold: float | dict = 0.25,
    sample_interval_sec: float = 2.0,
    merge_gap_sec: float = 2.0,
    min_frames: int = 2,
    extend_threshold: float | dict | None = None,
) -> list[dict]:
    """
    Group matching frames into time ranges within each video.

    records: metadata for every frame
    scores: CLIP text-image similarity scores in the same order
    threshold: minimum similarity score for a frame to match, either one
        value or a dict of one value per video_id
    extend_threshold: lower score, one value or one per video_id, that
        neighbouring frames need to join a match: every run of consecutive
        frames scoring at least this much that contains a frame at threshold
        matches as a whole. None, or a value at or above threshold, adds nothing.
    sample_interval_sec: interval between sampled frames, used for videos
        whose records do not store their own interval_sec
    merge_gap_sec: maximum gap between ranges that will be merged
    min_frames: minimum number of matching frames in a result. A short video
        (fewer than 3 * min_frames sampled frames) needs fewer, down to 1, so
        a video with only a few frames can still match.
    """
    if len(records) != len(scores):
        raise ValueError("Each frame must have exactly one similarity score.")

    # Group frames by their source video
    videos = defaultdict(list)

    for record, score in zip(records, scores):
        videos[record["video_id"]].append(
            (record, float(score))
        )

    clips = []

    for video_id, frames in videos.items():
        #process frames in chronological order
        frames.sort(key=lambda item: float(item[0]["timestamp_sec"]))

        #this video's sampling interval (shorter for short videos)
        interval = float(frames[0][0].get("interval_sec") or sample_interval_sec)
        #matching frames a clip needs in this video
        needed = video_min_frames(len(frames), min_frames)

        #find matched frames
        cutoff = threshold[video_id] if isinstance(threshold, dict) else threshold
        matched = [score >= cutoff for _, score in frames]

        #grow each match into the neighbouring frames above the extension cutoff
        low = extend_threshold
        if isinstance(low, dict):
            low = low.get(video_id)
        if low is not None and low < cutoff:
            start = 0
            while start < len(frames):
                end = start
                #a run of consecutive sampled frames, all scoring at least low
                while end < len(frames) and frames[end][1] >= low and (
                    end == start
                    or float(frames[end][0]["timestamp_sec"])
                    - float(frames[end - 1][0]["timestamp_sec"]) <= 1.5 * interval
                ):
                    end += 1
                if end == start:
                    start += 1
                    continue
                if any(matched[start:end]):
                    matched[start:end] = [True] * (end - start)
                start = end

        matching = [item for item, keep in zip(frames, matched) if keep]

        if not matching:
            continue

        #group nearby frames
        groups = []
        current_group = [matching[0]]

        for item in matching[1:]:
            record, score = item
            previous_record, _ = current_group[-1]

            #calculate time gap between last and current frame
            time_gap = (
                float(record["timestamp_sec"])
                - float(previous_record["timestamp_sec"])
            )

            #add frame if time gap is within the maximum time gap (<=one frame in between)
            if 0 <= time_gap <= interval + merge_gap_sec:
                current_group.append(item)
            else:
                groups.append(current_group)
                current_group = [item]

        #save last group
        groups.append(current_group)

        #convert groups of frames into clip ranges
        for group in groups:
            if len(group) < needed:
                continue

            first_record = group[0][0]
            last_record = group[-1][0]

            duration = float(first_record["duration_sec"])

            #find start and end timestamp, padded by half the sampling interval (1 s at 2 s sampling)
            start_sec = max(
                0.0,
                float(first_record["timestamp_sec"])
                - interval / 2,
            )

            end_sec = min(
                duration,
                float(last_record["timestamp_sec"])
                + interval / 2,
            )

            group_scores = [score for _, score in group]

            clips.append({
                "video_id": video_id,
                "video_filename": first_record["video_filename"],
                "video_path": first_record.get("video_path"),
                "duration_sec": duration,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "score": sum(group_scores) / len(group_scores),
                "peak_score": max(group_scores),
                "matched_frames": len(group),
            })

    #sort clips by score
    clips.sort(key=lambda clip: clip["score"], reverse=True)

    return clips
