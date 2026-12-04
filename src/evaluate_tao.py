"""
Evaluate Objects mode on TAO (Tracking Any Object, https://taodataset.org),
a public dataset that labels objects in video once per second.

    python -m src.evaluate_tao                    # 120 videos
    python -m src.evaluate_tao --videos 60

TAO's validation frames are one 82 GB zip on motchallenge.net. Zip files can
be read from the middle, so only the labelled frames (one per second) of the
chosen videos are downloaded, by HTTP range requests, and each video is rebuilt
from them as a 1 fps .mp4 in data/tao/videos/. The videos come from YFCC100M
(varied user videos) and Charades (people at home), the TAO sources closest to
FineVideo. They are indexed together in data/tao/ like any other evaluation
set, and each class is searched with search_objects at every confidence cutoff.

TAO uses the LVIS vocabulary (v0.5), so each COCO class is mapped to its TAO
categories, including subtypes YOLO detects as that class (a pigeon is a COCO
bird). A COCO class is scored on a video when TAO labels it there, and is a
control when TAO lists it as checked and absent from the video. Classes TAO
marks as not labelled exhaustively in a video are left out for that video.
TAO labels objects that move at some point in the video, so an object that
never moves (a cup left on a table) may be unlabelled: precision is a lower
bound, while recall and controls are reliable.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.evaluate import precision_recall, use_eval_database
from src.evaluate_objects import THRESHOLDS, summarize
from src.evaluate_qvh import index_videos
from src.search import COCO_CLASSES, OBJECT_SEARCH_MIN_CONFIDENCE, load_faiss_index, search_objects
from src.video_processor import make_video_id

TAO_DIR = Path("data/tao")
LABELS_URL = "https://motchallenge.net/data/TAOLabels.zip"
LABELS_MEMBER = "TAO_val/gt/gt.json"
FRAMES_URL = "https://motchallenge.net/data/2-TAO_VAL.zip"
SOURCES = ("YFCC100M", "Charades")
# TAO labels one frame per second, and videos are rebuilt from those frames
VIDEO_FPS = 1.0
DOWNLOAD_THREADS = 16

# The TAO categories each COCO class covers. TAO's "baby" is LVIS v0.5's
# person class (its synonyms are person, man, woman, child, ...). Hot dog and
# oven have no TAO category.
COCO_TO_TAO = {
    "person": ["baby"],
    "bicycle": ["bicycle"],
    "car": ["car_(automobile)", "cab_(taxi)", "jeep", "race_car", "police_cruiser"],
    "motorcycle": ["motorcycle", "dirt_bike", "motor_scooter"],
    "airplane": ["airplane", "jet_plane", "fighter_jet"],
    "bus": ["bus_(vehicle)", "school_bus"],
    "train": ["train_(railroad_vehicle)", "bullet_train", "passenger_car_(part_of_a_train)",
              "railcar_(part_of_a_train)", "freight_car"],
    "truck": ["truck", "garbage_truck", "pickup_truck", "tow_truck", "trailer_truck", "fire_engine"],
    "boat": ["boat", "fishing_boat", "river_boat", "canoe", "kayak", "yacht", "ferry", "motorboat"],
    "traffic light": ["traffic_light"],
    "fire hydrant": ["fireplug"],
    "stop sign": ["stop_sign"],
    "parking meter": ["parking_meter"],
    "bench": ["bench"],
    "bird": ["bird", "duck", "duckling", "goose", "gull", "pigeon", "parrot", "owl", "eagle",
             "chicken_(animal)", "heron", "flamingo", "penguin", "ostrich", "crow", "hummingbird",
             "pelican", "puffin", "vulture", "seabird"],
    "cat": ["cat", "kitten"],
    "dog": ["dog", "shepherd_dog", "pug-dog", "puppy", "bulldog"],
    "horse": ["horse", "pony"],
    "sheep": ["sheep", "black_sheep", "lamb_(animal)", "ram_(animal)"],
    "cow": ["cow", "calf", "bull"],
    "elephant": ["elephant"],
    "bear": ["bear", "polar_bear"],
    "zebra": ["zebra"],
    "giraffe": ["giraffe"],
    "backpack": ["backpack"],
    "umbrella": ["umbrella"],
    "handbag": ["handbag", "shoulder_bag", "clutch_bag"],
    "tie": ["necktie"],
    "suitcase": ["suitcase"],
    "frisbee": ["frisbee"],
    "skis": ["ski"],
    "snowboard": ["snowboard"],
    "sports ball": ["ball", "soccer_ball", "tennis_ball", "ping-pong_ball", "bowling_ball",
                    "basketball", "football_(American)", "volleyball", "baseball", "softball",
                    "beachball"],
    "kite": ["kite"],
    "baseball bat": ["baseball_bat"],
    "baseball glove": ["baseball_glove"],
    "skateboard": ["skateboard"],
    "surfboard": ["surfboard"],
    "tennis racket": ["tennis_racket", "racket"],
    "bottle": ["bottle", "beer_bottle", "water_bottle", "wine_bottle", "thermos_bottle"],
    "wine glass": ["wineglass", "flute_glass"],
    "cup": ["cup", "mug", "Dixie_cup", "glass_(drink_container)", "shot_glass"],
    "fork": ["fork"],
    "knife": ["knife", "butcher_knife", "steak_knife"],
    "spoon": ["spoon"],
    "bowl": ["bowl"],
    "banana": ["banana"],
    "apple": ["apple"],
    "sandwich": ["sandwich", "hamburger"],
    "orange": ["orange_(fruit)"],
    "broccoli": ["broccoli"],
    "carrot": ["carrot"],
    "pizza": ["pizza"],
    "donut": ["doughnut"],
    "cake": ["cake", "birthday_cake", "chocolate_cake", "wedding_cake", "cupcake"],
    "chair": ["chair", "armchair", "deck_chair", "folding_chair", "rocking_chair", "wing_chair",
              "highchair"],
    "couch": ["sofa", "sofa_bed", "loveseat"],
    "potted plant": ["flowerpot"],
    "bed": ["bed", "bunk_bed"],
    "dining table": ["dining_table", "table", "kitchen_table", "coffee_table"],
    "toilet": ["toilet"],
    "tv": ["television_set"],
    "laptop": ["laptop_computer"],
    "mouse": ["mouse_(computer_equipment)"],
    "remote": ["remote_control"],
    "keyboard": ["computer_keyboard"],
    "cell phone": ["cellular_telephone"],
    "microwave": ["microwave_oven"],
    "toaster": ["toaster"],
    "sink": ["sink"],
    "refrigerator": ["refrigerator"],
    "book": ["book", "hardback_book", "paperback_book", "comic_book", "phonebook"],
    "clock": ["clock", "alarm_clock", "wall_clock"],
    "vase": ["vase"],
    "scissors": ["scissors"],
    "teddy bear": ["teddy_bear"],
    "hair drier": ["hair_dryer"],
    "toothbrush": ["toothbrush"],
}


def coco_class_map(categories: list[dict]) -> dict[str, set[int]]:
    """COCO class -> TAO category ids. Raises if a mapped name is not a TAO category."""
    ids = {category["name"]: category["id"] for category in categories}
    missing = [name for names in COCO_TO_TAO.values() for name in names if name not in ids]
    if missing:
        raise ValueError(f"Not TAO categories: {missing}")
    unknown = set(COCO_TO_TAO) - set(COCO_CLASSES)
    if unknown:
        raise ValueError(f"Not COCO classes: {sorted(unknown)}")
    return {coco: {ids[name] for name in names} for coco, names in COCO_TO_TAO.items()}


# ---------------------------------------------------------------- download

def http_range(url: str, start: int, end: int) -> bytes:
    """Bytes start..end (inclusive) of a URL."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


class HttpFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests, so zipfile can list a remote zip."""

    def __init__(self, url: str):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.url, self.pos = url, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def readinto(self, buffer) -> int:
        count = min(len(buffer), self.size - self.pos)
        if count <= 0:
            return 0
        data = http_range(self.url, self.pos, self.pos + count - 1)
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def list_remote_zip(url: str) -> dict[str, zipfile.ZipInfo]:
    with zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size=8 * 2**20)) as archive:
        return {info.filename: info for info in archive.infolist()}


def read_remote_member(url: str, info: zipfile.ZipInfo) -> bytes:
    """One file of a remote zip, in a single range request (the local header plus the data)."""
    name_length = len(info.filename.encode("utf-8"))
    slack = 1024  # room for the local header's extra field
    raw = http_range(url, info.header_offset, info.header_offset + 30 + name_length + slack + info.compress_size)
    extra_length = int.from_bytes(raw[28:30], "little")
    start = 30 + int.from_bytes(raw[26:28], "little") + extra_length
    if start + info.compress_size > len(raw):
        raw = http_range(url, info.header_offset, info.header_offset + start + info.compress_size)
    data = raw[start:start + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompressobj(-15).decompress(data)
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"Unsupported compression for {info.filename}")
    return data


def download_labels(tao_dir: Path) -> Path:
    path = tao_dir / "annotations" / "val.json"
    if not path.is_file():
        print(f"Downloading TAO labels from {LABELS_URL} ...")
        with urllib.request.urlopen(LABELS_URL, timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read(LABELS_MEMBER))
    return path


def video_source(video: dict) -> str:
    return video["name"].split("/")[1]


def choose_videos(labels: dict, count: int, sources=SOURCES, seed: int = 0) -> list[dict]:
    """A seeded random sample of TAO validation videos from these sources, the same on every run."""
    pool = sorted((v for v in labels["videos"] if video_source(v) in sources), key=lambda v: v["name"])
    order = np.random.default_rng(seed).permutation(len(pool))
    return [pool[i] for i in order[:count]]


def video_file(tao_dir: Path, video: dict) -> Path:
    return (tao_dir / "videos" / f"{video_source(video)}_{video['name'].split('/')[-1]}.mp4").resolve()


def video_images(labels: dict) -> dict[int, list[dict]]:
    """Each video's labelled frames in time order; the k-th is at k seconds in the rebuilt video."""
    images: dict[int, list[dict]] = {}
    for image in labels["images"]:
        images.setdefault(image["video_id"], []).append(image)
    for frames in images.values():
        frames.sort(key=lambda image: image["frame_index"])
    return images


def write_video(path: Path, jpegs: list[bytes]) -> None:
    frames = [cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) for data in jpegs]
    height, width = frames[0].shape[:2]
    tmp = path.with_suffix(".part.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (width, height))
    for frame in frames:
        writer.write(frame if frame.shape[:2] == (height, width) else cv2.resize(frame, (width, height)))
    writer.release()
    tmp.replace(path)


def fetch_videos(tao_dir: Path, videos: list[dict], images: dict[int, list[dict]]) -> None:
    """Rebuild every chosen video that is not on disk yet from its labelled frames."""
    todo = [v for v in videos if not video_file(tao_dir, v).is_file()]
    if not todo:
        return
    print(f"Reading the frame list of {FRAMES_URL} ...")
    members = list_remote_zip(FRAMES_URL)
    (tao_dir / "videos").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        for number, video in enumerate(todo, start=1):
            infos = [members["frames/" + image["file_name"]] for image in images[video["id"]]]
            write_video(video_file(tao_dir, video),
                        list(pool.map(lambda info: read_remote_member(FRAMES_URL, info), infos)))
            if number % 10 == 0 or number == len(todo):
                print(f"  downloaded {number}/{len(todo)} videos", flush=True)


# ---------------------------------------------------------------- scoring

def video_labels(video: dict, frames: list[dict], annotations: list[dict],
                 class_map: dict[str, set[int]], timestamps: np.ndarray) -> list[dict]:
    """
    The classes scored on one video: each class TAO labels there, with the
    indexed frames that show it, and each class TAO checked as absent (a
    control). timestamps are the indexed frames' times; the labelled frame at
    k seconds is frames[k].
    """
    shown: dict[int, set[int]] = {}
    for annotation in annotations:
        shown.setdefault(annotation["image_id"], set()).add(annotation["category_id"])
    position = np.clip(np.round(timestamps).astype(int), 0, len(frames) - 1)
    present = [shown.get(frames[k]["id"], set()) for k in position]
    negative = set(video.get("neg_category_ids", []))
    unsure = set(video.get("not_exhaustive_category_ids", []))
    in_video = set().union(*shown.values()) if shown else set()
    labels = []
    for name, ids in class_map.items():
        if ids & unsure:
            continue
        if ids & in_video:
            relevant = np.array([bool(ids & categories) for categories in present], dtype=bool)
            if relevant.any():
                labels.append({"object": name, "control": False, "relevant": relevant})
        elif ids & negative:
            labels.append({"object": name, "control": True, "relevant": np.zeros(len(timestamps), bool)})
    return labels


def predicted_clips(name: str, index_dir: Path, threshold: float) -> dict[str, list[dict]]:
    """Objects mode's clips for one class at one cutoff, by video."""
    hits = search_objects([name], index_dir=index_dir, top_k=1_000_000, min_confidence=threshold)
    return {hit["video_id"]: hit["clips"] for hit in hits}


def evaluate_tao(tao_dir: Path, labels: dict, videos: list[dict], class_map: dict[str, set[int]],
                 thresholds=THRESHOLDS) -> dict:
    """Score every labelled class and control of every indexed video at every cutoff."""
    index_dir = tao_dir / "index"
    _, records = load_faiss_index(index_dir)
    images = video_images(labels)
    annotations: dict[int, list[dict]] = {}
    for annotation in labels["annotations"]:
        annotations.setdefault(annotation["video_id"], []).append(annotation)

    cases = []
    for video in videos:
        video_id = make_video_id(video_file(tao_dir, video))
        frames = sorted((r for r in records if r["video_id"] == video_id),
                        key=lambda r: float(r["timestamp_sec"]))
        if not frames:
            continue
        timestamps = np.array([float(r["timestamp_sec"]) for r in frames])
        for label in video_labels(video, images[video["id"]], annotations.get(video["id"], []),
                                  class_map, timestamps):
            cases.append((video, video_id, timestamps, label))

    clips = {(name, t): predicted_clips(name, index_dir, t)
             for name in sorted({case[3]["object"] for case in cases}) for t in thresholds}
    rows = []
    for video, video_id, timestamps, label in cases:
        row = {"sample": video["name"], "object": label["object"], "control": label["control"],
               "relevant_frames": int(label["relevant"].sum()), "num_frames": len(timestamps),
               "by_threshold": {}}
        for t in thresholds:
            found = clips[(label["object"], t)].get(video_id, [])
            predicted = np.array([any(c["start_sec"] <= x <= c["end_sec"] for c in found)
                                  for x in timestamps], dtype=bool)
            precision, recall, f1 = precision_recall(predicted, label["relevant"])
            row["by_threshold"][f"{t:.2f}"] = {"precision": precision, "recall": recall, "f1": f1,
                                              "predicted_frames": int(predicted.sum()),
                                              "returned": bool(predicted.any())}
        rows.append(row)
    return {"videos": len({row["sample"] for row in rows}), "thresholds": list(thresholds),
            "objects": rows, "summary": summarize(rows, thresholds), "by_class": by_class(rows, thresholds)}


def by_class(rows: list[dict], thresholds) -> dict:
    """Per class and cutoff: videos labelled, mean recall, F1, and controls passed."""
    out: dict[str, dict] = {}
    for name in sorted({row["object"] for row in rows}):
        real = [row for row in rows if row["object"] == name and not row["control"]]
        controls = [row for row in rows if row["object"] == name and row["control"]]
        out[name] = {"videos": len(real), "controls": len(controls), "by_threshold": {}}
        for t in thresholds:
            key = f"{t:.2f}"
            out[name]["by_threshold"][key] = {
                "recall": float(np.mean([r["by_threshold"][key]["recall"] for r in real])) if real else None,
                "f1": float(np.mean([r["by_threshold"][key]["f1"] for r in real])) if real else None,
                "controls_passed": sum(not r["by_threshold"][key]["returned"] for r in controls),
            }
    return out


def format_report(results: dict, current: float = OBJECT_SEARCH_MIN_CONFIDENCE) -> str:
    rows, summary = results["objects"], results["summary"]
    key = f"{current:.2f}"
    real = [row for row in rows if not row["control"]]
    lines = [f"Objects mode on {results['videos']} TAO videos: {len(real)} labelled (video, class) "
             f"pairs, {len(rows) - len(real)} controls", "",
             f"By class at the current cutoff ({key}); controls = videos where TAO checked it is absent:",
             f"  {'class':16} {'videos':>6}  recall    F1   controls passed"]
    for name, stats in sorted(results["by_class"].items(), key=lambda item: -item[1]["videos"]):
        s = stats["by_threshold"].get(key)
        if s is None:
            continue
        recall = f"{s['recall']:.2f}" if s["recall"] is not None else "   -"
        f1 = f"{s['f1']:.2f}" if s["f1"] is not None else "   -"
        controls = f"{s['controls_passed']}/{stats['controls']}" if stats["controls"] else "-"
        lines.append(f"  {name:16} {stats['videos']:>6}    {recall}  {f1}   {controls}")
    lines += ["", "By confidence cutoff (macro over labelled pairs; F1 interval resamples videos; "
              "precision is a lower bound, since TAO labels only objects that move):",
              "  cutoff     P      R      F1   95% interval   pairs with no result   controls passed"]
    best = max(summary, key=lambda k: (round(summary[k]["f1"], 6), float(k)))
    for k, s in summary.items():
        low, high = s["f1_interval"]
        mark = ("  <- current" if k == key else "") + ("  <- best F1" if k == best else "")
        lines.append(f"  {k}   {s['precision']:.3f}  {s['recall']:.3f}  {s['f1']:.3f}  {low:.3f}-{high:.3f}"
                     f"   {s['objects_returning_nothing']:>10}           {s['controls_passed']}/{s['controls']}{mark}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Objects mode on TAO videos.")
    parser.add_argument("--videos", type=int, default=120, help="Number of TAO videos (default: 120).")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the video sample (default: 0).")
    parser.add_argument("--tao-dir", type=Path, default=TAO_DIR, help="Working directory (default: data/tao).")
    args = parser.parse_args(argv)
    tao_dir = args.tao_dir
    use_eval_database(tao_dir)

    labels = json.loads(download_labels(tao_dir).read_text(encoding="utf-8"))
    class_map = coco_class_map(labels["categories"])
    videos = choose_videos(labels, args.videos, seed=args.seed)
    if not videos:
        print("No TAO videos to evaluate.", file=sys.stderr)
        return 1
    fetch_videos(tao_dir, videos, video_images(labels))
    index_videos(tao_dir, [(video_file(tao_dir, v), {}) for v in videos])

    results = evaluate_tao(tao_dir, labels, videos, class_map)
    print(format_report(results))
    out = tao_dir / "results" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results: {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
