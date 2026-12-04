
"""Build sqlite database for storing frame metadata"""

import json
import sqlite3
from datetime import datetime, timezone
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

DB_PATH = Path("data/processed/metadata.db")


# Databases whose tables were created or checked in this process
_SCHEMA_READY: set[Path] = set()


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    #add any missing tables, e.g. the YOLO tables to a database made before them
    path = Path(DB_PATH).resolve()
    if path not in _SCHEMA_READY:
        _create_schema(conn)
        conn.commit()
        _SCHEMA_READY.add(path)
    return conn


def initialize_database() -> None:
    """Create the tables that do not exist yet."""
    with get_connection() as conn:
        _create_schema(conn)


def _create_schema(conn: sqlite3.Connection) -> None:
    """Create every table and index that does not exist yet."""
    #table for frame metadata
    conn.execute("""
        CREATE TABLE IF NOT EXISTS frames (
            faiss_id INTEGER PRIMARY KEY,
            frame_id TEXT NOT NULL,
            video_id TEXT NOT NULL,
            frame_path TEXT NOT NULL,
            timestamp_sec REAL NOT NULL,
            frame_number INTEGER NOT NULL,
            metadata_json TEXT NOT NULL
        )
    """)

    #table to lookup if videos has been indexed or not
    conn.execute("""
    CREATE TABLE IF NOT EXISTS indexed_videos (
        video_id TEXT PRIMARY KEY,
        indexed_at TEXT NOT NULL,
        frame_count INTEGER NOT NULL
    )
    """)

    #index for timestamp
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_video_timestamp
        ON frames (video_id, timestamp_sec)
    """)
    #index for joining detections to frames: without it, looking up a common
    #class such as person scans every frame once per detection
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_frames_frame_id
        ON frames (frame_id)
    """)

    #YOLO objects of each frame, keyed by frame_id since faiss_id is
    #renumbered when videos are deleted
    conn.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            frame_id TEXT NOT NULL,
            video_id TEXT NOT NULL,
            class_name TEXT NOT NULL,
            confidence REAL NOT NULL,
            x1 REAL NOT NULL,
            y1 REAL NOT NULL,
            x2 REAL NOT NULL,
            y2 REAL NOT NULL
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_detections_class
        ON detections (class_name, confidence)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_detections_frame
        ON detections (frame_id)
    """)

    #videos whose frames have been run through YOLO, and with which model
    conn.execute("""
        CREATE TABLE IF NOT EXISTS detected_videos (
            video_id TEXT PRIMARY KEY,
            model_name TEXT NOT NULL,
            detected_at TEXT NOT NULL
        )
    """)


def record_to_dict(record: Any) -> dict:
    """Convert a dataclass or dictionary to a dictionary."""
    if is_dataclass(record) and not isinstance(record, type):
        return asdict(record)

    if isinstance(record, dict):
        return record

    raise TypeError(
        f"Expected FrameRecord or dict, got {type(record).__name__}"
    )


def save_frame_metadata(records: list[Any], starting_id: int = 0) -> None:
    """
    Save frame metadata, assigning IDs in FAISS vector order.
    records: metadata of each frame, in the order their vectors were added
    starting_id: FAISS ID of the first record (the index size before adding)
    """
    rows = []

    with get_connection() as conn:
        #rows at or above starting_id are not in the FAISS index
        #(e.g. rows written during extraction), so replace them
        conn.execute(
            "DELETE FROM frames WHERE faiss_id >= ?",
            (starting_id,),
        )

        for offset, record in enumerate(records):
            data = record_to_dict(record)
            faiss_id = starting_id + offset

            rows.append((
                faiss_id,
                data["frame_id"],
                data["video_id"],
                data["frame_path"],
                float(data["timestamp_sec"]),
                int(data["frame_number"]),
                json.dumps(data),
            ))

        conn.executemany("""
            INSERT INTO frames (
                faiss_id,
                frame_id,
                video_id,
                frame_path,
                timestamp_sec,
                frame_number,
                metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, rows)



def get_all_frame_metadata() -> list[dict]:
    """Return all frame metadata in FAISS vector order."""
    with get_connection() as conn:
        results = conn.execute("""
            SELECT faiss_id, metadata_json
            FROM frames
            ORDER BY faiss_id
        """).fetchall()

    records = [json.loads(row["metadata_json"]) for row in results]

    # Ensure FAISS IDs are contiguous and aligned with embedding rows.
    faiss_ids = [row["faiss_id"] for row in results]
    if faiss_ids != list(range(len(results))):
        raise RuntimeError(
            "SQLite FAISS IDs are not contiguous from 0. "
            "Rebuild the metadata and FAISS index together."
        )

    return records

def replace_video_metadata(video_id: str, records: list[Any]) -> None:
    """Replace SQLite metadata for one video that is not indexed yet."""
    #deleting indexed rows would leave a gap in the FAISS IDs
    if is_video_indexed(video_id):
        raise ValueError(f"Video is already indexed: {video_id}")

    rows = []

    for record in records:
        data = record_to_dict(record)
        rows.append((
            data["frame_id"],
            data["video_id"],
            data["frame_path"],
            float(data["timestamp_sec"]),
            int(data["frame_number"]),
            json.dumps(data),
        ))

    with get_connection() as conn:
        conn.execute(
            "DELETE FROM frames WHERE video_id = ?",
            (video_id,),
        )
        #re-extracted frames need detecting again
        conn.execute("DELETE FROM detections WHERE video_id = ?", (video_id,))
        conn.execute("DELETE FROM detected_videos WHERE video_id = ?", (video_id,))

        conn.executemany(
            """
            INSERT INTO frames (
                frame_id, video_id, frame_path,
                timestamp_sec, frame_number, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

def load_unindexed_frame_records() -> list[dict]:
    """Load frames belonging to videos not yet indexed."""
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT f.faiss_id, f.video_id, f.metadata_json
            FROM frames AS f
            LEFT JOIN indexed_videos AS v
                ON f.video_id = v.video_id
            WHERE v.video_id IS NULL
            ORDER BY f.faiss_id
        """).fetchall()

    return [
        {
            "faiss_id": row["faiss_id"],
            "video_id": row["video_id"],
            "record": json.loads(row["metadata_json"]),
        }
        for row in rows
    ]


def get_video_paths() -> dict[str, str]:
    """Return the source video path of every video with stored frames."""
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT video_id, metadata_json
            FROM frames
            GROUP BY video_id
        """).fetchall()

    return {
        row["video_id"]: json.loads(row["metadata_json"]).get("video_path") or ""
        for row in rows
    }


def get_frame_video_ids() -> list[str]:
    """Return the video ID of every frame in FAISS vector order."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT video_id FROM frames ORDER BY faiss_id"
        ).fetchall()
    return [row["video_id"] for row in rows]


def delete_videos(video_ids: set[str]) -> list[str]:
    """
    Delete metadata for videos and renumber FAISS IDs so they stay contiguous.
    Return the frame paths of the deleted rows.
    """
    if not video_ids:
        return []
    placeholders = ", ".join("?" for _ in video_ids)
    params = tuple(video_ids)

    with get_connection() as conn:
        frame_paths = [
            row["frame_path"]
            for row in conn.execute(
                f"SELECT frame_path FROM frames WHERE video_id IN ({placeholders})",
                params,
            )
        ]
        conn.execute(f"DELETE FROM frames WHERE video_id IN ({placeholders})", params)
        conn.execute(
            f"DELETE FROM indexed_videos WHERE video_id IN ({placeholders})",
            params,
        )
        conn.execute(f"DELETE FROM detections WHERE video_id IN ({placeholders})", params)
        conn.execute(
            f"DELETE FROM detected_videos WHERE video_id IN ({placeholders})",
            params,
        )

        #shift remaining IDs down in ascending order so no ID collides
        old_ids = [
            row["faiss_id"]
            for row in conn.execute("SELECT faiss_id FROM frames ORDER BY faiss_id")
        ]
        conn.executemany(
            "UPDATE frames SET faiss_id = ? WHERE faiss_id = ?",
            [
                (new_id, old_id)
                for new_id, old_id in enumerate(old_ids)
                if new_id != old_id
            ],
        )

    return frame_paths


def get_frame_paths(video_id: str) -> list[str]:
    """Return the stored frame image paths of one video."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT frame_path FROM frames WHERE video_id = ? ORDER BY faiss_id",
            (video_id,),
        ).fetchall()
    return [row["frame_path"] for row in rows]


def is_video_indexed(video_id: str) -> bool:
    """Return True if the video's vectors are already in the FAISS index."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM indexed_videos WHERE video_id = ?",
            (video_id,),
        ).fetchone()
    return row is not None


def get_indexed_video_info() -> dict[str, dict]:
    """Return when each indexed video was indexed and its frame count, newest first."""
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT video_id, indexed_at, frame_count
            FROM indexed_videos
            ORDER BY indexed_at DESC
        """).fetchall()
    return {
        row["video_id"]: {"indexed_at": row["indexed_at"], "frame_count": row["frame_count"]}
        for row in rows
    }


def mark_video_indexed(video_id: str, frame_count: int) -> None:
    """Mark a video as indexed after its vectors have been saved."""
    with get_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO indexed_videos
                (video_id, indexed_at, frame_count)
            VALUES (?, ?, ?)
        """, (
            video_id,
            datetime.now(timezone.utc).isoformat(),
            frame_count,
        ))

def save_detections(
    records: list[Any],
    detections: list[list[Any]],
    model_name: str,
) -> None:
    """
    Save the YOLO detections of each frame and mark their videos as detected.
    Earlier detections of these videos are replaced, so a retry adds no duplicates.
    records: metadata of each frame
    detections: the Detection list of each frame, in the same order
    model_name: YOLO weights the detections came from
    """
    if len(records) != len(detections):
        raise ValueError(
            f"Detection lists {len(detections)} != frame records {len(records)}"
        )

    rows = []
    video_ids = set()
    for record, frame_detections in zip(records, detections):
        data = record_to_dict(record)
        video_ids.add(data["video_id"])
        for det in frame_detections:
            rows.append((
                data["frame_id"],
                data["video_id"],
                det.class_name,
                float(det.confidence),
                float(det.x1),
                float(det.y1),
                float(det.x2),
                float(det.y2),
            ))

    detected_at = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.executemany(
            "DELETE FROM detections WHERE video_id = ?",
            [(video_id,) for video_id in video_ids],
        )
        conn.executemany("""
            INSERT INTO detections (
                frame_id, video_id, class_name, confidence, x1, y1, x2, y2
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, rows)
        conn.executemany("""
            INSERT OR REPLACE INTO detected_videos (video_id, model_name, detected_at)
            VALUES (?, ?, ?)
        """, [(video_id, model_name, detected_at) for video_id in video_ids])


def get_undetected_videos(model_name: str) -> list[str]:
    """Return indexed videos not yet run through YOLO with this model."""
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT v.video_id
            FROM indexed_videos AS v
            LEFT JOIN detected_videos AS d
                ON v.video_id = d.video_id
            WHERE d.video_id IS NULL OR d.model_name != ?
            ORDER BY v.video_id
        """, (model_name,)).fetchall()
    return [row["video_id"] for row in rows]


def get_video_frame_records(video_id: str) -> list[dict]:
    """Return the frame metadata of one video in FAISS vector order."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT metadata_json FROM frames WHERE video_id = ? ORDER BY faiss_id",
            (video_id,),
        ).fetchall()
    return [json.loads(row["metadata_json"]) for row in rows]


def get_detected_classes(min_confidence: float = 0.0) -> dict[str, int]:
    """
    Every class YOLO detected at or above min_confidence, with the number of
    frames it appears in, most frequent first.
    """
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT class_name, COUNT(DISTINCT frame_id) AS frames
            FROM detections
            WHERE confidence >= ?
            GROUP BY class_name
            ORDER BY frames DESC, class_name
        """, (float(min_confidence),)).fetchall()
    return {row["class_name"]: int(row["frames"]) for row in rows}


def get_class_confidences(
    class_names: list[str],
    min_confidence: float = 0.0,
) -> list[tuple[int, str, float]]:
    """
    Return (faiss_id, class_name, highest confidence) for every frame that
    has at least one of these classes at or above min_confidence.
    """
    if not class_names:
        return []
    placeholders = ", ".join("?" for _ in class_names)
    with get_connection() as conn:
        rows = conn.execute(f"""
            SELECT f.faiss_id, d.class_name, MAX(d.confidence) AS confidence
            FROM detections AS d
            JOIN frames AS f ON f.frame_id = d.frame_id
            WHERE d.class_name IN ({placeholders}) AND d.confidence >= ?
            GROUP BY f.faiss_id, d.class_name
        """, (*class_names, float(min_confidence))).fetchall()
    return [
        (int(row["faiss_id"]), row["class_name"], float(row["confidence"]))
        for row in rows
    ]
