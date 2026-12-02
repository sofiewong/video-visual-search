from __future__ import annotations

from pathlib import Path

import pytest

import src.database as database


@pytest.fixture(autouse=True)
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the SQLite metadata DB at a temp file so tests never touch real data."""
    db_path = tmp_path / "test_metadata.db"
    monkeypatch.setattr(database, "DB_PATH", db_path)
    database.initialize_database()
    return db_path


@pytest.fixture(autouse=True)
def no_reference_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """Search ignores data/reference unless a test provides its own reference frames."""
    import src.search as search

    monkeypatch.setattr(search, "load_reference_embeddings", lambda *args, **kwargs: None)


@pytest.fixture(autouse=True)
def fake_default_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never download YOLO weights in tests: the default detector is a fake."""
    import src.index_builder as index_builder
    from tests.helpers import FakeDetector

    monkeypatch.setattr(index_builder, "_default_detector", lambda *args, **kwargs: FakeDetector())
