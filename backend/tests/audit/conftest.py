"""Shared setup for the audit tests: no test may leave a database open.

Why it matters: SQLite keeps a "-wal" and a "-shm" helper file next to a database while a connection is open. When the
last connection closes, it rewrites the database file and removes both. A connection that a test forgot is closed by
Python's garbage collector at a random later moment, so files change on disk in the middle of some other test.
"""

from __future__ import annotations

import gc
from pathlib import Path

import pytest


def left_open(folder: Path) -> list[str]:
    """Databases under ``folder`` that only a forgotten connection still holds open.

    Notes the "-wal" helper files, runs the garbage collector, and reports the ones that went away: those belonged to
    a connection that nobody closed. A database that is still open on purpose keeps its file and is not reported."""
    before = sorted(folder.rglob("*-wal"))
    if not before:
        return []
    gc.collect()
    return [p.relative_to(folder).as_posix() for p in before if not p.exists()]


@pytest.fixture
def databases_left_open():
    """The check itself, for the tests of the check."""
    return left_open


@pytest.fixture(autouse=True)
def no_database_left_open(tmp_path):
    """Fails the test that forgot to close a database, instead of a random later test."""
    yield
    forgotten = left_open(tmp_path)
    assert not forgotten, (
        f"this test left a database connection open: {', '.join(forgotten)}. "
        "Close it (connection.close(), or open it with the file's raw() helper, which closes after the test)."
    )
