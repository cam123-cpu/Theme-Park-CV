"""Tests of the check in conftest.py that no audit test leaves a database open."""

from __future__ import annotations

import gc
import sqlite3
from pathlib import Path

import pytest


def _open_and_write(db: Path) -> sqlite3.Connection:
    c = sqlite3.connect(str(db))
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("CREATE TABLE t (x)")
    c.commit()
    return c


@pytest.fixture
def no_automatic_collection():
    """Keeps Python from tidying up on its own, so the forgotten connection is still there when the check looks."""
    was_on = gc.isenabled()
    gc.disable()
    yield
    if was_on:
        gc.enable()


def test_a_forgotten_connection_is_reported(tmp_path, databases_left_open, no_automatic_collection):
    holder = [_open_and_write(tmp_path / "a.sqlite3")]
    holder.append(holder)  # a reference cycle: only the garbage collector can free it now
    del holder
    assert (tmp_path / "a.sqlite3-wal").exists()
    assert databases_left_open(tmp_path) == ["a.sqlite3-wal"]
    assert databases_left_open(tmp_path) == []  # the check closed it, so nothing is left for a later test


def test_a_closed_connection_is_not_reported(tmp_path, databases_left_open):
    _open_and_write(tmp_path / "b.sqlite3").close()
    assert not (tmp_path / "b.sqlite3-wal").exists()
    assert databases_left_open(tmp_path) == []


def test_a_connection_still_in_use_is_not_reported(tmp_path, databases_left_open):
    c = _open_and_write(tmp_path / "c.sqlite3")
    try:
        assert databases_left_open(tmp_path) == []
        assert (tmp_path / "c.sqlite3-wal").exists()
    finally:
        c.close()


def test_a_database_in_a_subfolder_is_found(tmp_path, databases_left_open, no_automatic_collection):
    (tmp_path / "run").mkdir()
    holder = [_open_and_write(tmp_path / "run" / "d.sqlite3")]
    holder.append(holder)
    del holder
    assert databases_left_open(tmp_path) == ["run/d.sqlite3-wal"]
