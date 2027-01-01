"""The screen's view of the pass counter that runs beside the app."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.api import routes_ride_watch as rw
from app.main import AppSettings, create_app

GOOD = {"name": "coaster", "source": "camera", "running": True, "updated": 1000.0, "passes": 3}


def _write(folder, name, data):
    (folder / f"{name}.live.json").write_text(data if isinstance(data, str) else json.dumps(data))


def test_running_only_while_the_tool_writes(tmp_path):
    _write(tmp_path, "coaster", GOOD)
    assert rw.read_watches(tmp_path, 1003.0)[0].running
    assert not rw.read_watches(tmp_path, 1030.0)[0].running  # closed without a word
    assert not rw.read_watches(tmp_path, 900.0)[0].running  # the clock was set back
    assert rw.read_watches(tmp_path, 1000.0 + 13 * 3600) == []


def test_a_broken_file_hides_only_itself(tmp_path):
    _write(tmp_path, "a", "{half")
    _write(tmp_path, "b", {**GOOD, "word": "SAFE"})
    _write(tmp_path, "c", "x" * 20_000)
    _write(tmp_path, "d", GOOD)
    assert [w.name for w in rw.read_watches(tmp_path, 1000.0)] == ["coaster"]


def test_the_route(tmp_path, monkeypatch):
    monkeypatch.setattr(rw, "FOLDER", tmp_path / "none yet")
    app = create_app(AppSettings(db_path=":memory:", autostart=False, loop_enabled=False))
    with TestClient(app) as c:
        assert c.get("/api/ride-watch").json() == []
        monkeypatch.setattr(rw, "FOLDER", tmp_path)
        _write(tmp_path, "coaster", {**GOOD, "updated": rw.time.time()})
        (w,) = c.get("/api/ride-watch").json()
    assert w["running"] and w["passes"] == 3
