from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config.loader import ConfigError
from app.main import AppSettings, create_app
from tests.api.fakes import FakeFactory


def _client(tmp_path, factory=None, autostart=True, loop=False, **kw) -> TestClient:
    settings = AppSettings(db_path=":memory:", autostart=autostart, loop_enabled=loop,
                           factory=factory or FakeFactory(), upload_dir=tmp_path / "uploads",
                           frontend_dist=tmp_path / "nodist", **kw)
    return TestClient(create_app(settings))


@pytest.fixture
def client(tmp_path):
    with _client(tmp_path) as c:
        yield c


def _err(resp, status: int, code: str | None = None) -> dict:
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert set(body["error"]) == {"code", "message", "detail"}
    if code:
        assert body["error"]["code"] == code
    return body["error"]


def test_health_and_config(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["schema_version"] == "1.0.0" and h["mode"] == "SIMULATOR"
    assert h["run_id"].startswith("run-") and h["vision"]["model_available"] is False
    c = client.get("/api/config").json()
    assert c["config_hash"] and c["config"]["ride_name"] and len(c["seat_ids"]) == 12
    assert client.get("/api/vision/status").json()["model_available"] is False


def test_catalogues(client):
    assert [s["id"] for s in client.get("/api/scenarios").json()] == ["all_clear", "gate_open"]
    assert client.get("/api/faults").json()[0]["id"] == "camera_freeze"


def test_autostart_snapshot_and_runs_list(client):
    snap = client.get("/api/runs/current").json()
    assert snap["station_state"] == "CHECKING" and snap["scenario_id"] == "all_clear"
    runs = client.get("/api/runs").json()
    assert len(runs) == 1 and runs[0]["run_id"] == snap["run_id"]


def test_no_active_run_structured_404(tmp_path):
    with _client(tmp_path, autostart=False) as c:
        _err(c.get("/api/runs/current"), 404, "NO_ACTIVE_RUN")
        _err(c.post("/api/runs/current/control", json={"action": "pause"}), 404, "NO_ACTIVE_RUN")


def test_start_run_and_validation_errors(client):
    r = client.post("/api/runs", json={"mode": "SIMULATOR", "scenario_id": "gate_open", "speed": 2})
    assert r.status_code == 201 and r.json()["scenario_id"] == "gate_open" and r.json()["speed"] == 2
    _err(client.post("/api/runs", json={"mode": "SIMULATOR", "scenario_id": "nope"}), 404, "SCENARIO_NOT_FOUND")
    _err(client.post("/api/runs", json={"mode": "SIMULATOR", "speed": 10}), 422, "VALIDATION_ERROR")
    _err(client.post("/api/runs", json={"mode": "BOGUS"}), 422, "VALIDATION_ERROR")


def test_video_run_rejected_when_vision_missing(client):
    err = _err(client.post("/api/runs", json={"mode": "VIDEO", "video_source": "sample:x"}), 503,
               "VISION_UNAVAILABLE")
    assert "setup_instructions" in err["detail"]
    assert client.get("/api/runs/current").json()["mode"] == "SIMULATOR"


def test_operator_actions_endpoint(client):
    r = client.post("/api/runs/current/operator-actions", json={"action_type": "DISPATCH"})
    assert r.status_code == 200 and r.json()["accepted"] is False
    r = client.post("/api/runs/current/operator-actions", json={"action_type": "CONFIRM_CLEAR", "timestamp": 1})
    assert r.json()["accepted"] is True and r.json()["action"]["timestamp"] != 1
    assert client.get("/api/runs/current").json()["station_state"] == "READY"
    r = client.post("/api/runs/current/operator-actions", json={"action_type": "DISPATCH"})
    assert r.json()["accepted"] is True
    assert client.get("/api/runs/current").json()["station_state"] == "DISPATCHING"


def test_override_without_reason_422(client):
    err = _err(client.post("/api/runs/current/operator-actions",
                           json={"action_type": "OVERRIDE", "target_id": "seat.C1-R1-S1.belt"}), 422,
               "REASON_REQUIRED")
    assert err["detail"]["field"] == "reason"
    _err(client.post("/api/runs/current/operator-actions",
                     json={"action_type": "FALSE_DETECTION_CONFIRMED", "target_id": "trk-1"}), 422, "REASON_REQUIRED")
    _err(client.post("/api/runs/current/operator-actions", json={"action_type": "NOPE"}), 422, "VALIDATION_ERROR")
    run_id = client.get("/api/runs/current").json()["run_id"]
    events = client.get(f"/api/runs/{run_id}/events").json()
    assert sum(e["event_type"] == "OPERATOR_ACTION_REJECTED" for e in events) == 2


def test_controls_and_faults(client):
    assert client.post("/api/runs/current/control", json={"action": "pause"}).json()["paused"] is True
    assert client.post("/api/runs/current/control", json={"action": "speed", "value": 0.5}).json()["speed"] == 0.5
    _err(client.post("/api/runs/current/control", json={"action": "speed", "value": 99}), 422, "INVALID_SPEED")
    _err(client.post("/api/runs/current/control", json={"action": "explode"}), 422, "VALIDATION_ERROR")
    assert client.post("/api/runs/current/control", json={"action": "reset"}).status_code == 200
    r = client.post("/api/runs/current/faults", json={"preset_id": "camera_freeze"})
    assert r.status_code == 200 and r.json()["ok"]
    _err(client.post("/api/runs/current/faults", json={"preset_id": "nope"}), 404, "FAULT_PRESET_NOT_FOUND")
    _err(client.post("/api/runs/current/faults", json={}), 422, "FAULT_SPEC_REQUIRED")
    assert client.delete("/api/runs/current/faults").json()["ok"]


def test_the_browser_keeps_no_copy_of_pictures_and_live_data(client):
    """Chrome wrote an opened evidence picture to its own folder, where deleting the demo's data does not reach it."""
    run_id = client.get("/api/runs/current").json()["run_id"]
    client.app.state.ctx.db.insert_snapshot("seen", run_id, 1, 1.0, "{}", b"\xff\xd8jpeg")
    assert client.get(f"/api/runs/{run_id}/snapshots/seen.jpg").content == b"\xff\xd8jpeg"
    for path in ("snapshots/seen.jpg", "snapshots/seen", "export.json", "report.html", "events", "snapshots/missing"):
        assert client.get(f"/api/runs/{run_id}/{path}").headers["cache-control"] == "no-store", path
    assert client.get("/api/health").headers.get_list("cache-control") == ["no-store"]


def test_events_snapshots_export_report_verify(client):
    client.post("/api/runs/current/operator-actions", json={"action_type": "CONFIRM_CLEAR"})
    run_id = client.get("/api/runs/current").json()["run_id"]
    events = client.get(f"/api/runs/{run_id}/events").json()
    assert events[0]["event_type"] == "RUN_STARTED"
    assert [e["seq"] for e in client.get(f"/api/runs/{run_id}/events?after_seq=2&limit=2").json()] == [3, 4]
    sid = next(e["snapshot_id"] for e in events if e["snapshot_id"])
    snap = client.get(f"/api/runs/{run_id}/snapshots/{sid}")
    assert snap.status_code == 200 and snap.json()["run_id"] == run_id
    _err(client.get(f"/api/runs/{run_id}/snapshots/{sid}.jpg"), 404, "SNAPSHOT_IMAGE_NOT_FOUND")
    _err(client.get(f"/api/runs/{run_id}/snapshots/missing"), 404, "SNAPSHOT_NOT_FOUND")
    exp = client.get(f"/api/runs/{run_id}/export.json").json()
    assert exp["chain_verification"]["ok"] and exp["config"]["ride_name"]
    html = client.get(f"/api/runs/{run_id}/report.html")
    assert html.headers["content-type"].startswith("text/html") and "Not a certified safety system" in html.text
    v = client.get(f"/api/runs/{run_id}/verify").json()
    assert v["ok"] is True and v["first_bad_seq"] is None and v["event_count"] == len(events)
    _err(client.get("/api/runs/run-missing/events"), 404, "RUN_NOT_FOUND")


def test_verify_detects_tampering_via_api(client):
    run_id = client.get("/api/runs/current").json()["run_id"]
    db = client.app.state.ctx.db
    ev = db.get_event_dicts(run_id)[1]
    ev["summary"] = "edited"
    import json

    db._tamper_event_json(run_id, 2, json.dumps(ev))
    got = client.get(f"/api/runs/{run_id}/verify").json()
    assert got == {**got, "run_id": run_id, "ok": False, "status": "failed", "first_bad_seq": 2,
                   "event_count": len(db.get_event_dicts(run_id))}


def test_upload_validation(tmp_path):
    with _client(tmp_path, max_upload_bytes=1024) as c:
        ok = c.post("/api/video/upload", files={"file": ("my clip.mp4", b"\x00" * 100, "video/mp4")})
        assert ok.status_code == 201 and ok.json()["size_bytes"] == 100
        assert (tmp_path / "uploads" / ok.json()["filename"]).exists()
        _err(c.post("/api/video/upload", files={"file": ("evil.exe", b"MZ", "application/octet-stream")}), 415,
             "UNSUPPORTED_VIDEO_TYPE")
        _err(c.post("/api/video/upload", files={"file": ("big.webm", b"\x00" * 2048, "video/webm")}), 413,
             "UPLOAD_TOO_LARGE")
        _err(c.post("/api/video/upload", files={"file": ("empty.mov", b"", "video/quicktime")}), 422, "EMPTY_UPLOAD")
        assert len(list((tmp_path / "uploads").iterdir())) == 1


def test_mjpeg_404_outside_video_and_streams_in_video(tmp_path, client):
    _err(client.get("/api/video/stream.mjpg"), 404, "NOT_VIDEO_MODE")
    with _client(tmp_path, factory=FakeFactory(vision_available=True), autostart=False) as c:
        r = c.post("/api/runs", json={"mode": "VIDEO", "video_source": "sample:clip"})
        assert r.status_code == 201 and r.json()["video_stream_url"] == "/api/video/stream.mjpg"
        s = c.get("/api/video/stream.mjpg?max_frames=1")
        assert s.headers.get_list("cache-control") == ["no-cache, no-store"]  # its own, and not a second one
        assert s.headers["content-type"].startswith("multipart/x-mixed-replace")
        assert b"--frame" in s.content and b"\xff\xd8" in s.content


def test_websocket_first_message_is_snapshot(client):
    with client.websocket_connect("/ws/stream") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "snapshot" and msg["data"]["station_state"] == "CHECKING"
        assert client.app.state.ctx.manager.hub.client_count == 1
        client.post("/api/runs/current/operator-actions", json={"action_type": "CONFIRM_CLEAR"})
        kinds = set()
        for _ in range(6):
            m = ws.receive_json()
            kinds.add(m["type"])
            if m["type"] == "snapshot" and m["data"]["station_state"] == "READY":
                break
        assert "event" in kinds
        ws.send_text("ping")
    import time

    for _ in range(50):
        if client.app.state.ctx.manager.hub.client_count == 0:
            break
        time.sleep(0.02)
    assert client.app.state.ctx.manager.hub.client_count == 0  # disconnect handled


def test_websocket_streams_with_live_loop(tmp_path):
    with _client(tmp_path, loop=True) as c, c.websocket_connect("/ws/stream") as ws:
        first = ws.receive_json()
        frames = {first["data"]["frame_id"]}
        for _ in range(30):
            m = ws.receive_json()
            if m["type"] == "snapshot":
                frames.add(m["data"]["frame_id"])
            if len(frames) >= 3:
                break
        assert len(frames) >= 3


def test_websocket_idle_without_run(tmp_path):
    with _client(tmp_path, autostart=False) as c, c.websocket_connect("/ws/stream") as ws:
        assert ws.receive_json()["type"] == "idle"


def test_invalid_config_fails_loudly(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("config_version: x\nride_name: y\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        create_app(AppSettings(config_path=bad, db_path=":memory:", autostart=False))
    with pytest.raises(ConfigError):
        create_app(AppSettings(config_path=tmp_path / "missing.yaml", db_path=":memory:", autostart=False))


def test_unknown_route_structured_404(client):
    _err(client.get("/api/nope"), 404, "NOT_FOUND")


def test_spa_fallback_serves_frontend(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>", encoding="utf-8")
    (dist / "assets" / "a.js").write_text("console.log(1)", encoding="utf-8")
    settings = AppSettings(db_path=":memory:", autostart=False, factory=FakeFactory(), frontend_dist=dist)
    with TestClient(create_app(settings)) as c:
        assert c.get("/").text == "<html>app</html>"
        assert c.get("/runs/abc").text == "<html>app</html>"
        assert c.get("/assets/a.js").text == "console.log(1)"
        assert c.get("/api/health").json()["status"] == "ok"
        _err(c.get("/api/does-not-exist"), 404)


def test_the_browser_asks_for_a_new_screen_at_every_visit(tmp_path):
    """After an update Chrome went on showing the old screen, without asking the new app for it."""
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    for name in ("index.html", "logo.svg", "assets/a-1f2e.js"):
        (dist / name).write_text("x", encoding="utf-8")
    settings = AppSettings(db_path=":memory:", autostart=False, factory=FakeFactory(), frontend_dist=dist)
    with TestClient(create_app(settings)) as c:
        for page in ("/", "/?view=bench", "/index.html", "/runs/abc", "/logo.svg"):
            assert c.get(page).headers.get("cache-control") == "no-cache", page
        assert "cache-control" not in c.get("/assets/a-1f2e.js").headers  # its name changes with its content


def test_cors_allows_vite_dev_origin(client):
    r = client.options("/api/health", headers={"Origin": "http://localhost:5173",
                                               "Access-Control-Request-Method": "GET"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
