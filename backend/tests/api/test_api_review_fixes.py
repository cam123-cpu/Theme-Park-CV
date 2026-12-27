"""Regression tests for the independent code-review findings (H1-H3, M1-M6, L1-L7)."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from app.audit.events import GENESIS_HASH, AuditLog, compute_hash, verify_chain
from app.audit.export import CONFIRMATION_DISABLED_LINE, build_export, limitations_for
from app.audit.report import render_html_report
from app.domain.models import (
    AuditEventType,
    DispatchDecision,
    EvidenceSource,
    OperatorAction,
    OperatorActionType,
    StationState,
)
from app.main import AppSettings, create_app
from app.runtime.clock import ManualClock
from app.runtime.errors import RuntimeApiError
from app.runtime.factories import VideoSourcePolicy
from app.runtime.run_manager import RunManager, RunRequest
from app.runtime.stream import StreamHub
from tests.api.fakes import FakeFactory

SYS = EvidenceSource.SYSTEM_HEALTH


# ------------------------------------------------------------------ helpers
def _client(tmp_path, factory=None, autostart=False, loop=False, **kw) -> TestClient:
    settings = AppSettings(db_path=":memory:", autostart=autostart, loop_enabled=loop,
                           factory=factory or FakeFactory(), upload_dir=tmp_path / "uploads",
                           frontend_dist=tmp_path / "nodist", **kw)
    return TestClient(create_app(settings), raise_server_exceptions=False)


def _manual(client) -> RunManager:
    m = client.app.state.ctx.manager
    m.clock_factory = lambda s: ManualClock(start=1000.0, speed=s)
    return m


def _step(manager, dt: float = 0.1, n: int = 1):
    for _ in range(n):
        manager.run.clock.advance(dt)
        manager.tick()


def _act(t: OperatorActionType, **kw) -> OperatorAction:
    return OperatorAction(action_type=t, timestamp=0.0, **kw)


def _types(run):
    return [e.event_type for e in run.audit.events]


def _err(resp, status: int, code: str | None = None) -> dict:
    assert resp.status_code == status, resp.text
    body = resp.json()
    if code:
        assert body["error"]["code"] == code, body
    return body["error"]


# ======================================================================= H1
def test_h1_operator_text_validation_rejects_control_surrogate_and_long(tmp_path):
    with _client(tmp_path) as c:
        m = _manual(c)
        c.post("/api/runs", json={"mode": "SIMULATOR"})
        before = len(m.run.audit)
        _err(c.post("/api/runs/current/operator-actions",
                    json={"action_type": "CONFIRM_CLEAR", "operator_id": "op\u0001"}), 422, "VALIDATION_ERROR")
        _err(c.post("/api/runs/current/operator-actions",
                    json={"action_type": "OVERRIDE", "target_id": "x", "reason": "r" * 501}), 422)
        _err(c.post("/api/runs/current/operator-actions",
                    json={"action_type": "CONFIRM_CLEAR", "operator_id": "o" * 65}), 422)
        raw = b'{"action_type":"CONFIRM_CLEAR","operator_id":"op\\ud800"}'
        _err(c.post("/api/runs/current/operator-actions", content=raw,
                    headers={"content-type": "application/json"}), 422)
        assert len(m.run.audit) == before and not m.run.sm.operator_confirmed


def test_h1_runtime_validation_rejects_surrogates_for_scripted_actions(manager):
    manager.start_run(RunRequest())
    with pytest.raises(RuntimeApiError) as e:
        manager.operator_action(_act(OperatorActionType.ACKNOWLEDGE, operator_id="op\ud800"))
    assert e.value.code == "INVALID_TEXT"
    assert _types(manager.run)[-1] == AuditEventType.OPERATOR_ACTION_REJECTED
    assert verify_chain(manager.db.get_event_dicts(manager.run.run_id))[0]


def test_h1_canonical_json_is_ascii_and_survives_surrogates():
    log = AuditLog("run-x", "cfg")
    ev = log.append(AuditEventType.SYSTEM_HEALTH, "Station A → B \ud800", timestamp=1.0, source=SYS,
                    source_version="v", data={"k\ud801": "v\udc00", "arrow": "→"})
    body = ev.model_dump(mode="json")
    body.pop("hash")
    for k in ("key_id", "snapshot_sha256", "jpeg_sha256"):  # legacy format: null integrity fields omitted
        assert body.pop(k) is None
    expected = hashlib.sha256((GENESIS_HASH + json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)).encode()).hexdigest()
    assert ev.hash == expected
    stored = json.loads(ev.model_dump_json())  # what SQLite holds
    assert verify_chain([stored]) == (True, None)


def test_h1_legacy_non_ascii_hashes_still_verify():
    body = {"seq": 1, "run_id": "r", "timestamp": 1.0, "frame_id": None, "event_type": "SYSTEM_HEALTH",
            "source": "SYSTEM_HEALTH", "summary": "A → B", "data": {}, "source_version": "v",
            "config_hash": "c", "snapshot_id": None, "prev_hash": GENESIS_HASH}
    legacy = hashlib.sha256((GENESIS_HASH + json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)).encode()).hexdigest()
    assert verify_chain([{**body, "hash": legacy}]) == (True, None)
    assert verify_chain([{**body, "summary": "edited", "hash": legacy}]) == (False, 1)


def test_h1_audit_failure_after_mutation_forces_fault(manager, factory):
    manager.start_run(RunRequest())
    run = manager.run
    _step(manager, n=2)
    assert run.sm.state == StationState.CHECKING
    real_append = run.audit.append

    def failing(event_type, *a, **kw):
        if event_type == AuditEventType.OPERATOR_ACTION:
            raise OSError("disk full")
        return real_append(event_type, *a, **kw)

    run.audit.append = failing
    with pytest.raises(RuntimeApiError) as e:
        manager.operator_action(_act(OperatorActionType.CONFIRM_CLEAR))
    assert e.value.code == "AUDIT_FAILURE" and e.value.status == 500
    # The confirmation did not stand silently: the station is in FAULT and confirmation revoked.
    assert run.sm.state == StationState.FAULT and not run.sm.operator_confirmed
    health = [ev for ev in run.audit.events if ev.event_type == AuditEventType.SYSTEM_HEALTH]
    assert any("could not be audited" in ev.summary for ev in health)
    run.audit.append = real_append
    # While the runtime fault is active, CONFIRM_CLEAR is refused (and audited).
    res = manager.operator_action(_act(OperatorActionType.CONFIRM_CLEAR))
    assert not res.accepted and "Runtime fault" in res.message
    _step(manager, n=3)
    assert not run.runtime_faults and run.sm.state == StationState.CHECKING
    assert any("Runtime recovered" in ev.summary for ev in run.audit.events)
    assert verify_chain(manager.db.get_event_dicts(run.run_id))[0]


# ======================================================================= H2
def test_h2_nan_in_audit_data_hashes_as_stored(tmp_path):
    with _client(tmp_path) as c:
        c.post("/api/runs", json={"mode": "SIMULATOR"})
        run = c.app.state.ctx.manager.run
        ev = run.record(AuditEventType.SYSTEM_HEALTH, "nan fps", run.clock.now(),
                        data={"fps": float("nan"), "lat": [float("inf"), 1.5]})
        assert ev.data == {"fps": None, "lat": [None, 1.5]}
        got = c.get(f"/api/runs/{run.run_id}/verify").json()
        assert got["ok"] is True and got["status"] == "ok"


@pytest.mark.parametrize("path,body", [
    ("/api/runs/current/control", '{"action":"speed","value":NaN}'),
    ("/api/runs/current/faults", '{"command":{"type":"command","action":"set_gate","params":{"x":Infinity}}}'),
    ("/api/runs/current/operator-actions", '{"action_type":"ACKNOWLEDGE","timestamp":NaN}'),
    ("/api/runs", '{"mode":"SIMULATOR","speed":NaN}'),
])
def test_h2_non_finite_numbers_rejected_in_request_bodies(tmp_path, path, body):
    with _client(tmp_path) as c:
        c.post("/api/runs", json={"mode": "SIMULATOR"})
        n = len(c.app.state.ctx.manager.run.audit)
        _err(c.post(path, content=body, headers={"content-type": "application/json"}), 422, "VALIDATION_ERROR")
        assert len(c.app.state.ctx.manager.run.audit) == n


# ======================================================================= H3
def test_h3_first_tick_failure_faults_and_loop_still_runs(tmp_path):
    f = FakeFactory()
    with _client(tmp_path, factory=f, loop=True) as c:
        orig = f.create_source
        calls = {"n": 0}

        def flaky_source(*a, **k):
            s = orig(*a, **k)
            real = s.next_frame

            def nf(now):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("transient decode failure")
                return real(now)

            s.next_frame = nf
            return s

        f.create_source = flaky_source
        r = c.post("/api/runs", json={"mode": "SIMULATOR"})
        assert r.status_code == 201 and r.json()["station_state"] == "FAULT"
        m = c.app.state.ctx.manager
        assert m._task is not None and not m._task.done()
        run = m.run
        assert any(e.event_type == AuditEventType.SYSTEM_HEALTH and "tick failed" in e.summary
                   for e in run.audit.events)
        deadline = time.time() + 3
        while time.time() < deadline and run.frames < 3:
            time.sleep(0.05)
        assert run.frames >= 3  # the loop kept ticking after the failed first tick


def test_h3_l6_component_failure_closes_source_and_keeps_previous_run(manager, factory):
    manager.start_run(RunRequest())
    first = manager.run

    def boom(cfg):
        raise RuntimeError("sm broken")

    factory.create_state_machine = boom
    with pytest.raises(RuntimeError):
        manager.start_run(RunRequest())
    assert manager.run is first and factory.source.closed and not first.source.closed


# ======================================================================= M1
def test_m1_evidence_store_failure_does_not_lose_transition_audit(manager, factory, db):
    manager.start_run(RunRequest())
    _step(manager, n=2)
    factory.evaluator.decision = DispatchDecision.HOLD

    def fail(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    db.insert_snapshot = fail
    _step(manager)
    run = manager.run
    tail = [e for e in run.audit.events if e.seq > run.audit.last_seq - 4]
    kinds = [e.event_type for e in tail]
    assert AuditEventType.STATE_TRANSITION in kinds and AuditEventType.DECISION_CHANGED in kinds
    assert any("Evidence snapshot could not be stored" in e.summary for e in run.audit.events)
    assert run.sm.state == StationState.HOLD


def test_m1_tick_exception_forces_fault_throttled_and_blocks_confirm(manager, factory):
    manager.start_run(RunRequest())
    run = manager.run
    _step(manager, n=2)

    def broken(now):
        raise ValueError("sm tick exploded")

    real_tick = run.sm.tick
    run.sm.tick = broken
    _step(manager, n=5)
    assert run.sm.state == StationState.FAULT and "tick" in run.runtime_faults
    reports = [e for e in run.audit.events
               if e.event_type == AuditEventType.SYSTEM_HEALTH and "Runtime tick failed" in e.summary]
    assert len(reports) == 1  # throttled
    res = manager.operator_action(_act(OperatorActionType.CONFIRM_CLEAR))
    assert not res.accepted
    run.sm.tick = real_tick
    _step(manager, n=3)
    assert not run.runtime_faults and run.sm.state == StationState.CHECKING


def test_m1_db_persistence_failure_degrades_faults_and_recovers_without_gaps(manager, factory, db):
    manager.start_run(RunRequest())
    run = manager.run
    _step(manager, n=2)
    real = db.append_event

    def down(ev):
        raise sqlite3.OperationalError("disk I/O error")

    db.append_event = down
    factory.evaluator.decision = DispatchDecision.HOLD  # produce audit events
    _step(manager, n=2)
    assert "audit_persist" in run.runtime_faults and run.degraded
    assert run.sm.state == StationState.FAULT
    assert run.unpersisted_count > 0
    assert any("Audit persistence failed" in e.summary for e in run.audit.events)
    # While degraded the stored log visibly lags the live tail (verify reports it).
    report = manager.db.get_event_dicts(run.run_id)
    assert report[-1]["seq"] < run.audit.last_seq
    db.append_event = real
    _step(manager, n=3)
    assert run.unpersisted_count == 0 and "audit_persist" not in run.runtime_faults
    stored = db.get_event_dicts(run.run_id)
    assert [e["seq"] for e in stored] == list(range(1, run.audit.last_seq + 1))
    assert verify_chain(stored)[0]
    assert any("Audit persistence recovered" in e.summary for e in run.audit.events)


@pytest.mark.parametrize("words, named", [("database or disk is full", True), ("disk I/O error", False)])
def test_a_full_disk_is_named_in_the_fault_and_the_checks_come_back(manager, factory, db, words, named):
    """The person at the screen has to know what to do: "runtime error" does not say that the disk is full."""
    manager.start_run(RunRequest())
    _step(manager, n=2)
    real = db.append_event

    def full(ev):
        raise sqlite3.OperationalError(words)

    db.append_event = full
    factory.evaluator.decision = DispatchDecision.HOLD  # something new to write down
    _step(manager, n=2)
    result = manager.run.last_result
    assert result.decision == DispatchDecision.FAULT
    top = result.blocking_reasons[0]
    assert ("disk is full" in top.title) == named
    assert ("Free up space" in top.recommended_action) == named
    db.append_event = real
    _step(manager, n=3)
    assert manager.run.last_result.decision == DispatchDecision.HOLD
    assert not manager.run.runtime_faults


def test_m1_verify_notes_gap_while_persistence_lags(tmp_path):
    with _client(tmp_path) as c:
        m = _manual(c)
        c.post("/api/runs", json={"mode": "SIMULATOR"})
        db = c.app.state.ctx.db
        real = db.append_event
        db.append_event = lambda ev: (_ for _ in ()).throw(sqlite3.OperationalError("locked"))
        c.app.state.ctx.manager.factory.evaluator.decision = DispatchDecision.HOLD
        _step(m, n=2)
        got = c.get(f"/api/runs/{m.run.run_id}/verify").json()
        assert got["ok"] is False and any("missing from the end" in p for p in got["problems"])
        db.append_event = real


# ======================================================================= M2 / L5
def test_m2_upload_requires_length_and_rejects_declared_oversize(tmp_path):
    with _client(tmp_path, max_upload_bytes=1024) as c:
        def gen():
            yield b"x" * 10

        _err(c.post("/api/video/upload", content=gen(), headers={"content-type": "multipart/form-data; boundary=b"}),
             411, "LENGTH_REQUIRED")
        _err(c.post("/api/video/upload", content=b"x" * 100,
                    headers={"content-type": "multipart/form-data; boundary=b", "content-length": str(10**9)}),
             413, "UPLOAD_TOO_LARGE")
        _err(c.post("/api/video/upload", content=b"abc", headers={"content-type": "application/octet-stream"}),
             415, "MULTIPART_REQUIRED")
        _err(c.post("/api/video/upload", files={"big": ("big.mp4", b"\0" * 10, "video/mp4")}), 422, "FILE_REQUIRED")
        # streaming limit (declared length within overhead allowance, actual file over the limit)
        _err(c.post("/api/video/upload", files={"file": ("big.mp4", b"\0" * 4096, "video/mp4")}), 413)
        assert not (tmp_path / "uploads").exists() or not list((tmp_path / "uploads").iterdir())


def test_l5_m6_uploads_unique_and_return_upload_source(tmp_path):
    f = FakeFactory(vision_available=True)
    seen = []
    orig = f.create_source

    def spy(cfg, mode, cam, scen, vs, seed):
        seen.append(vs)
        return orig(cfg, mode, cam, scen, vs, seed)

    f.create_source = spy
    with _client(tmp_path, factory=f) as c:
        a = c.post("/api/video/upload", files={"file": ("../../clip.mp4", b"\1" * 10, "video/mp4")}).json()
        b = c.post("/api/video/upload", files={"file": ("../../clip.mp4", b"\2" * 10, "video/mp4")}).json()
        assert a["filename"] != b["filename"]
        assert a["video_source"] == f"upload:{a['filename']}" and "path" not in a
        files = sorted(p.name for p in (tmp_path / "uploads").iterdir())
        assert files == sorted([a["filename"], b["filename"]])
        r = c.post("/api/runs", json={"mode": "VIDEO", "video_source": a["video_source"]})
        assert r.status_code == 201, r.text
        run = c.app.state.ctx.manager.run
        assert run.video_source == a["video_source"]  # canonical, no server path in the audit
        assert seen[-1] == str((tmp_path / "uploads" / a["filename"]).resolve())


# ======================================================================= M3
def test_m3_tail_truncation_and_missing_run_ended_detected(tmp_path):
    f = FakeFactory()
    with _client(tmp_path, factory=f) as c:
        rid = c.post("/api/runs", json={"mode": "SIMULATOR"}).json()["run_id"]
        m = c.app.state.ctx.manager
        f.evaluator.decision = DispatchDecision.HOLD
        m.tick()
        c.delete("/api/runs/current")
        db = c.app.state.ctx.db
        ok = c.get(f"/api/runs/{rid}/verify").json()
        assert ok["ok"] is True and ok["expected_last_seq"] == db.count_events(rid)
        n = db.count_events(rid)
        with db._lock:
            db._conn.execute("DELETE FROM events WHERE run_id=? AND seq>?", (rid, n - 3))
            db._conn.commit()
        got = c.get(f"/api/runs/{rid}/verify").json()
        assert got["ok"] is False and got["status"] == "failed" and got["first_bad_seq"] == n - 2
        assert any("RUN_ENDED" in p for p in got["problems"])
        ex = c.get(f"/api/runs/{rid}/export.json").json()
        assert ex["chain_verification"]["ok"] is False and ex["run"]["chain_valid"] is False


def test_m3_tail_anchor_written_on_end(manager, db):
    manager.start_run(RunRequest())
    rid = manager.run.run_id
    last = manager.stop_run("done")
    seq, h = db.get_run_tail(rid)
    assert seq == last.events and h == db.get_event_dicts(rid)[-1]["hash"]
    assert db.get_event_dicts(rid)[-1]["event_type"] == "RUN_ENDED"


# ======================================================================= M4
@pytest.mark.parametrize("command,code", [
    ({"type": "command", "action": "operator_action", "params": {"action_type": "ACKNOWLEDGE"}},
     "FAULT_COMMAND_NOT_ALLOWED"),
    ({"type": "load_scenario", "scenario_id": "gate_open"}, "FAULT_COMMAND_NOT_ALLOWED"),
    ({"type": "resolve_article", "object_id": "a", "resolution": "removed"}, "FAULT_COMMAND_NOT_ALLOWED"),
    ({"type": "clear_faults"}, "FAULT_COMMAND_NOT_ALLOWED"),
    ({"type": "command", "action": "set_gate", "params": {}, "extra": 1}, "FAULT_COMMAND_INVALID"),
])
def test_m4_fault_endpoint_allowlist(tmp_path, command, code):
    f = FakeFactory()
    with _client(tmp_path, factory=f) as c:
        c.post("/api/runs", json={"mode": "SIMULATOR"})
        _err(c.post("/api/runs/current/faults", json={"command": command}), 422, code)
        assert f.source.controls == []


def test_m4_fault_vocabulary_command_allowed(tmp_path):
    f = FakeFactory()
    with _client(tmp_path, factory=f) as c:
        c.post("/api/runs", json={"mode": "SIMULATOR"})
        cmd = {"type": "command", "action": "set_gate", "params": {"gate": "G1", "state": "OPEN"}}
        assert c.post("/api/runs/current/faults", json={"command": cmd}).status_code == 200
        assert f.source.controls[-1] == cmd


# ======================================================================= M5
def test_m5_stream_never_drops_events_and_coalesces_snapshots():
    async def scenario():
        hub = StreamHub()
        client = hub.register()
        for i in range(300):
            hub.publish({"type": "event", "data": {"seq": i + 1}})
            hub.publish({"type": "snapshot", "data": {"n": i}})
        out = []
        while client.qsize():
            out.append(await client.get())
        return out

    out = asyncio.run(scenario())
    events = [m["data"]["seq"] for m in out if m["type"] == "event"]
    snaps = [m for m in out if m["type"] == "snapshot"]
    assert events == list(range(1, 301))
    assert len(snaps) == 1 and snaps[0]["data"]["n"] == 299


def test_m5_overflowed_client_is_flagged_not_silently_dropped():
    async def scenario():
        hub = StreamHub(max_backlog=10)
        client = hub.register()
        for i in range(11):
            hub.publish({"type": "event", "data": {"seq": i}})
        with pytest.raises(OverflowError):
            await client.get()
        return client.overflowed

    assert asyncio.run(scenario())


# ======================================================================= M6
def test_m6_video_source_policy(tmp_path):
    p = VideoSourcePolicy(upload_dir=tmp_path, allow_webcam=False)
    assert p.normalize("sample:synthetic_station") == "sample:synthetic_station"
    assert p.normalize("upload:clip.mp4") == "upload:clip.mp4"
    assert p.factory_argument("upload:clip.mp4") == str((tmp_path / "clip.mp4").resolve())
    for bad in ["C:/Windows/win.ini", "/etc/passwd", "sample:../x", "sample:C:foo", "upload:../x.mp4",
                "upload:..", "upload:a/b.mp4", "clip.mp4", "webcam:x"]:
        with pytest.raises(RuntimeApiError) as e:
            p.normalize(bad)
        assert e.value.code == "INVALID_VIDEO_SOURCE", bad
    with pytest.raises(RuntimeApiError) as e:
        p.normalize("webcam:0")
    assert e.value.status == 403
    assert VideoSourcePolicy(upload_dir=tmp_path, allow_webcam=True).normalize("webcam:0") == "webcam:0"


def test_m6_api_rejects_server_paths(tmp_path):
    with _client(tmp_path, factory=FakeFactory(vision_available=True), allow_webcam=False) as c:
        _err(c.post("/api/runs", json={"mode": "VIDEO", "video_source": "C:/Windows/win.ini"}), 422,
             "INVALID_VIDEO_SOURCE")
        _err(c.post("/api/runs", json={"mode": "VIDEO", "video_source": "webcam:0"}), 403, "WEBCAM_DISABLED")


# ======================================================================= L1
def test_l1_paused_heartbeat_snapshot(manager):
    manager.start_run(RunRequest())
    run = manager.run
    run.clock.pause()
    calls = []
    real = run.refresh_snapshot
    run.refresh_snapshot = lambda now, publish=True: calls.append(now) or real(now, publish)
    manager._last_heartbeat = 0.0
    manager.tick()
    manager.tick()
    assert len(calls) == 1 and run.snapshot.paused is True
    manager._last_heartbeat = 0.0
    manager.tick()
    assert len(calls) == 2


# ======================================================================= L2
def test_l2_events_tail_returns_newest(tmp_path):
    with _client(tmp_path) as c:
        m = _manual(c)
        rid = c.post("/api/runs", json={"mode": "SIMULATOR"}).json()["run_id"]
        for _ in range(5):
            m.run.record(AuditEventType.SYSTEM_HEALTH, "x", m.run.clock.now())
        last = m.run.audit.last_seq
        got = [e["seq"] for e in c.get(f"/api/runs/{rid}/events?tail=3").json()]
        assert got == [last - 2, last - 1, last]


# ======================================================================= L3
def test_l3_websocket_origin_check(tmp_path):
    from starlette.websockets import WebSocketDisconnect

    # "testserver" is the TestClient Host; same-origin needs the host name to be allowed (L3).
    with _client(tmp_path, autostart=True, allowed_hosts=["testserver"]) as c:
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("/ws/stream", headers={"origin": "http://evil.example"}) as ws:
                ws.receive_json()
        for origin in ("http://localhost:5173", "http://testserver", None):
            headers = {"origin": origin} if origin else {}
            with c.websocket_connect("/ws/stream", headers=headers) as ws:
                assert ws.receive_json()["type"] == "snapshot"


# ======================================================================= L4
def test_l4_start_via_thread_starts_loop(tmp_path):
    with _client(tmp_path, loop=True) as c:
        assert c.post("/api/runs", json={"mode": "SIMULATOR"}).status_code == 201
        m = c.app.state.ctx.manager
        first = m._task
        assert first is not None and not first.done()
        assert c.post("/api/runs", json={"mode": "SIMULATOR"}).status_code == 201
        assert m._task is not first and not m._task.done()
        assert c.post("/api/runs/current/control", json={"action": "pause"}).json()["paused"] is True


# ======================================================================= L7
def test_l7_hash_chain_disabled_reports_disabled(loaded_config, db):
    cfg = loaded_config.config.model_copy(deep=True)
    cfg.audit.hash_chain = False
    loaded = dataclasses.replace(loaded_config, config=cfg)
    m = RunManager(loaded, db, factory=FakeFactory(), clock_factory=lambda s: ManualClock(start=1.0, speed=s),
                   loop_enabled=False)
    m.start_run(RunRequest())
    rid = m.run.run_id
    summary = m.stop_run("done")
    assert summary.chain_valid is None
    export = build_export(db, rid)
    chain = export["chain_verification"]
    assert chain["status"] == "disabled" and chain["ok"] is None
    assert "NOT VERIFIED" in render_html_report(export)


# ================================================================ disclaimers
def test_export_limitations_follow_config(loaded_config, db):
    default = limitations_for(loaded_config.config.model_dump(mode="json"))
    text = " ".join(default)
    assert "must confirm every dispatch" in text
    assert "No real-world detection or decision accuracy has been measured." in default
    assert any(line.startswith("Operator overrides replace vision evidence") for line in default)
    assert "head-region heuristic" in text and "faces are blurred" not in text
    cfg = loaded_config.config.model_copy(deep=True)
    cfg.station_policy.operator_confirmation_required = False
    disabled = limitations_for(cfg.model_dump(mode="json"))
    assert disabled[0] == CONFIRMATION_DISABLED_LINE and "must confirm every dispatch" not in " ".join(disabled)
    loaded = dataclasses.replace(loaded_config, config=cfg)
    m = RunManager(loaded, db, factory=FakeFactory(), clock_factory=lambda s: ManualClock(start=1.0, speed=s),
                   loop_enabled=False)
    m.start_run(RunRequest())
    rid = m.run.run_id
    m.stop_run("done")
    export = build_export(db, rid)
    assert export["operator_confirmation_required"] is False
    assert "Operator confirmation was DISABLED in this configuration" in render_html_report(export)


def test_compute_hash_rejects_nan_directly():
    with pytest.raises(ValueError):
        compute_hash(GENESIS_HASH, {"x": float("nan")})


def test_ws_origin_same_origin_or_configured_only():
    """Pen test L3: other loopback ports are no longer trusted (see test_hardening_pentest.py)."""
    from types import SimpleNamespace

    from app.api.ws import origin_allowed

    def ws(origin, host="127.0.0.1:8000"):
        return SimpleNamespace(headers={"origin": origin, "host": host})

    assert not origin_allowed(ws("http://localhost:5190"), [])
    assert not origin_allowed(ws("http://127.0.0.1:5180"), [])
    assert origin_allowed(ws("http://127.0.0.1:8000"), [])
    assert origin_allowed(ws("http://localhost:5190"), ["http://localhost:5190"])
    assert not origin_allowed(ws("http://evil.example"), [])
    assert not origin_allowed(ws("http://localhost:5190", host="192.168.1.5:8000"), [])
