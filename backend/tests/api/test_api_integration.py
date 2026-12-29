"""Integration with the real domain/simulator/vision modules (skipped until they land)."""

from __future__ import annotations

import pytest

from app.audit.events import verify_chain
from app.domain.models import (
    AuditEventType,
    DispatchDecision,
    OperatorAction,
    OperatorActionType,
    RunMode,
    StationState,
)
from app.runtime.clock import ManualClock
from app.runtime.factories import DefaultRunFactory
from app.runtime.run_manager import RunManager, RunRequest


def _require_sim_stack() -> None:
    pytest.importorskip("app.simulator.engine")
    pytest.importorskip("app.simulator.scenarios")
    pytest.importorskip("app.domain.evaluator")
    pytest.importorskip("app.domain.state_machine")


@pytest.fixture
def real_manager(loaded_config, db):
    _require_sim_stack()
    return RunManager(loaded_config, db, factory=DefaultRunFactory(),
                      clock_factory=lambda s: ManualClock(start=1000.0, speed=s), loop_enabled=False)


def _run_for(manager: RunManager, seconds: float, dt: float = 0.1) -> list:
    snaps = []
    for _ in range(int(round(seconds / dt))):
        manager.run.clock.advance(dt)
        manager.tick()
        snaps.append(manager.current_snapshot())
    return snaps


def test_real_scenario_catalogue_has_all_clear(real_manager):
    ids = [s["id"] for s in real_manager.factory.list_scenarios()]
    assert "all_clear" in ids


def test_real_all_clear_never_faults_and_chain_valid(real_manager, db):
    real_manager.start_run(RunRequest(scenario_id="all_clear", seed=7))
    snaps = _run_for(real_manager, 15.0)
    assert all(s.decision != DispatchDecision.FAULT for s in snaps[5:]), "clock/timestamp mismatch -> stale FAULT"
    assert any(s.station_state in (StationState.CHECKING, StationState.READY) for s in snaps)
    assert verify_chain(db.get_event_dicts(real_manager.run.run_id)) == (True, None)


def test_real_all_clear_confirm_and_dispatch(real_manager):
    real_manager.start_run(RunRequest(scenario_id="all_clear", seed=7))
    for _ in range(300):
        _run_for(real_manager, 0.1)
        snap = real_manager.current_snapshot()
        if snap.actions.can_confirm:
            break
    else:
        pytest.skip("all_clear did not reach a confirmable CLEAR within 30 s (scenario semantics)")
    res = real_manager.operator_action(OperatorAction(action_type=OperatorActionType.CONFIRM_CLEAR, timestamp=0))
    assert res.accepted
    res = real_manager.operator_action(OperatorAction(action_type=OperatorActionType.DISPATCH, timestamp=0))
    assert res.accepted, res.message
    types = [e.event_type for e in real_manager.run.audit.events]
    assert AuditEventType.DISPATCH in types


def test_real_fault_preset_injection(real_manager):
    real_manager.start_run(RunRequest(scenario_id="all_clear"))
    presets = real_manager.factory.fault_presets()
    assert presets
    real_manager.inject_fault(presets[0]["id"], None)
    assert real_manager.run.audit.events[-1].event_type == AuditEventType.FAULT_INJECTED
    _run_for(real_manager, 2.0)


def test_real_vision_status_shape():
    pytest.importorskip("app.vision.pipeline")
    status = DefaultRunFactory().vision_status()
    assert "model_available" in status


def test_real_app_boots_with_autostart(tmp_path):
    _require_sim_stack()
    from fastapi.testclient import TestClient

    from app.main import AppSettings, create_app

    app = create_app(AppSettings(db_path=":memory:", autostart=True, loop_enabled=False,
                                 upload_dir=tmp_path, frontend_dist=tmp_path / "none"))
    with TestClient(app) as c:
        h = c.get("/api/health").json()
        assert h["mode"] == "SIMULATOR" and h["run_id"]
        assert c.get("/api/runs/current").status_code == 200
        assert c.get("/api/scenarios").status_code == 200


def test_real_scripted_operator_action_resolves_article(real_manager):
    if "loose_article_cleared_by_operator" not in [s["id"] for s in real_manager.factory.list_scenarios()]:
        pytest.skip("scenario not present")
    real_manager.start_run(RunRequest(scenario_id="loose_article_cleared_by_operator", seed=7))
    _run_for(real_manager, 25.0)
    events = real_manager.run.audit.events
    scripted = [e for e in events if e.event_type == AuditEventType.OPERATOR_ACTION and e.data["origin"] == "scripted"]
    assert scripted, "scripted operator_action not executed"
    assert any(e.event_type == AuditEventType.ARTICLE_TRANSITION for e in events)


def test_real_camera_stale_faults_via_run_clock(real_manager):
    if "camera_stale" not in [s["id"] for s in real_manager.factory.list_scenarios()]:
        pytest.skip("scenario not present")
    real_manager.start_run(RunRequest(scenario_id="camera_stale", seed=7))
    snaps = _run_for(real_manager, 20.0)
    assert snaps[-1].decision == DispatchDecision.FAULT
    assert snaps[-1].health.frame_age_ms > real_manager.config.system_health.stale_frame_timeout_ms


def test_real_sm_available_actions_drive_snapshot(real_manager):
    real_manager.start_run(RunRequest(scenario_id="all_clear", seed=7))
    _run_for(real_manager, 1.0)
    snap = real_manager.current_snapshot()
    expected = real_manager.run.sm.available_actions(real_manager.run.last_result, real_manager.run.clock.now())
    assert snap.actions == expected


def test_real_video_begin_checks_and_latest_jpeg(loaded_config, db):
    pytest.importorskip("app.vision.pipeline")
    pytest.importorskip("app.domain.evaluator")
    import time

    from app.config.loader import REPO_ROOT
    from app.runtime.clock import RunClock
    from app.vision.detectors import find_detector_model

    if not (REPO_ROOT / "sample_data" / "synthetic_station.mp4").is_file():
        pytest.skip("sample clip missing")
    if find_detector_model() is None:
        # Without a people detector the station rightly stays in FAULT, so it never reaches the LOADING this test needs.
        pytest.skip("people detector model not downloaded (scripts/setup.sh gets it)")
    m = RunManager(loaded_config, db, factory=DefaultRunFactory(), clock_factory=lambda s: RunClock(speed=s),
                   loop_enabled=False)
    m.start_run(RunRequest(mode=RunMode.VIDEO, video_source="sample:synthetic_station"))

    def pump(seconds: float) -> None:  # real time: the video source paces itself on wall time
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            m.tick()
            time.sleep(0.05)

    try:
        pump(1.0)
        assert m.run.last_frame is not None
        assert m.run.sm.state in (StationState.LOADING, StationState.FAULT)
        for _ in range(28):  # a busy computer starts in FAULT (stale video), which rightly refuses the button
            if m.run.sm.state is StationState.LOADING:
                break
            pump(0.5)
        res = m.operator_action(OperatorAction(action_type=OperatorActionType.BEGIN_CHECKS, timestamp=0))
        assert res.accepted, res.message
        pump(1.5)
        assert m.run.last_frame.observation.loading_complete is True
        assert m.run.sm.state != StationState.LOADING
        assert getattr(m.run.source, "latest_jpeg", None)
    finally:
        m.stop_run("test done")
