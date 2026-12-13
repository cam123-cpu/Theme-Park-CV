"""Runtime integration: RunManager + DefaultRunFactory with the multi-camera simulator."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("CTD_DB_PATH", ":memory:")
os.environ.setdefault("CTD_AUTOSTART", "0")

from app.domain.models import (  # noqa: E402
    AuditEventType,
    CheckStatus,
    DispatchDecision,
    OperatorAction,
    OperatorActionType,
    StationState,
)
from app.fusion import MultiCameraEvaluator  # noqa: E402
from app.runtime.clock import ManualClock  # noqa: E402
from app.runtime.factories import DefaultRunFactory  # noqa: E402
from app.runtime.run_manager import RunManager, RunRequest  # noqa: E402
from app.storage.db import Database  # noqa: E402

CAMS = ["sim_overhead", "sim_platform_oblique", "sim_exit_oblique"]


@pytest.fixture
def manager(loaded_config):
    db = Database(":memory:")
    m = RunManager(loaded_config, db, factory=DefaultRunFactory(),
                   clock_factory=lambda s: ManualClock(start=1000.0, speed=s), loop_enabled=False)
    yield m
    db.close()


def _run(m: RunManager, seconds: float):
    snap = None
    for _ in range(int(round(seconds / 0.1))):
        m.run.clock.advance(0.1)
        m.tick()
        snap = m.current_snapshot()
    return snap


def test_runtime_uses_fusion_and_snapshot_has_views(manager):
    manager.start_run(RunRequest(scenario_id="all_clear", seed=7))
    assert isinstance(manager.run.evaluator, MultiCameraEvaluator)
    snap = _run(manager, 9.0)
    assert snap.camera_ids == CAMS
    assert snap.decision == DispatchDecision.CLEAR
    seat = next(c for c in snap.checks if c.check_id == "seat.C1-R1-S1.restraint")
    assert [v.camera_id for v in seat.views] == CAMS
    assert [v.camera_id for v in snap.scene.camera_views] == CAMS
    health = [e for e in manager.run.audit.events if e.event_type == AuditEventType.SYSTEM_HEALTH]
    assert {e.data.get("camera_id") for e in health} >= set(CAMS)
    dumped = snap.model_dump(mode="json")  # JSON-serialisable for the stream
    assert dumped["camera_ids"] == CAMS


def test_runtime_camera_presets_and_disagreement(manager):
    ids = [p["id"] for p in manager.factory.fault_presets()]
    assert "misread_restraint_platform_C2-R1-S2" in ids and "glare_exit_camera" in ids
    manager.start_run(RunRequest(scenario_id="all_clear", seed=7))
    _run(manager, 9.0)
    manager.inject_fault("misread_restraint_platform_C2-R1-S2", None)
    snap = _run(manager, 0.3)
    assert snap.station_state == StationState.HOLD
    top = snap.blocking_reasons[0]
    assert top.check_id == "seat.C2-R1-S2.restraint" and "camera disagreement" in top.explanation
    manager.inject_fault("operator_recheck", None)  # recovery preset: audited as a recovery action
    ev = manager.run.audit.events[-1]
    assert ev.event_type == AuditEventType.CYCLE_EVENT and ev.data["kind"] == "recovery"
    assert ev.summary.startswith("Recovery action (demo control):")
    assert "operator_recheck" not in manager.run.injected_faults


def test_runtime_camera_command_allowed(manager):
    manager.start_run(RunRequest(scenario_id="all_clear", seed=7))
    _run(manager, 9.0)
    manager.inject_fault(None, {"type": "command", "action": "glare",
                                "params": {"camera": "sim_exit_oblique", "value": 0.7}})
    snap = _run(manager, 0.5)
    q = next(c for c in snap.checks if c.check_id == "camera.sim_exit_oblique.quality")
    assert q.status == CheckStatus.WARN and not q.blocks_dispatch
    assert snap.decision == DispatchDecision.CLEAR


def test_runtime_platform_camera_failure_faults(manager):
    manager.start_run(RunRequest(scenario_id="platform_camera_failed", seed=7))
    snap = _run(manager, 12.0)
    assert snap.decision == DispatchDecision.FAULT and snap.station_state == StationState.FAULT
    assert snap.blocking_reasons[0].check_id == "camera.sim_platform_oblique.freshness"


def test_runtime_article_action_routed_by_prefixed_track(manager):
    manager.start_run(RunRequest(scenario_id="all_clear", seed=7))
    _run(manager, 9.0)
    manager.inject_fault("phone_in_hand_C2-R1-S2", None)
    snap = _run(manager, 0.3)
    track = next(a for a in snap.articles if a.track_id.startswith("sim_platform_oblique:"))
    res = manager.operator_action(OperatorAction(action_type=OperatorActionType.GUEST_SECURED_ITEM, timestamp=0,
                                                 target_id=track.track_id))
    assert res.accepted, res.message
    snap = _run(manager, 6.0)
    assert snap.decision == DispatchDecision.CLEAR
    assert not [a for a in snap.articles if a.blocks_dispatch]


def test_runtime_scripted_article_scenario(manager):
    manager.start_run(RunRequest(scenario_id="loose_article_cleared_by_operator", seed=7))
    snap = _run(manager, 25.0)
    scripted = [e for e in manager.run.audit.events
                if e.event_type == AuditEventType.OPERATOR_ACTION and e.data.get("origin") == "scripted"]
    assert scripted
    assert snap.decision == DispatchDecision.CLEAR
