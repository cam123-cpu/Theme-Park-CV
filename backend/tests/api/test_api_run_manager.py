from __future__ import annotations

import pytest

from app.audit.events import verify_chain
from app.domain.models import (
    ArticleClass,
    ArticleLocation,
    ArticleTrackStatus,
    AuditEventType,
    DispatchDecision,
    EvidenceSource,
    LooseArticleTrack,
    OperatorAction,
    OperatorActionType,
    RunMode,
    SecuredState,
    StationState,
)
from app.runtime.errors import RuntimeApiError
from app.runtime.run_manager import RunRequest


def _types(run):
    return [e.event_type for e in run.audit.events]


def _act(t: OperatorActionType, **kw) -> OperatorAction:
    return OperatorAction(action_type=t, timestamp=0.0, **kw)


def _step(manager, dt: float = 0.1, n: int = 1):
    for _ in range(n):
        manager.run.clock.advance(dt)
        manager.tick()


def test_start_run_audits_and_reaches_checking(manager, factory):
    snap = manager.start_run(RunRequest(scenario_id="all_clear"))
    run = manager.run
    assert run.run_id.startswith("run-") and snap.run_id == run.run_id
    types = _types(run)
    assert types[:3] == [AuditEventType.RUN_STARTED, AuditEventType.CONFIG_LOADED, AuditEventType.SCENARIO_LOADED]
    assert AuditEventType.STATE_TRANSITION in types and AuditEventType.DECISION_CHANGED in types
    assert snap.station_state == StationState.CHECKING
    assert snap.state_reason == "All checks pass — awaiting operator confirmation"
    assert snap.actions.can_confirm and not snap.actions.can_dispatch
    assert snap.actions.dispatch_disabled_reason
    assert snap.config_hash == manager.loaded.config_hash and snap.video_stream_url is None


def test_unknown_scenario_rejected(manager):
    with pytest.raises(RuntimeApiError) as ei:
        manager.start_run(RunRequest(scenario_id="nope"))
    assert ei.value.status == 404 and manager.run is None


def test_stale_source_reevaluates_last_observation_with_later_now(manager, factory):
    manager.start_run(RunRequest())
    ev = factory.evaluator
    factory.source.dead = True
    _step(manager, 0.5, n=2)
    frame_ids = [c[0] for c in ev.calls]
    nows = [c[1] for c in ev.calls]
    assert frame_ids[-1] == frame_ids[-2] == frame_ids[0] == 1
    assert nows[-1] > nows[-2] > nows[0]
    snap = manager.current_snapshot()
    assert snap.health.frame_age_ms == pytest.approx(1000.0)


def test_transitions_audited_and_hold_snapshot_stored(manager, factory, db):
    manager.start_run(RunRequest())
    factory.evaluator.decision = DispatchDecision.HOLD
    _step(manager)
    run = manager.run
    events = run.audit.events
    dec = [e for e in events if e.event_type == AuditEventType.DECISION_CHANGED][-1]
    assert dec.data["to"] == "HOLD" and dec.snapshot_id
    chk = [e for e in events if e.event_type == AuditEventType.CHECK_TRANSITION][-1]
    assert chk.data["to_status"] == "HOLD" and chk.snapshot_id == dec.snapshot_id
    st = [e for e in events if e.event_type == AuditEventType.STATE_TRANSITION][-1]
    assert st.data["to"] == "HOLD" and st.snapshot_id
    stored = db.get_snapshot_json(run.run_id, dec.snapshot_id)
    assert '"station_state":"HOLD"' in stored
    assert run.holds == 1
    assert verify_chain(db.get_event_dicts(run.run_id)) == (True, None)


def test_full_dispatch_cycle_via_fake_sm(manager, factory):
    manager.start_run(RunRequest())
    res = manager.operator_action(_act(OperatorActionType.CONFIRM_CLEAR))
    assert res.accepted and manager.run.sm.state == StationState.READY
    snap = manager.current_snapshot()
    assert snap.actions.can_dispatch and snap.operator_confirmed
    res = manager.operator_action(_act(OperatorActionType.DISPATCH))
    assert res.accepted and manager.run.sm.state == StationState.DISPATCHING
    _step(manager, 0.5, n=14)  # dispatching 2s + cycle 3s + unloading 1s
    run = manager.run
    types = _types(run)
    assert AuditEventType.DISPATCH in types
    assert types.count(AuditEventType.CYCLE_EVENT) >= 3
    assert factory.evaluator.cycle_resets == 1  # UNLOADING -> LOADING resets the cycle
    assert StationState.DISPATCHING in factory.source.station_states
    assert run.dispatches == 1


def test_dispatch_rejected_without_confirmation_is_audited(manager, factory):
    manager.start_run(RunRequest())
    res = manager.operator_action(_act(OperatorActionType.DISPATCH))
    assert not res.accepted
    rej = manager.run.audit.events[-1]
    assert rej.event_type == AuditEventType.OPERATOR_ACTION_REJECTED
    assert rej.source == EvidenceSource.OPERATOR_CONFIRMED and "not ready" in rej.summary


def test_pending_warning_blocks_dispatch_action_flag(manager, factory):
    manager.start_run(RunRequest())
    manager.operator_action(_act(OperatorActionType.CONFIRM_CLEAR))
    factory.evaluator.pending_warnings = ["seat.C1-R1-S1.loose_article"]
    _step(manager)
    snap = manager.current_snapshot()
    assert snap.station_state == StationState.READY
    assert not snap.actions.can_dispatch and "Pending warning" in snap.actions.dispatch_disabled_reason


def test_override_requires_reason(manager, factory):
    manager.start_run(RunRequest())
    with pytest.raises(RuntimeApiError) as ei:
        manager.operator_action(_act(OperatorActionType.OVERRIDE, target_id="seat.C1-R1-S1.belt"))
    assert ei.value.status == 422 and ei.value.code == "REASON_REQUIRED"
    with pytest.raises(RuntimeApiError) as ei:
        manager.operator_action(_act(OperatorActionType.OVERRIDE, target_id="x", reason="short"))
    assert ei.value.code == "REASON_TOO_SHORT"
    with pytest.raises(RuntimeApiError):
        manager.operator_action(_act(OperatorActionType.FALSE_DETECTION_CONFIRMED, target_id="trk-1", reason="  "))
    assert factory.evaluator.actions == []
    assert _types(manager.run)[-1] == AuditEventType.OPERATOR_ACTION_REJECTED


def test_routing_evaluator_vs_state_machine(manager, factory):
    manager.start_run(RunRequest())
    manager.operator_action(_act(OperatorActionType.OVERRIDE, target_id="seat.C1-R1-S1.belt",
                                 reason="verified physically by operator"))
    manager.operator_action(_act(OperatorActionType.ACKNOWLEDGE))
    manager.operator_action(_act(OperatorActionType.BEGIN_CHECKS))
    assert [a.action_type for a in factory.evaluator.actions] == [OperatorActionType.OVERRIDE]
    assert [a.action_type for a in factory.sm.actions] == [OperatorActionType.ACKNOWLEDGE,
                                                           OperatorActionType.BEGIN_CHECKS]
    ev = [e for e in manager.run.audit.events if e.event_type == AuditEventType.OPERATOR_ACTION][0]
    assert ev.data["override"] is True and ev.snapshot_id
    assert factory.evaluator.actions[0].timestamp == manager.run.clock.now()  # server-stamped


def _track(track_id: str, object_id: str) -> LooseArticleTrack:
    return LooseArticleTrack(
        track_id=track_id, article_class=ArticleClass.PHONE, raw_label="phone",
        secured_state=SecuredState.UNSECURED, location=ArticleLocation.HAND, status=ArticleTrackStatus.HOLD,
        seat_id="C1-R1-S1", confidence=0.9, first_seen=0, last_seen=0, persistence_frames=3, blocks_dispatch=True,
        policy_rule="r", explanation="phone in hand", source=EvidenceSource.SIMULATED_GROUND_TRUTH,
        source_object_id=object_id,
    )


def test_secured_item_sends_resolve_article_to_simulator(manager, factory):
    manager.start_run(RunRequest())
    factory.evaluator.articles = [_track("trk-1", "obj-phone-1")]
    _step(manager)
    res = manager.operator_action(_act(OperatorActionType.GUEST_SECURED_ITEM, target_id="trk-1"))
    assert res.accepted
    assert factory.source.controls[-1] == {"type": "resolve_article", "object_id": "obj-phone-1",
                                           "resolution": "secured"}


def test_rejected_evaluator_action_no_simulator_follow_up(manager, factory):
    manager.start_run(RunRequest())
    factory.evaluator.articles = [_track("trk-1", "obj-1")]
    factory.evaluator.reject_actions = True
    _step(manager)
    res = manager.operator_action(_act(OperatorActionType.OPERATOR_REMOVED_ITEM, target_id="trk-1"))
    assert not res.accepted and factory.source.controls == []
    assert _types(manager.run)[-1] == AuditEventType.OPERATOR_ACTION_REJECTED


def test_scripted_operator_action_events_executed(manager, factory):
    manager.start_run(RunRequest())
    factory.evaluator.articles = [_track("trk-9", "obj-hat")]
    factory.source.pending_events = [
        {"kind": "operator_action", "action": {"action_type": "CONFIRM_CLEAR"}},
    ]
    _step(manager)
    assert manager.run.sm.state == StationState.READY
    factory.source.pending_events = [
        {"kind": "operator_action", "params": {"action_type": "OPERATOR_REMOVED_ITEM", "target_id": "obj-hat"}},
    ]
    _step(manager)
    # sim object id translated to the track id, then resolve_article follow-up
    assert factory.evaluator.actions[-1].target_id == "trk-9"
    assert factory.source.controls[-1]["object_id"] == "obj-hat"
    scripted = [e for e in manager.run.audit.events if e.event_type == AuditEventType.OPERATOR_ACTION]
    assert all(e.data["origin"] == "scripted" for e in scripted) and len(scripted) == 2


def test_fault_injection_and_clear(manager, factory):
    manager.start_run(RunRequest())
    manager.inject_fault("camera_freeze", None)
    assert factory.source.controls[-1] == {"type": "inject", "preset_id": "camera_freeze"}
    ev = manager.run.audit.events[-1]
    assert ev.event_type == AuditEventType.FAULT_INJECTED and "Camera freeze" in ev.summary
    assert manager.current_snapshot().active_faults == ["camera_freeze"]
    with pytest.raises(RuntimeApiError) as ei:
        manager.inject_fault("nope", None)
    assert ei.value.status == 404
    manager.clear_faults()
    assert manager.run.audit.events[-1].event_type == AuditEventType.FAULT_CLEARED
    assert manager.current_snapshot().active_faults == []


def test_health_change_audited(manager, factory):
    from app.domain.models import CameraStatus

    manager.start_run(RunRequest())
    factory.source.camera_status = CameraStatus.FAILED
    factory.evaluator.decision = DispatchDecision.FAULT
    _step(manager)
    health = [e for e in manager.run.audit.events if e.event_type == AuditEventType.SYSTEM_HEALTH]
    assert len(health) == 2 and health[-1].data["status"] == "FAILED"
    assert manager.current_snapshot().station_state == StationState.FAULT


def test_controls_pause_speed_reset_load(manager, factory):
    manager.start_run(RunRequest())
    run = manager.run
    manager.control("pause")
    n = len(factory.evaluator.calls)
    _step(manager)
    assert len(factory.evaluator.calls) == n and manager.current_snapshot().paused
    manager.control("play")
    manager.control("speed", 2.0)
    assert run.clock.speed == 2.0
    with pytest.raises(RuntimeApiError):
        manager.control("speed", 9)
    manager.operator_action(_act(OperatorActionType.CONFIRM_CLEAR))
    manager.control("reset")
    assert factory.evaluator.resets == 1 and len(factory.state_machines) == 2
    assert factory.source.controls[-1] == {"type": "load_scenario", "scenario_id": "all_clear"}
    manager.control("load_scenario", "gate_open")
    assert run.scenario_id == "gate_open" and manager.run is run
    with pytest.raises(RuntimeApiError):
        manager.control("load_scenario", "missing")
    with pytest.raises(RuntimeApiError):
        manager.control("bogus")


def test_new_run_ends_previous(manager, factory, db):
    manager.start_run(RunRequest())
    first = manager.run
    manager.start_run(RunRequest(scenario_id="gate_open"))
    assert first.audit.events[-1].event_type == AuditEventType.RUN_ENDED
    assert factory.sources[0].closed
    stored = db.get_run(first.run_id)
    assert stored.ended_at is not None and stored.chain_valid is True
    assert {r.run_id for r in manager.list_runs()} == {first.run_id, manager.run.run_id}


def test_video_run_rejected_cleanly_when_vision_missing(manager, factory):
    manager.start_run(RunRequest())
    current = manager.run
    with pytest.raises(RuntimeApiError) as ei:
        manager.start_run(RunRequest(mode=RunMode.VIDEO, video_source="sample:x"))
    assert ei.value.status == 503 and "setup_instructions" in ei.value.detail
    assert manager.run is current  # previous run untouched


def test_video_snapshot_and_evidence_jpeg(loaded_config, db):
    from app.runtime.clock import ManualClock
    from app.runtime.run_manager import RunManager
    from tests.api.fakes import FakeFactory

    f = FakeFactory(vision_available=True)
    m = RunManager(loaded_config, db, factory=f, clock_factory=lambda s: ManualClock(speed=s), loop_enabled=False)
    snap = m.start_run(RunRequest(mode=RunMode.VIDEO, video_source="sample:clip"))
    assert snap.video_stream_url == "/api/video/stream.mjpg" and snap.scenario_id is None
    sid = [e.snapshot_id for e in m.run.audit.events if e.snapshot_id][0]
    assert db.get_snapshot_jpeg(m.run.run_id, sid).startswith(b"\xff\xd8")


def test_repeated_frame_object_events_processed_once(manager, factory):
    manager.start_run(RunRequest())
    factory.source.pending_events = [{"kind": "operator_action", "action_type": "ACKNOWLEDGE", "origin": "scenario"}]
    _step(manager)
    factory.source.repeat_frame = True
    frames_before = manager.run.frames
    _step(manager, n=3)
    assert [a.action_type for a in factory.sm.actions] == [OperatorActionType.ACKNOWLEDGE]
    assert manager.run.frames == frames_before
    assert factory.evaluator.calls[-1][0] == factory.evaluator.calls[-2][0]  # re-evaluated, later now


def test_simulator_style_event_target_object_id(manager, factory):
    manager.start_run(RunRequest())
    factory.evaluator.articles = [_track("trk-5", "obj-bag")]
    _step(manager)
    factory.source.pending_events = [
        {"kind": "operator_action", "action_type": "GUEST_SECURED_ITEM", "target_object_id": "obj-bag",
         "reason": None, "t": 3.0, "origin": "scenario"},
        {"kind": "fault_injected", "action": "freeze", "message": "camera frozen", "origin": "inject"},
        {"kind": "scenario_event", "action": "set_restraint", "message": "C1-R1-S1 lap bar opened",
         "origin": "scenario"},
    ]
    _step(manager)
    assert factory.evaluator.actions[-1].target_id == "trk-5"
    assert factory.source.controls[-1] == {"type": "resolve_article", "object_id": "obj-bag",
                                           "resolution": "secured"}
    types = _types(manager.run)
    assert AuditEventType.FAULT_INJECTED not in types  # already audited by inject_fault path
    assert any("lap bar opened" in e.summary for e in manager.run.audit.events)


def test_evaluator_crash_forces_fault_not_stale_clear(manager, factory):
    manager.start_run(RunRequest())
    manager.operator_action(_act(OperatorActionType.CONFIRM_CLEAR))
    assert manager.current_snapshot().station_state == StationState.READY

    def boom(obs, now):
        raise ValueError("bad model output")

    factory.evaluator.evaluate = boom
    _step(manager, n=3)
    snap = manager.current_snapshot()
    assert snap.decision == DispatchDecision.FAULT and snap.station_state == StationState.FAULT
    assert not snap.actions.can_dispatch and not snap.operator_confirmed
    assert snap.blocking_reasons[0].check_id == "system.evaluator"
    errors = [e for e in manager.run.audit.events
              if e.event_type == AuditEventType.SYSTEM_HEALTH and "Evaluator error" in e.summary]
    assert len(errors) == 1  # audited once, not every tick
    del factory.evaluator.evaluate
    _step(manager)
    assert any("recovered" in e.summary for e in manager.run.audit.events)
    assert manager.current_snapshot().decision == DispatchDecision.CLEAR


def test_video_begin_checks_forwarded_to_source(loaded_config, db):
    from app.runtime.clock import ManualClock
    from app.runtime.run_manager import RunManager
    from tests.api.fakes import FakeFactory

    f = FakeFactory(vision_available=True)
    m = RunManager(loaded_config, db, factory=f, clock_factory=lambda s: ManualClock(speed=s), loop_enabled=False)
    m.start_run(RunRequest(mode=RunMode.VIDEO, video_source="sample:clip"))
    assert m.operator_action(_act(OperatorActionType.BEGIN_CHECKS)).accepted
    assert f.source.controls[-1] == {"type": "begin_checks"}


def test_snapshot_actions_use_sm_available_actions_with_now(manager, factory):
    from app.domain.models import AvailableActions

    manager.start_run(RunRequest())
    seen = []

    def available_actions(result, now=None):
        seen.append(now)
        return AvailableActions(can_confirm=False, can_dispatch=False, confirm_disabled_reason="sm says no",
                                dispatch_disabled_reason="sm says no")

    factory.sm.available_actions = available_actions
    _step(manager)
    snap = manager.current_snapshot()
    assert snap.actions.confirm_disabled_reason == "sm says no" and seen[-1] == manager.run.clock.now()
