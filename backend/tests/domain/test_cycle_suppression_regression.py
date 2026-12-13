"""Regression: a FALSE_DETECTION_CONFIRMED suppression in one load cycle must not
silently clear the same (re-used) object id in the next cycle (false clear)."""

from app.domain.evaluator import StationEvaluator
from app.domain.models import (
    DispatchDecision,
    OperatorAction,
    OperatorActionType,
    RunMode,
    StationState,
)
from app.domain.state_machine import StationStateMachine
from app.simulator.engine import SimulatorSource


def _act(sm, ev, result, kind, t, **kw):
    action = OperatorAction(action_type=kind, timestamp=t, **kw)
    if kind in (OperatorActionType.CONFIRM_CLEAR, OperatorActionType.DISPATCH):
        return sm.on_operator_action(action, result, t)[0]
    return ev.apply_operator_action(action, t)


def test_false_detection_suppression_does_not_survive_cycle(ride_config):
    src = SimulatorSource(ride_config, "phone_in_hand")
    ev = StationEvaluator(ride_config, "sim_overhead", RunMode.SIMULATOR)
    sm = StationStateMachine(ride_config)
    suppressed = dispatched = False
    cycle2_phone_seen_hold = False
    prev_state = sm.state
    for _ in range(int(70 / 0.1)):
        frame = src.step()
        now = src.sim_time
        result = ev.evaluate(frame.observation, now)
        sm.on_evaluation(result, frame.observation.loading_complete, now)
        sm.tick(now)
        if prev_state == StationState.UNLOADING and sm.state == StationState.LOADING:
            ev.reset_cycle()
        prev_state = sm.state
        src.on_station_state(sm.state, now)
        phone_tracks = [a for a in result.articles if a.article_class.value == "PHONE"]
        if not suppressed:
            blocking = [a for a in phone_tracks if a.blocks_dispatch]
            if blocking:
                r = _act(sm, ev, result, OperatorActionType.FALSE_DETECTION_CONFIRMED, now,
                         target_id=blocking[0].track_id, reason="demo: operator says not a phone")
                assert r.accepted
                suppressed = True
            continue
        if not dispatched:
            if result.decision == DispatchDecision.CLEAR and sm.state == StationState.CHECKING:
                assert _act(sm, ev, result, OperatorActionType.CONFIRM_CLEAR, now).accepted
            elif sm.state == StationState.READY and not result.pending_warnings:
                assert _act(sm, ev, result, OperatorActionType.DISPATCH, now).accepted
                dispatched = True
            continue
        # Cycle 2: once the phone is back in a hand, the station must not be CLEAR.
        if sm.dispatch_count >= 1 and sm.state in (StationState.CHECKING, StationState.HOLD, StationState.READY):
            in_hand = any(a.location.value == "HAND" for a in frame.scene.articles)
            if in_hand:
                assert result.decision != DispatchDecision.CLEAR, "false clear: suppression carried over"
                if result.decision == DispatchDecision.HOLD:
                    cycle2_phone_seen_hold = True
    assert suppressed and dispatched
    assert cycle2_phone_seen_hold, "phone in cycle 2 never produced a HOLD"
