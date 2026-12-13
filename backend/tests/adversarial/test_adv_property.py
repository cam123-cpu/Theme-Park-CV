"""Property test: random fault-preset injection / clearing over the real simulator.

Invariant on every frame: whenever station_state == READY, the decision is CLEAR, the operator
has confirmed, and every check that blocks dispatch is PASS/NOT_APPLICABLE (in fact no check is
HOLD/UNKNOWN/FAULT). Also: DISPATCH is only ever accepted from READY.

The loop mirrors the RunManager: evaluate with now = sim_time, execute scripted operator actions,
on_evaluation + tick, forward station state to the source, reset the evaluator cycle on
UNLOADING -> LOADING. A presenter confirms whenever offered and randomly attempts dispatch.
"""

from __future__ import annotations

import random

import pytest

from app.domain.evaluator import StationEvaluator
from app.domain.models import (
    DispatchDecision,
    OperatorAction,
    OperatorActionType,
    RunMode,
    StationState,
)
from app.domain.state_machine import StationStateMachine
from app.simulator import SimulatorSource, load_scenarios
from app.simulator.faults import FAULT_PRESETS
from tests.adversarial.adv_helpers import assert_ready_invariant

# operator_recheck (recovery preset) is excluded: this test issues the operator_check command itself,
# and keeping the preset list stable keeps the seeded random sequences unchanged.
PRESET_IDS = [p["id"] for p in FAULT_PRESETS if p["id"] != "operator_recheck"]
RESOLUTION = {"GUEST_SECURED_ITEM": "secured", "OPERATOR_REMOVED_ITEM": "removed"}


@pytest.fixture(scope="module")
def scenarios():
    return load_scenarios()


def _run(cfg, scenarios, sid: str, seed: int, frames: int = 450) -> dict:
    rng = random.Random(seed)
    src = SimulatorSource(cfg, sid, seed=seed, scenarios=scenarios)
    ev = StationEvaluator(cfg, cfg.primary_camera_simulator, RunMode.SIMULATOR)
    sm = StationStateMachine(cfg)
    stats = {"ready": 0, "dispatches": 0, "injections": 0, "clears": 0, "hold_or_fault": 0}
    prev_state = sm.state
    for _ in range(frames):
        roll = rng.random()
        if roll < 0.06:
            res = src.apply_control({"type": "inject", "preset_id": rng.choice(PRESET_IDS)}, src.sim_time)
            stats["injections"] += int(res["ok"])
        elif roll < 0.09:
            src.apply_control({"type": "clear_faults"}, src.sim_time)
            stats["clears"] += 1
        elif roll < 0.11:
            # operator walks the train again (otherwise a fault during the gesture window, e.g. dim
            # lights, leaves operator.visual_check UNKNOWN for the rest of the cycle)
            src.apply_control({"type": "command", "action": "operator_check", "params": {}}, src.sim_time)
        frame = src.step()
        now = src.sim_time
        r = ev.evaluate(frame.observation, now)
        for e in frame.events:
            if e.get("kind") == "operator_action":
                track = next((t for t in r.articles if t.source_object_id == e.get("target_object_id")), None)
                a = OperatorAction(action_type=OperatorActionType(e["action_type"]), timestamp=now,
                                   target_id=track.track_id if track else e.get("target_object_id"),
                                   reason=e.get("reason"))
                if ev.apply_operator_action(a, now).accepted and e["action_type"] in RESOLUTION:
                    src.apply_control({"type": "resolve_article", "object_id": e["target_object_id"],
                                       "resolution": RESOLUTION[e["action_type"]]}, now)
        sm.on_evaluation(r, frame.observation.loading_complete, now)
        sm.tick(now)
        if prev_state == StationState.UNLOADING and sm.state == StationState.LOADING:
            ev.reset_cycle()
        src.on_station_state(sm.state, now)
        assert_ready_invariant(r, sm)

        acts = sm.available_actions(r, now)
        if acts.can_confirm:
            sm.on_operator_action(OperatorAction(action_type=OperatorActionType.CONFIRM_CLEAR, timestamp=now), r, now)
            assert_ready_invariant(r, sm)
        if rng.random() < 0.15:
            state_before = sm.state
            res, _ = sm.on_operator_action(OperatorAction(action_type=OperatorActionType.DISPATCH, timestamp=now), r, now)
            if res.accepted:
                assert state_before == StationState.READY and r.decision == DispatchDecision.CLEAR
                assert not [p for p in r.pending_warnings if p.startswith("article:")]
                stats["dispatches"] += 1
                src.on_station_state(sm.state, now)
        stats["ready"] += int(sm.state == StationState.READY)
        stats["hold_or_fault"] += int(sm.state in (StationState.HOLD, StationState.FAULT))
        prev_state = sm.state
    return stats


@pytest.mark.parametrize("seed", [1, 2, 3, 5, 8, 13])
def test_random_fault_sequences_never_ready_with_blocking_checks(ride_config, scenarios, seed):
    stats = _run(ride_config, scenarios, "all_clear", seed)
    assert stats["injections"] > 0 and stats["hold_or_fault"] > 0
    assert stats["ready"] > 0  # the property is not vacuous


@pytest.mark.parametrize("seed", [21, 34])
def test_random_fault_sequences_with_scripted_articles(ride_config, scenarios, seed):
    stats = _run(ride_config, scenarios, "loose_article_demo_sequence", seed, frames=500)
    assert stats["injections"] > 0
