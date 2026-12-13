"""Property test: random per-camera faults never yield a fused CLEAR / READY while any
(non-dropped) camera reports a hazard (HOLD/FAULT) on a blocking check."""

from __future__ import annotations

import random

import pytest

from app.domain.models import (
    CheckStatus,
    DispatchDecision,
    OperatorAction,
    OperatorActionType,
    RunMode,
    StationState,
)
from app.domain.state_machine import StationStateMachine
from app.fusion import MultiCameraEvaluator
from app.simulator import SimulatorSource, load_scenarios
from app.simulator.faults import CAMERA_FAULT_PRESETS, FAULT_PRESETS

CAMS = ["sim_overhead", "sim_platform_oblique", "sim_exit_oblique"]
SEATS = ["C1-R1-S1", "C1-R2-S2", "C2-R1-S2", "C3-R2-S1"]
HAZARD_PRESETS = [p["id"] for p in FAULT_PRESETS if p["category"] != "recovery"]
CAMERA_PRESETS = [p["id"] for p in CAMERA_FAULT_PRESETS]


def _random_command(rng: random.Random) -> dict:
    cam = rng.choice(CAMS)
    seat = rng.choice(SEATS)
    choices = [
        {"type": "command", "action": "camera_freeze", "params": {"camera": cam}},
        {"type": "command", "action": "camera_fail", "params": {"camera": cam}},
        {"type": "command", "action": "camera_restore", "params": {"camera": cam}},
        {"type": "command", "action": "glare", "params": {"camera": cam, "value": rng.choice([0.3, 0.6, 0.9])}},
        {"type": "command", "action": "occlude_seat",
         "params": {"seat": seat, "camera": cam, "fraction": rng.choice([0.2, 0.5, 0.8])}},
        {"type": "command", "action": "clear_occlusion", "params": {"seat": seat, "camera": cam}},
        {"type": "command", "action": "view_disagreement",
         "params": {"seat": seat, "camera": cam, "restraint": rng.choice(["OPEN", "PARTIAL", "LOCKED", "UNKNOWN"])}},
        {"type": "command", "action": "operator_stand", "params": {"seat": seat}},
        {"type": "command", "action": "operator_return", "params": {}},
        {"type": "inject", "preset_id": rng.choice(CAMERA_PRESETS)},
        {"type": "inject", "preset_id": rng.choice(HAZARD_PRESETS)},
        {"type": "clear_faults"},
    ]
    return rng.choice(choices)


@pytest.mark.parametrize("require_all", [True, False])
@pytest.mark.parametrize("seed", range(6))
def test_no_fused_clear_while_a_camera_sees_a_hazard(ride_config, seed, require_all):
    cfg = ride_config.model_copy(update={"fusion": ride_config.fusion.model_copy(
        update={"require_all_cameras": require_all})})
    rng = random.Random(1000 + seed)
    src = SimulatorSource(cfg, "all_clear", seed=seed, scenarios=load_scenarios())
    ev = MultiCameraEvaluator(cfg, cfg.simulator_camera_ids(), RunMode.SIMULATOR)
    sm = StationStateMachine(cfg, mode=RunMode.SIMULATOR)
    ready = checked = 0
    for i in range(260):
        if i > 80 and rng.random() < 0.08:
            src.apply_control(_random_command(rng), src.sim_time)
        f = src.step()
        now = src.sim_time
        r = ev.evaluate(f.observation, now, f.extra_observations)
        sm.on_evaluation(r, f.observation.loading_complete, now)
        sm.tick(now)
        src.on_station_state(sm.state, now)
        if sm.state == StationState.CHECKING and r.decision == DispatchDecision.CLEAR:
            sm.on_operator_action(OperatorAction(action_type=OperatorActionType.CONFIRM_CLEAR, timestamp=now), r, now)
        hazards = [
            (cid, c.check_id) for cid, cr in ev.last_camera_results.items()
            if cr is not None and cid not in ev.dropped
            for c in cr.checks
            if c.status in (CheckStatus.HOLD, CheckStatus.FAULT) and c.blocks_dispatch
        ]
        if hazards:
            checked += 1
            assert r.decision != DispatchDecision.CLEAR, (seed, now, hazards)
            assert sm.state != StationState.READY, (seed, now, hazards)
        ready += sm.state == StationState.READY
    assert ready > 0, "vacuous: never READY"
    assert checked > 0, "vacuous: no camera ever reported a hazard"
