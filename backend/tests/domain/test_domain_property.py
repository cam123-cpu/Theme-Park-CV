"""Property-style red-team test: random observation/action sequences never reach READY
(or dispatch) while any blocking check is non-PASS."""

from __future__ import annotations

import random

import pytest

from app.domain.models import (
    BeltState,
    CameraStatus,
    CheckStatus,
    DispatchDecision,
    GateState,
    OperatorAction,
    OperatorActionType,
    Posture,
    RestraintState,
    StationState,
)
from app.domain.state_machine import StationStateMachine
from tests.domain.factories import Runner, make_obs, new_evaluator, override_action, person_with_foot

SAFE_STATUSES = {CheckStatus.PASS, CheckStatus.NOT_APPLICABLE}


def random_frame_kwargs(rng: random.Random, cfg) -> dict:
    kw: dict = {}
    if rng.random() < 0.5:
        seats = {}
        for sid in rng.sample(cfg.seat_ids(), rng.randint(1, 3)):
            seats[sid] = rng.choice([
                dict(restraint=RestraintState.OPEN, restraint_conf=rng.random()),
                dict(restraint=RestraintState.LOCKED, restraint_conf=rng.random()),
                dict(restraint=RestraintState.UNKNOWN),
                dict(belt=BeltState.UNBUCKLED, belt_conf=rng.random()),
                dict(belt=BeltState.NOT_VISIBLE),
                dict(posture=rng.choice(list(Posture)), posture_conf=rng.random()),
                dict(occluded=True, occlusion_fraction=rng.random()),
                dict(occupancy_conf=rng.random()),
            ])
        kw["seats"] = seats
    if rng.random() < 0.15:
        kw["empty"] = set(rng.sample(cfg.seat_ids(), 2))
    if rng.random() < 0.15:
        kw["gates"] = {rng.choice(cfg.station_policy.gate_ids): (rng.choice(list(GateState)), rng.random())}
    if rng.random() < 0.1:
        kw["drop_gates"] = (rng.choice(cfg.station_policy.gate_ids),)
    if rng.random() < 0.1:
        kw["persons"] = [person_with_foot(rng.uniform(1100, 1280), rng.uniform(250, 700), conf=rng.random())]
    if rng.random() < 0.1:
        kw["health"] = rng.choice([dict(status=CameraStatus.FAILED), dict(fps=rng.uniform(0, 10)),
                                   dict(lighting_score=rng.random()), dict(model_available=False),
                                   dict(global_occlusion=rng.random())])
    if rng.random() < 0.1:
        kw["train"] = dict(aligned=rng.random() < 0.5, confidence=rng.random())
    kw["operator"] = rng.random() < 0.7
    kw["loading_complete"] = rng.random() < 0.9
    return kw


@pytest.mark.parametrize("seed", range(25))
def test_never_ready_with_failing_blocking_check(ride_config, seed):
    simulate(ride_config, seed)


def test_random_sequences_do_reach_dispatch(ride_config):
    """Guard against a vacuous property: the random walk must exercise READY/DISPATCH."""
    assert sum(simulate(ride_config, seed, steps=200) for seed in range(6)) > 0


def simulate(ride_config, seed: int, steps: int = 300) -> int:
    rng = random.Random(seed)
    cfg = ride_config
    ev, eng = new_evaluator(cfg)
    sm = StationStateMachine(cfg)
    r = Runner(ev, cfg)
    dispatches = 0
    for _ in range(steps):
        roll = rng.random()
        if roll < 0.08 and r.frame:  # dead source: re-evaluate last frame later
            obs = make_obs(cfg, r.frame)
            now = obs.timestamp + rng.uniform(0, 1.5)
            res = ev.evaluate(obs, now)
            lc = obs.loading_complete
        else:
            kw = random_frame_kwargs(rng, cfg) if rng.random() < 0.4 else {}
            eng.pending = ["trk"] if rng.random() < 0.05 else []
            eng.seat_status = ({rng.choice(cfg.seat_ids()): rng.choice([CheckStatus.HOLD, CheckStatus.UNKNOWN])}
                               if rng.random() < 0.1 else {})
            res = r.step(**kw)
            now, lc = res.timestamp, kw.get("loading_complete", True)
        sm.on_evaluation(res, lc, now)
        sm.tick(now)

        for _ in range(rng.randint(0, 2)):
            t = rng.choice([OperatorActionType.CONFIRM_CLEAR, OperatorActionType.DISPATCH,
                            OperatorActionType.BEGIN_CHECKS, OperatorActionType.OVERRIDE])
            if t == OperatorActionType.OVERRIDE:
                target = rng.choice(res.checks).check_id
                ev.apply_operator_action(override_action(target, rng.choice(["short", "Checked in person ok"])), now)
                continue
            state_before = sm.state
            out, _ = sm.on_operator_action(OperatorAction(action_type=t, timestamp=now), res, now)
            if t == OperatorActionType.DISPATCH and out.accepted:
                dispatches += 1
                assert state_before == StationState.READY
                assert res.decision == DispatchDecision.CLEAR
                assert not any(p.startswith("article:") for p in res.pending_warnings)
                assert all(c.status in SAFE_STATUSES or not c.blocks_dispatch for c in res.checks)

        if sm.state == StationState.READY:
            assert res.decision == DispatchDecision.CLEAR
            for c in res.checks:
                assert c.status not in (CheckStatus.HOLD, CheckStatus.UNKNOWN, CheckStatus.FAULT), c.check_id
                assert not (c.status == CheckStatus.WARN and c.blocks_dispatch), c.check_id
        # invariant independent of state: a failing check always blocks and is never CLEAR
        if any(c.status in (CheckStatus.HOLD, CheckStatus.UNKNOWN, CheckStatus.FAULT) for c in res.checks):
            assert res.decision in (DispatchDecision.HOLD, DispatchDecision.FAULT)
        # an override never hides raw HOLD/FAULT evidence
        for c in res.checks:
            if c.raw_status in (CheckStatus.HOLD, CheckStatus.FAULT) and c.source.value == "OPERATOR_CONFIRMED":
                pytest.fail(f"override displayed over raw {c.raw_status} on {c.check_id}")
    return dispatches
