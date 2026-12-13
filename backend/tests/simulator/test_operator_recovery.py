"""Liveness: the ``operator_recheck`` preset recovers operator.visual_check without a raw command."""

from __future__ import annotations

from app.domain.evaluator import StationEvaluator
from app.domain.models import CheckStatus, DispatchDecision, RunMode
from app.simulator import SimulatorSource
from app.simulator.faults import PRESETS_BY_ID


def _vc(result):
    return next(c for c in result.checks if c.check_id == "operator.visual_check")


def _run(src, ev, until_t, controls=None):
    controls = sorted(controls or [], key=lambda c: c[0])
    result = None
    while src.world.t < until_t - 1e-6:
        while controls and src.world.t >= controls[0][0] - 1e-6:
            res = src.apply_control(controls.pop(0)[1], src.sim_time)
            assert res["ok"], res
        frame = src.step()
        result = ev.evaluate(frame.observation, src.sim_time)
    return result


def _setup(ride_config, scenarios):
    src = SimulatorSource(ride_config, "all_clear", scenarios=scenarios)
    ev = StationEvaluator(ride_config, "sim_overhead", RunMode.SIMULATOR)
    return src, ev


def test_operator_recheck_preset_shape():
    p = PRESETS_BY_ID["operator_recheck"]
    assert p["label"] == "Operator performs visual check"
    assert p["category"] == "recovery"  # audited as a recovery action, not a fault
    assert p["command"] == {"action": "operator_check", "params": {}}


def test_camera_fault_during_gesture_is_recovered_by_operator_recheck(ride_config, scenarios):
    src, ev = _setup(ride_config, scenarios)
    # Camera freezes just before the gesture window (~6.0-7.2 s) and is restored after it.
    r = _run(src, ev, 10.0, [(5.8, {"type": "inject", "preset_id": "freeze_camera"}),
                             (8.5, {"type": "clear_faults"})])
    assert src.world.operator.check_done
    assert _vc(r).status == CheckStatus.UNKNOWN  # gesture never seen: stuck for the rest of the cycle
    r = _run(src, ev, 14.0)
    assert _vc(r).status == CheckStatus.UNKNOWN and r.decision == DispatchDecision.HOLD
    r = _run(src, ev, 18.0, [(14.0, {"type": "inject", "preset_id": "operator_recheck"})])
    assert _vc(r).status == CheckStatus.PASS
    assert r.decision == DispatchDecision.CLEAR


def test_clear_faults_then_operator_recheck_clears_skip_situation(ride_config, scenarios):
    src, ev = _setup(ride_config, scenarios)
    r = _run(src, ev, 10.0, [(1.0, {"type": "inject", "preset_id": "operator_skip_check"})])
    assert _vc(r).status == CheckStatus.UNKNOWN
    r = _run(src, ev, 16.0, [(10.0, {"type": "clear_faults"}),
                             (10.1, {"type": "inject", "preset_id": "operator_recheck"})])
    assert not src.world.persist_skip and not src.world.operator.skip
    assert "operator:check" not in src.world.faults
    assert _vc(r).status == CheckStatus.PASS
    assert r.decision == DispatchDecision.CLEAR


def test_operator_recheck_alone_overrides_a_persistent_skip(ride_config, scenarios):
    src, ev = _setup(ride_config, scenarios)
    _run(src, ev, 10.0, [(1.0, {"type": "inject", "preset_id": "operator_skip_check"})])
    r = _run(src, ev, 16.0, [(10.0, {"type": "inject", "preset_id": "operator_recheck"})])
    assert not src.world.persist_skip
    assert _vc(r).status == CheckStatus.PASS
