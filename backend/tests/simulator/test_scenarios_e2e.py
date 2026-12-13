"""Scenario -> expected decision, driven through the real domain evaluator.

Skipped until app.domain.evaluator (Domain agent) and LooseArticleEngineImpl
(Loose-article agent) exist. Evaluation uses ``now = source.sim_time`` so a
frozen camera (stale frame_timestamp) FAULTs through the freshness rule.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.domain.models import (
    CheckStatus,
    EvaluationResult,
    OperatorAction,
    OperatorActionType,
    RunMode,
)
from app.fusion import MultiCameraEvaluator
from app.simulator import SimulatorSource, load_scenarios
from app.simulator.scenarios import MULTI_CAMERA_SCENARIOS, SCENARIO_DIR

evaluator_mod = pytest.importorskip("app.domain.evaluator")
try:
    from app.loose_articles.engine import LooseArticleEngineImpl  # noqa: F401
except ImportError:  # pragma: no cover - depends on parallel work
    pytest.skip("LooseArticleEngineImpl not available yet", allow_module_level=True)

StationEvaluator = evaluator_mod.StationEvaluator
SCENARIO_IDS = sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml"))
_RESOLUTION = {
    OperatorActionType.GUEST_SECURED_ITEM: "secured",
    OperatorActionType.OPERATOR_REMOVED_ITEM: "removed",
}


def blocking_ids(result: EvaluationResult) -> set[str]:
    ids = {r.check_id for r in result.blocking_reasons}
    ids |= {
        c.check_id for c in result.checks
        if c.blocks_dispatch and c.status not in (CheckStatus.PASS, CheckStatus.NOT_APPLICABLE)
    }
    return ids


def _execute_operator_action(src, ev, event: dict[str, Any], result: EvaluationResult, now: float) -> None:
    action_type = OperatorActionType(event["action_type"])
    target = event.get("target_object_id")
    track = next((t for t in result.articles if t.source_object_id == target), None)
    action = OperatorAction(
        action_type=action_type,
        timestamp=now,
        target_id=track.track_id if track is not None else target,
        reason=event.get("reason"),
    )
    res = ev.apply_operator_action(action, now)
    assert res.accepted, res.message
    if action_type in _RESOLUTION and target:
        ctl = src.apply_control({"type": "resolve_article", "object_id": target,
                                 "resolution": _RESOLUTION[action_type]}, now)
        assert ctl["ok"], ctl


def run_scenario(ride_config, scenarios, sid: str, multi: bool = False):
    sc = scenarios[sid]
    src = SimulatorSource(ride_config, sid, scenarios=scenarios)
    if multi:  # the runtime's evaluator for the demo config (multi-camera fusion)
        ev = MultiCameraEvaluator(ride_config, ride_config.simulator_camera_ids(), RunMode.SIMULATOR)
    else:
        ev = StationEvaluator(ride_config, "sim_overhead", RunMode.SIMULATOR)
    pending = sorted(sc.checkpoints, key=lambda c: c["t"])
    seen: list[tuple[dict[str, Any], EvaluationResult]] = []
    result = None
    for _ in range(int(round(sc.duration_s / src.DT))):
        frame = src.step()
        now = src.sim_time
        result = (ev.evaluate(frame.observation, now, frame.extra_observations) if multi
                  else ev.evaluate(frame.observation, now))
        for event in frame.events:
            if event["kind"] == "operator_action":
                _execute_operator_action(src, ev, event, result, now)
        while pending and now >= pending[0]["t"] - 1e-6:
            seen.append((pending.pop(0), result))
    assert result is not None and not pending
    return sc, result, seen


@pytest.fixture(scope="module")
def all_scenarios():
    return load_scenarios()


@pytest.mark.parametrize("multi", [False, True], ids=["single", "fused"])
@pytest.mark.parametrize("sid", SCENARIO_IDS)
def test_scenario_reaches_expected_decision(ride_config, all_scenarios, sid, multi):
    if not multi and sid in MULTI_CAMERA_SCENARIOS:
        pytest.skip("multi-camera scenario: decided by several angles")
    sc, result, seen = run_scenario(ride_config, all_scenarios, sid, multi)
    for cp, res in seen:
        assert res.decision.value == cp["decision"], f"{sid} checkpoint t={cp['t']}: {blocking_ids(res)}"
        assert set(cp.get("blocking_checks", [])) <= blocking_ids(res)
    assert result.decision == sc.expected.decision, f"{sid}: blocking={sorted(blocking_ids(result))}"
    assert set(sc.expected.blocking_checks) <= blocking_ids(result)


def test_empty_seat_restraint_is_non_blocking_warning(ride_config, all_scenarios):
    _, result, _ = run_scenario(ride_config, all_scenarios, "empty_seat_restraint_open")
    check = next(c for c in result.checks if c.check_id == "seat.C3-R2-S2.restraint")
    assert check.status == CheckStatus.WARN and not check.blocks_dispatch


def test_ambiguous_seat_association_holds_both_candidate_seats(ride_config, all_scenarios):
    _, result, _ = run_scenario(ride_config, all_scenarios, "ambiguous_seat_association")
    track = next(t for t in result.articles if t.source_object_id == "boundary_phone")
    assert track.seat_id is None
    assert sorted(track.candidate_seats) == ["C2-R2-S1", "C2-R2-S2"]
    for sid in ("C2-R2-S1", "C2-R2-S2"):
        c = next(c for c in result.checks if c.check_id == f"seat.{sid}.loose_article")
        assert c.status == CheckStatus.HOLD and c.blocks_dispatch
        assert sorted(c.candidate_seats) == ["C2-R2-S1", "C2-R2-S2"]
