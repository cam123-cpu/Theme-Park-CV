from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from app.simulator import REQUIRED_SCENARIOS, load_scenarios
from app.simulator.scenarios import SCENARIO_DIR

ALL_IDS = sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml"))
GOOD = {
    "scenario_id": "x",
    "title": "X",
    "description": "d",
    "category": "baseline",
    "timeline": [{"t": 1.0, "action": "set_gate", "params": {"gate": "G1", "state": "OPEN"}}],
    "expected": {"decision": "HOLD", "blocking_checks": ["station.gate.G1"]},
}


def _write(tmp: Path, name: str, data: dict) -> None:
    (tmp / f"{name}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def test_all_scenarios_load(scenarios):
    assert len(scenarios) >= len(REQUIRED_SCENARIOS)


def test_required_scenarios_present(scenarios):
    missing = set(REQUIRED_SCENARIOS) - set(scenarios)
    assert not missing


def test_file_name_matches_id(scenarios):
    assert sorted(scenarios) == ALL_IDS


@pytest.mark.parametrize("sid", ALL_IDS)
def test_scenario_well_formed(scenarios, ride_config, sid):
    sc = scenarios[sid]
    assert sc.title and sc.description
    assert sc.expected is not None
    assert sc.expected.settle_by_s <= sc.duration_s
    seats, gates = set(ride_config.seat_ids()), set(ride_config.station_policy.gate_ids)
    pattern = re.compile(
        r"^(seat\.(?P<seat>[^.]+)\.(occupancy|restraint|belt|posture|loose_article)"
        r"|station\.gate\.(?P<gate>\w+)|station\.(restricted_zone|platform_objects|train_alignment)"
        r"|operator\.visual_check|camera\.(?P<cam>\w+)\.(freshness|quality)|model\.health)$"
    )
    checks = list(sc.expected.blocking_checks)
    for cp in sc.checkpoints:
        checks += cp.get("blocking_checks", [])
    for cid in checks:
        m = pattern.match(cid)
        assert m, cid
        assert m.group("seat") in (None, *seats)
        assert m.group("gate") in (None, *gates)
        assert m.group("cam") in (None, *ride_config.simulator_camera_ids())  # multi-camera scenarios
    for ev in sc.timeline:
        assert 0 <= ev.t < sc.duration_s
    if sc.expected.decision.value != "CLEAR":
        assert checks, "non-CLEAR scenarios must name blocking checks"


@pytest.mark.parametrize("sid", [s for s in ALL_IDS if s != "all_clear"])
def test_faults_injected_after_boarding(scenarios, sid):
    for ev in scenarios[sid].timeline:
        assert ev.t >= 10.0, f"{sid}: {ev.action} at {ev.t} happens before the station approaches clear"


def test_duplicate_id_rejected(tmp_path):
    _write(tmp_path, "a", GOOD)
    _write(tmp_path, "b", GOOD)
    with pytest.raises(ValueError, match="duplicate"):
        load_scenarios(tmp_path)


def test_unknown_action_rejected(tmp_path):
    _write(tmp_path, "a", {**GOOD, "timeline": [{"t": 1, "action": "teleport", "params": {}}]})
    with pytest.raises(ValueError, match="unknown simulator action"):
        load_scenarios(tmp_path)


def test_missing_params_rejected(tmp_path):
    _write(tmp_path, "a", {**GOOD, "timeline": [{"t": 1, "action": "set_restraint", "params": {"seat": "C1-R1-S1"}}]})
    with pytest.raises(ValueError, match="missing params"):
        load_scenarios(tmp_path)


def test_bad_enum_value_rejected(tmp_path):
    bad = [{"t": 1, "action": "set_gate", "params": {"gate": "G1", "state": "AJAR"}}]
    _write(tmp_path, "a", {**GOOD, "timeline": bad})
    with pytest.raises(ValueError, match="invalid state"):
        load_scenarios(tmp_path)


def test_unknown_initial_key_rejected(tmp_path):
    _write(tmp_path, "a", {**GOOD, "initial": {"weather": "rain"}})
    with pytest.raises(ValueError, match="initial"):
        load_scenarios(tmp_path)


def test_pydantic_errors_raise_value_error(tmp_path):
    _write(tmp_path, "a", {**GOOD, "category": "nonsense"})
    with pytest.raises(ValueError, match="invalid scenario"):
        load_scenarios(tmp_path)


def test_empty_dir_rejected(tmp_path):
    with pytest.raises(ValueError, match="no scenario files"):
        load_scenarios(tmp_path)
