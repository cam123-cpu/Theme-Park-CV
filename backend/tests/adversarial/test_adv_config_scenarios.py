"""Adversarial: malformed ride configs (ConfigError) and malformed scenarios (ValueError)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from app.config.loader import REPO_ROOT, ConfigError, load_ride_config
from app.simulator import SimulatorSource, load_scenarios
from app.simulator.scenarios import SCENARIO_DIR

BASE = REPO_ROOT / "config" / "rides" / "demo_coaster.yaml"


@pytest.fixture(scope="module")
def base_raw() -> dict:
    return yaml.safe_load(BASE.read_text(encoding="utf-8"))


def _write(tmp_path: Path, raw) -> Path:
    p = tmp_path / "ride.yaml"
    p.write_text(raw if isinstance(raw, str) else yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return p


def _sim_cam(raw):
    return next(c for c in raw["cameras"] if c["camera_id"] == raw["primary_camera_simulator"])


def _mut_missing_seat_region(raw):
    cam = _sim_cam(raw)
    cam["seat_regions"].pop(next(iter(cam["seat_regions"])))


def _mut_all_seat_regions_gone(raw):
    _sim_cam(raw)["seat_regions"] = {}


def _mut_unknown_top_key(raw):
    raw["dispatch_without_checks"] = True


def _mut_unknown_nested_key(raw):
    raw.setdefault("stability", {})["skip_stability"] = True


def _mut_pass_conf_too_high(raw):
    raw.setdefault("confidence", {})["pass_min_conf"] = 1.5


def _mut_pass_conf_unsafe(raw):
    raw.setdefault("confidence", {})["pass_min_conf"] = 0.3


def _mut_negative_stale(raw):
    raw.setdefault("system_health", {})["stale_frame_timeout_ms"] = -1


def _mut_zero_stable_frames(raw):
    raw.setdefault("stability", {})["pass_stable_frames"] = 0


def _mut_hold_below_detect(raw):
    th = raw.setdefault("loose_articles", {}).setdefault("thresholds", {})
    th["detect_min_conf"] = 0.8
    th["immediate_hold_conf"] = 0.5


def _mut_gate_without_polygon(raw):
    raw.setdefault("station_policy", {}).setdefault("gate_ids", []).append("G99")


def _mut_bad_primary_camera(raw):
    raw["primary_camera_simulator"] = "nope_cam"


def _mut_seat_region_not_in_layout(raw):
    _sim_cam(raw)["seat_regions"]["C9-R9-S9"] = [[0, 0], [1, 0], [1, 1]]


def _mut_degenerate_polygon(raw):
    cam = _sim_cam(raw)
    k = next(iter(cam["seat_regions"]))
    cam["seat_regions"][k] = [[0, 0], [1, 1]]


def _mut_bad_enum(raw):
    raw.setdefault("seat_policy", {})["empty_seat_restraint_policy"] = "IGNORE"


def _mut_threshold_string(raw):
    raw.setdefault("confidence", {})["occupancy_min_conf"] = "high"


def _mut_duplicate_camera(raw):
    raw["cameras"].append(copy.deepcopy(raw["cameras"][0]))


MUTATIONS = [
    _mut_missing_seat_region, _mut_all_seat_regions_gone, _mut_unknown_top_key, _mut_unknown_nested_key,
    _mut_pass_conf_too_high, _mut_pass_conf_unsafe, _mut_negative_stale, _mut_zero_stable_frames,
    _mut_hold_below_detect, _mut_gate_without_polygon, _mut_bad_primary_camera, _mut_seat_region_not_in_layout,
    _mut_degenerate_polygon, _mut_bad_enum, _mut_threshold_string, _mut_duplicate_camera,
]


@pytest.mark.parametrize("mutate", MUTATIONS, ids=[m.__name__[5:] for m in MUTATIONS])
def test_malformed_config_raises_config_error(tmp_path, base_raw, mutate):
    raw = copy.deepcopy(base_raw)
    mutate(raw)
    with pytest.raises(ConfigError):
        load_ride_config(_write(tmp_path, raw))


@pytest.mark.parametrize("text", ["", "- just\n- a list\n", "cameras: [unclosed", "42"])
def test_non_mapping_or_invalid_yaml_config_raises(tmp_path, text):
    with pytest.raises(ConfigError):
        load_ride_config(_write(tmp_path, text))


def test_missing_config_file_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_ride_config(tmp_path / "does_not_exist.yaml")


def test_base_config_still_valid(tmp_path, base_raw):
    assert load_ride_config(_write(tmp_path, copy.deepcopy(base_raw))).config.seat_ids()


# ---------------------------------------------------------------- scenarios


@pytest.fixture
def scen_dir(tmp_path):
    d = tmp_path / "scen"
    d.mkdir()
    (d / "all_clear.yaml").write_text((SCENARIO_DIR / "all_clear.yaml").read_text(encoding="utf-8"),
                                      encoding="utf-8")
    return d


def _scenario(**over):
    raw = {
        "scenario_id": "evil", "title": "evil", "description": "adversarial", "category": "system",
        "duration_s": 12.0, "initial": {}, "timeline": [],
        "expected": {"decision": "HOLD", "blocking_checks": [], "settle_by_s": 10.0},
    }
    raw.update(over)
    return raw


BAD_SCENARIOS = {
    "unknown_action": _scenario(timeline=[{"t": 11.0, "action": "teleport_train", "params": {}}]),
    "missing_param": _scenario(timeline=[{"t": 11.0, "action": "set_restraint", "params": {"seat": "C1-R1-S1"}}]),
    "unknown_initial": _scenario(initial={"god_mode": True}),
    "bad_article_class": _scenario(initial={"articles": [{"object_id": "x", "class": "LASER", "location": "LAP"}]}),
    "bad_location": _scenario(initial={"articles": [{"object_id": "x", "class": "PHONE", "location": "MOON"}]}),
    "article_missing_key": _scenario(initial={"articles": [{"object_id": "x", "class": "PHONE"}]}),
    "bad_checkpoint": _scenario(checkpoints=[{"t": 11.0}]),
    "bad_checkpoint_decision": _scenario(checkpoints=[{"t": 11.0, "decision": "MAYBE"}]),
    "settle_after_end": _scenario(expected={"decision": "HOLD", "settle_by_s": 99.0}),
    "unknown_top_key": _scenario(auto_dispatch=True),
    "bad_category": _scenario(category="chaos"),
    "bad_expected_decision": _scenario(expected={"decision": "GO"}),
    "bad_operator_action": _scenario(timeline=[{"t": 11.0, "action": "operator_action",
                                                "params": {"action_type": "DISPATCH_NOW"}}]),
    "bad_restraint_override": _scenario(initial={"restraint_overrides": {"C1-R1-S1": "WELDED"}}),
}


@pytest.mark.parametrize("name", sorted(BAD_SCENARIOS))
def test_malformed_scenario_raises_value_error(scen_dir, name):
    (scen_dir / "evil.yaml").write_text(yaml.safe_dump(BAD_SCENARIOS[name]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_scenarios(scen_dir)


def test_duplicate_scenario_id_raises(scen_dir):
    (scen_dir / "copy.yaml").write_text((SCENARIO_DIR / "all_clear.yaml").read_text(encoding="utf-8"),
                                        encoding="utf-8")
    with pytest.raises(ValueError):
        load_scenarios(scen_dir)


def test_runtime_bad_controls_are_rejected_not_crashing(ride_config):
    src = SimulatorSource(ride_config, "all_clear")
    src.step()
    for cmd in ({"type": "inject", "preset_id": "nuke"}, {"type": "command", "action": "teleport", "params": {}},
                {"type": "command", "action": "set_restraint", "params": {"seat": "C9-R9-S9", "state": "OPEN"}},
                {"type": "resolve_article", "object_id": "ghost", "resolution": "secured"},
                {"type": "load_scenario", "scenario_id": "nope"}, {"type": "self_destruct"}, {}):
        res = src.apply_control(cmd, src.sim_time)
        assert res["ok"] is False, cmd
    assert src.step().observation is not None
