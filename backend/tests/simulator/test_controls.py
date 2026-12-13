from __future__ import annotations

import json

import pytest

from app.domain.models import (
    BeltState,
    GateState,
    Occupancy,
    OperatorGesture,
    Posture,
    RestraintState,
    StationState,
)
from app.simulator import FAULT_PRESETS
from app.simulator.geometry import poly_bounds, rect_inside

from .conftest import run_until

REQUIRED_PRESETS = {
    "raise_lap_bar_C2-R1-S2", "partial_restraint_C1-R2-S1", "unbuckle_C3-R1-S1", "phone_in_hand_C2-R1-S2",
    "move_phone_to_bin_C2-R1-S2", "hat_on_C1-R2-S1", "bag_on_lap_C3-R1-S2", "bottle_feet_C1-R1-S2",
    "drop_object_platform", "lean_out_C3-R2-S1", "slump_C2-R2-S1", "open_gate_G3", "obstruct_gate_G5",
    "person_in_restricted_zone", "operator_skip_check", "occlude_seat_C1-R1-S2", "freeze_camera",
    "camera_fail", "dim_lights", "operator_recheck",
}
# Presets that resolve a situation rather than create a fault: no active fault afterwards.
RECOVERY_PRESETS = {"move_phone_to_bin_C2-R1-S2", "operator_recheck"}


def _state(src) -> str:
    gt = src.last_frame.ground_truth.model_dump(mode="json")
    gt.pop("t")
    w = src.world
    extra = {"gates": {k: v.value for k, v in w.gates.items()}, "persons": sorted(w.persons),
             "cam": [w.cam.lighting, w.cam.frozen, w.cam.failed], "skip": w.operator.skip,
             "occ": {s: r.occlusion for s, r in w.riders.items()}}
    return json.dumps([gt, extra], sort_keys=True)


def _bin_rect(ride_config):
    zone = next(z for z in ride_config.camera("sim_overhead").zones if z.zone_id == "storage_bins")
    return poly_bounds(zone.polygon)


def test_preset_catalogue(ride_config):
    ids = [p["id"] for p in FAULT_PRESETS]
    assert len(ids) == len(set(ids))
    assert REQUIRED_PRESETS <= set(ids)
    for p in FAULT_PRESETS:
        assert {"id", "label", "category", "description", "command"} <= set(p)
        assert {"action", "params"} == set(p["command"])


@pytest.mark.parametrize("preset_id", [p["id"] for p in FAULT_PRESETS])
def test_every_preset_applies_and_changes_world(make_source, preset_id):
    src = make_source()
    run_until(src, 10.0)
    if preset_id == "move_phone_to_bin_C2-R1-S2":
        assert src.apply_control({"type": "inject", "preset_id": "phone_in_hand_C2-R1-S2"}, 0)["ok"]
        src.step()
    if preset_id == "operator_recheck":  # recovery preset: start from an operator_skip_check situation
        assert src.apply_control({"type": "inject", "preset_id": "operator_skip_check"}, 0)["ok"]
        src.step()
    if preset_id == "operator_skip_check":  # check already done this cycle: verify it persists to next
        src = make_source()
        src.step()
    before = _state(src)
    res = src.apply_control({"type": "inject", "preset_id": preset_id}, 0)
    assert res["ok"], res
    assert res["fault_id"] == preset_id
    src.step()
    assert _state(src) != before
    if preset_id not in RECOVERY_PRESETS:
        assert preset_id in src.active_faults
    for _ in range(20):
        src.step()  # keeps running cleanly


def test_move_phone_to_bin_requires_phone(make_source, ride_config):
    src = make_source()
    run_until(src, 10.0)
    assert not src.apply_control({"type": "inject", "preset_id": "move_phone_to_bin_C2-R1-S2"}, 0)["ok"]
    src.apply_control({"type": "inject", "preset_id": "phone_in_hand_C2-R1-S2"}, 0)
    src.step()
    assert src.apply_control({"type": "inject", "preset_id": "move_phone_to_bin_C2-R1-S2"}, 0)["ok"]
    f = run_until(src, 11.5)
    art = next(a for a in f.observation.articles if a.track_hint == "inj_phone_C2-R1-S2")
    assert art.observed_location.value == "STORAGE_BIN"
    assert rect_inside((art.bbox.x1, art.bbox.y1, art.bbox.x2, art.bbox.y2), _bin_rect(ride_config))
    assert f.ground_truth.article_states["inj_phone_C2-R1-S2"].value == "SECURED"
    assert "phone_in_hand_C2-R1-S2" not in src.active_faults


def test_clear_faults_restores_all_clear(make_source):
    src = make_source()
    run_until(src, 10.0)
    for pid in ["raise_lap_bar_C2-R1-S2", "unbuckle_C3-R1-S1", "lean_out_C3-R2-S1", "phone_in_hand_C2-R1-S2",
                "open_gate_G3", "obstruct_gate_G5", "person_in_restricted_zone", "occlude_seat_C1-R1-S2",
                "dim_lights", "freeze_camera", "drop_object_platform"]:
        assert src.apply_control({"type": "inject", "preset_id": pid}, 0)["ok"], pid
    run_until(src, 11.0)
    assert len(src.active_faults) == 11
    res = src.apply_control({"type": "clear_faults"}, 0)
    assert res["ok"]
    f = run_until(src, 12.5)
    assert src.active_faults == [] and f.ground_truth.active_faults == []
    o = f.observation
    assert o.health.status.value == "OK" and o.health.lighting_score == 1.0
    assert all(g.state == GateState.CLOSED for g in o.gates)
    for s in o.seats:
        assert s.occupancy == Occupancy.OCCUPIED
        assert s.restraint == RestraintState.LOCKED and s.belt == BeltState.BUCKLED
        assert s.posture == Posture.UPRIGHT and not s.occluded
    assert o.articles == []
    assert [p.track_id for p in o.persons] == ["operator"]


def test_clear_faults_restores_scripted_faults(make_source):
    src = make_source("multiple_faults")
    run_until(src, 12.0)
    src.apply_control({"type": "clear_faults"}, 0)
    f = src.step()
    assert not f.ground_truth.active_faults
    assert f.ground_truth.seat_truth["C2-R1-S2"]["restraint"] == "LOCKED"


def test_resolve_article_secured_moves_to_storage_bin(make_source, ride_config):
    src = make_source("phone_in_hand")
    run_until(src, 12.0)
    res = src.apply_control({"type": "resolve_article", "object_id": "phone_hand", "resolution": "secured"}, 0)
    assert res["ok"]
    mid = src.step().scene.articles[0]
    assert not mid.secured  # animating
    f = run_until(src, 13.0)
    art = f.observation.articles[0]
    assert art.observed_location.value == "STORAGE_BIN"
    assert rect_inside((art.bbox.x1, art.bbox.y1, art.bbox.x2, art.bbox.y2), _bin_rect(ride_config))
    assert f.scene.articles[0].secured
    assert f.ground_truth.article_states["phone_hand"].value == "SECURED"


def test_resolve_article_removed_disappears(make_source):
    src = make_source("bag_on_lap")
    run_until(src, 12.0)
    res = src.apply_control({"type": "resolve_article", "object_id": "bag_lap", "resolution": "removed"}, 0)
    assert res["ok"]
    f = src.step()
    assert f.observation.articles == []  # in the operator's hands, not a platform object
    assert f.scene.articles  # still animating towards the operator
    f = run_until(src, 13.0)
    assert f.scene.articles == []
    assert f.ground_truth.article_states["bag_lap"].value == "OPERATOR_REMOVED"
    assert src.active_faults == []


def test_resolve_article_unknown_rejected(make_source):
    src = make_source()
    src.step()
    assert not src.apply_control({"type": "resolve_article", "object_id": "nope", "resolution": "secured"}, 0)["ok"]
    src2 = make_source("phone_in_hand")
    run_until(src2, 12.0)
    bad = src2.apply_control({"type": "resolve_article", "object_id": "phone_hand", "resolution": "eaten"}, 0)
    assert not bad["ok"]


@pytest.mark.parametrize("command", [
    {"type": "explode"},
    {},
    {"type": "inject", "preset_id": "no_such_preset"},
    {"type": "command", "action": "teleport", "params": {}},
    {"type": "command", "action": "set_restraint", "params": {"seat": "C9-R9-S9", "state": "OPEN"}},
    {"type": "command", "action": "set_restraint", "params": {"seat": "C1-R1-S1"}},
    {"type": "load_scenario", "scenario_id": "nope"},
    # make_article input errors are ActionErrors (rejected cleanly, never escape step())
    {"type": "command", "action": "add_article",
     "params": {"object_id": "x1", "class": "PHONE", "location": "LAP", "seat": "C9-R9-S9"}},
    {"type": "command", "action": "add_article",
     "params": {"object_id": "x2", "class": "PHONE", "location": "LAP", "seat": "C1-R1-S1", "between": "C9-R9-S9"}},
    {"type": "command", "action": "add_article",
     "params": {"object_id": "x3", "class": "PHONE", "location": "LAP", "seat": "C1-R1-S1", "between": "C1-R1-S1"}},
    {"type": "command", "action": "add_article",
     "params": {"object_id": "x4", "class": "PHONE", "location": "LAP", "seat": "C1-R1-S1", "x": "left"}},
])
def test_bad_controls_return_not_ok(make_source, command):
    src = make_source()
    src.step()
    res = src.apply_control(command, 0)
    assert res["ok"] is False and res["message"]
    src.step()  # the world is still usable


def test_belt_not_applicable_on_occupied_seat_is_a_clearable_fault(make_source):
    src = make_source()
    run_until(src, 10.0)
    cmd = {"type": "command", "action": "set_belt", "params": {"seat": "C1-R1-S1", "state": "NOT_APPLICABLE"}}
    res = src.apply_control(cmd, 0)
    assert res["ok"] and "seat:C1-R1-S1:belt" in src.world.faults and src.active_faults
    assert src.apply_control({"type": "clear_faults"}, 0)["ok"]
    f = src.step()
    assert src.active_faults == []
    assert next(s for s in f.observation.seats if s.seat_id == "C1-R1-S1").belt == BeltState.BUCKLED


def test_guest_move_reports_item_in_hand_during_transit(make_source):
    src = make_source("secured_zippered_pouch_pass")
    run_until(src, 10.0)
    art = next(iter(src.world.articles.values()))
    cmd = {"type": "command", "action": "move_article", "params": {"object_id": art.object_id, "to": "STORAGE_BIN"}}
    assert src.apply_control(cmd, 0)["ok"]
    mid = src.step().observation.articles
    assert [a.observed_location.value for a in mid] == ["HAND"]  # not the pouch it is leaving
    f = run_until(src, 11.0)
    assert [a.observed_location.value for a in f.observation.articles] == ["STORAGE_BIN"]


def test_command_vocabulary_returns_fault_id(make_source):
    src = make_source()
    run_until(src, 10.0)
    res = src.apply_control({"type": "command", "action": "set_gate", "params": {"gate": "G2", "state": "OPEN"}}, 0)
    assert res["ok"] and res["fault_id"] in src.active_faults
    assert src.step().observation.gates[1].state == GateState.OPEN


def test_load_scenario_restarts(make_source):
    src = make_source()
    src.next_frame(50.0)
    src.next_frame(60.0)
    res = src.apply_control({"type": "load_scenario", "scenario_id": "lap_bar_open"}, 60.0)
    assert res["ok"]
    assert src.scenario.scenario_id == "lap_bar_open" and src.world.t == 0.0
    f = src.next_frame(60.1)
    assert f.observation.timestamp == pytest.approx(60.1)
    assert f.scene.phase == "BOARDING"
    assert any(e["kind"] == "scenario_loaded" for e in f.events)


def _drive_cycle(src):
    run_until(src, 10.0)
    src.on_station_state(StationState.CHECKING, 0)
    src.on_station_state(StationState.READY, 0)
    src.on_station_state(StationState.DISPATCHING, 0)
    f = run_until(src, 11.0)
    assert f.scene.phase == "DISPATCHED"
    assert f.scene.train_offset_x > 0 and not f.observation.train.aligned
    assert not f.observation.loading_complete
    src.on_station_state(StationState.CYCLE_RUNNING, 0)
    f = run_until(src, 14.0)
    assert not f.scene.train_visible and not f.observation.train.present
    assert all(s.occupancy == Occupancy.EMPTY for s in f.observation.seats)
    src.on_station_state(StationState.UNLOADING, 0)
    f = run_until(src, 15.0)
    assert f.scene.phase == "RETURNING" and f.scene.train_offset_x < 0
    f = run_until(src, 16.0)
    assert f.scene.phase == "UNLOADING" and f.observation.train.aligned
    f = run_until(src, 19.0)
    assert all(s.occupancy == Occupancy.EMPTY for s in f.observation.seats)
    assert f.observation.articles == []
    return f


def test_station_cycle_departs_returns_unloads_and_reboards(make_source):
    src = make_source("phone_in_hand")
    _drive_cycle(src)
    src.on_station_state(StationState.LOADING, 0)
    assert src.cycle == 1
    f = src.step()
    assert f.scene.phase == "BOARDING" and not f.observation.loading_complete
    assert all(g.state == GateState.OPEN for g in f.observation.gates)
    start = src.world.t
    f = run_until(src, start + 10.0)
    assert f.scene.phase == "READY_WAIT"
    assert all(s.restraint == RestraintState.LOCKED for s in f.observation.seats)
    f = run_until(src, start + 12.0)  # timeline replays relative to the new cycle
    assert [a.track_hint for a in f.observation.articles] == ["phone_hand"]


def test_new_cycle_mixes_cycle_into_seed(make_source):
    src = make_source()
    palettes0 = [r.palette for r in src.world.riders.values()]
    _drive_cycle(src)
    src.on_station_state(StationState.LOADING, 0)
    assert [r.palette for r in src.world.riders.values()] != palettes0


def test_injected_faults_reset_on_new_cycle_except_skip(make_source):
    src = make_source()
    run_until(src, 10.0)
    src.apply_control({"type": "inject", "preset_id": "operator_skip_check"}, 0)
    src.apply_control({"type": "inject", "preset_id": "unbuckle_C3-R1-S1"}, 0)
    _drive_cycle(src)
    src.on_station_state(StationState.LOADING, 0)
    assert src.active_faults == ["operator_skip_check"]
    start = src.world.t
    for _ in range(100):
        o = src.step().observation
        assert all(p.gesture == OperatorGesture.NONE for p in o.persons)
    src.apply_control({"type": "clear_faults"}, 0)
    seen = False
    for _ in range(40):
        o = src.step().observation
        seen |= any(p.gesture == OperatorGesture.VISUAL_CHECK for p in o.persons)
    assert seen and src.world.t > start


def test_scripted_operator_action_emitted(make_source):
    src = make_source("loose_article_cleared_by_operator")
    events = []
    for _ in range(150):
        events += src.step().events
    ops = [e for e in events if e["kind"] == "operator_action"]
    assert len(ops) == 1
    assert ops[0]["action_type"] == "OPERATOR_REMOVED_ITEM"
    assert ops[0]["target_object_id"] == "phone_removed"
    assert ops[0]["t"] == pytest.approx(14.0)
    assert src.world.articles  # simulator does not execute it itself


def test_next_frame_catchup_keeps_intermediate_events(ride_config):
    """At speed > 1x next_frame steps several times per call; scripted operator
    actions from intermediate steps must not be dropped (regression)."""
    from app.simulator.engine import SimulatorSource

    src = SimulatorSource(ride_config, "loose_article_cleared_by_operator")
    src.next_frame(0.0)
    seen = []
    now = 0.0
    while now < 20.0:
        now += 0.4  # 4 sim steps per call
        frame = src.next_frame(now)
        seen.extend(e for e in frame.events if e.get("kind") == "operator_action")
    assert seen, "scripted operator_action lost during catch-up"
