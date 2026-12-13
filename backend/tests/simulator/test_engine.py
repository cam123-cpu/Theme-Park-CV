from __future__ import annotations

import json

import pytest

from app.domain.interfaces import FrameSource
from app.domain.models import (
    BeltState,
    CameraStatus,
    EvidenceSource,
    GateState,
    Occupancy,
    OperatorGesture,
    PersonRole,
    RestraintState,
    RunMode,
)
from app.simulator.geometry import point_in_poly, poly_bounds, rect_inside

from .conftest import run_until


def _obs_json(frames) -> str:
    return json.dumps([f.observation.model_dump(mode="json") for f in frames], sort_keys=True)


def test_implements_frame_source_protocol(make_source):
    src = make_source()
    assert isinstance(src, FrameSource)
    assert src.mode == RunMode.SIMULATOR
    assert src.source_version == "station-sim/1.0.0"


def test_step_advances_exactly_dt(make_source):
    src = make_source()
    f1, f2 = src.step(), src.step()
    assert f1.observation.timestamp == pytest.approx(0.1)
    assert f2.observation.timestamp == pytest.approx(0.2)
    assert f2.observation.frame_id == f1.observation.frame_id + 1
    assert f2.observation.source == EvidenceSource.SIMULATED_GROUND_TRUTH
    assert f2.scene is not None and f2.ground_truth is not None


@pytest.mark.parametrize("sid", ["all_clear", "loose_article_demo_sequence", "low_light_uncertain"])
def test_same_seed_identical_stream(make_source, sid):
    a = make_source(sid)
    b = make_source(sid)
    assert _obs_json([a.step() for _ in range(150)]) == _obs_json([b.step() for _ in range(150)])


def test_different_seed_changes_noise(make_source):
    a, b = make_source(seed=1), make_source(seed=2)
    assert _obs_json([a.step() for _ in range(20)]) != _obs_json([b.step() for _ in range(20)])


def test_boarding_locks_seats_sequentially(make_source, ride_config):
    src = make_source()
    locked_at: dict[str, float] = {}
    for _ in range(80):
        f = src.step()
        for s in f.observation.seats:
            if s.restraint == RestraintState.LOCKED and s.seat_id not in locked_at:
                locked_at[s.seat_id] = round(src.sim_time, 2)
    order = sorted(locked_at, key=locked_at.get)
    assert order == ride_config.seat_ids()
    times = [locked_at[s] for s in order]
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    assert all(0.3 <= g <= 0.6 for g in gaps), gaps


def test_loading_complete_and_operator_check_timing(make_source):
    src = make_source()
    complete_at = gesture_start = None
    gesture_frames = 0
    for _ in range(100):
        o = src.step().observation
        if o.loading_complete and complete_at is None:
            complete_at = src.sim_time
            assert all(g.state == GateState.CLOSED for g in o.gates)
        op = next(p for p in o.persons if p.role == PersonRole.OPERATOR)
        if op.gesture == OperatorGesture.VISUAL_CHECK:
            gesture_start = gesture_start or src.sim_time
            gesture_frames += int(o.loading_complete)
            assert op.gesture_conf >= 0.8
    assert complete_at is not None and complete_at <= 8.0
    assert gesture_start is not None and gesture_start <= 8.0
    assert gesture_frames >= 10  # held >= 1 s after loading_complete
    assert src.phase == "READY_WAIT"


def test_ground_truth_matches_world(make_source):
    src = make_source("multiple_faults")
    f = run_until(src, 12.0)
    gt = f.ground_truth
    assert gt.seat_truth["C2-R1-S2"]["restraint"] == "OPEN"
    assert gt.seat_truth["C3-R2-S2"]["belt"] == "UNBUCKLED"
    assert gt.article_seats["phone_multi"] == "C1-R1-S1"
    assert gt.article_states["phone_multi"].value == "UNSECURED"
    assert len(gt.active_faults) == 4 and gt.active_faults == src.active_faults
    for s in f.observation.seats:
        truth = gt.seat_truth[s.seat_id]
        assert s.occupancy.value == truth["occupancy"]
        assert s.restraint.value == truth["restraint"]
        assert s.belt.value == truth["belt"]
    art = f.observation.articles[0]
    assert art.ground_truth_seat_id == "C1-R1-S1"


def test_upright_rider_bbox_inside_seat_polygon(make_source, ride_config):
    src = make_source()
    f = run_until(src, 10.0)
    polys = ride_config.camera("sim_overhead").seat_regions
    for s in f.observation.seats:
        assert s.occupancy == Occupancy.OCCUPIED
        b = s.rider_bbox
        assert rect_inside((b.x1, b.y1, b.x2, b.y2), poly_bounds(polys[s.seat_id]))


@pytest.mark.parametrize("posture", ["LEANING_OUT", "STANDING"])
def test_out_of_envelope_bbox_extends_beyond_seat(make_source, ride_config, posture):
    src = make_source()
    run_until(src, 10.0)
    src.apply_control({"type": "command", "action": "set_posture",
                       "params": {"seat": "C3-R2-S1", "posture": posture}}, 0)
    seat = next(s for s in src.step().observation.seats if s.seat_id == "C3-R2-S1")
    b = seat.rider_bbox
    poly = ride_config.camera("sim_overhead").seat_regions["C3-R2-S1"]
    assert not rect_inside((b.x1, b.y1, b.x2, b.y2), poly_bounds(poly))


ZONE_FOR = {"STORAGE_BIN": "storage_bins", "PLATFORM": "load_platform", "RESTRICTED_ZONE": "dispatch_envelope"}


@pytest.mark.parametrize("location", [
    "HAND", "LAP", "FEET", "HEAD", "OPEN_BAG", "OPEN_POCKET", "ZIPPERED_POUCH",
    "STORAGE_BIN", "PLATFORM", "RESTRICTED_ZONE",
])
@pytest.mark.parametrize("cls", ["PHONE", "UMBRELLA", "BAG"])
def test_article_bbox_in_correct_region(make_source, ride_config, location, cls):
    cam = ride_config.camera("sim_overhead")
    src = make_source()
    run_until(src, 10.0)
    res = src.apply_control({"type": "command", "action": "add_article", "params": {
        "object_id": "obj", "seat": "C2-R1-S2", "class": cls, "location": location}}, 0)
    assert res["ok"], res
    art = next(a for a in src.step().observation.articles if a.track_hint == "obj")
    rect = (art.bbox.x1, art.bbox.y1, art.bbox.x2, art.bbox.y2)
    if location in ZONE_FOR:
        zone = next(z for z in cam.zones if z.zone_id == ZONE_FOR[location])
        assert rect_inside(rect, poly_bounds(zone.polygon))
    else:
        seat = poly_bounds(cam.seat_regions["C2-R1-S2"])
        assert rect_inside(rect, seat)
        cy = art.bbox.cy
        if location == "FEET":
            assert cy > (seat[1] + seat[3]) / 2
        if location == "HEAD":
            assert cy < (seat[1] + seat[3]) / 2
    assert art.observed_location.value == location
    assert art.containment_conf >= 0.85
    assert art.ground_truth_seat_id == "C2-R1-S2"


def test_camera_stale_freezes_frame_timestamp(make_source):
    src = make_source("camera_stale")
    before = run_until(src, 10.9).observation
    frames = [src.step() for _ in range(15)]
    for f in frames:
        h = f.observation.health
        assert h.frame_timestamp == pytest.approx(before.timestamp)
        assert f.observation.frame_id == before.frame_id
        assert h.status == CameraStatus.STALE
        assert f.scene.camera_frozen
    assert src.sim_time == pytest.approx(12.4)
    assert src.sim_time - frames[-1].observation.health.frame_timestamp > 0.5


def test_camera_fail_and_restore(make_source):
    src = make_source()
    run_until(src, 10.0)
    src.apply_control({"type": "inject", "preset_id": "camera_fail"}, 0)
    f = src.step()
    assert f.observation.health.status == CameraStatus.FAILED
    src.apply_control({"type": "command", "action": "camera_restore", "params": {}}, 0)
    f2 = src.step()
    assert f2.observation.health.status == CameraStatus.OK
    assert f2.observation.frame_id > f.observation.frame_id


def test_low_light_lowers_confidence_below_pass(make_source):
    src = make_source("low_light_uncertain")
    nominal = run_until(src, 10.0).observation
    assert min(s.restraint_conf for s in nominal.seats) >= 0.9
    dark = run_until(src, 12.0).observation
    assert all(s.restraint_conf < 0.8 for s in dark.seats)
    assert all(s.belt_conf < 0.8 for s in dark.seats)
    assert dark.health.lighting_score == pytest.approx(0.3)
    assert dark.health.status == CameraStatus.DEGRADED


def test_occluded_seat_flags(make_source):
    src = make_source("occluded_seat")
    f = run_until(src, 12.0)
    s = next(s for s in f.observation.seats if s.seat_id == "C1-R1-S2")
    assert s.occluded and s.occlusion_fraction == pytest.approx(0.6)
    assert s.restraint == RestraintState.UNKNOWN and s.restraint_conf <= 0.35
    assert s.belt == BeltState.NOT_VISIBLE
    assert f.scene.occluders
    others = [o for o in f.observation.seats if o.seat_id != "C1-R1-S2"]
    assert not any(o.occluded for o in others)


def test_occluded_article_is_ambiguous(make_source):
    src = make_source("ambiguous_object_occluded")
    art = run_until(src, 12.0).observation.articles[0]
    assert art.occluded and art.observed_location.value == "SEAT_UNSPECIFIED"
    assert 0.25 < art.confidence < 0.75 and art.containment_conf < 0.7


def test_person_in_restricted_zone_foot_point(make_source, ride_config):
    src = make_source("person_in_restricted_zone")
    o = run_until(src, 12.5).observation
    zone = next(z for z in ride_config.camera("sim_overhead").zones if z.zone_id == "dispatch_envelope")
    guest = next(p for p in o.persons if p.track_id == "guest_track")
    assert guest.role == PersonRole.GUEST
    assert point_in_poly(guest.bbox.cx, guest.bbox.y2, zone.polygon)
    op = next(p for p in o.persons if p.role == PersonRole.OPERATOR)
    assert not point_in_poly(op.bbox.cx, op.bbox.y2, zone.polygon)


def test_empty_seat_scenario(make_source):
    f = run_until(make_source("empty_seat_restraint_open"), 12.0)
    s = next(s for s in f.observation.seats if s.seat_id == "C3-R2-S2")
    assert s.occupancy == Occupancy.EMPTY and s.restraint == RestraintState.OPEN
    occupied = [x for x in f.observation.seats if x.occupancy == Occupancy.OCCUPIED]
    assert len(occupied) == 11


def test_operator_check_missing_never_gestures(make_source):
    src = make_source("operator_check_missing")
    for _ in range(140):
        o = src.step().observation
        assert all(p.gesture == OperatorGesture.NONE for p in o.persons)
    assert o.loading_complete


def test_next_frame_tracks_run_clock(make_source):
    src = make_source()
    f0 = src.next_frame(100.0)
    assert f0.observation.timestamp == pytest.approx(100.1)
    f1 = src.next_frame(101.0)
    assert src.world.t == pytest.approx(1.0)
    assert f1.observation.timestamp == pytest.approx(101.0)
    assert src.next_frame(101.05) is f1  # no new step due yet
    src.next_frame(200.0)  # far behind: capped catch-up, debt dropped
    assert src.world.t == pytest.approx(3.0)
    src.next_frame(200.5)
    assert src.world.t == pytest.approx(3.5)
