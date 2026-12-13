"""Multi-camera simulator: per-camera observations, determinism, visibility and controls."""

from __future__ import annotations

import pytest

from app.domain.models import CameraStatus, RestraintState
from app.simulator import SimulatorSource
from app.simulator.faults import CAMERA_FAULT_PRESETS, FAULT_PRESETS, PRESETS_BY_ID, presets_for
from app.simulator.geometry import affine_point
from app.simulator.observe import PERSON_OCCLUSION, REAR_OCCLUSION

from .conftest import run_until

PLATFORM, EXIT, OVERHEAD = "sim_platform_oblique", "sim_exit_oblique", "sim_overhead"


def _seat(obs, sid):
    return next(s for s in obs.seats if s.seat_id == sid)


def test_frames_carry_every_simulated_camera(make_source, ride_config):
    src = make_source()
    f = run_until(src, 9.0)
    assert set(f.extra_observations) == {PLATFORM, EXIT}
    for cid, obs in f.extra_observations.items():
        assert obs.camera_id == cid and obs.health.camera_id == cid
        assert obs.health.status == CameraStatus.OK
        assert obs.loading_complete == f.observation.loading_complete
    assert [v.camera_id for v in f.scene.camera_views] == [OVERHEAD, PLATFORM, EXIT]
    assert f.scene.camera_views[1].transform == ride_config.camera(PLATFORM).station_transform


def test_primary_observation_identical_to_single_camera_mode(ride_config, scenarios):
    single_cfg = ride_config.model_copy(update={"simulator_cameras": []})
    a = SimulatorSource(ride_config, "loose_article_demo_sequence", scenarios=scenarios)
    b = SimulatorSource(single_cfg, "loose_article_demo_sequence", scenarios=scenarios)
    for _ in range(150):
        fa, fb = a.step(), b.step()
        assert fa.observation == fb.observation
        assert not fb.extra_observations
    assert fa.extra_observations


def test_extra_cameras_are_deterministic(make_source):
    a, b = make_source("multiple_faults", seed=11), make_source("multiple_faults", seed=11)
    for _ in range(140):
        fa, fb = a.step(), b.step()
        assert fa.extra_observations == fb.extra_observations
    c = make_source("multiple_faults", seed=12)
    for _ in range(140):
        fc = c.step()
    assert fc.extra_observations[PLATFORM].seats != fa.extra_observations[PLATFORM].seats  # noise differs


def test_geometry_is_mapped_through_the_station_transform(make_source, ride_config):
    src = make_source()
    f = run_until(src, 9.0)
    cam = ride_config.camera(PLATFORM)
    t = cam.station_transform
    for so in f.extra_observations[PLATFORM].seats:
        poly = cam.seat_regions[so.seat_id]
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        b = so.rider_bbox
        assert min(xs) - 1 <= b.cx <= max(xs) + 1 and min(ys) - 1 <= b.cy <= max(ys) + 1
    # persons keep their foot point under the transform
    op = src.world.operator
    fx, fy = affine_point(t, op.x, op.y)
    pb = next(p for p in f.extra_observations[PLATFORM].persons if p.track_id == "operator").bbox
    assert abs(pb.cx - fx) < 1e-6 and abs(pb.y2 - fy) < 0.01


def test_rear_seats_partly_hidden_from_angled_cameras(make_source, ride_config):
    f = run_until(make_source(), 9.0)
    plat, ext = f.extra_observations[PLATFORM], f.extra_observations[EXIT]
    # platform camera (load side): S1 behind the S2 rider; exit camera: the reverse
    assert _seat(plat, "C2-R1-S1").occlusion_fraction == pytest.approx(REAR_OCCLUSION)
    assert _seat(plat, "C2-R1-S2").occlusion_fraction == 0.0
    assert _seat(ext, "C2-R1-S2").occlusion_fraction == pytest.approx(REAR_OCCLUSION)
    assert _seat(ext, "C2-R1-S1").occlusion_fraction == 0.0
    # partial occlusion keeps confidences above the pass thresholds
    s = _seat(plat, "C2-R1-S1")
    assert s.restraint == RestraintState.LOCKED and s.restraint_conf >= ride_config.confidence.pass_min_conf
    # the exit camera has no gates and no restricted zone; the platform camera sees the gates
    assert not ext.gates and {g.gate_id for g in plat.gates} == set(ride_config.station_policy.gate_ids)


def test_operator_standing_blocks_one_column_on_one_camera(make_source):
    src = make_source()
    run_until(src, 9.0)
    assert src.apply_control({"type": "command", "action": "operator_stand", "params": {"seat": "C2-R1-S2"}},
                             0)["ok"]
    f = run_until(src, 10.5)
    plat = f.extra_observations[PLATFORM]
    for sid in ("C2-R1-S1", "C2-R1-S2"):
        assert _seat(plat, sid).occlusion_fraction == pytest.approx(PERSON_OCCLUSION)
        assert _seat(plat, sid).restraint == RestraintState.UNKNOWN
    assert "G3" not in {g.gate_id for g in plat.gates}  # gate behind the operator not reported
    assert _seat(f.observation, "C2-R1-S2").occlusion_fraction == 0.0  # overhead unaffected
    assert _seat(f.extra_observations[EXIT], "C2-R1-S1").occlusion_fraction == 0.0
    assert "view:operator:stand" in src.world.faults
    src.apply_control({"type": "command", "action": "operator_return", "params": {}}, 0)
    f = run_until(src, 12.0)
    assert _seat(f.extra_observations[PLATFORM], "C2-R1-S2").occlusion_fraction == 0.0
    assert "view:operator:stand" not in src.world.faults


def test_per_camera_freeze_fail_restore(make_source):
    src = make_source()
    run_until(src, 9.0)
    assert src.apply_control({"type": "command", "action": "camera_freeze", "params": {"camera": PLATFORM}},
                             0)["ok"]
    f1 = src.step()
    f2 = src.step()
    p1, p2 = f1.extra_observations[PLATFORM], f2.extra_observations[PLATFORM]
    assert p2.frame_id == p1.frame_id and p2.health.frame_timestamp == p1.health.frame_timestamp
    assert p2.health.status == CameraStatus.STALE
    assert f2.observation.frame_id == f1.observation.frame_id + 1  # primary keeps running
    assert f2.extra_observations[EXIT].frame_id == f1.extra_observations[EXIT].frame_id + 1
    assert next(v for v in f2.scene.camera_views if v.camera_id == PLATFORM).frozen
    src.apply_control({"type": "command", "action": "camera_fail", "params": {"camera": EXIT}}, 0)
    f3 = src.step()
    assert f3.extra_observations[EXIT].health.status == CameraStatus.FAILED
    assert f3.extra_observations[EXIT].health.fps == 0.0
    src.apply_control({"type": "command", "action": "camera_restore", "params": {}}, 0)  # no camera: all
    f4 = src.step()
    assert f4.extra_observations[PLATFORM].health.status == CameraStatus.OK
    assert f4.extra_observations[EXIT].health.status == CameraStatus.OK
    assert f4.extra_observations[PLATFORM].frame_id > p2.frame_id
    assert not [k for k in src.world.faults if k.startswith("view:")]


def test_glare_view_occlusion_and_misread_are_per_camera(make_source):
    src = make_source()
    run_until(src, 9.0)
    for cmd in ({"action": "glare", "params": {"camera": EXIT, "value": 0.7}},
                {"action": "occlude_seat", "params": {"seat": "C1-R1-S2", "fraction": 0.7, "camera": OVERHEAD}},
                {"action": "view_disagreement", "params": {"seat": "C2-R1-S2", "camera": PLATFORM,
                                                           "restraint": "OPEN"}}):
        assert src.apply_control({"type": "command", **cmd}, 0)["ok"], cmd
    f = src.step()
    ext = f.extra_observations[EXIT]
    assert ext.health.lighting_score == pytest.approx(0.3) and ext.health.status == CameraStatus.DEGRADED
    assert f.observation.health.lighting_score == 1.0
    assert _seat(f.observation, "C1-R1-S2").occlusion_fraction == pytest.approx(0.7)
    assert _seat(f.extra_observations[PLATFORM], "C1-R1-S2").occlusion_fraction == 0.0
    assert _seat(f.extra_observations[PLATFORM], "C2-R1-S2").restraint == RestraintState.OPEN
    assert _seat(f.observation, "C2-R1-S2").restraint == RestraintState.LOCKED
    assert src.world.riders["C2-R1-S2"].restraint == RestraintState.LOCKED  # truth unchanged
    assert src.apply_control({"type": "clear_faults"}, 0)["ok"]
    f = src.step()
    assert f.extra_observations[EXIT].health.lighting_score == 1.0
    assert _seat(f.extra_observations[PLATFORM], "C2-R1-S2").restraint == RestraintState.LOCKED
    assert _seat(f.observation, "C1-R1-S2").occlusion_fraction == 0.0


def test_legacy_actions_keep_single_camera_meaning(make_source):
    src = make_source()
    run_until(src, 9.0)
    src.apply_control({"type": "command", "action": "occlude_seat", "params": {"seat": "C1-R1-S2"}}, 0)
    src.apply_control({"type": "command", "action": "camera_freeze", "params": {}}, 0)
    f = src.step()
    for obs in f.extra_observations.values():  # a jacket over the seat blocks every angle
        assert _seat(obs, "C1-R1-S2").occlusion_fraction >= 0.6
        assert obs.health.status == CameraStatus.OK  # freeze without camera: primary only
    assert f.scene.camera_frozen


def test_view_specific_occlusion_hides_in_seat_articles_from_that_camera(make_source):
    src = make_source()
    run_until(src, 9.0)
    src.apply_control({"type": "inject", "preset_id": "phone_in_hand_C2-R1-S2"}, 0)
    src.apply_control({"type": "command", "action": "occlude_seat",
                       "params": {"seat": "C2-R1-S2", "fraction": 0.7, "camera": PLATFORM}}, 0)
    f = src.step()
    assert not f.extra_observations[PLATFORM].articles
    assert [a.track_hint for a in f.observation.articles] == ["inj_phone_C2-R1-S2"]
    assert [a.track_hint for a in f.extra_observations[EXIT].articles] == ["inj_phone_C2-R1-S2"]


@pytest.mark.parametrize("cmd,msg", [
    ({"action": "camera_fail", "params": {"camera": "nope"}}, "unknown simulated camera"),
    ({"action": "glare", "params": {"value": 0.5}}, "missing params"),
    ({"action": "view_disagreement", "params": {"seat": "C1-R1-S1", "camera": PLATFORM, "restraint": "AJAR"}},
     "invalid restraint"),
    ({"action": "operator_stand", "params": {}}, "needs seat or x and y"),
])
def test_invalid_camera_actions_rejected(make_source, cmd, msg):
    src = make_source()
    res = src.apply_control({"type": "command", **cmd}, 0)
    assert not res["ok"] and msg in res["message"]


def test_camera_presets_apply(make_source, ride_config):
    ids = [p["id"] for p in presets_for(ride_config)]
    assert ids[: len(FAULT_PRESETS)] == [p["id"] for p in FAULT_PRESETS]
    assert {p["id"] for p in CAMERA_FAULT_PRESETS} <= set(ids)
    single = ride_config.model_copy(update={"simulator_cameras": []})
    assert presets_for(single) == FAULT_PRESETS
    for p in CAMERA_FAULT_PRESETS:
        src = make_source()
        run_until(src, 9.0)
        res = src.apply_control({"type": "inject", "preset_id": p["id"]}, 0)
        assert res["ok"] and res["fault_id"] == p["id"], (p["id"], res)
        assert p["id"] in src.active_faults
        assert PRESETS_BY_ID[p["id"]] is p


def test_view_faults_reset_at_next_cycle(make_source):
    from app.domain.models import StationState

    src = make_source()
    run_until(src, 9.0)
    src.apply_control({"type": "command", "action": "glare", "params": {"camera": EXIT, "value": 0.6}}, 0)
    for st in (StationState.DISPATCHING, StationState.CYCLE_RUNNING, StationState.UNLOADING, StationState.LOADING):
        src.on_station_state(st, 0)
        for _ in range(30):
            src.step()
    f = src.step()
    assert src.world.cam_state(EXIT).glare == 0.0
    assert f.extra_observations[EXIT].health.lighting_score == 1.0
    assert "view:sim_exit_oblique:glare" not in src.world.faults
