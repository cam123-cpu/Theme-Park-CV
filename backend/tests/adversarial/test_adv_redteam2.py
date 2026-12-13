"""Red-team round 2 regressions (one test per repro, asserting the SAFE behaviour).

C1  unusable frames (failed / dark / occluded / wrong camera / no seats) never count as
    "item gone" evidence for a loose-article HOLD.
H1  a suppressed (false-detection) track never captures a different real object; capped.
H2  medium-confidence flicker escalates; pending warnings refuse CONFIRM and revoke READY.
H3  advisory WARNs (warning posture, empty-seat restraint) need a confident reading.
H4  CONFIRM / DISPATCH never act on a stale / invalidated / paused evaluation.
M1  an override is withdrawn when its evidence degrades to "not observed".
M2  the operator visual-check latch is never set from a rejected frame.
M3  unsafe policy configs are refused at load time.
M4  one capture re-sent / non-monotonic capture times never complete a stability streak.
L1  BEGIN_CHECKS does not override the simulator's loading_complete=false.
L2  ambiguous association holds every seat scoring >= ratio x best.
L3  a zone-derived STORAGE_BIN on a rider's body is not "secured".
"""

from __future__ import annotations

import copy
import math
import pathlib

import pytest
import yaml

from app.config.loader import REPO_ROOT, ConfigError, load_ride_config
from app.domain.models import (
    ArticleLocation,
    ArticleTrackStatus,
    BBox,
    CameraStatus,
    CheckStatus,
    DispatchDecision,
    Occupancy,
    OperatorAction,
    OperatorActionType,
    Posture,
    RestraintState,
    RunMode,
    StationState,
)
from app.domain.state_machine import StationStateMachine
from app.loose_articles.engine import MAX_FALSE_DETECTIONS_PER_CYCLE
from tests.adversarial.adv_helpers import Station, assert_ready_invariant, check, phone
from tests.domain.factories import make_obs, override_action, seat_bbox

SEAT = "C2-R1-S2"
A = OperatorActionType


def _not_dispatchable(st: Station) -> None:
    assert not st.dispatch().accepted
    assert st.sm.state != StationState.DISPATCHING


# ---------------------------------------------------------------------------- C1


def _unusable_frame(st: Station, variant: str) -> None:
    if variant == "failed":
        st.step(health=dict(status=CameraStatus.FAILED))
    elif variant == "dark":
        st.step(health=dict(lighting_score=0.05))
    elif variant == "globalocc":
        st.step(health=dict(global_occlusion=0.9))
    elif variant == "seatocc":
        st.step(seats={SEAT: dict(occluded=True, occlusion_fraction=0.9)})
    elif variant == "occupancy_unknown":
        st.step(seats={SEAT: dict(occupancy=Occupancy.UNKNOWN, occupancy_conf=0.3)})
    elif variant == "wrong_camera":
        o = st.obs()
        o = o.model_copy(update={"camera_id": "other_cam",
                                 "health": o.health.model_copy(update={"camera_id": "other_cam"})})
        st.feed(o)
    elif variant == "noseats":  # dead-feed, health-only observation
        o = st.obs(health=dict(status=CameraStatus.STALE)).model_copy(update={"seats": []})
        st.feed(o)
    else:  # pragma: no cover
        raise AssertionError(variant)


@pytest.mark.parametrize("variant", ["failed", "dark", "globalocc", "seatocc", "occupancy_unknown",
                                     "wrong_camera", "noseats"])
def test_c1_unusable_frames_never_clear_article_hold(ride_config, variant):
    n = ride_config.loose_articles.thresholds.clear_stable_frames
    st = Station(ride_config)
    st.to_ready()
    st.step(articles=[phone(ride_config, SEAT, conf=0.9)])
    assert check(st.result, f"seat.{SEAT}.loose_article").status == CheckStatus.HOLD
    for _ in range(n + 2):
        _unusable_frame(st, variant)
        assert_ready_invariant(st.result, st.sm)
    tr = st.result.articles[0]
    assert tr.status in (ArticleTrackStatus.HOLD, ArticleTrackStatus.RECHECK)
    assert tr.stable_clear_frames == 0
    # feed restored, phone hidden under the hand (not detected) for fewer than n frames
    for _ in range(n - 2):
        st.step()
    c = check(st.result, f"seat.{SEAT}.loose_article")
    assert c.status != CheckStatus.PASS and c.blocks_dispatch
    assert st.result.decision != DispatchDecision.CLEAR
    assert not st.confirm().accepted
    _not_dispatchable(st)
    # absence on n usable frames with the seat visible does clear (design: item gone)
    for _ in range(2):
        st.step()
    assert check(st.result, f"seat.{SEAT}.loose_article").status == CheckStatus.PASS


def test_c1_unusable_frame_resets_clear_progress(ride_config):
    n = ride_config.loose_articles.thresholds.clear_stable_frames
    st = Station(ride_config)
    st.to_ready()
    st.step(articles=[phone(ride_config, SEAT, conf=0.9)])
    st.run(n - 1)
    assert st.result.articles[0].stable_clear_frames == n - 1
    st.step(health=dict(lighting_score=0.05))
    assert st.result.articles[0].stable_clear_frames == 0
    st.step()
    assert st.result.articles[0].status == ArticleTrackStatus.RECHECK


def test_c1_stabilizer_streak_resets_on_unusable_frame(ride_config):
    st = Station(ride_config)
    st.run(8)
    assert check(st.result, f"seat.{SEAT}.restraint").status == CheckStatus.PASS
    st.step(health=dict(lighting_score=0.05))
    st.step()
    c = check(st.result, f"seat.{SEAT}.restraint")
    assert c.status == CheckStatus.WARN and c.stability.verifying and c.stability.consecutive_pass == 1


# ---------------------------------------------------------------------------- H1


def test_h1_suppressed_track_does_not_capture_new_real_object(ride_config):
    st = Station(ride_config)
    st.to_ready()
    st.step(articles=[phone(ride_config, SEAT, conf=0.9, hint="trk-7")])
    tid = st.result.articles[0].track_id
    assert st.action(A.FALSE_DETECTION_CONFIRMED, target_id=tid, reason="glare on the lap bar, not a phone").accepted
    st.run(3)
    sb = seat_bbox(ride_config, SEAT)
    real = BBox(x1=sb.cx - 6, y1=sb.cy - 6, x2=sb.cx + 10, y2=sb.cy + 10)
    for _ in range(3):
        st.step(articles=[phone(ride_config, SEAT, conf=0.95, hint="trk-12", bbox=real)])
    sup = st.ev.engine.store.find_any(tid)
    assert sup is not None and sup.suppressed
    assert sup.track.source_object_id == "trk-7"  # identity of the suppressed track unchanged
    new = [t for t in st.result.articles if t.track_id != tid]
    assert new and new[0].status == ArticleTrackStatus.HOLD and new[0].source_object_id == "trk-12"
    assert check(st.result, f"seat.{SEAT}.loose_article").status == CheckStatus.HOLD
    _not_dispatchable(st)


def test_h1_suppressed_track_no_hint_variant(ride_config):
    st = Station(ride_config)
    st.to_ready()
    o = phone(ride_config, SEAT, conf=0.9, hint="x").model_copy(update={"track_hint": None})
    st.step(articles=[o])
    tid = st.result.articles[0].track_id
    assert st.action(A.FALSE_DETECTION_CONFIRMED, target_id=tid, reason="glare on the lap bar, not a phone").accepted
    for _ in range(4):
        st.step(articles=[o.model_copy(update={"confidence": 0.97, "observation_id": "real"})])
    assert st.result.decision == DispatchDecision.HOLD
    _not_dispatchable(st)


def test_h1_suppressed_track_still_continued_by_identical_hint(ride_config):
    st = Station(ride_config)
    st.to_ready()
    st.step(articles=[phone(ride_config, SEAT, conf=0.9, hint="trk-7")])
    tid = st.result.articles[0].track_id
    assert st.action(A.FALSE_DETECTION_CONFIRMED, target_id=tid, reason="glare on the lap bar, not a phone").accepted
    st.run(2, articles=[phone(ride_config, SEAT, conf=0.9, hint="trk-7")])
    assert [t.track_id for t in st.result.articles] == [tid]
    assert check(st.result, f"seat.{SEAT}.loose_article").status == CheckStatus.PASS


def test_h1_false_detection_cap_on_confident_holds(ride_config):
    st = Station(ride_config)
    st.to_ready()
    seats = ["C1-R1-S1", "C1-R2-S1", "C2-R1-S2", "C3-R1-S1"]
    st.step(articles=[phone(ride_config, s, conf=0.9, hint=f"h{i}") for i, s in enumerate(seats)])
    tids = [t.track_id for t in st.result.articles if t.status == ArticleTrackStatus.HOLD]
    assert len(tids) == 4
    results = [st.action(A.FALSE_DETECTION_CONFIRMED, target_id=t, reason="reflection, verified by eye")
               for t in tids]
    assert [r.accepted for r in results] == [True] * MAX_FALSE_DETECTIONS_PER_CYCLE + [False]
    assert "limit" in results[-1].message


# ---------------------------------------------------------------------------- H2


def test_h2_medium_conf_flicker_escalates_and_revokes_ready(ride_config):
    st = Station(ride_config)
    st.to_ready()
    statuses = set()
    for i in range(60):
        st.step(articles=[phone(ride_config, SEAT, conf=0.6)] if i % 3 != 2 else None)
        assert_ready_invariant(st.result, st.sm)
        statuses.add(st.result.articles[0].status)
    assert ArticleTrackStatus.HOLD in statuses
    assert st.sm.state != StationState.READY
    _not_dispatchable(st)
    for _ in range(6):  # 6-frame dropout, item still there but undetected
        st.step()
    assert st.result.decision != DispatchDecision.CLEAR or st.sm.state != StationState.READY
    _not_dispatchable(st)


def test_h2_pending_warning_kept_until_stable_clear_and_refuses_confirm(ride_config):
    n = ride_config.loose_articles.thresholds.clear_stable_frames
    st = Station(ride_config)
    st.run(8)
    st.step(articles=[phone(ride_config, SEAT, conf=0.4)])
    assert any(p.startswith("article:") for p in st.result.pending_warnings)
    for _ in range(n - 1):
        st.step()
        assert any(p.startswith("article:") for p in st.result.pending_warnings)
        r = st.confirm()
        assert not r.accepted
    st.step()
    assert not any(p.startswith("article:") for p in st.result.pending_warnings)


def test_h2_new_pending_warning_revokes_confirmation(ride_config):
    st = Station(ride_config)
    st.to_ready()
    st.step(articles=[phone(ride_config, SEAT, conf=0.4)])
    assert not st.sm.operator_confirmed and st.sm.state == StationState.CHECKING
    assert st.sm.confirmation_revoked_at is not None
    _not_dispatchable(st)


# ---------------------------------------------------------------------------- H3


@pytest.mark.parametrize("conf", [0.0, 0.05, 0.5])
def test_h3_low_conf_warning_posture_is_unknown(ride_config, conf):
    seat = ride_config.seat_ids()[0]
    st = Station(ride_config)
    st.run(10, seats={seat: dict(posture=Posture.ARMS_RAISED, posture_conf=conf)})
    c = check(st.result, f"seat.{seat}.posture")
    assert c.status == CheckStatus.UNKNOWN and c.blocks_dispatch
    assert not st.confirm().accepted
    _not_dispatchable(st)


def test_h3_confident_warning_posture_stays_advisory(ride_config):
    seat = ride_config.seat_ids()[0]
    st = Station(ride_config)
    st.run(10, seats={seat: dict(posture=Posture.ARMS_RAISED, posture_conf=0.9)})
    c = check(st.result, f"seat.{seat}.posture")
    assert c.status == CheckStatus.WARN and not c.blocks_dispatch


def test_h3_empty_seat_restraint_warn_needs_confident_reading(ride_config):
    seat = "C1-R1-S1"
    st = Station(ride_config)
    st.run(8, empty={seat}, seats={seat: dict(restraint=RestraintState.OPEN, restraint_conf=0.3)})
    assert check(st.result, f"seat.{seat}.restraint").status == CheckStatus.UNKNOWN
    st2 = Station(ride_config)
    st2.run(8, empty={seat}, seats={seat: dict(restraint=RestraintState.OPEN, restraint_conf=0.95)})
    c = check(st2.result, f"seat.{seat}.restraint")
    assert c.status == CheckStatus.WARN and not c.blocks_dispatch


# ---------------------------------------------------------------------------- H4


@pytest.fixture
def ready_manager(loaded_config):
    from app.runtime.clock import ManualClock
    from app.runtime.factories import DefaultRunFactory
    from app.runtime.run_manager import RunManager, RunRequest
    from app.storage.db import Database

    m = RunManager(loaded_config, Database(":memory:"), factory=DefaultRunFactory(),
                   clock_factory=lambda s: ManualClock(start=1000.0, speed=s), loop_enabled=False)
    m.start_run(RunRequest(scenario_id="all_clear", seed=7))
    for _ in range(300):
        m.run.clock.advance(0.1)
        m.tick()
        if m.current_snapshot().actions.can_confirm:
            break
    assert m.operator_action(OperatorAction(action_type=A.CONFIRM_CLEAR, timestamp=0)).accepted
    assert m.run.sm.state == StationState.READY
    yield m
    m.stop_run("test done")


def _act(t):
    return OperatorAction(action_type=t, timestamp=0)


def test_h4_dispatch_right_after_fault_injection_refused(ready_manager):
    m = ready_manager
    m.inject_fault("raise_lap_bar_C2-R1-S2", None)
    r = m.operator_action(_act(A.DISPATCH))
    assert not r.accepted and "out of date" in r.message
    assert not m.current_snapshot().actions.can_dispatch
    m.run.clock.advance(0.1)
    m.tick()  # the fresh frame shows the open lap bar
    assert m.run.result_invalid is None
    assert not m.operator_action(_act(A.DISPATCH)).accepted
    assert m.run.sm.state == StationState.HOLD


def test_h4_paused_run_refuses_confirm_and_dispatch(ready_manager):
    m = ready_manager
    m.control("pause")
    m.inject_fault("raise_lap_bar_C2-R1-S2", None)
    m.inject_fault("person_in_restricted_zone", None)
    for _ in range(50):
        m.run.clock.advance(0.1)
        m.tick()
    r = m.operator_action(_act(A.DISPATCH))
    assert not r.accepted and r.message == "Paused — resume to dispatch"
    assert not m.operator_action(_act(A.CONFIRM_CLEAR)).accepted
    snap = m.current_snapshot()
    assert not snap.actions.can_dispatch and snap.actions.dispatch_disabled_reason == "Paused — resume to dispatch"
    assert m.run.sm.state == StationState.READY  # frozen, but nothing proceeds


def test_h4_wall_clock_stale_result_refused(ready_manager):
    from app.runtime import actions as act

    m = ready_manager
    m.run.last_result_wall -= 5.0
    r = act.perform_operator_action(m.run, _act(A.DISPATCH), m.run.clock.now())
    assert not r.accepted and "wall clock" in r.message


def test_h4_operator_action_runs_fresh_tick_first(ready_manager):
    m = ready_manager
    before = m.run.last_result_wall
    m.run.clock.advance(0.1)
    r = m.operator_action(_act(A.DISPATCH))
    assert r.accepted and m.run.last_result_wall > before


# ---------------------------------------------------------------------------- M1


@pytest.mark.parametrize("label,later", [
    ("conf 0.0", dict(restraint=RestraintState.LOCKED, restraint_conf=0.0)),
    ("placeholder model", dict(restraint=RestraintState.LOCKED, restraint_conf=0.5,
                               detail={"restraint_model": "placeholder-unknown"})),
    ("NaN conf", dict(restraint=RestraintState.LOCKED, restraint_conf=float("nan"))),
    ("occluded + conf .01", dict(restraint=RestraintState.LOCKED, restraint_conf=0.01,
                                 occlusion_fraction=0.3, occluded=True)),
    ("occluded beyond limit", dict(restraint=RestraintState.LOCKED, restraint_conf=0.5,
                                   occlusion_fraction=0.9, occluded=True)),
])
def test_m1_override_withdrawn_when_evidence_degrades(ride_config, label, later):
    seat = "C1-R1-S1"
    st = Station(ride_config)
    weak = {seat: dict(restraint=RestraintState.LOCKED, restraint_conf=0.5)}
    st.run(6, seats=weak)
    assert st.ev.apply_operator_action(override_action(f"seat.{seat}.restraint"), st.now).accepted
    st.run(2, seats=weak)
    assert check(st.result, f"seat.{seat}.restraint").status == CheckStatus.PASS
    st.run(8, seats={seat: later})
    c = check(st.result, f"seat.{seat}.restraint")
    assert c.status != CheckStatus.PASS, label
    assert st.result.decision != DispatchDecision.CLEAR


def test_m1_override_refused_on_near_zero_confidence(ride_config):
    seat = "C1-R1-S1"
    st = Station(ride_config)
    st.run(6, seats={seat: dict(restraint=RestraintState.LOCKED, restraint_conf=0.05)})
    assert not st.ev.apply_operator_action(override_action(f"seat.{seat}.restraint"), st.now).accepted


# ---------------------------------------------------------------------------- M2


@pytest.mark.parametrize("variant", ["wrong_camera", "failed", "dark", "model_down", "stale_ts"])
def test_m2_operator_latch_never_from_rejected_frame(ride_config, variant):
    st = Station(ride_config)
    if variant == "wrong_camera":
        o = st.obs(operator=True)
        o = o.model_copy(update={"camera_id": "some_other_cam",
                                 "health": o.health.model_copy(update={"camera_id": "some_other_cam"})})
    else:
        health = {"failed": dict(status=CameraStatus.FAILED), "dark": dict(lighting_score=0.0),
                  "model_down": dict(model_available=False), "stale_ts": dict(frame_timestamp=-100.0)}[variant]
        o = st.obs(operator=True, health=health)
    st.feed(o)
    st.run(6, operator=False)
    oc = check(st.result, "operator.visual_check")
    assert oc.status == CheckStatus.UNKNOWN
    assert st.result.decision != DispatchDecision.CLEAR


# ---------------------------------------------------------------------------- M3

_RAW = yaml.safe_load((REPO_ROOT / "config" / "rides" / "demo_coaster.yaml").read_text(encoding="utf-8"))
_MUTATIONS = {
    "restraint_pass_states OPEN": lambda r: r["seat_policy"].__setitem__(
        "restraint_pass_states", ["OPEN", "PARTIAL", "UNKNOWN", "CLOSED", "LOCKED"]),
    "gate_ids empty": lambda r: r["station_policy"].__setitem__("gate_ids", []),
    "blocking_postures empty": lambda r: (r["seat_policy"].__setitem__("blocking_postures", []),
                                          r["seat_policy"].__setitem__("warning_postures",
                                                                       ["STANDING", "LEANING_OUT", "SLUMPED"])),
    "stale timeout huge": lambda r: r["system_health"].update(stale_frame_timeout_ms=1e9),
    "min_fps 0": lambda r: r["system_health"].update(min_fps=0),
    "immediate_hold_min_conf 1.0": lambda r: r["stability"].__setitem__("immediate_hold_min_conf", 1.0),
    "max_occlusion_fraction 1.0": lambda r: r["confidence"].__setitem__("max_occlusion_fraction", 1.0),
    "max_global_occlusion 1.0": lambda r: r["system_health"].update(max_global_occlusion=1.0),
    "min_lighting 0": lambda r: r["system_health"].update(min_lighting_score=0.0),
    "occupancy_min_conf 0": lambda r: r["confidence"].__setitem__("occupancy_min_conf", 0.0),
    "approved HAND,LAP": lambda r: r["loose_articles"]["approved_secured_locations"].extend(["HAND", "LAP"]),
    "detect_min_conf 1.0": lambda r: r["loose_articles"]["thresholds"].update(detect_min_conf=1.0,
                                                                              immediate_hold_conf=1.0),
}


@pytest.mark.parametrize("name", sorted(_MUTATIONS))
def test_m3_unsafe_config_refused(tmp_path, name):
    raw = copy.deepcopy(_RAW)
    _MUTATIONS[name](raw)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_ride_config(p)


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "config" / "rides").glob("*.yaml")), ids=lambda p: p.name)
def test_m3_shipped_configs_still_validate(path: pathlib.Path):
    load_ride_config(path)


def test_m3_open_restraint_never_overridable_even_if_config_lists_it(ride_config):
    # bypass the loader (which would refuse this config) to check the evaluator's own guard
    sp = ride_config.seat_policy.model_copy(update={"restraint_pass_states": [
        RestraintState.OPEN, RestraintState.PARTIAL, RestraintState.UNKNOWN, RestraintState.CLOSED,
        RestraintState.LOCKED]})
    cfg = ride_config.model_copy(update={"seat_policy": sp})
    seat = "C1-R1-S1"
    st = Station(cfg)
    st.run(6, seats={seat: dict(restraint=RestraintState.OPEN, restraint_conf=0.5)})
    assert check(st.result, f"seat.{seat}.restraint").status == CheckStatus.UNKNOWN
    res = st.ev.apply_operator_action(override_action(f"seat.{seat}.restraint"), st.now)
    assert not res.accepted and "OPEN" in res.message


# ---------------------------------------------------------------------------- M4


def test_m4_one_capture_resent_does_not_complete_streak(ride_config):
    seat = "C1-R1-S1"
    st = Station(ride_config)
    st.run(3, seats={seat: dict(restraint=RestraintState.OPEN, restraint_conf=0.95)})
    base = st.obs()
    t0 = base.health.frame_timestamp
    for k in range(6):
        st.feed(base.model_copy(update={"frame_id": base.frame_id + k, "timestamp": t0 + 0.1 * k}), now=t0 + 0.1 * k)
    c = check(st.result, f"seat.{seat}.restraint")
    assert c.status != CheckStatus.PASS and c.stability.consecutive_pass <= 1
    assert st.result.decision != DispatchDecision.CLEAR


def test_m4_backwards_capture_times_do_not_count(ride_config):
    seat = "C1-R1-S1"
    st = Station(ride_config)
    st.run(3, seats={seat: dict(restraint=RestraintState.OPEN, restraint_conf=0.95)})
    now = st.now
    for k in range(6):
        st.frame += 1
        o = make_obs(ride_config, st.frame, t=now + 0.1 * k, health=dict(frame_timestamp=now - 0.01 * k))
        st.feed(o, now=now + 0.1 * k)
    assert check(st.result, f"seat.{seat}.restraint").status != CheckStatus.PASS


def test_m4_capture_time_in_observation_key():
    from app.domain import policies as pol

    cfg = load_ride_config().config
    o = make_obs(cfg, 1)
    o2 = o.model_copy(update={"health": o.health.model_copy(update={"frame_timestamp": o.health.frame_timestamp + 1})})
    assert pol.observation_key(o) != pol.observation_key(o2)
    assert pol.capture_time(o.model_copy(update={"health": o.health.model_copy(
        update={"frame_timestamp": math.nan})})) is None


# ---------------------------------------------------------------------------- L1


def _no_operator_cfg(cfg):
    return cfg.model_copy(update={"station_policy": cfg.station_policy.model_copy(
        update={"require_operator_visual_check": False})})


def test_l1_begin_checks_does_not_override_simulator_loading(ride_config):
    cfg = _no_operator_cfg(ride_config)
    st = Station(cfg)
    st.sm = StationStateMachine(cfg, mode=RunMode.SIMULATOR)
    st.step(loading_complete=False)
    st.action(A.BEGIN_CHECKS)
    st.run(6, loading_complete=False)
    assert st.sm.state == StationState.LOADING
    assert not st.confirm().accepted
    _not_dispatchable(st)


def test_l1_begin_checks_still_latches_in_video_mode(ride_config):
    cfg = _no_operator_cfg(ride_config)
    st = Station(cfg)
    st.sm = StationStateMachine(cfg, mode=RunMode.VIDEO)
    st.step(loading_complete=False)
    assert st.action(A.BEGIN_CHECKS).accepted
    st.run(6, loading_complete=False)
    assert st.sm.state == StationState.CHECKING


def test_l1_run_manager_passes_mode(ready_manager):
    assert ready_manager.run.sm.mode == RunMode.SIMULATOR


# ---------------------------------------------------------------------------- L2 / L3


def test_l2_ambiguous_association_holds_all_close_seats(ride_config):
    st = Station(ride_config)
    st.to_ready()
    b = BBox(x1=255, y1=350, x2=305, y2=390)  # four-way junction of C1 seats
    r = st.step(articles=[phone(ride_config, "C1-R1-S1", conf=0.9, bbox=b, location=ArticleLocation.UNKNOWN,
                                containment=0.0)])
    t = r.articles[0]
    junction = ["C1-R1-S1", "C1-R1-S2", "C1-R2-S1", "C1-R2-S2"]
    assert t.seat_id is None and sorted(t.candidate_seats) == junction
    for s in junction:
        assert check(r, f"seat.{s}.loose_article").status == CheckStatus.HOLD


def test_l3_zone_storage_bin_inside_rider_box_is_not_secured(ride_config):
    st = Station(ride_config)
    st.to_ready()
    rb = BBox(x1=480, y1=380, x2=620, y2=700)  # rider reaching down over the bin zone
    ob = BBox(x1=590, y1=660, x2=610, y2=690)
    r = st.step(seats={SEAT: dict(rider_bbox=rb)},
                articles=[phone(ride_config, SEAT, conf=0.9, bbox=ob, location=ArticleLocation.UNKNOWN,
                                containment=0.0)])
    t = r.articles[0]
    assert t.status == ArticleTrackStatus.HOLD
    assert r.decision == DispatchDecision.HOLD
    _not_dispatchable(st)
