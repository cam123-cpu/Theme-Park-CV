"""VisionOverlay from the real pipeline (fake detector + fake pose): schema, ids, keypoints,
pose round-robin, motion flags, lost tracks, seat status, and the graphics-free
(annotate=0) frame, which must still be face-blurred."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest
from _overlay_fakes import PHONE_IN_A_HAND, PLATFORM_1, PLATFORM_2, RIDER_A, RIDER_B, FakePose, textured_frame
from conftest import FakeDetector

from app.domain.models import (
    COCO17_KEYPOINTS,
    ArticleLocation,
    BeltState,
    CheckStatus,
    DispatchDecision,
    EvaluationResult,
    EvidenceSource,
    Occupancy,
    OverlayTrack,
    Posture,
    RestraintState,
    SeatView,
    VisionOverlay,
)
from app.vision.detectors import UnavailableDetector
from app.vision.overlay import seat_status_from_result, vision_message, with_seat_status
from app.vision.pipeline import PipelineSettings, VideoSource
from app.vision.pose import BBoxHeuristicPose

ALL = [RIDER_A, RIDER_B, PLATFORM_1, PLATFORM_2, PHONE_IN_A_HAND]


class Scripted(FakeDetector):
    def __init__(self, script):
        super().__init__()
        self.script = script

    def detect(self, frame_bgr):
        d = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return list(d)


def offline(ride_config, detector, pose=None, **settings):
    # FakeDetector ignores its input, so the extra crop / tile passes would replay its boxes at
    # shifted positions: they are off here and tested with input-aware fakes in test_vision_augment.py.
    settings = {"hand_crops_max": 0, "tiled_inference": "off", "load_shedding": False, **settings}
    s = PipelineSettings(max_process_fps=200.0, **settings)
    return VideoSource(ride_config, "platform_cam_1", "sample:..", detector=detector, pose=pose or FakePose(), settings=s)


def feed(vs, n, start=0, seed=0):
    out = []
    for i in range(start, start + n):
        out.append(vs._process(textured_frame(seed=seed), i / 10, i / 10, time.monotonic()))
    return out


def tracks_by(ov: VisionOverlay, kind=None):
    return {t.track_id: t for t in ov.tracks if kind is None or t.kind == kind}


# ---------------------------------------------------------------- schema / content


def test_overlay_schema_ids_keypoints_and_seats(ride_config):
    vs = offline(ride_config, FakeDetector(ALL))
    try:
        feed(vs, 1)
        first = vs.latest_overlay
        assert all("new" in t.flags for t in first.tracks)  # tentative on the first frame
        feed(vs, 5, start=1)
        ov = vs.latest_overlay
        # JSON round trip through the strict contract
        again = VisionOverlay.model_validate(ov.model_dump(mode="json"))
        assert again == ov
        assert (ov.camera_id, ov.width, ov.height) == ("platform_cam_1", 640, 360)
        assert ov.frame_id == 6 and ov.t == pytest.approx(0.5)
        assert ov.model.detector == "fake-detector/test" and ov.model.pose == "fake-pose"
        assert ov.model.tracker == "bytetrack-lite/1" and ov.latency_ms >= 0 and ov.fps > 0
        persons, objects = tracks_by(ov, "person"), tracks_by(ov, "object")
        assert set(persons) == {"P-1", "P-2", "P-3", "P-4"} and set(objects) == {"O-1"}
        a = persons["P-1"]
        assert a.label == "person" and a.seat_id == "C1-R1-S1" and a.bbox == RIDER_A.bbox
        assert a.keypoints is not None and len(a.keypoints) == 17
        assert all(len(k) == 3 for k in a.keypoints)
        lw = a.keypoints[COCO17_KEYPOINTS.index("left_wrist")]
        assert 30 <= lw[0] <= 150 and lw[2] == pytest.approx(0.9)
        assert 1 <= len(a.trail) <= 40 and a.age_frames == 6 and "new" not in a.flags
        assert a.velocity == (0.0, 0.0) or max(abs(v) for v in a.velocity) < 5  # static box
        phone = objects["O-1"]
        assert phone.label == "cell phone" and phone.article_class == "PHONE" and phone.keypoints is None
        assert "phone_in_hand" in a.flags
        assert persons["P-3"].seat_id is None and "standing" in persons["P-3"].flags
        seats = {s.seat_id: s for s in ov.seats}
        assert set(seats) == {"C1-R1-S1", "C1-R1-S2", "C1-R2-S1", "C1-R2-S2"}
        assert seats["C1-R1-S1"].occupant == "P-1" and seats["C1-R2-S1"].occupant == "P-2"
        assert seats["C1-R1-S1"].status == "UNKNOWN"  # pipeline alone never passes a seat
        assert len(seats["C1-R1-S1"].polygon) == 4
        assert any("restraint" in n for n in ov.notes) and any("blur" in n for n in ov.notes)
    finally:
        vs.close()


def test_keypoints_null_without_pose_model(ride_config):
    vs = offline(ride_config, FakeDetector(ALL), pose=BBoxHeuristicPose("mediapipe is not installed"))
    try:
        feed(vs, 4)
        ov = vs.latest_overlay
        assert ov.model.pose is None
        assert all(t.keypoints is None for t in ov.tracks)
        assert any("pose unavailable" in n for n in ov.notes)
        # no keypoints -> no keypoint-derived flags (bbox-aspect "standing" is the only possible one)
        assert all(f in ("standing", "new", "lost") for t in ov.tracks for f in t.flags)
    finally:
        vs.close()


def test_pose_round_robin_respects_cap(ride_config):
    pose = FakePose()
    vs = offline(ride_config, FakeDetector(ALL), pose=pose, max_pose_persons=2)
    try:
        feed(vs, 2)  # tracks confirm on frame 2
        per_frame = []
        for i in range(2, 8):
            before = len(pose.calls)
            feed(vs, 1, start=i)
            per_frame.append(len(pose.calls) - before)
        assert max(per_frame) <= 2 and sum(per_frame) == 12
        ov = vs.latest_overlay
        # every person got keypoints at some point within the cache age (round-robin)
        assert all(t.keypoints is not None for t in ov.tracks if t.kind == "person")
        assert any("2/4 persons posed" in n for n in ov.notes)
        # seated riders come first but one slot per frame is kept for everyone else (no
        # starvation); with 2 riders and a cap of 2 each rider is re-posed every other frame
        rider_calls = [c for c in pose.calls[-12:] if c in (RIDER_A.bbox, RIDER_B.bbox)]
        assert len(rider_calls) == 6
        sf = feed(vs, 1, start=8)[-1]
        ages = [s.detail["keypoints_age_frames"] for s in sf.observation.seats if s.rider_track_id]
        assert len(ages) == 2 and all(a is not None and a <= vs.settings.posture_kp_max_age for a in ages)
    finally:
        vs.close()


def test_lost_track_flag_and_predicted_box(ride_config):
    moving = [[RIDER_A, PLATFORM_2.__class__("person", 0, 0.8, (520.0 - 6 * i, 150.0, 600.0 - 6 * i, 355.0))]
              for i in range(6)]  # fmt: skip
    script = moving + [[RIDER_A]]  # frame 7: the walking person is missed
    vs = offline(ride_config, Scripted(script))
    try:
        feed(vs, 7)
        ov = vs.latest_overlay
        walker = tracks_by(ov)["P-2"]
        assert "lost" in walker.flags and walker.keypoints is None
        assert walker.velocity[0] < -20  # walking left at ~60 px/s
        assert walker.bbox[0] < 520.0 - 6 * 5  # predicted forward, not frozen at the last box
        assert "lost" not in tracks_by(ov)["P-1"].flags
    finally:
        vs.close()


def test_motion_features_reach_seat_observation_conservatively(ride_config):
    vs = offline(ride_config, FakeDetector(ALL))
    try:
        sf = feed(vs, 4)[-1]
        seat = next(s for s in sf.observation.seats if s.seat_id == "C1-R1-S1")
        assert seat.occupancy == Occupancy.OCCUPIED and seat.rider_track_id == "P-1"
        assert seat.posture_conf <= 0.6  # rules + features are capped below pass_min_conf
        mf = seat.detail["motion_features"]
        assert set(mf) == {"arm_raised", "leaning_out", "standing", "hand_object"}
        assert mf["hand_object"]["value"] is True and mf["hand_object"]["conf"] <= 0.6
        assert seat.detail["keypoints_age_frames"] == 0
        assert len(seat.keypoints) == 17 and {k.name for k in seat.keypoints} == set(COCO17_KEYPOINTS)
        assert seat.restraint == RestraintState.UNKNOWN  # still the placeholder
        phone = next(a for a in sf.observation.articles if a.track_hint == "O-1")
        # "in hand" claim stays below secured_min_conf (0.7): it can only make things stricter
        assert phone.observed_location == ArticleLocation.HAND and phone.containment_conf <= 0.6
    finally:
        vs.close()


def test_arms_raised_feature_blocks_upright(ride_config, monkeypatch):
    pose = FakePose()
    real = pose.estimate

    def raised(frame, bbox):
        kps = real(frame, bbox)
        return [k.model_copy(update={"y": bbox[1]}) if k.name == "left_wrist" else k for k in kps]

    monkeypatch.setattr(pose, "estimate", raised)
    vs = offline(ride_config, FakeDetector([RIDER_A]), pose=pose)
    try:
        sf = feed(vs, 3)[-1]
        seat = next(s for s in sf.observation.seats if s.seat_id == "C1-R1-S1")
        assert seat.posture in (Posture.ARMS_RAISED, Posture.UNKNOWN)
        assert seat.posture != Posture.UPRIGHT
        assert "arm_raised" in tracks_by(vs.latest_overlay)["P-1"].flags
    finally:
        vs.close()


# ---------------------------------------------------------------- seat status from the evaluator


def _result(frame_id, statuses):
    seats = [
        SeatView(seat_id=sid, car=1, row=1, seat=i + 1, occupancy=occ, posture=Posture.UNKNOWN,
                 restraint=RestraintState.UNKNOWN, belt=BeltState.NOT_VISIBLE, status=st, summary="s",
                 source=EvidenceSource.MODEL_INFERENCE)
        for i, (sid, (st, occ)) in enumerate(statuses.items())
    ]  # fmt: skip
    return EvaluationResult(frame_id=frame_id, timestamp=0.0, decision=DispatchDecision.HOLD, checks=[], seats=seats,
                            articles=[], blocking_reasons=[], policy_version="p")  # fmt: skip


def test_seat_status_comes_from_the_evaluator_for_the_same_frame(ride_config):
    vs = offline(ride_config, FakeDetector(ALL))
    try:
        feed(vs, 3)
        ov = vs.latest_overlay
        res = _result(ov.frame_id, {
            "C1-R1-S1": (CheckStatus.HOLD, Occupancy.OCCUPIED), "C1-R1-S2": (CheckStatus.FAULT, Occupancy.UNKNOWN),
            "C1-R2-S1": (CheckStatus.WARN, Occupancy.OCCUPIED), "C1-R2-S2": (CheckStatus.PASS, Occupancy.EMPTY),
        })  # fmt: skip
        st = {s.seat_id: s.status for s in with_seat_status(ov, res).seats}
        assert st == {"C1-R1-S1": "HOLD", "C1-R1-S2": "HOLD", "C1-R2-S1": "WARN", "C1-R2-S2": "EMPTY"}
        stale = _result(ov.frame_id - 1, {"C1-R1-S1": (CheckStatus.PASS, Occupancy.OCCUPIED)})
        assert with_seat_status(ov, stale) is ov  # a result for another frame is not applied
        msg = vision_message(ov, res)
        assert msg["type"] == "vision" and msg["data"]["frame_id"] == ov.frame_id
        assert {s["status"] for s in msg["data"]["seats"]} <= {"PASS", "WARN", "HOLD", "UNKNOWN", "EMPTY"}
    finally:
        vs.close()
    assert seat_status_from_result(CheckStatus.NOT_APPLICABLE, Occupancy.UNKNOWN) == "UNKNOWN"
    assert seat_status_from_result(CheckStatus.UNKNOWN, Occupancy.EMPTY) == "UNKNOWN"


def test_overlay_track_contract_limits():
    base = dict(track_id="P-1", kind="person", label="person", bbox=(0, 0, 1, 1), conf=0.5)
    OverlayTrack(**base, keypoints=[(0.0, 0.0, 0.0)] * 17, trail=[(0.0, 0.0)] * 40)
    with pytest.raises(ValueError):
        OverlayTrack(**base, keypoints=[(0.0, 0.0, 0.0)] * 33)  # only COCO-17
    with pytest.raises(ValueError):
        OverlayTrack(**base, trail=[(0.0, 0.0)] * 41)
    with pytest.raises(ValueError):
        OverlayTrack(**dict(base, kind="face"))
    with pytest.raises(ValueError):
        OverlayTrack(**base, embedding=[0.1])  # extra fields forbidden (no identity data)


# ---------------------------------------------------------------- annotate=0 frame


def _decode(jpeg):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def test_raw_frame_is_blurred_but_has_no_graphics(ride_config):
    vs = offline(ride_config, FakeDetector(ALL))
    try:
        frame = textured_frame()
        feed(vs, 3)
        fid, raw_jpeg = vs.latest_raw_jpeg()
        afid, ann_jpeg = vs.latest_annotated_jpeg()
        assert fid == afid == vs.latest_overlay.frame_id == 3
        assert vs.latest_raw_jpeg()[1] is raw_jpeg  # encoded once per frame
        raw, ann = _decode(raw_jpeg), _decode(ann_jpeg)
        assert raw.shape == frame.shape
        # face centres (nose +- 12 px) of every person: textured in the source, blurred in the raw frame
        for d in (RIDER_A, RIDER_B, PLATFORM_1, PLATFORM_2):
            x1, y1, x2, y2 = d.bbox
            cx, cy = int((x1 + x2) / 2), int(y1 + 0.08 * (y2 - y1))
            src = frame[cy - 6:cy + 12, cx - 12:cx + 12].astype(float)
            out = raw[cy - 6:cy + 12, cx - 12:cx + 12].astype(float)
            assert src.std() > 50 and out.std(axis=(0, 1)).max() < 0.3 * src.std(axis=(0, 1)).min(), d
        # no burned-in graphics: the HUD corner and a seat interior match the source in the raw
        # frame (JPEG error only) but not in the annotated frame (HUD text / seat tint)
        hud = (slice(8, 60), slice(8, 300))
        seat = (slice(250, 300), slice(400, 460))
        for region in (hud, seat):
            raw_err = np.abs(raw[region].astype(int) - frame[region].astype(int)).mean()
            ann_err = np.abs(ann[region].astype(int) - frame[region].astype(int)).mean()
            assert raw_err < 4 and ann_err > 2 * raw_err + 3, (raw_err, ann_err)
    finally:
        vs.close()


def test_raw_frame_is_fully_pixelated_without_detector(ride_config):
    vs = offline(ride_config, UnavailableDetector("no weights"))
    try:
        frame = textured_frame()
        vs._process(frame, 0.0, 0.0, time.monotonic())
        _, raw_jpeg = vs.latest_raw_jpeg()
        raw = _decode(raw_jpeg)
        block = (slice(112, 126), slice(56, 76))  # inside one 24-px-across pixelation block, rider A's head
        assert frame[block].std() > 50
        assert raw[block].astype(float).std(axis=(0, 1)).max() < 4
        assert any("detector unavailable" in n for n in vs.latest_overlay.notes)
    finally:
        vs.close()


def test_raw_frame_none_before_first_frame(ride_config):
    vs = offline(ride_config, FakeDetector([]))
    try:
        assert vs.latest_raw_jpeg() is None and vs.latest_annotated_jpeg() is None and vs.latest_overlay is None
    finally:
        vs.close()


# ---------------------------------------------------------------- load shedding (stay real-time)


class SlowPose(FakePose):
    def estimate(self, frame_bgr, bbox):
        time.sleep(0.045)
        return super().estimate(frame_bgr, bbox)


def test_load_shedding_drops_optional_work_not_detection(ride_config):
    pose = SlowPose()
    det = FakeDetector(ALL)
    vs = offline(ride_config, det, pose=pose, load_shedding=True, pose_budget_ms=200.0)
    try:
        feed(vs, 12)
        assert vs.shed_level >= 2  # 4 crops x 45 ms >> 85 ms budget
        before = len(pose.calls)
        feed(vs, 4, start=12)
        assert len(pose.calls) - before <= 4  # at most one crop per frame now
        assert det.calls == 16  # detection never shed
        assert any("load shedding level" in n for n in vs.latest_overlay.notes)
        assert vs.last_health.error is None or "processing too slow" not in vs.last_health.error
    finally:
        vs.close()


def shed_levels(vs, costs: list[float], pictures: int, first: float) -> list[int]:
    """The level after each picture, if a picture takes ``costs[level]`` ms and the very first ones ``first`` ms."""
    out = []
    for fid in range(1, pictures + 1):
        vs.last_process_ms = first if fid <= 10 else costs[vs.shed_level]
        vs._update_shedding(fid)
        out.append(vs.shed_level)
    return out


def test_the_look_at_the_hands_comes_back_after_a_busy_start(ride_config):
    """Two people in the chairs on an ordinary laptop: everything fits (80 ms of 100), but the start was slow. Without
    the hands it still takes 62 ms. The app used to wait for less than 50, so it never looked at the hands again."""
    vs = offline(ride_config, FakeDetector(ALL), load_shedding=True, shed_target_fps=10.0)
    try:
        levels = shed_levels(vs, [82, 78, 62, 50], 200, first=200)
        assert max(levels) == 3 and levels[-1] == 1  # 1: still looks at the hands
        assert levels.index(1, levels.index(3)) <= 80  # within 10 seconds, at 8 pictures a second
        assert set(levels[80:]) == {1}  # and it stays
    finally:
        vs.close()


def test_a_computer_that_is_fast_enough_for_the_ride_keeps_looking_at_the_hands(ride_config):
    """Two people, added up from steps timed on 2026-12-28: about 130 ms a picture with one look at the hands, 80
    without. The ride needs 5 pictures a second, but the app aimed for 10 and never looked at the hands."""
    need = ride_config.system_health.min_fps
    vs = offline(ride_config, FakeDetector(ALL), load_shedding=True)
    try:
        s = vs.settings
        slowest = s.shed_high_frac * vs._frame_budget_ms()  # above this, work is dropped
        assert 1000 / slowest >= 1.4 * need  # with room to spare
        assert set(shed_levels(vs, [150, 132, 80, 60], 300, first=150)[60:]) == {1}
        vs.shed_level = 3
        for ms, slow in ((149, False), (151, True)):  # the limit for "processing too slow" has not moved
            vs._proc_ema = ms
            assert bool(vs._too_slow_message()) is slow
    finally:
        vs.close()


# The dearer the work, the deeper the fall after a try: from level 3 the way back is two waits long.
@pytest.mark.parametrize(("costs", "longest"), [([130, 110, 62, 50], 160), ([200, 180, 62, 50], 320), ([260, 160, 69, 60], 320)])
def test_work_that_does_not_fit_is_tried_less_and_less_often(ride_config, costs, longest):
    """Otherwise the screen would switch between a reading and "hand check paused" every few seconds."""
    vs = offline(ride_config, FakeDetector(ALL), load_shedding=True, shed_target_fps=10.0)
    try:
        levels = shed_levels(vs, costs, 1500, first=200)
        tries = [i for i in range(1, len(levels)) if (levels[i - 1], levels[i]) == (2, 1)]
        waits = [b - a for a, b in zip(tries, tries[1:], strict=False)]
        assert len(waits) >= 4 and waits[1] > 1.5 * waits[0] and waits == sorted(waits) and longest <= waits[-1] <= longest + 20
        assert levels.count(1) / len(levels) < 0.1
    finally:
        vs.close()


def test_processing_too_slow_is_stated_in_health(ride_config):
    class SlowDetector(FakeDetector):
        def detect(self, frame_bgr):
            time.sleep(0.17)
            return super().detect(frame_bgr)

    vs = offline(ride_config, SlowDetector([RIDER_A]), load_shedding=True)
    try:
        feed(vs, 12)
        assert vs.shed_level == 3
        sf = feed(vs, 1, start=12)[-1]
        h = sf.observation.health
        assert "processing too slow" in (h.error or "") and h.status.value in ("DEGRADED", "STALE", "FAILED")
    finally:
        vs.close()


# ---------------------------------------------------------------- the picture of the bench demo


def words_on_the_picture(monkeypatch, ride_config, detector, frame=None, **settings):
    from app.vision import annotation

    drawn = []
    put = annotation._put
    vs = offline(ride_config, detector, **settings)
    with monkeypatch.context() as m:
        m.setattr(annotation, "_put", lambda img, text, *a, **kw: drawn.append(text) or put(img, text, *a, **kw))
        try:
            vs._process(textured_frame(seed=0) if frame is None else frame, 0.0, 0.0, time.monotonic())
        finally:
            vs.close()
    return drawn


def test_the_bench_picture_says_seat_1_and_has_no_technical_lines(monkeypatch, ride_config):
    """An audience looks at it. The lines lay over the faces, and "C1-R1-S1 UNKNOWN (...)" ran into the next seat."""
    normal = words_on_the_picture(monkeypatch, ride_config, FakeDetector(ALL), plain_picture=False)
    assert any("infer " in w for w in normal) and any(w.startswith("C1-R1-S1 ") for w in normal)
    plain = words_on_the_picture(monkeypatch, ride_config, FakeDetector(ALL), plain_picture=True)
    assert "Seat 1" in plain and "Seat 2" in plain
    assert not [w for w in plain if "infer " in w or "pose:" in w or "light " in w or "train:" in w or w.startswith("C1-R1-S")]
    assert "MODEL INFERENCE - decision support only" in plain  # what it must always say
    people = [w for w in normal if " person " in w]
    assert people and people == [w for w in plain if " person " in w]


def test_the_bench_picture_never_paints_a_seat_in_the_colour_of_its_state(ride_config):
    """An occupied seat is green on the station picture, with its state in words. Without them green looks like "safe"."""
    from app.vision.annotation import render_annotated, state_color
    from app.vision.calibration import CameraCalibration

    calib = CameraCalibration(ride_config.camera("platform_cam_1"), 640, 360)
    tags = {sid: "Seat" for sid in calib.seat_polygons}
    frame = np.full((360, 640, 3), 90, np.uint8)

    def picture(state, **kw):
        return render_annotated(frame, calib, [], dict.fromkeys(calib.seat_polygons, state), face_blur=False, **kw)

    def has(img, color):
        return bool((img == np.array(color, np.uint8)).all(axis=2).any())

    states = ("OCCUPIED", "EMPTY", "UNKNOWN")
    assert has(picture("OCCUPIED"), state_color("OCCUPIED"))  # the station picture keeps its colours
    assert not np.array_equal(picture("OCCUPIED"), picture("UNKNOWN"))
    plain = [picture(s, seat_tags=tags) for s in states]
    assert np.array_equal(plain[0], plain[1]) and np.array_equal(plain[0], plain[2])
    assert not has(plain[0], state_color("OCCUPIED"))


def test_the_bench_picture_keeps_its_warnings(monkeypatch, ride_config):
    broken = words_on_the_picture(monkeypatch, ride_config, UnavailableDetector("no model"), plain_picture=True)
    assert [w for w in broken if w.endswith(" UNAVAILABLE")]
    square = textured_frame(seed=0)[:, :360]  # another shape than the seats were drawn for
    moved = words_on_the_picture(monkeypatch, ride_config, FakeDetector(ALL), square, plain_picture=True)
    assert "CALIBRATION MISMATCH - seats unverifiable" in moved


@pytest.mark.parametrize(("value", "plain"), [("1", True), ("0", False), (None, False)])
def test_only_the_bench_launcher_switches_the_plain_picture_on(monkeypatch, value, plain):
    if value is None:
        monkeypatch.delenv("CTD_PLAIN_PICTURE", raising=False)
    else:
        monkeypatch.setenv("CTD_PLAIN_PICTURE", value)
    assert PipelineSettings().plain_picture is plain


def test_other_seats_keep_their_whole_id():
    from app.vision.pipeline import bench_seat_name

    names = [bench_seat_name(i) for i in ("C1-R1-S1", "C1-R1-S12", "C2-R1-S1", "C1-R2-S1", "C1-R1-S", "A")]
    assert names == ["Seat 1", "Seat 12", "Seat C2-R1-S1", "Seat C1-R2-S1", "Seat C1-R1-S", "Seat A"]
