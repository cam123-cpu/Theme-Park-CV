"""Tracker, calibration and posture heuristics."""

from __future__ import annotations

import numpy as np
import pytest

from app.domain.models import CameraConfig, Keypoint, Posture
from app.vision.calibration import (
    CameraCalibration,
    box_polygon_intersection,
    foot_point,
    overlap_fraction,
    point_in_polygon,
)
from app.vision.pose import (
    HEURISTIC_CONF_CAP,
    RULES_CONF_CAP,
    BBoxHeuristicPose,
    classify_posture,
    create_pose_estimator,
)
from app.vision.tracking import IouTracker, TrackInput, iou_matrix

# ---------------------------------------------------------------- tracker


def ti(x1, y1, x2, y2, label="person", conf=0.9):
    return TrackInput((x1, y1, x2, y2), conf, label)


def test_iou_matrix_values():
    m = iou_matrix(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]))
    assert m[0, 0] == pytest.approx(1.0)
    assert m[0, 1] == pytest.approx(50 / 150)
    assert m[0, 2] == 0.0


def test_tracker_ids_persist_across_frames():
    tr = IouTracker("p", min_hits=2)
    tr.update([ti(0, 0, 100, 200), ti(300, 0, 400, 200)])
    ids1 = {t.track_id for t in tr.tracks}
    assert ids1 == {"p1", "p2"}
    assert tr.visible() == []  # not confirmed yet (min_hits=2)
    tr.update([ti(5, 2, 105, 202), ti(302, 0, 402, 200)])
    vis = tr.visible()
    assert {t.track_id for t in vis} == {"p1", "p2"}
    p1 = next(t for t in vis if t.track_id == "p1")
    assert p1.bbox[0] == 5 and p1.hits == 2


def test_tracker_expiry_and_new_id():
    tr = IouTracker("o", max_age=2, min_hits=1)
    tr.update([ti(0, 0, 10, 10, "cup")])
    for _ in range(3):
        tr.update([])
    assert tr.tracks == []
    tr.update([ti(0, 0, 10, 10, "cup")])
    assert tr.tracks[0].track_id == "o2"  # ids never reused


def test_tracker_survives_short_gap():
    tr = IouTracker("p", max_age=3, min_hits=1)
    tr.update([ti(0, 0, 50, 50)])
    tr.update([])
    tr.update([ti(2, 2, 52, 52)])
    assert [t.track_id for t in tr.visible()] == ["p1"]


def test_tracker_is_label_aware():
    tr = IouTracker("o", min_hits=1)
    tr.update([ti(0, 0, 10, 10, "cell phone")])
    tr.update([ti(0, 0, 10, 10, "cup")])
    assert {t.track_id for t in tr.visible()} == {"o2"}


# ---------------------------------------------------------------- calibration


def _cam(**kw):
    base = dict(
        camera_id="c", name="c", kind="video", width=1280, height=720,
        seat_regions={
            "C1-R1-S1": [(40, 200), (330, 200), (330, 620), (40, 620)],
            "C1-R1-S2": [(340, 200), (630, 200), (630, 620), (340, 620)],
        },
        zones=[{"zone_id": "r", "zone_type": "RESTRICTED", "name": "r", "polygon": [(0, 0), (40, 0), (40, 720), (0, 720)]}],
    )  # fmt: skip
    base.update(kw)
    return CameraConfig.model_validate(base)


def test_calibration_scales_polygons_to_frame():
    cal = CameraCalibration(_cam(), 640, 360)
    poly = cal.seat_polygons["C1-R1-S1"]
    assert poly[0].tolist() == [20.0, 100.0]
    assert poly[2].tolist() == [165.0, 310.0]
    assert cal.to_camera_coords((20, 100, 165, 310)) == (40, 200, 330, 620)


def test_point_in_polygon_and_foot_point():
    cal = CameraCalibration(_cam(), 1280, 720)
    assert foot_point((10, 20, 30, 100)) == (20.0, 100)
    assert point_in_polygon((100, 300), cal.seat_polygons["C1-R1-S1"])
    assert not point_in_polygon((335, 300), cal.seat_polygons["C1-R1-S1"])
    assert [z.zone_id for z in cal.zones_containing(foot_point((5, 100, 30, 400)))] == ["r"]


def test_overlap_fraction_containment_and_partial():
    poly = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.float32)
    assert overlap_fraction((10, 10, 50, 50), poly) == pytest.approx(1.0)
    assert box_polygon_intersection((50, 0, 150, 100), poly) == pytest.approx(5000, rel=1e-3)
    assert overlap_fraction((200, 200, 300, 300), poly) == 0.0


def test_overlap_non_convex_polygon():
    L = np.array([[0, 0], [100, 0], [100, 50], [50, 50], [50, 100], [0, 100]], np.float32)
    area = box_polygon_intersection((0, 0, 100, 100), L)
    assert area == pytest.approx(7500, rel=0.03)


def test_seat_assignment_max_overlap_and_threshold():
    cal = CameraCalibration(_cam(), 1280, 720)
    persons = [
        ("p1", (60, 250, 300, 600)),   # inside S1
        ("p2", (300, 250, 600, 600)),  # mostly S2, a little S1
        ("p3", (700, 100, 900, 700)),  # outside both seats
    ]  # fmt: skip
    a = cal.assign_seats(persons, min_overlap=0.35)
    assert a["C1-R1-S1"][0] == "p1"
    assert a["C1-R1-S2"][0] == "p2"
    assert all(pid != "p3" for pid, _ in a.values())


def test_seat_assignment_one_person_one_seat():
    cal = CameraCalibration(_cam(), 1280, 720)
    # Spans both seats; bottom-centre (320, 620) lies in S1 only.
    a = cal.assign_seats([("p1", (40, 200, 600, 620))], min_overlap=0.35)
    assert list(a) == ["C1-R1-S1"]


# ---------------------------------------------------------------- posture

SEAT = np.array([[40, 200], [330, 200], [330, 620], [40, 620]], np.float32)


def kp(name, x, y, c=0.9):
    return Keypoint(name=name, x=x, y=y, confidence=c)


def upright_kps(dx=0.0, wrist_y=500.0, nose_y=260.0):
    return [
        kp("nose", 185 + dx, nose_y), kp("left_shoulder", 140 + dx, 330), kp("right_shoulder", 230 + dx, 330),
        kp("left_elbow", 130 + dx, 420), kp("right_elbow", 240 + dx, 420),
        kp("left_wrist", 150 + dx, wrist_y), kp("right_wrist", 220 + dx, wrist_y),
        kp("left_hip", 150 + dx, 520), kp("right_hip", 220 + dx, 520),
    ]  # fmt: skip


def test_posture_upright_keypoints_capped_below_pass_conf():
    # H1: unevaluated rules must never produce a confident (>= pass_min_conf 0.8) posture.
    p, c, d = classify_posture((90, 220, 280, 610), SEAT, upright_kps(), method="mediapipe")
    assert p == Posture.UPRIGHT
    assert c <= RULES_CONF_CAP == 0.6 < 0.8
    assert d["posture_method"] == "mediapipe-keypoints+rules (unevaluated)"
    assert d["posture_rules_evaluated"] is False


def test_posture_leaning_out_keypoints():
    # Hips stay in the seat, upper body leans out over the side.
    kps = [k.model_copy(update={"x": k.x + 200}) if "hip" not in k.name else k for k in upright_kps()]
    p, c, _ = classify_posture((90, 220, 500, 610), SEAT, kps, method="mediapipe")
    assert p == Posture.LEANING_OUT and c <= RULES_CONF_CAP


def test_posture_arms_raised_keypoints():
    p, _, _ = classify_posture((90, 210, 280, 610), SEAT, upright_kps(wrist_y=230), method="mediapipe")
    assert p == Posture.ARMS_RAISED


def test_posture_slumped_keypoints():
    kps = upright_kps(nose_y=560)
    p, _, _ = classify_posture((90, 300, 280, 610), SEAT, kps, method="mediapipe")
    assert p == Posture.SLUMPED


def test_posture_standing_keypoints():
    kps = [k.model_copy(update={"y": k.y - 400}) for k in upright_kps()]
    p, _, _ = classify_posture((90, -200, 280, 620), SEAT, kps, method="mediapipe")
    assert p == Posture.STANDING


@pytest.mark.parametrize(
    "bbox,expected",
    [((90, 220, 280, 610), Posture.UPRIGHT), ((90, -500, 280, 620), Posture.STANDING),
     ((200, 220, 600, 610), Posture.LEANING_OUT), ((60, 450, 320, 610), Posture.SLUMPED)],
)  # fmt: skip
def test_posture_bbox_heuristic_capped_and_labelled(bbox, expected):
    p, c, d = classify_posture(bbox, SEAT, [])
    assert p == expected
    assert c <= HEURISTIC_CONF_CAP
    assert d["posture_method"] == "bbox-heuristic"


def test_heuristic_pose_estimator_returns_no_keypoints(tmp_path):
    est = create_pose_estimator(tmp_path)  # no model file there
    assert isinstance(est, BBoxHeuristicPose) and est.available is False
    assert est.estimate(np.zeros((50, 50, 3), np.uint8), (0, 0, 10, 10)) == []
