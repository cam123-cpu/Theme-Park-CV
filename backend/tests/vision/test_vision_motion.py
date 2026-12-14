"""Motion features, COCO-17 mapping, One-Euro smoothing, pose cache and trails."""

from __future__ import annotations

import numpy as np
import pytest

from app.domain.models import COCO17_KEYPOINTS, ArticleClass, Keypoint, Posture
from app.vision.motion import (
    FEATURE_CONF_CAP,
    MotionFeature,
    ObjectRef,
    PoseCache,
    TrailStore,
    arm_raised,
    combine_posture,
    feature_flags,
    hand_object,
    leaning_out,
    person_features,
    pose_anchor_in_box,
    standing,
    to_coco17,
)
from app.vision.pose import MEDIAPIPE_LANDMARKS
from app.vision.smoothing import OneEuroFilter, PointSmoother

BOX = (100.0, 100.0, 200.0, 400.0)  # 100 x 300 person box


def skeleton(**over):
    """Upright standing person inside BOX (COCO-17, frame px). Override with name=(x, y, s)."""
    base = {
        "nose": (150, 120), "left_eye": (145, 115), "right_eye": (155, 115), "left_ear": (140, 118),
        "right_ear": (160, 118), "left_shoulder": (130, 170), "right_shoulder": (170, 170),
        "left_elbow": (125, 220), "right_elbow": (175, 220), "left_wrist": (125, 260), "right_wrist": (175, 260),
        "left_hip": (138, 270), "right_hip": (162, 270), "left_knee": (138, 330), "right_knee": (162, 330),
        "left_ankle": (138, 390), "right_ankle": (162, 390),
    }  # fmt: skip
    out = []
    for n in COCO17_KEYPOINTS:
        v = over.get(n, base[n])
        out.append((float(v[0]), float(v[1]), float(v[2]) if len(v) > 2 else 0.9))
    return out


def seated(**over):
    """Seated rider: thighs horizontal (knees forward at hip height)."""
    d = {"left_knee": (90, 275), "right_knee": (110, 275), "left_ankle": (90, 340), "right_ankle": (110, 340)}
    d.update(over)
    return skeleton(**d)


# ---------------------------------------------------------------- mapping / smoothing


def test_to_coco17_drops_face_mesh_and_keeps_order():
    kps = [Keypoint(name=n, x=float(i), y=float(i), confidence=0.8) for i, n in enumerate(MEDIAPIPE_LANDMARKS)]
    pts = to_coco17(kps)
    assert pts is not None and len(pts) == 17
    by_name = {n: i for i, n in enumerate(MEDIAPIPE_LANDMARKS)}
    for name, (x, _, s) in zip(COCO17_KEYPOINTS, pts, strict=True):
        assert x == by_name[name] and s == 0.8
    assert "mouth_left" not in COCO17_KEYPOINTS and "left_pinky" not in COCO17_KEYPOINTS
    assert to_coco17([]) is None  # no model output -> None, never fabricated
    partial = to_coco17([Keypoint(name="nose", x=1, y=2, confidence=0.9)])
    assert partial[0] == (1.0, 2.0, 0.9) and all(s == 0.0 for _, _, s in partial[1:])


def test_one_euro_reduces_jitter_and_follows_motion():
    rng = np.random.default_rng(0)
    f = OneEuroFilter()
    raw, out = [], []
    for i in range(100):
        x = 100 + rng.normal(0, 3)
        raw.append(x)
        out.append(f(x, i * 0.1))
    assert np.std(out[20:]) < 0.6 * np.std(raw[20:])
    f2 = OneEuroFilter()
    ys = [f2(5.0 * i, i * 0.1) for i in range(50)]  # 50 px/s ramp
    assert abs(ys[-1] - 5.0 * 49) < 15  # small lag when moving


def test_point_smoother_skips_low_score_points():
    sm = PointSmoother(2)
    sm([(0.0, 0.0, 0.9), (10.0, 10.0, 0.1)], 0.0)
    out = sm([(10.0, 0.0, 0.9), (50.0, 50.0, 0.1)], 0.1)
    assert 0 < out[0][0] < 10  # smoothed
    assert out[1] == (50.0, 50.0, 0.1)  # low score: passed through, not smoothed


# ---------------------------------------------------------------- features


def test_arm_raised():
    assert arm_raised(skeleton(), BOX).value is False
    up = arm_raised(skeleton(left_wrist=(125, 110)), BOX)
    assert up.value is True and 0 < up.conf <= FEATURE_CONF_CAP
    assert arm_raised(None, BOX).value is None
    assert arm_raised(skeleton(left_wrist=(0, 0, 0.1), right_wrist=(0, 0, 0.1)), BOX).value is None


def test_leaning_out_torso_angle_and_seat_polygon():
    assert leaning_out(skeleton(), None).value is False
    lean = leaning_out(skeleton(left_shoulder=(230, 190), right_shoulder=(260, 190)), None)
    assert lean.value is True and lean.detail["torso_deg"] > 30
    seat = np.array([[100, 150], [200, 150], [200, 400], [100, 400]], float)
    out = leaning_out(skeleton(right_shoulder=(215, 172)), seat)  # one shoulder outside the seat
    assert out.value is True
    assert leaning_out(None, seat).value is None


def test_standing_from_hip_knee_geometry_and_bbox_fallback():
    st = standing(skeleton(), BOX)
    assert st.value is True and st.method.startswith("keypoints")
    assert standing(seated(), BOX).value is False
    tall = standing(None, (0, 0, 50, 200))
    assert tall.value is True and tall.conf <= 0.35 and "bbox" in tall.method
    assert standing(None, (0, 0, 100, 180)).value is None  # ambiguous aspect: unknown


def test_hand_object_phone_in_hand():
    phone = ObjectRef("O-3", (165.0, 250.0, 185.0, 275.0), ArticleClass.PHONE.value, "cell phone", 0.7)
    far = ObjectRef("O-4", (400.0, 400.0, 420.0, 420.0), ArticleClass.BOTTLE.value, "bottle", 0.9)
    f = hand_object(skeleton(), BOX, [far, phone])
    assert f.value is True and f.detail["object_track_id"] == "O-3" and f.conf <= FEATURE_CONF_CAP
    assert feature_flags({"hand_object": f}) == ["phone_in_hand"]
    none = hand_object(skeleton(), BOX, [far])
    assert none.value is False and none.conf <= 0.3
    assert hand_object(None, BOX, [phone]).value is None


def test_person_features_and_flags():
    feats = person_features(BOX, skeleton(left_wrist=(125, 110)), None, [])
    assert set(feats) == {"arm_raised", "leaning_out", "standing", "hand_object"}
    assert feature_flags(feats) == ["arm_raised", "standing"]
    assert all(f.conf <= FEATURE_CONF_CAP for f in feats.values())
    unknown = person_features((100.0, 100.0, 200.0, 280.0), None, None, [])  # no keypoints, ambiguous aspect
    assert feature_flags(unknown) == [] and all(f.value is None for f in unknown.values())
    # no keypoints but a tall box: only the weak, labelled bbox-aspect "standing"
    tall = person_features(BOX, None, None, [])
    assert feature_flags(tall) == ["standing"] and tall["standing"].conf <= 0.35


# ---------------------------------------------------------------- posture wiring (fail-safe)


def test_combine_posture_only_moves_in_the_fail_safe_direction():
    strong = {"standing": MotionFeature(True, 0.55, "k")}
    assert combine_posture(Posture.UPRIGHT, 0.5, strong)[:2] == (Posture.STANDING, 0.55)
    weak = {"arm_raised": MotionFeature(True, 0.35, "k")}
    p, c, d = combine_posture(Posture.UPRIGHT, 0.5, weak)
    assert (p, c) == (Posture.UNKNOWN, 0.0) and "posture_conflict" in d
    # a blocking rule posture is never weakened, and unknown/False features change nothing
    assert combine_posture(Posture.LEANING_OUT, 0.6, {"standing": MotionFeature(False, 0.6, "k")})[0] == Posture.LEANING_OUT
    nothing = {"standing": MotionFeature(None, 0.0, "k"), "arm_raised": MotionFeature(False, 0.6, "k")}
    assert combine_posture(Posture.UPRIGHT, 0.5, nothing)[:2] == (Posture.UPRIGHT, 0.5)
    assert combine_posture(Posture.UPRIGHT, 0.5, {"standing": MotionFeature(True, 0.99, "k")})[1] <= FEATURE_CONF_CAP


# ---------------------------------------------------------------- pose cache / trails


def test_pose_anchor_guard():
    assert pose_anchor_in_box(skeleton(), BOX)
    shifted = [(x + 300, y, s) for x, y, s in skeleton()]
    assert not pose_anchor_in_box(shifted, BOX)


def test_pose_cache_round_robin_priority_and_age():
    pc = PoseCache()
    ids = ["P-1", "P-2", "P-3", "P-4"]
    assert pc.schedule(ids, ["P-3"], 2) == ["P-3", "P-1"]
    assert pc.schedule(ids, ["P-3", "P-4"], 3) == ["P-3", "P-1", "P-4"]  # no starvation
    for fid in range(1, 5):
        order = pc.schedule(ids, [], 2)
        for tid in order:
            pc.mark_attempt(tid, fid)
    # every track got its turn: 4 tracks x 2 per frame over 4 frames
    assert sorted(pc._last_attempt) == ids
    pc.put("P-1", skeleton(), BOX, frame_id=10, t=1.0)
    pts, age = pc.get("P-1", BOX, 10, max_age=3)
    assert age == 0 and len(pts) == 17
    moved = (110.0, 100.0, 210.0, 400.0)
    pts2, age2 = pc.get("P-1", moved, 12, max_age=3)
    assert age2 == 2 and pts2[0][0] == pytest.approx(pts[0][0] + 10)  # shifted with the box
    assert pc.get("P-1", BOX, 14, max_age=3) is None  # too old
    pc.put("P-1", None, BOX, frame_id=15, t=1.5)  # pose rejected -> stale keypoints dropped
    assert pc.get("P-1", BOX, 15, max_age=3) is None
    pc.prune(set())
    assert pc.entries == {} and pc._last_attempt == {}


def test_trail_horizon_and_cap():
    tr = TrailStore(seconds=2.0, max_points=40)
    for i in range(100):
        tr.add("P-1", i * 0.05, i, 0)  # 20 Hz for 5 s
    pts = tr.get("P-1")
    assert len(pts) <= 40 and pts[-1] == (99.0, 0.0)
    assert pts[-1][0] - pts[0][0] <= 40
    tr2 = TrailStore()
    for i in range(30):
        tr2.add("P-2", i * 0.1, i, 0)
    assert 20 <= len(tr2.get("P-2")) <= 21  # ~2 s at 10 Hz
    tr2.prune(set())
    assert tr2.get("P-2") == []
