"""Per-track pose cache, trails and motion features (video mode).

Everything here is a geometric heuristic on real model output (YOLOX boxes, Kalman
velocities of tracked boxes, MediaPipe keypoints). None of it has been evaluated on
labelled data, so every feature confidence is capped at ``FEATURE_CONF_CAP`` (0.6, the
same cap as the posture rules, below ``confidence.pass_min_conf``). A feature that
cannot be computed is ``value=None`` (unknown), never False-by-absence, and nothing
in the pipeline treats a False feature as evidence that a seat is safe.

Privacy: keypoints are COCO-17 points (the MediaPipe face/hand/foot detail points are
dropped). The head points (nose, eyes, ears) are kept only as posture geometry and
for placing the face blur; no face crop is ever stored or rendered, and nothing here
describes appearance or identity.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.domain.models import COCO17_KEYPOINTS, ArticleClass, Keypoint, Posture

from .calibration import BoxT, point_in_polygon, polygon_bounds
from .smoothing import PointSmoother

FEATURE_CONF_CAP = 0.6
KP_MIN = 0.5
#: a feature must reach this confidence to be shown as a flag
FLAG_MIN_CONF = 0.3
#: a blocking feature at or above this confidence turns an UPRIGHT posture into that posture
POSTURE_FEATURE_MIN_CONF = 0.45
TRAIL_SECONDS = 2.0
TRAIL_MAX_POINTS = 40
HEAD_IDX = range(0, 5)
_IDX = {n: i for i, n in enumerate(COCO17_KEYPOINTS)}

Pts = list[tuple[float, float, float]]  # 17 x (x, y, score), frame pixels


def to_coco17(kps: list[Keypoint]) -> Pts | None:
    """MediaPipe (33 named landmarks) -> 17 COCO points; missing ones get score 0.
    Returns None when the model returned nothing."""
    if not kps:
        return None
    by = {k.name: k for k in kps}
    out: Pts = []
    for name in COCO17_KEYPOINTS:
        k = by.get(name)
        out.append((float(k.x), float(k.y), float(np.clip(k.confidence, 0.0, 1.0))) if k else (0.0, 0.0, 0.0))
    return out


def pts_to_keypoints(pts: Pts | None) -> list[Keypoint]:
    if not pts:
        return []
    return [Keypoint(name=n, x=x, y=y, confidence=s) for n, (x, y, s) in zip(COCO17_KEYPOINTS, pts, strict=True)]


def _p(pts: Pts | None, name: str, min_score: float = KP_MIN) -> tuple[float, float, float] | None:
    if not pts:
        return None
    x, y, s = pts[_IDX[name]]
    return (x, y, s) if s >= min_score else None


def _mid(a, b):
    pts = [p for p in (a, b) if p is not None]
    if not pts:
        return None
    return (float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])), float(min(p[2] for p in pts)))


def pose_anchor_in_box(pts: Pts, bbox: BoxT, margin: float = 0.1) -> bool:
    """Neighbour guard for crop pose (num_poses=1 may lock onto someone else in the crop):
    the hip midpoint (or shoulder midpoint) must lie inside the track box (+margin)."""
    anchor = _mid(_p(pts, "left_hip"), _p(pts, "right_hip")) or _mid(_p(pts, "left_shoulder"), _p(pts, "right_shoulder"))
    if anchor is None:
        return False
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    return x1 - mx <= anchor[0] <= x2 + mx and y1 - my <= anchor[1] <= y2 + my


# ---------------------------------------------------------------------- pose cache


@dataclass
class PoseEntry:
    pts: Pts  # smoothed, frame pixels, at pose time
    frame_id: int
    bbox: BoxT  # track box when the pose ran
    smoother: PointSmoother


class PoseCache:
    """Keypoints per track id, with age; round-robin scheduling of pose calls."""

    def __init__(self) -> None:
        self.entries: dict[str, PoseEntry] = {}
        self._last_attempt: dict[str, int] = {}
        self._smoothers: dict[str, PointSmoother] = {}

    def reset(self) -> None:
        self.entries.clear()
        self._last_attempt.clear()
        self._smoothers.clear()

    def schedule(self, track_ids: list[str], priority: list[str], max_n: int) -> list[str]:
        """Order in which to pose this frame: ``priority`` ids (seated riders) first, then the
        rest, each least-recently attempted first (round-robin), except that the stalest
        non-seated person takes the second slot so nobody starves. The caller stops at
        ``max_n`` or when its time budget runs out."""
        rest = [t for t in track_ids if t not in priority]
        rest.sort(key=lambda t: self._last_attempt.get(t, -1))
        prio = sorted((t for t in priority if t in track_ids), key=lambda t: self._last_attempt.get(t, -1))
        order = prio + rest
        if prio and rest:
            # No starvation: the stalest non-seated person always gets the second slot.
            order = prio[:1] + rest[:1] + prio[1:] + rest[1:]
        return order[: max(0, int(max_n))]

    def mark_attempt(self, track_id: str, frame_id: int) -> None:
        self._last_attempt[track_id] = frame_id

    def put(self, track_id: str, pts: Pts | None, bbox: BoxT, frame_id: int, t: float) -> None:
        if pts is None:
            self.entries.pop(track_id, None)  # rejected / nothing found: drop stale keypoints
            return
        sm = self._smoothers.setdefault(track_id, PointSmoother(len(COCO17_KEYPOINTS)))
        self.entries[track_id] = PoseEntry(sm(pts, t), frame_id, tuple(bbox), sm)  # type: ignore[arg-type]

    def get(self, track_id: str, bbox: BoxT, frame_id: int, max_age: int) -> tuple[Pts, int] | None:
        """(keypoints, age in frames) or None. Cached keypoints are shifted by the box-centre
        displacement since the pose ran (an approximation; the caller reports the age)."""
        e = self.entries.get(track_id)
        if e is None:
            return None
        age = frame_id - e.frame_id
        if age < 0 or age > max_age:
            return None
        if age == 0:
            return e.pts, 0
        dx = (bbox[0] + bbox[2]) / 2 - (e.bbox[0] + e.bbox[2]) / 2
        dy = (bbox[1] + bbox[3]) / 2 - (e.bbox[1] + e.bbox[3]) / 2
        return [(x + dx, y + dy, s) for x, y, s in e.pts], age

    def prune(self, live_ids: set[str]) -> None:
        for d in (self.entries, self._last_attempt, self._smoothers):
            for k in [k for k in d if k not in live_ids]:
                del d[k]


# ---------------------------------------------------------------------- trails


class TrailStore:
    """Last ~2 s of hip-centre points per track (frame pixels)."""

    def __init__(self, seconds: float = TRAIL_SECONDS, max_points: int = TRAIL_MAX_POINTS) -> None:
        self.seconds = seconds
        self.max_points = max_points
        self._trails: dict[str, deque[tuple[float, float, float]]] = {}

    def reset(self) -> None:
        self._trails.clear()

    def add(self, track_id: str, t: float, x: float, y: float) -> None:
        d = self._trails.setdefault(track_id, deque(maxlen=self.max_points))
        if d and t < d[-1][0]:
            d.clear()
        d.append((t, float(x), float(y)))
        while d and t - d[0][0] > self.seconds:
            d.popleft()

    def get(self, track_id: str) -> list[tuple[float, float]]:
        return [(round(x, 1), round(y, 1)) for _, x, y in self._trails.get(track_id, ())]

    def prune(self, live_ids: set[str]) -> None:
        for k in [k for k in self._trails if k not in live_ids]:
            del self._trails[k]


def hip_center(bbox: BoxT, pts: Pts | None) -> tuple[float, float]:
    """Hip midpoint from keypoints, else an approximate hip point on the box (55 % down)."""
    hip = _mid(_p(pts, "left_hip"), _p(pts, "right_hip"))
    if hip is not None:
        return hip[0], hip[1]
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2, y1 + 0.55 * (y2 - y1)


# ---------------------------------------------------------------------- features


@dataclass
class MotionFeature:
    value: bool | None  # None = could not be determined (unknown)
    conf: float
    method: str
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"value": self.value, "conf": round(self.conf, 3), "method": self.method}
        d.update(self.detail)
        return d


def _cap(c: float) -> float:
    return float(min(FEATURE_CONF_CAP, max(0.0, c)))


def _unknown(method: str) -> MotionFeature:
    return MotionFeature(None, 0.0, method)


def arm_raised(pts: Pts | None, bbox: BoxT) -> MotionFeature:
    bh = max(1.0, bbox[3] - bbox[1])
    sides = []
    for side in ("left", "right"):
        sh, wr = _p(pts, f"{side}_shoulder"), _p(pts, f"{side}_wrist")
        if sh is not None and wr is not None:
            sides.append((wr[1] < sh[1] - 0.05 * bh, min(sh[2], wr[2])))
    if not sides:
        return _unknown("keypoints: wrist vs shoulder (not visible)")
    raised = [c for r, c in sides if r]
    if raised:
        return MotionFeature(True, _cap(max(raised)), "keypoints: wrist above shoulder")
    return MotionFeature(False, _cap(min(c for _, c in sides)), "keypoints: wrist above shoulder")


def leaning_out(pts: Pts | None, seat_polygon: np.ndarray | None, max_torso_deg: float = 30.0) -> MotionFeature:
    sh = _mid(_p(pts, "left_shoulder"), _p(pts, "right_shoulder"))
    hip = _mid(_p(pts, "left_hip"), _p(pts, "right_hip"))
    votes: list[tuple[bool, float]] = []
    detail: dict[str, Any] = {}
    if sh is not None and hip is not None:
        dx, dy = sh[0] - hip[0], sh[1] - hip[1]
        angle = math.degrees(math.atan2(abs(dx), max(1e-6, abs(dy))))
        detail["torso_deg"] = round(angle, 1)
        votes.append((angle > max_torso_deg, min(sh[2], hip[2])))
    if seat_polygon is not None:
        _, sy1, _, sy2 = polygon_bounds(seat_polygon)
        for side in ("left", "right"):
            s = _p(pts, f"{side}_shoulder")
            if s is not None:
                inside = point_in_polygon((s[0], float(np.clip(s[1], sy1, sy2))), seat_polygon)
                votes.append((not inside, s[2]))
    if not votes:
        return _unknown("keypoints: torso angle / shoulder vs seat (not visible)")
    out = [c for v, c in votes if v]
    if out:
        return MotionFeature(True, _cap(max(out)), "keypoints: torso angle / shoulder outside seat", detail)
    return MotionFeature(False, _cap(min(c for _, c in votes)), "keypoints: torso angle / shoulder outside seat", detail)


def standing(pts: Pts | None, bbox: BoxT) -> MotionFeature:
    sh = _mid(_p(pts, "left_shoulder"), _p(pts, "right_shoulder"))
    bh = max(1.0, bbox[3] - bbox[1])
    bw = max(1.0, bbox[2] - bbox[0])
    thighs = []
    for side in ("left", "right"):
        hp, kn = _p(pts, f"{side}_hip"), _p(pts, f"{side}_knee")
        if hp is None or kn is None:
            continue
        torso = abs(hp[1] - sh[1]) if sh is not None else 0.25 * bh
        dx, dy = kn[0] - hp[0], kn[1] - hp[1]
        angle = math.degrees(math.atan2(abs(dx), max(1e-6, dy))) if dy > 0 else 90.0
        thighs.append((angle, dy > 0.5 * max(torso, 1.0), min(hp[2], kn[2])))
    if thighs:
        vertical = [c for a, long_, c in thighs if a < 35.0 and long_]
        horizontal = [c for a, _, c in thighs if a > 55.0]
        detail = {"thigh_deg": [round(a, 1) for a, _, _ in thighs]}
        if vertical and not horizontal:
            return MotionFeature(True, _cap(min(vertical)), "keypoints: hip-knee geometry", detail)
        if horizontal and not vertical:
            return MotionFeature(False, _cap(min(horizontal)), "keypoints: hip-knee geometry", detail)
        return MotionFeature(None, 0.0, "keypoints: hip-knee geometry (ambiguous)", detail)
    aspect = bh / bw
    if aspect >= 2.6:
        return MotionFeature(True, 0.35, "bbox aspect (no hip/knee keypoints)", {"aspect": round(aspect, 2)})
    if aspect <= 1.3:
        return MotionFeature(False, 0.3, "bbox aspect (no hip/knee keypoints)", {"aspect": round(aspect, 2)})
    return MotionFeature(None, 0.0, "bbox aspect (ambiguous)", {"aspect": round(aspect, 2)})


@dataclass
class ObjectRef:
    track_id: str
    bbox: BoxT
    article_class: str
    label: str
    conf: float


def _rect_dist(px: float, py: float, b: BoxT) -> float:
    dx = max(b[0] - px, 0.0, px - b[2])
    dy = max(b[1] - py, 0.0, py - b[3])
    return math.hypot(dx, dy)


def hand_object(pts: Pts | None, bbox: BoxT, objects: list[ObjectRef]) -> MotionFeature:
    wrists = [w for w in (_p(pts, "left_wrist"), _p(pts, "right_wrist")) if w is not None]
    if not wrists:
        return _unknown("keypoints: wrist-object distance (no wrist visible)")
    radius = max(20.0, 0.12 * (bbox[3] - bbox[1]))
    best: tuple[float, ObjectRef, float] | None = None
    for o in objects:
        for w in wrists:
            d = _rect_dist(w[0], w[1], o.bbox)
            if d <= radius and (best is None or d < best[0]):
                best = (d, o, w[2])
    if best is None:
        return MotionFeature(False, _cap(min(0.3, 0.5 * max(w[2] for w in wrists))), "keypoints: wrist-object distance")
    d, o, ws = best
    return MotionFeature(
        True, _cap(min(ws, o.conf)), "keypoints: wrist-object distance",
        {"object_track_id": o.track_id, "article_class": o.article_class, "label": o.label, "dist_px": round(d, 1)},
    )  # fmt: skip


def person_features(
    bbox: BoxT, pts: Pts | None, seat_polygon: np.ndarray | None, objects: list[ObjectRef]
) -> dict[str, MotionFeature]:
    return {
        "arm_raised": arm_raised(pts, bbox),
        "leaning_out": leaning_out(pts, seat_polygon),
        "standing": standing(pts, bbox),
        "hand_object": hand_object(pts, bbox, objects),
    }


def feature_flags(features: dict[str, MotionFeature]) -> list[str]:
    flags = []
    for name in ("arm_raised", "leaning_out", "standing"):
        f = features.get(name)
        if f is not None and f.value is True and f.conf >= FLAG_MIN_CONF:
            flags.append(name)
    ho = features.get("hand_object")
    if ho is not None and ho.value is True and ho.conf >= FLAG_MIN_CONF:
        flags.append("phone_in_hand" if ho.detail.get("article_class") == ArticleClass.PHONE.value else "object_in_hand")
    return flags


_FEATURE_POSTURE = (("standing", Posture.STANDING), ("leaning_out", Posture.LEANING_OUT), ("arm_raised", Posture.ARMS_RAISED))


def combine_posture(
    posture: Posture, conf: float, features: dict[str, MotionFeature]
) -> tuple[Posture, float, dict[str, Any]]:
    """Fold motion features into a rule-derived seat posture, in the fail-safe direction only.

    * A blocking posture from the rules is never weakened.
    * UPRIGHT + a blocking feature (standing > leaning_out > arm_raised) at conf >= 0.45 ->
      that posture (conf <= 0.6).
    * UPRIGHT + a blocking feature below 0.45 (weak, conflicting evidence) -> UNKNOWN, 0.0.
    * Unknown / False features change nothing (absence of evidence is never a PASS).
    """
    if posture != Posture.UPRIGHT:
        return posture, conf, {}
    for name, p in _FEATURE_POSTURE:
        f = features.get(name)
        if f is not None and f.value is True and f.conf >= POSTURE_FEATURE_MIN_CONF:
            return p, min(f.conf, FEATURE_CONF_CAP), {"posture_from_motion_feature": name}
    weak = [n for n, _ in _FEATURE_POSTURE if (f := features.get(n)) is not None and f.value is True]
    if weak:
        return Posture.UNKNOWN, 0.0, {"posture_conflict": f"weak {', '.join(weak)} evidence contradicts UPRIGHT"}
    return posture, conf, {}
