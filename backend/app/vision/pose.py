"""Pose estimation and rider-posture heuristics.

* ``MediaPipePose`` — MediaPipe Pose Landmarker lite (Apache-2.0), optional. Runs on
  a padded crop around each seated rider and returns 33 keypoints in frame pixels.
* ``BBoxHeuristicPose`` — fallback that returns no keypoints. Posture is then
  inferred from bbox geometry only, labelled ``posture_method="bbox-heuristic"``
  and capped at confidence 0.6, which is below ``confidence.pass_min_conf``, so
  the domain treats it as UNKNOWN rather than as a verified posture.

The posture rules are geometric heuristics on top of keypoints/boxes, not a
trained posture classifier, and they have NOT been evaluated on labelled data.
Therefore EVERY rule-derived posture confidence (keypoint mode included) is capped
at ``RULES_CONF_CAP`` = 0.6, below ``confidence.pass_min_conf`` (0.8): an UPRIGHT
from these rules can never by itself make a posture check PASS. Keypoint-mode
detail is labelled ``posture_method="mediapipe-keypoints+rules (unevaluated)"``.
Raise the cap only after the rules are evaluated (docs/EVALUATION.md).

MediaPipe runs with ``num_poses=1`` on a crop, so it can lock onto a neighbour.
The crop padding is small (5 %) and the keypoints are only used if their hip
midpoint (or shoulder midpoint when hips are not visible) lies horizontally within
the seat polygon; otherwise the posture is UNKNOWN. Thresholds: docs/CV_PIPELINE.md.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from app.domain.models import Keypoint, Posture

from .calibration import BoxT, box_area, box_polygon_intersection, point_in_polygon, polygon_bounds
from .model_table import BY_FILENAME, ModelSpec, allow_unverified, verify_bytes, verify_cached
from .paths import DOWNLOAD_COMMAND, models_dir

log = logging.getLogger(__name__)

MEDIAPIPE_LANDMARKS: tuple[str, ...] = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky",
    "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
)  # fmt: skip

POSE_MODEL_FILE = "pose_landmarker_lite.task"
HEURISTIC_CONF_CAP = 0.6
#: Cap for ALL rule-derived posture confidences (keypoints or bbox) until the rules are evaluated.
RULES_CONF_CAP = 0.6
KEYPOINT_METHOD_SUFFIX = "-keypoints+rules (unevaluated)"
KP_MIN_CONF = 0.5

UPPER_BODY = ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")


@runtime_checkable
class PoseEstimator(Protocol):
    name: str
    method: str  # "mediapipe" | "bbox-heuristic"
    available: bool

    def estimate(self, frame_bgr: np.ndarray, bbox: BoxT) -> list[Keypoint]: ...


class BBoxHeuristicPose:
    """No pose model: returns no keypoints; posture comes from bbox geometry only."""

    name = "bbox-heuristic"
    method = "bbox-heuristic"
    available = False

    def __init__(self, reason: str = "pose model not loaded") -> None:
        self.error = reason

    def estimate(self, frame_bgr: np.ndarray, bbox: BoxT) -> list[Keypoint]:
        return []

    def close(self) -> None:
        pass


class MediaPipePose:
    name = "mediapipe-pose-landmarker-lite"
    method = "mediapipe"
    available = True
    error: str | None = None

    def __init__(self, model_path: str | Path, pad: float = 0.05, spec: ModelSpec | None = None) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision  # optional dependency

        self._mp = mp
        # Bytes, not the path: the bytes checked are the bytes loaded.
        model_bytes = Path(model_path).read_bytes()
        if spec is not None and (problem := verify_bytes(model_bytes, spec)) is not None:
            raise ValueError(f"the file changed after it was checked ({problem})")
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(opts)
        self.pad = pad

    def estimate(self, frame_bgr: np.ndarray, bbox: BoxT) -> list[Keypoint]:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        px, py = (x2 - x1) * self.pad, (y2 - y1) * self.pad
        cx1, cy1 = int(max(0, x1 - px)), int(max(0, y1 - py))
        cx2, cy2 = int(min(w, x2 + px)), int(min(h, y2 + py))
        if cx2 - cx1 < 16 or cy2 - cy1 < 16:
            return []
        crop = cv2.cvtColor(frame_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop))
        result = self._landmarker.detect(image)
        if not result.pose_landmarks:
            return []
        cw, ch = cx2 - cx1, cy2 - cy1
        kps = []
        for name, lm in zip(MEDIAPIPE_LANDMARKS, result.pose_landmarks[0], strict=False):
            vis = lm.visibility if lm.visibility is not None else 0.0
            kps.append(Keypoint(name=name, x=cx1 + lm.x * cw, y=cy1 + lm.y * ch, confidence=float(np.clip(vis, 0, 1))))
        return kps

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:  # pragma: no cover
            pass


def create_pose_estimator(directory: Path | None = None, enable: bool = True) -> PoseEstimator:
    if not enable:
        return BBoxHeuristicPose("pose disabled")
    path = (directory or models_dir()) / POSE_MODEL_FILE
    if not path.is_file():
        return BBoxHeuristicPose(f"{POSE_MODEL_FILE} not found in {path.parent} ({DOWNLOAD_COMMAND} --all)")
    problem = verify_cached(path, BY_FILENAME[POSE_MODEL_FILE])
    if problem is not None and not allow_unverified():
        return BBoxHeuristicPose(f"{POSE_MODEL_FILE} failed verification ({problem}); re-run download_models.py --all")
    try:
        return MediaPipePose(path, spec=BY_FILENAME[POSE_MODEL_FILE] if problem is None else None)
    except ImportError:
        return BBoxHeuristicPose("mediapipe is not installed")
    except Exception as e:
        log.warning("MediaPipe pose failed to load: %s", e)
        return BBoxHeuristicPose(f"mediapipe failed to load: {e}")


# --------------------------------------------------------------------------
# Posture heuristics
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PostureThresholds:
    lean_outside_frac: float = 0.35  # >35% of rider bbox (or upper-body keypoints) outside seat polygon
    standing_height_ratio: float = 1.5  # rider bbox height > 1.5x seat-region height
    standing_hip_frac: float = 0.3  # hips in top 30% of seat region (keypoint mode)
    slump_head_frac: float = 0.6  # nose below 60% of seat-region height (keypoint mode)
    slump_aspect: float = 0.8  # bbox h/w below this and top in lower part of seat (bbox mode)
    slump_top_frac: float = 0.45


def _kp(kps: list[Keypoint], name: str) -> Keypoint | None:
    for k in kps:
        if k.name == name and k.confidence >= KP_MIN_CONF:
            return k
    return None


def classify_posture(
    bbox: BoxT,
    seat_polygon: np.ndarray,
    keypoints: list[Keypoint] | None = None,
    method: str = "bbox-heuristic",
    t: PostureThresholds = PostureThresholds(),
) -> tuple[Posture, float, dict]:
    """Return (posture, confidence, detail) for a rider assigned to a seat.

    Precedence: STANDING > LEANING_OUT > SLUMPED > ARMS_RAISED > UPRIGHT.
    Keypoint rules are used when keypoints are present; otherwise bbox rules.
    All confidences are capped at RULES_CONF_CAP (rules unevaluated). Keypoints whose
    hip (or shoulder) midpoint is not horizontally within the seat polygon are treated
    as belonging to someone else: posture UNKNOWN, confidence 0.0.
    """
    kps = keypoints or []
    sx1, sy1, sx2, sy2 = polygon_bounds(seat_polygon)
    seat_h = max(1.0, sy2 - sy1)
    bh = bbox[3] - bbox[1]
    bw = max(1.0, bbox[2] - bbox[0])
    upper = [k for k in (_kp(kps, n) for n in UPPER_BODY) if k is not None]

    if kps and upper:
        detail: dict = {"posture_method": f"{method}{KEYPOINT_METHOD_SUFFIX}", "posture_rules_evaluated": False}
        base = float(np.clip(np.mean([k.confidence for k in upper]), 0.0, RULES_CONF_CAP))
        hips = [k for k in (_kp(kps, "left_hip"), _kp(kps, "right_hip")) if k is not None]
        nose = _kp(kps, "nose")
        shoulders = [k for k in (_kp(kps, "left_shoulder"), _kp(kps, "right_shoulder")) if k is not None]
        anchor_pts = hips or shoulders
        if not anchor_pts:
            detail["keypoints_rejected"] = "no hip or shoulder keypoint to anchor the pose to this seat"
            return Posture.UNKNOWN, 0.0, detail
        ax = float(np.mean([k.x for k in anchor_pts]))
        ay = float(np.clip(np.mean([k.y for k in anchor_pts]), sy1, sy2))  # standing rider: hips above seat
        if not point_in_polygon((ax, ay), seat_polygon):
            detail["keypoints_rejected"] = (
                f"{'hip' if hips else 'shoulder'} midpoint outside seat polygon (pose may belong to a neighbour)"
            )
            return Posture.UNKNOWN, 0.0, detail
        wrists = [k for k in (_kp(kps, "left_wrist"), _kp(kps, "right_wrist")) if k is not None]
        outside = sum(1 for k in upper if not point_in_polygon((k.x, k.y), seat_polygon)) / len(upper)
        detail["upper_body_outside_frac"] = round(outside, 3)
        if hips and bh > t.standing_height_ratio * seat_h * 0.8:
            hip_y = float(np.mean([k.y for k in hips]))
            if hip_y < sy1 + t.standing_hip_frac * seat_h:
                return Posture.STANDING, base, detail
        if outside > t.lean_outside_frac:
            return Posture.LEANING_OUT, base, detail
        if nose is not None:
            sh_y = float(np.mean([k.y for k in shoulders])) if shoulders else None
            if nose.y > sy1 + t.slump_head_frac * seat_h or (sh_y is not None and nose.y > sh_y):
                return Posture.SLUMPED, base, detail
            if wrists and min(k.y for k in wrists) < nose.y:
                return Posture.ARMS_RAISED, base, detail
        return Posture.UPRIGHT, base, detail

    # bbox-only fallback: honest about being a heuristic, capped below pass confidence.
    detail = {"posture_method": "bbox-heuristic"}
    area = box_area(bbox)
    out_frac = 1.0 - box_polygon_intersection(bbox, seat_polygon) / area if area > 0 else 0.0
    detail["bbox_outside_frac"] = round(float(out_frac), 3)
    cap = min(HEURISTIC_CONF_CAP, RULES_CONF_CAP)
    if bh > t.standing_height_ratio * seat_h:
        return Posture.STANDING, min(cap, 0.55), detail
    if out_frac > t.lean_outside_frac:
        return Posture.LEANING_OUT, min(cap, 0.5), detail
    if bh / bw < t.slump_aspect and bbox[1] > sy1 + t.slump_top_frac * seat_h:
        return Posture.SLUMPED, min(cap, 0.45), detail
    return Posture.UPRIGHT, min(cap, 0.5), detail
