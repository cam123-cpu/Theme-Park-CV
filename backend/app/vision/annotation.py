"""Annotated evidence frames (JPEG) for video mode.

Privacy first: faces are obscured *before* any overlay is drawn. This is face
*detection/obscuring only*; there is no recognition or identity of any kind.
Blur sources, in order: OpenCV Haar cascade if this OpenCV build ships one
(``cv2.CascadeClassifier`` + ``cv2.data`` - absent from opencv-python-headless
5.x), pose head keypoints (nose/eyes/ears), and a conservative head region at
the top of every person box as the always-on fallback.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.domain.models import Keypoint

from .calibration import CameraCalibration

BoxT = tuple[float, float, float, float]

COLORS = {
    "OCCUPIED": (60, 180, 75),
    "EMPTY": (200, 200, 200),
    "UNKNOWN": (0, 165, 255),
    "person": (255, 160, 40),
    "object": (40, 40, 230),
    "zone": (180, 120, 200),
    "RESTRICTED": (0, 0, 220),
}
HEAD_KPS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "mouth_left", "mouth_right")


@dataclass
class AnnotationBox:
    bbox: BoxT  # frame pixels
    label: str
    confidence: float
    track_id: str | None = None
    kind: str = "object"  # "person" | "object"
    keypoints: list[Keypoint] = field(default_factory=list)  # frame pixels
    note: str = ""


_cascade = None
_cascade_checked = False


def _haar_cascade():
    """Return a Haar face cascade if this OpenCV build provides one, else None."""
    global _cascade, _cascade_checked
    if _cascade_checked:
        return _cascade
    _cascade_checked = True
    try:
        data_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if data_dir and hasattr(cv2, "CascadeClassifier"):
            path = os.path.join(data_dir, "haarcascade_frontalface_default.xml")
            if os.path.isfile(path):
                c = cv2.CascadeClassifier(path)
                if not c.empty():
                    _cascade = c
    except Exception:  # pragma: no cover
        _cascade = None
    return _cascade


def face_blur_backend() -> str:
    return "haar+head-region" if _haar_cascade() is not None else "head-region"


def head_region(box: AnnotationBox) -> BoxT:
    """Region to obscure for one person: from head keypoints if present, else top of bbox."""
    x1, y1, x2, y2 = box.bbox
    pts = [(k.x, k.y) for k in box.keypoints if k.name in HEAD_KPS and k.confidence >= 0.3]
    if len(pts) >= 2:
        arr = np.array(pts)
        cx, cy = arr.mean(axis=0)
        span = max(float(np.ptp(arr[:, 0])), float(np.ptp(arr[:, 1])), 0.12 * (x2 - x1), 12.0)
        half = 1.2 * span
        return (cx - half, cy - 1.3 * half, cx + half, cy + half)
    w, h = x2 - x1, y2 - y1
    # Seated or standing, the head sits in the top ~30% of the person box.
    return (x1 - 0.05 * w, y1 - 0.05 * h, x2 + 0.05 * w, y1 + 0.32 * h)


def _obscure(img: np.ndarray, region: BoxT) -> None:
    h, w = img.shape[:2]
    x1, y1 = int(max(0, region[0])), int(max(0, region[1]))
    x2, y2 = int(min(w, region[2])), int(min(h, region[3]))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    # Pixelate then blur: harder to reverse than a light gaussian.
    small = cv2.resize(roi, (max(1, (x2 - x1) // 12), max(1, (y2 - y1) // 12)), interpolation=cv2.INTER_AREA)
    pix = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    k = max(3, ((min(x2 - x1, y2 - y1) // 4) | 1))
    img[y1:y2, x1:x2] = cv2.GaussianBlur(pix, (k, k), 0)


def blur_faces(frame_bgr: np.ndarray, persons: list[AnnotationBox]) -> np.ndarray:
    """Return a copy with face/head regions obscured."""
    out = frame_bgr.copy()
    cascade = _haar_cascade()
    if cascade is not None:
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        for x, y, w, h in cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(20, 20)):
            _obscure(out, (x - 0.1 * w, y - 0.15 * h, x + 1.1 * w, y + 1.1 * h))
    for p in persons:
        _obscure(out, head_region(p))
    return out


def _put(img, text, org, color=(255, 255, 255), scale=0.5, thick=1, bg=(0, 0, 0)):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + base), bg, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def render_annotated(
    frame_bgr: np.ndarray,
    calibration: CameraCalibration | None,
    boxes: list[AnnotationBox],
    seat_states: dict[str, str] | None = None,
    hud_lines: list[str] | None = None,
    face_blur: bool = True,
) -> np.ndarray:
    persons = [b for b in boxes if b.kind == "person"]
    img = blur_faces(frame_bgr, persons) if face_blur else frame_bgr.copy()
    seat_states = seat_states or {}

    if calibration is not None:
        overlay = img.copy()
        for sid, poly in calibration.seat_polygons.items():
            state = seat_states.get(sid, "UNKNOWN")
            cv2.fillPoly(overlay, [poly.round().astype(np.int32)], COLORS.get(state, COLORS["UNKNOWN"]))
        img = cv2.addWeighted(overlay, 0.18, img, 0.82, 0)
        for z in calibration.zones:
            color = COLORS["RESTRICTED"] if z.zone_type.value == "RESTRICTED" else COLORS["zone"]
            cv2.polylines(img, [z.polygon.round().astype(np.int32)], True, color, 1, cv2.LINE_AA)
            _put(img, z.name, (z.polygon[:, 0].min() + 3, z.polygon[:, 1].min() + 16), color, 0.4)
        for gid, poly in calibration.gate_polygons.items():
            cv2.polylines(img, [poly.round().astype(np.int32)], True, (0, 200, 255), 1)
            _put(img, gid, (poly[:, 0].min(), poly[:, 1].min()), (0, 200, 255), 0.4)
        for sid, poly in calibration.seat_polygons.items():
            state = seat_states.get(sid, "UNKNOWN")
            color = COLORS.get(state, COLORS["UNKNOWN"])
            cv2.polylines(img, [poly.round().astype(np.int32)], True, color, 2, cv2.LINE_AA)
            _put(img, f"{sid} {state}", (poly[:, 0].min() + 3, poly[:, 1].min() + 18), color, 0.45)

    for b in boxes:
        color = COLORS["person"] if b.kind == "person" else COLORS["object"]
        x1, y1, x2, y2 = (int(round(v)) for v in b.bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        tid = f"{b.track_id} " if b.track_id else ""
        _put(img, f"{tid}{b.label} {b.confidence:.2f}{(' ' + b.note) if b.note else ''}", (x1, max(14, y1)), (255, 255, 255), 0.45, bg=color)
        for k in b.keypoints:
            if k.confidence >= 0.5 and k.name not in HEAD_KPS:
                cv2.circle(img, (int(k.x), int(k.y)), 3, (0, 255, 255), -1)

    h, w = img.shape[:2]
    for i, line in enumerate(hud_lines or []):
        _put(img, line, (8, 20 + 20 * i), (255, 255, 255), 0.5)
    _put(img, "MODEL INFERENCE - decision support only", (8, h - 10), (0, 255, 255), 0.5)
    if face_blur:
        _put(img, f"faces obscured ({face_blur_backend()})", (w - 250, h - 10), (200, 200, 200), 0.4)
    return img


def encode_jpeg(img: np.ndarray, quality: int = 75) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:  # pragma: no cover
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def annotate_jpeg(frame_bgr: np.ndarray, calibration: CameraCalibration | None, boxes: list[AnnotationBox], **kw) -> bytes:
    quality = kw.pop("quality", 75)
    return encode_jpeg(render_annotated(frame_bgr, calibration, boxes, **kw), quality)
