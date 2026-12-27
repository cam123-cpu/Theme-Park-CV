"""Annotated evidence frames (JPEG) for video mode.

Privacy first: faces are obscured *before* any overlay is drawn. This is face
*detection/obscuring only*; there is no recognition or identity of any kind.
Blur sources, in order: OpenCV Haar cascade if this OpenCV build ships one
(``cv2.CascadeClassifier`` + ``cv2.data`` - absent from opencv-python-headless
5.x), pose head keypoints (nose/eyes/ears), and a conservative head region at
the top of every person box the caller passes (the pipeline passes every live
person track, including ones not re-detected this frame, plus raw person
detections down to a 0.1 score).

Residual limitation, stated on the frame itself: a person the detector never
found is NOT blurred. When no person detector is available at all the whole
frame is heavily pixelated instead (``full_frame_privacy``).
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
    "neutral": (240, 240, 240),
}
#: Full-frame privacy pixelation: the frame is reduced to this many pixels across.
FULL_FRAME_PIXELS_ACROSS = 24
FULL_FRAME_PRIVACY_TEXT = "PRIVACY: full-frame pixelation - no person detector"


def state_color(state: str) -> tuple[int, int, int]:
    """Colour for a seat label such as "OCCUPIED" or "UNKNOWN (no person detected 0.60)"."""
    return COLORS.get(state.split(" ", 1)[0], COLORS["UNKNOWN"])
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


def box_top(bbox: BoxT, close_up: bool = False) -> BoxT:
    """Where the head is in a person box. In a close-up the box holds little more than head and shoulders."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    # Seated or standing, the head sits in the top ~30% of the person box.
    depth = max(0.32 * h, min(h, 0.7 * w)) if close_up else 0.32 * h
    return (x1 - 0.05 * w, y1 - 0.05 * h, x2 + 0.05 * w, y1 + depth)


def head_region(box: AnnotationBox) -> BoxT:
    """Region to obscure for one person: from head keypoints if present, else top of bbox."""
    x1, _, x2, _ = box.bbox
    pts = [(k.x, k.y) for k in box.keypoints if k.name in HEAD_KPS and k.confidence >= 0.3]
    if len(pts) >= 2:
        arr = np.array(pts)
        cx, cy = arr.mean(axis=0)
        span = max(float(np.ptp(arr[:, 0])), float(np.ptp(arr[:, 1])), 0.12 * (x2 - x1), 12.0)
        half = 1.2 * span
        return (cx - half, cy - 1.3 * half, cx + half, cy + half)
    return box_top(box.bbox, close_up=True)  # nothing says where the face is: cover more


def _obscure(img: np.ndarray, region: BoxT) -> None:
    h, w = img.shape[:2]
    x1, y1 = int(max(0, region[0])), int(max(0, region[1]))
    x2, y2 = int(min(w, region[2])), int(min(h, region[3]))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    # Pixelate then blur: harder to reverse than a light gaussian. The blur runs on the 1/12
    # pixelated image (same information, ~144x cheaper than a large kernel at full size: a
    # 300-px head region took ~20 ms per region), then is upscaled back.
    sw, sh = max(1, (x2 - x1) // 12), max(1, (y2 - y1) // 12)
    small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
    ks = max(3, (min(sw, sh) // 4) | 1)
    small = cv2.GaussianBlur(small, (ks, ks), 0, borderType=cv2.BORDER_REPLICATE)
    pix = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    k = max(3, ((min(x2 - x1, y2 - y1) // 24) | 1))  # soften block edges only
    img[y1:y2, x1:x2] = cv2.GaussianBlur(pix, (k, k), 0)


def blur_faces_counted(frame_bgr: np.ndarray, persons: list[AnnotationBox]) -> tuple[np.ndarray, int]:
    """Return (copy with face/head regions obscured, number of regions obscured)."""
    out = frame_bgr.copy()
    n = 0
    cascade = _haar_cascade()
    if cascade is not None:
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        for x, y, w, h in cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(20, 20)):
            _obscure(out, (x - 0.1 * w, y - 0.15 * h, x + 1.1 * w, y + 1.1 * h))
            n += 1
    for p in persons:
        head = head_region(p)
        _obscure(out, head)
        if p.keypoints:
            # Keypoints can be wrong (neighbour, odd crop): always obscure the box-top head region as
            # well, and more of it when the points are not where a head normally is.
            middle = (head[1] + head[3]) / 2
            _obscure(out, box_top(p.bbox, close_up=middle > box_top(p.bbox)[3]))
        n += 1
    return out, n


def blur_faces(frame_bgr: np.ndarray, persons: list[AnnotationBox]) -> np.ndarray:
    """Return a copy with face/head regions obscured."""
    return blur_faces_counted(frame_bgr, persons)[0]


def pixelate_full_frame(frame_bgr: np.ndarray, pixels_across: int = FULL_FRAME_PIXELS_ACROSS) -> np.ndarray:
    """Heavy whole-frame pixelation (used when no person detector can say where people are)."""
    h, w = frame_bgr.shape[:2]
    sw = max(1, min(w, int(pixels_across)))
    sh = max(1, int(round(h * sw / max(1, w))))
    small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def apply_privacy(
    frame_bgr: np.ndarray, persons: list[AnnotationBox], face_blur: bool = True, full_frame_privacy: bool = False
) -> tuple[np.ndarray, str]:
    """The privacy step on its own: (new frame with faces obscured, description of what was done).

    Used for the annotated evidence frame and for the graphics-free frame served with
    ``annotate=0``, so both always get exactly the same blur."""
    if face_blur and full_frame_privacy:
        return pixelate_full_frame(frame_bgr), FULL_FRAME_PRIVACY_TEXT
    if face_blur:
        img, n = blur_faces_counted(frame_bgr, persons)
        return img, (
            f"{face_blur_backend()} blur: {n} region{'' if n == 1 else 's'} "
            "(detected persons only; undetected people are NOT blurred)"
        )
    return frame_bgr.copy(), ""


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
    blur_boxes: list[AnnotationBox] | None = None,
    full_frame_privacy: bool = False,
    privacy: tuple[np.ndarray, str] | None = None,
    seat_tags: dict[str, str] | None = None,
) -> np.ndarray:
    """Render the evidence frame.

    ``seat_tags``: what to write at each seat instead of its id and state (the bench demo's "Seat 1").
    Those seats get one neutral colour: green for "somebody sits here" would look like "safe" without the words.

    ``blur_boxes``: person regions to obscure (not drawn). If None, the person boxes in
    ``boxes`` are used. ``full_frame_privacy``: with face_blur on, pixelate the whole frame
    (no person detector, so no way to know where faces are). ``privacy``: an already
    privacy-filtered frame and its text from ``apply_privacy`` (used instead of filtering
    again; it is copied, never modified).
    """
    seat_states = seat_states or {}
    if privacy is not None:
        img, privacy_text = privacy[0].copy(), privacy[1]
    else:
        persons = blur_boxes if blur_boxes is not None else [b for b in boxes if b.kind == "person"]
        img, privacy_text = apply_privacy(frame_bgr, persons, face_blur, full_frame_privacy)

    if calibration is not None:
        overlay = img.copy()
        for sid, poly in calibration.seat_polygons.items():
            state = seat_states.get(sid, "UNKNOWN")
            cv2.fillPoly(overlay, [poly.round().astype(np.int32)], COLORS["neutral"] if seat_tags else state_color(state))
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
            color = COLORS["neutral"] if seat_tags else state_color(state)
            cv2.polylines(img, [poly.round().astype(np.int32)], True, color, 2, cv2.LINE_AA)
            _put(img, (seat_tags or {}).get(sid) or f"{sid} {state}", (poly[:, 0].min() + 3, poly[:, 1].min() + 18), color, 0.45)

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
    if privacy_text:
        (tw, _), _ = cv2.getTextSize(privacy_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        _put(img, privacy_text, (max(0, w - tw - 10), h - 30), (0, 255, 255) if full_frame_privacy else (220, 220, 220), 0.4)
    return img


def encode_jpeg(img: np.ndarray, quality: int = 75) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:  # pragma: no cover
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def annotate_jpeg(frame_bgr: np.ndarray, calibration: CameraCalibration | None, boxes: list[AnnotationBox], **kw) -> bytes:
    quality = kw.pop("quality", 75)
    return encode_jpeg(render_annotated(frame_bgr, calibration, boxes, **kw), quality)
