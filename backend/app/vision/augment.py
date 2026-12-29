"""Extra detector passes for small things the 416-px full-frame pass misses.

* **Tiled inference** (crowds): the processed frame is cut into ``cols`` overlapping
  vertical tiles and each tile is letterboxed to the detector input on its own, so
  people are seen at ~1.8x the resolution of the full-frame pass (2 tiles). Used when
  the scene is crowded (``PipelineSettings.tiled_inference``).
* **Wrist crops** (phone in hand): a square crop around each confirmed person's visible
  wrists is run through the same detector; YOLOX letterboxes it up to 416 px, so a phone
  that is ~10 px in the full frame becomes ~40-60 px. Only article classes are kept.

Both only ADD real model output (no threshold is lowered, nothing is synthesised); the optional
wrist-crop phone classifier (phone_classifier.py) can add a phone box, never remove one.
The merge keeps the higher-scoring box of duplicates, so they can add detections but
never remove a full-frame one: more persons / articles can only make the station
stricter (extra blur, extra UNKNOWN / HOLD), never clear anything.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np

from app.loose_articles.taxonomy import map_detector_label

from .detectors import Detection, Detector, nms_group
from .tracking import BoxT, iou_matrix


def _inter_over_min(a: BoxT, b: BoxT) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    amin = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / amin if amin > 0 else 0.0


def merge_detections(base: list[Detection], extra: list[Detection], iou: float = 0.5, contain: float = 0.7) -> list[Detection]:
    """``base`` plus every ``extra`` box that does not duplicate a kept box of the same NMS
    group (IoU >= ``iou`` or one box >= ``contain`` inside the other, e.g. a person cut at a
    tile edge). A duplicate with a higher score replaces the base box's score only."""
    out = list(base)
    for d in sorted(extra, key=lambda x: -x.confidence):
        g = nms_group(d.label)
        dup = None
        for i, k in enumerate(out):
            if nms_group(k.label) != g:
                continue
            ov = float(iou_matrix(np.array([d.bbox], np.float32), np.array([k.bbox], np.float32))[0, 0])
            if ov >= iou or _inter_over_min(d.bbox, k.bbox) >= contain:
                dup = i
                break
        if dup is None:
            out.append(d)
        elif d.confidence > out[dup].confidence:
            out[dup] = replace(out[dup], confidence=d.confidence)
    return out


def _shift(d: Detection, ox: float, oy: float, w: int, h: int) -> Detection:
    x1, y1, x2, y2 = d.bbox
    box = (min(max(x1 + ox, 0.0), w), min(max(y1 + oy, 0.0), h), min(max(x2 + ox, 0.0), w), min(max(y2 + oy, 0.0), h))
    return replace(d, bbox=box)


def tiled_detect(detector: Detector, frame: np.ndarray, cols: int = 2, overlap: float = 0.15) -> list[Detection]:
    """Detections from ``cols`` overlapping vertical tiles, in frame coordinates."""
    h, w = frame.shape[:2]
    cols = max(1, int(cols))
    tw = int(np.ceil(w / cols * (1 + overlap)))
    out: list[Detection] = []
    for c in range(cols):
        x0 = int(round(c * (w - tw) / max(1, cols - 1))) if cols > 1 else 0
        tile = frame[:, x0 : x0 + tw]
        out += [_shift(d, x0, 0, w, h) for d in detector.detect(np.ascontiguousarray(tile))]
    return out


def visible_wrists(pts: list[tuple[float, float, float]], kp_min: float = 0.5) -> list[tuple[float, float]]:
    """Where the wrists are that the pose model really saw (COCO-17 indices 9, 10): two, one or none."""
    return [(x, y) for x, y, s in (pts[9], pts[10]) if s >= kp_min]


def wrist_crop_regions(
    persons: list[tuple[str, BoxT, list[tuple[float, float, float]]]],
    frame_wh: tuple[int, int],
    scale: float = 0.45,
    min_side: float = 48.0,
) -> list[tuple[str, BoxT]]:
    """One square crop per person around their visible wrists."""
    fw, fh = frame_wh
    out = []
    for tid, bbox, pts in persons:
        wrists = visible_wrists(pts)
        if not wrists:
            continue
        xs, ys = [p[0] for p in wrists], [p[1] for p in wrists]
        side = max(min_side, scale * (bbox[3] - bbox[1]), (max(xs) - min(xs)) + 0.5 * min_side, (max(ys) - min(ys)) + 0.5 * min_side)
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        x1, y1 = max(0.0, cx - side / 2), max(0.0, cy - side / 2)
        x2, y2 = min(float(fw), cx + side / 2), min(float(fh), cy + side / 2)
        if x2 - x1 >= 16 and y2 - y1 >= 16:
            out.append((tid, (x1, y1, x2, y2)))
    return out


_AUTO = object()
log = logging.getLogger(__name__)

#: COCO label used for a phone-classifier positive (maps to the PHONE article class); ``class_id`` -1
#: marks it as not coming from the detector.
PHONE_CLASSIFIER_LABEL = "cell phone"


def _own_score(phone_classifier, crop: np.ndarray) -> float | None:
    """The classifier's own P(phone) for this crop, or None. It costs one more look (about 1 ms)."""
    try:
        p = float(phone_classifier.phone_probability(crop))
    except Exception:  # only for display: never worth more than "no score"
        return None
    return p if 0.0 <= p <= 1.0 else None  # also None for NaN, "could not judge"


def detect_articles_in_crops(
    detector: Detector, frame: np.ndarray, regions: list[tuple[str, BoxT]], phone_classifier=_AUTO,
    unread: set[str] | None = None, scores: dict[str, float] | None = None,
) -> list[Detection]:
    """Article-class detections (no persons) inside the crops, in frame coordinates.

    If the optional phone classifier (``models/phone_classifier.onnx``, see phone_classifier.py) is
    present and the detector found no phone in a crop, a classifier positive ADDS one phone detection
    covering the crop (confidence capped at 0.6 unless the classifier passed its gate). It never
    removes or lowers a detector box: strictness-only. ``phone_classifier=None`` disables it.

    "The classifier could not judge this crop" is not "no phone": the ids of those regions are added
    to ``unread``, so the caller can block on them.

    ``scores`` receives the classifier's own score for each region it judged. FOR DISPLAY ONLY: a score below the
    classifier's limit adds no detection, but the bench screen may then not say a plain "No phone detected". It is
    asked for its score also where the detector found a phone: that box counts only from its second picture on, and
    without the score the screen said "No phone detected" in the very picture in which the detector saw one.
    """
    if phone_classifier is _AUTO:
        from .phone_classifier import get_phone_classifier

        phone_classifier = get_phone_classifier()
    h, w = frame.shape[:2]
    out: list[Detection] = []
    for rid, (x1, y1, x2, y2) in regions:
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))
        crop = np.ascontiguousarray(frame[iy1:iy2, ix1:ix2])
        if crop.size == 0:
            continue
        found_phone = False
        for d in detector.detect(crop):
            if d.label == "person" or map_detector_label(d.label, d.confidence)[0] is None:
                continue
            found_phone |= d.label == PHONE_CLASSIFIER_LABEL
            out.append(_shift(d, ix1, iy1, w, h))
        if phone_classifier is None:
            continue
        conf, failed = None, False
        if not found_phone:
            try:
                conf = phone_classifier.evidence(crop)
                failed = conf is None and getattr(phone_classifier, "read_error", None) is not None
            except Exception as e:  # keep what the detector found in this crop
                log.warning("phone classifier failed on a wrist crop: %s", e)
                failed = True
        if scores is not None and not failed:
            if (raw := _own_score(phone_classifier, crop)) is not None:
                scores[rid] = raw
            else:
                failed = found_phone  # it was asked nothing else about this crop, so only this says that it cannot read it
        if failed and unread is not None:
            unread.add(rid)
        if conf is not None:
            box = (float(ix1), float(iy1), float(min(ix2, w)), float(min(iy2, h)))
            out.append(Detection(PHONE_CLASSIFIER_LABEL, -1, float(conf), box))
    return out
