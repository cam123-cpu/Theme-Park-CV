"""Greedy IoU tracker (numpy only).

Station cameras are static, so frame-to-frame IoU matching is adequate for a demo
(DECISIONS #5). Tracks get stable string ids ("p1", "o3"); a track becomes
*confirmed* after ``min_hits`` matched frames and is dropped after ``max_age``
consecutive frames without a match. Matching is label-aware: tracks only continue
detections with the same ``label``. The video pipeline passes the *mapped*
ArticleClass as the label for articles (so a detector flickering between "cup"
and "bottle" on one object keeps one BOTTLE track and can confirm), and the raw
detector label as ``vote_label``; ``Track.voted_label`` is the confidence-weighted
majority raw label over the track's life.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BoxT = tuple[float, float, float, float]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between boxes a [N,4] and b [M,4] (x1,y1,x2,y2)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = a.astype(np.float32)[:, None, :]
    b = b.astype(np.float32)[None, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


@dataclass
class Track:
    track_id: str
    bbox: BoxT
    label: str
    confidence: float
    hits: int = 1
    age: int = 1  # frames since creation
    time_since_update: int = 0
    confirmed: bool = False
    extra: dict = field(default_factory=dict)
    votes: dict[str, float] = field(default_factory=dict)

    def vote(self, label: str | None, weight: float) -> None:
        if label:
            self.votes[label] = self.votes.get(label, 0.0) + max(0.0, float(weight))

    @property
    def voted_label(self) -> str:
        """Confidence-weighted majority of the raw labels seen on this track (ties: first seen)."""
        if not self.votes:
            return self.label
        return max(self.votes.items(), key=lambda kv: kv[1])[0]


@dataclass
class TrackInput:
    bbox: BoxT
    confidence: float
    label: str
    extra: dict = field(default_factory=dict)
    vote_label: str | None = None


class IouTracker:
    def __init__(self, prefix: str = "t", iou_threshold: float = 0.3, max_age: int = 5, min_hits: int = 2) -> None:
        self.prefix = prefix
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self._next_id = 1
        self.tracks: list[Track] = []

    def reset(self) -> None:
        self._next_id = 1
        self.tracks = []

    def update(self, detections: list[TrackInput]) -> list[Track]:
        """Advance one frame. Returns every live track (check ``confirmed`` and
        ``time_since_update == 0`` to get tracks seen in this frame)."""
        for t in self.tracks:
            t.age += 1
            t.time_since_update += 1

        det_boxes = np.array([d.bbox for d in detections], dtype=np.float32).reshape(-1, 4)
        trk_boxes = np.array([t.bbox for t in self.tracks], dtype=np.float32).reshape(-1, 4)
        ious = iou_matrix(trk_boxes, det_boxes)
        pairs = [
            (float(ious[i, j]), i, j)
            for i in range(len(self.tracks))
            for j in range(len(detections))
            if ious[i, j] >= self.iou_threshold and self.tracks[i].label == detections[j].label
        ]
        pairs.sort(key=lambda p: -p[0])
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for _, i, j in pairs:
            if i in matched_t or j in matched_d:
                continue
            matched_t.add(i)
            matched_d.add(j)
            t, d = self.tracks[i], detections[j]
            t.bbox = tuple(float(v) for v in d.bbox)  # type: ignore[assignment]
            t.confidence = float(d.confidence)
            t.extra = dict(d.extra)
            t.vote(d.vote_label, d.confidence)
            t.hits += 1
            t.time_since_update = 0
            if t.hits >= self.min_hits:
                t.confirmed = True

        for j, d in enumerate(detections):
            if j in matched_d:
                continue
            t = Track(
                track_id=f"{self.prefix}{self._next_id}",
                bbox=tuple(float(v) for v in d.bbox),  # type: ignore[arg-type]
                label=d.label,
                confidence=float(d.confidence),
                extra=dict(d.extra),
            )
            t.vote(d.vote_label, d.confidence)
            t.confirmed = t.hits >= self.min_hits
            self._next_id += 1
            self.tracks.append(t)

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return list(self.tracks)

    def live(self) -> list[Track]:
        """Every live track, including ones not matched this frame (up to ``max_age``)."""
        return list(self.tracks)

    def visible(self, confirmed_only: bool = True) -> list[Track]:
        """Tracks matched in the latest update (optionally only confirmed ones)."""
        return [t for t in self.tracks if t.time_since_update == 0 and (t.confirmed or not confirmed_only)]
