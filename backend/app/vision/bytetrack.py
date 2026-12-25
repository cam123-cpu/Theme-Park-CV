"""ByteTrack-style multi-object tracker (own implementation, numpy + pure Python).

Follows the idea of ByteTrack (Zhang et al., 2022: "associate every detection box"),
written from scratch here; no third-party tracker code and no AGPL dependency.

* One constant-velocity Kalman filter per track, state ``[cx, cy, w, h, vx, vy, vw, vh]``,
  time step = the real frame interval in seconds, so velocities are in **px/s**.
* Two-stage association on Kalman-predicted boxes, solved with the Hungarian algorithm
  (pure Python, e-maxx formulation; scipy is not installed):
    1. high-confidence detections (>= ``high_thresh``) vs confirmed tracks (tracked + lost);
    2. low-confidence detections (``low_thresh`` .. ``high_thresh``) vs the confirmed tracks
       that were still tracked last frame (keeps a track alive through a confidence dip,
       e.g. partial occlusion); boxes below ``birth_thresh`` never revive lost tracks;
       2b. low boxes >= ``birth_thresh`` vs lost confirmed tracks (a box allowed to start a
       track may continue a lost one instead of spawning a duplicate next to it);
    3. remaining detections >= ``birth_thresh`` vs tentative tracks.
* Track birth / death with hysteresis: a new track is *tentative* until ``min_hits``
  matches; a tentative track that misses more than ``tentative_max_misses`` frames is
  dropped; a confirmed track that misses becomes *lost* (kept, predicted forward with a
  damped velocity) and is removed after ``max_age`` consecutive misses. Lost tracks can be
  re-acquired by IoU with the prediction or, as a fallback, by centre distance.
* Matching is label-aware, exactly like ``IouTracker``: a track only continues detections
  with the same ``label``; ``vote_label`` feeds the confidence-weighted raw-label vote.
* Ids are ``f"{prefix}{n}"`` (``"P-12"``, ``"O-7"``), counted from 1 per tracker
  instance and reset with ``reset()``. They are session-ephemeral tracker ids: nothing
  about appearance is stored, there is no re-identification across gaps longer than
  ``max_age`` and nothing is matched across runs.

``Track.bbox`` stays the last *detector* box (real model output); the filtered /
predicted box is ``Track.predicted_bbox``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .tracking import BoxT, Track, TrackInput, iou_matrix

TRACKER_NAME = "bytetrack-lite/1"
_BIG = 1e6


def hungarian(cost: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Minimum-cost assignment for an n x m matrix (any shape). Returns (row, col) pairs.

    Every row (or every column, whichever is fewer) is assigned; callers drop pairs
    whose cost marks them invalid."""
    n = len(cost)
    if n == 0:
        return []
    m = len(cost[0])
    if m == 0:
        return []
    if n > m:  # the algorithm below needs rows <= cols
        t = [[cost[i][j] for i in range(n)] for j in range(m)]
        return [(i, j) for j, i in hungarian(t)]
    inf = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row = cost[i0 - 1]
            ui0 = u[i0]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row[j - 1] - ui0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j] != 0]


class KalmanBoxFilter:
    """Constant-velocity Kalman filter on (cx, cy, w, h); noise scales with box height."""

    #: measurement noise std as a fraction of box height
    STD_MEAS = 0.05
    #: process noise std per sqrt(0.1 s): position, velocity (fraction of height, per second)
    STD_POS = 0.03
    STD_VEL = 0.35

    def __init__(self, bbox: BoxT) -> None:
        z = self.to_z(bbox)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = z
        h = max(z[3], 1.0)
        std = np.array([0.1 * h, 0.1 * h, 0.1 * h, 0.1 * h, 1.0 * h, 1.0 * h, 0.2 * h, 0.2 * h])
        self.P = np.diag(std**2)
        self._H = np.zeros((4, 8))
        self._H[:, :4] = np.eye(4)

    @staticmethod
    def to_z(b: BoxT) -> np.ndarray:
        x1, y1, x2, y2 = (float(v) for v in b)
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2, max(1.0, x2 - x1), max(1.0, y2 - y1)])

    def predict(self, dt: float, damping: float = 1.0) -> None:
        dt = float(min(max(dt, 1e-3), 2.0))
        F = np.eye(8)
        F[:4, 4:] = np.eye(4) * dt
        if damping != 1.0:
            F[4:, 4:] *= damping
        h = max(self.x[3], 1.0)
        k = dt / 0.1
        q = np.array([self.STD_POS * h] * 4 + [self.STD_VEL * h] * 2 + [0.1 * self.STD_VEL * h] * 2) ** 2 * k
        self.x = F @ self.x
        self.x[2] = max(self.x[2], 1.0)
        self.x[3] = max(self.x[3], 1.0)
        self.P = F @ self.P @ F.T + np.diag(q)

    def update(self, bbox: BoxT) -> None:
        z = self.to_z(bbox)
        h = max(z[3], 1.0)
        R = np.diag(np.full(4, (self.STD_MEAS * h) ** 2))
        Hm = self._H
        S = Hm @ self.P @ Hm.T + R
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - Hm @ self.x)
        self.P = (np.eye(8) - K @ Hm) @ self.P

    @property
    def bbox(self) -> BoxT:
        cx, cy, w, h = (float(v) for v in self.x[:4])
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[4]), float(self.x[5])


@dataclass
class KTrack(Track):
    """``Track`` plus Kalman state (still a ``Track`` for the rest of the pipeline)."""

    kf: KalmanBoxFilter | None = None
    first_t: float = 0.0
    last_t: float = 0.0
    history: list[tuple[float, float, float]] = field(default_factory=list)  # (t, cx, cy) of matched boxes

    @property
    def predicted_bbox(self) -> BoxT:
        return self.kf.bbox if self.kf is not None else self.bbox

    @property
    def velocity(self) -> tuple[float, float]:
        if self.kf is None:
            return (0.0, 0.0)
        vx, vy = self.kf.velocity
        if not (math.isfinite(vx) and math.isfinite(vy)):
            return (0.0, 0.0)
        return (vx, vy)

    @property
    def state(self) -> str:
        if not self.confirmed:
            return "tentative"
        return "tracked" if self.time_since_update == 0 else "lost"


class ByteTracker:
    """Drop-in for ``IouTracker`` (same ``update`` / ``live`` / ``visible`` / ``reset``)."""

    name = TRACKER_NAME

    def __init__(
        self,
        prefix: str = "T-",
        *,
        high_thresh: float = 0.5,
        low_thresh: float = 0.1,
        birth_thresh: float = 0.3,
        match_iou: float = 0.2,
        low_match_iou: float = 0.4,
        tentative_iou: float = 0.3,
        min_hits: int = 2,
        max_age: int = 10,
        tentative_max_misses: int = 2,
        lost_velocity_damping: float = 0.85,
        lost_center_gate: float = 0.6,
        default_dt: float = 0.1,
    ) -> None:
        self.prefix = prefix
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.birth_thresh = birth_thresh
        self.match_iou = match_iou
        self.low_match_iou = low_match_iou
        self.tentative_iou = tentative_iou
        self.min_hits = min_hits
        self.max_age = max_age
        self.tentative_max_misses = tentative_max_misses
        self.lost_velocity_damping = lost_velocity_damping
        self.lost_center_gate = lost_center_gate
        self.default_dt = default_dt
        self._next_id = 1
        self._last_t: float | None = None
        self.tracks: list[KTrack] = []

    def reset(self, *, restart_ids: bool = True) -> None:
        """``restart_ids=False`` when something outside still remembers the old ids."""
        if restart_ids:
            self._next_id = 1
        self._last_t = None
        self.tracks = []

    # ------------------------------------------------------------------ association
    def _cost(self, trks: list[KTrack], dets: list[TrackInput], iou_min: float, allow_center: bool) -> list[list[float]]:
        if not trks or not dets:
            return []
        pb = np.array([t.predicted_bbox for t in trks], dtype=np.float32).reshape(-1, 4)
        db = np.array([d.bbox for d in dets], dtype=np.float32).reshape(-1, 4)
        ious = iou_matrix(pb, db)
        pc = np.stack([(pb[:, 0] + pb[:, 2]) / 2, (pb[:, 1] + pb[:, 3]) / 2], 1)
        dc = np.stack([(db[:, 0] + db[:, 2]) / 2, (db[:, 1] + db[:, 3]) / 2], 1)
        psize = np.sqrt(np.maximum(1.0, (pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1])))
        dsize = np.sqrt(np.maximum(1.0, (db[:, 2] - db[:, 0]) * (db[:, 3] - db[:, 1])))
        dist = np.linalg.norm(pc[:, None, :] - dc[None, :, :], axis=2) / psize[:, None]
        ratio = dsize[None, :] / psize[:, None]
        cost: list[list[float]] = []
        for i, t in enumerate(trks):
            row = []
            for j, d in enumerate(dets):
                iou = float(ious[i, j])
                ok = t.label == d.label and (
                    iou >= iou_min
                    or (allow_center and t.time_since_update > 1 and dist[i, j] < self.lost_center_gate and 0.5 < ratio[i, j] < 2.0)
                )
                row.append((1.0 - iou) + 0.3 * min(float(dist[i, j]), 2.0) if ok else _BIG)
            cost.append(row)
        return cost

    def _match(
        self, trks: list[KTrack], dets: list[TrackInput], iou_min: float, allow_center: bool = False
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        cost = self._cost(trks, dets, iou_min, allow_center)
        pairs = [(i, j) for i, j in hungarian(cost) if cost[i][j] < _BIG] if cost else []
        mt = {i for i, _ in pairs}
        md = {j for _, j in pairs}
        return pairs, [i for i in range(len(trks)) if i not in mt], [j for j in range(len(dets)) if j not in md]

    def _apply(self, t: KTrack, d: TrackInput, now: float) -> None:
        t.bbox = tuple(float(v) for v in d.bbox)  # type: ignore[assignment]
        if t.kf is not None:
            t.kf.update(t.bbox)
        t.confidence = float(d.confidence)
        t.extra = dict(d.extra)
        t.vote(d.vote_label, d.confidence)
        t.hits += 1
        t.time_since_update = 0
        t.last_t = now
        cx, cy = (t.bbox[0] + t.bbox[2]) / 2, (t.bbox[1] + t.bbox[3]) / 2
        t.history.append((now, cx, cy))
        del t.history[:-64]
        if t.hits >= self.min_hits:
            t.confirmed = True

    # ------------------------------------------------------------------ update
    def update(self, detections: list[TrackInput], t: float | None = None) -> list[Track]:
        """Advance one frame (``t`` = frame time in seconds; velocities are px/s of it).
        Returns every live track (``confirmed`` and ``time_since_update == 0`` = seen now)."""
        if t is None:
            now = (self._last_t + self.default_dt) if self._last_t is not None else 0.0
            dt = self.default_dt
        else:
            now = float(t)
            dt = now - self._last_t if self._last_t is not None else self.default_dt
            if not math.isfinite(dt) or dt <= 0 or dt > 5.0:
                dt = self.default_dt
        self._last_t = now

        for trk in self.tracks:
            trk.age += 1
            damping = self.lost_velocity_damping if trk.time_since_update > 0 else 1.0
            trk.time_since_update += 1
            if trk.kf is not None:
                trk.kf.predict(dt, damping)

        high = [d for d in detections if d.confidence >= self.high_thresh]
        low = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        confirmed = [x for x in self.tracks if x.confirmed]
        tentative = [x for x in self.tracks if not x.confirmed]

        # Stage 1: high boxes vs confirmed (tracked + lost).
        p1, un_c, un_h = self._match(confirmed, high, self.match_iou, allow_center=True)
        for i, j in p1:
            self._apply(confirmed[i], high[j], now)
        # Stage 2: low boxes vs confirmed tracks that were tracked in the previous frame.
        rem = [confirmed[i] for i in un_c if confirmed[i].time_since_update == 1]
        p2, _, un_l = self._match(rem, low, self.low_match_iou)
        for i, j in p2:
            self._apply(rem[i], low[j], now)
        # Stage 2b: a low box strong enough to start a track (>= birth_thresh) may also continue
        # a LOST confirmed track instead of spawning a duplicate next to it.
        lost = [x for x in confirmed if x.time_since_update > 1]
        mid = [low[j] for j in un_l if low[j].confidence >= self.birth_thresh]
        p2b, _, un_mid = self._match(lost, mid, self.match_iou, allow_center=True)
        for i, j in p2b:
            self._apply(lost[i], mid[j], now)
        # Stage 3: leftover boxes that could start a track vs tentative tracks.
        left = [high[j] for j in un_h] + [mid[j] for j in un_mid]
        p3, _, un_left = self._match(tentative, left, self.tentative_iou)
        for i, j in p3:
            self._apply(tentative[i], left[j], now)
        # Births.
        for j in un_left:
            d = left[j]
            if d.confidence < self.birth_thresh:
                continue
            trk = KTrack(
                track_id=f"{self.prefix}{self._next_id}",
                bbox=tuple(float(v) for v in d.bbox),  # type: ignore[arg-type]
                label=d.label,
                confidence=float(d.confidence),
                extra=dict(d.extra),
                kf=KalmanBoxFilter(d.bbox),
                first_t=now,
                last_t=now,
            )
            trk.history.append((now, (trk.bbox[0] + trk.bbox[2]) / 2, (trk.bbox[1] + trk.bbox[3]) / 2))
            trk.vote(d.vote_label, d.confidence)
            trk.confirmed = trk.hits >= self.min_hits
            self._next_id += 1
            self.tracks.append(trk)

        # Deaths (hysteresis: tentative tracks die fast, confirmed ones are kept as "lost").
        self.tracks = [
            x
            for x in self.tracks
            if x.time_since_update <= (self.max_age if x.confirmed else self.tentative_max_misses)
        ]
        return list(self.tracks)

    def live(self) -> list[KTrack]:
        return list(self.tracks)

    def visible(self, confirmed_only: bool = True) -> list[KTrack]:
        return [x for x in self.tracks if x.time_since_update == 0 and (x.confirmed or not confirmed_only)]
