"""One-Euro filter (Casiez, Roussel & Vogel, CHI 2012) for keypoint smoothing.

Adaptive low-pass: heavy smoothing when a point is still (kills jitter), little
smoothing when it moves fast (little lag). Smoothing changes where a real keypoint
is drawn; it never creates a keypoint the model did not return.
"""

from __future__ import annotations

import math


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.03, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x: float | None = None
        self._dx = 0.0
        self._t: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x, self._dx, self._t = None, 0.0, None

    def __call__(self, x: float, t: float) -> float:
        if self._x is None or self._t is None:
            self._x, self._t, self._dx = float(x), float(t), 0.0
            return self._x
        dt = float(t) - self._t
        if not math.isfinite(dt) or dt <= 0:
            dt = 1e-3
        a_d = self._alpha(self.d_cutoff, dt)
        dx = (float(x) - self._x) / dt
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * float(x) + (1.0 - a) * self._x
        self._t = float(t)
        return self._x


class PointSmoother:
    """One-Euro filters for N 2-D points. Points below ``min_score`` are passed through
    unfiltered and do not update the filter; a gap longer than ``reset_after_s`` restarts it."""

    def __init__(self, n: int, min_score: float = 0.3, reset_after_s: float = 1.0, **kw: float) -> None:
        self.fx = [OneEuroFilter(**kw) for _ in range(n)]
        self.fy = [OneEuroFilter(**kw) for _ in range(n)]
        self.min_score = min_score
        self.reset_after_s = reset_after_s
        self._last_t: list[float | None] = [None] * n

    def __call__(self, pts: list[tuple[float, float, float]], t: float) -> list[tuple[float, float, float]]:
        out = []
        for i, (x, y, s) in enumerate(pts):
            if s < self.min_score:
                out.append((x, y, s))
                continue
            last = self._last_t[i]
            if last is not None and (t - last > self.reset_after_s or t < last):
                self.fx[i].reset()
                self.fy[i].reset()
            self._last_t[i] = t
            out.append((self.fx[i](x, t), self.fy[i](y, t), s))
        return out
