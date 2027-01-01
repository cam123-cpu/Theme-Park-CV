"""Counts how often the train passes a camera, and measures how much the ride shakes while it does.

Three boxes in the picture, as parts of its width and height (0 to 1):
  passing  a piece of track that only the train crosses
  shaking  a part of the ride that stays where it is, such as a support
  still    something that never moves, such as a building: how the camera itself shakes is measured there and taken off

It compares a ride with its own earlier passes. It cannot say why a ride shakes, or that a ride is safe. "As usual"
is never a reason to skip an inspection. Shake is in pixels: another camera position gives other numbers.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import cv2
import numpy as np

Box = tuple[float, float, float, float]  # x, y, width, height

LEARN_S = 1.0  # the empty track is learned in this time, so no train may pass then
CHANGED = 25  # a pixel this much darker or brighter than the empty track belongs to something else
ENTER, LEAVE = 0.20, 0.10  # part of the box that has changed: a train is there from the first, gone below the second
SHORTEST_S = 0.2  # shorter is a bird or a flicker
CLEAR_S = 0.5  # the track must be empty this long, or the gap between two cars would count as two trains
STUCK_S = 60.0  # longer is no pass: the light changed, or a train is parked there
MIN_DETAIL = 6.0  # a plain wall has nothing to measure a movement by
MIN_SIDE = 32  # pixels
MIN_SAMPLES = 10  # pictures during one pass
MAX_UNCLEAR = 0.2
# Measured on drawn pictures with camera noise (2027-01-01): below this a shake is lost in the noise.
SMALLEST_PX = 0.2
NORMAL_PASSES = 20
IN_A_ROW = 3


def crop(gray: np.ndarray, box: Box) -> np.ndarray:
    h, w = gray.shape
    x, y, bw, bh = box
    return gray[round(y * h) : round((y + bh) * h), round(x * w) : round((x + bw) * w)]


def box_problem(name: str, gray: np.ndarray, box: Box) -> str | None:
    """Why nothing can be measured in this box, or None."""
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > 1.0001 or y + h > 1.0001:
        return f"the box '{name}' does not fit in the picture"
    part = crop(gray, box)
    if min(part.shape) < MIN_SIDE:
        return f"the box '{name}' is too small: it needs {MIN_SIDE} by {MIN_SIDE} pixels"
    if name != "passing" and float(part.std()) < MIN_DETAIL:
        return f"the box '{name}' is too plain: choose a place with edges, such as bolts, bars or bricks"
    return None


class Offset:
    """How far a part of the picture has moved since the start, in pixels."""

    def __init__(self, box: Box) -> None:
        self.box = box
        self._ref: np.ndarray | None = None
        self._window: np.ndarray | None = None

    def learn(self, grays: list[np.ndarray]) -> None:
        self._ref = np.mean([crop(g, self.box) for g in grays], axis=0).astype(np.float32)
        h, w = self._ref.shape
        self._window = cv2.createHanningWindow((w, h), cv2.CV_32F)

    def __call__(self, gray: np.ndarray) -> tuple[float, float] | None:
        """None when the place is covered or has moved too far to be a shake."""
        assert self._ref is not None
        part = crop(gray, self.box).astype(np.float32)
        h, w = part.shape
        if float(part.std()) < MIN_DETAIL:
            return None
        (dx, dy), _ = cv2.phaseCorrelate(self._ref, part, self._window)
        if abs(dx) > w / 8 or abs(dy) > h / 8:
            return None
        # Somebody in front of it gives a movement too, a made-up one. Moved back, it must look like it did at the start.
        back = cv2.warpAffine(part, np.float32([[1, 0, -dx], [0, 1, -dy]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
        like = float(np.corrcoef(back.ravel(), self._ref.ravel())[0, 1])
        return (dx, dy) if like > 0.7 else None


@dataclass(frozen=True)
class Pass:
    number: int
    start: float  # seconds since the watch began
    seconds: float
    shake: float | None  # pixels, None when it could not be measured


class RideWatch:
    """Give it every picture with its time. It answers with a ``Pass`` when a train has gone by."""

    def __init__(self, passing: Box, shaking: Box | None = None, still: Box | None = None) -> None:
        self.passing = passing
        self._shaking = Offset(shaking) if shaking else None
        self._still = Offset(still) if still else None
        self.count = 0
        self.stuck = 0
        self._first: list[np.ndarray] = []
        self._t0: float | None = None
        self._empty: np.ndarray | None = None
        self._around: np.ndarray | None = None
        self._since: float | None = None  # a train is there since
        self._last_seen = 0.0
        self._moves: list[tuple[float, float] | None] = []

    def problem(self, gray: np.ndarray) -> str | None:
        boxes = {"passing": self.passing, "shaking": self._shaking and self._shaking.box, "still": self._still and self._still.box}
        return next((p for n, b in boxes.items() if b and (p := box_problem(n, gray, b))), None)

    def _learn_track(self, grays: list[np.ndarray]) -> None:
        self._empty = np.mean([crop(g, self.passing) for g in grays], axis=0).astype(np.float32)
        self._around = np.mean([self._rest(g) for g in grays], axis=0).astype(np.float32)

    def _rest(self, gray: np.ndarray) -> np.ndarray:
        """Every eighth pixel outside the passing box. The light is judged here: a train can fill the whole box."""
        outside = np.ones(gray.shape, bool)
        crop(outside, self.passing)[:] = False
        return gray[::8, ::8][outside[::8, ::8]].astype(np.float32)

    def _changed(self, gray: np.ndarray) -> float:
        diff = crop(gray, self.passing).astype(np.float32) - self._empty
        diff -= np.median(self._rest(gray) - self._around)  # a cloud makes everything darker at once: that is no train
        return float((np.abs(diff) > CHANGED).mean())

    def _move(self, gray: np.ndarray) -> tuple[float, float] | None:
        if self._shaking is None:
            return None
        ride, camera = self._shaking(gray), self._still(gray) if self._still else (0.0, 0.0)
        return None if ride is None or camera is None else (ride[0] - camera[0], ride[1] - camera[1])

    def add(self, gray: np.ndarray, t: float) -> Pass | None:
        if self._t0 is None:
            self._t0 = t
        if self._empty is None:
            self._first.append(gray)
            if t - self._t0 >= LEARN_S and len(self._first) >= 5:
                self._learn_track(self._first)
                for o in (self._shaking, self._still):
                    if o:
                        o.learn(self._first)
                self._first = []
            return None
        changed = self._changed(gray)
        if self._since is None:
            if changed < ENTER:
                if changed < LEAVE:  # the light changes slowly over a day
                    self._empty += 0.02 * (crop(gray, self.passing) - self._empty)
                    self._around += 0.02 * (self._rest(gray) - self._around)
                return None
            self._since, self._moves = t, []
        if changed >= LEAVE:
            self._last_seen = t
            self._moves.append(self._move(gray))
            if t - self._since > STUCK_S:
                self.stuck += 1
                self._since = None
                self._learn_track([gray])
            return None
        return self._finish() if t - self._last_seen >= CLEAR_S else None

    def _finish(self) -> Pass | None:
        start, seconds = self._since, self._last_seen - self._since
        self._since = None
        if seconds < SHORTEST_S:
            return None
        self.count += 1
        return Pass(self.count, start - self._t0, seconds, self._shake())

    def end(self) -> Pass | None:
        """The clip is over while the train is still there: it did pass the front of the box."""
        return self._finish() if self._since is not None else None

    def _shake(self) -> float | None:
        known = np.array([m for m in self._moves if m is not None])
        if len(known) < MIN_SAMPLES or len(known) < (1 - MAX_UNCLEAR) * len(self._moves):
            return None
        return float(np.sqrt(known.var(axis=0).sum()))


def verdict(shakes: list[float]) -> tuple[str, str]:
    """(a short word, a sentence) about the newest passes. ``shakes``: every measured pass of this ride so far, oldest
    first. The first ones say what is normal for it."""
    if len(shakes) < NORMAL_PASSES + IN_A_ROW:
        return "LEARNING", f"{len(shakes)} of {NORMAL_PASSES + IN_A_ROW} passes measured: not enough yet to know what is normal"
    first, newest = shakes[:NORMAL_PASSES], shakes[-IN_A_ROW:]
    normal = statistics.median(first)
    spread = 1.4826 * statistics.median(abs(s - normal) for s in first)
    limit = max(normal * 1.5, normal + 4 * spread, normal + SMALLEST_PX)
    if min(newest) > limit:
        return "MORE THAN USUAL", (
            f"the last {IN_A_ROW} passes each shook more than {limit:.2f} px (normal: {normal:.2f}). Have the ride inspected, and check "
            "that the camera was not moved"
        )
    return "AS USUAL", f"normal is {normal:.2f} px, the limit {limit:.2f}. This does not replace an inspection"
