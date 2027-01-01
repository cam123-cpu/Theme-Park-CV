"""Counts how often the train passes a camera, and measures how much the ride shakes while it does.

Three boxes in the picture, as parts of its width and height (0 to 1):
  passing  a piece of track that only the train crosses
  shaking  a part of the ride that stays where it is, such as a support
  still    something that never moves, such as a building: how the camera itself shakes is measured there and taken off,
           for the count and for the shake

It compares a ride with its own earlier passes. It cannot say why a ride shakes, or that a ride is safe. "As usual"
is never a reason to skip an inspection. Shake is in pixels: another camera position gives other numbers.
"""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

Box = tuple[float, float, float, float]  # x, y, width, height

LEARN_S = 1.0  # the empty track is learned in this time, so no train may pass then
# A pixel this much darker or brighter than the empty track belongs to something else. Finer with a 'still' box: then the
# camera's own movement is taken off first, and edges in the picture do not look like a train.
CHANGED, CHANGED_STILL = 25, 18
ENTER, LEAVE = 0.20, 0.10  # part of the box that has changed: a train is there from the first, gone below the second
MIN_SEEN = 2  # pictures with the train in them. A fast coaster is gone in a tenth of a second; one picture can be a flash
CLEAR_S = 0.5  # the track must be empty this long, or the gap between two cars would count as two trains
FOLLOW_PX = 2.0  # a view that wandered less than this is left alone: the thumbnail is not more exact than that
NEAR_PX = 3
# When the view itself moves this much (part of its width) around a pass, nobody can tell a train from the jerk. Measured on
# two real clips filmed by hand (2027-01-01): at most 0.014 around the real trains, and 0.040 or more around the false ones.
JERK = 0.025
MOST_OUTSIDE = 0.5  # of the passing box
GAP_S = 0.5  # no picture for this long: a whole train can have passed meanwhile
FAST_S = 0.1  # a fast coaster is in the box for about this long. Anything shorter is a flash
REFRESH = 0.05  # once a second without a train, the remembered picture follows the light and the shadows this much
STRANGE_S = 10.0  # the view looks like another place for this long: the camera points elsewhere, or something hides it all
STUCK_S = 60.0  # longer is no pass: the light changed, or a train is parked there
MIN_DETAIL = 6.0  # a plain wall has nothing to measure a movement by
MIN_SIDE = 32  # pixels
# Shake is the average over the shakiest second around a pass. So a short train and a long one compare, and a ride that
# goes on trembling just after the train is measured too.
WINDOW_S = 1.0
BEFORE_S = 0.5
MIN_SAMPLES = 10  # pictures in that second: a camera with fewer than about 10 a second only counts
MAX_UNCLEAR = 0.2
CALM_S = 3.0  # this long after a train and before the next one, what still moves is the camera's noise, wind and the like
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
        self._back: np.ndarray | None = None  # the newest picture, when it looks less like the start than it used to
        self._window: np.ndarray | None = None

    def learn(self, grays: list[np.ndarray]) -> None:
        self._ref = np.mean([crop(g, self.box) for g in grays], axis=0).astype(np.float32)
        h, w = self._ref.shape
        self._window = cv2.createHanningWindow((w, h), cv2.CV_32F)

    def lined_up(self, grays: list[np.ndarray]) -> list[np.ndarray]:
        """The pictures moved onto the first one. Averaged as they are, a shaking camera gives a blurred start."""
        self.learn(grays[:1])
        out = []
        for g in grays:
            m = self(g)
            if m is not None:
                h, w = g.shape
                out.append(cv2.warpAffine(g, np.float32([[1, 0, -m[0]], [0, 1, -m[1]]]), (w, h), borderMode=cv2.BORDER_REPLICATE))
        return out or grays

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
        self._back = back if 0.7 < like < 0.9 else None
        return (dx, dy) if like > 0.7 else None

    def refresh(self) -> None:
        """Follows the shadows over a day. With the picture moved back first, so a camera that slips is not forgotten."""
        if self._back is not None:
            self._ref += REFRESH * (self._back - self._ref)


class View:
    """How far the whole view has wandered since the start, in pixels: a camera that slips, or one in somebody's hand.

    Measured on a real coaster filmed by hand (2027-01-01): the view wandered 3% of its height in ten seconds and 16%
    in twenty-five. Then the box showed another piece of sky, the first train seemed to stay for ever, and the next one would have been missed."""

    SMALL = (160, 90)
    SURE = 0.5  # how well both pictures agree, 0 to 1. Below it the last answer stays: a train can fill the view
    KEEP_S = 0.1  # the middle of the newest tenth of a second counts: one wrong picture changes nothing, a jerk is followed

    def __init__(self) -> None:
        self._ref: np.ndarray | None = None
        self._window = cv2.createHanningWindow(self.SMALL, cv2.CV_32F)
        self._new: deque[tuple[float, float, float]] = deque()
        self.moved = (0.0, 0.0)
        self._fading: tuple[np.ndarray, float, float] | None = None
        self.known_at: float | None = None  # when it last looked like the view at the start

    def _edges(self, gray: np.ndarray) -> np.ndarray:
        small = cv2.resize(gray, self.SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)
        return small - cv2.GaussianBlur(small, (0, 0), 6)  # without the light

    def learn(self, gray: np.ndarray) -> None:
        self._ref, self.moved = self._edges(gray), (0.0, 0.0)
        self._new.clear()
        self.known_at = None

    def refresh(self) -> None:
        """Follows the shadows over a day, like ``Offset.refresh``."""
        if self._fading is not None:
            now, dx, dy = self._fading
            back = cv2.warpAffine(now, np.float32([[1, 0, -dx], [0, 1, -dy]]), self.SMALL, borderMode=cv2.BORDER_REPLICATE)
            self._ref += REFRESH * (back - self._ref)

    def follow(self, gray: np.ndarray, t: float) -> tuple[float, float]:
        now = self._edges(gray)
        (dx, dy), sure = cv2.phaseCorrelate(self._ref, now, self._window)
        self._fading = (now, dx, dy) if self.SURE <= sure < 0.9 else None
        if self.known_at is None:
            self.known_at = t
        if sure >= self.SURE:
            self.known_at = t
            self._new.append((t, dx * gray.shape[1] / self.SMALL[0], dy * gray.shape[0] / self.SMALL[1]))
            while t - self._new[0][0] > self.KEEP_S:
                self._new.popleft()
            self.moved = (statistics.median(n[1] for n in self._new), statistics.median(n[2] for n in self._new))
        return self.moved


@dataclass(frozen=True)
class Pass:
    number: int
    start: float  # seconds since the watch began
    seconds: float
    shake: float | None  # pixels, without what moves when no train is there. None when it could not be measured


Move = tuple[float, tuple[float, float] | None]  # time, movement


def shakiest_second(moves: list[Move]) -> float | None:
    """The largest root-mean-square movement in any second. None when too much of it could not be seen."""
    known = [(t, *m) for t, m in moves if m is not None]
    if len(known) < (1 - MAX_UNCLEAR) * len(moves) or len(known) < MIN_SAMPLES:
        return None
    a = np.array(known)
    best, first = None, 0
    for last in range(len(a)):
        while a[last, 0] - a[first, 0] > WINDOW_S:
            first += 1
        full = a[last, 0] - a[first, 0] > 0.8 * WINDOW_S or (first == 0 and last == len(a) - 1)
        if full and last - first + 1 >= MIN_SAMPLES:
            rms = float(np.sqrt(a[first : last + 1, 1:].var(axis=0).sum()))
            best = rms if best is None else max(best, rms)
    return best


class RideWatch:
    """Give it every picture with its time. It answers with a ``Pass`` when a train has gone by."""

    def __init__(self, passing: Box, shaking: Box | None = None, still: Box | None = None) -> None:
        self.passing = passing
        self._shaking = Offset(shaking) if shaking else None
        self._still = Offset(still) if still else None
        self.count = 0
        self.stuck = 0
        self._view = View()
        self.unsure = 0  # something came by, or not: not counted
        self.why_unsure = ""  # the newest reason
        self.blind_s = 0.0  # seconds in which it could not see the track at all: any number of trains can have passed
        self.gap_s = 1 / 30  # the usual time between two pictures
        self._last_t: float | None = None
        self._was: float = 0.0  # the picture before the train came
        self._gone: float | None = None  # the first picture without it
        self._older: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=3)  # earlier looks of the empty track
        self._path: deque[tuple[float, float, float]] = deque()  # where the view was, from a second before the pass
        self.lost = False  # the camera points elsewhere, or something hides the whole view: nothing is counted
        self.wandered = 0.0  # how far the view is from where it started, as a part of its width
        self._first: list[np.ndarray] = []
        self._t0: float | None = None
        self._empty: np.ndarray | None = None
        self._around: np.ndarray | None = None
        self._since: float | None = None  # a train is there since
        self._last_seen = 0.0
        self._seen = 0
        self._moves: list[Move] = []  # around the pass that goes on now
        self._before: deque[Move] = deque()  # the newest second without a train
        self._left = 0.0  # when the last train was gone
        self._calm: deque[tuple[float, float]] = deque(maxlen=60)
        self._calm_at = 0.0

    def problem(self, gray: np.ndarray) -> str | None:
        boxes = {"passing": self.passing, "shaking": self._shaking and self._shaking.box, "still": self._still and self._still.box}
        return next((p for n, b in boxes.items() if b and (p := box_problem(n, gray, b))), None)

    def _learn_track(self, grays: list[np.ndarray]) -> None:
        self._view.learn(grays[0])
        if max(map(abs, self._view.follow(grays[-1], 0.0))) >= FOLLOW_PX:
            grays = grays[-1:]  # the camera moved meanwhile: the average would be a blur
        self._empty = np.mean([crop(g, self.passing) for g in grays], axis=0).astype(np.float32)
        self._around = np.mean([self._rest(g) for g in grays], axis=0).astype(np.float32)
        self._view.learn(grays[-1])

    def _outside(self, gray: np.ndarray, moved: tuple[float, float]) -> float:
        """The part of the passing box that lies outside the picture, now that the view has moved."""
        x, y, w, h = self.passing
        x, y = x + moved[0] / gray.shape[1], y + moved[1] / gray.shape[0]
        inside = max(0.0, min(1.0, x + w) - max(0.0, x)) * max(0.0, min(1.0, y + h) - max(0.0, y))
        return 1 - inside / (w * h)

    def _rest(self, gray: np.ndarray) -> np.ndarray:
        """Every eighth pixel outside the passing box. The light is judged here: a train can fill the whole box."""
        outside = np.ones(gray.shape, bool)
        crop(outside, self.passing)[:] = False
        return gray[::8, ::8][outside[::8, ::8]].astype(np.float32)

    def _changed(self, gray: np.ndarray, camera: tuple[float, float] | None) -> float:
        h, w = self._empty.shape
        if camera is None and max(map(abs, self._view.moved)) >= FOLLOW_PX:
            camera = self._view.moved
        now = crop(gray, self.passing).astype(np.float32)
        if camera is not None:  # the same piece of the world as at the start, wherever it is in the picture now
            x, y = round(self.passing[0] * gray.shape[1]), round(self.passing[1] * gray.shape[0])
            now = cv2.getRectSubPix(gray, (w, h), (x + camera[0] + (w - 1) / 2, y + camera[1] + (h - 1) / 2)).astype(np.float32)
        self._now, rest = now, self._rest(gray)
        changed = self._unlike(now, rest, self._empty, self._around)
        if changed >= LEAVE:  # a parked train that has left again: the track looks as it did before
            for i, (empty, around) in enumerate(self._older):
                if self._unlike(now, rest, empty, around) < LEAVE:
                    self._empty, self._around = empty, around
                    del self._older[i]
                    self._since, self._left = None, self._last_t
                    return 0.0
        return changed

    def _unlike(self, now: np.ndarray, rest: np.ndarray, empty: np.ndarray, around: np.ndarray) -> float:
        """The part of the box that does not look like ``empty``."""
        now = now - np.median(rest - around)  # a cloud makes everything darker at once: that is no train
        if max(map(abs, self._view.moved)) >= FOLLOW_PX:  # following is right to a few pixels: an edge that near is the same edge
            near = np.ones((2 * NEAR_PX + 1,) * 2, np.uint8)
            diff = now - np.clip(now, cv2.erode(empty, near), cv2.dilate(empty, near))
        else:
            diff = now - empty
        return float((np.abs(diff) > (CHANGED if self._still is None else CHANGED_STILL)).mean())

    def _move(self, gray: np.ndarray, camera: tuple[float, float] | None) -> tuple[float, float] | None:
        if self._shaking is None:
            return None
        ride = self._shaking(gray)
        camera = camera if self._still else (0.0, 0.0)
        return None if ride is None or camera is None else (ride[0] - camera[0], ride[1] - camera[1])

    def add(self, gray: np.ndarray, t: float) -> Pass | None:
        if self._t0 is None:
            self._t0 = self._last_t = t
        gap, before, self._last_t = t - self._last_t, self._last_t, t
        self.gap_s += 0.05 * (min(gap, GAP_S) - self.gap_s)
        if self._empty is None:
            self._first.append(gray)
            if t - self._t0 >= LEARN_S and len(self._first) >= 5:
                if self._still:
                    self._first = self._still.lined_up(self._first)
                self._learn_track(self._first)
                for o in (self._shaking, self._still):
                    if o:
                        o.learn(self._first)
                self._first = []
            return None
        if gap > GAP_S:
            self.blind_s += gap
        moved = self._view.follow(gray, t)
        self.wandered = max(abs(moved[0]), abs(moved[1])) / gray.shape[1]
        self._path.append((t, moved[0] / gray.shape[1], moved[1] / gray.shape[1]))
        while self._since is None and t - self._path[0][0] > WINDOW_S:
            self._path.popleft()
        self.lost = self._outside(gray, moved) > MOST_OUTSIDE or t - self._view.known_at > STRANGE_S
        if self.lost:
            if gap <= GAP_S:
                self.blind_s += gap
            if self._since is not None:
                self._not_sure("the camera lost sight of the track while something was there")
            self._since, self._left = None, t
            self._before.clear()
            return None
        camera = self._still(gray) if self._still else None
        changed = self._changed(gray, camera)
        move = (t, self._move(gray, camera))
        if self._since is None:
            if changed < ENTER:
                if changed < LEAVE:  # the light changes slowly over a day
                    self._empty += 0.02 * (self._now - self._empty)
                    self._around += 0.02 * (self._rest(gray) - self._around)
                self._quiet(move)
                return None
            self._since, self._seen, self._was = t, 0, before
            self._moves = [m for m in self._before if t - m[0] <= BEFORE_S]
            self._before.clear()
            while self._calm and self._calm[-1][0] > t - CALM_S:
                self._calm.pop()  # a ride can tremble before the train is here: that is no noise
        self._moves.append(move)
        if changed >= LEAVE:
            self._last_seen, self._gone = t, None
            self._seen += 1
            if t - self._since > STUCK_S:
                self.stuck += 1
                self._not_sure("something stood there for a minute, such as a parked train, or the light changed")
                self._since, self._left = None, t
                # It goes on from how the track looks now, but remembers how it looked before.
                self._older.append((self._empty, self._around))
                self._empty, self._around = self._now.copy(), self._rest(gray)
            return None
        if self._gone is None:
            self._gone = t
        return self._finish(t) if t - self._last_seen >= CLEAR_S else None

    def _quiet(self, move: Move) -> None:
        """Learns how much there is to see when no train is near: once a second, the newest minute counts."""
        t = move[0]
        self._before.append(move)
        while t - self._before[0][0] > WINDOW_S:
            self._before.popleft()
        if t - self._left >= CALM_S and t - self._calm_at >= WINDOW_S:
            self._calm_at = t
            self._view.refresh()
            for o in (self._shaking, self._still):
                if o:
                    o.refresh()
            calm = shakiest_second(list(self._before))
            if calm is not None:
                self._calm.append((t, calm))

    def _finish(self, t: float) -> Pass | None:
        start, seconds = self._since, self._last_seen - self._since
        self._since, self._left = None, t
        if self._seen < MIN_SEEN:
            if (self._gone or self._last_seen) - self._was >= FAST_S:  # long enough for a fast train between two pictures
                self._not_sure("it was in one picture only: a fast train, or a flash")
            return None
        if self.jerk() > JERK:
            self._not_sure("the camera itself jerked")
            return None
        self.count += 1
        return Pass(self.count, start - self._t0, seconds, self._shake())

    @property
    def slow(self) -> bool:
        """So few pictures that a fast train can pass between two of them, without a trace."""
        return self.gap_s > 0.75 * FAST_S

    def _not_sure(self, why: str) -> None:
        self.unsure += 1
        self.why_unsure = why

    def jerk(self) -> float:
        """How much the view moved in the newest second, or since a second before the train that is here now."""
        return max((max(p[i] for p in self._path) - min(p[i] for p in self._path) for i in (1, 2)), default=0.0)

    def end(self) -> Pass | None:
        """The clip is over while the train is still there: it did pass the front of the box."""
        return self._finish(self._last_seen) if self._since is not None else None

    def _shake(self) -> float | None:
        most = shakiest_second(self._moves) if self._shaking else None
        if most is None:
            return None
        noise = statistics.median(c for _, c in self._calm) if self._calm else 0.0
        return float(np.sqrt(max(0.0, most**2 - noise**2)))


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
    if newest[-1] > limit:
        return "CHECKING", (
            f"this pass shook more than {limit:.2f} px (normal: {normal:.2f}). One can be chance: {IN_A_ROW} in a row give a warning"
        )
    return "AS USUAL", f"normal is {normal:.2f} px, the limit {limit:.2f}. This does not replace an inspection"
