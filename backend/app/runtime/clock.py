"""Run clocks (ARCHITECTURE §2).

``RunClock`` starts at wall time, advances at ``speed x`` monotonic wall dt and
stops while paused. ``ManualClock`` is a deterministic stand-in for tests.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol, runtime_checkable

MIN_SPEED = 0.25
MAX_SPEED = 4.0


def validate_speed(speed: float) -> float:
    s = float(speed)
    if not (MIN_SPEED <= s <= MAX_SPEED):
        raise ValueError(f"speed must be between {MIN_SPEED} and {MAX_SPEED}, got {speed}")
    return s


@runtime_checkable
class Clock(Protocol):
    @property
    def speed(self) -> float: ...

    @property
    def paused(self) -> bool: ...

    def now(self) -> float: ...

    def set_speed(self, speed: float) -> None: ...

    def pause(self) -> None: ...

    def resume(self) -> None: ...


class RunClock:
    def __init__(
        self,
        speed: float = 1.0,
        paused: bool = False,
        start: float | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._mono = monotonic
        self._speed = validate_speed(speed)
        self._paused = paused
        self._base = float(start) if start is not None else time.time()
        self._ref = self._mono()

    @property
    def speed(self) -> float:
        return self._speed

    @property
    def paused(self) -> bool:
        return self._paused

    def now(self) -> float:
        if self._paused:
            return self._base
        return self._base + (self._mono() - self._ref) * self._speed

    def _rebase(self) -> None:
        self._base = self.now()
        self._ref = self._mono()

    def set_speed(self, speed: float) -> None:
        s = validate_speed(speed)
        self._rebase()
        self._speed = s

    def pause(self) -> None:
        if not self._paused:
            self._rebase()
            self._paused = True

    def resume(self) -> None:
        if self._paused:
            self._ref = self._mono()
            self._paused = False


class ManualClock:
    """Deterministic clock: time only moves through ``advance``/``set``."""

    def __init__(self, start: float = 1000.0, speed: float = 1.0, paused: bool = False) -> None:
        self._t = float(start)
        self._speed = validate_speed(speed)
        self._paused = paused

    @property
    def speed(self) -> float:
        return self._speed

    @property
    def paused(self) -> bool:
        return self._paused

    def now(self) -> float:
        return self._t

    def advance(self, wall_dt: float) -> float:
        if not self._paused:
            self._t += wall_dt * self._speed
        return self._t

    def set(self, t: float) -> None:
        self._t = float(t)

    def set_speed(self, speed: float) -> None:
        self._speed = validate_speed(speed)

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False
