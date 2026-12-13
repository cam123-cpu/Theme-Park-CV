"""Per-check temporal stability (ARCHITECTURE §4).

* Raw HOLD / UNKNOWN / FAULT (and advisory WARN, NOT_APPLICABLE) are reported
  immediately and reset the PASS streak.
* A raw PASS is only reported as PASS after ``pass_stable_frames`` consecutive
  raw PASS results on *distinct* frames. Until then it is shown as a blocking
  WARN with ``stability.verifying=True`` ("Verifying: k/N stable frames").
* Re-evaluating the same frame (e.g. a dead source re-evaluated with a later
  ``now``) never advances the streak. The evaluator passes a frame *key*
  (``policies.observation_key``: frame_id + timestamp + article digest), so a
  reused frame_id with different content counts as a new frame.
* Frames that are not usable (``checks.frame_unusable_reason``) reset the streak.
* There is no "previously PASS" shortcut at start-up: the first PASS of a run
  also has to earn its streak (fail-safe).
* A PASS that changes what it claims (``claim``, e.g. occupancy OCCUPIED -> EMPTY) restarts
  the streak: the new reading earns its own N stable frames (DECISIONS #32).
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

from app.domain.models import CheckStatus, Severity, StabilityInfo, StationCheck


@dataclass
class _Track:
    consecutive_pass: int = 0
    last_frame_id: Hashable | None = None
    last_raw: CheckStatus | None = None
    last_claim: Hashable | None = None


class CheckStabilizer:
    def __init__(self, pass_stable_frames: int) -> None:
        if pass_stable_frames < 1:
            raise ValueError("pass_stable_frames must be >= 1")
        self.required = pass_stable_frames
        self._tracks: dict[str, _Track] = {}

    def reset(self) -> None:
        self._tracks.clear()

    def forget(self, check_id: str) -> None:
        self._tracks.pop(check_id, None)

    def streak(self, check_id: str) -> int:
        t = self._tracks.get(check_id)
        return t.consecutive_pass if t else 0

    def apply(self, check: StationCheck, frame_id: Hashable, usable: bool = True,
              claim: Hashable | None = None) -> StationCheck:
        """Return the stabilised output for a raw check (``check.status`` is the raw status).

        ``usable=False`` (C1: stale / failed / dark / occluded / wrong-camera / model-down
        frame) resets the streak: a PASS read from a frame the evaluator itself rejects is
        not evidence, and the streak must be re-earned on usable frames.

        ``claim`` is the value the PASS asserts (``policies.stability_claim``); a PASS whose
        claim differs from the previous PASS restarts the streak (F4: PASS:OCCUPIED ->
        PASS:EMPTY is a new reading, not a continuation).
        """
        raw = check.raw_status
        t = self._tracks.setdefault(check.check_id, _Track())
        new_frame = t.last_frame_id != frame_id
        if raw == CheckStatus.PASS and usable:
            if t.last_raw == CheckStatus.PASS and claim != t.last_claim:
                t.consecutive_pass = 0
            if new_frame:
                t.consecutive_pass += 1
        else:
            t.consecutive_pass = 0
        t.last_frame_id = frame_id
        t.last_raw = raw
        t.last_claim = claim

        n = self.required
        if raw != CheckStatus.PASS:
            return check.model_copy(update={"stability": StabilityInfo(consecutive_pass=0, required=n)})
        k = t.consecutive_pass
        if k >= n:
            return check.model_copy(update={
                "status": CheckStatus.PASS,
                "blocks_dispatch": False,
                "stability": StabilityInfo(consecutive_pass=k, required=n, verifying=False),
            })
        return check.model_copy(update={
            "status": CheckStatus.WARN,
            "blocks_dispatch": True,
            "severity": Severity.WARNING,
            "explanation": f"Verifying: {k}/{n} stable frames. {check.explanation}",
            "recommended_action": "Wait for stable confirmation before dispatch",
            "stability": StabilityInfo(consecutive_pass=k, required=n, verifying=True),
        })
