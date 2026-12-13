"""Policy helpers shared by the check rules, the stabilizer and the evaluator.

Everything here is pure and NaN-safe: a missing or NaN confidence never meets
a threshold, so "unknown" can never be read as "safe".

Semantics of ``StationCheck.blocks_dispatch`` used across the domain package:
``True`` means "this check, in its current status, prevents dispatch".
PASS / NOT_APPLICABLE / advisory WARN -> False; HOLD / UNKNOWN / FAULT and
verifying WARN -> True.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from app.domain.models import (
    BBox,
    CameraConfig,
    CameraHealth,
    CheckScope,
    CheckStatus,
    DispatchDecision,
    EvidenceRef,
    EvidenceSource,
    FrameObservation,
    Posture,
    RestraintState,
    RideConfig,
    SeatObservation,
    Severity,
    StabilityInfo,
    StationCheck,
)

STATUS_RANK: dict[CheckStatus, int] = {
    CheckStatus.FAULT: 5,
    CheckStatus.HOLD: 4,
    CheckStatus.UNKNOWN: 3,
    CheckStatus.WARN: 2,
    CheckStatus.PASS: 1,
    CheckStatus.NOT_APPLICABLE: 0,
}

FAILING_STATUSES = frozenset({CheckStatus.HOLD, CheckStatus.UNKNOWN, CheckStatus.FAULT})
OPEN_RESTRAINT_STATES = frozenset({RestraintState.OPEN, RestraintState.PARTIAL})


def worst_status(statuses: Iterable[CheckStatus]) -> CheckStatus:
    """Worst status by FAULT > HOLD > UNKNOWN > WARN > PASS > NOT_APPLICABLE."""
    worst = CheckStatus.NOT_APPLICABLE
    for s in statuses:
        if STATUS_RANK[s] > STATUS_RANK[worst]:
            worst = s
    return worst


def meets(value: float | None, threshold: float) -> bool:
    """``value >= threshold`` where None/NaN never meets the threshold."""
    if value is None or isinstance(value, bool):
        return False
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return not math.isnan(v) and v >= threshold


def exceeds(value: float | None, limit: float) -> bool:
    """``value > limit`` where None/NaN counts as exceeding (fail-safe)."""
    if value is None:
        return True
    v = float(value)
    return math.isnan(v) or v > limit


def pass_claim(conf: float | None, cfg: RideConfig) -> CheckStatus:
    """Confidence gate for a PASS claim: below ``pass_min_conf`` it becomes UNKNOWN."""
    return CheckStatus.PASS if meets(conf, cfg.confidence.pass_min_conf) else CheckStatus.UNKNOWN


def hold_claim(conf: float | None, cfg: RideConfig) -> CheckStatus:
    """A violation observed with ``immediate_hold_min_conf`` is HOLD, otherwise UNKNOWN.

    Both block dispatch; the difference is that UNKNOWN can be covered by an
    operator OVERRIDE after physical verification while HOLD never can.
    """
    return CheckStatus.HOLD if meets(conf, cfg.stability.immediate_hold_min_conf) else CheckStatus.UNKNOWN


def seat_occlusion_reason(seat: SeatObservation, cfg: RideConfig) -> str | None:
    """Plain-English reason the seat view is too occluded to verify, or None."""
    limit = cfg.confidence.max_occlusion_fraction
    frac = seat.occlusion_fraction
    if exceeds(frac, limit):
        return f"view of {seat.seat_id} is {pct(frac)} blocked (limit {pct(limit)})"
    if seat.occluded and not meets(frac, 1e-9):
        # Occluded flag without a measured fraction: the extent is unknown.
        return f"view of {seat.seat_id} is occluded (extent unknown)"
    return None


def restraint_passes(state: RestraintState, cfg: RideConfig) -> bool:
    return state in cfg.seat_policy.restraint_pass_states


def empty_seat_restraint_status(cfg: RideConfig) -> CheckStatus:
    policy = cfg.seat_policy.empty_seat_restraint_policy
    return {"PASS": CheckStatus.PASS, "WARN": CheckStatus.WARN, "HOLD": CheckStatus.HOLD}[policy]


class PostureClass(StrEnum):
    PASS = "PASS"
    HOLD = "HOLD"
    WARN = "WARN"
    UNKNOWN = "UNKNOWN"


def posture_class(posture: Posture, cfg: RideConfig) -> PostureClass:
    """UPRIGHT -> PASS; MISSING/UNKNOWN -> UNKNOWN; configured lists otherwise.

    A posture that the config lists in neither ``blocking_postures`` nor
    ``warning_postures`` (other than UPRIGHT) is treated as blocking: an
    unclassified posture is not evidence of safety.
    """
    if posture in (Posture.MISSING, Posture.UNKNOWN):
        return PostureClass.UNKNOWN
    if posture in cfg.seat_policy.blocking_postures:
        return PostureClass.HOLD
    if posture == Posture.UPRIGHT:
        return PostureClass.PASS
    if posture in cfg.seat_policy.warning_postures:
        return PostureClass.WARN
    return PostureClass.HOLD


def severity_for(status: CheckStatus) -> Severity:
    if status in (CheckStatus.HOLD, CheckStatus.FAULT):
        return Severity.CRITICAL
    if status in (CheckStatus.UNKNOWN, CheckStatus.WARN):
        return Severity.WARNING
    return Severity.INFO


def default_blocks(status: CheckStatus) -> bool:
    """Default ``blocks_dispatch`` for a raw status (WARN defaults to advisory)."""
    return status in FAILING_STATUSES


def frame_age_ms(now: float, health: CameraHealth) -> float:
    return (now - health.frame_timestamp) * 1000.0


def decide(checks: Iterable[StationCheck]) -> DispatchDecision:
    """ARCHITECTURE §3 aggregation.

    HOLD/UNKNOWN/FAULT always count as blocking whatever their flag says
    (fail-safe against a producer that mis-sets ``blocks_dispatch``).
    """
    has_hold = False
    has_pending = False
    for c in checks:
        if c.status == CheckStatus.FAULT:
            return DispatchDecision.FAULT
        if c.status in (CheckStatus.HOLD, CheckStatus.UNKNOWN):
            has_hold = True
        elif c.status == CheckStatus.WARN and c.blocks_dispatch:
            has_pending = True
    if has_hold:
        return DispatchDecision.HOLD
    if has_pending:
        return DispatchDecision.PENDING
    return DispatchDecision.CLEAR


def pct(value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "?%"
    return f"{round(float(value) * 100)}%"


def fmt_conf(value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{float(value):.2f}"


# --------------------------------------------------------------------------
# Check construction context and rule ids
# --------------------------------------------------------------------------

NO_ACTION = "No action needed"

RULES: dict[str, str] = {
    "occupancy": "R-SEAT-OCCUPANCY-01",
    "restraint": "R-SEAT-RESTRAINT-01",
    "belt": "R-SEAT-BELT-01",
    "posture": "R-SEAT-POSTURE-01",
    "coverage": "R-SEAT-COVERAGE-01",
    "loose_article": "R-SEAT-ARTICLE-FAILSAFE-01",
    "platform_objects": "R-STATION-PLATFORM-FAILSAFE-01",
    "gate": "R-STATION-GATE-01",
    "restricted_zone": "R-STATION-ZONE-01",
    "train_alignment": "R-STATION-TRAIN-01",
    "operator": "R-OPERATOR-VISUAL-01",
    "camera_freshness": "R-CAMERA-FRESHNESS-01",
    "camera_quality": "R-CAMERA-QUALITY-01",
    "model_health": "R-MODEL-HEALTH-01",
}

@dataclass(frozen=True)
class CheckContext:
    obs: FrameObservation
    config: RideConfig
    camera: CameraConfig  # the evaluator's configured camera
    now: float

    def make(
        self,
        *,
        check_id: str,
        name: str,
        scope: CheckScope,
        kind: str,
        subject_id: str | None,
        status: CheckStatus,
        confidence: float | None,
        source: EvidenceSource,
        explanation: str,
        action: str,
        rule: str,
        evidence: EvidenceRef | None = None,
        blocks: bool | None = None,
    ) -> StationCheck:
        return StationCheck(
            check_id=check_id,
            name=name,
            scope=scope,
            kind=kind,
            subject_id=subject_id,
            status=status,
            raw_status=status,
            severity=severity_for(status),
            confidence=confidence,
            source=source,
            timestamp=self.now,
            frame_id=self.obs.frame_id,
            explanation=explanation,
            recommended_action=action if status not in (CheckStatus.PASS, CheckStatus.NOT_APPLICABLE) else NO_ACTION,
            blocks_dispatch=default_blocks(status) if blocks is None else blocks,
            rule_id=RULES[rule],
            policy_version=self.config.policy_version,
            stability=StabilityInfo(required=self.config.stability.pass_stable_frames),
            evidence=evidence or EvidenceRef(frame_id=self.obs.frame_id),
        )


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


def point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    """Ray casting; points on an edge count as inside (fail-safe for restricted zones)."""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if abs(cross) < 1e-9 and min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
            return True
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def foot_point(b: BBox) -> tuple[float, float]:
    return (b.x1 + b.x2) / 2, b.y2
