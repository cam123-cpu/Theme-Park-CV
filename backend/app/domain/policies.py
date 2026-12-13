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
    BeltState,
    CameraConfig,
    CameraHealth,
    CheckScope,
    CheckStatus,
    DispatchDecision,
    EvidenceRef,
    EvidenceSource,
    FrameObservation,
    Occupancy,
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

# Operator OVERRIDEs accepted per load cycle (hard-coded; not a config field to avoid a
# contract change). Withdrawn overrides still count, so overrides cannot be churned.
MAX_OVERRIDES_PER_CYCLE = 2
NOT_OBSERVED_NOTE = "not observed"
PLACEHOLDER_RESTRAINT_MODEL = "placeholder-unknown"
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


def valid_conf(value: float | None) -> bool:
    """A usable detector confidence / fraction: a finite number in [0, 1].

    None, bools, NaN, +/-inf, negatives and values > 1 are all invalid. An invalid
    confidence is *unverifiable evidence*: it must never meet a threshold (so a
    confidence of 5.0 is not "very sure") and must never be read as "no detection".
    """
    if value is None or isinstance(value, bool):
        return False
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and 0.0 <= v <= 1.0


def conf_meets(value: float | None, threshold: float) -> bool:
    """``value >= threshold`` for a confidence: invalid confidences never meet it."""
    return valid_conf(value) and float(value) >= threshold  # type: ignore[arg-type]


def invalid_conf_note(value: float | None) -> str:
    """Plain-English description of an invalid confidence value (for explanations)."""
    return f"invalid detector confidence ({value!r}; must be a finite number in 0..1)"


def finite(value: float | None) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def observation_key(obs: FrameObservation) -> tuple:
    """De-duplication key for "is this the same frame again?".

    ``frame_id`` alone is not enough: a source that reuses a frame id with different
    content must still be processed. The key adds the capture timestamp and a cheap
    digest of the article detections (ids, boxes, confidences, locations). Re-evaluating
    the *identical* observation (RunManager re-evaluating a stale frame with a later
    ``now``) yields the same key, so stability / escalation counters do not advance.
    Floats go through ``repr`` so NaN compares equal to itself.
    """
    arts = tuple(
        (a.observation_id, a.track_hint, a.article_class.value, a.observed_location.value,
         repr(a.confidence), repr(a.containment_conf),
         repr(a.bbox.x1), repr(a.bbox.y1), repr(a.bbox.x2), repr(a.bbox.y2), a.occluded)
        for a in obs.articles
    )
    # The capture time is part of the key (M4): the same capture re-sent under a new
    # frame_id is still recognised by the callers' strict capture-time monotonicity rule.
    return (obs.frame_id, repr(obs.timestamp), repr(obs.health.frame_timestamp), arts)


def stability_claim(check: StationCheck, obs: FrameObservation | None) -> str | None:
    """What a PASS on ``check`` asserts, for the stabilizer (a changed claim restarts the streak).

    Occupancy: the seat's reported occupancy (OCCUPIED / EMPTY), so a seat that empties
    re-earns its PASS instead of inheriting the occupied seat's streak. Other checks: None.
    """
    if check.kind != "occupancy" or obs is None or not check.subject_id:
        return None
    so = next((s for s in obs.seats if s.seat_id == check.subject_id), None)
    return so.occupancy.value if so is not None else None


def capture_time(obs: FrameObservation) -> float | None:
    """The frame's capture time if it is a finite number, else None (never "fresh")."""
    ts = obs.health.frame_timestamp
    return float(ts) if finite(ts) else None


def seat_clear_evidence_reason(seat_id: str, seats: list[SeatObservation], cfg: RideConfig,
                               camera: CameraConfig) -> str | None:
    """Why this frame cannot count as "the item is gone" evidence for ``seat_id`` (or None).

    Absence of a detection only means something when the seat itself was seen: covered by
    the camera, exactly one observation, view not occluded beyond the limit
    (``seat_occlusion_reason``) and a confident, non-contradictory occupancy reading
    (OCCUPIED, or EMPTY without rider evidence, at ``occupancy_min_conf``).
    """
    if seat_id not in camera.seat_regions:
        return f"seat {seat_id} not covered by camera {camera.camera_id}"
    mine = [s for s in seats if s.seat_id == seat_id]
    if len(mine) != 1:
        return f"seat {seat_id} not observed" if not mine else f"conflicting observations for {seat_id}"
    so = mine[0]
    why = seat_occlusion_reason(so, cfg)
    if why is not None:
        return why
    if so.occupancy not in (Occupancy.OCCUPIED, Occupancy.EMPTY):
        return f"occupancy of {seat_id} unknown"
    if so.occupancy == Occupancy.EMPTY and rider_evidence(so):
        return f"contradictory occupancy evidence for {seat_id}"
    if not conf_meets(so.occupancy_conf, cfg.confidence.occupancy_min_conf):
        return f"occupancy of {seat_id} not confidently observed"
    return None


def exceeds(value: float | None, limit: float) -> bool:
    """``value > limit`` where None/NaN counts as exceeding (fail-safe)."""
    if value is None:
        return True
    v = float(value)
    return math.isnan(v) or v > limit


def pass_claim(conf: float | None, cfg: RideConfig) -> CheckStatus:
    """Confidence gate for a PASS claim: below ``pass_min_conf`` (or invalid) it becomes UNKNOWN."""
    return CheckStatus.PASS if conf_meets(conf, cfg.confidence.pass_min_conf) else CheckStatus.UNKNOWN


def hold_claim(conf: float | None, cfg: RideConfig) -> CheckStatus:
    """A violation observed with ``immediate_hold_min_conf`` is HOLD, otherwise UNKNOWN.

    Both block dispatch; the difference is that UNKNOWN can be covered by an
    operator OVERRIDE after physical verification while HOLD never can. An invalid
    confidence (NaN, inf, out of [0, 1]) is UNKNOWN: still blocking, never "very sure".
    """
    return CheckStatus.HOLD if conf_meets(conf, cfg.stability.immediate_hold_min_conf) else CheckStatus.UNKNOWN


def occlusion_at_limit(frac: float | None, limit: float) -> bool:
    """Seat view too occluded to verify: ``frac >= limit`` (and > 0); None/NaN counts (fail-safe)."""
    if frac is None:
        return True
    v = float(frac)
    return math.isnan(v) or (v >= limit and v > 0.0)


def seat_occlusion_reason(seat: SeatObservation, cfg: RideConfig) -> str | None:
    """Plain-English reason the seat view is too occluded to verify, or None."""
    limit = cfg.confidence.max_occlusion_fraction
    frac = seat.occlusion_fraction
    if not valid_conf(frac):
        return f"occlusion of {seat.seat_id} unknown: invalid occlusion fraction ({frac!r})"
    if occlusion_at_limit(frac, limit):
        # >= (not >): the simulator hides in-seat articles at exactly the limit, and an
        # article hidden at the threshold must never count as "seen absent" (DECISIONS #32).
        return f"view of {seat.seat_id} is {pct(frac)} blocked (limit {pct(limit)})"
    if seat.occluded and not meets(frac, 1e-9):
        # Occluded flag without a measured fraction: the extent is unknown.
        return f"view of {seat.seat_id} is occluded (extent unknown)"
    return None


def rider_evidence(seat: SeatObservation) -> list[str]:
    """Signs of a rider in this seat observation (used to detect EMPTY-vs-rider contradictions)."""
    found: list[str] = []
    if seat.rider_bbox is not None:
        found.append("rider box")
    if seat.rider_track_id:
        found.append(f"rider track {seat.rider_track_id}")
    if seat.posture not in (Posture.UNKNOWN, Posture.MISSING) and (
        not valid_conf(seat.posture_conf) or seat.posture_conf > 0
    ):
        found.append(f"posture {seat.posture.value}")
    if seat.belt in (BeltState.BUCKLED, BeltState.UNBUCKLED):
        found.append(f"belt {seat.belt.value}")
    if seat.keypoints:
        found.append(f"{len(seat.keypoints)} pose keypoints")
    return found


def seat_value_observed(seat: SeatObservation, kind: str) -> bool:
    """Did this observation actually measure ``kind`` (vs. a placeholder / zero-confidence default)?

    A confidence of exactly 0.0, a malformed confidence, the placeholder restraint model
    (``detail.restraint_model == "placeholder-unknown"``) or no belt model
    (``detail.belt_model == "none"``) mean the value was not observed at all.
    """
    detail = seat.detail or {}
    conf = {"occupancy": seat.occupancy_conf, "restraint": seat.restraint_conf,
            "belt": seat.belt_conf, "posture": seat.posture_conf}.get(kind)
    if not valid_conf(conf) or conf == 0.0:  # type: ignore[comparison-overlap]
        return False
    if kind == "restraint" and detail.get("restraint_model") == PLACEHOLDER_RESTRAINT_MODEL:
        return False
    if kind == "belt" and detail.get("belt_model") == "none":
        return False
    return True


def not_observed_reason(seat: SeatObservation, kind: str) -> str:
    detail = seat.detail or {}
    if kind == "restraint" and detail.get("restraint_model") == PLACEHOLDER_RESTRAINT_MODEL:
        return "no trained restraint model"
    if kind == "belt" and detail.get("belt_model") == "none":
        return "no seat-belt model"
    return "no confident measurement"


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
    if not finite(value):
        return "?%"
    return f"{round(float(value) * 100)}%"


def fmt_conf(value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if not finite(value):
        return repr(float(value))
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
        severity: Severity | None = None,
    ) -> StationCheck:
        return StationCheck(
            check_id=check_id,
            name=name,
            scope=scope,
            kind=kind,
            subject_id=subject_id,
            status=status,
            raw_status=status,
            severity=severity or severity_for(status),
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
