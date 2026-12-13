"""Per-camera classification of checks for multi-camera fusion (ARCHITECTURE §11).

Pure functions. A camera's check is given a *role*:

==================  =========================================================================
not_covered         the camera has no view of this subject at all (seat region, gate polygon,
                    restricted / platform zone missing from its config)
dropped             the camera is faulted and ``fusion.require_all_cameras`` is false
hazard              HOLD / FAULT
hazard_unknown      UNKNOWN that carries hazard evidence: a low-confidence hazard reading
                    (severity CRITICAL), a reported hazard value at any confidence (lap bar
                    OPEN/PARTIAL, belt UNBUCKLED, blocking posture, gate not CLOSED, train
                    misaligned/absent), contradictory or conflicting seat evidence, a malformed
                    confidence, an unverifiable person detection, a failed article engine
article_pending     loose-article RECHECK (blocking WARN)
article_advisory    loose-article non-blocking pending warning
override            operator override displayed as PASS (raw UNKNOWN)
pass / na /         stable PASS / NOT_APPLICABLE / advisory WARN / verifying WARN, only from a
advisory /          *usable* frame (fresh, image quality OK, model up)
verifying
no_view             anything else: the camera cannot verify this check (occluded, not
                    observed, low-confidence safe reading, unusable frame)
==================  =========================================================================

Only ``pass`` (and overrides) can make a fused check PASS; ``no_view`` never vetoes another
camera's PASS; hazards from any non-dropped camera always win.
"""

from __future__ import annotations

from app.domain import policies as pol
from app.domain.checks import SEAT_KINDS
from app.domain.models import (
    CameraConfig,
    CheckScope,
    CheckStatus,
    EvidenceSource,
    FrameObservation,
    GateState,
    Occupancy,
    RideConfig,
    Severity,
    StationCheck,
    ZoneType,
)

ARTICLE_KINDS = frozenset({"loose_article", "platform_objects"})
HEALTH_KINDS = frozenset({"camera_freshness", "camera_quality", "model_health"})
FAULT_HEALTH_KINDS = frozenset({"camera_freshness", "model_health"})
POSITIVE_ROLES = frozenset({"pass", "na", "advisory", "override", "article_advisory"})
FAILSAFE_ARTICLE_RULES = frozenset({pol.RULES["loose_article"], pol.RULES["platform_objects"]})
HAZARD_GATE_STATES = frozenset({GateState.OPEN, GateState.CLOSING, GateState.OBSTRUCTED})


def covers(camera: CameraConfig, check: StationCheck) -> bool:
    """Does this camera have any view of the check's subject (by configuration)?"""
    if check.scope == CheckScope.SEAT:
        return bool(check.subject_id) and check.subject_id in camera.seat_regions
    if check.kind == "gate":
        return check.subject_id in {g.gate_id for g in camera.gates}
    if check.kind == "restricted_zone":
        return any(z.zone_type == ZoneType.RESTRICTED for z in camera.zones)
    if check.kind == "platform_objects":
        return any(z.zone_type == ZoneType.PLATFORM for z in camera.zones)
    return True


def hazard_unknown(check: StationCheck, obs: FrameObservation | None, cfg: RideConfig) -> bool:
    """An UNKNOWN check that carries hazard (or contradictory / malformed) evidence."""
    if check.status != CheckStatus.UNKNOWN:
        return False
    if check.severity == Severity.CRITICAL:
        return True
    if check.kind in ARTICLE_KINDS:
        return check.rule_id in FAILSAFE_ARTICLE_RULES and "not covered" not in check.explanation
    if check.kind == "restricted_zone":
        return bool(check.evidence and check.evidence.note == "unverifiable person detection")
    if obs is None:
        return False
    if check.scope == CheckScope.SEAT and check.kind in SEAT_KINDS:
        seats = [so for so in obs.seats if so.seat_id == check.subject_id]
        if not seats:
            return False
        if len(seats) > 1 and any(s != seats[0] for s in seats[1:]):
            return True  # conflicting observations of one seat
        so = seats[0]
        confs = (so.occupancy_conf, so.restraint_conf, so.belt_conf, so.posture_conf, so.occlusion_fraction)
        if not all(pol.valid_conf(x) for x in confs):
            return True
        if so.occupancy == Occupancy.EMPTY and pol.rider_evidence(so):
            return True  # contradictory evidence
        kind = check.kind
        if kind == "restraint" and so.restraint in pol.OPEN_RESTRAINT_STATES and so.occupancy != Occupancy.EMPTY:
            return True
        if kind == "belt" and so.belt.value == "UNBUCKLED":
            return True
        if kind == "posture" and pol.posture_class(so.posture, cfg) == pol.PostureClass.HOLD \
                and so.posture.value not in ("UNKNOWN", "MISSING"):
            return True
        return False
    if check.kind == "gate":
        found = [g for g in obs.gates if g.gate_id == check.subject_id]
        return any(not pol.valid_conf(g.confidence) or g.state in HAZARD_GATE_STATES for g in found)
    if check.kind == "train_alignment":
        t = obs.train
        if not pol.valid_conf(t.confidence):
            return True
        return t.confidence > 0 and not (t.present and t.aligned)
    return False


def role_of(check: StationCheck | None, obs: FrameObservation | None, camera: CameraConfig, usable: bool,
            cfg: RideConfig) -> str:
    if check is None or not covers(camera, check):
        return "not_covered"
    st = check.status
    if st in (CheckStatus.HOLD, CheckStatus.FAULT):
        return "hazard"
    if st == CheckStatus.UNKNOWN:
        return "hazard_unknown" if hazard_unknown(check, obs, cfg) else "no_view"
    if check.kind in ARTICLE_KINDS and st == CheckStatus.WARN:
        return "article_pending" if check.blocks_dispatch else "article_advisory"
    if st == CheckStatus.PASS and check.source == EvidenceSource.OPERATOR_CONFIRMED \
            and check.raw_status != CheckStatus.PASS:
        return "override"
    if not usable:
        return "no_view"
    if st == CheckStatus.PASS:
        return "pass"
    if st == CheckStatus.NOT_APPLICABLE:
        return "na"
    if st == CheckStatus.WARN and check.stability.verifying:
        return "verifying"
    if st == CheckStatus.WARN and not check.blocks_dispatch:
        return "advisory"
    return "no_view"


def claim(role: str, check: StationCheck, obs: FrameObservation | None) -> str:
    """What a positive view asserts, for consistency between cameras (e.g. ``PASS:OCCUPIED``)."""
    base = {"pass": "PASS", "override": "PASS", "na": "NOT_APPLICABLE", "advisory": "WARN"}.get(role, role)
    if check.kind == "occupancy" and obs is not None and role in ("pass", "override"):
        so = next((s for s in obs.seats if s.seat_id == check.subject_id), None)
        if so is not None:
            return f"{base}:{so.occupancy.value}"
    return base


__all__ = ["ARTICLE_KINDS", "HEALTH_KINDS", "POSITIVE_ROLES", "claim", "covers", "hazard_unknown", "role_of"]
