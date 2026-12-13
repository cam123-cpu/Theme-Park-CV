"""Location, secured-state and class-policy assessment for one associated observation.

Implements ARCHITECTURE §5.3. The output (``Assessment``) is frame-local; the
engine layers temporal rules (pending / escalation / recheck) on top of it.

Location
    observed_location is used when it is not UNKNOWN and containment_conf >=
    secured_min_conf. Otherwise the location is derived from the zone
    (STORAGE_BIN / PLATFORM / RESTRICTED_ZONE / EXIT_PATH), then from the seat
    association (SEAT_UNSPECIFIED), else UNKNOWN.

Secured state
    approved location + confidence >= secured_min_conf      -> SECURED
    approved location, low confidence, or occluded           -> AMBIGUOUS
    HAND/LAP/FEET/HEAD/OPEN_BAG/OPEN_POCKET/HANGING          -> UNSECURED
    PLATFORM/RESTRICTED_ZONE/EXIT_PATH                       -> UNSECURED (platform object)
    SEAT_UNSPECIFIED / UNKNOWN                               -> AMBIGUOUS
    an ambiguous seat association is always AMBIGUOUS unless a stronger
    UNSECURED location was observed (the article is loose either way).
    STORAGE_BIN / LOCKER claimed while the bbox centre is inside a seat polygon or
    a rider box and not inside a storage-bin zone -> AMBIGUOUS (contradictory
    claim; a ZIPPERED_POUCH worn by the rider is legitimately in the seat).
    A zone-derived STORAGE_BIN while the bbox centre is inside any rider box
    -> AMBIGUOUS as well (L3).
    A malformed confidence (NaN / inf / outside 0..1) -> AMBIGUOUS, blocking
    (``assess_invalid_confidence``).

Class policy
    config.loose_articles.classes[cls].action; a class missing from the config
    is treated as HOLD (fail-safe). ALLOW never applies inside a RESTRICTED zone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from app.domain.models import (
    ArticleClass,
    ArticleLocation,
    ArticleObservation,
    LooseArticlePolicy,
    SecuredState,
    Severity,
    ZoneType,
)
from app.domain.policies import valid_conf as _valid_conf

from .association import Association
from .taxonomy import display_name, plural_name

Action = Literal["HOLD", "WARN", "ALLOW"]

UNSECURED_LOCATIONS = frozenset(
    {
        ArticleLocation.HAND,
        ArticleLocation.LAP,
        ArticleLocation.FEET,
        ArticleLocation.HEAD,
        ArticleLocation.OPEN_BAG,
        ArticleLocation.OPEN_POCKET,
        ArticleLocation.HANGING,
    }
)
STATION_LOCATIONS = frozenset(
    {ArticleLocation.PLATFORM, ArticleLocation.RESTRICTED_ZONE, ArticleLocation.EXIT_PATH}
)
ZONE_LOCATION: dict[ZoneType, ArticleLocation] = {
    ZoneType.STORAGE_BIN: ArticleLocation.STORAGE_BIN,
    ZoneType.PLATFORM: ArticleLocation.PLATFORM,
    ZoneType.RESTRICTED: ArticleLocation.RESTRICTED_ZONE,
    ZoneType.EXIT_PATH: ArticleLocation.EXIT_PATH,
}

LOCATION_PHRASE: dict[ArticleLocation, str] = {
    ArticleLocation.HAND: "in hand",
    ArticleLocation.LAP: "on lap",
    ArticleLocation.FEET: "at feet",
    ArticleLocation.HEAD: "on head",
    ArticleLocation.OPEN_BAG: "in open bag",
    ArticleLocation.OPEN_POCKET: "in open pocket",
    ArticleLocation.HANGING: "hanging from rider",
    ArticleLocation.STORAGE_BIN: "in storage bin",
    ArticleLocation.ZIPPERED_POUCH: "in zippered pouch",
    ArticleLocation.LOCKER: "in locker",
    ArticleLocation.PLATFORM: "on load platform",
    ArticleLocation.RESTRICTED_ZONE: "in restricted zone",
    ArticleLocation.EXIT_PATH: "on exit path",
    ArticleLocation.SEAT_UNSPECIFIED: "in seat, position unclear",
    ArticleLocation.UNKNOWN: "location unknown",
}

SECURE_ACTIONS = ["Secure in storage bin", "Zip into pouch", "Hand to operator"]
RECHECK_ACTION = "Recheck: clear occlusion or confirm visually"

# Rule ids (stable; referenced by checks, audit and docs)
R_UNSECURED = "R-LA-UNSECURED-01"
R_AMBIG_ASSOC = "R-LA-AMBIG-ASSOC-01"
R_AMBIG_STATE = "R-LA-AMBIG-STATE-01"
R_UNMAPPED = "R-LA-UNMAPPED-01"
R_WARN = "R-LA-WARN-01"
R_ALLOW = "R-LA-ALLOW-01"
R_SECURED = "R-LA-SECURED-01"
R_PLATFORM = "R-LA-PLATFORM-01"
R_RESTRICTED = "R-LA-RESTRICTED-01"
R_STATION_UNATTRIBUTED = "R-LA-STATION-01"
R_OPERATOR_STATION = "R-LA-OPSTATION-01"
R_PENDING = "R-LA-PENDING-01"
R_ESCALATED = "R-LA-ESCALATE-01"
R_RECHECK = "R-LA-RECHECK-01"
R_CLEARED = "R-LA-CLEARED-01"
R_FALSE_DETECTION = "R-LA-FALSE-01"
R_PASS = "R-LA-PASS-01"
R_COVERAGE = "R-LA-COVERAGE-01"
R_OCCLUSION = "R-LA-OCCLUSION-01"
R_PLATFORM_PASS = "R-LA-PLATFORM-PASS-01"
R_CONTRADICTORY = "R-LA-CONTRADICT-01"
R_INVALID_CONF = "R-LA-INVALID-CONF-01"

# Containers that cannot be inside a seat / on a rider (a zippered pouch can: worn by the rider).
FIXED_CONTAINER_LOCATIONS = frozenset({ArticleLocation.STORAGE_BIN, ArticleLocation.LOCKER})


@dataclass
class Assessment:
    location: ArticleLocation
    location_conf: float
    location_source: str  # observed | zone | seat | none
    secured_state: SecuredState
    class_action: Action
    class_configured: bool
    violation: bool  # the article is not acceptable where it is
    blocking: bool  # a violation that may block dispatch (vs. a non-blocking warning)
    station_object: bool  # unassociated object (handled by station.platform_objects)
    rule_id: str
    severity: Severity
    explanation: str
    clear_actions: list[str] = field(default_factory=list)
    needs_human_confirmation: bool = False


def class_action(cls: ArticleClass, policy: LooseArticlePolicy) -> tuple[Action, bool]:
    """Return (action, configured). Missing classes are HOLD (fail-safe)."""
    entry = policy.classes.get(cls)
    if entry is None:
        return "HOLD", False
    return entry.action, True


def derive_location(
    obj: ArticleObservation, assoc: Association, policy: LooseArticlePolicy
) -> tuple[ArticleLocation, float, str]:
    t = policy.thresholds
    if obj.observed_location != ArticleLocation.UNKNOWN and obj.containment_conf >= t.secured_min_conf:
        return obj.observed_location, obj.containment_conf, "observed"
    if assoc.zone_type in ZONE_LOCATION:
        # zone membership is geometric; its confidence is the detection confidence
        return ZONE_LOCATION[assoc.zone_type], obj.confidence, "zone"
    if assoc.associated:
        return ArticleLocation.SEAT_UNSPECIFIED, obj.confidence, "seat"
    return ArticleLocation.UNKNOWN, 0.0, "none"


def contradictory_container_claim(assoc: Association, location: ArticleLocation, loc_src: str) -> bool:
    """An observed STORAGE_BIN / LOCKER claim whose bbox centre is geometrically in a seat
    polygon or a rider box, and not inside a storage-bin zone polygon; or (L3) a
    zone-derived STORAGE_BIN whose bbox centre is inside a rider box (the object is on the
    rider, who happens to overlap the bin zone)."""
    if loc_src == "zone" and location == ArticleLocation.STORAGE_BIN and assoc.inside_rider_bbox:
        return True
    return (
        loc_src == "observed"
        and location in FIXED_CONTAINER_LOCATIONS
        and (assoc.inside_seat_polygon or assoc.inside_rider_bbox)
        and assoc.zone_type != ZoneType.STORAGE_BIN
    )


def secured_state(
    obj: ArticleObservation,
    assoc: Association,
    location: ArticleLocation,
    location_conf: float,
    policy: LooseArticlePolicy,
    contradictory: bool = False,
) -> SecuredState:
    t = policy.thresholds
    approved = set(policy.approved_secured_locations)
    if location in UNSECURED_LOCATIONS or location in STATION_LOCATIONS:
        return SecuredState.UNSECURED
    if obj.occluded or assoc.ambiguous or contradictory:
        return SecuredState.AMBIGUOUS
    if location in approved:
        if min(location_conf, obj.confidence) >= t.secured_min_conf:
            return SecuredState.SECURED
        return SecuredState.AMBIGUOUS
    # an observed approved location with low containment confidence lands here too
    return SecuredState.AMBIGUOUS


def _fmt_seats(assoc: Association) -> str:
    if assoc.ambiguous:
        return " and ".join(assoc.candidate_seats)
    return assoc.seat_id or ""


def _clear_actions(location: ArticleLocation, state: SecuredState, assoc: Association) -> list[str]:
    if location == ArticleLocation.RESTRICTED_ZONE:
        return ["Clear restricted zone object before dispatch"]
    if location == ArticleLocation.PLATFORM:
        return ["Remove object from platform"]
    if location == ArticleLocation.EXIT_PATH:
        return ["Remove object from exit path"]
    if assoc.ambiguous:
        return [RECHECK_ACTION, "Confirm which rider owns the item", *SECURE_ACTIONS]
    if state == SecuredState.AMBIGUOUS:
        return [RECHECK_ACTION, *SECURE_ACTIONS]
    if location in UNSECURED_LOCATIONS:
        return list(SECURE_ACTIONS)
    return []


def assess(obj: ArticleObservation, assoc: Association, policy: LooseArticlePolicy) -> Assessment:
    """Frame-local verdict for one associated observation."""
    t = policy.thresholds
    location, loc_conf, loc_src = derive_location(obj, assoc, policy)
    contradictory = contradictory_container_claim(assoc, location, loc_src)
    state = secured_state(obj, assoc, location, loc_conf, policy, contradictory)
    action, configured = class_action(obj.article_class, policy)
    name = display_name(obj.article_class)
    plural = plural_name(obj.article_class)
    conf = obj.confidence
    where = LOCATION_PHRASE[location]
    station_object = not assoc.associated
    medium = conf < t.immediate_hold_conf
    needs_human = state == SecuredState.AMBIGUOUS or medium
    actions = _clear_actions(location, state, assoc)

    if not configured:
        policy_phrase = f"no policy configured for {plural} — fail-safe HOLD"
    elif action == "HOLD":
        policy_phrase = f"{policy.ride_intensity} policy forbids loose {plural}"
    elif action == "WARN":
        policy_phrase = f"{policy.ride_intensity} policy warns on loose {plural} (non-blocking)"
    else:
        policy_phrase = f"{policy.ride_intensity} policy allows {plural}"

    def make(violation: bool, blocking: bool, rule: str, severity: Severity, text: str) -> Assessment:
        return Assessment(
            location=location,
            location_conf=loc_conf,
            location_source=loc_src,
            secured_state=state,
            class_action=action,
            class_configured=configured,
            violation=violation,
            blocking=blocking,
            station_object=station_object,
            rule_id=rule,
            severity=severity,
            explanation=text,
            clear_actions=actions if violation else [],
            needs_human_confirmation=needs_human if violation else False,
        )

    # Operator's own station: objects there are the operator's equipment.
    if station_object and assoc.zone_type == ZoneType.OPERATOR_STATION:
        return make(
            False,
            False,
            R_OPERATOR_STATION,
            Severity.INFO,
            f"{name.capitalize()} at operator station (confidence {conf:.2f}) — not a guest article",
        )

    if state == SecuredState.SECURED:
        owner = f" for {assoc.seat_id}" if assoc.seat_id else ""
        return make(
            False,
            False,
            R_SECURED,
            Severity.INFO,
            f"{name.capitalize()}{owner} secured {where} (confidence {min(conf, loc_conf):.2f})",
        )

    if action == "ALLOW" and location != ArticleLocation.RESTRICTED_ZONE:
        owner = f" with {_fmt_seats(assoc)}" if assoc.associated else ""
        return make(
            False,
            False,
            R_ALLOW,
            Severity.INFO,
            f"{name.capitalize()}{owner} {where} (confidence {conf:.2f}) — {policy_phrase}",
        )

    # --- violation from here on ---------------------------------------------------
    if station_object:
        if location == ArticleLocation.RESTRICTED_ZONE:
            rule = R_RESTRICTED
            text = (
                f"{name.capitalize()} in restricted zone {assoc.zone_id} (confidence {conf:.2f}) — "
                "objects in the dispatch envelope block dispatch"
            )
            blocking = policy.platform_objects_block
        elif location in STATION_LOCATIONS:
            rule = R_PLATFORM
            text = (
                f"Unattended {name} {where} ({assoc.zone_id}, confidence {conf:.2f}) — "
                f"not associated with any rider; {policy_phrase}"
            )
            blocking = policy.platform_objects_block and action == "HOLD"
        else:
            rule = R_STATION_UNATTRIBUTED
            zone = f" in {assoc.zone_id}" if assoc.zone_id else ""
            text = (
                f"Unattributed {name}{zone} (confidence {conf:.2f}) — "
                f"not associated with any seat; {policy_phrase}"
            )
            blocking = action == "HOLD" and (state != SecuredState.AMBIGUOUS or policy.ambiguous_blocks)
        return make(True, blocking, rule, Severity.CRITICAL if blocking else Severity.WARNING, text)

    if assoc.ambiguous:
        scores = ", ".join([f"{s.seat_id} {s.score:.2f}" for s in assoc.scores if s.occupied][:2])
        text = (
            f"{name.capitalize()} between {_fmt_seats(assoc)} {where} (confidence {conf:.2f}) — "
            f"cannot attribute to one rider (scores {scores}); holding all candidate seats; {policy_phrase}"
        )
        blocking = action == "HOLD" and policy.ambiguous_blocks
        return make(True, blocking, R_AMBIG_ASSOC, Severity.WARNING, text)

    seat_desc = assoc.seat_id or "?"
    if assoc.method == "empty_seat":
        seat_desc = f"empty seat {assoc.seat_id}"

    if state == SecuredState.AMBIGUOUS and contradictory:
        geo = "inside seat " + (assoc.seat_id or _fmt_seats(assoc)) if assoc.inside_seat_polygon else "on a rider"
        text = (
            f"Contradictory location for {name} at {seat_desc}: reported {where} (confidence "
            f"{min(conf, loc_conf):.2f}) but it is geometrically {geo}, not in an approved storage zone — "
            f"cannot confirm it is secured; {policy_phrase}"
        )
        blocking = action == "HOLD" and policy.ambiguous_blocks
        rule = R_UNMAPPED if not configured else (R_WARN if action == "WARN" else R_CONTRADICTORY)
        return make(True, blocking, rule, Severity.WARNING, text)

    if state == SecuredState.AMBIGUOUS:
        why = "occluded" if obj.occluded else where
        if not obj.occluded and location in policy.approved_secured_locations:
            why = f"{where}, location confidence {loc_conf:.2f} below {t.secured_min_conf:.2f}"
        text = (
            f"Unverified {name} associated with {seat_desc} ({why}, confidence {conf:.2f}) — "
            f"cannot confirm it is secured; {policy_phrase}"
        )
        blocking = action == "HOLD" and policy.ambiguous_blocks
        rule = R_UNMAPPED if not configured else (R_WARN if action == "WARN" else R_AMBIG_STATE)
        return make(True, blocking, rule, Severity.WARNING, text)

    text = f"Unsecured {name} associated with {seat_desc} ({where}, confidence {conf:.2f}) — {policy_phrase}"
    blocking = action == "HOLD"
    rule = R_UNMAPPED if not configured else (R_WARN if action == "WARN" else R_UNSECURED)
    return make(True, blocking, rule, Severity.CRITICAL if blocking else Severity.WARNING, text)


def assess_invalid_confidence(
    obj: ArticleObservation, assoc: Association, policy: LooseArticlePolicy
) -> Assessment:
    """Verdict for an observation with a malformed confidence (NaN, inf, outside 0..1).

    The detection cannot be trusted either way, so it is neither dropped ("nothing
    there") nor believed ("secured"): AMBIGUOUS, a blocking violation whatever the class
    policy, needing human confirmation. The observed location claim is ignored.
    """
    if assoc.zone_type in ZONE_LOCATION:
        location = ZONE_LOCATION[assoc.zone_type]
    elif assoc.associated:
        location = ArticleLocation.SEAT_UNSPECIFIED
    else:
        location = ArticleLocation.UNKNOWN
    action, configured = class_action(obj.article_class, policy)
    name = display_name(obj.article_class)
    where_seats = _fmt_seats(assoc) if assoc.associated else (assoc.zone_id or "station")
    bad = ", ".join(
        f"{label}={value!r}"
        for label, value in (
            ("confidence", obj.confidence),
            ("raw_confidence", obj.raw_confidence),
            ("containment_conf", obj.containment_conf),
        )
        if not _valid_conf(value)
    )
    text = (
        f"Unverified {name} near {where_seats}: invalid detector confidence ({bad}) — "
        "detection cannot be trusted or dismissed; HOLD until a person confirms"
    )
    return Assessment(
        location=location,
        location_conf=0.0,
        location_source="invalid",
        secured_state=SecuredState.AMBIGUOUS,
        class_action=action,
        class_configured=configured,
        violation=True,
        blocking=True,
        station_object=not assoc.associated,
        rule_id=R_INVALID_CONF,
        severity=Severity.CRITICAL,
        explanation=text,
        clear_actions=[RECHECK_ACTION, "Confirm visually whether an article is present", *SECURE_ACTIONS],
        needs_human_confirmation=True,
    )
