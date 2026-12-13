"""Raw check rules (ARCHITECTURE §3). Pure functions, no temporal state.

Each function returns fully populated :class:`StationCheck` objects whose
``status == raw_status``; temporal stability and overrides are applied later by
the evaluator. ``seat.<S>.loose_article`` and ``station.platform_objects`` come
from the LooseArticleEngine; only their fail-safe stand-ins live here.
"""

from __future__ import annotations

from app.domain import policies as pol
from app.domain.models import (
    BeltState,
    CameraStatus,
    CheckScope,
    CheckStatus,
    EvidenceRef,
    EvidenceSource,
    FrameObservation,
    GateState,
    Occupancy,
    OperatorGesture,
    PersonObservation,
    PersonRole,
    RestraintState,
    RideConfig,
    SeatObservation,
    Severity,
    StationCheck,
    ZoneType,
)
from app.domain.policies import CheckContext, foot_point, point_in_polygon

PASS, WARN, HOLD = CheckStatus.PASS, CheckStatus.WARN, CheckStatus.HOLD
UNKNOWN, NA, FAULT = CheckStatus.UNKNOWN, CheckStatus.NOT_APPLICABLE, CheckStatus.FAULT
CRITICAL = Severity.CRITICAL  # used for low-confidence *hazard* readings (still UNKNOWN, never overridable)

SEAT_KINDS: tuple[str, ...] = ("occupancy", "restraint", "belt", "posture")
SEAT_KIND_ORDER: tuple[str, ...] = (*SEAT_KINDS, "loose_article")

KIND_LABEL = {"occupancy": "Occupancy", "restraint": "Restraint", "belt": "Seat belt", "posture": "Posture"}


def seat_check_id(seat_id: str, kind: str) -> str:
    return f"seat.{seat_id}.{kind}"


# --------------------------------------------------------------------------
# Seat checks
# --------------------------------------------------------------------------


def _seat_evidence(ctx: CheckContext, seat: SeatObservation | None) -> EvidenceRef:
    if seat is None:
        return EvidenceRef(frame_id=ctx.obs.frame_id)
    return EvidenceRef(
        frame_id=ctx.obs.frame_id,
        bboxes=[seat.rider_bbox] if seat.rider_bbox else [],
        object_ids=[seat.rider_track_id] if seat.rider_track_id else [],
    )


def unverifiable_seat_checks(
    ctx: CheckContext, seat_id: str, reason: str, action: str, kinds: tuple[str, ...] = SEAT_KINDS,
    note: str | None = None,
) -> list[StationCheck]:
    """All seat checks UNKNOWN (seat not covered, no observation, conflicting data)."""
    return [
        ctx.make(
            check_id=seat_check_id(seat_id, kind),
            name=f"{KIND_LABEL.get(kind, 'Loose articles')} {seat_id}",
            scope=CheckScope.SEAT,
            kind=kind,
            subject_id=seat_id,
            status=UNKNOWN,
            confidence=None,
            source=ctx.obs.source,
            explanation=f"{KIND_LABEL.get(kind, 'Loose articles')} on {seat_id} not verified: {reason}",
            action=action,
            rule="coverage",
            evidence=EvidenceRef(frame_id=ctx.obs.frame_id, note=note) if note else None,
        )
        for kind in kinds
    ]


def seat_checks(ctx: CheckContext, seat_id: str, observations: list[SeatObservation]) -> list[StationCheck]:
    """occupancy/restraint/belt/posture checks for one seat."""
    if seat_id not in ctx.camera.seat_regions:
        return unverifiable_seat_checks(
            ctx, seat_id, f"not observed by this camera — cannot verify (seat not covered by camera "
            f"{ctx.camera.camera_id})",
            f"Check seat {seat_id} in person; it is outside the camera view", note=pol.NOT_OBSERVED_NOTE,
        )
    if not observations:
        return unverifiable_seat_checks(
            ctx, seat_id, "not observed by this camera — cannot verify (no observation for this seat in the "
            "frame)", f"Check seat {seat_id} in person", note=pol.NOT_OBSERVED_NOTE,
        )
    if len(observations) > 1 and any(o != observations[0] for o in observations[1:]):
        return unverifiable_seat_checks(
            ctx, seat_id, "conflicting observations for this seat", f"Check seat {seat_id} in person",
        )
    seat = observations[0]
    occ = _occupancy_check(ctx, seat)
    confirmed = occ.status == PASS
    occupied = confirmed and seat.occupancy == Occupancy.OCCUPIED
    empty = confirmed and seat.occupancy == Occupancy.EMPTY
    return [
        occ,
        _restraint_check(ctx, seat, occupied, empty),
        _belt_check(ctx, seat, occupied, empty),
        _posture_check(ctx, seat, occupied, empty),
    ]


def _seat_make(
    ctx: CheckContext, seat: SeatObservation, kind: str, status: CheckStatus, conf: float | None,
    explanation: str, action: str, blocks: bool | None = None, severity: Severity | None = None,
) -> StationCheck:
    evidence = _seat_evidence(ctx, seat)
    if not pol.valid_conf(conf) and status not in (HOLD, FAULT):
        # Malformed confidence (NaN, inf, < 0, > 1) on this seat's evidence: unverifiable,
        # whatever the rule concluded (never PASS / N/A / advisory WARN).
        status, blocks = UNKNOWN, None
        explanation = (f"{KIND_LABEL[kind]} on {seat.seat_id} not verified: {pol.invalid_conf_note(conf)}; "
                       f"was: {explanation}")
        action = f"Check {KIND_LABEL[kind].lower()} on {seat.seat_id} in person"
    elif status == UNKNOWN and not pol.seat_value_observed(seat, kind):
        explanation = (f"{KIND_LABEL[kind]} on {seat.seat_id} not observed by this camera — cannot verify "
                       f"({pol.not_observed_reason(seat, kind)})")
        action = f"Check {KIND_LABEL[kind].lower()} on {seat.seat_id} in person"
        evidence = evidence.model_copy(update={"note": pol.NOT_OBSERVED_NOTE})
    return ctx.make(
        check_id=seat_check_id(seat.seat_id, kind), name=f"{KIND_LABEL[kind]} {seat.seat_id}",
        scope=CheckScope.SEAT, kind=kind, subject_id=seat.seat_id, status=status, confidence=conf,
        source=seat.source, explanation=explanation, action=action, rule=kind,
        evidence=evidence, blocks=blocks, severity=severity,
    )


def _occupancy_check(ctx: CheckContext, seat: SeatObservation) -> StationCheck:
    s, c, cfg = seat.seat_id, seat.occupancy_conf, ctx.config
    occluded = pol.seat_occlusion_reason(seat, cfg)
    action = f"Look at seat {s} and confirm whether it is occupied"
    if occluded:
        return _seat_make(ctx, seat, "occupancy", UNKNOWN, c, f"Occupancy of {s} unknown: {occluded}",
                          f"Clear the camera view of {s} or check the seat in person")
    if seat.occupancy == Occupancy.UNKNOWN:
        return _seat_make(ctx, seat, "occupancy", UNKNOWN, c, f"Occupancy of {s} could not be determined", action)
    if seat.occupancy == Occupancy.EMPTY:
        evidence = pol.rider_evidence(seat)
        if evidence:
            # Contradictory evidence is unknown, and unknown is never safe: treat the seat as
            # neither empty nor occupied so every occupancy-dependent check blocks.
            return _seat_make(ctx, seat, "occupancy", UNKNOWN, c,
                              f"Occupancy of {s} unknown: contradictory evidence: seat reported empty but rider "
                              f"evidence present ({', '.join(evidence)})", action)
    word = "occupied" if seat.occupancy == Occupancy.OCCUPIED else "empty"
    if not pol.conf_meets(c, cfg.confidence.occupancy_min_conf):
        return _seat_make(ctx, seat, "occupancy", UNKNOWN, c,
                          f"Seat {s} reads {word} but confidence {pol.fmt_conf(c)} is below "
                          f"{pol.fmt_conf(cfg.confidence.occupancy_min_conf)}", action)
    return _seat_make(ctx, seat, "occupancy", PASS, c, f"Seat {s} {word} (confidence {pol.fmt_conf(c)})", "")


def _restraint_check(ctx: CheckContext, seat: SeatObservation, occupied: bool, empty: bool) -> StationCheck:
    s, st, c, cfg = seat.seat_id, seat.restraint, seat.restraint_conf, ctx.config
    fix = f"Lower and lock the lap bar on {s}, then recheck"
    look = f"Check the lap bar on {s} in person"
    is_open = st in pol.OPEN_RESTRAINT_STATES

    if empty:
        policy = pol.empty_seat_restraint_status(cfg)
        if pol.restraint_passes(st, cfg) and pol.conf_meets(c, cfg.confidence.pass_min_conf):
            return _seat_make(ctx, seat, "restraint", PASS, c,
                              f"Empty seat {s}: lap bar {st.value} (confidence {pol.fmt_conf(c)})", "")
        what = f"lap bar {st.value}" if is_open else "lap bar state not verified"
        if policy == PASS:
            return _seat_make(ctx, seat, "restraint", PASS, c, f"Empty seat {s}: {what} (allowed by policy)", "")
        if policy == WARN:
            # An advisory (non-blocking) WARN is itself a claim about the seat: it needs a
            # confident restraint reading, like a PASS (H3). ``empty`` already required a
            # confident EMPTY occupancy (occupancy_min_conf, no rider evidence).
            if not pol.conf_meets(c, cfg.confidence.pass_min_conf):
                return _seat_make(ctx, seat, "restraint", UNKNOWN, c,
                                  f"Empty seat {s}: {what}, confidence {pol.fmt_conf(c)} below "
                                  f"{pol.fmt_conf(cfg.confidence.pass_min_conf)}; cannot verify", look)
            return _seat_make(ctx, seat, "restraint", WARN, c, f"Empty seat {s}: {what} (warning only)",
                              f"Close the lap bar on empty seat {s} if possible", blocks=False)
        if is_open:
            status = pol.hold_claim(c, cfg)
            return _seat_make(ctx, seat, "restraint", status, c,
                              f"Lap bar {st.value} on empty seat {s} (confidence {pol.fmt_conf(c)}); "
                              "policy requires all restraints closed", fix)
        return _seat_make(ctx, seat, "restraint", UNKNOWN, c,
                          f"Empty seat {s}: lap bar state not verified; policy requires all restraints closed", look)

    if is_open:
        status = pol.hold_claim(c, cfg)
        occ_note = "occupied seat" if occupied else "seat (occupancy unconfirmed)"
        if status == HOLD:
            return _seat_make(ctx, seat, "restraint", HOLD, c,
                              f"Lap bar {st.value} on {occ_note} {s} (confidence {pol.fmt_conf(c)})", fix)
        return _seat_make(ctx, seat, "restraint", UNKNOWN, c,
                          f"Possible {st.value.lower()} lap bar on {s} (low confidence {pol.fmt_conf(c)}) — "
                          "treat as unsafe until checked", look, severity=CRITICAL)
    if not occupied:
        return _seat_make(ctx, seat, "restraint", UNKNOWN, c,
                          f"Restraint on {s} cannot be judged: occupancy not confirmed", look)
    if st == RestraintState.UNKNOWN:
        return _seat_make(ctx, seat, "restraint", UNKNOWN, c, f"Lap bar state on occupied seat {s} not visible", look)
    if not pol.restraint_passes(st, cfg):
        return _seat_make(ctx, seat, "restraint", pol.hold_claim(c, cfg), c,
                          f"Lap bar {st.value} on occupied seat {s} is not an accepted secured state", fix)
    if pol.pass_claim(c, cfg) == UNKNOWN:
        return _seat_make(ctx, seat, "restraint", UNKNOWN, c,
                          f"Lap bar reads {st.value} on {s}, but confidence {pol.fmt_conf(c)} is below "
                          f"{pol.fmt_conf(cfg.confidence.pass_min_conf)}; cannot verify", look)
    return _seat_make(ctx, seat, "restraint", PASS, c,
                      f"Lap bar {st.value} on occupied seat {s} (confidence {pol.fmt_conf(c)})", "")


def _belt_check(ctx: CheckContext, seat: SeatObservation, occupied: bool, empty: bool) -> StationCheck:
    s, st, c, cfg = seat.seat_id, seat.belt, seat.belt_conf, ctx.config
    look = f"Check the seat belt on {s} in person"
    if not cfg.seat_policy.belt_required:
        return _seat_make(ctx, seat, "belt", NA, c, f"Seat belt not required on this ride ({s})", "")
    if empty:
        return _seat_make(ctx, seat, "belt", NA, c, f"Seat {s} empty; seat belt not applicable", "")
    if not occupied:
        return _seat_make(ctx, seat, "belt", UNKNOWN, c,
                          f"Seat belt on {s} cannot be judged: occupancy not confirmed", look)
    if st == BeltState.UNBUCKLED:
        status = pol.hold_claim(c, cfg)
        if status == HOLD:
            return _seat_make(ctx, seat, "belt", HOLD, c,
                              f"Seat belt UNBUCKLED on occupied seat {s} (confidence {pol.fmt_conf(c)})",
                              f"Buckle the seat belt on {s}, then recheck")
        return _seat_make(ctx, seat, "belt", UNKNOWN, c,
                          f"Possible unbuckled seat belt on {s} (low confidence {pol.fmt_conf(c)}) — "
                          "treat as unsafe until checked", look, severity=CRITICAL)
    if st == BeltState.BUCKLED:
        if pol.pass_claim(c, cfg) == PASS:
            return _seat_make(ctx, seat, "belt", PASS, c,
                              f"Seat belt BUCKLED on {s} (confidence {pol.fmt_conf(c)})", "")
        return _seat_make(ctx, seat, "belt", UNKNOWN, c,
                          f"Seat belt reads BUCKLED on {s}, but confidence {pol.fmt_conf(c)} is below "
                          f"{pol.fmt_conf(cfg.confidence.pass_min_conf)}", look)
    return _seat_make(ctx, seat, "belt", UNKNOWN, c, f"Seat belt on occupied seat {s} not visible", look)


def _posture_check(ctx: CheckContext, seat: SeatObservation, occupied: bool, empty: bool) -> StationCheck:
    s, p, c, cfg = seat.seat_id, seat.posture, seat.posture_conf, ctx.config
    bad_kps = [k.name for k in seat.keypoints
               if not (pol.valid_conf(k.confidence) and pol.finite(k.x) and pol.finite(k.y))]
    if bad_kps:
        return _seat_make(ctx, seat, "posture", UNKNOWN, c,
                          f"Posture on {s} not verified: malformed pose keypoints ({', '.join(bad_kps[:3])})",
                          f"Check the rider's posture on {s}")
    if empty:
        return _seat_make(ctx, seat, "posture", NA, c, f"Seat {s} empty; posture not applicable", "")
    cls = pol.posture_class(p, cfg)
    name = p.value.replace("_", " ").lower()
    if cls == pol.PostureClass.HOLD:
        # A reported blocking posture implies a rider, so it stands even if occupancy is unconfirmed.
        status = pol.hold_claim(c, cfg)
        if status == HOLD:
            return _seat_make(ctx, seat, "posture", HOLD, c,
                              f"Rider on {s} is {name} (confidence {pol.fmt_conf(c)})",
                              f"Ask the rider on {s} to sit upright with back against the seat, then recheck")
        return _seat_make(ctx, seat, "posture", UNKNOWN, c,
                          f"Possible unsafe posture on {s}: {name} (low confidence {pol.fmt_conf(c)}) — "
                          "treat as unsafe until checked", f"Check the rider's posture on {s}", severity=CRITICAL)
    look = f"Check the rider's posture on {s}"
    if not occupied:
        return _seat_make(ctx, seat, "posture", UNKNOWN, c,
                          f"Posture on {s} cannot be judged: occupancy not confirmed", look)
    if cls == pol.PostureClass.UNKNOWN:
        what = "rider not visible" if p.value == "MISSING" else "posture could not be determined"
        return _seat_make(ctx, seat, "posture", UNKNOWN, c, f"Occupied seat {s}: {what}", look)
    if cls == pol.PostureClass.WARN:
        if not pol.conf_meets(c, cfg.confidence.pass_min_conf):
            # A low-confidence "arms raised" is not evidence of anything safe (H3).
            return _seat_make(ctx, seat, "posture", UNKNOWN, c,
                              f"Rider on {s} may have {name}, but confidence {pol.fmt_conf(c)} is below "
                              f"{pol.fmt_conf(cfg.confidence.pass_min_conf)}; cannot verify", look)
        return _seat_make(ctx, seat, "posture", WARN, c, f"Rider on {s} has {name} (warning only)",
                          f"Remind the rider on {s} to keep hands and arms inside", blocks=False)
    if pol.pass_claim(c, cfg) == PASS:
        return _seat_make(ctx, seat, "posture", PASS, c,
                          f"Rider on {s} seated upright (confidence {pol.fmt_conf(c)})", "")
    return _seat_make(ctx, seat, "posture", UNKNOWN, c,
                      f"Rider on {s} reads upright, but confidence {pol.fmt_conf(c)} is below "
                      f"{pol.fmt_conf(cfg.confidence.pass_min_conf)}", look)


# --------------------------------------------------------------------------
# Station checks
# --------------------------------------------------------------------------


def gate_check(ctx: CheckContext, gate_id: str) -> StationCheck:
    cfg, obs = ctx.config, ctx.obs

    def mk(status: CheckStatus, conf: float | None, src: EvidenceSource, expl: str, action: str,
           severity: Severity | None = None, note: str | None = None) -> StationCheck:
        if conf is not None and not pol.valid_conf(conf):
            expl = f"{expl} — {pol.invalid_conf_note(conf)}"
        return ctx.make(check_id=f"station.gate.{gate_id}", name=f"Gate {gate_id}", scope=CheckScope.STATION,
                        kind="gate", subject_id=gate_id, status=status, confidence=conf, source=src,
                        explanation=expl, action=action, rule="gate", severity=severity,
                        evidence=EvidenceRef(frame_id=obs.frame_id, note=note) if note else None)

    look = f"Check gate {gate_id} in person and make sure it is closed"
    if gate_id not in {g.gate_id for g in ctx.camera.gates}:
        return mk(UNKNOWN, None, obs.source, f"Gate {gate_id} not observed by this camera — cannot verify "
                  f"(not covered by camera {ctx.camera.camera_id})", look, note=pol.NOT_OBSERVED_NOTE)
    found = [g for g in obs.gates if g.gate_id == gate_id]
    if not found:
        return mk(UNKNOWN, None, obs.source, f"Gate {gate_id} not observed by this camera — cannot verify "
                  "(no gate observation in this frame)", look, note=pol.NOT_OBSERVED_NOTE)
    results = []
    for g in found:
        c = g.confidence
        if pol.valid_conf(c) and c == 0.0:
            results.append(mk(UNKNOWN, c, g.source, f"Gate {gate_id} not observed by this camera — cannot verify "
                              "(confidence 0.00)", look, note=pol.NOT_OBSERVED_NOTE))
        elif g.state == GateState.CLOSED:
            st = pol.pass_claim(c, cfg)
            expl = (f"Gate {gate_id} CLOSED (confidence {pol.fmt_conf(c)})" if st == PASS else
                    f"Gate {gate_id} reads CLOSED but confidence {pol.fmt_conf(c)} is below "
                    f"{pol.fmt_conf(cfg.confidence.pass_min_conf)}")
            results.append(mk(st, c, g.source, expl, look))
        elif g.state == GateState.UNKNOWN:
            results.append(mk(UNKNOWN, c, g.source, f"Gate {gate_id} state could not be determined", look))
        else:
            st = pol.hold_claim(c, cfg)
            verb = {GateState.OPEN: "OPEN", GateState.CLOSING: "still CLOSING",
                    GateState.OBSTRUCTED: "OBSTRUCTED"}[g.state]
            if st == HOLD:
                action = (f"Clear the obstruction at gate {gate_id} and close it" if g.state == GateState.OBSTRUCTED
                          else f"Close gate {gate_id} and wait until it is fully closed")
                results.append(mk(HOLD, c, g.source, f"Gate {gate_id} {verb} (confidence {pol.fmt_conf(c)})", action))
            else:
                results.append(mk(UNKNOWN, c, g.source,
                                  f"Possible gate hazard: gate {gate_id} {verb} (low confidence "
                                  f"{pol.fmt_conf(c)}) — treat as unsafe until checked", look, severity=CRITICAL))
    return max(results, key=lambda ch: pol.STATUS_RANK[ch.status])


def restricted_zone_check(ctx: CheckContext) -> StationCheck:
    cfg, obs = ctx.config, ctx.obs
    zones = [z for z in ctx.camera.zones if z.zone_type == ZoneType.RESTRICTED]
    min_conf = cfg.loose_articles.thresholds.detect_min_conf

    def mk(status: CheckStatus, conf: float | None, expl: str, action: str, subject: str | None,
           ev: EvidenceRef | None = None) -> StationCheck:
        return ctx.make(check_id="station.restricted_zone", name="Restricted zone", scope=CheckScope.STATION,
                        kind="restricted_zone", subject_id=subject, status=status, confidence=conf,
                        source=obs.source, explanation=expl, action=action, rule="restricted_zone", evidence=ev)

    if not zones:
        return mk(UNKNOWN, None, f"No restricted zone configured for camera {ctx.camera.camera_id}; "
                  "dispatch envelope cannot be verified", "Check the dispatch envelope is clear in person", None)
    intruders: list[tuple[PersonObservation, str]] = []
    unverifiable: list[tuple[PersonObservation, str]] = []  # (person, why)
    for p in obs.persons:
        conf_ok = pol.valid_conf(p.confidence)
        if conf_ok and not pol.conf_meets(p.confidence, min_conf):
            continue  # valid low-confidence detection: below the detection floor
        b = p.bbox
        if not all(pol.finite(v) for v in (b.x1, b.y1, b.x2, b.y2)):
            unverifiable.append((p, "malformed bounding box"))
            continue
        fx, fy = foot_point(b)
        zone_id = next((z.zone_id for z in zones if point_in_polygon(fx, fy, z.polygon)), None)
        if zone_id is None:
            continue
        if not conf_ok:
            # A hazard detection whose confidence is malformed is unverifiable, never "no person".
            unverifiable.append((p, f"in {zone_id} with {pol.invalid_conf_note(p.confidence)}"))
            continue
        intruders.append((p, zone_id))
    if not intruders and unverifiable:
        names = "; ".join(f"{p.role.value.lower()} {p.track_id} {why}" for p, why in unverifiable)
        ev = EvidenceRef(frame_id=obs.frame_id, bboxes=[p.bbox for p, _ in unverifiable],
                         object_ids=[p.track_id for p, _ in unverifiable], note="unverifiable person detection")
        return mk(UNKNOWN, None, f"Restricted zone not verified: person detection unverifiable ({names})",
                  "Check the dispatch envelope is clear in person", None, ev)
    if not intruders:
        return mk(PASS, None, "No person detected in restricted zones "
                  f"({', '.join(z.zone_id for z in zones)})", "", None)
    zone_ids = list(dict.fromkeys(z for _, z in intruders))
    names = ", ".join(f"{p.role.value.lower()} {p.track_id}" for p, _ in intruders)
    ev = EvidenceRef(frame_id=obs.frame_id, bboxes=[p.bbox for p, _ in intruders],
                     object_ids=[p.track_id for p, _ in intruders], note="zones: " + ", ".join(zone_ids))
    return mk(HOLD, max(p.confidence for p, _ in intruders),
              f"Person in restricted zone {', '.join(zone_ids)}: {names} "
              f"(confidence {pol.fmt_conf(max(p.confidence for p, _ in intruders))})",
              f"Clear everyone out of {', '.join(zone_ids)} before dispatch", zone_ids[0], ev)


def train_alignment_check(ctx: CheckContext) -> StationCheck:
    cfg, t = ctx.config, ctx.obs.train

    def mk(status: CheckStatus, expl: str, action: str, severity: Severity | None = None,
           note: str | None = None) -> StationCheck:
        if status != NA and not pol.valid_conf(t.confidence):
            expl = f"{expl} — {pol.invalid_conf_note(t.confidence)}"
        return ctx.make(check_id="station.train_alignment", name="Train alignment", scope=CheckScope.STATION,
                        kind="train_alignment", subject_id=None, status=status, confidence=t.confidence,
                        source=t.source, explanation=expl, action=action, rule="train_alignment",
                        severity=severity, evidence=EvidenceRef(frame_id=ctx.obs.frame_id, note=note) if note else None)

    if not cfg.station_policy.require_train_alignment:
        return mk(NA, "Train alignment check disabled by station policy", "")
    if pol.valid_conf(t.confidence) and t.confidence == 0.0:
        return mk(UNKNOWN, "Train alignment not observed by this camera — cannot verify",
                  "Confirm train position at the station stop", note=pol.NOT_OBSERVED_NOTE)
    c = pol.fmt_conf(t.confidence)
    if t.present and t.aligned:
        if pol.pass_claim(t.confidence, cfg) == PASS:
            return mk(PASS, f"Train present and aligned (offset {t.offset_px:.0f} px, confidence {c})", "")
        return mk(UNKNOWN, f"Train reads aligned but confidence {c} is too low to verify",
                  "Confirm train position at the station stop")
    what = "Train not detected in station" if not t.present else f"Train misaligned by {t.offset_px:.0f} px"
    status = pol.hold_claim(t.confidence, cfg)
    if status == HOLD:
        return mk(HOLD, f"{what} (confidence {c})", "Bring the train to the correct stop position")
    return mk(UNKNOWN, f"Possible train position hazard: {what.lower()} (low confidence {c}) — treat as unsafe "
              "until checked", "Confirm train position at the station stop", severity=CRITICAL)


def operator_gesture_seen(obs: FrameObservation, cfg: RideConfig) -> PersonObservation | None:
    """An OPERATOR person with a confident VISUAL_CHECK gesture in this frame, if any."""
    for p in obs.persons:
        if (p.role == PersonRole.OPERATOR and p.gesture == OperatorGesture.VISUAL_CHECK
                and pol.conf_meets(p.gesture_conf, cfg.confidence.pass_min_conf)
                and pol.conf_meets(p.confidence, cfg.loose_articles.thresholds.detect_min_conf)):
            return p
    return None


def operator_visual_check(
    ctx: CheckContext, latched: bool, latch_frame: int | None = None, latch_track: str | None = None,
    latch_conf: float | None = None,
) -> StationCheck:
    def mk(status: CheckStatus, expl: str, action: str, conf: float | None, ev: EvidenceRef | None) -> StationCheck:
        return ctx.make(check_id="operator.visual_check", name="Operator visual check", scope=CheckScope.OPERATOR,
                        kind="operator", subject_id=latch_track, status=status, confidence=conf,
                        source=ctx.obs.source, explanation=expl, action=action, rule="operator", evidence=ev)

    if not ctx.config.station_policy.require_operator_visual_check:
        return mk(NA, "Operator visual check not required by station policy", "", None, None)
    if latched:
        ev = EvidenceRef(frame_id=latch_frame, object_ids=[latch_track] if latch_track else [])
        return mk(PASS, f"Operator visual check observed (operator {latch_track}, frame {latch_frame})",
                  "", latch_conf, ev)
    if not ctx.obs.loading_complete:
        return mk(UNKNOWN, "Operator visual check not observed: loading not complete yet",
                  "Finish loading, then walk the train and give the visual-check signal", None, None)
    return mk(UNKNOWN, "Operator visual check not observed",
              "Walk the train and give the visual-check signal to the camera", None, None)


# --------------------------------------------------------------------------
# Camera / model health
# --------------------------------------------------------------------------


def _health_make(ctx: CheckContext, cid: str, kind: str, name: str, status: CheckStatus,
                 expl: str, action: str) -> StationCheck:
    return ctx.make(check_id=cid, name=name, scope=CheckScope.CAMERA, kind=kind, subject_id=ctx.obs.camera_id,
                    status=status, confidence=None, source=EvidenceSource.SYSTEM_HEALTH, explanation=expl,
                    action=action, rule=kind)


def camera_freshness_check(ctx: CheckContext) -> StationCheck:
    obs, h, sh = ctx.obs, ctx.obs.health, ctx.config.system_health
    cam = obs.camera_id
    cid, name = f"camera.{cam}.freshness", f"Camera {cam} freshness"
    age = pol.frame_age_ms(ctx.now, h)
    problems: list[str] = []
    if cam != ctx.camera.camera_id or h.camera_id != cam:
        problems.append(f"frame from camera {cam}/{h.camera_id}, expected {ctx.camera.camera_id}")
    if h.status in (CameraStatus.STALE, CameraStatus.FAILED):
        problems.append(f"camera reports {h.status.value}" + (f" ({h.error})" if h.error else ""))
    if pol.exceeds(age, sh.stale_frame_timeout_ms):
        problems.append(f"last frame is {age:.0f} ms old (limit {sh.stale_frame_timeout_ms:.0f} ms)")
    elif age < -sh.stale_frame_timeout_ms:
        problems.append(f"frame timestamp is {-age:.0f} ms in the future (clock error)")
    if not (pol.finite(h.fps) and pol.meets(h.fps, sh.min_fps)):
        problems.append(f"frame rate {h.fps:.1f} fps below {sh.min_fps:.1f} fps")
    if problems:
        return _health_make(ctx, cid, "camera_freshness", name, FAULT, f"Camera {cam} FAULT: " + "; ".join(problems),
                            f"Restore camera {cam} feed; dispatch stays blocked until fresh frames arrive")
    return _health_make(ctx, cid, "camera_freshness", name, PASS,
                        f"Camera {cam} live ({h.fps:.1f} fps, frame age {max(age, 0):.0f} ms)", "")


def camera_quality_check(ctx: CheckContext) -> StationCheck:
    h, sh, cam = ctx.obs.health, ctx.config.system_health, ctx.obs.camera_id
    cid, name = f"camera.{cam}.quality", f"Camera {cam} image quality"
    problems: list[str] = []
    if not pol.conf_meets(h.lighting_score, sh.min_lighting_score):
        problems.append(f"lighting {pol.fmt_conf(h.lighting_score)} below {pol.fmt_conf(sh.min_lighting_score)}")
    if not pol.valid_conf(h.global_occlusion) or pol.exceeds(h.global_occlusion, sh.max_global_occlusion):
        problems.append(f"{pol.pct(h.global_occlusion)} of view blocked (limit {pol.pct(sh.max_global_occlusion)})")
    if problems:
        return _health_make(ctx, cid, "camera_quality", name, UNKNOWN,
                            f"Camera {cam} image unreliable: " + "; ".join(problems),
                            "Restore station lighting / clear the camera view, or verify the train manually")
    return _health_make(ctx, cid, "camera_quality", name, PASS,
                        f"Camera {cam} image quality OK (lighting {pol.fmt_conf(h.lighting_score)})", "")


def model_health_check(ctx: CheckContext) -> StationCheck:
    h = ctx.obs.health
    if not h.model_available:
        return _health_make(ctx, "model.health", "model_health", "Detection model health", FAULT,
                            f"Detection model {h.model_name} unavailable" + (f": {h.error}" if h.error else ""),
                            "Install / restore the detection model (see setup instructions); dispatch blocked")
    return _health_make(ctx, "model.health", "model_health", "Detection model health", PASS,
                        f"Detection model {h.model_name} {h.model_version} available", "")


def frame_unusable_reason(ctx: CheckContext) -> str | None:
    """Why this frame must not count as temporal evidence (C1), or None if it is usable.

    A frame is usable only if camera freshness, image quality and model health all PASS
    (which includes: the frame comes from the evaluator's own camera). Unusable frames may
    still *raise* hazards, but they never advance PASS streaks, the operator visual-check
    latch, loose-article escalation/clear counters or "item gone" evidence.
    """
    problems = [c.explanation for c in (camera_freshness_check(ctx), camera_quality_check(ctx),
                                        model_health_check(ctx)) if c.status != PASS]
    return "; ".join(problems) if problems else None


# --------------------------------------------------------------------------
# Fail-safe stand-ins for loose-article checks
# --------------------------------------------------------------------------


def failsafe_article_checks(ctx: CheckContext, reason: str, seat_ids: list[str] | None = None,
                            include_platform: bool = True) -> list[StationCheck]:
    """UNKNOWN (blocking) loose-article checks used when the engine is missing or failed."""
    out: list[StationCheck] = []
    for s in ctx.config.seat_ids() if seat_ids is None else seat_ids:
        out.append(ctx.make(
            check_id=seat_check_id(s, "loose_article"), name=f"Loose articles {s}", scope=CheckScope.SEAT,
            kind="loose_article", subject_id=s, status=UNKNOWN, confidence=None, source=ctx.obs.source,
            explanation=f"Loose articles on {s} not verified: {reason}",
            action=f"Check {s} for loose articles in person", rule="loose_article"))
    if include_platform:
        out.append(ctx.make(
            check_id="station.platform_objects", name="Platform objects", scope=CheckScope.STATION,
            kind="platform_objects", subject_id=None, status=UNKNOWN, confidence=None, source=ctx.obs.source,
            explanation=f"Platform objects not verified: {reason}",
            action="Check the platform and dispatch envelope for objects in person", rule="platform_objects"))
    return out


def compute_station_checks(
    ctx: CheckContext, latched: bool = False, latch_frame: int | None = None,
    latch_track: str | None = None, latch_conf: float | None = None,
) -> list[StationCheck]:
    """All evaluator-owned raw checks (everything except loose-article engine checks)."""
    out = [camera_freshness_check(ctx), model_health_check(ctx), camera_quality_check(ctx)]
    out.append(restricted_zone_check(ctx))
    out.extend(gate_check(ctx, g) for g in ctx.config.station_policy.gate_ids)
    out.append(train_alignment_check(ctx))
    out.append(operator_visual_check(ctx, latched, latch_frame, latch_track, latch_conf))
    by_seat: dict[str, list[SeatObservation]] = {}
    for so in ctx.obs.seats:
        by_seat.setdefault(so.seat_id, []).append(so)
    for s in ctx.config.seat_ids():
        out.extend(seat_checks(ctx, s, by_seat.get(s, [])))
    return out
