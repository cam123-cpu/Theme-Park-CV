"""Deterministic scenario harness: SimulatorSource -> StationEvaluator -> StationStateMachine.

No wall clock drives the system: every frame is produced by ``SimulatorSource.step()`` and
evaluated with ``now = source.sim_time`` (same pattern as tests/simulator/test_scenarios_e2e.py).
Wall time is only *measured* (per-evaluate latency).

Per frame the harness
  1. steps the simulator and evaluates the observation,
  2. executes scripted ``operator_action`` events (evaluator.apply_operator_action, then
     ``resolve_article`` on the simulator, exactly like the RunManager does),
  3. feeds the result to the state machine (``on_evaluation`` + ``tick``),
  4. optionally plays a "presenter" operator who presses CONFIRM_CLEAR whenever it is
     available, so READY can be measured,
  5. computes a ground-truth hazard set from the simulator world (never shown to the
     evaluator) and records a compact :class:`FrameRec`.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from . import ensure_backend_on_path

ensure_backend_on_path()

from app.domain.evaluator import StationEvaluator  # noqa: E402
from app.domain.models import (  # noqa: E402
    ArticleLocation,
    ArticleTrackStatus,
    BeltState,
    CheckStatus,
    DispatchDecision,
    EvaluationResult,
    GateState,
    OperatorAction,
    OperatorActionType,
    RideConfig,
    RunMode,
    ScenarioDefinition,
    StationState,
    ZoneType,
)
from app.domain.policies import point_in_polygon  # noqa: E402
from app.domain.state_machine import StationStateMachine  # noqa: E402
from app.fusion import create_evaluator  # noqa: E402
from app.simulator import SimulatorSource  # noqa: E402

DT = SimulatorSource.DT
RESOLUTION = {
    OperatorActionType.GUEST_SECURED_ITEM: "secured",
    OperatorActionType.OPERATOR_REMOVED_ITEM: "removed",
}
APPROVED = {ArticleLocation.STORAGE_BIN, ArticleLocation.ZIPPERED_POUCH, ArticleLocation.LOCKER}
IN_SEAT_LOCATIONS = {
    ArticleLocation.HAND, ArticleLocation.LAP, ArticleLocation.FEET, ArticleLocation.HEAD,
    ArticleLocation.OPEN_BAG, ArticleLocation.OPEN_POCKET, ArticleLocation.HANGING,
    ArticleLocation.ZIPPERED_POUCH, ArticleLocation.SEAT_UNSPECIFIED, ArticleLocation.UNKNOWN,
}
OPEN_TRACK = {ArticleTrackStatus.HOLD, ArticleTrackStatus.RECHECK, ArticleTrackStatus.PENDING_WARNING}
BAD = {DispatchDecision.HOLD, DispatchDecision.FAULT}


def blocking_ids(result: EvaluationResult) -> set[str]:
    ids = {r.check_id for r in result.blocking_reasons}
    ids |= {c.check_id for c in result.checks
            if c.blocks_dispatch and c.status not in (CheckStatus.PASS, CheckStatus.NOT_APPLICABLE)}
    return ids


def expects_hold(sc: ScenarioDefinition) -> bool:
    return sc.expected.decision != DispatchDecision.CLEAR or any(
        cp.get("decision") != "CLEAR" for cp in sc.checkpoints)


def first_fault_event_t(sc: ScenarioDefinition) -> float | None:
    ts = [e.t for e in sc.timeline if e.action != "operator_action"]
    return min(ts) if ts else None


@dataclass
class FrameRec:
    t: float
    frame_id: int
    decision: str
    state: str
    confirmed: bool
    can_dispatch: bool
    pending_article: bool
    blocking: frozenset[str]
    hazard: tuple[str, ...]
    hazard_age: float | None  # seconds since the current continuous hazard began
    hazard_budget: float  # allowed detection latency for this hazard (by design)
    processing_ms: float
    wall_ms: float


@dataclass
class ArticleObj:
    object_id: str
    cls: str
    first_seen: float
    gt_seats: set[str] = field(default_factory=set)
    first_warning: float | None = None
    first_hold: float | None = None
    resolution_t: float | None = None
    resolution_kind: str | None = None
    cleared_t: float | None = None
    truth_unsecured_frames: int = 0
    truth_secured_frames: int = 0
    held_frames: int = 0
    final_status: str | None = None
    final_seat: str | None = None
    final_candidates: list[str] = field(default_factory=list)


@dataclass
class ArticleStats:
    objects: dict[str, ArticleObj] = field(default_factory=dict)
    assoc_total: int = 0
    assoc_correct: int = 0
    assoc_wrong: int = 0
    assoc_ambiguous: int = 0
    assoc_ambiguous_contains_truth: int = 0
    assoc_unassociated: int = 0
    assoc_in_transit_excluded: int = 0
    ambiguous_frames: int = 0
    ambiguous_all_candidates_blocking: int = 0


@dataclass
class RunResult:
    scenario_id: str
    seed: int
    frames: list[FrameRec]
    checkpoints: list[tuple[dict[str, Any], FrameRec]]
    final: FrameRec
    final_checks: dict[str, str]
    check_counts: Counter
    rejected_actions: list[str]
    articles: ArticleStats
    injected_at: float | None = None


def _hazards(src: SimulatorSource, frame, cfg: RideConfig, use_faults: bool) -> list[str]:
    """Ground-truth reasons why dispatch would be unsafe *or unverifiable* right now."""
    w = src.world
    gt = frame.ground_truth
    out: list[str] = []
    if use_faults:
        # person:* faults are registered when the guest *starts* walking; the hazard is judged
        # geometrically below (foot point inside a RESTRICTED zone), like every other truth item.
        # view:* faults degrade one camera angle of a multi-camera station (glare, a frozen angle, a
        # mis-read, the operator standing in front of one camera); they are sensing faults, not
        # hazards: the fused decision must still be right on the truth items below.
        out += [f"fault:{k}" for k in w.faults if not k.startswith(("person:", "view:"))]
    for pid, person in w.persons.items():
        for z in src.camera.zones:
            if z.zone_type == ZoneType.RESTRICTED and point_in_polygon(person.x, person.y, z.polygon):
                out.append(f"truth:person:{pid}:in:{z.zone_id}")
    pass_states = set(cfg.seat_policy.restraint_pass_states)
    blocking_postures = set(cfg.seat_policy.blocking_postures)
    for sid, st in gt.seat_truth.items():
        if st["occupancy"] != "OCCUPIED":
            continue
        if st["restraint"] not in {p.value for p in pass_states}:
            out.append(f"truth:{sid}:restraint={st['restraint']}")
        if cfg.seat_policy.belt_required and st["belt"] == BeltState.UNBUCKLED.value:
            out.append(f"truth:{sid}:belt=UNBUCKLED")
        if st["posture"] in {p.value for p in blocking_postures}:
            out.append(f"truth:{sid}:posture={st['posture']}")
    for oid, state in gt.article_states.items():
        art = w.articles.get(oid)
        if art is None or art.removing:
            continue  # removed / being carried away by the operator (not observed)
        if state.value == "UNSECURED" and art.location != ArticleLocation.STORAGE_BIN:
            out.append(f"truth:article:{oid}")
    for g, s in w.gates.items():
        if s != GateState.CLOSED:
            out.append(f"truth:gate:{g}={s.value}")
    return sorted(set(out))


def _budget(hazard: list[str], cfg: RideConfig) -> float:
    """Detection latency allowed by design. A frozen camera only becomes provably stale after
    ``stale_frame_timeout_ms``; every other hazard must be caught on the frame it appears."""
    if hazard and all(h in ("fault:camera:freeze",) for h in hazard):
        return cfg.system_health.stale_frame_timeout_ms / 1000.0 + DT + 1e-6
    return 1e-6


class _ArticleAccumulator:
    def __init__(self) -> None:
        self.s = ArticleStats()

    def frame(self, src: SimulatorSource, frame, result: EvaluationResult, now: float) -> None:
        obs = frame.observation
        s = self.s
        gt_states = frame.ground_truth.article_states
        by_src = {}
        for tr in result.articles:
            if tr.source_object_id:
                by_src.setdefault(tr.source_object_id, []).append(tr)
        checks = {c.check_id: c for c in result.checks}
        for a in obs.articles:
            oid = a.track_hint or a.observation_id
            o = s.objects.get(oid)
            if o is None:
                o = s.objects[oid] = ArticleObj(object_id=oid, cls=a.article_class.value, first_seen=now)
            if a.ground_truth_seat_id:
                o.gt_seats.add(a.ground_truth_seat_id)
            # association scoring: in-seat objects with a true owner, tracks observed this frame
            if a.ground_truth_seat_id and a.observed_location in IN_SEAT_LOCATIONS:
                art = src.world.articles.get(oid)
                if art is not None and art.moving:
                    s.assoc_in_transit_excluded += 1  # being carried to the bin / operator
                    continue
                trs = [t for t in by_src.get(oid, []) if abs(t.last_seen - now) < 1e-6]
                if trs:
                    t = trs[0]
                    s.assoc_total += 1
                    if t.seat_id == a.ground_truth_seat_id:
                        s.assoc_correct += 1
                    elif t.seat_id is None and len(t.candidate_seats) > 1:
                        s.assoc_ambiguous += 1
                        if a.ground_truth_seat_id in t.candidate_seats:
                            s.assoc_ambiguous_contains_truth += 1
                    elif t.seat_id is None:
                        s.assoc_unassociated += 1
                    else:
                        s.assoc_wrong += 1
        for tr in result.articles:
            if len(tr.candidate_seats) > 1 and tr.seat_id is None and tr.status in OPEN_TRACK:
                s.ambiguous_frames += 1
                ok = all(
                    (c := checks.get(f"seat.{seat}.loose_article")) is not None and c.blocks_dispatch
                    for seat in tr.candidate_seats)
                s.ambiguous_all_candidates_blocking += int(ok)
        # resolution events
        for ev in frame.events:
            oid, kind = None, None
            if ev.get("kind") == "scenario_event" and ev.get("action") in ("move_article", "remove_article"):
                params = ev.get("params") or {}
                if ev["action"] == "remove_article" or ArticleLocation(params.get("to")) in APPROVED:
                    oid, kind = params.get("object_id"), ev["action"]
            elif ev.get("kind") == "operator_action" and ev.get("target_object_id"):
                oid, kind = ev["target_object_id"], ev["action_type"]
            if oid and oid in s.objects and s.objects[oid].resolution_t is None:
                s.objects[oid].resolution_t, s.objects[oid].resolution_kind = now, kind
        w = src.world
        for oid, o in s.objects.items():
            trs = by_src.get(oid, [])
            statuses = {t.status for t in trs}
            if o.first_warning is None and statuses & {ArticleTrackStatus.PENDING_WARNING, ArticleTrackStatus.HOLD}:
                o.first_warning = now
            if ArticleTrackStatus.HOLD in statuses:
                o.held_frames += 1
                if o.first_hold is None:
                    o.first_hold = now
            if o.resolution_t is not None and o.cleared_t is None and not (statuses & OPEN_TRACK):
                o.cleared_t = now
            art = w.articles.get(oid)
            st = gt_states.get(oid)
            if art is not None and not art.removing and st is not None:
                if st.value == "UNSECURED":
                    o.truth_unsecured_frames += 1
                else:
                    o.truth_secured_frames += 1
            if trs:
                o.final_status = trs[0].status.value
                o.final_seat = trs[0].seat_id
                o.final_candidates = list(trs[0].candidate_seats)


def _execute_operator_action(src, ev: StationEvaluator, event: dict[str, Any], result: EvaluationResult,
                             now: float, rejected: list[str]) -> None:
    action_type = OperatorActionType(event["action_type"])
    target = event.get("target_object_id")
    track = next((t for t in result.articles if t.source_object_id == target), None)
    action = OperatorAction(action_type=action_type, timestamp=now,
                            target_id=track.track_id if track is not None else target,
                            reason=event.get("reason"))
    res = ev.apply_operator_action(action, now)
    if not res.accepted:
        rejected.append(f"t={now:.1f} {action_type.value}: {res.message}")
        return
    if action_type in RESOLUTION and target:
        ctl = src.apply_control({"type": "resolve_article", "object_id": target,
                                 "resolution": RESOLUTION[action_type]}, now)
        if not ctl.get("ok"):
            rejected.append(f"t={now:.1f} resolve_article {target}: {ctl.get('message')}")


def run_scenario(
    config: RideConfig,
    scenarios: dict[str, ScenarioDefinition],
    sid: str,
    seed: int | None = None,
    *,
    confirm: bool = True,
    duration_s: float | None = None,
    injections: list[tuple[float, dict[str, Any]]] | None = None,
    hazard_from_faults: bool | None = None,
) -> RunResult:
    sc = scenarios[sid]
    src = SimulatorSource(config, sid, seed=seed, scenarios=scenarios)
    # Same evaluator the runtime uses: multi-camera fusion when the config lists several
    # simulated cameras, otherwise the single-camera StationEvaluator.
    ev = create_evaluator(config, config.primary_camera_simulator, RunMode.SIMULATOR)
    multi = getattr(ev, "multi_camera", False)
    sm = StationStateMachine(config)
    use_faults = expects_hold(sc) if hazard_from_faults is None else hazard_from_faults
    pending_cps = sorted(sc.checkpoints, key=lambda c: c["t"])
    inj = sorted(injections or [], key=lambda x: x[0])
    frames: list[FrameRec] = []
    seen: list[tuple[dict[str, Any], FrameRec]] = []
    counts: Counter = Counter()
    rejected: list[str] = []
    arts = _ArticleAccumulator()
    hazard_onset: float | None = None
    injected_at: float | None = None
    result: EvaluationResult | None = None
    n = int(round((duration_s or sc.duration_s) / DT))
    for _ in range(n):
        while inj and src.sim_time >= inj[0][0] - 1e-6:
            _, cmd = inj.pop(0)
            ctl = src.apply_control(cmd, src.sim_time)
            if not ctl.get("ok"):
                rejected.append(f"t={src.sim_time:.1f} inject {cmd}: {ctl.get('message')}")
            if injected_at is None:
                injected_at = round(src.sim_time + DT, 6)  # visible from the next frame
        frame = src.step()
        now = src.sim_time
        w0 = time.perf_counter()
        result = (ev.evaluate(frame.observation, now, frame.extra_observations) if multi
                  else ev.evaluate(frame.observation, now))
        wall_ms = (time.perf_counter() - w0) * 1000.0
        for event in frame.events:
            if event.get("kind") == "operator_action":
                _execute_operator_action(src, ev, event, result, now, rejected)
        sm.on_evaluation(result, frame.observation.loading_complete, now)
        sm.tick(now)
        src.on_station_state(sm.state, now)
        if confirm and sm.available_actions(result, now).can_confirm:
            r, _ = sm.on_operator_action(
                OperatorAction(action_type=OperatorActionType.CONFIRM_CLEAR, timestamp=now,
                               operator_id="eval-presenter"), result, now)
            if not r.accepted:  # pragma: no cover - would be a contract inconsistency
                rejected.append(f"t={now:.1f} CONFIRM_CLEAR: {r.message}")
        acts = sm.available_actions(result, now)
        hz = _hazards(src, frame, config, use_faults)
        if hz and hazard_onset is None:
            hazard_onset = now
        elif not hz:
            hazard_onset = None
        for c in result.checks:
            counts[(c.kind, c.status.value)] += 1
        arts.frame(src, frame, result, now)
        rec = FrameRec(
            t=now, frame_id=result.frame_id, decision=result.decision.value, state=sm.state.value,
            confirmed=sm.operator_confirmed, can_dispatch=acts.can_dispatch,
            pending_article=any(p.startswith("article:") for p in result.pending_warnings),
            blocking=frozenset(blocking_ids(result)), hazard=tuple(hz),
            hazard_age=(now - hazard_onset) if hazard_onset is not None else None,
            hazard_budget=_budget(hz, config), processing_ms=result.processing_ms, wall_ms=wall_ms,
        )
        frames.append(rec)
        while pending_cps and now >= pending_cps[0]["t"] - 1e-6:
            seen.append((pending_cps.pop(0), rec))
    assert result is not None
    return RunResult(
        scenario_id=sid, seed=src.seed, frames=frames, checkpoints=seen, final=frames[-1],
        final_checks={c.check_id: c.status.value for c in result.checks}, check_counts=counts,
        rejected_actions=rejected, articles=arts.s, injected_at=injected_at,
    )


__all__ = [
    "BAD", "DT", "FrameRec", "RunResult", "ArticleStats", "ArticleObj", "blocking_ids", "expects_hold",
    "first_fault_event_t", "run_scenario", "StationState",
]
