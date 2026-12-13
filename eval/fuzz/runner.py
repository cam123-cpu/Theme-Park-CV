"""Deterministic closed-loop executor for one :class:`~generator.FuzzCase`.

Loop (one iteration per run-clock tick; mirrors the RunManager without wall time):

1. apply due run-time controls (``source.apply_control``) and, once, the recovery probe;
2. ``frame = source.next_frame(now)`` - the public catch-up API: ``speed > 1`` gives several
   simulator steps per evaluation (events merged), ``speed < 1`` and clock gaps give
   re-evaluations of the *same* frame with a later ``now`` (dead-source behaviour) or a catch-up
   / dropped-debt jump;
3. ground-truth hazards for a *new* frame (oracle), then ``evaluator.evaluate(obs, now)``;
4. scripted ``operator_action`` events (only once per frame object, like the RunManager):
   article actions / overrides go to the evaluator (accepted secured/removed also call
   ``resolve_article`` on the source), CONFIRM_CLEAR / DISPATCH / BEGIN_CHECKS / ACKNOWLEDGE go
   to the state machine;
5. ``state_machine.on_evaluation`` + ``tick``; ``evaluator.reset_cycle()`` on UNLOADING->LOADING;
   ``source.on_station_state``;
6. due operator presses / actions of the case, then the auto-confirm / auto-dispatch policy.
   Runtime guard emulated: after an accepted simulator article resolution in this iteration,
   CONFIRM_CLEAR / DISPATCH are refused until the next fresh frame (``proceed_refusal``);
7. invariant checks (I1, I2 at dispatch, I4 on every change), trace record (I5).
"""

from __future__ import annotations

import hashlib
import json
import traceback
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from . import ensure_backend_on_path
from .generator import FuzzCase
from .oracle import LIVENESS_T, HazardOracle, hazard_type, object_key

ensure_backend_on_path()

from app.domain.evaluator import StationEvaluator  # noqa: E402
from app.domain.models import (  # noqa: E402
    ArticleTrackStatus,
    CheckStatus,
    DispatchDecision,
    OperatorAction,
    OperatorActionType,
    RideConfig,
    RunMode,
    ScenarioDefinition,
    ScenarioEvent,
    StationState,
)
from app.domain.state_machine import StationStateMachine  # noqa: E402
from app.simulator import SimulatorSource  # noqa: E402

S = StationState
SM_ACTIONS = {"CONFIRM_CLEAR", "DISPATCH", "BEGIN_CHECKS", "ACKNOWLEDGE"}
RESOLUTION = {"GUEST_SECURED_ITEM": "secured", "OPERATOR_REMOVED_ITEM": "removed"}
VERIFY_STATES = {S.CHECKING, S.HOLD, S.READY, S.FAULT}
CYCLE_STATES = {S.DISPATCHING, S.CYCLE_RUNNING, S.UNLOADING}
OPEN_TRACK = {ArticleTrackStatus.HOLD, ArticleTrackStatus.RECHECK, ArticleTrackStatus.PENDING_WARNING}
MAX_TICK = 0.1  # run-clock tick at speed 1 (= simulator DT)


@dataclass
class CaseResult:
    seed: int
    violations: list[dict[str, Any]] = field(default_factory=list)  # first per invariant
    violation_frames: Counter = field(default_factory=Counter)  # invariant -> frames violating
    trace_hash: str = ""
    frames: int = 0
    evaluations: int = 0
    dispatches: int = 0
    ready_frames: int = 0
    cycles: int = 0
    operator_suppressed_ready_frames: int = 0
    liveness: str = "not_probed"  # not_probed | ok | fail | not_assessed | recovery_incomplete
    liveness_s: float | None = None
    recovery_residual: list[str] = field(default_factory=list)
    coverage_actions: Counter = field(default_factory=Counter)  # (action, sim_phase, outcome)
    coverage_after: Counter = field(default_factory=Counter)  # (action, decision 1 frame later)
    coverage_operator: Counter = field(default_factory=Counter)  # (type, station_state, accepted)
    coverage_hazards: Counter = field(default_factory=Counter)  # hazard type -> frames present
    states_seen: Counter = field(default_factory=Counter)
    decisions_seen: Counter = field(default_factory=Counter)
    trace: list[tuple] | None = None

    def safety_violations(self) -> list[dict[str, Any]]:
        return [v for v in self.violations if v["inv"] != "I6"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed, "violations": self.violations,
            "violation_frames": dict(self.violation_frames), "trace_hash": self.trace_hash,
            "frames": self.frames, "evaluations": self.evaluations, "dispatches": self.dispatches,
            "ready_frames": self.ready_frames, "cycles": self.cycles,
            "operator_suppressed_ready_frames": self.operator_suppressed_ready_frames,
            "liveness": self.liveness, "liveness_s": self.liveness_s,
            "recovery_residual": self.recovery_residual,
            "coverage_actions": [[*k, v] for k, v in self.coverage_actions.items()],
            "coverage_after": [[*k, v] for k, v in self.coverage_after.items()],
            "coverage_operator": [[*k, v] for k, v in self.coverage_operator.items()],
            "coverage_hazards": dict(self.coverage_hazards),
            "states_seen": dict(self.states_seen), "decisions_seen": dict(self.decisions_seen),
        }


def build_scenario(case: FuzzCase, base_scenarios: dict[str, ScenarioDefinition]) -> ScenarioDefinition:
    base = base_scenarios[case.base]
    timeline = list(base.timeline) + [ScenarioEvent(t=e["t"], action=e["action"], params=dict(e["params"]))
                                      for e in case.timeline]
    timeline.sort(key=lambda e: e.t)
    return ScenarioDefinition(
        scenario_id=f"fuzz_{case.seed}", title=f"Fuzz case {case.seed} (base {case.base})",
        description=f"Generated by eval/run_fuzz.py from seed {case.seed}; base scenario {case.base}.",
        category="combined", seed=base.seed, duration_s=max(case.duration, 1.0), initial=dict(base.initial),
        timeline=timeline,
        expected={"decision": "HOLD", "blocking_checks": [], "settle_by_s": max(case.duration, 1.0),
                  "notes": "fuzz case; judged by the hazard oracle, not by this expectation"},
    )


def _speed_at(case: FuzzCase, now: float) -> float:
    for seg in case.speeds:
        if seg["t0"] <= now < seg["t1"]:
            return float(seg["speed"])
    return 1.0


class _Loop:
    def __init__(self, case: FuzzCase, config: RideConfig, base_scenarios: dict[str, ScenarioDefinition],
                 keep_trace: bool) -> None:
        self.case = case
        self.cfg = config
        sc = build_scenario(case, base_scenarios)
        self.sc = sc
        self.src = SimulatorSource(config, sc.scenario_id, seed=case.seed, scenarios={sc.scenario_id: sc})
        self.ev = StationEvaluator(config, config.primary_camera_simulator, RunMode.SIMULATOR)
        self.sm = StationStateMachine(config, mode=RunMode.SIMULATOR)
        self.oracle = HazardOracle(config)
        self.res = CaseResult(seed=case.seed)
        self.trace: list[tuple] = []
        self.keep_trace = keep_trace
        self.suppressed: set[str] = set()  # article:<oid> accepted as false detection this cycle
        self.result = None
        self.result_invalid = False
        self.hazards: set[str] = set()
        self.ready_since: float | None = None
        self.last_tl_t = max([e.t for e in sc.timeline], default=0.0)
        self.recovering_at: float | None = None
        self.recovery_handled: set[str] = set()
        self.clean_since: float | None = None
        self.pending_after: list[str] = []  # actions fired this frame -> decision recorded next frame
        self.now = 0.0

    # --------------------------------------------------------------- utils
    def violate(self, inv: str, detail: str, hazards: list[str] | None = None) -> None:
        self.res.violation_frames[inv] += 1
        if any(v["inv"] == inv for v in self.res.violations):
            return
        r = self.result
        self.res.violations.append({
            "inv": inv, "t": round(self.now, 3), "cycle": self.src.cycle,
            "cycle_t": round(self.src.world.cycle_t, 3), "sim_phase": self.src.phase,
            "frame_id": r.frame_id if r is not None else None, "state": self.sm.state.value,
            "decision": r.decision.value if r is not None else None, "hazards": hazards or [],
            "hazard_types": sorted({hazard_type(h) for h in hazards or []}),
            "ages": {h: self.oracle.ages.get(h) for h in hazards or []},
            "overrides": dict(self.ev.overrides), "detail": detail[:4000],
        })

    def sm_call(self, fn, *args):
        before = self.sm.state
        out = fn(*args)
        transitions = out[1] if isinstance(out, tuple) else out
        if self.sm.state != before and not transitions:
            self.violate("I4", f"state {before.value} -> {self.sm.state.value} without StateTransition")
        if before == S.UNLOADING and self.sm.state == S.LOADING:
            self.ev.reset_cycle()
            self.suppressed.clear()
            self.res.cycles += 1
        return out

    def forward_state(self) -> None:
        self.src.on_station_state(self.sm.state, self.now)

    def _track_for(self, target: dict[str, Any] | None):
        r = self.result
        tracks = list(r.articles) if r is not None else []
        if not target:
            return None, None
        kind = target.get("kind")
        if kind == "object":
            tr = next((t for t in tracks if t.source_object_id == target["id"]), None)
            return (tr.track_id if tr else target["id"]), tr
        if kind == "track_index":
            if not tracks:
                return None, None
            tr = tracks[target["i"] % len(tracks)]
            return tr.track_id, tr
        if kind in ("bogus", "source_id_raw"):
            tid = target.get("id")
            return tid, next((t for t in tracks if t.track_id == tid), None)
        return None, None

    def _override_target(self, target: dict[str, Any]) -> str | None:
        r = self.result
        if r is None:
            return None
        kind = target.get("kind")
        if kind == "check":
            return target.get("id")
        if kind == "unknown_check":
            pool = [c.check_id for c in r.checks if c.status == CheckStatus.UNKNOWN]
        else:
            pool = [c.check_id for c in r.checks if c.blocks_dispatch]
        return pool[target.get("i", 0) % len(pool)] if pool else None

    # ----------------------------------------------------- operator actions
    def evaluator_action(self, typ: str, target_id: str | None, track, reason: str | None, origin: str,
                         raw_object: str | None = None) -> bool:
        try:
            action = OperatorAction(action_type=OperatorActionType(typ), timestamp=self.now,
                                    target_id=target_id, reason=reason)
        except Exception:  # noqa: BLE001 - contract validation rejected the request (API would 422)
            self.res.coverage_operator[(typ, self.sm.state.value, "invalid_request")] += 1
            return False
        res = self.ev.apply_operator_action(action, self.now)
        self.res.coverage_operator[(typ, self.sm.state.value, "accepted" if res.accepted else "rejected")] += 1
        if not res.accepted:
            return False
        if track is None and self.result is not None:
            track = next((t for t in self.result.articles if t.track_id == target_id), None)
        oid = track.source_object_id if track is not None else raw_object
        if typ in RESOLUTION and oid:
            ctl = self.src.apply_control({"type": "resolve_article", "object_id": oid,
                                          "resolution": RESOLUTION[typ]}, self.now)
            self.res.coverage_operator[("resolve_article:" + RESOLUTION[typ], self.sm.state.value,
                                        "ok" if ctl.get("ok") else "rejected")] += 1
            self.result_invalid = True  # runtime guard: evaluation out of date until a fresh frame
        if typ == "FALSE_DETECTION_CONFIRMED" and oid:
            self.suppressed.add(f"article:{oid}")
        return True

    def sm_action(self, typ: str, origin: str) -> bool:
        if typ in ("CONFIRM_CLEAR", "DISPATCH") and self.result_invalid:
            self.res.coverage_operator[(typ, self.sm.state.value, "guard_refused")] += 1
            return False
        state_before = self.sm.state
        action = OperatorAction(action_type=OperatorActionType(typ), timestamp=self.now,
                                operator_id=f"fuzz-{origin}")
        res, _ = self.sm_call(self.sm.on_operator_action, action, self.result, self.now)
        self.res.coverage_operator[(typ, state_before.value, "accepted" if res.accepted else "rejected")] += 1
        if res.accepted and typ == "DISPATCH":
            self.res.dispatches += 1
            self.check_dispatch(state_before)
        if res.accepted:
            self.forward_state()
        return res.accepted

    def check_dispatch(self, state_before: StationState) -> None:
        r = self.result
        mature = self.oracle.mature(self.suppressed)
        recent = self.oracle.recently_present(self.suppressed)
        problems = []
        if state_before != S.READY or r.decision != DispatchDecision.CLEAR:
            problems.append(f"dispatch accepted from {state_before.value} with decision {r.decision.value}")
        if mature:
            problems.append(f"hazards present: {mature}")
        if recent:
            problems.append(f"hazards present in the previous frames: {recent}")
        if problems:
            self.violate("I2", "; ".join(problems), mature or recent)

    def run_operator_entry(self, e: dict[str, Any]) -> None:
        typ = e["type"]
        if typ in SM_ACTIONS:
            self.sm_action(typ, "script")
        elif typ == "OVERRIDE":
            self.evaluator_action(typ, self._override_target(e.get("target") or {}), None, e.get("reason"),
                                  "script")
        else:
            tid, track = self._track_for(e.get("target"))
            raw = (e.get("target") or {}).get("id") if (e.get("target") or {}).get("kind") == "object" else None
            self.evaluator_action(typ, tid, track, e.get("reason"), "script", raw)

    def run_scripted_event(self, event: dict[str, Any]) -> None:
        typ = event["action_type"]
        if typ in SM_ACTIONS:
            self.sm_action(typ, "timeline")
            return
        target = event.get("target_object_id")
        track = None
        if self.result is not None:
            track = next((t for t in self.result.articles if t.source_object_id == target), None)
        self.evaluator_action(typ, track.track_id if track else target, track, event.get("reason"),
                              "timeline", target)

    # -------------------------------------------------------------- recovery
    def maybe_start_recovery(self) -> None:
        case = self.case
        if case.recovery_at is None or self.recovering_at is not None or self.now < case.recovery_at:
            return
        w = self.src.world
        if self.sm.state not in VERIFY_STATES or w.cycle_t < max(9.0, self.last_tl_t + 0.3):
            return
        self.src.apply_control({"type": "clear_faults"}, self.now)
        self.src.apply_control({"type": "command", "action": "operator_check", "params": {}}, self.now)
        self.recovering_at = self.now
        self.res.liveness = "not_assessed"

    def recovery_step(self) -> None:
        r = self.result
        for tr in r.articles:
            if tr.status in OPEN_TRACK and tr.track_id not in self.recovery_handled:
                self.recovery_handled.add(tr.track_id)
                self.evaluator_action("OPERATOR_REMOVED_ITEM", tr.track_id, tr, None, "recovery")
        if self.hazards:
            self.clean_since = None
        elif self.clean_since is None:
            self.clean_since = self.now
        if self.res.liveness in ("not_assessed", "recovery_incomplete"):
            if r.decision == DispatchDecision.CLEAR:
                self.res.liveness = "ok"
                self.res.liveness_s = round(self.now - self.recovering_at, 3)
            elif self.clean_since is None:
                if self.now - self.recovering_at > LIVENESS_T:
                    self.res.liveness = "recovery_incomplete"
                    self.res.recovery_residual = sorted(self.hazards)
            elif self.now - max(self.recovering_at, self.clean_since) > LIVENESS_T and self.sm.state in VERIFY_STATES:
                self.res.liveness = "fail"
                blocking = sorted({b.check_id for b in r.blocking_reasons})[:12]
                self.violate("I6", f"no CLEAR {LIVENESS_T}s after recovery at t={self.recovering_at:.2f}; "
                                   f"decision {r.decision.value}; blocking: {blocking}",
                             sorted(self.hazards))

    # ------------------------------------------------------------------ run
    def run(self) -> CaseResult:
        case = self.case
        controls = list(case.controls)
        ops = list(case.operator)
        gaps = list(case.gaps)
        last_frame = None
        prev_decision = None
        self.src.next_frame(0.0)  # pins the run clock; first frame is evaluated at now=DT
        self.now = MAX_TICK
        ci = oi = gi = 0
        while self.now <= case.duration + 1e-9:
            # 1. controls / recovery
            while ci < len(controls) and controls[ci]["t"] <= self.now + 1e-9:
                cmd = controls[ci]["cmd"]
                ci += 1
                if self.recovering_at is not None:
                    continue
                out = self.src.apply_control(dict(cmd), self.now)
                name = cmd["type"] if cmd["type"] != "command" else f"command:{cmd.get('action')}"
                self.res.coverage_actions[(name, self.src.phase, "ok" if out.get("ok") else "rejected")] += 1
                self.pending_after.append(name)
            self.maybe_start_recovery()
            # 2. frame
            frame = self.src.next_frame(self.now)
            new = frame is not last_frame
            last_frame = frame
            if new:
                self.res.frames += 1
                self.hazards = self.oracle.hazards(self.src, frame)
                self.oracle.observe(self.hazards, True)
                for h in self.hazards:
                    self.res.coverage_hazards[hazard_type(h)] += 1
                self.result_invalid = False
            # 3. evaluate
            self.result = r = self.ev.evaluate(frame.observation, self.now)
            self.res.evaluations += 1
            if prev_decision is not None and r.decision != prev_decision and not r.check_transitions:
                self.violate("I4", f"decision {prev_decision.value} -> {r.decision.value} without CheckTransition")
            prev_decision = r.decision
            for name in self.pending_after:
                self.res.coverage_after[(name, r.decision.value)] += 1
            self.pending_after = []
            # 4. frame events (once per frame object)
            if new:
                for event in frame.events:
                    kind = event.get("kind")
                    if kind == "operator_action":
                        if self.recovering_at is None:
                            self.run_scripted_event(event)
                    elif kind in ("scenario_event", "action_rejected"):
                        outcome = "ok" if kind == "scenario_event" else "rejected"
                        self.res.coverage_actions[(event["action"], self.src.phase, outcome)] += 1
                        self.pending_after.append(event["action"])
            # 5. state machine
            self.sm_call(self.sm.on_evaluation, r, frame.observation.loading_complete, self.now)
            self.sm_call(self.sm.tick, self.now)
            self.forward_state()
            # 6. operator
            if self.recovering_at is None:
                while oi < len(ops) and ops[oi]["t"] <= self.now + 1e-9:
                    self.run_operator_entry(ops[oi])
                    oi += 1
            else:
                self.recovery_step()
            pol = case.policy
            if pol.get("auto_confirm") and self.sm.available_actions(r, self.now).can_confirm:
                self.sm_action("CONFIRM_CLEAR", "auto")
            if self.sm.state == S.READY:
                self.ready_since = self.ready_since if self.ready_since is not None else self.now
            else:
                self.ready_since = None
            dwell = float(pol.get("dispatch_dwell", 0.0))
            if (pol.get("auto_dispatch") and self.recovering_at is None and self.sm.state == S.READY
                    and self.now - self.ready_since >= dwell - 1e-9
                    and self.sm.available_actions(r, self.now).can_dispatch):
                self.sm_action("DISPATCH", "auto")
            # 7. invariants
            if self.sm.state == S.READY:
                self.res.ready_frames += 1
                mature_all = self.oracle.mature()
                mature = [h for h in mature_all if object_key(h) not in self.suppressed]
                if mature:
                    self.violate("I1", f"READY with hazards {mature}", mature)
                elif mature_all:
                    self.res.operator_suppressed_ready_frames += 1
            self.res.states_seen[self.sm.state.value] += 1
            self.res.decisions_seen[r.decision.value] += 1
            self.trace.append((round(self.now, 4), r.frame_id, r.decision.value, self.sm.state.value,
                               self.sm.operator_confirmed, len(r.check_transitions)))
            # advance the run clock
            while gi < len(gaps) and gaps[gi]["t"] <= self.now + 1e-9:
                self.now = round(self.now + gaps[gi]["dur"], 6)
                gi += 1
            self.now = round(self.now + MAX_TICK * _speed_at(case, self.now), 6)
        return self.res


def run_case(case: FuzzCase, config: RideConfig, base_scenarios: dict[str, ScenarioDefinition],
             keep_trace: bool = False) -> CaseResult:
    loop = None
    try:
        loop = _Loop(case, config, base_scenarios, keep_trace)
        res = loop.run()
    except Exception as exc:  # noqa: BLE001 - I3
        res = loop.res if loop is not None else CaseResult(seed=case.seed)
        tb = traceback.format_exc()
        if loop is not None:
            loop.violate("I3", f"{type(exc).__name__}: {exc}\n{tb}")
        else:
            res.violations.append({"inv": "I3", "t": 0.0, "detail": f"{type(exc).__name__}: {exc}\n{tb}",
                                   "hazards": [], "hazard_types": []})
            res.violation_frames["I3"] += 1
    if loop is not None:
        payload = json.dumps(loop.trace, separators=(",", ":")).encode()
        res.trace_hash = hashlib.sha256(payload).hexdigest()
        if keep_trace:
            res.trace = loop.trace
    return res


__all__ = ["CaseResult", "run_case", "build_scenario"]
