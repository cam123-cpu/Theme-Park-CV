"""MultiCameraEvaluator: one StationEvaluator per camera, fused into ONE EvaluationResult.

Contract: same ``evaluate / apply_operator_action / reset / reset_cycle / last_result`` as
:class:`app.domain.evaluator.StationEvaluator`; ``evaluate`` additionally takes the other
cameras' observations (``SourceFrame.extra_observations``). Rules (ARCHITECTURE §11):

1. a hazard (HOLD/FAULT) reported by any non-dropped camera wins; if another camera reports
   PASS on the same check the explanation says "camera disagreement: A PASS vs B HOLD";
2. hazard evidence in an UNKNOWN (low-confidence hazard, contradictory/malformed reading) from
   any camera -> UNKNOWN (CRITICAL), never resolved by another angle;
3. PASS iff at least one usable covering camera reports a stable PASS, no covering camera
   reports a hazard, the positive readings agree (e.g. OCCUPIED vs EMPTY -> HOLD, or UNKNOWN
   with ``disagreement_holds: false``) and the fused check itself has been raw-PASS for
   ``pass_stable_frames`` frames (fused stabilizer: an angle losing sight of a hazard it saw
   cannot clear it faster than a single camera would);
4. a check no usable camera covers -> UNKNOWN;
5. camera FAULT (stale/failed/model down): ``require_all_cameras`` -> FAULT; otherwise the
   camera drops out, its freshness check becomes a non-blocking "redundancy degraded" WARN
   and the remaining coverage decides. A camera whose image is unreliable (quality UNKNOWN)
   gives no positive evidence; its quality check is a non-blocking WARN while another camera
   is usable, and stays a blocking UNKNOWN when none is;
6. WARN (verifying) while the best positive view is still verifying.
Loose-article checks fuse with the same rules but skip the fused stabilizer (the engine has
its own temporal rules); article tracks are unioned with ids prefixed ``<camera>:``.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable

from app.domain import policies as pol
from app.domain.checks import SEAT_KIND_ORDER
from app.domain.evaluator import ARTICLE_ACTIONS, OVERRIDE_MIN_REASON, StationEvaluator, check_transitions
from app.domain.interfaces import LooseArticleEngine
from app.domain.models import (
    ArticleTransition,
    BeltState,
    CameraVerdict,
    CheckScope,
    CheckStatus,
    CheckTransition,
    EvaluationResult,
    EvidenceSource,
    FrameObservation,
    LooseArticleTrack,
    Occupancy,
    OperatorAction,
    OperatorActionResult,
    OperatorActionType,
    Posture,
    RestraintState,
    RideConfig,
    RunMode,
    SeatView,
    Severity,
    StabilityInfo,
    StationCheck,
    parse_seat_id,
)
from app.domain.ranking import rank_blocking, seat_summary
from app.domain.stability import CheckStabilizer
from app.loose_articles.engine import MAX_FALSE_DETECTIONS_PER_CYCLE

from .rules import ARTICLE_KINDS, FAULT_HEALTH_KINDS, HEALTH_KINDS, POSITIVE_ROLES, claim, covers, role_of

RULE_DISAGREE = "R-FUSION-DISAGREE-01"
RULE_COVERAGE = "R-FUSION-COVERAGE-01"
RULE_REDUNDANCY = "R-FUSION-REDUNDANCY-01"
RULE_NO_FRAMES = "R-FUSION-NO-FRAMES-01"
_DEPENDENT_KINDS = ("restraint", "belt", "posture")
_RESOLUTIONS = frozenset({OperatorActionType.GUEST_SECURED_ITEM, OperatorActionType.OPERATOR_REMOVED_ITEM})


def _short(text: str, n: int = 160) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


class MultiCameraEvaluator:
    """Fuses several cameras' StationEvaluators. ``camera_ids[0]`` is the primary camera."""

    multi_camera = True

    def __init__(
        self,
        config: RideConfig,
        camera_ids: list[str],
        mode: RunMode,
        engine_factory: Callable[[RideConfig, str], LooseArticleEngine] | None = None,
    ) -> None:
        if not camera_ids:
            raise ValueError("MultiCameraEvaluator needs at least one camera")
        if len(set(camera_ids)) != len(camera_ids):
            raise ValueError("duplicate camera ids")
        self.config = config
        self.mode = mode
        self.camera_ids = list(camera_ids)
        self.camera_id = self.camera_ids[0]
        self.cameras = {c: config.camera(c) for c in self.camera_ids}  # KeyError: fail loudly
        self.evaluators: dict[str, StationEvaluator] = {
            c: StationEvaluator(config, c, mode, engine_factory=engine_factory) for c in self.camera_ids}
        self._seat_ids = config.seat_ids()
        self._reset_state()

    # ------------------------------------------------------------------ state
    def _reset_state(self) -> None:
        self.stabilizer = CheckStabilizer(self.config.stability.pass_stable_frames)
        self._prev_status: dict[str, tuple[CheckStatus, bool]] = {}
        self._last_obs: dict[str, FrameObservation] = {}
        self._last_result: EvaluationResult | None = None
        self._overrides_granted = 0
        self._false_detection_objects: set[str] = set()
        self.last_camera_results: dict[str, EvaluationResult | None] = {}
        self.dropped: list[str] = []

    def reset(self) -> None:
        for ev in self.evaluators.values():
            ev.reset()
        self._reset_state()

    def reset_cycle(self) -> None:
        for ev in self.evaluators.values():
            ev.reset_cycle()
        self._overrides_granted = 0
        self._false_detection_objects = set()

    @property
    def last_result(self) -> EvaluationResult | None:
        return self._last_result

    @property
    def overrides(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for ev in self.evaluators.values():
            out.update(ev.overrides)
        return out

    # --------------------------------------------------------------- evaluate
    def evaluate(self, obs: FrameObservation, now: float,
                 extra_observations: dict[str, FrameObservation] | None = None) -> EvaluationResult:
        t0 = time.perf_counter()
        cfg = self.config
        frames: dict[str, FrameObservation] = {self.camera_id: obs}
        extra = extra_observations or {}
        for cid in self.camera_ids[1:]:
            o = extra.get(cid) or self._last_obs.get(cid)  # missing this tick: re-evaluate last (stale -> FAULT)
            if o is not None:
                frames[cid] = o
        self._last_obs.update(frames)

        results: dict[str, EvaluationResult | None] = {}
        usable: dict[str, bool] = {}
        for cid in self.camera_ids:
            o = frames.get(cid)
            if o is None:
                results[cid], usable[cid] = None, False
                continue
            results[cid] = self.evaluators[cid].evaluate(o, now)
            usable[cid] = self.evaluators[cid].last_unusable_reason is None
        self.last_camera_results = results
        faulted = {cid for cid, r in results.items()
                   if r is None or any(c.kind in FAULT_HEALTH_KINDS and c.status == CheckStatus.FAULT for c in r.checks)}
        dropped: set[str] = set()
        if not cfg.fusion.require_all_cameras and len(faulted) < len(self.camera_ids):
            dropped = set(faulted)
        self.dropped = [c for c in self.camera_ids if c in dropped]
        active = [c for c in self.camera_ids if c not in dropped and results[c] is not None]
        any_usable = any(usable[c] for c in active)

        checks = self._health_checks(results, usable, dropped, active, any_usable, frames, now)
        stab_key = tuple(pol.observation_key(frames[c]) for c in self.camera_ids if c in frames)
        by_cam = {cid: {c.check_id: c for c in r.checks} for cid, r in results.items() if r is not None}
        ids: list[str] = []
        seen: set[str] = set()
        for cid in self.camera_ids:
            r = results[cid]
            if r is None:
                continue
            for c in r.checks:
                if c.kind not in HEALTH_KINDS and c.check_id not in seen:
                    seen.add(c.check_id)
                    ids.append(c.check_id)
        fused: dict[str, StationCheck] = {}
        decided_by: dict[str, str] = {}
        for check_id in ids:
            fc, decider = self._fuse(check_id, by_cam, frames, usable, dropped, stab_key, any_usable)
            fused[check_id] = fc
            if decider:
                decided_by[check_id] = decider
        self._seat_dependencies(fused)
        checks.extend(fused.values())
        checks = [self._normalise(c) for c in checks]
        checks = self._order(checks)

        tracks = self._tracks(results, active)
        display = self._display_obs(frames, decided_by)
        transitions = self._transitions(checks, display, now)
        seats = self._seat_views(checks, display, tracks)
        reasons = rank_blocking(checks, self._seat_ids, cfg.station_policy.gate_ids, display, tracks)
        pending = [c.check_id for c in checks if c.status == CheckStatus.WARN and not c.blocks_dispatch]
        for cid in active:
            r = results[cid]
            pending += [f"article:{cid}:{p.removeprefix('article:')}" for p in r.pending_warnings
                        if p.startswith("article:")]
        art_transitions: list[tuple[str, ArticleTransition]] = []
        for cid in self.camera_ids:
            r = results[cid]
            if r is not None:
                art_transitions += [(f"{cid}:{tid}", tr) for tid, tr in r.article_transitions]
        result = EvaluationResult(
            frame_id=obs.frame_id, timestamp=now, decision=pol.decide(checks), checks=checks, seats=seats,
            articles=tracks, blocking_reasons=reasons, check_transitions=transitions,
            article_transitions=art_transitions, pending_warnings=pending, policy_version=cfg.policy_version,
            processing_ms=(time.perf_counter() - t0) * 1000.0,
        )
        self._last_result = result
        return result

    # ----------------------------------------------------------------- health
    def _verdict(self, cid: str, c: StationCheck | None, role: str, usable: bool, note: str = "") -> CameraVerdict:
        return CameraVerdict(
            camera_id=cid, status=c.status if c is not None else CheckStatus.UNKNOWN,
            raw_status=c.raw_status if c is not None else None, confidence=c.confidence if c is not None else None,
            usable=usable, role=role, note=_short(note or (c.explanation if c is not None else "")),
        )

    def _no_frames_check(self, cid: str, now: float, frame_id: int) -> StationCheck:
        return StationCheck(
            check_id=f"camera.{cid}.freshness", name=f"Camera {cid} freshness", scope=CheckScope.CAMERA,
            kind="camera_freshness", subject_id=cid, status=CheckStatus.FAULT, raw_status=CheckStatus.FAULT,
            severity=Severity.CRITICAL, confidence=None, source=EvidenceSource.SYSTEM_HEALTH, timestamp=now,
            frame_id=frame_id, explanation=f"Camera {cid} FAULT: no frames received from this camera",
            recommended_action=f"Restore camera {cid} feed; dispatch stays blocked until fresh frames arrive",
            blocks_dispatch=True, rule_id=RULE_NO_FRAMES, policy_version=self.config.policy_version,
        )

    def _health_checks(self, results, usable, dropped, active, any_usable, frames, now) -> list[StationCheck]:  # noqa: ANN001
        out: list[StationCheck] = []
        frame_id = frames[self.camera_id].frame_id
        model: list[tuple[str, StationCheck]] = []
        for cid in self.camera_ids:
            r = results[cid]
            cam_checks = [self._no_frames_check(cid, now, frame_id)] if r is None else [
                c for c in r.checks if c.kind in HEALTH_KINDS]
            fault_why = "; ".join(c.explanation for c in cam_checks
                                  if c.kind in FAULT_HEALTH_KINDS and c.status == CheckStatus.FAULT)
            for c in cam_checks:
                if c.kind == "model_health":
                    model.append((cid, c))
                    continue
                v = self._verdict(cid, c, "dropped" if cid in dropped else "health", usable.get(cid, False))
                if cid in dropped:
                    expl = (f"Redundancy degraded: camera {cid} unusable ({fault_why or c.explanation}) — its "
                            "evidence is excluded and the remaining cameras decide (require_all_cameras: false)")
                    if c.kind == "camera_quality":
                        expl = f"Camera {cid} excluded (redundancy degraded)"
                    c = c.model_copy(update={
                        "status": CheckStatus.WARN, "severity": Severity.WARNING, "blocks_dispatch": False,
                        "explanation": expl, "rule_id": RULE_REDUNDANCY,
                        "recommended_action": f"Restore camera {cid}; verification continues on the other angles"})
                elif c.kind == "camera_quality" and c.status == CheckStatus.UNKNOWN and any_usable:
                    c = c.model_copy(update={
                        "status": CheckStatus.WARN, "severity": Severity.WARNING, "blocks_dispatch": False,
                        "explanation": f"{c.explanation} — its readings cannot verify anything; the other camera "
                                       "angles decide", "rule_id": RULE_REDUNDANCY})
                out.append(c.model_copy(update={"views": [v]}))
        # model.health has one id for every camera: FAULT if any active camera's model is down.
        views = [self._verdict(cid, c, "dropped" if cid in dropped else "health", usable.get(cid, False))
                 for cid, c in model]
        bad = [(cid, c) for cid, c in model if cid not in dropped and c.status == CheckStatus.FAULT]
        live = [(cid, c) for cid, c in model if cid not in dropped]
        if bad:
            cid, c = bad[0]
            out.append(c.model_copy(update={"explanation": f"Camera {cid}: {c.explanation}", "views": views}))
        elif live:
            out.append(live[0][1].model_copy(update={"views": views}))
        elif model:
            out.append(model[0][1].model_copy(update={"views": views}))
        return out

    # ------------------------------------------------------------------- fuse
    def _fuse(self, check_id, by_cam, frames, usable, dropped, stab_key, any_usable):  # noqa: ANN001, ANN202
        cfg = self.config
        entries: list[tuple[str, StationCheck | None, str]] = []
        for cid in self.camera_ids:
            c = by_cam.get(cid, {}).get(check_id)
            if cid in dropped:
                role = "dropped" if c is not None and covers(self.cameras[cid], c) else "not_covered"
            else:
                role = role_of(c, frames.get(cid), self.cameras[cid], usable.get(cid, False), cfg)
            entries.append((cid, c, role))
        views = [self._verdict(cid, c, role, usable.get(cid, False)) for cid, c, role in entries]
        act = [(cid, c, role) for cid, c, role in entries if role not in ("dropped", "not_covered") and c is not None]
        any_check = next((c for _, c, _ in entries if c is not None), None)
        assert any_check is not None
        kind = any_check.kind
        positives = [e for e in act if e[2] in POSITIVE_ROLES]
        hazards = [e for e in act if e[2] == "hazard"]
        hz_unknown = [e for e in act if e[2] == "hazard_unknown"]
        art_pending = [e for e in act if e[2] == "article_pending"]
        stabilize = kind not in ARTICLE_KINDS

        def done(c: StationCheck, decider: str | None, raw_for_stab: CheckStatus | None = None,
                 **upd) -> tuple[StationCheck, str | None]:  # noqa: ANN003
            out = c.model_copy(update={"views": views, **upd})
            if stabilize and raw_for_stab is not None:
                self.stabilizer.apply(out.model_copy(update={"raw_status": raw_for_stab, "status": raw_for_stab}),
                                      stab_key, any_usable)
            return out, decider

        def disagreement(a: tuple, b: tuple, what_a: str, what_b: str) -> str:
            return f"camera disagreement: {a[0]} {what_a} vs {b[0]} {what_b}"

        if hazards:
            worst = max(hazards, key=lambda e: pol.STATUS_RANK[e[1].status])
            c = worst[1]
            expl = c.explanation
            if positives:
                p = positives[0]
                expl = f"{disagreement(p, worst, p[1].status.value, c.status.value)} — {worst[0]}: {c.explanation}"
            else:
                expl = f"{worst[0]}: {c.explanation}"
            if positives and c.status == CheckStatus.HOLD:
                upd_rule = {"rule_id": RULE_DISAGREE}
            else:
                upd_rule = {}
            return done(c, worst[0], c.status, raw_status=c.status, explanation=expl, blocks_dispatch=True,
                        **upd_rule)
        if hz_unknown:
            e = hz_unknown[0]
            c = e[1]
            expl = f"{e[0]}: {c.explanation}"
            if positives:
                p = positives[0]
                expl = f"{disagreement(p, e, p[1].status.value, 'possible hazard')} — {expl}"
            return done(c, e[0], CheckStatus.UNKNOWN, status=CheckStatus.UNKNOWN, raw_status=CheckStatus.UNKNOWN,
                        severity=Severity.CRITICAL, explanation=expl, blocks_dispatch=True)
        if art_pending:
            e = art_pending[0]
            return done(e[1], e[0], None, explanation=f"{e[0]}: {e[1].explanation}")
        # An occupancy reading that is still verifying a *different* value (its per-camera streak
        # restarted on the claim change, DECISIONS #32) still contradicts the stable positives:
        # a newly OCCUPIED reading must not be outvoted by stable EMPTY angles while it verifies.
        occ_verifying = [e for e in act if e[2] == "verifying"] if kind == "occupancy" else []
        if (positives or occ_verifying) and kind not in ARTICLE_KINDS:
            claims = {}
            for e in positives:
                claims.setdefault(claim(e[2], e[1], frames.get(e[0])), e)
            for e in occ_verifying:
                claims.setdefault(claim("pass", e[1], frames.get(e[0])), e)
            if len(claims) > 1:
                (ca, a), (cb, b) = list(claims.items())[:2]
                status = CheckStatus.HOLD if cfg.fusion.disagreement_holds else CheckStatus.UNKNOWN
                subject = any_check.subject_id or check_id
                return done(a[1], a[0], status, status=status, raw_status=status,
                            severity=Severity.CRITICAL if status == CheckStatus.HOLD else Severity.WARNING,
                            blocks_dispatch=True, rule_id=RULE_DISAGREE, confidence=None,
                            source=a[1].source if a[1].source != EvidenceSource.OPERATOR_CONFIRMED else b[1].source,
                            explanation=f"{disagreement(a, b, ca, cb)} on {subject} — the cameras contradict each "
                                        "other; unknown is not safe",
                            recommended_action=f"Check {subject} in person: the camera angles disagree")
        passes = [e for e in act if e[2] == "pass"]
        if passes:
            best = max(passes, key=lambda e: (e[1].confidence if pol.valid_conf(e[1].confidence) else -1.0))
            c = best[1]
            note = self._others_note(act, best[0])
            expl = f"Verified by {best[0]}{note}: {c.explanation}"
            if not stabilize:
                return done(c, best[0], None, explanation=expl)
            stab = self.stabilizer.apply(c.model_copy(update={"raw_status": CheckStatus.PASS,
                                                              "status": CheckStatus.PASS}), stab_key, any_usable,
                                         pol.stability_claim(c, frames.get(best[0])))
            if stab.status == CheckStatus.PASS:
                return c.model_copy(update={"views": views, "explanation": expl, "raw_status": CheckStatus.PASS}), \
                    best[0]
            return stab.model_copy(update={"views": views, "raw_status": CheckStatus.PASS,
                                           "explanation": f"Verifying across cameras: "
                                                          f"{stab.stability.consecutive_pass}/{stab.stability.required}"
                                                          f" stable frames. {expl}"}), best[0]
        overrides = [e for e in act if e[2] == "override"]
        if overrides:
            e = overrides[0]
            return done(e[1], e[0], CheckStatus.UNKNOWN)  # override never feeds the PASS streak
        art_adv = [e for e in act if e[2] == "article_advisory"]
        if art_adv:
            e = art_adv[0]
            return done(e[1], e[0], None, explanation=f"{e[0]}: {e[1].explanation}")
        for role in ("na", "advisory"):
            got = [e for e in act if e[2] == role]
            if got:
                e = got[0]
                return done(e[1], e[0], e[1].status, explanation=f"{e[0]}: {e[1].explanation}")
        verifying = [e for e in act if e[2] == "verifying"]
        if verifying:
            best = max(verifying, key=lambda e: e[1].stability.consecutive_pass)
            c = best[1]
            if stabilize:
                stab = self.stabilizer.apply(c.model_copy(update={"raw_status": CheckStatus.PASS,
                                                                  "status": CheckStatus.PASS}), stab_key, any_usable,
                                             pol.stability_claim(c, frames.get(best[0])))
                k = min(stab.stability.consecutive_pass, c.stability.consecutive_pass)
                stability = StabilityInfo(consecutive_pass=k, required=c.stability.required, verifying=True)
            else:
                stability = c.stability
            return c.model_copy(update={"views": views, "stability": stability,
                                        "explanation": f"{best[0]}: {c.explanation}"}), best[0]
        # Nobody can verify it.
        base = act[0][1] if act else (by_cam.get(self.camera_id, {}).get(check_id) or any_check)
        if not act:
            covering = [cid for cid, c, role in entries if role == "dropped"]
            why = ("not covered by any usable camera" + (f" (camera {', '.join(covering)} excluded)" if covering else ""))
            return done(base, None, CheckStatus.UNKNOWN, status=CheckStatus.UNKNOWN, raw_status=CheckStatus.UNKNOWN,
                        severity=Severity.WARNING, blocks_dispatch=True, rule_id=RULE_COVERAGE, confidence=None,
                        explanation=f"{base.name} not verified: {why} — cannot verify",
                        recommended_action=f"Check {base.subject_id or base.name} in person")
        reasons = "; ".join(f"{cid}: {_short(c.explanation, 90)}" for cid, c, _ in act)
        return done(base, act[0][0], CheckStatus.UNKNOWN, status=CheckStatus.UNKNOWN,
                    raw_status=CheckStatus.UNKNOWN, blocks_dispatch=True,
                    severity=base.severity if base.status == CheckStatus.UNKNOWN else Severity.WARNING,
                    explanation=f"Not verified by any camera — {reasons}" if len(act) > 1 else
                    f"{act[0][0]}: {base.explanation}")

    @staticmethod
    def _others_note(act, best: str) -> str:  # noqa: ANN001
        blind = [cid for cid, c, role in act if cid != best and role == "no_view"]
        return f" (no clear view from {', '.join(blind)})" if blind else ""

    def _seat_dependencies(self, fused: dict[str, StationCheck]) -> None:
        """Occupancy not confirmed across cameras -> restraint/belt/posture cannot be positive."""
        for s in self._seat_ids:
            occ = fused.get(f"seat.{s}.occupancy")
            if occ is None or occ.status not in pol.FAILING_STATUSES:
                continue
            for kind in _DEPENDENT_KINDS:
                cid = f"seat.{s}.{kind}"
                c = fused.get(cid)
                if c is None or c.status in pol.FAILING_STATUSES:
                    continue
                self.stabilizer.forget(cid)
                fused[cid] = c.model_copy(update={
                    "status": CheckStatus.UNKNOWN, "raw_status": CheckStatus.UNKNOWN, "severity": Severity.WARNING,
                    "blocks_dispatch": True, "source": c.source if c.source != EvidenceSource.OPERATOR_CONFIRMED
                    else EvidenceSource.SIMULATED_GROUND_TRUTH,
                    "stability": StabilityInfo(required=self.config.stability.pass_stable_frames),
                    "explanation": f"{c.name} cannot be judged: occupancy of {s} not confirmed across cameras "
                                   f"({_short(occ.explanation, 100)})",
                    "recommended_action": f"Check seat {s} in person"})

    @staticmethod
    def _normalise(c: StationCheck) -> StationCheck:
        if c.status in pol.FAILING_STATUSES and not c.blocks_dispatch:
            return c.model_copy(update={"blocks_dispatch": True})
        if c.status in (CheckStatus.PASS, CheckStatus.NOT_APPLICABLE) and c.blocks_dispatch:
            return c.model_copy(update={"blocks_dispatch": False})
        return c

    def _order(self, checks: list[StationCheck]) -> list[StationCheck]:
        seat_idx = {s: i for i, s in enumerate(self._seat_ids)}
        kind_idx = {k: i for i, k in enumerate(SEAT_KIND_ORDER)}
        scope_order = {CheckScope.CAMERA: 0, CheckScope.STATION: 1, CheckScope.OPERATOR: 2,
                       CheckScope.CAR: 3, CheckScope.SEAT: 4}
        indexed = list(enumerate(checks))
        indexed.sort(key=lambda ic: (scope_order[ic[1].scope],
                                     seat_idx.get(ic[1].subject_id or "", -1) if ic[1].scope == CheckScope.SEAT else 0,
                                     kind_idx.get(ic[1].kind, 99) if ic[1].scope == CheckScope.SEAT else 0,
                                     ic[0]))
        return [c for _, c in indexed]

    # --------------------------------------------------------------- outputs
    def _tracks(self, results, active) -> list[LooseArticleTrack]:  # noqa: ANN001
        out: list[LooseArticleTrack] = []
        for cid in active:
            for t in results[cid].articles:
                out.append(t.model_copy(update={"track_id": f"{cid}:{t.track_id}"}))
        return out

    def _display_obs(self, frames: dict[str, FrameObservation], decided_by: dict[str, str]) -> FrameObservation:
        """Primary observation with each seat taken from the camera that decided its occupancy."""
        base = frames[self.camera_id]
        seats = []
        for s in self._seat_ids:
            cid = decided_by.get(f"seat.{s}.occupancy", self.camera_id)
            src = frames.get(cid, base)
            so = next((x for x in src.seats if x.seat_id == s), None)
            if so is None:
                so = next((x for x in base.seats if x.seat_id == s), None)
            if so is not None:
                seats.append(so)
        return base.model_copy(update={"seats": seats})

    def _transitions(self, checks: list[StationCheck], obs: FrameObservation, now: float) -> list[CheckTransition]:
        out, self._prev_status = check_transitions(self._prev_status, checks, obs, now)
        return out

    def _seat_views(self, checks: list[StationCheck], obs: FrameObservation,
                    tracks: list[LooseArticleTrack]) -> list[SeatView]:
        by_seat: dict[str, list[StationCheck]] = {}
        for c in checks:
            if c.scope == CheckScope.SEAT and c.subject_id:
                by_seat.setdefault(c.subject_id, []).append(c)
        seat_obs = {so.seat_id: so for so in obs.seats}
        views: list[SeatView] = []
        for s in self._seat_ids:
            car, row, seat = parse_seat_id(s)
            sc = by_seat.get(s, [])
            so = seat_obs.get(s)
            confs = [c.confidence for c in sc if c.confidence is not None]
            arts = [t.track_id for t in tracks if t.seat_id == s or s in t.candidate_seats]
            views.append(SeatView(
                seat_id=s, car=car, row=row, seat=seat,
                occupancy=so.occupancy if so else Occupancy.UNKNOWN,
                posture=so.posture if so else Posture.UNKNOWN,
                restraint=so.restraint if so else RestraintState.UNKNOWN,
                belt=so.belt if so else BeltState.NOT_VISIBLE,
                articles=arts, status=pol.worst_status(c.status for c in sc) if sc else CheckStatus.UNKNOWN,
                confidence=min(confs) if confs else None, check_ids=[c.check_id for c in sc],
                summary=seat_summary(sc, so, tracks) if sc else "No checks",
                source=so.source if so else obs.source,
            ))
        return views

    # ------------------------------------------------------- operator actions
    def _split_track(self, target: str | None) -> tuple[str, str] | None:
        if not target:
            return None
        cid, sep, rest = target.partition(":")
        if sep and cid in self.evaluators and rest:
            return cid, rest
        return None

    def apply_operator_action(self, action: OperatorAction, now: float) -> OperatorActionResult:
        t = action.action_type
        if t in ARTICLE_ACTIONS:
            return self._article_action(action, now)
        if t == OperatorActionType.OVERRIDE:
            return self._override(action, now)
        return self._reject(action, f"{t.value} is not handled by the evaluator (route it to the state machine)")

    def _article_action(self, action: OperatorAction, now: float) -> OperatorActionResult:
        split = self._split_track(action.target_id)
        if split is None:
            # Unprefixed id: a simulator object id names every camera's track of that object.
            last = self._last_result
            match = next((a for a in (last.articles if last else []) if a.source_object_id == action.target_id), None)
            if match is None:
                return self._reject(action, f"{action.action_type.value} rejected: unknown article track "
                                            f"{action.target_id!r} (multi-camera track ids are <camera>:<track>)")
            split = self._split_track(match.track_id)
            assert split is not None
        cid, tid = split
        fd_key: str | None = None
        if action.action_type == OperatorActionType.FALSE_DETECTION_CONFIRMED:
            # Station-wide FD budget (DECISIONS #27): each camera engine caps its own dismissals,
            # but the station cap counts physical objects across all angles. Dismissing the same
            # object (simulator source id) on several angles costs one slot; without a source id
            # every camera track is its own object (conservative).
            fd_key = self._physical_key(cid, tid)
            if (fd_key not in self._false_detection_objects
                    and len(self._false_detection_objects) >= MAX_FALSE_DETECTIONS_PER_CYCLE):
                return self._reject(action, f"False-detection refused: station-wide limit of "
                                            f"{MAX_FALSE_DETECTIONS_PER_CYCLE} false-detection confirmations per "
                                            f"load cycle reached (across all cameras) — resolve {cid}:{tid} with "
                                            "guest secured / operator removed")
        res = self.evaluators[cid].apply_operator_action(action.model_copy(update={"target_id": tid}), now)
        if res.accepted and fd_key is not None:
            self._false_detection_objects.add(fd_key)
        if res.accepted and action.action_type in _RESOLUTIONS and self._last_result is not None:
            # The same physical object seen by the other cameras goes to RECHECK too (still
            # blocking until each camera confirms it). False detections are per camera only.
            mine = next((a for a in self._last_result.articles if a.track_id == f"{cid}:{tid}"), None)
            if mine is not None and mine.source_object_id:
                for a in self._last_result.articles:
                    other = self._split_track(a.track_id)
                    if other and other[0] != cid and a.source_object_id == mine.source_object_id:
                        self.evaluators[other[0]].apply_operator_action(
                            action.model_copy(update={"target_id": other[1]}), now)
        # The per-camera engine names its own (unprefixed) track; report the id the operator
        # targeted so feedback and audit match the track ids shown in the result.
        message = _prefix_track(res.message, tid, f"{cid}:{tid}")
        return res.model_copy(update={"action": action, "message": message})

    def _physical_key(self, cid: str, tid: str) -> str:
        """The physical object behind camera track ``cid:tid`` (source object id, else the track)."""
        prefixed = f"{cid}:{tid}"
        last = self._last_result
        mine = next((a for a in (last.articles if last else []) if a.track_id == prefixed), None)
        if mine is not None and mine.source_object_id:
            return f"object:{mine.source_object_id}"
        return f"track:{prefixed}"

    def _override(self, action: OperatorAction, now: float) -> OperatorActionResult:
        target = action.target_id
        reason = (action.reason or "").strip()
        if not target:
            return self._reject(action, "Override refused: no check selected")
        if len(reason) < OVERRIDE_MIN_REASON:
            return self._reject(action, f"Override refused: a typed reason of at least {OVERRIDE_MIN_REASON} "
                                        "characters is required")
        last = self._last_result
        fused = next((c for c in last.checks if c.check_id == target), None) if last else None
        if fused is None:
            return self._reject(action, f"Override refused: unknown check {target}")
        if fused.status != CheckStatus.UNKNOWN or fused.raw_status != CheckStatus.UNKNOWN:
            return self._reject(action, f"Override refused: {target} is {fused.status.value} across cameras; only "
                                        "UNKNOWN checks can be overridden (HOLD and FAULT never)")
        if fused.rule_id in (RULE_DISAGREE, RULE_COVERAGE):
            return self._reject(action, f"Override refused: {target} — {fused.explanation}")
        if self._overrides_granted >= pol.MAX_OVERRIDES_PER_CYCLE:
            return self._reject(action, f"Override refused: limit of {pol.MAX_OVERRIDES_PER_CYCLE} overrides per "
                                        "load cycle reached — resolve the remaining checks so the cameras can "
                                        "verify them")
        covering = [v.camera_id for v in fused.views if v.role not in ("not_covered", "dropped")]
        if not covering:
            return self._reject(action, f"Override refused: {target} is not covered by any usable camera")
        accepted: list[str] = []
        for cid in covering:
            res = self.evaluators[cid].apply_operator_action(action, now)
            if not res.accepted:
                for done_cid in accepted:  # all-or-nothing: roll back
                    self.evaluators[done_cid].revoke_override(target)
                return self._reject(action, f"{res.message} (camera {cid}; an override must be accepted by every "
                                            "covering camera)")
            accepted.append(cid)
        self._overrides_granted += 1
        return OperatorActionResult(accepted=True, action=action,
                                    message=f"Override accepted for {target} on {', '.join(accepted)}: shown as "
                                            "operator-confirmed until next cycle")

    @staticmethod
    def _reject(action: OperatorAction, message: str) -> OperatorActionResult:
        return OperatorActionResult(accepted=False, message=message, action=action)


__all__ = ["MultiCameraEvaluator"]


def _prefix_track(message: str, track_id: str, prefixed: str) -> str:
    """Replace whole-word occurrences of a camera-local track id with its prefixed form."""
    if not message or not track_id:
        return message
    return re.sub(rf"(?<![\w:-]){re.escape(track_id)}(?![\w-])", prefixed, message)
