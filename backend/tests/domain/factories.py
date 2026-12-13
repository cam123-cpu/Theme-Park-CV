"""Observation builders and a fake loose-article engine for domain tests."""

from __future__ import annotations

from typing import Any

from app.domain.checks import CheckContext, seat_check_id
from app.domain.evaluator import StationEvaluator
from app.domain.models import (
    ArticleClass,
    ArticleLocation,
    ArticleTrackStatus,
    BBox,
    BeltState,
    CameraHealth,
    CameraStatus,
    CheckScope,
    CheckStatus,
    EvaluationResult,
    EvidenceRef,
    EvidenceSource,
    FrameObservation,
    GateObservation,
    GateState,
    LooseArticleTrack,
    Occupancy,
    OperatorAction,
    OperatorActionResult,
    OperatorActionType,
    OperatorGesture,
    PersonObservation,
    PersonRole,
    Posture,
    RestraintState,
    RideConfig,
    RunMode,
    SeatObservation,
    SecuredState,
    StationCheck,
)

CAM = "sim_overhead"
SIM = EvidenceSource.SIMULATED_GROUND_TRUTH
DT = 0.1


def seat_bbox(cfg: RideConfig, seat_id: str, inset: float = 10.0) -> BBox:
    poly = cfg.camera(CAM).seat_regions[seat_id]
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return BBox(x1=min(xs) + inset, y1=min(ys) + inset, x2=max(xs) - inset, y2=max(ys) - inset)


def good_seat(cfg: RideConfig, seat_id: str, **over: Any) -> SeatObservation:
    data: dict[str, Any] = dict(
        seat_id=seat_id, occupancy=Occupancy.OCCUPIED, occupancy_conf=0.97, rider_track_id=f"r-{seat_id}",
        rider_bbox=seat_bbox(cfg, seat_id), posture=Posture.UPRIGHT, posture_conf=0.95,
        restraint=RestraintState.LOCKED, restraint_conf=0.96, belt=BeltState.BUCKLED, belt_conf=0.95, source=SIM,
    )
    data.update(over)
    return SeatObservation(**data)


def empty_seat(cfg: RideConfig, seat_id: str, **over: Any) -> SeatObservation:
    data: dict[str, Any] = dict(
        seat_id=seat_id, occupancy=Occupancy.EMPTY, occupancy_conf=0.97, posture=Posture.UNKNOWN,
        restraint=RestraintState.LOCKED, restraint_conf=0.95, belt=BeltState.NOT_APPLICABLE, belt_conf=0.0,
        source=SIM,
    )
    data.update(over)
    return SeatObservation(**data)


def operator_person(gesture: bool = True, conf: float = 0.95, **over: Any) -> PersonObservation:
    data: dict[str, Any] = dict(
        track_id="op-1", role=PersonRole.OPERATOR, bbox=BBox(x1=1190, y1=520, x2=1240, y2=620), confidence=0.95,
        gesture=OperatorGesture.VISUAL_CHECK if gesture else OperatorGesture.NONE, gesture_conf=conf if gesture else 0.0,
        source=SIM,
    )
    data.update(over)
    return PersonObservation(**data)


def person_with_foot(x: float, y: float, role: PersonRole = PersonRole.GUEST, conf: float = 0.9,
                     track_id: str = "p-1") -> PersonObservation:
    return PersonObservation(track_id=track_id, role=role, bbox=BBox(x1=x - 20, y1=y - 100, x2=x + 20, y2=y),
                             confidence=conf, source=SIM)


def make_obs(
    cfg: RideConfig,
    frame_id: int = 1,
    t: float | None = None,
    *,
    seats: dict[str, dict[str, Any]] | None = None,
    empty: tuple[str, ...] | set[str] = (),
    drop_seats: tuple[str, ...] = (),
    gates: dict[str, tuple[GateState, float]] | None = None,
    drop_gates: tuple[str, ...] = (),
    persons: list[PersonObservation] | None = None,
    operator: bool = True,
    train: dict[str, Any] | None = None,
    health: dict[str, Any] | None = None,
    loading_complete: bool = True,
    camera_id: str = CAM,
) -> FrameObservation:
    ts = frame_id * DT if t is None else t
    seat_list = []
    for sid in cfg.seat_ids():
        if sid in drop_seats:
            continue
        over = (seats or {}).get(sid, {})
        seat_list.append(empty_seat(cfg, sid, **over) if sid in empty else good_seat(cfg, sid, **over))
    gate_list = []
    for gid in cfg.station_policy.gate_ids:
        if gid in drop_gates:
            continue
        st, c = (gates or {}).get(gid, (GateState.CLOSED, 0.97))
        gate_list.append(GateObservation(gate_id=gid, state=st, confidence=c, source=SIM))
    ppl = list(persons or [])
    if operator:
        ppl.append(operator_person())
    tr: dict[str, Any] = dict(present=True, aligned=True, confidence=0.97, source=SIM)
    tr.update(train or {})
    h: dict[str, Any] = dict(camera_id=camera_id, status=CameraStatus.OK, frame_timestamp=ts, fps=10.0,
                             inference_latency_ms=2.0, model_name="station-sim", model_version="1.0.0")
    h.update(health or {})
    return FrameObservation(
        frame_id=frame_id, timestamp=ts, camera_id=camera_id, mode=RunMode.SIMULATOR, source=SIM,
        source_version="station-sim/1.0.0", seats=seat_list, persons=ppl, gates=gate_list,
        train=dict(tr), health=CameraHealth(**h), loading_complete=loading_complete,
    )


class FakeArticleEngine:
    """Deterministic stand-in for app.loose_articles (per interfaces.LooseArticleEngine)."""

    def __init__(self, cfg: RideConfig, camera_id: str = CAM) -> None:
        self.cfg = cfg
        self.camera_id = camera_id
        self.seat_status: dict[str, CheckStatus] = {}
        self.platform_status = CheckStatus.PASS
        self.tracks: list[LooseArticleTrack] = []
        self.pending: list[str] = []
        self.transitions: list[tuple[str, Any]] = []
        self.actions: list[OperatorAction] = []
        self.update_calls: list[int] = []
        self.raise_on_update = False
        self.omit: set[str] = set()
        self.wrong_blocks = False

    def add_phone(self, seat_id: str, status: ArticleTrackStatus = ArticleTrackStatus.HOLD) -> None:
        self.tracks.append(LooseArticleTrack(
            track_id="art-1", article_class=ArticleClass.PHONE, raw_label="phone",
            secured_state=SecuredState.UNSECURED, location=ArticleLocation.HAND, status=status, seat_id=seat_id,
            bbox=BBox(x1=500, y1=390, x2=520, y2=410), confidence=0.9, first_seen=0.0, last_seen=0.0,
            persistence_frames=1, blocks_dispatch=status in (ArticleTrackStatus.HOLD, ArticleTrackStatus.RECHECK),
            policy_rule="LA-HOLD", explanation="phone in hand", source=SIM,
        ))
        if status == ArticleTrackStatus.HOLD:
            self.seat_status[seat_id] = CheckStatus.HOLD

    def update(self, obs: FrameObservation, now: float) -> list[LooseArticleTrack]:
        self.update_calls.append(obs.frame_id)
        if self.raise_on_update:
            raise RuntimeError("boom")
        return list(self.tracks)

    def checks(self, obs: FrameObservation, now: float) -> list[StationCheck]:
        ctx = CheckContext(obs, self.cfg, self.cfg.camera(self.camera_id), now)
        out = []
        for s in self.cfg.seat_ids():
            cid = seat_check_id(s, "loose_article")
            if cid in self.omit:
                continue
            st = self.seat_status.get(s, CheckStatus.PASS)
            out.append(self._mk(ctx, cid, s, st, CheckScope.SEAT, "loose_article"))
        if "station.platform_objects" not in self.omit:
            out.append(self._mk(ctx, "station.platform_objects", None, self.platform_status, CheckScope.STATION,
                                "platform_objects"))
        return out

    def _mk(self, ctx: CheckContext, cid: str, sub: str | None, st: CheckStatus, scope: CheckScope,
            kind: str) -> StationCheck:
        blocks = st not in (CheckStatus.PASS, CheckStatus.NOT_APPLICABLE)
        if self.wrong_blocks:
            blocks = not blocks
        ids = [t.track_id for t in self.tracks if t.seat_id == sub] if sub else []
        return StationCheck(
            check_id=cid, name=cid, scope=scope, kind=kind, subject_id=sub, status=st, raw_status=st,
            severity="CRITICAL" if st == CheckStatus.HOLD else "INFO", confidence=0.9, source=SIM,
            timestamp=ctx.now, frame_id=ctx.obs.frame_id, explanation=f"fake {kind} {st.value}",
            recommended_action="fake", blocks_dispatch=blocks, rule_id="LA-FAKE", policy_version="p",
            evidence=EvidenceRef(frame_id=ctx.obs.frame_id, object_ids=ids),
        )

    def drain_transitions(self) -> list[tuple[str, Any]]:
        out, self.transitions = self.transitions, []
        return out

    def apply_operator_action(self, action: OperatorAction, now: float) -> OperatorActionResult:
        self.actions.append(action)
        return OperatorActionResult(accepted=True, message="fake engine accepted", action=action)

    def blocking_pending(self) -> list[str]:
        return list(self.pending)


def new_evaluator(cfg: RideConfig, engine: FakeArticleEngine | None = None) -> tuple[StationEvaluator, FakeArticleEngine]:
    eng = engine or FakeArticleEngine(cfg)
    return StationEvaluator(cfg, CAM, RunMode.SIMULATOR, article_engine=eng), eng


class Runner:
    """Feeds consecutive frames into an evaluator."""

    def __init__(self, ev: StationEvaluator, cfg: RideConfig) -> None:
        self.ev, self.cfg, self.frame = ev, cfg, 0

    def step(self, **kw: Any) -> EvaluationResult:
        self.frame += 1
        obs = make_obs(self.cfg, self.frame, **kw)
        return self.ev.evaluate(obs, obs.timestamp)

    def run(self, n: int, **kw: Any) -> EvaluationResult:
        res = None
        for _ in range(n):
            res = self.step(**kw)
        assert res is not None
        return res

    def settle(self, **kw: Any) -> EvaluationResult:
        return self.run(self.cfg.stability.pass_stable_frames, **kw)


def check(result: EvaluationResult, check_id: str) -> StationCheck:
    for c in result.checks:
        if c.check_id == check_id:
            return c
    raise KeyError(check_id)


def override_action(target: str, reason: str | None = "Verified by hand at seat", t: float = 0.0) -> OperatorAction:
    return OperatorAction(action_type=OperatorActionType.OVERRIDE, target_id=target, reason=reason, timestamp=t)
