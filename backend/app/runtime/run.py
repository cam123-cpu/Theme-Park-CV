"""One active run: the per-tick pipeline source -> evaluator -> state machine -> audit."""

from __future__ import annotations

import logging
import secrets
import time
from collections.abc import Callable
from typing import Any

from app.audit.events import AuditLog, verify_chain
from app.domain.interfaces import Evaluator, FrameSource, SourceFrame, StateMachine
from app.domain.models import (
    AuditEvent,
    AuditEventType,
    CheckStatus,
    EvaluationResult,
    EvidenceSource,
    FrameObservation,
    RideConfig,
    RunMode,
    RunSummary,
    StateTransition,
    StationSnapshot,
    StationState,
)
from app.storage.db import Database

from .clock import Clock
from .failsafe import evaluator_fault_result
from .snapshot import build_snapshot

log = logging.getLogger(__name__)

EVIDENCE_STATUSES = {CheckStatus.HOLD, CheckStatus.UNKNOWN, CheckStatus.FAULT}
CYCLE_STATES = {StationState.CYCLE_RUNNING, StationState.UNLOADING}

Publisher = Callable[[dict[str, Any]], None]


def new_run_id(wall: float | None = None) -> str:
    ts = time.strftime("%Y%m%d-%H%M%S", time.localtime(wall if wall is not None else time.time()))
    return f"run-{ts}-{secrets.token_hex(2)}"


class Run:
    def __init__(
        self,
        *,
        run_id: str,
        config: RideConfig,
        config_hash: str,
        mode: RunMode,
        scenario_id: str | None,
        video_source: str | None,
        camera_id: str,
        source: FrameSource,
        evaluator: Evaluator,
        state_machine: StateMachine,
        clock: Clock,
        db: Database,
        publish: Publisher,
        stream_clients: Callable[[], int] = lambda: 0,
    ) -> None:
        self.run_id = run_id
        self.config = config
        self.config_hash = config_hash
        self.mode = mode
        self.scenario_id = scenario_id
        self.video_source = video_source
        self.camera_id = camera_id
        self.source = source
        self.evaluator = evaluator
        self.sm = state_machine
        self.clock = clock
        self.db = db
        self._publish = publish
        self._stream_clients = stream_clients
        self.started_at = clock.now()
        self.ended_at: float | None = None
        self.last_frame: SourceFrame | None = None
        self.last_result: EvaluationResult | None = None
        self.snapshot: StationSnapshot | None = None
        self.state_reason: str | None = None
        self.injected_faults: list[str] = []
        self.frames = 0
        self.dispatches = 0
        self.holds = 0
        self._health_key: tuple[Any, ...] | None = None
        self._snap_counter = 0
        self.eval_error: str | None = None
        self.audit = AuditLog(
            run_id,
            config_hash,
            listeners=[self._persist_event, self._publish_event],
            hash_chain=config.audit.hash_chain,
        )

    # ------------------------------------------------------------------ basics
    @property
    def source_version(self) -> str:
        return str(getattr(self.source, "source_version", "unknown"))

    @property
    def frame_id(self) -> int | None:
        return self.last_frame.observation.frame_id if self.last_frame else None

    @property
    def obs_source(self) -> EvidenceSource:
        if self.last_frame is not None:
            return self.last_frame.observation.source
        return (
            EvidenceSource.SIMULATED_GROUND_TRUTH
            if self.mode == RunMode.SIMULATOR
            else EvidenceSource.MODEL_INFERENCE
        )

    def _persist_event(self, event: AuditEvent) -> None:
        self.db.append_event(event)

    def _publish_event(self, event: AuditEvent) -> None:
        if self._stream_clients() > 0:
            self._publish({"type": "event", "data": event.model_dump(mode="json")})

    def record(
        self,
        event_type: AuditEventType,
        summary: str,
        now: float,
        *,
        source: EvidenceSource = EvidenceSource.SYSTEM_HEALTH,
        data: dict[str, Any] | None = None,
        snapshot_id: str | None = None,
    ) -> AuditEvent:
        return self.audit.append(
            event_type,
            summary,
            timestamp=now,
            source=source,
            source_version=self.source_version,
            frame_id=self.frame_id,
            data=data,
            snapshot_id=snapshot_id,
        )

    def summary(self) -> RunSummary:
        return RunSummary(
            run_id=self.run_id,
            mode=self.mode,
            scenario_id=self.scenario_id,
            video_source=self.video_source,
            started_at=self.started_at,
            ended_at=self.ended_at,
            frames=self.frames,
            events=len(self.audit),
            dispatches=self.dispatches,
            holds=self.holds,
            final_state=self.sm.state,
            config_hash=self.config_hash,
            source_version=self.source_version,
            chain_valid=None if self.ended_at is None else verify_chain(self.audit.events)[0],
        )

    def active_faults(self) -> list[str]:
        if self.last_frame is not None and self.last_frame.ground_truth is not None:
            return list(self.last_frame.ground_truth.active_faults)
        return list(self.injected_faults)

    # --------------------------------------------------------------- snapshots
    def refresh_snapshot(self, now: float, publish: bool = True) -> StationSnapshot:
        self.snapshot = build_snapshot(
            run_id=self.run_id,
            mode=self.mode,
            scenario_id=self.scenario_id,
            config=self.config,
            config_hash=self.config_hash,
            sm=self.sm,
            frame=self.last_frame,
            result=self.last_result,
            now=now,
            state_reason=self._current_state_reason(),
            active_faults=self.active_faults(),
            stream_clients=self._stream_clients(),
            paused=self.clock.paused,
            speed=self.clock.speed,
            last_event_seq=self.audit.last_seq,
            source_version=self.source_version,
        )
        if publish and self._stream_clients() > 0:
            self._publish({"type": "snapshot", "data": self.snapshot.model_dump(mode="json")})
        return self.snapshot

    def _current_state_reason(self) -> str | None:
        reason = getattr(self.sm, "state_reason", None)
        if isinstance(reason, str) and reason:
            return reason
        return None

    def store_evidence(self, now: float) -> str:
        snap = self.refresh_snapshot(now, publish=False)
        self._snap_counter += 1
        snapshot_id = f"{self.run_id}-snap-{self._snap_counter:05d}"
        jpeg = self.last_frame.annotated_jpeg if self.last_frame else None
        self.db.insert_snapshot(snapshot_id, self.run_id, snap.frame_id, now, snap.model_dump_json(), jpeg)
        return snapshot_id

    # -------------------------------------------------------------------- tick
    def tick(self, now: float) -> None:
        frame = self.source.next_frame(now)
        # Sources may hand back the same frame object until a new one is due; only a
        # different frame counts as new (its events are processed exactly once).
        if frame is not None and frame is self.last_frame:
            frame = None
        if frame is not None:
            self.last_frame = frame
            self.frames += 1
        if self.last_frame is None:
            self.refresh_snapshot(now)
            return
        obs = self.last_frame.observation
        result = self._evaluate(obs, now)
        prev_result = self.last_result
        transitions = list(self.sm.on_evaluation(result, obs.loading_complete, now))
        transitions += list(self.sm.tick(now))
        self.last_result = result
        self._after_transitions(transitions, now)
        self.source.on_station_state(self.sm.state, now)

        decision_changed = prev_result is None or prev_result.decision != result.decision
        needs_evidence = (
            decision_changed
            or any(t.to_status in EVIDENCE_STATUSES for t in result.check_transitions)
            or any(t.to_state in (StationState.HOLD, StationState.FAULT) for t in transitions)
        )
        snapshot_id = self.store_evidence(now) if needs_evidence else None
        self._audit_health(now)
        self._audit_evaluation(result, prev_result, now, snapshot_id)
        self._audit_state_transitions(transitions, now, self._decision_source(result), snapshot_id)
        if frame is not None and frame.events:
            self._handle_frame_events(frame.events, now)
        self.refresh_snapshot(now)

    def _evaluate(self, obs: FrameObservation, now: float) -> EvaluationResult:
        try:
            result = self.evaluator.evaluate(obs, now)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            first = self.eval_error is None
            if msg != self.eval_error:
                log.exception("evaluator failed")
                self.record(
                    AuditEventType.SYSTEM_HEALTH,
                    f"Evaluator error — station forced to FAULT: {msg}",
                    now,
                    data={"error": msg, "check_id": "system.evaluator"},
                )
            self.eval_error = msg
            return evaluator_fault_result(obs, now, msg, self.config.policy_version, first)
        if self.eval_error is not None:
            self.record(
                AuditEventType.SYSTEM_HEALTH,
                "Evaluator recovered — normal verification resumed",
                now,
                data={"previous_error": self.eval_error},
            )
            self.eval_error = None
        return result

    def _after_transitions(self, transitions: list[StateTransition], now: float) -> None:
        for t in transitions:
            if t.from_state == StationState.UNLOADING and t.to_state == StationState.LOADING:
                reset_cycle = getattr(self.evaluator, "reset_cycle", None)
                if callable(reset_cycle):
                    reset_cycle()

    def _decision_source(self, result: EvaluationResult) -> EvidenceSource:
        if result.blocking_reasons:
            return result.blocking_reasons[0].source
        return self.obs_source

    def _audit_health(self, now: float) -> None:
        if self.last_frame is None:
            return
        h = self.last_frame.observation.health
        key = (h.status, h.model_available, h.error)
        if key == self._health_key:
            return
        first = self._health_key is None
        self._health_key = key
        summary = f"Camera {h.camera_id} {h.status.value}"
        if not h.model_available:
            summary += f"; model {h.model_name} unavailable"
        if h.error:
            summary += f" — {h.error}"
        self.record(
            AuditEventType.SYSTEM_HEALTH,
            ("Initial health: " if first else "Health changed: ") + summary,
            now,
            data={
                "camera_id": h.camera_id,
                "status": h.status.value,
                "model_available": h.model_available,
                "model_name": h.model_name,
                "model_version": h.model_version,
                "fps": h.fps,
                "error": h.error,
            },
        )

    def _audit_evaluation(
        self,
        result: EvaluationResult,
        prev: EvaluationResult | None,
        now: float,
        snapshot_id: str | None,
    ) -> None:
        for ct in result.check_transitions:
            frm = ct.from_status.value if ct.from_status else "—"
            self.record(
                AuditEventType.CHECK_TRANSITION,
                f"{ct.check_id}: {frm} → {ct.to_status.value} — {ct.explanation}",
                now,
                source=ct.source,
                data={
                    "check_id": ct.check_id,
                    "from_status": ct.from_status.value if ct.from_status else None,
                    "to_status": ct.to_status.value,
                    "explanation": ct.explanation,
                    "confidence": ct.confidence,
                    "frame_id": ct.frame_id,
                },
                snapshot_id=snapshot_id if ct.to_status in EVIDENCE_STATUSES else None,
            )
        tracks = {a.track_id: a for a in result.articles}
        for track_id, at in result.article_transitions:
            track = tracks.get(track_id)
            self.record(
                AuditEventType.ARTICLE_TRANSITION,
                f"Article {track_id}"
                + (f" ({track.article_class.value}, seat {track.seat_id or '—'})" if track else "")
                + f": {at.from_status.value if at.from_status else '—'} → {at.to_status.value} — {at.reason}",
                now,
                source=track.source if track else self.obs_source,
                data={
                    "track_id": track_id,
                    "article_class": track.article_class.value if track else None,
                    "seat_id": track.seat_id if track else None,
                    "confidence": track.confidence if track else None,
                    "transition": at.model_dump(mode="json"),
                },
            )
        if prev is None or prev.decision != result.decision:
            top = result.blocking_reasons[0] if result.blocking_reasons else None
            frm = prev.decision.value if prev else "—"
            summary = f"Decision {frm} → {result.decision.value}"
            if top is not None:
                summary += f": {top.title}"
            self.record(
                AuditEventType.DECISION_CHANGED,
                summary,
                now,
                source=self._decision_source(result),
                data={
                    "from": prev.decision.value if prev else None,
                    "to": result.decision.value,
                    "blocking": [b.check_id for b in result.blocking_reasons],
                    "reasons": [b.title for b in result.blocking_reasons[:5]],
                    "confidence": top.confidence if top else None,
                },
                snapshot_id=snapshot_id,
            )

    def _audit_state_transitions(
        self,
        transitions: list[StateTransition],
        now: float,
        source: EvidenceSource,
        snapshot_id: str | None,
        confirmation_was: bool | None = None,
    ) -> None:
        for t in transitions:
            data: dict[str, Any] = {
                "from": t.from_state.value,
                "to": t.to_state.value,
                "reason": t.reason,
                "t": t.t,
            }
            if t.from_state == StationState.READY and t.to_state != StationState.DISPATCHING:
                data["confirmation_revoked"] = True
            if t.to_state == StationState.HOLD:
                self.holds += 1
            timer = t.from_state in (StationState.DISPATCHING, *CYCLE_STATES)
            self.record(
                AuditEventType.STATE_TRANSITION,
                f"Station {t.from_state.value} → {t.to_state.value}: {t.reason}"
                + (" (operator confirmation revoked)" if data.get("confirmation_revoked") else ""),
                now,
                source=EvidenceSource.SYSTEM_HEALTH if timer else source,
                data=data,
                snapshot_id=snapshot_id if t.to_state in (StationState.HOLD, StationState.FAULT) else None,
            )
            if t.to_state == StationState.DISPATCHING:
                self.dispatches += 1
                self.record(
                    AuditEventType.DISPATCH,
                    f"Simulated dispatch #{self.dispatches} (no real ride control)",
                    now,
                    source=EvidenceSource.OPERATOR_CONFIRMED,
                    data={"dispatch_number": self.dispatches, "simulated": True},
                )
            elif t.to_state in CYCLE_STATES or (
                t.from_state == StationState.UNLOADING and t.to_state == StationState.LOADING
            ):
                label = {
                    StationState.CYCLE_RUNNING: "Train departed — ride cycle running",
                    StationState.UNLOADING: "Train returned — unloading",
                }.get(t.to_state, "Cycle complete — loading next train")
                self.record(
                    AuditEventType.CYCLE_EVENT,
                    label,
                    now,
                    data={"from": t.from_state.value, "to": t.to_state.value},
                )

    def _handle_frame_events(self, events: list[dict[str, Any]], now: float) -> None:
        from .actions import action_from_event, perform_operator_action

        for ev in events:
            kind = str(ev.get("kind") or ev.get("type") or "")
            if kind == "operator_action":
                action = action_from_event(ev, now)
                if action is None:
                    log.warning("ignoring malformed scripted operator_action event: %s", ev)
                    continue
                try:
                    perform_operator_action(self, action, now, origin="scripted")
                except Exception as e:  # validation errors are already audited
                    log.info("scripted operator action rejected: %s", e)
            elif kind in ("fault_injected", "fault") and ev.get("origin") not in ("inject", "command"):
                self.record(
                    AuditEventType.FAULT_INJECTED,
                    str(ev.get("message") or ev.get("summary") or f"Scripted fault: {ev.get('fault', '')}"),
                    now,
                    data={"origin": "scenario", **{k: v for k, v in ev.items() if k != "kind"}},
                )
            elif kind == "scenario_event":
                self.record(
                    AuditEventType.CYCLE_EVENT,
                    f"Scenario event: {ev.get('message') or ev.get('action')}",
                    now,
                    source=self.obs_source,
                    data={"origin": "scenario", **{k: v for k, v in ev.items() if k != "kind"}},
                )
            elif kind == "fault_cleared":
                self.record(
                    AuditEventType.FAULT_CLEARED,
                    str(ev.get("message") or "Scripted fault cleared"),
                    now,
                    data={"origin": "scenario", **{k: v for k, v in ev.items() if k != "kind"}},
                )

    # -------------------------------------------------------------------- end
    def end(self, now: float, reason: str) -> RunSummary:
        if self.ended_at is not None:
            return self.summary()
        self.record(
            AuditEventType.RUN_ENDED,
            f"Run ended: {reason}",
            now,
            data={"reason": reason, "frames": self.frames, "dispatches": self.dispatches, "holds": self.holds},
        )
        self.ended_at = now
        try:
            self.source.close()
        except Exception:
            log.exception("source.close() failed")
        summary = self.summary()
        self.db.update_run(summary)
        return summary
