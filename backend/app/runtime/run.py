"""One active run: the per-tick pipeline source -> evaluator -> state machine -> audit."""

from __future__ import annotations

import logging
import secrets
import sqlite3
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from app.audit.events import AuditLog
from app.domain.interfaces import Evaluator, FrameSource, SourceFrame, StateMachine
from app.domain.models import (
    AuditEvent,
    AuditEventType,
    CameraStatus,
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
from .failsafe import RUNTIME_CHECK_ID, evaluator_fault_result, runtime_fault_result
from .ride_log import RideLog, source_kind
from .snapshot import build_snapshot

log = logging.getLogger(__name__)

EVIDENCE_STATUSES = {CheckStatus.HOLD, CheckStatus.UNKNOWN, CheckStatus.FAULT}
CYCLE_STATES = {StationState.CYCLE_RUNNING, StationState.UNLOADING}

Publisher = Callable[[dict[str, Any]], None]

# Runtime fault keys cleared by the next fully successful tick (transient failures).
TRANSIENT_FAULTS = ("tick", "action")
TICK_ERROR_REPORT_INTERVAL_S = 10.0
TAIL_ANCHOR_INTERVAL_S = 1.0
DISK_FULL = {
    "title": "The computer's disk is full — verification unavailable",
    "action": "Free up space on this computer. The checks come back by themselves once the event log can be saved again.",
}
VISION_MAX_HZ = 15.0  # VIDEO mode: max rate of {"type": "vision"} overlay messages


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
        # H4: wall-clock (monotonic) time last_result was produced, and why it is no longer
        # valid (fault injected / source control / faults cleared) until a fresh frame.
        self.last_result_wall: float | None = None
        self.result_invalid: str | None = None
        self.snapshot: StationSnapshot | None = None
        self.state_reason: str | None = None
        self.injected_faults: list[str] = []
        self.frames = 0
        self.dispatches = 0
        self.holds = 0
        self._health_key: tuple[Any, ...] | None = None
        self._extra_health_keys: dict[str, tuple[Any, ...]] = {}
        self._snap_counter = 0
        self.ride_log = RideLog(db, run_id, config.ride_name, source_kind(mode, video_source))
        self.eval_error: str | None = None
        # Fail-safe runtime faults (key -> message). While any is set the station is held in
        # FAULT: evaluation is replaced by a synthetic ``system.runtime`` FAULT result and
        # CONFIRM_CLEAR / DISPATCH are refused.
        self.runtime_faults: dict[str, str] = {}
        self._tick_error: str | None = None
        self._tick_error_count = 0
        self._tick_error_reported_at: float | None = None
        # Audit persistence: events the DB has not accepted yet, retried in order.
        self._unpersisted: deque[AuditEvent] = deque()
        self.persist_error: str | None = None
        self._persist_alert: str | None = None
        self._persist_recovered = False
        self._in_health_record = False
        self._tail_written_at = 0.0
        self._vision_frame_id: int | None = None
        self._vision_sent: deque[float] = deque(maxlen=int(VISION_MAX_HZ))  # send times, last second
        self.audit = AuditLog(
            run_id,
            config_hash,
            listeners=[self._persist_event, self._publish_event],
            hash_chain=config.audit.hash_chain,
            key=db.audit_key(), snapshot_hashes=db.snapshot_hashes,  # keyed chain + evidence hashes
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
        self._unpersisted.append(event)
        self._flush_persist()
        mono = time.monotonic()
        final = event.event_type == AuditEventType.RUN_ENDED
        if final or mono - self._tail_written_at >= TAIL_ANCHOR_INTERVAL_S:
            try:
                self.db.update_run_tail(self.run_id, event.seq, event.hash)
                self._tail_written_at = mono
            except Exception:
                log.exception("could not update the audit tail anchor")

    def _flush_persist(self) -> bool:
        """Store pending events in seq order. A DB failure keeps them queued (never dropped)."""
        while self._unpersisted:
            ev = self._unpersisted[0]
            try:
                self.db.append_event(ev)
            except sqlite3.IntegrityError:
                pass  # already stored (e.g. a commit that reported failure late)
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                if self.persist_error is None:
                    self._persist_alert = msg
                self.persist_error = msg
                log.error("audit persistence failed at seq %s: %s", ev.seq, msg)
                return False
            self._unpersisted.popleft()
        if self.persist_error is not None:
            self.persist_error = None
            self._persist_recovered = True
        return True

    @property
    def unpersisted_count(self) -> int:
        return len(self._unpersisted)

    @property
    def degraded(self) -> bool:
        return bool(self.runtime_faults) or self.persist_error is not None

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
        event = self.audit.append(
            event_type,
            summary,
            timestamp=now,
            source=source,
            source_version=self.source_version,
            frame_id=self.frame_id,
            data=data,
            snapshot_id=snapshot_id,
        )
        self._persistence_health(now)
        return event

    def _persistence_health(self, now: float) -> None:
        """Turn persistence failures/recoveries into audited health events (non-reentrant)."""
        if self._in_health_record or (self._persist_alert is None and not self._persist_recovered):
            return
        self._in_health_record = True
        try:
            if self._persist_alert is not None:
                msg, self._persist_alert = self._persist_alert, None
                self.runtime_faults["audit_persist"] = f"Audit log could not be stored: {msg}"
                self.record(
                    AuditEventType.SYSTEM_HEALTH,
                    f"Audit persistence failed — station forced to FAULT until storage recovers: {msg}",
                    now,
                    data={"error": msg, "unpersisted_from_seq": self._unpersisted[0].seq if self._unpersisted
                          else None, "check_id": RUNTIME_CHECK_ID, "degraded": True},
                )
            if self._persist_recovered:
                self._persist_recovered = False
                self.runtime_faults.pop("audit_persist", None)
                self.record(
                    AuditEventType.SYSTEM_HEALTH,
                    "Audit persistence recovered — queued events stored",
                    now,
                    data={"degraded": self.degraded},
                )
        finally:
            self._in_health_record = False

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
            chain_valid=(
                None
                if self.ended_at is None or not self.audit.hash_chain
                else self.audit.verify()
            ),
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
        ride_data = self.ride_log.view(self.last_result, self.camera_now(now))
        self.snapshot = self._guard_actions(self.snapshot).model_copy(update={"ride_data": ride_data})
        if publish and self._stream_clients() > 0:
            self._publish({"type": "snapshot", "data": self.snapshot.model_dump(mode="json")})
        return self.snapshot

    def camera_now(self, now: float) -> CameraStatus | None:
        """The camera's own word, or STALE when its last picture is too old to say anything about now."""
        if self.last_frame is None:
            return None
        h = self.last_frame.observation.health
        old = (now - h.frame_timestamp) * 1000.0 > self.config.system_health.stale_frame_timeout_ms
        return CameraStatus.STALE if old else h.status

    def invalidate_result(self, reason: str) -> None:
        """The world changed under the last evaluation (H4): refuse CONFIRM / DISPATCH until a
        fresh frame has been evaluated."""
        self.result_invalid = reason

    def _guard_actions(self, snap: StationSnapshot) -> StationSnapshot:
        """Reflect the runtime proceed guards (paused / invalidated result) in the snapshot."""
        from .actions import PAUSED_REFUSAL

        why = PAUSED_REFUSAL if self.clock.paused else (
            f"Evaluation out of date ({self.result_invalid}) — wait for a fresh frame"
            if self.result_invalid else None)
        a = snap.actions
        if why is None or not (a.can_confirm or a.can_dispatch):
            return snap
        acts = a.model_copy(update={
            "can_confirm": False,
            "can_dispatch": False,
            "confirm_disabled_reason": why if a.can_confirm else a.confirm_disabled_reason,
            "dispatch_disabled_reason": why if a.can_dispatch else a.dispatch_disabled_reason,
        })
        return snap.model_copy(update={"actions": acts})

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
    def safe_tick(self, now: float) -> bool:
        """``tick`` that never raises: a failure is audited (throttled) and forces FAULT."""
        try:
            if self._unpersisted:
                self._flush_persist()
                self._persistence_health(now)
            self.tick(now)
        except Exception as e:
            self._on_tick_error(now, e)
            return False
        self._clear_transient_faults(now)
        return True

    def _on_tick_error(self, now: float, exc: Exception) -> None:
        msg = f"{type(exc).__name__}: {exc}"
        self._tick_error_count += 1
        report = (
            msg != self._tick_error
            or self._tick_error_reported_at is None
            or now - self._tick_error_reported_at >= TICK_ERROR_REPORT_INTERVAL_S
        )
        if report:
            log.error("run tick failed: %s", msg, exc_info=exc)
            self._tick_error_reported_at = now
        self._tick_error = msg
        self.force_fault(
            now,
            "tick",
            f"Runtime tick failed: {msg}",
            report=report,
            extra={"error": msg, "failures": self._tick_error_count},
        )

    def _clear_transient_faults(self, now: float) -> None:
        cleared = [k for k in TRANSIENT_FAULTS if k in self.runtime_faults]
        if not cleared:
            return
        for k in cleared:
            self.runtime_faults.pop(k, None)
        failures, self._tick_error_count = self._tick_error_count, 0
        self._tick_error = None
        self._tick_error_reported_at = None
        try:
            self.record(
                AuditEventType.SYSTEM_HEALTH,
                "Runtime recovered — normal verification resumes (a new CONFIRM_CLEAR is required)",
                now,
                data={"cleared": cleared, "failures": failures, "degraded": self.degraded},
            )
        except Exception:
            log.exception("could not audit runtime recovery")

    def _runtime_fault_result(self, now: float, message: str) -> EvaluationResult:
        obs = self.last_frame.observation if self.last_frame else None
        already = self.last_result is not None and any(
            c.check_id == RUNTIME_CHECK_ID for c in self.last_result.checks
        )
        return runtime_fault_result(
            camera_id=obs.camera_id if obs else self.camera_id,
            frame_id=obs.frame_id if obs else None,
            now=now,
            policy_version=self.config.policy_version,
            first=not already,
            explanation=f"Runtime error — verification unavailable: {message}",
            **(DISK_FULL if "disk is full" in message else {}),  # SQLite's own words
        )

    def force_fault(
        self,
        now: float,
        key: str,
        message: str,
        *,
        report: bool = True,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Drive the station to FAULT after a runtime failure, auditing it best-effort.

        Never raises. State changes made before the failure may not have their own audit
        events; the SYSTEM_HEALTH event records the station state at the time of the fault.
        """
        self.runtime_faults[key] = message
        prev = self.last_result
        transitions: list[StateTransition] = []
        result = None
        try:
            result = self._runtime_fault_result(now, message)
            obs = self.last_frame.observation if self.last_frame else None
            transitions = list(self.sm.on_evaluation(result, obs.loading_complete if obs else False, now))
            self.last_result = result
            self.last_result_wall = time.monotonic()
        except Exception:
            log.exception("could not drive the state machine to FAULT")
        try:
            if report:
                self.record(
                    AuditEventType.SYSTEM_HEALTH,
                    f"{message} — station forced to FAULT",
                    now,
                    data={
                        "fault": key,
                        "message": message,
                        "station_state": self.sm.state.value,
                        "check_id": RUNTIME_CHECK_ID,
                        "degraded": True,
                        "note": "state changes made earlier in the failed step may lack their own audit events",
                        **(extra or {}),
                    },
                )
            if result is not None:
                self._audit_evaluation(result, prev, now, None)
            self._audit_state_transitions(transitions, now, EvidenceSource.SYSTEM_HEALTH, None)
        except Exception:
            log.exception("could not audit runtime fault")
        try:
            self.source.on_station_state(self.sm.state, now)
        except Exception:
            log.exception("source.on_station_state failed")
        try:
            self.refresh_snapshot(now)
        except Exception:
            log.exception("could not refresh snapshot after runtime fault")

    def _safe_store_evidence(self, now: float) -> str | None:
        try:
            return self.store_evidence(now)
        except Exception as e:
            log.exception("evidence snapshot could not be stored")
            self.record(
                AuditEventType.SYSTEM_HEALTH,
                f"Evidence snapshot could not be stored: {type(e).__name__}: {e}",
                now,
                data={"error": f"{type(e).__name__}: {e}"},
            )
            return None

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
        if frame is not None and any(e.get("type") == "loading_restarted" for e in frame.events):
            self.sm.restart_loading()  # before the evaluation, so no check passes on the old BEGIN_CHECKS
        result = self._evaluate(obs, now)
        prev_result = self.last_result
        transitions = list(self.sm.on_evaluation(result, obs.loading_complete, now))
        transitions += list(self.sm.tick(now))
        self.last_result = result
        self.last_result_wall = time.monotonic()
        if frame is not None:
            self.result_invalid = None  # a fresh frame was evaluated after the invalidation
        # Audit first; side effects that can fail independently (evidence storage, source
        # notification, reset_cycle) come after or are isolated so they cannot leave a
        # state transition unaudited.
        decision_changed = prev_result is None or prev_result.decision != result.decision
        needs_evidence = (
            decision_changed
            or any(t.to_status in EVIDENCE_STATUSES for t in result.check_transitions)
            or any(t.to_state in (StationState.HOLD, StationState.FAULT) for t in transitions)
        )
        snapshot_id = self._safe_store_evidence(now) if needs_evidence else None
        self._audit_health(now)
        self._audit_evaluation(result, prev_result, now, snapshot_id)
        self._audit_state_transitions(transitions, now, self._decision_source(result), snapshot_id)
        self._after_transitions(transitions, now)
        self.source.on_station_state(self.sm.state, now)
        if frame is not None and frame.events:
            self._handle_frame_events(frame.events, now)
        self.refresh_snapshot(now)
        if frame is not None:
            self._publish_vision()

    def _publish_vision(self) -> None:
        """VIDEO mode: publish the source's structured overlay for the newest processed frame
        as {"type": "vision", "data": VisionOverlay}: at most VISION_MAX_HZ messages in any
        1-second window (a sliding window, so two frames processed back-to-back after a slow
        tick are both sent); the hub keeps only the newest pending one per client. Never
        allowed to break the tick."""
        if self.mode != RunMode.VIDEO:
            return
        overlay = getattr(self.source, "latest_overlay", None)
        if self._stream_clients() <= 0:
            # Nobody is watching. Count it as sent, or a browser opened after the camera died would get
            # this old overlay as if it were new.
            self._vision_frame_id = getattr(overlay, "frame_id", None)
            return
        if overlay is None or getattr(overlay, "frame_id", None) == self._vision_frame_id:
            return
        mono = time.monotonic()
        sent = self._vision_sent
        if len(sent) == sent.maxlen and mono - sent[0] < 1.0:
            return
        try:
            from app.vision.overlay import vision_message  # lazy: simulator runs never import vision

            msg = vision_message(overlay, self.last_result)
        except Exception:
            log.exception("vision overlay message failed")
            return
        self._vision_frame_id = overlay.frame_id
        sent.append(mono)
        self._publish(msg)

    def _evaluate(self, obs: FrameObservation, now: float) -> EvaluationResult:
        if self.runtime_faults:
            return self._runtime_fault_result(now, "; ".join(self.runtime_faults.values()))
        try:
            extra = self.last_frame.extra_observations if self.last_frame is not None else None
            if extra and getattr(self.evaluator, "multi_camera", False):
                # Multi-camera branch: the other cameras' observations of this tick (a re-used
                # frame re-evaluates their last observations with the new now -> stale -> FAULT).
                result = self.evaluator.evaluate(obs, now, extra_observations=extra)  # type: ignore[call-arg]
            else:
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
        # Multi-camera branch: the other simulated cameras' health changes are audited too.
        for cid, other in (getattr(self.last_frame, "extra_observations", None) or {}).items():
            oh = other.health
            okey = (oh.status, oh.model_available, oh.error)
            prev = self._extra_health_keys.get(cid)
            if okey != prev:
                self._extra_health_keys[cid] = okey
                self.record(
                    AuditEventType.SYSTEM_HEALTH,
                    ("Initial health: " if prev is None else "Health changed: ")
                    + f"Camera {cid} {oh.status.value}" + (f" — {oh.error}" if oh.error else ""),
                    now,
                    data={"camera_id": cid, "status": oh.status.value, "model_available": oh.model_available,
                          "fps": oh.fps, "error": oh.error},
                )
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
                self.ride_log.sent_off(self.last_result, t.t)
            elif t.to_state in CYCLE_STATES or (
                t.from_state == StationState.UNLOADING and t.to_state == StationState.LOADING
            ):
                if t.to_state == StationState.UNLOADING:
                    self.ride_log.came_back(t.t)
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
            elif kind == "loading_restarted":
                self.record(AuditEventType.SYSTEM_HEALTH, str(ev.get("message")), now)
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
        try:
            if self._unpersisted:
                self._flush_persist()
            self.record(
                AuditEventType.RUN_ENDED,
                f"Run ended: {reason}",
                now,
                data={
                    "reason": reason,
                    "frames": self.frames,
                    "dispatches": self.dispatches,
                    "holds": self.holds,
                    "unpersisted_events": len(self._unpersisted),
                },
            )
        except Exception:
            log.exception("could not audit RUN_ENDED")
        self.ended_at = now
        try:
            self.source.close()
        except Exception:
            log.exception("source.close() failed")
        summary = self.summary()
        try:
            self.db.update_run(summary)
        except Exception:
            log.exception("could not store the final run summary")
        return summary
