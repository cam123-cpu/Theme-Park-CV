"""Test doubles for the runtime: FakeSource, FakeEvaluator, FakeStateMachine, FakeFactory."""

from __future__ import annotations

from typing import Any

from app.domain.interfaces import SourceFrame
from app.domain.models import (
    BlockingReason,
    CameraHealth,
    CameraStatus,
    CheckScope,
    CheckStatus,
    CheckTransition,
    DispatchDecision,
    EvaluationResult,
    EvidenceSource,
    FrameObservation,
    HighlightTarget,
    OperatorAction,
    OperatorActionResult,
    OperatorActionType,
    RideConfig,
    RunMode,
    Severity,
    StateTransition,
    StationCheck,
    StationState,
    TrainObservation,
)
from app.runtime.errors import ModuleUnavailable

SIM = EvidenceSource.SIMULATED_GROUND_TRUTH
DECISION_TO_STATUS = {
    DispatchDecision.CLEAR: CheckStatus.PASS,
    DispatchDecision.PENDING: CheckStatus.WARN,
    DispatchDecision.HOLD: CheckStatus.HOLD,
    DispatchDecision.FAULT: CheckStatus.FAULT,
}


def make_obs(frame_id: int, t: float, *, loading_complete: bool = True, mode: RunMode = RunMode.SIMULATOR,
             status: CameraStatus = CameraStatus.OK) -> FrameObservation:
    src = SIM if mode == RunMode.SIMULATOR else EvidenceSource.MODEL_INFERENCE
    return FrameObservation(
        frame_id=frame_id,
        timestamp=t,
        camera_id="sim_overhead",
        mode=mode,
        source=src,
        source_version="fake-source/1.0",
        seats=[],
        train=TrainObservation(present=True, aligned=True, confidence=0.99, source=src),
        health=CameraHealth(
            camera_id="sim_overhead",
            status=status,
            frame_timestamp=t,
            fps=10.0,
            inference_latency_ms=1.0,
            model_name="fake",
            model_version="1",
        ),
        loading_complete=loading_complete,
    )


class FakeSource:
    def __init__(self, mode: RunMode = RunMode.SIMULATOR, scenario_id: str | None = "all_clear") -> None:
        self.mode = mode
        self.source_version = "fake-source/1.0"
        self.scenario_id = scenario_id
        self.frame_id = 0
        self.dead = False
        self.loading_complete = True
        self.camera_status = CameraStatus.OK
        self.jpeg: bytes | None = b"\xff\xd8fakejpeg\xff\xd9" if mode == RunMode.VIDEO else None
        self.pending_events: list[dict[str, Any]] = []
        self.controls: list[dict[str, Any]] = []
        self.station_states: list[StationState] = []
        self.reject_controls = False
        self.closed = False
        self.repeat_frame = False  # mimic SimulatorSource: hand back the same frame object
        self._last: SourceFrame | None = None

    def next_frame(self, now: float) -> SourceFrame | None:
        if self.dead:
            return None
        if self.repeat_frame and self._last is not None:
            return self._last
        self.frame_id += 1
        events, self.pending_events = self.pending_events, []
        obs = make_obs(self.frame_id, now, loading_complete=self.loading_complete, mode=self.mode,
                       status=self.camera_status)
        self._last = SourceFrame(observation=obs, annotated_jpeg=self.jpeg, events=events)
        return self._last

    def on_station_state(self, state: StationState, now: float) -> None:
        self.station_states.append(state)

    def apply_control(self, command: dict[str, Any], now: float) -> dict[str, Any]:
        self.controls.append(command)
        if self.reject_controls:
            return {"ok": False, "message": "rejected by fake"}
        return {"ok": True, "message": f"applied {command.get('type')}"}

    def close(self) -> None:
        self.closed = True


class FakeEvaluator:
    def __init__(self) -> None:
        self.decision = DispatchDecision.CLEAR
        self.pending_warnings: list[str] = []
        self.articles: list[Any] = []
        self.calls: list[tuple[int, float]] = []
        self.actions: list[OperatorAction] = []
        self.reject_actions = False
        self.resets = 0
        self.cycle_resets = 0
        self._last_status: CheckStatus | None = None

    def evaluate(self, obs: FrameObservation, now: float) -> EvaluationResult:
        self.calls.append((obs.frame_id, now))
        status = DECISION_TO_STATUS[self.decision]
        transitions = []
        if status != self._last_status:
            transitions.append(
                CheckTransition(check_id="station.gate.G1", from_status=self._last_status, to_status=status,
                                t=now, frame_id=obs.frame_id, explanation=f"gate {status.value}", source=SIM,
                                confidence=0.9)
            )
            self._last_status = status
        check = StationCheck(
            check_id="station.gate.G1", name="Gate G1", scope=CheckScope.STATION, kind="gate", subject_id="G1",
            status=status, raw_status=status, severity=Severity.CRITICAL, confidence=0.9, source=SIM,
            timestamp=now, frame_id=obs.frame_id, explanation=f"gate {status.value}", recommended_action="close",
            blocks_dispatch=True, rule_id="gate", policy_version="policy-test",
        )
        reasons = []
        if self.decision in (DispatchDecision.HOLD, DispatchDecision.FAULT):
            reasons.append(
                BlockingReason(rank=1, check_id=check.check_id, scope=check.scope, subject_id="G1", status=status,
                               severity=Severity.CRITICAL, title="Gate G1 open", explanation="open",
                               recommended_action="close gate", source=SIM, confidence=0.9,
                               highlight=HighlightTarget(kind="gate", ids=["G1"]))
            )
        return EvaluationResult(
            frame_id=obs.frame_id, timestamp=now, decision=self.decision, checks=[check], seats=[],
            articles=list(self.articles), blocking_reasons=reasons, check_transitions=transitions,
            pending_warnings=list(self.pending_warnings), policy_version="policy-test",
        )

    def apply_operator_action(self, action: OperatorAction, now: float) -> OperatorActionResult:
        self.actions.append(action)
        if self.reject_actions:
            return OperatorActionResult(accepted=False, message="fake evaluator rejects", action=action)
        return OperatorActionResult(accepted=True, message="ok", action=action)

    def reset(self) -> None:
        self.resets += 1
        self._last_status = None

    def reset_cycle(self) -> None:
        self.cycle_resets += 1


class FakeStateMachine:
    """Small implementation of ARCHITECTURE §6 for runtime tests."""

    def __init__(self, config: RideConfig | None = None, dispatching_s: float = 2.0, cycle_s: float = 3.0,
                 unloading_s: float = 1.0) -> None:
        self.state = StationState.LOADING
        self.operator_confirmed = False
        self.durations = {
            StationState.DISPATCHING: dispatching_s,
            StationState.CYCLE_RUNNING: cycle_s,
            StationState.UNLOADING: unloading_s,
        }
        self._entered = 0.0
        self.actions: list[OperatorAction] = []

    def _go(self, to: StationState, now: float, reason: str) -> list[StateTransition]:
        if to == self.state:
            return []
        t = StateTransition(from_state=self.state, to_state=to, t=now, reason=reason)
        self.state = to
        self._entered = now
        return [t]

    def on_evaluation(self, result: EvaluationResult, loading_complete: bool, now: float) -> list[StateTransition]:
        if self.state in self.durations:
            return []
        d = result.decision
        if self.state == StationState.LOADING:
            if d == DispatchDecision.FAULT:
                return self._go(StationState.FAULT, now, "fault")
            return self._go(StationState.CHECKING, now, "loading complete") if loading_complete else []
        if not loading_complete:
            self.operator_confirmed = False
            return self._go(StationState.LOADING, now, "loading resumed")
        if d != DispatchDecision.CLEAR:
            self.operator_confirmed = False
        target = {
            DispatchDecision.FAULT: StationState.FAULT,
            DispatchDecision.HOLD: StationState.HOLD,
            DispatchDecision.PENDING: StationState.CHECKING,
        }.get(d, StationState.READY if self.operator_confirmed else StationState.CHECKING)
        return self._go(target, now, f"decision {d.value}")

    def on_operator_action(self, action: OperatorAction, result: EvaluationResult | None,
                           now: float) -> tuple[OperatorActionResult, list[StateTransition]]:
        self.actions.append(action)
        a = action.action_type
        if a == OperatorActionType.CONFIRM_CLEAR:
            if self.state == StationState.CHECKING and result and result.decision == DispatchDecision.CLEAR:
                self.operator_confirmed = True
                return OperatorActionResult(accepted=True, message="confirmed", action=action), self._go(
                    StationState.READY, now, "operator confirmed")
            return OperatorActionResult(accepted=False, message="cannot confirm now", action=action), []
        if a == OperatorActionType.DISPATCH:
            if (self.state == StationState.READY and self.operator_confirmed and result
                    and result.decision == DispatchDecision.CLEAR and not result.pending_warnings):
                self.operator_confirmed = False
                return OperatorActionResult(accepted=True, message="dispatched", action=action), self._go(
                    StationState.DISPATCHING, now, "operator dispatched")
            return OperatorActionResult(accepted=False, message="not ready to dispatch", action=action), []
        return OperatorActionResult(accepted=True, message="noted", action=action), []

    def tick(self, now: float) -> list[StateTransition]:
        dur = self.durations.get(self.state)
        if dur is None or now - self._entered < dur:
            return []
        nxt = {
            StationState.DISPATCHING: StationState.CYCLE_RUNNING,
            StationState.CYCLE_RUNNING: StationState.UNLOADING,
            StationState.UNLOADING: StationState.LOADING,
        }[self.state]
        return self._go(nxt, now, "timer")


class FakeFactory:
    SCENARIOS = [
        {"id": "all_clear", "title": "All clear", "description": "d", "category": "baseline", "expected": {}},
        {"id": "gate_open", "title": "Gate open", "description": "d", "category": "station", "expected": {}},
    ]
    PRESETS = [
        {"id": "camera_freeze", "label": "Camera freeze", "category": "system", "description": "d",
         "command": {"type": "freeze"}},
    ]

    def __init__(self, vision_available: bool = False) -> None:
        self.vision_available = vision_available
        self.sources: list[FakeSource] = []
        self.evaluators: list[FakeEvaluator] = []
        self.state_machines: list[FakeStateMachine] = []

    @property
    def source(self) -> FakeSource:
        return self.sources[-1]

    @property
    def evaluator(self) -> FakeEvaluator:
        return self.evaluators[-1]

    @property
    def sm(self) -> FakeStateMachine:
        return self.state_machines[-1]

    def create_source(self, config: RideConfig, mode: RunMode, camera_id: str, scenario_id: str | None,
                      video_source: str | None, seed: int | None) -> FakeSource:
        if mode == RunMode.VIDEO and not self.vision_available:
            raise ModuleUnavailable("VISION_UNAVAILABLE", "The vision pipeline is unavailable: fake",
                                    {"setup_instructions": "install onnxruntime; python scripts/download_models.py"})
        src = FakeSource(mode, scenario_id)
        self.sources.append(src)
        return src

    def create_evaluator(self, config: RideConfig, camera_id: str, mode: RunMode) -> FakeEvaluator:
        ev = FakeEvaluator()
        self.evaluators.append(ev)
        return ev

    def create_state_machine(self, config: RideConfig) -> FakeStateMachine:
        sm = FakeStateMachine(config)
        self.state_machines.append(sm)
        return sm

    def list_scenarios(self) -> list[dict[str, Any]]:
        return [dict(s) for s in self.SCENARIOS]

    def fault_presets(self) -> list[dict[str, Any]]:
        return [dict(p) for p in self.PRESETS]

    def vision_status(self) -> dict[str, Any]:
        return {"model_available": self.vision_available, "error": None if self.vision_available else "fake missing",
                "setup_instructions": "python scripts/download_models.py"}

    def simulator_available(self) -> bool:
        return True
