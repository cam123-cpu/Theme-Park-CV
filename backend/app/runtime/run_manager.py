"""Single active run lifecycle, 10 Hz loop, controls and locking (DECISIONS #15)."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, Field

from app.config.loader import LoadedConfig
from app.domain.models import (
    AuditEventType,
    OperatorAction,
    OperatorActionResult,
    RunMode,
    RunSummary,
    StationSnapshot,
    StationState,
)
from app.storage.db import Database

from . import actions as act
from .clock import Clock, RunClock, validate_speed
from .errors import ModuleUnavailable, RuntimeApiError, no_active_run
from .factories import DefaultRunFactory, RunFactory, camera_for_mode
from .run import Run, new_run_id
from .stream import StreamHub

log = logging.getLogger(__name__)
T = TypeVar("T")

CONTROL_ACTIONS = ("play", "pause", "reset", "speed", "load_scenario")


class RunRequest(BaseModel):
    mode: RunMode = RunMode.SIMULATOR
    scenario_id: str | None = None
    video_source: str | None = None
    speed: float | None = Field(default=None, ge=0.25, le=4.0)
    seed: int | None = None


class RunManager:
    def __init__(
        self,
        loaded: LoadedConfig,
        db: Database,
        factory: RunFactory | None = None,
        clock_factory: Callable[[float], Clock] = lambda speed: RunClock(speed=speed),
        loop_enabled: bool = True,
        tick_hz: float = 10.0,
    ) -> None:
        self.loaded = loaded
        self.db = db
        self.factory: RunFactory = factory or DefaultRunFactory()
        self.clock_factory = clock_factory
        self.loop_enabled = loop_enabled
        self.tick_period = 1.0 / tick_hz
        self.hub = StreamHub()
        self.run: Run | None = None
        self._task: asyncio.Task[None] | None = None
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    # ----------------------------------------------------------------- locking
    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    async def call(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Run a synchronous manager method under the single asyncio lock."""
        async with self._get_lock():
            return fn(*args, **kwargs)

    # --------------------------------------------------------------- lifecycle
    @property
    def config(self):  # noqa: ANN201 - RideConfig
        return self.loaded.config

    def require_run(self) -> Run:
        if self.run is None:
            raise no_active_run()
        return self.run

    def start_run(self, req: RunRequest) -> StationSnapshot:
        cfg = self.loaded.config
        if req.mode == RunMode.SIMULATOR:
            scenario_id = req.scenario_id or "all_clear"
            self._check_scenario(scenario_id)
        else:
            scenario_id = None
        camera_id = camera_for_mode(cfg, req.mode)
        # Build everything first so a failure leaves the previous run untouched.
        source = self.factory.create_source(cfg, req.mode, camera_id, scenario_id, req.video_source, req.seed)
        try:
            evaluator = self.factory.create_evaluator(cfg, camera_id, req.mode)
            sm = self.factory.create_state_machine(cfg)
        except Exception:
            try:
                source.close()
            finally:
                pass
            raise
        self.stop_run("superseded by a new run")
        clock = self.clock_factory(req.speed if req.speed is not None else 1.0)
        run_id = new_run_id()
        run = Run(
            run_id=run_id,
            config=cfg,
            config_hash=self.loaded.config_hash,
            mode=req.mode,
            scenario_id=scenario_id,
            video_source=req.video_source,
            camera_id=camera_id,
            source=source,
            evaluator=evaluator,
            state_machine=sm,
            clock=clock,
            db=self.db,
            publish=self.hub.publish,
            stream_clients=lambda: self.hub.client_count,
        )
        self.db.insert_run(run.summary(), cfg.model_dump(mode="json"))
        self.run = run
        now = clock.now()
        run.record(
            AuditEventType.RUN_STARTED,
            f"Run started in {req.mode.value} mode"
            + (f" (scenario {scenario_id})" if scenario_id else f" (source {req.video_source})"),
            now,
            data={
                "mode": req.mode.value,
                "scenario_id": scenario_id,
                "video_source": req.video_source,
                "camera_id": camera_id,
                "speed": clock.speed,
                "seed": req.seed,
                "disclaimer": "Decision-support prototype. Simulated interlock. Not a certified safety system.",
            },
        )
        run.record(
            AuditEventType.CONFIG_LOADED,
            f"Config {cfg.config_version} loaded (hash {self.loaded.config_hash}, policy {cfg.policy_version})",
            now,
            data={
                "config_version": cfg.config_version,
                "config_hash": self.loaded.config_hash,
                "policy_version": cfg.policy_version,
                "path": str(self.loaded.path),
            },
        )
        if scenario_id:
            run.record(
                AuditEventType.SCENARIO_LOADED,
                f"Scenario {scenario_id} loaded",
                now,
                data={"scenario_id": scenario_id},
            )
        self.db.apply_retention(cfg.audit.retention_runs, protect=run_id)
        run.tick(now)
        self._start_loop()
        return run.snapshot or run.refresh_snapshot(now)

    def _check_scenario(self, scenario_id: str) -> None:
        try:
            known = [s["id"] for s in self.factory.list_scenarios()]
        except ModuleUnavailable:
            return  # source construction will report the real problem
        if scenario_id not in known:
            raise RuntimeApiError(
                404, "SCENARIO_NOT_FOUND", f"Unknown scenario {scenario_id!r}", {"available": known}
            )

    def stop_run(self, reason: str = "stopped") -> RunSummary | None:
        self._stop_loop()
        run, self.run = self.run, None
        if run is None:
            return None
        return run.end(run.clock.now(), reason)

    # -------------------------------------------------------------------- loop
    def _start_loop(self) -> None:
        if not self.loop_enabled:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._task = loop.create_task(self._loop(self.run.run_id if self.run else ""))

    def _stop_loop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task = None

    async def _loop(self, run_id: str) -> None:
        while self.run is not None and self.run.run_id == run_id:
            t0 = time.monotonic()
            try:
                async with self._get_lock():
                    # Off the event loop: video inference must not stall websocket sends.
                    await asyncio.to_thread(self.tick)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("tick failed")
            await asyncio.sleep(max(0.0, self.tick_period - (time.monotonic() - t0)))

    def tick(self) -> None:
        run = self.run
        if run is None or run.clock.paused:
            return
        run.tick(run.clock.now())

    # ---------------------------------------------------------------- queries
    def current_snapshot(self) -> StationSnapshot:
        run = self.require_run()
        return run.snapshot or run.refresh_snapshot(run.clock.now(), publish=False)

    def list_runs(self) -> list[RunSummary]:
        runs = self.db.list_runs()
        if self.run is not None:
            live = self.run.summary()
            runs = [live if r.run_id == live.run_id else r for r in runs]
        return runs

    def run_summary(self, run_id: str) -> RunSummary | None:
        if self.run is not None and self.run.run_id == run_id:
            return self.run.summary()
        return self.db.get_run(run_id)

    # ---------------------------------------------------------------- actions
    def operator_action(self, action: OperatorAction) -> OperatorActionResult:
        run = self.require_run()
        return act.perform_operator_action(run, action, run.clock.now(), origin="operator")

    def inject_fault(self, preset_id: str | None, command: dict[str, Any] | None) -> dict[str, Any]:
        run = self.require_run()
        presets: list[dict[str, Any]] | None
        try:
            presets = self.factory.fault_presets()
        except ModuleUnavailable:
            if preset_id is not None:
                raise
            presets = None
        return act.inject_fault(run, run.clock.now(), preset_id, command, presets)

    def clear_faults(self) -> dict[str, Any]:
        run = self.require_run()
        return act.clear_faults(run, run.clock.now())

    def control(self, action: str, value: Any = None) -> StationSnapshot:
        run = self.require_run()
        clock = run.clock
        if action == "play":
            clock.resume()
        elif action == "pause":
            clock.pause()
        elif action == "speed":
            try:
                clock.set_speed(validate_speed(float(value)))
            except (TypeError, ValueError) as e:
                raise RuntimeApiError(422, "INVALID_SPEED", "speed must be a number between 0.25 and 4", {"value": value}) from e
        elif action == "reset":
            self._reset(run, run.scenario_id)
        elif action == "load_scenario":
            if run.mode != RunMode.SIMULATOR:
                raise RuntimeApiError(409, "NOT_SIMULATOR", "load_scenario is only available in SIMULATOR mode")
            if not isinstance(value, str) or not value:
                raise RuntimeApiError(422, "SCENARIO_REQUIRED", "value must be a scenario id")
            self._check_scenario(value)
            self._reset(run, value)
        else:
            raise RuntimeApiError(
                422, "UNKNOWN_CONTROL", f"Unknown control action {action!r}", {"allowed": list(CONTROL_ACTIONS)}
            )
        return run.refresh_snapshot(clock.now())

    def _reset(self, run: Run, scenario_id: str | None) -> None:
        now = run.clock.now()
        if run.mode == RunMode.SIMULATOR:
            reply = run.source.apply_control({"type": "load_scenario", "scenario_id": scenario_id}, now)
            if not reply.get("ok", False):
                raise RuntimeApiError(
                    422, "CONTROL_REJECTED", str(reply.get("message") or "Scenario load rejected"), reply
                )
        else:
            run.source.apply_control({"type": "restart"}, now)
        prev_state = run.sm.state
        run.evaluator.reset()
        run.sm = self.factory.create_state_machine(run.config)
        run.last_frame = None
        run.last_result = None
        run.injected_faults.clear()
        run.scenario_id = scenario_id
        self.db.update_run(run.summary())
        if scenario_id:
            run.record(
                AuditEventType.SCENARIO_LOADED,
                f"Scenario {scenario_id} (re)loaded — station reset to LOADING",
                now,
                data={"scenario_id": scenario_id, "reset": True},
            )
        run.record(
            AuditEventType.STATE_TRANSITION,
            f"Station {prev_state.value} → {StationState.LOADING.value}: run reset",
            now,
            data={"from": prev_state.value, "to": StationState.LOADING.value, "reason": "run reset"},
        )
        run.tick(now)
