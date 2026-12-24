"""Single active run lifecycle, 10 Hz loop, controls and locking (DECISIONS #15)."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from pathlib import Path, PureWindowsPath
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from app.audit.manifest import config_sha256
from app.audit.retention import thin_snapshots
from app.config.loader import LoadedConfig, unsafe_config_flags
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
from .factories import DefaultRunFactory, RunFactory, VideoSourcePolicy, camera_for_mode
from .run import Run, new_run_id
from .stream import StreamHub

log = logging.getLogger(__name__)
T = TypeVar("T")

CONTROL_ACTIONS = ("play", "pause", "reset", "speed", "load_scenario")
HEARTBEAT_PERIOD_S = 1.0


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    mode: RunMode = RunMode.SIMULATOR
    scenario_id: str | None = Field(default=None, max_length=200)
    video_source: str | None = Field(default=None, max_length=300)
    speed: float | None = Field(default=None, ge=0.25, le=4.0)
    seed: int | None = Field(default=None, ge=-(2**63), le=2**63 - 1)  # M1: no unbounded ints


def public_path(path: str | Path | None) -> str | None:
    """L1: a path safe to show clients: repo-relative (posix) when inside the repo, else the name."""
    if path is None:
        return None
    from app.config.loader import REPO_ROOT

    win = PureWindowsPath(path)
    if win.drive and not Path(path).is_absolute():  # Windows path on Linux/macOS: Path keeps it whole
        return win.name
    p = Path(path)
    try:
        return p.resolve().relative_to(Path(REPO_ROOT).resolve()).as_posix()
    except (ValueError, OSError):
        return p.name


class RunManager:
    def __init__(
        self,
        loaded: LoadedConfig,
        db: Database,
        factory: RunFactory | None = None,
        clock_factory: Callable[[float], Clock] = lambda speed: RunClock(speed=speed),
        loop_enabled: bool = True,
        tick_hz: float = 10.0,
        video_policy: VideoSourcePolicy | None = None,
    ) -> None:
        self.loaded = loaded
        self.db = db
        self.factory: RunFactory = factory or DefaultRunFactory()
        self.clock_factory = clock_factory
        self.loop_enabled = loop_enabled
        self.tick_period = 1.0 / tick_hz
        self.video_policy = video_policy or VideoSourcePolicy()
        self._last_heartbeat = 0.0
        self.hub = StreamHub()
        self.run: Run | None = None
        self._task: asyncio.Task[None] | None = None
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._task_loop: asyncio.AbstractEventLoop | None = None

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

    async def call_in_thread(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Like ``call`` but off the event loop (source construction, inference, DB writes)."""
        async with self._get_lock():
            return await asyncio.to_thread(fn, *args, **kwargs)

    async def start_run_async(self, req: RunRequest) -> StationSnapshot:
        """``start_run`` in a worker thread; the tick loop is started on the event loop."""
        async with self._get_lock():
            snap = await asyncio.to_thread(self.start_run, req)
            if self.run is not None and (self._task is None or self._task.done()):
                self._start_loop()
            return snap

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
        video_source: str | None = None
        if req.mode == RunMode.SIMULATOR:
            scenario_id = req.scenario_id or "all_clear"
            self._check_scenario(scenario_id)
        else:
            scenario_id = None
            video_source = self.video_policy.normalize(req.video_source)
        camera_id = camera_for_mode(cfg, req.mode)
        # Build everything first so a failure leaves the previous run untouched.
        source_arg = self.video_policy.factory_argument(video_source) if video_source else None
        source = self.factory.create_source(cfg, req.mode, camera_id, scenario_id, source_arg, req.seed)
        run: Run | None = None
        try:
            evaluator = self.factory.create_evaluator(cfg, camera_id, req.mode)
            sm = _with_mode(self.factory.create_state_machine(cfg), req.mode)
            try:
                self.stop_run("superseded by a new run")
            except Exception:
                log.exception("stopping the previous run failed")
                self.run = None
            clock = self.clock_factory(req.speed if req.speed is not None else 1.0)
            run_id = new_run_id()
            run = Run(
                run_id=run_id,
                config=cfg,
                config_hash=self.loaded.config_hash,
                mode=req.mode,
                scenario_id=scenario_id,
                video_source=video_source,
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
        except Exception:
            _close_quietly(source)
            raise
        # From here the run is registered: failures must not leave a zombie run without a
        # loop. Audit problems and the first tick are handled fail-safe (FAULT), the loop is
        # always started, and the client gets the (FAULT) snapshot.
        self.run = run
        now = clock.now()
        try:
            self._audit_run_start(run, req, scenario_id, video_source, camera_id, now)
        except Exception as e:
            run.force_fault(now, "tick", f"Run start could not be audited: {type(e).__name__}: {e}")
        try:
            self.db.apply_retention(cfg.audit.retention_runs, protect=run_id)
        except Exception:
            log.exception("audit retention failed")
        run.safe_tick(now)
        self._start_loop()
        try:
            return run.snapshot or run.refresh_snapshot(now)
        except Exception as e:
            raise RuntimeApiError(
                500, "SNAPSHOT_FAILED", f"Run {run_id} started but no snapshot could be built: {e}",
                {"run_id": run_id},
            ) from e

    def _audit_run_start(
        self,
        run: Run,
        req: RunRequest,
        scenario_id: str | None,
        video_source: str | None,
        camera_id: str,
        now: float,
    ) -> None:
        cfg = self.loaded.config
        unsafe = unsafe_config_flags(cfg)
        run.record(
            AuditEventType.RUN_STARTED,
            f"Run started in {req.mode.value} mode"
            + (f" (scenario {scenario_id})" if scenario_id else f" (source {video_source})")
            + (" — UNSAFE CONFIG: " + ", ".join(unsafe) if unsafe else ""),
            now,
            data={
                "unsafe_config": unsafe,
                "mode": req.mode.value,
                "scenario_id": scenario_id,
                "video_source": video_source,
                "camera_id": camera_id,
                "speed": run.clock.speed,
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
                "path": public_path(self.loaded.path),
                "hash_chain": cfg.audit.hash_chain,
                "config_json_sha256": config_sha256(cfg.model_dump(mode="json")),  # binds runs.config_json
                "operator_confirmation_required": cfg.station_policy.operator_confirmation_required,
                "unsafe_config": unsafe,
            },
        )
        if scenario_id:
            run.record(
                AuditEventType.SCENARIO_LOADED,
                f"Scenario {scenario_id} loaded",
                now,
                data={"scenario_id": scenario_id},
            )

    def _check_scenario(self, scenario_id: str) -> None:
        try:
            known = [s["id"] for s in self.factory.list_scenarios()]
        except ModuleUnavailable:
            return  # source construction will report the real problem
        if scenario_id not in known:
            raise RuntimeApiError(
                404, "SCENARIO_NOT_FOUND", f"Unknown scenario {act.short_repr(scenario_id)}", {"available": known}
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
            return  # called from a worker thread: start_run_async starts the loop
        self._task_loop = loop
        self._task = loop.create_task(self._loop(self.run.run_id if self.run else ""))

    def _stop_loop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        loop = self._task_loop
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if loop is not None and running is not loop and not loop.is_closed():
            loop.call_soon_threadsafe(task.cancel)  # Task.cancel is not thread-safe
        else:
            task.cancel()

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
        if run is None:
            return
        if run.clock.paused:
            # Heartbeat (L1): keep clients from showing a stale feed while paused.
            mono = time.monotonic()
            if mono - self._last_heartbeat >= HEARTBEAT_PERIOD_S:
                self._last_heartbeat = mono
                run.refresh_snapshot(run.clock.now())
            return
        run.safe_tick(run.clock.now())
        thin_snapshots(run)  # bounded evidence storage; pruning is recorded in the chain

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
        if action.action_type in act.PROCEED_ACTIONS and not run.clock.paused and not run.runtime_faults:
            # H4: evaluate the current world first (under the same lock), so CONFIRM / DISPATCH
            # never act on an evaluation that predates a change.
            run.safe_tick(run.clock.now())
        return act.perform_operator_action(run, action, run.clock.now(), origin="operator")

    def live_tail(self, run_id: str) -> tuple[int, str] | None:
        """In-memory (last_seq, last_hash) of the active run, for verification."""
        if self.run is not None and self.run.run_id == run_id:
            return self.run.audit.last_seq, self.run.audit.last_hash
        return None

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
                if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                    raise TypeError("speed must be a number")
                clock.set_speed(validate_speed(float(value)))
            except (TypeError, ValueError, ArithmeticError) as e:  # M1: float(10**400) -> OverflowError
                raise RuntimeApiError(
                    422, "INVALID_SPEED", "speed must be a number between 0.25 and 4", {"value": act.short_repr(value)}
                ) from e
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
                422, "UNKNOWN_CONTROL", f"Unknown control action {act.short_repr(action)}", {"allowed": list(CONTROL_ACTIONS)}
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
        run.sm = _with_mode(self.factory.create_state_machine(run.config), run.mode)
        run.last_frame = None
        run.last_result = None
        run.result_invalid = None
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
        run.safe_tick(now)


def _with_mode(sm: Any, mode: RunMode) -> Any:
    """L1: tell the state machine the run mode (BEGIN_CHECKS latches loading only in VIDEO)."""
    if hasattr(sm, "mode") and getattr(sm, "mode", None) is None:
        sm.mode = mode
    return sm


def _close_quietly(source: Any) -> None:
    try:
        source.close()
    except Exception:
        log.exception("source.close() failed")
