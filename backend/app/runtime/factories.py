"""Lazy construction of concrete run components.

Concrete classes (simulator, vision, evaluator, state machine) are imported inside
the factory methods so the API still boots when one of those packages is missing
or broken; the affected feature then fails with a clear 503.
"""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from app.domain.interfaces import Evaluator, FrameSource, StateMachine
from app.domain.models import RideConfig, RunMode, StationState

from .errors import ModuleUnavailable, RuntimeApiError

log = logging.getLogger(__name__)

VISION_SETUP_INSTRUCTIONS = (
    "Video mode needs the vision pipeline (backend/app/vision) and its model weights. "
    "Install onnxruntime (pip install onnxruntime) and run `python scripts/download_models.py` "
    "from the repo root, then restart the backend. Simulator mode works without them."
)


def _import(module: str, code: str, what: str, detail: Any = None) -> Any:
    try:
        return importlib.import_module(module)
    except Exception as e:  # ImportError or a broken module
        raise ModuleUnavailable(code, f"{what} is unavailable: {e}", detail) from e


@dataclass
class RunComponents:
    source: FrameSource
    evaluator: Evaluator
    state_machine: StateMachine
    camera_id: str


class RunFactory(Protocol):
    def create_source(
        self,
        config: RideConfig,
        mode: RunMode,
        camera_id: str,
        scenario_id: str | None,
        video_source: str | None,
        seed: int | None,
    ) -> FrameSource: ...

    def create_evaluator(self, config: RideConfig, camera_id: str, mode: RunMode) -> Evaluator: ...

    def create_state_machine(self, config: RideConfig) -> StateMachine: ...

    def list_scenarios(self) -> list[dict[str, Any]]: ...

    def fault_presets(self) -> list[dict[str, Any]]: ...

    def vision_status(self) -> dict[str, Any]: ...

    def simulator_available(self) -> bool: ...


def camera_for_mode(config: RideConfig, mode: RunMode) -> str:
    return config.primary_camera_simulator if mode == RunMode.SIMULATOR else config.primary_camera_video


class DefaultRunFactory:
    """Production factory: wires the real modules from the other agents."""

    def __init__(self, scenarios_dir: Path | None = None) -> None:
        self.scenarios_dir = scenarios_dir

    def create_source(
        self,
        config: RideConfig,
        mode: RunMode,
        camera_id: str,
        scenario_id: str | None,
        video_source: str | None,
        seed: int | None,
    ) -> FrameSource:
        if mode == RunMode.SIMULATOR:
            mod = _import("app.simulator.engine", "SIMULATOR_UNAVAILABLE", "The simulator")
            try:
                return mod.SimulatorSource(config, scenario_id or "all_clear", seed=seed)
            except KeyError as e:
                raise RuntimeApiError(404, "SCENARIO_NOT_FOUND", f"Unknown scenario {scenario_id!r}") from e
        status = self.vision_status()
        mod = _import(
            "app.vision.pipeline",
            "VISION_UNAVAILABLE",
            "The vision pipeline",
            {"setup_instructions": VISION_SETUP_INSTRUCTIONS, "vision": status},
        )
        if not video_source:
            raise RuntimeApiError(
                422,
                "VIDEO_SOURCE_REQUIRED",
                "video_source is required for VIDEO runs (e.g. 'sample:<name>', an uploaded file path, "
                "or 'webcam:0').",
            )
        resolver = getattr(mod, "resolve_source", None)
        if callable(resolver):
            try:
                kind, target = resolver(video_source)
            except ValueError as e:
                raise RuntimeApiError(422, "INVALID_VIDEO_SOURCE", str(e), {"video_source": video_source}) from e
            if kind == "file" and not Path(target).is_file():
                raise RuntimeApiError(
                    404,
                    "VIDEO_SOURCE_NOT_FOUND",
                    f"Video file not found: {target}",
                    {"video_source": video_source, "hint": "Upload a clip via POST /api/video/upload or use "
                     "'sample:synthetic_station'."},
                )
        try:
            return mod.VideoSource(config, camera_id, video_source, loop=True)
        except FileNotFoundError as e:
            raise RuntimeApiError(404, "VIDEO_SOURCE_NOT_FOUND", str(e), {"video_source": video_source}) from e
        except Exception as e:
            raise ModuleUnavailable(
                "VISION_UNAVAILABLE",
                f"Could not open video source {video_source!r}: {e}",
                {"setup_instructions": status.get("setup_instructions") or VISION_SETUP_INSTRUCTIONS},
            ) from e

    def create_evaluator(self, config: RideConfig, camera_id: str, mode: RunMode) -> Evaluator:
        mod = _import("app.domain.evaluator", "EVALUATOR_UNAVAILABLE", "The station evaluator")
        return mod.StationEvaluator(config, camera_id, mode)

    def create_state_machine(self, config: RideConfig) -> StateMachine:
        mod = _import("app.domain.state_machine", "STATE_MACHINE_UNAVAILABLE", "The station state machine")
        return mod.StationStateMachine(config, start_state=StationState.LOADING)

    def simulator_available(self) -> bool:
        try:
            importlib.import_module("app.simulator.engine")
            importlib.import_module("app.domain.evaluator")
            importlib.import_module("app.domain.state_machine")
            return True
        except Exception as e:
            log.info("simulator not available: %s", e)
            return False

    def list_scenarios(self) -> list[dict[str, Any]]:
        mod = _import("app.simulator.scenarios", "SIMULATOR_UNAVAILABLE", "The scenario library")
        scenarios = mod.load_scenarios(self.scenarios_dir)
        out = []
        for sid, sc in scenarios.items():
            out.append(
                {
                    "id": sid,
                    "title": sc.title,
                    "description": sc.description,
                    "category": sc.category,
                    "expected": sc.expected.model_dump(mode="json"),
                }
            )
        return out

    def fault_presets(self) -> list[dict[str, Any]]:
        mod = _import("app.simulator.faults", "SIMULATOR_UNAVAILABLE", "The fault preset catalogue")
        return [dict(p) for p in mod.FAULT_PRESETS]

    def vision_status(self) -> dict[str, Any]:
        try:
            mod = importlib.import_module("app.vision")
            fn = getattr(mod, "vision_status", None)
            if fn is None:
                mod = importlib.import_module("app.vision.pipeline")
                fn = mod.vision_status
            return dict(fn())
        except Exception as e:
            return {
                "model_available": False,
                "error": f"vision module unavailable: {e}",
                "setup_instructions": VISION_SETUP_INSTRUCTIONS,
            }
