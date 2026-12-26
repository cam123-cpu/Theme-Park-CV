"""Lazy construction of concrete run components.

Concrete classes (simulator, vision, evaluator, state machine) are imported inside
the factory methods so the API still boots when one of those packages is missing
or broken; the affected feature then fails with a clear 503.
"""

from __future__ import annotations

import importlib
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from app.domain.interfaces import Evaluator, FrameSource, StateMachine
from app.domain.models import RideConfig, RunMode, StationState

from .errors import ModuleUnavailable, RuntimeApiError

log = logging.getLogger(__name__)

VISION_SETUP_INSTRUCTIONS = (
    "Video mode needs the vision pipeline (backend/app/vision) and its model weights. "
    "From the repo root, run scripts/setup.sh again (Windows: scripts\\setup.ps1): it installs onnxruntime and "
    "runs scripts/download_models.py. Then restart the backend. Simulator mode works without them."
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


SAMPLE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,120}$")
UPLOAD_NAME_RE = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]{0,199}$")
WEBCAM_RE = re.compile(r"^[0-9]$")  # L4: device index 0-9
VIDEO_SOURCE_FORMS = ["sample:<name>", "upload:<filename>", "webcam:<index>"]


_TRUE_FLAGS = ("1", "true", "yes", "on")


def _env_flag(name: str, default: bool) -> bool:
    """Opt-in flags (e.g. CTD_ALLOW_WEBCAM): only an explicit 1/true/yes/on enables; a typo
    or any other value means off, never "on by accident"."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in _TRUE_FLAGS


def _default_upload_dir() -> Path:
    from app.config.loader import REPO_ROOT

    return Path(os.environ.get("CTD_UPLOAD_DIR", REPO_ROOT / "data" / "uploads"))


@dataclass
class VideoSourcePolicy:
    """Which video sources a client may name (M6). Arbitrary server paths are never accepted.

    * ``sample:<name>`` — a clip under ``sample_data/`` (name: ``[A-Za-z0-9_-]+``). With ``CTD_ONLY_SAMPLE`` only that
      one: ``scripts/run_bench.sh --clip`` starts the app with the seats of one clip.
    * ``upload:<filename>`` — a file previously stored by ``POST /api/video/upload``.
    * ``webcam:<index>`` — a local camera, only when ``allow_webcam`` (setting / env
      ``CTD_ALLOW_WEBCAM``; default **off** (L4) — ``scripts/run_bench.sh`` enables it).
    """

    upload_dir: Path = field(default_factory=_default_upload_dir)
    allow_webcam: bool = field(default_factory=lambda: _env_flag("CTD_ALLOW_WEBCAM", False))
    only_sample: str | None = field(default_factory=lambda: os.environ.get("CTD_ONLY_SAMPLE") or None)

    def normalize(self, raw: str | None) -> str:
        """Validate a client-supplied source; returns the canonical form stored in the audit log."""
        if not raw:
            raise RuntimeApiError(
                422,
                "VIDEO_SOURCE_REQUIRED",
                "video_source is required for VIDEO runs.",
                {"allowed_forms": VIDEO_SOURCE_FORMS},
            )
        kind, _, value = raw.strip().partition(":")
        if kind == "sample" and SAMPLE_NAME_RE.match(value):
            if self.only_sample and value != self.only_sample:
                raise RuntimeApiError(
                    403,
                    "OTHER_CLIP",
                    f"This demo was started for the clip {self.only_sample}, with the seats of that clip. To play {value}, "
                    f"stop it and run scripts/run_bench.sh --clip {value}.",
                )
            return f"sample:{value}"
        if kind == "upload" and UPLOAD_NAME_RE.match(value):
            self.upload_path(value)  # containment check
            return f"upload:{value}"
        if kind == "webcam" and WEBCAM_RE.match(value):
            if not self.allow_webcam:
                raise RuntimeApiError(
                    403, "WEBCAM_DISABLED", "Webcam sources are disabled (set CTD_ALLOW_WEBCAM=1 to enable)."
                )
            return f"webcam:{int(value)}"
        raise RuntimeApiError(
            422,
            "INVALID_VIDEO_SOURCE",
            "video_source must be one of sample:<name>, upload:<filename> or webcam:<index>; "
            "server file paths are not accepted.",
            {"video_source": raw[:200], "allowed_forms": VIDEO_SOURCE_FORMS},
        )

    def upload_path(self, filename: str) -> Path:
        root = self.upload_dir.resolve()
        path = (root / filename).resolve()
        if not path.is_relative_to(root) or path == root:
            raise RuntimeApiError(422, "INVALID_VIDEO_SOURCE", "Upload name escapes the upload directory.")
        return path

    def factory_argument(self, canonical: str) -> str:
        """What the source factory opens: uploads become their absolute path, others pass through."""
        if canonical.startswith("upload:"):
            return str(self.upload_path(canonical.split(":", 1)[1]))
        return canonical


def public_source(source: str | None) -> str | None:
    """L1: a video source safe to echo to clients — canonical forms pass, file paths become their name."""
    if source is None:
        return None
    if source.startswith(("sample:", "upload:", "webcam:")):
        return source
    return Path(source).name or "(file)"


def _scrub(text: str, *paths: str | None) -> str:
    """Replace absolute paths in an exception message with their file name (L1)."""
    for p in paths:
        if p and not p.startswith(("sample:", "upload:", "webcam:")):
            text = text.replace(p, Path(p).name)
            text = text.replace(str(Path(p)), Path(p).name)
    return text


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
                "video_source is required for VIDEO runs (e.g. 'sample:<name>', 'upload:<filename>' "
                "or 'webcam:0').",
            )
        resolver = getattr(mod, "resolve_source", None)
        if callable(resolver):
            try:
                kind, target = resolver(video_source)
            except ValueError as e:
                raise RuntimeApiError(
                    422, "INVALID_VIDEO_SOURCE", _scrub(str(e), video_source),
                    {"video_source": public_source(video_source)},
                ) from e
            if kind == "file" and not Path(target).is_file():
                raise RuntimeApiError(
                    404,
                    "VIDEO_SOURCE_NOT_FOUND",
                    f"Video file not found: {public_source(video_source)}",
                    {"video_source": public_source(video_source), "hint": "Upload a clip via POST /api/video/upload or use "
                     "'sample:synthetic_station'."},
                )
        try:
            return mod.VideoSource(config, camera_id, video_source, loop=True)
        except FileNotFoundError as e:
            raise RuntimeApiError(
                404, "VIDEO_SOURCE_NOT_FOUND", f"Video file not found: {public_source(video_source)}",
                {"video_source": public_source(video_source)},
            ) from e
        except Exception as e:
            raise ModuleUnavailable(
                "VISION_UNAVAILABLE",
                f"Could not open video source {public_source(video_source)!r}: {_scrub(str(e), video_source)}",
                {"setup_instructions": status.get("setup_instructions") or VISION_SETUP_INSTRUCTIONS},
            ) from e

    def create_evaluator(self, config: RideConfig, camera_id: str, mode: RunMode) -> Evaluator:
        mod = _import("app.domain.evaluator", "EVALUATOR_UNAVAILABLE", "The station evaluator")
        if mode == RunMode.SIMULATOR and len(config.simulator_camera_ids()) > 1:
            # Multi-camera branch (ARCHITECTURE §11): one evaluator per simulated camera, fused.
            fusion = _import("app.fusion", "EVALUATOR_UNAVAILABLE", "The multi-camera fusion evaluator")
            return fusion.create_evaluator(config, camera_id, mode)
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
        presets = mod.FAULT_PRESETS
        presets_for = getattr(mod, "presets_for", None)
        if callable(presets_for):
            # Multi-camera configs also offer the per-camera presets.
            try:
                from app.config import load_ride_config

                presets = presets_for(load_ride_config().config)
            except Exception as e:  # config problems surface elsewhere; keep the base catalogue
                log.info("camera presets unavailable: %s", e)
        return [dict(p) for p in presets]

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
