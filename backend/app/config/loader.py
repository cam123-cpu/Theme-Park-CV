"""Ride-config loading and validation. Invalid config fails loudly (ConfigError);
there is no silent fallback to defaults."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import ValidationError

from app.domain.models import RideConfig

REPO_ROOT = Path(__file__).resolve().parents[3]


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class LoadedConfig:
    config: RideConfig
    path: Path
    config_hash: str  # sha256 of canonical JSON of the validated config (first 16 hex)


def default_config_path() -> Path:
    env = os.environ.get("CTD_RIDE_CONFIG")
    if not env:
        return REPO_ROOT / "config" / "rides" / "demo_coaster.yaml"
    p = Path(env)
    # Relative paths are taken from the cwd if they exist there, else from the repo root
    # (run scripts start uvicorn from backend/).
    if not p.is_absolute() and not p.exists():
        p = REPO_ROOT / p
    return p


def config_hash(cfg: RideConfig) -> str:
    canonical = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _semantic_checks(cfg: RideConfig) -> list[str]:
    errors: list[str] = []
    seat_ids = set(cfg.seat_ids())
    cam_ids = [c.camera_id for c in cfg.cameras]
    if len(cam_ids) != len(set(cam_ids)):
        errors.append("duplicate camera_id")
    for key in ("primary_camera_simulator", "primary_camera_video"):
        if getattr(cfg, key) not in cam_ids:
            errors.append(f"{key}={getattr(cfg, key)!r} is not a defined camera")
    for cam in cfg.cameras:
        for sid, poly in cam.seat_regions.items():
            if sid not in seat_ids:
                errors.append(f"camera {cam.camera_id}: seat region {sid!r} not in layout")
            if len(poly) < 3:
                errors.append(f"camera {cam.camera_id}: seat region {sid!r} needs >=3 points")
        for z in cam.zones:
            if len(z.polygon) < 3:
                errors.append(f"camera {cam.camera_id}: zone {z.zone_id!r} needs >=3 points")
    sim = next((c for c in cfg.cameras if c.camera_id == cfg.primary_camera_simulator), None)
    if sim is not None:
        missing = seat_ids - set(sim.seat_regions)
        if missing:
            errors.append(f"simulator camera lacks seat regions for {sorted(missing)}")
        sim_gates = {g.gate_id for g in sim.gates}
        for g in cfg.station_policy.gate_ids:
            if g not in sim_gates:
                errors.append(f"station_policy gate {g!r} has no polygon on simulator camera")
    t = cfg.loose_articles.thresholds
    if t.immediate_hold_conf < t.detect_min_conf:
        errors.append("loose_articles.thresholds.immediate_hold_conf must be >= detect_min_conf")
    if cfg.confidence.pass_min_conf < 0.5:
        errors.append("confidence.pass_min_conf below 0.5 is refused (unsafe)")
    return errors


def load_ride_config(path: str | Path | None = None) -> LoadedConfig:
    p = Path(path) if path else default_config_path()
    if not p.exists():
        raise ConfigError(f"ride config not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"ride config {p} is not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"ride config {p} must be a mapping")
    try:
        cfg = RideConfig.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"ride config {p} failed schema validation:\n{e}") from e
    errors = _semantic_checks(cfg)
    if errors:
        raise ConfigError(f"ride config {p} is invalid:\n  - " + "\n  - ".join(errors))
    return LoadedConfig(config=cfg, path=p, config_hash=config_hash(cfg))
