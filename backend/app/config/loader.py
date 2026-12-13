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

from app.domain.models import ArticleLocation, Posture, RestraintState, RideConfig

REPO_ROOT = Path(__file__).resolve().parents[3]


class ConfigError(RuntimeError):
    pass


# M3: policy values that can never be "safe", whatever a config file says.
UNSAFE_RESTRAINT_PASS_STATES = frozenset({RestraintState.OPEN, RestraintState.PARTIAL, RestraintState.UNKNOWN})
UNSAFE_SECURED_LOCATIONS = frozenset({
    ArticleLocation.HAND, ArticleLocation.LAP, ArticleLocation.FEET, ArticleLocation.HEAD,
    ArticleLocation.OPEN_BAG, ArticleLocation.OPEN_POCKET, ArticleLocation.HANGING,
    ArticleLocation.SEAT_UNSPECIFIED, ArticleLocation.UNKNOWN, ArticleLocation.PLATFORM,
    ArticleLocation.RESTRICTED_ZONE, ArticleLocation.EXIT_PATH,
})
REQUIRED_BLOCKING_POSTURES = frozenset({Posture.STANDING, Posture.LEANING_OUT})
# (dotted name, getter, comparison, bound): value must satisfy ``op(value, bound)``.
SAFETY_BOUNDS: tuple[tuple[str, object, str, float], ...] = (
    ("system_health.stale_frame_timeout_ms", lambda c: c.system_health.stale_frame_timeout_ms, "<=", 5000.0),
    ("system_health.min_fps", lambda c: c.system_health.min_fps, ">=", 1.0),
    ("stability.immediate_hold_min_conf", lambda c: c.stability.immediate_hold_min_conf, "<=", 0.9),
    ("confidence.max_occlusion_fraction", lambda c: c.confidence.max_occlusion_fraction, "<=", 0.6),
    ("system_health.min_lighting_score", lambda c: c.system_health.min_lighting_score, ">=", 0.2),
    ("system_health.max_global_occlusion", lambda c: c.system_health.max_global_occlusion, "<=", 0.6),
    ("confidence.occupancy_min_conf", lambda c: c.confidence.occupancy_min_conf, ">=", 0.5),
    ("loose_articles.thresholds.detect_min_conf", lambda c: c.loose_articles.thresholds.detect_min_conf, "<=", 0.5),
)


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
    errors.extend(_policy_safety_checks(cfg))
    return errors


def _policy_safety_checks(cfg: RideConfig) -> list[str]:
    """M3: refuse configs whose policy would let an unsafe state count as safe."""
    errors: list[str] = []
    sp = cfg.seat_policy
    bad = sorted(s.value for s in sp.restraint_pass_states if s in UNSAFE_RESTRAINT_PASS_STATES)
    if bad:
        errors.append(f"seat_policy.restraint_pass_states must not contain {bad} (unsafe)")
    if not sp.restraint_pass_states:
        errors.append("seat_policy.restraint_pass_states must not be empty")
    missing = sorted(p.value for p in REQUIRED_BLOCKING_POSTURES if p not in sp.blocking_postures)
    if missing:
        errors.append(f"seat_policy.blocking_postures must include {missing}")
    bad = sorted(loc.value for loc in cfg.loose_articles.approved_secured_locations if loc in UNSAFE_SECURED_LOCATIONS)
    if bad:
        errors.append(f"loose_articles.approved_secured_locations must not contain {bad} (not a secured location)")
    if not cfg.station_policy.gate_ids:
        errors.append("station_policy.gate_ids must not be empty (every station has at least one gate to verify)")
    for name, get, op, bound in SAFETY_BOUNDS:
        value = get(cfg)  # type: ignore[operator]
        ok = value <= bound if op == "<=" else value >= bound
        if value != value or not ok:  # NaN never satisfies a bound
            errors.append(f"{name}={value!r} must be {op} {bound:g} (unsafe)")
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
