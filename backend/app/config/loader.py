"""Ride-config loading and validation. Invalid config fails loudly (ConfigError);
there is no silent fallback to defaults."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from app.domain.models import ArticleLocation, Posture, RestraintState, RideConfig

REPO_ROOT = Path(__file__).resolve().parents[3]

log = logging.getLogger(__name__)


class ConfigError(RuntimeError):
    pass


class UnsafeYamlError(ValueError):
    """A YAML file was refused before parsing (too large, or uses anchors/aliases)."""


# Pen-test: YAML hardening for every repo YAML (ride configs and scenarios).
# No shipped file comes near 1 MB or uses anchors/aliases, so aliases are refused outright:
# that removes "billion laughs" style alias expansion, and a config stays readable as written.
MAX_YAML_BYTES = 1_000_000
# Round 2: bounds checked in the (linear, non-recursive) event pass, before the recursive
# composer/constructor runs - deep nesting would otherwise end in RecursionError.
MAX_YAML_DEPTH = 64
MAX_YAML_EVENTS = 500_000


class _StrictSafeLoader(yaml.SafeLoader):
    """SafeLoader that refuses duplicate mapping keys (the last one would silently win, e.g.
    a second ``hash_chain:`` flipping a safety toggle) and merge keys (``<<``)."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                raise UnsafeYamlError(
                    f"line {key_node.start_mark.line + 1}: YAML merge keys ('<<') are not allowed (refused)"
                )
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in seen
                seen.add(key)
            except TypeError:  # unhashable key: SafeConstructor rejects it below
                continue
            if duplicate:
                raise UnsafeYamlError(f"line {key_node.start_mark.line + 1}: duplicate mapping key {key!r} (refused)")
        return super().construct_mapping(node, deep=deep)


def safe_yaml_load(path: str | Path, *, max_bytes: int = MAX_YAML_BYTES) -> Any:
    """``yaml.safe_load`` with a file-size cap, a nesting/event cap, a ban on anchors/aliases,
    merge keys and duplicate keys.

    Raises :class:`UnsafeYamlError` (a ``ValueError``) for a refused file - including inputs
    that would exhaust the parser (RecursionError) or exceed Python's int-digit limit - and
    lets ``yaml.YAMLError`` / ``UnicodeDecodeError`` through for malformed YAML."""
    p = Path(path)
    with p.open("rb") as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise UnsafeYamlError(f"{p.name}: YAML file exceeds {max_bytes} bytes (refused)")
    text = data.decode("utf-8")
    try:
        # Event stream is linear in the input: aliases are reported, never expanded.
        depth = 0
        for count, event in enumerate(yaml.parse(text, Loader=yaml.SafeLoader)):
            if count > MAX_YAML_EVENTS:
                raise UnsafeYamlError(f"{p.name}: YAML file has more than {MAX_YAML_EVENTS} nodes (refused)")
            if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None):
                raise UnsafeYamlError(f"{p.name}: YAML anchors/aliases are not allowed (refused)")
            if isinstance(event, (yaml.MappingStartEvent, yaml.SequenceStartEvent)):
                depth += 1
                if depth > MAX_YAML_DEPTH:
                    raise UnsafeYamlError(f"{p.name}: YAML nesting deeper than {MAX_YAML_DEPTH} (refused)")
            elif isinstance(event, (yaml.MappingEndEvent, yaml.SequenceEndEvent)):
                depth -= 1
        return yaml.load(text, Loader=_StrictSafeLoader)  # noqa: S506 - SafeLoader subclass
    except UnsafeYamlError as e:
        if str(e).startswith(f"{p.name}:"):
            raise
        raise UnsafeYamlError(f"{p.name}: {e}") from e
    except RecursionError as e:
        raise UnsafeYamlError(f"{p.name}: YAML structure is too deeply nested (refused)") from e
    except ValueError as e:  # e.g. an integer beyond sys.get_int_max_str_digits()
        raise UnsafeYamlError(f"{p.name}: YAML value refused ({e})") from e


# Pen-test: toggles that switch off a safety check, gate, stabilization, audit integrity or
# privacy. A config that sets any of them is refused unless this env var is exactly "1";
# when allowed, the flags are exposed (LoadedConfig.unsafe_overrides / unsafe_config_flags).
UNSAFE_CONFIG_ENV = "CTD_ALLOW_UNSAFE_CONFIG"
MIN_PASS_STABLE_FRAMES = 3  # below this, HOLD->PASS stabilization is effectively off
MIN_CLEAR_STABLE_FRAMES = 3  # below this, loose-article RECHECK->CLEARED is effectively unverified


def unsafe_config_flags(cfg: RideConfig) -> list[str]:
    """Every safety-weakening toggle set in ``cfg`` as ``"dotted.name=value"`` (stable order).

    Empty for the shipped configs. Call it on the live config to surface overrides
    (``/api/health``, ``RUN_STARTED``); it never raises."""
    flags: list[str] = []
    sp = cfg.station_policy
    if not sp.operator_confirmation_required:
        flags.append("station_policy.operator_confirmation_required=false")
    if not sp.require_operator_visual_check:
        flags.append("station_policy.require_operator_visual_check=false")
    if not sp.require_train_alignment:
        flags.append("station_policy.require_train_alignment=false")
    seat = cfg.seat_policy
    if not seat.belt_required:
        flags.append("seat_policy.belt_required=false")
    if seat.empty_seat_restraint_policy == "PASS":
        flags.append("seat_policy.empty_seat_restraint_policy=PASS")
    if Posture.SLUMPED not in seat.blocking_postures:
        flags.append("seat_policy.blocking_postures=missing SLUMPED")
    la = cfg.loose_articles
    if not la.platform_objects_block:
        flags.append("loose_articles.platform_objects_block=false")
    if not la.ambiguous_blocks:
        flags.append("loose_articles.ambiguous_blocks=false")
    for cls in sorted(la.classes, key=lambda c: c.value):
        action = la.classes[cls].action
        if action != "HOLD":
            flags.append(f"loose_articles.classes.{cls.value}.action={action}")
    if la.thresholds.clear_stable_frames < MIN_CLEAR_STABLE_FRAMES:
        flags.append(f"loose_articles.thresholds.clear_stable_frames={la.thresholds.clear_stable_frames}")
    if cfg.stability.pass_stable_frames < MIN_PASS_STABLE_FRAMES:
        flags.append(f"stability.pass_stable_frames={cfg.stability.pass_stable_frames}")
    if not cfg.fusion.require_all_cameras:
        flags.append("fusion.require_all_cameras=false")
    if not cfg.audit.hash_chain:
        flags.append("audit.hash_chain=false")
    if not cfg.privacy.face_blur:
        flags.append("privacy.face_blur=false")
    return flags


def unsafe_config_allowed() -> bool:
    return os.environ.get(UNSAFE_CONFIG_ENV) == "1"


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
    # Safety-weakening toggles accepted because CTD_ALLOW_UNSAFE_CONFIG=1 (empty otherwise).
    unsafe_overrides: tuple[str, ...] = ()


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
        raw = safe_yaml_load(p)
    except UnsafeYamlError as e:
        raise ConfigError(f"ride config {p} refused: {e}") from e
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise ConfigError(f"ride config {p} is not valid YAML: {e}") from e
    except (RecursionError, ValueError) as e:  # never a raw traceback for a hostile file
        raise ConfigError(f"ride config {p} refused: {type(e).__name__}: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"ride config {p} must be a mapping")
    try:
        cfg = RideConfig.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"ride config {p} failed schema validation:\n{e}") from e
    errors = _semantic_checks(cfg)
    if errors:
        raise ConfigError(f"ride config {p} is invalid:\n  - " + "\n  - ".join(errors))
    flags = unsafe_config_flags(cfg)
    if flags:
        if not unsafe_config_allowed():
            raise ConfigError(
                f"ride config {p} disables safety checks (refused):\n  - " + "\n  - ".join(flags)
                + f"\nSet {UNSAFE_CONFIG_ENV}=1 only for a deliberate, supervised test; the overrides are then"
                " reported in /api/health and the run's audit trail."
            )
        log.warning("UNSAFE ride config %s accepted via %s=1: %s", p, UNSAFE_CONFIG_ENV, ", ".join(flags))
    return LoadedConfig(config=cfg, path=p, config_hash=config_hash(cfg), unsafe_overrides=tuple(flags))
