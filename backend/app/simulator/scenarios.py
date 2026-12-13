"""Scenario loading and validation (config/scenarios/*.yaml, one scenario per file).

A scenario file is a :class:`ScenarioDefinition` mapping:

``initial`` (applied at every boarding-cycle start)
    empty_seats: [seat ids]           seats with no rider this cycle
    articles: [{object_id, class, location, seat?, occluded?, x?}]
    lighting: 0..1                    camera lighting (default 1.0)
    skip_operator_check: bool         operator never performs VISUAL_CHECK
    restraint_overrides: {seat: state} final restraint state left by boarding

``timeline``
    events ``{t, action, params}``; ``t`` is seconds after the boarding-cycle
    start (the timeline replays every cycle). Action vocabulary: see
    :mod:`app.simulator.actions` (set_restraint, set_belt, set_posture,
    set_occupied, add_article, move_article, remove_article, drop_article,
    set_gate, person_enter_zone, person_leave, operator_skip_check,
    operator_check, set_lighting, occlude_seat, clear_occlusion, occlude_camera,
    camera_freeze, camera_fail, camera_restore, glare, view_disagreement,
    operator_stand, operator_return, operator_action). Camera actions take an
    optional ``camera`` (multi-camera simulator).

``expected``
    decision at the end of the scenario (``duration_s``), the blocking check
    ids that must be present (superset match), ``settle_by_s``, and
    ``article_seats`` (object id -> expected association, null = none).

``checkpoints``
    optional ``[{t, decision, blocking_checks?}]`` for multi-stage scenarios.

Invalid files raise ``ValueError`` (no silent skipping): pydantic errors,
duplicate ids, unknown actions / params / initial keys.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.config.loader import REPO_ROOT, safe_yaml_load
from app.domain.models import (
    ArticleClass,
    ArticleLocation,
    DispatchDecision,
    RestraintState,
    ScenarioDefinition,
)

from .actions import validate_action
from .entities import INITIAL_KEYS

SCENARIO_DIR = REPO_ROOT / "config" / "scenarios"

REQUIRED_SCENARIOS: tuple[str, ...] = (
    "all_clear", "lap_bar_open", "restraint_partially_lowered", "seatbelt_unbuckled", "loose_phone",
    "rider_leaning_out", "rider_slumped", "gate_open", "gate_obstructed", "person_in_restricted_zone",
    "operator_check_missing", "occluded_seat", "empty_seat_restraint_open", "camera_stale",
    "low_light_uncertain", "multiple_faults", "loose_hat", "bag_on_lap", "bottle_between_feet",
    "phone_in_hand", "phone_in_open_pocket", "item_in_storage_bin_pass", "secured_zippered_pouch_pass",
    "object_dropped_on_platform", "ambiguous_object_occluded", "loose_article_cleared_by_operator",
    "loose_article_demo_sequence", "ambiguous_seat_association",
    # multi-camera (ARCHITECTURE §11): need config.simulator_cameras with the demo's three cameras
    "occlusion_resolved_by_second_angle", "camera_disagreement_restraint", "platform_camera_failed",
    "operator_blocks_platform_view", "glare_on_exit_camera",
)
# Scenarios whose expected result depends on multi-camera fusion (a single overhead camera
# would decide differently). Single-camera tests skip them.
MULTI_CAMERA_SCENARIOS: frozenset[str] = frozenset({
    "occlusion_resolved_by_second_angle", "camera_disagreement_restraint", "platform_camera_failed",
    "operator_blocks_platform_view", "glare_on_exit_camera",
})


def _validate_initial(sid: str, initial: dict[str, Any]) -> None:
    unknown = set(initial) - INITIAL_KEYS
    if unknown:
        raise ValueError(f"scenario {sid!r}: unknown initial keys {sorted(unknown)}")
    for art in initial.get("articles", []):
        for key in ("object_id", "class", "location"):
            if key not in art:
                raise ValueError(f"scenario {sid!r}: initial article missing {key!r}")
        ArticleClass(art["class"])
        ArticleLocation(art["location"])
    for state in initial.get("restraint_overrides", {}).values():
        RestraintState(state)


def validate_scenario(sc: ScenarioDefinition) -> None:
    try:
        _validate_initial(sc.scenario_id, sc.initial)
        for ev in sc.timeline:
            validate_action(ev.action, ev.params)
        for cp in sc.checkpoints:
            if "t" not in cp or "decision" not in cp:
                raise ValueError("checkpoint needs t and decision")
            DispatchDecision(cp["decision"])
            if not isinstance(cp.get("blocking_checks", []), list):
                raise ValueError("checkpoint blocking_checks must be a list")
    except ValueError as exc:
        raise ValueError(f"scenario {sc.scenario_id!r}: {exc}") from exc
    if sc.expected.settle_by_s > sc.duration_s:
        raise ValueError(f"scenario {sc.scenario_id!r}: settle_by_s exceeds duration_s")


def load_scenarios(dir: Path | None = None) -> dict[str, ScenarioDefinition]:
    directory = Path(dir) if dir is not None else SCENARIO_DIR
    files = sorted(directory.glob("*.yaml"))
    if not files:
        raise ValueError(f"no scenario files in {directory}")
    out: dict[str, ScenarioDefinition] = {}
    for path in files:
        raw = safe_yaml_load(path)  # size cap + no anchors/aliases (pen-test); raises ValueError
        if not isinstance(raw, dict):
            raise ValueError(f"{path.name}: scenario file must be a mapping")
        try:
            sc = ScenarioDefinition.model_validate(raw)
        except ValidationError as exc:
            raise ValueError(f"{path.name}: invalid scenario: {exc}") from exc
        if sc.scenario_id in out:
            raise ValueError(f"{path.name}: duplicate scenario_id {sc.scenario_id!r}")
        validate_scenario(sc)
        out[sc.scenario_id] = sc
    return out
