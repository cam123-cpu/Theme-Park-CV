"""Scenario/fault action vocabulary applied to the simulated world.

Every action is ``(action, params)``. Actions that push an entity away from its
nominal all-clear state register a *fault key* (e.g. ``seat:C2-R1-S2:restraint``)
with a human label in ``world.faults``; restorative actions remove the key.
``clear_all`` restores every registered entity to nominal.

Vocabulary (params in braces, ``?`` = optional):

==========================  ==================================================
set_restraint               {seat, state: OPEN|PARTIAL|CLOSED|LOCKED|UNKNOWN}
set_belt                    {seat, state: BUCKLED|UNBUCKLED|NOT_VISIBLE|NOT_APPLICABLE}
set_posture                 {seat, posture: UPRIGHT|SLUMPED|LEANING_OUT|ARMS_RAISED|STANDING|MISSING}
set_occupied                {seat, occupied: bool}
add_article                 {object_id, class, location, seat?, occluded?, x?, between?}
                            (between: a second seat id; the article sits on the boundary)
move_article                {object_id, to: ArticleLocation, zone?}  (animated 0.8 s)
remove_article              {object_id}
drop_article                {object_id, to: PLATFORM|RESTRICTED_ZONE} (association lost)
set_gate                    {gate, state: OPEN|CLOSING|CLOSED|OBSTRUCTED}
person_enter_zone           {person_id, zone (zone_id, default dispatch_envelope)}
person_leave                {person_id}
operator_skip_check         {}
operator_check              {}
set_lighting                {value: 0..1}
occlude_seat                {seat, fraction? = 0.6}
clear_occlusion             {seat}
occlude_camera              {fraction}   (global occlusion; simulator extension)
camera_freeze               {}
camera_fail                 {}
camera_restore              {}
operator_action             {action_type, target_object_id?, reason?}
==========================  ==================================================

``operator_action`` does not change the world: the engine emits it as a
``{"kind": "operator_action", ...}`` event for the RunManager / eval harness.
"""

from __future__ import annotations

from typing import Any

from app.domain.models import (
    ArticleClass,
    ArticleLocation,
    BeltState,
    GateState,
    OperatorActionType,
    PersonRole,
    Posture,
    RestraintState,
)

from .entities import APPROVED_LOCATIONS, Article, Person, Rider
from .geometry import rect_center
from .world import World

ACTION_PARAMS: dict[str, tuple[str, ...]] = {
    "set_restraint": ("seat", "state"),
    "set_belt": ("seat", "state"),
    "set_posture": ("seat", "posture"),
    "set_occupied": ("seat", "occupied"),
    "add_article": ("object_id", "class", "location"),
    "move_article": ("object_id", "to"),
    "remove_article": ("object_id",),
    "drop_article": ("object_id", "to"),
    "set_gate": ("gate", "state"),
    "person_enter_zone": ("person_id",),
    "person_leave": ("person_id",),
    "operator_skip_check": (),
    "operator_check": (),
    "set_lighting": ("value",),
    "occlude_seat": ("seat",),
    "clear_occlusion": ("seat",),
    "occlude_camera": ("fraction",),
    "camera_freeze": (),
    "camera_fail": (),
    "camera_restore": (),
    "operator_action": ("action_type",),
}
KNOWN_ACTIONS = frozenset(ACTION_PARAMS)


class ActionError(ValueError):
    pass


def validate_action(action: str, params: dict[str, Any]) -> None:
    """Static validation (used by the scenario loader). Raises ValueError."""
    if action not in ACTION_PARAMS:
        raise ValueError(f"unknown simulator action {action!r}")
    missing = [p for p in ACTION_PARAMS[action] if p not in params]
    if missing:
        raise ValueError(f"action {action!r} missing params {missing}")
    enums: dict[str, type] = {}
    if action == "set_restraint":
        enums["state"] = RestraintState
    elif action == "set_belt":
        enums["state"] = BeltState
    elif action == "set_posture":
        enums["posture"] = Posture
    elif action == "set_gate":
        enums["state"] = GateState
    elif action == "add_article":
        enums = {"class": ArticleClass, "location": ArticleLocation}
    elif action in ("move_article", "drop_article"):
        enums["to"] = ArticleLocation
    elif action == "operator_action":
        enums["action_type"] = OperatorActionType
    for key, enum in enums.items():
        try:
            enum(params[key])
        except ValueError as exc:
            raise ValueError(f"action {action!r}: invalid {key}={params[key]!r}") from exc
    if action == "drop_article" and params["to"] not in ("PLATFORM", "RESTRICTED_ZONE"):
        raise ValueError("drop_article.to must be PLATFORM or RESTRICTED_ZONE")


def describe(action: str, params: dict[str, Any]) -> str:
    vals = " ".join(f"{k}={v}" for k, v in params.items())
    return f"{action} {vals}".strip()


def apply_action(world: World, action: str, params: dict[str, Any], label: str | None = None) -> str:
    """Apply one action. Returns a human message; raises ActionError on bad input."""
    try:
        validate_action(action, params)
    except ValueError as exc:
        raise ActionError(str(exc)) from exc
    handler = _HANDLERS.get(action)
    if handler is None:  # operator_action: emitted by the engine, no world change
        return "operator action scheduled"
    return handler(world, params, label or describe(action, params))


# ---------------------------------------------------------------- helpers


def _rider(world: World, params: dict[str, Any]) -> Rider:
    seat = params["seat"]
    if seat not in world.riders:
        raise ActionError(f"unknown seat {seat!r}")
    return world.riders[seat]


def _set_fault(world: World, key: str, label: str, active: bool) -> None:
    if active:
        world.faults[key] = label
    else:
        world.faults.pop(key, None)


def _article(world: World, params: dict[str, Any]) -> Article:
    oid = str(params["object_id"])
    art = world.articles.get(oid)
    if art is None or art.removing:
        raise ActionError(f"unknown article {oid!r}")
    return art


# --------------------------------------------------------------- handlers


def _set_restraint(world: World, p: dict[str, Any], label: str) -> str:
    r = _rider(world, p)
    r.restraint = RestraintState(p["state"])
    r.auto.discard("restraint")
    ok = r.restraint in (RestraintState.LOCKED, RestraintState.CLOSED)
    _set_fault(world, f"seat:{r.seat_id}:restraint", label, not ok)
    return f"{r.seat_id} restraint -> {r.restraint}"


def _set_belt(world: World, p: dict[str, Any], label: str) -> str:
    r = _rider(world, p)
    r.belt = BeltState(p["state"])
    r.auto.discard("belt")
    ok = r.belt in (BeltState.BUCKLED, BeltState.NOT_APPLICABLE)
    _set_fault(world, f"seat:{r.seat_id}:belt", label, not ok)
    return f"{r.seat_id} belt -> {r.belt}"


def _set_posture(world: World, p: dict[str, Any], label: str) -> str:
    r = _rider(world, p)
    r.posture = Posture(p["posture"])
    r.auto.discard("posture")
    _set_fault(world, f"seat:{r.seat_id}:posture", label, r.posture != Posture.UPRIGHT)
    return f"{r.seat_id} posture -> {r.posture}"


def _set_occupied(world: World, p: dict[str, Any], label: str) -> str:
    r = _rider(world, p)
    occupied = bool(p["occupied"])
    if occupied:
        r.occupied, r.stage = True, "SEATED"
        r.posture = Posture.UPRIGHT
        if "belt" in r.auto:
            r.belt = BeltState.BUCKLED
    else:
        r.occupied, r.stage = False, "EMPTY"
        r.belt = BeltState.NOT_APPLICABLE
    _set_fault(world, f"seat:{r.seat_id}:occupied", label, occupied != world.initial_occupied.get(r.seat_id))
    return f"{r.seat_id} occupied -> {occupied}"


def _add_article(world: World, p: dict[str, Any], label: str) -> str:
    oid = str(p["object_id"])
    if oid in world.articles:
        raise ActionError(f"article {oid!r} already exists")
    art = world.make_article(p)
    world.articles[oid] = art
    world.removed.pop(oid, None)
    _set_fault(world, f"article:{oid}", label, art.location not in APPROVED_LOCATIONS)
    return f"added {art.cls} {oid} at {art.location}"


def _move_article(world: World, p: dict[str, Any], label: str) -> str:
    art = _article(world, p)
    to = ArticleLocation(p["to"])
    world.move_article(art, to)
    _set_fault(world, f"article:{art.object_id}", label, to not in APPROVED_LOCATIONS)
    return f"moving {art.object_id} -> {to}"


def _remove_article(world: World, p: dict[str, Any], label: str) -> str:
    art = _article(world, p)
    del world.articles[art.object_id]
    world.faults.pop(f"article:{art.object_id}", None)
    return f"removed {art.object_id}"


def _drop_article(world: World, p: dict[str, Any], label: str) -> str:
    art = _article(world, p)
    to = ArticleLocation(p["to"])
    world.move_article(art, to)
    art.owner = None  # no longer belongs to a seat
    _set_fault(world, f"article:{art.object_id}", label, True)
    return f"dropped {art.object_id} -> {to}"


def _set_gate(world: World, p: dict[str, Any], label: str) -> str:
    gate = str(p["gate"])
    if gate not in world.gates:
        raise ActionError(f"unknown gate {gate!r}")
    if world.gates_locked:
        raise ActionError("gates are locked during dispatch")
    world.gates[gate] = GateState(p["state"])
    world.gate_auto.discard(gate)
    _set_fault(world, f"gate:{gate}", label, world.gates[gate] != GateState.CLOSED)
    return f"gate {gate} -> {world.gates[gate]}"


def _person_enter(world: World, p: dict[str, Any], label: str) -> str:
    pid = str(p["person_id"])
    zone_id = str(p.get("zone", "dispatch_envelope"))
    if zone_id not in world.zone_rects:
        raise ActionError(f"unknown zone {zone_id!r}")
    target = rect_center(world.zone_rects[zone_id])
    target = (target[0], target[1] + 20)  # foot point a little below the centre
    start = (min(target[0], 1140.0), 615.0)
    world.persons[pid] = Person(pid, PersonRole.GUEST, start, target, world.t, x=start[0], y=start[1])
    _set_fault(world, f"person:{pid}", label, True)
    return f"person {pid} entering {zone_id}"


def _person_leave(world: World, p: dict[str, Any], label: str) -> str:
    pid = str(p["person_id"])
    person = world.persons.get(pid)
    if person is None:
        raise ActionError(f"unknown person {pid!r}")
    person.start, person.target = (person.x, person.y), (person.x, 625.0) if person.x < 1160 else (1140.0, 625.0)
    person.move_start, person.leaving = world.t, True
    world.faults.pop(f"person:{pid}", None)
    return f"person {pid} leaving"


def _operator_skip(world: World, p: dict[str, Any], label: str) -> str:
    world.abort_operator_check()
    _set_fault(world, "operator:check", label, True)
    done = world.operator.check_done
    return "operator will skip the visual check" + (" (already performed this cycle)" if done else "")


def _operator_check(world: World, p: dict[str, Any], label: str) -> str:
    world.persist_skip = False
    world.start_operator_check()
    world.faults.pop("operator:check", None)
    return "operator performing visual check"


def _set_lighting(world: World, p: dict[str, Any], label: str) -> str:
    value = min(1.0, max(0.0, float(p["value"])))
    world.cam.lighting = value
    _set_fault(world, "camera:lighting", label, value < 0.6)
    return f"lighting -> {value:.2f}"


def _occlude_seat(world: World, p: dict[str, Any], label: str) -> str:
    r = _rider(world, p)
    r.occlusion = min(1.0, max(0.0, float(p.get("fraction", 0.6))))
    _set_fault(world, f"seat:{r.seat_id}:occlusion", label, r.occlusion > 0)
    return f"{r.seat_id} occluded {r.occlusion:.2f}"


def _clear_occlusion(world: World, p: dict[str, Any], label: str) -> str:
    r = _rider(world, p)
    r.occlusion = 0.0
    world.faults.pop(f"seat:{r.seat_id}:occlusion", None)
    return f"{r.seat_id} occlusion cleared"


def _occlude_camera(world: World, p: dict[str, Any], label: str) -> str:
    world.cam.global_occlusion = min(1.0, max(0.0, float(p["fraction"])))
    _set_fault(world, "camera:occlusion", label, world.cam.global_occlusion > 0.0)
    return f"camera global occlusion -> {world.cam.global_occlusion:.2f}"


def _camera_freeze(world: World, p: dict[str, Any], label: str) -> str:
    world.cam.frozen = True
    _set_fault(world, "camera:freeze", label, True)
    return "camera frozen"


def _camera_fail(world: World, p: dict[str, Any], label: str) -> str:
    world.cam.failed = True
    _set_fault(world, "camera:fail", label, True)
    return "camera failed"


def _camera_restore(world: World, p: dict[str, Any], label: str) -> str:
    world.cam.frozen = world.cam.failed = False
    world.faults.pop("camera:freeze", None)
    world.faults.pop("camera:fail", None)
    return "camera restored"


_HANDLERS = {
    "set_restraint": _set_restraint,
    "set_belt": _set_belt,
    "set_posture": _set_posture,
    "set_occupied": _set_occupied,
    "add_article": _add_article,
    "move_article": _move_article,
    "remove_article": _remove_article,
    "drop_article": _drop_article,
    "set_gate": _set_gate,
    "person_enter_zone": _person_enter,
    "person_leave": _person_leave,
    "operator_skip_check": _operator_skip,
    "operator_check": _operator_check,
    "set_lighting": _set_lighting,
    "occlude_seat": _occlude_seat,
    "clear_occlusion": _clear_occlusion,
    "occlude_camera": _occlude_camera,
    "camera_freeze": _camera_freeze,
    "camera_fail": _camera_fail,
    "camera_restore": _camera_restore,
}


# ---------------------------------------------------------------- restore


def restore_key(world: World, key: str) -> None:
    """Return the entity behind one fault key to its nominal state."""
    kind, _, rest = key.partition(":")
    if kind == "seat":
        seat, _, prop = rest.partition(":")
        r = world.riders.get(seat)
        if r is None:
            return
        if prop == "restraint":
            r.restraint = RestraintState.LOCKED
            r.restraint_target = RestraintState.LOCKED
        elif prop == "belt":
            r.belt = BeltState.BUCKLED if r.occupied else BeltState.NOT_APPLICABLE
        elif prop == "posture":
            r.posture = Posture.UPRIGHT
        elif prop == "occlusion":
            r.occlusion = 0.0
        elif prop == "occupied":
            occ = world.initial_occupied.get(seat, True)
            r.occupied, r.stage = occ, ("SEATED" if occ else "EMPTY")
            r.belt = BeltState.BUCKLED if occ else BeltState.NOT_APPLICABLE
            r.posture = Posture.UPRIGHT
    elif kind == "article":
        world.articles.pop(rest, None)
    elif kind == "gate":
        world.gate_auto.add(rest)
    elif kind == "person":
        person = world.persons.get(rest)
        if person is not None:
            _person_leave(world, {"person_id": rest}, "")
    elif kind == "operator":
        world.persist_skip = False
        world.operator.skip = False
        if not world.operator.check_done and world.operator.mode == "PANEL" and world.loading_latched:
            world.start_operator_check()
    elif kind == "camera":
        if rest == "lighting":
            world.cam.lighting = 1.0
        elif rest == "occlusion":
            world.cam.global_occlusion = 0.0
        else:
            world.cam.frozen = world.cam.failed = False
    world.faults.pop(key, None)


def clear_all(world: World) -> int:
    keys = list(world.faults)
    for key in keys:
        restore_key(world, key)
    world.persist_skip = False
    return len(keys)
