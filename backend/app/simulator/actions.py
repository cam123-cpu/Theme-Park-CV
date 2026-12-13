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
set_lighting                {value: 0..1}   (station lighting: every camera)
occlude_seat                {seat, fraction? = 0.6, camera?}
clear_occlusion             {seat, camera?}
occlude_camera              {fraction, camera?}   (global occlusion; simulator extension)
camera_freeze               {camera?}
camera_fail                 {camera?}
camera_restore              {camera?}   (no camera: every camera)
glare                       {camera, value: 0..1}   (that camera's lighting x (1 - value))
view_disagreement           {seat, camera, restraint}   (that camera mis-reads the lap bar;
                            restraint OPEN/PARTIAL/UNKNOWN only - see DECISIONS #25)
operator_stand              {seat? | x, y}   (operator walks there and stays; seat: in
                            front of that seat's column on the load platform)
operator_return             {}
operator_action             {action_type, target_object_id?, reason?}
==========================  ==================================================

``camera`` (multi-camera simulator) names a simulated camera. Without it the camera actions
keep their single-camera meaning: ``occlude_seat`` blocks the seat on *every* camera (a
jacket over the seat), freeze / fail / ``occlude_camera`` act on the primary camera, and
``camera_restore`` restores every camera. Per-camera effects register ``view:<camera>:...``
fault keys (and ``view:operator:stand``): sensing degradations of one angle, not hazards.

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

from .entities import APPROVED_LOCATIONS, ActionError, Article, Person, Rider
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
    "glare": ("camera", "value"),
    "view_disagreement": ("seat", "camera", "restraint"),
    "operator_stand": (),
    "operator_return": (),
    "operator_action": ("action_type",),
}
KNOWN_ACTIONS = frozenset(ACTION_PARAMS)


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
    elif action == "view_disagreement":
        enums["restraint"] = RestraintState
    if "camera" in params and not isinstance(params["camera"], str):
        raise ValueError(f"action {action!r}: camera must be a camera id")
    if action == "operator_stand" and "seat" not in params and not ("x" in params and "y" in params):
        raise ValueError("operator_stand needs seat or x and y")
    for key, enum in enums.items():
        try:
            enum(params[key])
        except ValueError as exc:
            raise ValueError(f"action {action!r}: invalid {key}={params[key]!r}") from exc
    if action == "drop_article" and params["to"] not in ("PLATFORM", "RESTRICTED_ZONE"):
        raise ValueError("drop_article.to must be PLATFORM or RESTRICTED_ZONE")
    if action == "view_disagreement" and RestraintState(params["restraint"]) not in MISREAD_STATES:
        raise ValueError(_MISREAD_MSG.format(params["restraint"]))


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


def _camera(world: World, params: dict[str, Any]) -> str | None:
    """The targeted camera id (None = legacy / primary). Raises for an unknown camera."""
    cid = params.get("camera")
    if cid is None:
        return None
    if not world.has_camera(str(cid)):
        raise ActionError(f"unknown simulated camera {cid!r}")
    return str(cid)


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
    # NOT_APPLICABLE is only "no fault" on an empty seat; on an occupied seat it is a belt
    # fault like any other, so clear_faults can restore it (fuzz recovery_incomplete).
    ok = r.belt == BeltState.BUCKLED or (r.belt == BeltState.NOT_APPLICABLE and not r.occupied)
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
    cid = _camera(world, p)
    fraction = min(1.0, max(0.0, float(p.get("fraction", 0.6))))
    if cid is not None:
        st = world.cam_state(cid)
        st.seat_occlusion[r.seat_id] = fraction
        _set_fault(world, f"view:{cid}:seat:{r.seat_id}", label, fraction > 0)
        return f"{r.seat_id} occluded {fraction:.2f} from camera {cid}"
    r.occlusion = fraction
    _set_fault(world, f"seat:{r.seat_id}:occlusion", label, r.occlusion > 0)
    return f"{r.seat_id} occluded {r.occlusion:.2f}"


def _clear_occlusion(world: World, p: dict[str, Any], label: str) -> str:
    r = _rider(world, p)
    cid = _camera(world, p)
    if cid is not None:
        world.cam_state(cid).seat_occlusion.pop(r.seat_id, None)
        world.faults.pop(f"view:{cid}:seat:{r.seat_id}", None)
        return f"{r.seat_id} occlusion cleared on camera {cid}"
    r.occlusion = 0.0
    world.faults.pop(f"seat:{r.seat_id}:occlusion", None)
    return f"{r.seat_id} occlusion cleared"


def _occlude_camera(world: World, p: dict[str, Any], label: str) -> str:
    cid = _camera(world, p)
    st = world.cam_state(cid)
    st.global_occlusion = min(1.0, max(0.0, float(p["fraction"])))
    key = "camera:occlusion" if cid is None else f"view:{cid}:occlusion"
    _set_fault(world, key, label, st.global_occlusion > 0.0)
    return f"camera{'' if cid is None else ' ' + cid} global occlusion -> {st.global_occlusion:.2f}"


def _camera_freeze(world: World, p: dict[str, Any], label: str) -> str:
    cid = _camera(world, p)
    world.cam_state(cid).frozen = True
    _set_fault(world, "camera:freeze" if cid is None else f"view:{cid}:freeze", label, True)
    return "camera frozen" if cid is None else f"camera {cid} frozen"


def _camera_fail(world: World, p: dict[str, Any], label: str) -> str:
    cid = _camera(world, p)
    world.cam_state(cid).failed = True
    _set_fault(world, "camera:fail" if cid is None else f"view:{cid}:fail", label, True)
    return "camera failed" if cid is None else f"camera {cid} failed"


def _restore_view(world: World, cid: str | None) -> None:
    st = world.cam_state(cid)
    st.frozen = st.failed = False
    name = cid or world.camera.camera_id
    if st is world.cam:
        world.faults.pop("camera:freeze", None)
        world.faults.pop("camera:fail", None)
    world.faults.pop(f"view:{name}:freeze", None)
    world.faults.pop(f"view:{name}:fail", None)


def _camera_restore(world: World, p: dict[str, Any], label: str) -> str:
    cid = _camera(world, p)
    if cid is not None:
        _restore_view(world, cid)
        return f"camera {cid} restored"
    _restore_view(world, None)
    for other in world.extra_camera_ids:
        _restore_view(world, other)
    return "camera restored"


def _glare(world: World, p: dict[str, Any], label: str) -> str:
    cid = _camera(world, p)
    if cid is None:
        raise ActionError("glare needs a camera")
    st = world.cam_state(cid)
    st.glare = min(1.0, max(0.0, float(p["value"])))
    _set_fault(world, f"view:{cid}:glare", label, st.glare > 0.0)
    return f"glare on camera {cid} -> {st.glare:.2f}"


# A misread may only push a camera towards a hazard (DECISIONS #25): a confident misread in the
# SAFE direction (LOCKED/CLOSED over an open bar) is undetectable by design (one confident angle
# plus blocked others verifies), so the simulator does not offer it as a demo control.
MISREAD_STATES = frozenset({RestraintState.OPEN, RestraintState.PARTIAL, RestraintState.UNKNOWN})
_MISREAD_MSG = ("view_disagreement restraint {!s} refused: only OPEN, PARTIAL or UNKNOWN (hazard direction) can be "
                "injected - a confident safe-direction misread is a documented limitation (DECISIONS #25)")


def _view_disagreement(world: World, p: dict[str, Any], label: str) -> str:
    r = _rider(world, p)
    cid = _camera(world, p)
    if cid is None:
        raise ActionError("view_disagreement needs a camera")
    state = RestraintState(p["restraint"])
    if state not in MISREAD_STATES:
        raise ActionError(_MISREAD_MSG.format(state.value))
    world.cam_state(cid).misreads[r.seat_id] = state
    _set_fault(world, f"view:{cid}:misread:{r.seat_id}", label, True)
    return f"camera {cid} reads {r.seat_id} restraint as {state}"


def _operator_stand(world: World, p: dict[str, Any], label: str) -> str:
    if "seat" in p:
        seat = str(p["seat"])
        if seat not in world.seat_rects:
            raise ActionError(f"unknown seat {seat!r}")
        x1, _, x2, _ = world.seat_rects[seat]
        x, y = (x1 + x2) / 2, float(p.get("y", 560.0))
    else:
        x, y = float(p["x"]), float(p["y"])
    world.operator_stand(x, y)
    _set_fault(world, "view:operator:stand", label, True)
    return f"operator standing at ({x:.0f}, {y:.0f})"


def _operator_return(world: World, p: dict[str, Any], label: str) -> str:
    world.operator_return()
    world.faults.pop("view:operator:stand", None)
    return "operator returning to the panel"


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
    "glare": _glare,
    "view_disagreement": _view_disagreement,
    "operator_stand": _operator_stand,
    "operator_return": _operator_return,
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
    elif kind == "view":
        cam, _, what = rest.partition(":")
        if cam == "operator":
            world.operator_return()
        elif world.has_camera(cam):
            st = world.cam_state(cam)
            prop, _, seat = what.partition(":")
            if prop in ("freeze", "fail"):
                st.frozen = st.failed = False
            elif prop == "glare":
                st.glare = 0.0
            elif prop == "occlusion":
                st.global_occlusion = 0.0
            elif prop == "seat":
                st.seat_occlusion.pop(seat, None)
            elif prop == "misread":
                st.misreads.pop(seat, None)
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
