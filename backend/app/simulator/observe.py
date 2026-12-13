"""World -> FrameObservation (source SIMULATED_GROUND_TRUTH).

Simulated confidence model (DECISIONS #13). All noise comes from the seeded
``random.Random`` passed in, consumed in a fixed order (seats, articles,
persons, gates, train, health), so the same seed gives the same stream.

* base confidence ``b = 0.96 +- 0.02`` (uniform) per reported attribute.
* lighting factor ``f = 1`` for lighting >= 0.5, else ``max(0.2, 1 - 1.2*(0.5 - L))``
  (L=0.3 -> 0.76), times ``1 - 0.5*global_occlusion``. Restraint, belt, posture,
  gate and gesture confidences are ``b*f``; occupancy is ``b*(0.5 + 0.5f)``.
  So at L=0.3 restraint conf ~0.73 < pass_min_conf 0.8 -> domain UNKNOWN.
* seat occlusion fraction ``o``: ``o >= max_occlusion_fraction`` (config, 0.35) -> occluded, restraint UNKNOWN
  (conf 0.3), belt NOT_VISIBLE (0.3), posture UNKNOWN (0.3), occupancy conf
  ``b*(1 - 0.5o)``. Smaller ``o`` only scales confidences by ``1 - 0.5o``.
* articles: confidence ``(0.9 +- 0.03)*f``; occluded (flag or seat ``o >= max_occlusion_fraction``)
  -> confidence x0.6, containment 0.45 and in-seat locations reported as
  SEAT_UNSPECIFIED. Otherwise ``observed_location`` = true location with
  ``containment_conf = 0.9*f``; while a guest moves / drops the item (0.8 s animation) it is
  reported in HAND, not the location it is leaving.
* train away (dispatch cycle) -> seats EMPTY with ``detail.train_absent``.

Multi-camera (ARCHITECTURE §11). Every simulated camera is a :class:`View`: the primary
camera is the station plane (no transform) and is computed exactly as above; another camera
maps station-plane geometry through its ``station_transform`` and has its own seeded RNG,
lighting (station lighting x (1 - glare)), global occlusion, freeze/fail and view-specific
seat occlusion. The *near side* of an angled camera is the station-plane y direction that
ends up at the bottom of its image (sign of the transform's y->y' term): load platform
(large y) for the platform camera, exit platform (small y) for the exit camera.

* rear seats: a seat directly behind a seated rider (seen from the near side) is
  ``REAR_OCCLUSION`` (0.2) occluded, ``REAR_BLOCK_OCCLUSION`` (0.5) if that rider stands or
  leans out;
* a person (operator, guest, boarding rider) on the near side within ``COLUMN_HALF_WIDTH`` px
  (x) of a seat/gate column occludes it ``PERSON_OCCLUSION`` (0.7); an occluded gate is not
  reported by that camera;
* view-specific heavy occlusion hides in-seat articles from that camera (it cannot see them),
  unlike the global ``occlude_seat`` (a jacket over the seat), which keeps the original
  occluded/SEAT_UNSPECIFIED behaviour on every camera;
* ``view_disagreement`` (``CameraState.misreads``) makes one camera report a different
  restraint state at nominal confidence (a view-dependent mis-read).
Persons are reported with their foot point transformed (box height scaled by |y-scale|), so
foot-point rules (restricted zone) stay correct under the transform.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from app.domain.models import (
    ArticleLocation,
    ArticleObservation,
    BBox,
    BeltState,
    CameraConfig,
    CameraHealth,
    CameraStatus,
    EvidenceSource,
    FrameObservation,
    GateObservation,
    GateState,
    Occupancy,
    OperatorGesture,
    PersonObservation,
    PersonRole,
    Posture,
    RestraintState,
    RunMode,
    SeatObservation,
    TrainObservation,
    parse_seat_id,
)

from .entities import CameraState
from .geometry import (
    IN_SEAT_LOCATIONS,
    Affine,
    Rect,
    affine_point,
    affine_rect,
    person_rect,
    rider_rect,
    shift,
)
from .world import World

SIM = EvidenceSource.SIMULATED_GROUND_TRUTH
SOURCE_VERSION = "station-sim/1.0.0"
MODEL_NAME = "station-sim"
MODEL_VERSION = "1.0.0"
REAR_OCCLUSION = 0.2
REAR_BLOCK_OCCLUSION = 0.5
PERSON_OCCLUSION = 0.7
COLUMN_HALF_WIDTH = 45.0


@dataclass(frozen=True)
class View:
    """One simulated camera: config, condition and station-plane -> pixel transform."""

    camera: CameraConfig
    state: CameraState
    transform: Affine | None = None  # None: the station plane itself (primary camera)

    @property
    def angled(self) -> bool:
        return self.transform is not None

    @property
    def near_large_y(self) -> bool:
        return self.transform is None or self.transform[1][1] > 0

    def rect(self, r: Rect) -> Rect:
        return affine_rect(self.transform, r)

    def person(self, x: float, y: float) -> Rect:
        """Person box whose foot point is the transformed foot point (x, y)."""
        if self.transform is None:
            return person_rect(x, y)
        fx, fy = affine_point(self.transform, x, y)
        t = self.transform
        w = 34.0 * max(0.3, abs(t[0][0]))
        h = 46.0 * max(0.3, abs(t[1][1]))
        return (fx - w / 2, fy - h, fx + w / 2, fy)


def primary_view(world: World) -> View:
    return View(world.camera, world.cam, None)


def bbox(r: Rect) -> BBox:
    return BBox(x1=round(r[0], 2), y1=round(r[1], 2), x2=round(r[2], 2), y2=round(r[3], 2))


def light_factor(world: World, view: View | None = None) -> float:
    state = view.state if view is not None else world.cam
    lighting = world.effective_lighting(state)
    f = 1.0 if lighting >= 0.5 else max(0.2, 1.0 - 1.2 * (0.5 - lighting))
    return f * (1.0 - 0.5 * state.global_occlusion)


def _blockers(world: World) -> list[tuple[float, float]]:
    """Foot points of people who can stand between an angled camera and the train."""
    pts = [(world.operator.x, world.operator.y)]
    for r in world.riders.values():
        pos = world.rider_walk_pos(r)
        if pos is not None:
            pts.append(pos)
    pts.extend((p.x, p.y) for p in world.persons.values())
    return pts


def _column_blocked(view: View, cx: float, y1: float, y2: float, blockers: list[tuple[float, float]]) -> bool:
    for px, py in blockers:
        if abs(px - cx) >= COLUMN_HALF_WIDTH:
            continue
        if (py > y2 + 10) if view.near_large_y else (py < y1 - 10):
            return True
    return False


def view_occlusion(world: World, view: View, sid: str, blockers: list[tuple[float, float]] | None = None) -> float:
    """View-specific occlusion of a seat (explicit per-camera occlusion + angled-view geometry)."""
    occ = view.state.seat_occlusion.get(sid, 0.0)
    if not view.angled or not world.train.aligned:
        return occ
    x1, y1, x2, y2 = world.seat_rects[sid]
    cy = (y1 + y2) / 2
    car, row, _ = parse_seat_id(sid)
    front: tuple[float, str] | None = None
    for other in world.seat_ids:
        if other == sid or parse_seat_id(other)[:2] != (car, row):
            continue
        oy = (world.seat_rects[other][1] + world.seat_rects[other][3]) / 2
        d = (oy - cy) if view.near_large_y else (cy - oy)
        if d > 0 and (front is None or d < front[0]):
            front = (d, other)
    if front is not None:
        r = world.riders[front[1]]
        if r.seated:
            occ = max(occ, REAR_BLOCK_OCCLUSION if r.posture in (Posture.STANDING, Posture.LEANING_OUT)
                      else REAR_OCCLUSION)
    if _column_blocked(view, (x1 + x2) / 2, y1, y2, blockers if blockers is not None else _blockers(world)):
        occ = max(occ, PERSON_OCCLUSION)
    return occ


def heavy_occlusion(world: World) -> float:
    """Seat occlusion at which a camera loses the seat (restraint/belt/posture UNKNOWN, in-seat
    articles hidden): the evaluator's ``max_occlusion_fraction``, so both sides agree that a
    view occluded at exactly the limit is not seen (DECISIONS #32)."""
    return world.config.confidence.max_occlusion_fraction


def _b(rng: random.Random) -> float:
    return 0.96 + rng.uniform(-0.02, 0.02)


def _c(x: float) -> float:
    return round(min(1.0, max(0.0, x)), 4)


def seat_observations(world: World, rng: random.Random, f: float, view: View | None = None,
                      blockers: list[tuple[float, float]] | None = None) -> list[SeatObservation]:
    view = view or primary_view(world)
    out: list[SeatObservation] = []
    for sid in world.seat_ids:
        if view.angled and sid not in view.camera.seat_regions:
            continue
        r = world.riders[sid]
        b = [_b(rng) for _ in range(4)]  # fixed consumption per seat
        if not world.train.aligned:
            out.append(SeatObservation(
                seat_id=sid, occupancy=Occupancy.EMPTY, occupancy_conf=_c(b[0] * 0.9),
                belt=BeltState.NOT_APPLICABLE, source=SIM, detail={"train_absent": True},
            ))
            continue
        seat_rect = world.seat_rects[sid]
        occ = max(r.occlusion, view_occlusion(world, view, sid, blockers))
        heavy = occ >= heavy_occlusion(world)
        k = 1.0 - 0.5 * occ
        misread = view.state.misreads.get(sid)
        detail: dict[str, object] = {"sim_phase": world.phase}
        if not r.seated:
            restraint = r.restraint if misread is None else misread
            out.append(SeatObservation(
                seat_id=sid, occupancy=Occupancy.EMPTY, occupancy_conf=_c(b[0] * (0.5 + 0.5 * f) * k),
                restraint=RestraintState.UNKNOWN if heavy else restraint,
                restraint_conf=_c(0.3 if heavy else b[1] * f * k),
                belt=BeltState.NOT_APPLICABLE, belt_conf=_c(b[2]),
                occluded=occ > 0, occlusion_fraction=round(occ, 3), source=SIM, detail=detail,
            ))
            continue
        rect = rider_rect(seat_rect, r.posture, world.seat_in_row(sid))
        if r.posture == Posture.MISSING:
            occupancy, occ_conf = Occupancy.UNKNOWN, 0.4
        else:
            occupancy, occ_conf = Occupancy.OCCUPIED, b[0] * (0.5 + 0.5 * f) * k
        if heavy:
            restraint, r_conf = RestraintState.UNKNOWN, 0.3
            belt, belt_conf = BeltState.NOT_VISIBLE, 0.3
            posture, p_conf = Posture.UNKNOWN, 0.3
        else:
            restraint, r_conf = (r.restraint if misread is None else misread), b[1] * f * k
            belt, belt_conf = r.belt, b[2] * f * k * 0.99
            posture, p_conf = r.posture, b[3] * f * k
        if misread is not None:
            detail["view_misread"] = True
        out.append(SeatObservation(
            seat_id=sid, occupancy=occupancy, occupancy_conf=_c(occ_conf),
            rider_track_id=f"rider-{sid}-c{world.cycle}",
            rider_bbox=bbox(view.rect(rect)) if rect else None,
            posture=posture, posture_conf=_c(p_conf),
            restraint=restraint, restraint_conf=_c(r_conf),
            belt=belt, belt_conf=_c(belt_conf),
            occluded=occ > 0, occlusion_fraction=round(occ, 3), source=SIM, detail=detail,
        ))
    return out


def article_observations(world: World, rng: random.Random, f: float, frame_id: int,
                         view: View | None = None,
                         blockers: list[tuple[float, float]] | None = None) -> list[ArticleObservation]:
    view = view or primary_view(world)
    out: list[ArticleObservation] = []
    for art in world.articles.values():
        if not world.article_visible(art):
            continue
        in_seat = art.location in IN_SEAT_LOCATIONS
        if (in_seat and not art.moving and art.home_seat in world.riders
                and view_occlusion(world, view, art.home_seat, blockers) >= heavy_occlusion(world)):
            continue  # hidden from this camera's angle (it cannot see the item at all)
        noise = rng.uniform(-0.03, 0.03)
        seat_occ = world.riders[art.home_seat].occlusion if art.home_seat in world.riders else 0.0
        occluded = art.occluded or (in_seat and seat_occ >= heavy_occlusion(world))
        conf = (0.9 + noise) * f * (0.6 if occluded else 1.0)
        # A guest moving the item (move/drop animation) is holding it: report it in hand, never
        # the container it is leaving (D2). An operator removal keeps the old location (that
        # track is already in operator RECHECK and the oracle does not count it as transit).
        location = ArticleLocation.HAND if art.moving and not art.removing else art.location
        if occluded:
            containment = 0.45
            if in_seat:
                location = ArticleLocation.SEAT_UNSPECIFIED
        else:
            containment = 0.9 * f
        out.append(ArticleObservation(
            observation_id=f"f{frame_id}-{art.object_id}",
            track_hint=art.object_id,
            article_class=art.cls,
            raw_label=art.cls.value.lower(),
            raw_confidence=_c(conf),
            confidence=_c(conf),
            bbox=bbox(view.rect(world.article_rect(art))),
            observed_location=location,
            containment_conf=_c(containment),
            occluded=occluded,
            source=SIM,
            ground_truth_seat_id=art.owner,
        ))
    return out


def person_observations(world: World, rng: random.Random, f: float, view: View | None = None) -> list[PersonObservation]:
    view = view or primary_view(world)
    out: list[PersonObservation] = []
    op = world.operator
    b = _b(rng)
    out.append(PersonObservation(
        track_id="operator", role=PersonRole.OPERATOR, bbox=bbox(view.person(op.x, op.y)),
        confidence=_c(b * f),
        gesture=OperatorGesture.VISUAL_CHECK if op.gesturing else OperatorGesture.NONE,
        gesture_conf=_c(0.93 * f) if op.gesturing else 0.0, source=SIM,
    ))
    for r in world.riders.values():
        pos = world.rider_walk_pos(r)
        if pos is None:
            continue
        dx = world.train.offset_x if r.stage == "EXITING" else 0.0
        rect = shift(person_rect(*pos), dx) if not view.angled else view.person(pos[0] + dx, pos[1])
        out.append(PersonObservation(
            track_id=f"guest-{r.seat_id}-c{world.cycle}", role=PersonRole.GUEST, bbox=bbox(rect),
            confidence=_c(_b(rng) * f), source=SIM,
        ))
    for p in world.persons.values():
        out.append(PersonObservation(
            track_id=p.person_id, role=p.role, bbox=bbox(view.person(p.x, p.y)),
            confidence=_c(_b(rng) * f), source=SIM,
        ))
    return out


def gate_observations(world: World, rng: random.Random, f: float, view: View | None = None,
                      blockers: list[tuple[float, float]] | None = None) -> list[GateObservation]:
    view = view or primary_view(world)
    if not view.angled:
        return [
            GateObservation(gate_id=g, state=world.gates.get(g, GateState.UNKNOWN), confidence=_c(_b(rng) * f),
                            source=SIM)
            for g in world.gate_ids
        ]
    polys = {g.gate_id: g.polygon for g in world.camera.gates}  # station-plane gate geometry
    seen = {g.gate_id for g in view.camera.gates}
    blockers = blockers if blockers is not None else _blockers(world)
    out: list[GateObservation] = []
    for g in world.gate_ids:
        conf = _c(_b(rng) * f)
        if g not in seen or g not in polys:
            continue
        xs = [p[0] for p in polys[g]]
        ys = [p[1] for p in polys[g]]
        if _column_blocked(view, (min(xs) + max(xs)) / 2, min(ys), max(ys), blockers):
            continue  # a person stands between this camera and the gate
        out.append(GateObservation(gate_id=g, state=world.gates.get(g, GateState.UNKNOWN), confidence=conf,
                                   source=SIM))
    return out


def camera_status(world: World, state: CameraState | None = None) -> CameraStatus:
    cfg = world.config.system_health
    st = state if state is not None else world.cam
    if st.failed:
        return CameraStatus.FAILED
    if st.frozen:
        return CameraStatus.STALE
    if world.effective_lighting(st) < cfg.min_lighting_score or st.global_occlusion > cfg.max_global_occlusion:
        return CameraStatus.DEGRADED
    return CameraStatus.OK


def build_observation(world: World, rng: random.Random, frame_id: int, timestamp: float,
                      view: View | None = None) -> FrameObservation:
    view = view or primary_view(world)
    f = light_factor(world, view)
    blockers = _blockers(world) if view.angled else None
    seats = seat_observations(world, rng, f, view, blockers)
    articles = article_observations(world, rng, f, frame_id, view, blockers)
    persons = person_observations(world, rng, f, view)
    gates = gate_observations(world, rng, f, view, blockers)
    tb = _b(rng)
    train = TrainObservation(
        present=world.train.visible, aligned=world.train.aligned, confidence=_c(tb),
        offset_px=round(world.train.offset_x, 2), source=SIM,
    )
    cam_id = view.camera.camera_id
    health = CameraHealth(
        camera_id=cam_id,
        status=camera_status(world, view.state),
        frame_timestamp=timestamp,
        fps=10.0,
        inference_latency_ms=round(2.0 + rng.uniform(-0.3, 0.3), 3),
        lighting_score=round(world.effective_lighting(view.state), 3),
        global_occlusion=round(view.state.global_occlusion, 3),
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
    )
    return FrameObservation(
        frame_id=frame_id,
        timestamp=timestamp,
        camera_id=cam_id,
        mode=RunMode.SIMULATOR,
        source=SIM,
        source_version=SOURCE_VERSION,
        seats=seats,
        articles=articles,
        persons=persons,
        gates=gates,
        train=train,
        health=health,
        loading_complete=world.loading_complete,
    )


def degrade_health(obs: FrameObservation, world: World, state: CameraState | None = None) -> FrameObservation:
    """Re-emit a frozen/failed frame: same frame_id/timestamps, health STALE/FAILED."""
    status = camera_status(world, state)
    error = "camera signal lost" if status == CameraStatus.FAILED else "frame frozen (identical frames)"
    health = obs.health.model_copy(update={
        "status": status,
        "error": error,
        "fps": 0.0 if status == CameraStatus.FAILED else obs.health.fps,
    })
    return obs.model_copy(update={"health": health})
