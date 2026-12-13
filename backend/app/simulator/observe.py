"""World -> FrameObservation (source SIMULATED_GROUND_TRUTH).

Simulated confidence model (DECISIONS #13). All noise comes from the seeded
``random.Random`` passed in, consumed in a fixed order (seats, articles,
persons, gates, train, health), so the same seed gives the same stream.

* base confidence ``b = 0.96 +- 0.02`` (uniform) per reported attribute.
* lighting factor ``f = 1`` for lighting >= 0.5, else ``max(0.2, 1 - 1.2*(0.5 - L))``
  (L=0.3 -> 0.76), times ``1 - 0.5*global_occlusion``. Restraint, belt, posture,
  gate and gesture confidences are ``b*f``; occupancy is ``b*(0.5 + 0.5f)``.
  So at L=0.3 restraint conf ~0.73 < pass_min_conf 0.8 -> domain UNKNOWN.
* seat occlusion fraction ``o``: ``o >= 0.35`` -> occluded, restraint UNKNOWN
  (conf 0.3), belt NOT_VISIBLE (0.3), posture UNKNOWN (0.3), occupancy conf
  ``b*(1 - 0.5o)``. Smaller ``o`` only scales confidences by ``1 - 0.5o``.
* articles: confidence ``(0.9 +- 0.03)*f``; occluded (flag or seat ``o>=0.35``)
  -> confidence x0.6, containment 0.45 and in-seat locations reported as
  SEAT_UNSPECIFIED. Otherwise ``observed_location`` = true location with
  ``containment_conf = 0.9*f``.
* train away (dispatch cycle) -> seats EMPTY with ``detail.train_absent``.
"""

from __future__ import annotations

import random

from app.domain.models import (
    ArticleLocation,
    ArticleObservation,
    BBox,
    BeltState,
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
)

from .geometry import IN_SEAT_LOCATIONS, Rect, person_rect, rider_rect, shift
from .world import World

SIM = EvidenceSource.SIMULATED_GROUND_TRUTH
SOURCE_VERSION = "station-sim/1.0.0"
MODEL_NAME = "station-sim"
MODEL_VERSION = "1.0.0"
HEAVY_OCCLUSION = 0.35


def bbox(r: Rect) -> BBox:
    return BBox(x1=round(r[0], 2), y1=round(r[1], 2), x2=round(r[2], 2), y2=round(r[3], 2))


def light_factor(world: World) -> float:
    lighting = world.cam.lighting
    f = 1.0 if lighting >= 0.5 else max(0.2, 1.0 - 1.2 * (0.5 - lighting))
    return f * (1.0 - 0.5 * world.cam.global_occlusion)


def _b(rng: random.Random) -> float:
    return 0.96 + rng.uniform(-0.02, 0.02)


def _c(x: float) -> float:
    return round(min(1.0, max(0.0, x)), 4)


def seat_observations(world: World, rng: random.Random, f: float) -> list[SeatObservation]:
    out: list[SeatObservation] = []
    for sid in world.seat_ids:
        r = world.riders[sid]
        b = [_b(rng) for _ in range(4)]  # fixed consumption per seat
        if not world.train.aligned:
            out.append(SeatObservation(
                seat_id=sid, occupancy=Occupancy.EMPTY, occupancy_conf=_c(b[0] * 0.9),
                belt=BeltState.NOT_APPLICABLE, source=SIM, detail={"train_absent": True},
            ))
            continue
        seat_rect = world.seat_rects[sid]
        occ = r.occlusion
        heavy = occ >= HEAVY_OCCLUSION
        k = 1.0 - 0.5 * occ
        detail: dict[str, object] = {"sim_phase": world.phase}
        if not r.seated:
            out.append(SeatObservation(
                seat_id=sid, occupancy=Occupancy.EMPTY, occupancy_conf=_c(b[0] * (0.5 + 0.5 * f) * k),
                restraint=RestraintState.UNKNOWN if heavy else r.restraint,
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
            restraint, r_conf = r.restraint, b[1] * f * k
            belt, belt_conf = r.belt, b[2] * f * k * 0.99
            posture, p_conf = r.posture, b[3] * f * k
        out.append(SeatObservation(
            seat_id=sid, occupancy=occupancy, occupancy_conf=_c(occ_conf),
            rider_track_id=f"rider-{sid}-c{world.cycle}",
            rider_bbox=bbox(rect) if rect else None,
            posture=posture, posture_conf=_c(p_conf),
            restraint=restraint, restraint_conf=_c(r_conf),
            belt=belt, belt_conf=_c(belt_conf),
            occluded=occ > 0, occlusion_fraction=round(occ, 3), source=SIM, detail=detail,
        ))
    return out


def article_observations(world: World, rng: random.Random, f: float, frame_id: int) -> list[ArticleObservation]:
    out: list[ArticleObservation] = []
    for art in world.articles.values():
        if not world.article_visible(art):
            continue
        noise = rng.uniform(-0.03, 0.03)
        seat_occ = world.riders[art.home_seat].occlusion if art.home_seat in world.riders else 0.0
        in_seat = art.location in IN_SEAT_LOCATIONS
        occluded = art.occluded or (in_seat and seat_occ >= HEAVY_OCCLUSION)
        conf = (0.9 + noise) * f * (0.6 if occluded else 1.0)
        location = art.location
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
            bbox=bbox(world.article_rect(art)),
            observed_location=location,
            containment_conf=_c(containment),
            occluded=occluded,
            source=SIM,
            ground_truth_seat_id=art.owner,
        ))
    return out


def person_observations(world: World, rng: random.Random, f: float) -> list[PersonObservation]:
    out: list[PersonObservation] = []
    op = world.operator
    b = _b(rng)
    out.append(PersonObservation(
        track_id="operator", role=PersonRole.OPERATOR, bbox=bbox(world.operator_rect()),
        confidence=_c(b * f),
        gesture=OperatorGesture.VISUAL_CHECK if op.gesturing else OperatorGesture.NONE,
        gesture_conf=_c(0.93 * f) if op.gesturing else 0.0, source=SIM,
    ))
    for r in world.riders.values():
        pos = world.rider_walk_pos(r)
        if pos is None:
            continue
        rect = shift(person_rect(*pos), world.train.offset_x if r.stage == "EXITING" else 0.0)
        out.append(PersonObservation(
            track_id=f"guest-{r.seat_id}-c{world.cycle}", role=PersonRole.GUEST, bbox=bbox(rect),
            confidence=_c(_b(rng) * f), source=SIM,
        ))
    for p in world.persons.values():
        out.append(PersonObservation(
            track_id=p.person_id, role=p.role, bbox=bbox(person_rect(p.x, p.y)),
            confidence=_c(_b(rng) * f), source=SIM,
        ))
    return out


def camera_status(world: World) -> CameraStatus:
    cfg = world.config.system_health
    if world.cam.failed:
        return CameraStatus.FAILED
    if world.cam.frozen:
        return CameraStatus.STALE
    if world.cam.lighting < cfg.min_lighting_score or world.cam.global_occlusion > cfg.max_global_occlusion:
        return CameraStatus.DEGRADED
    return CameraStatus.OK


def build_observation(world: World, rng: random.Random, frame_id: int, timestamp: float) -> FrameObservation:
    f = light_factor(world)
    seats = seat_observations(world, rng, f)
    articles = article_observations(world, rng, f, frame_id)
    persons = person_observations(world, rng, f)
    gates = [
        GateObservation(gate_id=g, state=world.gates.get(g, GateState.UNKNOWN), confidence=_c(_b(rng) * f), source=SIM)
        for g in world.gate_ids
    ]
    tb = _b(rng)
    train = TrainObservation(
        present=world.train.visible, aligned=world.train.aligned, confidence=_c(tb),
        offset_px=round(world.train.offset_x, 2), source=SIM,
    )
    health = CameraHealth(
        camera_id=world.camera.camera_id,
        status=camera_status(world),
        frame_timestamp=timestamp,
        fps=10.0,
        inference_latency_ms=round(2.0 + rng.uniform(-0.3, 0.3), 3),
        lighting_score=round(world.cam.lighting, 3),
        global_occlusion=round(world.cam.global_occlusion, 3),
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
    )
    return FrameObservation(
        frame_id=frame_id,
        timestamp=timestamp,
        camera_id=world.camera.camera_id,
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


def degrade_health(obs: FrameObservation, world: World) -> FrameObservation:
    """Re-emit a frozen/failed frame: same frame_id/timestamps, health STALE/FAILED."""
    status = camera_status(world)
    error = "camera signal lost" if status == CameraStatus.FAILED else "frame frozen (identical frames)"
    health = obs.health.model_copy(update={
        "status": status,
        "error": error,
        "fps": 0.0 if status == CameraStatus.FAILED else obs.health.fps,
    })
    return obs.model_copy(update={"health": health})
