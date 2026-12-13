"""World -> SceneRender (what the dashboard draws for the simulated camera)."""

from __future__ import annotations

from app.domain.models import (
    BBox,
    OperatorGesture,
    PersonRole,
    SceneArticle,
    SceneGate,
    ScenePerson,
    SceneRender,
    SceneRider,
    SceneZone,
)

from .entities import APPROVED_LOCATIONS
from .geometry import Rect, person_rect, rider_rect, shift
from .observe import bbox
from .world import World


def _occluder(seat: Rect, fraction: float) -> Rect:
    """Occluder covering the left ``fraction`` of the seat (e.g. a guest's arm/jacket)."""
    x1, y1, x2, y2 = seat
    return (x1 - 6, y1 - 6, x1 + (x2 - x1) * fraction, y2 + 6)


def build_scene(world: World, camera_frozen: bool = False) -> SceneRender:
    cam = world.camera
    off = world.train.offset_x
    riders: list[SceneRider] = []
    persons: list[ScenePerson] = []
    occluders: list[BBox] = []
    for sid in world.seat_ids:
        r = world.riders[sid]
        seat_rect = world.seat_rects[sid]
        rect = rider_rect(seat_rect, r.posture, world.seat_in_row(sid)) if r.seated else None
        riders.append(SceneRider(
            seat_id=sid,
            occupied=r.seated,
            posture=r.posture,
            restraint=r.restraint,
            belt=r.belt,
            bbox=bbox(shift(rect, off)) if rect else None,
            palette=r.palette,
        ))
        pos = world.rider_walk_pos(r)
        if pos is not None:
            persons.append(ScenePerson(
                track_id=f"guest-{sid}-c{world.cycle}", role=PersonRole.GUEST,
                bbox=bbox(person_rect(*pos)), gesture=OperatorGesture.NONE,
            ))
        if r.occlusion > 0 and world.train.aligned:
            occluders.append(bbox(_occluder(seat_rect, r.occlusion)))
    if world.cam.global_occlusion > 0:
        h = cam.height * world.cam.global_occlusion
        occluders.append(bbox((0.0, 0.0, float(cam.width), h)))
    op = world.operator
    persons.insert(0, ScenePerson(
        track_id="operator", role=PersonRole.OPERATOR, bbox=bbox(world.operator_rect()),
        gesture=OperatorGesture.VISUAL_CHECK if op.gesturing else OperatorGesture.NONE,
    ))
    for p in world.persons.values():
        persons.append(ScenePerson(
            track_id=p.person_id, role=p.role, bbox=bbox(person_rect(p.x, p.y)), gesture=OperatorGesture.NONE,
        ))
    articles = []
    for art in world.articles.values():
        if art.location in APPROVED_LOCATIONS or world.train.visible or art.moving:
            articles.append(SceneArticle(
                object_id=art.object_id,
                article_class=art.cls,
                bbox=bbox(world.article_rect(art)),
                location=art.location,
                secured=art.location in APPROVED_LOCATIONS and not art.moving,
            ))
    return SceneRender(
        width=cam.width,
        height=cam.height,
        seat_polygons=dict(cam.seat_regions),
        zones=[SceneZone(zone_id=z.zone_id, zone_type=z.zone_type, name=z.name, polygon=z.polygon) for z in cam.zones],
        gates=[SceneGate(gate_id=g.gate_id, polygon=g.polygon, state=world.gates[g.gate_id]) for g in cam.gates],
        riders=riders,
        articles=articles,
        persons=persons,
        train_offset_x=round(off, 2),
        train_visible=world.train.visible,
        lighting=round(world.cam.lighting, 3),
        occluders=occluders,
        camera_frozen=camera_frozen,
        phase=world.phase,
    )

