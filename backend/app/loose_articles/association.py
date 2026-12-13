"""Associate one ArticleObservation with a zone and (optionally) a seat / rider.

Zone: the object's bbox centre is tested against every camera zone; the most
specific zone wins (RESTRICTED > STORAGE_BIN > EXIT_PATH > PLATFORM >
OPERATOR_STATION > TRAIN).

Seat scoring (per seat region of the camera), each term 0..1:

    containment  fraction of the object bbox inside the seat polygon   (w 0.40)
    centre_in    1 if the bbox centre lies inside the seat polygon      (w 0.15)
    rider        fraction of the object bbox inside the rider bbox      (w 0.20)
    keypoint     wrist proximity, 1 - d / (max_distance / 2)            (w 0.15)
    distance     1 - d / max_distance, d = centre to rider/seat centre  (w 0.10)

A seat is a candidate only with *direct* evidence (containment, rider overlap or
a nearby wrist); distance alone never associates (a phone dropped on the
platform next to a car is a platform object, not a rider's). Objects whose centre
is outside the seat polygon must also be within ``association_max_distance_px``.

Only OCCUPIED seats compete for rider association. An object whose centre lies
inside a non-occupied seat polygon is still associated with that seat (a loose
object left in the train) unless an occupied seat scores higher.

Ambiguity: if the runner-up occupied seat scores >= ``association_ambiguity_ratio``
x best, the association is ambiguous: ``seat_id=None`` and *every* occupied seat
scoring >= ratio x best (not only the top two, L2) is returned in
``candidate_seats``.

``inside_rider_bbox`` is true when the bbox centre lies inside *any* reported rider
box (scored candidate or not, L3), so a zone-derived STORAGE_BIN on a rider's body
is recognised as contradictory.

This module never reads ``ArticleObservation.ground_truth_seat_id``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.domain.models import (
    ArticleObservation,
    CameraConfig,
    LooseArticleThresholds,
    Occupancy,
    SeatObservation,
    ZoneType,
    parse_seat_id,
)

from .geometry import (
    bbox_overlap_fraction,
    bbox_polygon_overlap,
    distance,
    point_in_polygon,
    polygon_centroid,
)

W_CONTAINMENT = 0.40
W_CENTRE_IN = 0.15
W_RIDER = 0.20
W_KEYPOINT = 0.15
W_DISTANCE = 0.10

WRIST_NAMES = ("left_wrist", "right_wrist")
KEYPOINT_MIN_CONF = 0.3

ZONE_PRIORITY: tuple[ZoneType, ...] = (
    ZoneType.RESTRICTED,
    ZoneType.STORAGE_BIN,
    ZoneType.EXIT_PATH,
    ZoneType.PLATFORM,
    ZoneType.OPERATOR_STATION,
    ZoneType.TRAIN,
)


@dataclass(frozen=True)
class SeatScore:
    seat_id: str
    occupied: bool
    score: float
    containment: float
    centre_in: bool
    rider_overlap: float
    keypoint: float
    distance_px: float
    distance_score: float
    rider_track_id: str | None = None
    centre_in_rider: bool = False  # bbox centre inside this seat's rider bbox

    @property
    def direct_evidence(self) -> bool:
        return self.containment > 0 or self.rider_overlap > 0 or self.keypoint > 0

    def as_dict(self) -> dict[str, float | str | bool | None]:
        return {
            "seat_id": self.seat_id,
            "occupied": self.occupied,
            "score": round(self.score, 3),
            "containment": round(self.containment, 3),
            "centre_in": self.centre_in,
            "rider_overlap": round(self.rider_overlap, 3),
            "keypoint": round(self.keypoint, 3),
            "distance_px": round(self.distance_px, 1),
        }


@dataclass
class Association:
    zone_id: str | None = None
    zone_type: ZoneType | None = None
    seat_id: str | None = None
    candidate_seats: list[str] = field(default_factory=list)
    ambiguous: bool = False
    rider_track_id: str | None = None
    car: int | None = None
    row: int | None = None
    method: str = "none"  # rider | empty_seat | ambiguous | none
    inside_seat_polygon: bool = False
    inside_rider_bbox: bool = False  # bbox centre inside some candidate seat's rider bbox
    scores: list[SeatScore] = field(default_factory=list)  # candidates, best first

    @property
    def associated(self) -> bool:
        return self.seat_id is not None or bool(self.candidate_seats)

    @property
    def seats(self) -> list[str]:
        """Every seat this association implicates (one, or all ambiguous candidates)."""
        if self.seat_id is not None:
            return [self.seat_id]
        return list(self.candidate_seats)

    @property
    def best_score(self) -> SeatScore | None:
        return self.scores[0] if self.scores else None

    def score_summary(self) -> str:
        if not self.scores:
            return "no seat candidates"
        return ", ".join(f"{s.seat_id}={s.score:.2f}" for s in self.scores[:3])


def find_zone(cx: float, cy: float, camera: CameraConfig) -> tuple[str | None, ZoneType | None]:
    hits = [z for z in camera.zones if point_in_polygon(cx, cy, z.polygon)]
    if not hits:
        return None, None
    hits.sort(key=lambda z: ZONE_PRIORITY.index(z.zone_type) if z.zone_type in ZONE_PRIORITY else 99)
    return hits[0].zone_id, hits[0].zone_type


def _score_seat(
    obj: ArticleObservation,
    seat_id: str,
    polygon,
    seat_obs: SeatObservation | None,
    max_dist: float,
) -> SeatScore | None:
    box = obj.bbox
    centre = (box.cx, box.cy)
    occupied = seat_obs is not None and seat_obs.occupancy == Occupancy.OCCUPIED
    containment = bbox_polygon_overlap(box, polygon)
    centre_in = point_in_polygon(centre[0], centre[1], polygon)
    rider_overlap = 0.0
    keypoint = 0.0
    ref = polygon_centroid(polygon)
    rider_track_id = None
    centre_in_rider = False
    if occupied and seat_obs is not None:
        rider_track_id = seat_obs.rider_track_id
        if seat_obs.rider_bbox is not None:
            rider_overlap = bbox_overlap_fraction(box, seat_obs.rider_bbox)
            rb = seat_obs.rider_bbox
            centre_in_rider = rb.x1 <= centre[0] <= rb.x2 and rb.y1 <= centre[1] <= rb.y2
            ref = (seat_obs.rider_bbox.cx, seat_obs.rider_bbox.cy)
        wrists = [
            k for k in seat_obs.keypoints if k.name in WRIST_NAMES and k.confidence >= KEYPOINT_MIN_CONF
        ]
        if wrists:
            radius = max_dist / 2
            d_kp = min(distance(centre, (k.x, k.y)) for k in wrists)
            keypoint = max(0.0, 1.0 - d_kp / radius)
    d = distance(centre, ref)
    dist_score = max(0.0, 1.0 - d / max_dist)
    if not (containment > 0 or rider_overlap > 0 or keypoint > 0):
        return None
    if not centre_in and d > max_dist:
        return None
    score = (
        W_CONTAINMENT * containment
        + W_CENTRE_IN * (1.0 if centre_in else 0.0)
        + W_RIDER * rider_overlap
        + W_KEYPOINT * keypoint
        + W_DISTANCE * dist_score
    )
    return SeatScore(
        seat_id=seat_id,
        occupied=occupied,
        score=score,
        containment=containment,
        centre_in=centre_in,
        rider_overlap=rider_overlap,
        keypoint=keypoint,
        distance_px=d,
        distance_score=dist_score,
        rider_track_id=rider_track_id,
        centre_in_rider=centre_in_rider,
    )


def _car_row(seats: list[str]) -> tuple[int | None, int | None]:
    if not seats:
        return None, None
    parsed = [parse_seat_id(s) for s in seats]
    cars = {p[0] for p in parsed}
    rows = {(p[0], p[1]) for p in parsed}
    car = parsed[0][0] if len(cars) == 1 else None
    row = parsed[0][1] if len(rows) == 1 else None
    return car, row


def associate(
    obj: ArticleObservation,
    camera: CameraConfig,
    seat_obs: dict[str, SeatObservation],
    thresholds: LooseArticleThresholds,
) -> Association:
    """Associate one observation with a zone and seat/rider. Deterministic."""
    cx, cy = obj.bbox.cx, obj.bbox.cy
    zone_id, zone_type = find_zone(cx, cy, camera)
    assoc = Association(zone_id=zone_id, zone_type=zone_type)

    max_dist = thresholds.association_max_distance_px
    scores: list[SeatScore] = []
    for sid, poly in camera.seat_regions.items():
        s = _score_seat(obj, sid, poly, seat_obs.get(sid), max_dist)
        if s is not None:
            scores.append(s)
    # deterministic order: score desc, then seat id
    scores.sort(key=lambda s: (-s.score, s.seat_id))
    assoc.scores = scores
    assoc.inside_seat_polygon = any(s.centre_in for s in scores)
    assoc.inside_rider_bbox = any(s.centre_in_rider for s in scores) or any(
        so.rider_bbox is not None
        and so.rider_bbox.x1 <= cx <= so.rider_bbox.x2
        and so.rider_bbox.y1 <= cy <= so.rider_bbox.y2
        for so in seat_obs.values()
    )

    occupied = [s for s in scores if s.occupied]
    empty_hit = next((s for s in scores if not s.occupied and s.centre_in), None)

    if empty_hit is not None and (not occupied or empty_hit.score >= occupied[0].score):
        assoc.seat_id = empty_hit.seat_id
        assoc.candidate_seats = [empty_hit.seat_id]
        assoc.method = "empty_seat"
    elif occupied:
        best = occupied[0]
        second = occupied[1] if len(occupied) > 1 else None
        if second is not None and second.score >= thresholds.association_ambiguity_ratio * best.score:
            assoc.ambiguous = True
            limit = thresholds.association_ambiguity_ratio * best.score
            assoc.candidate_seats = sorted(s.seat_id for s in occupied if s.score >= limit)
            assoc.method = "ambiguous"
        else:
            assoc.seat_id = best.seat_id
            assoc.candidate_seats = [best.seat_id]
            assoc.rider_track_id = best.rider_track_id
            assoc.method = "rider"
    assoc.car, assoc.row = _car_row(assoc.seats)
    return assoc
