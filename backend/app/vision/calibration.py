"""Camera calibration: seat / zone / gate polygons from CameraConfig, scaled to the
actual frame size, plus geometry helpers for seat assignment.

Calibration polygons are authored for ``CameraConfig.width x height``. Frames
arriving at another resolution (or downscaled for CPU budget) are handled by
scaling the polygons, never by assuming the frame matches the config.

x and y are scaled independently. If the frame's aspect ratio differs from the
config's by more than ``ASPECT_TOLERANCE`` the polygons are distorted, so
``aspect_mismatch`` is set and the pipeline reports the camera DEGRADED and every
seat unverifiable (it never silently trusts distorted polygons).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.domain.models import CameraConfig, ZoneType

BoxT = tuple[float, float, float, float]

#: Max allowed |sx/sy - 1| before calibration is considered mismatched (2 %).
ASPECT_TOLERANCE = 0.02


def _scaled(poly, sx: float, sy: float) -> np.ndarray:
    return np.array([[float(x) * sx, float(y) * sy] for x, y in poly], dtype=np.float32)


def point_in_polygon(pt: tuple[float, float], poly: np.ndarray) -> bool:
    """True if the point is inside or on the edge of the polygon."""
    return cv2.pointPolygonTest(poly.reshape(-1, 1, 2).astype(np.float32), (float(pt[0]), float(pt[1])), False) >= 0


def foot_point(bbox: BoxT) -> tuple[float, float]:
    """Bottom-centre of a bbox (where a standing person touches the floor)."""
    x1, _, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)


def box_area(bbox: BoxT) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def polygon_area(poly: np.ndarray) -> float:
    return float(abs(cv2.contourArea(poly.astype(np.float32))))


def box_polygon_intersection(bbox: BoxT, poly: np.ndarray) -> float:
    """Intersection area between an axis-aligned box and a polygon."""
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return 0.0
    rect = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    p = poly.astype(np.float32)
    if cv2.isContourConvex(p):
        area, _ = cv2.intersectConvexConvex(rect, p)
        return float(max(0.0, area))
    # Non-convex polygon: rasterise inside the bbox at <=256 px resolution.
    scale = min(1.0, 256.0 / max(x2 - x1, y2 - y1))
    w = max(1, int(np.ceil((x2 - x1) * scale)))
    h = max(1, int(np.ceil((y2 - y1) * scale)))
    mask = np.zeros((h, w), np.uint8)
    pts = ((p - np.array([x1, y1], dtype=np.float32)) * scale).round().astype(np.int32)
    cv2.fillPoly(mask, [pts], 1)
    return float(mask.sum()) / (scale * scale)


def overlap_fraction(bbox: BoxT, poly: np.ndarray) -> float:
    """Intersection / min(box area, polygon area): 1.0 when either contains the other."""
    inter = box_polygon_intersection(bbox, poly)
    denom = min(box_area(bbox), polygon_area(poly))
    return float(inter / denom) if denom > 0 else 0.0


def seat_overlap_fraction(bbox: BoxT, poly: np.ndarray) -> float:
    """Intersection / seat-polygon area: how much of the SEAT the box covers.

    Unlike ``overlap_fraction`` (intersection / min area) a small box inside a large seat
    does not score 1.0. A large box covering the whole seat still scores 1.0, so seat
    assignment additionally requires an anchor point (bbox bottom-centre) inside the seat.
    """
    inter = box_polygon_intersection(bbox, poly)
    a = polygon_area(poly)
    return float(min(1.0, inter / a)) if a > 0 else 0.0


def fraction_outside(bbox: BoxT, poly: np.ndarray) -> float:
    """Fraction of the bbox area lying outside the polygon."""
    a = box_area(bbox)
    return float(1.0 - box_polygon_intersection(bbox, poly) / a) if a > 0 else 0.0


def polygon_bounds(poly: np.ndarray) -> BoxT:
    return (float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max()))


@dataclass
class ScaledZone:
    zone_id: str
    zone_type: ZoneType
    name: str
    polygon: np.ndarray


class CameraCalibration:
    """Polygons of one camera, scaled to a concrete frame size."""

    def __init__(self, camera: CameraConfig, frame_width: int, frame_height: int) -> None:
        self.camera = camera
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.sx = frame_width / float(camera.width)
        self.sy = frame_height / float(camera.height)
        self.seat_polygons: dict[str, np.ndarray] = {
            sid: _scaled(poly, self.sx, self.sy) for sid, poly in camera.seat_regions.items()
        }
        self.zones: list[ScaledZone] = [
            ScaledZone(z.zone_id, z.zone_type, z.name, _scaled(z.polygon, self.sx, self.sy)) for z in camera.zones
        ]
        self.gate_polygons: dict[str, np.ndarray] = {g.gate_id: _scaled(g.polygon, self.sx, self.sy) for g in camera.gates}

    @property
    def aspect_mismatch(self) -> bool:
        """True when x/y scale factors differ by more than ASPECT_TOLERANCE (polygons distorted)."""
        return self.sy <= 0 or abs(self.sx / self.sy - 1.0) > ASPECT_TOLERANCE

    def mismatch_message(self, source_size: tuple[int, int] | None = None) -> str:
        """``calibration resolution mismatch (frame WxH vs config WxH)``; ``source_size`` = the
        frame as delivered by the source (before any CPU-budget downscale)."""
        fw, fh = source_size or (self.frame_width, self.frame_height)
        extra = "" if source_size is None or tuple(source_size) == (self.frame_width, self.frame_height) else (
            f", processed at {self.frame_width}x{self.frame_height}"
        )
        return (
            f"calibration resolution mismatch (frame {fw}x{fh} vs config {self.camera.width}x{self.camera.height}"
            f"{extra}; aspect differs by {abs(self.sx / self.sy - 1.0) * 100:.1f}% > {ASPECT_TOLERANCE * 100:.0f}%)"
        )

    def to_camera_coords(self, bbox: BoxT) -> BoxT:
        """Frame pixels -> CameraConfig pixel space (the space ride-config geometry uses)."""
        return (bbox[0] / self.sx, bbox[1] / self.sy, bbox[2] / self.sx, bbox[3] / self.sy)

    def to_camera_point(self, x: float, y: float) -> tuple[float, float]:
        return (x / self.sx, y / self.sy)

    def zones_containing(self, pt: tuple[float, float]) -> list[ScaledZone]:
        return [z for z in self.zones if point_in_polygon(pt, z.polygon)]

    def assign_seats(
        self,
        persons: list[tuple[str, BoxT]],
        min_overlap: float = 0.35,
        anchors: dict[str, tuple[float, float]] | None = None,
    ) -> dict[str, tuple[str, float]]:
        """Greedy one-to-one assignment of person boxes to seats.

        Score = seat_overlap_fraction(person bbox, seat polygon) = intersection / seat area.
        A pair is only eligible if the person's anchor point lies inside the seat polygon:
        ``anchors[pid]`` if given (e.g. hip midpoint), else the bbox bottom-centre. This stops a
        large person standing in front of the car (whose box covers the seat, but whose feet
        are on the platform below it) from being taken as the rider.
        Pairs are taken in descending score order; each seat and each person is used at most
        once, and pairs below ``min_overlap`` are never assigned.
        Returns {seat_id: (person_id, overlap)}.
        """
        anchors = anchors or {}
        pairs: list[tuple[float, str, str]] = []
        for pid, box in persons:
            anchor = anchors.get(pid) or foot_point(box)
            for sid, poly in self.seat_polygons.items():
                if not point_in_polygon(anchor, poly):
                    continue
                ov = seat_overlap_fraction(box, poly)
                if ov >= min_overlap:
                    pairs.append((ov, sid, pid))
        pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
        used_seats: set[str] = set()
        used_persons: set[str] = set()
        out: dict[str, tuple[str, float]] = {}
        for ov, sid, pid in pairs:
            if sid in used_seats or pid in used_persons:
                continue
            out[sid] = (pid, ov)
            used_seats.add(sid)
            used_persons.add(pid)
        return out
