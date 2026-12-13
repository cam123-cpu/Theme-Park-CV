"""Pure 2-D geometry helpers for loose-article association (camera pixel space).

Polygons are ``list[tuple[float, float]]`` (see ``app.domain.models.Polygon``) and
may be non-rectangular or concave. Bounding-box/polygon overlap is computed
exactly by clipping the polygon against the (convex) box with Sutherland-Hodgman,
which is valid for any simple subject polygon when the clip window is convex.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from app.domain.models import BBox

Point = tuple[float, float]
PolygonLike = Sequence[Sequence[float]]


def point_in_polygon(x: float, y: float, polygon: PolygonLike) -> bool:
    """Ray-casting test. Points exactly on an edge count as inside."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        # on-edge check (collinear and within segment bounds)
        cross = (x - xi) * (yj - yi) - (y - yi) * (xj - xi)
        if (
            abs(cross) < 1e-9
            and min(xi, xj) - 1e-9 <= x <= max(xi, xj) + 1e-9
            and min(yi, yj) - 1e-9 <= y <= max(yi, yj) + 1e-9
        ):
            return True
        if (yi > y) != (yj > y):
            x_int = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_int:
                inside = not inside
        j = i
    return inside


def polygon_area(polygon: PolygonLike) -> float:
    """Absolute area by the shoelace formula."""
    n = len(polygon)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = polygon[i][0], polygon[i][1]
        x2, y2 = polygon[(i + 1) % n][0], polygon[(i + 1) % n][1]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def polygon_bbox(polygon: PolygonLike) -> BBox:
    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]
    return BBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys))


def polygon_centroid(polygon: PolygonLike) -> Point:
    """Area centroid; falls back to the vertex mean for degenerate polygons."""
    n = len(polygon)
    a = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x1, y1 = float(polygon[i][0]), float(polygon[i][1])
        x2, y2 = float(polygon[(i + 1) % n][0]), float(polygon[(i + 1) % n][1])
        cross = x1 * y2 - x2 * y1
        a += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    if abs(a) < 1e-9:
        return (
            sum(float(p[0]) for p in polygon) / max(n, 1),
            sum(float(p[1]) for p in polygon) / max(n, 1),
        )
    a *= 0.5
    return (cx / (6 * a), cy / (6 * a))


def _clip(poly: list[Point], inside, intersect) -> list[Point]:
    out: list[Point] = []
    if not poly:
        return out
    prev = poly[-1]
    for cur in poly:
        if inside(cur):
            if not inside(prev):
                out.append(intersect(prev, cur))
            out.append(cur)
        elif inside(prev):
            out.append(intersect(prev, cur))
        prev = cur
    return out


def clip_polygon_to_bbox(polygon: PolygonLike, box: BBox) -> list[Point]:
    """Sutherland-Hodgman clip of ``polygon`` to the axis-aligned ``box``."""
    poly: list[Point] = [(float(p[0]), float(p[1])) for p in polygon]

    def ix(x_edge: float):
        def f(p: Point, q: Point) -> Point:
            t = (x_edge - p[0]) / (q[0] - p[0])
            return (x_edge, p[1] + t * (q[1] - p[1]))

        return f

    def iy(y_edge: float):
        def f(p: Point, q: Point) -> Point:
            t = (y_edge - p[1]) / (q[1] - p[1])
            return (p[0] + t * (q[0] - p[0]), y_edge)

        return f

    poly = _clip(poly, lambda p: p[0] >= box.x1, ix(box.x1))
    poly = _clip(poly, lambda p: p[0] <= box.x2, ix(box.x2))
    poly = _clip(poly, lambda p: p[1] >= box.y1, iy(box.y1))
    poly = _clip(poly, lambda p: p[1] <= box.y2, iy(box.y2))
    return poly


def bbox_polygon_overlap(box: BBox, polygon: PolygonLike) -> float:
    """Fraction (0..1) of the bbox area that lies inside the polygon.

    Zero-area boxes fall back to a centre-point test (1.0 or 0.0).
    """
    area = box.area
    if area <= 0:
        return 1.0 if point_in_polygon(box.cx, box.cy, polygon) else 0.0
    inter = polygon_area(clip_polygon_to_bbox(polygon, box))
    return max(0.0, min(1.0, inter / area))


def bbox_intersection_area(a: BBox, b: BBox) -> float:
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    if w <= 0 or h <= 0:
        return 0.0
    return w * h


def bbox_overlap_fraction(box: BBox, other: BBox) -> float:
    """Fraction of ``box`` covered by ``other``."""
    area = box.area
    if area <= 0:
        return 1.0 if (other.x1 <= box.cx <= other.x2 and other.y1 <= box.cy <= other.y2) else 0.0
    return bbox_intersection_area(box, other) / area


def iou(a: BBox, b: BBox) -> float:
    inter = bbox_intersection_area(a, b)
    union = a.area + b.area - inter
    if union <= 0:
        return 0.0
    return inter / union


def distance(p: Point, q: Point) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


def bbox_center(box: BBox) -> Point:
    return (box.cx, box.cy)
