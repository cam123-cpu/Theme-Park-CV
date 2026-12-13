"""Pure geometry helpers for the station simulator (virtual 1280x720 overhead camera).

Orientation: the train runs along +x (riders face +x). Within a seat polygon,
"top" is small y (exit-platform side for S1) and "bottom" is large y. Article
anchors are fractions of the seat rectangle and follow the simulator brief:
HEAD near the top, FEET in the lower part, LAP in the centre, HAND near the
rider's front edge.
"""

from __future__ import annotations

import zlib

from app.domain.models import ArticleClass, ArticleLocation, Polygon, Posture

Rect = tuple[float, float, float, float]  # x1, y1, x2, y2


def poly_bounds(poly: Polygon) -> Rect:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def point_in_poly(x: float, y: float, poly: Polygon) -> bool:
    """Ray-casting point-in-polygon test (boundary counts as inside for rects)."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    if not inside:
        x1, y1, x2, y2 = poly_bounds(poly)
        if len(poly) == 4 and x1 <= x <= x2 and y1 <= y <= y2:
            return True
    return inside


def rect_inside(r: Rect, bounds: Rect) -> bool:
    return r[0] >= bounds[0] and r[1] >= bounds[1] and r[2] <= bounds[2] and r[3] <= bounds[3]


def rect_center(r: Rect) -> tuple[float, float]:
    return ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)


def shift(r: Rect, dx: float, dy: float = 0.0) -> Rect:
    return (r[0] + dx, r[1] + dy, r[2] + dx, r[3] + dy)


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def lerp_rect(a: Rect, b: Rect, u: float) -> Rect:
    return (lerp(a[0], b[0], u), lerp(a[1], b[1], u), lerp(a[2], b[2], u), lerp(a[3], b[3], u))


def ease(u: float) -> float:
    """Smoothstep easing on a clamped 0..1 parameter."""
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def clamp01(u: float) -> float:
    return min(1.0, max(0.0, u))


def stable_hash(text: str) -> int:
    """Process-independent hash (Python's hash() is salted per process)."""
    return zlib.crc32(text.encode("utf-8"))


def jitter(key: str, amp: float) -> tuple[float, float]:
    h = stable_hash(key)
    dx = ((h & 0xFFFF) / 0xFFFF * 2 - 1) * amp
    dy = (((h >> 16) & 0xFFFF) / 0xFFFF * 2 - 1) * amp
    return dx, dy


def clamp_rect_into(r: Rect, bounds: Rect, margin: float = 2.0) -> Rect:
    """Translate r (without resizing) so it lies inside bounds with a margin."""
    x1, y1, x2, y2 = r
    bx1, by1, bx2, by2 = bounds[0] + margin, bounds[1] + margin, bounds[2] - margin, bounds[3] - margin
    dx = max(0.0, bx1 - x1) - max(0.0, x2 - bx2)
    dy = max(0.0, by1 - y1) - max(0.0, y2 - by2)
    return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)


def person_rect(x: float, y: float) -> Rect:
    """Overhead person box whose foot point (bottom-centre) is (x, y)."""
    return (x - 17, y - 46, x + 17, y)


# --------------------------------------------------------------------------
# Riders
# --------------------------------------------------------------------------


def rider_rect(seat: Rect, posture: Posture, seat_in_row: int) -> Rect | None:
    """Rider bbox for a seated rider.

    UPRIGHT/SLUMPED/ARMS_RAISED stay inside the seat polygon. LEANING_OUT extends
    past the outer seat edge (S1 towards the exit side, S2 towards the load
    platform). STANDING extends beyond the polygon on both sides.
    """
    x1, y1, x2, y2 = seat
    if posture == Posture.MISSING:
        return None
    if posture == Posture.SLUMPED:
        return (x1 + 30, y1 + 16, x2 - 12, y2 - 8)
    if posture == Posture.ARMS_RAISED:
        return (x1 + 14, y1 + 4, x2 - 14, y2 - 4)
    if posture == Posture.LEANING_OUT:
        if seat_in_row == 1:
            return (x1 + 22, y1 - 34, x2 - 22, y2 - 14)
        return (x1 + 22, y1 + 14, x2 - 22, y2 + 34)
    if posture == Posture.STANDING:
        return (x1 + 26, y1 - 22, x2 - 26, y2 + 22)
    return (x1 + 18, y1 + 10, x2 - 18, y2 - 10)


# --------------------------------------------------------------------------
# Articles
# --------------------------------------------------------------------------

ARTICLE_SIZES: dict[ArticleClass, tuple[float, float]] = {
    ArticleClass.PHONE: (16, 26),
    ArticleClass.HAT: (34, 30),
    ArticleClass.BAG: (40, 34),
    ArticleClass.BOTTLE: (14, 30),
    ArticleClass.CAMERA: (24, 18),
    ArticleClass.KEYS: (14, 12),
    ArticleClass.SUNGLASSES: (26, 10),
    ArticleClass.PLUSH: (30, 30),
    ArticleClass.FOOD_CONTAINER: (26, 20),
    ArticleClass.UMBRELLA: (50, 12),
    ArticleClass.CLOTHING: (40, 30),
    ArticleClass.UNKNOWN_HANDHELD: (18, 18),
}

# (fx, fy) anchor of the article centre inside the seat rectangle.
SEAT_ANCHORS: dict[ArticleLocation, tuple[float, float]] = {
    ArticleLocation.HAND: (0.84, 0.45),
    ArticleLocation.LAP: (0.5, 0.5),
    ArticleLocation.FEET: (0.5, 0.78),
    ArticleLocation.HEAD: (0.5, 0.22),
    ArticleLocation.OPEN_BAG: (0.22, 0.62),
    ArticleLocation.OPEN_POCKET: (0.34, 0.7),
    ArticleLocation.ZIPPERED_POUCH: (0.14, 0.3),
    ArticleLocation.SEAT_UNSPECIFIED: (0.5, 0.5),
    ArticleLocation.UNKNOWN: (0.5, 0.5),
}

IN_SEAT_LOCATIONS = frozenset(SEAT_ANCHORS) | {ArticleLocation.HANGING}

STORAGE_BIN_Y = 680.0
PLATFORM_Y = 600.0
EXIT_Y = 170.0
RESTRICTED_POINT = (1220.0, 400.0)


def _box(cx: float, cy: float, size: tuple[float, float]) -> Rect:
    w, h = size
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def article_rect(
    cls: ArticleClass,
    location: ArticleLocation,
    object_id: str,
    seat: Rect | None,
    seat_in_row: int,
    anchor_x: float | None,
    zones: dict[str, Rect],
) -> Rect:
    """Deterministic article bbox for a location (seat-relative or zone-relative)."""
    size = ARTICLE_SIZES[cls]
    jx, jy = jitter(object_id, 4.0)
    if location in SEAT_ANCHORS and seat is not None:
        fx, fy = SEAT_ANCHORS[location]
        cx = seat[0] + fx * (seat[2] - seat[0]) + jx
        cy = seat[1] + fy * (seat[3] - seat[1]) + jy
        return clamp_rect_into(_box(cx, cy, size), seat, 3.0)
    if location == ArticleLocation.HANGING and seat is not None:
        cx = (seat[0] + seat[2]) / 2 + jx
        cy = seat[1] - 2 if seat_in_row == 1 else seat[3] + 2
        return _box(cx, cy, size)
    base_x = anchor_x if anchor_x is not None else (
        (seat[0] + seat[2]) / 2 if seat is not None else 160 + stable_hash(object_id) % 960
    )
    jx2, jy2 = jitter(object_id + "/zone", 10.0)
    if location in (ArticleLocation.STORAGE_BIN, ArticleLocation.LOCKER):
        zone = zones.get("storage_bins", (100, 648, 1160, 712))
        return clamp_rect_into(_box(base_x + jx2, STORAGE_BIN_Y + jy2 * 0.5, size), zone, 4.0)
    if location == ArticleLocation.PLATFORM:
        zone = zones.get("load_platform", (100, 498, 1160, 640))
        return clamp_rect_into(_box(base_x + jx2, PLATFORM_Y + jy2, size), zone, 4.0)
    if location == ArticleLocation.RESTRICTED_ZONE:
        zone = zones.get("dispatch_envelope", (1168, 262, 1272, 470))
        return clamp_rect_into(_box(RESTRICTED_POINT[0] + jx2, RESTRICTED_POINT[1] + jy2, size), zone, 4.0)
    if location == ArticleLocation.EXIT_PATH:
        zone = zones.get("exit_platform", (100, 110, 1160, 255))
        return clamp_rect_into(_box(base_x + jx2, EXIT_Y + jy2, size), zone, 4.0)
    # No seat and an in-seat location: park it on the platform floor.
    return _box(base_x, PLATFORM_Y, size)


# --------------------------------------------------------------------------
# Camera transforms (multi-camera simulator)
# --------------------------------------------------------------------------

Affine = list[list[float]]  # 2x3, station plane -> camera pixels
IDENTITY: Affine = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def affine_point(t: Affine | None, x: float, y: float) -> tuple[float, float]:
    if t is None:
        return x, y
    return (t[0][0] * x + t[0][1] * y + t[0][2], t[1][0] * x + t[1][1] * y + t[1][2])


def affine_rect(t: Affine | None, r: Rect) -> Rect:
    """Axis-aligned bounds of a station-plane rectangle seen through ``t``."""
    if t is None:
        return r
    pts = [affine_point(t, x, y) for x in (r[0], r[2]) for y in (r[1], r[3])]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def affine_poly(t: Affine | None, poly: Polygon) -> Polygon:
    return [affine_point(t, x, y) for x, y in poly]
