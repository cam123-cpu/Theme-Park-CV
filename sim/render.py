"""A small 3D picture maker: capsules, ellipsoids and boxes, with real perspective and depth. Only needs numpy and OpenCV.

Because it is 3D, a bar hides the belt behind it exactly when it would in a real picture, and the picture can say which
part of it shows what (``ids``), so the labels are true and not guessed."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

V = np.ndarray


def v(*a: float) -> V:
    return np.array(a, np.float32)


def unit(a: V) -> V:
    return a / max(float(np.linalg.norm(a)), 1e-9)


@dataclass
class Look:
    """The surface. ``pattern``: plain, stripes, checks or a noisy cloth. Colours are BGR, 0 to 1."""

    colour: V
    pattern: str = "plain"
    second: V | None = None
    size: float = 0.05
    shine: float = 0.05
    rough: float = 0.06
    shift: float = 0.0


@dataclass
class Shape:
    kind: str  # capsule, ellipsoid, box
    a: V
    b: V
    r: float | V
    look: Look
    name: str = ""
    turn: V = field(default_factory=lambda: np.eye(3, dtype=np.float32))

    def ball(self) -> tuple[V, float]:
        if self.kind == "capsule":
            return (self.a + self.b) / 2, float(np.linalg.norm(self.a - self.b)) / 2 + float(self.r)
        return self.a, float(np.linalg.norm(self.r)) if self.kind == "box" else float(np.max(self.r))


def capsule(a: V, b: V, r: float, look: Look, name: str = "") -> Shape:
    return Shape("capsule", a, b, r, look, name)


def ellipsoid(c: V, radii: V, look: Look, name: str = "", turn: V | None = None) -> Shape:
    return Shape("ellipsoid", c, c, radii, look, name, np.eye(3, dtype=np.float32) if turn is None else turn)


def box(c: V, half: V, look: Look, name: str = "", turn: V | None = None) -> Shape:
    return Shape("box", c, c, half, look, name, np.eye(3, dtype=np.float32) if turn is None else turn)


UP = v(0, 1, 0)


def axes(x: V, up: V = UP) -> V:
    """Rows are the directions of a thing whose long side points along ``x``."""
    x = unit(x)
    z = np.cross(x, up)
    z = unit(z) if np.linalg.norm(z) > 1e-3 else v(0, 0, 1)
    return np.stack([x, unit(np.cross(z, x)), z]).astype(np.float32)


class Camera:
    def __init__(self, at: V, look_at: V, fov_deg: float, width: int, height: int, roll_deg: float = 0.0) -> None:
        self.at, self.w, self.h = at, width, height
        front = unit(look_at - at)
        right = unit(np.cross(front, v(0, 1, 0)))
        up = np.cross(right, front)
        c, s = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
        self.right, self.up, self.front = right * c + up * s, up * c - right * s, front
        self.f = width / 2 / np.tan(np.radians(fov_deg) / 2)
        x = (np.arange(width, dtype=np.float32) - width / 2 + 0.5) / self.f
        y = -(np.arange(height, dtype=np.float32) - height / 2 + 0.5) / self.f
        self.rays = front + x[None, :, None] * self.right + y[:, None, None] * self.up
        self.rays = (self.rays / np.linalg.norm(self.rays, axis=2, keepdims=True)).astype(np.float32)

    def project(self, p: V) -> tuple[float, float]:
        d = p - self.at
        z = float(d @ self.front)
        return self.w / 2 + self.f * float(d @ self.right) / z, self.h / 2 - self.f * float(d @ self.up) / z

    def window(self, c: V, r: float) -> tuple[int, int, int, int]:
        z = float((c - self.at) @ self.front)
        if z <= r + 0.05:
            return 0, 0, self.w, self.h
        x, y = self.project(c)
        m = self.f * r / (z - r) * 1.1 + 2
        return max(0, int(x - m)), max(0, int(y - m)), min(self.w, int(x + m) + 1), min(self.h, int(y + m) + 1)


def _hit(s: Shape, o: V, d: V) -> tuple[V, V, V]:
    """Distance (inf = missed), surface direction, and the place on the surface in the thing's own directions."""
    n_rays = d.shape[:2]
    if s.kind == "box":
        oo, dd = s.turn @ (o - s.a), d @ s.turn.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-s.r - oo) / dd, (s.r - oo) / dd
        lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
        side = np.argmax(lo, axis=2)
        t = np.take_along_axis(lo, side[..., None], 2)[..., 0]
        t = np.where((t <= hi.min(axis=2)) & (t > 0), t, np.inf)
        sign = -np.sign(np.take_along_axis(dd, side[..., None], 2)[..., 0])
        normal = s.turn[side] * sign[..., None]
        return t, normal, oo + np.where(np.isfinite(t), t, 0)[..., None] * dd
    if s.kind == "ellipsoid":
        oo, dd = (s.turn @ (o - s.a)) / s.r, (d @ s.turn.T) / s.r
        a, b, c = np.sum(dd * dd, 2), dd @ oo, float(oo @ oo) - 1
        disc = b * b - a * c
        t = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / a, np.inf)
        p = oo + np.where(np.isfinite(t), t, 0)[..., None] * dd
        normal = (p / s.r) @ s.turn
        return np.where(t > 0, t, np.inf), normal / np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-6), p * s.r
    ba, oa, r = s.b - s.a, o - s.a, float(s.r)
    baba, baoa, oaoa = float(ba @ ba), float(ba @ oa), float(oa @ oa)
    bard, rdoa = d @ ba, d @ oa
    a = baba - bard * bard
    b = baba * rdoa - baoa * bard
    c = baba * oaoa - baoa * baoa - r * r * baba
    h = b * b - a * c
    t = np.full(n_rays, np.inf, np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        side = (-b - np.sqrt(np.maximum(h, 0))) / np.maximum(a, 1e-9)
    y = baoa + side * bard
    on_side = (h > 0) & (y > 0) & (y < baba)
    t[on_side] = side[on_side]
    for end in (s.a, s.b):
        oc = o - end
        bb = d @ oc
        hh = bb * bb - (float(oc @ oc) - r * r)
        cap = -bb - np.sqrt(np.maximum(hh, 0))
        t = np.where((hh > 0) & ~on_side & (cap < t), cap, t)
    t = np.where(t > 0, t, np.inf)
    p = o + np.where(np.isfinite(t), t, 0)[..., None] * d
    along = np.clip((p - s.a) @ ba / max(baba, 1e-9), 0, 1)
    normal = (p - s.a - along[..., None] * ba) / r
    frame = axes(ba) if baba > 1e-8 else np.eye(3, dtype=np.float32)
    return t, normal, (p - s.a) @ frame.T


def _noise(seed: int, size: float) -> V:
    """Soft noise that fits itself at the edges, so a surface has no seams."""
    n = np.tile(np.random.default_rng(seed).normal(size=(256, 256)).astype(np.float32), (3, 3))
    n = cv2.GaussianBlur(n, (0, 0), size)[256:512, 256:512]
    return n / n.std()


_CLOTH, _FOLDS = _noise(1, 1.2), _noise(2, 9)


def _paint(look: Look, place: V) -> tuple[V, V]:
    x, y = place[..., 0] + look.shift, place[..., 1] + 0.7 * place[..., 2]
    grain = _CLOTH[(y * 420).astype(np.int32) % 256, (x * 420).astype(np.int32) % 256]
    folds = _FOLDS[(y * 330).astype(np.int32) % 256, (x * 330).astype(np.int32) % 256]
    colour = np.broadcast_to(look.colour, (*x.shape, 3))
    if look.second is not None and look.pattern != "plain":
        on = (x / look.size) % 1 < 0.5
        if look.pattern == "checks":
            on ^= (y / look.size) % 1 < 0.5
        colour = np.where(on[..., None], look.second, colour)
    return colour * (1 + look.rough * grain)[..., None], folds


@dataclass
class Light:
    towards: V
    key: float = 0.75
    fill: float = 0.45
    warm: float = 0.0  # > 0 is yellow lamp light, < 0 is blue daylight


Layer = tuple[V, V, np.ndarray]  # colours, depth, ids


def draw(shapes: list[Shape], cam: Camera, light: Light, under: Layer, first: int = 1) -> Layer:
    """Draws on top of what is there already, such as the floor and the chairs, which never change during a clip."""
    out, depth, ids = (a.copy() for a in under)
    to_light, half = unit(light.towards), unit(unit(light.towards) - cam.front)
    for i, s in enumerate(shapes, first):
        x0, y0, x1, y1 = cam.window(*s.ball())
        if x0 >= x1 or y0 >= y1:
            continue
        t, n, place = _hit(s, cam.at, cam.rays[y0:y1, x0:x1])
        near = t < depth[y0:y1, x0:x1]
        if not near.any():
            continue
        t, n, place = t[near], n[near], place[near]
        colour, folds = _paint(s.look, place)
        n = n + (0.10 * folds)[..., None] * v(0.5, 0.6, 0) if s.look.rough > 0.03 else n
        lit = light.key * np.clip(n @ to_light, 0, 1) + light.fill * (0.62 + 0.38 * n[..., 1])
        shine = s.look.shine * np.clip(n @ half, 0, 1) ** 24
        out[y0:y1, x0:x1][near] = colour * lit[..., None] + shine[..., None]
        depth[y0:y1, x0:x1][near] = t
        ids[y0:y1, x0:x1][near] = i
    return out, depth, ids


def finish(layer: Layer, light: Light) -> np.ndarray:
    """The picture, BGR with 8 bits."""
    out, depth, _ = layer
    h, w = depth.shape
    # Places with something close in front of them get less light. That is what makes things look like they touch.
    known = np.isfinite(depth)
    d = cv2.resize(np.where(known, depth, depth[known].max() + 0.6 if known.any() else 1), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    dark = np.ones_like(d)
    for size, most in ((w / 440, 0.28), (w / 128, 0.2)):
        dark *= 1 - most * np.clip((d - cv2.GaussianBlur(d, (0, 0), size)) * 7, 0, 1)
    out = out * cv2.resize(dark, (w, h))[..., None]
    out *= v(1 - 0.12 * light.warm, 1, 1 + 0.10 * light.warm)
    return np.clip(out * 255, 0, 255).astype(np.uint8)
