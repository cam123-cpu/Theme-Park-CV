"""The mock seat in 3D: two chairs, each with a lap bar and a belt, and people who sit, move and hold phones.

Sizes are in metres. x is to the right, y is up, z comes towards the camera. Everything random comes from one seed."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .render import Camera, Light, Look, V, axes, box, capsule, draw, ellipsoid, finish, unit, v

SKIN = [(196, 215, 244), (170, 195, 232), (140, 172, 215), (105, 140, 190), (75, 105, 155), (50, 72, 115), (36, 50, 82)]
HAIR = [(18, 18, 20), (25, 32, 45), (35, 55, 85), (70, 110, 150), (110, 160, 205), (120, 120, 125)]
BAR_ANGLE = {"up": 72.0, "halfway": 4.0, "down": -32.0}  # degrees of its arms, which turn beside the shoulders


@dataclass
class State:
    """What is true for one seat right now. ``bar`` can also be an angle, for a bar that moves."""

    bar: str | float = "down"
    belt: str = "on"  # on, off, covered
    hands: str = "rest"  # rest, phone_low, phone_up, phone_both, wallet, wave, on_bar
    lap_covered: bool = False
    rider: bool = True


def colour(rng: np.random.Generator, low: float = 0.08, high: float = 0.9) -> V:
    hsv = np.uint8([[[rng.integers(0, 180), rng.integers(20, 210), int(255 * rng.uniform(low, high))]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32) / 255


def cloth(rng: np.random.Generator, c: V | None = None) -> Look:
    c = colour(rng) if c is None else c
    return Look(c, str(rng.choice(["plain", "plain", "plain", "stripes", "checks"])), colour(rng), float(rng.uniform(0.03, 0.09)),
                0.02, float(rng.uniform(0.05, 0.12)), float(rng.uniform(0, 5)))  # fmt: skip


class Person:
    def __init__(self, rng: np.random.Generator) -> None:
        self.skin = Look(v(*SKIN[rng.integers(len(SKIN))]) / 255, rough=0.025, shine=0.08)
        self.hair = Look(v(*HAIR[rng.integers(len(HAIR))]) / 255, rough=0.25, shine=0.08)
        self.shirt, self.trousers = cloth(rng), cloth(rng, colour(rng, 0.08, 0.5))
        self.trousers.pattern = "plain"
        self.shoe = Look(colour(rng, 0.05, 0.9), rough=0.05)
        self.wide, self.tall = float(rng.uniform(0.9, 1.18)), float(rng.uniform(0.93, 1.08))
        self.long_hair, self.sleeve = bool(rng.random() < 0.4), float(rng.choice([0.0, 1.0, 1.0]))
        self.glasses, self.cap = bool(rng.random() < 0.2), bool(rng.random() < 0.15)
        self.phase = rng.uniform(0, 6.28, 8)
        self.phone = Look(v(*([rng.uniform(0.02, 0.12)] * 3)) if rng.random() < 0.7 else colour(rng, 0.3, 0.95), rough=0.01, shine=0.5)
        self.wallet = Look(colour(rng, 0.1, 0.5), rough=0.15)
        self.jacket = cloth(rng)

    def shapes(self, cx: float, t: float, st: State, bar: V) -> list:
        w, h, out = self.wide, self.tall, []
        sway = 0.015 * np.sin(0.9 * t + self.phase[0])
        nod = 0.012 * np.sin(1.3 * t + self.phase[1])
        hip, chest = v(cx, 0.55, -0.02), v(cx + sway, 0.55 + 0.37 * h, -0.07)
        out += [ellipsoid(hip + v(0, 0.03, 0), v(0.175 * w, 0.12, 0.14 * w), self.trousers, "person"),
                ellipsoid(v(cx + sway * 0.5, 0.73, -0.045), v(0.162 * w, 0.17, 0.118 * w), self.shirt, "person"),
                ellipsoid(chest, v(0.185 * w, 0.19, 0.112 * w), self.shirt, "person")]  # fmt: skip
        neck = chest + v(0, 0.2, 0.01)
        head = neck + v(sway + nod, 0.135 * h, 0.035)
        out += [capsule(neck - v(0, 0.06, 0), head, 0.05, self.skin, "person"),
                ellipsoid(head, v(0.076, 0.108, 0.092), self.skin, "person"),
                ellipsoid(head + v(0, 0.035, -0.022), v(0.084, 0.095, 0.095), self.hair, "person"),
                ellipsoid(head + v(0, -0.01, 0.092), v(0.013, 0.02, 0.016), self.skin, "person"),
                ellipsoid(head + v(0, -0.048, 0.08), v(0.026, 0.006, 0.01), Look(v(0.3, 0.3, 0.6)), "person")]  # fmt: skip
        dark = Look(v(0.05, 0.05, 0.05), rough=0, shine=0.4)
        for side in (-1, 1):
            out.append(ellipsoid(head + v(0.03 * side, 0.012, 0.082), v(0.012, 0.007, 0.008), dark, "person"))
            out.append(capsule(head + v(0.018 * side, 0.033, 0.084), head + v(0.044 * side, 0.033, 0.074), 0.004, self.hair, "person"))
            out.append(ellipsoid(head + v(0.078 * side, -0.005, 0), v(0.012, 0.027, 0.018), self.skin, "person"))
            if self.long_hair:
                out.append(capsule(head + v(0.072 * side, 0.02, -0.02), head + v(0.085 * side, -0.17, -0.01), 0.03, self.hair, "person"))
            if self.glasses:
                out.append(ellipsoid(head + v(0.032 * side, 0.012, 0.092), v(0.024, 0.018, 0.004), dark, "person"))
        if self.cap:
            out += [ellipsoid(head + v(0, 0.065, -0.01), v(0.09, 0.065, 0.1), self.shoe, "person"),
                    ellipsoid(head + v(0, 0.06, 0.1), v(0.07, 0.008, 0.06), self.shoe, "person")]  # fmt: skip
        for side in (-1, 1):
            spread = 0.085 * w + 0.03 * np.sin(0.5 * t + self.phase[2])
            hip_j, knee = hip + v(0.085 * side * w, 0, 0.02), v(cx + side * spread * 1.35, 0.56, 0.44 * h)
            foot = v(cx + side * spread * 1.35, 0.08, 0.5)
            out += [capsule(hip_j, knee, 0.072 * w, self.trousers, "person"), capsule(knee, foot, 0.05 * w, self.trousers, "person"),
                    ellipsoid(foot + v(0, -0.02, 0.07), v(0.05, 0.045, 0.13), self.shoe, "person")]  # fmt: skip
        out += self._arms(cx, chest, t, st, bar)
        return out

    def _hands(self, cx: float, t: float, st: State, bar: V) -> tuple[V, V]:
        p, s = self.phase, lambda f, k, a: float(a * np.sin(f * t + p[k]))
        left, right = v(cx - 0.15, 0.655, 0.3), v(cx + 0.15, 0.655, 0.3)
        if st.hands == "rest" and p[7] > 4.2:  # closer together, but never in front of the buckle
            left, right = v(cx - 0.11, 0.65, 0.34), v(cx + 0.1, 0.65, 0.36)
        if st.hands == "on_bar":
            left, right = bar + v(-0.13, 0.02, 0.01), bar + v(0.13, 0.02, 0.01)
        move = v(s(0.8, 3, 0.03), s(0.7, 4, 0.02), s(0.6, 5, 0.02))
        which = 1 if p[6] > 3.14 else -1
        at = {"phone_low": v(cx + 0.14 * which, 0.84, 0.33), "phone_up": v(cx + 0.14 * which, 1.06, 0.34),
              "phone_both": v(cx, 0.9, 0.36), "wallet": v(cx + 0.13 * which, 0.84, 0.33),
              "wave": v(cx + 0.2 * which, 1.05 + s(2.2, 3, 0.1), 0.28)}.get(st.hands)  # fmt: skip
        if at is not None:
            at = at + move
            if st.hands == "phone_both":
                return at + v(-0.05, -0.03, 0), at + v(0.05, -0.03, 0)
            left, right = (left, at) if which > 0 else (at, right)
            if st.hands == "wave":  # both empty hands move
                left, right = (left + v(0, 0.14 + s(1.7, 5, 0.1), 0.04), right) if which > 0 else (left, right + v(0, 0.14 + s(1.7, 5, 0.1), 0.04))
        return left + move * 0.3, right + move * 0.3

    def _arms(self, cx: float, chest: V, t: float, st: State, bar: V) -> list:
        out, hands, w = [], self._hands(cx, t, st, bar), self.wide
        for side, hand in zip((-1, 1), hands, strict=True):
            shoulder = chest + v(0.19 * side * w, 0.12, 0)
            d = hand - shoulder
            reach = min(float(np.linalg.norm(d)), 0.53)
            hand = shoulder + unit(d) * reach
            out_ = unit(v(0.55 * side, -0.9, -0.25))
            out_ = unit(out_ - unit(d) * float(out_ @ unit(d)))
            elbow = (shoulder + hand) / 2 + out_ * float(np.sqrt(max(0.28**2 - (reach / 2) ** 2, 0.0004)))
            sleeve = self.shirt if self.sleeve else self.skin
            out += [capsule(shoulder, elbow, 0.048 * w, self.shirt, "person"), capsule(elbow, hand, 0.035, sleeve, "person"),
                    ellipsoid(hand, v(0.04, 0.045, 0.03), self.skin, "hand")]  # fmt: skip
            f = unit(hand - elbow)
            out += [capsule(hand, hand + f * 0.055 + v(k * 0.017, 0, 0), 0.0095, self.skin, "hand") for k in (-1.5, -0.5, 0.5, 1.5)]
        if st.hands.startswith("phone") or st.hands == "wallet":
            at = (hands[0] + hands[1]) / 2 if st.hands == "phone_both" else hands[1 if self.phase[6] > 3.14 else 0]
            tilt = np.radians(20 + 12 * np.sin(0.7 * t + self.phase[5]))
            up, yaw = v(0, np.cos(tilt), np.sin(tilt) * (-0.4 if st.hands == "phone_up" else -1)), 0.35 * np.sin(0.5 * t + self.phase[4])
            x = unit(v(np.cos(yaw), 0, np.sin(yaw)))
            z = unit(np.cross(x, up))
            turn = np.stack([x, np.cross(z, x), z]).astype(np.float32)
            c = at + turn[1] * 0.065 + turn[2] * 0.028
            if st.hands == "wallet":
                out.append(box(c - turn[1] * 0.03, v(0.05, 0.042, 0.01), self.wallet, "wallet", turn))
            else:
                half = v(0.078, 0.038, 0.005) if st.hands == "phone_both" else v(0.038, 0.078, 0.005)
                out.append(box(c, half, self.phone, "phone", turn))
                out.append(box(c + turn[0] * (half[0] - 0.018) + turn[1] * (half[1] - 0.018) + turn[2] * 0.006, v(0.012, 0.012, 0.002),
                               Look(v(0.03, 0.03, 0.03), rough=0, shine=0.9), "phone", turn))  # fmt: skip
                out += [capsule(at + turn[0] * 0.038 * k + turn[1] * 0.02 * j, at + turn[0] * 0.022 * k + turn[1] * (0.02 * j + 0.01) + turn[2] * 0.045,
                                0.0095, self.skin, "hand") for k in (-1, 1) for j in (1, 2)]  # fmt: skip
        return out


class Rig:
    """One filming place: chairs, bars, belts, wall, camera. Stays the same for a whole day, as the filming rules say."""

    def __init__(self, seed: int, day: int = 0, width: int = 960, height: int = 540) -> None:
        rng = np.random.default_rng([seed, day, 78])  # the room and the camera: new every day
        self.gap = float(rng.uniform(0.44, 0.52))
        at = v(rng.uniform(-0.12, 0.12), rng.uniform(1.6, 1.85), rng.uniform(2.05, 2.35))
        self.cam = Camera(at, v(0, 0.76, 0), float(rng.uniform(60, 66)), width, height, float(rng.uniform(-1.2, 1.2)))
        self.floor = Look(colour(rng, 0.25, 0.6), "checks", colour(rng, 0.25, 0.6), 0.4, rough=0.1)
        self.wall = self._wall(rng, width, height)
        rng = np.random.default_rng([seed, 77])  # the mock seat itself: there is only one
        self.chair = Look(colour(rng, 0.1, 0.55), rough=0.08)
        self.bar = Look(v(*rng.choice([(0.1, 0.75, 0.95), (0.15, 0.15, 0.8), (0.72, 0.72, 0.74), (0.1, 0.1, 0.1)])), rough=0.02, shine=0.5)
        self.strap = Look(v(*([rng.uniform(0.03, 0.14)] * 3)) + v(rng.uniform(0, 0.12), 0, 0), rough=0.12)
        self.metal, self.button = Look(v(0.74, 0.76, 0.77), rough=0.02, shine=0.7), Look(v(0.1, 0.08, 0.85), rough=0.01, shine=0.3)
        self.housing = Look(v(*([rng.uniform(0.03, 0.2)] * 3)), rough=0.03, shine=0.3)

    def _wall(self, rng, w: int, h: int) -> V:
        out = np.ones((h, w, 3), np.float32) * colour(rng, 0.35, 0.75)
        for _ in range(int(rng.integers(5, 9))):  # posters
            x, y, a, b = int(rng.integers(-40, w)), int(rng.integers(-30, h // 2)), int(rng.integers(60, 190)), int(rng.integers(60, 170))
            cv2.rectangle(out, (x, y), (x + a, y + b), colour(rng).tolist(), -1)
            for k in range(4):
                cv2.line(out, (x + 8, y + 14 + 14 * k), (x + int(a * rng.uniform(0.4, 0.9)), y + 14 + 14 * k), colour(rng).tolist(), 4)
        size = int(rng.integers(24, 60))  # a patterned blanket
        a, b = colour(rng), colour(rng)
        for y in range(h // 4, h, size):
            for x in range(0, w, size):
                cv2.rectangle(out, (x, y), (x + size - 1, y + size - 1), (a if (x // size + y // size) % 2 else b).tolist(), -1)
        out *= 1 + 0.05 * rng.normal(size=(h, w, 1)).astype(np.float32)
        return cv2.GaussianBlur(out, (0, 0), 1.3)

    def seats(self) -> dict[str, list[list[float]]]:
        """The seat map, drawn as a person would: around the chair and the upper body."""
        out = {}
        for name, cx in (("seat1", -self.gap), ("seat2", self.gap)):
            pts = [self.cam.project(v(cx + dx, y, z)) for dx in (-0.36, 0.36) for y, z in ((1.5, 0), (0.36, 0.45))]
            x0, x1 = max(1, min(p[0] for p in pts)), min(self.cam.w - 2, max(p[0] for p in pts))
            y0, y1 = max(1, min(p[1] for p in pts)), min(self.cam.h - 2, max(p[1] for p in pts))
            mid = self.cam.w / 2
            x0, x1 = (x0, min(x1, mid - 3)) if cx < 0 else (max(x0, mid + 3), x1)
            out[name] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        return out

    def bar_at(self, cx: float, st: State) -> V:
        a = np.radians(BAR_ANGLE[st.bar] if isinstance(st.bar, str) else st.bar)
        return v(cx, 0.93 + 0.56 * np.sin(a), -0.16 + 0.56 * np.cos(a))

    def _belt(self, cx: float, st: State, wide: float) -> list:
        out, seg = [], lambda p, q, look, name: box((p + q) / 2, v(np.linalg.norm(q - p) / 2 + 0.006, 0.023, 0.004), look, name, axes(q - p))
        if st.belt in ("on", "covered"):
            # Under a hoodie or jacket the strap at the hips is under it too: not a bit of it may show (docs/DATA_LABELING_GUIDE.md).
            a = np.linspace(np.radians(50), np.radians(130), 15) if st.belt == "covered" else np.linspace(np.radians(-8), np.radians(188), 15)
            r = 0.19 * wide if st.rider else 0.17
            pts = [v(cx + r * np.cos(k), 0.675 if st.rider else 0.52, -0.03 + (0.155 * wide if st.rider else 0.24) * np.sin(k)) for k in a]
            out += [seg(p, q, self.strap, "belt") for p, q in zip(pts, pts[1:], strict=False)]
            c = pts[7] + v(0.0, 0, 0.012)
            out += [box(c, v(0.036, 0.029, 0.012), self.housing, "buckle"), box(c + v(0.014, 0, 0.011), v(0.011, 0.018, 0.004), self.button, "buckle"),
                    box(c + v(-0.047, 0, 0), v(0.016, 0.022, 0.005), self.metal, "buckle")]  # fmt: skip
        else:
            for side in (-1, 1):
                top = v(cx + 0.2 * side * wide, 0.6, -0.02)
                mid, end = v(cx + 0.255 * side, 0.56, 0.16), v(cx + 0.235 * side, 0.5, 0.33)
                out += [seg(top, mid, self.strap, "belt"), seg(mid, end, self.strap, "belt")]
                f = unit(end - mid)
                if side < 0:
                    out.append(box(end + f * 0.03, v(0.03, 0.022, 0.004), self.metal, "buckle", axes(f)))
                else:
                    out += [box(end + f * 0.035, v(0.038, 0.03, 0.014), self.housing, "buckle", axes(f)),
                            box(end + f * 0.05 + v(0, 0.012, 0.008), v(0.012, 0.018, 0.008), self.button, "buckle", axes(f))]  # fmt: skip
        return out

    def room(self) -> list:
        """What never moves."""
        out = [box(v(0, -0.06, 0), v(4, 0.05, 3), self.floor, "floor")]
        for cx in (-self.gap, self.gap):
            out += [box(v(cx, 0.43, 0.08), v(0.27, 0.045, 0.26), self.chair, "chair"), box(v(cx, 0.82, -0.24), v(0.27, 0.42, 0.035), self.chair, "chair")]
            out += [capsule(v(cx + 0.23 * a, 0.4, z), v(cx + 0.24 * a, 0, z), 0.018, self.bar, "chair") for a in (-1, 1) for z in (-0.2, 0.3)]
        return out

    def shapes(self, people: list[Person], states: list[State], t: float) -> list:
        out = []
        for cx, who, st in zip((-self.gap, self.gap), people, states, strict=True):
            bar = self.bar_at(cx, st)
            out.append(capsule(bar - v(0.3, 0, 0), bar + v(0.3, 0, 0), 0.021, self.bar, "bar"))
            out += [capsule(v(cx + 0.3 * a, 0.93, -0.16), bar + v(0.3 * a, 0, 0), 0.015, self.bar, "bar_arm") for a in (-1, 1)]
            out += self._belt(cx, st, who.wide)
            if st.rider:
                out += who.shapes(cx, t, st, bar)
            if st.belt == "covered" and not st.lap_covered:  # a hoodie over the belt; the bar stays in view
                out += [ellipsoid(v(cx, 0.69, 0.07), v(0.23, 0.085, 0.13), who.jacket, "cover")]
            if st.lap_covered:
                out += [ellipsoid(v(cx, 0.66, 0.24), v(0.34, 0.13, 0.25), who.jacket, "cover"), ellipsoid(v(cx + 0.05, 0.72, 0.16), v(0.22, 0.1, 0.16), who.jacket, "cover")]
        return out


class Filming:
    """One setup: the same two people, clothes and light."""

    def __init__(self, rig: Rig, seed: int) -> None:
        self.rig, rng = rig, np.random.default_rng([seed, 5])
        self.people = [Person(rng), Person(rng)]
        bright = float(rng.uniform(0.8, 1.35))
        self.light = Light(v(rng.uniform(-0.8, 0.8), 1.0, rng.uniform(0.5, 1.2)), 0.72 * bright, 0.5 * bright, float(rng.uniform(-1, 1)))
        wall = rig.wall * (self.light.key * 0.6 + self.light.fill)
        h, w = wall.shape[:2]
        room = rig.room()
        self.room_names = [s.name for s in room]
        self.room = draw(room, rig.cam, self.light, (wall, np.full((h, w), np.inf, np.float32), np.zeros((h, w), np.int32)))
        self.noise, self.blur, self.rng = float(rng.uniform(1.5, 5)), float(rng.uniform(0.3, 0.8)), rng

    def picture(self, states: list[State], t: float) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """The picture, and for every pixel the number of the thing it shows: names[ids - 1]. 0 is the wall."""
        things = self.rig.shapes(self.people, states, t)
        layer = draw(things, self.rig.cam, self.light, self.room, len(self.room_names) + 1)
        img, ids, names = finish(layer, self.light), layer[2], self.room_names + [s.name for s in things]
        cv2.putText(img, "SIMULATION", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        img = cv2.GaussianBlur(img, (0, 0), self.blur).astype(np.float32)
        img += self.rng.normal(0, self.noise, img.shape[:2])[..., None] + self.rng.normal(0, self.noise * 0.5, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8), ids, names
