"""Procedural 2D renderer for synthetic restraint-state crops (OpenCV + numpy only).

    training/.venv/Scripts/python training/synth/restraint_synth.py --n 20000 --seed 1 --out data/synth/restraint/r1
    ... --conditions '{"dark": 2.0, "otsr": 1.5}'   # hard-negative mining: up-weight conditions

Every crop is ONE seat as the pipeline would crop it (seat-region bounding box): a seat, optionally a
rider, optionally neighbours, and a restraint. Labels (training class order = the backend's 5-score
contract in backend/app/vision/restraint.py):

    0 OPEN               restraint raised >= 75 deg from its closed pose
    1 PARTIAL            raised 15-60 deg (visible gap between restraint and rider / seat)
    2 CLOSED             fully down, latch / lock indicator NOT visible (= CLOSED_UNVERIFIED)
    3 LOCKED             fully down AND a lit / engaged latch indicator is visible
    4 NOT_VISIBLE        no restraint in the crop, or the restraint is mostly hidden (-> UNKNOWN)

Restraint types: lap bar (stem + pad / T-bar) and over-the-shoulder (OTSR) harness, each in a side
(profile) view and a front view; perspective warps then produce three-quarter views. Domain
randomisation: seat / bar colours and materials (flat, gradient, glossy, textured), rider body
shape, clothing, skin tones, hair, arm pose (on bar, raised, lap, holding phone, at side),
camera angle (perspective warp, rotation, crop jitter), lighting (gradients, gamma, colour cast,
cast shadows, glare), motion blur, defocus, resolution loss, sensor noise, JPEG artefacts,
occlusion by neighbours / operator arms, and procedural backgrounds. Photo backgrounds and textures
(bg_patches.py) are off by default and never come from a clip we test on, unless "allow_eval_bg" is set.

Deterministic: crop i of a run with seed s is rendered from np.random.default_rng([s, i]) and does
not depend on worker count. Labels and render parameters go to <out>/labels.jsonl, written last; <out> must
be a new or empty folder.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synth_io as IO  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BG_DIR = REPO / "data" / "synth" / "bg"

CLASSES = ("OPEN", "PARTIAL", "CLOSED", "LOCKED", "NOT_VISIBLE")
W = 320  # scene canvas (px); the crop window is cut from it and resized to --size
OUT_SIZE = 160

# Default sampling weights of the conditions (hard-negative mining multiplies these).
DEFAULT_COND = {
    "dark": 1.0, "glare": 1.0, "blur": 1.0, "lowres": 1.0, "occluded": 1.0, "otsr": 1.0, "lapbar": 1.0,
    "front": 1.0, "side": 1.0, "empty": 1.0, "hands_on_bar": 1.0, "phone": 1.0,
    "partial": 1.0, "open": 1.0, "closed": 1.0, "locked": 1.0, "not_visible": 1.0,
    "real_texture": 0.0,  # probability that a part gets a real-photo luminance texture (round 3+)
    "real_crop_bg": 0.0,  # probability of a real TRAIN no-restraint crop as background (round 4+)
    "real_bg": 0.0,  # photo backgrounds. Was 1.0 up to r4, with patches of clips that are also in the test split
    "bg_dir": None,  # folder made by bg_patches.py (default: BG_DIR)
    "allow_eval_bg": False,  # accept patches of test clips: only to rebuild the old sets
}  # fmt: skip

SKIN = [(60, 85, 125), (75, 110, 160), (95, 135, 190), (120, 160, 215), (140, 180, 230), (45, 60, 90), (35, 48, 70)]
HAIR = [(20, 20, 25), (30, 40, 60), (40, 70, 110), (90, 140, 190), (160, 160, 160), (15, 15, 15), (60, 50, 140)]

_BG_CACHE: dict[tuple[str, bool], tuple[list[tuple[str, np.ndarray]], dict]] = {}
_YY, _XX = np.mgrid[0:W, 0:W].astype(np.float32) / W


def _bg_patches(cond: dict) -> tuple[list[tuple[str, np.ndarray]], dict]:
    """(patches, description) for these conditions; read only when they are needed, and an error if missing."""
    folder = REPO / cond["bg_dir"] if cond.get("bg_dir") else BG_DIR
    key = (str(folder), bool(cond.get("allow_eval_bg", False)))
    if key not in _BG_CACHE:
        _BG_CACHE[key] = IO.load_patches(folder, key[1])
    return _BG_CACHE[key]


# --------------------------------------------------------------------------- drawing helpers


def rand_color(rng: np.random.Generator, sat: float | None = None, val: tuple[float, float] = (40, 230)) -> np.ndarray:
    h = rng.uniform(0, 180)
    s = 255 * rng.beta(1.3, 2.2) if sat is None else sat
    v = rng.uniform(*val)
    hsv = np.uint8([[[h, s, v]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


def material(rng: np.random.Generator, color: np.ndarray, mask: np.ndarray, xx: np.ndarray, yy: np.ndarray,
             tex_p: float = 0.0, pats: list | None = None, used: list | None = None) -> np.ndarray:
    """Per-pixel colour field for a part: gradient + optional texture + optional specular band. With probability
    ``tex_p`` the texture comes from a photo patch, whose name is added to ``used``."""
    ang = rng.uniform(0, 2 * np.pi)
    g = xx * math.cos(ang) + yy * math.sin(ang)
    sel = mask > 0
    g = g - g[sel].mean() if sel.any() else g
    field = color[None, None, :] * (1.0 + rng.uniform(0.2, 1.4) * g[..., None])
    style = rng.random()
    h, w = mask.shape
    if tex_p > 0 and rng.random() < tex_p:
        # photo texture: luminance detail of a real patch, tinted to the part colour
        name, pt = pats[int(rng.integers(len(pats)))]
        used.append(name)
        pt = cv2.resize(pt, (max(w, 8) * 2, max(h, 8) * 2)) if min(pt.shape[:2]) < 2 * max(h, w) else pt
        y0, x0 = int(rng.integers(0, pt.shape[0] - h + 1)), int(rng.integers(0, pt.shape[1] - w + 1))
        lum = pt[y0 : y0 + h, x0 : x0 + w].astype(np.float32).mean(2)
        lum = lum / max(float(lum.mean()), 1.0)
        return field * (1 + rng.uniform(0.3, 0.9) * (lum[..., None] - 1))
    if style < 0.25:  # fabric / foam texture
        n = rng.normal(0, rng.uniform(4, 16), (max(2, h // 4), max(2, w // 4))).astype(np.float32)
        field += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    elif style < 0.5:  # glossy plastic / metal: specular streak
        ang2 = rng.uniform(0, np.pi)
        d = xx * math.cos(ang2) + yy * math.sin(ang2)
        if sel.any():
            c = rng.uniform(d[sel].min(), d[sel].max())
            field += (rng.uniform(30, 110) * np.exp(-(((d - c) / rng.uniform(0.01, 0.04)) ** 2)))[..., None]
    elif style < 0.6:  # stripes (upholstery)
        f = rng.uniform(20, 60)
        field *= (1 + 0.15 * np.sign(np.sin(f * (xx * math.cos(ang) - yy * math.sin(ang)))))[..., None]
    return field


class Canvas:
    """Scene canvas. ``register`` marks pixels of a tracked part (restraint, indicator); every later
    ``paint`` occludes tracked parts, so visibility of the label-deciding parts is measured, not assumed."""

    def __init__(self, img: np.ndarray, rng: np.random.Generator, cond: dict | None = None) -> None:
        self.img = img.astype(np.float32)
        self.tex_p = float((cond or {}).get("real_texture", 0.0))
        self.tex_pats = _bg_patches(cond)[0] if self.tex_p > 0 else None
        self.tex_used: list[str] = []
        self.rng = rng
        self.vis: dict[str, np.ndarray] = {}
        self.full: dict[str, np.ndarray] = {}

    def register(self, name: str, mask: np.ndarray) -> None:
        m = mask.astype(np.float32) / 255.0
        self.vis[name] = np.maximum(self.vis.get(name, np.zeros((W, W), np.float32)), m)
        self.full[name] = np.maximum(self.full.get(name, np.zeros((W, W), np.float32)), m)

    def visible_frac(self, name: str) -> float | None:
        if name not in self.full or self.full[name].sum() < 1:
            return None
        return float(self.vis[name].sum() / self.full[name].sum())

    def paint(self, mask: np.ndarray, color: np.ndarray, outline: bool = True, occlude: bool = True) -> None:
        x, y, w, h = cv2.boundingRect(mask)
        if w == 0 or h == 0:
            return
        x0, y0, x1, y1 = max(0, x - 2), max(0, y - 2), min(W, x + w + 2), min(W, y + h + 2)
        ms = mask[y0:y1, x0:x1]
        a = cv2.GaussianBlur(ms.astype(np.float32) / 255.0, (3, 3), 0)
        field = material(self.rng, color, ms, _XX[y0:y1, x0:x1], _YY[y0:y1, x0:x1],
                         self.tex_p, self.tex_pats, self.tex_used)
        if outline and self.rng.random() < 0.6:
            edge = cv2.morphologyEx(ms, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32) / 255.0
            field = field * (1 - 0.5 * edge[..., None])
        sub = self.img[y0:y1, x0:x1]
        self.img[y0:y1, x0:x1] = sub * (1 - a[..., None]) + np.clip(field, 0, 255) * a[..., None]
        if occlude:
            for v in self.vis.values():
                v[y0:y1, x0:x1] *= 1 - a

    # primitives returning masks
    @staticmethod
    def m_poly(pts) -> np.ndarray:
        m = np.zeros((W, W), np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(pts) * 4).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
        return m

    @staticmethod
    def m_caps(pts, r: float) -> np.ndarray:
        m = np.zeros((W, W), np.uint8)
        pts = np.asarray(pts, np.float64)
        for a, b in zip(pts[:-1], pts[1:], strict=False):
            cv2.line(m, tuple(np.round(a * 4).astype(int)), tuple(np.round(b * 4).astype(int)), 255,
                     max(1, int(round(2 * r))), cv2.LINE_AA, shift=2)
        for p in pts:
            cv2.circle(m, tuple(np.round(p * 4).astype(int)), max(1, int(round(r * 4))), 255, -1, cv2.LINE_AA, shift=2)
        return m

    @staticmethod
    def m_ellipse(c, axes, ang: float = 0.0) -> np.ndarray:
        m = np.zeros((W, W), np.uint8)
        cv2.ellipse(m, (int(round(c[0])), int(round(c[1]))), (max(1, int(axes[0])), max(1, int(axes[1]))),
                    ang, 0, 360, 255, -1, cv2.LINE_AA)
        return m


def rot(p, c, deg: float) -> np.ndarray:
    """Rotate points p about c by deg (screen coords, y down: positive = clockwise on screen)."""
    t = math.radians(deg)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return (np.asarray(p, np.float64) - c) @ R.T + c


def ik(sh, hand, l1: float, l2: float, bend: float) -> np.ndarray:
    """Elbow position for a 2-link arm (bend = +1 / -1 picks the solution)."""
    sh, hand = np.asarray(sh, float), np.asarray(hand, float)
    d = hand - sh
    L = float(np.linalg.norm(d)) + 1e-6
    if L >= l1 + l2:
        return sh + d / L * l1
    a = (l1**2 - l2**2 + L**2) / (2 * L)
    h = math.sqrt(max(l1**2 - a**2, 0.0))
    mid = sh + d * a / L
    perp = np.array([-d[1], d[0]]) / L
    return mid + bend * h * perp


# --------------------------------------------------------------------------- background


_REALBG_CACHE: list[tuple[str, str]] | None = None


def _real_train_negatives() -> list[tuple[str, str]]:
    """(path, sha256) of REAL TRAIN-split restraint crops labelled no_restraint_visible (never val/test), used
    as photo backgrounds behind rendered seats (round 4+): breaks the "photo => never a hazard"
    shortcut without any label conflict (those crops contain no restraint)."""
    global _REALBG_CACHE
    if _REALBG_CACHE is None:
        man = REPO / "training" / "data" / "restraint_manifest.jsonl"
        # read as the trainers read it: only a line break ends a record, and an "excluded" key counts whatever its value
        recs = [json.loads(x) for x in man.read_text(encoding="utf-8").split("\n") if x.strip()] if man.is_file() else []
        sel = [r for r in recs if r.get("split") == "train" and r.get("label") == "no_restraint_visible" and "excluded" not in r]
        for r in sel:  # judged as text: data/train may itself be a link
            parts = str(r["path"]).split("/")
            if parts[:2] != ["data", "train"] or len(parts) < 3 or not r.get("sha256"):
                raise IO.SynthError(f"restraint manifest: path outside data/train, or no sha256: {r['path']!r}")
            for part in parts:
                IO.plain_name(part)
        if not sel:
            raise IO.SynthError("real_crop_bg is on, but the restraint manifest lists no usable train crops")
        _REALBG_CACHE = sorted((r["path"], r["sha256"]) for r in sel)
    return _REALBG_CACHE


def background(rng: np.random.Generator, cond: dict, meta: dict) -> np.ndarray:
    """The scene background; what it was made from is recorded in ``meta``. The random draws do not depend on
    which files exist: missing pictures are an error, never a silent switch to another image."""
    if cond.get("real_crop_bg", 0.0) > 0 and rng.random() < cond["real_crop_bg"]:
        negs = _real_train_negatives()
        path, sha = negs[int(rng.integers(len(negs)))]
        im = IO.read_image(REPO / path, sha)
        meta.update(bg="real_train_negative", bg_source=path)
        return cv2.resize(im, (W, W), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    if rng.random() < 0.55 * cond["real_bg"] / (0.55 * cond["real_bg"] + 0.45):  # always draws, also at 0
        pats = _bg_patches(cond)[0]
        name, p = pats[int(rng.integers(len(pats)))]
        meta.update(bg="real", bg_source=name)
        img = cv2.resize(p, (W, W), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.5:
            img = img[:, ::-1]
        return np.ascontiguousarray(img).astype(np.float32)
    meta["bg"] = "procedural"
    kind = rng.integers(4)
    base = rand_color(rng, val=(30, 220))
    img = np.ones((W, W, 3), np.float32) * base
    if kind == 0:  # gradient + noise
        img *= (0.6 + 0.8 * (_YY if rng.random() < 0.5 else _XX))[..., None]
    elif kind == 1:  # structural stripes (railings, panels)
        f, ang = rng.uniform(4, 30), rng.uniform(0, np.pi)
        s = np.sin(f * 2 * np.pi * (_XX * math.cos(ang) + _YY * math.sin(ang)))
        img = img * (1 + 0.3 * (s > rng.uniform(-0.5, 0.8)))[..., None] - 30 * (s > 0.9)[..., None]
    elif kind == 2:  # blobs (foliage / crowd-ish bokeh)
        for _ in range(int(rng.integers(5, 25))):
            c = rand_color(rng)
            cv2.circle(img, (int(rng.integers(W)), int(rng.integers(W))), int(rng.integers(8, 60)), c.tolist(), -1)
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(1, 6))
    else:  # clouds
        n = rng.normal(0, 1, (8, 8)).astype(np.float32)
        img = img * (1 + 0.25 * cv2.resize(n, (W, W), interpolation=cv2.INTER_CUBIC))[..., None]
    img += rng.normal(0, rng.uniform(2, 10), img.shape).astype(np.float32)
    return np.clip(img, 0, 255)


# --------------------------------------------------------------------------- scene


def pick(rng: np.random.Generator, opts: dict[str, float]) -> str:
    k = list(opts)
    p = np.array([opts[x] for x in k], float)
    return k[int(rng.choice(len(k), p=p / p.sum()))]


def render(seed: int, idx: int, cond: dict) -> tuple[np.ndarray, dict]:
    cond = IO.check_conditions(cond, DEFAULT_COND)
    rng = np.random.default_rng([seed, idx])
    meta: dict = {"seed": seed, "idx": idx}
    label = pick(rng, {"OPEN": 1.0 * cond["open"], "PARTIAL": 1.0 * cond["partial"], "CLOSED": 1.0 * cond["closed"],
                       "LOCKED": 1.0 * cond["locked"], "NOT_VISIBLE": 0.8 * cond["not_visible"]})
    nv_mode = None
    if label == "NOT_VISIBLE":
        nv_mode = pick(rng, {"no_restraint": 1.0, "background": 0.3, "standing": 0.6, "occluded": 0.8 * cond["occluded"], "dark": 0.35 * cond["dark"]})
    rtype = pick(rng, {"lapbar": cond["lapbar"], "otsr": cond["otsr"]})
    view = pick(rng, {"side": cond["side"], "front": cond["front"]})
    p_empty = 0.25 * cond["empty"] / (0.25 * cond["empty"] + 0.75)
    rider = rng.random() >= p_empty
    meta.update(label=label, nv_mode=nv_mode, restraint=rtype, view=view, rider=bool(rider))

    cv = Canvas(background(rng, cond, meta), rng, cond)

    if nv_mode == "background":
        meta["restraint"] = "none"
        return finish(cv, rng, meta, cond, None)
    if nv_mode == "standing":  # operator / guest on the platform: a person, no seat, no restraint
        meta["restraint"] = "none"
        return finish(cv, rng, meta, cond, draw_standing(cv, rng))

    s = rng.uniform(0.85, 1.15)  # body / seat scale
    cx = W * rng.uniform(0.45, 0.55)
    seat_col = rand_color(rng, val=(25, 220))
    bar_col = rand_color(rng, val=(15, 200)) if rng.random() < 0.6 else np.float32([25, 25, 28]) * rng.uniform(0.6, 2.5)
    pad_col = np.float32([30, 30, 32]) * rng.uniform(0.6, 2.0) if rng.random() < 0.6 else rand_color(rng, val=(30, 200))
    skin = np.float32(SKIN[int(rng.integers(len(SKIN)))]) * rng.uniform(0.85, 1.15)
    shirt = rand_color(rng)
    pants = rand_color(rng, val=(20, 160))
    hair = np.float32(HAIR[int(rng.integers(len(HAIR)))])
    build = rng.uniform(0.8, 1.3)  # rider girth
    arm_pose = pick(rng, {"on_bar": 1.2 * cond["hands_on_bar"], "lap": 1.0, "raised": 0.5, "phone": 0.5 * cond["phone"], "side": 0.7})
    meta.update(arm_pose=arm_pose if rider else None, scale=round(s, 3), build=round(build, 3))

    # restraint angle offset from closed pose
    if label == "OPEN":
        delta = rng.uniform(75, 115)
    elif label == "PARTIAL":
        delta = rng.uniform(15, 60)
    else:
        delta = rng.uniform(0, 3)
    meta["delta_deg"] = round(float(delta), 1)
    has_restraint = nv_mode != "no_restraint"
    if not has_restraint:
        meta["restraint"] = "none"
    show_indicator = label == "LOCKED"

    # neighbours behind (adjacent seats / riders) for context
    for side in (-1, 1):
        if rng.random() < 0.5:
            nx = cx + side * W * rng.uniform(0.42, 0.6)
            nb = Canvas.m_poly([(nx - 0.2 * W * s, 0.2 * W), (nx + 0.2 * W * s, 0.2 * W), (nx + 0.2 * W * s, 0.8 * W), (nx - 0.2 * W * s, 0.8 * W)])
            cv.paint(nb, seat_col * rng.uniform(0.8, 1.1))
            if rng.random() < 0.6:
                cv.paint(Canvas.m_ellipse((nx, 0.27 * W), (0.06 * W * s, 0.07 * W * s)), np.float32(SKIN[int(rng.integers(len(SKIN)))]))
                cv.paint(Canvas.m_poly([(nx - 0.16 * W, 0.34 * W), (nx + 0.16 * W, 0.34 * W), (nx + 0.13 * W, 0.62 * W), (nx - 0.13 * W, 0.62 * W)]), rand_color(rng))

    if view == "side":
        geo = draw_side(cv, rng, s, cx, seat_col, bar_col, pad_col, skin, shirt, pants, hair, build, rider, arm_pose,
                        rtype if has_restraint else None, delta, show_indicator, label)
    else:
        geo = draw_front(cv, rng, s, cx, seat_col, bar_col, pad_col, skin, shirt, pants, hair, build, rider, arm_pose,
                         rtype if has_restraint else None, delta, show_indicator, label)

    # front occluders: neighbour arm / head / operator, partially over the scene
    if nv_mode == "occluded" and "restraint" in cv.full:
        ys, xs = np.nonzero(cv.full["restraint"] > 0.5)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        m = Canvas.m_ellipse(((x0 + x1) / 2 + rng.uniform(-5, 5), (y0 + y1) / 2 + rng.uniform(-5, 5)),
                             ((x1 - x0) / 2 + rng.uniform(10, 35), (y1 - y0) / 2 + rng.uniform(10, 35)), rng.uniform(-20, 20))
        cv.paint(m, rand_color(rng) if rng.random() < 0.7 else skin)
    elif rng.random() < 0.35 * cond["occluded"]:
        side = rng.choice([-1, 1])
        ox = cx + side * W * rng.uniform(0.25, 0.42)
        kind = rng.integers(3)
        if kind == 0:  # neighbour head + shoulder
            cv.paint(Canvas.m_ellipse((ox, W * rng.uniform(0.2, 0.5)), (0.07 * W, 0.08 * W)), np.float32(SKIN[int(rng.integers(len(SKIN)))]))
            cv.paint(Canvas.m_ellipse((ox, W * rng.uniform(0.55, 0.8)), (0.14 * W, 0.2 * W)), rand_color(rng))
        elif kind == 1:  # arm across
            y = W * rng.uniform(0.3, 0.8)
            cv.paint(Canvas.m_caps([(ox + side * W * 0.3, y), (cx + side * W * rng.uniform(0.0, 0.2), y + rng.uniform(-30, 30))], W * 0.03), skin if rng.random() < 0.5 else rand_color(rng))
        else:  # operator torso from the edge
            cv.paint(Canvas.m_ellipse((ox + side * W * 0.15, W * 0.6), (0.18 * W, 0.45 * W)), rand_color(rng))
    if nv_mode == "dark":
        meta["force_dark"] = True
    meta["has_restraint"] = has_restraint
    return finish(cv, rng, meta, cond, geo)


def draw_standing(cv: Canvas, rng) -> dict:
    s = rng.uniform(0.9, 1.2)
    cx = W * rng.uniform(0.4, 0.6)
    top = W * rng.uniform(0.05, 0.15)
    skin = np.float32(SKIN[int(rng.integers(len(SKIN)))]) * rng.uniform(0.85, 1.15)
    shirt, pants = rand_color(rng), rand_color(rng, val=(20, 170))
    build = rng.uniform(0.8, 1.3)
    head = np.array([cx, top + 0.06 * W * s])
    sh_y, hip_y, foot_y = top + 0.15 * W * s, top + 0.45 * W * s, top + 0.85 * W * s
    shw = 0.13 * W * s * build
    for side in (-1, 1):
        cv.paint(Canvas.m_caps([(cx + side * 0.05 * W, hip_y), (cx + side * 0.06 * W + rng.uniform(-8, 8), foot_y)], 0.04 * W * s * build), pants)
    cv.paint(Canvas.m_poly([(cx - shw, sh_y), (cx + shw, sh_y), (cx + shw * 0.85, hip_y + 0.02 * W), (cx - shw * 0.85, hip_y + 0.02 * W)]), shirt)
    cv.paint(Canvas.m_ellipse(head, (0.05 * W * s, 0.06 * W * s)), skin)
    cv.paint(Canvas.m_ellipse(head + np.array([0, -0.025 * W * s]), (0.052 * W * s, 0.038 * W * s)), np.float32(HAIR[int(rng.integers(len(HAIR)))]))
    for side in (-1, 1):
        sh = np.array([cx + side * shw, sh_y + 0.01 * W])
        hand = sh + np.array([side * rng.uniform(0.0, 0.12) * W, rng.uniform(-0.25, 0.27) * W])
        el = ik(sh, hand, 0.13 * W * s, 0.13 * W * s, -side)
        cv.paint(Canvas.m_caps([sh, el], 0.028 * W * s * build), shirt * 0.95)
        cv.paint(Canvas.m_caps([el, hand], 0.024 * W * s), skin)
    return {"person_box": (cx - shw * 1.4, top, cx + shw * 1.4, foot_y + 0.03 * W)}


def draw_indicator(cv: Canvas, rng, x: float, y: float, r: float, on: bool) -> tuple[float, float, float]:
    house = Canvas.m_poly([(x - 2.2 * r, y - 1.8 * r), (x + 2.2 * r, y - 1.8 * r), (x + 2.2 * r, y + 1.8 * r), (x - 2.2 * r, y + 1.8 * r)])
    cv.paint(house, np.float32([40, 40, 40]) * rng.uniform(0.5, 2.0), outline=False)
    if on:
        col = [np.float32([60, 230, 60]), np.float32([40, 220, 240]), np.float32([240, 240, 240]), np.float32([255, 160, 40])][int(rng.integers(4))]
        glow = Canvas.m_ellipse((x, y), (r * 1.8, r * 1.8))
        cv.img = cv.img * (1 - 0.35 * (glow[..., None] / 255.0)) + 0.35 * (glow[..., None] / 255.0) * col
        lamp = Canvas.m_ellipse((x, y), (r, r))
        cv.paint(lamp, col, outline=False)
        cv.register("indicator", lamp)
    else:
        col = [np.float32([30, 30, 160]), np.float32([60, 60, 60])][int(rng.integers(2))]
        cv.paint(Canvas.m_ellipse((x, y), (r, r)), col, outline=False)
    return x, y, r


def draw_side(cv, rng, s, cx, seat_col, bar_col, pad_col, skin, shirt, pants, hair, build, rider, arm_pose, rtype, delta,
              show_indicator, label) -> dict:
    geo: dict = {}
    hip = np.array([cx - 0.06 * W * s, W * rng.uniform(0.58, 0.66)])
    recline = rng.uniform(4, 24)
    up = np.array([math.sin(math.radians(-recline)), -math.cos(math.radians(recline))])  # toward head (back leans left)
    # car body / floor
    floor_y = hip[1] + 0.12 * W * s
    car_col = rand_color(rng, val=(30, 220))
    # seat back + headrest
    back_bot = hip + np.array([-0.05 * W * s, 0.03 * W * s])
    back_top = back_bot + up * 0.46 * W * s
    sb = Canvas.m_caps([back_bot, back_top], 0.05 * W * s)
    cv.paint(sb, seat_col)
    if rng.random() < 0.6:
        cv.paint(Canvas.m_caps([back_top + up * 0.02 * W, back_top + up * 0.09 * W * s], 0.045 * W * s), seat_col * rng.uniform(0.7, 1.2))
    pan = Canvas.m_caps([hip + np.array([-0.05 * W * s, 0.035 * W * s]), hip + np.array([0.24 * W * s, 0.03 * W * s])], 0.035 * W * s)
    cv.paint(pan, seat_col * rng.uniform(0.8, 1.1))
    # rider
    knee = hip + np.array([0.24 * W * s, rng.uniform(-0.03, 0.01) * W])
    foot = knee + np.array([rng.uniform(-0.02, 0.06) * W, 0.2 * W * s])
    shoulder = hip + up * 0.26 * W * s + np.array([0.02 * W, 0])
    head = shoulder + up * 0.1 * W * s + np.array([0.025 * W, 0])
    geo["person_box"] = (min(hip[0], head[0]) - 0.08 * W * s, head[1] - 0.07 * W * s,
                         max(foot[0], knee[0]) + 0.08 * W * s, foot[1] + 0.03 * W)
    if rider:
        cv.paint(Canvas.m_caps([hip, knee], 0.05 * W * s * build), pants)
        cv.paint(Canvas.m_caps([knee, foot], 0.04 * W * s * build), pants * rng.uniform(0.8, 1.1))
        cv.paint(Canvas.m_caps([foot, foot + np.array([0.06 * W * s, 0])], 0.022 * W * s), rand_color(rng, val=(20, 200)))
        cv.paint(Canvas.m_caps([hip + up * 0.03 * W, shoulder], 0.06 * W * s * build), shirt)
        cv.paint(Canvas.m_caps([shoulder, head], 0.022 * W * s), skin)
        cv.paint(Canvas.m_ellipse(head, (0.05 * W * s, 0.058 * W * s)), skin)
        cv.paint(Canvas.m_ellipse(head + np.array([-0.012 * W, -0.018 * W]) * s, (0.05 * W * s, 0.045 * W * s)), hair)
    # restraint geometry
    lap_top = hip + np.array([0.12 * W * s, -0.055 * W * s * build if rider else -0.02 * W * s])
    if rtype == "lapbar":
        pivot = hip + np.array([0.33 * W * s, 0.11 * W * s])
        vec = lap_top - pivot
        L = float(np.linalg.norm(vec))
        base_ang = math.degrees(math.atan2(vec[1], vec[0]))
        ang = base_ang + delta  # raising swings the bar clockwise on screen (up and away from the rider)
        tip = pivot + L * np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
        geo["restraint_pts"] = [pivot.tolist(), tip.tolist()]
        geo["grip"] = tip
    elif rtype == "otsr":
        pivot = back_top + up * 0.04 * W * s + np.array([0.03 * W, 0])
        sh_pad = shoulder + np.array([0.05 * W * s, -0.045 * W * s])
        chest = shoulder + np.array([0.09 * W * s * build, 0.08 * W * s])
        lap = lap_top + np.array([0.0, -0.01 * W])
        pts = np.array([pivot, sh_pad, chest, lap])
        pts = rot(pts, pivot, -delta)  # raising swings the harness forward-up (counter-clockwise on screen)
        geo["restraint_pts"] = pts.tolist()
        geo["grip"] = pts[2]
    # arms (far arm behind body first)
    if rider:
        grip = geo.get("grip", lap_top + np.array([0.05 * W, 0]))
        hands = {
            "on_bar": grip + rng.uniform(-6, 6, 2),
            "lap": knee * 0.55 + hip * 0.45 + np.array([0, -0.05 * W]),
            "raised": head + np.array([rng.uniform(-0.02, 0.1) * W, -0.18 * W * s]),
            "phone": shoulder + np.array([0.15 * W * s, 0.07 * W * s]),
            "side": hip + np.array([0.02 * W, -0.02 * W]),
        }
        hand = hands[arm_pose]
        l1, l2 = 0.14 * W * s, 0.14 * W * s
        elbow = ik(shoulder, hand, l1, l2, bend=1.0 if arm_pose != "raised" else -1.0)
    # restraint drawn after the body, arms after (hands on bar cover it)
    if rtype == "lapbar":
        pivot, tip = np.array(geo["restraint_pts"][0]), np.array(geo["restraint_pts"][1])
        stem_r = rng.uniform(0.014, 0.028) * W * s
        m = Canvas.m_caps([pivot, tip], stem_r)
        cv.paint(m, bar_col, occlude=False)
        d = (tip - pivot) / (np.linalg.norm(tip - pivot) + 1e-6)
        padm = Canvas.m_caps([tip - d * 0.06 * W * s, tip + d * 0.01 * W], rng.uniform(0.025, 0.04) * W * s)
        cv.paint(padm, pad_col, occlude=False)
        cv.register("restraint", np.maximum(m, padm))
        ind_xy = pivot + np.array([-0.05 * W * s, -0.02 * W])
    elif rtype == "otsr":
        pts = np.array(geo["restraint_pts"])
        m = Canvas.m_caps(pts, rng.uniform(0.028, 0.045) * W * s)
        cv.paint(m, pad_col, occlude=False)
        frame_m = Canvas.m_caps(pts[:2], 0.02 * W * s)
        cv.paint(frame_m, bar_col, occlude=False)
        cv.register("restraint", np.maximum(m, frame_m))
        ind_xy = hip + np.array([0.02 * W * s, 0.07 * W * s])
    # car side wall (sometimes hides hips / pivot), indicator on it
    if rng.random() < 0.45:
        top = hip[1] + rng.uniform(0.0, 0.07) * W
        wall = Canvas.m_poly([(0, top), (W, top + rng.uniform(-10, 10)), (W, W), (0, W)])
        cv.paint(wall, car_col)
    else:
        cv.paint(Canvas.m_poly([(0, floor_y), (W, floor_y), (W, W), (0, W)]), car_col * 0.8)
    if rtype is not None:
        if show_indicator or rng.random() < 0.4:
            geo["indicator"] = draw_indicator(cv, rng, ind_xy[0], ind_xy[1], rng.uniform(3, 6) * s, show_indicator)
    if rider:
        cv.paint(Canvas.m_caps([shoulder, elbow], 0.03 * W * s * build), shirt * rng.uniform(0.85, 1.05))
        cv.paint(Canvas.m_caps([elbow, hand], 0.026 * W * s), skin if rng.random() < 0.6 else shirt)
        cv.paint(Canvas.m_ellipse(hand, (0.024 * W * s, 0.02 * W * s)), skin)
        if arm_pose == "phone":
            ph = Canvas.m_poly(rot([(hand[0] - 5, hand[1] - 12), (hand[0] + 5, hand[1] - 12), (hand[0] + 5, hand[1] + 6), (hand[0] - 5, hand[1] + 6)], hand, rng.uniform(-40, 40)))
            cv.paint(ph, np.float32([20, 20, 20]) * rng.uniform(0.5, 4))
    return geo


def draw_front(cv, rng, s, cx, seat_col, bar_col, pad_col, skin, shirt, pants, hair, build, rider, arm_pose, rtype, delta,
               show_indicator, label) -> dict:
    geo: dict = {}
    top = W * rng.uniform(0.14, 0.22)
    hw = 0.21 * W * s
    car_col = rand_color(rng, val=(30, 220))
    # seat back + headrest + wings
    cv.paint(Canvas.m_poly([(cx - hw, top + 0.08 * W), (cx + hw, top + 0.08 * W), (cx + hw * 1.05, top + 0.5 * W * s), (cx - hw * 1.05, top + 0.5 * W * s)]), seat_col)
    if rng.random() < 0.6:
        cv.paint(Canvas.m_ellipse((cx, top + 0.06 * W), (hw * 0.55, 0.06 * W * s)), seat_col * rng.uniform(0.7, 1.2))
    lap_y = top + 0.45 * W * s
    waist = lap_y - 0.03 * W * s
    sh_y = top + 0.19 * W * s
    shw = 0.16 * W * s * build
    head = np.array([cx + rng.uniform(-5, 5), sh_y - 0.09 * W * s])
    geo["person_box"] = (cx - shw * 1.3, head[1] - 0.07 * W * s, cx + shw * 1.3, lap_y + 0.3 * W * s)
    if rider:
        # thighs toward camera (foreshortened), shins
        for side in (-1, 1):
            kx = cx + side * 0.075 * W * s * build
            cv.paint(Canvas.m_poly([(cx + side * 0.01 * W, waist), (cx + side * 0.13 * W * s * build, waist), (kx + side * 0.06 * W * s, lap_y + 0.13 * W * s), (kx - side * 0.05 * W * s, lap_y + 0.13 * W * s)]), pants)
            cv.paint(Canvas.m_caps([(kx, lap_y + 0.13 * W * s), (kx + side * 0.01 * W, lap_y + 0.3 * W * s)], 0.04 * W * s * build), pants * 0.9)
        cv.paint(Canvas.m_poly([(cx - shw, sh_y), (cx + shw, sh_y), (cx + 0.12 * W * s * build, waist + 0.02 * W), (cx - 0.12 * W * s * build, waist + 0.02 * W)]), shirt)
        cv.paint(Canvas.m_caps([(cx, sh_y), head], 0.025 * W * s), skin)
        cv.paint(Canvas.m_ellipse(head, (0.052 * W * s, 0.062 * W * s)), skin)
        cv.paint(Canvas.m_ellipse(head + np.array([0, -0.025 * W * s]), (0.055 * W * s, 0.04 * W * s)), hair)
    else:
        cv.paint(Canvas.m_poly([(cx - hw, lap_y - 0.02 * W), (cx + hw, lap_y - 0.02 * W), (cx + hw * 1.1, lap_y + 0.08 * W), (cx - hw * 1.1, lap_y + 0.08 * W)]), seat_col * 0.85)
    frac = delta / 90.0
    lap_surface = lap_y - (0.02 * W * s * build if rider else -0.01 * W)
    if rtype == "lapbar":
        bw = hw * rng.uniform(0.75, 1.05)
        rise = frac * rng.uniform(0.28, 0.36) * W * s  # raised bar projects higher (in front of chest / face)
        by = lap_surface - rise
        bar_r = rng.uniform(0.022, 0.035) * W * s * (1 + 0.25 * frac)
        stem_bot = (cx, min(W - 1, lap_y + 0.32 * W * s))
        geo["restraint_pts"] = [[cx - bw, by], [cx + bw, by], list(stem_bot)]
        geo["grip"] = np.array([cx + rng.choice([-1, 1]) * bw * 0.6, by])
    elif rtype == "otsr":
        rise = frac * rng.uniform(0.3, 0.42) * W * s
        squash = 1 - 0.35 * frac
        pw = shw * rng.uniform(0.75, 0.95)
        y_top = top - 0.02 * W - rise * 0.6
        y_lap = lap_surface - rise
        geo["restraint_pts"] = [[cx - pw, y_top], [cx + pw, y_top], [cx, y_lap]]
        geo["otsr"] = (pw, y_top, y_lap, squash)
        geo["grip"] = np.array([cx + rng.choice([-1, 1]) * pw * 0.8, (sh_y + 0.08 * W) - rise])
    if rider:
        hands = {
            "on_bar": geo.get("grip", np.array([cx + 0.1 * W, lap_y])) + rng.uniform(-5, 5, 2),
            "lap": np.array([cx + rng.choice([-1, 1]) * 0.08 * W, lap_y + 0.04 * W]),
            "raised": np.array([cx + rng.choice([-1, 1]) * 0.22 * W, head[1] - 0.12 * W]),
            "phone": np.array([cx + rng.uniform(-0.05, 0.05) * W, sh_y + 0.12 * W]),
            "side": np.array([cx + rng.choice([-1, 1]) * 0.2 * W, lap_y]),
        }
    # restraint
    if rtype == "lapbar":
        (x0, by), (x1, _), stem_bot = geo["restraint_pts"]
        m_stem = Canvas.m_caps([(cx, by), stem_bot], bar_r * 0.8)
        cv.paint(m_stem, bar_col, occlude=False)
        m = Canvas.m_caps([(x0, by), (x1, by)], bar_r)
        cv.paint(m, pad_col, occlude=False)
        cv.register("restraint", np.maximum(m, m_stem))
        ind_xy = np.array([cx + bar_r * 3, (by + stem_bot[1]) / 2 + 0.05 * W])
    elif rtype == "otsr":
        pw, y_top, y_lap, squash = geo["otsr"]
        rr = rng.uniform(0.03, 0.045) * W * s
        mm = np.zeros((W, W), np.uint8)
        for side in (-1, 1):
            pts = [(cx + side * pw, y_top), (cx + side * pw * 1.02, y_top + (y_lap - y_top) * 0.45 * squash + (y_lap - y_top) * 0.2), (cx + side * pw * 0.35, y_lap)]
            mm = np.maximum(mm, Canvas.m_caps(pts, rr))
        mm = np.maximum(mm, Canvas.m_caps([(cx - pw * 0.4, y_lap), (cx + pw * 0.4, y_lap)], rr * 0.9))
        frame_m = Canvas.m_caps([(cx - pw, y_top), (cx + pw, y_top)], rr * 0.6)
        cv.paint(frame_m, bar_col, occlude=False)
        cv.paint(mm, pad_col, occlude=False)
        cv.register("restraint", np.maximum(mm, frame_m))
        ind_xy = np.array([cx, y_lap + rr * 1.8])
    # car front panel (sometimes up to the lap, hiding the stem)
    if rng.random() < 0.5:
        ptop = lap_y + rng.uniform(0.05, 0.2) * W
        cv.paint(Canvas.m_poly([(0, ptop), (W, ptop), (W, W), (0, W)]), car_col)
    if rtype is not None and (show_indicator or rng.random() < 0.4):
        geo["indicator"] = draw_indicator(cv, rng, ind_xy[0], ind_xy[1], rng.uniform(3, 6) * s, show_indicator)
    if rider:
        hand_main = hands[arm_pose]
        for side in (-1, 1):
            sh = np.array([cx + side * shw * 0.95, sh_y + 0.01 * W])
            if (hand_main[0] - cx) * side >= 0 or arm_pose in ("on_bar", "phone"):
                hand = hand_main if (hand_main[0] - cx) * side >= 0 else np.array([cx + side * abs(hand_main[0] - cx), hand_main[1]])
            else:
                hand = hands["lap"] * np.array([0, 1]) + np.array([cx + side * 0.08 * W, 0])
            elbow = ik(sh, hand, 0.14 * W * s, 0.14 * W * s, bend=-side)
            cv.paint(Canvas.m_caps([sh, elbow], 0.03 * W * s * build), shirt * 0.95)
            cv.paint(Canvas.m_caps([elbow, hand], 0.025 * W * s), skin if rng.random() < 0.6 else shirt)
            cv.paint(Canvas.m_ellipse(hand, (0.022 * W * s, 0.022 * W * s)), skin)
        if arm_pose == "phone":
            h = hand_main
            cv.paint(Canvas.m_poly(rot([(h[0] - 7, h[1] - 14), (h[0] + 7, h[1] - 14), (h[0] + 7, h[1] + 4), (h[0] - 7, h[1] + 4)], h, rng.uniform(-30, 30))), np.float32([20, 20, 20]) * rng.uniform(0.5, 4))
    return geo


# --------------------------------------------------------------------------- camera / sensor


def finish(cv: Canvas, rng, meta: dict, cond: dict, geo: dict | None) -> tuple[np.ndarray, dict]:
    crop, vis, dark = camera(cv, rng, meta, cond, geo)
    meta["restraint_visible_frac"] = round(vis.get("restraint", 0.0), 3)
    # Label consistency: a mostly hidden restraint is NOT_VISIBLE; a hidden indicator turns LOCKED into
    # CLOSED (unverified). Labels only ever move toward the less "secure" class.
    if meta.get("has_restraint") and meta["label"] != "NOT_VISIBLE" and vis.get("restraint", 0.0) < 0.4:
        meta["label_changed_from"] = meta["label"]
        meta["label"] = "NOT_VISIBLE"
    if meta["label"] == "LOCKED" and vis.get("indicator", 0.0) < 0.5:
        meta["label_changed_from"] = "LOCKED"
        meta["label"] = "CLOSED"
    out = sensor(crop, rng, meta, cond, dark)
    record_photos(cv, meta)
    meta["class"] = CLASSES.index(meta["label"])
    return out, meta


def record_photos(cv: Canvas, meta: dict) -> None:
    """``photo_content`` says whether ANY pixel comes from a photo, so a set without photos can be proven."""
    if cv.tex_used:
        meta["texture_sources"] = sorted(set(cv.tex_used))
    meta["photo_content"] = bool(cv.tex_used) or meta["bg"] != "procedural"


def camera(cv: Canvas, rng, meta: dict, cond: dict, geo: dict | None, masks_out: dict | None = None) -> tuple[np.ndarray, dict[str, float], bool]:
    """Lighting, flip, perspective and the seat-bbox crop window. Returns the crop, the visible fraction of
    every registered part inside the final crop (occlusion AND out-of-frame), and whether it is dark.
    Shared with belt_synth.py; the label rules stay with each renderer. If ``masks_out`` is a dict, it receives
    the visible mask of every registered part, aligned with the crop."""
    img = cv.img
    # cast shadow
    if rng.random() < 0.4:
        pts = rng.uniform(0, W, (int(rng.integers(3, 6)), 2))
        m = cv2.GaussianBlur(Canvas.m_poly(pts).astype(np.float32) / 255, (0, 0), rng.uniform(2, 15))
        img = img * (1 - rng.uniform(0.25, 0.6) * m[..., None])
    # lighting gradient, exposure, gamma, colour cast, desaturation (real footage is muted)
    ang = rng.uniform(0, 2 * np.pi)
    g = 1 + rng.uniform(0, 0.6) * ((_XX * math.cos(ang) + _YY * math.sin(ang)) - 0.5)
    img = img * g[..., None]
    dark = bool(meta.get("force_dark")) or rng.random() < 0.12 * cond["dark"]
    gain = rng.uniform(0.06, 0.16) if meta.get("force_dark") else (rng.uniform(0.3, 0.55) if dark else rng.uniform(0.75, 1.3))
    meta["dark"] = dark
    img = img * gain * rng.uniform(0.9, 1.1, 3)[None, None, :]
    if rng.random() < 0.7:
        grey = img.mean(axis=2, keepdims=True)
        img = grey + (img - grey) * rng.uniform(0.35, 0.9)
    img = 255 * np.clip(img / 255, 0, 1) ** rng.uniform(0.8, 1.25)
    if rng.random() < 0.2 * cond["glare"]:
        c = rng.uniform(0, W, 2)
        r = rng.uniform(15, 70)
        glare = np.exp(-(((_XX * W - c[0]) ** 2 + (_YY * W - c[1]) ** 2) / (2 * r * r)))
        img = img + rng.uniform(80, 255) * glare[..., None]
        meta["glare"] = True
    img = np.clip(img, 0, 255).astype(np.uint8)
    masks = {k: (cv.vis[k], cv.full[k]) for k in cv.full}
    flipped = rng.random() < 0.5
    if flipped:
        img = np.ascontiguousarray(img[:, ::-1])
        masks = {k: (v[:, ::-1], f[:, ::-1]) for k, (v, f) in masks.items()}
    # camera: perspective warp + rotation, then the seat-bbox crop window
    q = rng.uniform(0, 0.15)
    src = np.float32([[0, 0], [W, 0], [W, W], [0, W]])
    dst = src + rng.uniform(-q, q, (4, 2)).astype(np.float32) * W
    M = cv2.getPerspectiveTransform(src, dst)
    R = cv2.getRotationMatrix2D((W / 2, W / 2), rng.uniform(-10, 10), 1.0)
    M = np.vstack([R, [0, 0, 1]]) @ M
    img = cv2.warpPerspective(img, M, (W, W), borderMode=cv2.BORDER_REFLECT)
    pb = (geo or {}).get("person_box")
    if pb is not None and rng.random() < 0.55:
        # rider-crop framing (the real dataset's crop rule: person box +12 % sides, +25 % below, jittered)
        pts = np.float32([[pb[0], pb[1]], [pb[2], pb[1]], [pb[2], pb[3]], [pb[0], pb[3]]])
        if flipped:
            pts[:, 0] = W - pts[:, 0]
        q2 = cv2.perspectiveTransform(pts[None], M)[0]
        bx0, by0, bx1, by1 = q2[:, 0].min(), q2[:, 1].min(), q2[:, 0].max(), q2[:, 1].max()
        bw, bh = bx1 - bx0, by1 - by0
        j = rng.uniform(-0.08, 0.08, 4) * [bw, bh, bw, bh]
        x0 = int(np.clip(bx0 - 0.12 * bw + j[0], 0, W - 24))
        y0 = int(np.clip(by0 + j[1], 0, W - 24))
        x1 = int(np.clip(bx1 + 0.12 * bw + j[2], x0 + 24, W))
        y1 = int(np.clip(by1 + 0.25 * bh + j[3], y0 + 24, W))
        sw, sh = x1 - x0, y1 - y0
        meta["framing"] = "rider"
    else:
        side = int(W * rng.uniform(0.66, 0.98))
        cxy = np.array([W / 2, W * 0.5]) + rng.uniform(-0.06, 0.06, 2) * W
        x0 = int(np.clip(cxy[0] - side / 2, 0, W - side))
        y0 = int(np.clip(cxy[1] - side / 2, 0, W - side))
        ar = rng.uniform(0.8, 1.25)  # seat bboxes are not square; the model resizes without letterbox
        sw, sh = side, int(min(W - y0, side * ar))
        meta["framing"] = "seat"
    crop = img[y0 : y0 + sh, x0 : x0 + sw]
    # visibility of the label-deciding parts inside the final crop (occlusion AND out-of-frame)
    vis = {}
    for k, (v, f) in masks.items():
        vw = cv2.warpPerspective(np.ascontiguousarray(v), M, (W, W), flags=cv2.INTER_NEAREST)[y0 : y0 + sh, x0 : x0 + sw]
        if masks_out is not None:
            masks_out[k] = vw
        fw = cv2.warpPerspective(np.ascontiguousarray(f), M, (W, W), flags=cv2.INTER_NEAREST)
        vis[k] = float(vw.sum() / max(fw.sum(), 1e-6))
    return crop, vis, dark


def sensor(crop: np.ndarray, rng, meta: dict, cond: dict, dark: bool) -> np.ndarray:
    """Optics and sensor: blur, resolution loss, noise, JPEG, resize to OUT_SIZE."""
    if rng.random() < 0.25 * cond["blur"]:
        k = int(rng.integers(3, 10))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0
        ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0), (k, k))
        crop = cv2.filter2D(crop, -1, ker / max(ker.sum(), 1e-6))
        meta["motion_blur"] = k
    elif rng.random() < 0.3:
        crop = cv2.GaussianBlur(crop, (0, 0), rng.uniform(0.5, 1.5))
    lowres = rng.random() < 0.4 * cond["lowres"]
    small = int(rng.uniform(32, 70) if lowres else rng.uniform(70, 170))
    meta["src_px"] = small
    crop = cv2.resize(crop, (small, max(8, int(small * crop.shape[0] / crop.shape[1]))), interpolation=cv2.INTER_AREA)
    crop = crop.astype(np.float32)
    sigma = rng.uniform(1, 7) * (2 if dark else 1)
    crop += rng.normal(0, sigma, crop.shape).astype(np.float32)
    crop = np.clip(crop, 0, 255).astype(np.uint8)
    qj = int(rng.uniform(25, 95))
    crop = cv2.imdecode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, qj])[1], cv2.IMREAD_COLOR)
    meta["jpeg_q"] = qj
    return cv2.resize(crop, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_LINEAR if small < OUT_SIZE else cv2.INTER_AREA)


# --------------------------------------------------------------------------- CLI


def _work(args) -> list[dict]:
    seed, lo, hi, out, cond = args
    recs = []
    for i in range(lo, hi):
        img, meta = render(seed, i, cond)
        name = f"{seed}_{i:06d}.jpg"
        meta["path"] = name
        meta["sha256"] = IO.write_new_image(Path(out) / name, img)
        recs.append(meta)
    return recs


def generate(n: int, seed: int, out: Path, cond: dict | None = None, workers: int = 2) -> list[dict]:
    cond = IO.check_conditions({} if cond is None else cond, DEFAULT_COND)
    if cond["real_crop_bg"] > 0:
        _real_train_negatives()  # missing or unsafe: stop before anything is written
    return run_jobs(_work, n, seed, Path(out), cond, workers, 250, CLASSES)


def run_jobs(work, n: int, seed: int, out: Path, cond: dict, workers: int, step: int, classes: tuple) -> list[dict]:
    """Render crops 0..n-1 into a new folder. labels.jsonl appears only after every picture is written."""
    if n < 1:
        raise IO.SynthError(f"n must be at least 1, not {n}")
    photos = _bg_patches(cond)[1] if cond["real_bg"] > 0 or cond["real_texture"] > 0 else None
    IO.start_output(out)
    jobs = [(seed, lo, min(n, lo + step), str(out), cond) for lo in range(0, n, step)]
    recs: list[dict] = []
    if workers <= 1 or len(jobs) == 1:
        for j in jobs:
            recs += work(j)
    else:
        with Pool(min(workers, len(jobs))) as pool:
            for r in pool.imap(work, jobs):
                recs += r
    # Together with bg_source and texture_sources of each crop this names every real picture in the set; the trainers pass
    # it on to the safety gate (training/train/run_record.py, drawn_sources).
    used = {r["bg_source"] for r in recs if r.get("bg") == "real_train_negative"}
    crops = {p: sha for p, sha in _real_train_negatives() if p in used} if used else None
    IO.finish_output(out, recs, n, {"n": n, "seed": seed, "conditions": cond, "classes": classes, "size": OUT_SIZE,
                                    "background_photos": photos, "background_crops": crops})
    return recs


def contact_sheet(out: Path, path: Path, per_class: int = 12) -> None:
    recs = [json.loads(x) for x in (out / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = []
    for c in CLASSES:
        sel = [r for r in recs if r["label"] == c][:per_class]
        tiles = [cv2.resize(IO.load_record_image(out, r), (112, 112)) for r in sel]
        tiles += [np.zeros((112, 112, 3), np.uint8)] * (per_class - len(tiles))
        row = np.hstack(tiles)
        lab = np.zeros((112, 130, 3), np.uint8)
        cv2.putText(lab, c, (4, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        rows.append(np.hstack([lab, row]))
    Path(path).write_bytes(IO.encode(np.vstack(rows), ".png"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    ap.add_argument("--conditions", type=str, default="{}")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sheet", type=Path, default=None)
    a = ap.parse_args()
    recs = generate(a.n, a.seed, a.out, json.loads(a.conditions), a.workers)
    counts = {c: sum(r["label"] == c for r in recs) for c in CLASSES}
    print(f"{len(recs)} crops -> {a.out}  {counts}")
    contact_sheet(a.out, a.sheet or (a.out / "contact_sheet.png"))


if __name__ == "__main__":
    main()
