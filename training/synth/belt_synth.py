"""Procedural 2D renderer for synthetic seat-belt crops (OpenCV + numpy only). Built on restraint_synth.py.

    training/.venv/Scripts/python training/synth/belt_synth.py --n 1000 --seed 1 --out data/synth/belt/<new folder>

Every crop is ONE seat as the pipeline would crop it, the same framing as the lap-bar crops. Labels (training
class order = the 3 scores of contract 2, ``belt_classifier.onnx``):

    0 UNBUCKLED     the belt is visibly NOT fastened across the lap (sub-mode in ``belt_mode``):
                      draped   strap across the lap, tongue next to but outside the buckle (a visible gap)
                      near_miss  the same with a gap of only 0.1-1.5 strap widths; when that gap cannot be read
                                 the crop is NOT_VISIBLE (never BUCKLED)
                      hanging  halves hanging at the seat sides, a loose end visible
                      lying    empty seat, halves lying on the cushion with a visible gap
                      behind   fastened behind the rider's back (misuse; lap visibly empty)
                      sat_on   rider sits on the belt (misuse; strap under the thighs)
    1 BUCKLED       tongue inserted, AND the strap, the buckle and the latch junction are visible in the crop, with
                    enough pixels, light and contrast (the metal tongue must stand out from its surroundings, its
                    strap and the housing), in a front view (from the side the latch cannot be checked)
    2 NOT_VISIBLE   no belt, buckle / evidence hidden (arm, bag, jacket, lap bar, panel, out of frame), too dark,
                    or no seat at all

Label safety (the same rule as restraint_synth.finish): the label is decided from what is VISIBLE in the final
crop, measured with Canvas visibility masks after every occluder, the camera warp and the crop. Labels only ever
move toward the less secure class: a hidden buckle is NOT_VISIBLE, never BUCKLED, and missing UNBUCKLED evidence
is NOT_VISIBLE. Nothing is ever changed INTO BUCKLED. Misuse cases are UNBUCKLED because BUCKLED would be a pass.

Randomised: seat / belt colours (mostly black, grey, navy; sometimes the seat colour), webbing texture, strap
width / sag / twist, buckle style, rider build, clothes (stripes, hoodie hem, bag straps, lanyards), skin, hair,
arm pose, bags on the lap, an optional lap bar over the belt, neighbours, camera angle, light, blur, noise, JPEG.

Deterministic: crop i of a run with seed s is rendered from np.random.default_rng([s, i]) and does not depend on
worker count. Labels, visible fractions and render parameters go to <out>/labels.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import restraint_synth as R  # noqa: E402
import synth_io as IO  # noqa: E402
from restraint_synth import HAIR, SKIN, Canvas, W, ik, pick, rand_color, rot  # noqa: E402

CLASSES = ("UNBUCKLED", "BUCKLED", "NOT_VISIBLE")  # contract 2 order
OUT_SIZE = R.OUT_SIZE

# Visibility needed in the final crop before a label may stay. Never lower these: lower = more guessing.
MIN_BELT_VIS = 0.4  # strap
MIN_BUCKLE_VIS = 0.6  # buckle housing + tongue, for BUCKLED
MIN_LATCH_VIS = 0.5  # the tongue-in-buckle junction, for BUCKLED
MIN_EVIDENCE_VIS = 0.5  # UNBUCKLED evidence: the empty lap band, or the gap / tongue / housing when draped
MIN_STRAP_PX = 3.0  # strap width in source pixels (before the resize to OUT_SIZE): thinner cannot be read
MIN_LUMA = 30.0  # mean grey level of the final crop: darker cannot be read
MIN_BELT_CONTRAST = 12.0  # colour difference (CIELAB delta E) strap vs its surroundings in the final crop
MIN_BUCKLE_CONTRAST = 15.0  # the same for the buckle (vs surroundings or vs its strap), needed for BUCKLED
MIN_LATCH_CONTRAST = 15.0  # the tongue in the buckle vs its surroundings, its strap AND the housing, for BUCKLED
MIN_LATCH_SRC_AREA = 16.0  # visible tongue pixels in the source crop (before the resize), for BUCKLED
MIN_GAP_SRC_PX = 3.0  # near miss: the gap in source pixels; smaller cannot be told from a closed latch
MAX_WASHED = 0.25  # share of a deciding part's pixels blown out to white (glare): above it, it cannot be read
MAX_WASHED_BELT = 0.4  # the same for the strap, for any belt label
MIN_STRAP_AREA = 80  # visible strap pixels in the final 160 px crop: a sliver proves nothing

DEFAULT_COND = {
    "dark": 1.0, "glare": 1.0, "blur": 1.0, "occluded": 1.0, "front": 1.0, "side": 0.3, "empty": 1.0,
    "unbuckled": 1.0, "buckled": 1.0, "not_visible": 1.0, "lapbar": 1.0, "bag": 1.0, "distractor": 1.0,
    "near_miss": 1.0,  # 0 gives the images of seed 1 as first drawn (t2_b1)
    "real_texture": 0.0,
    "real_bg": 0.0,  # off: the "person-free" demo-clip patches in data/synth/bg can still contain real people
    "bg_dir": None, "allow_eval_bg": False,  # as in restraint_synth
    "lowres": 0.5,  # a belt needs more pixels than a lap bar: fewer very small crops (they become NOT_VISIBLE)
}  # fmt: skip

_XP = R._XX * W  # pixel coordinates
_YP = R._YY * W


# --------------------------------------------------------------------------- belt drawing helpers


def bezier(p0, c, p1, n: int = 20) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    p0, c, p1 = (np.asarray(p, np.float64) for p in (p0, c, p1))
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t**2 * p1


def strap_mask(pts: np.ndarray, width: float, rng: np.random.Generator) -> np.ndarray:
    """A ribbon along pts; sometimes narrowed at one point (a twisted strap)."""
    n = len(pts)
    ws = np.full(n, width, np.float64)
    if n > 4 and rng.random() < 0.25:
        k = int(rng.integers(2, n - 2))
        ws *= 1 - 0.6 * np.exp(-(((np.arange(n) - k) / 1.5) ** 2))
    m = np.zeros((W, W), np.uint8)
    for i in range(n - 1):
        a, b = np.round(pts[i] * 4).astype(int), np.round(pts[i + 1] * 4).astype(int)
        cv2.line(m, tuple(a), tuple(b), 255, max(1, int(round(ws[i]))), cv2.LINE_AA, shift=2)
    return m


def rect(c, L: float, H: float, ang_deg: float) -> np.ndarray:
    c = np.asarray(c, np.float64)
    pts = np.array([[-L / 2, -H / 2], [L / 2, -H / 2], [L / 2, H / 2], [-L / 2, H / 2]]) + c
    return rot(pts, c, ang_deg)


def weave(cv: Canvas, mask: np.ndarray, ang_deg: float, rng: np.random.Generator) -> None:
    """Woven-webbing look: a fine twill pattern across the strap (does not change visibility)."""
    a = mask.astype(np.float32) / 255.0
    t = math.radians(ang_deg + 45.0)
    pat = np.sin(rng.uniform(0.9, 1.8) * (_XP * math.cos(t) + _YP * math.sin(t)))
    cv.img = cv.img * (1 + a[..., None] * rng.uniform(0.05, 0.16) * pat[..., None])


def belt_colour(rng: np.random.Generator, seat_col: np.ndarray) -> np.ndarray:
    r = rng.random()
    if r < 0.6:  # black, dark grey, navy, mid grey webbing
        base = [np.float32([22, 22, 24]), np.float32([45, 45, 48]), np.float32([70, 35, 25]), np.float32([95, 95, 100])]
        return base[int(rng.integers(len(base)))] * rng.uniform(0.7, 1.6)
    if r < 0.8:  # the seat colour: low contrast
        return seat_col * rng.uniform(0.75, 1.15)
    return rand_color(rng, val=(40, 220))  # ride colours


def paint_strap(cv: Canvas, rng, pts: np.ndarray, bw: float, col: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """Paint a strap (optionally only where ``keep`` > 0, i.e. not behind a body part); returns its mask."""
    m = strap_mask(pts, bw, rng)
    if keep is not None:
        m = cv2.bitwise_and(m, keep)
    if m.sum() == 0:
        return m
    paint_matte(cv, m, col, rng)
    d = pts[-1] - pts[0]
    weave(cv, m, math.degrees(math.atan2(d[1], d[0])), rng)
    return m


def paint_matte(cv: Canvas, mask: np.ndarray, col: np.ndarray, rng: np.random.Generator) -> None:
    """Webbing is matte: a soft shading gradient and darker edges, no glossy streak (Canvas.paint's material()
    can add one, which washes a dark strap out). Does not occlude registered parts."""
    a = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (3, 3), 0)
    ang = rng.uniform(0, 2 * np.pi)
    g = (R._XX * math.cos(ang) + R._YY * math.sin(ang)) - 0.5
    field = col[None, None, :] * (1 + rng.uniform(0.0, 0.4) * g[..., None])
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32) / 255.0
    field = field * (1 - 0.35 * edge[..., None])
    cv.img = cv.img * (1 - a[..., None]) + np.clip(field, 0, 255) * a[..., None]


def _metal(rng) -> np.ndarray:
    return np.float32([185, 185, 190]) * rng.uniform(0.6, 1.25)


def _housing_col(rng, strap: np.ndarray) -> np.ndarray:
    p_metal = 0.75 if float(strap.mean()) < 100 else 0.25  # most buckles stand out from their strap; some do not
    return _metal(rng) * 0.85 if rng.random() < p_metal else np.float32([35, 35, 38]) * rng.uniform(0.6, 2.5)


def _button_col(rng) -> np.ndarray:
    return [np.float32([40, 40, 200]), np.float32([25, 25, 25]), np.float32([120, 120, 120])][int(rng.integers(3))]


def draw_latched(cv: Canvas, rng, b, ang: float, bw: float, col: np.ndarray, keep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Buckle with the tongue inserted at b; the tongue strap comes from -dir, the housing strap from +dir.
    Returns (buckle mask, latch-junction mask)."""
    d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    hc = np.asarray(b) + d * 0.35 * bw
    house = Canvas.m_poly(rect(hc, 1.5 * bw, 1.35 * bw, ang))
    sliver = Canvas.m_poly(rect(np.asarray(b) - d * 0.55 * bw, 0.5 * bw, 0.8 * bw, ang))
    if keep is not None:
        house, sliver = cv2.bitwise_and(house, keep), cv2.bitwise_and(sliver, keep)
    cv.paint(sliver, _metal(rng), occlude=False)
    cv.paint(house, _housing_col(rng, col), occlude=False)
    if rng.random() < 0.8:
        btn = Canvas.m_poly(rect(hc + d * 0.1 * bw, 0.55 * bw, 0.6 * bw, ang))
        if keep is not None:
            btn = cv2.bitwise_and(btn, keep)
        cv.paint(btn, _button_col(rng), outline=False, occlude=False)
    return np.maximum(house, sliver), sliver


def draw_housing(cv: Canvas, rng, end, ang: float, bw: float, col: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """Empty buckle housing at the end of a strap; its mouth faces direction ang."""
    d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    hc = np.asarray(end) + d * 0.55 * bw
    house = Canvas.m_poly(rect(hc, 1.5 * bw, 1.35 * bw, ang))
    if keep is not None:
        house = cv2.bitwise_and(house, keep)
    cv.paint(house, _housing_col(rng, col), occlude=False)
    slot = Canvas.m_poly(rect(hc + d * 0.7 * bw, 0.12 * bw, 0.75 * bw, ang))  # dark empty mouth
    if keep is not None:
        slot = cv2.bitwise_and(slot, keep)
    cv.paint(slot, np.float32([10, 10, 12]), outline=False, occlude=False)
    if rng.random() < 0.8:
        btn = Canvas.m_poly(rect(hc - d * 0.1 * bw, 0.55 * bw, 0.6 * bw, ang))
        if keep is not None:
            btn = cv2.bitwise_and(btn, keep)
        cv.paint(btn, _button_col(rng), outline=False, occlude=False)
    return house


def draw_tongue(cv: Canvas, rng, end, ang: float, bw: float, keep: np.ndarray | None = None) -> np.ndarray:
    """Free metal tongue (latch plate with its slot) at the end of a strap, pointing along ang."""
    d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    tc = np.asarray(end) + d * 0.6 * bw
    plate = Canvas.m_poly(rect(tc, 1.2 * bw, 0.85 * bw, ang))
    if keep is not None:
        plate = cv2.bitwise_and(plate, keep)
    cv.paint(plate, _metal(rng), occlude=False)
    hole = Canvas.m_poly(rect(tc + d * 0.15 * bw, 0.35 * bw, 0.4 * bw, ang))
    if keep is not None:
        hole = cv2.bitwise_and(hole, keep)
    cv.paint(hole, np.float32([15, 15, 15]), outline=False, occlude=False)
    return plate


def _tangent(pts: np.ndarray) -> float:
    d = pts[-1] - pts[-3]
    return math.degrees(math.atan2(d[1], d[0]))


# --------------------------------------------------------------------------- scene


def render(seed: int, idx: int, cond: dict) -> tuple[np.ndarray, dict]:
    cond = {k: v for k, v in cond.items() if k != "real_crop_bg"}  # real no-lap-bar crops may show belts: never as bg
    cond = IO.check_conditions(cond, DEFAULT_COND)
    rng = np.random.default_rng([seed, idx])
    meta: dict = {"seed": seed, "idx": idx}
    label = pick(rng, {"UNBUCKLED": 1.3 * cond["unbuckled"], "BUCKLED": 1.25 * cond["buckled"],
                       "NOT_VISIBLE": 0.2 * cond["not_visible"]})  # many become NOT_VISIBLE in finish()
    view = pick(rng, {"front": cond["front"], "side": cond["side"]})
    nv_mode = None
    belt_mode = None
    if label == "NOT_VISIBLE":
        nv_mode = pick(rng, {"no_belt": 1.0, "dark": 0.5 * cond["dark"], "background": 0.25, "standing": 0.3})
        if nv_mode == "dark":  # a belt in any state, but too dark to read
            belt_mode = pick(rng, {"buckled": 1.0, "draped": 0.5, "hanging": 0.5})
    elif label == "BUCKLED":
        belt_mode = "buckled"
    elif view == "front":
        belt_mode = pick(rng, {"draped": 1.5, "hanging": 1.0, "behind": 0.5, "sat_on": 0.4, "near_miss": cond["near_miss"]})
    else:
        belt_mode = pick(rng, {"hanging": 1.0, "behind": 0.5})
    if view == "side" and belt_mode in ("draped", "sat_on", "behind"):
        belt_mode = "hanging"  # from the side these leave nothing to see; a loose end can be seen
    p_empty = 0.2 * cond["empty"] / (0.2 * cond["empty"] + 0.8)
    rider = rng.random() >= p_empty
    if belt_mode in ("buckled", "draped", "near_miss", "behind", "sat_on"):
        rider = True  # those need a rider; an empty seat only gets hanging halves or no belt
    occluded = belt_mode is not None and nv_mode is None and rng.random() < 0.12 * cond["occluded"]
    meta.update(label=label, belt_mode=belt_mode, nv_mode=nv_mode, view=view, rider=bool(rider),
                forced_occluder=bool(occluded))

    cv = Canvas(R.background(rng, cond, meta), rng, cond)
    if nv_mode == "background":
        return finish(cv, rng, meta, cond, None)
    if nv_mode == "standing":
        return finish(cv, rng, meta, cond, R.draw_standing(cv, rng))

    s = rng.uniform(0.85, 1.15)
    cx = W * rng.uniform(0.45, 0.55)
    seat_col = rand_color(rng, val=(25, 220))
    look = {
        "seat": seat_col,
        "belt": belt_colour(rng, seat_col),
        "skin": np.float32(SKIN[int(rng.integers(len(SKIN)))]) * rng.uniform(0.85, 1.15),
        "shirt": rand_color(rng),
        "pants": rand_color(rng, val=(20, 160)),  # replaced below most of the time
        "hair": np.float32(HAIR[int(rng.integers(len(HAIR)))]),
        "build": rng.uniform(0.8, 1.3),
        "bw_frac": rng.uniform(0.16, 0.24),  # strap width / half seat width
    }
    if rng.random() < 0.85:  # clothes that contrast with the strap (the rest stay low-contrast, then NOT_VISIBLE)
        val = (150, 240) if float(look["belt"].mean()) < 100 else (15, 60)
        look["pants"] = rand_color(rng, val=val)
        if rng.random() < 0.85:
            look["shirt"] = rand_color(rng, val=val)
    lapbar = view == "front" and rider and rng.random() < 0.25 * cond["lapbar"]
    arm_pose = pick(rng, {"lap": 0.7, "side": 0.8, "raised": 0.4, "phone": 0.5, **({"on_bar": 1.0} if lapbar else {})})
    meta.update(arm_pose=arm_pose if rider else None, lapbar=bool(lapbar), scale=round(s, 3), build=round(look["build"], 3))

    for side in (-1, 1):  # neighbours behind, for context
        if rng.random() < 0.5:
            nx = cx + side * W * rng.uniform(0.42, 0.6)
            cv.paint(Canvas.m_poly([(nx - 0.2 * W * s, 0.2 * W), (nx + 0.2 * W * s, 0.2 * W), (nx + 0.2 * W * s, 0.8 * W), (nx - 0.2 * W * s, 0.8 * W)]), seat_col * rng.uniform(0.8, 1.1))
            if rng.random() < 0.6:
                cv.paint(Canvas.m_ellipse((nx, 0.27 * W), (0.06 * W * s, 0.07 * W * s)), np.float32(SKIN[int(rng.integers(len(SKIN)))]))
                cv.paint(Canvas.m_poly([(nx - 0.16 * W, 0.34 * W), (nx + 0.16 * W, 0.34 * W), (nx + 0.13 * W, 0.62 * W), (nx - 0.13 * W, 0.62 * W)]), rand_color(rng))

    draw = draw_front if view == "front" else draw_side
    geo = draw(cv, rng, meta, cond, s, cx, look, rider, arm_pose, belt_mode, lapbar, occluded)
    if nv_mode == "dark":
        meta["force_dark"] = True
    return finish(cv, rng, meta, cond, geo)


def _occluders(cv: Canvas, rng, meta: dict, cond: dict, cx: float, s: float, look: dict, front_zone, forced: bool) -> None:
    """Things in front of the belt: forced (covers the evidence), bag on the lap, neighbour arm."""
    if forced:
        keys = [k for k in ("gap", "lap", "buckle", "belt") if k in cv.full]  # the label-deciding evidence first
        if keys:
            ys, xs = np.nonzero(cv.full[keys[0]] > 0.5)
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            kind = pick(rng, {"bag": 1.0, "jacket": 1.0, "hand": 0.7})
            meta["occluder"] = kind
            m = Canvas.m_ellipse(((x0 + x1) / 2 + rng.uniform(-4, 4), (y0 + y1) / 2 + rng.uniform(-4, 4)),
                                 ((x1 - x0) / 2 + rng.uniform(6, 25), (y1 - y0) / 2 + rng.uniform(6, 25)), rng.uniform(-20, 20))
            cv.paint(m, look["skin"] if kind == "hand" else rand_color(rng, val=(30, 200)))
    if front_zone is not None and rng.random() < 0.15 * cond["bag"]:  # bag / jacket on the lap
        zx, zy = front_zone
        c = (zx + rng.uniform(-0.08, 0.08) * W, zy + rng.uniform(-0.01, 0.07) * W)
        ax = (rng.uniform(0.05, 0.11) * W * s, rng.uniform(0.03, 0.06) * W * s)
        m = Canvas.m_poly(rect(c, 2 * ax[0], 2 * ax[1], rng.uniform(-15, 15))) if rng.random() < 0.6 else Canvas.m_ellipse(c, ax, rng.uniform(-20, 20))
        cv.paint(m, rand_color(rng, val=(30, 200)))
        meta["bag_on_lap"] = True
    if rng.random() < 0.2 * cond["occluded"]:  # neighbour arm across
        side = rng.choice([-1, 1])
        ox = cx + side * W * rng.uniform(0.25, 0.42)
        y = W * rng.uniform(0.35, 0.8)
        cv.paint(Canvas.m_caps([(ox + side * W * 0.3, y), (cx + side * W * rng.uniform(0.0, 0.2), y + rng.uniform(-30, 30))], W * 0.03),
                 look["skin"] if rng.random() < 0.5 else rand_color(rng))


def _distractors(cv: Canvas, rng, cond: dict, cx: float, sh_y: float, waist: float, shw: float, look: dict) -> None:
    """Belt-like things that are not the belt: shirt stripes, a bag strap, a lanyard."""
    p = 0.2 * cond["distractor"]
    if rng.random() < p:  # horizontal shirt stripes
        f, ph = rng.uniform(0.15, 0.35), rng.uniform(0, 6.3)
        band = (np.sin(f * _YP + ph) > rng.uniform(0.2, 0.7)).astype(np.uint8) * 255
        torso = Canvas.m_poly([(cx - shw, sh_y), (cx + shw, sh_y), (cx + shw * 0.75, waist), (cx - shw * 0.75, waist)])
        cv.paint(cv2.bitwise_and(band, torso), rand_color(rng), outline=False, occlude=False)
    if rng.random() < p:  # bag strap across the chest
        side = rng.choice([-1, 1])
        bw = W * rng.uniform(0.012, 0.025)
        m = Canvas.m_caps([(cx - side * shw * 0.8, sh_y), (cx + side * shw * 0.7, waist - rng.uniform(0.0, 0.05) * W)], bw)
        cv.paint(m, belt_colour(rng, look["seat"]), occlude=False)
    if rng.random() < p:  # lanyard + card
        y1 = sh_y + rng.uniform(0.08, 0.14) * W
        cv.paint(Canvas.m_caps([(cx - 0.03 * W, sh_y), (cx, y1), (cx + 0.03 * W, sh_y)], 1.2), rand_color(rng), occlude=False)
        cv.paint(Canvas.m_poly(rect((cx, y1 + 0.02 * W), 0.04 * W, 0.05 * W, 0)), np.float32([220, 220, 220]) * rng.uniform(0.6, 1.1), occlude=False)


def draw_front(cv, rng, meta, cond, s, cx, look, rider, arm_pose, belt_mode, lapbar, occluded) -> dict:
    geo: dict = {}
    build, skin, shirt, pants = look["build"], look["skin"], look["shirt"], look["pants"]
    top = W * rng.uniform(0.14, 0.22)
    hw = 0.21 * W * s
    car_col = rand_color(rng, val=(30, 220))
    seat_col = look["seat"]
    cv.paint(Canvas.m_poly([(cx - hw, top + 0.08 * W), (cx + hw, top + 0.08 * W), (cx + hw * 1.05, top + 0.5 * W * s), (cx - hw * 1.05, top + 0.5 * W * s)]), seat_col)
    if rng.random() < 0.6:
        cv.paint(Canvas.m_ellipse((cx, top + 0.06 * W), (hw * 0.55, 0.06 * W * s)), seat_col * rng.uniform(0.7, 1.2))
    lap_y = top + 0.45 * W * s
    waist = lap_y - 0.03 * W * s
    sh_y = top + 0.19 * W * s
    shw = 0.16 * W * s * build
    head = np.array([cx + rng.uniform(-5, 5), sh_y - 0.09 * W * s])
    geo["person_box"] = (cx - hw * 1.1, head[1] - 0.07 * W * s, cx + hw * 1.1, lap_y + 0.3 * W * s)
    cv.paint(Canvas.m_poly([(cx - hw, lap_y - 0.03 * W), (cx + hw, lap_y - 0.03 * W), (cx + hw * 1.1, lap_y + 0.1 * W), (cx - hw * 1.1, lap_y + 0.1 * W)]), seat_col * 0.85)
    body = np.zeros((W, W), np.uint8)  # thighs: a strap under them is hidden
    torso = np.zeros((W, W), np.uint8)
    if rider:
        for side in (-1, 1):
            kx = cx + side * 0.075 * W * s * build
            th = Canvas.m_poly([(cx + side * 0.01 * W, waist), (cx + side * 0.13 * W * s * build, waist), (kx + side * 0.06 * W * s, lap_y + 0.13 * W * s), (kx - side * 0.05 * W * s, lap_y + 0.13 * W * s)])
            body = np.maximum(body, th)
            cv.paint(Canvas.m_caps([(kx, lap_y + 0.13 * W * s), (kx + side * 0.01 * W, lap_y + 0.3 * W * s)], 0.04 * W * s * build), pants * 0.9)
            cv.paint(th, pants)
        torso = Canvas.m_poly([(cx - shw, sh_y), (cx + shw, sh_y), (cx + 0.12 * W * s * build, waist + 0.02 * W), (cx - 0.12 * W * s * build, waist + 0.02 * W)])
        cv.paint(torso, shirt)
        cv.paint(Canvas.m_caps([(cx, sh_y), head], 0.025 * W * s), skin)
        cv.paint(Canvas.m_ellipse(head, (0.052 * W * s, 0.062 * W * s)), skin)
        cv.paint(Canvas.m_ellipse(head + np.array([0, -0.025 * W * s]), (0.055 * W * s, 0.04 * W * s)), look["hair"])
        _distractors(cv, rng, cond, cx, sh_y, waist, shw, look)

    # ---- the belt
    bw = look["bw_frac"] * hw
    col = look["belt"]
    aL = np.array([cx - hw * rng.uniform(0.85, 1.0), waist - rng.uniform(0.0, 0.03) * W])
    aR = np.array([cx + hw * rng.uniform(0.85, 1.0), waist - rng.uniform(0.0, 0.03) * W])
    b = np.array([cx + rng.uniform(-0.07, 0.07) * W, waist + rng.uniform(0.015, 0.045) * W * s])
    free = cv2.bitwise_not(body)
    meta["belt_width_px"] = round(float(bw), 1)
    if belt_mode == "buckled":
        cL = np.array([(aL[0] + b[0]) / 2, b[1] + rng.uniform(-0.005, 0.015) * W])
        cR = np.array([(aR[0] + b[0]) / 2, b[1] + rng.uniform(-0.005, 0.015) * W])
        left, right = bezier(aL, cL, b), bezier(b, cR, aR)[::-1]
        ang = math.degrees(math.atan2(cR[1] - cL[1], cR[0] - cL[0]))
        m = np.maximum(paint_strap(cv, rng, left, bw, col), paint_strap(cv, rng, right, bw, col))
        bk, latch = draw_latched(cv, rng, b, ang, bw, col)
        cv.register("belt", m)
        cv.register("buckle", bk)
        cv.register("latch", latch)
    elif belt_mode in ("draped", "near_miss"):
        near = belt_mode == "near_miss"
        gap = (rng.uniform(0.1, 1.5) if near else rng.uniform(1.8, 3.5)) * bw
        cR = np.array([(aR[0] + b[0]) / 2, b[1] + rng.uniform(-0.005, 0.015) * W])
        right = bezier(b, cR, aR)[::-1]  # housing half: ends at b
        ang_h = _tangent(right)  # direction the housing half arrives at b (pointing left, toward the tongue)
        dh = np.array([math.cos(math.radians(ang_h)), math.sin(math.radians(ang_h))])
        mouth = b + dh * (1.3 if near else 1.25) * bw
        tip = mouth + dh * gap
        pt = tip + dh * 1.2 * bw + np.array([0, rng.uniform(-0.01, 0.03) * W])
        cL = np.array([(aL[0] + pt[0]) / 2, max(aL[1], pt[1]) + rng.uniform(0.0, 0.02) * W])
        if near:  # the tongue lines up with the housing and stops just short of it
            pt = tip + dh * 1.2 * bw
            cL = pt + rot(dh * 2.0 * bw, (0.0, 0.0), rng.uniform(-10, 10))
        left = bezier(aL, cL, pt)
        ang_t = _tangent(left)
        m = np.maximum(paint_strap(cv, rng, left, bw, col), paint_strap(cv, rng, right, bw, col))
        hs = draw_housing(cv, rng, b, ang_h, bw, col)
        tg = draw_tongue(cv, rng, pt, ang_t, bw)
        dt = np.array([math.cos(math.radians(ang_t)), math.sin(math.radians(ang_t))])
        cv.register("belt", m)
        cv.register("buckle", hs)
        cv.register("tongue", tg)
        te = pt + dt * 1.2 * bw
        if near:  # only the space between the two ends, so its pixels can be compared with both
            nrm = np.array([-dh[1], dh[0]]) * 0.4 * bw
            cv.register("gap", Canvas.m_poly([te - nrm, te + nrm, mouth + nrm, mouth - nrm]))
        else:
            cv.register("gap", Canvas.m_caps([te, mouth], max(2.0, 0.5 * bw)))
        meta["gap_px"] = round(float(np.linalg.norm(te - mouth)), 1)
        meta["gap_strap_widths"] = round(meta["gap_px"] / float(bw), 2)
    elif belt_mode == "hanging":
        if rider:  # hanging down the seat sides
            eL = aL + np.array([rng.uniform(-0.03, 0.01) * W, rng.uniform(0.08, 0.17) * W])
            eR = aR + np.array([rng.uniform(-0.01, 0.03) * W, rng.uniform(0.08, 0.17) * W])
            cL, cR = aL + np.array([-0.02 * W, 0.06 * W]), aR + np.array([0.02 * W, 0.06 * W])
        else:  # lying on the empty cushion, ends clearly apart (a checked gap, like draped)
            belt_mode = meta["belt_mode"] = "lying"
            eL = np.array([cx - rng.uniform(0.13, 0.2) * W, lap_y + rng.uniform(0.0, 0.06) * W])
            eR = np.array([cx + rng.uniform(0.13, 0.2) * W, lap_y + rng.uniform(0.0, 0.06) * W])
            cL, cR = (aL + eL) / 2 + np.array([0, 0.03 * W]), (aR + eR) / 2 + np.array([0, 0.03 * W])
        left, right = bezier(aL, cL, eL), bezier(aR, cR, eR)
        tongue_left = rng.random() < 0.5
        m = np.maximum(paint_strap(cv, rng, left, bw, col), paint_strap(cv, rng, right, bw, col))
        (te, tp), (he, hp) = ((eL, left), (eR, right)) if tongue_left else ((eR, right), (eL, left))
        tg = draw_tongue(cv, rng, te, _tangent(tp), bw)
        hs = draw_housing(cv, rng, he, _tangent(hp), bw, col)
        cv.register("belt", m)
        cv.register("buckle", hs)
        cv.register("tongue", tg)
        if belt_mode == "lying":
            dt, dh = (np.array([math.cos(math.radians(_tangent(p))), math.sin(math.radians(_tangent(p)))]) for p in (tp, hp))
            cv.register("gap", Canvas.m_caps([te + dt * 1.2 * bw, he + dh * 1.3 * bw], max(2.0, 0.5 * bw)))
    elif belt_mode == "behind":  # straps go up behind the torso; nothing across the lap
        keep = cv2.bitwise_and(free, cv2.bitwise_not(torso))
        eL = np.array([cx - shw * 0.6, waist - rng.uniform(0.05, 0.1) * W])
        eR = np.array([cx + shw * 0.6, waist - rng.uniform(0.05, 0.1) * W])
        m = np.maximum(paint_strap(cv, rng, bezier(aL, aL + np.array([0.03 * W, -0.02 * W]), eL), bw, col, keep),
                       paint_strap(cv, rng, bezier(aR, aR + np.array([-0.03 * W, -0.02 * W]), eR), bw, col, keep))
        cv.register("belt", m)
    elif belt_mode == "sat_on":  # strap across the cushion under the thighs
        y = lap_y + rng.uniform(0.03, 0.09) * W * s
        bb = np.array([cx + rng.uniform(-0.02, 0.02) * W, y + rng.uniform(0.0, 0.02) * W])
        left = bezier(aL, np.array([aL[0] + 0.03 * W, y]), bb)
        right = bezier(bb, np.array([aR[0] - 0.03 * W, y]), aR)[::-1]
        m = np.maximum(paint_strap(cv, rng, left, bw, col, free), paint_strap(cv, rng, right, bw, col, free))
        bk, _ = draw_latched(cv, rng, bb, 0.0, bw, col, free)
        cv.register("belt", m)
        if bk.sum() > 0:
            cv.register("buckle", bk)
    if belt_mode in ("hanging", "lying", "behind", "sat_on"):
        # the lap band where a fastened belt would be: it must be seen empty for UNBUCKLED
        if rider:
            lx = 0.14 * W * s * build
            band = Canvas.m_poly([(cx - lx, waist - 0.005 * W), (cx + lx, waist - 0.005 * W), (cx + lx, waist + 0.06 * W * s), (cx - lx, waist + 0.06 * W * s)])
        else:
            band = Canvas.m_poly([(cx - hw * 0.8, lap_y - 0.025 * W), (cx + hw * 0.8, lap_y - 0.025 * W), (cx + hw * 0.8, lap_y + 0.03 * W), (cx - hw * 0.8, lap_y + 0.03 * W)])
        cv.register("lap", band)

    # ---- things in front of the belt
    if rider and rng.random() < 0.1 * cond["occluded"]:  # hoodie / jacket hem over the waist
        lx = 0.13 * W * s * build
        hem = waist + rng.uniform(0.03, 0.08) * W
        cv.paint(Canvas.m_poly([(cx - lx, waist - 0.04 * W), (cx + lx, waist - 0.04 * W), (cx + lx * 1.05, hem), (cx - lx * 1.05, hem)]), shirt * rng.uniform(0.8, 1.0))
        meta["hem"] = True
    grip = None
    if lapbar:
        by = lap_y + rng.uniform(0.02, 0.07) * W  # pad on the thighs, below the belt line (it can still cover it)
        bar_r = rng.uniform(0.022, 0.035) * W * s
        bwid = hw * rng.uniform(0.7, 0.95)
        cv.paint(Canvas.m_caps([(cx, by), (cx, min(W - 1, lap_y + 0.32 * W * s))], bar_r * 0.8), rand_color(rng, val=(15, 200)))
        cv.paint(Canvas.m_caps([(cx - bwid, by), (cx + bwid, by)], bar_r), np.float32([30, 30, 32]) * rng.uniform(0.6, 2.0))
        grip = np.array([cx + rng.choice([-1, 1]) * bwid * 0.6, by])
    if rng.random() < 0.5:  # car front panel
        ptop = lap_y + rng.uniform(0.05, 0.2) * W
        cv.paint(Canvas.m_poly([(0, ptop), (W, ptop), (W, W), (0, W)]), car_col)
    if rider:
        hands = {
            "on_bar": (grip if grip is not None else np.array([cx + 0.1 * W, lap_y])) + rng.uniform(-5, 5, 2),
            "lap": np.array([cx + rng.choice([-1, 1]) * 0.08 * W, lap_y + 0.04 * W]),
            "raised": np.array([cx + rng.choice([-1, 1]) * 0.22 * W, head[1] - 0.12 * W]),
            "phone": np.array([cx + rng.uniform(-0.05, 0.05) * W, sh_y + 0.12 * W]),
            "side": np.array([cx + rng.choice([-1, 1]) * 0.2 * W, lap_y]),
        }
        hand_main = hands[arm_pose]
        for side in (-1, 1):
            sh = np.array([cx + side * shw * 0.95, sh_y + 0.01 * W])
            if (hand_main[0] - cx) * side >= 0 or arm_pose in ("on_bar", "phone"):
                hand = hand_main if (hand_main[0] - cx) * side >= 0 else np.array([cx + side * abs(hand_main[0] - cx), hand_main[1]])
            else:
                hand = np.array([cx + side * 0.08 * W, hands["lap"][1]])
            elbow = ik(sh, hand, 0.14 * W * s, 0.14 * W * s, bend=-side)
            cv.paint(Canvas.m_caps([sh, elbow], 0.03 * W * s * build), shirt * 0.95)
            cv.paint(Canvas.m_caps([elbow, hand], 0.025 * W * s), skin if rng.random() < 0.6 else shirt)
            cv.paint(Canvas.m_ellipse(hand, (0.022 * W * s, 0.022 * W * s)), skin)
        if arm_pose == "phone":
            h = hand_main
            cv.paint(Canvas.m_poly(rot([(h[0] - 7, h[1] - 14), (h[0] + 7, h[1] - 14), (h[0] + 7, h[1] + 4), (h[0] - 7, h[1] + 4)], h, rng.uniform(-30, 30))), np.float32([20, 20, 20]) * rng.uniform(0.5, 4))
    _occluders(cv, rng, meta, cond, cx, s, look, (cx, waist) if rider else None, occluded)
    return geo


def draw_side(cv, rng, meta, cond, s, cx, look, rider, arm_pose, belt_mode, lapbar, occluded) -> dict:
    geo: dict = {}
    build, skin, shirt, pants, seat_col = look["build"], look["skin"], look["shirt"], look["pants"], look["seat"]
    hip = np.array([cx - 0.06 * W * s, W * rng.uniform(0.58, 0.66)])
    recline = rng.uniform(4, 24)
    up = np.array([math.sin(math.radians(-recline)), -math.cos(math.radians(recline))])
    floor_y = hip[1] + 0.12 * W * s
    car_col = rand_color(rng, val=(30, 220))
    back_bot = hip + np.array([-0.05 * W * s, 0.03 * W * s])
    back_top = back_bot + up * 0.46 * W * s
    cv.paint(Canvas.m_caps([back_bot, back_top], 0.05 * W * s), seat_col)
    if rng.random() < 0.6:
        cv.paint(Canvas.m_caps([back_top + up * 0.02 * W, back_top + up * 0.09 * W * s], 0.045 * W * s), seat_col * rng.uniform(0.7, 1.2))
    cv.paint(Canvas.m_caps([hip + np.array([-0.05 * W * s, 0.035 * W * s]), hip + np.array([0.24 * W * s, 0.03 * W * s])], 0.035 * W * s), seat_col * rng.uniform(0.8, 1.1))
    knee = hip + np.array([0.24 * W * s, rng.uniform(-0.03, 0.01) * W])
    foot = knee + np.array([rng.uniform(-0.02, 0.06) * W, 0.2 * W * s])
    shoulder = hip + up * 0.26 * W * s + np.array([0.02 * W, 0])
    head = shoulder + up * 0.1 * W * s + np.array([0.025 * W, 0])
    geo["person_box"] = (min(hip[0], head[0]) - 0.08 * W * s, head[1] - 0.07 * W * s, max(foot[0], knee[0]) + 0.08 * W * s, foot[1] + 0.03 * W)
    torso = np.zeros((W, W), np.uint8)
    thigh_r = 0.05 * W * s * build
    if rider:
        cv.paint(Canvas.m_caps([hip, knee], thigh_r), pants)
        cv.paint(Canvas.m_caps([knee, foot], 0.04 * W * s * build), pants * rng.uniform(0.8, 1.1))
        cv.paint(Canvas.m_caps([foot, foot + np.array([0.06 * W * s, 0])], 0.022 * W * s), rand_color(rng, val=(20, 200)))
        torso = Canvas.m_caps([hip + up * 0.03 * W, shoulder], 0.06 * W * s * build)
        cv.paint(torso, shirt)
        cv.paint(Canvas.m_caps([shoulder, head], 0.022 * W * s), skin)
        cv.paint(Canvas.m_ellipse(head, (0.05 * W * s, 0.058 * W * s)), skin)
        cv.paint(Canvas.m_ellipse(head + np.array([-0.012 * W, -0.018 * W]) * s, (0.05 * W * s, 0.045 * W * s)), look["hair"])

    # ---- the belt (near-side anchor at the hip, buckle on top of the lap, seen edge-on)
    bw = look["bw_frac"] * 0.21 * W * s
    col = look["belt"]
    meta["belt_width_px"] = round(float(bw), 1)
    a = hip + np.array([-0.015 * W * s, 0.01 * W * s])
    lap_top = hip + np.array([rng.uniform(0.06, 0.1) * W * s, -(thigh_r if rider else -0.01 * W) - 0.2 * bw])
    if belt_mode == "behind":
        keep = cv2.bitwise_not(torso)
        e = hip + up * rng.uniform(0.12, 0.2) * W * s + np.array([-0.035 * W * s, 0])
        m = paint_strap(cv, rng, bezier(a, a + up * 0.05 * W + np.array([-0.02 * W, 0]), e), bw, col, keep)
        if m.sum() < 40 * 255:  # almost all behind the rider: nothing to see, draw hanging halves instead
            belt_mode = "hanging"
            meta["belt_mode"] = "hanging"
        else:
            cv.register("belt", m)
    if belt_mode == "buckled":
        pts = bezier(a, np.array([lap_top[0] - 0.01 * W, a[1] - 0.01 * W]), lap_top)
        m = paint_strap(cv, rng, pts, bw, col)
        bk, latch = draw_latched(cv, rng, lap_top + np.array([0.15 * bw, -0.15 * bw]), rng.uniform(-8, 8), bw * 0.9, col)
        cv.register("belt", m)
        cv.register("buckle", bk)
        cv.register("latch", latch)
    elif belt_mode == "hanging":
        e = a + np.array([rng.uniform(-0.01, 0.05) * W, rng.uniform(0.12, 0.2) * W])
        pts = bezier(a, a + np.array([0.03 * W, 0.05 * W]), e)
        m = paint_strap(cv, rng, pts, bw, col)
        is_tongue = rng.random() < 0.5
        piece = draw_tongue(cv, rng, e, _tangent(pts), bw) if is_tongue else draw_housing(cv, rng, e, _tangent(pts), bw, col)
        cv.register("belt", m)
        cv.register("tongue" if is_tongue else "buckle", piece)
    if belt_mode in ("hanging", "behind"):
        y = hip[1] - (thigh_r if rider else -0.01 * W)
        cv.register("lap", Canvas.m_caps([(hip[0] + 0.02 * W, y), (hip[0] + 0.13 * W * s, y)], 0.03 * W))

    # ---- in front
    if rng.random() < 0.3:  # car side wall
        top = hip[1] + rng.uniform(0.0, 0.07) * W
        cv.paint(Canvas.m_poly([(0, top), (W, top + rng.uniform(-10, 10)), (W, W), (0, W)]), car_col)
    else:
        cv.paint(Canvas.m_poly([(0, floor_y), (W, floor_y), (W, W), (0, W)]), car_col * 0.8)
    if rider:
        hands = {
            "lap": knee * 0.55 + hip * 0.45 + np.array([0, -0.05 * W]),
            "raised": head + np.array([rng.uniform(-0.02, 0.1) * W, -0.18 * W * s]),
            "phone": shoulder + np.array([0.15 * W * s, 0.07 * W * s]),
            "side": hip + np.array([0.02 * W, -0.02 * W]),
        }
        hand = hands.get(arm_pose, hands["lap"])
        elbow = ik(shoulder, hand, 0.14 * W * s, 0.14 * W * s, bend=1.0 if arm_pose != "raised" else -1.0)
        cv.paint(Canvas.m_caps([shoulder, elbow], 0.03 * W * s * build), shirt * rng.uniform(0.85, 1.05))
        cv.paint(Canvas.m_caps([elbow, hand], 0.026 * W * s), skin if rng.random() < 0.6 else shirt)
        cv.paint(Canvas.m_ellipse(hand, (0.024 * W * s, 0.02 * W * s)), skin)
        if arm_pose == "phone":
            ph = Canvas.m_poly(rot([(hand[0] - 5, hand[1] - 12), (hand[0] + 5, hand[1] - 12), (hand[0] + 5, hand[1] + 6), (hand[0] - 5, hand[1] + 6)], hand, rng.uniform(-40, 40)))
            cv.paint(ph, np.float32([20, 20, 20]) * rng.uniform(0.5, 4))
    _occluders(cv, rng, meta, cond, cx, s, look, tuple(lap_top) if rider else None, occluded)
    return geo


# --------------------------------------------------------------------------- labels


def decide_label(meta: dict, vis: dict[str, float]) -> str:
    """Final label from the intended label and the visible fractions in the final crop. Only ever returns the
    intended label or NOT_VISIBLE: it never produces BUCKLED from anything else."""
    label = meta["label"]
    belt = vis.get("belt", 0.0)
    if label in ("BUCKLED", "UNBUCKLED") and (meta.get("strap_src_px", 0.0) < MIN_STRAP_PX or meta.get("luma", 0.0) < MIN_LUMA):
        return "NOT_VISIBLE"  # too small or too dark to tell, whatever the belt is doing
    if label in ("BUCKLED", "UNBUCKLED") and meta.get("strap_area_px", 0) < MIN_STRAP_AREA:
        return "NOT_VISIBLE"  # only a sliver of strap in view
    con = meta.get("contrast", {})
    wash = meta.get("washed", {})
    if label in ("BUCKLED", "UNBUCKLED") and wash.get("belt", 0.0) > MAX_WASHED_BELT:
        return "NOT_VISIBLE"  # glare over the strap
    deciding = {"BUCKLED": ("buckle", "latch"), "UNBUCKLED": ("buckle", "tongue", "gap", "lap")}.get(label, ())
    if any(wash.get(k, 0.0) > MAX_WASHED for k in deciding):
        return "NOT_VISIBLE"  # glare over the buckle / the evidence of unbuckled
    if label in ("BUCKLED", "UNBUCKLED") and con.get("belt", 0.0) < MIN_BELT_CONTRAST:
        return "NOT_VISIBLE"  # strap blends into the clothes / seat
    if label == "BUCKLED" and max(con.get("buckle", 0.0), con.get("buckle_vs_strap", 0.0)) < MIN_BUCKLE_CONTRAST:
        return "NOT_VISIBLE"
    if label == "BUCKLED" and min(con.get(k, 0.0) for k in ("latch", "latch_vs_strap", "latch_vs_housing")) < MIN_LATCH_CONTRAST:
        return "NOT_VISIBLE"  # the tongue cannot be told apart: a housing on a strap looks the same unfastened
    if label == "BUCKLED" and meta.get("latch_src_area", 0.0) < MIN_LATCH_SRC_AREA:
        return "NOT_VISIBLE"
    if label == "BUCKLED" and meta.get("view") != "front":
        return "NOT_VISIBLE"  # side view: the buckle is seen edge-on, a fastened latch cannot be verified
    if label == "BUCKLED":
        ok = belt >= MIN_BELT_VIS and vis.get("buckle", 0.0) >= MIN_BUCKLE_VIS and vis.get("latch", 0.0) >= MIN_LATCH_VIS
    elif label == "UNBUCKLED":
        mode = meta.get("belt_mode")
        free_end = max(vis.get("tongue", 0.0), vis.get("buckle", 0.0))  # a loose tongue or empty housing
        if mode in ("draped", "near_miss", "lying"):  # the gap, both ends of it, and the strap must be seen
            ok = belt >= MIN_BELT_VIS and min(vis.get(k, 0.0) for k in ("gap", "tongue", "buckle")) >= MIN_EVIDENCE_VIS
        elif mode == "hanging":  # the strap, a free end and the empty lap must be seen
            ok = belt >= MIN_BELT_VIS and free_end >= MIN_EVIDENCE_VIS and vis.get("lap", 0.0) >= MIN_EVIDENCE_VIS
        elif mode == "sat_on":  # the strap, the buckle under the rider and the empty lap must be seen
            ok = belt >= MIN_BELT_VIS and vis.get("buckle", 0.0) >= MIN_EVIDENCE_VIS and vis.get("lap", 0.0) >= MIN_EVIDENCE_VIS
        else:  # behind: the strap stubs and the empty lap must be seen
            ok = belt >= MIN_BELT_VIS and vis.get("lap", 0.0) >= MIN_EVIDENCE_VIS
    else:
        ok = True
    if ok and label == "UNBUCKLED":  # the loose ends that prove it must be legible, not just in frame
        def legible(k: str) -> bool:
            return vis.get(k, 0.0) >= MIN_EVIDENCE_VIS and max(con.get(k, 0.0), con.get(f"{k}_vs_strap", 0.0)) >= MIN_BELT_CONTRAST
        mode = meta.get("belt_mode")
        if mode in ("draped", "near_miss", "lying"):
            ok = legible("tongue") and legible("buckle")
            if mode == "near_miss":  # a gap this small counts only when it is clearly there
                ok = ok and meta.get("gap_src_px", 0.0) >= MIN_GAP_SRC_PX
                ok = ok and min(con.get("gap_vs_tongue", 0.0), con.get("gap_vs_housing", 0.0)) >= MIN_BELT_CONTRAST
        elif mode == "hanging":
            ok = legible("tongue") or legible("buckle")
        elif mode == "sat_on":
            ok = legible("buckle")
    return label if ok else "NOT_VISIBLE"


def contrast(out: np.ndarray, mask: np.ndarray | None) -> float:
    """Local colour contrast (CIELAB delta E) of a part against what is right next to it, measured on the final
    image (after blur, noise and JPEG): per pixel of the visible part, the smoothed part colour vs the smoothed
    colour of a ring just outside it; the median over the part. 0 when the part is not visible."""
    if mask is None:
        return 0.0
    m = cv2.resize(mask.astype(np.float32), (out.shape[1], out.shape[0]), interpolation=cv2.INTER_AREA) > 0.5
    if m.sum() < 4:
        return 0.0
    mu = m.astype(np.uint8)  # ring 2 px wide, 1 px away from the part (skips the resampled edge blend)
    ring = (cv2.dilate(mu, np.ones((7, 7), np.uint8)) > 0) & ~(cv2.dilate(mu, np.ones((3, 3), np.uint8)) > 0)
    if ring.sum() < 4:
        return 0.0
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0

    def smooth(sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = sel.astype(np.float32)
        den = cv2.GaussianBlur(f, (0, 0), 2.0)
        return cv2.GaussianBlur(lab * f[..., None], (0, 0), 2.0) / np.maximum(den, 1e-6)[..., None], den

    fg, _ = smooth(m)
    bg, den = smooth(ring)
    sel = m & (den > 0.05)
    if sel.sum() < 4:
        return 0.0
    return float(np.median(np.linalg.norm(fg[sel] - bg[sel], axis=1)))


def contrast_vs_strap(out: np.ndarray, part: np.ndarray | None, strap: np.ndarray | None) -> float:
    """CIELAB colour difference between a part (the buckle) and the strap (or another part) right next to it (within ~4 px of
    the final image), both as visible in the final image. 0 when either is not visible."""
    if part is None or strap is None:
        return 0.0
    size = (out.shape[1], out.shape[0])
    p = cv2.resize(part.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5
    st = cv2.resize(strap.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5
    near = cv2.dilate(p.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    core = cv2.erode(p.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # skip the blended edge
    st = st & near & ~(cv2.dilate(p.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if core.sum() < 2 or st.sum() < 4:
        return 0.0
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return float(np.linalg.norm(lab[core].mean(0) - lab[st].mean(0)))


def washed(out: np.ndarray, mask: np.ndarray | None) -> float:
    """Share of a part's visible pixels that are blown out (every channel >= 235) in the final image."""
    if mask is None:
        return 0.0
    m = cv2.resize(mask.astype(np.float32), (out.shape[1], out.shape[0]), interpolation=cv2.INTER_AREA) > 0.5
    if m.sum() == 0:
        return 0.0
    return float((out[m].min(axis=1) >= 235).mean())


def finish(cv: Canvas, rng, meta: dict, cond: dict, geo: dict | None) -> tuple[np.ndarray, dict]:
    masks: dict = {}
    crop, vis, dark = R.camera(cv, rng, meta, cond, geo, masks)
    out = R.sensor(crop, rng, meta, cond, dark)  # before the label: its resolution and darkness count too
    meta["visible"] = {k: round(v, 3) for k, v in sorted(vis.items())}
    meta["contrast"] = {k: round(contrast(out, masks.get(k)), 1) for k in ("belt", "buckle", "tongue") if k in masks}
    if "belt" in masks:
        sm = cv2.resize(masks["belt"].astype(np.float32), (out.shape[1], out.shape[0]), interpolation=cv2.INTER_AREA)
        meta["strap_area_px"] = int((sm > 0.5).sum())
    meta["washed"] = {k: round(washed(out, m), 3) for k, m in sorted(masks.items())}
    for k in ("buckle", "tongue"):  # a metal part is legible if it stands out from its surroundings OR its strap
        if k in masks:
            meta["contrast"][f"{k}_vs_strap"] = round(contrast_vs_strap(out, masks.get(k), masks.get("belt")), 1)
    scale = meta["src_px"] / crop.shape[1]  # source pixels per crop pixel
    if "latch" in masks:
        latch = masks["latch"]
        housing = np.clip(masks["buckle"] - latch, 0.0, 1.0)
        bare = np.clip(masks["belt"] - masks["buckle"], 0.0, 1.0)  # the strap mask also runs on under the housing
        meta["contrast"]["latch"] = round(contrast(out, latch), 1)
        meta["contrast"]["latch_vs_strap"] = round(contrast_vs_strap(out, latch, bare), 1)
        meta["contrast"]["latch_vs_housing"] = round(contrast_vs_strap(out, latch, housing), 1)
        meta["latch_src_area"] = round(float(latch.sum()) * scale**2, 1)
    if meta.get("belt_mode") == "near_miss" and "gap" in masks:
        meta["contrast"]["gap_vs_tongue"] = round(contrast_vs_strap(out, masks["gap"], masks["tongue"]), 1)
        meta["contrast"]["gap_vs_housing"] = round(contrast_vs_strap(out, masks["gap"], masks["buckle"]), 1)
        meta["gap_src_px"] = round(meta["gap_px"] * scale, 2)
    if "belt_width_px" in meta:
        meta["strap_src_px"] = round(meta["belt_width_px"] * scale, 2)
    meta["luma"] = round(float(out.mean()), 1)
    new = decide_label(meta, vis)
    if new != meta["label"]:
        meta["label_changed_from"] = meta["label"]
        meta["label"] = new
    R.record_photos(cv, meta)
    meta["class"] = CLASSES.index(meta["label"])
    return out, meta


# --------------------------------------------------------------------------- CLI


def _work(args) -> list[dict]:
    seed, lo, hi, out, cond = args
    recs = []
    for i in range(lo, hi):
        img, meta = render(seed, i, cond)
        name = f"belt_{seed}_{i:06d}.jpg"
        meta["path"] = name
        meta["sha256"] = IO.write_new_image(Path(out) / name, img)
        recs.append(meta)
    return recs


def generate(n: int, seed: int, out: Path, cond: dict | None = None, workers: int = 2, step: int = 250) -> list[dict]:
    cond = IO.check_conditions({} if cond is None else cond, DEFAULT_COND)
    return R.run_jobs(_work, n, seed, Path(out), cond, workers, step, CLASSES)


def caption(r: dict) -> str:
    short = {"UNBUCKLED": "UNBUCK", "BUCKLED": "BUCKLED", "NOT_VISIBLE": "NOT_VIS"}[r["label"]]
    why = r.get("nv_mode") or r.get("belt_mode") or ""
    if r.get("label_changed_from"):
        why = f"{r['belt_mode']} hidden"
    return f"{short} {why}"


def contact_sheet(out: Path, path: Path, n: int = 100, cols: int = 10) -> list[dict]:
    """n crops in label rows (UNBUCKLED, BUCKLED, NOT_VISIBLE, about a third each), first ones of the run, each
    captioned with its label and sub-mode. Returns the records shown."""
    recs = [json.loads(x) for x in (out / "labels.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    quota = [n // 3 + (1 if i < n % 3 else 0) for i in range(3)]
    shown: list[dict] = []
    for c, q in zip(CLASSES, quota, strict=True):
        shown += [r for r in recs if r["label"] == c][:q]
    used = {r["idx"] for r in shown}  # a scarce class leaves room: fill it with more crops of the others
    shown += [r for r in recs if r["idx"] not in used][: n - len(shown)]
    shown.sort(key=lambda r: (CLASSES.index(r["label"]), r["idx"]))
    t = 128
    tiles = []
    for r in shown:
        im = cv2.resize(IO.load_record_image(out, r), (t, t))
        bar = np.zeros((18, t, 3), np.uint8)
        colr = {"UNBUCKLED": (80, 80, 255), "BUCKLED": (80, 255, 80), "NOT_VISIBLE": (220, 220, 220)}[r["label"]]
        cv2.putText(bar, caption(r)[:20], (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, colr, 1, cv2.LINE_AA)
        tiles.append(np.vstack([im, bar]))
    tiles += [np.zeros((t + 18, t, 3), np.uint8)] * ((-len(tiles)) % cols)
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    Path(path).write_bytes(IO.encode(np.vstack(rows), ".png"))
    return shown


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    ap.add_argument("--conditions", type=str, default="{}")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sheet", type=Path, default=None)
    a = ap.parse_args()
    recs = generate(a.n, a.seed, a.out, json.loads(a.conditions), a.workers)
    counts = {c: sum(r["label"] == c for r in recs) for c in CLASSES}
    modes: dict[str, int] = {}
    for r in recs:
        k = f"{r['label']}/{r.get('nv_mode') or r.get('belt_mode')}" + ("(hidden)" if r.get("label_changed_from") else "")
        modes[k] = modes.get(k, 0) + 1
    print(f"{len(recs)} crops -> {a.out}  {counts}")
    for k in sorted(modes):
        print(f"  {k}: {modes[k]}")
    sheet = a.sheet or (a.out / "contact_sheet.png")
    contact_sheet(a.out, sheet)
    print(f"contact sheet -> {sheet}")


if __name__ == "__main__":
    main()
