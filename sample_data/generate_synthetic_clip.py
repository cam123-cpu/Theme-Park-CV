"""Generate a short synthetic station clip for exercising the video pipeline.

The clip is drawn entirely with OpenCV primitives: a textured platform, a train
car with four seat bays matching the ``platform_cam_1`` calibration in
config/rides/demo_coaster.yaml, and abstract moving shapes (no people, no real
footage). A COCO detector is NOT expected to find people in these drawings;
the clip exists to exercise capture, calibration overlays, health metrics
(fps, lighting, occlusion), annotation and face-blur code paths.

Usage:
    python sample_data/generate_synthetic_clip.py [--out sample_data/synthetic_station.mp4]
        [--width 640 --height 360 --fps 15 --seconds 8 --seed 7]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

CAM_W, CAM_H = 1280, 720  # platform_cam_1 calibration space
SEATS = [(40, 200, 330, 620), (340, 200, 630, 620), (650, 200, 940, 620), (950, 200, 1240, 620)]


def make_background(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    sx, sy = w / CAM_W, h / CAM_H
    bg = np.zeros((h, w, 3), np.uint8)
    # gradient wall + tiled floor texture
    ys = np.linspace(90, 150, h, dtype=np.float32)[:, None]
    bg[:] = np.stack([ys + 10, ys + 5, ys], axis=2).astype(np.uint8).repeat(w, axis=1)
    floor_y = int(630 * sy)
    for x in range(0, w, max(8, int(40 * sx))):
        cv2.line(bg, (x, floor_y), (x, h), (70, 75, 80), 1)
    bg[floor_y:] = (bg[floor_y:].astype(np.int16) - 30).clip(0, 255).astype(np.uint8)
    # storage shelf
    cv2.rectangle(bg, (int(40 * sx), 0), (int(1240 * sx), int(120 * sy)), (60, 90, 120), -1)
    for i in range(6):
        x = int((60 + i * 200) * sx)
        cv2.rectangle(bg, (x, int(20 * sy)), (x + int(160 * sx), int(100 * sy)), (40, 60, 90), 2)
    # train car body + seat bays
    cv2.rectangle(bg, (int(20 * sx), int(180 * sy)), (int(1260 * sx), int(640 * sy)), (40, 40, 150), -1)
    for x1, y1, x2, y2 in SEATS:
        cv2.rectangle(bg, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), (35, 35, 35), -1)
        cv2.rectangle(bg, (int((x1 + 30) * sx), int((y1 + 20) * sy)), (int((x2 - 30) * sx), int((y1 + 200) * sy)), (60, 60, 60), -1)
    # restricted edge hatch
    for y in range(0, h, max(6, int(30 * sy))):
        cv2.line(bg, (0, y), (int(40 * sx), y + int(30 * sy)), (0, 200, 255), 2)
    # fixed texture so blocks are not perfectly uniform (keeps the occlusion metric meaningful)
    tex = rng.normal(0, 6, (h, w, 1)).astype(np.float32)
    return (bg.astype(np.float32) + tex).clip(0, 255).astype(np.uint8)


def render(frame_idx: int, n_frames: int, bg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = bg.shape[:2]
    sx, sy = w / CAM_W, h / CAM_H
    img = bg.copy()
    t = frame_idx / max(1, n_frames - 1)
    # Abstract "rider" shapes slide into seats 1 and 3 (ellipse + rectangle; not human-like).
    for k, seat in enumerate((0, 2)):
        x1, y1, x2, y2 = SEATS[seat]
        prog = float(np.clip((t - 0.15 * k) * 2.5, 0, 1))
        cx = int(((x1 + x2) / 2) * sx)
        top = int((y2 + 150 - prog * (y2 - y1 - 60 + 150)) * sy)
        color = (200, 150, 60) if k == 0 else (90, 170, 90)
        cv2.rectangle(img, (cx - int(70 * sx), top + int(60 * sy)), (cx + int(70 * sx), top + int(330 * sy)), color, -1)
        cv2.circle(img, (cx, top + int(30 * sy)), int(35 * sx), (150, 170, 200), -1)
    # A small object (a "bag" square) moves across the platform floor.
    ox = int((100 + 1000 * t) * sx)
    cv2.rectangle(img, (ox, int(650 * sy)), (ox + int(50 * sx), int(700 * sy)), (20, 20, 20), -1)
    # Lighting dip in the middle third (exercises lighting_score).
    if 0.55 < t < 0.7:
        img = (img.astype(np.float32) * 0.35).astype(np.uint8)
    noise = rng.normal(0, 3, img.shape).astype(np.float32)
    img = (img.astype(np.float32) + noise).clip(0, 255).astype(np.uint8)
    cv2.putText(img, f"SYNTHETIC TEST CLIP  f{frame_idx:03d}", (int(10 * sx) + 30, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def generate(out: Path, width: int = 640, height: int = 360, fps: int = 15, seconds: float = 8.0, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer for {out}")
    n = int(fps * seconds)
    bg = make_background(width, height, rng)
    for i in range(n):
        writer.write(render(i, n, bg, rng))
    writer.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "synthetic_station.mp4")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    p = generate(a.out, a.width, a.height, a.fps, a.seconds, a.seed)
    print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
