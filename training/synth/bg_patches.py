"""Cut background patches out of the demo clips for synthetic compositing.

Run with the BACKEND venv (it uses the backend's YOLOX-Nano detector, ONNX only):

    .venv/Scripts/python training/synth/bg_patches.py --out data/synth/<new folder> [--per-clip 220] [--seed 0]

For each clip in sample_data/*.mp4 (the derived demo clips; licenses in data/clips/*.LICENSE.txt
and docs/DATA_SOURCES.md) frames are sampled evenly, scaled to 960 px wide like the pipeline,
and YOLOX-Nano person boxes (score >= 0.10, i.e. far below the station threshold, padded 25 %)
are masked out. Random square patches that do not touch a masked pixel are written to
<out>/<clip>_<n>.jpg (gitignored). The detector misses people, so the patches are NOT guaranteed to be free of
people: they stay local and are only used as backgrounds for synthetic training crops.

Clips that any manifest tests on are skipped (--allow-eval-clips takes them, and the renderer then refuses the
folder unless it is told the same). The folder must be new or empty, so a stricter second pass can never leave
rejected patches of the first one behind. patches.json lists the accepted files, with clip and sha256; the
renderers use nothing else.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import synth_io as IO  # noqa: E402

from app.vision.detectors import YoloxOnnxDetector  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-clip", type=int, default=220)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    ap.add_argument("--allow-eval-clips", action="store_true", help="also use clips that a manifest tests on")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    held_out = set() if a.allow_eval_clips else IO.eval_clips()
    IO.start_output(a.out)
    listed: list[dict] = []
    det = YoloxOnnxDetector(REPO / "models" / "yolox_nano.onnx", score_threshold=0.10, person_score_threshold=0.10)
    total = 0
    for clip in sorted((REPO / "sample_data").glob("*.mp4")):
        if clip.stem.startswith("synthetic"):
            continue  # rendered demo clip, not a real background
        if clip.stem in held_out:
            print(f"{clip.stem}: skipped, a manifest tests on this clip")
            continue
        cap = cv2.VideoCapture(str(clip))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        got = 0
        for fi in np.linspace(0, max(0, n - 1), a.frames).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            if w > 960:
                frame = cv2.resize(frame, (960, round(h * 960 / w)), interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]
            mask = np.zeros((h, w), np.uint8)
            for d in det.detect(frame):
                if d.label != "person":
                    continue
                x1, y1, x2, y2 = d.bbox
                px, py = 0.25 * (x2 - x1), 0.25 * (y2 - y1)
                cv2.rectangle(mask, (int(x1 - px), int(y1 - py)), (int(x2 + px), int(y2 + py)), 255, -1)
            integral = cv2.integral(mask // 255)
            want = a.per_clip // a.frames + 1
            for _ in range(want * 8):
                if want <= 0:
                    break
                s = int(rng.integers(64, min(260, h, w)))
                x, y = int(rng.integers(0, w - s + 1)), int(rng.integers(0, h - s + 1))
                if integral[y + s, x + s] - integral[y, x + s] - integral[y + s, x] + integral[y, x] > 0:
                    continue
                patch = frame[y : y + s, x : x + s]
                if float(patch.std()) < 6.0:
                    continue  # flat sky / letterbox: useless as texture
                name = f"{clip.stem}_{got:04d}.jpg"
                listed.append({"name": name, "clip": clip.stem, "sha256": IO.write_new_image(a.out / name, patch, 92)})
                got += 1
                want -= 1
        print(f"{clip.stem}: {got} patches")
        total += got
    IO.write_json_atomic(a.out / IO.PATCH_LIST, json.dumps({"patches": listed}, indent=1))
    (a.out / IO.MARKER).unlink()
    print(f"total {total} -> {a.out}")


if __name__ == "__main__":
    main()
