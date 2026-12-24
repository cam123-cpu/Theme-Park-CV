"""End-to-end restraint outputs on the demo clips (per-seat / per-rider state over time; stability).

Run with the BACKEND venv (ONNX only, uses the app's own classifier class incl. the safety gate):

    .venv/Scripts/python training/eval/eval_clips.py --model models/restraint_classifier.onnx --name final

Two modes, both at --fps samples per second on the pipeline's processed frame (<= 960 px wide):
  * seat mode (clips with a ride config: cc_i305_station): the seat-region bbox crop exactly as
    VideoSource._crop cuts it, for every seat of the video camera;
  * rider mode (all clips): YOLOX-Nano person boxes (score >= 0.4) expanded like the dataset's
    rider crops (+12 % sides, +25 % below), linked over time by IoU.
Reported per clip: reported-state histogram (after the gate / cap) and raw top-1 histogram,
flips per track-minute of the raw top-1 and of the reported state, mean top-1 probability.
There is no frame-level ground truth for these clips: this measures behaviour and stability, not
accuracy (except that every restraint visible in these clips is, as far as we can tell, closed).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "training"))

from train.safe_io import public_path, run_name  # noqa: E402

from app.vision.detectors import YoloxOnnxDetector  # noqa: E402
from app.vision.restraint import OnnxRestraintClassifier  # noqa: E402

SEAT_CONFIGS = {"cc_i305_station": ("config/rides/clip_cc_i305_station.yaml", "clip_i305_platform")}


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def frames(path: Path, fps: float):
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / fps)))
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            h, w = f.shape[:2]
            if w > 960:
                f = cv2.resize(f, (960, round(h * 960 / w)), interpolation=cv2.INTER_AREA)
            yield i / src_fps, f
        i += 1


def stats(seqs: dict[str, list[tuple[float, str, str, float]]]) -> dict:
    rep, raw = Counter(), Counter()
    flips_raw = flips_rep = 0
    dur = 0.0
    conf = []
    for seq in seqs.values():
        for _, r, w, c in seq:
            rep[r] += 1
            raw[w] += 1
            conf.append(c)
        flips_raw += sum(1 for a, b in zip(seq, seq[1:], strict=False) if a[2] != b[2])
        flips_rep += sum(1 for a, b in zip(seq, seq[1:], strict=False) if a[1] != b[1])
        if len(seq) > 1:
            dur += seq[-1][0] - seq[0][0]
    mins = max(dur / 60.0, 1e-9)
    return {"tracks": len(seqs), "observations": sum(rep.values()), "reported": dict(rep), "raw_top1": dict(raw),
            "raw_flips_per_track_min": round(flips_raw / mins, 2) if dur else None,
            "reported_flips_per_track_min": round(flips_rep / mins, 2) if dur else None,
            "mean_top1_prob": round(float(np.mean(conf)), 3) if conf else None}


def classify(clf: OnnxRestraintClassifier, crop: np.ndarray) -> tuple[str, str, float]:
    st, _ = clf.classify(crop)
    p = clf.probabilities(crop)
    return st.value, clf.classes[int(p.argmax())].value, float(p.max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=REPO / "models" / "restraint_classifier.onnx")
    ap.add_argument("--name", type=run_name, required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    a = ap.parse_args()
    clf = OnnxRestraintClassifier(a.model if a.model.is_absolute() else REPO / a.model)
    det = YoloxOnnxDetector(REPO / "models" / "yolox_nano.onnx", score_threshold=0.4, num_threads=4)
    report = {"name": a.name, "model": public_path(a.model), "gate": clf.gate.reason, "gated": clf.gate.passed, "fps": a.fps, "clips": {}}
    for clip in sorted((REPO / "sample_data").glob("cc_*.mp4")):
        seat_seqs: dict[str, list] = {}
        rider_seqs: dict[str, list] = {}
        tracks: dict[str, tuple] = {}
        nid = 0
        polys = None
        if clip.stem in SEAT_CONFIGS:
            cfg_path, cam_id = SEAT_CONFIGS[clip.stem]
            cfg = yaml.safe_load((REPO / cfg_path).read_text(encoding="utf-8"))
            cam = next(c for c in cfg["cameras"] if c["camera_id"] == cam_id)
            polys = {sid: (np.array(pts, float), cam["width"], cam["height"]) for sid, pts in cam["seat_regions"].items()}
        for t, f in frames(clip, a.fps):
            h, w = f.shape[:2]
            if polys:
                for sid, (pts, cw, ch) in polys.items():
                    q = pts * [w / cw, h / ch]
                    x1, y1 = int(max(0, q[:, 0].min())), int(max(0, q[:, 1].min()))
                    x2, y2 = int(min(w, q[:, 0].max())), int(min(h, q[:, 1].max()))
                    seat_seqs.setdefault(sid, []).append((t, *classify(clf, f[y1:y2, x1:x2])))
            boxes = [d.bbox for d in det.detect(f) if d.label == "person" and d.confidence >= 0.4]
            used = set()
            for b in boxes:
                best, bid = 0.3, None
                for tid, (tb, last) in tracks.items():
                    if tid in used or t - last > 2.0 / a.fps + 0.01:
                        continue
                    v = iou(b, tb)
                    if v > best:
                        best, bid = v, tid
                if bid is None:
                    bid, nid = f"r{nid}", nid + 1
                used.add(bid)
                tracks[bid] = (b, t)
                x1, y1, x2, y2 = b
                bw, bh = x2 - x1, y2 - y1
                cx1, cx2 = int(max(0, x1 - 0.12 * bw)), int(min(w, x2 + 0.12 * bw))
                cy1, cy2 = int(max(0, y1)), int(min(h, y2 + 0.25 * bh))
                if cx2 - cx1 < 16 or cy2 - cy1 < 16:
                    continue
                rider_seqs.setdefault(bid, []).append((t, *classify(clf, f[cy1:cy2, cx1:cx2])))
        entry = {"rider_mode": stats({k: v for k, v in rider_seqs.items() if len(v) >= 3})}
        if polys:
            entry["seat_mode"] = stats(seat_seqs)
            entry["seat_timelines"] = {sid: "".join(s[1][0] for s in seq) for sid, seq in seat_seqs.items()}
            entry["seat_timelines_raw_top1"] = {sid: "".join(s[2][0] for s in seq) for sid, seq in seat_seqs.items()}
        report["clips"][clip.stem] = entry
        print(clip.stem, json.dumps(entry["rider_mode"]), flush=True)
        if polys:
            print("  seats", json.dumps(entry["seat_mode"]), flush=True)
    out = REPO / "training" / "eval" / "reports" / f"clips_{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
