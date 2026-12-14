"""Crops from the 7 licensed demo clips (sample_data/cc_*.mp4; licenses in data/clips/manifest.json).

  restraint task  coaster clips: YOLOX-Nano rider boxes every ``--every`` s (+12 % sides, +25 %
                  below, same geometry as fetch_commons.py) and, for cc_i305_station, the
                  approximate seat polygons of config/rides/clip_cc_i305_station.yaml (camera
                  clip_i305_platform) at clip time 15-22 s where they fit.
  phone task      every clip: MediaPipe Pose (backend/app/vision/pose.py) on each person box;
                  the wrist crop is computed exactly like the live pipeline
                  (app.vision.augment.wrist_crop_regions: one square per person around the
                  visible wrists, side = max(48, 0.45 * person height, wrist spread + 24)).

All crops of one clip share parent_image_id "clip:<id>" so a clip never spans splits; these
are reserved for the TEST split (real ride / transit imagery). Labels start as null.

Usage: .venv/Scripts/python training/data/extract_clips.py [--every 1.0]
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
from common import REPO, add_backend_to_path, log, make_record, merge_records, save_crop

COASTER_CLIPS = ("cc_ttd_prestage", "cc_i305_station", "cc_gatekeeper_dispatch")
I305_SEAT_WINDOW = (15.0, 22.0)
TILED_CLIPS = ("cc_ttd_prestage", "cc_gatekeeper_dispatch", "cc_bleachers_rows", "cc_subway_phones")


def _load_seat_polys() -> dict[str, list[list[int]]]:
    import yaml

    cfg = yaml.safe_load((REPO / "config/rides/clip_cc_i305_station.yaml").read_text(encoding="utf-8"))
    cam = next(c for c in cfg["cameras"] if c["camera_id"] == "clip_i305_platform")
    return cam["seat_regions"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=float, default=1.0)
    a = ap.parse_args()
    add_backend_to_path()
    from app.vision.augment import merge_detections, tiled_detect, wrist_crop_regions
    from app.vision.detectors import YoloxOnnxDetector
    from app.vision.pose import MEDIAPIPE_LANDMARKS, MediaPipePose

    det = YoloxOnnxDetector(REPO / "models/yolox_nano.onnx", keep_labels=frozenset({"person"}), score_threshold=0.4,
                            person_score_threshold=0.4, num_threads=2)  # fmt: skip
    pose = MediaPipePose(REPO / "models/pose_landmarker_lite.task")
    li, ri = MEDIAPIPE_LANDMARKS.index("left_wrist"), MEDIAPIPE_LANDMARKS.index("right_wrist")
    clips = {
        c["id"]: c
        for c in json.loads((REPO / "data/clips/manifest.json").read_text(encoding="utf-8"))["clips"]
    }
    seat_polys = _load_seat_polys()
    rest_recs, phone_recs = [], []
    for cid, c in clips.items():
        path = REPO / "sample_data" / f"{cid}.mp4"
        if not path.is_file():
            log(f"missing {path}; run scripts/fetch_clips.py")
            continue
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(round(fps * a.every)))
        base = dict(source="clip", source_url=c["source_page_url"], image_url=c["file_url"], author=c["author"],
                    license=c["license"]["name"], license_url=c["license"]["url"], parent_image_id=f"clip:{cid}",
                    attribution=c.get("attribution"), split=None)  # fmt: skip
        n_r = n_p = 0
        for fi in range(0, nframes, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                break
            t = fi / fps
            H, W = frame.shape[:2]
            dets = det.detect(frame)
            if cid in TILED_CLIPS:  # small, dense riders/people: add the live pipeline's tiled pass
                dets = merge_detections(dets, tiled_detect(det, frame, cols=3))
            persons = [d for d in dets if d.label == "person" and d.confidence >= 0.4]
            if cid in COASTER_CLIPS:
                for k, d in enumerate(persons):
                    x1, y1, x2, y2 = d.bbox
                    bw, bh = x2 - x1, y2 - y1
                    if min(bw, bh) < 40:
                        continue
                    box = (
                        max(0, int(x1 - 0.12 * bw)),
                        max(0, int(y1 - 0.05 * bh)),
                        min(W, int(x2 + 0.12 * bw)),
                        min(H, int(y2 + 0.25 * bh)),
                    )
                    rid = f"clip_{cid}_t{t:06.2f}_p{k}"
                    sha = save_crop(frame, box, f"data/train/restraint/clips/{rid}.jpg")
                    if sha:
                        rest_recs.append(make_record(id=rid, path=f"data/train/restraint/clips/{rid}.jpg", task="restraint", label=None,
                                                     label_source=None, sha256=sha, clip_time_s=round(t, 2), crop_method="yolox_nano person box (+12% sides, +25% below)",
                                                     det_conf=round(d.confidence, 3), **base))  # fmt: skip
                        n_r += 1
                if cid == "cc_i305_station" and I305_SEAT_WINDOW[0] <= t <= I305_SEAT_WINDOW[1]:
                    for seat, poly in seat_polys.items():
                        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
                        rid = f"clip_{cid}_t{t:06.2f}_{seat}"
                        sha = save_crop(
                            frame,
                            (min(xs), min(ys), max(xs), max(ys)),
                            f"data/train/restraint/clips/{rid}.jpg",
                        )
                        if sha:
                            rest_recs.append(make_record(id=rid, path=f"data/train/restraint/clips/{rid}.jpg", task="restraint", label=None,
                                                         label_source=None, sha256=sha, clip_time_s=round(t, 2), seat_id=seat,
                                                         crop_method="approx seat polygon bbox (clip_cc_i305_station.yaml)", **base))  # fmt: skip
                            n_r += 1
            if cid == "cc_phone_in_hand":  # hands close-up: the person is rarely detected whole
                s_ = min(H, W)
                pid = f"clip_{cid}_t{t:06.2f}_centre"
                sha = save_crop(
                    frame,
                    ((W - s_) // 2, (H - s_) // 2, (W + s_) // 2, (H + s_) // 2),
                    f"data/train/phone/clips/{pid}.jpg",
                )
                if sha:
                    phone_recs.append(make_record(id=pid, path=f"data/train/phone/clips/{pid}.jpg", task="phone", label=None, label_source=None,
                                                  sha256=sha, clip_time_s=round(t, 2), crop_method="centre square of frame (hands close-up)", **base))  # fmt: skip
                    n_p += 1
            # wrist crops (phone task), live-pipeline geometry
            plist = []
            for k, d in enumerate(persons):
                if min(d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1]) < 48:
                    continue
                kps = pose.estimate(frame, d.bbox)
                if not kps:
                    continue
                pts = [(0.0, 0.0, 0.0)] * 17
                pts[9] = (kps[li].x, kps[li].y, kps[li].confidence)
                pts[10] = (kps[ri].x, kps[ri].y, kps[ri].confidence)
                plist.append((str(k), d.bbox, pts))
            for tid, (x1, y1, x2, y2) in wrist_crop_regions(plist, (W, H)):
                if min(x2 - x1, y2 - y1) < 40:
                    continue
                pid = f"clip_{cid}_t{t:06.2f}_w{tid}"
                sha = save_crop(
                    frame, (x1, y1, np.ceil(x2), np.ceil(y2)), f"data/train/phone/clips/{pid}.jpg"
                )
                if sha:
                    phone_recs.append(make_record(id=pid, path=f"data/train/phone/clips/{pid}.jpg", task="phone", label=None, label_source=None,
                                                  sha256=sha, clip_time_s=round(t, 2), crop_method="app.vision.augment.wrist_crop_regions (MediaPipe wrists)",
                                                  **base))  # fmt: skip
                    n_p += 1
        cap.release()
        log(f"{cid}: {n_r} restraint crops, {n_p} wrist crops")
    pose.close()
    merge_records("restraint", rest_recs, replace_source="clip")
    merge_records("phone", phone_recs, replace_source="clip")
    log(f"total: {len(rest_recs)} restraint, {len(phone_recs)} phone crops from clips")


if __name__ == "__main__":
    main()
