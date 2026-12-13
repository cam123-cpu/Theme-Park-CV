# sample_data/

## `synthetic_station.mp4` (generated, ~1.4 MB)

Created by `python sample_data/generate_synthetic_clip.py` (deterministic, seed 7; 640x360, 15 fps, 8 s).
It is drawn entirely with OpenCV primitives: a textured platform, a train car whose four seat bays
match the `platform_cam_1` calibration in `config/rides/demo_coaster.yaml`, abstract
rectangle-and-circle shapes sliding into two seats, a dark square moving across the platform floor, and a
lighting dip in the middle (to exercise `lighting_score`). It contains **no people and no real footage**.

**Be clear about what it shows:** YOLOX is trained on real photos (COCO). It will **not** detect people in
these drawings, so seats read EMPTY at confidence 0.6, below the occupancy threshold, so they show UNKNOWN/HOLD, and the circles may occasionally produce genuine
false positives (e.g. "sports ball"). That is real model output on unrealistic input, not a bug and not a
demo of accuracy. The clip exists to exercise capture, pacing, calibration overlays, health metrics
(fps, latency, dropped frames, lighting, occlusion), annotation, face-blur code paths and the
STALE/FAILED handling. Use it with `video_source: "sample:synthetic_station"`.

## Supplying your own clip

* Record it yourself with people who have agreed to be filmed (e.g. colleagues sitting in two or four
  chairs to imitate a row). Do **not** use copyrighted theme-park footage and do **not** use footage of
  identifiable members of the public.
* Put it here as `<name>.mp4` and use `video_source: "sample:<name>"`, or pass an absolute path, or upload
  it via `POST /api/video/upload`. A webcam works too: `video_source: "webcam:0"`.
* Calibrate: edit the seat regions of the video camera in the ride config (`platform_cam_1` in
  `demo_coaster.yaml`, or use `config/rides/webcam_bench.yaml` for a 1-row 2-seat bench). Polygons are in
  the camera's configured `width x height`; frames of other sizes are scaled automatically **only if the
  aspect ratio matches** (within 2 %). A clip with a different aspect (e.g. a 640x480 webcam against a
  1280x720 calibration) is reported as camera DEGRADED, "calibration resolution mismatch (frame WxH vs
  config WxH)", and every seat is UNKNOWN until you recalibrate for that resolution.
* Keep clips short and small; large files do not belong in git.
* Face blur is applied to every annotated frame when `privacy.face_blur: true` (default). It obscures, it
  never identifies. It only covers people the detector found (live person tracks plus raw person
  detections down to score 0.1); a person the detector never found is **not** blurred, and the frame says
  so. Without a working detector the whole frame is pixelated. Do not record bystanders.
