# Computer-vision pipeline (video mode)

Video mode uses real models on real frames and labels its output `MODEL_INFERENCE`. It is **decision
support only**: it never dispatches anything, and by design it will normally hold the station
(DECISIONS #12), because several required checks have no trained model and are reported UNKNOWN.

Code: `backend/app/vision/`. Entry points: `VideoSource(config, camera_id, source, loop=True)` (a
`FrameSource`) and `vision_status()`.

## 1. Architecture

```
 capture thread (_Capture)                    next_frame(now)  (caller's thread, <= max_process_fps)
 ─────────────────────────                    ─────────────────────────────────────────────────────
 cv2.VideoCapture(file | webcam)              latest unprocessed frame? no ─▶ None (or STALE/FAILED health obs)
 file: paced at native fps, loops             downscale to <= 960 px wide
 keeps only the latest frame ───────────────▶ YOLOX-Nano ONNX (onnxruntime CPU, 2 threads)
 counts frames, measures capture fps          ├─ persons ─▶ IoU tracker "p*" ─▶ seat assignment (calibration)
                                              │                                 ├─ MediaPipe pose (seated riders only)
                                              │                                 ├─ posture heuristics
                                              │                                 └─ restraint classifier (placeholder ⇒ UNKNOWN)
                                              ├─ articles ─▶ IoU tracker "o*" ─▶ COCO→ArticleClass (raw label kept)
                                              ├─ frame quality: lighting, near-uniform-block occlusion
                                              └─ FrameObservation (camera-config pixel space) + annotated JPEG
```

Module map:

| Module | Role |
|---|---|
| `detectors.py` | `Detector` protocol, `YoloxOnnxDetector`, `UnavailableDetector`, letterbox / grid decode / NMS, model registry |
| `taxonomy_map.py` | COCO label → `ArticleClass` (ARCHITECTURE §5.1); local copy so vision does not depend on `app.loose_articles` |
| `tracking.py` | greedy, label-aware IoU tracker (`max_age`, `min_hits`, ids `p1`, `o3`) |
| `calibration.py` | seat/zone/gate polygons scaled to the frame, point-in-polygon, foot point, overlap, seat assignment |
| `pose.py` | `PoseEstimator` protocol, `MediaPipePose`, `BBoxHeuristicPose`, `classify_posture` |
| `restraint.py` | `RestraintClassifier` protocol, `PlaceholderRestraintClassifier`, `OnnxRestraintClassifier` reference loader |
| `annotation.py` | face obscuring, overlays, HUD, "MODEL INFERENCE" watermark, JPEG |
| `pipeline.py` | `VideoSource` (capture thread, processing, health, controls) |
| `status.py` | `vision_status()` (file/import checks only, no model loading) |

### YOLOX details
Input `images` `[1,3,416,416]` float32, BGR, raw 0–255 (no normalisation). Letterbox: `r = min(416/h, 416/w)`,
resize, paste top-left on a canvas filled with 114. Output `output` `[1,3549,85]` = raw head output: we
grid-decode it (strides 8/16/32: `xy = (xy + grid) * stride`, `wh = exp(wh) * stride`), score = obj × class
(both already sigmoided in the export), divide boxes by `r`, then per-class NMS
(`cv2.dnn.NMSBoxesBatched`, IoU 0.45, score ≥ 0.3). Only `person` and the loose-article classes are kept.

### Seats
* Seat polygons come from the video camera in the ride config, scaled to the processed frame size.
* A confirmed person track is assigned to at most one seat by greedy max `overlap_fraction`
  (intersection / min(box area, seat area)) with a minimum of 0.35.
* **OCCUPIED**: assigned rider with detection confidence ≥ 0.5; `occupancy_conf` = the detector's confidence.
* **UNKNOWN**: an unconfirmed (first-frame) or low-confidence person overlaps the seat, or the detector is unavailable.
* **EMPTY**: nothing person-like overlaps the seat; confidence **0.6** (`PipelineSettings.empty_conf`), deliberately
  *below* `occupancy_min_conf` (0.7), so the domain reports occupancy **UNKNOWN → HOLD**. "The detector saw nobody"
  is never treated as proof that a seat is empty (DECISIONS #16).
* Seats without a polygon on this camera are omitted, so the domain reports them UNKNOWN ("seat not covered by camera").
* `occlusion_fraction` per seat = share of near-uniform blocks inside the seat polygon.

### Posture (heuristics, not a trained classifier)
Precedence STANDING > LEANING_OUT > SLUMPED > ARMS_RAISED > UPRIGHT.

| Posture | With MediaPipe keypoints (visibility ≥ 0.5) | bbox-only fallback |
|---|---|---|
| STANDING | bbox height > 1.2 × seat height and mean hip y in top 30 % of the seat region | bbox height > 1.5 × seat height |
| LEANING_OUT | > 35 % of upper-body keypoints (nose, shoulders, elbows, wrists) outside the seat polygon | > 35 % of bbox area outside the seat polygon |
| SLUMPED | nose below 60 % of seat height, or nose below the shoulders | bbox h/w < 0.8 and top below 45 % of seat height |
| ARMS_RAISED | a wrist above the nose | (not inferable) |

Confidence: MediaPipe = mean visibility of the upper-body keypoints (≤ 0.95),
`detail.posture_method="mediapipe"`. bbox fallback: capped at **0.6** (below `pass_min_conf` 0.8),
`detail.posture_method="bbox-heuristic"`, so the domain cannot treat it as a verified posture.

### Other observation fields
* **Restraint**: `PlaceholderRestraintClassifier` → always `UNKNOWN`, conf 0.0, `detail.restraint_model="placeholder-unknown"`.
  If `models/restraint_classifier.onnx` exists, `OnnxRestraintClassifier` is used (IO contract in `restraint.py`;
  top-1 below 0.8 → UNKNOWN).
* **Belt**: always `NOT_VISIBLE` (no model).
* **Articles**: COCO label mapped to `ArticleClass`; `raw_label`/`raw_confidence` preserved; `track_hint` = tracker id;
  `observed_location=UNKNOWN` (the loose-article engine derives location from zones/association).
* **Persons not in a seat**: `role=UNKNOWN`, `gesture=NONE`. There is no operator identification and no gesture
  model, so `operator.visual_check` stays UNKNOWN.
* **Gates**: none observed (the domain marks them UNKNOWN).
* **Train**: `present=True, aligned=False, confidence=0.0`. Alignment is not measured, so `station.train_alignment` holds.
* **Geometry**: all bboxes/keypoints in observations are in the camera config's pixel space (e.g. 1280×720 for
  `platform_cam_1`), regardless of the actual or downscaled frame size. The annotated JPEG is in frame space.
* **loading_complete**: false until `apply_control({"type":"begin_checks"})` (or
  `{"type":"operator_action","action_type":"BEGIN_CHECKS"}`); reset to false when the station reports
  DISPATCHING/CYCLE_RUNNING/UNLOADING, so every cycle needs a fresh BEGIN_CHECKS. `{"type":"begin_loading"}`
  also resets it (and the trackers). Simulator-only commands return `{"ok": false, ...}`.

### Health
| Field | How |
|---|---|
| `fps` | processed-frame rate over the last 20 frames (before 3 frames: capture fps capped by the budget) |
| `inference_latency_ms` | detector wall time for the frame |
| `dropped_frames` | captured frames never processed (overwritten by newer frames) |
| `lighting_score` | mean luminance of a 160-px thumbnail / 100, clipped to 0..1 (washed-out > 235 also scores low) |
| `global_occlusion` | fraction of 10×10 thumbnail blocks with std < 2 (lens cap, blocked view) |
| `status` | OK; DEGRADED if lighting/occlusion/fps outside `system_health`; STALE when no new frame for > `stale_frame_timeout_ms` (health-only observation, seats empty, `frame_timestamp` = last real frame); FAILED when the source cannot be opened or gives no frames within 5 s |
| `model_available` | false with `UnavailableDetector` or if the detector throws on a frame |

When no new frame is available `next_frame` returns `None`; the RunManager re-evaluates the last observation
and the freshness rule turns a dead feed into FAULT. `frame_timestamp` is expressed on the run clock as
`now − (wall age of the frame)`.

### Privacy
Faces are obscured before overlays are drawn (pixelate + blur). Sources: the OpenCV Haar cascade **if the
installed OpenCV ships it** — `opencv-python-headless` 5.x on this machine has neither `cv2.CascadeClassifier`
nor the cascade XML files, so this path is inactive here — then the head keypoints (nose/eyes/ears/mouth)
when pose ran, and always a head region covering the top 32 % of every person box. Detection only; no
recognition, no embeddings, nothing stored about identity.

## 2. Models and licenses

| Model | License | URL | Status |
|---|---|---|---|
| YOLOX-Nano ONNX 0.1.1rc0 | Apache-2.0 | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx | **real**, default |
| YOLOX-S ONNX 0.1.1rc0 | Apache-2.0 | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx | real, optional (used only if nano is absent) |
| MediaPipe Pose Landmarker lite | Apache-2.0 | https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task | real, optional |
| Restraint classifier | - | none | **placeholder** (always UNKNOWN) |
| Belt, gate, train alignment, operator gesture | - | none | **not implemented** (NOT_VISIBLE / unobserved) |

Ultralytics YOLO is deliberately not used (AGPL-3.0, DECISIONS #3). MediaPipe is installed with `--no-deps`
(DECISIONS #4). SHA-256 values are pinned in `scripts/download_models.py` and listed in `models/README.md`.

## 3. Real vs placeholder

| Real (actual model output / measurement) | Heuristic (labelled) | Placeholder / not observed |
|---|---|---|
| person and article detections, confidences | posture rules on keypoints / boxes | restraint (UNKNOWN 0.0) |
| IoU track ids | EMPTY confidence 0.6 (below occupancy threshold) | belt (NOT_VISIBLE) |
| MediaPipe keypoints | lighting and occlusion scores | gates, train alignment, operator gesture |
| fps, latency, dropped frames, stale/failed detection | head-region face obscuring | |

## 4. Offline behaviour
* No weights → `UnavailableDetector`: no detections, `health.model_available=false`, error text with
  `python scripts/download_models.py`. The domain raises `model.health` FAULT. Seats are reported with
  confidence 0.0, never as a confident EMPTY.
* No `onnxruntime`, corrupt ONNX file → same path, with the reason in `error`.
* No MediaPipe or no pose model → `BBoxHeuristicPose` (confidence ≤ 0.6).
* `download_models.py` offline → clear error, exit code 1, nothing half-written (downloads land in `.part`
  and are verified before being moved).
* Simulator mode never touches any of this.

## 5. Performance measured on this machine
Windows 11, 8 logical CPUs, no GPU, Python 3.13, onnxruntime 1.32 CPU, 960×540 frame, measured 2026-12-13
while other agents were also using the machine (so treat as indicative):

| Stage | Median | p90 |
|---|---|---|
| YOLOX-Nano detect (letterbox + inference + decode + NMS), 2 threads (pipeline default) | 13.9 ms | 15.2 ms |
| YOLOX-Nano detect, 4 threads | 10.7 ms | 12.6 ms |
| YOLOX-S detect (640×640), 2 threads | 378 ms | 410 ms |
| MediaPipe pose lite, one rider crop | 24.0 ms | 34.4 ms |
| Whole `next_frame` (nano + tracking + quality + annotation + JPEG, no riders found) | ~31–38 ms | - |

The pipeline processes at most 10 fps (`PipelineSettings.max_process_fps`) and observed ~9.7 fps on the
15-fps synthetic clip. Pose costs ~24 ms per seated rider (capped at 6 riders/frame), so a fully loaded
4-seat camera is roughly 14 + 4×24 + ~15 ≈ 125 ms/frame, i.e. ~8 fps. YOLOX-S is too slow for the
10 Hz loop on this CPU.

## 6. Limitations (read before demoing)
* **No restraint model** ⇒ video mode holds on every occupied seat's restraint check. This is intentional.
* **Missed person ⇒ seat unverifiable.** A rider the detector misses (occluded, unusual viewpoint, low light)
  yields EMPTY at confidence 0.6, below `occupancy_min_conf` 0.7, so the seat is UNKNOWN and holds dispatch.
  Video mode therefore can never positively clear an empty seat. The synthetic clip shows this (drawn
  "riders" are not people).
* COCO was not trained on ride vehicles, restraints or overhead station views. Accuracy on real station footage
  is unknown; no accuracy is claimed. Small articles (phones, keys) at platform-camera distances are often missed.
* COCO has no hat, keys, sunglasses, camera or clothing class.
* The tracker is IoU-only: fast motion or long occlusions create new ids; ids never encode identity.
* Occlusion metric = near-uniform blocks. A plain wall reads as "occluded", a textured blocker does not.
* The posture heuristics have hand-picked thresholds and no evaluation data.
* Calibration is a placeholder until someone draws the seat polygons for a real camera.
* Face obscuring is a head-region heuristic here (no Haar cascade in OpenCV 5 headless); faces outside detected
  person boxes are not blurred.
