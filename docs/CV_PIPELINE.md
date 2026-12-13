# Computer-vision pipeline (video mode)

Video mode uses real models on real frames and labels its output `MODEL_INFERENCE`. It is **decision
support only**: it never dispatches anything, and by design it **cannot reach a dispatchable CLEAR**
(DECISIONS #12): restraint, belt, gates, train alignment and the operator gesture have no model, are
reported UNKNOWN on every frame, and the evaluator refuses to override unobserved values or the
operator's visual check.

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
                                              ├─ articles ─▶ COCO→ArticleClass ─▶ IoU tracker "o*" keyed on class (raw label voted)
                                              ├─ frame quality: lighting, near-uniform-block occlusion
                                              └─ FrameObservation (camera-config pixel space) + annotated JPEG
```

Capture-side input bounds (decompression-bomb guard, pen test): right after `cv2.VideoCapture` opens, the
header's `CAP_PROP_FRAME_WIDTH/HEIGHT` are checked against `PipelineSettings.max_source_width` /
`max_source_height` (4096) and `max_source_pixels` (4096×2160 ≈ 8.8 MP). An oversized source is refused before
any frame is decoded: camera `FAILED` with `error = "video source refused: resolution WxH exceeds limit ...
(header)"`, which the domain turns into a SYSTEM_HEALTH FAULT. Headers can lie or be missing (0 = unknown), so
every decoded frame's shape is checked too; an oversized frame is dropped (never published to the pipeline) and
the capture fails with `"... (decoded frame)"`. File sources open with `CAP_PROP_N_THREADS =
decode_threads` (2) because each FFmpeg decoder thread holds its own frame buffers. The capture→pipeline
hand-off is a single slot (latest frame only), so frames never queue up. Measured with
`VideoSource` on the pen-test clips (peak working set of the process, fake detector, 4–6 s):

| Clip | Before | After |
|---|---|---|
| 320×240 control | 63 MB, processed | 59 MB, processed |
| 4096×2160 (largest allowed) | - | 251 MB, processed (downscaled to 960 px) |
| 4000×4000 (1.6 MB file) | 631 MB, processed | 66 MB, FAILED (refused from header) |
| 8000×8000 (1.4 MB file) | 2196 MB, processed | 107 MB, FAILED (refused from header) |

Module map:

| Module | Role |
|---|---|
| `onnx_guard.py` | refuses ONNX models with external data (stdlib protobuf walk); loaders pass the checked bytes to onnxruntime |
| `detectors.py` | `Detector` protocol, `YoloxOnnxDetector`, `UnavailableDetector`, letterbox / grid decode / NMS, model registry with verification + fallback |
| `model_table.py` | pinned model table (URL, size, SHA-256, name, version), shared with `scripts/download_models.py` |
| `taxonomy_map.py` | thin re-export; the single COCO → `ArticleClass` mapping is `app.loose_articles.taxonomy.map_detector_label` |
| `tracking.py` | greedy, label-aware IoU tracker (`max_age`, `min_hits`, ids `p1`, `o3`, confidence-weighted raw-label vote) |
| `calibration.py` | seat/zone/gate polygons scaled to the frame, point-in-polygon, foot point, overlap, seat assignment |
| `pose.py` | `PoseEstimator` protocol, `MediaPipePose`, `BBoxHeuristicPose`, `classify_posture` |
| `restraint.py` | `RestraintClassifier` protocol, `PlaceholderRestraintClassifier`, `OnnxRestraintClassifier` reference loader |
| `annotation.py` | face obscuring, overlays, HUD, "MODEL INFERENCE" watermark, JPEG |
| `pipeline.py` | `VideoSource` (capture thread, processing, health, controls) |
| `status.py` | `vision_status()` (file size + SHA-256 against the pinned table, import checks; no model loading) |

### YOLOX details
Input `images` `[1,3,416,416]` float32, BGR, raw 0–255 (no normalisation). Letterbox: `r = min(416/h, 416/w)`,
resize, paste top-left on a canvas filled with 114. Output `output` `[1,3549,85]` = raw head output: we
grid-decode it (strides 8/16/32: `xy = (xy + grid) * stride`, `wh = exp(wh) * stride`), score = obj × class
(both already sigmoided in the export), divide boxes by `r`, then NMS (`cv2.dnn.NMSBoxesBatched`, IoU 0.45)
grouped by **mapped article class** (class-agnostic within an ArticleClass, so a cup and a bottle box on one
object collapse to one), persons separately. Score ≥ 0.3, except persons, which are kept down to **0.1** for
face blur only (the pipeline tracks persons only at ≥ 0.3). Only `person` and the COCO labels that
`app.loose_articles.taxonomy.map_detector_label` maps to an ArticleClass are kept.

### Model verification
`model_table.py` pins URL, size, SHA-256, reported name and version for every model; `download_models.py`
loads the same table. `create_detector` and `vision_status` verify size + SHA-256 (memoised on
path/size/mtime) before trusting a file: a truncated or corrupt `yolox_nano.onnx` is reported
`model_available: false` with the reason, and `create_detector` skips it and falls back to the next verified
model (`yolox_s.onnx`) if one loads; the fallback is noted in `health.error`. The reported model version comes
from the table, never from the filename. `CTD_ALLOW_UNVERIFIED_MODELS=1` lets you use an unpinned file; it is
then reported with version `unverified`. The pose model is verified the same way.

**ONNX external data is always refused** (`onnx_guard.py`), verified or not, and **including with
`CTD_ALLOW_UNVERIFIED_MODELS=1`**: a tensor with `data_location=EXTERNAL` or `external_data` entries (in graph
initializers, sparse initializers, node attributes, subgraphs or model-local functions) would make
onnxruntime open a file path chosen by the model file. A model that cannot be parsed is refused too (fail
closed). The detector and the restraint classifier hand the *checked bytes* to `InferenceSession`, not the
path, so the file cannot change between check and load. The refusal shows up as a load failure
(`model_available: false`, detector fallback, or the restraint placeholder) with the reason in the error.

### Seats
* Seat polygons come from the video camera in the ride config, scaled to the processed frame size.
* A confirmed person track is assigned to at most one seat by greedy max `seat_overlap_fraction`
  (intersection / **seat polygon area**) with a minimum of 0.35, and only if the bbox **bottom-centre lies inside
  the seat polygon**. A large person standing on the platform in front of the car (box covers the seat, feet
  below it) is therefore not taken as the rider; they are a platform person, and the seat they cover is
  UNKNOWN (person overlaps seat), not OCCUPIED and not EMPTY.
* **OCCUPIED**: assigned rider with detection confidence ≥ 0.5; `occupancy_conf` = the detector's confidence.
* **UNKNOWN**: an unconfirmed (first-frame), low-confidence or non-seated person overlaps the seat
  (intersection / min area ≥ 0.175).
* **Detector unavailable** (no weights, corrupt file, or the model threw on this frame): every seat is
  `Occupancy.UNKNOWN`, confidence 0.0, `detail.reason="person detector unavailable"`.
* **EMPTY**: nothing person-like overlaps the seat; confidence **0.6** (`PipelineSettings.empty_conf`), deliberately
  *below* `occupancy_min_conf` (0.7), so the domain reports occupancy **UNKNOWN → HOLD**. "The detector saw nobody"
  is never treated as proof that a seat is empty (DECISIONS #16). The annotated frame draws what the domain will
  conclude: `UNKNOWN (no person detected 0.60)`, never "EMPTY" (it would only draw EMPTY if `empty_conf` were
  configured ≥ `occupancy_min_conf`).
* Seats without a polygon on this camera are omitted, so the domain reports them UNKNOWN ("seat not covered by camera").
* `occlusion_fraction` per seat = share of near-uniform blocks inside the seat polygon. If the seat is so small
  that no occlusion-grid block centre falls inside it, occlusion is **not measurable**: the pipeline reports 1.0
  (fail-safe, seat UNKNOWN) with `detail.occlusion="occlusion not measurable ..."`.
* **Calibration aspect mismatch**: polygons are scaled with independent x/y factors. If |sx/sy − 1| > 2 % (frame
  aspect differs from the config's), the camera is reported **DEGRADED** with
  `health.error="calibration resolution mismatch (frame WxH vs config WxH ...)"` (actual source frame size), and
  every seat is reported `occluded=True`, `occlusion_fraction=1.0`, occupancy UNKNOWN,
  `detail.calibration="calibration mismatch"`, so no seat can pass.

### Posture (heuristics, not a trained classifier)
Precedence STANDING > LEANING_OUT > SLUMPED > ARMS_RAISED > UPRIGHT.

Neither rule set has been evaluated on labelled data.

| Posture | With MediaPipe keypoints (visibility ≥ 0.5) | bbox-only fallback |
|---|---|---|
| STANDING | bbox height > 1.2 × seat height and mean hip y in top 30 % of the seat region | bbox height > 1.5 × seat height |
| LEANING_OUT | > 35 % of upper-body keypoints (nose, shoulders, elbows, wrists) outside the seat polygon | > 35 % of bbox area outside the seat polygon |
| SLUMPED | nose below 60 % of seat height, or nose below the shoulders | bbox h/w < 0.8 and top below 45 % of seat height |
| ARMS_RAISED | a wrist above the nose | (not inferable) |

Confidence: **every rule-derived posture is capped at 0.6** (`pose.RULES_CONF_CAP`), below `pass_min_conf` 0.8,
so an UPRIGHT from these unevaluated rules can never make a posture check PASS on its own. Keypoint mode =
min(mean visibility of the upper-body keypoints, 0.6), `detail.posture_method="mediapipe-keypoints+rules
(unevaluated)"`, `detail.posture_rules_evaluated=false`. bbox fallback: ≤ 0.6, `detail.posture_method="bbox-heuristic"`.
Raise the cap only after the rules are evaluated per docs/EVALUATION.md. The cap limits PASS only: a blocking
posture (STANDING, LEANING_OUT, SLUMPED) at 0.6 still meets `immediate_hold_min_conf` (0.6) and HOLDs, and below
that it is UNKNOWN; both block dispatch (fail-safe direction).

Neighbour guard: MediaPipe runs with `num_poses=1` on a crop padded by only 5 % of the rider box. The keypoints are
used only if the hip midpoint (or the shoulder midpoint when no hip is visible) lies horizontally within the seat
polygon (its y is clamped into the seat's vertical extent so a standing rider still counts). Otherwise, or with
neither hips nor shoulders visible, posture is UNKNOWN, confidence 0.0,
`detail.keypoints_rejected="... (pose may belong to a neighbour)"`.

### Other observation fields
* **Restraint**: `PlaceholderRestraintClassifier` → always `UNKNOWN`, conf 0.0, `detail.restraint_model="placeholder-unknown"`.
  If `models/restraint_classifier.onnx` exists, `OnnxRestraintClassifier` is used (IO contract in `restraint.py`;
  top-1 below 0.8 → UNKNOWN). At load a dummy inference must return exactly 4 values (OPEN, PARTIAL, CLOSED,
  UNKNOWN); any other output shape makes the model unavailable (placeholder, `detail.restraint_model_error`).
* **Belt**: always `NOT_VISIBLE` (no model).
* **Articles**: COCO label mapped to `ArticleClass` by `app.loose_articles.taxonomy.map_detector_label` (the single
  taxonomy; related/unknown mappings carry its ×0.9 / ×0.8 penalties). The tracker is keyed on the **mapped class**,
  so a detector flickering between "cup" and "bottle" on one object keeps one BOTTLE track that confirms.
  `raw_label` = confidence-weighted majority raw label over the track's life; `raw_confidence` = this frame's raw
  detector score; `confidence` = this frame's mapped confidence; `track_hint` = tracker id;
  `observed_location=UNKNOWN` (the loose-article engine derives location from zones/association).
* **Persons not in a seat**: `role=UNKNOWN`, `gesture=NONE`. There is no operator identification and no gesture
  model, so `operator.visual_check` stays UNKNOWN.
* **Gates**: none observed (the domain marks them UNKNOWN).
* **Train**: **not observed by this camera**: `present=False, aligned=False, confidence=0.0` (the contract has no
  detail field, so the HUD states "train: not observed by this camera (UNKNOWN)"). The domain reports
  `station.train_alignment` UNKNOWN ("Train alignment not observed by this camera — cannot verify"), which
  blocks dispatch and cannot be overridden. The pipeline never asserts the train is present.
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
| `dropped_frames` | **lost** frames only: captured frames overwritten in the capture slot before `next_frame` ever saw them. Frames that were seen but deliberately not processed because of the `max_process_fps` budget are counted separately as `VideoSource.skipped_frames` and shown on the HUD as "budget-skipped" (not a health problem) |
| `lighting_score` | mean luminance of a 160-px thumbnail / 100, clipped to 0..1 (washed-out > 235 also scores low) |
| `global_occlusion` | fraction of 10×10 thumbnail blocks with std < 2 (lens cap, blocked view) |
| `status` | OK; DEGRADED if lighting/occlusion/fps outside `system_health` or calibration aspect mismatch; STALE when no new frame for > `stale_frame_timeout_ms` (health-only observation, seats empty, `frame_timestamp` = last real frame); FAILED when the source cannot be opened, gives no frames within 5 s, the capture thread crashed (exception text in `error`), or a webcam failed `webcam_read_retries` (30) consecutive reads (transient read failures are retried every 50 ms first), or the source exceeds the resolution bounds (header or decoded frame; see §1) |
| `model_available` | false with `UnavailableDetector` (missing / unverified / unloadable weights) or if the detector throws on a frame |
| `error` | calibration mismatch, model error, detector fallback note, joined with "; " |

`close()` joins the capture thread for up to 3 s (`capture_join_timeout_s`); if the thread is stuck in a blocking
driver read, the capture device is released from the caller's thread and `error` says so.

When no new frame is available `next_frame` returns `None`; the RunManager re-evaluates the last observation
and the freshness rule turns a dead feed into FAULT. `frame_timestamp` is expressed on the run clock as
`now − (wall age of the frame)`.

### Privacy
Faces are obscured before overlays are drawn (pixelate + blur), and the annotated JPEG (which the runtime also
stores as evidence) is only produced after that step. With `privacy.face_blur: true`:
* **Detector unavailable** (no weights, unverified/corrupt file, or the model threw on this frame): no one can
  say where people are, so the **entire frame is heavily pixelated** (24 px across) and labelled
  "PRIVACY: full-frame pixelation - no person detector".
* **Detector available**: a head region is obscured for (a) **every live person track**, including tracks not
  re-detected this frame (at their last bbox, for up to `max_age` = 5 processed frames), and (b) every raw person
  detection with score ≥ **0.1** (`PipelineSettings.blur_person_min_conf`; these low-score boxes are used for blur
  only, never tracked or reported) that does not duplicate a track (IoU < 0.5). Head region = head keypoints
  (nose/eyes/ears/mouth) when pose ran, else the top 32 % of the box. The OpenCV Haar cascade adds face boxes
  **if the installed OpenCV ships it** — `opencv-python-headless` 5.x on this machine has neither
  `cv2.CascadeClassifier` nor the cascade XML files, so this path is inactive here.
* The frame states what was done, e.g. "head-region blur: 3 regions (detected persons only; undetected people
  are NOT blurred)".

**Residual limitation:** a person the detector never finds at score ≥ 0.1 (heavily occluded, tiny, unusual
pose, poor light) is **not blurred**; a person who moved after their track stopped updating may be blurred at
their old position only; a head outside the top 32 % of a box (lying down, bending) may be missed. The blur
reduces exposure, it does not guarantee anonymity. Do not record bystanders. Detection only; no recognition,
no embeddings, nothing stored about identity.

## 2. Models and licenses

| Model | License | URL | Status |
|---|---|---|---|
| YOLOX-Nano ONNX 0.1.1rc0 | Apache-2.0 | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx | **real**, default |
| YOLOX-S ONNX 0.1.1rc0 | Apache-2.0 | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx | real, optional (used only if nano is absent) |
| MediaPipe Pose Landmarker lite | Apache-2.0 | https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task (versioned path; same bytes as `.../latest/...` on 2026-12-13) | real, optional |
| Restraint classifier | - | none | **placeholder** (always UNKNOWN) |
| Belt, gate, train alignment, operator gesture | - | none | **not implemented** (NOT_VISIBLE / unobserved) |

Ultralytics YOLO is deliberately not used (AGPL-3.0, DECISIONS #3). MediaPipe is installed with `--no-deps`
(DECISIONS #4). SHA-256 values are pinned in `backend/app/vision/model_table.py` (loaded by
`scripts/download_models.py`) and listed in `models/README.md`. On a SHA mismatch `download_models.py` writes
nothing and explains why; `--allow-unpinned` keeps the file anyway, but the app still refuses it unless
`CTD_ALLOW_UNVERIFIED_MODELS=1` (and refuses ONNX external data regardless, §1). Downloads are capped at the
pinned size + max(1 %, 64 KiB): a larger `Content-Length` aborts before reading, a longer body aborts as soon
as the cap is passed, and nothing is written.

## 3. Real vs placeholder

| Real (actual model output / measurement) | Heuristic (labelled) | Placeholder / not observed |
|---|---|---|
| person and article detections, confidences | posture rules on keypoints / boxes (unevaluated, conf ≤ 0.6) | restraint (UNKNOWN 0.0) |
| IoU track ids | EMPTY confidence 0.6 (below occupancy threshold) | belt (NOT_VISIBLE) |
| MediaPipe keypoints | lighting and occlusion scores | gates, train alignment, operator gesture |
| fps, latency, dropped frames, stale/failed detection | head-region face obscuring | |

**Evidence-source badge.** Every check derived from a video frame carries `MODEL_INFERENCE`, including the
placeholder / unobserved ones in the right-hand column above. For those the check is UNKNOWN, its explanation
reads "... not observed by this camera — cannot verify" (for example "Restraint on C1-R1-S1 not observed by
this camera — cannot verify (no trained restraint model)") and `evidence.note = "not observed"`. The badge
identifies the evidence pipeline; it does not mean a model verified the value.

**Overrides in video mode.** An operator override is refused for every unobserved value (placeholder
restraint, `belt_model == "none"`, no gate observation, train confidence 0, confidence 0.0) and always for
`operator.visual_check`. It may be accepted for a degraded-but-real reading, such as a seat's EMPTY-at-0.6
occupancy or a posture capped at 0.6, up to 2 per cycle. The station still holds
(`backend/tests/domain/test_safety_fixes.py::test_webcam_bench_video_no_override_sequence_reaches_clear`).

## 4. Offline behaviour
* No weights → `UnavailableDetector`: no detections, `health.model_available=false`, error text with
  `python scripts/download_models.py`. The domain raises `model.health` FAULT. Seats are reported with
  confidence 0.0, never as a confident EMPTY.
* No `onnxruntime`, corrupt / truncated / unpinned ONNX file → same path (after trying the next verified model),
  with the reason in `error`. Seats are UNKNOWN and the annotated frame is fully pixelated.
* No MediaPipe, no pose model or an unverified pose file → `BBoxHeuristicPose` (confidence ≤ 0.6).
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

The eval CV bench (`eval/lib/cv_bench.py`) runs on the synthetic clip, where no riders are assigned, so its
pipeline timing does **not** include pose; it says so (`pose: "... NOT exercised ..."`, `pose_invocations: 0`).
The pose figure above was measured separately on a single crop.

The pipeline processes at most 10 fps (`PipelineSettings.max_process_fps`) and observed ~9.7 fps on the
15-fps synthetic clip. Pose costs ~24 ms per seated rider (capped at 6 riders/frame), so a fully loaded
4-seat camera is roughly 14 + 4×24 + ~15 ≈ 125 ms/frame, i.e. ~8 fps. YOLOX-S is too slow for the
10 Hz loop on this CPU.

## 6. Limitations (read before demoing)
* **No restraint model** ⇒ video mode holds on every seat's restraint check, and it cannot be overridden. This is
  intentional.
* **Missed person ⇒ seat unverifiable.** A rider the detector misses (occluded, unusual viewpoint, low light)
  yields EMPTY at confidence 0.6, below `occupancy_min_conf` 0.7, so the seat is UNKNOWN and holds dispatch.
  Video mode therefore can never positively clear an empty seat. The synthetic clip shows this (drawn
  "riders" are not people).
* COCO was not trained on ride vehicles, restraints or overhead station views. Accuracy on real station footage
  is unknown; no accuracy is claimed. Small articles (phones, keys) at platform-camera distances are often missed.
* COCO has no hat, keys, sunglasses, camera or clothing class.
* The tracker is IoU-only: fast motion or long occlusions create new ids; ids never encode identity.
* Occlusion metric = near-uniform blocks. A plain wall reads as "occluded", a textured blocker does not.
* The posture heuristics have hand-picked thresholds and no evaluation data; their confidence is therefore capped
  at 0.6 so they can never produce a PASS.
* Calibration is a placeholder until someone draws the seat polygons for a real camera.
* Face obscuring is a head-region heuristic here (no Haar cascade in OpenCV 5 headless). It covers live person
  tracks and raw person detections ≥ 0.1 only: **people the detector misses are not blurred** (see Privacy).
  With no detector the whole frame is pixelated.
* `eval/score_video.py` reports **confirmed-track P/R, not raw detector P/R** (predictions are the pipeline's
  confirmed outputs), and counts EMPTY below `occupancy_min_conf` as UNKNOWN in the occupancy confusion.
