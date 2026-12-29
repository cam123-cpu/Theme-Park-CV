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
 keeps only the latest frame ───────────────▶ YOLOX-Nano ONNX (onnxruntime CPU, 4 threads)
 counts frames, measures capture fps          │   (+ 2-tile pass when crowded, augment.py)
                                              ├─ persons ─▶ ByteTrack-style tracker "P-n" (Kalman, 2-stage) ─▶ seat assignment
                                              │     ├─ MediaPipe pose on person crops (riders first, round-robin, time budget)
                                              │     │     → COCO-17 keypoints, One-Euro smoothed, cached with age
                                              │     ├─ wrist crops ─▶ YOLOX again (small handheld articles)
                                              │     ├─ motion features (arm_raised, leaning_out, standing, hand_object)
                                              │     ├─ posture heuristics (+ features, fail-safe direction only)
                                              │     └─ restraint classifier (placeholder ⇒ UNKNOWN)
                                              ├─ articles ─▶ COCO→ArticleClass ─▶ tracker "O-n" keyed on class (raw label voted)
                                              ├─ frame quality: lighting, near-uniform-block occlusion
                                              ├─ privacy step (face blur) ─▶ graphics-free frame (annotate=0) + annotated JPEG
                                              ├─ FrameObservation (camera-config pixel space)
                                              └─ VisionOverlay (frame pixel space) ─▶ WebSocket {"type":"vision"} (§1b)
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
| `tracking.py` | `Track` / `TrackInput`, `iou_matrix`, the legacy greedy `IouTracker` (kept for reference/tests; no longer used by the pipeline) |
| `bytetrack.py` | ByteTrack-style tracker used by the pipeline: Kalman per track, two-stage association, pure-Python Hungarian, ids `P-12` / `O-7` (§1b) |
| `smoothing.py` | One-Euro filter for keypoints |
| `motion.py` | COCO-17 mapping, pose cache + round-robin scheduling, trails, motion features, posture combination (§1b) |
| `augment.py` | tiled detection pass for crowds, wrist-crop detection for small handheld articles (§1b) |
| `overlay.py` | `VisionOverlay` seat status from the evaluator, WebSocket message (§1b) |
| `calibration.py` | seat/zone/gate polygons scaled to the frame, point-in-polygon, foot point, overlap, seat assignment |
| `pose.py` | `PoseEstimator` protocol, `MediaPipePose`, `BBoxHeuristicPose`, `classify_posture` |
| `restraint.py` | `RestraintClassifier` protocol, `PlaceholderRestraintClassifier`, `OnnxRestraintClassifier` (4- or 5-score contract, safety gate, ungated cap; see §1c) |
| `phone_classifier.py` | optional wrist-crop phone-in-hand classifier (additive only, capped unless gated; §1c) |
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
  If `models/restraint_classifier.onnx` exists, `OnnxRestraintClassifier` is used (IO contract and decision rule
  in `restraint.py`, §1c). At load a dummy inference must return exactly 4 values (OPEN, PARTIAL, CLOSED, UNKNOWN)
  or 5 values (OPEN, PARTIAL, CLOSED, LOCKED, UNKNOWN); any other output shape makes the model unavailable
  (placeholder, `detail.restraint_model_error`). Unless the model passes the safety gate it is strictness-only:
  OPEN/PARTIAL at confidence ≤ 0.6, everything else exactly the placeholder's `UNKNOWN` / 0.0.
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
  re-detected this frame (at their last bbox **and** at their Kalman-predicted box, for up to `track_max_age` = 10
  processed frames), and (b) every raw person detection with score ≥ **0.1** (`PipelineSettings.blur_person_min_conf`)
  that does not duplicate a track (IoU < 0.5); these low-score boxes can only *continue* an existing track
  (ByteTrack stage 2), they never start one. Head region = the top 32 % of the box, **plus** the region around the
  head keypoints (nose/eyes/ears) when pose ran on this very frame (cached keypoints are never used to place the
  blur, and a wrong pose can only add blur, not move it). The pixelate + blur step blurs the 1/12-resolution image
  and upscales it (same information as before; the old full-size large-kernel Gaussian cost ~20 ms per large head
  region and dominated close-up clips). The graphics-free `annotate=0` frame goes through exactly the same
  privacy step (`annotation.apply_privacy`). The OpenCV Haar cascade adds face boxes
  **if the installed OpenCV ships it** — `opencv-python-headless` 5.x on this machine has neither
  `cv2.CascadeClassifier` nor the cascade XML files, so this path is inactive here.
* The frame states what was done, e.g. "head-region blur: 3 regions (detected persons only; undetected people
  are NOT blurred)".

**Residual limitation:** a person the detector never finds at score ≥ 0.1 (heavily occluded, tiny, unusual
pose, poor light) is **not blurred**; a person who moved after their track stopped updating may be blurred at
their old position only; a head outside the top 32 % of a box (lying down, bending) may be missed. The blur
reduces exposure, it does not guarantee anonymity. Do not record bystanders. Detection only; no recognition,
no embeddings, nothing stored about identity.

## 1b. Motion tracking, vision overlay and raw frames (video mode)

### Tracker (`bytetrack.py`, own implementation, no AGPL code)
* Constant-velocity Kalman filter per track on (cx, cy, w, h), time step = real frame interval, so velocities are
  **px/s** of the processed frame. Noise scales with box height.
* Association on Kalman-predicted boxes, Hungarian assignment (pure Python; scipy/lap are not installed), cost
  `1 − IoU + 0.3·centre distance / box size`, label-aware:
  1. boxes ≥ `high_thresh` (persons 0.5) vs confirmed tracks (tracked + lost; a lost track may also be re-acquired
     by centre distance < 0.6 box sizes);
  2. boxes `low_thresh`..`high_thresh` (persons 0.1..0.5) vs confirmed tracks tracked in the previous frame (keeps a
     partially occluded person's id through a confidence dip);
  2b. low boxes ≥ `birth_thresh` (0.3) vs lost tracks (instead of spawning a duplicate);
  3. leftover boxes ≥ `birth_thresh` vs tentative tracks.
* Birth/death hysteresis: tentative until 2 hits, a tentative track dies after 2 misses, a confirmed track is
  "lost" (predicted forward with velocity damped ×0.85 per missed frame) and removed after `track_max_age` = 10
  processed frames (~1 s).
* Ids `P-12` / `O-7`, per run, reset by BEGIN_LOADING / reset. **Session-ephemeral**: no appearance features, no
  embeddings, no re-identification after a gap > `track_max_age`, nothing matched across runs or stored.
* `Track.bbox` stays the detector's box (observations still carry real model output); the filtered / predicted box
  is only used for matching, lost-track overlay boxes and extra blur.
* Synthetic tests (`tests/vision/test_vision_bytetrack.py`): crossing paths (0 switches), 0.6 s occlusion gap (same
  id; the old IoU tracker gave a new id), 6 targets × 80 frames × 8 seeds with jitter, 10 % misses and low-confidence
  dips: **3 id switches in 3460 matched detections** (old `IouTracker` on the same data: 33). Not measured on
  labelled real footage.

### Pose per person track
* MediaPipe Pose Landmarker lite, `num_poses=1`, on each **confirmed** person crop (not only seated riders).
  Seated riders first, the stalest non-seated person always gets the second slot (no starvation), then
  round-robin; at most `max_pose_persons` = 8 crops and `pose_budget_ms` = 55 ms per frame (at least one).
* Crop: seated riders keep the tight 5 % pad (neighbours); other persons get +15 % per side (MediaPipe's own
  person detector misses small, tightly cropped people: 0/4 → 4/4 on sampled `cc_ttd_prestage` boxes, but 3/50 on
  the `cc_phone_in_hand` close-ups regardless of pad).
* 33 landmarks → **17 COCO keypoints** (face mesh, hands, feet dropped). Nose/eyes/ears are kept only as posture
  geometry and for blur placement; no face crop is ever stored or rendered.
* One-Euro smoothing per track and keypoint (min_cutoff 1 Hz, beta 0.03); points with score < 0.3 are not smoothed.
* Keypoints are cached per track with their age. For the seat posture only keypoints ≤ `posture_kp_max_age` = 2
  frames old are used (else the bbox heuristic, labelled); for display / flags ≤ `overlay_kp_max_age` = 5. Cached
  keypoints are shifted by the box-centre displacement (an approximation, stated in the overlay notes).
* Neighbour guard: non-seated persons' keypoints are rejected unless the hip (or shoulder) midpoint lies in the
  track box (+10 %); seated riders keep the seat-polygon guard of `classify_posture`.
* No pose model → keypoints `null`, never fabricated.

### Motion features (`motion.py`; unevaluated heuristics, every confidence ≤ 0.6)
| Feature | Rule | Unknown when |
|---|---|---|
| speed | Kalman velocity magnitude (px/s) | - |
| trail | last 2 s (≤ 40 pts) of the hip midpoint (keypoints) or a box point 55 % down | - |
| arm_raised | a wrist > 5 % of box height above its shoulder | no shoulder+wrist pair visible |
| leaning_out | torso (shoulder-mid → hip-mid) > 30° from vertical, or a shoulder outside the seat polygon (seated) | neither measurable |
| standing | thigh within 35° of vertical and longer than half the torso; fallback box h/w ≥ 2.6 (conf 0.35) | ambiguous geometry |
| hand_object | nearest confirmed article box within max(20 px, 12 % box height) of a visible wrist → flag `phone_in_hand` (PHONE) or `object_in_hand` | no wrist visible |

Wiring, fail-safe direction only: for a seated rider whose rule posture is UPRIGHT, a blocking feature
(standing > leaning_out > arm_raised) at conf ≥ 0.45 turns it into that posture; a weaker one turns it into
UNKNOWN (0.0); unknown / False features change nothing (absence is never a PASS); a blocking rule posture is never
weakened. `seat.detail.motion_features`, `keypoints_age_frames` and `speed_px_s` record the inputs. `hand_object`
sets the article's `observed_location = HAND` with `containment_conf` ≤ 0.6: HAND is an UNSECURED location, and
below `secured_min_conf` (0.7) the engine ignores the claim, so it can only make the check stricter.

### Extra detector passes (`augment.py`; add boxes only, thresholds unchanged)
* **Tiled pass for crowds** (`tiled_inference="auto"`, default): when the previous frame had ≥ 5 person boxes
  (≥ 0.3), the processed frame is also run as 2 overlapping vertical tiles (~1.8× resolution). Tile boxes that
  duplicate a full-frame box (IoU ≥ 0.5, or ≥ 70 % contained, e.g. a person cut at the tile edge) are dropped.
  `"off"` / `"on"` force it.
* **Wrist crops for small articles**: for up to 2 persons per frame posed on this frame with a visible wrist
  (round-robin, 30 ms budget), a square crop (45 % of the person's height) around the wrists goes through YOLOX,
  which letterboxes it up to 416 px; only article classes are kept, de-duplicated against full-frame boxes. A weak
  phone hit stays weak (taxonomy confidence, PENDING / UNKNOWN in the loose-article engine), never a clear.
* More boxes can only add blur, tracks, UNKNOWN seats or article HOLDs.

### Overlay contract (`app.domain.models.VisionOverlay`, additive)
Published over `/ws/stream` as `{"type": "vision", "data": VisionOverlay}` in VIDEO runs only, once per newly
processed frame, at most 15 Hz (in practice ≤ 10 Hz: the run loop ticks at 10 Hz), only while a client is
connected. Like snapshots, vision messages are **latest-only** per client (a slow client never queues them; they do
not count toward the backlog limit; the existing slow-consumer close still applies). Geometry is in **processed
frame pixels** (`width` × `height`, ≤ 960 px wide), the same space as the raw / annotated JPEGs, *not* camera-config
space. Seat `status` comes from the evaluator's result for the same `frame_id` (PASS/WARN/HOLD/UNKNOWN; FAULT →
HOLD; an EMPTY seat → EMPTY); without one it is the pipeline's provisional value (UNKNOWN, or EMPTY only if
`empty_conf` ≥ `occupancy_min_conf`). `keypoints` = 17 × `[x, y, score]` in COCO order (`COCO17_KEYPOINTS`; indices
0-4 are head points: posture geometry only, do not draw a face) or `null`. Flags: `new` (tentative), `lost`
(not matched this frame; bbox = Kalman prediction), `arm_raised`, `leaning_out`, `standing`, `phone_in_hand`,
`object_in_hand`. `latency_ms` = frame capture → overlay ready; `fps` = measured processed-frame rate.

### Raw (graphics-free) frames
* `GET /api/video/stream.mjpg?annotate=0` — MJPEG of the privacy-filtered frame **without** burned-in graphics;
  `annotate=1` (default) unchanged. Every part carries an `X-Frame-Id: <frame_id>` header (both modes).
* `GET /api/video/frame.jpg?annotate=0|1` — the latest frame as one JPEG with `X-Frame-Id` (sync with
  `VisionOverlay.frame_id`), `Cache-Control: no-store`; 503 `NO_FRAME_YET` before the first frame; 404 outside VIDEO.
* `annotate=0` is refused (409 `RAW_FRAMES_UNAVAILABLE`) for a source without graphics-free frames, and never falls
  back to the annotated frame. Blur is applied either way (tested: `test_raw_frame_is_blurred_but_has_no_graphics`,
  `test_frame_jpg_and_mjpeg_annotate_0`); without a detector the raw frame is fully pixelated too.

### Webcam
Unchanged: `webcam:<idx>` sources need `CTD_ALLOW_WEBCAM=1` (default off). The same tracker / pose / overlay path
runs on webcam frames. Not measured on a webcam here (no camera attached to this machine).

## 1c. Trained crop classifiers (restraint, phone) and the safety gate

Built offline in `training/` (CPU torch, own venv `training/.venv`; the backend stays torch-free and runs
the exported ONNX through onnxruntime). Full details, data and metrics: `docs/MODEL_CARD_restraint.md`,
`docs/MODEL_CARD_phone.md`; training log `training/eval/history.jsonl`, learning curve
`training/eval/learning_curve.png`.

* **Preprocessing parity.** The trainer imports `preprocess_restraint_crop` / `preprocess_phone_crop` from the
  backend, so train, eval and runtime tensors come from the same code; augmentation only touches the uint8
  crop before that call. The exported graph is `softmax(logits / T)` (temperature fitted on real val).
  torch-vs-onnxruntime parity is checked at export (max |Δp| ≤ 1e-4) and by
  `backend/tests/vision/test_vision_trained_*.py` against a stored torch reference (`models/*.parity.npz`).
* **Restraint decision rule** (`restraint.decide`): hazard = p(OPEN)+p(PARTIAL) ≥ 0.5 → OPEN/PARTIAL (hazards
  win over everything). CLOSED/LOCKED only if the model is **gated** and p(CLOSED)+p(LOCKED) ≥ the gate
  threshold (never below 0.8). Anything else → UNKNOWN.
* **Safety gate** (`training/eval/gate.json`, written by `training/eval/eval_*.py --write-gate`, re-checked
  by the backend from raw counts; the file's `passed` flag is not trusted): the exact file (sha256 pinned in
  `model_table.LOCAL_MODELS`) must have been evaluated on ≥ 200 HUMAN-labelled real test crops including
  ≥ 200 truly OPEN/PARTIAL ones, with false-secure rate ≤ 0.5 % at the threshold. AI-assisted labels never
  count. Phone: ≥ 200 human test crops, ≥ 50 positives, precision ≥ 95 %.
* **Ungated behaviour (current state).** Restraint: OPEN/PARTIAL confidence capped at 0.6 (still HOLD at the
  default `immediate_hold_min_conf` 0.6); every other reading is reported as UNKNOWN / 0.0, identical to the
  placeholder, so it is neither a PASS nor an overridable degraded reading. Raw class probabilities are in
  `detail.restraint_probs`, the gate status in `detail.restraint_gate` / `restraint_gate_reason`. Phone: a
  positive on a wrist crop where the detector found no phone adds one "cell phone" box (`class_id` -1, the crop
  box) at confidence ≤ 0.6; it never removes or lowers a detector box. It gives its raw score for every wrist crop,
  also where the detector found a phone. The bench screen shows that score (display only, no check reads it): from
  0.5 up it says "Maybe a phone". It is the highest score of the hands at the seat: its rider's, and those of everybody
  else who reaches into it, like a helper at the lap bar. (The rider of another seat has a line there, and counts here only with a hand in this seat.) When the
  model has not looked at both hands of all these people in the last few pictures, the small print says so.
* A rebuilt model gets a new sha256 → not the pinned file → ungated until re-evaluated and re-pinned.

## 2. Models and licenses

| Model | License | URL | Status |
|---|---|---|---|
| YOLOX-Nano ONNX 0.1.1rc0 | Apache-2.0 | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx | **real**, default |
| YOLOX-S ONNX 0.1.1rc0 | Apache-2.0 | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx | real, optional (used only if nano is absent) |
| MediaPipe Pose Landmarker lite | Apache-2.0 | https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task (versioned path; same bytes as `.../latest/...` on 2026-12-13) | real, optional |
| Restraint classifier (`restraint_classifier.onnx`, 5 classes) | built locally: MobileNetV3-Small fine-tuned from torchvision ImageNet weights (BSD-3-Clause code; weights trained on ImageNet-1k, whose images carry their own terms) on synthetic + openly licensed real crops | none (locally built, `training/train/build_models.py`; SHA-256 in `model_table.LOCAL_MODELS`) | **trained, ungated** ⇒ strictness-only (docs/MODEL_CARD_restraint.md); placeholder when absent |
| Phone-in-hand classifier (`phone_classifier.onnx`) | same base model; Open Images V7 crops (CC BY 2.0 images, CC BY 4.0 boxes) | none (locally built) | **trained, ungated** ⇒ adds phone evidence at ≤ 0.6 only (docs/MODEL_CARD_phone.md) |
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
| person and article detections, confidences | posture rules on keypoints / boxes (unevaluated, conf ≤ 0.6) | restraint without a model (UNKNOWN 0.0); with an ungated model only OPEN/PARTIAL ≤ 0.6 is reported, the rest stays UNKNOWN 0.0 |
| track ids, Kalman velocities (px/s) | EMPTY confidence 0.6 (below occupancy threshold) | belt (NOT_VISIBLE) |
| MediaPipe keypoints (smoothed; cached ones shifted with the box, age reported) | lighting and occlusion scores | gates, train alignment, operator gesture |
| fps, latency, dropped frames, stale/failed detection | head-region face obscuring | |
| tiled / wrist-crop detections (same detector) | motion features + flags (unevaluated, conf ≤ 0.6) | |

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
  `.venv/bin/python scripts/download_models.py`. The domain raises `model.health` FAULT. Seats are reported with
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
| YOLOX-Nano detect (letterbox + inference + decode + NMS), 2 threads (old default) | 13.9 ms | 15.2 ms |
| YOLOX-Nano detect, 4 threads (pipeline default now) | 10.7 ms | 12.6 ms |
| YOLOX-S detect (640×640), 2 threads | 378 ms | 410 ms |
| MediaPipe pose lite, one rider crop | 24.0 ms | 34.4 ms |
| Whole `next_frame` (nano + tracking + quality + annotation + JPEG, no riders found) | ~31–38 ms | - |

The eval CV bench (`eval/lib/cv_bench.py`) runs on the synthetic clip, where no riders are assigned, so its
pipeline timing does **not** include pose; it says so (`pose: "... NOT exercised ..."`, `pose_invocations: 0`).
The pose figure above was measured separately on a single crop.

The pipeline processes at most 10 fps (`PipelineSettings.max_process_fps`; the run loop also ticks at 10 Hz).
The figures above are from an earlier, quieter session. The YOLOX session now uses **4 intra-op threads** (was 2).

### Motion-tracking measurements (2026-12-13, later session)
The machine was **never idle** during this session (other agents' processes; 13-28 % total CPU with none of mine
running), and stage costs were ~2x the table above: re-measured in isolation, YOLOX-Nano at 960 px = 52.6 / 29.8 /
**23.0** / 57.4 ms with 1 / 2 / 4 / 6 threads, MediaPipe pose = 36-47 ms per crop, JPEG encode (960 px) = 4 ms.
Treat every number below as "loaded machine"; an idle-machine re-run is still to do.

**Live VIDEO run** (real `RunManager` + `DefaultRunFactory`, real capture pacing, ticked like the 10 Hz loop,
12 s after 2 s warm-up; measured with 2 detector threads, *before* the sliding-window publish limiter and the
thread change):

| Clip (config) | overlay Hz | overlay latency median / p90 | reported fps | process ms (EMA) | shed level | freshness | station |
|---|---|---|---|---|---|---|---|
| cc_i305_station (clip_cc_i305_station.yaml), 14 persons | 6.7 | 118 / 151 ms | 8.75 | 91 | 3 | PASS 92/92 ticks | LOADING (no FAULT) |
| cc_sf_cablecar_boarding (demo_coaster), 14 persons | 7.1 | 120 / 155 ms | 9.07 | 82 | 3 | PASS 89/89 ticks | LOADING (no FAULT) |

The overlay rate was below the processed rate because the old limiter (one message per 1/15 s) dropped the
second of two frames processed back-to-back after a slow tick; it is now a sliding window (<= 15 messages in any
1 s), so overlay Hz should match the processed fps (~9 on these clips). **Not re-measured** after that change:
the full per-clip / per-variant live run (with and without pose and tiling, all 9 clips) was started and then
stopped by the host because the system ran low on memory; it has not been re-run.

**Offline per-frame cost** (`VideoSource._process` on frames sub-sampled to 10 fps, 87 frames per clip,
tiling and wrist crops off, no load shedding, 2 detector threads, loaded machine): median 124-225 ms/frame on
the real clips (synthetic clip 26 ms), of which detector 35-51 ms and pose 66-86 ms (pose ran on ~1.3 crops per
frame inside the 55 ms budget; MediaPipe returned nothing for 15-93 % of the crops, worst on the close-up
`cc_phone_in_hand`). Before the blur fix, the face blur alone cost ~180 ms/frame on `cc_phone_in_hand`
(1080x1920 portrait: large head regions); now ~2 ms.

**Why the frontend saw FAULT.** The freshness rule (unchanged) FAULTs when the evaluated frame is older than
`stale_frame_timeout_ms` (500 ms) or the processed rate is below `min_fps` (5). Processing of 450-750 ms per frame
(the old large-kernel blur on big head regions plus pose on a loaded CPU) violates both. The fix is to make the
pipeline cheaper and keep it real-time, not to relax the rule:
* the blur runs at 1/12 resolution (§Privacy);
* only the newest frame is ever processed (single-slot capture, unchanged); frames that arrive during processing
  are counted as budget-skipped, never queued;
* **load shedding** (`PipelineSettings.load_shedding`, on by default): when the smoothed processing time exceeds
  85 % of the time budget (167 ms: `shed_target_fps` is 6, and every ride needs 5) the optional work is dropped step by step: level 1 no tiled pass and
  one wrist crop; level 2 no wrist crops and one pose crop per frame (seated riders first); level 3 pose every
  other frame. It steps back down below 70 %. Detection, tracking, seats, blur and the observation are never shed.
  The overlay notes state the level;
* the pose and wrist-crop budgets are predictive (a crop that would overrun the budget by the running average is
  not started);
* if processing is still slower than 150 ms at level 3 (this limit does not follow the shedding budget), `CameraHealth.error` says **"processing too slow:
  N ms/frame for a 100 ms budget (X fps possible on this CPU; optional work already shed)"**, the camera is
  DEGRADED, and if fps falls below `min_fps` / frames age past 500 ms the freshness check FAULTs as it should.

Target was >= 8 Hz overlay at 960 px with pose on <= 4 people: the two live runs above reached 8.75-9.1 processed
fps (6.7-7.1 Hz overlay with the old limiter) with 14 people, at shed level 3, on a loaded machine.

## 6. Limitations (read before demoing)
* **No restraint model, or an ungated one** ⇒ video mode holds on every seat's restraint check, and it cannot be
  overridden. This is intentional. The locally trained classifier has NOT passed its gate (no human-labelled real
  test set of the required size exists), so it can only add OPEN/PARTIAL holds; it never certifies a closed bar.
* **Missed person ⇒ seat unverifiable.** A rider the detector misses (occluded, unusual viewpoint, low light)
  yields EMPTY at confidence 0.6, below `occupancy_min_conf` 0.7, so the seat is UNKNOWN and holds dispatch.
  Video mode therefore can never positively clear an empty seat. The synthetic clip shows this (drawn
  "riders" are not people).
* COCO was not trained on ride vehicles, restraints or overhead station views. Accuracy on real station footage
  is unknown; no accuracy is claimed. Small articles (phones, keys) at platform-camera distances are often missed.
* COCO has no hat, keys, sunglasses, camera or clothing class.
* The tracker is motion-only (Kalman + IoU, no appearance): occlusions longer than ~1 s (`track_max_age`), people
  crossing while one of them is missed, or very fast motion between frames create new ids or swap ids. Ids never
  encode identity and are not re-identified (by design).
* **Phones are rarely detected.** YOLOX-Nano's "cell phone" barely fires at these distances (data-agent survey: 2 hits
  over all clips, close-up only). Wrist crops (§1b) help only when MediaPipe finds the wrist, which fails on most
  close-up / partial-body crops (3/50 sampled boxes on `cc_phone_in_hand`). So `phone_in_hand` is rare and its
  absence means nothing (the feature is unknown, never "no phone").
* **False article HOLDs on ride hardware.** On `cc_i305_station` restraints / seat hardware are detected as
  "suitcase" (data-agent count: 92) and become loose-article HOLDs. This is a known false-hold limitation and is
  deliberately **not** suppressed: a static-object filter could also hide a real bag left on a seat. False holds
  are acceptable; false clears are not. A per-camera mask of fixed hardware drawn during calibration would be the
  right fix, once someone can verify it.
* **Crowds are under-counted** at 960 px (e.g. `cc_bleachers_rows`). The automatic 2-tile pass (§1b) adds small
  people when ≥ 5 are already seen; it cannot help when the full frame finds fewer than 5, and it costs one more
  detector run per tile.
* Pose is per crop with `num_poses=1`: overlapping people can get one person's skeleton (guards in §1b), and
  MediaPipe often returns nothing for small, partial or unusual-viewpoint people; their keypoints are then `null`.
* Occlusion metric = near-uniform blocks. A plain wall reads as "occluded", a textured blocker does not.
* The posture heuristics have hand-picked thresholds and no evaluation data; their confidence is therefore capped
  at 0.6 so they can never produce a PASS.
* Calibration is a placeholder until someone draws the seat polygons for a real camera.
* Face obscuring is a head-region heuristic here (no Haar cascade in OpenCV 5 headless). It covers live person
  tracks and raw person detections ≥ 0.1 only: **people the detector misses are not blurred** (see Privacy).
  With no detector the whole frame is pixelated.
* `eval/score_video.py` reports **confirmed-track P/R, not raw detector P/R** (predictions are the pipeline's
  confirmed outputs), and counts EMPTY below `occupancy_min_conf` as UNKNOWN in the occupancy confusion.
