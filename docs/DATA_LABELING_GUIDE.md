# Data labeling guide

This guide is for building the datasets that the current prototype **does not have**: a restraint-state
classifier and an evaluation set for loose articles. Nothing here claims any accuracy. Until a model is
trained and evaluated on held-out data from the target ride, the vision pipeline reports restraint as
UNKNOWN.

## 1. Privacy and consent (applies to everything below)

* Record only people who have given informed, written consent for this purpose (staff, actors, volunteers),
  or use footage the ride operator is legally allowed to use for safety-system development. No scraped,
  copyrighted or social-media theme-park footage.
* No facial recognition and no identity labels of any kind. Do not label names, faces, age, gender or
  ethnicity. Person boxes exist only to find riders in seats.
* Blur faces in any frame that leaves the secure labeling environment (screenshots, reports, slides).
  The repo's annotation code does this automatically for exported evidence frames.
* Store raw clips encrypted with access logging; set a retention period; delete on request.
* Labelers must not export, share or keep footage locally.

## 2. Restraint crop labeling

### 2.1 Crop specification
* One crop per **seat per sampled frame**, cut exactly the way `VideoSource` cuts the classifier input
  (`pipeline.py` `_process` / `_crop`), so training crops match inference crops:
  1. **Processed frame, not the original:** if the source frame is wider than 960 px
     (`PipelineSettings.max_width`) it is first downscaled to exactly 960 px wide, height
     `round(h × 960 / w)`, with `cv2.INTER_AREA` (aspect kept). Frames ≤ 960 px wide are used unchanged.
     So a 1920×1080 clip yields crops from a 960×540 frame; a 640×360 clip from the 640×360 frame.
  2. Scale the seat polygon from the camera config (`width × height`) to that processed frame
     (x × frame_w / config_w, y × frame_h / config_h).
  3. Crop = the polygon's axis-aligned bounding box, clipped to the frame, with integer truncation:
     `x1 = int(max(0, min_x))`, `y1 = int(max(0, min_y))`, `x2 = int(min(w, max_x))`, `y2 = int(min(h, max_y))`,
     pixels `[y1:y2, x1:x2]` (BGR).
  Use the ride's calibration file and record its `config_version` (and the source resolution) with each crop.
  The calibration aspect ratio must match the clip (within 2 %), otherwise the pipeline marks every seat
  unverifiable and the crop geometry is wrong.
* Store crops at that processed resolution (PNG), not upscaled. The model input is resized (no letterbox) to 128×128 RGB,
  normalised with ImageNet mean/std (see `backend/app/vision/restraint.py`). The exported model must output
  exactly 4 scores in the order (OPEN, PARTIAL, CLOSED, UNKNOWN); the loader runs a dummy inference at load
  and refuses any other output shape (restraint then stays UNKNOWN).
* Sample frames during the restraint-check window (after loading, before dispatch), plus loading-phase frames
  so the model sees bars moving. Do not sample consecutive frames densely: at most 2 fps per camera, and
  dedupe near-identical crops.

### 2.2 Classes
Label the **restraint device**, not the rider.

| Class | Definition |
|---|---|
| `open` | restraint clearly raised / unlatched; not in contact with the rider or the closed position |
| `partial` | moving, or stopped between open and closed; any visible gap where the ride's procedure requires none |
| `closed` | in the closed/lowered position per the ride's operating procedure, visible enough to judge |
| `unknown` | cannot be judged from the crop (see occlusion rules). This is a real class, not a fallback for laziness |

`LOCKED` (visible lock indicator) is a domain state reserved for rides with a visible indicator.

**Update (trained-model contract):** the shipped classifier (`backend/app/vision/restraint.py`,
`docs/MODEL_CARD_restraint.md`) outputs 5 scores: OPEN, PARTIAL, CLOSED, LOCKED, NOT_VISIBLE. The label tool
(`training/label_tool/`) uses the matching vocabulary: `OPEN`, `PARTIAL`, `CLOSED_UNVERIFIED` (= `closed`),
`LOCKED` (closed with a visible lock indicator), `no_restraint_visible`, and `unsure` (= `unknown` above, excluded
from training). See `docs/TRAINING_DATA.md`.

### 2.3 Occlusion rules
* If less than ~50 % of the restraint (bar, OTSR shoulder pads, latch region) is visible, label `unknown`.
* If the deciding part (latch / bar-to-lap contact) is hidden, label `unknown` even if the rest is visible.
* Motion blur, glare, darkness that hide the deciding part → `unknown`.
* Record `occlusion` as `none | partial | heavy` and `occluder` as `rider_body | other_rider | operator | object | lighting | out_of_frame`.
* When two labelers disagree between `closed` and anything else, the crop is adjudicated by a third person who
  knows the ride; if still unclear it becomes `unknown`. Never resolve disagreement toward `closed`.

### 2.4 Per-crop record

```json
{
  "crop_id": "rideA-cam1-2026-05-02-clip014-f000312-C2-R1-S2",
  "ride_id": "rideA",
  "camera_id": "platform_cam_1",
  "config_version": "rideA-1.2.0",
  "capture_day": "2026-05-02",
  "clip_id": "clip014",
  "frame_idx": 312,
  "seat_id": "C2-R1-S2",
  "label": "closed",
  "lock_indicator_visible": "na",
  "occupied": true,
  "occlusion": "partial",
  "occluder": "rider_body",
  "lighting": "day",
  "labeler": "L07",
  "adjudicated": false
}
```

### 2.5 Belt labels
Same seat crop, labelled separately from the bar. Label what you **see**, never what the bar suggests.

| Label | Use it when |
|---|---|
| `UNBUCKLED` | you can see the belt is not fastened, also on an empty seat |
| `BUCKLED` | you can see the buckle is fastened. A strap across the lap with the buckle hidden is not enough |
| `no_belt_visible` | no part of a seatbelt can be seen: there is none in the crop, or a jacket or bag covers all of it |
| `unsure` | you can see part of a belt but cannot tell. Never guess `BUCKLED` |

If a jacket or bag also covers the whole lap bar, its bar label is `no_restraint_visible`. If part of the bar shows but you
cannot tell its position, choose `unsure`.

### 2.6 Second opinion
A teammate labels 100 of our own pictures without seeing the first answers. Use `belt`, `restraint` or `phone`:

```bash
.venv/bin/python training/data/second_opinion.py start --task belt
```
```bash
.venv/bin/python training/data/second_opinion.py compare --task belt
```
```bash
.venv/bin/python training/data/second_opinion.py fix --task belt
```

`start` is for the teammate, `compare` counts the disagreements and `fix` shows them one by one. If you disagree on more than
5 in 100, make the rule in this guide clearer, fix the labels and check new pictures with `--round 2`. When you still cannot
agree, choose `unsure`. The teammate's answers never go into the real manifests.

## 3. Dataset splits (avoid leakage)

Frames from the same cycle are near-duplicates, so random frame-level splits massively overstate accuracy.

* Split by **group**, never by frame. Group key = `(ride_id, camera_id, capture_day)`; all crops of a group go
  to one split.
* Test set: whole days (and ideally a whole camera position) never seen in training. Keep at least one
  held-out ride/camera if more than one exists, and report it separately ("new camera" generalisation).
* Validation: separate days from train; used for threshold selection (e.g. the 0.8 `min_confidence`).
* Balance check per split: class counts, occupied vs empty seats, day/night, rain, crowd density.
* Freeze the test set; record its hash; never label-correct the test set after looking at model errors without
  re-adjudicating the whole affected group.

## 4. Loose-article labeling

Label per clip, per frame where the object is visible (keyframes at ≥ 2 fps; interpolate boxes only between
keyframes no more than 1 s apart). One record per object per labeled frame:

```json
{
  "clip_id": "rideA-cam1-2026-05-02-clip014",
  "frame_idx": 312,
  "object_id": "obj3",
  "object_class": "PHONE",
  "raw_class_note": "phone in hand, screen on",
  "bbox": [412.0, 300.5, 448.0, 352.0],
  "bbox_space": "camera_config_pixels",
  "seat_association": "C2-R1-S2",
  "candidate_seats": ["C2-R1-S2"],
  "location": "HAND",
  "secured_state": "UNSECURED",
  "occlusion": "partial",
  "visible_fraction": 0.6,
  "operator_resolution": null,
  "resolution_frame_idx": null,
  "labeler": "L03"
}
```

Field rules:
* `object_class`: one of the `ArticleClass` values (PHONE, HAT, BAG, BOTTLE, CAMERA, KEYS, SUNGLASSES, PLUSH,
  FOOD_CONTAINER, UMBRELLA, CLOTHING, UNKNOWN_HANDHELD).
* `bbox`: x1, y1, x2, y2 in the camera config's pixel space (the same space `FrameObservation` uses).
* `seat_association`: the seat whose rider the object belongs to, `null` for platform objects, `"AMBIGUOUS"`
  when a human cannot decide between seats (then list `candidate_seats`).
* `location`: an `ArticleLocation` value (HAND, LAP, FEET, HEAD, OPEN_BAG, OPEN_POCKET, HANGING, STORAGE_BIN,
  ZIPPERED_POUCH, LOCKER, PLATFORM, RESTRICTED_ZONE, EXIT_PATH, SEAT_UNSPECIFIED, UNKNOWN).
* `secured_state`: `UNSECURED | SECURED | OPERATOR_REMOVED | AMBIGUOUS | NOT_PRESENT` — the ground truth per the
  park's loose-article policy for that ride, not what the model would infer.
* `operator_resolution`: `GUEST_SECURED_ITEM | OPERATOR_REMOVED_ITEM | FALSE_DETECTION_CONFIRMED | null`, with
  `resolution_frame_idx` when the action happened. Label negative examples too: frames where a rider's hand is
  empty, objects in approved bins.

## 5. How evaluation will score (planned; `eval/` is owned by the QA agent)

* **Restraint classifier** (per crop, on the frozen test split): confusion matrix over the 5 classes; the safety
  metric is **false-closed rate** = P(predicted `closed` with conf ≥ threshold | true `open`/`partial`), reported
  with a confidence interval and the number of positives. Also: UNKNOWN rate (coverage) and per-group results.
  A model with any non-trivial false-closed rate must not be enabled.
* **Loose-article detection**: per class precision/recall at IoU 0.5 on objects with `visible_fraction ≥ 0.5`,
  reported separately for in-seat vs platform objects. COCO-only classes are reported as "not supported" for
  HAT/KEYS/SUNGLASSES/CAMERA/CLOTHING.
* **Association**: accuracy of `seat_id` vs `seat_association` over detected objects; ambiguous ground truth must
  produce AMBIGUOUS or a HOLD on all candidate seats.
* **Station level**: per-cycle confusion of the dispatch decision (CLEAR vs HOLD/FAULT) against a labeled
  "should hold" flag; the key metric is missed holds (CLEAR when ground truth says hold), with time-to-HOLD.
* Results are reported with dataset size and split description. No single accuracy number is presented
  without the false-clear / missed-hold numbers next to it.
