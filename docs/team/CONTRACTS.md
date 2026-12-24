# Contracts: what the three tracks agree on

These let everyone build at the same time without waiting. **Frozen.** Joseph edits this file, only after all three agree.

## Who owns what

| Person | Track | Files |
|---|---|---|
| Joseph | Live demo app, merging | Everything not listed below: `backend/app` (except Cam's files), `frontend/`, `config/`, `scripts/`, `README.md`, `docs/team/` |
| Cam | Models (the CNNs) | `training/train/`, `training/eval/`, `training/synth/`, `backend/app/vision/{belt,restraint,phone_classifier,model_table,onnx_guard}.py`, `backend/tests/models/`, `docs/MODEL_CARD_*` |
| Ryan | Data | `training/data/`, `training/label_tool/`, `backend/tests/training/`, `data/`, `sample_data/`, `docs/FILMING.md`, data docs |

The exact list is `OWNERS` in `scripts/team.py`. You may read and import anyone's code; you may only edit your own.

## 1. Labels (Ryan writes, Cam reads)

One JSONL manifest per task in `training/data/`: `<task>_manifest.jsonl`. Record format: `common.make_record`.

| Task | Labels | Crop |
|---|---|---|
| `restraint` | `OPEN`, `PARTIAL`, `CLOSED_UNVERIFIED`, `LOCKED`, `no_restraint_visible`, `unsure` | seat crop |
| `belt` | `UNBUCKLED`, `BUCKLED`, `no_belt_visible`, `unsure` | the same seat crop |
| `phone` | `phone`, `no_phone`, `unsure` | wrist crop from `app.vision.augment.wrist_crop_regions` |

- Seat crop = `app.vision.pipeline.VideoSource._crop` on the 960 px wide frame.
- Trainable means: no `excluded` key, label is not empty or `unsure`, and `label_source` is `human`, `ai_assisted` or
  `open_images_bbox`. **`staged` is never trainable.** Only `human` counts towards a safety gate.
- `split` is `train`, `val` or `test`. One filming day is one `group_id` and sits in exactly one split.

## 2. Model files (Cam produces, Joseph's app loads)

All go in `models/` (never committed; shared through the team's private drive).
Input for all three: float32 `[1, 3, 128, 128]`, RGB, ImageNet mean/std, crop resized without letterbox.

| File | Output, in this order |
|---|---|
| `restraint_classifier.onnx` | `OPEN, PARTIAL, CLOSED, LOCKED, UNKNOWN` |
| `belt_classifier.onnx` | `UNBUCKLED, BUCKLED, NOT_VISIBLE` |
| `phone_classifier.onnx` | `no_phone, phone` |

## 3. Belt plug (Cam fills in, already wired into the app)

`backend/app/vision/belt.py`: `create_belt_classifier(directory=None)` returns an object with `name`, `trained`,
`classify(crop_bgr) -> (BeltState, confidence)` and `detail() -> dict`. It never raises: a missing or broken model file
gives the placeholder. Until the gate passes, a BUCKLED reading is reported as `(NOT_VISIBLE, 0.0)`, and an UNBUCKLED
reading is capped at 0.6, exactly like the lap bar.

## 4. Raw scores for the bench screen (Cam provides, Joseph displays)

Per seat, in `SeatObservation.detail`:
- `restraint_probs`: `{"OPEN": 0.0, "PARTIAL": 0.0, "CLOSED": 0.0, "LOCKED": 0.0, "UNKNOWN": 0.0}` (exists today)
- `belt_probs`: `{"UNBUCKLED": 0.0, "BUCKLED": 0.0, "NOT_VISIBLE": 0.0}`
- `restraint_gate` / `belt_gate`: `"passed"` or `"not passed"`

A key is absent when there is no model. Phones reach the app as normal loose-article detections.
**Raw scores are display only.** They never feed CLEAR, HOLD, Confirm or Dispatch.
