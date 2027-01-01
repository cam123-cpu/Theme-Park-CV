# models/

Model weights are **not committed** (gitignored). Fetch and verify them with:

On a Mac there is no plain `python`: write `.venv/bin/python scripts/...` (Windows: `.venv\Scripts\python scripts\...`).

```bash
python scripts/download_models.py          # YOLOX-Nano ONNX (required for video mode)
python scripts/download_models.py --all    # + YOLOX-S ONNX + MediaPipe pose lite
python scripts/download_models.py --check  # verify what is present (size + SHA-256), no download
```

| File | Size (bytes) | SHA-256 | Source | License | Used for |
|---|---|---|---|---|---|
| `yolox_nano.onnx` | 3,659,407 | `c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d` | [YOLOX release 0.1.1rc0](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx) | Apache-2.0 (Megvii) | person + loose-article detection (default, 416x416) |
| `yolox_s.onnx` | 35,858,002 | `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063` | [YOLOX release 0.1.1rc0](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx) | Apache-2.0 (Megvii) | optional, more accurate, ~25x slower on CPU (640x640). Used only if nano is absent |
| `pose_landmarker_lite.task` | 5,777,746 | `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a` | [MediaPipe](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task) | Apache-2.0 (Google) | optional rider keypoints for posture |
| `restraint_classifier.onnx` | - | - | **does not exist** | - | optional; a restraint crop classifier with 4 or 5 classes you train yourself (see `docs/DATA_LABELING_GUIDE.md`, IO spec in `backend/app/vision/restraint.py`). Without it restraint is always UNKNOWN |
| `belt_classifier.onnx` | - | - | **no usable model yet** (trainer: `training/train/train_belt.py`; needs real footage, see `docs/MODEL_CARD_belt.md`) | - | optional; a 3-score belt crop classifier (`UNBUCKLED, BUCKLED, NOT_VISIBLE`, IO spec in `backend/app/vision/belt.py`). Without it, or if it is broken or has the wrong output shape, belt is always NOT_VISIBLE. Until its safety gate passes it can raise UNBUCKLED (confidence capped at 0.6) but never reports BUCKLED |

The app verifies size + SHA-256 against the pinned table in `backend/app/vision/model_table.py` before
using a people detector or pose file; an unverified one is treated as missing (the next verified model is tried).
A lap-bar, belt or phone model that is not in that table is still used, but it can only make a seat stricter: it can raise an open
bar, an open belt or a phone, and never says closed or buckled.

**Who pins what, and when.** The app lets a lap-bar, belt or phone model say more than that only with two hashes in
`model_table.py`, both in that model's entry of `LOCAL_MODELS`:

| Hash | What it is | When |
|---|---|---|
| `sha256` (with `size`) | exactly this model file | after the final test, when the model does not change any more |
| `gate_entry_sha256` | exactly its entry in `training/eval/gate.json` | after `eval_*.py --split test --write-gate` ended with PASSED. That run prints the line |

Cam runs the gate and puts both in one pull request, together with the new `gate.json`, only after Joseph said yes in writing. Joseph
reviews and merges it. The pictures and `seen.json` for a repeat are on the private drive. A repeated run has another time in its
entry, and so another hash: compare the hashes that the model card names, not this one. A new gate run needs a new pin. Today no entry is pinned, so no model is gated.
These hashes notice a file that was changed or mixed up. They do not protect against somebody who can change both files: the code review does.

Our trainers write the names of the scores, in order, into such a model file. The app does not load a file that gives another order, and
reports "class order not confirmed" in the seat's details for one without names (every model made before 2026-12-29). That one is used as before.
`CTD_ALLOW_UNVERIFIED_MODELS=1` also allows an unverified people detector or pose file, and the model is then reported with version `unverified`.
`download_models.py --allow-unpinned` keeps a file whose hash does not match, but the app still refuses it
without that variable.

Pose (optional) also needs the MediaPipe package, which `setup.sh` / `setup.ps1` do not install:
`pip install --no-deps mediapipe && pip install absl-py flatbuffers matplotlib sounddevice`.

Offline / missing weights: the app still starts. Video mode reports `model.health` FAULT with
setup instructions; simulator mode is unaffected. `CTD_MODELS_DIR` overrides this directory.
Manual install: copy the file here; `--check` verifies it.
