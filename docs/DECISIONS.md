# Decisions and assumptions

Each entry: decision — rationale. Review items marked **[REVIEW]**.

1. **Stack**: Python 3.13 + FastAPI + Pydantic v2 backend; React + TypeScript + Vite frontend; SQLite (stdlib `sqlite3`) for runs/audit; WebSocket stream. — Matches the brief; everything installs from PyPI/npm with no paid keys.
2. **Detector: YOLOX-Nano ONNX (Megvii, Apache-2.0) via onnxruntime CPU.** Optional YOLOX-S. — Verified on this machine (Python 3.13, Windows, CPU): ~13 ms/frame for nano. Permissive license.
3. **Ultralytics YOLO not used.** — AGPL-3.0 (or paid enterprise license) would create license risk for a future commercial product.
4. **Pose: MediaPipe Pose Landmarker (Apache-2.0), optional.** It is installed with `--no-deps`, because its `opencv-contrib-python` dependency clashes with `opencv-python-headless`. Fallback: a bbox-geometry lean/slump heuristic, clearly labelled.
5. **Tracker: custom greedy IoU tracker (numpy only).** — ByteTrack (MIT) drags in torch/lap/cython_bbox, which are awkward on py3.13 Windows. Station cameras are static, so IoU tracking is adequate for a demo.
6. **Model weights are not committed.** `scripts/download_models.py` fetches them into `models/` and checks SHA-256. When weights are missing, video mode reports `model.health` FAULT and simulator mode is unaffected.
7. **Decision has four values (CLEAR/PENDING/HOLD/FAULT).** PENDING ("still verifying") was added so that seats can visibly turn green one by one without the station flashing HOLD. PENDING never permits READY.
8. **Operator confirmation is a separate human step.** The operator *visual-check gesture* is a vision/simulated check (`operator.visual_check`). The operator *confirm button* is a human action that is accepted only when every check is CLEAR. READY requires both. — Keeps the human in the loop. **[REVIEW]** whether a real deployment wants confirmation before or after the vision clear.
9. **A pending loose-article warning does not revoke READY but refuses DISPATCH.** — The brief asks that single low-confidence detections not flicker the station. Refusing dispatch keeps "unknown ≠ safe".
10. **Empty-seat open restraint defaults to WARN (non-blocking)** and is configurable as PASS/WARN/HOLD. **[REVIEW]** Many parks require all restraints closed before dispatch; set `empty_seat_restraint_policy: HOLD` for that.
11. **OVERRIDE is narrow.** It can only cover an UNKNOWN check (for example an occluded seat that the operator physically verified), needs a typed reason, is displayed as OPERATOR_CONFIRMED/OVERRIDDEN, and never applies to HOLD or FAULT.
12. **Video mode will normally HOLD.** No trained restraint classifier exists, so restraint is reported UNKNOWN, and the placeholder camera covers only 4 seats and no gates. — This is honest by design: video mode demonstrates detection, association and health monitoring, not a dispatchable clear.
13. **Simulated confidences.** The simulator generates confidences from scene conditions (lighting, occlusion) with seeded noise. These are labelled SIMULATED_GROUND_TRUTH, never MODEL_INFERENCE.
14. **No facial recognition.** Face blur in video mode blurs the head region (pose head keypoints when available, else the top ~32% of each person box). Haar face detection is used automatically only if the OpenCV build ships it (opencv-python-headless 5.x does not). No identity is ever computed.
16. **Video EMPTY confidence is 0.6, below occupancy_min_conf.** A detector miss must never certify a seat empty; seats with no detected person report occupancy UNKNOWN → HOLD.
15. **Single active run.** Starting a run stops the previous one. — This is a demo, and it removes concurrency hazards.
