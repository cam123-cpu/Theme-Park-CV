"""Cheap vision availability report for /api/health and /api/vision/status.

Checks files and importability only; it never loads a model or opens a camera.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from .paths import SETUP_INSTRUCTIONS, models_dir


def _importable(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def vision_status(directory: Path | None = None) -> dict:
    from .detectors import YOLOX_RELEASE, find_detector_model
    from .pose import POSE_MODEL_FILE
    from .restraint import RESTRAINT_MODEL_FILE

    d = directory or models_dir()
    errors: list[str] = []
    ort_ok = _importable("onnxruntime")
    found = find_detector_model(d)
    if not ort_ok:
        errors.append("onnxruntime is not installed")
    if found is None:
        errors.append(f"no detector weights in {d} (expected yolox_nano.onnx)")
    model_available = bool(ort_ok and found is not None)

    mp_ok = _importable("mediapipe")
    pose_file = (d / POSE_MODEL_FILE).is_file()
    pose_available = mp_ok and pose_file
    restraint_trained = ort_ok and (d / RESTRAINT_MODEL_FILE).is_file()

    return {
        "model_available": model_available,
        "model_name": found[1] if found else "no-detector",
        "model_version": YOLOX_RELEASE if found else "none",
        "model_path": str(found[0]) if found else None,
        "pose_available": pose_available,
        "pose_method": "mediapipe" if pose_available else "bbox-heuristic",
        "restraint_model": f"onnx:{RESTRAINT_MODEL_FILE}" if restraint_trained else "placeholder-unknown",
        "belt_model": "none",
        "tracker": "iou-tracker/1",
        "error": "; ".join(errors) or None,
        "setup_instructions": SETUP_INSTRUCTIONS,
        "notes": [
            "Restraint state is UNKNOWN unless a trained restraint_classifier.onnx is supplied.",
            "Gates, train alignment and operator gesture are not observed in video mode (UNKNOWN).",
            "Face blur is detection-only obscuring; no facial recognition.",
        ],
    }
