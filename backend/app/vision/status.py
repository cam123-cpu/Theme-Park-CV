"""Cheap vision availability report for /api/health and /api/vision/status.

Checks files (size + SHA-256 against the pinned table) and importability only; it
never loads a model or opens a camera.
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
    """Never loads a model. Detector files are verified against the pinned size + SHA-256
    table (``model_table``, memoised on path/size/mtime), so a truncated or corrupt file is
    reported ``model_available: false`` instead of "available" until the run fails."""
    from .belt import BELT_MODEL_FILE, PLACEHOLDER_BELT_MODEL
    from .detectors import detector_candidates
    from .model_table import BY_FILENAME, allow_unverified, verify_cached
    from .pose import POSE_MODEL_FILE
    from .restraint import RESTRAINT_MODEL_FILE

    d = directory or models_dir()
    errors: list[str] = []
    ort_ok = _importable("onnxruntime")
    if not ort_ok:
        errors.append("onnxruntime is not installed")
    candidates = detector_candidates(d)
    chosen = next((c for c in candidates if c.usable), None)
    for c in candidates:
        if c.problem is not None:
            errors.append(
                f"{c.path.name} failed verification ({c.problem})"
                + ("; used anyway (CTD_ALLOW_UNVERIFIED_MODELS=1)" if c.usable else "; re-run download_models.py")
            )
    if not candidates:
        errors.append(f"no detector weights in {d} (expected yolox_nano.onnx)")
    model_available = bool(ort_ok and chosen is not None)

    mp_ok = _importable("mediapipe")
    pose_path = d / POSE_MODEL_FILE
    pose_problem = verify_cached(pose_path, BY_FILENAME[POSE_MODEL_FILE]) if pose_path.is_file() else "missing"
    pose_file_ok = pose_path.is_file() and (pose_problem is None or allow_unverified())
    if pose_path.is_file() and pose_problem is not None:
        errors.append(f"{POSE_MODEL_FILE} failed verification ({pose_problem})")
    pose_available = mp_ok and pose_file_ok
    belt_present = ort_ok and (d / BELT_MODEL_FILE).is_file()
    restraint_trained = ort_ok and (d / RESTRAINT_MODEL_FILE).is_file()

    return {
        "model_available": model_available,
        "model_name": chosen.name if chosen else "no-detector",
        "model_version": chosen.version if chosen else "none",
        "model_path": str(chosen.path) if chosen else None,
        "model_verified": bool(chosen is not None and chosen.problem is None),
        "pose_available": pose_available,
        "pose_method": "mediapipe" if pose_available else "bbox-heuristic",
        "posture_method": "mediapipe-keypoints+rules (unevaluated)" if pose_available else "bbox-heuristic",
        "posture_conf_cap": 0.6,
        "restraint_model": f"onnx:{RESTRAINT_MODEL_FILE}" if restraint_trained else "placeholder-unknown",
        "belt_model": f"onnx:{BELT_MODEL_FILE}" if belt_present else PLACEHOLDER_BELT_MODEL,
        "tracker": "bytetrack-lite/1",
        "error": "; ".join(errors) or None,
        "setup_instructions": SETUP_INSTRUCTIONS,
        "notes": [
            "Restraint state is UNKNOWN unless a trained restraint_classifier.onnx is supplied "
            "(its output shape is validated at load).",
            "Gates, train alignment and operator gesture are not observed in video mode (UNKNOWN).",
            "Posture rules are unevaluated heuristics; posture confidence is capped at 0.6 (below pass_min_conf).",
            "Face blur is detection-only obscuring of detected persons' head regions (no facial recognition); "
            "people the detector misses are not blurred, and with no detector the whole frame is pixelated.",
        ],
    }
