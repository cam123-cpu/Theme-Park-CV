"""Restraint (lap bar / OTSR) state classification.

No trained restraint model exists in this repository. The default
``PlaceholderRestraintClassifier`` therefore ALWAYS returns UNKNOWN with
confidence 0.0, so video mode can never claim a restraint is closed
(DECISIONS #12). ``OnnxRestraintClassifier`` is a reference loader for a model
trained per docs/DATA_LABELING_GUIDE.md.

Expected ONNX IO for ``models/restraint_classifier.onnx``:
  input  float32 [1, 3, 128, 128], RGB, (x/255 - mean) / std with ImageNet
         mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225),
         crop = seat-region bounding box resized (no letterbox) to 128x128
  output float32 [1, 4] logits or probabilities, class order
         (OPEN, PARTIAL, CLOSED, UNKNOWN)
Top-1 below ``min_confidence`` is reported as UNKNOWN. The output shape is
validated at load time with a dummy inference: anything other than exactly 4
values per crop makes the model unavailable (placeholder, always UNKNOWN), so a
wrong model can never be silently mapped onto (OPEN, PARTIAL, CLOSED, UNKNOWN).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from app.domain.models import RestraintState

from .onnx_guard import load_checked_onnx
from .paths import models_dir

log = logging.getLogger(__name__)

RESTRAINT_MODEL_FILE = "restraint_classifier.onnx"
RESTRAINT_CLASSES: tuple[RestraintState, ...] = (
    RestraintState.OPEN,
    RestraintState.PARTIAL,
    RestraintState.CLOSED,
    RestraintState.UNKNOWN,
)
CROP_SIZE = 128
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@runtime_checkable
class RestraintClassifier(Protocol):
    name: str
    trained: bool

    def classify(self, crop_bgr: np.ndarray) -> tuple[RestraintState, float]: ...

    def detail(self) -> dict: ...


class PlaceholderRestraintClassifier:
    """Placeholder: no trained model. Always UNKNOWN, confidence 0.0."""

    name = "placeholder-unknown"
    trained = False

    def __init__(self, reason: str | None = None) -> None:
        self.reason = reason

    def classify(self, crop_bgr: np.ndarray) -> tuple[RestraintState, float]:
        return RestraintState.UNKNOWN, 0.0

    def detail(self) -> dict:
        if self.reason:
            return {"restraint_model": "placeholder-unknown", "restraint_model_error": self.reason}
        return {"restraint_model": "placeholder-unknown"}


def preprocess_restraint_crop(crop_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(crop_bgr, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def _to_probs(out: np.ndarray) -> np.ndarray:
    v = np.asarray(out, dtype=np.float64).reshape(-1)[: len(RESTRAINT_CLASSES)]
    if np.all(v >= 0) and abs(v.sum() - 1.0) < 1e-3:
        return v
    e = np.exp(v - v.max())
    return e / e.sum()


class OnnxRestraintClassifier:
    """Reference implementation for a trained 4-class restraint crop classifier."""

    trained = True

    def __init__(self, model_path: str | Path, min_confidence: float = 0.8) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        # Refused if the model uses external data (onnx_guard); load the checked bytes.
        self._session = ort.InferenceSession(load_checked_onnx(self.model_path), providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        self.min_confidence = min_confidence
        self.name = f"onnx:{self.model_path.name}"
        self._validate_output()

    def _validate_output(self) -> None:
        """Dummy inference on a grey crop: the model must produce exactly 4 class scores."""
        dummy = preprocess_restraint_crop(np.full((CROP_SIZE, CROP_SIZE, 3), 128, np.uint8))
        out = np.asarray(self._session.run(None, {self._input: dummy})[0])
        if out.size != len(RESTRAINT_CLASSES):
            raise ValueError(
                f"restraint model output has shape {tuple(out.shape)} ({out.size} values); "
                f"expected {len(RESTRAINT_CLASSES)} classes (OPEN, PARTIAL, CLOSED, UNKNOWN)"
            )
        if not np.all(np.isfinite(out)):
            raise ValueError("restraint model produced non-finite output on a dummy crop")

    def classify(self, crop_bgr: np.ndarray) -> tuple[RestraintState, float]:
        if crop_bgr is None or crop_bgr.size == 0:
            return RestraintState.UNKNOWN, 0.0
        probs = _to_probs(self._session.run(None, {self._input: preprocess_restraint_crop(crop_bgr)})[0])
        i = int(probs.argmax())
        conf = float(probs[i])
        if conf < self.min_confidence:
            return RestraintState.UNKNOWN, conf
        return RESTRAINT_CLASSES[i], conf

    def detail(self) -> dict:
        return {"restraint_model": self.name, "restraint_min_conf": self.min_confidence}


def create_restraint_classifier(directory: Path | None = None) -> RestraintClassifier:
    path = (directory or models_dir()) / RESTRAINT_MODEL_FILE
    if not path.is_file():
        return PlaceholderRestraintClassifier()
    try:
        return OnnxRestraintClassifier(path)
    except Exception as e:
        log.warning("restraint classifier %s failed to load (%s); using placeholder", path, e)
        return PlaceholderRestraintClassifier(reason=f"{path.name} unavailable: {e}")
