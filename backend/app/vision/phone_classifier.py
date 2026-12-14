"""Binary phone-in-hand classifier on wrist crops (``models/phone_classifier.onnx``).

Optional and **additive only**: ``augment.detect_articles_in_crops`` calls it on the wrist crops the
pipeline already cuts for the detector, and a positive adds one "cell phone" detection (the crop box,
``class_id`` -1 = not a detector class) to the frame. It never removes or down-weights a detector
phone, so it can only make the station stricter (more phone_in_hand evidence -> HOLD / UNKNOWN).

Expected ONNX IO:
  input  float32 [1, 3, 128, 128], RGB, ImageNet mean/std, wrist crop resized with cv2.INTER_AREA
         (``preprocess_phone_crop``; the trainer imports this function)
  output float32 [1, 2] logits or probabilities, class order (no_phone, phone)
Validated at load with a dummy inference (exactly 2 finite values) else unavailable.

Confidence: UNGATED (the default) a positive is capped at ``UNGATED_CONF_CAP`` (0.6). The cap is
lifted only if the committed gate file (``training/eval/gate.json``) has an entry for this exact
file (sha256, pinned in ``model_table.LOCAL_MODELS``) measured on >= 200 HUMAN-labelled real test
wrist crops with phone precision >= ``GATE_MIN_PRECISION`` at the entry's threshold (re-computed here
from the raw counts). Even gated, the classifier only ever ADDS evidence.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .model_table import LOCAL_BY_FILENAME, sha256_of
from .onnx_guard import load_checked_onnx
from .paths import models_dir
from .restraint import GATE_MIN_HUMAN_TEST, UNGATED_CONF_CAP, _gate_entry, _int

log = logging.getLogger(__name__)

PHONE_MODEL_FILE = "phone_classifier.onnx"
PHONE_CLASSES = ("no_phone", "phone")
CROP_SIZE = 128
DEFAULT_THRESHOLD = 0.9  # conservative: a false positive adds a (strict) phone HOLD
GATE_MIN_HUMAN_POSITIVE = 50
GATE_MIN_PRECISION = 0.95
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_phone_crop(crop_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(crop_bgr, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


@dataclass(frozen=True)
class PhoneGate:
    passed: bool
    threshold: float
    reason: str


def phone_gate(model_path: Path, gate_path: Path | None = None) -> PhoneGate:
    model_path = Path(model_path)
    spec = LOCAL_BY_FILENAME.get(model_path.name)
    try:
        sha = sha256_of(model_path)
    except OSError as e:
        return PhoneGate(False, DEFAULT_THRESHOLD, f"cannot hash model: {e}")
    if spec is None or sha != spec.sha256:
        return PhoneGate(False, DEFAULT_THRESHOLD, "model file is not the pinned locally-built model (model_table.LOCAL_MODELS)")
    entry = _gate_entry(gate_path, model_path.name)
    if isinstance(entry, str):
        return PhoneGate(False, DEFAULT_THRESHOLD, entry)
    thr = entry.get("threshold")
    thr_ok = isinstance(thr, (int, float)) and 0.5 <= thr < 1.0
    threshold = float(thr) if thr_ok else DEFAULT_THRESHOLD
    if entry.get("model_sha256") != sha:
        return PhoneGate(False, threshold, "gate.json was measured on a different model file (sha256 mismatch)")
    n_test, n_pos, tp, fp = (_int(entry.get(k)) for k in ("n_human_test", "n_human_positive", "tp_human", "fp_human"))
    if None in (n_test, n_pos, tp, fp) or not thr_ok:
        return PhoneGate(False, threshold, "gate.json entry malformed")
    if n_test < GATE_MIN_HUMAN_TEST or n_pos < GATE_MIN_HUMAN_POSITIVE or tp > n_pos:
        return PhoneGate(False, threshold, f"only {n_test} human test crops / {n_pos} human positives")
    prec = tp / (tp + fp) if tp + fp else 0.0
    if prec < GATE_MIN_PRECISION:
        return PhoneGate(False, threshold, f"phone precision {prec:.1%} < {GATE_MIN_PRECISION:.0%} on human test crops")
    return PhoneGate(True, threshold, f"gated: precision {prec:.1%} on {n_test} human test crops at {threshold:.2f}")


class OnnxPhoneClassifier:
    def __init__(self, model_path: str | Path, gate_path: str | Path | None = None) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        model_bytes = load_checked_onnx(self.model_path)
        opts = None
        if hasattr(ort, "SessionOptions"):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(model_bytes, sess_options=opts, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        self.name = f"onnx:{self.model_path.name}"
        out = np.asarray(self._session.run(None, {self._input: preprocess_phone_crop(np.full((64, 64, 3), 128, np.uint8))})[0])
        if out.size != len(PHONE_CLASSES) or not np.all(np.isfinite(out)):
            raise ValueError(f"phone model output has shape {tuple(out.shape)}; expected 2 finite scores (no_phone, phone)")
        self.gate = phone_gate(self.model_path, Path(gate_path) if gate_path is not None else None)

    def phone_probability(self, crop_bgr: np.ndarray) -> float:
        if crop_bgr is None or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 2:
            return 0.0
        v = np.asarray(self._session.run(None, {self._input: preprocess_phone_crop(crop_bgr)})[0], np.float64).reshape(-1)
        if not (np.all(v >= 0) and abs(v.sum() - 1.0) < 1e-3):
            e = np.exp(v - v.max())
            v = e / e.sum()
        p = float(v[1])
        return p if np.isfinite(p) else 0.0

    def evidence(self, crop_bgr: np.ndarray) -> float | None:
        """Confidence to report for a phone in this crop, or None (adds nothing)."""
        p = self.phone_probability(crop_bgr)
        if p < self.gate.threshold:
            return None
        return p if self.gate.passed else min(p, UNGATED_CONF_CAP)


_cache: dict[str, OnnxPhoneClassifier | None] = {}


def get_phone_classifier(directory: Path | None = None) -> OnnxPhoneClassifier | None:
    """Cached loader: None if the model is absent or fails to load (never raises)."""
    path = (directory or models_dir()) / PHONE_MODEL_FILE
    key = str(path)
    if key not in _cache:
        clf = None
        if path.is_file():
            try:
                clf = OnnxPhoneClassifier(path)
            except Exception as e:
                log.warning("phone classifier %s failed to load (%s); wrist crops use the detector only", path, e)
        _cache[key] = clf
    return _cache[key]
