"""Binary phone-in-hand classifier on wrist crops (``models/phone_classifier.onnx``).

Optional and **additive only**: ``augment.detect_articles_in_crops`` calls it on the wrist crops the
pipeline already cuts for the detector, and a positive adds one "cell phone" detection (the crop box,
``class_id`` -1 = not a detector class) to the frame. It never removes or down-weights a detector
phone, so it can only make the station stricter (more phone_in_hand evidence -> HOLD / UNKNOWN).

Expected ONNX IO:
  input  float32 [1, 3, 128, 128], RGB, ImageNet mean/std, wrist crop resized with cv2.INTER_AREA
         (``preprocess_phone_crop``; the trainer imports this function)
  output float32 [1, 2] logits or probabilities, class order (no_phone, phone)
Validated at load with a dummy inference (exactly 2 finite values) else unavailable. A file that names its classes in
another order (``onnx_guard.class_order``) is unavailable too; one without names is used, and ``class_order`` says so.

A crop the model cannot judge (not an HxWx3 uint8 image, an inference error, or anything other than 2
finite scores) is **unknown, not "no phone"**: ``phone_probability`` returns NaN, which no comparison
accepts as a low or a high score, ``evidence`` returns None (adds nothing, so the detector's own findings
stand exactly as they would without this classifier), the reason is logged and kept in ``read_error``.

Confidence: UNGATED (the default) a positive is capped at ``UNGATED_CONF_CAP`` (0.6). The cap is
lifted only if the committed gate file (``training/eval/gate.json``) has an entry for this exact
file (sha256, pinned in ``model_table.LOCAL_MODELS``), with the hash of the list of pictures it was trained
on (``seen_sha256``), measured on >= 200 HUMAN-labelled real test
wrist crops with phone precision >= ``GATE_MIN_PRECISION`` and >= ``GATE_MIN_RECALL`` of the phones found at the entry's
threshold (re-computed here from the raw counts, which must be possible), refused by nothing in the evaluation
(``refused_because`` is an empty list), and exactly that entry is pinned beside the model (``gate_entry_sha256`` in the table). Even gated, the classifier only ever ADDS evidence.
An entry with a threshold above ``DEFAULT_THRESHOLD`` does not pass: the app would report fewer phones than without a gate.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .model_table import LOCAL_BY_FILENAME, gate_entry_problem, sha256_of
from .onnx_guard import check_classifier_ops, class_order, load_checked_onnx
from .paths import models_dir
from .restraint import (
    GATE_MIN_HUMAN_TEST,
    NO_SEEN_LIST,
    UNGATED_CONF_CAP,
    _gate_entry,
    _has_seen_list,
    _int,
    _refusal,
    _threshold_ok,
    _to_probs,
    usable_crop,
)

log = logging.getLogger(__name__)

PHONE_MODEL_FILE = "phone_classifier.onnx"
PHONE_CLASSES = ("no_phone", "phone")
CROP_SIZE = 128
DEFAULT_THRESHOLD = 0.9  # conservative: a false positive adds a (strict) phone HOLD
GATE_MIN_HUMAN_POSITIVE = 50
GATE_MIN_PRECISION = 0.95
#: Task 16, the only place for this number (eval_phone.py imports it). A judgement, not a standard; Joseph and Ryan still have
#: to agree. Without it a model that finds 1 of 50 phones passes, because precision says nothing about missed ones.
GATE_MIN_RECALL = 0.5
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


def phone_gate(model_path: Path, gate_path: Path | None = None, file_sha256: str | None = None, *, as_if_pinned: bool = False) -> PhoneGate:
    """Re-check the committed gate evidence for ``model_path`` (module docstring, "Confidence"). ``as_if_pinned`` is only for
    eval_phone.py, which reports the limit that a new entry will give once it is reviewed and pinned."""
    model_path = Path(model_path)
    spec = LOCAL_BY_FILENAME.get(model_path.name)
    try:
        sha = file_sha256 or sha256_of(model_path)
    except OSError as e:
        return PhoneGate(False, DEFAULT_THRESHOLD, f"cannot hash model: {e}")
    if spec is None or sha != spec.sha256:
        return PhoneGate(False, DEFAULT_THRESHOLD, "model file is not the pinned locally-built model (model_table.LOCAL_MODELS)")
    entry = _gate_entry(gate_path, model_path.name)
    if isinstance(entry, str):
        return PhoneGate(False, DEFAULT_THRESHOLD, entry)
    thr = entry.get("threshold")
    thr_ok = _threshold_ok(thr) and thr < 1.0
    # Until the entry passes, its threshold may only add evidence: a high one would silence the classifier.
    threshold = min(float(thr), DEFAULT_THRESHOLD) if thr_ok else DEFAULT_THRESHOLD
    if entry.get("model_sha256") != sha:
        return PhoneGate(False, threshold, "gate.json was measured on a different model file (sha256 mismatch)")
    if not _has_seen_list(entry):
        return PhoneGate(False, threshold, NO_SEEN_LIST)
    n_test, n_pos, tp, fp = (_int(entry.get(k)) for k in ("n_human_test", "n_human_positive", "tp_human", "fp_human"))
    if None in (n_test, n_pos, tp, fp) or not thr_ok:
        return PhoneGate(False, threshold, "gate.json entry malformed")
    if n_test < GATE_MIN_HUMAN_TEST or n_pos < GATE_MIN_HUMAN_POSITIVE:
        return PhoneGate(False, threshold, f"only {n_test} human test crops / {n_pos} human positives")
    if refused := _refusal(entry):
        return PhoneGate(False, threshold, refused)
    if n_pos > n_test or tp > n_pos or fp > n_test - n_pos:
        return PhoneGate(False, threshold, "gate.json entry: the counts do not add up")
    prec = tp / (tp + fp) if tp + fp else 0.0
    if prec < GATE_MIN_PRECISION:
        return PhoneGate(False, threshold, f"phone precision {prec:.1%} < {GATE_MIN_PRECISION:.0%} on human test crops")
    if tp / n_pos < GATE_MIN_RECALL:
        return PhoneGate(False, threshold, f"finds {tp} of {n_pos} phones on human test crops (< {GATE_MIN_RECALL:.0%})")
    if thr > DEFAULT_THRESHOLD:  # its precision was measured at that limit, so using a lower one and calling it passed is no way out
        return PhoneGate(False, threshold, f"its limit {thr:.2f} is above {DEFAULT_THRESHOLD}: the app would find fewer phones than without a gate")
    if not as_if_pinned and (problem := gate_entry_problem(spec, entry)):
        return PhoneGate(False, threshold, problem)
    return PhoneGate(True, float(thr), f"gated: precision {prec:.1%}, finds {tp} of {n_pos} phones, on {n_test} human test crops at {thr:.2f}")


class OnnxPhoneClassifier:
    def __init__(self, model_path: str | Path, gate_path: str | Path | None = None) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        model_bytes = load_checked_onnx(self.model_path)
        check_classifier_ops(model_bytes)  # no endless loops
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
        self.class_order = class_order(model_bytes, PHONE_CLASSES)  # raises when it is another one
        log.info("phone classifier: class order: %s", self.class_order)
        # Gate on the hash of the very bytes onnxruntime loaded (no second read of the file).
        self.sha256 = hashlib.sha256(model_bytes).hexdigest()
        self.gate = phone_gate(
            self.model_path,
            Path(gate_path) if gate_path is not None else None,
            file_sha256=self.sha256,
        )
        self.read_error: str | None = None  # why the last crop could not be judged; None = it was judged

    def phone_probability(self, crop_bgr: np.ndarray) -> float:
        """P(phone), or NaN when the crop could not be judged ("unknown", never "no phone"). Never raises."""
        if not usable_crop(crop_bgr):
            return self._unknown("unusable crop (needs an HxWx3 uint8 image)")
        try:
            out = self._session.run(None, {self._input: preprocess_phone_crop(crop_bgr)})[0]
            v = _to_probs(out, len(PHONE_CLASSES))
        except Exception as e:  # one bad frame must not stop the station
            return self._unknown(f"inference failed: {e}")
        if v is None:
            return self._unknown(f"model output is not {len(PHONE_CLASSES)} finite scores")
        self.read_error = None
        return float(v[1])

    def _unknown(self, reason: str) -> float:
        if reason != self.read_error:  # once per run of identical failures, not once per frame
            log.warning("phone classifier: %s; crop is unknown, using the detector only", reason)
        self.read_error = reason
        return float("nan")

    def evidence(self, crop_bgr: np.ndarray) -> float | None:
        """Confidence to report for a phone in this crop, or None (adds nothing)."""
        p = self.phone_probability(crop_bgr)
        if not p >= self.gate.threshold:  # also true for NaN (unknown)
            return None
        return p if self.gate.passed else min(p, UNGATED_CONF_CAP)


_cache: dict[str, OnnxPhoneClassifier | None] = {}


def get_phone_classifier(directory: Path | None = None) -> OnnxPhoneClassifier | None:
    """Cached loader: None if the model is absent or fails to load (never raises)."""
    path = (directory or models_dir()) / PHONE_MODEL_FILE
    key = str(path)
    if key not in _cache:
        clf = None
        try:
            if path.is_file():
                clf = OnnxPhoneClassifier(path)
        except Exception as e:
            log.warning("phone classifier %s failed to load (%s); wrist crops use the detector only", path, e)
        _cache[key] = clf
    return _cache[key]
