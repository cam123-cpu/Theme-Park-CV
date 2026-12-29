"""Seat-belt state classification: the plug the pipeline calls (contract: docs/team/CONTRACTS.md, 2-4).

Without ``models/belt_classifier.onnx`` (or if it is broken / has the wrong shape) ``create_belt_classifier``
returns ``PlaceholderBeltClassifier``, which ALWAYS says NOT_VISIBLE / 0.0 and reports
``detail()["belt_model"] == "none"`` (domain/policies.py reads that as "not observed"). It never raises.

``OnnxBeltClassifier`` runs a trained crop classifier and follows the safety pattern of ``restraint.py``
exactly: it is **strictness-only unless gated**.

Expected ONNX IO for ``models/belt_classifier.onnx`` (contract 2):
  input  float32 [1, 3, 128, 128], RGB, ImageNet mean/std, the seat crop resized without letterbox
         (``preprocess_belt_crop`` is the restraint preprocessing: same crop, same function).
  output float32 [1, 3] logits or probabilities in the order (UNBUCKLED, BUCKLED, NOT_VISIBLE).
The output shape is validated at load time with a dummy inference: anything other than exactly 3 finite
values makes the model unavailable (placeholder). So does a file that names its classes in another order
(``onnx_guard.class_order``); one without names is used, and ``detail()["belt_class_order"]`` says "class order not
confirmed". At run time a crop whose output is not exactly 3 finite
values, an unusable crop (not an HxWx3 uint8 image) or any inference error gives (NOT_VISIBLE, 0.0).

Decision rule (probabilities p after softmax):
  * p[UNBUCKLED] >= ``hazard_min`` (0.5) -> UNBUCKLED, confidence = p[UNBUCKLED]. The hazard takes
    precedence: it can only make the station stricter.
  * else, top-1 is BUCKLED and the model is GATED and p[BUCKLED] >= the gate threshold -> BUCKLED.
  * anything else -> NOT_VISIBLE. Gated: confidence = the top probability. UNGATED: confidence 0.0,
    i.e. exactly the placeholder's output, so an unvalidated "buckled" reading certifies nothing.
Ungated, the UNBUCKLED confidence is capped at ``UNGATED_CONF_CAP`` (0.6): a confident UNBUCKLED still
reaches ``immediate_hold_min_conf`` (HOLD). An ungated model can only make video mode stricter.

Safety gate: the model may report BUCKLED only if ALL hold, re-checked here from raw counts (the
committed ``training/eval/gate.json`` is evidence; its "passed" flag is not trusted):
  1. the loaded model bytes match a pinned locally-built entry in ``model_table.LOCAL_MODELS`` (sha256
     of the exact bytes handed to onnxruntime, so the file cannot be swapped between load and gate);
  2. ``gate.json`` has an entry for ``belt_classifier.onnx`` whose ``model_sha256`` equals that sha256, and which
     has the hash of the list of pictures the model was trained on (``seen_sha256``);
  3. that entry was measured on >= ``GATE_MIN_HUMAN_TEST`` (200) HUMAN-labelled real test crops,
     including >= ``GATE_MIN_HUMAN_UNBUCKLED`` (200) truly UNBUCKLED ones;
  4. false-buckled count / unbuckled count <= ``GATE_MAX_FALSE_BUCKLED`` (0.5 %) at the entry's threshold
     (false buckled = truly UNBUCKLED predicted BUCKLED with p[BUCKLED] >= threshold);
  5. nothing that ``eval_belt.py`` refuses: ``refused_because`` is an empty list, the test has human-labelled hidden belts, at
     most 0.5 % of those are called BUCKLED, and at most 0.5 % of the UNBUCKLED crops with labels no person checked, and
  6. exactly this entry is pinned beside the model (``gate_entry_sha256`` in ``model_table.LOCAL_MODELS``).
``CTD_MODEL_GATE_FILE`` works as described in ``restraint.py``: for a review only, and never instead of the pin.
Gate entry keys: ``model_sha256``, ``seen_sha256``, ``threshold``, ``n_human_test``, ``n_human_unbuckled``,
``false_buckled_human``, ``refused_because``, ``n_human_buckled``, ``n_human_not_visible``, ``not_visible_called_buckled_human``,
``n_non_human_unbuckled``, ``false_buckled_non_human``. The three human counts must add up to ``n_human_test``. AI-assisted or other non-human labels never count toward the gate:
they can only close it.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Protocol

import numpy as np

from app.domain.models import BeltState

from .model_table import LOCAL_BY_FILENAME, gate_entry_problem, sha256_of
from .onnx_guard import check_classifier_ops, class_order, load_checked_onnx
from .paths import models_dir
from .restraint import (
    CROP_SIZE,
    GATE_FILE_ENV,
    NO_SEEN_LIST,
    GateDecision,
    _gate_entry,
    _has_seen_list,
    _int,
    _refusal,
    preprocess_restraint_crop,
)

log = logging.getLogger(__name__)

BELT_MODEL_FILE = "belt_classifier.onnx"
BELT_CLASSES: tuple[BeltState, ...] = (BeltState.UNBUCKLED, BeltState.BUCKLED, BeltState.NOT_VISIBLE)
PLACEHOLDER_BELT_MODEL = "none"

UNGATED_CONF_CAP = 0.6
GATE_MIN_HUMAN_TEST = 200
GATE_MIN_HUMAN_UNBUCKLED = 200
GATE_MAX_FALSE_BUCKLED = 0.005

#: Same crop and preprocessing as the lap bar (contract 2); the belt trainer must import this name.
preprocess_belt_crop = preprocess_restraint_crop


class BeltClassifier(Protocol):
    name: str
    trained: bool

    def classify(self, crop_bgr: np.ndarray) -> tuple[BeltState, float]: ...

    def detail(self) -> dict: ...


class PlaceholderBeltClassifier:
    name = PLACEHOLDER_BELT_MODEL  # domain/policies.py reads detail["belt_model"] == "none" as "not observed"
    trained = False

    def __init__(self, reason: str | None = None) -> None:
        self.reason = reason

    def classify(self, crop_bgr: np.ndarray) -> tuple[BeltState, float]:
        return BeltState.NOT_VISIBLE, 0.0

    def detail(self) -> dict:
        if self.reason:
            return {"belt_model": self.name, "belt_model_error": self.reason}
        return {"belt_model": self.name}


def belt_gate(model_path: Path, gate_path: Path | None = None, file_sha256: str | None = None) -> GateDecision:
    """Re-check the committed gate evidence for ``model_path`` (module docstring, "Safety gate")."""
    model_path = Path(model_path)
    spec = LOCAL_BY_FILENAME.get(model_path.name)
    try:
        sha = file_sha256 or sha256_of(model_path)
    except OSError as e:
        return GateDecision(False, None, f"cannot hash model: {e}")
    if spec is None or sha != spec.sha256:
        return GateDecision(False, None, "model file is not the pinned locally-built model (model_table.LOCAL_MODELS)")
    entry = _gate_entry(gate_path, model_path.name)
    if isinstance(entry, str):
        return GateDecision(False, None, entry)
    if entry.get("model_sha256") != sha:
        return GateDecision(False, None, "gate.json was measured on a different model file (sha256 mismatch)")
    if not _has_seen_list(entry):
        return GateDecision(False, None, NO_SEEN_LIST)
    n_test, n_unb, n_fb = (_int(entry.get(k)) for k in ("n_human_test", "n_human_unbuckled", "false_buckled_human"))
    n_buck, n_hid, n_hid_b, n_other, n_other_b = (_int(entry.get(k)) for k in (
        "n_human_buckled", "n_human_not_visible", "not_visible_called_buckled_human", "n_non_human_unbuckled", "false_buckled_non_human"))
    thr = entry.get("threshold")
    if (
        n_test is None
        or n_unb is None
        or n_fb is None
        or None in (n_buck, n_hid, n_hid_b, n_other, n_other_b)
        or isinstance(thr, bool)
        or not isinstance(thr, (int, float))
        or not 0.5 <= thr <= 1.0
    ):
        return GateDecision(False, None, "gate.json entry malformed (needs integer human counts and a threshold in [0.5, 1])")
    if n_test < GATE_MIN_HUMAN_TEST:
        return GateDecision(False, None, f"only {n_test} human-labelled real test crops (< {GATE_MIN_HUMAN_TEST})")
    if n_unb < GATE_MIN_HUMAN_UNBUCKLED or n_unb > n_test or n_fb > n_unb:
        return GateDecision(False, None, f"only {n_unb} human-labelled UNBUCKLED test crops (< {GATE_MIN_HUMAN_UNBUCKLED})")
    rate = n_fb / n_unb
    if rate > GATE_MAX_FALSE_BUCKLED:
        return GateDecision(False, None, f"false-buckled rate {rate:.2%} > {GATE_MAX_FALSE_BUCKLED:.1%} on human test crops")
    # What eval_belt.py refuses, from the counts it recorded: an entry with a threshold is no proof that it did.
    if refused := _refusal(entry):
        return GateDecision(False, None, refused)
    if n_unb + n_buck + n_hid != n_test or n_hid_b > n_hid or n_other_b > n_other:
        return GateDecision(False, None, "gate.json entry: the counts do not add up")
    if not n_hid:
        return GateDecision(False, None, "no human-labelled test crops where the belt is not visible")
    if n_hid_b / n_hid > GATE_MAX_FALSE_BUCKLED:
        return GateDecision(False, None, f"belt not visible, but called BUCKLED: {n_hid_b} of {n_hid} human test crops")
    if n_other and n_other_b / n_other > GATE_MAX_FALSE_BUCKLED:
        return GateDecision(False, None, f"false buckled on labels no person checked: {n_other_b} of {n_other} crops")
    if problem := gate_entry_problem(spec, entry):
        return GateDecision(False, None, problem)
    return GateDecision(True, float(thr), f"gated: false-buckled {n_fb}/{n_unb} on {n_test} human test crops at {thr:.3f}")


def _to_probs(out: np.ndarray) -> np.ndarray | None:
    """Exactly 3 finite scores -> probabilities; anything else -> None (never truncated or padded)."""
    v = np.asarray(out, dtype=np.float64).reshape(-1)
    if v.size != len(BELT_CLASSES) or not np.all(np.isfinite(v)):
        return None
    if np.all(v >= 0) and abs(v.sum() - 1.0) < 1e-3:
        return v
    e = np.exp(v - v.max())
    p = e / e.sum()
    return p if np.all(np.isfinite(p)) else None


def decide(probs: np.ndarray, gate: GateDecision, hazard_min: float = 0.5) -> tuple[BeltState, float]:
    """Map class probabilities (BELT_CLASSES order) to (state, confidence) under the gate (module docstring)."""
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    if probs.size != len(BELT_CLASSES) or not np.all(np.isfinite(probs)):
        return BeltState.NOT_VISIBLE, 0.0
    p = {c: float(probs[i]) for i, c in enumerate(BELT_CLASSES)}
    cap = 1.0 if gate.passed else UNGATED_CONF_CAP
    unbuckled, buckled = p[BeltState.UNBUCKLED], p[BeltState.BUCKLED]
    if unbuckled >= hazard_min:
        return BeltState.UNBUCKLED, min(unbuckled, cap)
    top = max(p, key=p.get)
    if top == BeltState.BUCKLED and gate.passed and gate.threshold is not None and buckled >= gate.threshold:
        return BeltState.BUCKLED, buckled
    if not gate.passed:
        # Ungated: report exactly what the placeholder reports (NOT_VISIBLE, 0.0). Raw probabilities
        # stay in detail() for the bench screen (display only).
        return BeltState.NOT_VISIBLE, 0.0
    return BeltState.NOT_VISIBLE, p[top]


def _usable_crop(crop_bgr) -> bool:
    return (
        isinstance(crop_bgr, np.ndarray)
        and crop_bgr.dtype == np.uint8
        and crop_bgr.ndim == 3
        and crop_bgr.shape[2] == 3
        and min(crop_bgr.shape[:2]) >= 2
    )


class OnnxBeltClassifier:
    """Trained 3-class belt crop classifier (strictness-only unless gated)."""

    trained = True

    def __init__(
        self,
        model_path: str | Path,
        min_confidence: float = 0.8,
        gate_path: str | Path | None = None,
        hazard_min: float = 0.5,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        # Refused if the model uses external data (onnx_guard); load the checked bytes.
        model_bytes = load_checked_onnx(self.model_path)
        check_classifier_ops(model_bytes)  # no endless loops
        opts = None
        if hasattr(ort, "SessionOptions"):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(model_bytes, sess_options=opts, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        # the gate threshold (never below this) decides BUCKLED claims
        self.min_confidence = min_confidence
        self.hazard_min = hazard_min
        self.name = f"onnx:{self.model_path.name}"
        self._validate_output()
        self.class_order = class_order(model_bytes, tuple(c.value for c in BELT_CLASSES))  # raises when it is another one
        log.info("belt classifier: class order: %s", self.class_order)
        # Gate on the hash of the very bytes onnxruntime loaded (no second read of the file).
        self.sha256 = hashlib.sha256(model_bytes).hexdigest()
        g = belt_gate(
            self.model_path,
            Path(gate_path) if gate_path is not None else None,
            file_sha256=self.sha256,
        )
        if g.passed and g.threshold is not None and g.threshold < min_confidence:
            g = GateDecision(True, float(min_confidence), g.reason + f" (threshold raised to {min_confidence:.2f})")
        self.gate = g
        self._last: dict | None = None

    def _validate_output(self) -> None:
        """Dummy inference on a grey crop: the model must produce exactly 3 finite class scores."""
        dummy = preprocess_belt_crop(np.full((CROP_SIZE, CROP_SIZE, 3), 128, np.uint8))
        out = np.asarray(self._session.run(None, {self._input: dummy})[0])
        if out.size != len(BELT_CLASSES):
            raise ValueError(
                f"belt model output has shape {tuple(out.shape)} ({out.size} values); "
                "expected 3 classes (UNBUCKLED, BUCKLED, NOT_VISIBLE)"
            )
        if not np.all(np.isfinite(out)):
            raise ValueError("belt model produced non-finite output on a dummy crop")

    def probabilities(self, crop_bgr: np.ndarray) -> np.ndarray | None:
        out = self._session.run(None, {self._input: preprocess_belt_crop(crop_bgr)})[0]
        return _to_probs(out)

    def classify(self, crop_bgr: np.ndarray) -> tuple[BeltState, float]:
        self._last = None
        if not _usable_crop(crop_bgr):
            return BeltState.NOT_VISIBLE, 0.0
        try:
            probs = self.probabilities(crop_bgr)
        except Exception as e:  # contract 3: never raises
            log.warning("belt classifier inference failed (%s); reporting NOT_VISIBLE", e)
            return BeltState.NOT_VISIBLE, 0.0
        if probs is None:
            return BeltState.NOT_VISIBLE, 0.0
        st, conf = decide(probs, self.gate, self.hazard_min)
        self._last = {c.value: round(float(probs[i]), 4) for i, c in enumerate(BELT_CLASSES)}
        return st, conf

    def detail(self) -> dict:
        d = {
            "belt_model": self.name,
            "belt_class_order": self.class_order,
            "belt_min_conf": self.min_confidence,
            "belt_gate": "passed" if self.gate.passed else "not passed",
            "belt_gate_reason": self.gate.reason,
        }
        if os.environ.get(GATE_FILE_ENV):  # the evidence is not the reviewed training/eval/gate.json
            d["belt_gate_file_override"] = GATE_FILE_ENV
        if not self.gate.passed:
            d["belt_conf_cap"] = UNGATED_CONF_CAP
            d["belt_mode"] = "strictness-only (ungated: can raise UNBUCKLED, never reports BUCKLED)"
        if self._last is not None:
            d["belt_probs"] = dict(self._last)
        return d


def create_belt_classifier(directory: Path | None = None) -> BeltClassifier:
    """Never raises: a missing, broken or wrong-shape model file gives the placeholder."""
    try:
        path = (directory or models_dir()) / BELT_MODEL_FILE
        if not path.is_file():
            return PlaceholderBeltClassifier()
    except Exception as e:
        return PlaceholderBeltClassifier(reason=f"{BELT_MODEL_FILE} unavailable: {e}")
    try:
        return OnnxBeltClassifier(path)
    except Exception as e:
        log.warning("belt classifier %s failed to load (%s); using placeholder", path, e)
        return PlaceholderBeltClassifier(reason=f"{path.name} unavailable: {e}")
