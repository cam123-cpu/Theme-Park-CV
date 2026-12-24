"""Restraint (lap bar / OTSR) state classification.

Without ``models/restraint_classifier.onnx`` the ``PlaceholderRestraintClassifier`` ALWAYS returns
UNKNOWN with confidence 0.0, so video mode can never claim a restraint is closed (DECISIONS #12).
``OnnxRestraintClassifier`` runs a trained crop classifier (training/train/train_restraint.py,
docs/MODEL_CARD_restraint.md) and is **strictness-only unless gated** (see "Safety gate").

Expected ONNX IO for ``models/restraint_classifier.onnx``:
  input  float32 [1, 3, 128, 128], RGB, (x/255 - mean) / std with ImageNet
         mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225),
         crop = seat-region bounding box resized (cv2.INTER_AREA, no letterbox) to 128x128
         (``preprocess_restraint_crop``; the trainer imports this very function, so train and
         inference preprocessing are identical)
  output float32 [1, K] logits or probabilities, one of two contracts:
         K=4 (legacy):  (OPEN, PARTIAL, CLOSED, UNKNOWN)
         K=5 (current): (OPEN, PARTIAL, CLOSED, LOCKED, UNKNOWN) where CLOSED = down but the latch /
                        lock indicator is not visible ("closed, unverified"), LOCKED = down with a
                        visible engaged indicator, UNKNOWN = restraint not visible / not judgeable.
The output shape is validated at load time with a dummy inference: anything other than exactly 4 or
5 values per crop makes the model unavailable (placeholder, always UNKNOWN), so a wrong model can
never be silently mapped onto the class order.

Decision rule (probabilities p after softmax; hazard = p[OPEN] + p[PARTIAL], secure = p[CLOSED] +
p[LOCKED]):
  * hazard >= ``hazard_min`` (0.5)  -> OPEN or PARTIAL (whichever is larger), confidence = hazard.
    Hazards take precedence over everything else: they can only make the station stricter.
  * else, top-1 is CLOSED/LOCKED and the model is GATED and secure >= the gate threshold
    -> CLOSED / LOCKED with confidence = secure.
  * anything else -> UNKNOWN. Gated: confidence = the top probability. UNGATED: confidence 0.0,
    i.e. exactly the placeholder's output, so an unvalidated "closed" reading neither certifies (no
    ride config can turn it into a PASS; ``pass_min_conf`` may legally be as low as 0.5) nor becomes
    an overridable degraded reading (the evaluator refuses overrides below confidence 0.2).
Ungated, hazard confidences are capped at ``UNGATED_CONF_CAP`` (0.6, like posture): a confident OPEN
still reaches ``immediate_hold_min_conf`` (HOLD). An ungated model can therefore only ever make
video mode stricter than having no model at all.

Safety gate: the model may certify CLOSED/LOCKED only if ALL hold, re-checked here from raw counts
(the committed ``training/eval/gate.json`` is evidence, its "passed" flag is not trusted):
  1. the model file matches a pinned locally-built entry in ``model_table.LOCAL_MODELS`` (sha256);
  2. ``gate.json`` has an entry for this file whose ``model_sha256`` equals the file's sha256;
  3. that entry was measured on >= ``GATE_MIN_HUMAN_TEST`` (200) HUMAN-labelled real test crops,
     including >= ``GATE_MIN_HUMAN_UNSAFE`` (200) truly OPEN/PARTIAL ones (a 0.5 % rate is not
     resolvable on fewer), and
  4. false-secure count / unsafe count <= ``GATE_MAX_FALSE_SECURE`` (0.5 %) at the entry's threshold
     (false secure = truly OPEN/PARTIAL predicted CLOSED/LOCKED with secure >= threshold).
AI-assisted or Open-Images-derived labels never count toward the gate.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from app.domain.models import RestraintState

from .model_table import LOCAL_BY_FILENAME, sha256_of
from .onnx_guard import load_checked_onnx
from .paths import REPO_ROOT, models_dir

log = logging.getLogger(__name__)

RESTRAINT_MODEL_FILE = "restraint_classifier.onnx"
RESTRAINT_CLASSES: tuple[RestraintState, ...] = (  # legacy 4-score contract
    RestraintState.OPEN,
    RestraintState.PARTIAL,
    RestraintState.CLOSED,
    RestraintState.UNKNOWN,
)
RESTRAINT_CLASSES_V2: tuple[RestraintState, ...] = (  # 5-score contract (CLOSED = closed, latch unverified)
    RestraintState.OPEN,
    RestraintState.PARTIAL,
    RestraintState.CLOSED,
    RestraintState.LOCKED,
    RestraintState.UNKNOWN,
)
CLASS_CONTRACTS: dict[int, tuple[RestraintState, ...]] = {4: RESTRAINT_CLASSES, 5: RESTRAINT_CLASSES_V2}
HAZARD_STATES = frozenset({RestraintState.OPEN, RestraintState.PARTIAL})
SECURE_STATES = frozenset({RestraintState.CLOSED, RestraintState.LOCKED})
CROP_SIZE = 128
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

UNGATED_CONF_CAP = 0.6
GATE_MIN_HUMAN_TEST = 200
GATE_MIN_HUMAN_UNSAFE = 200
GATE_MAX_FALSE_SECURE = 0.005
GATE_FILE_ENV = "CTD_MODEL_GATE_FILE"


def gate_file() -> Path:
    env = os.environ.get(GATE_FILE_ENV)
    return Path(env) if env else REPO_ROOT / "training" / "eval" / "gate.json"


@dataclass(frozen=True)
class GateDecision:
    passed: bool
    threshold: float | None
    reason: str


def _int(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def restraint_gate(model_path: Path, gate_path: Path | None = None, file_sha256: str | None = None) -> GateDecision:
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
    n_test, n_unsafe, n_fs = (_int(entry.get(k)) for k in ("n_human_test", "n_human_unsafe", "false_secure_human"))
    thr = entry.get("threshold")
    if n_test is None or n_unsafe is None or n_fs is None or not isinstance(thr, (int, float)) or not 0.5 <= thr <= 1.0:
        return GateDecision(False, None, "gate.json entry malformed (needs integer human counts and a threshold in [0.5, 1])")
    if n_test < GATE_MIN_HUMAN_TEST:
        return GateDecision(False, None, f"only {n_test} human-labelled real test crops (< {GATE_MIN_HUMAN_TEST})")
    if n_unsafe < GATE_MIN_HUMAN_UNSAFE or n_unsafe > n_test or n_fs > n_unsafe:
        return GateDecision(False, None, f"only {n_unsafe} human-labelled OPEN/PARTIAL test crops (< {GATE_MIN_HUMAN_UNSAFE})")
    rate = n_fs / n_unsafe
    if rate > GATE_MAX_FALSE_SECURE:
        return GateDecision(False, None, f"false-secure rate {rate:.2%} > {GATE_MAX_FALSE_SECURE:.1%} on human test crops")
    return GateDecision(True, float(thr), f"gated: false-secure {n_fs}/{n_unsafe} on {n_test} human test crops at {thr:.3f}")


def _gate_entry(gate_path: Path | None, filename: str) -> dict | str:
    p = Path(gate_path) if gate_path is not None else gate_file()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return f"no gate file ({p.name})"
    except (OSError, ValueError) as e:
        return f"gate file unreadable: {e}"
    models = data.get("models") if isinstance(data, dict) else None
    # A garbled gate file ("models": [] / "x" / null) is "no evidence", never an exception.
    entry = models.get(filename) if isinstance(models, dict) else None
    return entry if isinstance(entry, dict) else f"gate file has no entry for {filename}"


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


def _to_probs(out: np.ndarray, k: int = len(RESTRAINT_CLASSES)) -> np.ndarray:
    v = np.asarray(out, dtype=np.float64).reshape(-1)[:k]
    if np.all(v >= 0) and abs(v.sum() - 1.0) < 1e-3:
        return v
    e = np.exp(v - v.max())
    return e / e.sum()


def decide(
    probs: np.ndarray, classes: tuple[RestraintState, ...], gate: GateDecision, hazard_min: float = 0.5
) -> tuple[RestraintState, float]:
    """Map class probabilities to (state, confidence) under the gate (module docstring)."""
    p = {c: float(probs[i]) for i, c in enumerate(classes)}
    hazard = p.get(RestraintState.OPEN, 0.0) + p.get(RestraintState.PARTIAL, 0.0)
    secure = p.get(RestraintState.CLOSED, 0.0) + p.get(RestraintState.LOCKED, 0.0)
    cap = 1.0 if gate.passed else UNGATED_CONF_CAP
    if not all(np.isfinite(list(p.values()))):
        return RestraintState.UNKNOWN, 0.0
    if hazard >= hazard_min:
        st = RestraintState.OPEN if p[RestraintState.OPEN] >= p[RestraintState.PARTIAL] else RestraintState.PARTIAL
        return st, min(hazard, cap)
    top = max(p, key=p.get)
    if top in SECURE_STATES and gate.passed and gate.threshold is not None and secure >= gate.threshold:
        st = RestraintState.LOCKED if p.get(RestraintState.LOCKED, 0.0) > p[RestraintState.CLOSED] else RestraintState.CLOSED
        return st, secure
    if not gate.passed:
        # Ungated: report exactly what the placeholder reports (UNKNOWN, 0.0). A non-zero confidence
        # would make the reading overridable (evaluator OVERRIDE_CONF_FLOOR), i.e. an unvalidated
        # model would LOOSEN video mode compared with no model. Raw probabilities stay in detail().
        return RestraintState.UNKNOWN, 0.0
    conf = secure if top in SECURE_STATES else p[top]
    return RestraintState.UNKNOWN, conf


class OnnxRestraintClassifier:
    """Trained 4- or 5-class restraint crop classifier (strictness-only unless gated)."""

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
        opts = None
        if hasattr(ort, "SessionOptions"):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(model_bytes, sess_options=opts, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        # kept for API compatibility: the gate threshold (never below this) decides secure claims
        self.min_confidence = min_confidence
        self.hazard_min = hazard_min
        self.name = f"onnx:{self.model_path.name}"
        self.classes = self._validate_output()
        g = restraint_gate(self.model_path, Path(gate_path) if gate_path is not None else None)
        if g.passed and g.threshold is not None and g.threshold < min_confidence:
            g = GateDecision(True, float(min_confidence), g.reason + f" (threshold raised to {min_confidence:.2f})")
        self.gate = g
        self._last: dict | None = None

    def _validate_output(self) -> tuple[RestraintState, ...]:
        """Dummy inference on a grey crop: the model must produce exactly 4 or 5 class scores."""
        dummy = preprocess_restraint_crop(np.full((CROP_SIZE, CROP_SIZE, 3), 128, np.uint8))
        out = np.asarray(self._session.run(None, {self._input: dummy})[0])
        if out.size not in CLASS_CONTRACTS:
            raise ValueError(
                f"restraint model output has shape {tuple(out.shape)} ({out.size} values); "
                "expected 4 classes (OPEN, PARTIAL, CLOSED, UNKNOWN) "
                "or 5 classes (OPEN, PARTIAL, CLOSED, LOCKED, UNKNOWN)"
            )
        if not np.all(np.isfinite(out)):
            raise ValueError("restraint model produced non-finite output on a dummy crop")
        return CLASS_CONTRACTS[out.size]

    def probabilities(self, crop_bgr: np.ndarray) -> np.ndarray:
        out = self._session.run(None, {self._input: preprocess_restraint_crop(crop_bgr)})[0]
        return _to_probs(out, len(self.classes))

    def classify(self, crop_bgr: np.ndarray) -> tuple[RestraintState, float]:
        if crop_bgr is None or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 2:
            self._last = None
            return RestraintState.UNKNOWN, 0.0
        probs = self.probabilities(crop_bgr)
        st, conf = decide(probs, self.classes, self.gate, self.hazard_min)
        self._last = {c.value: round(float(probs[i]), 4) for i, c in enumerate(self.classes)}
        return st, conf

    def detail(self) -> dict:
        d = {
            "restraint_model": self.name,
            "restraint_min_conf": self.min_confidence,
            "restraint_gate": "passed" if self.gate.passed else "not passed",
            "restraint_gate_reason": self.gate.reason,
        }
        if not self.gate.passed:
            d["restraint_conf_cap"] = UNGATED_CONF_CAP
            d["restraint_mode"] = "strictness-only (ungated: can raise OPEN/PARTIAL, never certifies CLOSED/LOCKED)"
        if self._last is not None:
            d["restraint_probs"] = dict(self._last)
        return d


def create_restraint_classifier(directory: Path | None = None) -> RestraintClassifier:
    path = (directory or models_dir()) / RESTRAINT_MODEL_FILE
    if not path.is_file():
        return PlaceholderRestraintClassifier()
    try:
        return OnnxRestraintClassifier(path)
    except Exception as e:
        log.warning("restraint classifier %s failed to load (%s); using placeholder", path, e)
        return PlaceholderRestraintClassifier(reason=f"{path.name} unavailable: {e}")
