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
never be silently mapped onto the class order. The file can also name its classes in order (``onnx_guard.class_order``,
written by our exporter): another order makes the model unavailable too, and without names it is used as before and
``detail()["restraint_class_order"]`` says "class order not confirmed". At run time a crop whose output is not exactly that many
finite values, an unusable crop (not an HxWx3 uint8 image) or any inference error gives (UNKNOWN, 0.0),
never an exception; the reason is logged and shown as ``detail()["restraint_read_error"]``.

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
  2. ``gate.json`` has an entry for this file whose ``model_sha256`` equals the file's sha256, and whose
     ``seen_sha256`` is the hash of the list of pictures the model was trained on (an entry without it was
     written by older code, which did not check that the test pictures were new to the model);
  3. that entry was measured on >= ``GATE_MIN_HUMAN_TEST`` (200) HUMAN-labelled real test crops,
     including >= ``GATE_MIN_HUMAN_UNSAFE`` (200) truly OPEN/PARTIAL ones (a 0.5 % rate is not
     resolvable on fewer);
  4. false-secure count / unsafe count <= ``GATE_MAX_FALSE_SECURE`` (0.5 %) at the entry's threshold
     (false secure = truly OPEN/PARTIAL predicted CLOSED/LOCKED with secure >= threshold);
  5. halfway and covered bars counted apart (``blind_spots``), because many easy OPEN crops hide them: >=
     ``GATE_MIN_HUMAN_PARTIAL`` human-labelled PARTIAL and >= ``GATE_MIN_HUMAN_COVERED`` covered bars (NOT_VISIBLE), and of each
     at most ``GATE_MAX_FALSE_SECURE`` called CLOSED/LOCKED; and ``eval_restraint.py`` refused nothing (``refused_because``),
     at least one closed bar was recognised, and all human counts add up to ``n_human_test``, and
  6. exactly this entry is pinned beside the model (``gate_entry_sha256`` in ``model_table.LOCAL_MODELS``).
``CTD_MODEL_GATE_FILE`` names another gate file, for a review only: without ``CTD_MODEL_GATE_REVIEW=1`` no evidence is read at
all, and with it the entry must still be the pinned one.
AI-assisted or Open-Images-derived labels never count toward the gate.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from app.domain.models import RestraintState

from .model_table import LOCAL_BY_FILENAME, gate_entry_problem, sha256_of
from .onnx_guard import check_classifier_ops, class_order, load_checked_onnx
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
#: The names a model file may give its scores. The trainer calls the last one NOT_VISIBLE (training/train/tasks.py).
CLASS_NAMES: dict[int, tuple[tuple[str, ...], ...]] = {
    k: (tuple(c.value for c in cs), (*(c.value for c in cs[:-1]), "NOT_VISIBLE")) for k, cs in CLASS_CONTRACTS.items()}
HAZARD_STATES = frozenset({RestraintState.OPEN, RestraintState.PARTIAL})
SECURE_STATES = frozenset({RestraintState.CLOSED, RestraintState.LOCKED})
CROP_SIZE = 128
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

UNGATED_CONF_CAP = 0.6
GATE_MIN_HUMAN_TEST = 200
GATE_MIN_HUMAN_UNSAFE = 200
GATE_MAX_FALSE_SECURE = 0.005
#: Task 16, the only place for these two numbers (the script imports them). A proposal: Joseph and Ryan still have to agree.
#: 0 mistakes in 100 independent pictures still allow a true rate of 2.95 %. They find a blind model and do not prove 0.5 %.
GATE_MIN_HUMAN_PARTIAL = 100
GATE_MIN_HUMAN_COVERED = 100
GATE_FILE_ENV = "CTD_MODEL_GATE_FILE"
GATE_REVIEW_ENV = "CTD_MODEL_GATE_REVIEW"
GATE_FILE_REFUSED = f"{GATE_FILE_ENV} is set without {GATE_REVIEW_ENV}=1 (for a review only): no gate evidence is read"


def gate_file() -> Path | None:
    """The file with the evidence, or None when another one is named without saying that this is a review."""
    env = os.environ.get(GATE_FILE_ENV)
    if not env:
        return REPO_ROOT / "training" / "eval" / "gate.json"
    return Path(env) if os.environ.get(GATE_REVIEW_ENV, "").strip() == "1" else None


@dataclass(frozen=True)
class GateDecision:
    passed: bool
    threshold: float | None
    reason: str


def _int(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


_SHA256 = re.compile(r"[0-9a-f]{64}")
NO_SEEN_LIST = "gate.json entry has no seen_sha256: nothing shows that the test pictures were new to the model"


def _has_seen_list(entry: dict) -> bool:
    v = entry.get("seen_sha256")
    return isinstance(v, str) and _SHA256.fullmatch(v) is not None


def _refusal(entry: dict) -> str | None:
    """The evaluation lists here why it refused a model. Anything but an empty list gates nothing."""
    return None if entry.get("refused_because") == [] else "the evaluation refused this model, or does not say that it did not (refused_because)"


def _threshold_ok(thr) -> bool:
    return isinstance(thr, (int, float)) and not isinstance(thr, bool) and 0.5 <= thr <= 1.0


def blind_spots(n_partial: int, partial_secure: int, n_covered: int, covered_secure: int) -> list[str]:
    """Why a lap-bar model is refused for its halfway or covered bars, from the human-labelled test crops of each and how many
    of them it calls closed or locked. The evaluation and the app both ask this function."""
    out = []
    for what, n, called, least in (("halfway bars", n_partial, partial_secure, GATE_MIN_HUMAN_PARTIAL),
                                   ("covered bars", n_covered, covered_secure, GATE_MIN_HUMAN_COVERED)):
        if n < least:
            out.append(f"only {n} human-labelled {what} in the test (< {least})")
        elif called / n > GATE_MAX_FALSE_SECURE:
            out.append(f"{what} called closed or locked: {called} of {n} human test crops")
    return out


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
    if not _has_seen_list(entry):
        return GateDecision(False, None, NO_SEEN_LIST)
    n_test, n_unsafe, n_fs = (_int(entry.get(k)) for k in ("n_human_test", "n_human_unsafe", "false_secure_human"))
    n_open, fs_open, n_part, fs_part, n_cov, cov_secure, n_closed, n_recognised = (_int(entry.get(k)) for k in (
        "n_human_open", "false_secure_human_open", "n_human_partial", "false_secure_human_partial",
        "n_human_not_visible", "not_visible_called_secure_human", "n_human_closed", "recognised_human_closed"))
    thr = entry.get("threshold")
    if n_test is None or n_unsafe is None or n_fs is None or not _threshold_ok(thr) or None in (
            n_open, fs_open, n_part, fs_part, n_cov, cov_secure, n_closed, n_recognised):
        return GateDecision(False, None, "gate.json entry malformed (needs integer human counts and a threshold in [0.5, 1])")
    if n_test < GATE_MIN_HUMAN_TEST:
        return GateDecision(False, None, f"only {n_test} human-labelled real test crops (< {GATE_MIN_HUMAN_TEST})")
    if n_unsafe < GATE_MIN_HUMAN_UNSAFE or n_unsafe > n_test or n_fs > n_unsafe:
        return GateDecision(False, None, f"only {n_unsafe} human-labelled OPEN/PARTIAL test crops (< {GATE_MIN_HUMAN_UNSAFE})")
    rate = n_fs / n_unsafe
    if rate > GATE_MAX_FALSE_SECURE:
        return GateDecision(False, None, f"false-secure rate {rate:.2%} > {GATE_MAX_FALSE_SECURE:.1%} on human test crops")
    if refused := _refusal(entry):
        return GateDecision(False, None, refused)
    if (n_open + n_part != n_unsafe or fs_open + fs_part != n_fs or fs_open > n_open or fs_part > n_part
            or n_unsafe + n_cov + n_closed != n_test or cov_secure > n_cov or n_recognised > n_closed):
        return GateDecision(False, None, "gate.json entry: the counts do not add up")
    if blind := blind_spots(n_part, fs_part, n_cov, cov_secure):
        return GateDecision(False, None, "; ".join(blind))
    if not n_recognised:
        return GateDecision(False, None, f"recognised 0 of {n_closed} closed bars: a model that never says closed makes no dangerous mistake")
    if problem := gate_entry_problem(spec, entry):
        return GateDecision(False, None, problem)
    return GateDecision(True, float(thr), f"gated: false-secure {n_fs}/{n_unsafe} on {n_test} human test crops at {thr:.3f}")


def _gate_entry(gate_path: Path | None, filename: str) -> dict | str:
    p = Path(gate_path) if gate_path is not None else gate_file()
    if p is None:
        return GATE_FILE_REFUSED
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return f"no gate file ({p.name})"
    except (OSError, ValueError, RecursionError) as e:  # RecursionError: thousands of nested brackets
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


def _to_probs(out: np.ndarray, k: int = len(RESTRAINT_CLASSES)) -> np.ndarray | None:
    """Exactly ``k`` finite scores -> probabilities; anything else -> None (never truncated or padded)."""
    v = np.asarray(out, dtype=np.float64).reshape(-1)
    if v.size != k or not np.all(np.isfinite(v)):
        return None
    if np.all(v >= 0) and abs(v.sum() - 1.0) < 1e-3:
        return v
    e = np.exp(v - v.max())
    return e / e.sum()


def decide(
    probs: np.ndarray, classes: tuple[RestraintState, ...], gate: GateDecision, hazard_min: float = 0.5
) -> tuple[RestraintState, float]:
    """Map class probabilities to (state, confidence) under the gate (module docstring)."""
    if len(probs) != len(classes):
        return RestraintState.UNKNOWN, 0.0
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


def usable_crop(crop_bgr) -> bool:
    """An HxWx3 uint8 image of at least 2x2 pixels: the only input the models are defined for."""
    return (
        isinstance(crop_bgr, np.ndarray)
        and crop_bgr.dtype == np.uint8
        and crop_bgr.ndim == 3
        and crop_bgr.shape[2] == 3
        and min(crop_bgr.shape[:2]) >= 2
    )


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
        check_classifier_ops(model_bytes)  # no endless loops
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
        self.class_order = class_order(model_bytes, *CLASS_NAMES[len(self.classes)])  # raises when it is another one
        log.info("restraint classifier: class order: %s", self.class_order)
        # Gate on the hash of the very bytes onnxruntime loaded (no second read of the file).
        self.sha256 = hashlib.sha256(model_bytes).hexdigest()
        g = restraint_gate(
            self.model_path,
            Path(gate_path) if gate_path is not None else None,
            file_sha256=self.sha256,
        )
        if g.passed and g.threshold is not None and g.threshold < min_confidence:
            g = GateDecision(True, float(min_confidence), g.reason + f" (threshold raised to {min_confidence:.2f})")
        self.gate = g
        self._last: dict | None = None
        self._read_error: str | None = None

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

    def probabilities(self, crop_bgr: np.ndarray) -> np.ndarray | None:
        out = self._session.run(None, {self._input: preprocess_restraint_crop(crop_bgr)})[0]
        return _to_probs(out, len(self.classes))

    def classify(self, crop_bgr: np.ndarray) -> tuple[RestraintState, float]:
        self._last = None
        if not usable_crop(crop_bgr):
            return self._unknown("unusable crop (needs an HxWx3 uint8 image)")
        try:
            probs = self.probabilities(crop_bgr)
        except Exception as e:  # one bad frame must not stop the station
            return self._unknown(f"inference failed: {e}")
        if probs is None:
            return self._unknown(f"model output is not {len(self.classes)} finite scores")
        self._read_error = None
        st, conf = decide(probs, self.classes, self.gate, self.hazard_min)
        self._last = {c.value: round(float(probs[i]), 4) for i, c in enumerate(self.classes)}
        return st, conf

    def _unknown(self, reason: str) -> tuple[RestraintState, float]:
        if reason != self._read_error:  # once per run of identical failures, not once per frame
            log.warning("restraint classifier: %s; reporting UNKNOWN", reason)
        self._read_error = reason
        return RestraintState.UNKNOWN, 0.0

    def detail(self) -> dict:
        d = {
            "restraint_model": self.name,
            "restraint_class_order": self.class_order,
            "restraint_min_conf": self.min_confidence,
            "restraint_gate": "passed" if self.gate.passed else "not passed",
            "restraint_gate_reason": self.gate.reason,
        }
        if os.environ.get(GATE_FILE_ENV):  # the evidence is not the reviewed training/eval/gate.json
            d["restraint_gate_file_override"] = GATE_FILE_ENV
        if not self.gate.passed:
            d["restraint_conf_cap"] = UNGATED_CONF_CAP
            d["restraint_mode"] = "strictness-only (ungated: can raise OPEN/PARTIAL, never certifies CLOSED/LOCKED)"
        if self._last is not None:
            d["restraint_probs"] = dict(self._last)
        if self._read_error is not None:
            d["restraint_read_error"] = self._read_error
        return d


def create_restraint_classifier(directory: Path | None = None) -> RestraintClassifier:
    """Never raises: a missing, broken or wrong-shape model file gives the placeholder."""
    try:
        path = (directory or models_dir()) / RESTRAINT_MODEL_FILE
        if not path.is_file():
            return PlaceholderRestraintClassifier()
    except Exception as e:
        return PlaceholderRestraintClassifier(reason=f"{RESTRAINT_MODEL_FILE} unavailable: {e}")
    try:
        return OnnxRestraintClassifier(path)
    except Exception as e:
        log.warning("restraint classifier %s failed to load (%s); using placeholder", path, e)
        return PlaceholderRestraintClassifier(reason=f"{path.name} unavailable: {e}")
