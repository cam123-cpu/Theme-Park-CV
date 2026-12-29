"""Trained restraint classifier: 5-score contract, safety gate, ungated cap, ONNX parity.

The decision rule and gate are documented in app/vision/restraint.py. Key invariants:
* without a model file the placeholder (always UNKNOWN / 0.0) is used;
* an UNGATED model can never report CLOSED/LOCKED, and every confidence it reports is <= 0.6;
* the gate is re-computed from HUMAN-label counts for the exact file sha256; the file's "passed"
  flag, AI-assisted counts and a different / unpinned file never open it.
"""

from __future__ import annotations

import hashlib
import json
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from app.domain.models import RestraintState as RS
from app.vision import model_table
from app.vision import restraint as R
from app.vision.model_table import LOCAL_MODELS, MODELS, ModelSpec
from app.vision.paths import REPO_ROOT, models_dir

UNGATED = R.GateDecision(False, None, "test: ungated")
GATED = R.GateDecision(True, 0.95, "test: gated")
V2 = R.RESTRAINT_CLASSES_V2


def p5(open_=0.0, partial=0.0, closed=0.0, locked=0.0, unknown=0.0) -> np.ndarray:
    v = np.array([open_, partial, closed, locked, unknown], float)
    return v / v.sum()


# ------------------------------------------------------------------ placeholder / loading


def test_placeholder_when_model_absent(tmp_path):
    clf = R.create_restraint_classifier(tmp_path)
    assert isinstance(clf, R.PlaceholderRestraintClassifier)
    assert clf.classify(np.zeros((40, 40, 3), np.uint8)) == (RS.UNKNOWN, 0.0)


def _fake_ort(monkeypatch, probs: np.ndarray):
    class Sess:
        def __init__(self, *a, **k):
            pass

        def get_inputs(self):
            return [types.SimpleNamespace(name="input")]

        def run(self, _names, feeds):
            assert feeds["input"].shape == (1, 3, R.CROP_SIZE, R.CROP_SIZE)
            return [np.asarray(probs, np.float32).reshape(1, -1)]

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=Sess))


def _model_file(tmp_path: Path) -> Path:
    p = tmp_path / R.RESTRAINT_MODEL_FILE
    p.write_bytes(b"\x3a\x00")  # minimal ModelProto: passes onnx_guard; inference is faked
    return p


def test_five_class_contract_accepted_and_ungated_by_default(tmp_path, monkeypatch):
    _model_file(tmp_path)
    _fake_ort(monkeypatch, p5(closed=0.01, locked=0.99))
    clf = R.create_restraint_classifier(tmp_path)
    assert isinstance(clf, R.OnnxRestraintClassifier) and clf.classes == V2
    assert clf.gate.passed is False  # not the pinned file -> never gated
    st, conf = clf.classify(np.full((60, 50, 3), 90, np.uint8))
    assert (st, conf) == (RS.UNKNOWN, 0.0)  # a 99 % LOCKED reading certifies nothing
    d = clf.detail()
    assert d["restraint_gate"] == "not passed" and d["restraint_conf_cap"] == 0.6
    assert d["restraint_probs"]["LOCKED"] == pytest.approx(0.99, abs=1e-3)


@pytest.mark.parametrize("k", [2, 3, 6, 1000])
def test_other_output_sizes_fall_back_to_placeholder(tmp_path, monkeypatch, k):
    _model_file(tmp_path)
    _fake_ort(monkeypatch, np.ones(k) / k)
    clf = R.create_restraint_classifier(tmp_path)
    assert isinstance(clf, R.PlaceholderRestraintClassifier)
    assert "expected 4 classes" in clf.detail()["restraint_model_error"]


# ------------------------------------------------------------------ decision rule / cap


def test_ungated_never_certifies_and_caps_everything():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        st, conf = R.decide(rng.dirichlet(np.ones(5) * rng.uniform(0.05, 2)), V2, UNGATED)
        assert st not in R.SECURE_STATES
        assert 0.0 <= conf <= R.UNGATED_CONF_CAP
        if st == RS.UNKNOWN:
            assert conf == 0.0  # same as the placeholder: not an overridable "degraded" reading


def test_ungated_open_still_reaches_hold_level():
    st, conf = R.decide(p5(open_=0.97, closed=0.03), V2, UNGATED)
    assert st == RS.OPEN and conf == pytest.approx(0.6)  # == immediate_hold_min_conf default -> HOLD
    st, conf = R.decide(p5(open_=0.1, partial=0.6, closed=0.3), V2, UNGATED)
    assert st == RS.PARTIAL and conf == pytest.approx(0.6)


def test_hazard_takes_precedence_over_a_secure_top1():
    st, conf = R.decide(p5(open_=0.3, partial=0.25, closed=0.45), V2, GATED)
    assert st == RS.OPEN and conf == pytest.approx(0.55)


def test_gated_secure_needs_threshold():
    assert R.decide(p5(locked=0.97, closed=0.02, unknown=0.01), V2, GATED) == (RS.LOCKED, pytest.approx(0.99))
    assert R.decide(p5(closed=0.96, locked=0.01, unknown=0.03), V2, GATED)[0] == RS.CLOSED
    st, conf = R.decide(p5(closed=0.9, unknown=0.1), V2, GATED)  # below 0.95
    assert st == RS.UNKNOWN and conf == pytest.approx(0.9)
    assert R.decide(p5(unknown=0.9, closed=0.1), V2, GATED)[0] == RS.UNKNOWN


def test_nonfinite_probabilities_are_unknown():
    assert R.decide(np.array([np.nan, 0, 0, 1, 0]), V2, GATED) == (RS.UNKNOWN, 0.0)


def test_legacy_four_class_model_uses_same_rule():
    assert R.decide(np.array([0.0, 0.0, 0.99, 0.01]), R.RESTRAINT_CLASSES, UNGATED) == (RS.UNKNOWN, 0.0)
    assert R.decide(np.array([0.0, 0.0, 0.99, 0.01]), R.RESTRAINT_CLASSES, GATED)[0] == RS.CLOSED


# ------------------------------------------------------------------ gate


def _pin(monkeypatch, path: Path) -> str:
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = ModelSpec(path.name, "", path.stat().st_size, sha, "test", False, "test", "local")
    monkeypatch.setattr(R, "LOCAL_BY_FILENAME", {path.name: spec})
    return sha


def _pin_entry(mod, name: str, entry: dict) -> None:
    """Pin the entry beside the model that the test pinned, so that the counts alone decide."""
    assert mod.LOCAL_BY_FILENAME is not model_table.LOCAL_BY_FILENAME
    if name in mod.LOCAL_BY_FILENAME:
        mod.LOCAL_BY_FILENAME[name] = replace(mod.LOCAL_BY_FILENAME[name], gate_entry_sha256=model_table.gate_entry_hash(entry) or "")


def _gate(tmp_path: Path, **entry) -> Path:
    _pin_entry(R, R.RESTRAINT_MODEL_FILE, entry)
    g = tmp_path / "gate.json"
    g.write_text(json.dumps({"schema": 1, "models": {R.RESTRAINT_MODEL_FILE: entry}}), encoding="utf-8")
    return g


GOOD = dict(seen_sha256="5" * 64, threshold=0.95, n_human_test=700, n_human_unsafe=400, false_secure_human=2,
            refused_because=[], n_human_closed=100, recognised_human_closed=90, n_human_open=200, false_secure_human_open=2, n_human_partial=200,
            false_secure_human_partial=0, n_human_not_visible=200, not_visible_called_secure_human=0)


def test_gate_passes_only_with_enough_human_evidence(tmp_path, monkeypatch):
    m = _model_file(tmp_path)
    sha = _pin(monkeypatch, m)
    assert R.restraint_gate(m, _gate(tmp_path, model_sha256=sha, **GOOD)).passed
    bad = [
        dict(GOOD, n_human_test=199, n_human_unsafe=199),  # < 200 human test crops
        dict(GOOD, n_human_unsafe=150, n_human_open=50, n_human_partial=100),  # too few OPEN/PARTIAL to resolve 0.5 %
        dict(GOOD, false_secure_human=3, false_secure_human_open=3),  # 3/400 = 0.75 % > 0.5 %
        dict(GOOD, threshold=0.3),
        dict(GOOD, n_human_test="600"),
        dict(GOOD, false_secure_human=-1),
        dict(GOOD, n_human_unsafe=800),  # more unsafe than test crops: inconsistent
    ]
    for e in bad:
        d = R.restraint_gate(m, _gate(tmp_path, model_sha256=sha, passed=True, **e))
        assert not d.passed and "is not pinned" not in d.reason, e


def _entry(**change) -> dict:
    return {k: v for k, v in {**GOOD, "false_secure_human": 0, "false_secure_human_open": 0, **change}.items() if v != "gone"}


@pytest.mark.parametrize(("change", "reason"), [
    # many easy open bars, and not one (or too few) halfway: the case that passed before
    (dict(n_human_open=400, n_human_partial=0), "only 0 human-labelled halfway bars"),
    (dict(n_human_open=301, n_human_partial=99), "only 99 human-labelled halfway bars"),
    (dict(n_human_open=300, n_human_partial=100, false_secure_human=1, false_secure_human_partial=1), "halfway bars called closed or locked: 1 of 100"),
    (dict(n_human_not_visible=0, n_human_closed=300), "only 0 human-labelled covered bars"),
    (dict(n_human_not_visible=99, n_human_closed=201), "only 99 human-labelled covered bars"),
    (dict(not_visible_called_secure_human=200), "covered bars called closed or locked: 200 of 200"),
    (dict(not_visible_called_secure_human=2), "covered bars called closed or locked: 2 of 200"),
    # counts that contradict each other
    (dict(n_human_open=201), "do not add up"),
    (dict(false_secure_human_partial=1), "do not add up"),
    (dict(false_secure_human_open=1), "do not add up"),
    (dict(n_human_not_visible=201), "do not add up"),
    (dict(n_human_not_visible=100, n_human_closed=200, not_visible_called_secure_human=101), "do not add up"),
    (dict(n_human_open=399, n_human_partial=1, false_secure_human=2, false_secure_human_partial=2), "do not add up"),
    (dict(n_human_open=0, n_human_partial=400, false_secure_human=2, false_secure_human_open=2), "do not add up"),
    (dict(recognised_human_closed=101), "do not add up"),
    (dict(n_human_closed=500, recognised_human_closed=400), "do not add up"),  # more than the test has left
    (dict(n_human_closed=99), "do not add up"),
    (dict(n_human_test=701), "do not add up"),
    # it makes no dangerous mistake, because it never says closed
    (dict(recognised_human_closed=0), "recognised 0 of 100 closed bars"),
    (dict(n_human_test=600, n_human_closed=0, recognised_human_closed=0), "recognised 0 of 0 closed bars"),
    *((dict([("refused_because", v)]), "refused_because") for v in (["recognised 0 of 40 closed bars"], None, "", False, "gone")),
    *((dict([(k, v)]), "malformed") for k in ("n_human_open", "false_secure_human_open", "n_human_partial", "false_secure_human_partial",
                                             "n_human_not_visible", "not_visible_called_secure_human", "n_human_closed", "recognised_human_closed")
      for v in (None, "100", -1, True, 100.0, "gone")),
])
def test_the_app_refuses_a_model_that_is_blind_to_halfway_or_covered_bars(tmp_path, monkeypatch, change, reason):
    """Task 16. The pooled counts of these entries are all fine, and the file says "passed"."""
    m = _model_file(tmp_path)
    sha = _pin(monkeypatch, m)
    d = R.restraint_gate(m, _gate(tmp_path, model_sha256=sha, passed=True, **_entry(**change)))
    assert not d.passed and d.threshold is None and reason in d.reason


def test_the_smallest_halfway_and_covered_counts_that_pass(tmp_path, monkeypatch):
    m = _model_file(tmp_path)
    sha = _pin(monkeypatch, m)
    assert (R.GATE_MIN_HUMAN_PARTIAL, R.GATE_MIN_HUMAN_COVERED) == (100, 100)
    for change in (dict(n_human_open=300, n_human_partial=100, n_human_not_visible=100, n_human_closed=200, recognised_human_closed=1),
                   dict(false_secure_human=1, false_secure_human_partial=1, not_visible_called_secure_human=1)):  # 1 of 200 is 0.5 %
        assert R.restraint_gate(m, _gate(tmp_path, model_sha256=sha, **_entry(**change))).passed, change


def test_gate_bound_to_exact_pinned_file(tmp_path, monkeypatch):
    m = _model_file(tmp_path)
    sha = _pin(monkeypatch, m)
    assert not R.restraint_gate(m, _gate(tmp_path, model_sha256="0" * 64, **GOOD)).passed  # measured on another file
    m.write_bytes(b"\x3a\x00\x00")  # rebuilt / swapped file: no longer the pinned bytes
    d = R.restraint_gate(m, _gate(tmp_path, model_sha256=sha, **GOOD))
    assert not d.passed and "pinned" in d.reason
    monkeypatch.setattr(R, "LOCAL_BY_FILENAME", {})
    assert not R.restraint_gate(m, _gate(tmp_path, model_sha256=sha, **GOOD)).passed


def test_gate_missing_or_corrupt_file(tmp_path, monkeypatch):
    m = _model_file(tmp_path)
    _pin(monkeypatch, m)
    assert not R.restraint_gate(m, tmp_path / "nope.json").passed
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert not R.restraint_gate(m, tmp_path / "bad.json").passed
    (tmp_path / "list.json").write_text("[]", encoding="utf-8")
    assert not R.restraint_gate(m, tmp_path / "list.json").passed


def test_gated_classifier_end_to_end(tmp_path, monkeypatch):
    m = _model_file(tmp_path)
    sha = _pin(monkeypatch, m)
    g = _gate(tmp_path, model_sha256=sha, **GOOD)
    _fake_ort(monkeypatch, p5(locked=0.98, closed=0.01, unknown=0.01))
    clf = R.OnnxRestraintClassifier(m, gate_path=g)
    assert clf.gate.passed
    assert clf.classify(np.full((60, 50, 3), 90, np.uint8)) == (RS.LOCKED, pytest.approx(0.99))
    assert "restraint_conf_cap" not in clf.detail()
    # the gate threshold is never below min_confidence
    clf2 = R.OnnxRestraintClassifier(m, gate_path=_gate(tmp_path, model_sha256=sha, **dict(GOOD, threshold=0.6)))
    assert clf2.gate.threshold == pytest.approx(0.8)


def test_committed_gate_file_is_well_formed_and_backend_agrees():
    g = REPO_ROOT / "training" / "eval" / "gate.json"
    if not g.is_file():
        pytest.skip("no committed gate file")
    data = json.loads(g.read_text(encoding="utf-8"))
    for name, e in data["models"].items():
        assert len(e["model_sha256"]) == 64
        assert not e["passed"] or len(e.get("seen_sha256") or "") == 64  # without the list no entry may say passed
        if name == R.RESTRAINT_MODEL_FILE:
            recomputed = (e["n_human_test"] >= R.GATE_MIN_HUMAN_TEST and e["n_human_unsafe"] >= R.GATE_MIN_HUMAN_UNSAFE
                          and e["false_secure_human"] / max(e["n_human_unsafe"], 1) <= R.GATE_MAX_FALSE_SECURE
                          and not R.blind_spots(e["n_human_partial"], e["false_secure_human_partial"],
                                                e["n_human_not_visible"], e["not_visible_called_secure_human"]))
            assert e["passed"] == recomputed


def _readers():
    from app.vision import belt as B
    from app.vision import phone_classifier as P

    return {R.RESTRAINT_MODEL_FILE: (R, R.restraint_gate, GOOD),
            B.BELT_MODEL_FILE: (B, B.belt_gate, dict(threshold=0.95, n_human_test=600, n_human_unbuckled=400, n_human_buckled=100, false_buckled_human=0,
                                                          refused_because=[], n_human_not_visible=100, not_visible_called_buckled_human=0, n_non_human_unbuckled=0, false_buckled_non_human=0)),
            P.PHONE_MODEL_FILE: (P, P.phone_gate, dict(threshold=0.7, n_human_test=400, n_human_positive=120, tp_human=100, fp_human=0, refused_because=[]))}


@pytest.mark.parametrize("name", list(_readers()))
@pytest.mark.parametrize("seen", ["absent", None, "", True, 5, "5" * 63, "5" * 65, "5" * 64 + "\n", "g" * 64, "\u0665" * 64, ["5" * 64]])
def test_entry_without_the_list_of_trained_pictures_never_passes(tmp_path, monkeypatch, name, seen):
    """Code from before the list wrote such entries: nobody checked that the test pictures were new to the model."""
    mod, gate, good = _readers()[name]
    m = tmp_path / name
    m.write_bytes(b"\x3a\x00")
    sha = hashlib.sha256(b"\x3a\x00").hexdigest()
    monkeypatch.setattr(mod, "LOCAL_BY_FILENAME", {name: ModelSpec(name, "", 2, sha, "test", False, "test", "local")})
    g = tmp_path / "gate.json"

    def ask(**more):
        entry = {"passed": True, "model_sha256": sha, **good, **more}
        _pin_entry(mod, name, entry)
        g.write_text(json.dumps({"models": {name: entry}}), encoding="utf-8")
        return gate(m, g)

    assert ask(seen_sha256="0123456789abcdef" * 4).passed
    if seen == "absent":
        good = {k: v for k, v in good.items() if k != "seen_sha256"}
    d = ask() if seen == "absent" else ask(seen_sha256=seen)
    assert not d.passed and "seen_sha256" in d.reason


def test_committed_entries_do_not_gate_even_with_enough_human_pictures(tmp_path, monkeypatch):
    """The entries of today are from before the list. Better counts alone must not be enough to let one pass."""
    data = json.loads((REPO_ROOT / "training" / "eval" / "gate.json").read_text(encoding="utf-8"))
    for name, e in data["models"].items():
        mod, gate, good = _readers()[name]
        sha = e["model_sha256"]
        monkeypatch.setattr(mod, "LOCAL_BY_FILENAME", {name: ModelSpec(name, "", 1, sha, "test", False, "test", "local")})
        assert gate(Path(name), file_sha256=sha, gate_path=REPO_ROOT / "training" / "eval" / "gate.json").passed is e["passed"]
        if "seen_sha256" in e:
            continue  # written since, by code that checks the list
        g = tmp_path / "gate.json"
        better = {**e, **{k: v for k, v in good.items() if k != "seen_sha256"}}
        _pin_entry(mod, name, better)
        g.write_text(json.dumps({"models": {name: better}}), encoding="utf-8")
        d = gate(Path(name), g, file_sha256=sha)
        assert not d.passed and "seen_sha256" in d.reason


# ------------------------------------------------------------------ model table / real model


def test_local_models_are_never_downloadable():
    names = {m.filename for m in MODELS}
    for m in LOCAL_MODELS:
        assert m.url == "" and m.filename not in names


REAL = models_dir() / R.RESTRAINT_MODEL_FILE


@pytest.mark.skipif(not REAL.is_file(), reason="locally-built restraint model not present")
def test_real_model_onnx_parity_with_torch_reference():
    """torch vs onnxruntime: build_models.py stores torch probabilities for fixed preprocessed inputs
    next to the model; onnxruntime on the same inputs must agree."""
    pytest.importorskip("onnxruntime")
    import onnxruntime as ort

    ref = REAL.with_suffix(".parity.npz")
    if not ref.is_file():
        pytest.skip("no parity reference (rebuild with training/train/build_models.py)")
    z = np.load(ref)
    sess = ort.InferenceSession(str(REAL), providers=["CPUExecutionProvider"])
    for x, want in zip(z["inputs"], z["torch_probs"], strict=False):
        got = sess.run(None, {sess.get_inputs()[0].name: x[None]})[0][0]
        assert np.abs(got - want).max() < 1e-4
    # and the stored inputs were produced by the backend preprocessing of the stored crops
    for crop, x in zip(z["crops"], z["inputs"], strict=False):
        assert np.allclose(R.preprocess_restraint_crop(crop)[0], x, atol=1e-6)


@pytest.mark.skipif(not REAL.is_file(), reason="locally-built restraint model not present")
def test_real_model_loads_and_respects_gate():
    pytest.importorskip("onnxruntime")
    clf = R.create_restraint_classifier()
    assert isinstance(clf, R.OnnxRestraintClassifier) and clf.classes == V2
    rng = np.random.default_rng(1)
    for _ in range(20):
        st, conf = clf.classify(rng.integers(0, 255, (int(rng.integers(20, 200)), int(rng.integers(20, 200)), 3), dtype=np.uint8))
        if not clf.gate.passed:
            assert st not in R.SECURE_STATES and conf <= R.UNGATED_CONF_CAP


def test_training_uses_backend_preprocessing():
    """Train/inference preprocessing parity: the trainer imports the backend functions instead of
    re-implementing them."""
    src = (REPO_ROOT / "training" / "train" / "common.py").read_text(encoding="utf-8")
    assert "from app.vision.restraint import preprocess_restraint_crop" in src
    assert "from app.vision.phone_classifier import preprocess_phone_crop" in src
