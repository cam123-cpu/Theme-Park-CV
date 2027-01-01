"""Wrist-crop phone classifier: additive-only integration, ungated cap, gate re-check."""

from __future__ import annotations

import hashlib
import json
import sys
import types

import numpy as np
import pytest

from app.loose_articles.taxonomy import map_detector_label
from app.vision import phone_classifier as P
from app.vision.augment import PHONE_CLASSIFIER_LABEL, detect_articles_in_crops
from app.vision.detectors import Detection
from app.vision.model_table import ModelSpec, gate_entry_hash
from app.vision.paths import models_dir


class Det:
    def __init__(self, dets):
        self.dets = dets

    def detect(self, crop):
        return list(self.dets)


class FakePhone:
    def __init__(self, conf):
        self.conf = conf
        self.calls = 0

    def evidence(self, crop):
        self.calls += 1
        return self.conf


FRAME = np.zeros((200, 300, 3), np.uint8)
REGION = [("t1", (100.0, 50.0, 164.0, 114.0))]


def test_classifier_positive_adds_a_phone_box():
    out = detect_articles_in_crops(Det([]), FRAME, REGION, phone_classifier=FakePhone(0.6))
    assert len(out) == 1
    d = out[0]
    assert d.label == PHONE_CLASSIFIER_LABEL and d.class_id == -1 and d.confidence == 0.6
    assert d.bbox == (100.0, 50.0, 164.0, 114.0)
    assert map_detector_label(d.label, d.confidence)[0].value == "PHONE"


def test_classifier_never_removes_or_duplicates_detector_output():
    cup = Detection("cup", 41, 0.7, (5, 5, 20, 20))
    phone = Detection("cell phone", 67, 0.4, (10, 10, 30, 40))
    neg = FakePhone(None)
    out = detect_articles_in_crops(Det([cup]), FRAME, REGION, phone_classifier=neg)
    assert [d.label for d in out] == ["cup"]  # negative adds nothing, removes nothing
    pos = FakePhone(0.6)
    out = detect_articles_in_crops(Det([phone, cup]), FRAME, REGION, phone_classifier=pos)
    assert [(d.label, d.confidence) for d in out] == [("cell phone", 0.4), ("cup", 0.7)]  # detector box kept as is
    assert pos.calls == 0  # detector already found a phone in this crop
    assert len(detect_articles_in_crops(Det([cup]), FRAME, REGION, phone_classifier=None)) == 1


def test_absent_model_means_no_classifier(tmp_path):
    P._cache.clear()
    assert P.get_phone_classifier(tmp_path) is None
    (tmp_path / P.PHONE_MODEL_FILE).write_bytes(b"garbage")
    P._cache.clear()
    assert P.get_phone_classifier(tmp_path) is None  # unloadable -> detector only, never raises
    P._cache.clear()


def _fake_ort(monkeypatch, probs):
    class Sess:
        def __init__(self, *a, **k):
            pass

        def get_inputs(self):
            return [types.SimpleNamespace(name="input")]

        def run(self, _n, feeds):
            assert feeds["input"].shape == (1, 3, P.CROP_SIZE, P.CROP_SIZE)
            return [np.asarray(probs, np.float32).reshape(1, -1)]

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=Sess))


def _model(tmp_path):
    p = tmp_path / P.PHONE_MODEL_FILE
    p.write_bytes(b"\x3a\x00")
    return p


def test_ungated_positive_is_capped(tmp_path, monkeypatch):
    _fake_ort(monkeypatch, [0.01, 0.99])
    clf = P.OnnxPhoneClassifier(_model(tmp_path), gate_path=tmp_path / "none.json")
    assert not clf.gate.passed
    assert clf.evidence(np.zeros((50, 50, 3), np.uint8)) == pytest.approx(0.6)
    _fake_ort(monkeypatch, [0.8, 0.2])
    clf = P.OnnxPhoneClassifier(_model(tmp_path), gate_path=tmp_path / "none.json")
    assert clf.evidence(np.zeros((50, 50, 3), np.uint8)) is None


@pytest.mark.parametrize("k", [1, 3, 5])
def test_wrong_output_size_refused(tmp_path, monkeypatch, k):
    _fake_ort(monkeypatch, np.ones(k) / k)
    with pytest.raises(ValueError, match="expected 2"):
        P.OnnxPhoneClassifier(_model(tmp_path))


def _pin_and_gate(tmp_path, monkeypatch, **entry):
    m = _model(tmp_path)
    sha = hashlib.sha256(m.read_bytes()).hexdigest()
    entry = {"model_sha256": sha, **entry}
    monkeypatch.setattr(P, "LOCAL_BY_FILENAME", {m.name: ModelSpec(m.name, "", m.stat().st_size, sha, "t", False, "t", "l", gate_entry_hash(entry))})
    g = tmp_path / "gate.json"
    g.write_text(json.dumps({"models": {P.PHONE_MODEL_FILE: entry}}), encoding="utf-8")
    return m, g


GOOD = dict(seen_sha256="5" * 64, threshold=0.7, n_human_test=400, n_human_positive=120, tp_human=100, fp_human=3, refused_because=[])


def test_gate_lifts_cap_only_with_human_evidence(tmp_path, monkeypatch):
    _fake_ort(monkeypatch, [0.05, 0.95])
    m, g = _pin_and_gate(tmp_path, monkeypatch, **GOOD)
    clf = P.OnnxPhoneClassifier(m, gate_path=g)
    assert clf.gate.passed and clf.evidence(np.zeros((40, 40, 3), np.uint8)) == pytest.approx(0.95)
    for bad in (dict(GOOD, n_human_test=150), dict(GOOD, n_human_positive=10), dict(GOOD, fp_human=20),
                dict(GOOD, threshold=0.2), dict(GOOD, tp_human="100")):
        m, g = _pin_and_gate(tmp_path, monkeypatch, passed=True, **bad)
        d = P.phone_gate(m, g)
        assert not d.passed and "is not pinned" not in d.reason, bad


@pytest.mark.parametrize(("change", "reason"), [
    (dict(n_human_test=200, n_human_positive=200, tp_human=200, fp_human=10), "do not add up"),  # false alarms, but no picture without a phone
    (dict(n_human_test=200, n_human_positive=100, fp_human=101, tp_human=100), "do not add up"),
    (dict(n_human_test=200, n_human_positive=300, tp_human=300, fp_human=0), "do not add up"),  # more phones than pictures
    (dict(tp_human=121), "do not add up"),
    *((dict([("refused_because", v)]), "refused_because") for v in (["no threshold worked on val"], None, "", False, 0, {}, "gone")),
])
def test_gate_refuses_impossible_counts_and_what_the_evaluation_refused(tmp_path, monkeypatch, change, reason):
    """As for the lap bar and the belt. The threshold stays, so that no phone is hidden."""
    entry = {k: v for k, v in (GOOD | change).items() if v != "gone"}
    m, g = _pin_and_gate(tmp_path, monkeypatch, passed=True, **entry)
    d = P.phone_gate(m, g)
    assert not d.passed and d.threshold == GOOD["threshold"] and reason in d.reason


def test_false_alarms_on_every_picture_without_a_phone_are_possible_counts(tmp_path, monkeypatch):
    m, g = _pin_and_gate(tmp_path, monkeypatch, **dict(GOOD, n_human_test=200, n_human_positive=195, tp_human=195, fp_human=5))
    assert P.phone_gate(m, g).passed


@pytest.mark.parametrize(("tp", "passed"), [(0, False), (1, False), (59, False), (60, True), (100, True)])
def test_gate_needs_half_of_the_phones(tmp_path, monkeypatch, tp, passed):
    """One phone found, 119 missed and no false alarm is a precision of 100 %: that lifted the cap before task 16."""
    assert P.GATE_MIN_RECALL == 0.5
    m, g = _pin_and_gate(tmp_path, monkeypatch, passed=True, **dict(GOOD, tp_human=tp, fp_human=0))
    d = P.phone_gate(m, g)
    assert d.passed is passed and d.threshold == GOOD["threshold"]
    assert passed or tp == 0 or f"finds {tp} of 120" in d.reason


@pytest.mark.parametrize(("thr", "passed"), [(0.5, True), (0.9, True), (0.91, False), (0.98, False)])
def test_passing_the_gate_never_makes_the_app_find_fewer_phones(tmp_path, monkeypatch, thr, passed):
    """Without a passed gate the app uses at most 0.9. An entry with a higher limit would silence phones that it reports today."""
    crop = np.zeros((40, 40, 3), np.uint8)
    for p in (0.4, 0.6, 0.9, 0.905, 0.95, 0.99):
        _fake_ort(monkeypatch, [1 - p, p])
        m, g = _pin_and_gate(tmp_path, monkeypatch, **dict(GOOD, threshold=thr))
        with_entry = P.OnnxPhoneClassifier(m, gate_path=g)
        without = P.OnnxPhoneClassifier(m, gate_path=tmp_path / "none.json")
        assert with_entry.gate.passed is passed and with_entry.gate.threshold <= P.DEFAULT_THRESHOLD
        assert passed or "fewer phones" in with_entry.gate.reason
        assert without.evidence(crop) is None or with_entry.evidence(crop) >= without.evidence(crop)


def test_a_refused_recall_hides_no_phone(tmp_path, monkeypatch):
    """Not passing only puts the cap back. Every phone that the model would report when gated is still reported."""
    crop = np.zeros((40, 40, 3), np.uint8)
    for p in (0.1, 0.69, 0.71, 0.89, 0.91, 0.99):
        for thr in (0.5, 0.7, 0.9):
            _fake_ort(monkeypatch, [1 - p, p])
            m, g = _pin_and_gate(tmp_path, monkeypatch, **dict(GOOD, threshold=thr, tp_human=100))
            gated = P.OnnxPhoneClassifier(m, gate_path=g)
            m, g = _pin_and_gate(tmp_path, monkeypatch, **dict(GOOD, threshold=thr, tp_human=59, fp_human=0))
            refused = P.OnnxPhoneClassifier(m, gate_path=g)
            assert gated.gate.passed and not refused.gate.passed and refused.gate.threshold <= gated.gate.threshold
            found = refused.evidence(crop)
            assert gated.evidence(crop) is None or found == pytest.approx(min(p, 0.6))


REAL = models_dir() / P.PHONE_MODEL_FILE


@pytest.mark.skipif(not REAL.is_file(), reason="locally-built phone model not present")
def test_real_phone_model_parity_and_cap():
    pytest.importorskip("onnxruntime")
    import onnxruntime as ort

    clf = P.OnnxPhoneClassifier(REAL)
    rng = np.random.default_rng(2)
    for _ in range(10):
        e = clf.evidence(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
        assert e is None or (clf.gate.passed or e <= 0.6)
    ref = REAL.with_suffix(".parity.npz")
    if ref.is_file():
        z = np.load(ref)
        sess = ort.InferenceSession(str(REAL), providers=["CPUExecutionProvider"])
        for crop, x, want in zip(z["crops"], z["inputs"], z["torch_probs"], strict=False):
            assert np.allclose(P.preprocess_phone_crop(crop)[0], x, atol=1e-6)
            assert np.abs(sess.run(None, {"input": x[None]})[0][0] - want).max() < 1e-4
