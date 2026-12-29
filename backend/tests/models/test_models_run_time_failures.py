"""Lap-bar and phone models at run time: any failure is UNKNOWN / unknown, never a pass and never an exception;
the gate is tied to the bytes that were loaded; valid models behave as before. Models here are made up, except in
the last test, which compares the locally-built models (if present) with the old arithmetic on random pictures."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sys
import types

import numpy as np
import pytest

from app.domain.models import RestraintState as RS
from app.vision import model_table as M
from app.vision import onnx_guard as G
from app.vision import phone_classifier as P
from app.vision import restraint as R
from app.vision.augment import detect_articles_in_crops
from app.vision.paths import models_dir

CROP = np.full((60, 50, 3), 90, np.uint8)
MODEL = b"\x3a\x00"  # smallest file the guard accepts; inference is faked
LOCKED = [0.0, 0.0, 0.01, 0.99, 0.0]
R_GOOD = dict(seen_sha256="5" * 64, threshold=0.9, n_human_test=700, n_human_unsafe=400, false_secure_human=0,
              refused_because=[], n_human_closed=100, recognised_human_closed=90, n_human_open=200, false_secure_human_open=0, n_human_partial=200,
              false_secure_human_partial=0, n_human_not_visible=200, not_visible_called_secure_human=0)
P_GOOD = dict(seen_sha256="5" * 64, threshold=0.7, n_human_test=400, n_human_positive=120, tp_human=100, fp_human=0, refused_because=[])


def _fake_ort(monkeypatch, first):
    """A session whose answer can be changed after loading: box["out"] is an array or an exception."""
    box = {"out": np.asarray(first, np.float32).reshape(1, -1)}

    class Sess:
        def __init__(self, data, **k):
            box["loaded"] = data

        def get_inputs(self):
            return [types.SimpleNamespace(name="input")]

        def run(self, _n, feeds):
            if isinstance(box["out"], Exception):
                raise box["out"]
            return [box["out"]]

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=Sess))
    return box


def _gated(mod, name, tmp_path, monkeypatch, entry, pinned=MODEL):
    path, sha = tmp_path / name, hashlib.sha256(pinned).hexdigest()
    path.write_bytes(MODEL)
    entry = {"model_sha256": sha, **entry}
    spec = M.ModelSpec(name, "", len(pinned), sha, "t", False, "t", "l", M.gate_entry_hash(entry) or "")
    monkeypatch.setattr(mod, "LOCAL_BY_FILENAME", {name: spec})
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"models": {name: entry}}), encoding="utf-8")
    return path, gate


def _restraint(tmp_path, monkeypatch):
    path, gate = _gated(R, R.RESTRAINT_MODEL_FILE, tmp_path, monkeypatch, R_GOOD)
    clf = R.OnnxRestraintClassifier(path, gate_path=gate)
    assert clf.gate.passed and clf.classify(CROP) == (RS.LOCKED, pytest.approx(1.0))
    return clf


def _phone(tmp_path, monkeypatch):
    path, gate = _gated(P, P.PHONE_MODEL_FILE, tmp_path, monkeypatch, P_GOOD)
    clf = P.OnnxPhoneClassifier(path, gate_path=gate)
    assert clf.gate.passed and clf.evidence(CROP) == pytest.approx(0.99)
    return clf


BAD = {
    "empty": np.zeros((1, 0)), "one": np.ones((1, 1)), "thousand": np.full((1, 1000), 0.001), "nan": np.array([[np.nan] * 5]),
    "two-rows": np.array([LOCKED, LOCKED]), "error": RuntimeError("boom"), "text": np.array([["x"] * 5]),
}
BAD_R = {**BAD, "four": np.array([[0.0, 0.0, 1.0, 0.0]]), "six": np.array([LOCKED + [0.0]]), "inf": np.array([[0, 0, 0, np.inf, 0]])}
BAD_P = {**BAD, "three": np.array([[0.0, 1.0, 0.0]]), "nan2": np.array([[0.5, np.nan]]), "inf": np.array([[0, np.inf]])}
CROPS = [None, [], "x", np.zeros((0, 5, 3), np.uint8), np.zeros((1, 9, 3), np.uint8), np.zeros((9, 9), np.uint8),
         np.zeros((9, 9, 1), np.uint8), np.zeros((9, 9, 4), np.uint8), np.zeros((9, 9, 3), np.float32)]


@pytest.mark.parametrize("bad", BAD_R)
def test_restraint_bad_output_is_unknown_even_when_gated(tmp_path, monkeypatch, caplog, bad):
    box = _fake_ort(monkeypatch, LOCKED)
    clf = _restraint(tmp_path, monkeypatch)
    good, box["out"] = box["out"], BAD_R[bad]
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert clf.classify(CROP) == (RS.UNKNOWN, 0.0)
    assert len(caplog.records) == 1 and "UNKNOWN" in caplog.text  # a reason, but not one line per frame
    d = clf.detail()
    assert "restraint_probs" not in d and d["restraint_read_error"]  # no stale scores from the good frame
    box["out"] = good
    assert clf.classify(CROP)[0] == RS.LOCKED and "restraint_read_error" not in clf.detail()


@pytest.mark.parametrize("bad", BAD_P)
def test_phone_bad_output_is_unknown_not_no_phone(tmp_path, monkeypatch, caplog, bad):
    box = _fake_ort(monkeypatch, [0.01, 0.99])
    clf = _phone(tmp_path, monkeypatch)
    good, box["out"] = box["out"], BAD_P[bad]
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert math.isnan(clf.phone_probability(CROP))  # not 0.0, which would say "no phone"
            assert clf.evidence(CROP) is None
    assert len(caplog.records) == 1 and "unknown" in caplog.text and clf.read_error
    # through the app's own caller: no crash, and exactly what the detector alone would give
    frame, region = np.zeros((99, 99, 3), np.uint8), [("t", (5.0, 5.0, 60.0, 60.0))]
    det = types.SimpleNamespace(detect=lambda crop: [])
    assert detect_articles_in_crops(det, frame, region, phone_classifier=clf) == []
    box["out"] = good
    assert clf.evidence(CROP) == pytest.approx(0.99) and clf.read_error is None


@pytest.mark.parametrize("i", range(len(CROPS)))
def test_unusable_crops_are_unknown(tmp_path, monkeypatch, i):
    _fake_ort(monkeypatch, LOCKED)
    clf = _restraint(tmp_path, monkeypatch)
    assert clf.classify(CROPS[i]) == (RS.UNKNOWN, 0.0) and "restraint_probs" not in clf.detail()
    _fake_ort(monkeypatch, [0.01, 0.99])
    phone = _phone(tmp_path, monkeypatch)
    assert math.isnan(phone.phone_probability(CROPS[i])) and phone.evidence(CROPS[i]) is None


def test_decide_with_a_wrong_number_of_scores_is_unknown():
    gate = R.GateDecision(True, 0.9, "t")
    for n in (0, 1, 4, 6):
        assert R.decide(np.full(n, 1.0), R.RESTRAINT_CLASSES_V2, gate) == (RS.UNKNOWN, 0.0)


@pytest.mark.parametrize("mod, name, cls, first, entry", [
    (R, R.RESTRAINT_MODEL_FILE, R.OnnxRestraintClassifier, LOCKED, R_GOOD),
    (P, P.PHONE_MODEL_FILE, P.OnnxPhoneClassifier, [0.01, 0.99], P_GOOD)])
def test_file_swapped_after_loading_does_not_pass_the_gate(tmp_path, monkeypatch, mod, name, cls, first, entry):
    """An attacker's model is loaded, then the pinned file is put back before the gate looks."""
    pinned = MODEL + b"\x08\x08"
    box = _fake_ort(monkeypatch, first)
    path, gate = _gated(mod, name, tmp_path, monkeypatch, entry, pinned=pinned)
    real = mod.load_checked_onnx

    def load_then_swap(p):
        data = real(p)
        path.write_bytes(pinned)
        return data

    monkeypatch.setattr(mod, "load_checked_onnx", load_then_swap)
    clf = cls(path, gate_path=gate)
    assert box["loaded"] == MODEL and clf.gate.passed is False and "pinned" in clf.gate.reason
    monkeypatch.setattr(mod, "load_checked_onnx", real)
    assert cls(path, gate_path=gate).gate.passed is True  # the pinned bytes themselves still pass


@pytest.mark.parametrize("text", ["[" * 200_000, '{"models": ' * 50_000, "{", "", "\x00", "NaN"])
def test_garbled_gate_file_is_not_passed_and_keeps_the_hazard_model(tmp_path, monkeypatch, text):
    for mod, name, cls, first in ((R, R.RESTRAINT_MODEL_FILE, R.OnnxRestraintClassifier, [0.9, 0.1, 0, 0, 0]),
                                  (P, P.PHONE_MODEL_FILE, P.OnnxPhoneClassifier, [0.01, 0.99])):
        _fake_ort(monkeypatch, first)
        path, gate = _gated(mod, name, tmp_path, monkeypatch, {})
        gate.write_text(text, encoding="utf-8")
        clf = cls(path, gate_path=gate)
        assert clf.gate.passed is False
        got = clf.classify(CROP) if mod is R else clf.evidence(CROP)
        assert got == ((RS.OPEN, 0.6) if mod is R else 0.6)


@pytest.mark.parametrize("thr", [True, "0.9", None, float("nan"), 0.49, 1.01])
def test_malformed_gate_threshold_never_passes(tmp_path, monkeypatch, thr):
    path, gate = _gated(R, R.RESTRAINT_MODEL_FILE, tmp_path, monkeypatch, {**R_GOOD, "threshold": thr})
    assert "malformed" in R.restraint_gate(path, gate).reason and R.restraint_gate(path, gate).passed is False
    path, gate = _gated(P, P.PHONE_MODEL_FILE, tmp_path, monkeypatch, {**P_GOOD, "threshold": thr})
    assert P.phone_gate(path, gate).passed is False


def test_loaders_never_raise(tmp_path, monkeypatch):
    class Broken:
        def __truediv__(self, _):
            raise OSError("drive gone")

    assert isinstance(R.create_restraint_classifier(Broken()), R.PlaceholderRestraintClassifier)
    monkeypatch.setattr(P, "_cache", {})
    real = (models_dir() / R.RESTRAINT_MODEL_FILE)
    blob = real.read_bytes()[:50_000] if real.is_file() else b"\x3a\x7f"
    for name in (R.RESTRAINT_MODEL_FILE, P.PHONE_MODEL_FILE):
        (tmp_path / name).write_bytes(blob)  # truncated model
    assert isinstance(R.create_restraint_classifier(tmp_path), R.PlaceholderRestraintClassifier)
    assert P.get_phone_classifier(tmp_path) is None


def test_oversized_model_is_refused_without_reading_it_all(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "MAX_MODEL_BYTES", 100)
    p = tmp_path / "big.onnx"
    p.write_bytes(MODEL + b"\0" * 99)
    with pytest.raises(G.OnnxRejected, match="larger than"):
        G.load_checked_onnx(p)


def test_verify_bytes_and_swapped_file_with_copied_size_and_time(tmp_path):
    p, good, evil = tmp_path / "m.bin", b"good-model", b"evil-model"
    spec = M.ModelSpec("m.bin", "", len(good), hashlib.sha256(good).hexdigest(), "t", False, "t", "l")
    assert M.verify_bytes(good, spec) is None
    assert "sha256" in M.verify_bytes(evil, spec) and "size" in M.verify_bytes(b"x", spec)
    p.write_bytes(good)
    assert M.verify_cached(p, spec) is None
    st, other = p.stat(), tmp_path / "other"
    other.write_bytes(evil)
    os.utime(other, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(other, p)
    assert (p.stat().st_size, p.stat().st_mtime_ns) == (st.st_size, st.st_mtime_ns)
    assert "sha256" in M.verify_cached(p, spec)


@pytest.mark.skipif(not (models_dir() / R.RESTRAINT_MODEL_FILE).is_file() or not (models_dir() / P.PHONE_MODEL_FILE).is_file(),
                    reason="locally-built models not present")
def test_valid_models_give_exactly_the_raw_model_scores():
    ort = pytest.importorskip("onnxruntime")
    clf, phone = R.create_restraint_classifier(), P.OnnxPhoneClassifier(models_dir() / P.PHONE_MODEL_FILE)
    raw = {f: ort.InferenceSession(str(models_dir() / f), providers=["CPUExecutionProvider"])
           for f in (R.RESTRAINT_MODEL_FILE, P.PHONE_MODEL_FILE)}
    rng = np.random.default_rng(3)
    for _ in range(40):
        crop = rng.integers(0, 256, (*rng.integers(2, 200, 2), 3), dtype=np.uint8)
        want = raw[R.RESTRAINT_MODEL_FILE].run(None, {"input": R.preprocess_restraint_crop(crop)})[0][0].astype(float)
        assert np.allclose(clf.probabilities(crop), want, atol=1e-6)
        assert clf.classify(crop) == R.decide(clf.probabilities(crop), clf.classes, clf.gate)
        assert "restraint_read_error" not in clf.detail()
        want = raw[P.PHONE_MODEL_FILE].run(None, {"input": P.preprocess_phone_crop(crop)})[0][0].astype(float)
        assert phone.phone_probability(crop) == pytest.approx(want[1], abs=1e-6) and phone.read_error is None


@pytest.mark.parametrize("change", [{"model_sha256": "0" * 64}, {"n_human_test": "x"}, {"n_human_test": 5}, {"fp_human": 90}])
def test_failed_phone_gate_cannot_silence_the_classifier(tmp_path, monkeypatch, change):
    _fake_ort(monkeypatch, [0.05, 0.95])
    for thr, used in ((0.9999, P.DEFAULT_THRESHOLD), (0.7, 0.7)):
        path, gate = _gated(P, P.PHONE_MODEL_FILE, tmp_path, monkeypatch, {**P_GOOD, "threshold": thr, **change})
        clf = P.OnnxPhoneClassifier(path, gate_path=gate)
        assert (clf.gate.passed, clf.gate.threshold) == (False, used) and clf.evidence(CROP) == P.UNGATED_CONF_CAP


def test_replaced_gate_file_is_visible_on_screen(tmp_path, monkeypatch):
    _fake_ort(monkeypatch, LOCKED)
    monkeypatch.delenv(R.GATE_FILE_ENV, raising=False)
    path, gate = _gated(R, R.RESTRAINT_MODEL_FILE, tmp_path, monkeypatch, R_GOOD)
    assert "restraint_gate_file_override" not in R.OnnxRestraintClassifier(path).detail()
    monkeypatch.setenv(R.GATE_FILE_ENV, str(gate))
    monkeypatch.setenv(R.GATE_REVIEW_ENV, "1")
    d = R.OnnxRestraintClassifier(path).detail()
    assert d["restraint_gate"] == "passed" and d["restraint_gate_file_override"] == R.GATE_FILE_ENV
    monkeypatch.delenv(R.GATE_REVIEW_ENV)
    d = R.OnnxRestraintClassifier(path).detail()  # the same reviewed evidence, but nobody said that this is a review
    assert d["restraint_gate"] == "not passed" and R.GATE_REVIEW_ENV in d["restraint_gate_reason"]
    assert d["restraint_gate_file_override"] == R.GATE_FILE_ENV
