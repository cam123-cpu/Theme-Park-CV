"""Trained belt classifier (task 1): contract 2-4 plug, safety gate, ungated cap, never raises.

Key invariants (app/vision/belt.py):
* a missing, broken, empty, external-data or wrong-shape model file gives the placeholder (NOT_VISIBLE / 0.0,
  ``belt_model == "none"``, no belt_probs / belt_gate keys);
* an UNGATED model can never report BUCKLED, and every confidence it reports is <= 0.6;
* the gate is re-computed from HUMAN-label counts for the exact sha256 of the loaded bytes; the file's
  "passed" flag, a different or unpinned file, and too little evidence never open it;
* detail() carries belt_probs / belt_gate the way Joseph's bench screen (overlay.seat_readings) reads them.

Every model here is fake (hand-encoded ONNX or a faked onnxruntime session): this proves the code path,
not that any belt model works.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import time
import types
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.domain.models import BeltState as BS
from app.domain.policies import seat_value_observed
from app.vision import belt as B
from app.vision.model_table import LOCAL_BY_FILENAME, ModelSpec, gate_entry_hash
from app.vision.overlay import seat_readings

UNGATED = B.GateDecision(False, None, "test: ungated")
GATED = B.GateDecision(True, 0.95, "test: gated")
CROP = np.full((60, 50, 3), 90, np.uint8)


def p3(unbuckled=0.0, buckled=0.0, not_visible=0.0) -> np.ndarray:
    v = np.array([unbuckled, buckled, not_visible], float)
    return v / v.sum()


# ------------------------------------------------------------------ tiny real ONNX files (stdlib protobuf)


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _f(field: int, value) -> bytes:
    if isinstance(value, int):
        return _varint(field << 3) + _varint(value)
    if isinstance(value, str):
        value = value.encode()
    return _varint(field << 3 | 2) + _varint(len(value)) + value


def _value_info(name: str, dims: list[int]) -> bytes:
    shape = b"".join(_f(1, _f(1, d)) for d in dims)  # TensorShapeProto.dim{dim_value}
    tensor_type = _f(1, 1) + _f(2, shape)  # elem_type FLOAT, shape
    return _f(1, name) + _f(2, _f(1, tensor_type))


def onnx_constant_model(scores: list[float]) -> bytes:
    """ModelProto: input x [1,3,128,128] (unused), output y = Constant [1, len(scores)]."""
    k = len(scores)
    tensor = _f(1, 1) + _f(1, k) + _f(2, 1) + _f(9, struct.pack(f"<{k}f", *scores))  # dims, FLOAT, raw_data
    attr = _f(1, "value") + _f(20, 4) + _f(5, tensor)  # AttributeProto TENSOR
    node = _f(2, "y") + _f(4, "Constant") + _f(5, attr)
    graph = _f(1, node) + _f(2, "g") + _f(11, _value_info("x", [1, 3, 128, 128])) + _f(12, _value_info("y", [1, k]))
    return _f(1, 8) + _f(7, graph) + _f(8, _f(1, "") + _f(2, 13))  # ir_version 8, graph, opset 13


def _write_model(d: Path, scores: list[float]) -> Path:
    p = d / B.BELT_MODEL_FILE
    p.write_bytes(onnx_constant_model(scores))
    return p


def _pin(monkeypatch, path: Path) -> str:
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = ModelSpec(path.name, "", path.stat().st_size, sha, "test", False, "test", "local")
    monkeypatch.setattr(B, "LOCAL_BY_FILENAME", {path.name: spec})
    return sha


def _gate(d: Path, **entry) -> Path:
    """A gate file whose entry is also pinned (when the test pinned a model): the counts alone decide."""
    if B.LOCAL_BY_FILENAME is not LOCAL_BY_FILENAME and B.BELT_MODEL_FILE in B.LOCAL_BY_FILENAME:
        spec = B.LOCAL_BY_FILENAME[B.BELT_MODEL_FILE]
        B.LOCAL_BY_FILENAME[B.BELT_MODEL_FILE] = replace(spec, gate_entry_sha256=gate_entry_hash(entry) or "")
    g = d / "gate.json"
    g.write_text(json.dumps({"schema": 1, "models": {B.BELT_MODEL_FILE: entry}}), encoding="utf-8")
    return g


GOOD = dict(seen_sha256="5" * 64, threshold=0.95, n_human_test=600, n_human_unbuckled=400, n_human_buckled=100, false_buckled_human=2,
            refused_because=[], n_human_not_visible=100, not_visible_called_buckled_human=0, n_non_human_unbuckled=0, false_buckled_non_human=0)


@pytest.fixture
def ort():
    return pytest.importorskip("onnxruntime")


# ------------------------------------------------------------------ placeholder: missing / broken / wrong shape


def _assert_placeholder(clf, error: bool):
    assert isinstance(clf, B.PlaceholderBeltClassifier) and clf.trained is False
    assert clf.classify(CROP) == (BS.NOT_VISIBLE, 0.0)
    d = clf.detail()
    assert d["belt_model"] == "none"  # policies.py: "not observed"
    assert "belt_probs" not in d and "belt_gate" not in d  # contract 4: absent when there is no model
    assert ("belt_model_error" in d) is error
    r = seat_readings(d)
    assert r.belt_probs is None and r.belt_gate is None


def test_missing_file_gives_placeholder(tmp_path):
    _assert_placeholder(B.create_belt_classifier(tmp_path), error=False)


@pytest.mark.parametrize(
    "content",
    [b"", b"not an onnx file at all", b"\xff" * 64, b"\x3a\x05\x0a\x03abc"],  # empty, text, junk, truncated graph
)
def test_broken_file_gives_placeholder(tmp_path, ort, content):
    (tmp_path / B.BELT_MODEL_FILE).write_bytes(content)
    _assert_placeholder(B.create_belt_classifier(tmp_path), error=True)


def test_directory_named_like_the_model_gives_placeholder(tmp_path):
    (tmp_path / B.BELT_MODEL_FILE).mkdir()
    _assert_placeholder(B.create_belt_classifier(tmp_path), error=False)


@pytest.mark.parametrize("k", [1, 2, 4, 5, 1000])
def test_wrong_output_shape_gives_placeholder_real_onnxruntime(tmp_path, ort, k):
    _write_model(tmp_path, [1.0 / k] * k)
    clf = B.create_belt_classifier(tmp_path)
    _assert_placeholder(clf, error=True)
    assert "expected 3 classes" in clf.detail()["belt_model_error"]


def test_nonfinite_dummy_output_gives_placeholder(tmp_path, ort):
    _write_model(tmp_path, [float("nan"), 0.5, 0.5])
    clf = B.create_belt_classifier(tmp_path)
    _assert_placeholder(clf, error=True)
    assert "non-finite" in clf.detail()["belt_model_error"]


def test_external_data_model_is_refused(tmp_path, ort):
    # Constant tensor with data_location = EXTERNAL (field 14 = 1): onnx_guard must refuse it before ORT.
    tensor = _f(1, 1) + _f(1, 3) + _f(2, 1) + _f(13, _f(1, "location") + _f(2, "../../secret")) + _f(14, 1)
    attr = _f(1, "value") + _f(20, 4) + _f(5, tensor)
    node = _f(2, "y") + _f(4, "Constant") + _f(5, attr)
    graph = _f(1, node) + _f(2, "g") + _f(12, _value_info("y", [1, 3]))
    (tmp_path / B.BELT_MODEL_FILE).write_bytes(_f(1, 8) + _f(7, graph) + _f(8, _f(1, "") + _f(2, 13)))
    clf = B.create_belt_classifier(tmp_path)
    _assert_placeholder(clf, error=True)
    assert "external" in clf.detail()["belt_model_error"].lower()


def test_onnxruntime_missing_gives_placeholder(tmp_path, monkeypatch):
    _write_model(tmp_path, [0.1, 0.8, 0.1])
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # import raises ImportError
    _assert_placeholder(B.create_belt_classifier(tmp_path), error=True)


# ------------------------------------------------------------------ real onnxruntime: loads, ungated, bench keys


def test_real_model_loads_ungated_and_never_reports_buckled(tmp_path, ort):
    _write_model(tmp_path, [0.0, 0.999, 0.001])  # a 99.9 % BUCKLED model
    clf = B.create_belt_classifier(tmp_path)
    assert isinstance(clf, B.OnnxBeltClassifier) and clf.trained is True
    assert clf.gate.passed is False  # not a pinned file
    assert clf.classify(CROP) == (BS.NOT_VISIBLE, 0.0)
    d = clf.detail()
    assert d["belt_model"] == "onnx:belt_classifier.onnx"
    assert d["belt_gate"] == "not passed" and d["belt_conf_cap"] == 0.6
    assert d["belt_probs"] == {"UNBUCKLED": 0.0, "BUCKLED": pytest.approx(0.999), "NOT_VISIBLE": pytest.approx(0.001)}


def test_real_model_logits_are_softmaxed_and_unbuckled_capped(tmp_path, ort):
    _write_model(tmp_path, [5.0, -2.0, 0.0])  # logits, UNBUCKLED dominant
    clf = B.create_belt_classifier(tmp_path)
    st, conf = clf.classify(CROP)
    assert st == BS.UNBUCKLED and conf == pytest.approx(0.6)
    probs = clf.detail()["belt_probs"]
    assert set(probs) == {"UNBUCKLED", "BUCKLED", "NOT_VISIBLE"}
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-3) and probs["UNBUCKLED"] > 0.99


def test_real_model_gated_end_to_end(tmp_path, ort, monkeypatch):
    m = _write_model(tmp_path, [0.0, 0.99, 0.01])
    sha = _pin(monkeypatch, m)
    clf = B.OnnxBeltClassifier(m, gate_path=_gate(tmp_path, model_sha256=sha, **GOOD))
    assert clf.gate.passed
    assert clf.classify(CROP) == (BS.BUCKLED, pytest.approx(0.99))
    d = clf.detail()
    assert d["belt_gate"] == "passed" and "belt_conf_cap" not in d and "belt_mode" not in d
    assert seat_readings(d).belt_gate == "passed"


# ------------------------------------------------------------------ faked session: run-time robustness


def _fake_ort(monkeypatch, outputs):
    """outputs: one array for every run, or a callable(call_index) -> array (or raises)."""
    calls = {"n": 0}

    class Sess:
        def __init__(self, *a, **k):
            pass

        def get_inputs(self):
            return [types.SimpleNamespace(name="input")]

        def run(self, _names, feeds):
            assert feeds["input"].shape == (1, 3, B.CROP_SIZE, B.CROP_SIZE)
            assert feeds["input"].dtype == np.float32
            i = calls["n"]
            calls["n"] += 1
            out = outputs(i) if callable(outputs) else outputs
            return [np.asarray(out, np.float32).reshape(1, -1)]

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=Sess))


def _stub_file(d: Path) -> Path:
    p = d / B.BELT_MODEL_FILE
    p.write_bytes(b"\x3a\x00")  # minimal ModelProto: passes onnx_guard; inference is faked
    return p


@pytest.mark.parametrize("bad", [None, np.zeros((0, 0, 3), np.uint8), np.zeros((1, 9, 3), np.uint8),
                                 np.zeros((20, 20), np.uint8), np.zeros((20, 20, 4), np.uint8),
                                 np.zeros((20, 20, 3), np.float32), "not an image"])
def test_unusable_crops_are_not_visible_and_drop_probs(tmp_path, monkeypatch, bad):
    _stub_file(tmp_path)
    _fake_ort(monkeypatch, p3(unbuckled=0.9, buckled=0.05, not_visible=0.05))
    clf = B.create_belt_classifier(tmp_path)
    clf.classify(CROP)
    assert "belt_probs" in clf.detail()
    assert clf.classify(bad) == (BS.NOT_VISIBLE, 0.0)
    assert "belt_probs" not in clf.detail()  # no stale scores from the previous crop


def test_runtime_wrong_size_nonfinite_or_error_is_not_visible(tmp_path, monkeypatch):
    def out(i):
        if i == 0:
            return p3(unbuckled=0.1, buckled=0.1, not_visible=0.8)  # load-time dummy: valid
        if i == 1:
            return np.array([0.9, 0.05, 0.05, 0.0, 0.0])  # input-dependent wrong size: never truncated
        if i == 2:
            return np.array([0.9, 0.05])
        if i == 3:
            return np.array([np.inf, 0.0, 0.0])
        raise RuntimeError("onnxruntime blew up")

    _stub_file(tmp_path)
    _fake_ort(monkeypatch, out)
    clf = B.create_belt_classifier(tmp_path)
    assert isinstance(clf, B.OnnxBeltClassifier)
    for _ in range(4):
        assert clf.classify(CROP) == (BS.NOT_VISIBLE, 0.0)
        assert "belt_probs" not in clf.detail()


# ------------------------------------------------------------------ decision rule / cap


def test_ungated_never_reports_buckled_and_caps_everything():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        st, conf = B.decide(rng.dirichlet(np.ones(3) * rng.uniform(0.05, 2)), UNGATED)
        assert st != BS.BUCKLED
        assert 0.0 <= conf <= B.UNGATED_CONF_CAP
        if st == BS.NOT_VISIBLE:
            assert conf == 0.0  # exactly the placeholder: never a degraded, overridable reading


def test_ungated_buckled_reading_is_withheld():
    assert B.decide(p3(buckled=0.999, not_visible=0.001), UNGATED) == (BS.NOT_VISIBLE, 0.0)


def test_ungated_unbuckled_still_reaches_hold_level():
    st, conf = B.decide(p3(unbuckled=0.97, buckled=0.03), UNGATED)
    assert st == BS.UNBUCKLED and conf == pytest.approx(0.6)  # == immediate_hold_min_conf default -> HOLD


def test_unbuckled_takes_precedence_even_when_gated():
    st, conf = B.decide(p3(unbuckled=0.5, buckled=0.45, not_visible=0.05), GATED)
    assert st == BS.UNBUCKLED and conf == pytest.approx(0.5)


def test_gated_buckled_needs_threshold_and_top1():
    assert B.decide(p3(buckled=0.97, not_visible=0.03), GATED) == (BS.BUCKLED, pytest.approx(0.97))
    st, conf = B.decide(p3(buckled=0.9, not_visible=0.1), GATED)  # below 0.95
    assert st == BS.NOT_VISIBLE and conf == pytest.approx(0.9)
    assert B.decide(p3(not_visible=0.6, buckled=0.4), GATED)[0] == BS.NOT_VISIBLE


def test_nonfinite_or_wrong_length_probabilities_are_not_visible():
    assert B.decide(np.array([np.nan, 1.0, 0.0]), GATED) == (BS.NOT_VISIBLE, 0.0)
    assert B.decide(np.array([0.0, 1.0]), GATED) == (BS.NOT_VISIBLE, 0.0)
    assert B.decide(np.array([0.0, 1.0, 0.0, 0.0]), GATED) == (BS.NOT_VISIBLE, 0.0)


# ------------------------------------------------------------------ gate


def test_gate_passes_only_with_enough_human_evidence(tmp_path, monkeypatch):
    m = _stub_file(tmp_path)
    sha = _pin(monkeypatch, m)
    assert B.belt_gate(m, _gate(tmp_path, model_sha256=sha, **GOOD)).passed
    assert B.belt_gate(m, _gate(tmp_path, model_sha256=sha, **dict(GOOD, n_human_test=300, n_human_unbuckled=200,
                                                                  n_human_buckled=0, false_buckled_human=1))).passed  # 0.5 % exactly
    bad = [
        dict(GOOD, n_human_test=199, n_human_unbuckled=199),  # < 200 human test crops
        dict(GOOD, n_human_unbuckled=150),  # too few UNBUCKLED to resolve 0.5 %
        dict(GOOD, false_buckled_human=3),  # 3/400 = 0.75 % > 0.5 %
        dict(GOOD, n_human_test=300, n_human_unbuckled=200, false_buckled_human=2),  # 1 %
        dict(GOOD, threshold=0.3),
        dict(GOOD, threshold=1.5),
        dict(GOOD, threshold=True),
        dict(GOOD, threshold="0.95"),
        dict(GOOD, n_human_test="600"),
        dict(GOOD, n_human_test=600.0),
        dict(GOOD, n_human_unbuckled=True),
        dict(GOOD, false_buckled_human=-1),
        dict(GOOD, false_buckled_human=None),
        dict(GOOD, n_human_unbuckled=700),  # more unbuckled than test crops: inconsistent
        dict(GOOD, false_buckled_human=500),  # more false buckled than unbuckled: inconsistent
        # restraint-style keys are not belt evidence
        dict(seen_sha256="5" * 64, threshold=0.95, n_human_test=600, n_human_unsafe=400, false_secure_human=0),
        # AI-assisted counts never count
        dict(seen_sha256="5" * 64, threshold=0.95, n_human_test=0, n_human_unbuckled=0, false_buckled_human=0, n_ai_assisted_test=5000),
    ]
    for e in bad:
        d = B.belt_gate(m, _gate(tmp_path, model_sha256=sha, passed=True, **e))
        assert not d.passed and "is not pinned" not in d.reason, e


@pytest.mark.parametrize(("change", "reason"), [
    (dict(n_human_not_visible=0, n_human_buckled=200), "no human-labelled test crops where the belt is not visible"),
    (dict(not_visible_called_buckled_human=1), "belt not visible, but called BUCKLED: 1 of 100"),  # 1 % > 0.5 %
    (dict(not_visible_called_buckled_human=101), "do not add up"),
    (dict(n_human_not_visible=201), "do not add up"),  # 400 + 201 > 600 test crops
    (dict(n_non_human_unbuckled=100, false_buckled_non_human=1), "labels no person checked: 1 of 100"),
    (dict(false_buckled_non_human=1), "do not add up"),
    # every test crop has one of the three labels
    (dict(n_human_buckled=5000), "do not add up"),
    (dict(n_human_buckled=99), "do not add up"),
    (dict(n_human_test=601), "do not add up"),
    (dict(refused_because=["real val has no UNBUCKLED crops, so no threshold was shown to work"]), "refused_because"),
    *((dict([(k, v)]), "refused_because") for k in ("refused_because",) for v in (None, "", False, 0, {}, "gone")),
    *((dict([(k, v)]), "malformed") for k in ("n_human_buckled", "n_human_not_visible", "not_visible_called_buckled_human", "n_non_human_unbuckled",
                                             "false_buckled_non_human") for v in (None, "0", -1, True, 0.0, [], "gone")),
])
def test_the_app_checks_every_refusal_of_the_evaluation_again(tmp_path, monkeypatch, change, reason):
    """An entry with a threshold and 0 false buckled, that eval_belt.py would have refused."""
    m = _stub_file(tmp_path)
    sha = _pin(monkeypatch, m)
    entry = dict(GOOD, false_buckled_human=0) | change
    entry = {k: v for k, v in entry.items() if v != "gone"}
    d = B.belt_gate(m, _gate(tmp_path, model_sha256=sha, passed=True, **entry))
    assert not d.passed and d.threshold is None and reason in d.reason


def test_a_hidden_belt_mistake_within_the_limit_still_passes(tmp_path, monkeypatch):
    """The same limit as in eval_belt.py, 0.5 %: no new number."""
    m = _stub_file(tmp_path)
    sha = _pin(monkeypatch, m)
    entry = dict(GOOD, n_human_buckled=0, n_human_not_visible=200, not_visible_called_buckled_human=1, n_non_human_unbuckled=200, false_buckled_non_human=1)
    assert B.belt_gate(m, _gate(tmp_path, model_sha256=sha, **entry)).passed


def test_gate_passed_flag_in_file_is_not_trusted(tmp_path, monkeypatch):
    m = _stub_file(tmp_path)
    sha = _pin(monkeypatch, m)
    g = _gate(tmp_path, model_sha256=sha, passed=True, seen_sha256="5" * 64, threshold=0.95, n_human_test=10, n_human_unbuckled=5,
              false_buckled_human=0)
    assert not B.belt_gate(m, g).passed


def test_gate_bound_to_exact_pinned_file(tmp_path, monkeypatch):
    m = _stub_file(tmp_path)
    sha = _pin(monkeypatch, m)
    assert not B.belt_gate(m, _gate(tmp_path, model_sha256="0" * 64, **GOOD)).passed  # measured on another file
    m.write_bytes(b"\x3a\x00\x00")  # rebuilt / swapped file: no longer the pinned bytes
    d = B.belt_gate(m, _gate(tmp_path, model_sha256=sha, **GOOD))
    assert not d.passed and "pinned" in d.reason
    monkeypatch.setattr(B, "LOCAL_BY_FILENAME", {})
    assert not B.belt_gate(m, _gate(tmp_path, model_sha256=sha, **GOOD)).passed


def test_gate_entry_for_another_model_does_not_open_belt(tmp_path, monkeypatch):
    m = _stub_file(tmp_path)
    sha = _pin(monkeypatch, m)
    g = tmp_path / "gate.json"
    g.write_text(json.dumps({"models": {"restraint_classifier.onnx": dict(model_sha256=sha, **GOOD)}}), encoding="utf-8")
    d = B.belt_gate(m, g)
    assert not d.passed and "no entry" in d.reason


def test_gate_missing_or_corrupt_file(tmp_path, monkeypatch):
    m = _stub_file(tmp_path)
    _pin(monkeypatch, m)
    assert not B.belt_gate(m, tmp_path / "nope.json").passed
    for name, text in (("bad.json", "{not json"), ("list.json", "[]"), ("str.json", '{"models": {"belt_classifier.onnx": 1}}')):
        (tmp_path / name).write_text(text, encoding="utf-8")
        assert not B.belt_gate(m, tmp_path / name).passed


def test_gate_hashes_the_loaded_bytes_not_a_second_read(tmp_path, monkeypatch):
    """The gate uses the sha256 of the bytes onnxruntime received; swapping the file afterwards to the pinned
    bytes must not open the gate for the graph that was actually loaded."""
    m = _stub_file(tmp_path)
    pinned = m.read_bytes()
    sha = _pin(monkeypatch, m)
    g = _gate(tmp_path, model_sha256=sha, **GOOD)
    m.write_bytes(b"\x3a\x00\x3a\x00")  # the file that will actually be loaded (not pinned)
    from app.vision import onnx_guard

    real_load = onnx_guard.load_checked_onnx

    def load_then_swap(path):
        data = real_load(path)
        Path(path).write_bytes(pinned)  # attacker restores the pinned file after the load
        return data

    monkeypatch.setattr(B, "load_checked_onnx", load_then_swap)
    _fake_ort(monkeypatch, p3(buckled=0.99, not_visible=0.01))
    clf = B.OnnxBeltClassifier(m, gate_path=g)
    assert not clf.gate.passed and clf.classify(CROP) == (BS.NOT_VISIBLE, 0.0)


def test_gated_threshold_never_below_min_confidence(tmp_path, monkeypatch):
    m = _stub_file(tmp_path)
    sha = _pin(monkeypatch, m)
    _fake_ort(monkeypatch, p3(buckled=0.85, not_visible=0.15))
    clf = B.OnnxBeltClassifier(m, gate_path=_gate(tmp_path, model_sha256=sha, **dict(GOOD, threshold=0.6)))
    assert clf.gate.passed and clf.gate.threshold == pytest.approx(0.8)
    assert clf.classify(CROP) == (BS.BUCKLED, pytest.approx(0.85))


def test_no_belt_model_is_pinned_yet():
    """No belt model has passed a gate: nothing in the table may let one certify BUCKLED today."""
    assert B.BELT_MODEL_FILE not in LOCAL_BY_FILENAME


# ------------------------------------------------------------------ bench screen (contract 4) and pipeline


def test_detail_is_read_by_the_bench_screen_as_contract_4_says(tmp_path, monkeypatch):
    _stub_file(tmp_path)
    _fake_ort(monkeypatch, p3(unbuckled=0.7, buckled=0.2, not_visible=0.1))
    clf = B.create_belt_classifier(tmp_path)
    assert clf.detail()["belt_gate"] == "not passed" and "belt_probs" not in clf.detail()  # model, no crop yet
    clf.classify(CROP)
    r = seat_readings(clf.detail())
    assert r.belt_gate == "not passed"
    assert r.belt_probs == {"UNBUCKLED": pytest.approx(0.7), "BUCKLED": pytest.approx(0.2), "NOT_VISIBLE": pytest.approx(0.1)}
    assert list(r.belt_probs) == ["UNBUCKLED", "BUCKLED", "NOT_VISIBLE"]


class _FakeDetector:
    name, version, available, error = "fake-detector", "test", True, None

    def detect(self, frame_bgr):
        return []


def _write_video(path: Path, n_frames: int = 30) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (640, 360))
    assert writer.isOpened()
    base = np.random.default_rng(0).integers(60, 200, (360, 640, 3), dtype=np.uint8)
    for i in range(n_frames):
        img = base.copy()
        cv2.rectangle(img, (10 + 5 * i, 50), (60 + 5 * i, 120), (0, 0, 255), -1)
        writer.write(img)
    writer.release()
    return path


def test_real_onnx_belt_model_through_the_pipeline(tmp_path, ort, ride_config):
    """A real (fake-weights) ONNX belt model in the video pipeline: seats get the capped reading, the overlay
    carries belt_probs / belt_gate, and an ungated 99 % BUCKLED model never yields BUCKLED."""
    from app.vision.overlay import vision_message
    from app.vision.pipeline import VideoSource

    for scores, want in (([0.95, 0.03, 0.02], (BS.UNBUCKLED, 0.6)), ([0.0, 0.99, 0.01], (BS.NOT_VISIBLE, 0.0))):
        d = tmp_path / f"m{want[0].value}"
        d.mkdir()
        _write_model(d, scores)
        clf = B.create_belt_classifier(d)
        assert isinstance(clf, B.OnnxBeltClassifier)
        src = VideoSource(ride_config, "platform_cam_1", str(_write_video(d / "clip.avi")), detector=_FakeDetector(),
                          belt=clf, enable_pose=False)
        try:
            t0, frame = time.monotonic(), None
            while time.monotonic() - t0 < 8 and not (frame and frame.observation.seats and src.latest_overlay):
                frame = src.next_frame(time.time())
                time.sleep(0.005)
            seats = frame.observation.seats
            msg = vision_message(src.latest_overlay)["data"]["seats"]
        finally:
            src.close()
        assert seats
        for s in seats:
            assert (s.belt, s.belt_conf) == (want[0], pytest.approx(want[1]))
            assert s.detail["belt_model"] == "onnx:belt_classifier.onnx" and s.detail["belt_gate"] == "not passed"
            assert seat_value_observed(s, "belt") is (want[1] > 0)
        assert msg and all(m["readings"]["belt_gate"] == "not passed" for m in msg)
        assert all(m["readings"]["belt_probs"]["BUCKLED"] == pytest.approx(scores[1], abs=1e-3) for m in msg)


# ------------------------------------------------------------------ pen-test: malformed gate.json


@pytest.mark.parametrize("models", [[], "x", 5, None])
def test_gate_file_with_non_dict_models_is_not_passed_and_keeps_the_hazard_model(tmp_path, ort, monkeypatch, models):
    """A tampered/garbled gate.json ("models": [] etc.) must give "not passed", not an exception that
    silently swaps a working (ungated, strictness-only) model for the placeholder."""
    m = _write_model(tmp_path, [5.0, -2.0, 0.0])  # UNBUCKLED dominant
    _pin(monkeypatch, m)
    g = tmp_path / "gate.json"
    g.write_text(json.dumps({"models": models}), encoding="utf-8")
    d = B.belt_gate(m, g)
    assert not d.passed and d.threshold is None
    monkeypatch.setenv("CTD_MODEL_GATE_FILE", str(g))
    monkeypatch.setenv("CTD_MODEL_GATE_REVIEW", "1")
    clf = B.create_belt_classifier(tmp_path)
    assert isinstance(clf, B.OnnxBeltClassifier) and clf.gate.passed is False
    assert clf.classify(CROP) == (BS.UNBUCKLED, pytest.approx(0.6))


@pytest.mark.parametrize("models", [[], "x", 5])
def test_restraint_gate_file_with_non_dict_models_is_not_passed(tmp_path, monkeypatch, models):
    from app.vision import restraint as R

    m = tmp_path / "restraint_classifier.onnx"
    m.write_bytes(b"stub")
    sha = hashlib.sha256(b"stub").hexdigest()
    monkeypatch.setattr(R, "LOCAL_BY_FILENAME", {m.name: ModelSpec(m.name, "", 4, sha, "test", False, "test", "local")})
    g = tmp_path / "gate.json"
    g.write_text(json.dumps({"models": models}), encoding="utf-8")
    assert R.restraint_gate(m, g).passed is False
