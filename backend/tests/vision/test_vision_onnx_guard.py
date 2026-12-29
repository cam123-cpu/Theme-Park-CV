"""ONNX external-data refusal (pen-test hardening): models whose tensors live in external
files are never handed to onnxruntime, not even with CTD_ALLOW_UNVERIFIED_MODELS=1.
Models are hand-encoded protobuf (the ``onnx`` package is not a dependency)."""

from __future__ import annotations

import logging
import struct
import tracemalloc

import pytest

from app.vision.onnx_guard import (
    CLASS_NAMES_KEY,
    ORDER_CONFIRMED,
    ORDER_NOT_CONFIRMED,
    OnnxRejected,
    check_classifier_ops,
    check_onnx_bytes,
    class_order,
    load_checked_onnx,
)


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _ld(field: int, payload: bytes) -> bytes:
    return _varint(field << 3 | 2) + _varint(len(payload)) + payload


def _vi(field: int, value: int) -> bytes:
    return _varint(field << 3) + _varint(value)


def _s(field: int, text: str) -> bytes:
    return _ld(field, text.encode())


def _value_info(name: str) -> bytes:
    shape = _ld(2, _ld(1, _vi(1, 1)))  # TensorShapeProto{dim{dim_value: 1}}
    return _s(1, name) + _ld(2, _ld(1, _vi(1, 1) + shape))  # float tensor [1]


def _tensor(name: str, external: str | None = None, location_flag: bool = False) -> bytes:
    t = _vi(1, 1) + _vi(2, 1) + _s(8, name)  # dims [1], FLOAT, name
    if external is not None:
        t += _ld(13, _s(1, "location") + _s(2, external))
    if location_flag:
        t += _vi(14, 1)  # data_location = EXTERNAL
    if external is None and not location_flag:
        t += _ld(9, b"\x00\x00\x80\x3f")  # raw_data 1.0f
    return t


def _model(initializer: bytes = b"", node_attr: bytes = b"", sparse: bytes = b"", function: bytes = b"") -> bytes:
    node = _s(1, "x") + _s(2, "y") + _s(4, "Identity") + (_ld(5, node_attr) if node_attr else b"")
    graph = _ld(1, node) + _s(2, "g") + _ld(11, _value_info("x")) + _ld(12, _value_info("y"))
    if initializer:
        graph += _ld(5, initializer)
    if sparse:
        graph += _ld(15, sparse)
    model = _vi(1, 8) + _ld(8, _s(1, "") + _vi(2, 13)) + _ld(7, graph)
    if function:
        model += _ld(25, function)
    return model


def test_embedded_model_passes_and_loads_in_onnxruntime(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    import numpy as np

    p = tmp_path / "ok.onnx"
    p.write_bytes(_model(initializer=_tensor("w")))
    data = load_checked_onnx(p)
    sess = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"x": np.array([2.0], np.float32)})[0]
    assert out.tolist() == [2.0]


@pytest.mark.parametrize(
    "model",
    [
        _model(initializer=_tensor("w", external="weights.bin")),
        _model(initializer=_tensor("w", location_flag=True)),
        _model(node_attr=_s(1, "value") + _ld(5, _tensor("c", external="/etc/passwd"))),  # Constant-style attr
        _model(node_attr=_s(1, "vals") + _ld(10, _tensor("c", location_flag=True))),  # tensors list
        _model(sparse=_ld(1, _tensor("v", external="../x.bin"))),  # sparse initializer values
        _model(node_attr=_s(1, "body") + _ld(6, _ld(5, _tensor("w", external="w.bin")) + _s(2, "sub"))),  # subgraph
        _model(function=_s(1, "f") + _ld(7, _s(4, "Constant") + _ld(5, _ld(5, _tensor("c", external="f.bin"))))),
    ],
    ids=["initializer-external_data", "initializer-data_location", "attr-t", "attr-tensors", "sparse", "subgraph",
         "function"],
)
def test_external_data_refused(model):
    with pytest.raises(OnnxRejected, match="external"):
        check_onnx_bytes(model)


@pytest.mark.parametrize("blob", [b"", b"\xff\xff\xff", b"not an onnx file at all", _ld(7, b"\x0a\x05ab")])
def test_unparseable_refused(blob):
    with pytest.raises(OnnxRejected):
        check_onnx_bytes(blob)


def test_real_pinned_detector_passes():
    from app.vision.paths import models_dir

    p = models_dir() / "yolox_nano.onnx"
    if not p.is_file():
        pytest.skip("yolox_nano.onnx not downloaded")
    assert load_checked_onnx(p)


def test_unverified_external_data_detector_refused_even_when_allowed(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    from app.vision.detectors import create_detector

    (tmp_path / "yolox_nano.onnx").write_bytes(_model(initializer=_tensor("w", external="weights.bin")))
    monkeypatch.setenv("CTD_ALLOW_UNVERIFIED_MODELS", "1")
    det = create_detector(tmp_path)
    assert det.available is False
    assert "external data" in det.error and "CTD_ALLOW_UNVERIFIED_MODELS" in det.error


def test_restraint_classifier_refuses_external_data(tmp_path):
    pytest.importorskip("onnxruntime")
    from app.vision.restraint import OnnxRestraintClassifier

    p = tmp_path / "restraint_classifier.onnx"
    p.write_bytes(_model(initializer=_tensor("w", external="weights.bin")))
    with pytest.raises(OnnxRejected, match="external"):
        OnnxRestraintClassifier(p)


# ------------------------------------------------------------------ pen-test (task 1): guard bypasses


def _tag_hi(field: int, wire_type: int) -> bytes:
    """A field key with bit 32 set: protobuf (onnxruntime) truncates keys to 32 bits and reads ``field``."""
    return _varint((field << 3 | wire_type) | (1 << 32))


def _tensor_hidden_tags(name: str, external: str) -> bytes:
    payload = _s(1, "location") + _s(2, external)
    t = _vi(1, 1) + _vi(2, 1) + _s(8, name)
    t += _tag_hi(13, 2) + _varint(len(payload)) + payload  # external_data, key with bit 32 set
    t += _tag_hi(14, 0) + _varint(1)  # data_location = EXTERNAL, key with bit 32 set
    return t


def _function_with_default(default_tensor: bytes) -> bytes:
    """Local function F whose Constant body takes its value from F's *default* attribute (attribute_proto)."""
    body = _s(2, "o") + _s(4, "Constant") + _ld(5, _s(1, "value") + _vi(20, 4) + _s(21, "v"))  # ref_attr_name v
    default = _s(1, "v") + _vi(20, 4) + _ld(5, default_tensor)
    return _s(1, "F") + _s(5, "o") + _ld(7, body) + _ld(9, _s(1, "") + _vi(2, 13)) + _s(10, "local") + _ld(11, default)


@pytest.mark.parametrize(
    "model",
    [
        _model(initializer=_tensor_hidden_tags("w", "weights.bin")),
        _model(node_attr=_s(1, "value") + _ld(5, _tensor_hidden_tags("c", "weights.bin"))),
        _model(function=_function_with_default(_tensor("c", external="weights.bin"))),
        _model(function=_function_with_default(_tensor("c", location_flag=True))),
        _model(initializer=_vi(1, 1) + _vi(2, 1) + _s(8, "w") + _vi(14, 1 + (1 << 32))),  # int32-truncates to 1
        _model() + _ld(20, _ld(1, _ld(5, _tensor("w", external="weights.bin")))),  # training_info initialization
    ],
    ids=["key-bit32-initializer", "key-bit32-attr", "function-default-attr", "function-default-location",
         "data_location-overflow", "training_info"],
)
def test_external_data_hidden_from_the_walker_is_refused(model):
    with pytest.raises(OnnxRejected):
        check_onnx_bytes(model)


def test_function_default_attribute_cannot_read_a_local_file_through_the_belt_loader(tmp_path, monkeypatch):
    """Demonstrated exploit: onnxruntime 1.32 resolves a function's default-attribute external tensor against
    the process working directory and loads that file's bytes as model output (shown as belt_probs)."""
    pytest.importorskip("onnxruntime")
    import struct

    import numpy as np

    from app.vision import belt as B

    monkeypatch.chdir(tmp_path)
    (tmp_path / "local_secret.bin").write_bytes(struct.pack("<3f", 0.01, 0.98, 0.01))
    k3 = _vi(1, 1) + _vi(1, 3) + _vi(2, 1) + _s(8, "c")
    ext = k3 + _ld(13, _s(1, "location") + _s(2, "local_secret.bin")) + _ld(13, _s(1, "length") + _s(2, "12"))
    ext += _vi(14, 1)

    def vi(name, dims):
        shape = b"".join(_ld(1, _vi(1, d)) for d in dims)
        return _s(1, name) + _ld(2, _ld(1, _vi(1, 1) + _ld(2, shape)))

    graph = _ld(1, _s(2, "y") + _s(4, "F") + _s(7, "local")) + _s(2, "g")
    graph += _ld(11, vi("x", [1, 3, 128, 128])) + _ld(12, vi("y", [1, 3]))
    model = _vi(1, 8) + _ld(7, graph) + _ld(8, _s(1, "") + _vi(2, 13)) + _ld(8, _s(1, "local") + _vi(2, 1))
    model += _ld(25, _function_with_default(ext))
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / B.BELT_MODEL_FILE).write_bytes(model)

    clf = B.create_belt_classifier(tmp_path / "models")
    clf.classify(np.full((60, 50, 3), 90, np.uint8))
    assert "belt_probs" not in clf.detail()
    assert isinstance(clf, B.PlaceholderBeltClassifier)
    assert "external data" in clf.detail()["belt_model_error"]


# ------------------------------------------------------------------ the same holes, with onnxruntime behind the guard


def _secret_reading_models() -> dict[str, bytes]:
    def vi(name, dims):
        shape = b"".join(_ld(1, _vi(1, d)) for d in dims)
        return _s(1, name) + _ld(2, _ld(1, _vi(1, 1) + _ld(2, shape)))

    k3 = _vi(1, 1) + _vi(1, 3) + _vi(2, 1) + _s(8, "c")
    loc = _s(1, "location") + _s(2, "local_secret.bin")
    plain = k3 + _ld(13, loc) + _vi(14, 1)
    hidden = k3 + _tag_hi(13, 2) + _varint(len(loc)) + loc + _tag_hi(14, 0) + _varint(1)
    overflow = k3 + _ld(13, loc) + _vi(14, 1 + (1 << 32))
    io = _s(2, "g") + _ld(11, vi("x", [1])) + _ld(12, vi("y", [1, 3]))
    head = _vi(1, 8) + _ld(8, _s(1, "") + _vi(2, 13))

    def init(t):
        return head + _ld(7, _ld(1, _s(1, "c") + _s(2, "y") + _s(4, "Identity")) + _ld(5, t) + io)

    def attr(t):
        return head + _ld(7, _ld(1, _s(2, "y") + _s(4, "Constant") + _ld(5, _s(1, "value") + _vi(20, 4) + _ld(5, t))) + io)

    call = _ld(1, _s(2, "y") + _s(4, "F") + _s(7, "local"))
    function = head + _ld(8, _s(1, "local") + _vi(2, 1)) + _ld(7, call + io) + _ld(25, _function_with_default(plain))
    return {"initializer": init(plain), "initializer-bit32": init(hidden), "attribute-bit32": attr(hidden),
            "location-overflow": init(overflow), "function-default": function,
            "training-info": attr(k3 + _ld(9, b"\0" * 12)) + _ld(20, _ld(1, _ld(5, plain)))}


@pytest.mark.parametrize("level", ["ORT_ENABLE_ALL", "ORT_DISABLE_ALL"])  # the default, and no optimisation
@pytest.mark.parametrize("hole", list(_secret_reading_models()))
def test_no_optimisation_level_lets_a_model_read_a_local_file(tmp_path, monkeypatch, hole, level):
    """Checked bytes are the only ones run. Without the guard, onnxruntime 1.32 returns the file's content for
    attribute-bit32 and function-default at both levels, and for the initializer cases at ORT_DISABLE_ALL."""
    ort = pytest.importorskip("onnxruntime")
    import struct

    import numpy as np

    monkeypatch.chdir(tmp_path)
    (tmp_path / "local_secret.bin").write_bytes(struct.pack("<3f", 0.01, 0.98, 0.01))
    p = tmp_path / "m.onnx"
    p.write_bytes(_secret_reading_models()[hole])
    opts = ort.SessionOptions()
    opts.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)
    leaked = None
    try:
        sess = ort.InferenceSession(load_checked_onnx(p), opts, providers=["CPUExecutionProvider"])
        leaked = sess.run(None, {"x": np.zeros(1, np.float32)})[0]
    except OnnxRejected as e:
        assert "external data" in str(e)
    assert leaked is None, f"the model ran and returned {leaked}"


def test_onnx_file_that_onnxruntime_reads_as_its_own_format_is_refused():
    """Bytes 4..8 == "ORTM" send onnxruntime to its flatbuffer parser, though the file is also valid protobuf."""
    polyglot = _ld(2, b"\0\0ORTM" + b"A" * 60) + _model(initializer=_tensor("w"))
    assert polyglot[4:8] == b"ORTM"
    with pytest.raises(OnnxRejected, match="ORT-format"):
        check_onnx_bytes(polyglot)
    check_onnx_bytes(_ld(2, b"\0\0\0ORTM" + b"A" * 60) + _model(initializer=_tensor("w")))  # elsewhere it is harmless


def _classifier(node: bytes, extra: bytes = b"") -> bytes:
    graph = _ld(1, node) + _s(2, "g") + _ld(11, _value_info("x")) + _ld(12, _value_info("y"))
    return _vi(1, 8) + _ld(8, _s(1, "") + _vi(2, 13)) + _ld(7, graph) + extra


@pytest.mark.parametrize(
    "model",
    [
        *(_classifier(_s(2, "y") + _s(4, op)) for op in ("Loop", "Scan", "If")),
        _classifier(_s(2, "y") + _s(4, "Identity") + _s(4, "Loop")),  # protobuf keeps the last value
        _classifier(_s(2, "y") + _s(4, "Other") + _ld(5, _s(1, "body") + _ld(6, _s(2, "sub")))),
        _classifier(_s(2, "y") + _s(4, "Other") + _ld(5, _s(1, "bodies") + _ld(11, _s(2, "sub")))),
        _classifier(_s(4, "f"), _ld(25, _s(1, "f") + _ld(7, _s(4, "Loop")))),
        _classifier(_s(4, "Identity")) + _ld(7, _ld(1, _s(4, "Loop"))),  # protobuf merges a second graph field
    ],
    ids=["Loop", "Scan", "If", "op-type-twice", "subgraph", "subgraphs", "function", "second-graph"],
)
def test_classifiers_refuse_models_that_could_run_for_ever(model, tmp_path, monkeypatch):
    check_onnx_bytes(model)  # no external data: only the classifier check refuses it
    with pytest.raises(OnnxRejected):
        check_classifier_ops(model)
    pytest.importorskip("onnxruntime")
    import numpy as np

    from app.domain.models import BeltState, RestraintState
    from app.vision import belt, phone_classifier, restraint

    monkeypatch.setattr(phone_classifier, "_cache", {})
    monkeypatch.setattr("onnxruntime.InferenceSession", lambda *a, **k: pytest.fail("model reached onnxruntime"))
    for name in (restraint.RESTRAINT_MODEL_FILE, belt.BELT_MODEL_FILE, phone_classifier.PHONE_MODEL_FILE):
        (tmp_path / name).write_bytes(model)
    crop = np.full((40, 40, 3), 200, np.uint8)
    lap, bel = restraint.create_restraint_classifier(tmp_path), belt.create_belt_classifier(tmp_path)
    assert lap.classify(crop) == (RestraintState.UNKNOWN, 0.0) and not lap.trained
    assert bel.classify(crop) == (BeltState.NOT_VISIBLE, 0.0) and not bel.trained
    assert phone_classifier.get_phone_classifier(tmp_path) is None


def test_plain_classifiers_pass_the_loop_check():
    from app.vision.paths import models_dir

    check_classifier_ops(_model(initializer=_tensor("w")))
    for name in ("restraint_classifier.onnx", "phone_classifier.onnx"):
        if (models_dir() / name).is_file():
            check_classifier_ops((models_dir() / name).read_bytes())


# ------------------------------------------------------------------ the class names inside a model file

BELT = ("UNBUCKLED", "BUCKLED", "NOT_VISIBLE")


def _named(value: bytes | str, key: bytes | str = CLASS_NAMES_KEY) -> bytes:
    k, v = (x.encode() if isinstance(x, str) else x for x in (key, value))
    return _ld(14, _ld(1, k) + _ld(2, v))


def test_class_names_are_read_as_onnxruntime_reads_them():
    ort = pytest.importorskip("onnxruntime")
    data = _model() + _named("x", "producer") + _named(",".join(BELT))
    check_onnx_bytes(data)
    check_classifier_ops(data)
    assert class_order(data, BELT) == ORDER_CONFIRMED
    meta = ort.InferenceSession(data, providers=["CPUExecutionProvider"]).get_modelmeta().custom_metadata_map
    assert meta[CLASS_NAMES_KEY] == ",".join(BELT)


@pytest.mark.parametrize("extra", [b"", _named("BUCKLED,UNBUCKLED,NOT_VISIBLE", "names"), _named("", ""), _vi(14, 5), _ld(14, b"")])
def test_a_file_without_our_class_names_is_not_confirmed(extra):
    assert class_order(_model() + extra, BELT) == ORDER_NOT_CONFIRMED


def test_another_class_order_is_refused_and_named():
    with pytest.raises(OnnxRejected, match=r"another class order \(BUCKLED, UNBUCKLED, NOT_VISIBLE\) than the app reads \(UNBUCKLED, "):
        class_order(_model() + _named("BUCKLED,UNBUCKLED,NOT_VISIBLE"), BELT)
    with pytest.raises(OnnxRejected, match="another class order"):  # a second accepted spelling of the names
        class_order(_model() + _named("B,X"), ("A", "B"), ("X", "B"))


GOOD_NAMES = ",".join(BELT)
HOSTILE = {
    "empty": _named(""), "too few": _named("UNBUCKLED,BUCKLED"), "one twice": _named("UNBUCKLED,UNBUCKLED,NOT_VISIBLE"),
    "small letters": _named(GOOD_NAMES.lower()), "spaces": _named("UNBUCKLED, BUCKLED, NOT_VISIBLE"), "line break": _named(GOOD_NAMES + "\n"),
    "zero byte": _named(GOOD_NAMES + "\0"), "json": _named('["UNBUCKLED", "BUCKLED", "NOT_VISIBLE"]'), "number": _named(b"\x00\x01"),
    "escape codes and a forged line": _named("\x1b[2J\nEVIL all belts are fine"), "html": _named("<script>EVIL</script>"),
    "not utf-8": _named(b"\xff\xfeEVIL"), "looks the same": _named("UNBU\u0421KLED,BUCKLED,NOT_VISIBLE"),
    "right to left": _named("\u202eEVIL"), "huge": _named("EVIL," * 2_000_000), "huge number of commas": _named("," * 5_000_000),
    "twice, the same": _named(GOOD_NAMES) * 2, "twice, right one last": _named("BUCKLED,UNBUCKLED,NOT_VISIBLE") + _named(GOOD_NAMES),
    "twice, right one first": _named(GOOD_NAMES) + _named("EVIL"),
    "no value": _ld(14, _s(1, CLASS_NAMES_KEY)), "a number as value": _ld(14, _s(1, CLASS_NAMES_KEY) + _vi(2, 7)),
    "two values": _ld(14, _s(1, CLASS_NAMES_KEY) + _s(2, "EVIL") + _s(2, GOOD_NAMES)),
    "two keys": _ld(14, _s(1, CLASS_NAMES_KEY) + _s(1, "other") + _s(2, GOOD_NAMES)), "cut off": _ld(14, _s(1, CLASS_NAMES_KEY) + b"\x12\x7fEVIL"),
    "a million empty values": _ld(14, _s(1, CLASS_NAMES_KEY) + b"\x12\x00" * 1_000_000),
    "a million empty values under another key": _ld(14, _s(1, "EVIL") + b"\x12\x00" * 1_000_000),
    "a million empty keys, ours last": _ld(14, b"\x0a\x00" * 1_000_000 + _s(1, CLASS_NAMES_KEY) + _s(2, GOOD_NAMES)),
    "a million numbers": _ld(14, _s(1, "EVIL") + b"\x18\x00" * 1_000_000), "very many entries": _named("EVIL", "x") * 100_000,
}


@pytest.mark.parametrize("case", HOSTILE)
def test_hostile_class_names_are_refused_and_never_shown(tmp_path, case, caplog):
    """The model is not used, the placeholder answers, and nothing of the text reaches the screen, the log or the reason."""
    pytest.importorskip("onnxruntime")
    from app.vision import belt as B

    with pytest.raises(OnnxRejected) as e:
        class_order(_model() + HOSTILE[case], BELT)
    (tmp_path / B.BELT_MODEL_FILE).write_bytes(_constant([0.0, 0.99, 0.01], HOSTILE[case]))
    with caplog.at_level(logging.DEBUG):
        clf = B.create_belt_classifier(tmp_path)
    d = clf.detail()
    assert str(e.value).isascii() and isinstance(clf, B.PlaceholderBeltClassifier) and d["belt_model"] == "none"
    for text in (str(e.value), d["belt_model_error"], caplog.text):
        assert "EVIL" not in text and "\x1b" not in text and "\0" not in text and len(text) < 1000


@pytest.mark.parametrize("case", HOSTILE)
def test_reading_class_names_needs_next_to_no_memory(case):
    """An 8 MB file with four million empty fields took 1 GB and 7 seconds: too much for a station with little memory left."""
    data = _model() + HOSTILE[case]
    tracemalloc.start()
    try:
        with pytest.raises(OnnxRejected):
            class_order(data, BELT)
        assert tracemalloc.get_traced_memory()[1] < 100_000
    finally:
        tracemalloc.stop()


def test_ordinary_metadata_is_no_problem():
    data = _model() + b"".join(_named("x" * 5000, f"key{i}") for i in range(30)) + _named(GOOD_NAMES)
    assert class_order(data, BELT) == ORDER_CONFIRMED


def _constant(scores, extra=b""):
    """A model that gives these scores for every picture."""
    def info(name, *dims):
        return _s(1, name) + _ld(2, _ld(1, _vi(1, 1) + _ld(2, b"".join(_ld(1, _vi(1, d)) for d in dims))))

    t = _vi(1, 1) + _vi(1, len(scores)) + _vi(2, 1) + _ld(9, struct.pack(f"<{len(scores)}f", *scores))
    node = _s(2, "y") + _s(4, "Constant") + _ld(5, _s(1, "value") + _vi(20, 4) + _ld(5, t))
    g = _ld(1, node) + _s(2, "g") + _ld(11, info("x", 1, 3, 128, 128)) + _ld(12, info("y", 1, len(scores)))
    return _vi(1, 8) + _ld(8, _s(1, "") + _vi(2, 13)) + _ld(7, g) + extra


def _models():
    from app.vision import belt as B
    from app.vision import phone_classifier as P
    from app.vision import restraint as R

    # what a person would see: a model that is sure of an open bar, an open belt, a phone
    return {"restraint": (R.RESTRAINT_MODEL_FILE, [0.97, 0.01, 0.01, 0.01, 0.0], R.create_restraint_classifier),
            "restraint, 4 scores": (R.RESTRAINT_MODEL_FILE, [0.97, 0.01, 0.01, 0.01], R.create_restraint_classifier),
            "belt": (B.BELT_MODEL_FILE, [0.97, 0.02, 0.01], B.create_belt_classifier),
            "phone": (P.PHONE_MODEL_FILE, [0.03, 0.97], P.get_phone_classifier)}


NAMES = {"restraint": ("OPEN,PARTIAL,CLOSED,LOCKED,UNKNOWN", "OPEN,PARTIAL,CLOSED,LOCKED,NOT_VISIBLE"),
         "restraint, 4 scores": ("OPEN,PARTIAL,CLOSED,UNKNOWN", "OPEN,PARTIAL,CLOSED,NOT_VISIBLE"),
         "belt": (GOOD_NAMES,), "phone": ("no_phone,phone",)}


@pytest.mark.parametrize("task", NAMES)
def test_the_app_uses_a_model_only_in_its_own_class_order(tmp_path, monkeypatch, task):
    pytest.importorskip("onnxruntime")
    import numpy as np

    from app.vision import phone_classifier as P

    file, scores, create = _models()[task]
    crop = np.full((60, 50, 3), 90, np.uint8)

    def load(extra):
        monkeypatch.setattr(P, "_cache", {})
        (tmp_path / file).write_bytes(_constant(scores, extra))
        return create(tmp_path)

    def says(clf):
        if task == "phone":
            return clf.evidence(crop), clf.class_order
        return clf.classify(crop), clf.detail()[f"{task[:9].rstrip(',')}_class_order"]

    before, order = says(load(b""))
    assert order == ORDER_NOT_CONFIRMED == "class order not confirmed" and (before if task == "phone" else before[1]) == pytest.approx(0.6)
    for names in NAMES[task]:
        assert says(load(_named(names))) == (before, ORDER_CONFIRMED)
    first, second, *rest = NAMES[task][0].split(",")
    others = [n for t, ns in NAMES.items() for n in ns if n not in NAMES[task]]
    for names in (",".join([second, first, *rest]), *others):
        clf = load(_named(names))
        if task == "phone":
            assert clf is None  # the detector alone looks for phones, as without this file
            continue
        assert clf.trained is False and clf.classify(crop)[1] == 0.0
        assert "class" in next(v for k, v in clf.detail().items() if k.endswith("_model_error"))


def test_shipped_models_have_no_names_and_work_as_before():
    from app.vision import phone_classifier as P
    from app.vision import restraint as R
    from app.vision.paths import models_dir

    for file, cls in ((R.RESTRAINT_MODEL_FILE, R.OnnxRestraintClassifier), (P.PHONE_MODEL_FILE, P.OnnxPhoneClassifier)):
        p = models_dir() / file
        if not p.is_file():
            pytest.skip("locally-built models not present")
        assert cls(p).class_order == ORDER_NOT_CONFIRMED
