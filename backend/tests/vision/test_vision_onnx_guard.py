"""ONNX external-data refusal (pen-test hardening): models whose tensors live in external
files are never handed to onnxruntime, not even with CTD_ALLOW_UNVERIFIED_MODELS=1.
Models are hand-encoded protobuf (the ``onnx`` package is not a dependency)."""

from __future__ import annotations

import pytest

from app.vision.onnx_guard import OnnxRejected, check_onnx_bytes, load_checked_onnx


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
