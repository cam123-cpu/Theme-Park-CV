"""Refuse ONNX models that reference *external data* (pen-test hardening).

An ONNX file can keep tensor bytes outside the model (``TensorProto.data_location =
EXTERNAL`` plus ``external_data`` entries naming a file path). Loading such a model makes
onnxruntime open and memory-map whatever path the model names, relative to the model
directory: an untrusted model file could read arbitrary local files into the process or
point at huge / special files. Pinned weights (model_table.py) never use external data,
and ``CTD_ALLOW_UNVERIFIED_MODELS=1`` must not open that door, so every ONNX file is
checked here before onnxruntime sees it, verified or not.

Stdlib only: a minimal protobuf wire-format walker over the fields that can carry a
TensorProto (graph initializers, sparse initializers, node attributes, subgraphs,
model-local functions including their default attributes, and training_info graphs).
Anything it cannot parse is refused (fail closed). Field keys wider than 32 bits are
refused, because protobuf truncates them and would read a field this walker did not see. Callers load
the *same bytes* they checked (``InferenceSession(model_bytes)``), so the file cannot be
swapped between check and load, and onnxruntime has no model directory to resolve
external paths against. Files over ``MAX_MODEL_BYTES`` and files that onnxruntime would read as its
own ORT (flatbuffer) format, which this walker does not understand, are refused too.
"""

from __future__ import annotations

from pathlib import Path


class OnnxRejected(ValueError):
    """The model uses external data or could not be parsed safely."""


# Field numbers from onnx.proto (IR v3+).
_MODEL_GRAPH, _MODEL_TRAINING_INFO, _MODEL_FUNCTIONS = 7, 20, 25
_TRAINING_INIT, _TRAINING_ALGORITHM = 1, 2
_GRAPH_NODE, _GRAPH_INITIALIZER, _GRAPH_SPARSE_INIT = 1, 5, 15
_NODE_OP_TYPE, _NODE_ATTRIBUTE = 4, 5
_FUNCTION_NODE, _FUNCTION_ATTRIBUTE_PROTO = 7, 11
_ATTR_T, _ATTR_G, _ATTR_TENSORS, _ATTR_GRAPHS, _ATTR_SPARSE, _ATTR_SPARSES = 5, 6, 10, 11, 22, 23
_SPARSE_VALUES, _SPARSE_INDICES = 1, 2
_TENSOR_EXTERNAL_DATA, _TENSOR_DATA_LOCATION = 13, 14
_EXTERNAL = 1
_MAX_DEPTH = 64
_CONTROL_FLOW = (b"Loop", b"Scan", b"If")
#: Largest file read into memory (the biggest pinned model is 36 MB).
MAX_MODEL_BYTES = 256 * 1024 * 1024


def _varint(buf: memoryview, i: int) -> tuple[int, int]:
    shift = result = 0
    while True:
        if i >= len(buf) or shift > 63:
            raise OnnxRejected("truncated or malformed varint")
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7


def _fields(buf: memoryview):
    """Yield (field_number, wire_type, value) where value is an int or a memoryview (LEN)."""
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        if key > 0xFFFFFFFF:
            # protobuf keeps only the low 32 bits of a key: refuse instead of guessing which field it is
            raise OnnxRejected("field key wider than 32 bits")
        field, wt = key >> 3, key & 7
        if field == 0:
            raise OnnxRejected("invalid field number 0")
        if wt == 0:
            v, i = _varint(buf, i)
            yield field, wt, v
        elif wt == 1:
            if i + 8 > n:
                raise OnnxRejected("truncated fixed64")
            i += 8
        elif wt == 2:
            ln, i = _varint(buf, i)
            if i + ln > n:
                raise OnnxRejected("truncated length-delimited field")
            yield field, wt, buf[i : i + ln]
            i += ln
        elif wt == 5:
            if i + 4 > n:
                raise OnnxRejected("truncated fixed32")
            i += 4
        else:
            raise OnnxRejected(f"unsupported wire type {wt}")


def _tensor(buf: memoryview, where: str) -> None:
    for f, wt, v in _fields(buf):
        if f == _TENSOR_EXTERNAL_DATA and wt == 2:
            raise OnnxRejected(f"tensor in {where} uses external data (external_data entries)")
        if f == _TENSOR_DATA_LOCATION and v != 0:
            # only DEFAULT (0) is accepted: protobuf truncates enum varints to 32 bits, so 2**32 + 1 reads as EXTERNAL
            raise OnnxRejected(f"tensor in {where} uses external data (data_location is not DEFAULT)")


def _sparse(buf: memoryview, where: str) -> None:
    for f, wt, v in _fields(buf):
        if f in (_SPARSE_VALUES, _SPARSE_INDICES) and wt == 2:
            _tensor(v, where)


def _attribute(buf: memoryview, depth: int) -> None:
    for f, wt, v in _fields(buf):
        if wt != 2:
            continue
        if f in (_ATTR_T, _ATTR_TENSORS):
            _tensor(v, "node attribute")
        elif f in (_ATTR_SPARSE, _ATTR_SPARSES):
            _sparse(v, "node attribute")
        elif f in (_ATTR_G, _ATTR_GRAPHS):
            _graph(v, depth + 1)


def _nodes(buf: memoryview, node_field: int, depth: int) -> None:
    for f, wt, v in _fields(buf):
        if f == node_field and wt == 2:
            for nf, nwt, nv in _fields(v):
                if nf == _NODE_ATTRIBUTE and nwt == 2:
                    _attribute(nv, depth)


def _graph(buf: memoryview, depth: int) -> None:
    if depth > _MAX_DEPTH:
        raise OnnxRejected("subgraph nesting too deep")
    for f, wt, v in _fields(buf):
        if wt != 2:
            continue
        if f == _GRAPH_INITIALIZER:
            _tensor(v, "graph initializer")
        elif f == _GRAPH_SPARSE_INIT:
            _sparse(v, "graph sparse initializer")
    _nodes(buf, _GRAPH_NODE, depth)


def check_onnx_bytes(data: bytes) -> None:
    """Raise OnnxRejected if ``data`` is not a parseable ONNX ModelProto or uses external data."""
    if data[4:8] == b"ORTM":
        # onnxruntime picks its flatbuffer parser from these 4 bytes, whatever the rest looks like as protobuf
        raise OnnxRejected("ORT-format model, not ONNX")
    buf = memoryview(data)
    saw_graph = False
    for f, wt, v in _fields(buf):
        if f == _MODEL_GRAPH and wt == 2:
            saw_graph = True
            _graph(v, 0)
        elif f == _MODEL_FUNCTIONS and wt == 2:
            _nodes(v, _FUNCTION_NODE, 0)
            for ff, fwt, fv in _fields(v):  # FunctionProto.attribute_proto: default attribute values
                if ff == _FUNCTION_ATTRIBUTE_PROTO and fwt == 2:
                    _attribute(fv, 0)
        elif f == _MODEL_TRAINING_INFO and wt == 2:
            for tf, twt, tv in _fields(v):
                if tf in (_TRAINING_INIT, _TRAINING_ALGORITHM) and twt == 2:
                    _graph(tv, 1)
    if not saw_graph:
        raise OnnxRejected("no graph found (not an ONNX model?)")


def check_classifier_ops(data: bytes) -> None:
    """Extra check for the small crop classifiers (lap bar, belt, phone): refuse control flow and model-local functions.

    A 261-byte model with an endless Loop would block the station inside onnxruntime for ever, so it could not even
    report UNKNOWN. A plain image classifier needs no Loop, Scan or If, no subgraph and no functions (nested functions
    can also expand without limit when the model is loaded). Call it after ``check_onnx_bytes``."""
    for f, wt, v in _fields(memoryview(data)):
        if f in (_MODEL_FUNCTIONS, _MODEL_TRAINING_INFO):
            raise OnnxRejected("classifier model contains functions or training graphs")
        if f != _MODEL_GRAPH or wt != 2:
            continue
        for gf, gwt, node in _fields(v):
            if gf != _GRAPH_NODE or gwt != 2:
                continue
            for nf, nwt, nv in _fields(node):
                if nwt != 2:
                    continue
                if nf == _NODE_OP_TYPE and bytes(nv) in _CONTROL_FLOW:
                    raise OnnxRejected(f"classifier model uses control flow ({bytes(nv).decode()})")
                if nf == _NODE_ATTRIBUTE and any(af in (_ATTR_G, _ATTR_GRAPHS) for af, _, _ in _fields(nv)):
                    raise OnnxRejected("classifier model uses control flow (a node with a subgraph)")


def load_checked_onnx(path: str | Path) -> bytes:
    """Read an ONNX file and return its bytes after the external-data check.
    Pass the returned bytes (not the path) to ``onnxruntime.InferenceSession``."""
    p = Path(path)
    with p.open("rb") as f:
        data = f.read(MAX_MODEL_BYTES + 1)
    if len(data) > MAX_MODEL_BYTES:
        raise OnnxRejected(f"{p.name} refused: larger than {MAX_MODEL_BYTES // 2**20} MiB")
    try:
        check_onnx_bytes(data)
    except OnnxRejected as e:
        raise OnnxRejected(
            f"{p.name} refused: {e}. ONNX models with external data are never loaded "
            "(not even with CTD_ALLOW_UNVERIFIED_MODELS=1); re-export with all weights embedded."
        ) from e
    return data
