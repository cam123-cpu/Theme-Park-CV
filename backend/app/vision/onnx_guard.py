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
_MODEL_GRAPH, _MODEL_METADATA, _MODEL_TRAINING_INFO, _MODEL_FUNCTIONS = 7, 14, 20, 25
_ENTRY_KEY, _ENTRY_VALUE = 1, 2
_TRAINING_INIT, _TRAINING_ALGORITHM = 1, 2
_GRAPH_NODE, _GRAPH_INITIALIZER, _GRAPH_SPARSE_INIT = 1, 5, 15
_NODE_OP_TYPE, _NODE_ATTRIBUTE, _NODE_DOMAIN = 4, 5, 7
_FUNCTION_NODE, _FUNCTION_ATTRIBUTE_PROTO = 7, 11
_ATTR_NAME, _ATTR_INTS = 1, 8
_ATTR_T, _ATTR_G, _ATTR_TENSORS, _ATTR_GRAPHS, _ATTR_SPARSE, _ATTR_SPARSES = 5, 6, 10, 11, 22, 23
_SPARSE_VALUES, _SPARSE_INDICES = 1, 2
_TENSOR_EXTERNAL_DATA, _TENSOR_DATA_LOCATION = 13, 14
_EXTERNAL = 1
_MAX_DEPTH = 64
#: Every operator our crop classifiers are made of (read from the exported lap-bar, belt and phone models), plus
#: Constant, Identity, ReduceMean and Reshape, which cannot enlarge anything. ConstantOfShape, Expand, Tile, Range, Resize, Pad and
#: Random* can turn one number in a tiny file into gigabytes; Loop, Scan and If can run for ever.
_CLASSIFIER_OPS = frozenset((b"Add", b"Constant", b"Conv", b"Div", b"Flatten", b"Gemm", b"GlobalAveragePool",
                             b"HardSigmoid", b"HardSwish", b"Identity", b"Mul", b"ReduceMean", b"Relu", b"Reshape", b"Softmax"))
_MAX_PAD = 16  # a convolution's padding is also just a number in the file; ours use at most 2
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


def _check_pads(attribute: memoryview) -> None:
    name, values = b"", []
    for f, wt, v in _fields(attribute):
        if f == _ATTR_NAME and wt == 2:
            name = bytes(v)
        elif f == _ATTR_INTS and wt == 0:
            values.append(v)
        elif f == _ATTR_INTS and wt == 2:  # packed
            i = 0
            while i < len(v):
                n, i = _varint(v, i)
                values.append(n)
    if name == b"pads" and any(n > _MAX_PAD for n in values):  # a negative number reads as a huge one
        raise OnnxRejected(f"classifier model pads by more than {_MAX_PAD} pixels")


def check_classifier_ops(data: bytes) -> None:
    """Extra check for the small crop classifiers (lap bar, belt, phone): only the operators they are made of.

    A 261-byte model with an endless Loop would block the station inside onnxruntime for ever, and a 351-byte one with
    ConstantOfShape would take gigabytes of memory, so the app could not even report UNKNOWN. Refused: any operator not
    in ``_CLASSIFIER_OPS``, other operator domains, subgraphs, functions (nested ones can expand without limit when the
    model is loaded), sparse tensors (a few bytes can stand for a huge dense one) and large paddings. It is not a full
    memory limit: large weights multiplied with each other can still grow. Call it after ``check_onnx_bytes``."""
    for f, wt, v in _fields(memoryview(data)):
        if f in (_MODEL_FUNCTIONS, _MODEL_TRAINING_INFO):
            raise OnnxRejected("classifier model contains functions or training graphs")
        if f != _MODEL_GRAPH or wt != 2:
            continue
        for gf, gwt, node in _fields(v):
            if gf == _GRAPH_SPARSE_INIT:
                raise OnnxRejected("classifier model contains sparse tensors")
            if gf != _GRAPH_NODE or gwt != 2:
                continue
            ops = []
            for nf, nwt, nv in _fields(node):
                if nwt != 2:
                    continue
                if nf == _NODE_OP_TYPE:
                    ops.append(bytes(nv))
                elif nf == _NODE_DOMAIN and bytes(nv) not in (b"", b"ai.onnx"):
                    raise OnnxRejected("classifier model uses operators from another domain")
                elif nf == _NODE_ATTRIBUTE:
                    if any(af in (_ATTR_G, _ATTR_GRAPHS, _ATTR_SPARSE, _ATTR_SPARSES) for af, _, _ in _fields(nv)):
                        raise OnnxRejected("classifier model uses control flow or sparse tensors (a node with a subgraph)")
                    _check_pads(nv)
            if not ops or not _CLASSIFIER_OPS.issuperset(ops):
                raise OnnxRejected(f"classifier model uses an operator that is not allowed: {ops[:3]!r:.80}")


#: Where export_onnx (training/train/common.py) writes the names of a model's scores, in order: "UNBUCKLED,BUCKLED,NOT_VISIBLE".
CLASS_NAMES_KEY = "ctd_class_names"
_MAX_METADATA, _MAX_ENTRY_FIELDS = 100, 8  # a normal entry has 2 fields, a key and a value; our models have 1 entry
ORDER_CONFIRMED = "confirmed"
ORDER_NOT_CONFIRMED = "class order not confirmed"  # the file does not say it, like every model from before 2026-12-29


def class_order(data: bytes, *accepted: tuple[str, ...]) -> str:
    """ORDER_CONFIRMED when the file names its scores in one of the ``accepted`` orders, ORDER_NOT_CONFIRMED when it names
    none, OnnxRejected when it says anything else: every score would then be read as another class.

    Whoever made the file wrote this text. So it is only compared, byte for byte, and never shown or logged, except when it
    consists of nothing but our own names. Read from the bytes and not from onnxruntime, whose map hides a key that is there twice.
    A file with far more metadata than any real model has is refused instead of read: millions of empty fields in a small file
    would fill the memory of the station."""
    found, entries = [], 0
    for f, wt, entry in _fields(memoryview(data)):
        if f != _MODEL_METADATA or wt != 2:
            continue
        entries += 1
        if entries > _MAX_METADATA:
            raise OnnxRejected("the model file has too many metadata entries")
        parts = []
        for n, (ef, ewt, ev) in enumerate(_fields(entry)):
            if n == _MAX_ENTRY_FIELDS:
                raise OnnxRejected("a metadata entry in the model file has too many fields")
            if ewt == 2 and ef in (_ENTRY_KEY, _ENTRY_VALUE):
                parts.append((ef, ev))
        if any(ef == _ENTRY_KEY and ev == CLASS_NAMES_KEY.encode() for ef, ev in parts):
            if sorted(ef for ef, _ in parts) != [_ENTRY_KEY, _ENTRY_VALUE]:
                raise OnnxRejected("the class names in the model file are damaged")
            found += [ev for ef, ev in parts if ef == _ENTRY_VALUE]
    if not found:
        return ORDER_NOT_CONFIRMED
    if len(found) > 1:
        raise OnnxRejected("the model file names its classes more than once")
    if any(found[0] == ",".join(names).encode() for names in accepted):
        return ORDER_CONFIRMED
    reads = ", ".join(accepted[0])
    if len(found[0]) <= max(len(",".join(names)) for names in accepted):
        said = bytes(found[0]).decode("ascii", "replace").split(",")
        if any(sorted(said) == sorted(names) for names in accepted):  # our own names, so safe to show
            raise OnnxRejected(f"the model gives its scores in another class order ({', '.join(said)}) than the app reads ({reads})")
    raise OnnxRejected(f"the model names other classes than the app reads ({reads})")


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
