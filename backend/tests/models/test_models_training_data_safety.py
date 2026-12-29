"""training/train/safe_io.py and the loaders in common.py: a manifest line or a checkpoint is data, and must not
make training read elsewhere on the disk, use a swapped picture, or run code. torch is replaced by a small stub,
because the backend environment has none; all files here are made up."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

TRAIN = Path(__file__).resolve().parents[3] / "training" / "train"
JPG = b"\xff\xd8\xff\xe0 made-up picture"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod


S = _load("ctd_safe_io_under_test", TRAIN / "safe_io.py")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ safe_data_path


@pytest.mark.parametrize(
    "text",
    ["", None, 5, "/etc/passwd", "C:/x.jpg", "C:x.jpg", "data\\train\\a.jpg", "//server/share/a.jpg", "\\\\server\\s\\a.jpg",
     "\\\\?\\C:\\a.jpg", "data/train/../../secret.jpg", "..", "data/train/a.jpg:evil", "data/train/a.jpg::$DATA",
     "data/train/a.jpg.", "data/train/a.jpg ", "data/train/. ./a.jpg", "data/train/./a.jpg", "data/train//a.jpg",
     "data/train/", "data/train/NUL", "data/train/con.jpg", "data/train/Com1.tar.jpg", "data/train/LPT¹.jpg",
     "data/train/nul .jpg", "data/train/CONIN$", "data/train/a\x00.jpg", "data/train/a\n.jpg", "data/train/a\x85.jpg"],
)
def test_hostile_path_text_is_refused_before_touching_disk(tmp_path, monkeypatch, text):
    monkeypatch.setattr(Path, "resolve", lambda *a, **k: pytest.fail("disk was touched"))
    with pytest.raises(S.UnsafeData):
        S.safe_data_path(text, [tmp_path / "data" / "train"], base=tmp_path)


def test_path_must_be_inside_a_root(tmp_path):
    root = tmp_path / "data" / "train"
    ok = S.safe_data_path("data/train/console/com10.jpg", [root], base=tmp_path)  # only looks like a device name
    assert ok == (root / "console" / "com10.jpg").resolve()
    for text in ("data/other/a.jpg", "data/train", "data/training/a.jpg"):
        with pytest.raises(S.UnsafeData, match="leaves"):
            S.safe_data_path(text, [root], base=tmp_path)


def _link_dir(link: Path, target: Path) -> None:
    if os.name == "nt":  # a junction needs no special rights
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


def test_linked_root_is_fine_but_a_link_leading_out_of_it_is_refused(tmp_path):
    shared, outside, repo = tmp_path / "shared", tmp_path / "outside", tmp_path / "repo"
    for d in (shared, outside, repo / "data"):
        d.mkdir(parents=True)
    _link_dir(repo / "data" / "train", shared)
    (shared / "a.jpg").write_bytes(JPG)
    assert S.safe_data_path("data/train/a.jpg", [repo / "data" / "train"], base=repo) == (shared / "a.jpg").resolve()
    _link_dir(shared / "sub", outside)
    with pytest.raises(S.UnsafeData, match="leaves"):
        S.safe_data_path("data/train/sub/a.jpg", [repo / "data" / "train"], base=repo)


def test_read_verified(tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(JPG)
    assert S.read_verified(p) == S.read_verified(p, _sha(JPG)) == S.read_verified(p, _sha(JPG).upper()) == JPG
    for bad in (_sha(b"other"), "", "abc", 5):
        with pytest.raises(S.UnsafeData):
            S.read_verified(p, bad)
    for content in (b"", b"GIF89a", b"II*\x00 tiff", b"\xff\xd8"):
        p.write_bytes(content)
        with pytest.raises(S.UnsafeData, match="JPEG or PNG"):
            S.read_verified(p, _sha(content))


# ------------------------------------------------------------------ common.py loaders


@pytest.fixture
def common(monkeypatch, tmp_path):
    torch, nn, tv = (types.ModuleType(n) for n in ("torch", "torch.nn", "torchvision"))
    nn.Module = object
    torch.nn = nn
    torch.set_num_threads = lambda n: None
    torch.no_grad = lambda: lambda f: f
    torch.utils = types.SimpleNamespace(data=types.SimpleNamespace(Dataset=object))
    torch.load = lambda f, **kw: {"bytes": f.read(), **kw}
    for m in (torch, nn, tv):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    monkeypatch.setenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "0")
    c = _load("ctd_common_under_test", TRAIN / "common.py")
    monkeypatch.setattr(c, "REPO", tmp_path)
    monkeypatch.setattr(c, "DATA_TRAIN", tmp_path / "data" / "train")
    monkeypatch.setattr(c, "MANIFESTS", tmp_path)
    monkeypatch.setattr(c, "RUNS", tmp_path / "data" / "runs")
    (tmp_path / "data" / "train").mkdir(parents=True)
    yield c
    sys.modules.pop("ctd_common_under_test", None)


def _rec(tmp_path, name, split, write=True, data=None, **kw):
    data = JPG + name.encode() if data is None else data  # every record is a different picture
    if write:
        (tmp_path / "data" / "train" / name).write_bytes(data)
    r = {"id": name, "path": f"data/train/{name}", "label": "OPEN", "label_source": "human", "split": split,
         "group_id": name, "sha256": _sha(data), **kw}
    return {k: v for k, v in r.items() if v is not None}


def _manifest(tmp_path, *recs):
    (tmp_path / "restraint_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")


def test_load_real_counts_and_only_opens_requested_splits(common, tmp_path, capsys):
    _manifest(tmp_path, _rec(tmp_path, "a.jpg", "train"), _rec(tmp_path, "b.jpg", "val"),
              _rec(tmp_path, "gone.jpg", "val", write=False), _rec(tmp_path, "s.jpg", "val", label_source="staged"),
              _rec(tmp_path, "t.jpg", "test", sha256="0" * 64))  # test is damaged, but not requested below
    stats = {}
    real = common.load_real("restraint", splits=("train", "val"), stats=stats)
    assert {k: [s.rid for s in v] for k, v in real.items()} == {"train": ["a.jpg"], "val": ["b.jpg"], "test": []}
    manifest = stats.pop("manifest")
    assert stats == {"train": {"listed": 1, "found": 1, "missing": 0}, "val": {"listed": 2, "found": 1, "missing": 1}}
    assert manifest == {"sha256": _sha((tmp_path / "restraint_manifest.jsonl").read_bytes()),
                        "skipped": {"excluded": 0, "unlabelled": 0, "unsure": 0, "staged": 1},
                        "skipped_by_split": {"train": {}, "val": {"staged": 1}, "test": {}, "no split": {}},
                        "usable": {"train": 1, "val": 2, "test": 1}}
    assert "restraint val: listed=2 found=1 missing=1" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="sha256"):
        common.load_real("restraint")
    with pytest.raises(ValueError):
        common.load_real("restraint", splits=("tset",))


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_swapped_picture_stops_training(common, tmp_path, split):
    _manifest(tmp_path, _rec(tmp_path, "a.jpg", split))
    (tmp_path / "data" / "train" / "a.jpg").write_bytes(JPG + b"swapped")
    with pytest.raises(SystemExit, match="sha256"):
        common.load_real("restraint")


def test_missing_hash_is_refused_in_every_split(common, tmp_path):
    for split in ("train", "val", "test"):
        _manifest(tmp_path, _rec(tmp_path, "a.jpg", split, sha256=None))
        with pytest.raises(SystemExit, match="bad sha256"):
            common.load_real("restraint")


def test_group_leak_is_found_in_splits_and_files_that_were_not_opened(common, tmp_path):
    _manifest(tmp_path, _rec(tmp_path, "a.jpg", "train", group_id="day1"),
              _rec(tmp_path, "b.jpg", "test", write=False, group_id="day1"))
    with pytest.raises(SystemExit, match="span several splits"):
        common.load_real("restraint", splits=("train",))


def test_manifest_and_synthetic_paths_cannot_leave_their_folder(common, tmp_path):
    (tmp_path / "secret.jpg").write_bytes(JPG)
    _manifest(tmp_path, _rec(tmp_path, "a.jpg", "train", path="data/train/../../secret.jpg"))
    with pytest.raises(SystemExit, match="refusing"):
        common.load_real("restraint")
    d = tmp_path / "synth"
    d.mkdir()
    row = {"path": "images/0.jpg", "idx": 7, "class": 1, "label": "PARTIAL"}
    (d / "labels.jsonl").write_text(json.dumps(row))
    tr, va = common.load_synth([d])
    assert [(Path(s.path), s.y) for s in tr] == [((d / "images" / "0.jpg").resolve(), 1)] and va == []
    (d / "labels.jsonl").write_text(json.dumps({**row, "path": "../secret.jpg"}))
    with pytest.raises(SystemExit, match="refusing"):
        common.load_synth([d])


# Each of these was accepted before, and could hide dangerous mistakes or make a gate pass on too little evidence.
@pytest.mark.parametrize(
    ("first", "second", "message"),
    [({}, {"path": "data/train/a.jpg"}, "same path"),
     ({}, {"path": "data/train/A.JPG"}, "same path"),
     ({}, {"id": "a.jpg"}, "same id"),
     ({}, {"data": JPG + b"a.jpg"}, "same sha256"),
     ({}, {"data": JPG + b"a.jpg", "split": "train"}, "same sha256"),
     ({"parent_image_id": "P"}, {"parent_image_id": "P", "split": "train"}, "span several splits"),
     ({}, {"label": "open"}, "unknown label 'open'"),
     ({}, {"label": "OPEN "}, "unknown label"),
     ({}, {"label": ["OPEN"]}, "unknown label"),
     ({}, {"label_source": "Human"}, "unknown label_source"),
     ({}, {"split": "Test"}, "split 'Test'"),
     ({}, {"split": None}, "split None"),
     ({}, {"path": 5}, "bad path")],
)
def test_manifest_mistakes_stop_even_when_that_split_is_not_requested(common, tmp_path, first, second, message):
    b = {"split": "test", **second}
    _manifest(tmp_path, _rec(tmp_path, "a.jpg", "test", **first), _rec(tmp_path, "b.jpg", b.pop("split"), **b))
    for splits in (("test",), ("val",)):
        with pytest.raises(SystemExit, match=message):
            common.load_real("restraint", splits=splits)


def test_one_file_reached_by_two_paths_is_refused(common, tmp_path):
    real = tmp_path / "data" / "train" / "real"
    real.mkdir()
    _link_dir(tmp_path / "data" / "train" / "link", real)
    # one file has one hash, so it is refused before anything is opened
    _manifest(tmp_path, _rec(tmp_path, "real/a.jpg", "train"), _rec(tmp_path, "link/a.jpg", "train", write=False, data=JPG + b"real/a.jpg"))
    with pytest.raises(SystemExit, match="same sha256"):
        common.load_real("restraint")


@pytest.mark.parametrize("change", [{"class": 3}, {"class": -100}, {"class": 9}, {"class": True, "label": "PARTIAL"},
                                    {"class": "0"}, {"label": None}, {"label": "open"}])
def test_synthetic_class_must_match_its_label(common, tmp_path, change):
    row = {"path": "0.jpg", "idx": 7, "class": 0, "label": "OPEN"}
    (tmp_path / "labels.jsonl").write_text(json.dumps(row))
    assert [s.y for s in common.load_synth([tmp_path])[0]] == [0]
    (tmp_path / "labels.jsonl").write_text(json.dumps({**row, **change}))
    with pytest.raises(SystemExit, match="does not match label"):
        common.load_synth([tmp_path])


# ------------------------------------------------------------------ pictures are decoded from the checked bytes


def _png(v: int, i: int = 0, ext: str = ".png") -> bytes:
    a = np.full((24, 24, 3), v, np.uint8)
    a[0, 0] = (i % 256, i // 256, 7)
    return cv2.imencode(ext, a)[1].tobytes()


def test_picture_changed_after_it_was_listed_is_refused(common, tmp_path):
    _manifest(tmp_path, _rec(tmp_path, "a.png", "val", data=_png(20)))
    s = common.load_real("restraint")["val"][0]
    assert common.read_image(s)[5, 5, 0] == 20
    Path(s.path).write_bytes(_png(230))
    with pytest.raises(common.UnsafeData, match="sha256"):
        common.read_image(s)
    with pytest.raises(common.UnsafeData, match="sha256"):
        common.CropDataset([s], "restraint", train=False)[0]


def test_non_ascii_name_opens_the_checked_file(common, tmp_path):
    folder = tmp_path / "data" / "train"
    (folder / "\u00c3\u00a9.png").write_bytes(_png(230))  # what OpenCV on Windows opens for the name below
    _manifest(tmp_path, _rec(tmp_path, "\u00e9.png", "val", data=_png(20)))
    assert common.read_image(common.load_real("restraint")["val"][0])[5, 5, 0] == 20


def test_synthetic_pictures_must_be_jpeg_or_png(common, tmp_path):
    (tmp_path / "labels.jsonl").write_text(json.dumps({"path": "0.jpg", "idx": 7, "class": 0, "label": "OPEN"}))
    s = common.load_synth([tmp_path])[0][0]
    for ext in (".bmp", ".tiff"):
        Path(s.path).write_bytes(_png(20, ext=ext))
        with pytest.raises(common.UnsafeData, match="JPEG or PNG"):
            common.read_image(s)
    Path(s.path).write_bytes(JPG)  # right first bytes, but not a picture
    with pytest.raises(common.UnsafeData, match="unreadable"):
        common.read_image(s)


def test_no_script_reopens_a_listed_picture_or_model_by_path():
    ev = TRAIN.parent / "eval"
    for p in (*TRAIN.glob("*.py"), *ev.glob("*.py")):
        text = p.read_text(encoding="utf-8").replace("Never cv2.imread(s.path)", "")
        assert "cv2.imread(" not in text and "InferenceSession(str(" not in text, p.name


# ------------------------------------------------------------------ evaluation and the safety gate


@pytest.fixture
def ev(common, tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.setitem(sys.modules, "common", common)
    folder = TRAIN.parent / "eval"
    monkeypatch.setitem(sys.modules, "eval_restraint", None)
    r = _load("eval_restraint", folder / "eval_restraint.py")
    monkeypatch.setattr(r, "GATE", tmp_path / "gate.json")
    monkeypatch.setattr(r, "REPORTS", tmp_path / "reports")
    monkeypatch.setitem(sys.modules, "eval_phone", None)
    p = _load("eval_phone", folder / "eval_phone.py")
    monkeypatch.setattr(p, "REPORTS", tmp_path / "reports")
    return types.SimpleNamespace(restraint=r, phone=p, C=common, gate=tmp_path / "gate.json", dir=tmp_path)


def _pb(field: int, value) -> bytes:
    """One protobuf field (the onnx package is not a backend dependency)."""

    def varint(n: int) -> bytes:
        return (bytes([n & 127 | 128]) + varint(n >> 7)) if n > 127 else bytes([n])

    if isinstance(value, int):
        return varint(field << 3) + varint(value)
    value = value.encode() if isinstance(value, str) else value
    return varint(field << 3 | 2) + varint(len(value)) + value


def _model(path: Path, w, b, softmax=True, external=None) -> Path:
    """A real ONNX file: scores = brightness * w + b"""

    def node(op, inputs, output, **attrs):
        at = b"".join(_pb(5, _pb(1, k) + (_pb(3, v) + _pb(20, 2) if isinstance(v, int) else
                                         b"".join(_pb(8, i) for i in v) + _pb(20, 7))) for k, v in attrs.items())
        return _pb(1, b"".join(_pb(1, i) for i in inputs) + _pb(2, output) + _pb(4, op) + at)

    def tensor(name, a, code):
        data = _pb(9, a.tobytes()) if external is None or name != "w" else _pb(13, _pb(1, "location") + _pb(2, external)) + _pb(14, 1)
        return _pb(5, b"".join(_pb(1, d) for d in a.shape) + _pb(2, code) + _pb(8, name) + data)

    def info(name, *dims):
        return _pb(1, name) + _pb(2, _pb(1, _pb(1, 1) + _pb(2, b"".join(_pb(1, _pb(1, d)) for d in dims))))

    g = (node("ReduceMean", ["input"], "m", axes=[1, 2, 3], keepdims=0) + node("Reshape", ["m", "s"], "r")
         + node("Mul", ["r", "w"], "q") + node("Add", ["q", "b"], "z" if softmax else "probs")
         + (node("Softmax", ["z"], "probs", axis=1) if softmax else b"") + _pb(2, "g")
         + tensor("w", np.array([w], np.float32), 1) + tensor("b", np.array([b], np.float32), 1)
         + tensor("s", np.array([1, 1], np.int64), 7) + _pb(11, info("input", 1, 3, 128, 128)) + _pb(12, info("probs", 1, len(w))))
    path.write_bytes(_pb(1, 8) + _pb(8, _pb(1, "") + _pb(2, 13)) + _pb(7, g))
    return path


DARK_OPEN_BRIGHT_LOCKED = ([-9, -9, 0, 9, -9], [0, -1, 0, 0, -2])


def _crops(ev, *groups, task="restraint"):
    """(count, brightness, label[, split]) -> pictures and a manifest"""
    recs = []
    for n, v, label, *split in [(3, 10, groups[0][2], "val"), *groups]:
        for _ in range(n):
            i = len(recs)
            recs.append(_rec(ev.dir, f"i{i}.png", *(split or ["test"]), data=_png(v, i), label=label))
    (ev.dir / f"{task}_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    return recs


def write_history(ev, model, task):
    """What a trainer leaves beside its model: the pictures it saw are today's train and val pictures."""
    from train import run_record

    with contextlib.suppress(SystemExit), contextlib.redirect_stdout(io.StringIO()):  # a refused manifest: the script says so
        real = ev.C.load_real(task, splits=("train", "val"))
        (model.parent / "best.pt").write_bytes(b"checkpoint")
        run_record.write_seen(model.parent, real, model, model.parent)


def _run(ev, monkeypatch, model, *extra, script="restraint", history=True):
    if history:
        write_history(ev, model, script)
    monkeypatch.setattr(sys, "argv", ["x", "--model", str(model), "--name", "t", "--split", "test", "--write-gate", *extra])
    getattr(ev, script).main()
    return json.loads(ev.gate.read_text())["models"][f"{script}_classifier.onnx"]


def test_gate_counts_and_evidence(ev, monkeypatch, capsys):
    m = _model(ev.dir / "m.onnx", *DARK_OPEN_BRIGHT_LOCKED)
    _crops(ev, (100, 10, "OPEN"), (100, 10, "PARTIAL"), (199, 115, "no_restraint_visible"), (1, 245, "no_restraint_visible"),
           (3, 245, "LOCKED"))  # some closed bars: see the refusals below
    e = _run(ev, monkeypatch, m)
    assert e["passed"] and (e["n_human_test"], e["n_human_unsafe"], e["false_secure_human"]) == (403, 200, 0)
    assert (e["n_human_open"], e["n_human_partial"], e["n_human_not_visible"], e["not_visible_called_secure_human"]) == (100, 100, 200, 1)
    assert e["model_sha256"] == _sha(m.read_bytes()) and e["test_files"] == {"listed": 403, "found": 403, "missing": 0}
    assert e["manifest_sha256"] == _sha((ev.dir / "restraint_manifest.jsonl").read_bytes())
    assert len(e["seen_sha256"]) == 64  # the list of what the model was trained on
    assert "PARTIAL 0/100, restraint not visible 1/200" in capsys.readouterr().out
    _crops(ev, (200, 10, "OPEN"), (5, 245, "PARTIAL"))
    with pytest.raises(SystemExit, match="choose another --name"):  # other data under the same name
        _run(ev, monkeypatch, m)
    (ev.restraint.REPORTS / "restraint_t.json").unlink()
    e = _run(ev, monkeypatch, m)
    assert not e["passed"] and e["false_secure_human"] == e["false_secure_human_partial"] == 5


def _app_gate(ev, monkeypatch, model, script):
    """What the app decides about the written entry once the model and that entry are pinned in model_table.py."""
    from app.vision import phone_classifier, restraint
    from app.vision.model_table import gate_entry_hash

    sha, name = _sha(model.read_bytes()), f"{script}_classifier.onnx"
    pin = gate_entry_hash(json.loads(ev.gate.read_text())["models"][name])
    monkeypatch.setitem(restraint.LOCAL_BY_FILENAME, name, types.SimpleNamespace(sha256=sha, gate_entry_sha256=pin))
    gate = restraint.restraint_gate if script == "restraint" else phone_classifier.phone_gate
    return gate(ev.dir / name, ev.gate, file_sha256=sha)


ENOUGH = {"restraint": ((100, 10, "OPEN"), (100, 10, "PARTIAL"), (100, 115, "no_restraint_visible"), (3, 245, "CLOSED_UNVERIFIED"), (2, 245, "LOCKED")),
          "phone": ((150, 10, "no_phone"), (50, 245, "phone"), (1, 245, "phone", "val"))}


@pytest.mark.parametrize("script", ["restraint", "phone", "belt"])
def test_the_line_to_pin_is_what_the_app_asks_for(ev, monkeypatch, capsys, script):
    """The run prints the line for model_table.py. Until a person puts it there, the new entry gates nothing."""
    from app.vision import belt, phone_classifier, restraint
    from app.vision.model_table import LOCAL_BY_FILENAME

    scores, enough = _with_belt(ev, monkeypatch)
    m = _model(ev.dir / "m.onnx", *scores[script])
    _crops(ev, *enough[script], task=script)
    _run(ev, monkeypatch, m, script=script)
    out = capsys.readouterr().out.splitlines()
    pins = [x for y in out if (x := re.fullmatch(r' +gate_entry_sha256="([0-9a-f]{64})",', y))]
    assert out[-1] == "PASSED" and len(pins) == 1
    gate = {"restraint": restraint.restraint_gate, "phone": phone_classifier.phone_gate, "belt": belt.belt_gate}[script]
    sha, name = _sha(m.read_bytes()), f"{script}_classifier.onnx"
    for pin, want in (("", False), ("0" * 64, False), (pins[0][1], True)):
        monkeypatch.setitem(LOCAL_BY_FILENAME, name, types.SimpleNamespace(sha256=sha, gate_entry_sha256=pin))
        assert gate(ev.dir / name, ev.gate, file_sha256=sha).passed is want
    for r in (recs := _crops(ev, *enough[script], task=script)):  # nothing to pin when it did not pass
        r["label_source"] = "human" if r["split"] == "val" else "ai_assisted"
    (ev.dir / f"{script}_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    for old in (ev.dir / "reports").glob("*.json"):
        old.unlink()
    _run(ev, monkeypatch, m, script=script)
    out = capsys.readouterr().out
    assert out.splitlines()[-1] == "NOT PASSED" and "gate_entry_sha256" not in out


@pytest.mark.parametrize(("found", "passed"), [(24, False), (25, True)])
def test_phone_model_that_misses_most_phones_is_refused_here_and_in_the_app(ev, monkeypatch, capsys, found, passed):
    m = _model(ev.dir / "m.onnx", *SCORES["phone"])
    _crops(ev, (150, 10, "no_phone"), (found, 245, "phone"), (50 - found, 10, "phone"), (1, 245, "phone", "val"), task="phone")
    e = _run(ev, monkeypatch, m, script="phone")
    out = capsys.readouterr().out.splitlines()
    assert (e["tp_human"], e["n_human_positive"], e["fp_human"]) == (found, 50, 0) and "at least 50 % of the phones found" in e["criteria"]
    assert out[-1] == ("PASSED" if passed else "NOT PASSED") and e["passed"] is passed
    assert e["threshold"] is not None  # kept: without it the app would use 0.9, and find fewer phones
    g = _app_gate(ev, monkeypatch, m, "phone")
    assert g.passed is passed and g.threshold == e["threshold"] and (passed or "finds 24 of 50" in g.reason)


def test_phone_limit_in_the_report_is_the_one_after_the_entry_is_pinned(ev, monkeypatch, capsys):
    m = _model(ev.dir / "m.onnx", [0, 1.0], [0, 1.0])  # 0.95 for a phone; a bright bottle in val gets 0.93
    _crops(ev, *ENOUGH["phone"], (3, 210, "no_phone", "val"), task="phone")
    _pin_phone(ev, monkeypatch, m, ev.gate)
    e = _run(ev, monkeypatch, m, script="phone")
    after = _app_gate(ev, monkeypatch, m, "phone")
    # its limit is above 0.9: with it the app would find fewer phones than without a gate, so it does not pass
    assert not e["passed"] and not after.passed and e["threshold"] > after.threshold == 0.9 and "fewer phones" in after.reason
    assert capsys.readouterr().out.splitlines()[-1] == "NOT PASSED"
    rep = json.loads((ev.phone.REPORTS / "phone_t.json").read_text())
    assert (rep["app_threshold"], rep["app_threshold_reason"]) == (after.threshold, after.reason)


def test_phone_report_of_a_passed_run_says_what_the_app_says_once_it_is_pinned(ev, monkeypatch):
    m = _model(ev.dir / "m.onnx", *SCORES["phone"])
    _crops(ev, *ENOUGH["phone"], task="phone")
    _pin_phone(ev, monkeypatch, m, ev.gate)  # the model is pinned, the new entry is not
    assert _run(ev, monkeypatch, m, script="phone")["passed"]
    after = _app_gate(ev, monkeypatch, m, "phone")
    rep = json.loads((ev.phone.REPORTS / "phone_t.json").read_text())
    assert after.passed and (rep["app_threshold"], rep["app_threshold_reason"]) == (after.threshold, after.reason)


@pytest.mark.parametrize("script", ["restraint", "phone"])
def test_last_line_says_passed_and_the_app_agrees(ev, monkeypatch, capsys, script):
    m = _model(ev.dir / "m.onnx", *SCORES[script])
    _crops(ev, *ENOUGH[script], task=script)
    e = _run(ev, monkeypatch, m, script=script)
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "PASSED" and e["passed"] and e["refused_because"] == [] and _app_gate(ev, monkeypatch, m, script).passed
    if script == "restraint":
        assert (e["recognised_human_closed"], e["n_human_closed"]) == (5, 5) and any(x.startswith("recognised 5 of 5 closed bars") for x in out)


@pytest.mark.parametrize("days", [1, 2, "one per class"])
@pytest.mark.parametrize("script", ["restraint", "phone", "belt"])
def test_passed_on_one_filming_day_comes_with_a_warning(ev, monkeypatch, capsys, script, days):
    scores, enough = _with_belt(ev, monkeypatch)
    m = _model(ev.dir / "m.onnx", *scores[script])
    recs = _crops(ev, *enough[script], task=script)
    for i, r in enumerate(recs):
        if r["split"] == "test":
            r["group_id"] = r["label"] if days == "one per class" else f"day{i % days}"
    (ev.dir / f"{script}_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    e = _run(ev, monkeypatch, m, script=script)
    out = capsys.readouterr().out.splitlines()
    n = sum(r["split"] == "test" for r in recs)
    assert out[-1] == "PASSED" and e["passed"]  # a warning, no new limit
    said = [x for x in out if x.startswith("WARNING")]
    if days == 1:
        assert out[-2] == said[0] and len(said) == 1 and f"all {n} human test pictures come from 1 filming day (or one photo)" in said[0]
    elif days == 2:
        assert not said
    else:
        assert e["n_human_groups"] == len(said) > 1 and all("come from 1 filming day" in x for x in said)


def _with_belt(ev, monkeypatch):
    monkeypatch.setitem(sys.modules, "eval_belt", None)
    ev.belt = _load("eval_belt", TRAIN.parent / "eval" / "eval_belt.py")
    monkeypatch.setattr(ev.belt, "REPORTS", ev.dir / "reports")
    return (SCORES | {"belt": ([-9, 9, 0], [0, 0, 0])},
            ENOUGH | {"belt": ((200, 10, "UNBUCKLED"), (4, 245, "BUCKLED"), (4, 115, "no_belt_visible"))})


@pytest.mark.parametrize("script", ["restraint", "phone", "belt"])
def test_the_warning_is_true_when_no_person_checked_a_test_picture(ev, monkeypatch, capsys, script):
    scores, enough = _with_belt(ev, monkeypatch)
    m = _model(ev.dir / "m.onnx", *scores[script])
    recs = [r | ({"label_source": "ai_assisted"} if r["split"] == "test" else {}) for r in _crops(ev, *enough[script], task=script)]
    (ev.dir / f"{script}_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    e = _run(ev, monkeypatch, m, script=script)
    out = capsys.readouterr().out.splitlines()
    assert not e["passed"] and e["n_human_test"] == 0 and out[-1] == "NOT PASSED"
    assert out[-2] == "WARNING: no test picture has a label that a person checked, so nothing was measured that counts"
    assert sum(x.startswith("WARNING") for x in out) == 1


@pytest.mark.parametrize("script", ["restraint", "phone", "belt"])
def test_a_model_the_app_refuses_for_its_class_names_is_refused_before_a_test_picture_is_opened(ev, monkeypatch, script):
    """Its scores are in our order, only the names in the file are not: this used to end with PASSED."""
    from app.vision.onnx_guard import CLASS_NAMES_KEY

    scores, enough = _with_belt(ev, monkeypatch)
    m = _model(ev.dir / "m.onnx", *scores[script])
    plain, names = m.read_bytes(), ev.C.TASKS[script].classes

    def write(names):
        m.write_bytes(plain + _pb(14, _pb(1, CLASS_NAMES_KEY) + _pb(2, ",".join(names))))

    _crops(ev, *enough[script], task=script)
    write([names[1], names[0], *names[2:]])
    write_history(ev, m, script)
    load, opened = ev.C.load_real, []
    monkeypatch.setattr(ev.C, "load_real", lambda *a, **kw: opened.append(kw["splits"]) or load(*a, **kw))
    for extra in (["--split", "test", "--write-gate"], ["--split", "test"], []):
        monkeypatch.setattr(sys, "argv", ["x", "--model", str(m), "--name", "t", *extra])
        with pytest.raises(SystemExit, match="the app would not load m.onnx: the model gives its scores in another class order"):
            getattr(ev, script).main()
    assert not opened and not ev.gate.exists() and not (ev.dir / "reports").exists()
    write(names)
    assert _run(ev, monkeypatch, m, script=script)["passed"] and opened


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("script", ["restraint", "phone", "belt"])
def test_a_picture_the_app_would_not_look_at_is_no_evidence(ev, monkeypatch, script, split):
    """The app answers "unknown" for a crop one pixel wide without asking the model. As the only open belt in val it would
    count as proof that the limit was tried on one."""
    scores, enough = _with_belt(ev, monkeypatch)
    m = _model(ev.dir / "m.onnx", *scores[script])
    recs = _crops(ev, *enough[script], task=script)
    r = next(r for r in recs if r["split"] == split)
    data = cv2.imencode(".png", np.full((40, 1, 3), 10, np.uint8))[1].tobytes()
    (ev.dir / r["path"]).write_bytes(data)
    r["sha256"] = _sha(data)
    (ev.dir / f"{script}_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    with pytest.raises(SystemExit, match=f"the app would not even look at {split} crop '{r['id']}'"):
        _run(ev, monkeypatch, m, script=script)
    assert not ev.gate.exists()


@pytest.mark.parametrize("script", ["restraint", "phone"])
def test_no_limit_that_works_on_val_is_not_passed_here_or_in_the_app(ev, monkeypatch, capsys, script):
    m = _model(ev.dir / "m.onnx", *SCORES[script])
    wrong = {"restraint": "OPEN", "phone": "no_phone"}[script]  # called locked, or phone, with certainty
    _crops(ev, *ENOUGH[script], (2, 245, wrong, "val"), task=script)
    e = _run(ev, monkeypatch, m, script=script)
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "NOT PASSED" and any(x.startswith("REFUSED") for x in out)
    assert e["passed"] is False and e["threshold"] is None and len(e["refused_because"]) == 1
    g = _app_gate(ev, monkeypatch, m, script)
    assert not g.passed and "malformed" in g.reason and g.threshold == {"restraint": None, "phone": 0.9}[script]


def _pin_phone(ev, monkeypatch, model, gate):
    from app.vision import phone_classifier as P

    sha = _sha(model.read_bytes())
    monkeypatch.setitem(P.LOCAL_BY_FILENAME, P.PHONE_MODEL_FILE, types.SimpleNamespace(sha256=sha, gate_entry_sha256=""))
    monkeypatch.setenv("CTD_MODEL_GATE_FILE", str(gate))
    monkeypatch.setenv("CTD_MODEL_GATE_REVIEW", "1")
    return sha


def test_phone_gate_run_counts_at_the_limit_the_app_has_afterwards(ev, monkeypatch, capsys):
    """An earlier entry let the app use 0.6. No limit works on the new val pictures, so this run takes that away again."""
    m = _model(ev.dir / "m.onnx", [0, 1.0], [0, -0.9])  # between 0.6 and 0.9 for every phone
    _crops(ev, *ENOUGH["phone"], (8, 245, "no_phone", "val"), task="phone")
    sha = _pin_phone(ev, monkeypatch, m, ev.gate)
    ev.gate.write_text(json.dumps({"models": {"phone_classifier.onnx": {
        "model_sha256": sha, "threshold": 0.6, "n_human_test": 200, "n_human_positive": 50, "tp_human": 50, "fp_human": 0}}}))
    assert _app_gate(ev, monkeypatch, m, "phone").threshold == 0.6
    e = _run(ev, monkeypatch, m, script="phone")
    out = capsys.readouterr().out
    after = _app_gate(ev, monkeypatch, m, "phone")
    assert not e["passed"] and after.threshold == 0.9 and "phones missed: 50 of 50 at the app's limit 0.9" in out
    rep = json.loads((ev.phone.REPORTS / "phone_t.json").read_text())
    assert (rep["app_threshold"], rep["app_threshold_reason"]) == (after.threshold, after.reason)
    assert rep["overall"]["danger"]["phone"]["at_app_limit"]["k"] == 50


def test_phone_report_never_holds_the_path_of_an_unreadable_gate_file(ev, monkeypatch):
    m = _model(ev.dir / "m.onnx", *SCORES["phone"])
    _crops(ev, *ENOUGH["phone"], task="phone")
    (ev.dir / "private_folder").mkdir()
    _pin_phone(ev, monkeypatch, m, ev.dir / "private_folder")  # a folder cannot be read as a file
    monkeypatch.setattr(sys, "argv", ["x", "--model", str(m), "--name", "t"])
    ev.phone.main()
    text = (ev.phone.REPORTS / "phone_t_val.json").read_text()
    assert json.loads(text)["app_threshold_reason"] == "gate file unreadable" and "private_folder" not in text


@pytest.mark.parametrize(("crops", "why"), [
    (((200, 10, "OPEN"), (100, 115, "no_restraint_visible")), "only 0 human-labelled halfway bars"),
    (((101, 10, "OPEN"), (99, 10, "PARTIAL"), (100, 115, "no_restraint_visible")), "only 99 human-labelled halfway bars"),
    (((100, 10, "OPEN"), (100, 10, "PARTIAL")), "only 0 human-labelled covered bars"),
    (((100, 10, "OPEN"), (100, 10, "PARTIAL"), (99, 115, "no_restraint_visible")), "only 99 human-labelled covered bars"),
    (((100, 10, "OPEN"), (100, 10, "PARTIAL"), (100, 245, "no_restraint_visible")), "covered bars called closed or locked: 100 of 100"),
    (((200, 10, "OPEN"), (99, 10, "PARTIAL"), (1, 245, "PARTIAL"), (100, 115, "no_restraint_visible")), "halfway bars called closed or locked: 1 of 100"),
], ids=["no halfway", "99 halfway", "no covered", "99 covered", "covered called locked", "a halfway called locked"])
def test_a_model_blind_to_halfway_or_covered_bars_is_refused_here_and_in_the_app(ev, monkeypatch, capsys, crops, why):
    """"Done when" of task 16. All that the gate counted before is fine: 200 or more open and halfway bars together, and at
    most 0.5 % of them called closed."""
    m = _model(ev.dir / "m.onnx", *DARK_OPEN_BRIGHT_LOCKED)
    _crops(ev, *crops, (5, 245, "LOCKED"))
    e = _run(ev, monkeypatch, m)
    out = capsys.readouterr().out.splitlines()
    assert e["n_human_unsafe"] >= 200 and e["false_secure_human"] / e["n_human_unsafe"] <= 0.005 and e["recognised_human_closed"] == 5
    assert out[-1] == "NOT PASSED" and e["passed"] is False and e["threshold"] is None
    assert len(e["refused_because"]) == 1 and why in e["refused_because"][0]
    assert any(x.startswith("REFUSED") and why in x for x in out)
    assert not _app_gate(ev, monkeypatch, m, "restraint").passed
    ev.gate.write_text(json.dumps({"models": {"restraint_classifier.onnx": e | {"threshold": 0.9, "refused_because": [], "passed": True}}}))
    g = _app_gate(ev, monkeypatch, m, "restraint")  # the app finds it from the counts alone
    assert not g.passed and why in g.reason


def test_covered_and_halfway_bars_that_no_person_checked_do_not_count(ev, monkeypatch):
    m = _model(ev.dir / "m.onnx", *DARK_OPEN_BRIGHT_LOCKED)
    recs = _crops(ev, (200, 10, "OPEN"), (100, 10, "PARTIAL"), (100, 115, "no_restraint_visible"), (5, 245, "LOCKED"))
    recs = [r | {"label_source": "ai_assisted"} if r["label"] in ("PARTIAL", "no_restraint_visible") else r for r in recs]
    (ev.dir / "restraint_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    e = _run(ev, monkeypatch, m)
    assert e["n_human_partial"] == e["n_human_not_visible"] == 0 and len(e["refused_because"]) == 2 and not e["passed"]


ALWAYS_OPEN = ([0] * 5, [9, 0, 0, 0, 0])


@pytest.mark.parametrize(("scores", "closed", "source"), [
    (ALWAYS_OPEN, 40, "human"), (ALWAYS_OPEN, 0, "human"), (DARK_OPEN_BRIGHT_LOCKED, 40, "ai_assisted")],
    ids=["missed", "none to see", "labels no person checked"])
def test_lap_bar_model_that_recognises_no_closed_bar_is_not_passed(ev, monkeypatch, capsys, scores, closed, source):
    """It makes no dangerous mistake, so the counts alone let it through."""
    m = _model(ev.dir / "m.onnx", *scores)
    recs = _crops(ev, (100, 10, "OPEN"), (100, 10, "PARTIAL"), (100, 115, "no_restraint_visible"), (closed, 245, "LOCKED"))
    recs = [r | {"label_source": source} if r["label"] == "LOCKED" else r for r in recs]
    (ev.dir / "restraint_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    e = _run(ev, monkeypatch, m)
    out = capsys.readouterr().out.splitlines()
    n = closed if source == "human" else 0
    assert out[-1] == "NOT PASSED" and any(x.startswith(f"recognised 0 of {n} closed bars") for x in out)
    assert e["false_secure_human"] == 0 and e["n_human_unsafe"] == 200 and len(e["refused_because"]) == 1  # the only reason
    assert e["passed"] is False and e["threshold"] is None and not _app_gate(ev, monkeypatch, m, "restraint").passed


@pytest.mark.parametrize("val", ["only closed bars", "empty"])
def test_lap_bar_limit_that_was_never_tried_on_val_is_not_passed(ev, monkeypatch, capsys, val):
    m = _model(ev.dir / "m.onnx", *DARK_OPEN_BRIGHT_LOCKED)
    recs = _crops(ev, *ENOUGH["restraint"])
    recs = [r | {"label": "LOCKED"} if r["split"] == "val" else r for r in recs if val != "empty" or r["split"] != "val"]
    (ev.dir / "restraint_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    e = _run(ev, monkeypatch, m)
    assert capsys.readouterr().out.splitlines()[-1] == "NOT PASSED" and e["false_secure_human"] == 0
    assert e["passed"] is False and e["threshold"] is None and "no OPEN/PARTIAL" in " ".join(e["refused_because"])
    assert not _app_gate(ev, monkeypatch, m, "restraint").passed


@pytest.mark.parametrize("script", ["restraint", "phone", "belt"])
def test_damaged_gate_file_stops_before_any_picture_is_loaded(ev, monkeypatch, script):
    monkeypatch.setitem(sys.modules, "eval_belt", None)
    ev.belt = _load("eval_belt", TRAIN.parent / "eval" / "eval_belt.py")
    monkeypatch.setattr(ev.C, "load_real", lambda *a, **k: pytest.fail("pictures were loaded"))
    for bad in ("[]", "null", "{", '{"models": []}', "{}", "[" * 100_000):
        ev.gate.write_text(bad)
        with pytest.raises(SystemExit, match="gate.json is damaged") as stop:
            _run(ev, monkeypatch, ev.dir / "m.onnx", "--split", "test", script=script, history=False)
        assert str(ev.dir) not in str(stop.value) and ev.gate.read_text() == bad


def test_too_few_pictures_ends_with_not_passed(ev, monkeypatch, capsys):
    m = _model(ev.dir / "m.onnx", *DARK_OPEN_BRIGHT_LOCKED)
    _crops(ev, (99, 10, "OPEN"), (100, 10, "PARTIAL"), (100, 115, "no_restraint_visible"), (3, 245, "LOCKED"))
    e = _run(ev, monkeypatch, m)
    assert e["refused_because"] == [] and e["n_human_unsafe"] == 199
    assert capsys.readouterr().out.splitlines()[-1] == "NOT PASSED" and not e["passed"]
    assert not _app_gate(ev, monkeypatch, m, "restraint").passed


def test_gate_scores_logits_like_the_app_does(ev, monkeypatch):
    m = _model(ev.dir / "m.onnx", [0] * 5, [-5, -5, -1, 0.5, -5], softmax=False)  # softmax: LOCKED at 0.8
    _crops(ev, (200, 10, "OPEN"))
    from app.vision.restraint import OnnxRestraintClassifier

    app = OnnxRestraintClassifier(m).probabilities(np.full((24, 24, 3), 10, np.uint8))
    scored = ev.restraint.onnx_probs(m, ev.C.load_real("restraint")["val"])
    assert np.allclose(scored, app, atol=1e-6) and abs(scored.sum(1) - 1).max() < 1e-6
    m = _model(m, [0] * 5, [-5, -5, -1, 9, -5], softmax=False)
    e = _run(ev, monkeypatch, m)
    assert not e["passed"] and e["false_secure_human"] == 200
    p = _model(ev.dir / "p.onnx", [0, 0], [-1, 2], softmax=False)
    assert np.allclose(ev.phone.onnx_p(p, ev.C.load_real("restraint")["val"]), 1 / (1 + np.exp(-3)))


SCORES = {"restraint": DARK_OPEN_BRIGHT_LOCKED, "phone": ([-1, 1], [0, 0])}


@pytest.mark.parametrize("day", ["the same day", "said to be another day"])
@pytest.mark.parametrize("script", ["restraint", "phone"])
def test_gate_needs_proof_that_the_test_pictures_are_new_to_the_model(ev, monkeypatch, script, day):
    label = {"restraint": "OPEN", "phone": "no_phone"}[script]
    m = _model(ev.dir / "m.onnx", *SCORES[script])
    recs = _crops(ev, (4, 10, label), (3, 10, label, "train"), task=script)
    with pytest.raises(SystemExit, match="nobody can tell which pictures"):
        _run(ev, monkeypatch, m, script=script, history=False)
    write_history(ev, m, script)
    for r in recs:  # after training, one trained picture is moved to test
        if r["split"] == "train":
            r["split"] = "test"
            if day != "the same day":  # then only the picture file itself gives it away
                r["group_id"] = day
            break
    (ev.dir / f"{script}_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    with pytest.raises(SystemExit, match="1 test pictures, or others .* were train or val"):
        _run(ev, monkeypatch, m, script=script, history=False)
    assert not ev.gate.exists()


def test_list_of_seen_pictures_covers_the_earlier_model_and_only_the_exact_file(ev, tmp_path):
    from train import run_record as R

    def pic(i, group):
        path = tmp_path / f"r{i}.png"
        path.write_bytes(_png(100, i))
        return ev.C.Sample(str(path), 0, "real", "human", group, f"r{i}", sha256=_sha(_png(100, i)))

    def run(name, train, val, init=None):
        out = tmp_path / "runs" / name
        out.mkdir(parents=True)
        (out / "best.pt").write_bytes(name.encode())
        (out / "m.onnx").write_bytes(name.encode() + b"onnx")
        R.write_seen(out, {"train": train, "val": val}, out / "m.onnx", tmp_path / "runs", init)
        return out

    def check(out, test, val, model=None):
        model = model or out / "m.onnx"
        R.require_honest_test("belt", model, _sha(model.read_bytes()), {"test": test, "val": val}, tmp_path / "runs")

    val = [pic(9, "day2")]
    first = run("first", [pic(1, "day1")], val)
    second = run("second", [pic(2, "day3")], val, first / "best.pt")
    check(second, [pic(3, "day4")], val)
    copy = tmp_path / "copy.onnx"  # models/ holds a plain copy: found by its hash
    copy.write_bytes((second / "m.onnx").read_bytes())
    check(second, [pic(3, "day4")], val, copy)
    with pytest.raises(SystemExit, match="were train or val"):
        check(second, [pic(4, "day1")], val)  # another picture of a day only the first model saw
    with pytest.raises(SystemExit, match="val pictures are not the ones"):
        check(second, [pic(3, "day4")], [*val, pic(5, "day5")])
    third = run("third", [pic(2, "day3")], [pic(1, "day1")], first / "best.pt")  # val is what the first model learned
    with pytest.raises(SystemExit, match="1 val pictures"):
        check(third, [pic(3, "day4")], [pic(1, "day1")])
    (first / R.SEEN).unlink()
    lost = run("lost", [pic(2, "day3")], val, first / "best.pt")
    after = run("after", [pic(2, "day3")], val, lost / "best.pt")  # "not known" is passed on
    for out in (lost, after):
        with pytest.raises(SystemExit, match="went on from a model without such a list"):
            check(out, [pic(3, "day4")], val)
    (second / "m.onnx").write_bytes(b"another model")
    with pytest.raises(SystemExit, match="no list belongs to this exact file"):
        check(second, [pic(3, "day4")], val)


def test_every_trainer_writes_the_list():
    for task in ("belt", "restraint", "phone"):
        text = (Path(__file__).resolve().parents[3] / "training" / "train" / f"train_{task}.py").read_text(encoding="utf-8")
        drawn = ", earlier=earlier" if task == "phone" else ", drawn, earlier"  # phones are never trained on drawn pictures
        assert text.count(f"run_record.write_seen(out, real, onnx_path, C.RUNS, a.init{drawn})") == 1
        assert text.count("drawn = run_record.drawn_sources(synth_dirs, C.MANIFESTS, C.DATA_TRAIN, C.REPO)") == (task != "phone")
        # the earlier model's list is looked up right after loading it, by the hash of the loaded bytes, before training
        load, look, warn, train = (text.index(x) for x in ("ck, init_sha = C.load_init_hashed(a.init, a.init_sha256)",
                                   "earlier = run_record.earlier_list(a.init, init_sha, C.RUNS)", "run_record.warn_unknown(", "for ep in range(a.epochs)"))
        assert text.count(f"run_record.warn_reused(C, {'TASK' if task == 'belt' else chr(34) + task + chr(34)}, ") == 1 and warn < text.index("run_record.warn_reused(") < train
        assert load < look < warn < train and text.count('"seen": seen_note') == 1


def test_model_with_the_wrong_number_of_scores_is_not_evaluated(ev, monkeypatch):
    _crops(ev, (1, 10, "OPEN"))
    with pytest.raises(SystemExit, match="not 5 finite scores"):
        _run(ev, monkeypatch, _model(ev.dir / "m.onnx", [0] * 4, [1, 0, 0, 0]))
    assert not ev.gate.exists()


@pytest.mark.parametrize("script", ["restraint", "phone"])
def test_gate_is_not_written_when_pictures_are_missing_or_repeated(ev, monkeypatch, script):
    two = {"restraint": ("OPEN", "PARTIAL"), "phone": ("no_phone", "phone")}[script]
    m = _model(ev.dir / "m.onnx", *(DARK_OPEN_BRIGHT_LOCKED if script == "restraint" else ([-1, 1], [0, 0])))
    recs = _crops(ev, (4, 10, two[0]), (4, 245, two[1]), task=script)
    e = _run(ev, monkeypatch, m, script=script)
    assert e["test_files"]["found"] == 8 and e["per_crop_results_sha256"]
    ev.gate.unlink()
    # the same picture under another name, with one byte added so that its hash differs
    copy = (ev.dir / recs[-1]["path"]).read_bytes() + b"x"
    recs[-2]["sha256"] = _sha(copy)
    (ev.dir / recs[-2]["path"]).write_bytes(copy)
    (ev.dir / f"{script}_manifest.jsonl").write_text("\n".join(map(json.dumps, recs)), encoding="utf-8")
    with pytest.raises(SystemExit, match="same picture"):
        _run(ev, monkeypatch, m, script=script)
    (ev.dir / recs[-1]["path"]).unlink()
    with pytest.raises(SystemExit, match="not on this disk"):
        _run(ev, monkeypatch, m, script=script)
    assert not ev.gate.exists()


@pytest.mark.parametrize("script", ["restraint", "phone"])
def test_gate_names_the_model_that_was_scored_not_a_later_file(ev, monkeypatch, script):
    first = "OPEN" if script == "restraint" else "phone"
    m = _model(ev.dir / "m.onnx", *(DARK_OPEN_BRIGHT_LOCKED if script == "restraint" else ([-1, 1], [0, 0])))
    scored = _sha(m.read_bytes())
    _crops(ev, (3, 10, first), task=script)
    real = ev.C.onnx_scores

    def score_then_swap(*a):
        out = real(*a)
        m.write_bytes(b"another model")
        return out

    monkeypatch.setattr(ev.C, "onnx_scores", score_then_swap)
    assert _run(ev, monkeypatch, m, script=script)["model_sha256"] == scored != _sha(m.read_bytes())


def test_evaluation_refuses_a_model_with_external_data(ev):
    _model(ev.dir / "m.onnx", *DARK_OPEN_BRIGHT_LOCKED, external="secret.bin")
    (ev.dir / "secret.bin").write_bytes(b"\0" * 20)
    with pytest.raises(ValueError, match="external data"):
        ev.C.load_onnx(ev.dir / "m.onnx")


@pytest.mark.parametrize("name", ["x/../../gate", "..", "../gate", "a\\b", "a:b", "", "NUL", "con.x", "a.", "a b", "-x", "a" * 65, "a\n"])
def test_run_name_cannot_leave_its_folder(name):
    assert S.run_name("t5_phone-lpft.2") == "t5_phone-lpft.2"
    with pytest.raises(S.UnsafeData):
        S.run_name(name)


def test_every_script_checks_its_name():
    for p in (*TRAIN.glob("*.py"), *(TRAIN.parent / "eval").glob("*.py")):
        line = [x for x in p.read_text(encoding="utf-8").splitlines() if '"--name", required' in x or '"--name", type' in x]
        assert all("run_name" in x for x in line), p.name


def test_reports_do_not_contain_the_local_folder(ev, monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    assert S.public_path(repo / "models" / "m.onnx", repo) == S.public_path("models/m.onnx", repo) == "models/m.onnx"
    for outside in (tmp_path / "m.onnx", "../m.onnx"):
        assert S.public_path(outside, repo) == "m.onnx"
    _crops(ev, (1, 10, "OPEN"))
    m = _model(tmp_path / "m.onnx", *DARK_OPEN_BRIGHT_LOCKED)
    monkeypatch.setattr(ev.C, "REPO", repo)
    monkeypatch.setattr(ev.C, "safe_data_path", lambda t, roots, base: S.safe_data_path(t, roots, base=tmp_path))
    _run(ev, monkeypatch, m)
    assert json.loads((tmp_path / "reports" / "restraint_t.json").read_text())["model"] == "m.onnx"


def test_trainers_never_open_test_pictures():
    for name in ("train_restraint.py", "train_phone.py"):
        text = (TRAIN / name).read_text(encoding="utf-8")
        assert text.count("load_real(") == 1 and 'splits=("train", "val")' in text and 'real["test"]' not in text
    build = (TRAIN / "build_models.py").read_text(encoding="utf-8")
    assert 'splits=("val",)' in build
    assert build.count('"--write-gate"') == build.count('"--split", "test", "--write-gate"') == 1  # the gate needs it said


def test_checkpoint_is_read_once_hashed_and_never_fully_unpickled(common, tmp_path):
    assert os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] == "1" and "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" not in os.environ
    p = tmp_path / "best.pt"
    p.write_bytes(b"ckpt")
    want = {"bytes": b"ckpt", "map_location": "cpu", "weights_only": True}
    assert common.load_ckpt(p) == common.load_ckpt(p, _sha(b"ckpt")) == common.load_init(p, _sha(b"ckpt")) == want
    with pytest.raises(SystemExit, match="refused"):
        common.load_ckpt(p, _sha(b"other"))
    with pytest.raises(SystemExit, match="--init-sha256"):
        common.load_init(p)  # outside data/runs
    inside = tmp_path / "data" / "runs" / "r1" / "best.pt"
    inside.parent.mkdir(parents=True)
    inside.write_bytes(b"ckpt")
    assert common.load_init(inside) == want
    assert common.load_init_hashed(inside) == common.load_init_hashed(p, _sha(b"ckpt").upper()) == (want, _sha(b"ckpt"))


def test_no_training_script_calls_torch_load_directly():
    calls = {p.name: p.read_text(encoding="utf-8").count("torch.load(") for p in TRAIN.glob("*.py")}
    assert {k for k, n in calls.items() if n} == {"common.py"} and calls["common.py"] == 1
