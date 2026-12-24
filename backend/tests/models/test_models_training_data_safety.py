"""training/train/safe_io.py and the loaders in common.py: a manifest line or a checkpoint is data, and must not
make training read elsewhere on the disk, use a swapped picture, or run code. torch is replaced by a small stub,
because the backend environment has none; all files here are made up."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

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


def _rec(tmp_path, name, split, write=True, **kw):
    if write:
        (tmp_path / "data" / "train" / name).write_bytes(JPG)
    r = {"id": name, "path": f"data/train/{name}", "label": "OPEN", "label_source": "human", "split": split,
         "group_id": name, "sha256": _sha(JPG), **kw}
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
    assert stats == {"train": {"listed": 1, "found": 1, "missing": 0}, "val": {"listed": 2, "found": 1, "missing": 1}}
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


def test_missing_hash_is_only_allowed_in_train(common, tmp_path):
    _manifest(tmp_path, _rec(tmp_path, "a.jpg", "train", sha256=None))
    assert len(common.load_real("restraint")["train"]) == 1
    for split in ("val", "test"):
        _manifest(tmp_path, _rec(tmp_path, "a.jpg", split, sha256=None))
        with pytest.raises(SystemExit, match="no sha256"):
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
    row = {"path": "images/0.jpg", "idx": 7, "class": 1}
    (d / "labels.jsonl").write_text(json.dumps(row))
    tr, va = common.load_synth([d])
    assert [(Path(s.path), s.y) for s in tr] == [((d / "images" / "0.jpg").resolve(), 1)] and va == []
    (d / "labels.jsonl").write_text(json.dumps({**row, "path": "../secret.jpg"}))
    with pytest.raises(SystemExit, match="refusing"):
        common.load_synth([d])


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


def test_no_training_script_calls_torch_load_directly():
    calls = {p.name: p.read_text(encoding="utf-8").count("torch.load(") for p in TRAIN.glob("*.py")}
    assert {k for k, n in calls.items() if n} == {"common.py"} and calls["common.py"] == 1
