"""Zipping our own images for Cam (training/data/zip_images.py). Fake images and manifests in a temporary folder only."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "training" / "data"


@pytest.fixture
def zi(monkeypatch):
    monkeypatch.syspath_prepend(str(DATA))
    monkeypatch.delitem(sys.modules, "zip_images", raising=False)
    yield importlib.import_module("zip_images")
    sys.modules.pop("zip_images", None)


@pytest.fixture
def src(tmp_path):
    return tmp_path / "ryan"


def image(root, rel):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(os.urandom(64))
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rec(root, task, rel, *, source="own_footage", make=True, **extra):
    sha = image(root, rel) if make else "0" * 64
    return {"id": Path(rel).stem, "path": rel, "task": task, "source": source, "sha256": sha, **extra}


def write(root, sets):
    for task, recs in sets.items():
        (root / f"{task}_manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def seat_crops(root, n=3, excluded=()):
    """n seat crops, each listed in both the restraint and the belt manifest, as import_footage.py does."""
    bar, belt = [], []
    for i in range(n):
        r = rec(root, "restraint", f"data/train/restraint/own/mock_2027-01-05/own_{i}.png", label="OPEN")
        if i in excluded:
            r["excluded"] = "child_subject"
        bar.append(r)
        belt.append({**r, "task": "belt", "label": "UNBUCKLED"})
    return {"restraint": bar, "belt": belt}


def zip_it(zi, root, capsys, out="data/handoff/own.zip"):
    code = zi.main(["--manifest-dir", str(root), "--root", str(root), "--out", out])
    io = capsys.readouterr()
    return code, io.out, io.err


def test_zip_unzip_into_an_empty_folder_finds_every_image(zi, src, tmp_path, capsys):
    sets = seat_crops(src, 3)
    sets["phone"] = [
        rec(src, "phone", f"data/train/phone/own/mock_2027-01-05/w{i}.png", label="phone") for i in range(2)
    ]
    write(src, sets)
    code, out, _ = zip_it(zi, src, capsys)
    assert code == 0 and "5 images in" in out and "restraint 3, belt 3, phone 2" in out

    cam = tmp_path / "cam"
    cam.mkdir()
    with zipfile.ZipFile(src / "data/handoff/own.zip") as z:
        z.extractall(cam)
    for recs in sets.values():
        for r in recs:
            assert (cam / r["path"]).read_bytes() == (src / r["path"]).read_bytes()
    found = sorted(p.relative_to(cam).as_posix() for p in cam.rglob("*") if p.is_file())
    assert found == sorted({r["path"] for recs in sets.values() for r in recs})  # nothing else in the zip


def test_a_picture_in_two_manifests_goes_in_once(zi, src, capsys):
    write(src, seat_crops(src, 4))
    assert zip_it(zi, src, capsys)[0] == 0
    with zipfile.ZipFile(src / "data/handoff/own.zip") as z:
        names = z.namelist()
    assert len(names) == len(set(names)) == 4


def test_only_our_own_footage(zi, src, capsys):
    sets = seat_crops(src, 2)
    sets["restraint"].append(
        rec(src, "restraint", "data/train/restraint/commons/web.jpg", source="wikimedia_commons")
    )
    sets["phone"] = [
        rec(src, "phone", "data/train/phone/oi/x.jpg", source="open_images", make=False)
    ]  # not on disk
    write(src, sets)
    code, out, _ = zip_it(zi, src, capsys)
    assert code == 0 and "2 images in" in out
    with zipfile.ZipFile(src / "data/handoff/own.zip") as z:
        assert all("/own/" in n for n in z.namelist())


def test_an_excluded_picture_is_never_included(zi, src, capsys):
    sets = seat_crops(src, 3, excluded={1})
    write(src, sets)
    code, out, _ = zip_it(zi, src, capsys)
    assert code == 0 and "2 images in" in out and "1 excluded pictures left out" in out
    with zipfile.ZipFile(src / "data/handoff/own.zip") as z:
        assert sets["restraint"][1]["path"] not in z.namelist()


@pytest.mark.parametrize("where", ["restraint", "belt"])
def test_stops_when_a_picture_is_excluded_in_one_list_only(zi, src, capsys, where):
    sets = seat_crops(src, 3)
    sets[where][1]["excluded"] = "child_subject"
    write(src, sets)
    code, _, err = zip_it(zi, src, capsys)
    assert code == 1 and "bar or the belt list only" in err and sets[where][1]["path"] in err and "press x" in err
    assert not (src / "data/handoff").exists()


def test_the_phone_picture_of_an_excluded_seat_is_left_out(zi, src, capsys):
    sets = seat_crops(src, 2, excluded={1})
    sets["phone"] = [rec(src, "phone", f"data/train/phone/own/mock_2027-01-05/own_{i}_wrist.png", label="phone",
                         seat_crop_id=f"own_{i}") for i in range(2)]  # fmt: skip
    write(src, sets)
    code, out, _ = zip_it(zi, src, capsys)
    assert code == 0 and "2 excluded pictures left out" in out
    assert "1 phone pictures left out, because their seat picture is excluded" in out and "own_1_wrist" in out
    with zipfile.ZipFile(src / "data/handoff/own.zip") as z:
        assert sorted(Path(n).name for n in z.namelist()) == ["own_0.png", "own_0_wrist.png"]


def test_a_missing_excluded_picture_does_not_block(zi, src, capsys):
    sets = seat_crops(src, 3, excluded={0})
    write(src, sets)
    (src / sets["restraint"][0]["path"]).unlink()
    assert zip_it(zi, src, capsys)[0] == 0


def test_refuses_if_an_image_is_missing_and_writes_nothing(zi, src, capsys):
    sets = seat_crops(src, 3)
    write(src, sets)
    gone = sets["belt"][2]["path"]
    (src / gone).unlink()
    code, _, err = zip_it(zi, src, capsys)
    assert code == 1 and "REFUSED" in err and "1 images are listed but missing" in err and gone in err
    assert not (src / "data/handoff").exists()


def test_refuses_a_changed_image(zi, src, capsys):
    sets = seat_crops(src, 2)
    write(src, sets)
    (src / sets["restraint"][0]["path"]).write_bytes(b"something else")
    code, _, err = zip_it(zi, src, capsys)
    assert code == 1 and "do not match their sha256" in err


@pytest.mark.parametrize(
    "bad", ["../secret.png", "/etc/passwd", "data/train/../../x.png", "backend/app/x.png", None]
)
def test_refuses_a_path_outside_data_train(zi, src, capsys, bad):
    sets = seat_crops(src, 1)
    sets["phone"] = [{"id": "bad", "path": bad, "task": "phone", "source": "own_footage"}]
    write(src, sets)
    code, _, err = zip_it(zi, src, capsys)
    assert code == 1 and "is not under data/train/" in err


def test_refuses_when_there_is_nothing_to_zip(zi, src, capsys):
    src.mkdir()
    write(
        src,
        {
            "restraint": [
                rec(src, "restraint", "data/train/restraint/commons/a.jpg", source="wikimedia_commons")
            ]
        },
    )
    code, _, err = zip_it(zi, src, capsys)
    assert code == 1 and "no own-footage images" in err


def test_missing_belt_manifest_is_fine_and_broken_one_refused(zi, src, capsys):
    sets = seat_crops(src, 2)
    del sets["belt"]
    write(src, sets)
    code, out, _ = zip_it(zi, src, capsys)
    assert code == 0 and "belt_manifest.jsonl not found" in out
    (src / "phone_manifest.jsonl").write_text("{broken\n")
    code, _, err = zip_it(zi, src, capsys)
    assert code == 1 and "phone_manifest.jsonl line 1 is not valid JSON" in err


def test_refuses_a_zip_that_git_could_commit(zi, src, capsys):
    write(src, seat_crops(src, 2))
    subprocess.run(["git", "init", "-q", str(src)], check=True)
    (src / ".gitignore").write_text("data/\n")
    code, _, err = zip_it(zi, src, capsys, out="own.zip")  # project root: not ignored
    assert code == 1 and "could be committed" in err and not (src / "own.zip").exists()
    assert zip_it(zi, src, capsys, out="data/handoff/own.zip")[0] == 0  # ignored folder


def test_zip_outside_the_project_is_allowed(zi, src, tmp_path, capsys):
    write(src, seat_crops(src, 2))
    assert zip_it(zi, src, capsys, out=str(tmp_path / "drive" / "own.zip"))[0] == 0
    assert (tmp_path / "drive" / "own.zip").is_file()


def test_manifests_are_never_changed(zi, src, capsys):
    write(src, seat_crops(src, 3, excluded={1}))
    before = {p: p.read_bytes() for p in src.glob("*_manifest.jsonl")}
    zip_it(zi, src, capsys)
    assert before == {p: p.read_bytes() for p in src.glob("*_manifest.jsonl")}


def test_the_default_zip_location_is_git_ignored_in_this_repo(zi):
    r = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", str(REPO / zi.DEFAULT_OUT)])
    assert r.returncode == 0
