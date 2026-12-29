"""Zipping our own images for Cam (training/data/zip_images.py). Fake images and manifests in a temporary folder only."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import types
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
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + os.urandom(64))  # Cam's loader looks at the first bytes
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


# ------------------------------------------------------------------ point 3: the old zip after a refusal

OLD = "The OLD zip is still there: "


def test_a_refusal_says_that_the_old_zip_is_still_there(zi, src, capsys):
    """Undo the only day and zip again: the old zip still holds every picture that was taken out."""
    write(src, seat_crops(src, 2))
    code, _, err = zip_it(zi, src, capsys)
    assert code == 0 and OLD not in err
    old = src / "data/handoff/own.zip"
    before = old.read_bytes()
    write(src, {"restraint": [], "belt": []})  # as after undo_import.py
    code, _, err = zip_it(zi, src, capsys)
    assert code == 1 and "no own-footage images" in err
    assert OLD + str(old) in err and "Delete it" in err and "private drive" in err
    assert old.read_bytes() == before  # a person deletes it, never this program


def test_a_refusal_also_names_an_old_zip_in_the_usual_place(zi, src, tmp_path, capsys):
    write(src, seat_crops(src, 2))
    assert zip_it(zi, src, capsys, out=str(zi.DEFAULT_OUT))[0] == 0
    write(src, {"restraint": [], "belt": []})
    _, _, err = zip_it(zi, src, capsys, out=str(tmp_path / "drive" / "new.zip"))
    assert OLD + str(src / zi.DEFAULT_OUT) in err


def test_a_refusal_without_an_old_zip_does_not_speak_of_one(zi, src, capsys):
    src.mkdir()
    write(src, {"restraint": [], "belt": []})
    code, _, err = zip_it(zi, src, capsys)
    assert code == 1 and "OLD zip" not in err


def test_a_disk_error_is_a_refusal_too(zi, src, capsys, monkeypatch):
    write(src, seat_crops(src, 2))
    assert zip_it(zi, src, capsys)[0] == 0

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(zi.zipfile, "ZipFile", full)
    code, _, err = zip_it(zi, src, capsys)
    assert code == 1 and "No space left" in err and OLD in err


# ------------------------------------------------------------------ point 12: where the zip belongs


def test_the_last_lines_say_where_the_zip_itself_belongs(zi, src, capsys):
    write(src, seat_crops(src, 2))
    out = zip_it(zi, src, capsys)[1]
    assert "keeps the zip itself in data/handoff/ or outside the project" in out
    assert "Only the pictures are extracted into the project folder" in out


# ------------------------------------------------------------------ point 13: git must really have answered


def broken_config(repo):
    (repo / ".git" / "config").write_text("[broken\n")


def broken_head(repo):  # git then says "not a git repository (or any of the parent directories)"
    (repo / ".git" / "HEAD").write_text("nonsense\n")


def lost_worktree(repo):  # and here "not a git repository: <folder>"
    for f in sorted((repo / ".git").rglob("*"), reverse=True):
        f.rmdir() if f.is_dir() else f.unlink()
    (repo / ".git").rmdir()
    (repo / ".git").write_text(f"gitdir: {repo / 'gone'}\n")


@pytest.mark.parametrize("damage", [broken_config, broken_head, lost_worktree])
def test_refuses_inside_a_work_tree_in_which_git_fails(zi, src, capsys, damage):
    write(src, seat_crops(src, 2))
    subprocess.run(["git", "init", "-q", str(src)], check=True)
    (src / ".gitignore").write_text("data/\n")
    damage(src)
    code, _, err = zip_it(zi, src, capsys)
    assert code == 1 and "could be committed" in err and not (src / "data/handoff").exists()


def test_refuses_when_git_cannot_be_started(zi, src, capsys, monkeypatch):
    write(src, seat_crops(src, 2))

    def no_git(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(zi.subprocess, "run", no_git)
    code, _, err = zip_it(zi, src, capsys)
    assert code == 1 and "could be committed" in err


def test_asks_the_repository_the_zip_goes_to_not_only_the_project(zi, src, tmp_path, capsys):
    write(src, seat_crops(src, 2))
    other = tmp_path / "other"
    subprocess.run(["git", "init", "-q", str(other)], check=True)
    code, _, err = zip_it(zi, src, capsys, out=str(other / "new" / "folder" / "own.zip"))
    assert code == 1 and "could be committed" in err and not (other / "new").exists()
    (other / ".gitignore").write_text("*.zip\n")
    assert zip_it(zi, src, capsys, out=str(other / "new" / "folder" / "own.zip"))[0] == 0


# ------------------------------------------------------------------ point 14: what Cam must delete


def test_prints_every_excluded_path_as_a_delete_list_for_cam(zi, src, capsys):
    sets = seat_crops(src, 30, excluded=set(range(1, 30)))  # more than SHOW: a delete list is never cut short
    sets["phone"] = [rec(src, "phone", "data/train/phone/own/mock_2027-01-05/own_1_wrist.png", label="phone",
                         seat_crop_id="own_1")]  # fmt: skip
    write(src, sets)
    code, out, _ = zip_it(zi, src, capsys)
    listed = out.split("DELETE LIST FOR CAM", 1)[1].split("\n\n", 1)[0].splitlines()
    want = [r["path"] for r in sets["restraint"][1:]] + [sets["phone"][0]["path"]]
    assert code == 0 and sorted(x.strip() for x in listed if x.startswith("  data/")) == sorted(want)
    assert "older zip" in out and "undone" in out  # an undone import is in no list, so not in this one either


def test_the_delete_list_is_printed_when_nothing_is_left_to_zip(zi, src, capsys):
    sets = seat_crops(src, 1, excluded={0})
    write(src, sets)
    code, _, err = zip_it(zi, src, capsys)
    assert code == 1 and "DELETE LIST FOR CAM" in err and sets["belt"][0]["path"] in err


def test_the_delete_list_never_names_a_file_outside_our_pictures(zi, src, capsys):
    sets = seat_crops(src, 2, excluded={1})
    sets["phone"] = [{"id": "bad", "path": "../../secret.png", "source": "own_footage", "excluded": "x"}]
    write(src, sets)
    code, out, _ = zip_it(zi, src, capsys)
    assert code == 0 and "secret.png" not in out


def test_no_delete_list_without_excluded_pictures(zi, src, capsys):
    write(src, seat_crops(src, 2))
    assert "DELETE LIST" not in zip_it(zi, src, capsys)[1]


# ------------------------------------------------------------------ point 15: the number Cam compares


@pytest.fixture
def cams_common(monkeypatch, src):
    """Cam's training/train/common.py itself, with a stub for torch (the backend environment has none)."""
    torch, nn, tv = (types.ModuleType(n) for n in ("torch", "torch.nn", "torchvision"))
    nn.Module, torch.nn = object, nn
    torch.set_num_threads = lambda n: None
    torch.no_grad = lambda: lambda f: f
    torch.utils = types.SimpleNamespace(data=types.SimpleNamespace(Dataset=object))
    for m in (torch, nn, tv):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "0")
    spec = importlib.util.spec_from_file_location("cams_common", REPO / "training" / "train" / "common.py")
    c = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "cams_common", c)
    spec.loader.exec_module(c)
    monkeypatch.setattr(c, "REPO", src)
    monkeypatch.setattr(c, "DATA_TRAIN", src / "data" / "train")
    monkeypatch.setattr(c, "MANIFESTS", src)
    return c


def test_the_records_per_task_and_split_are_the_numbers_of_cams_check(zi, src, capsys, cams_common):
    def many(task, folder, rows):
        return [rec(src, task, f"data/train/{folder}/own/m/{task}{i}.png", label=lab, label_source=by, split=split,
                    group_id=f"own:m:{split}", **extra) for i, (lab, by, split, extra) in enumerate(rows)]  # fmt: skip

    human = "human"
    sets = {
        "restraint": many("restraint", "restraint", [
            ("OPEN", human, "train", {}), ("PARTIAL", human, "train", {}), ("LOCKED", "ai_assisted", "val", {}),
            ("OPEN", "staged", "train", {}), ("unsure", human, "train", {}), (None, None, "val", {}),
            ("OPEN", human, "test", {}), ("OPEN", human, "test", {"excluded": "human_excluded"})]),
        "phone": many("phone", "phone", [("phone", human, "train", {}), ("no_phone", human, "val", {}),
                                         ("", None, "val", {})]),
    }  # fmt: skip
    write(src, sets)
    code, out, _ = zip_it(zi, src, capsys)
    assert code == 0
    want = {}
    for task in ("restraint", "phone"):
        stats = {}
        cams_common.load_real(task, stats=stats)
        want[task] = {s: stats[s]["listed"] for s in ("train", "val", "test")}
        n = want[task]
        assert f"  {task}: listed={sum(n.values())} (train={n['train']} val={n['val']} test={n['test']})" in out
        assert all(stats[s]["missing"] == 0 for s in n)
    assert want == {"restraint": {"train": 2, "val": 1, "test": 1}, "phone": {"train": 1, "val": 1, "test": 0}}
    assert "public pictures" in out  # Cam's own total still includes them (Cam's task 14, point 3)


def test_says_when_cam_will_miss_a_listed_picture(zi, src, capsys):
    """The seat picture is excluded, its phone picture is not: the zip leaves it out, Cam's check still expects it."""
    sets = seat_crops(src, 2, excluded={1})
    sets["phone"] = [rec(src, "phone", f"data/train/phone/own/m/own_{i}_wrist.png", label="phone", label_source="human",
                         split="train", seat_crop_id=f"own_{i}") for i in range(2)]  # fmt: skip
    write(src, sets)
    out = zip_it(zi, src, capsys)[1]
    assert "  phone: listed=2 (train=2 val=0 test=0), but 1 of them not in this zip" in out
