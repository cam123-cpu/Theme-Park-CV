"""Weaknesses pen testers found in the synthetic renderers: labels and pictures that stop matching, photos from
test clips, silently ignored settings, and BUCKLED without a readable latch. All pictures here are drawn."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import stat
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SYNTH = Path(__file__).resolve().parents[3] / "training" / "synth"


def _load(name: str):
    sys.path.insert(0, str(SYNTH))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(SYNTH))


@pytest.fixture(scope="module")
def B():
    return _load("belt_synth")


@pytest.fixture(scope="module")
def R():
    return _load("restraint_synth")


@pytest.fixture(params=["belt_synth", "restraint_synth"])
def renderer(request):
    return _load(request.param)


def jpg(side: int = 80, seed: int = 0) -> bytes:
    return cv2.imencode(".jpg", np.random.default_rng(seed).integers(0, 255, (side, side, 3), np.uint8))[1].tobytes()


def patch_folder(folder: Path, clips: tuple[str, ...] = ("training_clip",), listed: bool = True) -> Path:
    folder.mkdir(parents=True)
    rows = []
    for i, clip in enumerate(clips):
        name = f"{clip}_{i:04d}.jpg"
        (folder / name).write_bytes(jpg(seed=i))
        rows.append({"name": name, "clip": clip, "sha256": hashlib.sha256(jpg(seed=i)).hexdigest()})
    if listed:
        (folder / "patches.json").write_text(json.dumps({"patches": rows}), encoding="utf-8")
    return folder


# --------------------------------------------------------------------------- pictures and labels stay together


def test_an_image_that_cannot_be_written_stops_the_run_without_labels(renderer, tmp_path, monkeypatch):
    img = np.zeros((160, 160, 3), np.uint8)
    monkeypatch.setattr(renderer, "render", lambda seed, i, cond: (img, {"seed": seed, "idx": i, "label": renderer.CLASSES[0]}))
    monkeypatch.setattr(cv2, "imwrite", lambda *a, **k: False)
    monkeypatch.setattr(cv2, "imencode", lambda *a, **k: (False, None))
    with pytest.raises(ValueError, match="encode"):
        renderer.generate(2, 1, tmp_path / "o", workers=1)
    assert not (tmp_path / "o" / "labels.jsonl").exists()


def test_read_only_old_pictures_never_get_new_labels(renderer, tmp_path):
    out = tmp_path / "o"
    renderer.generate(3, 1, out, workers=1)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    for p in out.glob("*.jpg"):
        os.chmod(p, stat.S_IREAD)
    try:
        with pytest.raises(ValueError, match="not empty"):
            renderer.generate(3, 1, out, {"dark": 5.0}, workers=1)
        assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    finally:
        for p in out.glob("*.jpg"):
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)


def test_folder_names_with_other_alphabets_work(renderer, tmp_path):
    out = tmp_path / "né中"
    recs = renderer.generate(2, 1, out, workers=1)
    assert len(list(out.glob("*.jpg"))) == 2
    for r in recs:
        assert hashlib.sha256((out / r["path"]).read_bytes()).hexdigest() == r["sha256"]
    renderer.contact_sheet(out, out / "sheet.png")
    assert (out / "sheet.png").stat().st_size > 0


def test_saved_bytes_are_the_same_as_cv2_imwrite(B, tmp_path):
    img = B.render(1, 0, {})[0]
    B.IO.write_new_image(tmp_path / "a.jpg", img)
    cv2.imwrite(str(tmp_path / "b.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert (tmp_path / "a.jpg").read_bytes() == (tmp_path / "b.jpg").read_bytes()


def test_interrupted_run_leaves_no_labels_and_its_folder_is_not_reused(renderer, tmp_path, monkeypatch):
    real, calls = renderer.render, []

    def stop_at_three(*a):
        calls.append(a)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*a)

    monkeypatch.setattr(renderer, "render", stop_at_three)
    with pytest.raises(KeyboardInterrupt):
        renderer.generate(6, 1, tmp_path / "o", workers=1)
    monkeypatch.setattr(renderer, "render", real)
    assert not (tmp_path / "o" / "labels.jsonl").exists()
    with pytest.raises(ValueError, match="interrupted"):
        renderer.generate(6, 1, tmp_path / "o", workers=1)


def test_second_run_into_the_same_folder_is_refused_while_the_first_is_writing(renderer, tmp_path, monkeypatch):
    real, refused = renderer.render, []

    def with_rival(*a):
        if not refused:
            refused.append(True)
            with pytest.raises(ValueError, match="another run"):
                renderer.generate(1, 9, tmp_path / "o", workers=1)
        return real(*a)

    monkeypatch.setattr(renderer, "render", with_rival)
    assert len(renderer.generate(2, 1, tmp_path / "o", workers=1)) == 2
    assert len(list((tmp_path / "o").glob("*.jpg"))) == 2


@pytest.mark.parametrize("n", [0, -3])
def test_n_below_one_is_refused_and_touches_nothing(renderer, tmp_path, n):
    with pytest.raises(ValueError):
        renderer.generate(n, 1, tmp_path / "o", workers=1)
    assert not (tmp_path / "o").exists()


def test_command_line_has_no_default_output_folder(renderer, monkeypatch):
    monkeypatch.setattr(renderer, "generate", lambda *a, **k: pytest.fail("ran without --out"))
    monkeypatch.setattr(sys, "argv", ["x"])
    with pytest.raises(SystemExit):
        renderer.main()


def test_contact_sheet_reads_only_the_recorded_pictures(renderer, tmp_path):
    out = tmp_path / "o"
    recs = renderer.generate(1, 1, out, workers=1)
    (tmp_path / "secret.png").write_bytes(cv2.imencode(".png", np.zeros((9, 9, 3), np.uint8))[1].tobytes())
    for path in ("../secret.png", "..\\secret.png", str(tmp_path / "secret.png")):
        (out / "labels.jsonl").write_text(json.dumps({**recs[0], "path": path, "sha256": None}), encoding="utf-8")
        with pytest.raises(ValueError, match="plain file name"):
            renderer.contact_sheet(out, tmp_path / "s.png")
    (out / "labels.jsonl").write_text(json.dumps(recs[0]), encoding="utf-8")
    (out / recs[0]["path"]).write_bytes(jpg())
    with pytest.raises(ValueError, match="sha256"):
        renderer.contact_sheet(out, tmp_path / "s.png")


# --------------------------------------------------------------------------- conditions


@pytest.mark.parametrize(
    "cond",
    [{"ocluded": 50}, {"dark": math.nan}, {"real_bg": math.nan}, {"blur": math.inf}, {"dark": -1}, {"dark": "2"}, {"dark": True},
     {"real_texture": 1.5}, {"bg_dir": "no/such/folder"}, {"allow_eval_bg": 1}, []],
)  # fmt: skip
def test_unusable_conditions_are_refused_before_the_folder_is_touched(renderer, tmp_path, cond):
    with pytest.raises(ValueError):
        renderer.generate(1, 1, tmp_path / "o", cond, workers=1)
    assert not (tmp_path / "o").exists()
    if isinstance(cond, dict):
        with pytest.raises(ValueError):
            renderer.render(1, 0, cond)


def test_belt_sets_refuse_real_lap_bar_crops_as_background(B, tmp_path):
    with pytest.raises(ValueError, match="real_crop_bg"):
        B.generate(1, 1, tmp_path / "o", {"real_crop_bg": 1.0}, workers=1)


# --------------------------------------------------------------------------- photos


def test_images_do_not_depend_on_the_background_folder_when_photos_are_off(renderer, tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    runs = []
    for folder in (empty, patch_folder(tmp_path / "one"), tmp_path / "missing"):
        monkeypatch.setattr(sys.modules["restraint_synth"], "BG_DIR", folder)
        runs.append([(a.tobytes(), m) for a, m in (renderer.render(1, i, {}) for i in range(8))])
    assert runs[0] == runs[1] == runs[2]
    assert all(m["bg"] == "procedural" and m["photo_content"] is False for _, m in runs[0])


@pytest.mark.parametrize("key", ["real_bg", "real_texture"])
def test_missing_photos_stop_the_run(renderer, tmp_path, monkeypatch, key):
    (tmp_path / "bg").mkdir()
    monkeypatch.setattr(sys.modules["restraint_synth"], "BG_DIR", tmp_path / "bg")
    with pytest.raises(ValueError):
        renderer.generate(1, 1, tmp_path / "o", {key: 1.0}, workers=1)
    assert not (tmp_path / "o").exists()


def test_every_photo_used_is_recorded(renderer, tmp_path):
    bg = str(patch_folder(tmp_path / "bg", ("clip_a", "clip_b")))
    names = {p.name for p in Path(bg).glob("*.jpg")}
    tex = renderer.generate(3, 1, tmp_path / "t", {"real_texture": 1.0, "bg_dir": bg}, workers=1)
    assert all(m["photo_content"] and set(m["texture_sources"]) <= names for m in tex)
    back = [renderer.render(1, i, {"real_bg": 1e6, "bg_dir": bg})[1] for i in range(3)]
    assert all(m["bg"] == "real" and m["bg_source"] in names and m["photo_content"] for m in back)
    info = json.loads((tmp_path / "t" / "meta.json").read_text(encoding="utf-8"))["background_photos"]
    assert info["patches"] == 2 and len(info["sha256"]) == 64 and info["eval_clips_allowed"] is False
    assert renderer.render(1, 0, {})[1]["photo_content"] is False  # the texture setting does not stick


def test_photos_from_clips_we_test_on_are_refused(R, tmp_path):
    clips = R.IO.eval_clips()
    assert {"cc_gatekeeper_dispatch", "cc_i305_station", "cc_ttd_prestage", "cc_bleachers_rows",
            "cc_sf_cablecar_boarding", "cc_subway_phones"} <= clips  # fmt: skip
    bg = patch_folder(tmp_path / "bg", ("training_clip", "cc_i305_station"))
    with pytest.raises(ValueError, match="cc_i305_station"):
        R.generate(1, 1, tmp_path / "o", {"real_bg": 1.0, "bg_dir": str(bg)}, workers=1)
    assert len(R.IO.load_patches(bg, allow_eval=True)[0]) == 2  # only on explicit request


def test_photo_folder_without_a_list_or_with_changed_files_is_refused(R, tmp_path):
    with pytest.raises(ValueError, match="patches.json"):
        R.IO.load_patches(patch_folder(tmp_path / "a", listed=False))
    changed = patch_folder(tmp_path / "b")
    next(changed.glob("*.jpg")).write_bytes(jpg(seed=99))
    with pytest.raises(ValueError, match="sha256"):
        R.IO.load_patches(changed)
    extra = patch_folder(tmp_path / "c")
    (extra / "left_over_0000.jpg").write_bytes(jpg())
    assert [n for n, _ in R.IO.load_patches(extra)[0]] == ["training_clip_0000.jpg"]


def test_no_manifests_means_no_photos(R, tmp_path, monkeypatch):
    monkeypatch.setattr(R.IO, "MANIFESTS", tmp_path)
    with pytest.raises(ValueError, match="manifests"):
        R.IO.load_patches(patch_folder(tmp_path / "bg"))


def test_huge_background_picture_is_refused_before_decoding(R, tmp_path, monkeypatch):
    bg = patch_folder(tmp_path / "bg", listed=False)
    (bg / "big_0000.jpg").write_bytes(cv2.imencode(".jpg", np.zeros((3000, 3000, 3), np.uint8))[1].tobytes())
    decoded = []
    real = cv2.imdecode
    monkeypatch.setattr(cv2, "imdecode", lambda b, f: decoded.append(b.size) or real(b, f))
    with pytest.raises(ValueError, match="3000x3000"):
        R.IO.load_patches(bg, allow_eval=True)
    assert not decoded
    (bg / "big_0000.jpg").write_bytes(b"GIF89a" + bytes(50))
    with pytest.raises(ValueError, match="JPEG"):
        R.IO.load_patches(bg, allow_eval=True)


@pytest.mark.parametrize("path", ["../secret.png", "data/train/../../secret.png", "data/clips/a.jpg", "C:/x.png"])
def test_manifest_background_outside_the_training_data_is_refused(R, tmp_path, monkeypatch, path):
    man = tmp_path / "training" / "data"
    man.mkdir(parents=True)
    rec = {"path": path, "split": "train", "label": "no_restraint_visible", "sha256": "0" * 64}
    (man / "restraint_manifest.jsonl").write_text(json.dumps(rec), encoding="utf-8")
    monkeypatch.setattr(R, "REPO", tmp_path)
    monkeypatch.setattr(R, "_REALBG_CACHE", None)
    with pytest.raises(ValueError):
        R.generate(1, 1, tmp_path / "o", {"real_crop_bg": 1.0}, workers=1)


@pytest.mark.parametrize("value", ["", None, False, "no consent"])
def test_an_excluded_picture_is_never_a_background_and_the_list_is_read_as_the_trainers_read_it(R, tmp_path, monkeypatch, value):
    man = tmp_path / "training" / "data"
    man.mkdir(parents=True)
    keep = {"path": "data/train/a.jpg", "split": "train", "label": "no_restraint_visible", "sha256": "0" * 64, "author": "A\u2028B"}
    clip = {"path": "data/train/c.jpg", "split": "test", "label": "OPEN", "group_id": "clip:day9", "author": "A\x85B"}
    recs = [keep, {**keep, "path": "data/train/b.jpg", "excluded": value}, clip]
    (man / "restraint_manifest.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    monkeypatch.setattr(R, "REPO", tmp_path)
    monkeypatch.setattr(R, "_REALBG_CACHE", None)
    assert R._real_train_negatives() == [("data/train/a.jpg", "0" * 64)]
    monkeypatch.setattr(R.IO, "MANIFESTS", man)
    assert R.IO.eval_clips() == {"day9"}


def test_manifest_background_must_be_the_recorded_picture(R, tmp_path, monkeypatch):
    (tmp_path / "data" / "train").mkdir(parents=True)
    (tmp_path / "data" / "train" / "a.jpg").write_bytes(jpg())
    monkeypatch.setattr(R, "REPO", tmp_path)
    cond = {**R.DEFAULT_COND, "real_crop_bg": 1.0}
    monkeypatch.setattr(R, "_REALBG_CACHE", [("data/train/a.jpg", hashlib.sha256(jpg()).hexdigest())])
    meta: dict = {}
    R.background(np.random.default_rng(0), cond, meta)
    assert meta == {"bg": "real_train_negative", "bg_source": "data/train/a.jpg"}
    monkeypatch.setattr(R, "_REALBG_CACHE", [("data/train/a.jpg", "0" * 64)])
    with pytest.raises(ValueError, match="sha256"):
        R.background(np.random.default_rng(0), cond, {})


def test_background_patches_skip_test_clips_and_never_mix_two_passes(tmp_path, monkeypatch):
    P = _load("bg_patches")
    clips = tmp_path / "sample_data"
    clips.mkdir()
    for name in ("cc_i305_station", "training_clip"):
        vw = cv2.VideoWriter(str(clips / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5, (320, 240))
        for i in range(5):
            vw.write(np.random.default_rng(i).integers(0, 255, (240, 320, 3), np.uint8))
        vw.release()

    class NoPeople:
        def __init__(self, *a, **k): ...

        def detect(self, frame):
            return []

    monkeypatch.setattr(P, "REPO", tmp_path)
    monkeypatch.setattr(P, "YoloxOnnxDetector", NoPeople)
    out = tmp_path / "bg"
    P.main(["--out", str(out), "--per-clip", "8", "--frames", "3"])
    names = {p.name for p in out.glob("*.jpg")}
    assert names and all(n.startswith("training_clip") for n in names)
    assert {n for n, _ in P.IO.load_patches(out)[0]} == names
    with pytest.raises(ValueError, match="not empty"):
        P.main(["--out", str(out), "--per-clip", "2", "--frames", "3"])
    assert {p.name for p in out.glob("*.jpg")} == names


# --------------------------------------------------------------------------- the latch, and near misses

VIS = {"belt": 1.0, "buckle": 1.0, "latch": 1.0, "tongue": 1.0, "gap": 1.0, "lap": 1.0}


def buckled(**kw) -> dict:
    con = {"belt": 30.0, "buckle": 30.0, "latch": 30.0, "latch_vs_strap": 30.0, "latch_vs_housing": 30.0}
    con.update(kw.pop("contrast", {}))
    return {"label": "BUCKLED", "belt_mode": "buckled", "view": "front", "strap_src_px": 6.0, "luma": 90.0,
            "strap_area_px": 400, "latch_src_area": 40.0, "washed": {}, "contrast": con, **kw}  # fmt: skip


def test_buckled_needs_a_readable_latch(B):
    assert B.decide_label(buckled(), VIS) == "BUCKLED"
    for k in ("latch", "latch_vs_strap", "latch_vs_housing"):
        assert B.decide_label(buckled(contrast={k: 5.0}), VIS) == "NOT_VISIBLE", k
        m = buckled()
        del m["contrast"][k]  # never measured
        assert B.decide_label(m, VIS) == "NOT_VISIBLE", k
    assert B.decide_label(buckled(latch_src_area=4.0), VIS) == "NOT_VISIBLE"
    m = buckled()
    del m["latch_src_area"]
    assert B.decide_label(m, VIS) == "NOT_VISIBLE"


def test_camouflaged_and_tiny_latches_are_measured_as_unreadable(B):
    """A flat strap with a housing: with a metal tongue it may be BUCKLED, with a strap-coloured or housing-coloured
    tongue, or in a tiny source crop, never."""

    def label(tongue, src_px=160):
        cond = {**B.DEFAULT_COND, "glare": 0.0, "blur": 0.0, "dark": 0.0, "lowres": 0.0}
        img = np.full((B.W, B.W, 3), 200, np.float32)
        strap, house, latch = (np.zeros((B.W, B.W), np.uint8) for _ in range(3))
        strap[150:170, 60:260], house[146:174, 160:190], latch[152:168, 148:160] = 255, 255, 255
        for mask, col in ((strap, (30, 30, 30)), (house, (40, 40, 200)), (latch, tongue)):
            img[mask > 0] = col
        cv = B.Canvas(img, np.random.default_rng(0))
        cv.register("belt", strap)
        cv.register("buckle", np.maximum(house, latch))
        cv.register("latch", latch)

        def flat_camera(cv, rng, meta, cond, geo, masks):
            masks.update({k: v.copy() for k, v in cv.vis.items()})
            meta["dark"] = False
            return cv.img.astype(np.uint8), dict.fromkeys(cv.vis, 1.0), False

        def flat_sensor(crop, rng, meta, cond, dark):
            meta["src_px"] = src_px
            return cv2.resize(crop, (B.OUT_SIZE, B.OUT_SIZE), interpolation=cv2.INTER_AREA)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(B.R, "camera", flat_camera)
            mp.setattr(B.R, "sensor", flat_sensor)
            meta = {"label": "BUCKLED", "belt_mode": "buckled", "view": "front", "belt_width_px": 20.0, "bg": "procedural"}
            return B.finish(cv, np.random.default_rng(0), meta, cond, None)[1]["label"]

    assert label((190, 190, 190)) == "BUCKLED"
    assert label((30, 30, 30)) == "NOT_VISIBLE"
    assert label((40, 40, 200)) == "NOT_VISIBLE"
    assert label((190, 190, 190), src_px=50) == "NOT_VISIBLE"  # about 4.7 source pixels of tongue


def test_near_miss_is_unbuckled_only_with_a_readable_gap_and_never_buckled(B):
    cond = {"near_miss": 1e5, "buckled": 0.0, "not_visible": 0.0, "side": 0.0, "occluded": 0.0, "dark": 0.0, "lapbar": 0.0}
    recs = [B.render(2, i, cond)[1] for i in range(60)]
    assert {r["belt_mode"] for r in recs} == {"near_miss"}
    assert {r["label"] for r in recs} == {"UNBUCKLED", "NOT_VISIBLE"}
    assert min(r["gap_strap_widths"] for r in recs) < 0.5 and max(r["gap_strap_widths"] for r in recs) < 1.7
    for r in recs:
        if r["label"] == "UNBUCKLED":
            assert r["gap_src_px"] >= B.MIN_GAP_SRC_PX
            assert min(r["contrast"]["gap_vs_tongue"], r["contrast"]["gap_vs_housing"]) >= B.MIN_BELT_CONTRAST
    con = {"belt": 30.0, "buckle": 30.0, "tongue": 30.0, "gap_vs_tongue": 30.0, "gap_vs_housing": 30.0}
    m = {**buckled(), "label": "UNBUCKLED", "belt_mode": "near_miss", "gap_src_px": 5.0, "contrast": con}
    assert B.decide_label(m, VIS) == "UNBUCKLED"
    assert B.decide_label({**m, "gap_src_px": 1.0}, VIS) == "NOT_VISIBLE"
    assert B.decide_label({**m, "contrast": {**con, "gap_vs_tongue": 2.0}}, VIS) == "NOT_VISIBLE"
    assert B.decide_label({k: v for k, v in m.items() if k != "gap_src_px"}, VIS) == "NOT_VISIBLE"
