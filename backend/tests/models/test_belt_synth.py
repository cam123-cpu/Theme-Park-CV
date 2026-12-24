"""Synthetic belt renderer (training/synth/belt_synth.py): determinism, label safety, output format.

Synthetic crops only prove the code runs; these tests check the renderer's promises, not any model.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SYNTH = Path(__file__).resolve().parents[3] / "training" / "synth"


@pytest.fixture(scope="module")
def B():
    sys.path.insert(0, str(SYNTH))
    try:
        yield importlib.import_module("belt_synth")
    finally:
        sys.path.remove(str(SYNTH))


@pytest.fixture(scope="module")
def batch(B):
    """120 renders of seed 3 with the default conditions."""
    return [B.render(3, i, {}) for i in range(120)]


# --------------------------------------------------------------------------- format


def test_classes_follow_contract_2_order(B):
    from app.domain.models import BeltState

    assert B.CLASSES == ("UNBUCKLED", "BUCKLED", "NOT_VISIBLE")
    assert all(c in BeltState.__members__ for c in B.CLASSES)


def test_crops_are_160px_bgr_and_class_matches_label(B, batch):
    for img, meta in batch:
        assert img.shape == (B.OUT_SIZE, B.OUT_SIZE, 3) and img.dtype == np.uint8
        assert meta["class"] == B.CLASSES.index(meta["label"])
        json.dumps(meta)  # labels.jsonl must be able to hold it


def test_every_class_and_unbuckled_mode_appears(B):
    recs = [B.render(5, i, {})[1] for i in range(250)]
    assert {r["label"] for r in recs} == set(B.CLASSES)
    modes = {r["belt_mode"] for r in recs if r["label"] == "UNBUCKLED"}
    assert {"draped", "hanging"} <= modes


def test_real_photo_backgrounds_are_off_by_default(B, batch):
    # data/synth/bg patches come from demo clips and can still contain people
    assert B.DEFAULT_COND["real_bg"] == 0.0
    assert all(meta["bg"] != "real" for _, meta in batch)
    _, meta = B.render(3, 0, {"real_crop_bg": 1.0})
    assert meta["bg"] != "real_train_negative"  # never real lap-bar crops (they may show belts)


# --------------------------------------------------------------------------- determinism


def test_same_seed_gives_byte_identical_images(B):
    for i in range(12):
        a, ma = B.render(11, i, {})
        b, mb = B.render(11, i, {})
        assert a.tobytes() == b.tobytes()
        assert ma == mb


def test_different_seed_gives_different_images(B):
    assert B.render(11, 0, {})[0].tobytes() != B.render(12, 0, {})[0].tobytes()


def test_generate_is_byte_identical_across_runs_and_worker_counts(B, tmp_path):
    a = B.generate(8, 21, tmp_path / "a", workers=1, step=3)
    b = B.generate(8, 21, tmp_path / "b", workers=2, step=3)
    assert a == b
    names = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert names == sorted(p.name for p in (tmp_path / "b").iterdir())
    assert len([n for n in names if n.endswith(".jpg")]) == 8
    for n in names:
        assert (tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes(), n


def test_contact_sheet_shows_100_labelled_tiles(B, tmp_path):
    out = tmp_path / "run"
    B.generate(150, 2, out, workers=1)
    shown = B.contact_sheet(out, tmp_path / "sheet.png")
    recs = [json.loads(x) for x in (out / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    quota = {"UNBUCKLED": 34, "BUCKLED": 33, "NOT_VISIBLE": 33}
    assert len(shown) == len({r["idx"] for r in shown}) == 100  # also when a class has fewer crops than its share
    for c, q in quota.items():
        assert sum(r["label"] == c for r in shown) >= min(q, sum(r["label"] == c for r in recs)), c
    labels = [r["label"] for r in shown]
    assert labels == sorted(labels, key=B.CLASSES.index)  # grouped in contract order
    sheet = cv2.imread(str(tmp_path / "sheet.png"))
    assert sheet.shape[1] == 10 * 128


# --------------------------------------------------------------------------- label safety

GOOD = {"strap_src_px": 6.0, "luma": 90.0, "strap_area_px": 400, "view": "front", "latch_src_area": 40.0,
        "contrast": {"belt": 30.0, "buckle": 30.0, "tongue": 30.0, "latch": 30.0, "latch_vs_strap": 30.0, "latch_vs_housing": 30.0},
        "washed": {}}  # fmt: skip
ALL_VIS = {"belt": 1.0, "buckle": 1.0, "latch": 1.0, "tongue": 1.0, "gap": 1.0, "lap": 1.0}


def meta(label: str, mode: str | None, **kw) -> dict:
    return {**GOOD, "label": label, "belt_mode": mode, **kw}


def test_fully_visible_states_keep_their_label(B):
    assert B.decide_label(meta("BUCKLED", "buckled"), ALL_VIS) == "BUCKLED"
    for mode in ("draped", "lying", "hanging", "sat_on", "behind"):
        assert B.decide_label(meta("UNBUCKLED", mode), ALL_VIS) == "UNBUCKLED", mode


@pytest.mark.parametrize("hidden", ["buckle", "latch", "belt"])
def test_hidden_buckle_or_strap_is_not_visible_never_buckled(B, hidden):
    vis = {**ALL_VIS, hidden: 0.2}
    assert B.decide_label(meta("BUCKLED", "buckled"), vis) == "NOT_VISIBLE"


def test_strap_across_lap_with_buckle_missing_is_not_buckled(B):
    vis = {k: v for k, v in ALL_VIS.items() if k not in ("buckle", "latch")}
    assert B.decide_label(meta("BUCKLED", "buckled"), vis) == "NOT_VISIBLE"


@pytest.mark.parametrize(
    "change",
    [
        {"view": "side"},
        {"strap_src_px": 2.0},
        {"luma": 10.0},
        {"strap_area_px": 20},
        {"contrast": {**GOOD["contrast"], "belt": 5.0}},
        {"contrast": {**GOOD["contrast"], "buckle": 5.0, "buckle_vs_strap": 5.0}},
        {"washed": {"buckle": 0.8}},
        {"washed": {"belt": 0.9}},
    ],
)
def test_unreadable_buckled_crops_become_not_visible(B, change):
    assert B.decide_label(meta("BUCKLED", "buckled", **change), ALL_VIS) == "NOT_VISIBLE"


@pytest.mark.parametrize(
    ("mode", "hidden"),
    [("draped", "gap"), ("draped", "tongue"), ("draped", "buckle"), ("lying", "gap"), ("hanging", "lap"),
     ("behind", "lap"), ("sat_on", "lap"), ("sat_on", "buckle"), ("hanging", "belt")],
)  # fmt: skip
def test_missing_unbuckled_evidence_is_not_visible(B, mode, hidden):
    assert B.decide_label(meta("UNBUCKLED", mode), {**ALL_VIS, hidden: 0.1}) == "NOT_VISIBLE"


def test_hanging_needs_a_visible_loose_end(B):
    vis = {**ALL_VIS, "tongue": 0.0, "buckle": 0.0}
    assert B.decide_label(meta("UNBUCKLED", "hanging"), vis) == "NOT_VISIBLE"
    assert B.decide_label(meta("UNBUCKLED", "hanging"), {**vis, "tongue": 1.0}) == "UNBUCKLED"


def test_decide_label_never_produces_buckled_from_anything_else(B):
    rng = np.random.default_rng(0)
    for _ in range(3000):
        vis = {k: float(rng.uniform(0, 1)) for k in ALL_VIS if rng.random() < 0.8}
        m = {
            "label": str(rng.choice(B.CLASSES)), "belt_mode": str(rng.choice(["buckled", "draped", "lying", "hanging", "behind", "sat_on", "near_miss"])),
            "view": str(rng.choice(["front", "side"])), "strap_src_px": float(rng.uniform(0, 10)),
            "luma": float(rng.uniform(0, 200)), "strap_area_px": int(rng.integers(0, 800)),
            "contrast": {k: float(rng.uniform(0, 40)) for k in ("belt", "buckle", "tongue", "buckle_vs_strap", "tongue_vs_strap",
                                                                    "latch", "latch_vs_strap", "latch_vs_housing")},
            "washed": {k: float(rng.uniform(0, 0.5)) for k in ALL_VIS},
        }  # fmt: skip
        out = B.decide_label(m, vis)
        assert out in (m["label"], "NOT_VISIBLE")


def test_rendered_buckled_crops_meet_every_visibility_rule(B, batch):
    for _, m in batch:
        if m["label"] == "BUCKLED":
            v, c = m["visible"], m["contrast"]
            assert m["view"] == "front" and m["belt_mode"] == "buckled"
            assert v["belt"] >= B.MIN_BELT_VIS and v["buckle"] >= B.MIN_BUCKLE_VIS and v["latch"] >= B.MIN_LATCH_VIS
            assert c["belt"] >= B.MIN_BELT_CONTRAST
            assert max(c["buckle"], c["buckle_vs_strap"]) >= B.MIN_BUCKLE_CONTRAST
            assert min(c["latch"], c["latch_vs_strap"], c["latch_vs_housing"]) >= B.MIN_LATCH_CONTRAST
            assert m["latch_src_area"] >= B.MIN_LATCH_SRC_AREA
            assert m["strap_src_px"] >= B.MIN_STRAP_PX and m["luma"] >= B.MIN_LUMA
        if "label_changed_from" in m:
            assert m["label"] == "NOT_VISIBLE"  # labels only ever move toward the less secure class
            assert m["label_changed_from"] in ("BUCKLED", "UNBUCKLED")


def test_forced_occluder_over_the_buckle_turns_buckled_into_not_visible(B):
    cond = {"buckled": 1000.0, "unbuckled": 0.0, "not_visible": 0.0, "occluded": 100.0, "side": 0.0}
    recs = [B.render(9, i, cond)[1] for i in range(40)]
    assert all(r["forced_occluder"] for r in recs)
    downgraded = [r for r in recs if r.get("label_changed_from") == "BUCKLED"]
    assert downgraded, "a big occluder over the buckle must hide it at least sometimes"
    for r in recs:
        if r["visible"].get("buckle", 0.0) < B.MIN_BUCKLE_VIS:
            assert r["label"] == "NOT_VISIBLE"


def test_side_view_is_never_buckled(B):
    recs = [B.render(4, i, {"side": 1000.0, "buckled": 1000.0})[1] for i in range(25)]
    assert all(r["view"] == "side" for r in recs)
    assert all(r["label"] != "BUCKLED" for r in recs)


def test_restraint_renderer_still_deterministic_after_sharing_camera_code():
    # finish() in restraint_synth was split into camera() + sensor() for reuse; its output must not change
    sys.path.insert(0, str(SYNTH))
    try:
        R = importlib.import_module("restraint_synth")
        for i in range(6):
            a, ma = R.render(7, i, dict(R.DEFAULT_COND))
            b, mb = R.render(7, i, dict(R.DEFAULT_COND))
            assert a.tobytes() == b.tobytes() and ma == mb
            assert ma["label"] in R.CLASSES and ma["class"] == R.CLASSES.index(ma["label"])
    finally:
        sys.path.remove(str(SYNTH))
