"""Task 14, point 8: the lap-bar trainer changes light, noise and angle, but never cuts part of the picture away."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from test_models_training_data_safety import _load, _png, _sha, common  # noqa: F401 (common is a fixture)

TRAIN = Path(__file__).resolve().parents[3] / "training" / "train"
MARKS = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255), (255, 255, 255), (128, 255, 0))


@pytest.fixture
def trainer(common, monkeypatch):  # noqa: F811
    monkeypatch.setitem(sys.modules, "common", common)
    monkeypatch.setitem(sys.modules, "losses", type(sys)("losses"))
    sys.modules["losses"].make_loss = None
    return _load("ctd_train_restraint_under_test", TRAIN / "train_restraint.py")


def marked(h, w):
    """A grey picture with a mark of its own colour in every corner and in the middle of every side."""
    img, n = np.full((h, w, 3), 90, np.uint8), 9
    spots = [(y, x) for y in (0, (h - n) // 2, h - n) for x in (0, (w - n) // 2, w - n) if (y, x) != ((h - n) // 2, (w - n) // 2)]
    for (y, x), colour in zip(spots, MARKS, strict=True):
        img[y : y + n, x : x + n] = colour
    return img


def lost(img):
    """Marks of which less than half of the 81 pixels are left."""
    return [c for c in MARKS if (np.abs(img.astype(int) - c).max(2) < 60).sum() < 40]


@pytest.mark.parametrize("shape", [(160, 160), (90, 200), (220, 80)])
def test_nothing_of_a_lap_bar_picture_is_cut_away(trainer, common, monkeypatch, shape):  # noqa: F811
    monkeypatch.setattr(common, "photometric", lambda img, rng, lowres_p=0.3: img)  # it moves nothing; tested below
    img = marked(*shape)
    before = img.copy()
    seen = set()
    for seed in range(300):
        out = trainer.augment_restraint(img, np.random.default_rng(seed))
        assert out.shape == img.shape and not lost(out), seed
        seen.add(out.tobytes())
    assert (img == before).all() and len(seen) > 60  # still turned and mirrored
    # the version for phones does cut: this test can see it
    assert sum(bool(lost(common.augment(img, np.random.default_rng(s)))) for s in range(100)) > 80


def test_light_and_noise_keep_every_pixel_in_its_place(common):  # noqa: F811
    img = np.zeros((80, 80, 3), np.uint8)
    img[:, :40] = 200
    for seed in range(100):
        out = common.photometric(img, np.random.default_rng(seed)).astype(int)
        assert out.shape == img.shape and out[:, :36].mean() > out[:, 44:].mean() + 40


def test_the_trainer_uses_it_and_the_phone_keeps_its_own(trainer, common, monkeypatch, tmp_path):  # noqa: F811
    text = {t: (TRAIN / f"train_{t}.py").read_text(encoding="utf-8") for t in ("restraint", "phone")}
    assert "ds = RestraintDataset(train," in text["restraint"] and "C.CropDataset(" not in text["restraint"].split("def main")[1]
    assert "ds = C.CropDataset(train," in text["phone"] and "crop_min_area=a.crop_min_area" in text["phone"]
    sys.modules["torch"].from_numpy = lambda x: x
    used = []
    monkeypatch.setattr(trainer, "augment_restraint", lambda img, rng, lowres_p: (used.append("bar"), img)[1])
    monkeypatch.setattr(common, "augment", lambda img, rng, **kw: (used.append(("phone", kw)), img)[1])
    (tmp_path / "a.png").write_bytes(_png(90))
    s = common.Sample(str(tmp_path / "a.png"), 0, "real", sha256=_sha(_png(90)))
    trainer.RestraintDataset([s], "restraint", train=True)[0]
    trainer.RestraintDataset([s], "restraint", train=False)[0]  # val is never changed
    common.CropDataset([s], "phone", train=True)[0]
    assert used == ["bar", ("phone", {"lowres_p": 0.3, "crop_min_area": 0.6})]
