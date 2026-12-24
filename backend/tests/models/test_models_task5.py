"""Task 5 (better starting point): degradation augmentation, loss options and val-only comparison.

Torch-free parts run in the backend suite. The torch parts are skipped there (the backend venv has
no torch) and run with the training venv.
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from app.vision.paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "training" / "train"))
sys.path.insert(0, str(REPO_ROOT / "training"))

import degrade as D  # noqa: E402
from eval import val_compare as V  # noqa: E402
from eval import val_noise as N  # noqa: E402


def _img(h=96, w=64, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


# ----------------------------------------------------------------------------- degradation


@pytest.mark.parametrize("shape", [(96, 64), (160, 160), (20, 13)])
def test_degrade_keeps_shape_and_dtype(shape):
    img = _img(*shape)
    for s in range(20):
        out = D.degrade(img, np.random.default_rng(s))
        assert out.shape == img.shape and out.dtype == np.uint8


def test_degrade_is_deterministic_for_a_seed_and_changes_the_image():
    img = _img()
    a = D.degrade(img, np.random.default_rng(7))
    b = D.degrade(img, np.random.default_rng(7))
    assert np.array_equal(a, b)
    changed = [not np.array_equal(D.degrade(img, np.random.default_rng(s)), img) for s in range(10)]
    assert sum(changed) >= 8


def test_degrade_does_not_modify_its_input():
    img = _img()
    before = img.copy()
    D.degrade(img, np.random.default_rng(1))
    assert np.array_equal(img, before)


def test_degrade_rejects_wrong_input():
    with pytest.raises(ValueError):
        D.degrade(np.zeros((10, 10), np.uint8), np.random.default_rng(0))
    with pytest.raises(ValueError):
        D.degrade(np.zeros((10, 10, 3), np.float32), np.random.default_rng(0))


@pytest.mark.parametrize("size,angle", [(3, 0), (7, 45), (15, 90), (4, 130)])
def test_motion_kernel_is_normalised_and_odd(size, angle):
    k = D.motion_kernel(size, angle)
    assert k.shape[0] == k.shape[1] and k.shape[0] % 2 == 1
    assert abs(float(k.sum()) - 1.0) < 1e-6 and (k >= 0).all()


def test_degrade_blurs_a_sharp_edge_on_average():
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, 32:] = 255
    grads = [np.abs(np.diff(D.degrade(img, np.random.default_rng(s)).astype(int), axis=1)).max() for s in range(30)]
    assert np.median(grads) < 255


# ----------------------------------------------------------------------------- val-only comparison


def test_phone_val_block_counts():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.95, 0.6, 0.1, 0.92, 0.2, 0.1, 0.1, 0.4])
    wrist = np.array([1, 0, 0, 1, 0, 0, 0, 0], bool)
    b = V.phone_val_block(y, p, wrist)
    assert (b["tp"], b["fp"], b["fn"]) == (1, 1, 2)
    assert b["precision"] == 0.5 and b["recall"] == pytest.approx(1 / 3)
    assert b["n"] == 8 and b["n_positive"] == 3 and b["n_wrist_style"] == 2
    assert b["threshold"] == 0.9  # the shipped threshold is reported, never tuned here
    # bal acc at 0.5: recall(phone)=2/3, recall(no_phone)=4/5
    assert b["bal_acc@0.5"] == pytest.approx(0.5 * (2 / 3 + 4 / 5))


def test_is_wrist_style_matches_the_trainer_rule():
    src = (REPO_ROOT / "training" / "train" / "train_phone.py").read_text(encoding="utf-8")
    assert '"wrist" in s.crop or "0.45*person" in s.crop' in src
    assert V.is_wrist_style("wrist crop 0.45*person height")
    assert V.is_wrist_style("runtime wrist_crop_regions")
    assert not V.is_wrist_style("square around Open Images phone box")
    assert not V.is_wrist_style(None)


def test_restraint_val_block_false_secure_and_hazard():
    y = np.array([0, 0, 2, 4])
    p = np.array([[0.02, 0.0, 0.95, 0.0, 0.03],   # OPEN called CLOSED at 0.95: false secure
                  [0.6, 0.0, 0.3, 0.0, 0.1],      # OPEN caught as hazard
                  [0.0, 0.0, 0.9, 0.05, 0.05],
                  [0.0, 0.0, 0.1, 0.0, 0.9]])
    b = V.restraint_val_block(y, p)
    assert b["false_secure@0.9"]["false_secure"] == 1 and b["n_unsafe"] == 2
    assert b["unsafe_called_hazard"] == 1 and b["secure_called_hazard"] == 0
    assert b["closed_recall"] == 1.0 and b["not_visible_called_secure"] == 0


def test_mixed_score_is_the_trainer_rule():
    assert V.mixed_score(0.9, 0.7) == pytest.approx(0.8)
    assert V.mixed_score(None, 0.7) == pytest.approx(0.35)


def test_val_compare_never_scores_test_crops(monkeypatch, tmp_path):
    """main() must hand only val crops to the scorer, and write a val_* report."""
    seen = []
    S = types.SimpleNamespace
    real = {"train": [S(y=0, crop=None, path="train")], "val": [S(y=1, crop="wrist", path="v1", group="a", label_source="human"),
                                                                   S(y=0, crop=None, path="v2", group="b", label_source="human")],
            "test": [S(y=1, crop=None, path="TEST")]}
    fake_common = types.ModuleType("common")
    fake_common.REPO = tmp_path
    asked = []

    def load_real(task, splits, stats):
        asked.append(splits)
        stats["val"] = {"listed": 2, "found": 2, "missing": 0}
        return real

    fake_common.load_real = load_real
    fake_common.load_onnx = lambda p: types.SimpleNamespace(sha256="x")
    fake_phone = types.ModuleType("eval_phone")

    def onnx_p(model, samples):
        seen.extend(s.path for s in samples)
        return np.array([0.95, 0.1])

    fake_phone.onnx_p = onnx_p
    monkeypatch.setitem(sys.modules, "common", fake_common)
    monkeypatch.setitem(sys.modules, "eval_phone", fake_phone)
    rep = V.main(["--task", "phone", "--name", "t", "--model", str(tmp_path / "m.onnx")])
    assert seen == ["v1", "v2"] and "TEST" not in seen and asked == [("val",)]
    assert rep["split"] == "real val only" and rep["real_val"]["tp"] == 1
    assert (tmp_path / "training" / "eval" / "reports" / "val_phone_t.json").is_file()


def test_val_compare_source_does_not_touch_the_test_split():
    tree = ast.parse((REPO_ROOT / "training" / "eval" / "val_compare.py").read_text(encoding="utf-8"))
    subs = [n.slice.value for n in ast.walk(tree) if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant)]
    assert "test" not in subs


# ----------------------------------------------------------------------------- defaults = shipped recipe


def _defaults(script: str) -> dict:
    src = (REPO_ROOT / "training" / "train" / script).read_text(encoding="utf-8")
    out = {}
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args:
            for kw in n.keywords:
                if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                    out[n.args[0].value] = kw.value.value
    return out


@pytest.mark.parametrize("script", ["train_phone.py", "train_restraint.py"])
def test_new_options_default_to_the_shipped_recipe(script):
    d = _defaults(script)
    assert d["--loss"] == "ce" and d["--degrade-p"] == 0.0 and d["--lpft-epochs"] == 0
    if script == "train_restraint.py":
        assert d["--unsafe-secure-penalty"] == 0.0
    else:
        assert d["--zoomout-p"] == 0.0 and d["--crop-min-area"] == 0.6


# ----------------------------------------------------------------------------- val noise


def _noise_data():
    y = np.array([1, 0] * 40)
    return y, np.arange(80) % 4 < 2, np.arange(80) // 2


def test_paired_bootstrap_same_model_is_not_separable():
    y, wrist, g = _noise_data()
    p = np.random.default_rng(0).random(80)
    r = N.paired_bootstrap(y, p, p, wrist, g, reps=200)
    assert r["diff"] == 0 and r["ci95"] == [0, 0] and not r["separable"]
    assert (r["n"], r["n_positive"], r["n_groups"]) == (80, 40, 40)


def test_paired_bootstrap_direction_and_score_match_val_compare():
    y, wrist, g = _noise_data()
    bad, good = np.full(80, 0.1), y * 0.8 + 0.1  # "bad" never says phone
    r = N.paired_bootstrap(y, bad, good, wrist, g, reps=200)
    assert r["separable"] and r["diff"] == pytest.approx(0.5)
    p = np.random.default_rng(1).random(80)
    want = V.phone_val_block(y, p, wrist)["sel_score"] - V.phone_val_block(y, bad, wrist)["sel_score"]
    assert N.paired_bootstrap(y, bad, p, wrist, g, reps=10)["diff"] == pytest.approx(want)


def test_paired_bootstrap_one_lucky_photo_is_not_a_win():
    """20 near-identical crops of ONE photo must count as one photo, not as 20 independent wins."""
    y, wrist, g = np.array([1, 0] * 40), np.ones(80, bool), np.arange(80)
    g[np.arange(0, 40, 2)] = 0
    base = np.where(y == 1, 0.9, 0.1)
    base[g == 0] = 0.1
    r = N.paired_bootstrap(y, base, np.where(y == 1, 0.9, 0.1), wrist, g, reps=500)
    assert r["diff"] > 0.2 and not r["separable"]


def test_paired_bootstrap_rejects_unusable_input():
    y, wrist, g = _noise_data()
    with pytest.raises(ValueError):
        N.paired_bootstrap(y, y[:-1], y, wrist, g)
    with pytest.raises(ValueError):
        N.paired_bootstrap(np.zeros(80, int), y, y, wrist, g)


def test_val_noise_reads_only_the_val_split():
    src = (REPO_ROOT / "training" / "eval" / "val_noise.py").read_text(encoding="utf-8")
    assert 'load_val(C, "phone")' in src and "load_real" not in src and '"test"]' not in src


# ----------------------------------------------------------------------------- torch parts


def test_losses_and_lpft():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    import losses as L

    g = torch.Generator().manual_seed(0)
    logits = torch.randn(16, 5, generator=g)
    y = torch.tensor([0, 1, 2, 3, 4] * 3 + [0])
    ce = L.make_loss("ce")(logits, y)
    assert torch.allclose(ce, F.cross_entropy(logits, y, label_smoothing=0.05))
    # focal with gamma 0 equals smoothed cross-entropy
    assert torch.allclose(L.focal_loss(logits, y, 0.0), ce, atol=1e-6)
    assert L.focal_loss(logits, y, 2.0) < ce
    # the unsafe-secure penalty only adds loss, and is zero when no crop is unsafe
    pen = L.make_loss("ce", unsafe_secure_penalty=1.0, unsafe=[0, 1], secure=[2, 3])
    assert pen(logits, y) > ce
    y_safe = torch.tensor([2, 3, 4] * 5 + [4])
    assert torch.allclose(pen(logits, y_safe), L.make_loss("ce")(logits, y_safe))
    # its gradient pushes secure logits DOWN on an unsafe crop
    z = torch.zeros(1, 5, requires_grad=True)
    L.unsafe_secure_term(z, torch.tensor([0]), [0, 1], [2, 3]).backward()
    assert (z.grad[0, [2, 3]] > 0).all() and (z.grad[0, [0, 1, 4]] < 0).all()
    t = L.unsafe_secure_term(torch.tensor([[0.0, 0.0, 50.0, 0.0, 0.0]]), torch.tensor([0]), [0, 1], [2, 3])
    assert torch.isfinite(t) and t > 10
    with pytest.raises(ValueError):
        L.make_loss("ce", unsafe_secure_penalty=-1.0, unsafe=[0], secure=[2])
    with pytest.raises(ValueError):
        L.make_loss("mse")
    import common as C

    m = C.make_model(2, pretrained=False)
    C.set_backbone_trainable(m, False)
    assert not any(p.requires_grad for p in m.features.parameters())
    assert all(p.requires_grad for p in m.classifier.parameters())
    C.set_backbone_trainable(m, True)
    assert all(p.requires_grad for p in m.parameters())


def test_zoom_out_keeps_the_whole_crop_and_options_default_off():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import common as C

    img = np.zeros((90, 60, 3), np.uint8)
    img[:3], img[-3:], img[:, :3], img[:, -3:] = 255, 255, 255, 255  # a bright frame marks every border
    before = img.copy()
    for seed in range(30):
        out = C.zoom_out(img, np.random.default_rng(seed))
        assert out.shape == img.shape and out.dtype == np.uint8
        ys, xs = np.where(out[..., 0] > 150)
        box = out[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1, 0]
        # all four edges survive: nothing was cut off, and the content is smaller than the canvas
        assert min(box[0].mean(), box[-1].mean(), box[:, 0].mean(), box[:, -1].mean()) > 150
        assert box.shape[0] < 90 and box.shape[1] < 60
    assert (img == before).all()
    ds = C.CropDataset([], "phone", train=True)
    assert ds.zoomout_p == 0.0 and ds.crop_min_area == 0.6
    a = C.augment(img, np.random.default_rng(3))
    assert (a == C.augment(img, np.random.default_rng(3), crop_min_area=0.6)).all()
    whole = C.augment(img, np.random.default_rng(3), crop_min_area=1.0)
    assert whole.shape[0] * whole.shape[1] >= a.shape[0] * a.shape[1]
    for bad in ({"zoomout_p": 1.5}, {"crop_min_area": 0.0}):
        with pytest.raises(ValueError):
            C.CropDataset([], "phone", train=True, **bad)
