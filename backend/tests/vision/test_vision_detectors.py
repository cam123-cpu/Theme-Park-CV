"""Detector pre/post-processing, label mapping, registry. No weights needed (except the skipif test)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from app.domain.models import ArticleClass
from app.vision.detectors import (
    COCO_CLASSES,
    Detection,
    UnavailableDetector,
    create_detector,
    decode_yolox,
    letterbox,
    make_grids,
    postprocess,
)
from app.vision.paths import models_dir
from app.vision.taxonomy_map import map_coco_label

IN = (416, 416)


def test_coco_indices_match_research():
    expected = {0: "person", 24: "backpack", 25: "umbrella", 26: "handbag", 28: "suitcase", 39: "bottle",
                41: "cup", 67: "cell phone", 77: "teddy bear"}  # fmt: skip
    assert len(COCO_CLASSES) == 80
    for i, name in expected.items():
        assert COCO_CLASSES[i] == name


def test_letterbox_landscape_ratio_and_padding():
    frame = np.full((720, 1280, 3), 200, np.uint8)
    tensor, r = letterbox(frame, IN)
    assert tensor.shape == (1, 3, 416, 416) and tensor.dtype == np.float32
    assert r == pytest.approx(416 / 1280)
    new_h = round(720 * r)  # 234
    # content top-left, raw 0-255 (no normalisation), pad value 114 below
    assert tensor[0, :, 0, 0].tolist() == [200.0, 200.0, 200.0]
    assert tensor[0, 0, new_h + 2, 10] == 114.0
    assert tensor.max() == 200.0


def test_letterbox_portrait_pads_right():
    frame = np.full((800, 400, 3), 50, np.uint8)
    tensor, r = letterbox(frame, IN)
    assert r == pytest.approx(416 / 800)
    assert tensor[0, 0, 10, 300] == 114.0
    assert tensor[0, 0, 10, 100] == 50.0


def test_letterbox_keeps_bgr_channel_order():
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[..., 0] = 255  # blue in BGR
    tensor, _ = letterbox(frame, IN)
    assert tensor[0, 0, 5, 5] == 255.0 and tensor[0, 2, 5, 5] == 0.0


def test_grid_count_is_3549_for_416():
    grids, strides = make_grids(IN)
    assert grids.shape == (3549, 2) and strides.shape == (3549, 1)
    assert strides[0, 0] == 8 and strides[-1, 0] == 32
    assert grids[52].tolist() == [0.0, 1.0]  # second row of the stride-8 grid (52 cols)


def _synthetic_raw(entries):
    """Build a raw YOLOX output; entries = (anchor_index, dx, dy, logw, logh, obj, class_id, cls_score)."""
    raw = np.zeros((1, 3549, 85), np.float32)
    for idx, dx, dy, lw, lh, obj, cid, cs in entries:
        raw[0, idx, :4] = (dx, dy, lw, lh)
        raw[0, idx, 4] = obj
        raw[0, idx, 5 + cid] = cs
    return raw


def test_decode_applies_grid_and_stride():
    # stride-8 anchor at grid (x=10, y=5) -> index 5*52+10
    idx = 5 * 52 + 10
    raw = _synthetic_raw([(idx, 0.5, 0.5, np.log(4.0), np.log(2.0), 0.9, 0, 0.9)])
    dec = decode_yolox(raw, IN)
    assert dec[idx, 0] == pytest.approx((10 + 0.5) * 8)
    assert dec[idx, 1] == pytest.approx((5 + 0.5) * 8)
    assert dec[idx, 2] == pytest.approx(4.0 * 8)
    assert dec[idx, 3] == pytest.approx(2.0 * 8)


def test_decode_rejects_wrong_anchor_count():
    with pytest.raises(ValueError):
        decode_yolox(np.zeros((1, 100, 85), np.float32), IN)


def test_postprocess_scores_rescales_and_nms():
    idx = 20 * 52 + 20  # stride-8, centre (164, 164)
    raw = _synthetic_raw([
        (idx, 0.5, 0.5, np.log(10.0), np.log(20.0), 0.95, 0, 0.9),        # person box 80x160
        (idx + 1, 0.0, 0.5, np.log(10.0), np.log(20.0), 0.9, 0, 0.8),     # heavy overlap, lower -> suppressed
        (30 * 52 + 40, 0.5, 0.5, np.log(2.0), np.log(2.0), 0.9, 67, 0.9),  # cell phone
        (100, 0.5, 0.5, 1.0, 1.0, 0.1, 0, 0.5),                            # low score
    ])  # fmt: skip
    dec = decode_yolox(raw, IN)
    r = 0.5  # pretend the original frame was 2x the model input
    dets = postprocess(dec, r, (832, 832), score_threshold=0.3, nms_threshold=0.45)
    labels = sorted(d.label for d in dets)
    assert labels == ["cell phone", "person"]
    person = next(d for d in dets if d.label == "person")
    assert person.confidence == pytest.approx(0.95 * 0.9, rel=1e-5)
    x1, y1, x2, y2 = person.bbox
    assert (x1 + x2) / 2 == pytest.approx(164.0 / r)
    assert x2 - x1 == pytest.approx(80.0 / r)
    assert y2 - y1 == pytest.approx(160.0 / r)


def test_postprocess_keep_labels_filters_classes():
    raw = _synthetic_raw([(500, 0.5, 0.5, 1.0, 1.0, 0.9, 2, 0.9)])  # "car"
    dec = decode_yolox(raw, IN)
    assert postprocess(dec, 1.0, (416, 416), keep_labels=frozenset({"person"})) == []
    assert postprocess(dec, 1.0, (416, 416))[0].label == "car"


def test_postprocess_clips_to_frame():
    raw = _synthetic_raw([(0, 0.0, 0.0, np.log(10.0), np.log(10.0), 0.9, 0, 0.9)])
    dets = postprocess(decode_yolox(raw, IN), 1.0, (416, 416))
    assert dets and dets[0].bbox[0] == 0.0 and dets[0].bbox[1] == 0.0


@pytest.mark.parametrize(
    "label,cls",
    [("cell phone", ArticleClass.PHONE), ("backpack", ArticleClass.BAG), ("handbag", ArticleClass.BAG),
     ("suitcase", ArticleClass.BAG), ("cup", ArticleClass.BOTTLE), ("bottle", ArticleClass.BOTTLE),
     ("umbrella", ArticleClass.UMBRELLA), ("teddy bear", ArticleClass.PLUSH),
     ("sports ball", ArticleClass.UNKNOWN_HANDHELD)],
)  # fmt: skip
def test_label_mapping(label, cls):
    mapped = map_coco_label(label, 0.8)
    assert mapped is not None and mapped[0] == cls


def test_label_mapping_ignores_people_and_furniture():
    assert map_coco_label("person", 0.9) is None
    assert map_coco_label("chair", 0.9) is None


def test_unknown_handheld_confidence_discounted():
    _, conf = map_coco_label("remote", 0.9)
    assert conf < 0.9


def test_unavailable_detector_is_honest():
    d = UnavailableDetector("no weights")
    assert d.available is False
    assert d.detect(np.zeros((10, 10, 3), np.uint8)) == []
    assert "download_models.py" in d.error


def test_registry_without_weights_never_crashes(tmp_path):
    d = create_detector(tmp_path)
    assert d.available is False and "yolox_nano.onnx" in d.error


def test_registry_corrupt_weights_reports_error(tmp_path):
    (tmp_path / "yolox_nano.onnx").write_bytes(b"not an onnx model")
    d = create_detector(tmp_path)
    assert d.available is False and d.error


NANO = models_dir() / "yolox_nano.onnx"


@pytest.mark.skipif(not NANO.is_file(), reason="yolox_nano.onnx not downloaded")
def test_real_yolox_nano_runs_on_synthetic_image():
    det = create_detector()
    assert det.available, det.error
    assert det.name == "yolox-nano-onnx" and det.version == "0.1.1rc0"
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    det.detect(frame)  # warm-up
    t0 = time.perf_counter()
    dets = det.detect(frame)
    elapsed = time.perf_counter() - t0
    assert isinstance(dets, list)
    for d in dets:
        assert isinstance(d, Detection) and 0.0 <= d.confidence <= 1.0
        assert 0 <= d.bbox[0] <= d.bbox[2] <= 1280 and 0 <= d.bbox[1] <= d.bbox[3] <= 720
    assert elapsed < 2.0  # generous: CPU only, shared machine


@pytest.mark.parametrize(
    ("wanted", "first"), [(None, "yolox_nano.onnx"), ("yolox_s.onnx", "yolox_s.onnx"), ("../evil.onnx", "yolox_nano.onnx")]
)
def test_ctd_detector_only_changes_the_order_of_the_known_models(monkeypatch, tmp_path, wanted, first):
    from app.vision import detectors

    for name in (*detectors.DETECTOR_MODELS, "evil.onnx"):
        (tmp_path / name).write_bytes(b"not the real model")
    monkeypatch.delenv("CTD_ALLOW_UNVERIFIED_MODELS", raising=False)
    if wanted:
        monkeypatch.setenv("CTD_DETECTOR", wanted)
    else:
        monkeypatch.delenv("CTD_DETECTOR", raising=False)
    found = detectors.detector_candidates(tmp_path)
    assert [c.path.name for c in found][0] == first and len(found) == len(detectors.DETECTOR_MODELS)
    assert not any(c.usable for c in found)  # a wrong file is still refused, also when asked for by name
