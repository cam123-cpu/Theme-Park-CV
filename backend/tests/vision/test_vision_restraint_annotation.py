"""Restraint placeholder, annotation/JPEG, face blur, vision_status."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.domain.models import Keypoint, RestraintState
from app.vision import vision_status
from app.vision.annotation import AnnotationBox, annotate_jpeg, blur_faces, head_region
from app.vision.calibration import CameraCalibration
from app.vision.restraint import (
    RESTRAINT_CLASSES,
    PlaceholderRestraintClassifier,
    _to_probs,
    create_restraint_classifier,
    preprocess_restraint_crop,
)


def test_placeholder_restraint_always_unknown():
    clf = PlaceholderRestraintClassifier()
    rng = np.random.default_rng(3)
    for _ in range(5):
        crop = rng.integers(0, 255, (80, 60, 3), dtype=np.uint8)
        assert clf.classify(crop) == (RestraintState.UNKNOWN, 0.0)
    assert clf.detail() == {"restraint_model": "placeholder-unknown"}
    assert clf.trained is False


def test_restraint_factory_falls_back_to_placeholder(tmp_path):
    assert isinstance(create_restraint_classifier(tmp_path), PlaceholderRestraintClassifier)
    (tmp_path / "restraint_classifier.onnx").write_bytes(b"garbage")
    assert isinstance(create_restraint_classifier(tmp_path), PlaceholderRestraintClassifier)


def test_restraint_preprocess_contract():
    x = preprocess_restraint_crop(np.full((50, 70, 3), 128, np.uint8))
    assert x.shape == (1, 3, 128, 128) and x.dtype == np.float32
    assert RESTRAINT_CLASSES == (RestraintState.OPEN, RestraintState.PARTIAL, RestraintState.CLOSED, RestraintState.UNKNOWN)
    p = _to_probs(np.array([[2.0, 0.0, 0.0, 0.0]]))
    assert p.sum() == pytest.approx(1.0) and p.argmax() == 0


def _cal(ride_config):
    return CameraCalibration(ride_config.camera("platform_cam_1"), 640, 360)


def test_annotation_returns_valid_jpeg(ride_config):
    frame = np.full((360, 640, 3), 90, np.uint8)
    boxes = [
        AnnotationBox((30, 110, 150, 300), "person", 0.88, "p1", "person"),
        AnnotationBox((200, 320, 230, 350), "cell phone", 0.61, "o1", "object"),
    ]
    jpeg = annotate_jpeg(frame, _cal(ride_config), boxes, seat_states={"C1-R1-S1": "OCCUPIED"},
                         hud_lines=["yolox-nano-onnx 0.1.1rc0"], face_blur=True)  # fmt: skip
    assert jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9"
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (360, 640, 3)


def test_face_blur_changes_head_region_only():
    rng = np.random.default_rng(5)
    frame = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    person = AnnotationBox((100, 50, 200, 290), "person", 0.9, "p1", "person")
    out = blur_faces(frame, [person])
    hx1, hy1, hx2, hy2 = (int(v) for v in head_region(person))
    head_before = frame[max(0, hy1) + 2 : hy2 - 2, hx1 + 2 : hx2 - 2].astype(int)
    head_after = out[max(0, hy1) + 2 : hy2 - 2, hx1 + 2 : hx2 - 2].astype(int)
    assert np.abs(head_before - head_after).mean() > 20  # strongly changed
    assert head_after.std() < head_before.std() / 2  # detail removed
    assert np.array_equal(frame[:, 300:], out[:, 300:])  # far from the person: untouched
    assert np.array_equal(frame[250:, 100:200], out[250:, 100:200])  # lower body untouched


def test_face_blur_uses_head_keypoints_when_present():
    person = AnnotationBox(
        (100, 50, 300, 290), "person", 0.9, "p1", "person",
        keypoints=[Keypoint(name="nose", x=150, y=200, confidence=0.9),
                   Keypoint(name="left_eye", x=160, y=190, confidence=0.9)],
    )  # fmt: skip
    x1, y1, x2, y2 = head_region(person)
    assert x1 < 150 < x2 and y1 < 200 < y2
    assert y2 > 120  # follows the keypoints, not the top of the bbox


def test_a_close_up_face_is_covered_without_head_points():
    frame = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
    close_up = AnnotationBox((120, 20, 520, 480), "person", 0.9)  # leaning into the camera: mostly head and shoulders
    changed = (blur_faces(frame, [close_up]) != frame).any(axis=2)
    assert changed[20:290, 125:515].mean() > 0.95
    # A pose that landed on the hands says nothing about the face, so the same area is still covered.
    wrong = [Keypoint(name=n, x=300 + 9 * i, y=440, confidence=0.9) for i, n in enumerate(("nose", "left_eye", "right_eye"))]
    posed = AnnotationBox((120, 20, 520, 480), "person", 0.9, keypoints=wrong)
    assert (blur_faces(frame, [posed]) != frame).any(axis=2)[20:290, 125:515].mean() > 0.95
    seated = AnnotationBox((250, 20, 400, 480), "person", 0.9)  # whole body: the lap stays visible
    assert not (blur_faces(frame, [seated]) != frame).any(axis=2)[200:].any()


def test_annotation_without_blur_keeps_pixels_outside_overlays():
    frame = np.full((100, 100, 3), 77, np.uint8)
    jpeg = annotate_jpeg(frame, None, [], face_blur=False, hud_lines=[])
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert abs(int(img[40, 50, 0]) - 77) < 6


def test_vision_status_keys_and_missing_weights(tmp_path):
    st = vision_status(tmp_path)
    for k in ("model_available", "model_name", "model_version", "pose_available", "pose_method",
              "restraint_model", "error", "setup_instructions"):  # fmt: skip
        assert k in st
    assert st["model_available"] is False
    assert st["restraint_model"] == "placeholder-unknown"
    assert "download_models.py" in st["setup_instructions"]
    assert st["error"]


def test_vision_status_rejects_corrupt_weights_file(tmp_path):
    # M5: a present-but-corrupt file is NOT "model available".
    (tmp_path / "yolox_nano.onnx").write_bytes(b"x")
    st = vision_status(tmp_path)
    assert st["model_available"] is False
    assert st["model_name"] == "no-detector" and st["model_version"] == "none"
    assert "yolox_nano.onnx failed verification" in st["error"] and "size 1" in st["error"]
