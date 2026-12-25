"""Extra detector passes: tiled inference for crowds and wrist crops for phones.
Input-aware fake detectors check coordinates and that these passes only ADD boxes."""

from __future__ import annotations

import time

import numpy as np
import pytest
from _overlay_fakes import RIDER_A, FakePose, textured_frame

from app.domain.evaluator import StationEvaluator
from app.domain.models import RunMode
from app.vision.augment import merge_detections, tiled_detect, wrist_crop_regions
from app.vision.detectors import Detection
from app.vision.pipeline import PipelineSettings, VideoSource

FULL_W = 640


def test_merge_keeps_base_and_adds_only_new_boxes():
    base = [Detection("person", 0, 0.6, (0, 0, 100, 200)), Detection("cell phone", 67, 0.4, (300, 300, 320, 320))]
    extra = [
        Detection("person", 0, 0.9, (2, 2, 101, 199)),  # duplicate (IoU) -> raises the base score
        Detection("person", 0, 0.7, (0, 0, 50, 200)),  # half a person cut at a tile edge -> contained, dropped
        Detection("person", 0, 0.5, (400, 0, 480, 200)),  # new person -> added
        Detection("cup", 41, 0.5, (300, 300, 320, 320)),  # other class group -> added
    ]
    out = merge_detections(base, extra)
    assert len(out) == 4
    assert out[0].bbox == (0, 0, 100, 200) and out[0].confidence == 0.9
    assert out[1] == base[1]  # base boxes are never removed
    assert {d.bbox for d in out[2:]} == {(400, 0, 480, 200), (300, 300, 320, 320)}


def test_tiled_detect_maps_tile_boxes_to_frame_coordinates():
    class TileEcho:
        def __init__(self):
            self.widths = []

        def detect(self, img):
            self.widths.append(img.shape[1])
            return [Detection("person", 0, 0.8, (10.0, 20.0, 30.0, 60.0))]  # tile-local

    det = TileEcho()
    out = tiled_detect(det, np.zeros((360, 640, 3), np.uint8), cols=2, overlap=0.15)
    tw = det.widths[0]
    assert det.widths == [tw, tw] and 320 < tw < 640
    assert [d.bbox for d in out] == [(10.0, 20.0, 30.0, 60.0), (640 - tw + 10.0, 20.0, 640 - tw + 30.0, 60.0)]


def test_wrist_crop_regions():
    pts = [(0.0, 0.0, 0.0)] * 17
    pts[9] = (100.0, 200.0, 0.9)
    pts[10] = (0.0, 0.0, 0.1)  # invisible wrist ignored
    (r,) = wrist_crop_regions([("P-1", (50, 100, 150, 300), pts)], (640, 360))
    assert r[0] == "P-1"
    x1, y1, x2, y2 = r[1]
    assert x1 < 100 < x2 and y1 < 200 < y2 and (x2 - x1) == 90  # 0.45 x person height
    none = [(0.0, 0.0, 0.0)] * 17
    assert wrist_crop_regions([("P-2", (0, 0, 10, 10), none)], (640, 360)) == []


class CropAwareDetector:
    """Full frame: the rider only (the phone is "too small"). Any narrower input (a crop): a
    phone wherever the pure-red marker pixels are, in that input's own coordinates."""

    name, version, available, error = "crop-fake", "test", True, None
    PHONE_FRAME = (112.0, 200.0, 124.0, 212.0)

    def detect(self, img):
        if img.shape[1] >= FULL_W:
            return [RIDER_A]
        ys, xs = np.where((img[:, :, 2] == 255) & (img[:, :, 1] == 0) & (img[:, :, 0] == 0))
        if not len(xs):
            return []
        return [Detection("cell phone", 67, 0.55, (float(xs.min()), float(ys.min()), xs.max() + 1.0, ys.max() + 1.0))]


def test_wrist_crop_finds_phone_in_hand_in_frame_coordinates(ride_config):
    frame = textured_frame()
    x1, y1, x2, y2 = (int(v) for v in CropAwareDetector.PHONE_FRAME)
    frame[y1:y2, x1:x2] = (0, 0, 255)
    det = CropAwareDetector()
    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=det, pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, tiled_inference="off"))  # fmt: skip
    try:
        for i in range(4):
            sf = vs._process(frame.copy(), i / 10, i / 10, time.monotonic())
        ov = vs.latest_overlay
        objs = [t for t in ov.tracks if t.kind == "object"]
        assert len(objs) == 1 and objs[0].bbox == CropAwareDetector.PHONE_FRAME and objs[0].label == "cell phone"
        rider = next(t for t in ov.tracks if t.track_id == "P-1")
        assert "phone_in_hand" in rider.flags
        assert any(n.startswith("wrist crops: 1") for n in ov.notes)
        art = sf.observation.articles
        assert len(art) == 1 and art[0].article_class.value == "PHONE"
    finally:
        vs.close()


class BrokenPhoneModel:
    """Fails the way the phone classifier can: by raising, or by saying why it could not judge."""

    def __init__(self, raises):
        self.raises, self.broken, self.read_error = raises, True, None

    def evidence(self, crop):
        if self.broken and self.raises:
            raise RuntimeError("inference failed")
        self.read_error = "inference failed" if self.broken else None
        return None


@pytest.mark.parametrize("raises", [True, False])
def test_failed_phone_check_blocks_and_is_never_read_as_no_phone(ride_config, monkeypatch, raises):
    model = BrokenPhoneModel(raises)
    monkeypatch.setattr("app.vision.phone_classifier.get_phone_classifier", lambda *_: model)
    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=CropAwareDetector(), pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, tiled_inference="off", load_shedding=False))  # fmt: skip

    def step(i):
        obs = vs._process(textured_frame(), i / 10, i / 10, time.monotonic()).observation
        ev = StationEvaluator(ride_config, "platform_cam_1", RunMode.VIDEO).evaluate(obs, i / 10)
        return obs, next(c for c in ev.checks if c.check_id == "model.health")

    try:
        for i in range(4):
            obs, check = step(i)
        assert obs.articles == []  # nothing was seen, but only because nobody could look
        assert check.status.value == "FAULT" and "hands could not be read" in check.explanation
        assert "phone check failed" in vs.latest_overlay.notes  # exact text: readings.ts looks for it

        vs.settings.hand_crops_max = 0  # no new check: the old failure still counts
        assert step(4)[1].status.value == "FAULT"

        vs.settings.hand_crops_max, model.broken = 4, False
        obs, check = step(5)
        # WARN first, not PASS: a fresh evaluator wants a steady run of good frames
        assert check.status.value != "FAULT" and obs.health.model_available and "hands" not in (obs.health.error or "")
        assert "phone check failed" not in vs.latest_overlay.notes
    finally:
        vs.close()


def test_failed_phone_check_is_dropped_when_the_person_leaves(ride_config, monkeypatch):
    monkeypatch.setattr("app.vision.phone_classifier.get_phone_classifier", lambda *_: BrokenPhoneModel(True))
    det = CropAwareDetector()
    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=det, pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, tiled_inference="off", load_shedding=False))  # fmt: skip
    try:
        for i in range(4):
            sf = vs._process(textured_frame(), i / 10, i / 10, time.monotonic())
        assert not sf.observation.health.model_available
        det.detect = lambda img: []
        for i in range(4, 100):
            sf = vs._process(textured_frame(), i / 10, i / 10, time.monotonic())
        assert sf.observation.health.model_available
    finally:
        vs.close()


def test_auto_tiling_turns_on_for_crowds_only(ride_config):
    crowd = [Detection("person", 0, 0.8, (20.0 + 100 * i, 120.0, 90.0 + 100 * i, 300.0)) for i in range(6)]

    class Counting:
        name, version, available, error = "count", "test", True, None

        def __init__(self, dets):
            self.dets, self.widths = dets, []

        def detect(self, img):
            self.widths.append(img.shape[1])
            return list(self.dets) if img.shape[1] >= FULL_W else []

    few = Counting(crowd[:2])
    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=few, pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, hand_crops_max=0))  # fmt: skip
    try:
        for i in range(3):
            vs._process(textured_frame(), i / 10, i / 10, time.monotonic())
        assert few.widths == [640, 640, 640] and not vs.last_tiled
    finally:
        vs.close()
    many = Counting(crowd)
    vs = VideoSource(ride_config, "platform_cam_1", "sample:..", detector=many, pose=FakePose(),
                     settings=PipelineSettings(max_process_fps=200.0, hand_crops_max=0))  # fmt: skip
    try:
        for i in range(3):
            vs._process(textured_frame(), i / 10, i / 10, time.monotonic())
        # frame 1 full only; frames 2-3 add two tiles each
        assert many.widths[:2] == [640, 640] and len(many.widths) == 7 and vs.last_tiled
        assert any(n.startswith("crowd: 2-tile") for n in vs.latest_overlay.notes)
        # the tiles saw nothing new here, so nothing changed
        assert len([t for t in vs.latest_overlay.tracks if t.kind == "person"]) == 6
    finally:
        vs.close()
