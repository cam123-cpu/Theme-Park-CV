"""Regression tests for the independent CV review findings (C1, H1, M1-M6, L1-L8)."""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
import threading
import time
import types

import cv2
import numpy as np
import pytest
from _vision_videos import write_test_video

import app.vision.pipeline as pipeline_mod
from app.domain.models import ArticleClass, CameraConfig, CameraStatus, Keypoint, Occupancy, Posture
from app.loose_articles.taxonomy import map_detector_label
from app.vision import model_table, vision_status
from app.vision.annotation import (
    FULL_FRAME_PRIVACY_TEXT,
    AnnotationBox,
    pixelate_full_frame,
    render_annotated,
)
from app.vision.calibration import CameraCalibration, overlap_fraction, seat_overlap_fraction
from app.vision.detectors import (
    ARTICLE_LABELS,
    COCO_CLASSES,
    STATION_LABELS,
    Detection,
    UnavailableDetector,
    create_detector,
    decode_yolox,
    postprocess,
)
from app.vision.paths import REPO_ROOT, models_dir
from app.vision.pipeline import PipelineSettings, VideoSource, _Capture
from app.vision.pose import RULES_CONF_CAP, MediaPipePose, classify_posture
from app.vision.restraint import (
    OnnxRestraintClassifier,
    PlaceholderRestraintClassifier,
    create_restraint_classifier,
)
from app.vision.taxonomy_map import map_coco_label
from app.vision.tracking import IouTracker, TrackInput

FAST = PipelineSettings(max_process_fps=200.0)
PERSON = Detection("person", 0, 0.9, (30.0, 110.0, 150.0, 300.0))  # inside C1-R1-S1 at 640x360


class SpyAnnotate:
    """Wraps pipeline.annotate_jpeg to capture what the pipeline asked to render."""

    def __init__(self, monkeypatch):
        self.calls: list[dict] = []
        real = pipeline_mod.annotate_jpeg

        def spy(frame, calib, boxes, **kw):
            self.calls.append({"frame": frame.copy(), "boxes": boxes, **kw})
            return real(frame, calib, boxes, **kw)

        monkeypatch.setattr(pipeline_mod, "annotate_jpeg", spy)


class ScriptedDetector:
    """Returns detections[i] on the i-th call (last entry repeats)."""

    name = "scripted"
    version = "test"
    available = True
    error = None

    def __init__(self, script):
        self.script = script
        self.calls = 0

    def detect(self, frame):
        d = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return list(d)


def _source(ride_config, path, detector, **kw):
    from app.vision.pose import BBoxHeuristicPose

    return VideoSource(ride_config, "platform_cam_1", str(path), detector=detector, pose=BBoxHeuristicPose(),
                       settings=kw.pop("settings", FAST), **kw)  # fmt: skip


def _offline(ride_config, detector):
    """VideoSource without a capture thread ("sample:.." is rejected); frames fed to _process."""
    from app.vision.pose import BBoxHeuristicPose

    return VideoSource(ride_config, "platform_cam_1", "sample:..", detector=detector, pose=BBoxHeuristicPose(),
                       settings=FAST)  # fmt: skip


def _noise(w=640, h=360, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


# ---------------------------------------------------------------- C1 privacy


def test_c1_full_frame_pixelation_when_detector_unavailable(ride_config, monkeypatch):
    spy = SpyAnnotate(monkeypatch)
    vs = _offline(ride_config, UnavailableDetector("no weights"))
    try:
        frame = _noise()
        sf = vs._process(frame, 0.0, 0.0, time.monotonic())
        call = spy.calls[-1]
        assert call["face_blur"] is True and call["full_frame_privacy"] is True
        img = cv2.imdecode(np.frombuffer(sf.annotated_jpeg, np.uint8), cv2.IMREAD_COLOR)
        # A patch inside one pixelation block (and inside seat S2, away from overlay lines) has no detail.
        patch_in = frame[132:151, 217:236].astype(float)
        patch_out = img[132:151, 217:236].astype(float)
        assert patch_in.std(axis=(0, 1)).min() > 50 and patch_out.std(axis=(0, 1)).max() < 8
    finally:
        vs.close()


def test_c1_render_full_frame_privacy_labels_frame():
    frame = _noise(320, 240)
    out = render_annotated(frame, None, [], hud_lines=[], face_blur=True, full_frame_privacy=True)
    ref = pixelate_full_frame(frame)
    assert np.abs(out[60:120, 60:200].astype(int) - ref[60:120, 60:200].astype(int)).max() == 0
    assert "full-frame pixelation" in FULL_FRAME_PRIVACY_TEXT and "no person detector" in FULL_FRAME_PRIVACY_TEXT
    # privacy flag is ignored when face blur is configured off
    plain = render_annotated(frame, None, [], hud_lines=[], face_blur=False, full_frame_privacy=True)
    assert np.array_equal(plain[60:120, 60:200], frame[60:120, 60:200])


def test_c1_blur_covers_tracks_not_updated_this_frame_and_low_conf_persons(ride_config, monkeypatch):
    spy = SpyAnnotate(monkeypatch)
    low = Detection("person", 0, 0.15, (400.0, 50.0, 470.0, 250.0))  # below person_min_conf 0.3
    det = ScriptedDetector([[PERSON], [PERSON], [low]])  # frame 3: tracked person missed, faint person seen
    vs = _offline(ride_config, det)
    try:
        for i in range(3):
            sf = vs._process(_noise(seed=i), i / 10, i / 10, time.monotonic())
        blur = spy.calls[-1]["blur_boxes"]
        bboxes = [b.bbox for b in blur]
        assert PERSON.bbox in bboxes, "track not re-detected this frame must still be blurred (last bbox)"
        assert low.bbox in bboxes, "raw person detection >= 0.1 must be blurred"
        # the faint person is blurred but never tracked / reported
        assert all(p.confidence >= 0.3 for p in sf.observation.persons)
        assert spy.calls[-1]["full_frame_privacy"] is False
    finally:
        vs.close()


def test_c1_a_faint_person_next_to_their_own_lost_track_is_blurred_where_they_are_now(ride_config, monkeypatch):
    """Seated, missed for one frame, then standing up with a low score. The old place covers half of the new box, and
    the new face stayed sharp until the lost track was gone."""
    spy = SpyAnnotate(monkeypatch)
    sitting = Detection("person", 0, 0.8, (100.0, 200.0, 300.0, 470.0))
    standing = Detection("person", 0, 0.2, (120.0, 75.0, 310.0, 470.0))
    vs = _offline(ride_config, ScriptedDetector([[sitting]] * 4 + [[]] + [[standing]] * 3))
    try:
        for i in range(8):
            vs._process(_noise(640, 480, seed=i), i / 10, i / 10, time.monotonic())
            if i >= 5:
                boxes = [b.bbox for b in spy.calls[-1]["blur_boxes"]]
                assert standing.bbox in boxes and sitting.bbox in boxes
    finally:
        vs.close()


def test_c1_a_person_found_inside_the_box_of_another_one_is_blurred_too(ride_config, monkeypatch):
    """The tiled pass for crowds finds them, and the merge takes them for a part of the bigger person."""
    spy = SpyAnnotate(monkeypatch)
    big = Detection("person", 0, 0.9, (100.0, 100.0, 500.0, 470.0))
    small = Detection("person", 0, 0.8, (380.0, 230.0, 480.0, 460.0))
    monkeypatch.setattr("app.vision.pipeline.tiled_detect", lambda *a: [big, small])
    vs = _offline(ride_config, ScriptedDetector([[big]]))
    vs.settings = dataclasses.replace(vs.settings, tiled_inference="on")
    try:
        sf = vs._process(_noise(640, 480), 0.0, 0.0, time.monotonic())
        boxes = [b.bbox for b in spy.calls[-1]["blur_boxes"]]
        assert boxes == [big.bbox, small.bbox]
        assert len(sf.observation.persons) <= 1  # only the blur changes
    finally:
        vs.close()


def test_c1_blur_overlay_states_count_and_limitation():
    frame = np.full((240, 640, 3), 120, np.uint8)
    persons = [AnnotationBox((10, 10, 60, 200), "person", 0.9, "p1", "person"),
               AnnotationBox((200, 10, 260, 200), "person", 0.2, None, "person")]  # fmt: skip
    captured: list[str] = []
    import app.vision.annotation as ann

    real_put = ann._put

    def put(img, text, *a, **k):
        captured.append(text)
        return real_put(img, text, *a, **k)

    orig = ann._put
    ann._put = put
    try:
        render_annotated(frame, None, [], hud_lines=[], face_blur=True, blur_boxes=persons)
    finally:
        ann._put = orig
    line = next(t for t in captured if "blur:" in t)
    assert "2 regions" in line and "detected persons only" in line and "NOT blurred" in line


def test_c1_detector_keeps_low_score_persons_for_blur_only():
    raw = np.zeros((1, 3549, 85), np.float32)
    raw[0, 500, :4] = (0.5, 0.5, 1.0, 1.0)
    raw[0, 500, 4], raw[0, 500, 5] = 1.0, 0.15  # person @ 0.15
    raw[0, 900, :4] = (0.5, 0.5, 1.0, 1.0)
    raw[0, 900, 4], raw[0, 900, 5 + 67] = 1.0, 0.15  # cell phone @ 0.15 -> dropped
    dets = postprocess(decode_yolox(raw, (416, 416)), 1.0, (416, 416), score_threshold=0.3, person_score_threshold=0.1)
    assert [d.label for d in dets] == ["person"]


# ---------------------------------------------------------------- H1 posture


SEAT = np.array([[40, 200], [330, 200], [330, 620], [40, 620]], np.float32)


def _kps(dx=0.0):
    k = lambda n, x, y: Keypoint(name=n, x=x + dx, y=y, confidence=0.99)  # noqa: E731
    return [k("nose", 185, 260), k("left_shoulder", 140, 330), k("right_shoulder", 230, 330),
            k("left_elbow", 130, 420), k("right_elbow", 240, 420), k("left_wrist", 150, 500),
            k("right_wrist", 220, 500), k("left_hip", 150, 520), k("right_hip", 220, 520)]  # fmt: skip


def test_h1_high_visibility_keypoints_never_exceed_cap():
    p, c, d = classify_posture((90, 220, 280, 610), SEAT, _kps(), method="mediapipe")
    assert p == Posture.UPRIGHT and c == pytest.approx(RULES_CONF_CAP) and c < 0.8
    assert d["posture_method"] == "mediapipe-keypoints+rules (unevaluated)"


def test_h1_neighbours_keypoints_rejected():
    # Pose landmarker grabbed the person in the next seat: hips are outside this seat.
    p, c, d = classify_posture((90, 220, 280, 610), SEAT, _kps(dx=400), method="mediapipe")
    assert p == Posture.UNKNOWN and c == 0.0
    assert "outside seat polygon" in d["keypoints_rejected"]


def test_h1_standing_rider_hips_above_seat_still_accepted():
    kps = [kp.model_copy(update={"y": kp.y - 400}) for kp in _kps()]
    p, c, _ = classify_posture((90, -200, 280, 620), SEAT, kps, method="mediapipe")
    assert p == Posture.STANDING and c <= RULES_CONF_CAP


def test_h1_pose_crop_padding_reduced():
    import inspect

    assert inspect.signature(MediaPipePose.__init__).parameters["pad"].default <= 0.05


# ---------------------------------------------------------------- M1 annotation of "EMPTY"


def test_m1_low_conf_empty_drawn_as_unknown(ride_config, monkeypatch):
    spy = SpyAnnotate(monkeypatch)
    vs = _offline(ride_config, ScriptedDetector([[]]))
    try:
        sf = vs._process(_noise(), 0.0, 0.0, time.monotonic())
        states = spy.calls[-1]["seat_states"]
        assert set(states.values()) == {"UNKNOWN (no person detected 0.60)"}
        assert all(s.occupancy == Occupancy.EMPTY and s.occupancy_conf == pytest.approx(0.6) for s in sf.observation.seats)
    finally:
        vs.close()


# ---------------------------------------------------------------- M2 / M3 articles + taxonomy


def test_m2_cup_bottle_flicker_confirms_one_track(ride_config):
    box = (200.0, 300.0, 240.0, 350.0)
    cup, bottle = Detection("cup", 41, 0.7, box), Detection("bottle", 39, 0.6, box)
    vs = _offline(ride_config, ScriptedDetector([[cup], [bottle], [cup], [bottle]]))
    try:
        arts = []
        for i in range(4):
            arts = vs._process(_noise(seed=i), i / 10, i / 10, time.monotonic()).observation.articles
        (a,) = arts
        assert a.article_class == ArticleClass.BOTTLE and a.track_hint == "O-1"
        assert a.raw_label == "cup"  # confidence-weighted vote: cup 1.4 vs bottle 1.2
        assert a.raw_confidence == pytest.approx(0.6)  # this frame's raw detection
        assert a.confidence == pytest.approx(map_detector_label("bottle", 0.6)[1])
    finally:
        vs.close()


def test_m2_tracker_votes_raw_label():
    tr = IouTracker("o", min_hits=1)
    tr.update([TrackInput((0, 0, 10, 10), 0.4, "BOTTLE", vote_label="cup")])
    tr.update([TrackInput((0, 0, 10, 10), 0.9, "BOTTLE", vote_label="bottle")])
    (t,) = tr.visible()
    assert t.track_id == "o1" and t.voted_label == "bottle"


def test_m2_class_agnostic_nms_within_article_class():
    raw = np.zeros((1, 3549, 85), np.float32)
    idx = 20 * 52 + 20
    for i, cid, score in ((idx, 41, 0.8), (idx + 1, 39, 0.7)):  # cup and bottle on (nearly) one box
        raw[0, i, :4] = (0.5 if i == idx else -0.5, 0.5, np.log(4.0), np.log(6.0))
        raw[0, i, 4], raw[0, i, 5 + cid] = 1.0, score
    dets = postprocess(decode_yolox(raw, (416, 416)), 1.0, (416, 416))
    assert [d.label for d in dets] == ["cup"]


def test_m3_single_taxonomy_source():
    for label in COCO_CLASSES:
        cls, conf = map_detector_label(label, 0.8)
        mapped = map_coco_label(label, 0.8)
        assert mapped == (None if cls is None else (cls, conf))
        assert (label in ARTICLE_LABELS) == (cls is not None)
    assert "person" in STATION_LABELS and "tie" in ARTICLE_LABELS  # loose_articles maps tie -> CLOTHING
    assert map_coco_label("cup", 1.0)[1] < 1.0  # related-mapping penalty from loose_articles


# ---------------------------------------------------------------- M4 calibration mismatch


def _cam43():
    return CameraConfig.model_validate(dict(
        camera_id="c", name="c", kind="video", width=1280, height=720,
        seat_regions={"S": [(40, 200), (330, 200), (330, 620), (40, 620)]},
    ))  # fmt: skip


def test_m4_aspect_mismatch_flag():
    assert not CameraCalibration(_cam43(), 640, 360).aspect_mismatch
    assert not CameraCalibration(_cam43(), 1278, 720).aspect_mismatch  # 0.16 % rounding
    cal = CameraCalibration(_cam43(), 640, 480)
    assert cal.aspect_mismatch
    assert cal.mismatch_message().startswith("calibration resolution mismatch (frame 640x480 vs config 1280x720")


def test_m4_pipeline_degraded_and_seats_unverifiable(ride_config, tmp_path):
    path = write_test_video(tmp_path / "43.avi", n_frames=30, size=(640, 480))
    vs = _source(ride_config, path, ScriptedDetector([[PERSON]]))
    try:
        t0 = time.monotonic()
        f = None
        while time.monotonic() - t0 < 6:
            f = vs.next_frame(time.time())
            if f is not None and f.observation.seats:
                break
            time.sleep(0.01)
        obs = f.observation
        assert obs.health.status == CameraStatus.DEGRADED
        assert "calibration resolution mismatch (frame 640x480 vs config 1280x720" in obs.health.error
        assert all(s.occluded and s.occlusion_fraction == 1.0 for s in obs.seats)
        assert all(s.occupancy == Occupancy.UNKNOWN and s.detail["calibration"] == "calibration mismatch" for s in obs.seats)
    finally:
        vs.close()


# ---------------------------------------------------------------- M5 model verification


def test_m5_real_weights_verified_and_versioned_from_table():
    if not (models_dir() / "yolox_nano.onnx").is_file():
        pytest.skip("yolox_nano.onnx not downloaded")
    st = vision_status()
    assert st["model_available"] is True and st["model_verified"] is True
    assert st["model_version"] == model_table.BY_FILENAME["yolox_nano.onnx"].version


def test_m5_corrupt_file_not_loaded(tmp_path):
    (tmp_path / "yolox_nano.onnx").write_bytes(b"\0" * 3_659_407)  # right size, wrong bytes
    d = create_detector(tmp_path)
    assert d.available is False and "failed verification" in d.error and "sha256" in d.error
    assert vision_status(tmp_path)["model_available"] is False


def test_m5_create_detector_falls_back_on_load_failure(tmp_path, monkeypatch):
    import app.vision.detectors as dmod

    (tmp_path / "yolox_nano.onnx").write_bytes(b"nano")
    (tmp_path / "yolox_s.onnx").write_bytes(b"s")
    monkeypatch.setattr(dmod, "verify_cached", lambda p, spec: None)  # pretend both verify

    class FakeYolox:
        def __init__(self, path, *, name, version, **kw):
            if path.name == "yolox_nano.onnx":
                raise RuntimeError("bad opset")
            self.name, self.version, self.available, self.error, self.notes = name, version, True, None, []

    monkeypatch.setattr(dmod, "YoloxOnnxDetector", FakeYolox)
    det = create_detector(tmp_path)
    assert det.available and det.name == "yolox-s-onnx" and det.version == "0.1.1rc0"
    assert "fell back to yolox_s.onnx" in det.notes[0] and "bad opset" in det.notes[0]


@pytest.mark.parametrize("filename", ["yolox_nano.onnx", "pose_landmarker_lite.task"])
def test_m5_file_swapped_between_check_and_load_is_refused(tmp_path, monkeypatch, filename):
    """The check passed, then the file was replaced: the bytes that are loaded are checked again."""
    import app.vision.detectors as dmod
    import app.vision.pose as pmod

    real = models_dir() / filename
    if not real.is_file():
        pytest.skip(f"{filename} not downloaded")
    if filename.endswith(".task"):
        pytest.importorskip("mediapipe")
    mod, create = (dmod, dmod.create_detector) if filename.endswith(".onnx") else (pmod, pmod.create_pose_estimator)
    f = tmp_path / filename
    f.write_bytes(real.read_bytes())
    ok = create(tmp_path)
    assert ok.available  # untouched file: loads
    getattr(ok, "close", lambda: None)()

    data = bytearray(real.read_bytes())
    data[len(data) // 2] ^= 1  # one changed weight: same size, still a working model
    f.write_bytes(data)
    monkeypatch.setattr(mod, "verify_cached", lambda p, spec: None)  # the earlier check said "fine"
    bad = create(tmp_path)
    assert not bad.available and "changed after it was checked" in bad.error


def test_status_names_the_belt_model_only_when_its_file_is_there(tmp_path):
    assert vision_status(tmp_path)["belt_model"] == "none"
    (tmp_path / "belt_classifier.onnx").write_bytes(b"x")
    assert vision_status(tmp_path)["belt_model"] == "onnx:belt_classifier.onnx"


def test_m5_unverified_allowed_only_by_env(tmp_path, monkeypatch):
    (tmp_path / "yolox_nano.onnx").write_bytes(b"x")
    monkeypatch.setenv(model_table.ALLOW_UNVERIFIED_ENV, "1")
    st = vision_status(tmp_path)
    assert st["model_version"] == "unverified" and st["model_verified"] is False


# ---------------------------------------------------------------- M6 seat assignment


def test_m6_standing_person_in_front_of_car_is_not_rider():
    cal = CameraCalibration(_cam43(), 1280, 720)
    # Large person on the platform in front of the seat: box covers the whole seat,
    # feet at y=715, below the seat polygon (y 200..620).
    big = (20, 150, 360, 715)
    assert overlap_fraction(big, cal.seat_polygons["S"]) == pytest.approx(1.0)  # the old score
    assert cal.assign_seats([("p1", big)]) == {}
    # A seated rider (bottom-centre inside the seat) is still assigned.
    assert cal.assign_seats([("p2", (60, 250, 300, 600))])["S"][0] == "p2"


def test_m6_seat_overlap_divides_by_seat_area():
    poly = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.float32)
    assert seat_overlap_fraction((10, 10, 30, 30), poly) == pytest.approx(0.04)
    assert seat_overlap_fraction((-50, -50, 150, 150), poly) == pytest.approx(1.0)


# ---------------------------------------------------------------- L1 dropped vs skipped


def test_l1_lost_and_budget_skipped_split(ride_config):
    vs = _offline(ride_config, ScriptedDetector([[]]))
    try:
        vs._account_seen(1)
        vs._last_seq = 1  # processed
        vs._account_seen(2)  # seen, not processed (budget)
        vs._account_seen(5)  # 3, 4 never seen -> lost; 2 superseded unprocessed -> skipped
        assert vs.dropped_frames == 2 and vs.skipped_frames == 1
    finally:
        vs.close()


# ---------------------------------------------------------------- L2 capture robustness


class FakeCap:
    def __init__(self, reads):
        self.reads = list(reads)  # True = frame, False = failed read, Exception = raise, Event = block
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return 30.0

    def set(self, *a):
        return True

    def read(self):
        item = self.reads.pop(0) if self.reads else False
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, threading.Event):
            item.wait(5)
            return False, None
        return (True, np.zeros((8, 8, 3), np.uint8)) if item else (False, None)

    def release(self):
        self.released = True


def _cap(reads, **kw):
    fake = FakeCap(reads)
    c = _Capture("webcam", 0, False, time.monotonic, retry_wait_s=0.001, **kw)
    c._make_capture = lambda *a: fake
    return c, fake


def test_l2_transient_webcam_failures_tolerated():
    c, fake = _cap([True, False, False, True, True], read_retries=3)
    c.run()  # synchronous: ends when the script runs out (> retries consecutive failures)
    assert c.seq == 3 and c.transient_failures == 2
    assert c.failed and "consecutive failed reads" in c.error and fake.released


def test_l2_exception_text_recorded():
    c, fake = _cap([True, OSError("USB device gone")])
    c.run()
    assert c.failed and "OSError" in c.error and "USB device gone" in c.error and fake.released


def test_l2_failed_capture_reports_failed_health(ride_config, monkeypatch):
    fake = FakeCap([True] + [False] * 10)
    monkeypatch.setattr(_Capture, "_make_capture", lambda self, *a: fake)
    vs = VideoSource(ride_config, "platform_cam_1", "webcam:0", detector=ScriptedDetector([[]]),
                     settings=PipelineSettings(max_process_fps=200.0, webcam_read_retries=2, webcam_retry_wait_s=0.001))  # fmt: skip
    try:
        t0 = time.monotonic()
        failed = None
        while time.monotonic() - t0 < 5 and failed is None:
            f = vs.next_frame(time.time())
            if f is not None and f.observation.health.status == CameraStatus.FAILED:
                failed = f
            time.sleep(0.01)
        assert failed is not None and "consecutive failed reads" in failed.observation.health.error
    finally:
        vs.close()


def test_l2_stop_releases_capture_if_thread_hangs():
    block = threading.Event()
    c, fake = _cap([True, block], join_timeout_s=0.2)
    c.start()
    t0 = time.monotonic()
    while c.seq < 1 and time.monotonic() - t0 < 3:
        time.sleep(0.01)
    c.stop()
    try:
        assert fake.released and "did not stop" in c.error
    finally:
        block.set()
        c.join(2)


# ---------------------------------------------------------------- L3 / L4


def test_l3_unmeasurable_seat_occlusion_fails_safe():
    umap = np.zeros((9, 16), bool)
    tiny = np.array([[1, 1], [3, 1], [3, 3], [1, 3]], np.float32)  # no grid centre inside
    assert VideoSource._seat_occlusion(umap, tiny, 160 / 640, 10) == (1.0, False)
    big = np.array([[0, 0], [640, 0], [640, 360], [0, 360]], np.float32)
    assert VideoSource._seat_occlusion(umap, big, 160 / 640, 10) == (0.0, True)


def test_l4_train_not_asserted_present(ride_config):
    vs = _offline(ride_config, ScriptedDetector([[]]))
    try:
        t = vs._process(_noise(), 0.0, 0.0, time.monotonic()).observation.train
        assert (t.present, t.aligned, t.confidence) == (False, False, 0.0)
    finally:
        vs.close()


# ---------------------------------------------------------------- L6 eval labelling


def _load_eval(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_l6_score_video_labels_and_occupancy():
    sv = _load_eval("ctd_score_video", "eval/score_video.py")
    assert sv.METRIC_LABEL == "confirmed-track P/R (not raw detector P/R)"
    seat = types.SimpleNamespace(occupancy=Occupancy.EMPTY, occupancy_conf=0.6)
    assert sv.predicted_occupancy(seat, 0.7) == "UNKNOWN"
    assert sv.predicted_occupancy(types.SimpleNamespace(occupancy=Occupancy.EMPTY, occupancy_conf=0.9), 0.7) == "EMPTY"
    assert sv.predicted_occupancy(None, 0.7) == "NO_OBSERVATION"


def test_l6_cv_bench_does_not_claim_pose_cost_without_riders():
    sys.path.insert(0, str(REPO_ROOT / "eval"))
    try:
        from lib.cv_bench import pose_cost_note
    finally:
        sys.path.remove(str(REPO_ROOT / "eval"))
    assert "NOT exercised" in pose_cost_note("mediapipe", 0)
    assert "ran on 3" in pose_cost_note("mediapipe", 3)


# ---------------------------------------------------------------- L7 restraint output shape


def _fake_ort(monkeypatch, out_shape):
    class Sess:
        def __init__(self, *a, **k):
            pass

        def get_inputs(self):
            return [types.SimpleNamespace(name="input")]

        def run(self, _names, feeds):
            return [np.zeros(out_shape, np.float32)]

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=Sess))


def test_l7_restraint_wrong_output_shape_unavailable(tmp_path, monkeypatch):
    (tmp_path / "restraint_classifier.onnx").write_bytes(b"\x3a\x00")  # minimal ModelProto (empty graph): passes onnx_guard
    _fake_ort(monkeypatch, (1, 3))
    clf = create_restraint_classifier(tmp_path)
    assert isinstance(clf, PlaceholderRestraintClassifier)
    assert "expected 4 classes" in clf.detail()["restraint_model_error"]


def test_l7_restraint_four_class_output_accepted(tmp_path, monkeypatch):
    (tmp_path / "restraint_classifier.onnx").write_bytes(b"\x3a\x00")  # minimal ModelProto (empty graph): passes onnx_guard
    _fake_ort(monkeypatch, (1, 4))
    assert isinstance(create_restraint_classifier(tmp_path), OnnxRestraintClassifier)


# ---------------------------------------------------------------- L8 pinned, versioned URLs


def test_l8_model_urls_versioned_and_shared_with_download_script():
    for m in model_table.MODELS:
        assert "/latest/" not in m.url
    assert "/float16/1/" in model_table.BY_FILENAME["pose_landmarker_lite.task"].url
    dm = _load_eval("ctd_download_models", "scripts/download_models.py")
    assert [m.filename for m in dm.MODELS] == [m.filename for m in model_table.MODELS]
    assert [m.sha256 for m in dm.MODELS] == [m.sha256 for m in model_table.MODELS]


def test_l8_download_mismatch_message_and_allow_unpinned(tmp_path, monkeypatch, capsys):
    dm = _load_eval("ctd_download_models2", "scripts/download_models.py")
    spec = dm.ModelSpec("x.bin", "https://example.invalid/x.bin", 3, "0" * 64, "test", False, "x", "1")

    class Resp:
        def __init__(self):
            self.data = [b"abc", b""]

        def read(self, n):
            return self.data.pop(0)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(dm.urllib.request, "urlopen", lambda req, timeout: Resp())
    with pytest.raises(RuntimeError, match="--allow-unpinned"):
        dm.download(spec, tmp_path)
    assert not (tmp_path / "x.bin").exists()
    dm.download(spec, tmp_path, allow_unpinned=True)
    assert (tmp_path / "x.bin").read_bytes() == b"abc"
    assert "WARNING" in capsys.readouterr().out
