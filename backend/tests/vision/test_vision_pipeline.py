"""VideoSource end-to-end on generated temp videos with an injected fake detector.
No network, no webcam, no model weights needed."""

from __future__ import annotations

import time

import pytest

from app.domain.interfaces import FrameSource
from app.domain.models import (
    ArticleClass,
    BeltState,
    CameraStatus,
    EvidenceSource,
    Occupancy,
    RestraintState,
    RunMode,
    StationState,
)
from app.vision.detectors import Detection, UnavailableDetector
from app.vision.pipeline import (
    PipelineSettings,
    VideoSource,
    lighting_score,
    resolve_source,
    uniform_block_map,
)
from app.vision.pose import BBoxHeuristicPose

PERSON = Detection("person", 0, 0.9, (30.0, 110.0, 150.0, 300.0))  # inside C1-R1-S1 at 640x360
PHONE = Detection("cell phone", 67, 0.8, (200.0, 320.0, 230.0, 350.0))
FAST = PipelineSettings(max_process_fps=200.0)


def make_source(ride_config, path, detector, loop=True, **kw):
    return VideoSource(
        ride_config, "platform_cam_1", str(path), loop=loop, detector=detector,
        pose=BBoxHeuristicPose(), settings=kw.pop("settings", FAST), **kw,
    )  # fmt: skip


def poll(src, pred, timeout=6.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        f = src.next_frame(time.time())
        if f is not None and pred(f):
            return f
        time.sleep(0.01)
    raise AssertionError("condition not met before timeout")


def test_video_source_implements_frame_source(ride_config, test_video, fake_detector):
    src = make_source(ride_config, test_video, fake_detector())
    try:
        assert isinstance(src, FrameSource)
        assert src.mode == RunMode.VIDEO
        assert src.source_version == "fake-detector/test+bytetrack-lite/1"
    finally:
        src.close()


def test_pipeline_produces_model_inference_observation(ride_config, test_video, fake_detector):
    det = fake_detector([PERSON, PHONE])
    src = make_source(ride_config, test_video, det)
    try:
        f = poll(src, lambda f: any(s.occupancy == Occupancy.OCCUPIED for s in f.observation.seats))
        obs = f.observation
        assert obs.source == EvidenceSource.MODEL_INFERENCE and obs.mode == RunMode.VIDEO
        assert obs.camera_id == "platform_cam_1"
        seats = {s.seat_id: s for s in obs.seats}
        assert set(seats) == {"C1-R1-S1", "C1-R1-S2", "C1-R2-S1", "C1-R2-S2"}  # only calibrated seats
        s1 = seats["C1-R1-S1"]
        assert s1.occupancy_conf == pytest.approx(0.9)
        assert s1.rider_track_id == "P-1"
        # geometry is reported in CameraConfig space (1280x720), frame was 640x360
        assert s1.rider_bbox.x1 == pytest.approx(60) and s1.rider_bbox.y2 == pytest.approx(600)
        assert s1.restraint == RestraintState.UNKNOWN and s1.restraint_conf == 0.0
        # The locally trained model may be present in models/; ungated it still reports UNKNOWN here.
        assert s1.detail["restraint_model"] in ("placeholder-unknown", "onnx:restraint_classifier.onnx")
        assert s1.detail["posture_method"] == "bbox-heuristic" and s1.posture_conf <= 0.6
        assert s1.belt == BeltState.NOT_VISIBLE
        assert seats["C1-R2-S2"].occupancy == Occupancy.EMPTY
        # Detector "saw nobody" stays below occupancy_min_conf so the domain reports UNKNOWN, not EMPTY.
        assert seats["C1-R2-S2"].occupancy_conf == pytest.approx(0.6)
        assert seats["C1-R2-S2"].occupancy_conf < 0.7
        assert all(s.source == EvidenceSource.MODEL_INFERENCE for s in obs.seats)
        # article mapped with raw label preserved, track id as hint
        (art,) = obs.articles
        assert art.article_class == ArticleClass.PHONE and art.raw_label == "cell phone"
        assert art.raw_confidence == pytest.approx(0.8) and art.track_hint == "O-1"
        assert art.bbox.x1 == pytest.approx(400)
        assert obs.gates == []
        # L4: the train is not observed by this camera -> not asserted present.
        assert obs.train.present is False and obs.train.aligned is False and obs.train.confidence == 0.0
        h = obs.health
        assert h.model_available is True and h.model_name == "fake-detector"
        assert h.status in (CameraStatus.OK, CameraStatus.DEGRADED)
        assert h.inference_latency_ms >= 0 and h.frame_timestamp <= time.time() + 0.01
        assert f.annotated_jpeg and f.annotated_jpeg[:2] == b"\xff\xd8"
        assert obs.loading_complete is False
    finally:
        src.close()


def test_tentative_person_makes_seat_unknown_not_empty(ride_config, test_video, fake_detector):
    src = make_source(ride_config, test_video, fake_detector([PERSON]))
    try:
        f = poll(src, lambda f: len(f.observation.seats) > 0)
        s1 = next(s for s in f.observation.seats if s.seat_id == "C1-R1-S1")
        assert s1.occupancy == Occupancy.UNKNOWN  # first frame: track not yet confirmed
    finally:
        src.close()


def test_non_seated_person_reported_with_unknown_role(ride_config, test_video, fake_detector):
    walker = Detection("person", 0, 0.85, (0.0, 200.0, 18.0, 359.0))  # restricted left edge
    src = make_source(ride_config, test_video, fake_detector([walker]))
    try:
        f = poll(src, lambda f: len(f.observation.persons) > 0)
        (p,) = f.observation.persons
        assert p.role.value == "UNKNOWN" and p.gesture.value == "NONE"
        assert p.bbox.y2 == pytest.approx(718)
    finally:
        src.close()


def test_begin_checks_and_sim_only_commands(ride_config, test_video, fake_detector):
    src = make_source(ride_config, test_video, fake_detector())
    try:
        assert src.apply_control({"type": "inject_fault", "fault": "x"}, 0.0)["ok"] is False
        assert src.apply_control({"type": "resolve_article", "object_id": "o1"}, 0.0)["ok"] is False
        assert src.apply_control({"type": "begin_checks"}, 0.0)["ok"] is True
        f = poll(src, lambda f: True)
        assert f.observation.loading_complete is True
        src.on_station_state(StationState.DISPATCHING, 1.0)
        assert src.loading_complete is False
        assert src.apply_control({"type": "operator_action", "action_type": "BEGIN_CHECKS"}, 0.0)["ok"] is True
        assert src.loading_complete is True
    finally:
        src.close()


def test_unavailable_detector_reports_model_unavailable(ride_config, test_video):
    src = make_source(ride_config, test_video, UnavailableDetector("no weights"))
    try:
        f = poll(src, lambda f: True)
        h = f.observation.health
        assert h.model_available is False
        assert "download_models.py" in (h.error or "")
        # L5: without a model no seat is claimed EMPTY at all: UNKNOWN / 0.0
        assert f.observation.seats
        assert all(s.occupancy == Occupancy.UNKNOWN and s.occupancy_conf == 0.0 for s in f.observation.seats)
        assert all(s.detail["reason"] == "person detector unavailable" for s in f.observation.seats)
        assert src.source_version.startswith("no-detector/none")
    finally:
        src.close()


def test_stale_when_frames_stop(ride_config, short_video, fake_detector):
    src = make_source(ride_config, short_video, fake_detector(), loop=False)
    try:
        poll(src, lambda f: f.observation.health.status != CameraStatus.STALE)
        saw_none = False
        t0 = time.monotonic()
        stale = None
        while time.monotonic() - t0 < 6.0:
            f = src.next_frame(time.time())
            if f is None:
                saw_none = True
            elif f.observation.health.status == CameraStatus.STALE:
                stale = f
                break
            time.sleep(0.02)
        assert saw_none, "no-new-frame must return None so freshness logic sees a dead feed"
        assert stale is not None
        assert stale.observation.seats == []
        assert time.time() - stale.observation.health.frame_timestamp > 0.5
    finally:
        src.close()


def test_missing_file_reports_failed(ride_config, tmp_path, fake_detector):
    src = make_source(ride_config, tmp_path / "nope.mp4", fake_detector())
    try:
        f = poll(src, lambda f: True, timeout=3.0)
        assert f.observation.health.status == CameraStatus.FAILED
        assert "not found" in f.observation.health.error
    finally:
        src.close()


def test_close_releases_and_stops(ride_config, test_video, fake_detector):
    src = make_source(ride_config, test_video, fake_detector())
    poll(src, lambda f: True)
    src.close()
    assert src.next_frame(time.time()) is None
    assert not src._capture.is_alive()


def test_downscales_large_frames(ride_config, tmp_path, fake_detector):
    from _vision_videos import write_test_video

    path = write_test_video(tmp_path / "big.avi", n_frames=20, size=(1920, 1080))
    seen = []

    class Spy(fake_detector):
        def detect(self, frame_bgr):
            seen.append(frame_bgr.shape)
            return []

    src = make_source(ride_config, path, Spy(), settings=PipelineSettings(max_process_fps=200.0, max_width=960))
    try:
        poll(src, lambda f: True)
        assert seen[0][1] == 960
    finally:
        src.close()


def test_resolve_source_variants():
    kind, path = resolve_source("sample:synthetic_station")
    assert kind == "file" and path.name == "synthetic_station.mp4"
    assert resolve_source("webcam:1") == ("webcam", 1)
    with pytest.raises(ValueError):
        resolve_source("sample:../etc/passwd")


def test_frame_quality_metrics():
    import numpy as np

    dark = np.full((90, 160), 10, np.uint8)
    assert lighting_score(dark) < 0.2
    assert lighting_score(np.full((90, 160), 120, np.uint8)) == 1.0
    covered = np.full((90, 160), 40, np.uint8)
    assert uniform_block_map(covered).mean() == 1.0
    noisy = np.random.default_rng(0).integers(0, 255, (90, 160)).astype(np.uint8)
    assert uniform_block_map(noisy).mean() == 0.0


# ---------------------------------------------------------------- decompression-bomb guard


def test_oversized_source_refused_from_header(ride_config, tmp_path, fake_detector):
    """A source over the resolution bound is refused before decoding: FAILED, nothing processed.
    Tiny bound + tiny clip keeps this fast (the real default is 4096 px / ~8.8 MP)."""
    from _vision_videos import write_test_video

    path = write_test_video(tmp_path / "bomb.avi", n_frames=5, size=(64, 48))
    det = fake_detector([PERSON])
    tiny = PipelineSettings(max_process_fps=200.0, max_source_width=32, max_source_height=32, max_source_pixels=1024)
    src = make_source(ride_config, path, det, settings=tiny)
    try:
        f = poll(src, lambda f: True, timeout=3.0)
        h = f.observation.health
        assert h.status == CameraStatus.FAILED
        assert "refused" in h.error and "64x48" in h.error and "header" in h.error
        assert f.observation.seats == []
        assert det.calls == 0
        assert src._capture.seq == 0  # no frame was ever handed to the pipeline
    finally:
        src.close()


@pytest.mark.parametrize("limits", [dict(max_source_width=40), dict(max_source_height=40), dict(max_source_pixels=2000)])
def test_each_source_bound_applies(ride_config, tmp_path, fake_detector, limits):
    from _vision_videos import write_test_video

    path = write_test_video(tmp_path / "b.avi", n_frames=3, size=(64, 48))
    src = make_source(ride_config, path, fake_detector(), settings=PipelineSettings(max_process_fps=200.0, **limits))
    try:
        f = poll(src, lambda f: True, timeout=3.0)
        assert f.observation.health.status == CameraStatus.FAILED and "refused" in f.observation.health.error
    finally:
        src.close()


def test_source_within_bounds_still_processed(ride_config, test_video, fake_detector):
    det = fake_detector()
    exact = PipelineSettings(max_process_fps=200.0, max_source_width=640, max_source_height=360,
                             max_source_pixels=640 * 360)  # fmt: skip
    src = make_source(ride_config, test_video, det, settings=exact)
    try:
        f = poll(src, lambda f: f.observation.seats != [])
        assert f.observation.health.status != CameraStatus.FAILED and det.calls >= 1
    finally:
        src.close()


def test_oversized_decoded_frame_dropped_when_header_lies(ride_config, monkeypatch, fake_detector):
    """Header reports nothing useful (0x0) but frames decode huge: the frame is dropped,
    never published, and the capture fails -> FAILED health."""
    import numpy as np

    from app.vision.pipeline import _Capture

    class LyingCap:
        released = False

        def isOpened(self):
            return True

        def get(self, prop):
            return 0.0  # unknown width/height/fps

        def set(self, *a):
            return True

        def read(self):
            return True, np.zeros((48, 64, 3), np.uint8)

        def release(self):
            self.released = True

    fake = LyingCap()
    monkeypatch.setattr(_Capture, "_make_capture", lambda self, *a: fake)
    det = fake_detector()
    tiny = PipelineSettings(max_process_fps=200.0, max_source_width=32, max_source_height=32, max_source_pixels=1024)
    src = VideoSource(ride_config, "platform_cam_1", "webcam:0", detector=det, pose=BBoxHeuristicPose(), settings=tiny)
    try:
        f = poll(src, lambda f: True, timeout=3.0)
        assert f.observation.health.status == CameraStatus.FAILED
        assert "decoded frame" in f.observation.health.error
        assert src._capture.seq == 0 and src._capture.frame is None and det.calls == 0
        assert fake.released
    finally:
        src.close()


def test_file_capture_requests_bounded_decoder_threads(ride_config, test_video, monkeypatch, fake_detector):
    import cv2

    from app.vision.pipeline import _Capture

    calls = []
    real = _Capture._make_capture

    def spy(self, *a):
        calls.append(a)
        return real(self, *a)

    monkeypatch.setattr(_Capture, "_make_capture", spy)
    src = make_source(ride_config, test_video, fake_detector(), settings=PipelineSettings(max_process_fps=200.0))
    try:
        poll(src, lambda f: True)
        assert calls and calls[0][1:] == (cv2.CAP_ANY, [cv2.CAP_PROP_N_THREADS, 2])
    finally:
        src.close()
