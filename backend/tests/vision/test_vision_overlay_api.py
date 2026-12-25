"""Vision overlay delivery: stream-hub coalescing, Run publishing (VIDEO only, <= 15 Hz,
newest only) and the HTTP / WebSocket surface (frame.jpg, MJPEG annotate=0, ws "vision")."""

from __future__ import annotations

import asyncio
import time

import cv2
import numpy as np
import pytest
from _overlay_fakes import PLATFORM_1, RIDER_A, FakePose, textured_frame
from conftest import FakeDetector
from fastapi.testclient import TestClient

from app.domain.models import RunMode, VisionOverlay
from app.main import AppSettings, create_app
from app.runtime import run as run_mod
from app.runtime.clock import ManualClock
from app.runtime.run_manager import RunManager, RunRequest
from app.runtime.stream import StreamClient
from app.vision.pipeline import PipelineSettings, VideoSource
from tests.api.fakes import FakeFactory, FakeSource


class VisionFakeSource(FakeSource):
    """FakeSource (VIDEO) whose frames come from a real offline VideoSource (fake detector,
    fake pose), so overlays / raw frames are the pipeline's real output."""

    def __init__(self, config, camera_id: str) -> None:
        super().__init__(RunMode.VIDEO, None)
        self.vs = VideoSource(
            config, camera_id, "sample:..", detector=FakeDetector([RIDER_A, PLATFORM_1]), pose=FakePose(),
            settings=PipelineSettings(max_process_fps=200.0, hand_crops_max=0, tiled_inference="off"),
        )  # fmt: skip
        self.n = 0

    def next_frame(self, now: float):
        if self.dead:
            return None
        self.n += 1
        sf = self.vs._process(textured_frame(), now, now, time.monotonic())
        self._last = sf
        return sf

    @property
    def latest_overlay(self):
        return self.vs.latest_overlay

    def latest_raw_jpeg(self):
        return self.vs.latest_raw_jpeg()

    def latest_annotated_jpeg(self):
        return self.vs.latest_annotated_jpeg()

    def close(self) -> None:
        self.vs.close()
        super().close()


class VisionFactory(FakeFactory):
    def __init__(self) -> None:
        super().__init__(vision_available=True)

    def create_source(self, config, mode, camera_id, scenario_id, video_source, seed):
        if mode != RunMode.VIDEO:
            return super().create_source(config, mode, camera_id, scenario_id, video_source, seed)
        src = VisionFakeSource(config, camera_id)
        self.sources.append(src)
        return src


# ---------------------------------------------------------------- stream hub


def test_stream_client_coalesces_vision_and_never_overflows_on_it():
    async def go():
        c = StreamClient(max_backlog=3)
        for i in range(50):
            c.put({"type": "vision", "data": {"frame_id": i}})
        c.put({"type": "event", "data": 1})
        c.put({"type": "snapshot", "data": "s1"})
        c.put({"type": "vision", "data": {"frame_id": 99}})
        c.put({"type": "snapshot", "data": "s2"})
        assert not c.overflowed
        got = [await c.get() for _ in range(c.qsize())]
        assert [m["type"] for m in got] == ["event", "vision", "snapshot"]
        assert got[1]["data"]["frame_id"] == 99 and got[2]["data"] == "s2"
        # events still overflow as before (backlog excludes coalesced types)
        for i in range(3):
            c.put({"type": "event", "data": i})
        c.put({"type": "vision", "data": {}})
        assert not c.overflowed
        c.put({"type": "event", "data": 4})
        assert c.overflowed

    asyncio.run(go())


# ---------------------------------------------------------------- run publishing


@pytest.fixture
def vision_manager(loaded_config):
    from app.storage.db import Database

    db = Database(":memory:")
    m = RunManager(loaded_config, db, factory=VisionFactory(),
                   clock_factory=lambda s: ManualClock(start=1000.0, speed=s), loop_enabled=False)  # fmt: skip
    yield m
    m.stop_run("test done")
    db.close()


def _capture(run):
    sent = []
    run._publish = sent.append
    run._stream_clients = lambda: 1
    return sent


def test_run_publishes_vision_overlay_per_new_frame_rate_limited(vision_manager, monkeypatch):
    m = vision_manager
    m.start_run(RunRequest(mode=RunMode.VIDEO, video_source="sample:clip"))
    sent = _capture(m.run)
    for _ in range(3):
        m.run._vision_sent.clear()  # pretend enough wall time passed
        m.run.clock.advance(0.1)
        m.tick()
    vis = [x for x in sent if x["type"] == "vision"]
    assert len(vis) == 3
    ov = VisionOverlay.model_validate(vis[-1]["data"])
    assert ov.frame_id == m.run.last_frame.observation.frame_id
    assert {t.track_id for t in ov.tracks} == {"P-1", "P-2"}
    # seat status is the evaluator's (FakeEvaluator has no seats -> pipeline's provisional value)
    assert all(s.status in ("UNKNOWN", "EMPTY") for s in ov.seats)
    # rate limit: never more than 15 vision messages in any 1-second window
    now = time.monotonic()
    m.run._vision_sent.extend([now] * 15)
    m.run.clock.advance(0.1)
    m.tick()
    assert len([x for x in sent if x["type"] == "vision"]) == 3
    m.run._vision_sent.clear()
    m.run._vision_sent.extend([now - 1.5] * 15)  # window expired
    m.run.clock.advance(0.1)
    m.tick()
    assert len([x for x in sent if x["type"] == "vision"]) == 4
    # no stream clients -> nothing built or sent
    m.run._stream_clients = lambda: 0
    before = len(sent)
    m.run._vision_sent.clear()
    m.run.clock.advance(0.1)
    m.tick()
    assert not [x for x in sent[before:] if x["type"] == "vision"]
    assert run_mod.VISION_MAX_HZ == 15.0


def test_run_does_not_republish_same_frame(vision_manager):
    m = vision_manager
    m.start_run(RunRequest(mode=RunMode.VIDEO, video_source="sample:clip"))
    sent = _capture(m.run)
    m.run.source.dead = True  # no new frames
    for _ in range(3):
        m.run._vision_sent.clear()
        m.run.clock.advance(0.1)
        m.tick()
    assert not [x for x in sent if x["type"] == "vision"]


def test_a_browser_opened_after_the_camera_died_gets_no_old_overlay(vision_manager):
    m = vision_manager
    m.start_run(RunRequest(mode=RunMode.VIDEO, video_source="sample:clip"))
    sent = _capture(m.run)
    watching = m.run._stream_clients
    m.run._stream_clients = lambda: 0
    for _ in range(3):
        m.run.clock.advance(0.1)
        m.tick()
    m.run._stream_clients = watching  # now somebody opens the page
    assert m.run.source.latest_overlay is not None  # the source still holds its last overlay
    m.run._publish_vision()  # what the next "camera failed" tick does
    assert not [x for x in sent if x["type"] == "vision"]


def test_simulator_runs_never_publish_vision(vision_manager):
    m = vision_manager
    m.start_run(RunRequest(mode=RunMode.SIMULATOR, scenario_id="all_clear"))
    sent = _capture(m.run)
    m.run.source.latest_overlay = object()  # even if a source had one
    for _ in range(3):
        m.run.clock.advance(0.1)
        m.tick()
    assert not [x for x in sent if x["type"] == "vision"]


# ---------------------------------------------------------------- HTTP / WS


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("CTD_ALLOWED_HOSTS", "testserver")
    settings = AppSettings(db_path=":memory:", autostart=False, loop_enabled=False, factory=VisionFactory(),
                           upload_dir=tmp_path / "uploads", frontend_dist=tmp_path / "nodist")  # fmt: skip
    with TestClient(create_app(settings)) as c:
        yield c


def _err(resp, status, code):
    assert resp.status_code == status, resp.text
    assert resp.json()["error"]["code"] == code


def test_frame_jpg_and_mjpeg_annotate_0(api):
    _err(api.get("/api/video/frame.jpg"), 404, "NOT_VIDEO_MODE")
    assert api.post("/api/runs", json={"mode": "VIDEO", "video_source": "sample:clip"}).status_code == 201
    m = api.app.state.ctx.manager
    m.tick()
    fid = m.run.last_frame.observation.frame_id
    raw = api.get("/api/video/frame.jpg?annotate=0")
    assert raw.status_code == 200 and raw.headers["content-type"] == "image/jpeg"
    assert raw.headers["x-frame-id"] == str(fid) and "no-store" in raw.headers["cache-control"]
    ann = api.get("/api/video/frame.jpg")
    assert ann.headers["x-frame-id"] == str(fid) and ann.content != raw.content
    # the raw frame is blurred at the rider's face centre
    img = cv2.imdecode(np.frombuffer(raw.content, np.uint8), cv2.IMREAD_COLOR)
    src = textured_frame()
    x1, y1, x2, y2 = RIDER_A.bbox
    cx, cy = int((x1 + x2) / 2), int(y1 + 0.08 * (y2 - y1))
    region = (slice(cy - 6, cy + 12), slice(cx - 12, cx + 12))
    assert img[region].astype(float).std(axis=(0, 1)).max() < 0.3 * src[region].astype(float).std(axis=(0, 1)).min()
    s = api.get("/api/video/stream.mjpg?annotate=0&max_frames=1")
    assert s.headers["content-type"].startswith("multipart/x-mixed-replace")
    assert f"X-Frame-Id: {fid}".encode() in s.content and raw.content in s.content
    s1 = api.get("/api/video/stream.mjpg?max_frames=1")
    assert f"X-Frame-Id: {fid}".encode() in s1.content and ann.content in s1.content
    assert api.get("/api/video/frame.jpg?annotate=2").status_code == 422


def test_annotate_0_refused_for_sources_without_raw_frames(tmp_path, monkeypatch):
    monkeypatch.setenv("CTD_ALLOWED_HOSTS", "testserver")
    settings = AppSettings(db_path=":memory:", autostart=False, loop_enabled=False,
                           factory=FakeFactory(vision_available=True), upload_dir=tmp_path / "u",
                           frontend_dist=tmp_path / "nodist")  # fmt: skip
    with TestClient(create_app(settings)) as c:
        assert c.post("/api/runs", json={"mode": "VIDEO", "video_source": "sample:clip"}).status_code == 201
        _err(c.get("/api/video/frame.jpg?annotate=0"), 409, "RAW_FRAMES_UNAVAILABLE")
        _err(c.get("/api/video/stream.mjpg?annotate=0"), 409, "RAW_FRAMES_UNAVAILABLE")
        r = c.get("/api/video/frame.jpg")  # annotated still works (falls back to the frame's JPEG)
        assert r.status_code == 200 and r.content.startswith(b"\xff\xd8")


def test_websocket_receives_vision_message(api):
    assert api.post("/api/runs", json={"mode": "VIDEO", "video_source": "sample:clip"}).status_code == 201
    m = api.app.state.ctx.manager
    with api.websocket_connect("/ws/stream") as ws:
        assert ws.receive_json()["type"] == "snapshot"
        m.run._vision_sent.clear()
        m.tick()
        kinds = []
        for _ in range(6):
            msg = ws.receive_json()
            kinds.append(msg["type"])
            if msg["type"] == "vision":
                ov = VisionOverlay.model_validate(msg["data"])
                assert ov.frame_id == m.run.last_frame.observation.frame_id
                assert ov.width == 640 and any(t.track_id == "P-1" for t in ov.tracks)
                break
        assert "vision" in kinds, kinds
