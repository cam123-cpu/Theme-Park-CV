"""VideoSource: OpenCV capture -> YOLOX detection -> IoU tracking -> seat calibration
-> pose/posture -> restraint (placeholder) -> FrameObservation (MODEL_INFERENCE).

Implements ``app.domain.interfaces.FrameSource`` for video mode.

Honesty rules baked in here (see docs/CV_PIPELINE.md):
* Restraint comes from the restraint classifier; the default placeholder always
  says UNKNOWN / 0.0. Belt likewise (belt.py: NOT_VISIBLE without a model; BUCKLED only once it
  passed its gate). No gates are observed. The train is NOT observed by this camera:
  present=False, aligned=False, confidence 0.0 (the domain reports train alignment UNKNOWN -> HOLD).
* A seat with no calibration polygon is omitted, so the domain marks it UNKNOWN.
* EMPTY is reported with confidence 0.6, below occupancy_min_conf, so the domain
  reports UNKNOWN; the annotation says "UNKNOWN (no person detected 0.60)". A seat
  overlapped by a tentative or low-confidence person is UNKNOWN, never EMPTY.
  With the detector unavailable every seat is UNKNOWN / 0.0.
* Calibration aspect mismatch (> 2 %) -> camera DEGRADED and every seat
  occluded / UNKNOWN. A seat too small for the occlusion grid -> occlusion 1.0.
* Privacy: with face_blur on, every live person track (incl. ones not re-detected
  this frame) and every raw person detection >= 0.1 gets a head-region blur; with
  no detector the whole frame is pixelated.
* When no new frame has arrived, ``next_frame`` returns None (the RunManager's
  freshness rule turns a dead feed into FAULT). After ``stale_frame_timeout_ms``
  a health-only observation with status STALE is also emitted, and if the
  capture cannot be opened a FAILED observation is emitted.
* Decompression-bomb guard: a source whose header (or any decoded frame) exceeds
  max_source_width / max_source_height / max_source_pixels is refused -> FAILED
  (SYSTEM_HEALTH FAULT), and the oversized frame is never processed.
* Geometry in observations is in CameraConfig pixel space (the space the ride
  config polygons use), even if frames are a different size or downscaled.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.domain.interfaces import SourceFrame
from app.domain.models import (
    ArticleLocation,
    ArticleObservation,
    BBox,
    CameraHealth,
    CameraStatus,
    EvidenceSource,
    FrameObservation,
    Keypoint,
    Occupancy,
    OperatorGesture,
    OverlayModelInfo,
    OverlaySeat,
    OverlayTrack,
    PersonObservation,
    PersonRole,
    Posture,
    RideConfig,
    RunMode,
    SeatObservation,
    StationState,
    SystemHealthConfig,
    TrainObservation,
    VisionOverlay,
)
from app.loose_articles.taxonomy import map_detector_label

from .annotation import AnnotationBox, annotate_jpeg, apply_privacy, encode_jpeg
from .augment import (
    detect_articles_in_crops,
    merge_detections,
    tiled_detect,
    visible_wrists,
    wrist_crop_regions,
)
from .belt import BeltClassifier, create_belt_classifier
from .bytetrack import TRACKER_NAME, ByteTracker, KTrack
from .calibration import CameraCalibration, overlap_fraction, point_in_polygon
from .detectors import PERSON_BLUR_MIN_SCORE, Detection, Detector, create_detector
from .motion import (
    FLAG_MIN_CONF,
    MotionFeature,
    ObjectRef,
    PoseCache,
    TrailStore,
    combine_posture,
    feature_flags,
    hip_center,
    person_features,
    pose_anchor_in_box,
    pts_to_keypoints,
    to_coco17,
)
from .overlay import (
    RECORDED_NOTE,
    WEBCAM_BACK_NOTE,
    finite,
    provisional_seat_status,
    view_problem,
    with_readings,
)
from .paths import sample_data_dir
from .pose import PoseEstimator, classify_posture, create_pose_estimator
from .restraint import RestraintClassifier, create_restraint_classifier
from .tracking import TrackInput, iou_matrix

log = logging.getLogger(__name__)

TRACKER_VERSION = TRACKER_NAME  # "bytetrack-lite/1"
MI = EvidenceSource.MODEL_INFERENCE
SIM_ONLY_COMMANDS = {
    "inject_fault", "clear_faults", "load_scenario", "resolve_article", "set_restraint", "add_article",
    "remove_article", "move_article", "freeze_camera", "set_lighting", "operator_action_sim",
}  # fmt: skip


SETTLE_S = 3.0  # a webcam may change the size of its picture this long after its first one without a word


@dataclass
class PipelineSettings:
    max_process_fps: float = 10.0
    max_width: int = 960
    person_min_conf: float = 0.3  # detections below this are not tracked at all
    seat_person_min_conf: float = 0.5  # a seated person below this makes the seat UNKNOWN
    seat_min_overlap: float = 0.35
    # Below confidence.occupancy_min_conf (0.7) on purpose: "detector saw nobody" is weak
    # evidence of an empty seat, so the domain reports occupancy UNKNOWN (HOLD), never EMPTY.
    empty_conf: float = 0.6
    # Pose: at most this many person crops per frame, and stop once pose has used
    # ``pose_budget_ms`` this frame (at least one crop always runs). Seated riders first,
    # then the other confirmed persons round-robin (least recently posed first).
    max_pose_persons: int = 8
    pose_budget_ms: float = 55.0
    # Cached keypoints older than this (processed frames) are not used for the seat posture...
    posture_kp_max_age: int = 2
    # ...or, for display / motion flags, older than this.
    overlay_kp_max_age: int = 5
    # ByteTrack thresholds for persons: >= high_conf is a "high" box; low_conf..high_conf
    # boxes only continue tracks that were tracked in the previous frame; new tracks are
    # born from boxes >= person_min_conf.
    person_high_conf: float = 0.5
    person_low_conf: float = 0.1
    object_high_conf: float = 0.45
    track_max_age: int = 10  # processed frames a confirmed track survives without a match
    # Tiled inference for crowds (augment.py): "off" | "auto" | "on". "auto" adds a 2-tile pass
    # while the previous frame had >= tile_min_persons person boxes (>= person_min_conf).
    tiled_inference: str = "auto"
    tile_cols: int = 2
    tile_min_persons: int = 5
    # Wrist crops for small handheld articles (phones): at most this many crops per frame
    # (persons with a fresh pose and a visible wrist, round-robin) within the time budget.
    hand_crops_max: int = 2
    hand_crop_budget_ms: float = 30.0
    # Load shedding (stay real-time instead of falling behind): when the smoothed per-frame
    # processing time exceeds shed_high_frac of the time budget (1 / shed_target_fps), the
    # optional work is dropped step by step (level 1: no tiled pass, 1 wrist crop; 2: no
    # wrist crops, pose 1 crop; 3: pose every other frame); it is restored below shed_low_frac. That must not be
    # much lower: at 0.5, one busy moment ended the look at the hands for good on a computer that had time for it.
    # Detection, tracking, seats, blur and the observation are never shed. If even level 3 is
    # too slow the camera health says "processing too slow" (and the freshness rule FAULTs).
    load_shedding: bool = True
    shed_high_frac: float = 0.85
    shed_low_frac: float = 0.7
    shed_retry_frames: int = 20  # doubled, up to 8 times this, while the restored work turns out not to fit
    # budget = 1 / min(max_process_fps, this). Every ride needs 5 pictures a second (system_health.min_fps). With 10 here
    # a computer that can do 7 gave up its look at the hands, and with it most phones, for speed that nobody needs.
    # With 6 the work is dropped below 7 pictures a second (6 / shed_high_frac), well before the 5.
    shed_target_fps: float = 6.0
    open_timeout_s: float = 5.0
    jpeg_quality: int = 75
    # The bench demo's picture is for an audience: "Seat 1" at the chairs and no technical lines over the people.
    # Warnings stay on it, and the readings, ids and states are on the screen next to it. Display only.
    plain_picture: bool = field(default_factory=lambda: os.environ.get("CTD_PLAIN_PICTURE") == "1")
    occlusion_block_px: int = 10
    occlusion_std_threshold: float = 2.0
    # Raw person detections at or above this score are blurred (privacy only; never tracked).
    blur_person_min_conf: float = PERSON_BLUR_MIN_SCORE
    # Webcam: consecutive failed reads tolerated before the capture is declared FAILED.
    webcam_read_retries: int = 30
    webcam_retry_wait_s: float = 0.05
    webcam_give_up_s: float = 2.0  # a Mac waits 1 s in every failed read, so counting tries is not enough
    # After that, the webcam is opened again this often until it delivers a frame (camera health stays FAILED
    # meanwhile, and checks must be started again afterwards). None = never.
    webcam_reconnect_s: float | None = 2.0
    # A webcam that sends one and the same picture for this long is not live (a paused phone camera, a virtual
    # camera showing a still): those pictures stop counting as new, so the camera goes STALE. None = off.
    webcam_frozen_after_s: float | None = 1.0
    capture_join_timeout_s: float = 3.0
    # Decompression-bomb guard (pen test: an 8000x8000 solid-colour MP4 of 1.4 MB drove
    # RSS to 2.4 GB because max_width downscaling happens only after a full decode).
    # Sources whose header or any decoded frame exceeds these bounds are refused
    # (camera FAILED -> SYSTEM_HEALTH FAULT) before / instead of processing.
    max_source_width: int = 4096
    max_source_height: int = 4096
    max_source_pixels: int = 4096 * 2160  # DCI 4K (~8.8 MP)
    # FFmpeg decoder threads for file sources (0 = OpenCV default, one per core). Each
    # thread holds its own frame buffers, so a small fixed count bounds decoder memory.
    decode_threads: int = 2


FROZEN_TEXT = "the webcam keeps sending the same picture"
SLOW_TEXT = (
    "its picture is too slow for this demo: {:.2g} new pictures a second, longest wait {:.2g} s (needed: clearly more than {:g} "
    "a second, no wait over {:g} s). Give it more light, close heavy apps, plug it straight into the computer, or use another camera"
)


def resolve_source(source: str) -> tuple[str, Any]:
    """'sample:<name>' -> ('file', path); 'webcam:<idx>' -> ('webcam', idx); else ('file', path)."""
    if source.startswith("sample:"):
        name = source.split(":", 1)[1].strip()
        if not name or "/" in name or "\\" in name or ".." in name:
            raise ValueError(f"invalid sample name: {name!r}")
        return "file", sample_data_dir() / f"{name}.mp4"
    if source.startswith("webcam:"):
        idx = source.split(":", 1)[1].strip() or "0"
        if not idx.isdigit():
            raise ValueError(f"invalid webcam index: {idx!r}")
        return "webcam", int(idx)
    return "file", Path(source)


def lighting_score(gray_small: np.ndarray) -> float:
    """0 = dark/washed out, 1 = nominal. Mean luminance ~100+ counts as nominal."""
    m = float(gray_small.mean())
    if m > 235:
        return float(np.clip((255.0 - m) / 20.0, 0.0, 1.0))
    return float(np.clip(m / 100.0, 0.0, 1.0))


def uniform_block_map(gray_small: np.ndarray, block: int = 10, std_threshold: float = 2.0) -> np.ndarray:
    """Boolean grid: True where a block is near-uniform (covered lens, blocked view)."""
    h, w = gray_small.shape
    gh, gw = h // block, w // block
    if gh == 0 or gw == 0:
        return np.zeros((1, 1), bool)
    g = gray_small[: gh * block, : gw * block].astype(np.float32).reshape(gh, block, gw, block)
    return g.std(axis=(1, 3)) < std_threshold


def bench_seat_name(seat_id: str) -> str:
    """ "Seat 1" for C1-R1-S1: the words of the filming tool and of the bench screen (seatName in readings.ts)."""
    number = seat_id.removeprefix("C1-R1-S")
    return f"Seat {number}" if number != seat_id and number.isdigit() else f"Seat {seat_id}"


def fit_width(frame: np.ndarray, max_width: int) -> np.ndarray:
    """The picture as the checks get it: never wider than ``max_width``."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def cannot_read(frame: np.ndarray, s: PipelineSettings, health: SystemHealthConfig) -> bool:
    """True when the checks show no reading at all for this picture: too dark, too bright or covered."""
    _, light, uniform, _ = picture_quality(fit_width(frame, s.max_width), s)
    return view_problem(light, health.min_lighting_score, float(uniform.mean()), health.max_global_occlusion) is not None


def picture_quality(frame: np.ndarray, s: PipelineSettings) -> tuple[np.ndarray, float, np.ndarray, int]:
    """(small gray picture, light score, grid of near-uniform blocks, block size). scripts/record.py uses it too,
    so a clip is judged by the same rule as the live picture."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (160, max(1, int(round(160 * h / w)))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    block = max(4, int(round(s.occlusion_block_px)))
    return gray, lighting_score(gray), uniform_block_map(gray, block, s.occlusion_std_threshold), block


class _Capture(threading.Thread):
    """Background reader that keeps only the most recent frame."""

    def __init__(
        self,
        kind: str,
        target: Any,
        loop: bool,
        clock: Callable[[], float],
        read_retries: int = 30,
        retry_wait_s: float = 0.05,
        join_timeout_s: float = 3.0,
        *,
        max_width: int = 4096,
        max_height: int = 4096,
        max_pixels: int = 4096 * 2160,
        decode_threads: int = 0,
        reconnect_s: float | None = None,
        give_up_s: float = 2.0,
        frozen_after_s: float | None = None,
        min_fps: float = 0.0,
        stale_after_s: float = float("inf"),
        cannot_read: Callable[[np.ndarray], bool] = lambda frame: False,
    ) -> None:
        super().__init__(daemon=True, name=f"ctd-capture-{target}")
        self.max_width, self.max_height, self.max_pixels = int(max_width), int(max_height), int(max_pixels)
        self.decode_threads = max(0, int(decode_threads))
        self.kind, self.target, self.loop, self.clock = kind, target, loop, clock
        self.read_retries = max(0, int(read_retries))
        self.retry_wait_s = retry_wait_s
        self.give_up_s = give_up_s
        self._delivered = False
        self._failed_reads = 0
        self.join_timeout_s = join_timeout_s
        self.reconnect_s = reconnect_s
        self.frozen_after_s = frozen_after_s
        self.frozen = False  # a webcam that keeps sending one and the same picture
        self._same_since: float | None = None
        self.min_fps, self.stale_after_s, self.cannot_read = min_fps, stale_after_s, cannot_read
        self._said: dict[str, float] = {}  # when Terminal was told what
        self._first_wall: float | None = None  # the first picture since this webcam was opened
        self._new_times: deque[float] = deque()  # when the new pictures of the last seconds came
        self._had_picture = False  # has any picture arrived since the start?
        self._refused = False  # the source was refused for good (too big): opening it again cannot help
        self.failed = False  # no working capture (exception or webcam retries exhausted), until a frame arrives again
        self.lost = False  # failed in a way that opening the webcam again may fix
        self.reconnects = 0  # times a webcam that had been working was lost and came back
        self.transient_failures = 0  # webcam reads that failed but recovered
        self._release_lock = threading.Lock()
        self._released = False
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.frame: np.ndarray | None = None
        self.seq = 0
        self.frame_wall = 0.0
        self.opened: bool | None = None  # None = still opening
        self.ended = False
        self.error: str | None = None
        self.nominal_fps = 0.0
        self._read_times: deque[float] = deque(maxlen=30)
        self._cap: cv2.VideoCapture | None = None

    def capture_fps(self) -> float:
        with self.lock:
            t = list(self._read_times)
        if len(t) >= 2 and t[-1] > t[0]:
            return (len(t) - 1) / (t[-1] - t[0])
        return self.nominal_fps

    def _make_capture(self, *args: Any) -> cv2.VideoCapture:  # seam for tests
        return cv2.VideoCapture(*args)

    def _release(self) -> None:
        with self._release_lock:
            if self._released or self._cap is None:
                return
            self._released = True
            cap, self._cap = self._cap, None
        try:
            cap.release()
        except Exception as e:  # pragma: no cover - best effort
            log.warning("capture release failed: %s", e)

    def _open(self) -> cv2.VideoCapture | None:
        if self.kind == "webcam":
            api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
            cap = self._make_capture(int(self.target), api)
        else:
            p = Path(self.target)
            if not p.is_file():
                self.error = f"video file not found: {p}"
                return None
            if self.decode_threads:
                cap = self._make_capture(str(p), cv2.CAP_ANY, [cv2.CAP_PROP_N_THREADS, self.decode_threads])
            else:
                cap = self._make_capture(str(p))
        if not cap.isOpened():
            self.error = f"could not open {self.kind} source {self.target}"
            cap.release()
            return None
        # Refuse oversized sources from the container header, before any frame is decoded.
        # 0 / garbage means "unknown": the per-frame guard in _loop still applies.
        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        except (TypeError, ValueError, OverflowError):
            w = h = 0
        if w > 0 and h > 0 and (why := self._oversize(w, h)):
            self.error = f"video source refused: {why} (header)"
            self._refused = True
            log.warning("capture %s: %s", self.target, self.error)
            cap.release()
            return None
        return cap

    def _oversize(self, w: int, h: int) -> str | None:
        """Reason string if a w x h frame exceeds the configured source bounds, else None."""
        if w > self.max_width or h > self.max_height or w * h > self.max_pixels:
            return (
                f"resolution {w}x{h} exceeds limit {self.max_width}x{self.max_height} / "
                f"{self.max_pixels / 1e6:.1f} MP (decompression-bomb guard)"
            )
        return None

    def run(self) -> None:
        try:
            cap = self._open()
        except Exception as e:
            log.exception("capture open failed")
            self.error = f"capture open failed: {type(e).__name__}: {e}"
            cap = None
        if cap is None:
            self.opened = False
            if self.kind != "webcam" or self.reconnect_s is None or self._refused:
                return
            # The launcher's own check had this webcam open a moment ago, and a Mac can refuse the next open
            # once while it lets go. Giving up here left the screen on "Waiting for the camera" for good.
            self.failed = self.lost = True
            log.warning("webcam %s did not open (%s). Trying again every %g s.", self.target, self.error, self.reconnect_s)
        else:
            self._read_until_lost(cap)
        while self.lost and self.reconnect_s is not None and not self.stop_event.wait(self.reconnect_s):
            first_error = self.error
            try:
                cap = self._open()
            except Exception as e:
                log.warning("webcam %s: reopening failed: %s", self.target, e)
                cap = None
            self.error = first_error  # why it was lost says more than "could not open"
            if cap is not None:
                self._read_until_lost(cap)

    def _read_until_lost(self, cap: cv2.VideoCapture) -> None:
        with self._release_lock:
            self._cap, self._released = cap, False
        try:
            self._loop(cap)
        except Exception as e:
            why = f"capture thread crashed: {type(e).__name__}: {e}"
            if why != self.error:  # a lost webcam is tried again every few seconds: say the same thing once
                log.exception("capture thread crashed")
            if self.kind == "webcam":
                self._webcam_lost(why)
            else:
                self.error, self.failed = why, True
        finally:
            self._release()

    def _webcam_lost(self, why: str) -> None:
        """No pictures any more, and opening the webcam again may help. Terminal says so once per loss, not at
        every try: JOSEPH.md sends people there when the screen waits for the camera."""
        first, self.error = not self.lost, why
        self.failed = self.lost = True
        if first:
            again = "" if self.reconnect_s is None else f" Trying again every {self.reconnect_s:g} s."
            log.warning("webcam %s was lost (%s).%s", self.target, why, again)

    def _read_webcam_with_retry(self, cap: cv2.VideoCapture) -> tuple[bool, np.ndarray | None]:
        """Webcams drop the odd read (USB hiccup, driver re-sync): retry before giving up."""
        started = self.clock()
        ok, frame = cap.read()
        tries = 0
        while (not ok or frame is None) and tries < self.read_retries and not self.stop_event.is_set():
            if self._delivered and self.clock() - started > self.give_up_s:
                break  # not while it is still waking up: that can take longer
            tries += 1
            self.stop_event.wait(self.retry_wait_s)
            ok, frame = cap.read()
        if ok and frame is not None and tries:
            self.transient_failures += tries
        self._failed_reads = tries + 1
        return ok, frame

    def _repeats(self, frame: np.ndarray, now: float) -> bool:
        """True when a webcam sends the same picture again, bit for bit. That is not a new picture: a live sensor
        always has noise. Counting repeats as new made a feed that moves once a second look live at full speed.
        Left out, the limits further on (how old the newest picture may be, how many there must be a second)
        judge what the camera really sees, and a camera that doubles its pictures in low light counts at its
        real speed. After ``frozen_after_s`` of nothing but repeats the feed is called paused or frozen. A picture
        that the checks cannot read anyway (a covered lens, a closed shutter) still counts, because "Can't see, camera
        looks covered" helps more than "Camera fault". It is the same rule as on the screen, so no picture can be
        repeated and still be read."""
        prev = self.frame
        same = (
            self.frozen_after_s is not None
            and prev is not None
            and prev.shape == frame.shape
            and np.array_equal(prev[::8, ::8], frame[::8, ::8])  # a quick look first: live pictures differ here
            and np.array_equal(prev, frame)
        )
        if not same:
            self._same_since = None
            if self.frozen:
                self.frozen = False
                self._new_times.clear()  # the stop had its own line, and it is not this camera's speed
                if self.error == FROZEN_TEXT:
                    self.error = None
                log.info("webcam %s sends new pictures again", self.target)
            return False
        if self.cannot_read(frame):
            return False
        if self._same_since is None:
            self._same_since = now
        if not self.frozen and now - self._same_since >= self.frozen_after_s:
            self.frozen = True
            self.error = FROZEN_TEXT
            self._say("frozen", now, FROZEN_TEXT)
        return True

    def _judge_speed(self, now: float) -> None:
        """For every new picture of a webcam: the line in Terminal that explains a "Camera fault" on the screen while
        the picture still moves. The first seconds do not count, because many webcams wake up slowly. It only explains:
        the limits that make the fault are elsewhere (domain/checks.py), and nothing here changes them."""
        if self._first_wall is None:
            self._first_wall = now
        if now - self._first_wall < 3.0:
            return
        self._new_times.append(now)
        while now - self._new_times[0] > 10.0:
            self._new_times.popleft()
        waits = np.diff(self._new_times)
        moving = waits[waits < 1.0]  # one long stop is not the camera's speed
        # A little above the limit: a camera that is right on it is measured above and below it in turn.
        slow = moving.sum() >= 3.0 and len(moving) < 1.03 * moving.sum() * self.min_fps
        # One or two short stops can happen to any camera. Two long ones make a fault for much of these ten seconds.
        stops = waits[waits > self.stale_after_s]
        if slow or len(stops) >= 3 or (len(stops) == 2 and stops.sum() >= 5 * self.stale_after_s):
            self._say("slow", now, SLOW_TEXT.format(len(waits) / waits.sum(), waits.max(), self.min_fps, self.stale_after_s))

    def _say(self, what: str, now: float, text: str) -> None:
        """A line in Terminal about this webcam, at most once a minute: a feed can stutter every second."""
        if now - self._said.get(what, float("-inf")) >= 60.0:
            self._said[what] = now
            log.warning("webcam %s: %s", self.target, text)

    def _loop(self, cap: cv2.VideoCapture) -> None:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.nominal_fps = float(fps) if 1.0 <= fps <= 240.0 else (30.0 if self.kind == "webcam" else 25.0)
        self.opened = True
        self._delivered = False  # has this opened camera sent a picture yet?
        self._first_wall = None
        self._new_times.clear()
        period = 1.0 / self.nominal_fps
        next_due = self.clock()
        while not self.stop_event.is_set():
            if self.kind == "webcam":
                ok, frame = self._read_webcam_with_retry(cap)
            else:
                ok, frame = cap.read()
            if self.stop_event.is_set():
                break
            if not ok or frame is None:
                if self.kind == "file" and self.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok or frame is None:
                    if self.kind == "file":
                        self.ended = True
                    else:
                        self._webcam_lost(f"webcam stopped delivering frames ({self._failed_reads} consecutive failed reads)")
                    break
            # Headers can lie: check every decoded frame too. Drop it (never published to the
            # pipeline) and fail the capture.
            shape = getattr(frame, "shape", ())
            if len(shape) < 2 or (why := self._oversize(int(shape[1]), int(shape[0]))):
                self.error = f"video source refused: {why or f'unexpected frame shape {shape}'} (decoded frame)"
                log.warning("capture %s: %s", self.target, self.error)
                self.failed = True
                self.lost = False  # a picture this size is refused for good
                break
            self._delivered = True
            now = self.clock()
            if self.kind == "webcam" and self._repeats(frame, now):
                continue  # not a new picture: after the stale timeout the camera reads STALE
            # Single-slot hand-off: only the newest frame is kept, so frames never accumulate.
            with self.lock:
                self.frame = frame
                self.seq += 1
                self.frame_wall = now
                if self.lost:
                    # Only a webcam that had been working may point somewhere else now. One whose very first
                    # open failed has shown nothing yet, so there is nothing to start again.
                    self.reconnects += int(self._had_picture)
                    self.failed = self.lost = False
                    self.error = None
                    self._read_times.clear()
                    log.warning("webcam %s is back", self.target)  # shown in Terminal, like the line that said it was lost
                self._had_picture = True
                self._read_times.append(now)
            if self.kind == "webcam" and self.frozen_after_s is not None:
                self._judge_speed(now)
            if self.kind == "file":  # pace files at their native rate
                next_due += period
                delay = next_due - self.clock()
                if delay > 0:
                    self.stop_event.wait(delay)
                else:
                    next_due = self.clock()

    def latest(self) -> tuple[np.ndarray | None, int, float]:
        with self.lock:
            return self.frame, self.seq, self.frame_wall

    def stop(self) -> None:
        self.stop_event.set()
        if self.is_alive():
            self.join(timeout=self.join_timeout_s)
        if self.is_alive():
            # Thread is stuck (e.g. in a blocking driver read): release the device from this
            # thread so the camera is not held, and say so.
            log.warning("capture thread %s did not stop within %.1f s; releasing capture", self.name, self.join_timeout_s)
            self.error = f"capture thread did not stop within {self.join_timeout_s:.1f} s; capture released by caller"
            self._release()


class VideoSource:
    """FrameSource for recorded clips and webcams (video mode)."""

    mode = RunMode.VIDEO

    def __init__(
        self,
        config: RideConfig,
        camera_id: str,
        source: str,
        loop: bool = True,
        *,
        detector: Detector | None = None,
        pose: PoseEstimator | None = None,
        restraint: RestraintClassifier | None = None,
        belt: BeltClassifier | None = None,
        settings: PipelineSettings | None = None,
        clock: Callable[[], float] = time.monotonic,
        enable_pose: bool = True,
    ) -> None:
        self.config = config
        self.camera_id = camera_id
        self.camera = config.camera(camera_id)
        self.source = source
        self.settings = settings or PipelineSettings()
        self.clock = clock
        self.detector: Detector = detector if detector is not None else create_detector()
        self.pose: PoseEstimator = pose if pose is not None else create_pose_estimator(enable=enable_pose)
        self.restraint: RestraintClassifier = restraint if restraint is not None else create_restraint_classifier()
        self.belt: BeltClassifier = belt if belt is not None else create_belt_classifier()
        self.source_version = f"{self.detector.name}/{self.detector.version}+{TRACKER_VERSION}"
        if self.pose.method == "mediapipe":
            self.source_version += "+mediapipe-pose-lite"
        self.stale_timeout_s = config.system_health.stale_frame_timeout_ms / 1000.0

        s = self.settings
        self.person_tracker = ByteTracker(
            "P-", high_thresh=s.person_high_conf, low_thresh=s.person_low_conf, birth_thresh=s.person_min_conf,
            max_age=s.track_max_age, min_hits=2,
        )  # fmt: skip
        self.object_tracker = ByteTracker(
            "O-", high_thresh=s.object_high_conf, low_thresh=0.25, birth_thresh=0.3, match_iou=0.2, low_match_iou=0.3,
            max_age=s.track_max_age, min_hits=2,
        )  # fmt: skip
        self._pose_cache = PoseCache()
        self._trails = TrailStore()
        self.latest_overlay: VisionOverlay | None = None
        self.latest_jpeg_frame_id: int | None = None
        self._latest_privacy: tuple[int, np.ndarray] | None = None
        self._raw_jpeg_cache: tuple[int, bytes] | None = None
        self._raw_lock = threading.Lock()
        self.last_pose_ms = 0.0
        self.last_pose_attempts = self.last_pose_empty = self.last_pose_rejected = 0
        self.last_process_ms = 0.0
        self.last_tile_ms = 0.0
        self.last_hand_ms = 0.0
        self.last_tiled = False
        self.last_hand_crops = 0
        self._last_person_count = 0
        self._hand_rr: dict[str, int] = {}
        self._hand_unread: set[str] = set()  # persons whose last hand check failed (not "no phone")
        self._hand_scores: dict[str, tuple[float, int]] = {}  # person -> the phone model's own score, and when
        self._wrists: dict[str, tuple[list[tuple[float, float]], int]] = {}  # person -> the wrists in that picture, and when
        self._both_hands: dict[str, int] = {}  # person -> when it last had both of their hands in that picture
        self._phone_model = _phone_model()
        self.shed_level = 0
        self._proc_ema: float | None = None
        self._shed_changed_fid = 0
        self._shed_restored = False  # was the last change a step back up?
        self._shed_wait = self.settings.shed_retry_frames
        self._pose_call_ema = 0.0
        self._hand_call_ema = 0.0
        self._calib: CameraCalibration | None = None
        self._loading_complete = False
        self._frame_id = 0
        self._last_seq = 0
        self._last_seen_seq = 0
        self._seen_reconnects = 0
        self._loading_restarted = False  # tell the station with the next frame
        self._webcam_back = False  # the webcam was lost and came back, and nobody has begun checks since
        self.dropped_frames = 0  # LOST: captured frames overwritten before the pipeline ever saw them
        self.skipped_frames = 0  # BUDGET-SKIPPED: frames seen but not processed (max_process_fps)
        self._source_size: tuple[int, int] | None = None
        self._processed_walls: deque[float] = deque(maxlen=20)
        self._last_process_wall = -1e9
        self._last_new_frame_wall: float | None = None
        self._first_frame_wall: float | None = None
        self._last_seat: dict[str, str] = {}  # track id -> the seat it was in when it was last seen
        self._last_frame_timestamp: float | None = None
        self._last_health_emit_wall = -1e9
        self._started_wall = clock()
        self.last_latency_ms = 0.0
        self.latest_jpeg: bytes | None = None
        self.last_health: CameraHealth | None = None
        self._closed = False

        try:
            kind, target = resolve_source(source)
        except ValueError as e:
            kind, target = "file", None
            self._capture = None
            self._source_error: str | None = str(e)
        else:
            self._source_error = None
            s = self.settings
            self._capture = _Capture(
                kind, target, loop, clock, s.webcam_read_retries, s.webcam_retry_wait_s, s.capture_join_timeout_s,
                max_width=s.max_source_width, max_height=s.max_source_height, max_pixels=s.max_source_pixels,
                decode_threads=s.decode_threads, reconnect_s=s.webcam_reconnect_s, give_up_s=s.webcam_give_up_s,
                frozen_after_s=s.webcam_frozen_after_s, min_fps=config.system_health.min_fps,
                stale_after_s=self.stale_timeout_s, cannot_read=lambda f: cannot_read(f, s, config.system_health),
            )  # fmt: skip
            self._capture.start()
        self.kind = kind

    # ------------------------------------------------------------------ FrameSource

    def next_frame(self, now: float) -> SourceFrame | None:
        if self._closed:
            return None
        wall = self.clock()
        cap = self._capture
        if cap is None or cap.opened is False:
            return self._health_only(now, wall, CameraStatus.FAILED, self._capture_error() or "capture failed")
        frame, seq, frame_wall = cap.latest()
        if cap.failed and (frame is None or seq == self._last_seq):
            return self._health_only(now, wall, CameraStatus.FAILED, cap.error or "capture failed")
        if frame is None or seq == self._last_seq:
            if self._last_new_frame_wall is None:
                if cap.opened is None or wall - self._started_wall < self.settings.open_timeout_s:
                    return None
                return self._health_only(now, wall, CameraStatus.FAILED, "no frames received from source")
            if wall - self._last_new_frame_wall > self.stale_timeout_s:
                reason = "source ended (loop disabled)" if cap.ended else (cap.error or "no new frames")
                return self._health_only(now, wall, CameraStatus.STALE, reason)
            return None
        new_size = cap.kind == "webcam" and self._source_size not in (None, (frame.shape[1], frame.shape[0]))
        if self._first_frame_wall is None:
            self._first_frame_wall = wall
        reconnected = cap.reconnects != self._seen_reconnects
        if new_size and not reconnected and not self._loading_complete and wall - self._first_frame_wall < SETTLE_S:
            self._restart_loading(restart_ids=False)  # some cameras find their size only after the first pictures
        elif new_size or reconnected:  # it may point somewhere else now: nothing carries over
            self._seen_reconnects = cap.reconnects
            # The article engine still remembers the old ids: reusing one would hand a dismissed
            # "false detection" to a different, real object.
            self._restart_loading(restart_ids=False)
            self._loading_restarted = True
            self._webcam_back = True
        self._account_seen(seq)
        if wall - self._last_process_wall < 1.0 / self.settings.max_process_fps:
            return None  # CPU budget: skip, newer frames keep arriving
        self._last_seq = seq
        self._last_new_frame_wall = wall
        self._last_process_wall = wall
        frame_ts = now - max(0.0, wall - frame_wall)
        return self._process(frame, frame_ts, now, wall)

    def on_station_state(self, state: StationState, now: float) -> None:
        # A new boarding cycle needs a fresh BEGIN_CHECKS from the operator.
        if state in (StationState.DISPATCHING, StationState.CYCLE_RUNNING, StationState.UNLOADING):
            self._loading_complete = False

    def apply_control(self, command: dict[str, Any], now: float) -> dict[str, Any]:
        ctype = str(command.get("type", "")).strip()
        action = str(command.get("action_type", "")).strip().upper()
        if ctype.lower() == "begin_checks" or (ctype.lower() == "operator_action" and action == "BEGIN_CHECKS"):
            self._loading_complete = True
            self._webcam_back = False  # a person looked at the picture and went on
            return {"ok": True, "message": "Loading complete: checks begin on the next frame"}
        if ctype.lower() in ("begin_loading", "reset", "restart"):
            self._restart_loading()
            return {"ok": True, "message": "Loading phase restarted; trackers reset"}
        if ctype.lower() in SIM_ONLY_COMMANDS:
            return {"ok": False, "message": f"'{ctype}' is a simulator-only command; not supported in video mode"}
        return {"ok": False, "message": f"unsupported video-mode command: {ctype or command!r}"}

    def _restart_loading(self, restart_ids: bool = True) -> None:
        """Forget who is on screen; the operator must begin checks again."""
        self._loading_complete = False
        self.person_tracker.reset(restart_ids=restart_ids)
        self.object_tracker.reset(restart_ids=restart_ids)
        self._pose_cache.reset()
        self._trails.reset()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._capture is not None:
            self._capture.stop()
        close = getattr(self.pose, "close", None)
        if callable(close):
            close()

    # ------------------------------------------------------------------ helpers

    @property
    def loading_complete(self) -> bool:
        return self._loading_complete

    def _account_seen(self, seq: int) -> None:
        """Split unprocessed frames into LOST (overwritten in the capture slot before
        ``next_frame`` ever saw them) and BUDGET-SKIPPED (seen, but superseded by a newer
        frame before the CPU budget allowed processing). Only LOST goes into
        ``CameraHealth.dropped_frames``."""
        prev = self._last_seen_seq
        if seq <= prev:
            return
        if prev:
            if prev != self._last_seq:
                self.skipped_frames += 1
            if seq > prev + 1:
                self.dropped_frames += seq - prev - 1
        self._last_seen_seq = seq

    def _capture_error(self) -> str | None:
        if self._source_error:
            return self._source_error
        return self._capture.error if self._capture is not None else None

    def _fps(self) -> float:
        t = self._processed_walls
        if len(t) >= 3 and t[-1] > t[0]:
            return (len(t) - 1) / (t[-1] - t[0])
        # Not enough processed frames yet: best available estimate, capped by the budget.
        cap_fps = self._capture.capture_fps() if self._capture is not None else 0.0
        return float(min(cap_fps, self.settings.max_process_fps))

    def _model_error(self) -> str | None:
        return None if self.detector.available else self.detector.error

    def _health_only(self, now: float, wall: float, status: CameraStatus, error: str) -> SourceFrame | None:
        """Throttled observation with no scene content and an explicit bad health status."""
        if wall - self._last_health_emit_wall < max(self.stale_timeout_s, 0.25):
            return None
        self._last_health_emit_wall = wall
        self._frame_id += 1
        frame_ts = self._last_frame_timestamp if self._last_frame_timestamp is not None else now - 10 * self.stale_timeout_s
        model_err = self._model_error()
        health = CameraHealth(
            camera_id=self.camera_id,
            status=status,
            frame_timestamp=frame_ts,
            fps=0.0,
            inference_latency_ms=0.0,
            dropped_frames=self.dropped_frames,
            lighting_score=0.0,
            global_occlusion=1.0,
            model_available=self.detector.available,
            model_name=self.detector.name,
            model_version=self.detector.version,
            error="; ".join(e for e in (error, model_err) if e),
        )
        self.last_health = health
        obs = FrameObservation(
            frame_id=self._frame_id,
            timestamp=now,
            camera_id=self.camera_id,
            mode=RunMode.VIDEO,
            source=MI,
            source_version=self.source_version,
            seats=[],
            train=TrainObservation(present=False, aligned=False, confidence=0.0, source=MI),
            health=health,
            loading_complete=self._loading_complete,
        )
        return SourceFrame(observation=obs, events=[{"type": "camera_health", "status": status.value, "message": error}])

    def _process(self, frame: np.ndarray, frame_ts: float, now: float, wall: float) -> SourceFrame:
        t_start = time.perf_counter()
        s = self.settings
        h, w = frame.shape[:2]
        self._source_size = (w, h)
        frame = fit_width(frame, s.max_width)
        h, w = frame.shape[:2]
        if self._calib is None or (self._calib.frame_width, self._calib.frame_height) != (w, h):
            self._calib = CameraCalibration(self.camera, w, h)
        calib = self._calib
        calib_mismatch = calib.aspect_mismatch
        calib_msg = calib.mismatch_message(self._source_size) if calib_mismatch else None
        self._frame_id += 1
        fid = self._frame_id
        events: list[dict[str, Any]] = []
        if self._loading_restarted:
            self._loading_restarted = False
            events.append({"type": "loading_restarted", "message": "Webcam is back. Check that it is the right camera and still points at the seats, "
                           "then begin checks again"})

        # --- detection
        t0 = time.perf_counter()
        model_ok = self.detector.available
        model_err = self._model_error()
        try:
            dets: list[Detection] = self.detector.detect(frame) if model_ok else []
        except Exception as e:  # a crashing model is a model-health fault, not a crash
            log.exception("detector failed")
            dets, model_ok, model_err = [], False, f"detector error: {e}"
            events.append({"type": "model_error", "message": str(e)})
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        # Crowded scene: extra tiled pass at ~1.8x resolution (adds boxes only; augment.py).
        self.last_tile_ms, self.last_tiled = 0.0, False
        blur_extra: list[Detection] = []  # people of the tiled pass, also those the merge takes for a part of somebody else
        tiled = s.tiled_inference == "on" or (
            s.tiled_inference == "auto" and self._last_person_count >= s.tile_min_persons and self.shed_level == 0
        )
        if model_ok and tiled:
            t1 = time.perf_counter()
            try:
                found = tiled_detect(self.detector, frame, s.tile_cols)
                blur_extra = [d for d in found if d.label == "person"]
                dets = merge_detections(dets, found)
                self.last_tiled = True
            except Exception as e:
                log.warning("tiled detection failed: %s", e)
            self.last_tile_ms = (time.perf_counter() - t1) * 1000.0
        self._last_person_count = sum(1 for d in dets if d.label == "person" and d.confidence >= s.person_min_conf)

        # --- tracking
        # ByteTrack: boxes down to person_low_conf may *continue* a track that was tracked in the
        # previous frame; only boxes >= person_min_conf can start one.
        persons_in = [
            TrackInput(d.bbox, d.confidence, "person") for d in dets if d.label == "person" and d.confidence >= s.person_low_conf
        ]
        # Articles are tracked on the MAPPED ArticleClass (single taxonomy: app.loose_articles), with
        # the raw COCO label as a vote, so cup/bottle flicker on one object still confirms one track.
        objects_in = []
        for d in dets:
            if d.label == "person":
                continue
            cls, mapped_conf = map_detector_label(d.label, d.confidence)
            if cls is not None:
                objects_in.append(
                    TrackInput(
                        d.bbox, d.confidence, cls.value,
                        {"article_class": cls, "conf": mapped_conf, "raw_label": d.label, "raw_conf": d.confidence},
                        vote_label=d.label,
                    )
                )  # fmt: skip
        self.person_tracker.update(persons_in, frame_ts)
        persons_vis = self.person_tracker.visible(confirmed_only=False)
        confirmed = [t for t in persons_vis if t.confirmed]

        # --- frame quality
        gray, light, umap, block = picture_quality(frame, s)
        global_occ = float(umap.mean())
        small_scale = gray.shape[1] / w

        # --- seats
        anchors = None  # default: the bottom of the box must be inside the seat
        if self.camera.seated_point == "body":
            anchors = {t.track_id: ((t.bbox[0] + t.bbox[2]) / 2, (t.bbox[1] + t.bbox[3]) / 2) for t in confirmed}
        assigned = calib.assign_seats([(t.track_id, t.bbox) for t in confirmed], s.seat_min_overlap, anchors)
        by_id = {t.track_id: t for t in persons_vis}
        seat_obs: list[SeatObservation] = []
        seat_states: dict[str, str] = {}
        annot_kps: dict[str, list[Keypoint]] = {}
        assigned_ids = {pid for pid, _ in assigned.values()}
        seat_of = {pid: sid for sid, (pid, _) in assigned.items()}
        occ_min = self.config.confidence.occupancy_min_conf
        live = {t.track_id for t in self.person_tracker.live()}
        self._last_seat = {pid: sid for pid, sid in self._last_seat.items() if pid in live and pid not in by_id} | seat_of

        # --- pose: seated riders first, then other confirmed persons round-robin, time-budgeted
        fresh_pose = self._run_pose(frame, confirmed, [p for p, _ in assigned.values()], assigned_ids, fid, frame_ts)

        # --- wrist crops: small handheld articles (phones) at higher resolution, then object tracking
        if model_ok:
            for d in self._hand_crop_detections(frame, confirmed, fresh_pose, fid):
                cls, mapped_conf = map_detector_label(d.label, d.confidence)
                if cls is None:
                    continue
                cand = TrackInput(
                    d.bbox, d.confidence, cls.value,
                    {"article_class": cls, "conf": mapped_conf, "raw_label": d.label, "raw_conf": d.confidence,
                     "via": "wrist-crop"},
                    vote_label=d.label,
                )  # fmt: skip
                dup = [o for o in objects_in if o.label == cand.label and _iou(o.bbox, cand.bbox) >= 0.3]
                if not dup:
                    objects_in.append(cand)
                elif cand.confidence > max(o.confidence for o in dup):
                    objects_in[objects_in.index(dup[0])] = cand
        self.object_tracker.update(objects_in, frame_ts)
        objects_vis = self.object_tracker.visible(confirmed_only=True)

        # --- motion features per confirmed person (keypoints + Kalman velocity + nearby objects)
        object_refs = [
            ObjectRef(
                t.track_id, t.bbox, getattr(t.extra.get("article_class"), "value", str(t.extra.get("article_class"))),
                t.voted_label, float(t.extra.get("conf", t.confidence)),
            )
            for t in objects_vis
            if t.extra.get("article_class") is not None
        ]  # fmt: skip
        features: dict[str, dict[str, MotionFeature]] = {}
        feature_kp_age: dict[str, int | None] = {}
        for t in confirmed:
            sid_t = seat_of.get(t.track_id)
            max_age = s.posture_kp_max_age if sid_t is not None else s.overlay_kp_max_age
            cached = self._pose_cache.get(t.track_id, t.bbox, fid, max_age)
            feature_kp_age[t.track_id] = cached[1] if cached else None
            poly_t = calib.seat_polygons.get(sid_t) if sid_t is not None else None
            features[t.track_id] = person_features(t.bbox, cached[0] if cached else None, poly_t, object_refs)
        for sid in self.config.seat_ids():
            poly = calib.seat_polygons.get(sid)
            if poly is None:
                continue  # not covered by this camera: domain marks UNKNOWN
            occ_frac, occ_measurable = self._seat_occlusion(umap, poly, small_scale, block)
            seat_crop = self._crop(frame, poly)
            r_state, r_conf = self.restraint.classify(seat_crop)
            b_state, b_conf = self.belt.classify(seat_crop)
            detail: dict[str, Any] = dict(self.restraint.detail())
            detail.update(self.belt.detail())
            if not occ_measurable:
                detail["occlusion"] = "occlusion not measurable (seat smaller than the occlusion grid)"
            if calib_mismatch:
                occ_frac = 1.0
                detail["calibration"] = "calibration mismatch"
            common = dict(
                seat_id=sid,
                restraint=r_state,
                restraint_conf=r_conf,
                belt=b_state,
                belt_conf=b_conf,
                occluded=calib_mismatch or occ_frac >= self.config.confidence.max_occlusion_fraction,
                occlusion_fraction=round(occ_frac, 3),
                source=MI,
            )
            unverifiable = None
            if calib_mismatch:
                unverifiable = ("calibration mismatch: seat polygons do not fit this frame", "UNKNOWN (calibration mismatch)")
            elif not model_ok:
                unverifiable = ("person detector unavailable", "UNKNOWN (detector unavailable)")
            if unverifiable is not None:
                detail["reason"] = unverifiable[0]
                seat_obs.append(SeatObservation(occupancy=Occupancy.UNKNOWN, occupancy_conf=0.0, detail=detail, **common))
                seat_states[sid] = unverifiable[1]
                continue
            if sid in assigned:
                pid, overlap = assigned[sid]
                trk = by_id[pid]
                if trk.confidence < s.seat_person_min_conf:
                    detail["reason"] = "rider detection below seat confidence threshold"
                    seat_obs.append(SeatObservation(occupancy=Occupancy.UNKNOWN, occupancy_conf=0.0, detail=detail, **common))
                    seat_states[sid] = f"UNKNOWN (low-confidence rider {trk.confidence:.2f})"
                    continue
                cached = self._pose_cache.get(pid, trk.bbox, fid, s.posture_kp_max_age)
                kps = [k for k in pts_to_keypoints(cached[0] if cached else None) if k.confidence > 0.0]
                annot_kps[pid] = kps
                posture, p_conf, p_detail = classify_posture(
                    trk.bbox, poly, kps, method=self.pose.method if kps else "bbox-heuristic"
                )
                feats = features.get(pid)
                if feats:
                    posture, p_conf, extra_detail = combine_posture(posture, p_conf, feats)
                    p_detail.update(extra_detail)
                    p_detail["motion_features"] = {k: f.as_dict() for k, f in feats.items()}
                p_detail["keypoints_age_frames"] = cached[1] if cached else None
                p_detail["speed_px_s"] = round(float(np.hypot(*trk.velocity)), 1) if isinstance(trk, KTrack) else None
                detail.update(p_detail)
                detail["seat_overlap"] = round(overlap, 3)
                seat_obs.append(
                    SeatObservation(
                        occupancy=Occupancy.OCCUPIED,
                        occupancy_conf=round(trk.confidence, 4),
                        rider_track_id=pid,
                        rider_bbox=self._bbox(trk.bbox),
                        keypoints=[self._kp(k) for k in kps],
                        posture=posture,
                        posture_conf=round(p_conf, 4),
                        detail=detail,
                        **common,
                    )
                )
                seat_states[sid] = "OCCUPIED"
            else:
                # Anything person-like touching the seat that we could not confirm -> UNKNOWN, not EMPTY.
                doubtful = [
                    t for t in persons_vis
                    if (not t.confirmed or t.track_id not in assigned_ids)
                    and overlap_fraction(t.bbox, poly) >= s.seat_min_overlap * 0.5
                ]  # fmt: skip
                # The detector missed somebody for a moment, and the tracker still follows them: that seat is not empty.
                # Not the seat next to it, when they only reached into that one.
                just_lost = [
                    t for t in self.person_tracker.live()
                    if t.confirmed and t.time_since_update > 0 and self._last_seat.get(t.track_id, sid) == sid
                    and overlap_fraction(t.bbox, poly) >= s.seat_min_overlap * 0.5
                ]  # fmt: skip
                if doubtful or just_lost:
                    detail["reason"] = (
                        "unconfirmed or non-seated person overlaps seat" if doubtful else "a person was seen here a moment ago"
                    )
                    seat_obs.append(SeatObservation(occupancy=Occupancy.UNKNOWN, occupancy_conf=0.0, detail=detail, **common))
                    seat_states[sid] = "UNKNOWN (person overlaps seat)" if doubtful else "UNKNOWN (person lost a moment ago)"
                else:
                    detail["empty_reason"] = "no person detected in seat region"
                    seat_obs.append(
                        SeatObservation(
                            occupancy=Occupancy.EMPTY,
                            occupancy_conf=s.empty_conf,
                            posture=Posture.UNKNOWN,
                            detail=detail,
                            **common,
                        )
                    )
                    # Draw what the domain will conclude: below occupancy_min_conf this is not EMPTY.
                    seat_states[sid] = (
                        "EMPTY" if s.empty_conf >= occ_min else f"UNKNOWN (no person detected {s.empty_conf:.2f})"
                    )

        # --- non-seated persons (no operator identification; gesture never inferred)
        persons_obs = [
            PersonObservation(
                track_id=t.track_id,
                role=PersonRole.UNKNOWN,
                bbox=self._bbox(t.bbox),
                confidence=round(t.confidence, 4),
                gesture=OperatorGesture.NONE,
                gesture_conf=0.0,
                source=MI,
            )
            for t in confirmed
            if t.track_id not in assigned_ids
        ]

        # --- loose-article candidates
        # "In hand" from the wrist-object heuristic (conf <= 0.6). HAND is an UNSECURED location,
        # so this can only make the loose-article check stricter, and below secured_min_conf the
        # engine ignores the claim and derives the location from zones / seats as before.
        held: dict[str, float] = {}
        for feats in features.values():
            ho = feats.get("hand_object")
            if ho is not None and ho.value is True and ho.conf >= FLAG_MIN_CONF:
                oid = str(ho.detail.get("object_track_id"))
                held[oid] = max(held.get(oid, 0.0), ho.conf)
        articles = []
        for t in objects_vis:
            cls = t.extra.get("article_class")
            if cls is None:
                continue
            hand_kw: dict[str, Any] = (
                {"observed_location": ArticleLocation.HAND, "containment_conf": round(held[t.track_id], 3)}
                if t.track_id in held
                else {}
            )
            articles.append(
                ArticleObservation(
                    observation_id=f"f{fid}-{t.track_id}",
                    track_hint=t.track_id,
                    article_class=cls,
                    raw_label=t.voted_label,  # confidence-weighted majority raw label of the track
                    raw_confidence=round(float(t.extra.get("raw_conf", t.confidence)), 4),
                    confidence=round(float(t.extra.get("conf", t.confidence)), 4),
                    bbox=self._bbox(t.bbox),
                    source=MI,
                    **hand_kw,
                )
            )

        # --- health
        self._processed_walls.append(wall)
        fps = self._fps()
        status = CameraStatus.OK
        hc = self.config.system_health
        if light < hc.min_lighting_score or global_occ > hc.max_global_occlusion or fps < hc.min_fps or calib_mismatch:
            status = CameraStatus.DEGRADED
        notes = list(getattr(self.detector, "notes", None) or [])
        # A hand check that failed must not end as "no loose articles": block until that person's
        # hands are read again or the person has left.
        self._hand_unread &= {t.track_id for t in self.person_tracker.live()}
        hands_ok = not self._hand_unread
        if not hands_ok:
            notes.append("phone check failed: a rider's hands could not be read, check for phones in person")
        slow = self._too_slow_message()
        if slow:
            notes.append(slow)
            status = CameraStatus.DEGRADED if status == CameraStatus.OK else status
        health = CameraHealth(
            camera_id=self.camera_id,
            status=status,
            frame_timestamp=frame_ts,
            fps=round(fps, 2),
            inference_latency_ms=round(self.last_latency_ms, 2),
            dropped_frames=self.dropped_frames,
            lighting_score=round(light, 3),
            global_occlusion=round(global_occ, 3),
            model_available=model_ok and hands_ok,
            model_name=self.detector.name,
            model_version=self.detector.version,
            error="; ".join(e for e in (calib_msg, model_err, *notes) if e) or None,
        )
        self.last_health = health
        self._last_frame_timestamp = frame_ts

        obs = FrameObservation(
            frame_id=fid,
            timestamp=frame_ts,
            camera_id=self.camera_id,
            mode=RunMode.VIDEO,
            source=MI,
            source_version=self.source_version,
            seats=seat_obs,
            articles=articles,
            persons=persons_obs,
            gates=[],
            # The train is not observed by this camera / pipeline: not present-and-unaligned, just unknown.
            train=TrainObservation(present=False, aligned=False, confidence=0.0, source=MI),
            health=health,
            loading_complete=self._loading_complete,
        )

        # --- annotation (frame pixel space)
        for t in confirmed:  # display keypoints for non-seated persons too (cached up to overlay_kp_max_age)
            if t.track_id not in annot_kps:
                c = self._pose_cache.get(t.track_id, t.bbox, fid, s.overlay_kp_max_age)
                if c is not None:
                    annot_kps[t.track_id] = [k for k in pts_to_keypoints(c[0]) if k.confidence > 0.0]
        boxes = [
            AnnotationBox(
                t.bbox, "person", t.confidence, t.track_id, "person", annot_kps.get(t.track_id, []),
                note="" if t.confirmed else "(tentative)",
            )
            for t in persons_vis
        ]  # fmt: skip
        boxes += [AnnotationBox(t.bbox, t.voted_label, t.confidence, t.track_id, "object") for t in objects_vis]
        face_blur = self.config.privacy.face_blur
        # Blur placement uses only keypoints from a pose that ran on THIS frame; cached (shifted)
        # keypoints could put the blur next to the face, so those tracks get the box-top region.
        blur_kps = {tid: [k for k in pts_to_keypoints(pts) if k.confidence > 0.0] for tid, pts in fresh_pose.items()}
        blur_boxes = self._blur_boxes(dets + blur_extra, blur_kps) if face_blur and model_ok else []
        full_frame_privacy = face_blur and not model_ok
        privacy = apply_privacy(frame, blur_boxes, face_blur, full_frame_privacy)
        self._latest_privacy = (fid, privacy[0])  # graphics-free blurred frame (annotate=0)
        hud = [
            f"{self.detector.name} {self.detector.version}" + ("" if model_ok else " UNAVAILABLE"),
            f"infer {self.last_latency_ms:.0f} ms | {fps:.1f} fps | lost {self.dropped_frames} | budget-skipped {self.skipped_frames}",
            f"pose: {self.pose.method} | restraint: {self.restraint.name}",
            f"light {light:.2f} | occlusion {global_occ:.2f} | {'CHECKING' if self._loading_complete else 'LOADING'}",
            "train: not observed by this camera (UNKNOWN)",
        ]
        if s.plain_picture:
            hud = hud[:1] if not model_ok else []
        if calib_mismatch:
            hud.append("CALIBRATION MISMATCH - seats unverifiable")
        try:
            jpeg = annotate_jpeg(
                frame, calib, boxes, seat_states=seat_states, hud_lines=hud,
                face_blur=face_blur, quality=s.jpeg_quality,
                blur_boxes=blur_boxes, full_frame_privacy=full_frame_privacy, privacy=privacy,
                seat_tags={sid: bench_seat_name(sid) for sid in self.camera.seat_regions} if s.plain_picture else None,
            )  # fmt: skip
        except Exception as e:  # pragma: no cover - annotation must never take the pipeline down
            log.warning("annotation failed: %s", e)
            jpeg = None
        self.latest_jpeg = jpeg
        self.latest_jpeg_frame_id = fid if jpeg is not None else None

        # --- structured overlay for client-side rendering (VIDEO mode WebSocket "vision" message)
        self.last_process_ms = (time.perf_counter() - t_start) * 1000.0
        self._update_shedding(fid)
        try:
            overlay = self._build_overlay(
                fid, frame_ts, now, w, h, fps, calib, seat_states, assigned, features, feature_kp_age,
                model_ok, privacy[1], len(confirmed), len(fresh_pose),
            )  # fmt: skip
            problem = view_problem(light, hc.min_lighting_score, global_occ, hc.max_global_occlusion)
            scores, unseen = self._hands_at_the_seats(calib, {sid: pid for sid, (pid, _) in assigned.items()}, fid)
            self.latest_overlay = with_readings(overlay, seat_obs, problem, self._phone_model, scores, unseen)
        except Exception as e:  # pragma: no cover - the overlay must never take the pipeline down
            log.warning("overlay failed: %s", e)
            self.latest_overlay = None
        return SourceFrame(observation=obs, annotated_jpeg=jpeg, events=events)

    # ------------------------------------------------------------------ pose / overlay

    def _update_shedding(self, fid: int) -> None:
        """Adapt the optional work to the CPU (see PipelineSettings.load_shedding)."""
        ms = self.last_process_ms
        self._proc_ema = ms if self._proc_ema is None else 0.7 * self._proc_ema + 0.3 * ms
        s = self.settings
        if not s.load_shedding:
            return
        period = self._frame_budget_ms()
        since = fid - self._shed_changed_fid
        if self._proc_ema > s.shed_high_frac * period and self.shed_level < 3 and since >= 3:
            soon = since < 2 * s.shed_retry_frames
            if soon and self._shed_restored:  # the work that came back did not fit
                self._shed_wait = min(2 * self._shed_wait, 8 * s.shed_retry_frames)
            elif not soon:  # one more step right after such a try is still the same try: it keeps the longer wait
                self._shed_wait = s.shed_retry_frames
            self.shed_level += 1
            self._shed_changed_fid, self._shed_restored = fid, False
        elif self._proc_ema < s.shed_low_frac * period and self.shed_level > 0 and since >= self._shed_wait:
            self.shed_level -= 1
            self._shed_changed_fid, self._shed_restored = fid, True

    def _frame_budget_ms(self) -> float:
        """Per-frame time budget: the processing period, but never shorter than 1 / shed_target_fps."""
        s = self.settings
        return 1000.0 / max(1e-6, min(s.max_process_fps, s.shed_target_fps))

    def _too_slow_message(self) -> str | None:
        s = self.settings
        period = 1000.0 / max(1e-6, min(s.max_process_fps, 10.0))  # not the shedding budget: this limit stays strict
        ema = self._proc_ema
        if ema is None or ema <= 1.5 * period or (s.load_shedding and self.shed_level < 3):
            return None
        return (
            f"processing too slow: {ema:.0f} ms/frame for a {period:.0f} ms budget "
            f"({1000.0 / ema:.1f} fps possible on this CPU; optional work already shed)"
        )

    def _hand_crop_detections(self, frame: np.ndarray, confirmed: list, fresh_pose: dict, fid: int) -> list[Detection]:
        """Detector on crops around the wrists of persons posed this frame (round-robin, capped)."""
        s = self.settings
        self.last_hand_ms, self.last_hand_crops = 0.0, 0
        max_crops = 0 if self.shed_level >= 2 else (min(1, s.hand_crops_max) if self.shed_level == 1 else s.hand_crops_max)
        if max_crops <= 0 or not fresh_pose:
            return []
        h, w = frame.shape[:2]
        by_id = {t.track_id: t for t in confirmed}
        cands = [(tid, by_id[tid].bbox, pts) for tid, pts in fresh_pose.items() if tid in by_id]
        regions = wrist_crop_regions(cands, (w, h))
        regions.sort(key=lambda r: self._hand_rr.get(r[0], -1))
        t0 = time.perf_counter()
        out: list[Detection] = []
        for i, region in enumerate(regions[:max_crops]):
            if i and (time.perf_counter() - t0) * 1000.0 + self._hand_call_ema > s.hand_crop_budget_ms:
                break
            tc = time.perf_counter()
            self._hand_rr[region[0]] = fid
            unread: set[str] = set()
            scores: dict[str, float] = {}
            try:
                out += detect_articles_in_crops(self.detector, frame, [region], unread=unread, scores=scores)
            except Exception as e:
                log.warning("wrist-crop detection failed: %s", e)
                unread.add(region[0])
            self._hand_unread.discard(region[0])
            self._hand_unread |= unread
            self._hand_scores.pop(region[0], None)
            self._hand_scores.update({pid: (score, fid) for pid, score in scores.items()})
            self._wrists.pop(region[0], None)
            if region[0] in scores:  # always the hands that this score is about, never those of an older picture
                self._wrists[region[0]] = (wrists := visible_wrists(fresh_pose[region[0]]), fid)
                if len(wrists) == 2:
                    self._both_hands[region[0]] = fid
            self.last_hand_crops += 1
            call_ms = (time.perf_counter() - tc) * 1000.0
            self._hand_call_ema = call_ms if not self._hand_call_ema else 0.7 * self._hand_call_ema + 0.3 * call_ms
        live = {t.track_id for t in self.person_tracker.live()}
        self._hand_rr = {k: v for k, v in self._hand_rr.items() if k in live}
        self._hand_scores = {k: v for k, v in self._hand_scores.items() if k in live}
        self._wrists = {k: v for k, v in self._wrists.items() if k in live}
        self._both_hands = {k: v for k, v in self._both_hands.items() if k in live}
        self.last_hand_ms = (time.perf_counter() - t0) * 1000.0
        return out

    def _wrists_since(self, pid: str, fid: int) -> list[tuple[float, float]]:
        """The wrists that the phone model's last score is about."""
        wrists, at = self._wrists.get(pid, ([], fid))
        return wrists if at >= fid - self.settings.overlay_kp_max_age else []

    def _hands_at_the_seats(
        self, calib: CameraCalibration, riders: dict[str, str], fid: int
    ) -> tuple[dict[str, float], set[str]]:
        """What the bench screen may say about phones: {seat: the phone model's highest score for the hands there}, and the
        seats where it has not looked at every hand lately. DISPLAY ONLY. The hands at a seat are those of its rider and of
        everybody who has a hand in it, like a helper at the lap bar (who may count as the rider of an empty chair). When
        nobody knows where a helper's hands are, they count at every seat the helper stands at. Somebody the detector
        misses for a moment stays."""
        if self._phone_model["phone_gate"] is None:
            return {}, set()
        s = self.settings
        oldest = fid - s.overlay_kp_max_age
        scores = {pid: score for pid, (score, at) in self._hand_scores.items() if at >= oldest}
        people = [t for t in self.person_tracker.live() if t.confirmed and t.time_since_update <= s.overlay_kp_max_age]
        wrists = {t.track_id: self._wrists_since(t.track_id, fid) for t in people}
        both_seen = {pid for pid, at in self._both_hands.items() if at >= oldest}
        in_seat = {(pid, sid) for pid, seen in wrists.items() for sid, poly in calib.seat_polygons.items()
                   if any(point_in_polygon(w, poly) for w in seen)}  # fmt: skip
        placed = {pid for pid, _ in in_seat if len(wrists[pid]) == 2}
        others = [t for t in people if t.track_id not in riders.values() and t.track_id not in placed]
        best: dict[str, float] = {}
        unseen: set[str] = set()
        for sid, poly in calib.seat_polygons.items():
            here = {pid for pid, seat in in_seat if seat == sid}
            here |= {t.track_id for t in others if overlap_fraction(t.bbox, poly) >= s.seat_min_overlap * 0.5}
            if sid in riders:
                here.add(riders[sid])
            if looked_at := here & scores.keys():
                best[sid] = max(scores[pid] for pid in looked_at)
            if here - both_seen:
                unseen.add(sid)
        return best, unseen

    def _run_pose(
        self, frame: np.ndarray, confirmed: list, priority: list[str], seated: set[str], fid: int, t: float
    ) -> dict[str, list[tuple[float, float, float]]]:
        """Pose on confirmed person crops: seated riders first, then round-robin, at most
        ``max_pose_persons`` crops and ``pose_budget_ms`` per frame. Returns the keypoints
        (COCO-17, smoothed) of the tracks posed on this frame. Without a pose model nothing
        runs and every track's keypoints stay None (never fabricated)."""
        s = self.settings
        live_ids = {x.track_id for x in self.person_tracker.live()}
        self._pose_cache.prune(live_ids)
        self.last_pose_ms = 0.0
        self.last_pose_attempts = self.last_pose_empty = self.last_pose_rejected = 0
        if not self.pose.available or not confirmed:
            return {}
        if self.shed_level >= 3 and fid % 2:
            return {}  # load shedding: pose every other frame
        max_n = 1 if self.shed_level >= 2 else s.max_pose_persons
        by_id = {x.track_id: x for x in confirmed}
        order = self._pose_cache.schedule(list(by_id), priority, max_n)
        t0 = time.perf_counter()
        fresh: dict[str, list[tuple[float, float, float]]] = {}
        for i, tid in enumerate(order):
            # stop before a crop that would (by the running average) overrun the budget
            if i and (time.perf_counter() - t0) * 1000.0 + self._pose_call_ema > s.pose_budget_ms:
                break
            tc = time.perf_counter()
            trk = by_id[tid]
            self._pose_cache.mark_attempt(tid, fid)
            # Non-seated persons get a wider crop (+15 % per side; MediaPipe's own person detector
            # misses small, tightly cropped people: 0/4 -> 4/4 poses on cc_ttd_prestage). Seated
            # riders keep the tight crop because neighbours sit right next to them.
            box = trk.bbox if tid in seated else _expand(trk.bbox, 0.15, frame.shape[1], frame.shape[0])
            try:
                raw = self.pose.estimate(frame, box)
            except Exception as e:
                log.warning("pose failed: %s", e)
                raw = []
            pts = to_coco17(raw)
            self.last_pose_attempts += 1
            self.last_pose_empty += int(pts is None)
            # Seated riders are checked against their seat polygon in classify_posture; anyone
            # else must at least have the pose anchored inside their own box.
            if pts is not None and tid not in seated and not pose_anchor_in_box(pts, trk.bbox):
                pts = None
                self.last_pose_rejected += 1
            self._pose_cache.put(tid, pts, trk.bbox, fid, t)
            call_ms = (time.perf_counter() - tc) * 1000.0
            self._pose_call_ema = call_ms if not self._pose_call_ema else 0.7 * self._pose_call_ema + 0.3 * call_ms
            if pts is not None:
                fresh[tid] = self._pose_cache.entries[tid].pts
        self.last_pose_ms = (time.perf_counter() - t0) * 1000.0
        return fresh

    def _build_overlay(
        self, fid: int, frame_ts: float, now: float, w: int, h: int, fps: float, calib: CameraCalibration,
        seat_states: dict[str, str], assigned: dict, features: dict[str, dict[str, MotionFeature]],
        feature_kp_age: dict[str, int | None], model_ok: bool, privacy_text: str, n_persons: int, n_posed: int,
    ) -> VisionOverlay:  # fmt: skip
        s = self.settings
        seat_of = {pid: sid for sid, (pid, _) in assigned.items()}

        def clip(b) -> tuple[float, float, float, float]:
            x1, y1, x2, y2 = (finite(v) for v in b)
            return (min(max(x1, 0.0), w), min(max(y1, 0.0), h), min(max(x2, 0.0), w), min(max(y2, 0.0), h))

        def seat_at(b) -> str | None:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            for sid, poly in calib.seat_polygons.items():
                if point_in_polygon((cx, cy), poly):
                    return sid
            return None

        tracks: list[OverlayTrack] = []
        for kind, tracker in (("person", self.person_tracker), ("object", self.object_tracker)):
            for t in tracker.live():
                lost = t.time_since_update > 0
                if lost and not t.confirmed:
                    continue  # a tentative box that vanished is not worth drawing
                box = clip(t.predicted_bbox if lost and isinstance(t, KTrack) else t.bbox)
                pts = None
                if kind == "person" and not lost and t.confirmed:
                    c = self._pose_cache.get(t.track_id, t.bbox, fid, s.overlay_kp_max_age)
                    pts = c[0] if c else None
                if not lost:
                    hx, hy = hip_center(t.bbox, pts) if kind == "person" else ((t.bbox[0] + t.bbox[2]) / 2, (t.bbox[1] + t.bbox[3]) / 2)
                    self._trails.add(t.track_id, frame_ts, hx, hy)
                flags = []
                if not t.confirmed:
                    flags.append("new")
                if lost:
                    flags.append("lost")
                if kind == "person" and not lost:
                    flags += feature_flags(features.get(t.track_id, {}))
                vx, vy = t.velocity if isinstance(t, KTrack) else (0.0, 0.0)
                cls = t.extra.get("article_class")
                tracks.append(
                    OverlayTrack(
                        track_id=t.track_id,
                        kind=kind,  # type: ignore[arg-type]
                        label="person" if kind == "person" else t.voted_label,
                        article_class=None if cls is None else getattr(cls, "value", str(cls)),
                        bbox=box,
                        conf=finite(t.confidence, 3),
                        velocity=(finite(vx), finite(vy)),
                        trail=self._trails.get(t.track_id)[-40:],
                        keypoints=[(finite(x), finite(y), finite(sc, 3)) for x, y, sc in pts] if pts else None,
                        seat_id=seat_of.get(t.track_id) if kind == "person" else seat_at(t.bbox),
                        flags=flags,
                        age_frames=int(t.age),
                    )
                )
        live_ids = {x.track_id for x in self.person_tracker.live()} | {x.track_id for x in self.object_tracker.live()}
        self._trails.prune(live_ids)

        seats = [
            OverlaySeat(
                seat_id=sid,
                polygon=[(finite(x), finite(y)) for x, y in poly.tolist()],
                status=provisional_seat_status(seat_states.get(sid, "UNKNOWN")),  # type: ignore[arg-type]
                occupant=assigned[sid][0] if sid in assigned else None,
            )
            for sid, poly in calib.seat_polygons.items()
        ]
        notes = [f"restraint: {self.restraint.name} ({_bar_note(self.restraint.detail())})"]
        if not model_ok:
            notes.append(f"person detector unavailable: {self._model_error() or 'model error'}")
        if not self.pose.available:
            notes.append(f"pose unavailable ({getattr(self.pose, 'error', None) or 'no model'}): keypoints null")
        elif n_persons:
            notes.append(
                f"pose: {n_posed}/{n_persons} persons posed this frame (round-robin, {self.last_pose_ms:.0f} ms); "
                f"keypoints up to {s.overlay_kp_max_age} frames old are shifted with the box"
            )
        if self.shed_level:
            notes.append(
                f"load shedding level {self.shed_level}/3 (processing {self._proc_ema or 0:.0f} ms/frame): "
                + ["", "no tiled pass, 1 wrist crop", "no tiled pass / wrist crops, pose 1 crop per frame",
                   "no tiled pass / wrist crops, pose 1 crop every other frame"][self.shed_level]
            )  # fmt: skip
        if self.last_tiled:
            notes.append(f"crowd: {s.tile_cols}-tile detection pass ({self.last_tile_ms:.0f} ms)")
        if self.last_hand_crops:
            notes.append(f"wrist crops: {self.last_hand_crops} small-object detection crop(s) ({self.last_hand_ms:.0f} ms)")
        if self._hand_unread:
            notes.append("phone check failed")  # the bench screen reads this
        if self._webcam_back:
            notes.append(WEBCAM_BACK_NOTE)  # a Mac can come back on another camera: the bench screen says so
        if self.kind == "file":
            notes.append(RECORDED_NOTE)
        notes.append("motion flags are unevaluated geometric heuristics (confidence <= 0.6)")
        if privacy_text:
            notes.append(privacy_text)
        latency_ms = max(0.0, (now - frame_ts) * 1000.0) + self.last_process_ms
        return VisionOverlay(
            camera_id=self.camera_id,
            frame_id=fid,
            t=finite(frame_ts, 3),
            width=int(w),
            height=int(h),
            fps=finite(fps, 2),
            latency_ms=finite(latency_ms, 1),
            model=OverlayModelInfo(
                detector=f"{self.detector.name}/{self.detector.version}" + ("" if model_ok else " (unavailable)"),
                pose=self.pose.name if self.pose.available else None,
                tracker=TRACKER_NAME,
            ),
            tracks=tracks,
            seats=seats,
            notes=notes,
        )

    def latest_raw_jpeg(self) -> tuple[int, bytes] | None:
        """(frame_id, JPEG) of the latest processed frame after the privacy step (face blur /
        full-frame pixelation) but WITHOUT any burned-in graphics. Encoded lazily, once per frame."""
        latest = self._latest_privacy
        if latest is None:
            return None
        fid, img = latest
        with self._raw_lock:
            cached = self._raw_jpeg_cache
            if cached is not None and cached[0] == fid:
                return cached
            out = (fid, encode_jpeg(img, self.settings.jpeg_quality))
            self._raw_jpeg_cache = out
            return out

    def latest_annotated_jpeg(self) -> tuple[int, bytes] | None:
        jpeg, fid = self.latest_jpeg, self.latest_jpeg_frame_id
        if jpeg is None or fid is None:
            return None
        return fid, jpeg

    def _blur_boxes(self, dets: list[Detection], annot_kps: dict[str, list[Keypoint]]) -> list[AnnotationBox]:
        """Regions to obscure: every LIVE person track (including tracks not re-detected this
        frame: at their last bbox AND at their Kalman-predicted box, up to max_age frames) plus
        raw person detections down to ``blur_person_min_conf`` that do not duplicate a track matched
        in this frame. A lost track stands where the person WAS, so it never stands in for a detection.
        Used for blur only."""
        live = self.person_tracker.live()
        out = [
            AnnotationBox(t.bbox, "person", t.confidence, t.track_id, "person", annot_kps.get(t.track_id, []))
            for t in live
        ]
        out += [
            AnnotationBox(t.predicted_bbox, "person", t.confidence, t.track_id, "person")
            for t in live
            if t.time_since_update > 0 and isinstance(t, KTrack)
        ]
        raw = [d for d in dets if d.label == "person" and d.confidence >= self.settings.blur_person_min_conf]
        if raw:
            trk = np.array([t.bbox for t in live if t.time_since_update == 0], dtype=np.float32).reshape(-1, 4)
            ious = iou_matrix(np.array([d.bbox for d in raw], dtype=np.float32), trk)
            for i, d in enumerate(raw):
                if ious.shape[1] == 0 or float(ious[i].max()) < 0.5:
                    out.append(AnnotationBox(d.bbox, "person", d.confidence, None, "person"))
        return out

    def _bbox(self, b: tuple[float, float, float, float]) -> BBox:
        x1, y1, x2, y2 = self._calib.to_camera_coords(b)  # type: ignore[union-attr]
        return BBox(x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1))

    def _kp(self, k: Keypoint) -> Keypoint:
        x, y = self._calib.to_camera_point(k.x, k.y)  # type: ignore[union-attr]
        return Keypoint(name=k.name, x=round(x, 1), y=round(y, 1), confidence=round(k.confidence, 3))

    @staticmethod
    def _crop(frame: np.ndarray, poly: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        x1, y1 = int(max(0, poly[:, 0].min())), int(max(0, poly[:, 1].min()))
        x2, y2 = int(min(w, poly[:, 0].max())), int(min(h, poly[:, 1].max()))
        return frame[y1:y2, x1:x2]

    @staticmethod
    def _seat_occlusion(umap: np.ndarray, poly: np.ndarray, small_scale: float, block: int) -> tuple[float, bool]:
        """(fraction of near-uniform grid blocks inside the seat, measurable?)."""
        gh, gw = umap.shape
        inside = total = 0
        for gy in range(gh):
            for gx in range(gw):
                cx = (gx + 0.5) * block / small_scale
                cy = (gy + 0.5) * block / small_scale
                if point_in_polygon((cx, cy), poly):
                    total += 1
                    inside += int(umap[gy, gx])
        if not total:
            return 1.0, False  # no grid block centre inside the seat: fail safe, treat as occluded
        return inside / total, True


def _phone_model() -> dict[str, Any]:
    """What the bench screen has to know about the phone model: is there one, did it pass its gate, did it load?"""
    from . import phone_classifier as phones

    model = phones.get_phone_classifier()
    if model is None:
        return {"phone_gate": None, "phone_not_loaded": (phones.models_dir() / phones.PHONE_MODEL_FILE).is_file()}
    passed = getattr(getattr(model, "gate", None), "passed", None) is True
    return {"phone_gate": "passed" if passed else "not passed", "phone_not_loaded": False}


def _bar_note(detail: dict[str, Any]) -> str:
    """Which lap-bar model is in use, in words, for the notes of the live view."""
    if detail.get("restraint_model_error"):
        return "the model file did not load: UNKNOWN"
    gate = detail.get("restraint_gate")
    if gate is None:
        return "no trained restraint model: UNKNOWN"
    return "it passed its gate" if gate == "passed" else "not validated: it can only make a seat stricter"


def _expand(b, frac: float, w: int, h: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = b
    dx, dy = (x2 - x1) * frac, (y2 - y1) * frac
    return (max(0.0, x1 - dx), max(0.0, y1 - dy), min(float(w), x2 + dx), min(float(h), y2 + dy))


def _iou(a, b) -> float:
    return float(iou_matrix(np.array([a], np.float32), np.array([b], np.float32))[0, 0])


def calib_overlap(calib: CameraCalibration, bbox, poly) -> float:
    """Back-compat helper: overlap_fraction (intersection / min area)."""
    return overlap_fraction(bbox, poly)
