"""VideoSource: OpenCV capture -> YOLOX detection -> IoU tracking -> seat calibration
-> pose/posture -> restraint (placeholder) -> FrameObservation (MODEL_INFERENCE).

Implements ``app.domain.interfaces.FrameSource`` for video mode.

Honesty rules baked in here (see docs/CV_PIPELINE.md):
* Restraint comes from the restraint classifier; the default placeholder always
  says UNKNOWN / 0.0. Belt is always NOT_VISIBLE. No gates are observed. The
  train is reported present=True, aligned=False, confidence 0.0 (not measured).
* A seat with no calibration polygon is omitted, so the domain marks it UNKNOWN.
* EMPTY is reported with modest confidence (0.75), and a seat overlapped by a
  tentative or low-confidence person is UNKNOWN, never EMPTY.
* When no new frame has arrived, ``next_frame`` returns None (the RunManager's
  freshness rule turns a dead feed into FAULT). After ``stale_frame_timeout_ms``
  a health-only observation with status STALE is also emitted, and if the
  capture cannot be opened a FAILED observation is emitted.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.domain.interfaces import SourceFrame
from app.domain.models import (
    ArticleObservation,
    BBox,
    BeltState,
    CameraHealth,
    CameraStatus,
    EvidenceSource,
    FrameObservation,
    Keypoint,
    Occupancy,
    OperatorGesture,
    PersonObservation,
    PersonRole,
    Posture,
    RideConfig,
    RunMode,
    SeatObservation,
    StationState,
    TrainObservation,
)

from .annotation import AnnotationBox, annotate_jpeg
from .calibration import CameraCalibration, point_in_polygon
from .detectors import Detection, Detector, create_detector
from .paths import sample_data_dir
from .pose import PoseEstimator, classify_posture, create_pose_estimator
from .restraint import RestraintClassifier, create_restraint_classifier
from .taxonomy_map import map_coco_label
from .tracking import IouTracker, TrackInput

log = logging.getLogger(__name__)

TRACKER_VERSION = "iou-tracker/1"
MI = EvidenceSource.MODEL_INFERENCE
SIM_ONLY_COMMANDS = {
    "inject_fault", "clear_faults", "load_scenario", "resolve_article", "set_restraint", "add_article",
    "remove_article", "move_article", "freeze_camera", "set_lighting", "operator_action_sim",
}  # fmt: skip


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
    max_pose_persons: int = 6
    open_timeout_s: float = 5.0
    jpeg_quality: int = 75
    occlusion_block_px: int = 10
    occlusion_std_threshold: float = 2.0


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


class _Capture(threading.Thread):
    """Background reader that keeps only the most recent frame."""

    def __init__(self, kind: str, target: Any, loop: bool, clock: Callable[[], float]) -> None:
        super().__init__(daemon=True, name=f"ctd-capture-{target}")
        self.kind, self.target, self.loop, self.clock = kind, target, loop, clock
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

    def _open(self) -> cv2.VideoCapture | None:
        if self.kind == "webcam":
            api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
            cap = cv2.VideoCapture(int(self.target), api)
        else:
            p = Path(self.target)
            if not p.is_file():
                self.error = f"video file not found: {p}"
                return None
            cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            self.error = f"could not open {self.kind} source {self.target}"
            cap.release()
            return None
        return cap

    def run(self) -> None:
        cap = self._open()
        if cap is None:
            self.opened = False
            return
        self._cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        self.nominal_fps = float(fps) if 1.0 <= fps <= 240.0 else (30.0 if self.kind == "webcam" else 25.0)
        self.opened = True
        period = 1.0 / self.nominal_fps
        next_due = self.clock()
        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    if self.kind == "file" and self.loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                    if not ok or frame is None:
                        if self.kind == "file":
                            self.ended = True
                        else:
                            self.error = "webcam stopped delivering frames"
                        break
                now = self.clock()
                with self.lock:
                    self.frame = frame
                    self.seq += 1
                    self.frame_wall = now
                    self._read_times.append(now)
                if self.kind == "file":  # pace files at their native rate
                    next_due += period
                    delay = next_due - self.clock()
                    if delay > 0:
                        self.stop_event.wait(delay)
                    else:
                        next_due = self.clock()
        finally:
            cap.release()

    def latest(self) -> tuple[np.ndarray | None, int, float]:
        with self.lock:
            return self.frame, self.seq, self.frame_wall

    def stop(self) -> None:
        self.stop_event.set()
        if self.is_alive():
            self.join(timeout=3.0)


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
        self.source_version = f"{self.detector.name}/{self.detector.version}+{TRACKER_VERSION}"
        if self.pose.method == "mediapipe":
            self.source_version += "+mediapipe-pose-lite"
        self.stale_timeout_s = config.system_health.stale_frame_timeout_ms / 1000.0

        self.person_tracker = IouTracker("p", iou_threshold=0.3, max_age=5, min_hits=2)
        self.object_tracker = IouTracker("o", iou_threshold=0.2, max_age=5, min_hits=2)
        self._calib: CameraCalibration | None = None
        self._loading_complete = False
        self._frame_id = 0
        self._last_seq = 0
        self.dropped_frames = 0
        self._processed_walls: deque[float] = deque(maxlen=20)
        self._last_process_wall = -1e9
        self._last_new_frame_wall: float | None = None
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
            self._capture = _Capture(kind, target, loop, clock)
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
        if frame is None or seq == self._last_seq:
            if self._last_new_frame_wall is None:
                if cap.opened is None or wall - self._started_wall < self.settings.open_timeout_s:
                    return None
                return self._health_only(now, wall, CameraStatus.FAILED, "no frames received from source")
            if wall - self._last_new_frame_wall > self.stale_timeout_s:
                reason = "source ended (loop disabled)" if cap.ended else (cap.error or "no new frames")
                return self._health_only(now, wall, CameraStatus.STALE, reason)
            return None
        if wall - self._last_process_wall < 1.0 / self.settings.max_process_fps:
            return None  # CPU budget: skip, newer frames keep arriving
        if self._last_seq and seq > self._last_seq + 1:
            self.dropped_frames += seq - self._last_seq - 1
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
            return {"ok": True, "message": "Loading complete: checks begin on the next frame"}
        if ctype.lower() in ("begin_loading", "reset"):
            self._loading_complete = False
            self.person_tracker.reset()
            self.object_tracker.reset()
            return {"ok": True, "message": "Loading phase restarted; trackers reset"}
        if ctype.lower() in SIM_ONLY_COMMANDS:
            return {"ok": False, "message": f"'{ctype}' is a simulator-only command; not supported in video mode"}
        return {"ok": False, "message": f"unsupported video-mode command: {ctype or command!r}"}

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
        s = self.settings
        h, w = frame.shape[:2]
        if w > s.max_width:
            scale = s.max_width / w
            frame = cv2.resize(frame, (s.max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
        if self._calib is None or (self._calib.frame_width, self._calib.frame_height) != (w, h):
            self._calib = CameraCalibration(self.camera, w, h)
        calib = self._calib
        self._frame_id += 1
        fid = self._frame_id
        events: list[dict[str, Any]] = []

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

        # --- tracking
        persons_in = [
            TrackInput(d.bbox, d.confidence, "person") for d in dets if d.label == "person" and d.confidence >= s.person_min_conf
        ]
        objects_in = []
        for d in dets:
            mapped = map_coco_label(d.label, d.confidence) if d.label != "person" else None
            if mapped is not None:
                objects_in.append(TrackInput(d.bbox, d.confidence, d.label, {"article_class": mapped[0], "conf": mapped[1]}))
        self.person_tracker.update(persons_in)
        self.object_tracker.update(objects_in)
        persons_vis = self.person_tracker.visible(confirmed_only=False)
        confirmed = [t for t in persons_vis if t.confirmed]
        objects_vis = self.object_tracker.visible(confirmed_only=True)

        # --- frame quality
        small = cv2.resize(frame, (160, max(1, int(round(160 * h / w)))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        light = lighting_score(gray)
        block = max(4, int(round(s.occlusion_block_px)))
        umap = uniform_block_map(gray, block, s.occlusion_std_threshold)
        global_occ = float(umap.mean())
        small_scale = gray.shape[1] / w

        # --- seats
        assigned = calib.assign_seats([(t.track_id, t.bbox) for t in confirmed], s.seat_min_overlap)
        by_id = {t.track_id: t for t in persons_vis}
        seat_obs: list[SeatObservation] = []
        seat_states: dict[str, str] = {}
        annot_kps: dict[str, list[Keypoint]] = {}
        posed = 0
        assigned_ids = {pid for pid, _ in assigned.values()}
        for sid in self.config.seat_ids():
            poly = calib.seat_polygons.get(sid)
            if poly is None:
                continue  # not covered by this camera: domain marks UNKNOWN
            occ_frac = self._seat_occlusion(umap, poly, small_scale, block)
            r_state, r_conf = self.restraint.classify(self._crop(frame, poly))
            detail: dict[str, Any] = dict(self.restraint.detail())
            detail["belt_model"] = "none"
            common = dict(
                seat_id=sid,
                restraint=r_state,
                restraint_conf=r_conf,
                belt=BeltState.NOT_VISIBLE,
                belt_conf=0.0,
                occluded=occ_frac > self.config.confidence.max_occlusion_fraction,
                occlusion_fraction=round(occ_frac, 3),
                source=MI,
            )
            if sid in assigned:
                pid, overlap = assigned[sid]
                trk = by_id[pid]
                if trk.confidence < s.seat_person_min_conf:
                    detail["reason"] = "rider detection below seat confidence threshold"
                    seat_obs.append(SeatObservation(occupancy=Occupancy.UNKNOWN, occupancy_conf=0.0, detail=detail, **common))
                    seat_states[sid] = "UNKNOWN"
                    continue
                kps: list[Keypoint] = []
                if self.pose.available and posed < s.max_pose_persons:
                    posed += 1
                    try:
                        kps = self.pose.estimate(frame, trk.bbox)
                    except Exception as e:
                        log.warning("pose failed: %s", e)
                        kps = []
                annot_kps[pid] = kps
                posture, p_conf, p_detail = classify_posture(
                    trk.bbox, poly, kps, method=self.pose.method if kps else "bbox-heuristic"
                )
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
                    and calib_overlap(calib, t.bbox, poly) >= s.seat_min_overlap * 0.5
                ]  # fmt: skip
                if doubtful:
                    detail["reason"] = "unconfirmed person overlaps seat"
                    seat_obs.append(SeatObservation(occupancy=Occupancy.UNKNOWN, occupancy_conf=0.0, detail=detail, **common))
                    seat_states[sid] = "UNKNOWN"
                else:
                    detail["empty_reason"] = "no person detected in seat region"
                    seat_obs.append(
                        SeatObservation(
                            occupancy=Occupancy.EMPTY,
                            occupancy_conf=s.empty_conf if model_ok else 0.0,
                            posture=Posture.UNKNOWN,
                            detail=detail,
                            **common,
                        )
                    )
                    seat_states[sid] = "EMPTY" if model_ok else "UNKNOWN"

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
        articles = []
        for t in objects_vis:
            cls = t.extra.get("article_class")
            if cls is None:
                continue
            articles.append(
                ArticleObservation(
                    observation_id=f"f{fid}-{t.track_id}",
                    track_hint=t.track_id,
                    article_class=cls,
                    raw_label=t.label,
                    raw_confidence=round(t.confidence, 4),
                    confidence=round(float(t.extra.get("conf", t.confidence)), 4),
                    bbox=self._bbox(t.bbox),
                    source=MI,
                )
            )

        # --- health
        self._processed_walls.append(wall)
        fps = self._fps()
        status = CameraStatus.OK
        hc = self.config.system_health
        if light < hc.min_lighting_score or global_occ > hc.max_global_occlusion or fps < hc.min_fps:
            status = CameraStatus.DEGRADED
        health = CameraHealth(
            camera_id=self.camera_id,
            status=status,
            frame_timestamp=frame_ts,
            fps=round(fps, 2),
            inference_latency_ms=round(self.last_latency_ms, 2),
            dropped_frames=self.dropped_frames,
            lighting_score=round(light, 3),
            global_occlusion=round(global_occ, 3),
            model_available=model_ok,
            model_name=self.detector.name,
            model_version=self.detector.version,
            error=model_err,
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
            train=TrainObservation(present=True, aligned=False, confidence=0.0, source=MI),
            health=health,
            loading_complete=self._loading_complete,
        )

        # --- annotation (frame pixel space)
        boxes = [
            AnnotationBox(
                t.bbox, "person", t.confidence, t.track_id, "person", annot_kps.get(t.track_id, []),
                note="" if t.confirmed else "(tentative)",
            )
            for t in persons_vis
        ]  # fmt: skip
        boxes += [AnnotationBox(t.bbox, t.label, t.confidence, t.track_id, "object") for t in objects_vis]
        hud = [
            f"{self.detector.name} {self.detector.version}" + ("" if model_ok else " UNAVAILABLE"),
            f"infer {self.last_latency_ms:.0f} ms | {fps:.1f} fps | dropped {self.dropped_frames}",
            f"pose: {self.pose.method} | restraint: {self.restraint.name}",
            f"light {light:.2f} | occlusion {global_occ:.2f} | {'CHECKING' if self._loading_complete else 'LOADING'}",
        ]
        try:
            jpeg = annotate_jpeg(
                frame, calib, boxes, seat_states=seat_states, hud_lines=hud,
                face_blur=self.config.privacy.face_blur, quality=s.jpeg_quality,
            )  # fmt: skip
        except Exception as e:  # pragma: no cover - annotation must never take the pipeline down
            log.warning("annotation failed: %s", e)
            jpeg = None
        self.latest_jpeg = jpeg
        return SourceFrame(observation=obs, annotated_jpeg=jpeg, events=events)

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
    def _seat_occlusion(umap: np.ndarray, poly: np.ndarray, small_scale: float, block: int) -> float:
        gh, gw = umap.shape
        inside = total = 0
        for gy in range(gh):
            for gx in range(gw):
                cx = (gx + 0.5) * block / small_scale
                cy = (gy + 0.5) * block / small_scale
                if point_in_polygon((cx, cy), poly):
                    total += 1
                    inside += int(umap[gy, gx])
        return inside / total if total else 0.0


def calib_overlap(calib: CameraCalibration, bbox, poly) -> float:
    from .calibration import overlap_fraction

    return overlap_fraction(bbox, poly)
