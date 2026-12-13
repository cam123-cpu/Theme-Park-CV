"""CV inference throughput/latency bench. SYNTHETIC INPUT ONLY: no accuracy claim is made."""

from __future__ import annotations

import time
from typing import Any

from . import REPO_ROOT, ensure_backend_on_path
from .metrics import summary

ensure_backend_on_path()

NOTE = "synthetic input; no accuracy claim"


def pose_cost_note(method: str, riders: int) -> str:
    """Pose only runs on riders assigned to seats: say so when none were, instead of implying
    the pipeline timing includes pose cost."""
    if riders == 0:
        return f"{method} (NOT exercised: no riders assigned to seats, so pose cost is NOT included/measured)"
    return f"{method} (ran on {riders} rider crops)"


def run_cv_bench(config, n_frames: int = 50, live_seconds: float = 8.0) -> dict[str, Any]:
    model = REPO_ROOT / "models" / "yolox_nano.onnx"
    out: dict[str, Any] = {"note": NOTE, "model_path": str(model), "model_present": model.is_file()}
    if not model.is_file():
        out["skipped"] = "models/yolox_nano.onnx not found (run scripts/download_models.py)"
        return out
    try:
        import cv2
        import numpy as np

        from app.vision.detectors import create_detector
        from app.vision.pipeline import VideoSource
    except Exception as e:  # noqa: BLE001
        out["skipped"] = f"vision stack unavailable: {type(e).__name__}: {e}"
        return out

    det = create_detector()
    out["detector"] = {"name": det.name, "version": det.version, "available": det.available, "error": det.error}
    if not det.available:
        out["skipped"] = f"detector unavailable: {det.error}"
        return out

    # 1) raw detector latency on synthetic frames (random noise + drawn shapes)
    rng = np.random.default_rng(7)
    lat = []
    for i in range(n_frames + 3):
        frame = rng.integers(0, 255, size=(360, 640, 3), dtype=np.uint8)
        cv2.rectangle(frame, (100 + i, 100), (220 + i, 300), (40, 40, 200), -1)
        t0 = time.perf_counter()
        det.detect(frame)
        if i >= 3:  # warm-up excluded
            lat.append((time.perf_counter() - t0) * 1000.0)
    s = summary(lat)
    out["detector_synthetic_frames"] = {"latency_ms": s, "fps": (1000.0 / s["mean"]) if s["mean"] else None,
                                        "input": "640x360 random noise + rectangle"}

    clip = REPO_ROOT / "sample_data" / "synthetic_station.mp4"
    cam = config.primary_camera_video
    if not clip.is_file():
        out["clip"] = {"skipped": f"{clip} not found"}
        return out

    # 2) full pipeline (detect + track + pose + seat logic + annotation) offline over clip frames
    cap = cv2.VideoCapture(str(clip))
    frames = []
    while len(frames) < n_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    # "sample:.." is rejected by resolve_source, so no capture thread is started; frames are
    # fed directly to the per-frame pipeline for a deterministic offline measurement.
    vs = VideoSource(config, cam, "sample:..", loop=False, detector=det)
    try:
        pl, inf = [], []
        riders = 0
        for i, f in enumerate(frames):
            ts = i / 15.0
            t0 = time.perf_counter()
            sf = vs._process(f, ts, ts, time.monotonic())
            pl.append((time.perf_counter() - t0) * 1000.0)
            inf.append(sf.observation.health.inference_latency_ms)
            riders += sum(1 for s in sf.observation.seats if s.rider_track_id is not None)
        ps = summary(pl[2:] if len(pl) > 5 else pl)
        out["pipeline_offline_clip"] = {
            "frames": len(frames), "pipeline_ms": ps, "reported_inference_latency_ms": summary(inf),
            "fps": (1000.0 / ps["mean"]) if ps["mean"] else None, "pose": pose_cost_note(vs.pose.method, riders),
            "pose_invocations": riders if vs.pose.available else 0,
        }
    finally:
        vs.close()

    # 3) live VideoSource (capture thread, real pacing, max_process_fps cap) for a few seconds
    vs = VideoSource(config, cam, "sample:synthetic_station", loop=True, detector=det)
    try:
        got, lat_live = 0, []
        t_start = time.monotonic()
        while got < n_frames and time.monotonic() - t_start < live_seconds:
            sf = vs.next_frame(time.monotonic())
            if sf is not None and sf.observation.seats:
                got += 1
                lat_live.append(sf.observation.health.inference_latency_ms)
            time.sleep(0.005)
        elapsed = time.monotonic() - t_start
        out["live_video_source"] = {
            "frames": got, "elapsed_s": round(elapsed, 2), "achieved_fps": round(got / elapsed, 2) if elapsed else None,
            "fps_cap": vs.settings.max_process_fps, "inference_latency_ms": summary(lat_live),
            "last_health": vs.last_health.model_dump(mode="json") if vs.last_health else None,
        }
    finally:
        vs.close()
    return out
