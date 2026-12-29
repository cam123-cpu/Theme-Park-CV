"""What the person and phone detector and the hand finder saw in a clip, kept for the next round of models.

They take most of the time of check_clips.py, and Cam's new models do not change what they see. So the first round of a
clip is slow, and later rounds read the answers from data/bench/seen/. An answer counts only for exactly the same
picture, with the same app, detector, hand finder and packages. The files hold numbers (boxes and body points), no pictures.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import os
from importlib import metadata
from pathlib import Path

import bench
import numpy as np

PACKAGES = ("onnxruntime", "mediapipe", "opencv-python-headless", "numpy")


def _key(picture: np.ndarray, *more) -> str:
    h = hashlib.blake2b(np.ascontiguousarray(picture), digest_size=16)
    h.update(repr((picture.shape, str(picture.dtype), *more)).encode())
    return h.hexdigest()


class _Remembering:
    """Stands in front of the real detector or hand finder: asks it only for pictures that it has not seen."""

    def __init__(self, real, memory: Memory) -> None:
        self._real, self._memory = real, memory

    def __getattr__(self, name):  # name, version, available, close, ...
        return getattr(self._real, name)


class Detector(_Remembering):
    def detect(self, frame):
        from app.vision.detectors import Detection

        found = self._memory.ask(
            "d" + _key(frame), lambda: [[d.label, d.class_id, d.confidence, list(d.bbox)] for d in self._real.detect(frame)])  # fmt: skip
        return [Detection(label, number, score, tuple(box)) for label, number, score, box in found]


class Pose(_Remembering):
    def estimate(self, frame, bbox):
        from app.domain.models import Keypoint

        found = self._memory.ask(
            "p" + _key(frame, *map(float, bbox)),
            lambda: [[k.name, k.x, k.y, k.confidence] for k in self._real.estimate(frame, bbox)])  # fmt: skip
        return [Keypoint(name=name, x=x, y=y, confidence=c) for name, x, y, c in found]


class Memory:
    def __init__(self, better_phones: bool) -> None:
        from app.vision.paths import models_dir
        from app.vision.pose import POSE_MODEL_FILE

        self.folder = bench.BENCH_DIR / "seen"
        self.end = "_better_phones.json.gz" if better_phones else ".json.gz"
        self.made_by = {"app": bench.app_fingerprint()}  # any change of these, and everything is looked at again
        for name in (*sorted(p.name for p in models_dir().glob("yolox*.onnx")), POSE_MODEL_FILE):
            path = models_dir() / name
            self.made_by[name] = bench.fingerprint(path.read_bytes()) if path.is_file() else None
        for name in PACKAGES:
            try:
                self.made_by[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                self.made_by[name] = None
        self.known: dict[str, list] = {}
        self.used: dict[str, list] = {}

    def ask(self, key: str, look) -> list:
        if key not in self.used:
            self.used[key] = self.known[key] if key in self.known else look()
        return self.used[key]

    def wrap(self, models: dict) -> dict:
        return {**models, "detector": Detector(models["detector"], self), "pose": Pose(models["pose"], self)}

    def open(self, clip: str) -> None:
        self.known, self.used = {}, {}
        try:
            with gzip.open(self.folder / f"{clip}{self.end}", "rt", encoding="utf-8") as f:
                note = json.load(f)
            if note["made_by"] == self.made_by and self.made_by["app"]:  # None: the app could not be read
                self.known = dict(note["seen"])
        except (OSError, EOFError, ValueError, KeyError, TypeError):
            pass  # not there or damaged: look at the clip again

    def keep(self, clip: str) -> None:
        """After a whole clip. A full disk is no reason to stop: the next round is only slower."""
        if self.used.keys() <= self.known.keys():
            return
        path = self.folder / f"{clip}{self.end}"
        part = path.with_name(path.name + ".part")
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            with gzip.open(part, "wt", encoding="utf-8", compresslevel=3) as f:
                json.dump({"made_by": self.made_by, "seen": self.used}, f)
            os.replace(part, path)
        except OSError:
            with contextlib.suppress(OSError):
                part.unlink(missing_ok=True)

    def forget_gone(self, clips: Path) -> None:
        """When a clip is deleted, for example because somebody takes back their consent, its body points go too."""
        for path in self.folder.glob("*.json.gz*"):
            name = path.name.partition(".json.gz")[0].removesuffix("_better_phones")
            if not (clips / f"{name}.mp4").is_file():
                with contextlib.suppress(OSError):
                    path.unlink()
