"""Object detectors.

``YoloxOnnxDetector`` runs Megvii YOLOX (Apache-2.0) exported to ONNX on the CPU
with onnxruntime. ``UnavailableDetector`` stands in when weights or onnxruntime
are missing: it returns no detections and reports ``available=False`` so the
domain raises a ``model.health`` FAULT instead of treating "no detections" as
"nothing there". Nothing in this module raises because weights are missing.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from app.loose_articles.taxonomy import map_detector_label

from .model_table import BY_FILENAME, ModelSpec, allow_unverified, verify_bytes, verify_cached
from .onnx_guard import load_checked_onnx
from .paths import SETUP_AGAIN, SETUP_INSTRUCTIONS, models_dir

log = logging.getLogger(__name__)

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
)  # fmt: skip

# Loose-article candidates: every COCO label the loose-article taxonomy maps to an ArticleClass
# (app.loose_articles.taxonomy is the single source of truth for that mapping).
ARTICLE_LABELS: frozenset[str] = frozenset(c for c in COCO_CLASSES if map_detector_label(c, 1.0)[0] is not None)
# Classes the station pipeline cares about: people plus loose-article candidates.
STATION_LABELS: frozenset[str] = frozenset({"person"}) | ARTICLE_LABELS

YOLOX_RELEASE = "0.1.1rc0"
#: Person detections are kept down to this score, for FACE BLUR ONLY (the pipeline tracks and
#: reasons about persons only at >= PipelineSettings.person_min_conf).
PERSON_BLUR_MIN_SCORE = 0.1


def nms_group(label: str) -> str:
    """NMS group for a raw label: persons together, articles by mapped ArticleClass (so a
    flickering cup/bottle pair on one object collapses to one box), anything else by label."""
    if label == "person":
        return "person"
    cls, _ = map_detector_label(label, 1.0)
    return f"article:{cls.value}" if cls is not None else f"label:{label}"


@dataclass(frozen=True)
class Detection:
    label: str
    class_id: int
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in frame pixels


@runtime_checkable
class Detector(Protocol):
    name: str
    version: str
    available: bool
    error: str | None

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]: ...


# --------------------------------------------------------------------------
# YOLOX pre/post-processing (pure numpy, unit tested without weights)
# --------------------------------------------------------------------------


def letterbox(frame_bgr: np.ndarray, input_hw: tuple[int, int]) -> tuple[np.ndarray, float]:
    """YOLOX preprocessing: resize keeping aspect, paste top-left on a 114-grey canvas.

    Returns (tensor [1,3,H,W] float32 BGR 0..255, ratio r) where original = model / r.
    """
    ih, iw = input_hw
    h, w = frame_bgr.shape[:2]
    r = min(ih / h, iw / w)
    nh, nw = max(1, int(round(h * r))), max(1, int(round(w * r)))
    canvas = np.full((ih, iw, 3), 114, dtype=np.uint8)
    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas[: min(nh, ih), : min(nw, iw)] = resized[:ih, :iw]
    tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32)
    return np.ascontiguousarray(tensor), r


def make_grids(input_hw: tuple[int, int], strides: tuple[int, ...] = (8, 16, 32)) -> tuple[np.ndarray, np.ndarray]:
    """Grid offsets [N,2] and per-anchor strides [N,1] in YOLOX output order."""
    grids, expanded = [], []
    ih, iw = input_hw
    for s in strides:
        hs, ws = ih // s, iw // s
        xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
        g = np.stack((xv, yv), axis=2).reshape(-1, 2)
        grids.append(g)
        expanded.append(np.full((g.shape[0], 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(expanded).astype(np.float32)


def decode_yolox(raw: np.ndarray, input_hw: tuple[int, int], strides: tuple[int, ...] = (8, 16, 32)) -> np.ndarray:
    """Decode raw head output [N,85] (or [1,N,85]) to cx,cy,w,h in model-input pixels."""
    out = np.array(raw, dtype=np.float32, copy=True)
    if out.ndim == 3:
        out = out[0]
    grids, exp_strides = make_grids(input_hw, strides)
    if out.shape[0] != grids.shape[0]:
        raise ValueError(f"output has {out.shape[0]} anchors, expected {grids.shape[0]} for input {input_hw}")
    out[:, :2] = (out[:, :2] + grids) * exp_strides
    out[:, 2:4] = np.exp(np.clip(out[:, 2:4], -20, 20)) * exp_strides
    return out


def postprocess(
    decoded: np.ndarray,
    ratio: float,
    frame_hw: tuple[int, int],
    score_threshold: float = 0.3,
    nms_threshold: float = 0.45,
    labels: tuple[str, ...] = COCO_CLASSES,
    keep_labels: frozenset[str] | None = None,
    person_score_threshold: float | None = None,
) -> list[Detection]:
    """Score = obj * cls, NMS per ``nms_group`` (class-agnostic within an article class),
    rescale to the original frame. ``person_score_threshold`` (default = ``score_threshold``)
    lets low-score persons through for face blur."""
    if decoded.size == 0:
        return []
    obj = decoded[:, 4:5]
    cls_scores = decoded[:, 5:]
    scores_all = obj * cls_scores
    class_ids = scores_all.argmax(axis=1)
    scores = scores_all[np.arange(len(class_ids)), class_ids]
    p_thr = score_threshold if person_score_threshold is None else person_score_threshold
    thr = np.where(class_ids == (labels.index("person") if "person" in labels else -1), p_thr, score_threshold)
    mask = scores >= thr
    if keep_labels is not None:
        allowed = np.array([labels[i] in keep_labels if i < len(labels) else False for i in range(cls_scores.shape[1])])
        mask &= allowed[class_ids]
    if not mask.any():
        return []
    boxes = decoded[mask, :4]
    scores = scores[mask]
    class_ids = class_ids[mask]
    x1 = (boxes[:, 0] - boxes[:, 2] / 2) / ratio
    y1 = (boxes[:, 1] - boxes[:, 3] / 2) / ratio
    bw = boxes[:, 2] / ratio
    bh = boxes[:, 3] / ratio
    rects = [[float(a), float(b), float(c), float(d)] for a, b, c, d in zip(x1, y1, bw, bh, strict=True)]
    names = [labels[int(c)] if int(c) < len(labels) else f"class_{int(c)}" for c in class_ids]
    group_ids: dict[str, int] = {}
    groups = [group_ids.setdefault(nms_group(n), len(group_ids)) for n in names]
    keep = cv2.dnn.NMSBoxesBatched(rects, scores.tolist(), groups, min(score_threshold, p_thr), nms_threshold)
    keep = np.array(keep).reshape(-1)
    fh, fw = frame_hw
    dets: list[Detection] = []
    for i in keep:
        bx1 = float(np.clip(x1[i], 0, fw))
        by1 = float(np.clip(y1[i], 0, fh))
        bx2 = float(np.clip(x1[i] + bw[i], 0, fw))
        by2 = float(np.clip(y1[i] + bh[i], 0, fh))
        if bx2 - bx1 < 1 or by2 - by1 < 1:
            continue
        cid = int(class_ids[i])
        label = labels[cid] if cid < len(labels) else f"class_{cid}"
        dets.append(Detection(label=label, class_id=cid, confidence=float(scores[i]), bbox=(bx1, by1, bx2, by2)))
    dets.sort(key=lambda d: -d.confidence)
    return dets


# --------------------------------------------------------------------------
# Detectors
# --------------------------------------------------------------------------


class UnavailableDetector:
    """No model loaded. Returns nothing and says so; never pretends the scene is empty."""

    name = "no-detector"
    version = "none"
    available = False

    def __init__(self, reason: str, setup: str = SETUP_INSTRUCTIONS) -> None:
        self.error = f"{reason}. Setup: {setup}"

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        return []


class YoloxOnnxDetector:
    """YOLOX ONNX on onnxruntime CPU. Raises on construction if the model cannot load;
    use :func:`create_detector` for the never-crash path."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        name: str | None = None,
        input_size: tuple[int, int] | None = None,
        score_threshold: float = 0.3,
        nms_threshold: float = 0.45,
        keep_labels: frozenset[str] | None = STATION_LABELS,
        num_threads: int = 4,
        version: str | None = None,
        person_score_threshold: float = PERSON_BLUR_MIN_SCORE,
        spec: ModelSpec | None = None,
    ) -> None:
        import onnxruntime as ort  # optional dependency

        self.model_path = Path(model_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        # Bytes, not the path: refused if the model uses external data (onnx_guard), and the
        # bytes checked are the bytes loaded.
        model_bytes = load_checked_onnx(self.model_path)
        if spec is not None and (problem := verify_bytes(model_bytes, spec)) is not None:
            raise ValueError(f"the file changed after it was checked ({problem})")
        self._session = ort.InferenceSession(model_bytes, sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        shape = inp.shape
        if input_size is None:
            if isinstance(shape[2], int) and isinstance(shape[3], int):
                input_size = (int(shape[2]), int(shape[3]))
            else:
                input_size = (416, 416)
        self.input_size = input_size
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.person_score_threshold = person_score_threshold
        self.keep_labels = keep_labels
        spec = BY_FILENAME.get(self.model_path.name)
        self.name = name or (spec.name if spec else f"{self.model_path.stem.replace('_', '-')}-onnx")
        # Version comes from the verified model table, never from the filename.
        self.version = version or "unverified"
        self.available = True
        self.error: str | None = None
        self.notes: list[str] = []

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        tensor, r = letterbox(frame_bgr, self.input_size)
        raw = self._session.run(None, {self._input_name: tensor})[0]
        decoded = decode_yolox(raw, self.input_size)
        return postprocess(
            decoded,
            r,
            frame_bgr.shape[:2],
            self.score_threshold,
            self.nms_threshold,
            keep_labels=self.keep_labels,
            person_score_threshold=self.person_score_threshold,
        )


# Model registry, in preference order (filenames are keys of model_table.BY_FILENAME).
DETECTOR_MODELS: tuple[str, ...] = ("yolox_nano.onnx", "yolox_s.onnx")


@dataclass(frozen=True)
class DetectorCandidate:
    path: Path
    name: str
    version: str  # from the model table if verified, else "unverified"
    problem: str | None  # None = size + SHA-256 match the pinned table

    @property
    def usable(self) -> bool:
        return self.problem is None or allow_unverified()


def detector_candidates(directory: Path | None = None) -> list[DetectorCandidate]:
    """Detector files present in ``directory``, in preference order, with verification result."""
    d = directory or models_dir()
    out: list[DetectorCandidate] = []
    wanted = os.environ.get("CTD_DETECTOR", "")
    if wanted and wanted not in DETECTOR_MODELS:
        log.warning("CTD_DETECTOR=%s is not one of %s; ignored", wanted, ", ".join(DETECTOR_MODELS))
    for filename in sorted(DETECTOR_MODELS, key=lambda f: f != wanted):  # the wanted one first, else as listed
        p = d / filename
        if not p.is_file():
            continue
        spec = BY_FILENAME[filename]
        problem = verify_cached(p, spec)
        out.append(DetectorCandidate(p, spec.name, spec.version if problem is None else "unverified", problem))
    return out


def find_detector_model(directory: Path | None = None) -> tuple[Path, str] | None:
    """First usable (verified, or unverified with CTD_ALLOW_UNVERIFIED_MODELS=1) detector file."""
    for c in detector_candidates(directory):
        if c.usable:
            return c.path, c.name
    return None


def create_detector(directory: Path | None = None, **kwargs) -> Detector:
    """Pick the best available detector; return UnavailableDetector instead of raising.

    Files failing size/SHA-256 verification are skipped (unless CTD_ALLOW_UNVERIFIED_MODELS=1),
    and a file that fails to load falls back to the next candidate.
    """
    d = directory or models_dir()
    candidates = detector_candidates(d)
    if not candidates:
        return UnavailableDetector(f"No detector weights found in {d} (expected yolox_nano.onnx)")
    problems: list[str] = []
    for c in candidates:
        if not c.usable:
            problems.append(f"{c.path.name} failed verification ({c.problem}); re-run download_models.py")
            continue
        try:
            spec = BY_FILENAME[c.path.name] if c.problem is None else None  # None: unverified, allowed by env
            det = YoloxOnnxDetector(c.path, name=c.name, version=c.version, spec=spec, **kwargs)
        except ImportError:
            return UnavailableDetector("onnxruntime is not installed", setup=SETUP_AGAIN)
        except Exception as e:  # corrupt file, wrong opset, ...
            log.warning("detector %s failed to load: %s", c.path, e)
            problems.append(f"Failed to load {c.path.name}: {e}")
            continue
        if problems:
            det.notes = [f"fell back to {c.path.name}: " + "; ".join(problems)]
            log.warning("%s", det.notes[0])
        return det
    return UnavailableDetector("; ".join(problems))
