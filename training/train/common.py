"""Shared training code: data loading, augmentation, model, temperature scaling, ONNX export.

Preprocessing parity: the final step of every sample (train, val, test, export check) is the
BACKEND's own ``preprocess_restraint_crop`` / ``preprocess_phone_crop`` imported from
backend/app/vision, so the tensors the model is trained on are produced by the exact code that
feeds it at inference. Augmentation only ever happens on the uint8 BGR crop BEFORE that call.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torchvision  # noqa: E402

from app.vision.phone_classifier import preprocess_phone_crop  # noqa: E402
from app.vision.restraint import preprocess_restraint_crop  # noqa: E402
from degrade import degrade  # noqa: E402  (training/train/degrade.py, numpy / OpenCV only)

THREADS = int(os.environ.get("CTD_TORCH_THREADS", "6"))
torch.set_num_threads(THREADS)

RUNS = REPO / "data" / "runs"
MANIFESTS = REPO / "training" / "data"

# Restraint: training class index == the backend's 5-score contract order.
R_CLASSES = ("OPEN", "PARTIAL", "CLOSED", "LOCKED", "NOT_VISIBLE")
R_LABEL_MAP = {"OPEN": 0, "PARTIAL": 1, "CLOSED_UNVERIFIED": 2, "CLOSED": 2, "LOCKED": 3, "no_restraint_visible": 4}
R_UNSAFE, R_SECURE = [0, 1], [2, 3]
P_CLASSES = ("no_phone", "phone")
P_LABEL_MAP = {"no_phone": 0, "phone": 1}
REAL_LABEL_SOURCES = ("human", "ai_assisted", "open_images_bbox")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class Sample:
    path: str
    y: int
    domain: str  # "synth" | "real"
    label_source: str | None = None
    group: str | None = None
    rid: str | None = None
    crop: str | None = None  # manifest crop_method (used to up-weight domain-matched crops)


def origin(path: str) -> str:
    """Reporting group of a real crop: the demo clip name for clip crops (consecutive, highly correlated
    frames, so metrics are also reported per clip), else the source folder (commons, open_images, ...)."""
    pth = Path(path)
    m = re.match(r"clip_(.+?)_t\d", pth.name)
    return m.group(1) if m else pth.parent.name


def _split_of(r: dict) -> str:
    """Use the manifest split (group-aware, by parent / near-duplicate group); fall back to a
    deterministic hash of the parent id if a record has none."""
    s = r.get("split")
    if s in ("train", "val", "test"):
        return s
    g = r.get("group_id") or r.get("parent_image_id") or r["id"]
    h = int(hashlib.sha1(str(g).encode()).hexdigest()[:8], 16) % 100
    return "test" if h < 20 else "val" if h < 35 else "train"


def load_real(task: str) -> dict[str, list[Sample]]:
    """Real crops by split. Excluded: unlabelled, 'unsure', near-duplicates, unknown label sources."""
    lab_map = R_LABEL_MAP if task == "restraint" else P_LABEL_MAP
    p = MANIFESTS / f"{task}_manifest.jsonl"
    out: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    if not p.is_file():
        return out
    recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    groups: dict[str, set[str]] = {}
    for r in recs:
        if r.get("excluded") or r.get("label") not in lab_map or r.get("label_source") not in REAL_LABEL_SOURCES:
            continue
        path = REPO / r["path"]
        if not path.is_file():
            continue
        split = _split_of(r)
        g = str(r.get("group_id") or r.get("parent_image_id") or r["id"])
        groups.setdefault(g, set()).add(split)
        out[split].append(Sample(str(path), lab_map[r["label"]], "real", r.get("label_source"), g, r["id"], r.get("crop_method")))
    leaks = [g for g, s in groups.items() if len(s) > 1]
    if leaks:
        raise SystemExit(f"{task} manifest: {len(leaks)} groups span several splits (e.g. {leaks[:3]}); refusing to train")
    return out


def load_synth(dirs: list[Path], val_frac: float = 0.05) -> tuple[list[Sample], list[Sample]]:
    tr, va = [], []
    for d in dirs:
        for line in (d / "labels.jsonl").read_text().splitlines():
            r = json.loads(line)
            s = Sample(str(d / r["path"]), int(r["class"]), "synth", "synthetic", f"synth:{d.name}", r["path"])
            (va if (r["idx"] % 100) < val_frac * 100 else tr).append(s)
    return tr, va


# --------------------------------------------------------------------------- augmentation


def zoom_out(img: np.ndarray, rng: np.random.Generator, max_scale: float = 2.0) -> np.ndarray:
    """Place the WHOLE crop smaller and off-centre on a canvas filled with its mean colour, so the object
    can sit small and near an edge as in the runtime wrist crops. Nothing is cut, so no label can change."""
    h, w = img.shape[:2]
    s = rng.uniform(1.1, max_scale)
    nh, nw = max(1, int(round(h / s))), max(1, int(round(w / s)))
    out = np.empty_like(img)
    out[:] = np.round(img.reshape(-1, img.shape[2]).mean(0)).astype(img.dtype)
    y0, x0 = int(rng.integers(0, h - nh + 1)), int(rng.integers(0, w - nw + 1))
    out[y0 : y0 + nh, x0 : x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def augment(img: np.ndarray, rng: np.random.Generator, strong: bool = True, lowres_p: float = 0.3,
            crop_min_area: float = 0.6) -> np.ndarray:
    """uint8 BGR -> uint8 BGR. Geometry / photometric / sensor augmentation (no label-changing
    occlusion: a cutout over a restraint could turn CLOSED into 'not visible')."""
    h, w = img.shape[:2]
    # random resized crop (seat-box jitter)
    area = rng.uniform(crop_min_area, 1.0)
    ar = np.exp(rng.uniform(np.log(0.75), np.log(1.33)))
    cw, ch = int(min(w, round(w * np.sqrt(area * ar)))), int(min(h, round(h * np.sqrt(area / ar))))
    x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    img = img[y0 : y0 + ch, x0 : x0 + cw]
    if rng.random() < 0.5:
        img = img[:, ::-1]
    img = np.ascontiguousarray(img)
    if rng.random() < 0.3:
        hh, ww = img.shape[:2]
        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), rng.uniform(-10, 10), rng.uniform(1.0, 1.1))
        img = cv2.warpAffine(img, M, (ww, hh), borderMode=cv2.BORDER_REFLECT)
    if not strong:
        return img
    f = img.astype(np.float32)
    f = f * rng.uniform(0.6, 1.4) + rng.uniform(-30, 30)  # brightness / contrast
    if rng.random() < 0.8:
        g = f.mean(2, keepdims=True)
        f = g + (f - g) * rng.uniform(0.4, 1.4)  # saturation
    f = f * rng.uniform(0.9, 1.1, 3)[None, None]
    f = 255 * np.clip(f / 255, 0, 1) ** rng.uniform(0.7, 1.4)
    if rng.random() < 0.05:
        f[:] = f.mean(2, keepdims=True)
    img = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.6))
    if rng.random() < lowres_p:
        hh, ww = img.shape[:2]
        s = rng.uniform(0.12 if lowres_p > 0.3 else 0.2, 0.6)
        img = cv2.resize(cv2.resize(img, (max(12, int(ww * s)), max(12, int(hh * s))), interpolation=cv2.INTER_AREA), (ww, hh))
    if rng.random() < 0.3:
        img = np.clip(img + rng.normal(0, rng.uniform(2, 10), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 90))])[1], cv2.IMREAD_COLOR)
    return img


class CropDataset(torch.utils.data.Dataset):
    def __init__(self, samples: list[Sample], task: str, train: bool, seed: int = 0, lowres_p: float = 0.3,
                 degrade_p: float = 0.0, zoomout_p: float = 0.0, crop_min_area: float = 0.6) -> None:
        if not (0.0 <= zoomout_p <= 1.0 and 0.0 < crop_min_area <= 1.0):
            raise ValueError("zoomout_p must be in [0, 1] and crop_min_area in (0, 1]")
        self.zoomout_p, self.crop_min_area = zoomout_p, crop_min_area  # same for every class; defaults = shipped recipe
        self.samples, self.task, self.train, self.seed, self.lowres_p = samples, task, train, seed, lowres_p
        self.degrade_p = degrade_p  # probability of the second-order camera degradation (training/train/degrade.py)
        self.pre = preprocess_restraint_crop if task == "restraint" else preprocess_phone_crop
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        img = cv2.imread(s.path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"unreadable crop {s.path}")
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, i, int(time.perf_counter_ns() % 1000)])
            img = augment(img, rng, lowres_p=self.lowres_p, crop_min_area=self.crop_min_area)
            if self.zoomout_p > 0 and rng.random() < self.zoomout_p:
                img = zoom_out(img, rng)
            if self.degrade_p > 0 and rng.random() < self.degrade_p:
                img = degrade(img, rng)
        x = self.pre(img)[0]
        return torch.from_numpy(x), s.y


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """LP-FT (Kumar et al. 2022): freeze the pretrained features for a head-only warm-up, then unfreeze."""
    for prm in model.features.parameters():
        prm.requires_grad_(trainable)


def make_model(k: int, pretrained: bool = True) -> nn.Module:
    w = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.mobilenet_v3_small(weights=w)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, k)
    return m


@torch.no_grad()
def predict_logits(model: nn.Module, samples: list[Sample], task: str, bs: int = 128) -> np.ndarray:
    model.eval()
    if not samples:
        return np.zeros((0, len(R_CLASSES) if task == "restraint" else len(P_CLASSES)), np.float32)
    dl = torch.utils.data.DataLoader(CropDataset(samples, task, train=False), batch_size=bs, shuffle=False, num_workers=0)
    return np.concatenate([model(x).numpy() for x, _ in dl])


class Calibrated(nn.Module):
    """Exported graph: logits / T -> softmax probabilities (the backend accepts probabilities)."""

    def __init__(self, net: nn.Module, temperature: float) -> None:
        super().__init__()
        self.net = net
        self.register_buffer("t", torch.tensor(float(temperature)))

    def forward(self, x):
        return torch.softmax(self.net(x) / self.t, dim=1)


def export_onnx(net: nn.Module, temperature: float, path: Path, size: int = 128) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    m = Calibrated(net, temperature).eval()
    tmp = path.with_suffix(".tmp.onnx")
    torch.onnx.export(m, torch.zeros(1, 3, size, size), str(tmp), input_names=["input"], output_names=["probs"],
                      opset_version=17, dynamo=False)
    import onnx

    model = onnx.load(str(tmp))
    onnx.checker.check_model(model)
    # all weights embedded (onnx_guard refuses external data); strip doc noise for stable bytes
    onnx.save_model(model, str(path), save_as_external_data=False)
    tmp.unlink(missing_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append_history(rec: dict) -> None:
    p = REPO / "training" / "eval" / "history.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec) + "\n")
