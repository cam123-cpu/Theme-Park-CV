"""Shared training code: data loading, augmentation, model, temperature scaling, ONNX export.

Preprocessing parity: the final step of every sample (train, val, test, export check) is the
BACKEND's own ``preprocess_restraint_crop`` / ``preprocess_phone_crop`` imported from
backend/app/vision, so the tensors the model is trained on are produced by the exact code that
feeds it at inference. Augmentation only ever happens on the uint8 BGR crop BEFORE that call.
"""

from __future__ import annotations

import hashlib
import io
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

# torchvision unpickles its cached ImageNet weights without weights_only: force it for every torch.load.
os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torchvision  # noqa: E402

from train.safe_io import UnsafeData, check_sha256, read_verified, safe_data_path  # noqa: E402

from app.vision.phone_classifier import preprocess_phone_crop  # noqa: E402
from app.vision.restraint import preprocess_restraint_crop  # noqa: E402

THREADS = int(os.environ.get("CTD_TORCH_THREADS", "6"))
torch.set_num_threads(THREADS)

RUNS = REPO / "data" / "runs"
MANIFESTS = REPO / "training" / "data"
DATA_TRAIN = REPO / "data" / "train"  # may be a link: always compare resolved paths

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
    sha256: str | None = None  # of the file, checked when it was listed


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


SPLITS = ("train", "val", "test")


def load_real(task: str, splits: tuple[str, ...] = SPLITS, stats: dict | None = None) -> dict[str, list[Sample]]:
    """Real crops by split. Excluded: unlabelled, 'unsure', near-duplicates, unknown label sources.

    Only files of the requested ``splits`` are opened (the others stay empty lists); group leaks are checked
    over every usable record. Each file must match its manifest sha256. ``stats[split]`` is filled with
    {listed, found, missing}; missing files are reported, not fatal."""
    if bad := set(splits) - set(SPLITS):
        raise ValueError(f"unknown splits: {sorted(bad)}")
    lab_map = R_LABEL_MAP if task == "restraint" else P_LABEL_MAP
    p = MANIFESTS / f"{task}_manifest.jsonl"
    out: dict[str, list[Sample]] = {s: [] for s in SPLITS}
    stats = {} if stats is None else stats
    stats.update({s: {"listed": 0, "found": 0, "missing": 0} for s in splits})
    if not p.is_file():
        return out
    recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    recs = [r for r in recs
            if not r.get("excluded") and r.get("label") in lab_map and r.get("label_source") in REAL_LABEL_SOURCES]
    groups: dict[str, set[str]] = {}
    for r in recs:
        groups.setdefault(_group_of(r), set()).add(_split_of(r))
    leaks = [g for g, s in groups.items() if len(s) > 1]
    if leaks:
        raise SystemExit(f"{task} manifest: {len(leaks)} groups span several splits (e.g. {leaks[:3]}); refusing to train")
    for r in recs:
        split = _split_of(r)
        if split not in splits:
            continue
        stats[split]["listed"] += 1
        try:
            path = safe_data_path(r["path"], [DATA_TRAIN], base=REPO)
            if not path.is_file():
                stats[split]["missing"] += 1
                continue
            if split != "train" and not r.get("sha256"):
                raise UnsafeData(f"{split} record has no sha256")
            read_verified(path, r.get("sha256"))
        except UnsafeData as e:
            raise SystemExit(f"{task} manifest, record {r['id']!r}: {e}; refusing to use this data") from e
        stats[split]["found"] += 1
        out[split].append(Sample(str(path), lab_map[r["label"]], "real", r.get("label_source"), _group_of(r), r["id"],
                                 r.get("crop_method"), r.get("sha256")))
    for s in splits:
        n = stats[s]
        print(f"{task} {s}: listed={n['listed']} found={n['found']} missing={n['missing']}"
              + ("  WARNING: files are missing" if n["missing"] else ""), flush=True)
    return out


def _group_of(r: dict) -> str:
    return str(r.get("group_id") or r.get("parent_image_id") or r["id"])


def load_synth(dirs: list[Path], val_frac: float = 0.05) -> tuple[list[Sample], list[Sample]]:
    tr, va = [], []
    for d in dirs:
        for line in (d / "labels.jsonl").read_text().splitlines():
            r = json.loads(line)
            try:
                path = safe_data_path(r["path"], [d], base=d)
            except UnsafeData as e:
                raise SystemExit(f"{d / 'labels.jsonl'}: {e}; refusing to use this data") from e
            s = Sample(str(path), int(r["class"]), "synth", "synthetic", f"synth:{d.name}", r["path"])
            (va if (r["idx"] % 100) < val_frac * 100 else tr).append(s)
    return tr, va


def load_ckpt(path: Path, sha256: str | None = None) -> dict:
    """A training checkpoint, read once: the bytes that are hashed are the bytes that are loaded, and only
    tensors and plain values are unpickled (never code)."""
    data = Path(path).read_bytes()
    if sha256 is not None:
        try:
            check_sha256(data, sha256, Path(path).name)
        except UnsafeData as e:
            raise SystemExit(f"checkpoint refused: {e}") from e
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def load_init(path: Path, sha256: str | None = None) -> dict:
    """``load_ckpt`` for --init: a checkpoint from outside data/runs must come with its sha256."""
    if sha256 is None and not Path(path).resolve().is_relative_to(RUNS.resolve()):
        raise SystemExit(f"--init {path} is outside data/runs: give its hash with --init-sha256")
    return load_ckpt(path, sha256)


# --------------------------------------------------------------------------- augmentation


def augment(img: np.ndarray, rng: np.random.Generator, strong: bool = True, lowres_p: float = 0.3) -> np.ndarray:
    """uint8 BGR -> uint8 BGR. Geometry / photometric / sensor augmentation (no label-changing
    occlusion: a cutout over a restraint could turn CLOSED into 'not visible')."""
    h, w = img.shape[:2]
    # random resized crop (seat-box jitter)
    area = rng.uniform(0.6, 1.0)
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
    def __init__(self, samples: list[Sample], task: str, train: bool, seed: int = 0, lowres_p: float = 0.3) -> None:
        self.samples, self.task, self.train, self.seed, self.lowres_p = samples, task, train, seed, lowres_p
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
            img = augment(img, rng, lowres_p=self.lowres_p)
        x = self.pre(img)[0]
        return torch.from_numpy(x), s.y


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
