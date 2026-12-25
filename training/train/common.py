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
import math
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

# torchvision unpickles its cached ImageNet weights without weights_only: force it for every torch.load.
os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torchvision  # noqa: E402

from app.vision.onnx_guard import check_classifier_ops, load_checked_onnx  # noqa: E402
from app.vision.phone_classifier import preprocess_phone_crop  # noqa: E402
from app.vision.restraint import preprocess_restraint_crop  # noqa: E402
from degrade import degrade  # noqa: E402  (training/train/degrade.py, numpy / OpenCV only)
from train.safe_io import (  # noqa: E402, F401
    UnsafeData,
    check_sha256,
    public_path,
    read_verified,
    run_name,
    safe_data_path,
)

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


def new_run_dir(name: str) -> Path:
    """data/runs/<name>, new or empty. An earlier run is never overwritten (on Windows P1 and p1 are one folder):
    its best.pt and .onnx are the only copies, and history.jsonl names them by hash."""
    out = RUNS / run_name(name)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"data/runs/{name} already holds a run: choose another --name, or move that folder away yourself")
    out.mkdir(parents=True, exist_ok=True)
    return out


def finite_loss(loss) -> float:
    """The loss as a number. NaN or infinity stops training: such a model still exports and can look normal."""
    v = float(loss.item())
    if not math.isfinite(v):
        raise SystemExit(f"training loss is {v}, not finite; stopping (check the learning rate and loss options)")
    return v


def prob_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Largest |a - b| between torch and onnxruntime probabilities; NaN never counts as "no difference"."""
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise SystemExit(f"ONNX parity failed: outputs are not finite or differ in shape ({a.shape}, {b.shape})")
    return float(np.abs(a - b).max())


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


SPLITS = ("train", "val", "test")


def _checked_records(task: str, raw: bytes, lab_map: dict[str, int], skipped: dict[str, int]) -> list[dict]:
    """The usable manifest records. Only an ``excluded`` key, an empty or 'unsure' label, or label_source 'staged'
    may leave a record out, and each is counted; anything unknown (a misspelt label, source or split) stops,
    because a silently dropped record could be exactly the dangerous mistake. No picture counts twice, and nothing
    is shared between splits. No file is opened here."""

    def stop(why: str) -> None:
        raise SystemExit(f"{task} manifest: {why}; refusing to use this data")

    recs = []
    for r in (json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()):
        rid, label, source = r.get("id"), r.get("label"), r.get("label_source")
        if r.get("excluded"):
            skipped["excluded"] += 1
        elif label is None or label == "":
            skipped["unlabelled"] += 1
        elif label == "unsure":
            skipped["unsure"] += 1
        elif not isinstance(label, str) or label not in lab_map:
            stop(f"record {rid!r} has an unknown label {label!r}")
        elif source == "staged":
            skipped["staged"] += 1
        elif source not in REAL_LABEL_SOURCES:
            stop(f"record {rid!r} has an unknown label_source {source!r}")
        elif r.get("split") not in SPLITS:
            stop(f"record {rid!r} has split {r.get('split')!r}, not one of {SPLITS}")
        else:
            recs.append(r)
    seen: dict[tuple[str, str], object] = {}
    splits_of: dict[tuple[str, str], set[str]] = {}
    for r in recs:
        # folded: on Windows A.jpg and a.jpg are one file, and a hash may be written in capitals
        for key, v in (("id", r.get("id")), ("path", r.get("path")), ("sha256", r.get("sha256"))):
            if v is None and key == "sha256":
                continue  # load_real allows a missing hash in train only
            if not isinstance(v, str) or not v:
                stop(f"record {r.get('id')!r} has a bad {key}: {v!r}")
            k = (key, v if key == "id" else v.casefold())
            if k in seen:
                stop(f"records {seen[k]!r} and {r.get('id')!r} have the same {key}")
            seen[k] = r.get("id")
        for key in ("group_id", "parent_image_id"):
            if r.get(key):
                splits_of.setdefault((key, str(r[key])), set()).add(r["split"])
    leaks = [f"{k}={v}" for (k, v), s in splits_of.items() if len(s) > 1]
    if leaks:
        stop(f"{len(leaks)} groups or parent photos span several splits (e.g. {leaks[:3]})")
    return recs


def load_real(task: str, splits: tuple[str, ...] = SPLITS, stats: dict | None = None) -> dict[str, list[Sample]]:
    """Real crops by split (which records are usable: ``_checked_records``).

    Only files of the requested ``splits`` are opened (the others stay empty lists); the manifest checks cover
    every usable record. Each file must match its manifest sha256. ``stats[split]`` is filled with
    {listed, found, missing}, and ``stats["manifest"]`` with the manifest's sha256, the number of records left out
    per reason and the usable records per split. Missing files are reported, not fatal (--write-gate refuses them)."""
    if bad := set(splits) - set(SPLITS):
        raise ValueError(f"unknown splits: {sorted(bad)}")
    lab_map = R_LABEL_MAP if task == "restraint" else P_LABEL_MAP
    p = MANIFESTS / f"{task}_manifest.jsonl"
    out: dict[str, list[Sample]] = {s: [] for s in SPLITS}
    stats = {} if stats is None else stats
    stats.update({s: {"listed": 0, "found": 0, "missing": 0} for s in splits})
    if not p.is_file():
        return out
    raw = p.read_bytes()
    skipped = {"excluded": 0, "unlabelled": 0, "unsure": 0, "staged": 0}
    recs = _checked_records(task, raw, lab_map, skipped)
    stats["manifest"] = {"sha256": hashlib.sha256(raw).hexdigest(), "skipped": skipped,
                         "usable": {s: sum(r["split"] == s for r in recs) for s in SPLITS}}
    opened: dict[str, str] = {}
    for r in recs:
        split = r["split"]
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
            real = os.path.normcase(path)
            if real in opened:  # a link or a Windows short name
                raise UnsafeData(f"same file as record {opened[real]!r}")
            opened[real] = r["id"]
        except UnsafeData as e:
            raise SystemExit(f"{task} manifest, record {r['id']!r}: {e}; refusing to use this data") from e
        stats[split]["found"] += 1
        out[split].append(Sample(str(path), lab_map[r["label"]], "real", r.get("label_source"), _group_of(r), r["id"],
                                 r.get("crop_method"), r.get("sha256")))
    print(f"{task} records left out: " + " ".join(f"{k}={v}" for k, v in skipped.items()), flush=True)
    for s in splits:
        n = stats[s]
        print(f"{task} {s}: listed={n['listed']} found={n['found']} missing={n['missing']}"
              + ("  WARNING: files are missing" if n["missing"] else ""), flush=True)
    return out


def _group_of(r: dict) -> str:
    return str(r.get("group_id") or r.get("parent_image_id") or r["id"])


def load_synth(dirs: list[Path], val_frac: float = 0.05,
               classes: tuple[str, ...] = R_CLASSES) -> tuple[list[Sample], list[Sample]]:
    """Synthetic crops. ``class`` must be the position of ``label`` in ``classes``: a generator mistake must not
    teach the model that an open bar is locked."""
    tr, va = [], []
    for d in dirs:
        for line in (d / "labels.jsonl").read_text().splitlines():
            r = json.loads(line)
            try:
                path = safe_data_path(r["path"], [d], base=d)
                y, label = r.get("class"), r.get("label")
                if type(y) is not int or not 0 <= y < len(classes) or label != classes[y]:
                    raise UnsafeData(f"{r['path']}: class {y!r} does not match label {label!r}")
            except UnsafeData as e:
                raise SystemExit(f"{d / 'labels.jsonl'}: {e}; refusing to use this data") from e
            s = Sample(str(path), y, "synth", "synthetic", f"synth:{d.name}", r["path"])
            (va if (r["idx"] % 100) < val_frac * 100 else tr).append(s)
    return tr, va


def read_image(s: Sample) -> np.ndarray:
    """The picture of a sample as uint8 BGR, decoded from the very bytes that were checked. Never cv2.imread(s.path):
    the file may have changed since it was listed, and OpenCV can open a different file for a non-ASCII name."""
    img = cv2.imdecode(np.frombuffer(read_verified(Path(s.path), s.sha256), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise UnsafeData(f"unreadable crop {Path(s.path).name}")
    return img


@dataclass
class OnnxModel:
    session: object
    input: str
    sha256: str  # of the bytes the session was built from


def load_onnx(path: Path) -> OnnxModel:
    """A classifier read once and checked like the app does: the hashed bytes are the scored bytes."""
    import onnxruntime as ort

    data = load_checked_onnx(path)
    check_classifier_ops(data)
    sess = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    return OnnxModel(sess, sess.get_inputs()[0].name, hashlib.sha256(data).hexdigest())


def onnx_scores(model: OnnxModel | Path, samples: list[Sample], pre, k: int) -> np.ndarray:
    """(N, k) probabilities, converted from the raw output by the app's own rule (so logits are softmaxed)."""
    from app.vision.restraint import _to_probs

    m = model if isinstance(model, OnnxModel) else load_onnx(model)
    out = np.zeros((len(samples), k))
    for i, s in enumerate(samples):
        p = _to_probs(m.session.run(None, {m.input: pre(read_image(s))})[0], k)
        if p is None:
            raise SystemExit(f"model output for {s.rid!r} is not {k} finite scores")
        out[i] = p
    return out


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
    cw, ch = max(1, int(min(w, round(w * np.sqrt(area * ar))))), max(1, int(min(h, round(h * np.sqrt(area / ar)))))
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
        if not (all(0.0 <= p <= 1.0 for p in (lowres_p, degrade_p, zoomout_p)) and 0.0 < crop_min_area <= 1.0):
            raise ValueError("lowres_p, degrade_p and zoomout_p must be in [0, 1] and crop_min_area in (0, 1]")
        self.zoomout_p, self.crop_min_area = zoomout_p, crop_min_area  # same for every class; defaults = shipped recipe
        self.samples, self.task, self.train, self.seed, self.lowres_p = samples, task, train, seed, lowres_p
        self.degrade_p = degrade_p  # probability of the second-order camera degradation (training/train/degrade.py)
        self.pre = preprocess_restraint_crop if task == "restraint" else preprocess_phone_crop
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        img = read_image(s)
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
    out = np.concatenate([model(x).numpy() for x, _ in dl])
    if not np.isfinite(out).all():
        raise SystemExit("the model's outputs are not finite; stopping")
    return out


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
    line = json.dumps(rec, allow_nan=False)  # NaN is not JSON
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
