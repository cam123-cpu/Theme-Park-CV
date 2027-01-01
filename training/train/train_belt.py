"""Fine-tune MobileNetV3-Small (ImageNet init) as the 3-class belt crop classifier.

    training/.venv/Scripts/python training/train/train_belt.py --name b1 --synth data/synth/belt/b1 [--real]

Classes (contract 2 order): UNBUCKLED, BUCKLED, NOT_VISIBLE. Follows train_restraint.py: real crops come from
training/data/belt_manifest.jsonl (which may not exist yet), and every step draws the classes equally often,
because synthetic belts are mostly NOT_VISIBLE. It stops if a class has no training crop at all.

Augmentation is milder than for the lap bar: ``common.augment`` can crop up to 40 % away or blur the picture
heavily, which would leave the label BUCKLED on a crop whose buckle can no longer be seen.

The best epoch and the temperature come from REAL val when it is informative, otherwise (also) from held-out
synthetic crops (``selection_on``). The real TEST split is never opened here (training/eval/eval_belt.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from eval.metrics import (  # noqa: E402
    balanced_accuracy,
    confusion,
    ece,
    fit_temperature,
    nll,
    softmax,
    upper95,
)
from train_restraint import export_checked, sampler_weights  # noqa: E402

from train import run_record  # noqa: E402

TASK = "belt"
K = len(C.B_CLASSES)


def augment_belt(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """uint8 BGR -> uint8 BGR. Only changes that leave a readable buckle readable: no cropping, no heavy blur."""
    if rng.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1])
    h, w = img.shape[:2]
    if rng.random() < 0.5:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-6, 6), 1.0)
        img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    f = img.astype(np.float32)
    f = f * rng.uniform(0.8, 1.2) + rng.uniform(-15, 15)
    g = f.mean(2, keepdims=True)
    f = (g + (f - g) * rng.uniform(0.5, 1.3)) * rng.uniform(0.94, 1.06, 3)[None, None]
    if rng.random() < 0.3:
        f = f + rng.normal(0, rng.uniform(1, 5), f.shape)
    img = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 95))])[1], cv2.IMREAD_COLOR)
    return img


class BeltDataset(C.CropDataset):
    def __getitem__(self, i: int):
        if not self.train:
            return super().__getitem__(i)
        s = self.samples[i]
        rng = np.random.default_rng([self.seed, self.epoch, i, int(time.perf_counter_ns() % 1000)])
        return torch.from_numpy(self.pre(augment_belt(C.read_image(s), rng))[0]), s.y


def require_every_class(train: list[C.Sample]) -> np.ndarray:
    """A model that never saw an unbuckled belt cannot raise one, so do not produce it."""
    counts = np.bincount([s.y for s in train], minlength=K) if train else np.zeros(K, int)
    missing = [c for c, n in zip(C.B_CLASSES, counts, strict=True) if n == 0]
    if missing:
        raise SystemExit(f"not enough data: no training crops for {', '.join(missing)}. Give --synth folders, or --real "
                         "with a labelled belt_manifest.jsonl")
    return counts


def choose_selection(val_counts: np.ndarray, min_real_val: int) -> str:
    """The rule of train_restraint.py. Real val picks the epoch alone only if it can see unbuckled belts."""
    n = int(val_counts.sum())
    if n >= min_real_val and (val_counts >= 10).sum() >= 2 and val_counts[C.B_UNSAFE].sum() >= 10:
        return "real"
    return "mixed" if n >= 10 else "synthetic"


def false_buckled(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    """Truly UNBUCKLED crops the app would call BUCKLED at ``thr`` if the model were gated. Beside it, how many
    fastened belts it accepts (a model that never says BUCKLED makes no such mistake either) and how many hidden belts
    it calls BUCKLED."""
    from app.vision.belt import GateDecision, decide

    if not np.isfinite(p).all():
        raise SystemExit("the model's probabilities are not finite: they are not counted as 'not buckled'")
    gate = GateDecision(True, thr, "evaluation")
    called = np.array([decide(q, gate)[0].value == "BUCKLED" for q in p], bool)
    (k, n), (acc, n_b), (hid, n_h) = ((int(called[m].sum()), int(m.sum())) for m in (y == i for i in range(K)))
    return {"threshold": thr, "false_buckled": k, "n_unbuckled": n, "upper95": upper95(k, n), "buckled_accepted": acc,
            "n_buckled": n_b, "hidden_called_buckled": hid, "n_hidden": n_h}


def evaluate(model, samples: list[C.Sample]) -> dict:
    if not samples:
        return {"n": 0}
    y = np.array([s.y for s in samples])
    p = softmax(C.predict_logits(model, samples, TASK))
    cm = confusion(y, p.argmax(1), K)
    return {"n": len(y), "bal_acc": balanced_accuracy(cm), "acc": float((p.argmax(1) == y).mean()), "nll": nll(y, p),
            "cm": cm.tolist(), "false_buckled@0.9": false_buckled(y, p, 0.9)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", type=C.run_name, required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--synth", type=Path, nargs="*", default=[])
    ap.add_argument("--synth-val-frac", type=float, default=0.15, help="share of the synthetic crops kept for choosing")
    ap.add_argument("--real", action="store_true", help="mix real train crops in")
    ap.add_argument("--real-frac", type=float, default=0.35)
    ap.add_argument("--init", type=Path, default=None)
    ap.add_argument("--init-sha256", default=None, help="required when --init is outside data/runs")
    ap.add_argument("--no-pretrained", action="store_true", help="random start instead of ImageNet (offline tests)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--samples-per-epoch", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--min-real-val", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--allow-missing", action="store_true", help="train although listed pictures are not on this disk")
    ap.add_argument("--allow-temperature-below-1", action="store_true",
                    help="let the exported model be surer of itself than it was trained to be; a person decides this")
    a = ap.parse_args()
    if a.samples_per_epoch < a.bs or a.bs < 2 or a.epochs < 1:
        raise SystemExit("need --epochs >= 1, --bs >= 2 and --samples-per-epoch >= --bs")
    if not 0 < a.synth_val_frac < 1 or not 0 < a.real_frac < 1:
        raise SystemExit("--synth-val-frac and --real-frac must be between 0 and 1")
    if not (math.isfinite(a.lr) and a.lr > 0):
        raise SystemExit("--lr must be a positive number")
    C.seed_all(a.seed)

    synth_dirs = [C.REPO / d for d in a.synth]
    synth_sha = [C.sha256_file(d / "labels.jsonl") for d in synth_dirs]
    syn_tr, syn_va = C.load_synth(synth_dirs, val_frac=a.synth_val_frac, classes=C.B_CLASSES, need_sha256=True)
    drawn = run_record.drawn_sources(synth_dirs, C.MANIFESTS, C.DATA_TRAIN, C.REPO)  # real pictures inside the drawn ones
    stats: dict = {}
    real = C.load_real(TASK, splits=("train", "val"), stats=stats)  # test pictures are never opened here
    n_test = stats.get("manifest", {}).get("usable", {}).get("test", 0)
    if "manifest" not in stats:
        print("no belt_manifest.jsonl yet: no real belt crops", flush=True)
    files = C.require_files(stats, a.allow_missing)
    train = syn_tr + (real["train"] if a.real else [])
    counts = require_every_class(train)
    real_frac = (a.real_frac if syn_tr else 1.0) if (a.real and real["train"]) else 0.0
    rv_counts = np.bincount([s.y for s in real["val"]], minlength=K)
    selection = choose_selection(rv_counts, a.min_real_val)
    use_real_val = selection == "real"
    # "mixed": synthetic and real val are scored apart and averaged. Without synthetic crops real val is all there is.
    sel_syn, sel_real = ([] if use_real_val else syn_va), (real["val"] if selection != "synthetic" else [])
    if not sel_syn and not sel_real:
        raise SystemExit("not enough data: no val crops to choose the best epoch on")
    if not any(s.y in C.B_UNSAFE for s in sel_syn + sel_real):
        raise SystemExit("not enough data: the val crops contain no UNBUCKLED belt, so the best epoch would be chosen "
                         "without the dangerous case. Add some, or give --synth folders")
    if selection == "mixed" and not sel_syn:
        selection = "real only"  # too few real val crops for "real", and no synthetic ones to add
    print(f"train {dict(zip(C.B_CLASSES, counts.tolist(), strict=True))} (synth={len(syn_tr)} "
          f"real={len(real['train']) if a.real else 0}, real_frac={real_frac}) | real val={len(real['val'])} "
          f"{rv_counts.tolist()} | synth val={len(syn_va)} | test listed={n_test} (not opened) | selection: {selection}",
          flush=True)

    model = C.make_model(K, pretrained=not a.no_pretrained and a.init is None)
    init_sha = None if a.no_pretrained else C.IMAGENET_SHA256
    earlier = None
    if a.init is not None:
        ck, init_sha = C.load_init_hashed(a.init, a.init_sha256)
        if tuple(ck.get("classes", ())) != C.B_CLASSES:
            raise SystemExit(f"--init {a.init.name} has classes {ck.get('classes')}, not {C.B_CLASSES}")
        model.load_state_dict(ck["state_dict"])
        earlier = run_record.earlier_list(a.init, init_sha, C.RUNS)
    seen_note = run_record.warn_unknown(drawn, earlier)
    run_record.warn_reused(C, TASK, drawn, earlier)
    out = C.new_run_dir(a.name)  # after the data checks, so a refused run does not use up the name
    ds = BeltDataset(train, TASK, train=True, seed=a.seed)
    w = sampler_weights(train, real_frac, K)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (a.samples_per_epoch // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    best, best_ep, bad, epochs = -1.0, -1, 0, []
    for ep in range(a.epochs):
        ds.epoch = ep
        sampler = torch.utils.data.WeightedRandomSampler(w, a.samples_per_epoch, replacement=True,
                                                         generator=torch.Generator().manual_seed(a.seed * 1000 + ep))
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=sampler, num_workers=a.workers, drop_last=True)
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl:
            loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            step_loss = C.finite_loss(loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += step_loss * len(y)
            n += len(y)
        ev_syn, ev_real = evaluate(model, sel_syn), evaluate(model, sel_real)
        score = float(np.mean([e["bal_acc"] for e in (ev_syn, ev_real) if e["n"]]))
        rec = {"epoch": ep, "train_loss": tot / max(n, 1), "sel_bal_acc": score, "synth_val": ev_syn, "real_val": ev_real,
               "secs": round(time.time() - t0, 1)}
        epochs.append(rec)
        print(json.dumps(rec), flush=True)
        if score > best + 1e-4:
            best, best_ep, bad = score, ep, 0
            torch.save({"state_dict": model.state_dict(), "epoch": ep, "classes": C.B_CLASSES}, out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop at epoch {ep} (best {best_ep})", flush=True)
                break

    model.load_state_dict(C.load_ckpt(out / "best.pt")["state_dict"])
    cal_set = sel_real + sel_syn
    logits = C.predict_logits(model, cal_set, TASK)
    y = np.array([s.y for s in cal_set])
    T, search = fit_temperature(logits, y, a.allow_temperature_below_1)
    p = softmax(logits / T)
    final = {"n": len(y), "bal_acc": balanced_accuracy(confusion(y, p.argmax(1), K)), "nll_raw": nll(y, softmax(logits)),
             "nll_cal": nll(y, p), "ece_raw": ece(y, softmax(logits))[0], "ece_cal": ece(y, p)[0]}
    onnx_path = out / C.TASKS[TASK].onnx
    parity = export_checked(model, T, onnx_path, cal_set[:64], C.preprocess_belt_crop)
    val = {name: false_buckled(y[pick], p[pick], 0.9) for name, pick in
           (("real_val", np.arange(len(y)) < len(sel_real)), ("synthetic_val", np.arange(len(y)) >= len(sel_real)))}
    summary = {
        "task": TASK, "name": a.name, "round": a.round, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "data": {"synth_dirs": [C.public_path(d, C.REPO) for d in a.synth],
                 "synth_labels_sha256": synth_sha, "n_synth_train": len(syn_tr),
                 "n_synth_val": len(syn_va), "synth_val_frac": a.synth_val_frac,
                 "n_real_train": len(real["train"]) if a.real else 0, "real_frac": real_frac,
                 "train_class_counts": counts.tolist(), "n_real_val": len(real["val"]), "n_real_test": n_test,
                 "files": files, "manifest": stats.get("manifest")},
        "selection_on": selection, "real_val_class_counts": rv_counts.tolist(),
        "val_false_buckled@0.9": val,  # on the crops that also chose the epoch, so it flatters the model
        "best_epoch": best_ep, "best_sel_bal_acc": best, "epochs": epochs, "temperature": T, "temperature_search": search, "calibration": final,
        "onnx": C.public_path(onnx_path, C.REPO), "onnx_sha256": C.sha256_file(onnx_path), "onnx_parity_max_abs": parity,
        "seen": seen_note, "init": C.public_path(a.init, C.REPO) if a.init else ("random" if a.no_pretrained else "imagenet"),
        "init_sha256": init_sha,
        "recipe": {"seed": a.seed, "lr": a.lr, "epochs": a.epochs, "bs": a.bs, "samples_per_epoch": a.samples_per_epoch,
                   "patience": a.patience, "augment": "augment_belt (no crop, no heavy blur)"},
    }
    run_record.write_seen(out, real, onnx_path, C.RUNS, a.init, drawn, earlier)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False), encoding="utf-8")
    C.append_history({k2: v for k2, v in summary.items() if k2 != "epochs"} | {"n_epochs": len(epochs), "kind": "train"})
    for name, v in val.items():
        limit = "no data" if v["upper95"] is None else f"up to {v['upper95']:.2%}"
        print(f"false buckled, {name}: {v['false_buckled']} of {v['n_unbuckled']} UNBUCKLED crops, {limit}")
        print(f"  BUCKLED accepted: {v['buckled_accepted']} of {v['n_buckled']}; "
              f"hidden called BUCKLED: {v['hidden_called_buckled']} of {v['n_hidden']}")
        if v["n_unbuckled"] and not v["buckled_accepted"]:
            print("  NOTE: no fastened belt was accepted, so few false buckled say nothing good about this model")
    print(json.dumps({k2: summary[k2] for k2 in ("best_epoch", "best_sel_bal_acc", "temperature", "calibration",
                                                 "onnx", "onnx_parity_max_abs")}))


if __name__ == "__main__":
    main()
