"""Fine-tune MobileNetV3-Small (ImageNet init) as the 5-class restraint crop classifier.

    training/.venv/Scripts/python training/train/train_restraint.py --name r1 \
        --synth data/synth/restraint/r1 [--real] [--init data/runs/r1/best.pt]

Classes (= backend 5-score contract): OPEN, PARTIAL, CLOSED (closed, latch unverified), LOCKED,
NOT_VISIBLE (-> UNKNOWN). Real crops come from training/data/restraint_manifest.jsonl (labels from
ai_assisted / human / open_images_bbox; "unsure" and unlabelled are excluded; splits are the data
agent's group-aware splits by parent image / near-duplicate group and are re-checked for leaks).

Sampling: class-balanced within each domain; with --real, ``--real-frac`` of every epoch is real.
Early stopping and temperature scaling use the REAL val split when it has >= --min-real-val crops;
otherwise they fall back to synthetic val and the run is flagged ``selection_on: synthetic``.
The real TEST split is never touched here (training/eval/eval_restraint.py).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import torch  # noqa: E402
from eval.metrics import balanced_accuracy, confusion, ece, false_secure, fit_temperature, nll, softmax  # noqa: E402
from losses import make_loss  # noqa: E402

from train import run_record  # noqa: E402

SYNTH_VAL_FRAC = 0.05  # share of each synthetic folder kept out of training


def augment_restraint(img: np.ndarray, rng: np.random.Generator, lowres_p: float = 0.3) -> np.ndarray:
    """uint8 BGR -> uint8 BGR, same size. The whole picture stays in view: a crop can cut the bar away and leave a picture
    without a bar that is labelled OPEN or CLOSED. So there is no random crop, and a turned picture is made smaller until
    its corners fit (the rest is filled by reflection)."""
    if rng.random() < 0.5:
        img = img[:, ::-1]
    img = np.ascontiguousarray(img)
    if rng.random() < 0.3:
        h, w = img.shape[:2]
        deg = rng.uniform(-10, 10)
        c, s = math.cos(math.radians(deg)), abs(math.sin(math.radians(deg)))
        fit = min(w / (w * c + h * s), h / (h * c + w * s))
        m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), deg, fit)
        img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    return C.photometric(img, rng, lowres_p)


class RestraintDataset(C.CropDataset):
    def augment_crop(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return augment_restraint(img, rng, self.lowres_p)


def sampler_weights(samples: list[C.Sample], real_frac: float, k: int) -> np.ndarray:
    w = np.zeros(len(samples))
    doms = {"synth": 1.0 - real_frac, "real": real_frac}
    for dom, share in doms.items():
        idx = [i for i, s in enumerate(samples) if s.domain == dom]
        if not idx or share <= 0:
            continue
        counts = np.bincount([samples[i].y for i in idx], minlength=k)
        present = (counts > 0).sum()
        for i in idx:
            w[i] = share / (present * counts[samples[i].y])
    return w / w.sum()


def lpft_warmup(model, ds, w, a, loss_fn) -> None:
    """LP-FT stage 1: ``a.lpft_epochs`` epochs training only the classifier head (backbone frozen,
    BatchNorm statistics kept), at a constant ``a.lr``. Nothing is selected or saved here: early
    stopping and the checkpoint choice happen in the normal full fine-tune that follows."""
    C.set_backbone_trainable(model, False)
    head = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(head, lr=a.lr, weight_decay=1e-4)
    for ep in range(a.lpft_epochs):
        ds.epoch = 10_000 + ep
        sampler = torch.utils.data.WeightedRandomSampler(w, a.samples_per_epoch, replacement=True,
                                                         generator=torch.Generator().manual_seed(a.seed * 1000 + 500 + ep))
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=sampler, num_workers=a.workers, drop_last=True)
        model.train()
        model.features.eval()  # frozen backbone: do not move its BatchNorm running statistics either
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl:
            loss = loss_fn(model(x), y)
            step_loss = C.finite_loss(loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += step_loss * len(y)
            n += len(y)
        print(json.dumps({"lpft_epoch": ep, "train_loss": tot / max(n, 1), "secs": round(time.time() - t0, 1)}), flush=True)
    C.set_backbone_trainable(model, True)


def evaluate(model, samples, k, unsafe=C.R_UNSAFE, secure=C.R_SECURE, task="restraint") -> dict:
    if not samples:
        return {"n": 0}
    logits = C.predict_logits(model, samples, task)
    y = np.array([s.y for s in samples])
    p = softmax(logits)
    cm = confusion(y, p.argmax(1), k)
    out = {"n": len(samples), "bal_acc": balanced_accuracy(cm), "acc": float((p.argmax(1) == y).mean()),
           "nll": nll(y, p), "ece": ece(y, p)[0], "cm": cm.tolist()}
    if task == "restraint":
        out["false_secure@0.9"] = false_secure(y, p, unsafe, secure, 0.9)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", type=C.run_name, required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--synth", type=Path, nargs="*", default=[])
    ap.add_argument("--real", action="store_true", help="mix real train crops in")
    ap.add_argument("--real-frac", type=float, default=0.35)
    ap.add_argument("--init", type=Path, default=None)
    ap.add_argument("--init-sha256", default=None, help="required when --init is outside data/runs")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--samples-per-epoch", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--min-real-val", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--loss", choices=("ce", "focal"), default="ce")
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--unsafe-secure-penalty", type=float, default=0.0,
                    help="extra loss lambda * -log(1 - p_secure) on truly OPEN/PARTIAL crops (more conservative); 0 = off (r3)")
    ap.add_argument("--degrade-p", type=float, default=0.0, help="second-order camera degradation probability; 0 = off (r3)")
    ap.add_argument("--lpft-epochs", type=int, default=0, help="head-only warm-up epochs; 0 = off (r3)")
    ap.add_argument("--allow-missing", action="store_true", help="train although listed pictures are not on this disk")
    ap.add_argument("--allow-temperature-below-1", action="store_true",
                    help="let the exported model be surer of itself than it was trained to be; a person decides this")
    a = ap.parse_args()
    C.seed_all(a.seed)
    k = len(C.R_CLASSES)
    synth_dirs = [C.REPO / d for d in a.synth]
    synth_sha = [C.sha256_file(d / "labels.jsonl") for d in synth_dirs]
    syn_tr, syn_va = C.load_synth(synth_dirs, val_frac=SYNTH_VAL_FRAC)
    drawn = run_record.drawn_sources(synth_dirs, C.MANIFESTS, C.DATA_TRAIN, C.REPO)  # real pictures inside the drawn ones
    stats: dict = {}
    real = C.load_real("restraint", splits=("train", "val"), stats=stats)  # test pictures are never opened here
    n_test = stats.get("manifest", {}).get("usable", {}).get("test", 0)
    files = C.require_files(stats, a.allow_missing)
    train = syn_tr + (real["train"] if a.real else [])
    if not train:
        raise SystemExit("no training data")
    real_frac = a.real_frac if (a.real and real["train"]) else 0.0
    if not syn_tr:
        real_frac = 1.0
    # Selection: REAL val when it is informative (>= 2 classes with >= 10 crops each); "mixed" (mean of
    # real-val accuracy and synthetic-val balanced accuracy) when real val is degenerate (e.g. only
    # NOT_VISIBLE crops: selecting on it alone would reward "always NOT_VISIBLE"); else synthetic.
    rv_counts = np.bincount([s.y for s in real["val"]], minlength=k)
    # A real val without >= 10 OPEN/PARTIAL crops cannot see the safety-relevant classes, so it is "mixed".
    if len(real["val"]) >= a.min_real_val and (rv_counts >= 10).sum() >= 2 and rv_counts[[0, 1]].sum() >= 10:
        selection = "real"
    elif len(real["val"]) >= 10:
        selection = "mixed"
    else:
        selection = "synthetic"
    use_real_val = selection == "real"
    sel_set = real["val"] if use_real_val else syn_va[:1500]
    print(f"train synth={len(syn_tr)} real={len(real['train']) if a.real else 0} (real_frac={real_frac}) | "
          f"real val={len(real['val'])} {rv_counts.tolist()} test listed={n_test} (not opened) | selection: {selection}",
          flush=True)

    out = C.new_run_dir(a.name)  # after the data checks, so a refused run does not use up the name
    model = C.make_model(k)
    init_sha = C.IMAGENET_SHA256
    earlier = None
    if a.init is not None:
        ck, init_sha = C.load_init_hashed(a.init, a.init_sha256)
        model.load_state_dict(ck["state_dict"])
        earlier = run_record.earlier_list(a.init, init_sha, C.RUNS)
    seen_note = run_record.warn_unknown(drawn, earlier)
    run_record.warn_reused(C, "restraint", drawn, earlier)
    ds = RestraintDataset(train, "restraint", train=True, seed=a.seed, degrade_p=a.degrade_p)
    w = sampler_weights(train, real_frac, k)
    loss_fn = make_loss(a.loss, gamma=a.focal_gamma, unsafe_secure_penalty=a.unsafe_secure_penalty,
                        unsafe=C.R_UNSAFE, secure=C.R_SECURE)
    if a.lpft_epochs > 0:
        lpft_warmup(model, ds, w, a, loss_fn)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (a.samples_per_epoch // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    best, best_ep, bad, epochs = -1.0, -1, 0, []
    for ep in range(a.epochs):
        ds.epoch = ep
        sampler = torch.utils.data.WeightedRandomSampler(w, a.samples_per_epoch, replacement=True,
                                                         generator=torch.Generator().manual_seed(a.seed * 1000 + ep))
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=sampler, num_workers=a.workers, drop_last=True,
                                         persistent_workers=False)
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl:
            loss = loss_fn(model(x), y)
            step_loss = C.finite_loss(loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += step_loss * len(y)
            n += len(y)
        ev_sel = evaluate(model, sel_set, k)
        ev_syn = evaluate(model, syn_va[:600], k) if use_real_val else ev_sel
        ev_real = ev_sel if use_real_val else evaluate(model, real["val"], k)
        if selection == "mixed":
            score = 0.5 * (ev_real.get("acc") or 0.0) + 0.5 * (ev_syn.get("bal_acc") or 0.0)
        else:
            score = ev_sel["bal_acc"] or 0.0
        rec = {"epoch": ep, "train_loss": tot / max(n, 1), "sel_bal_acc": score, "sel_nll": ev_sel.get("nll"),
               "synth_val_bal_acc": ev_syn.get("bal_acc"), "real_val_acc": ev_real.get("acc"),
               "real_val_bal_acc": ev_real.get("bal_acc"), "secs": round(time.time() - t0, 1)}
        epochs.append(rec)
        print(json.dumps(rec), flush=True)
        if score > best + 1e-4:
            best, best_ep, bad = score, ep, 0
            torch.save({"state_dict": model.state_dict(), "epoch": ep, "classes": C.R_CLASSES}, out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop at epoch {ep} (best {best_ep})", flush=True)
                break

    model.load_state_dict(C.load_ckpt(out / "best.pt")["state_dict"])
    cal_set = real["val"] if use_real_val else (real["val"] + syn_va[:1500])
    logits = C.predict_logits(model, cal_set, "restraint")
    y = np.array([s.y for s in cal_set])
    T, search = fit_temperature(logits, y, a.allow_temperature_below_1)
    p = softmax(logits / T)
    final = {"n": len(y), "bal_acc": balanced_accuracy(confusion(y, p.argmax(1), k)), "nll_raw": nll(y, softmax(logits)),
             "nll_cal": nll(y, p), "ece_raw": ece(y, softmax(logits))[0], "ece_cal": ece(y, p)[0]}
    onnx_path = out / "restraint_classifier.onnx"
    parity = export_checked(model, T, onnx_path, (real["val"] or syn_va)[:64], C.preprocess_restraint_crop)
    summary = {
        "task": "restraint", "name": a.name, "round": a.round, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "data": {"synth_dirs": [C.public_path(d, C.REPO) for d in a.synth], "n_synth_train": len(syn_tr),
                 "n_synth_val": len(syn_va), "synth_val_frac": SYNTH_VAL_FRAC,
                 "synth_labels_sha256": synth_sha, "files": files,
                 "train_class_counts": np.bincount([s.y for s in train], minlength=k).tolist(),
                 # epochs are judged on the first 1,500 synthetic val crops only: r1 and half of r2, none of r3
                 "synth_val_used": dict(Counter(s.group for s in syn_va[:1500])),
                 "n_real_train": len(real["train"]) if a.real else 0, "real_frac": real_frac,
                 "n_real_val": len(real["val"]), "n_real_test": n_test, "manifest": stats.get("manifest")},
        "selection_on": selection, "real_val_class_counts": rv_counts.tolist(),
        "best_epoch": best_ep, "best_sel_bal_acc": best, "epochs": epochs,
        "temperature": T, "temperature_search": search, "calibration_set": "real_val" if use_real_val else "real_val+synthetic_val", "calibration": final,
        "onnx": str(onnx_path.relative_to(C.REPO)), "onnx_sha256": C.sha256_file(onnx_path), "onnx_parity_max_abs": parity,
        "seen": seen_note, "init": C.public_path(a.init, C.REPO) if a.init else "imagenet", "init_sha256": init_sha,
        "recipe": {"seed": a.seed, "lr": a.lr, "epochs": a.epochs, "bs": a.bs, "samples_per_epoch": a.samples_per_epoch,
                   "patience": a.patience, "loss": a.loss, "focal_gamma": a.focal_gamma if a.loss == "focal" else None,
                   "unsafe_secure_penalty": a.unsafe_secure_penalty, "degrade_p": a.degrade_p, "lpft_epochs": a.lpft_epochs,
                   "augment": "augment_restraint (no crop)"},
    }
    run_record.write_seen(out, real, onnx_path, C.RUNS, a.init, drawn, earlier)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False), encoding="utf-8")
    C.append_history({k2: v for k2, v in summary.items() if k2 != "epochs"} | {"n_epochs": len(epochs), "kind": "train"})
    print(json.dumps({k2: summary[k2] for k2 in ("best_epoch", "best_sel_bal_acc", "temperature", "calibration", "onnx_parity_max_abs")}))


def export_checked(model, T: float, onnx_path: Path, samples: list[C.Sample], pre) -> float:
    """Export, compare with torch, and only then give the file its final name. A file that fails stays in ``unchecked/`` to look
    at: no other script takes a model from there."""
    tmp = onnx_path.parent / "unchecked" / onnx_path.name
    C.export_onnx(model, T, tmp)
    parity = onnx_parity(model, T, tmp, samples, pre)
    os.replace(tmp, onnx_path)
    tmp.parent.rmdir()
    return parity


def onnx_parity(model, T: float, onnx_path: Path, samples: list[C.Sample], pre) -> float:
    """Max |torch - onnxruntime| probability difference on real preprocessed crops."""
    net = C.load_onnx(onnx_path)
    m = C.Calibrated(model, T).eval()
    worst = 0.0
    with torch.no_grad():
        for s in samples:
            x = pre(C.read_image(s))
            a = m(torch.from_numpy(x)).numpy()
            b = net.session.run(None, {net.input: x})[0]
            worst = max(worst, C.prob_gap(a, b))
    if not samples or not worst <= 1e-4:
        raise SystemExit(f"ONNX parity failed: max abs diff {worst} on {len(samples)} crops")
    return worst


if __name__ == "__main__":
    main()
