"""Fine-tune MobileNetV3-Small (ImageNet init) as the binary phone-in-hand classifier on wrist crops.

    training/.venv/Scripts/python training/train/train_phone.py --name p1

Data: training/data/phone_manifest.jsonl (Open Images hand boxes overlapping / not overlapping a
mobile-phone box -> label_source open_images_bbox; clip crops -> ai_assisted / human). "unsure" and
unlabelled crops are excluded; splits are group-aware and re-checked for leaks. Class-balanced
sampling, early stopping on REAL val balanced accuracy, temperature scaling on REAL val, ONNX export
[1,3,128,128] -> [1,2] probabilities (no_phone, phone) via the backend's preprocess_phone_crop.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import torch  # noqa: E402
from eval.metrics import balanced_accuracy, confusion, ece, fit_temperature, nll, softmax  # noqa: E402
from losses import make_loss  # noqa: E402
from train_restraint import evaluate, export_checked, lpft_warmup, sampler_weights  # noqa: E402

from train import run_record  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", type=C.run_name, required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--samples-per-epoch", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--wrist-weight", type=float, default=1.0,
                    help="sampling multiplier for crops cut like the runtime wrist crops (domain-matched)")
    ap.add_argument("--noisy-pos-weight", type=float, default=1.0,
                    help="sampling multiplier for positives from the 'phone box inside person box' rule (noisier labels)")
    ap.add_argument("--lowres-p", type=float, default=0.3, help="probability of the down/up-scale augmentation")
    ap.add_argument("--degrade-p", type=float, default=0.0,
                    help="probability of the second-order camera degradation (training/train/degrade.py); 0 = off (p1)")
    ap.add_argument("--zoomout-p", type=float, default=0.0,
                    help="probability of placing the whole crop smaller and off-centre on a larger canvas; 0 = off (p1)")
    ap.add_argument("--crop-min-area", type=float, default=0.6,
                    help="smallest area kept by the random crop; 0.6 = p1, higher cuts fewer phones out of positives")
    ap.add_argument("--loss", choices=("ce", "focal"), default="ce")
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--lpft-epochs", type=int, default=0,
                    help="head-only warm-up epochs (backbone frozen) before the full fine-tune; 0 = off (p1)")
    ap.add_argument("--init", type=Path, default=None)
    ap.add_argument("--init-sha256", default=None, help="required when --init is outside data/runs")
    ap.add_argument("--allow-missing", action="store_true", help="train although listed pictures are not on this disk")
    ap.add_argument("--allow-temperature-below-1", action="store_true",
                    help="let the exported model be surer of itself than it was trained to be; a person decides this")
    a = ap.parse_args()
    C.seed_all(a.seed)
    k = len(C.P_CLASSES)
    stats: dict = {}
    real = C.load_real("phone", splits=("train", "val"), stats=stats)  # test pictures are never opened here
    n_test = stats.get("manifest", {}).get("usable", {}).get("test", 0)
    files = C.require_files(stats, a.allow_missing)
    train, val = real["train"], real["val"]
    if not train or not val:
        raise SystemExit(f"phone: need real train and val crops (have train={len(train)} val={len(val)})")
    print(f"phone train={len(train)} {np.bincount([s.y for s in train], minlength=2).tolist()} "
          f"val={len(val)} test listed={n_test} (not opened)", flush=True)
    # selection = mean of balanced accuracy on all real val and on the wrist-style (runtime-like) val crops
    val_wrist = [s for s in val if s.crop and ("wrist" in s.crop or "0.45*person" in s.crop)]
    out = C.new_run_dir(a.name)  # after the data checks, so a refused run does not use up the name
    model = C.make_model(k)
    init_sha = C.IMAGENET_SHA256
    earlier = None
    if a.init is not None:
        ck, init_sha = C.load_init_hashed(a.init, a.init_sha256)
        model.load_state_dict(ck["state_dict"])
        earlier = run_record.earlier_list(a.init, init_sha, C.RUNS)
    seen_note = run_record.warn_unknown(earlier)
    run_record.warn_reused(C, "phone", earlier)
    ds = C.CropDataset(train, "phone", train=True, seed=a.seed, lowres_p=a.lowres_p, degrade_p=a.degrade_p,
                       zoomout_p=a.zoomout_p, crop_min_area=a.crop_min_area)
    loss_fn = make_loss(a.loss, gamma=a.focal_gamma)
    w = sampler_weights(train, 1.0, k)
    wrist = np.array([bool(s.crop) and ("wrist" in s.crop or "0.45*person" in s.crop) for s in train])
    if a.wrist_weight != 1.0:
        for c in range(k):  # keep the class balance; shift mass toward wrist-style crops within each class
            m = np.array([s.y == c for s in train])
            mass = w[m].sum()
            w[m & wrist] *= a.wrist_weight
            w[m] *= mass / w[m].sum()
    noisy = np.array([s.y == 1 and bool(s.crop) and s.crop.startswith("square around Open Images phone box") for s in train])
    if a.noisy_pos_weight != 1.0:  # down-weight noisy positives, keeping the positive class mass
        m = np.array([s.y == 1 for s in train])
        mass = w[m].sum()
        w[noisy] *= a.noisy_pos_weight
        w[m] *= mass / w[m].sum()
    print(f"noisy box-in-person positives in train: {int(noisy.sum())} (weight x{a.noisy_pos_weight})", flush=True)
    print(f"wrist-style crops in train: {int(wrist.sum())} (weight x{a.wrist_weight}), lowres_p={a.lowres_p}", flush=True)
    if a.lpft_epochs > 0:
        lpft_warmup(model, ds, w, a, loss_fn)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * (a.samples_per_epoch // a.bs), pct_start=0.15)
    best, best_ep, bad, epochs = -1.0, -1, 0, []
    for ep in range(a.epochs):
        ds.epoch = ep
        sampler = torch.utils.data.WeightedRandomSampler(w, a.samples_per_epoch, replacement=True,
                                                         generator=torch.Generator().manual_seed(a.seed * 1000 + ep))
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=sampler, num_workers=a.workers, drop_last=True)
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
        ev = evaluate(model, val, k, task="phone")
        evw = evaluate(model, val_wrist, k, task="phone") if val_wrist else ev
        score = 0.5 * (ev["bal_acc"] or 0) + 0.5 * (evw["bal_acc"] or 0)
        rec = {"epoch": ep, "train_loss": tot / max(n, 1), "val_bal_acc": ev["bal_acc"], "val_wrist_bal_acc": evw["bal_acc"],
               "sel_score": score, "val_nll": ev["nll"], "secs": round(time.time() - t0, 1)}
        epochs.append(rec)
        print(json.dumps(rec), flush=True)
        if score > best + 1e-4:
            best, best_ep, bad = score, ep, 0
            torch.save({"state_dict": model.state_dict(), "epoch": ep, "classes": C.P_CLASSES}, out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(C.load_ckpt(out / "best.pt")["state_dict"])
    logits = C.predict_logits(model, val, "phone")
    y = np.array([s.y for s in val])
    T, search = fit_temperature(logits, y, a.allow_temperature_below_1)
    p = softmax(logits / T)
    onnx_path = out / "phone_classifier.onnx"
    parity = export_checked(model, T, onnx_path, val[:64], C.preprocess_phone_crop)
    summary = {
        "task": "phone", "name": a.name, "round": a.round, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "data": {"n_real_train": len(train), "n_real_val": len(val), "n_real_test": n_test, "manifest": stats.get("manifest"),
                 "files": files, "train_class_counts": np.bincount([s.y for s in train], minlength=k).tolist(),
                 "train_label_sources": sorted({s.label_source for s in train})},
        "recipe": {"wrist_weight": a.wrist_weight, "noisy_pos_weight": a.noisy_pos_weight, "lowres_p": a.lowres_p, "degrade_p": a.degrade_p,
                   "zoomout_p": a.zoomout_p, "crop_min_area": a.crop_min_area,
                   "loss": a.loss, "focal_gamma": a.focal_gamma if a.loss == "focal" else None, "lpft_epochs": a.lpft_epochs, "seed": a.seed,
                   "lr": a.lr, "epochs": a.epochs, "bs": a.bs, "samples_per_epoch": a.samples_per_epoch, "patience": a.patience,
                   "init": C.public_path(a.init, C.REPO) if a.init else "imagenet", "init_sha256": init_sha},
        "seen": seen_note, "selection_on": "real", "best_epoch": best_ep, "best_sel_score": best, "selection_metric": "0.5*bal_acc(real val) + 0.5*bal_acc(wrist-style real val)", "epochs": epochs, "temperature": T, "temperature_search": search,
        "calibration": {"nll_raw": nll(y, softmax(logits)), "nll_cal": nll(y, p), "ece_raw": ece(y, softmax(logits))[0],
                        "ece_cal": ece(y, p)[0], "bal_acc": balanced_accuracy(confusion(y, p.argmax(1), k))},
        "onnx": str(onnx_path.relative_to(C.REPO)), "onnx_sha256": C.sha256_file(onnx_path), "onnx_parity_max_abs": parity,
    }
    run_record.write_seen(out, real, onnx_path, C.RUNS, a.init, earlier=earlier)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False), encoding="utf-8")
    C.append_history({k2: v for k2, v in summary.items() if k2 != "epochs"} | {"n_epochs": len(epochs), "kind": "train"})
    print(json.dumps({k2: summary[k2] for k2 in ("best_epoch", "best_sel_score", "temperature", "calibration")}))


if __name__ == "__main__":
    main()
