"""Compare ONNX models on the REAL VAL split only (task 5: choose on val, never on test).

    training/.venv/Scripts/python training/eval/val_compare.py --task phone --name p1 --model data/runs/p1/phone_classifier.onnx
    training/.venv/Scripts/python training/eval/val_compare.py --task restraint --name r3_hardneg \
        --model data/runs/r3_hardneg/restraint_classifier.onnx [--synth data/synth/restraint/r1 ...]

Every model is scored by the same code on the same crops, so rows are comparable even when the
trainers' own selection scores were computed on an older, smaller val split. The test split is
never loaded into the scorer: ``val_samples`` returns only ``real["val"]``.

Writes training/eval/reports/val_<task>_<name>.json (aggregate numbers only, no per-crop paths).
The metric functions below are numpy-only so the backend test suite can test them without torch.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import balanced_accuracy, confusion, ece, false_secure  # noqa: E402

R_UNSAFE, R_SECURE = [0, 1], [2, 3]
R_CLASSES = ("OPEN", "PARTIAL", "CLOSED", "LOCKED", "NOT_VISIBLE")
PHONE_THRESHOLD = 0.9  # the shipped operating threshold; reported, never tuned here


def is_wrist_style(crop_method: str | None) -> bool:
    """Same rule as train_phone.py: crops cut like the runtime wrist crops."""
    return bool(crop_method) and ("wrist" in crop_method or "0.45*person" in crop_method)


def phone_val_block(y: np.ndarray, p1: np.ndarray, wrist: np.ndarray, thr: float = PHONE_THRESHOLD) -> dict:
    """y: 0/1 labels, p1: P(phone), wrist: bool mask of wrist-style crops."""
    y, p1, wrist = np.asarray(y, int), np.asarray(p1, float), np.asarray(wrist, bool)

    def bal(m):
        return balanced_accuracy(confusion(y[m], (p1[m] >= 0.5).astype(int), 2)) if m.any() else None

    pred = p1 >= thr
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    allm = np.ones(len(y), bool)
    b_all, b_w = bal(allm), bal(wrist)
    return {
        "n": int(len(y)), "n_positive": int(y.sum()), "n_wrist_style": int(wrist.sum()),
        "n_wrist_style_positive": int((y[wrist] == 1).sum()),
        "bal_acc@0.5": b_all, "wrist_bal_acc@0.5": b_w,
        "sel_score": 0.5 * (b_all or 0) + 0.5 * (b_w if b_w is not None else (b_all or 0)),
        "threshold": thr, "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
        "ece": ece(y, np.stack([1 - p1, p1], 1))[0] if len(y) else None,
    }


def restraint_val_block(y: np.ndarray, p: np.ndarray, thr: float = 0.9) -> dict:
    """y: class indices (R_CLASSES order), p: (N, 5) probabilities."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    if len(y) == 0:
        return {"n": 0}
    cm = confusion(y, p.argmax(1), len(R_CLASSES))
    unsafe = np.isin(y, R_UNSAFE)
    hazard = p[:, R_UNSAFE].sum(1) >= 0.5
    sec = np.isin(y, R_SECURE)
    return {
        "n": int(len(y)), "class_support": {c: int((y == i).sum()) for i, c in enumerate(R_CLASSES)},
        "acc": float((p.argmax(1) == y).mean()), "bal_acc_present_classes": balanced_accuracy(cm),
        "confusion": cm.tolist(), "ece": ece(y, p)[0],
        "false_secure@0.9": false_secure(y, p, R_UNSAFE, R_SECURE, thr),
        "false_secure@0.5": false_secure(y, p, R_UNSAFE, R_SECURE, 0.5),
        "unsafe_called_hazard": int((unsafe & hazard).sum()), "n_unsafe": int(unsafe.sum()),
        "secure_called_hazard": int((sec & hazard).sum()), "n_secure": int(sec.sum()),
        "closed_recall": float((p[y == 2].argmax(1) == 2).mean()) if (y == 2).any() else None,
        "not_visible_called_secure": int(np.isin(p[y == 4].argmax(1), R_SECURE).sum()) if (y == 4).any() else 0,
    }


def mixed_score(real_val_acc: float | None, synth_val_bal_acc: float | None) -> float:
    """The restraint trainer's 'mixed' selection rule (real val has < 10 OPEN/PARTIAL crops)."""
    return 0.5 * (real_val_acc or 0.0) + 0.5 * (synth_val_bal_acc or 0.0)


def val_samples(real: dict) -> list:
    """Only the val split. Never returns test crops."""
    return list(real["val"])


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("phone", "restraint"), required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--synth", type=Path, nargs="*",
                    default=[Path("data/synth/restraint/r1"), Path("data/synth/restraint/r2"), Path("data/synth/restraint/r3")])
    ap.add_argument("--n-synth-val", type=int, default=1500)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
    import common as C  # torch is only needed from here on

    model = a.model if a.model.is_absolute() else C.REPO / a.model
    val = val_samples(C.load_real(a.task))
    y = np.array([s.y for s in val], int)
    rep = {"task": a.task, "name": a.name, "split": "real val only", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "model_sha256": C.sha256_file(model)}
    if a.task == "phone":
        from eval_phone import onnx_p

        rep["real_val"] = phone_val_block(y, onnx_p(model, val), np.array([is_wrist_style(s.crop) for s in val]))
    else:
        from eval_restraint import choose_threshold, onnx_probs

        p = onnx_probs(model, val)
        thr, why = choose_threshold(y, p)
        rep["real_val"] = restraint_val_block(y, p)
        rep["val_threshold"], rep["val_threshold_rule"] = thr, why
        _, syn_va = C.load_synth([d if d.is_absolute() else C.REPO / d for d in a.synth])
        syn = syn_va[: a.n_synth_val]
        ys = np.array([s.y for s in syn], int)
        ps = onnx_probs(model, syn)
        rep["synth_val"] = restraint_val_block(ys, ps) | {"dirs": [str(d) for d in a.synth]}
        rep["mixed_score"] = mixed_score(rep["real_val"]["acc"], rep["synth_val"]["bal_acc_present_classes"])
    out = C.REPO / "training" / "eval" / "reports" / f"val_{a.task}_{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    main()
