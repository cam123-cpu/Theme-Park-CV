"""Compare ONNX models on the REAL VAL split only (task 5: choose on val, never on test).

    training/.venv/Scripts/python training/eval/val_compare.py --task phone --name p1 --model data/runs/p1/phone_classifier.onnx
    training/.venv/Scripts/python training/eval/val_compare.py --task restraint --name r3_hardneg \
        --model data/runs/r3_hardneg/restraint_classifier.onnx [--synth data/synth/restraint/r1 ...]

Every model is scored by the same code on the same crops, so rows are comparable even when the
trainers' own selection scores were computed on an older, smaller val split. ``load_val`` asks for
the val split only, so no test picture is opened, and it stops when a listed val picture is missing
(a public one is left out and counted, as in the other scripts).

``--base <name>`` (restraint) compares with an earlier val report. A run that calls more OPEN or PARTIAL
crops secure than the base is "not eligible", whatever its score: the score hardly sees OPEN crops.

Writes training/eval/reports/val_<task>_<name>.json (aggregate numbers only, no per-crop paths).
The metric functions below are numpy-only so the backend test suite can test them without torch.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train.safe_io import public_path, run_name  # noqa: E402
from train.tasks import TASKS  # noqa: E402

from eval.metrics import balanced_accuracy, confusion, ece, false_secure  # noqa: E402

R_CLASSES, R_UNSAFE, R_SECURE = TASKS["restraint"].classes, TASKS["restraint"].unsafe, TASKS["restraint"].secure
PHONE_THRESHOLD = 0.9  # the shipped operating threshold; reported, never tuned here


def is_wrist_style(crop_method: str | None) -> bool:
    """Same rule as train_phone.py: crops cut like the runtime wrist crops."""
    return bool(crop_method) and ("wrist" in crop_method or "0.45*person" in crop_method)


def phone_val_block(y: np.ndarray, p1: np.ndarray, wrist: np.ndarray, thr: float = PHONE_THRESHOLD) -> dict:
    """y: 0/1 labels, p1: P(phone), wrist: bool mask of wrist-style crops."""
    y, p1, wrist = np.asarray(y, int), np.asarray(p1, float), np.asarray(wrist, bool)

    def bal(m):  # None without crops of both classes: "never says phone" is perfect when there is no phone
        return balanced_accuracy(confusion(y[m], (p1[m] >= 0.5).astype(int), 2)) if len(set(y[m])) == 2 else None

    pred = p1 >= thr
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    allm = np.ones(len(y), bool)
    b_all, b_w = bal(allm), bal(wrist)
    return {
        "n": int(len(y)), "n_positive": int(y.sum()), "n_wrist_style": int(wrist.sum()),
        "n_wrist_style_positive": int((y[wrist] == 1).sum()),
        "bal_acc@0.5": b_all, "wrist_bal_acc@0.5": b_w,
        "sel_score": None if b_all is None or b_w is None else 0.5 * b_all + 0.5 * b_w,
        "threshold": thr, "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
        "ece": ece(y, np.stack([1 - p1, p1], 1))[0] if len(y) else None,
    }


def restraint_val_block(y: np.ndarray, p: np.ndarray, thr: float = 0.9, groups: list | None = None) -> dict:
    """y: class indices (R_CLASSES order), p: (N, 5) probabilities, groups: photo / near-duplicate group per crop."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    if len(y) == 0:
        return {"n": 0}
    cm = confusion(y, p.argmax(1), len(R_CLASSES))
    unsafe = np.isin(y, R_UNSAFE)
    hazard = p[:, R_UNSAFE].sum(1) >= 0.5
    sec = np.isin(y, R_SECURE)
    top_secure, secure = np.isin(p.argmax(1), R_SECURE) & ~hazard, p[:, R_SECURE].sum(1)
    by_class = {}
    for i, c in enumerate(R_CLASSES):
        m = y == i
        by_class[c] = {"n": int(m.sum()), "called_secure@0.9": int((m & top_secure & (secure >= 0.9)).sum()),
                       "called_secure@0.5": int((m & top_secure & (secure >= 0.5)).sum()), "called_hazard": int((m & hazard).sum())}
        if groups is not None:
            by_class[c]["n_groups"] = len({g for g, hit in zip(groups, m, strict=True) if hit})
    return {
        "by_class": by_class,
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


def versus_base(rep: dict, base: dict) -> dict:
    """Eligible only if no more OPEN and no more PARTIAL crops are called secure than by the base run."""
    if rep["data"]["manifest"]["sha256"] != base.get("data", {}).get("manifest", {}).get("sha256"):
        raise SystemExit("the base report was made on different data; run val_compare.py for the base again")
    worse, no_data = [], []
    for part in ("real_val", "synth_val"):
        for c in ("OPEN", "PARTIAL"):
            new, old = rep[part]["by_class"][c], base[part]["by_class"][c]
            if new["n"] != old["n"]:
                raise SystemExit("the base report was made on different data; run val_compare.py for the base again")
            if not new["n"]:
                no_data.append(f"{part} {c}")
            worse += [f"{part} {c} {k}: {new[k]} of {new['n']}, base {old[k]}"
                      for k in ("called_secure@0.9", "called_secure@0.5") if new[k] > old[k]]
    return {"base": base["name"], "base_sha256": base["model_sha256"], "eligible": not worse, "worse_on": worse, "no_data": no_data}


def load_val(C, task: str) -> tuple[list, dict]:
    """The val crops and what they were read from. Only the val split is opened; a missing picture stops, because
    the missing ones could be exactly the open bars. Public ones that may be left out are counted in the report."""
    stats: dict = {}
    val = C.load_real(task, splits=("val",), stats=stats)["val"]
    n = stats["val"]
    if n["missing"]:
        raise SystemExit(f"{task}: {n['missing']} of {n['listed']} listed val pictures are missing on this disk; no score")
    if not val:
        raise SystemExit(f"{task}: no val pictures; no score")
    return val, stats


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("phone", "restraint"), required=True)
    ap.add_argument("--name", type=run_name, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--synth", type=Path, nargs="*",
                    default=[Path("data/synth/restraint/r1"), Path("data/synth/restraint/r2"), Path("data/synth/restraint/r3")])
    ap.add_argument("--base", type=run_name, help="restraint: name of the val report to compare with, e.g. r3_hardneg")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
    import common as C  # torch is only needed from here on

    model = a.model if a.model.is_absolute() else C.REPO / a.model
    reports = C.REPO / "training" / "eval" / "reports"
    if a.base and not (reports / f"val_{a.task}_{a.base}.json").is_file():
        raise SystemExit(f"--base: there is no report val_{a.task}_{a.base}.json")
    val, stats = load_val(C, a.task)
    net = C.load_onnx(model)  # read once: the hashed bytes are the scored bytes
    groups = [s.group for s in val]
    y = np.array([s.y for s in val], int)
    rep = {"task": a.task, "name": a.name, "split": "real val only", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "model_sha256": net.sha256,
           "data": stats, "label_sources": dict(Counter(s.label_source for s in val)), "n_groups": len(set(groups))}
    if a.task == "phone":
        from eval_phone import onnx_p

        rep["real_val"] = phone_val_block(y, onnx_p(net, val), np.array([is_wrist_style(s.crop) for s in val]))
    else:
        from eval_restraint import absent, choose_threshold, onnx_probs

        p = onnx_probs(net, val)
        thr, why = choose_threshold(y, p, absent(stats["val"]))
        rep["real_val"] = restraint_val_block(y, p, groups=groups)
        rep["val_threshold"], rep["val_threshold_rule"] = thr, why
        sets = [(d, C.load_synth([d if d.is_absolute() else C.REPO / d])[1]) for d in a.synth]
        syn = [s for _, crops in sets for s in crops]  # every val crop of every set
        ys = np.array([s.y for s in syn], int)
        ps = onnx_probs(net, syn)
        rep["synth_val"] = restraint_val_block(ys, ps) | {"sets": [{"dir": public_path(d, C.REPO), "n": len(crops)} for d, crops in sets]}
        rep["mixed_score"] = mixed_score(rep["real_val"]["acc"], rep["synth_val"]["bal_acc_present_classes"]) if syn else None
        rep["mixed_score_note"] = "hardly sees OPEN crops: read called_secure and versus_base first"
        base = json.loads((reports / f"val_{a.task}_{a.base}.json").read_text(encoding="utf-8")) if a.base else None
        rep["versus_base"] = versus_base(rep, base) if base else None
    text = json.dumps(rep, indent=1, allow_nan=False)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"val_{a.task}_{a.name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    if a.task == "restraint":
        for part in ("real_val", "synth_val"):
            for c, b in rep[part].get("by_class", {}).items():
                if c in ("OPEN", "PARTIAL", "NOT_VISIBLE"):
                    print(f"{part}: {c} called secure at 0.9 / 0.5: {b['called_secure@0.9']} / {b['called_secure@0.5']} of {b['n']}")
        print("eligible:", rep["versus_base"]["eligible"] if base else "not checked (no --base)")
    print(text)
    return rep


if __name__ == "__main__":
    main()
