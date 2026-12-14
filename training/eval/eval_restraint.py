"""Evaluate a restraint ONNX model on the REAL test split only (never synthetic).

    training/.venv/Scripts/python training/eval/eval_restraint.py --model data/runs/r1/restraint_classifier.onnx --name r1
    ... --model models/restraint_classifier.onnx --name final --write-gate

Runs the exported ONNX through onnxruntime with the backend's own preprocessing (what the app runs).
Reports, overall AND separately per label_source (human / ai_assisted / open_images_bbox):
per-class precision/recall, confusion matrix, ECE + reliability table, and the safety metric
"false secure rate" = fraction of truly OPEN/PARTIAL crops the backend would certify
(top-1 CLOSED/LOCKED, secure prob >= threshold, hazard < 0.5). The threshold is chosen on the
REAL VAL split (smallest threshold with zero false-secure on val, floor 0.9, default 0.95 when val
has no OPEN/PARTIAL crops) — never on test.

--write-gate records the HUMAN-label counts for this exact file (sha256) in training/eval/gate.json;
the backend re-checks the gate criteria from those counts (backend/app/vision/restraint.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
import common as C  # noqa: E402

from eval.metrics import balanced_accuracy, confusion, ece, false_secure, per_class  # noqa: E402

GATE = C.REPO / "training" / "eval" / "gate.json"
REPORTS = C.REPO / "training" / "eval" / "reports"
SOURCES = ("human", "ai_assisted", "open_images_bbox")


def onnx_probs(model: Path, samples: list[C.Sample]) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    out = [sess.run(None, {"input": C.preprocess_restraint_crop(cv2.imread(s.path))})[0][0] for s in samples]
    return np.array(out, np.float64).reshape(len(samples), -1) if out else np.zeros((0, len(C.R_CLASSES)))


def choose_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, str]:
    if not np.isin(y, C.R_UNSAFE).any():
        return 0.95, "default 0.95 (real val has no OPEN/PARTIAL crops to choose on)"
    for t in np.round(np.arange(0.90, 0.9999, 0.005), 4):
        if false_secure(y, p, C.R_UNSAFE, C.R_SECURE, float(t))["false_secure"] == 0:
            return float(t), "smallest threshold >= 0.90 with zero false-secure on real val"
    return 0.9999, "no threshold < 0.9999 had zero false-secure on real val"


def block(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    k = len(C.R_CLASSES)
    if len(y) == 0:
        return {"n": 0}
    cm = confusion(y, p.argmax(1), k)
    e, table = ece(y, p)
    return {
        "n": int(len(y)),
        "class_support": {c: int((y == i).sum()) for i, c in enumerate(C.R_CLASSES)},
        "acc": float((p.argmax(1) == y).mean()),
        "bal_acc_present_classes": balanced_accuracy(cm),
        "per_class": per_class(cm, C.R_CLASSES),
        "confusion": {"rows_true_cols_pred": list(C.R_CLASSES), "matrix": cm.tolist()},
        "ece": e,
        "reliability": table,
        "false_secure": false_secure(y, p, C.R_UNSAFE, C.R_SECURE, thr),
        "false_secure@0.5": false_secure(y, p, C.R_UNSAFE, C.R_SECURE, 0.5),
        "false_secure_note": (f"only {int(np.isin(y, C.R_UNSAFE).sum())} OPEN/PARTIAL crops: the false-secure rate "
                              "is not statistically meaningful (0.5 % needs >= 200; real data has no PARTIAL at all)"
                              if np.isin(y, C.R_UNSAFE).sum() < 200 else None),
        # how often a truly secure crop would be called OPEN/PARTIAL (spurious HOLD; availability, not safety)
        "secure_called_hazard": (float((p[np.isin(y, C.R_SECURE)][:, C.R_UNSAFE].sum(1) >= 0.5).mean())
                                 if np.isin(y, C.R_SECURE).any() else None),
        "not_visible_called_secure": (float(np.isin(p[y == 4].argmax(1), C.R_SECURE).mean()) if (y == 4).any() else None),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--write-gate", action="store_true")
    a = ap.parse_args()
    model = a.model if a.model.is_absolute() else C.REPO / a.model
    real = C.load_real("restraint")
    yv = np.array([s.y for s in real["val"]], int)
    pv = onnx_probs(model, real["val"])
    thr, why = choose_threshold(yv, pv)
    test = real["test"]
    y = np.array([s.y for s in test], int)
    p = onnx_probs(model, test)
    srcs = np.array([s.label_source for s in test])
    origs = np.array([C.origin(s.path) for s in test])
    report = {
        "task": "restraint", "name": a.name, "round": a.round, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": str(model.relative_to(C.REPO)) if model.is_relative_to(C.REPO) else str(model),
        "model_sha256": C.sha256_file(model),
        "split": "real test (group-held-out; never synthetic)",
        "threshold": thr, "threshold_rule": why,
        "real_val": block(yv, pv, thr),
        "overall": block(y, p, thr),
        "by_label_source": {s: block(y[srcs == s], p[srcs == s], thr) for s in SOURCES if (srcs == s).any()},
        # clip crops are consecutive frames (correlated): also report per clip / per source folder
        "by_origin": {o: block(y[origs == o], p[origs == o], thr) for o in sorted(set(origs))},
    }
    n_h = int((srcs == "human").sum())
    report["label_warning"] = (
        None if n_h == len(test) else
        f"{len(test) - n_h} of {len(test)} test labels are NOT human-verified "
        f"({', '.join(sorted(set(srcs) - {'human'}))}); metrics on them are indicative only."
    )
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"restraint_{a.name}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    ov = report["overall"]
    C.append_history({
        "kind": "eval", "task": "restraint", "name": a.name, "round": a.round, "time": report["time"],
        "model_sha256": report["model_sha256"], "threshold": thr,
        "real_val_n": report["real_val"].get("n", 0), "real_val_bal_acc": report["real_val"].get("bal_acc_present_classes"),
        "real_val_acc": report["real_val"].get("acc"),
        "test_n": ov.get("n", 0), "test_acc": ov.get("acc"), "test_bal_acc": ov.get("bal_acc_present_classes"),
        "test_ece": ov.get("ece"), "test_false_secure": ov.get("false_secure"),
        "test_n_human": n_h, "test_label_sources": {s: int((srcs == s).sum()) for s in set(srcs)},
    })
    if a.write_gate:
        write_gate("restraint_classifier.onnx", gate_entry(report, y, p, srcs, thr))
    print(json.dumps({k: report[k] for k in ("name", "threshold", "threshold_rule", "label_warning")}, indent=1))
    print(json.dumps({k: ov.get(k) for k in ("n", "class_support", "acc", "bal_acc_present_classes", "ece", "false_secure",
                                              "secure_called_hazard", "not_visible_called_secure")}, indent=1))


def gate_entry(report: dict, y, p, srcs, thr: float) -> dict:
    h = srcs == "human"
    fs = false_secure(y[h], p[h], C.R_UNSAFE, C.R_SECURE, thr) if h.any() else {"n_unsafe": 0, "false_secure": 0}
    from app.vision.restraint import GATE_MAX_FALSE_SECURE, GATE_MIN_HUMAN_TEST, GATE_MIN_HUMAN_UNSAFE

    n_test, n_unsafe, n_fs = int(h.sum()), int(fs["n_unsafe"]), int(fs["false_secure"])
    passed = n_test >= GATE_MIN_HUMAN_TEST and n_unsafe >= GATE_MIN_HUMAN_UNSAFE and n_fs / max(n_unsafe, 1) <= GATE_MAX_FALSE_SECURE
    return {
        "model_sha256": report["model_sha256"], "threshold": thr, "threshold_rule": report["threshold_rule"],
        "n_human_test": n_test, "n_human_unsafe": n_unsafe, "false_secure_human": n_fs,
        "n_ai_assisted_test": int((srcs == "ai_assisted").sum()),
        "criteria": f">= {GATE_MIN_HUMAN_TEST} human test crops, >= {GATE_MIN_HUMAN_UNSAFE} human OPEN/PARTIAL, "
                    f"false-secure <= {GATE_MAX_FALSE_SECURE:.1%}",
        "passed": bool(passed),
        "note": "The backend re-computes 'passed' from the counts; this flag is informational.",
        "evaluated": report["time"],
    }


def write_gate(filename: str, entry: dict) -> None:
    data = json.loads(GATE.read_text(encoding="utf-8")) if GATE.is_file() else {"schema": 1, "models": {}}
    data["models"][filename] = entry
    data["description"] = ("Safety-gate evidence written by training/eval/eval_*.py --write-gate. A model may certify "
                           "(restraint CLOSED/LOCKED, or uncapped phone evidence) only if the backend's re-check of "
                           "these HUMAN-label counts passes for the exact file sha256.")
    GATE.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
