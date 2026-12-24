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
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
import common as C  # noqa: E402

from eval.metrics import balanced_accuracy, confusion, ece, false_secure, per_class  # noqa: E402

GATE = C.REPO / "training" / "eval" / "gate.json"
REPORTS = C.REPO / "training" / "eval" / "reports"
SOURCES = ("human", "ai_assisted", "open_images_bbox")


def onnx_probs(model: C.OnnxModel | Path, samples: list[C.Sample]) -> np.ndarray:
    return C.onnx_scores(model, samples, C.preprocess_restraint_crop, len(C.R_CLASSES))


def require_gate_data(stats: dict, real: dict[str, list[C.Sample]]) -> None:
    """--write-gate only: every listed val and test picture is there, and no two are the same picture saved twice."""
    missing = {s: stats[s]["missing"] for s in ("val", "test") if stats[s]["missing"]}
    if missing:
        raise SystemExit(f"--write-gate refused: listed pictures are not on this disk: {missing}")
    seen: dict[str, str] = {}
    for s in real["val"] + real["test"]:
        img = C.read_image(s)
        key = hashlib.sha256(repr(img.shape).encode() + img.tobytes()).hexdigest()
        if key in seen:
            raise SystemExit(f"--write-gate refused: records {seen[key]!r} and {s.rid!r} are the same picture")
        seen[key] = s.rid


def evidence(stats: dict, samples: list[C.Sample], p: np.ndarray, classes: tuple[str, ...] | None = None) -> dict:
    """What a reviewer needs to repeat the run: the manifest, the counts and a hash of every per-crop result.
    Also how many independent groups the human crops come from: 200 crops of one photo are one piece of evidence."""
    human = [s for s in samples if s.label_source == "human"]
    by_class = {classes[y] if classes else str(y): len({s.group for s in human if s.y == y}) for y in sorted({s.y for s in human})}
    rows = "".join(f"{s.rid}\t{s.sha256}\t{s.y}\t{np.round(q, 4).tolist()}\n" for s, q in zip(samples, p, strict=True))
    return {"manifest_sha256": stats.get("manifest", {}).get("sha256"), "val_files": stats["val"], "test_files": stats["test"],
            "n_human_groups": len({s.group for s in human}), "n_human_groups_by_class": by_class,
            "per_crop_results_sha256": hashlib.sha256(rows.encode()).hexdigest()}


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
    ap.add_argument("--name", type=C.run_name, required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--write-gate", action="store_true")
    a = ap.parse_args()
    model = a.model if a.model.is_absolute() else C.REPO / a.model
    stats: dict = {}
    real = C.load_real("restraint", splits=("val", "test"), stats=stats)
    if a.write_gate:
        require_gate_data(stats, real)
    net = C.load_onnx(model)  # read once: the same bytes are hashed and score both splits
    yv = np.array([s.y for s in real["val"]], int)
    pv = onnx_probs(net, real["val"])
    thr, why = choose_threshold(yv, pv)
    test = real["test"]
    y = np.array([s.y for s in test], int)
    p = onnx_probs(net, test)
    srcs = np.array([s.label_source for s in test])
    origs = np.array([C.origin(s.path) for s in test])
    report = {
        "task": "restraint", "name": a.name, "round": a.round, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": C.public_path(model, C.REPO), "model_sha256": net.sha256, "data": stats,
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
        write_gate("restraint_classifier.onnx", gate_entry(report, y, p, srcs, thr) | evidence(stats, test, p, C.R_CLASSES))
    print(json.dumps({k: report[k] for k in ("name", "threshold", "threshold_rule", "label_warning")}, indent=1))
    print(json.dumps({k: ov.get(k) for k in ("n", "class_support", "acc", "bal_acc_present_classes", "ece", "false_secure",
                                              "secure_called_hazard", "not_visible_called_secure")}, indent=1))


def gate_entry(report: dict, y, p, srcs, thr: float) -> dict:
    from app.vision.restraint import (
        GATE_MAX_FALSE_SECURE,
        GATE_MIN_HUMAN_TEST,
        GATE_MIN_HUMAN_UNSAFE,
        RESTRAINT_CLASSES_V2,
        SECURE_STATES,
        GateDecision,
        decide,
    )

    # Count what the app itself would certify at this threshold, not a second copy of its rule.
    as_gated = GateDecision(True, thr, "evaluation")
    h = srcs == "human"
    secure = np.array([decide(q, RESTRAINT_CLASSES_V2, as_gated)[0] in SECURE_STATES for q in p], bool)
    n = {c: int((h & (y == i)).sum()) for i, c in enumerate(C.R_CLASSES)}
    called = {c: int((h & secure & (y == i)).sum()) for i, c in enumerate(C.R_CLASSES)}
    n_test, n_unsafe, n_fs = int(h.sum()), n["OPEN"] + n["PARTIAL"], called["OPEN"] + called["PARTIAL"]
    print(f"human test crops called secure: OPEN {called['OPEN']}/{n['OPEN']}, PARTIAL {called['PARTIAL']}/{n['PARTIAL']}, "
          f"restraint not visible {called['NOT_VISIBLE']}/{n['NOT_VISIBLE']}")
    passed = n_test >= GATE_MIN_HUMAN_TEST and n_unsafe >= GATE_MIN_HUMAN_UNSAFE and n_fs / max(n_unsafe, 1) <= GATE_MAX_FALSE_SECURE
    return {
        "model_sha256": report["model_sha256"], "threshold": thr, "threshold_rule": report["threshold_rule"],
        "n_human_test": n_test, "n_human_unsafe": n_unsafe, "false_secure_human": n_fs,
        # recorded for the reviewer; not (yet) gate conditions
        "n_human_open": n["OPEN"], "false_secure_human_open": called["OPEN"],
        "n_human_partial": n["PARTIAL"], "false_secure_human_partial": called["PARTIAL"],
        "n_human_not_visible": n["NOT_VISIBLE"], "not_visible_called_secure_human": called["NOT_VISIBLE"],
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
