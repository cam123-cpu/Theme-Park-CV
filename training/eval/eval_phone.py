"""Evaluate the phone-in-hand ONNX model on REAL crops of one split (default val; test is for the final check only).

    training/.venv/Scripts/python training/eval/eval_phone.py --model data/runs/p1/phone_classifier.onnx --name p1
    ... --model models/phone_classifier.onnx --name final --split test --write-gate

Overall and per label_source: precision / recall / confusion at the operating threshold, ECE +
reliability. The threshold is chosen on REAL VAL (smallest t >= 0.5 with phone precision >= 0.95,
else 0.9). The app may use another limit for the same model (``phone_gate`` decides: 0.9 for every model that is not in
model_table.py), so the missed phones are counted at both. With --write-gate it is the limit the app uses once the new entry is
reviewed and pinned (the run prints the line for model_table.py).

--write-gate (only with --split test) records the HUMAN-label counts for this exact file in training/eval/gate.json. The
entry gets no threshold, which the app reads as not passed, when none worked on val. A model that finds fewer than half of the
phones does not pass either, but keeps its threshold, so that the app does not find fewer. Nor does one with a threshold above 0.9: the app
would find fewer phones with it than without a gate. The last line printed is PASSED or
NOT PASSED, after a warning when the human test pictures come from fewer than 2 filming days or photos.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
import common as C  # noqa: E402
from eval_restraint import (  # noqa: E402
    REPORTS,
    SOURCES,
    absent,
    evidence,
    keep_earlier_report,
    read_gate,
    report_run_name,
    require_gate_data,
    say_verdict,
    write_gate,
)

from app.vision.phone_classifier import (  # noqa: E402
    DEFAULT_THRESHOLD,
    GATE_MIN_HUMAN_POSITIVE,
    GATE_MIN_HUMAN_TEST,
    GATE_MIN_PRECISION,
    GATE_MIN_RECALL,
    PHONE_MODEL_FILE,
    PhoneGate,
    phone_gate,
)
from eval.metrics import confusion, ece, tally  # noqa: E402


def onnx_p(model: C.OnnxModel | Path, samples: list[C.Sample]) -> np.ndarray:
    return C.onnx_scores(model, samples, C.preprocess_phone_crop, len(C.P_CLASSES))[:, 1]


def block(y: np.ndarray, p1: np.ndarray, thr: float, groups: np.ndarray | None = None, app_thr: float | None = None) -> dict:
    """``groups``: the independent group of each crop. Not given: all count as one, which promises the least.
    ``app_thr``: also count the missed phones at the limit the app uses."""
    if len(y) == 0:
        return {"n": 0}
    groups = np.zeros(len(y), int) if groups is None else groups
    pred = (p1 >= thr).astype(int)
    cm = confusion(y, pred, 2)
    tp, fp, fn = int(cm[1, 1]), int(cm[0, 1]), int(cm[1, 0])
    probs = np.stack([1 - p1, p1], 1)
    e, table = ece(y, probs)
    return {"n": int(len(y)), "n_positive": int(y.sum()), "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            "confusion": {"rows_true_cols_pred": list(C.P_CLASSES), "matrix": cm.tolist()},
            "danger": {"phone": {"best_guess": tally(y == 1, p1 < 0.5, groups), "at_limit": tally(y == 1, p1 < thr, groups)}
                       | ({} if app_thr is None else {"at_app_limit": tally(y == 1, p1 < app_thr, groups)})},
            # the likelier of the two answers, without the threshold
            "top_answer": {"matrix": confusion(y, (p1 >= 0.5).astype(int), 2).tolist()}, "ece": e, "reliability": table}


def app_limit(sha256: str, entry: dict | None) -> PhoneGate:
    """What the app itself decides about these exact bytes: from today's gate.json, or from ``entry``, which this run is
    about to put there, once that is pinned too."""
    if entry is None:
        return phone_gate(Path(PHONE_MODEL_FILE), file_sha256=sha256)
    with tempfile.TemporaryDirectory() as d:
        gate = Path(d) / "gate.json"
        gate.write_text(json.dumps({"models": {PHONE_MODEL_FILE: entry}}), encoding="utf-8")
        return phone_gate(Path(PHONE_MODEL_FILE), gate, file_sha256=sha256, as_if_pinned=True)


def gate_entry(y: np.ndarray, p1: np.ndarray, srcs: np.ndarray, thr: float, why: str, works: bool, sha256: str, now: str) -> dict:
    h = srcs == "human"
    bh = block(y[h], p1[h], thr) if h.any() else {"n": 0, "n_positive": 0, "tp": 0, "fp": 0}
    refused = [] if works else [why]  # leaves the threshold empty, so the app cannot pass the entry either
    return {
        "model_sha256": sha256, "threshold": None if refused else thr, "threshold_rule": why,
        "refused_because": refused,
        "n_human_test": int(bh["n"]), "n_human_positive": int(bh["n_positive"]), "tp_human": int(bh["tp"]),
        "fp_human": int(bh["fp"]), "n_non_human_test": int((~h).sum()),
        "criteria": f">= {GATE_MIN_HUMAN_TEST} human test crops, >= {GATE_MIN_HUMAN_POSITIVE} human positives, "
                    f"phone precision >= {GATE_MIN_PRECISION * 100:.0f} %, at least {GATE_MIN_RECALL * 100:.0f} % of the phones found, "
                    f"limit <= {DEFAULT_THRESHOLD}",
        # Too few phones found does not empty the threshold: the app would then use 0.9 and might find even fewer.
        # The same for a limit above 0.9, with which the app would find fewer phones than without a gate.
        "passed": bool(not refused and thr <= DEFAULT_THRESHOLD and bh["n"] >= GATE_MIN_HUMAN_TEST and bh["n_positive"] >= GATE_MIN_HUMAN_POSITIVE
                       and bh["tp"] / max(bh["tp"] + bh["fp"], 1) >= GATE_MIN_PRECISION
                       and bh["tp"] / bh["n_positive"] >= GATE_MIN_RECALL),
        "note": "The backend re-computes 'passed' from the counts; this flag is informational.",
        "evaluated": now,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--name", type=report_run_name, required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--split", choices=("val", "test"), default="val", help="val never opens a test picture")
    ap.add_argument("--write-gate", action="store_true", help="needs --split test")
    a = ap.parse_args()
    if a.write_gate and a.split != "test":
        raise SystemExit("--write-gate needs --split test: val chose the threshold")
    if a.write_gate:
        read_gate()
    model = a.model if a.model.is_absolute() else C.REPO / a.model
    net = C.load_onnx(model, "phone")  # read once: the same bytes are hashed and score both splits; before any picture is opened
    stats: dict = {}
    real = C.load_real("phone", splits=C.SPLITS if a.write_gate else ("val", "test") if a.split == "test" else ("val",),
                       stats=stats)
    if a.write_gate:
        require_gate_data(stats, real, "phone", model, net.sha256)
    yv = np.array([s.y for s in real["val"]], int)
    pv = onnx_p(net, real["val"])
    works = False
    thr, why = 0.9, "no threshold reached 95 % precision on real val; using 0.9"
    for t in np.round(np.arange(0.5, 0.99, 0.01), 3):
        b = block(yv, pv, float(t))
        if b.get("precision") is not None and b["precision"] >= 0.95:
            works = True
            thr, why = float(t), "smallest threshold >= 0.5 with >= 95 % phone precision on real val"
            break
    if n := absent(stats["val"]):  # no floor here: a higher limit would only miss more phones
        why += f" ({n} val pictures are missing)"
    test = real[a.split]
    y, p1 = (yv, pv) if a.split == "val" else (np.array([s.y for s in test], int), onnx_p(net, test))
    srcs = np.array([s.label_source for s in test])
    origs = np.array([C.origin(s.path) for s in test])
    groups = np.array([str(s.group) for s in test], str)
    n_h = int((srcs == "human").sum())
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    entry = gate_entry(y, p1, srcs, thr, why, works, net.sha256, now) | evidence(stats, test, p1, C.P_CLASSES) if a.write_gate else None
    app = app_limit(net.sha256, entry)
    unreadable = "gate file unreadable"  # the rest of that reason can hold a local path, and reports are public
    app_reason = unreadable if app.reason.startswith(unreadable) else app.reason
    report = {
        "task": "phone", "name": a.name, "round": a.round, "time": now,
        "model": C.public_path(model, C.REPO), "model_sha256": net.sha256, "data": stats, "threshold": thr, "threshold_rule": why,
        "threshold_works": works, "app_threshold": app.threshold, "app_threshold_reason": app_reason, "split": "real test (group-held-out)" if a.split == "test" else
        "real val (it also chose the epoch and the threshold, so it flatters the model)",
        "real_val": block(yv, pv, thr, np.array([str(s.group) for s in real["val"]], str)), "overall": block(y, p1, thr, groups, app.threshold),
        "by_label_source": {s: block(y[srcs == s], p1[srcs == s], thr, groups[srcs == s], app.threshold) for s in SOURCES if (srcs == s).any()},
        # clip crops are consecutive frames (correlated): also report per clip / per source folder
        "by_origin": {o: block(y[origs == o], p1[origs == o], thr, groups[origs == o]) for o in sorted(set(origs))},
        "label_warning": None if n_h == len(test) else
        f"{len(test) - n_h} of {len(test)} {a.split} labels are NOT human-verified ({', '.join(sorted(set(srcs) - {'human'}))}).",
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"phone_{a.name}{'' if a.split == 'test' else '_val'}.json"
    keep_earlier_report(path, report)
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    ov = report["overall"]
    tested = {"test_n": ov.get("n"), "test_precision": ov.get("precision"), "test_recall": ov.get("recall"),
              "test_ece": ov.get("ece"), "test_n_human": n_h,
              "test_by_source": {s: {k: v.get(k) for k in ("n", "precision", "recall")} for s, v in report["by_label_source"].items()}}
    C.append_history({"kind": "eval", "task": "phone", "name": a.name, "round": a.round, "time": report["time"],
                      "split": a.split, "manifest_sha256": stats.get("manifest", {}).get("sha256"),
                      "model_sha256": report["model_sha256"], "threshold": thr,
                      "real_val_n": int(len(yv)), "real_val_precision": report["real_val"].get("precision"),
                      "real_val_recall": report["real_val"].get("recall")} | (tested if a.split == "test" else {}))
    print(json.dumps({k: report[k] for k in ("name", "threshold", "threshold_rule", "label_warning")}, indent=1))
    print(json.dumps({k: ov.get(k) for k in ("n", "n_positive", "precision", "recall", "ece")}, indent=1))
    for s, b in report["by_label_source"].items():
        print(s, json.dumps({k: b.get(k) for k in ("n", "n_positive", "precision", "recall")}))
    if ov.get("n_positive"):
        missed = ov["danger"]["phone"]
        print(f"phones missed: {missed['at_app_limit']['k']} of {ov['n_positive']} at the app's limit {app.threshold:g}, "
              f"{missed['at_limit']['k']} of {ov['n_positive']} at the model's own limit {thr:g}")
    if entry:
        write_gate("phone_classifier.onnx", entry)
        say_verdict(entry, f"{entry['tp_human']} of {entry['n_human_positive']} human phones found at the limit {thr:g}, {entry['fp_human']} false alarms, "
                           f"{entry['n_human_test']} human test crops")


if __name__ == "__main__":
    main()
