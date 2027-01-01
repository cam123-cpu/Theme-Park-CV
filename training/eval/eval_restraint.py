"""Evaluate a restraint ONNX model on REAL crops of one split (default val; test is for the final check only).

    training/.venv/Scripts/python training/eval/eval_restraint.py --model data/runs/r1/restraint_classifier.onnx --name r1
    ... --model models/restraint_classifier.onnx --name final --split test --write-gate

Runs the exported ONNX through onnxruntime with the backend's own preprocessing (what the app runs).
Reports, overall AND separately per label_source (human / ai_assisted / open_images_bbox):
per-class precision/recall, confusion matrix, ECE + reliability table, and the safety metric
"false secure rate" = fraction of truly OPEN/PARTIAL crops the backend would certify
(top-1 CLOSED/LOCKED, secure prob >= threshold, hazard < 0.5). The threshold is chosen on the
REAL VAL split (smallest threshold with zero false-secure on val, floor 0.9, default 0.95 when val
has no OPEN/PARTIAL crops) — never on test.

--write-gate (only with --split test) records the HUMAN-label counts for this exact file (sha256) in training/eval/gate.json;
the backend re-checks the gate criteria from those counts (backend/app/vision/restraint.py). After a passed gate it also prints
the line to pin in backend/app/vision/model_table.py: until a person puts it there, the app does not accept the entry.
The entry gets no threshold, which the app reads as not passed whatever the counts say, when no threshold worked on val,
when val has no OPEN/PARTIAL crop to try one on, when the model recognised none of the human-labelled closed bars, or when the test
has too few human-labelled halfway or covered bars or the model calls too many of either closed (``restraint.blind_spots``; the app
asks the same function again). The last line printed is PASSED or NOT PASSED.
A warning stands right before it when the human test pictures, or those of one class, all come from one filming day or photo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
import common as C  # noqa: E402
from train import data_checks as D  # noqa: E402
from train import run_record  # noqa: E402

from eval.metrics import balanced_accuracy, claimed_secure, confusion, ece, false_secure, per_class, tally  # noqa: E402

GATE = C.REPO / "training" / "eval" / "gate.json"
REPORTS = C.REPO / "training" / "eval" / "reports"
SOURCES = ("human", "ai_assisted", "open_images_bbox")
NO_THRESHOLD = 0.9999  # what choose_threshold gives when none worked


def report_run_name(text: str) -> str:
    """A --name for a report. ``x_val`` would be the file of model ``x`` on val."""
    if C.run_name(text).casefold().endswith(("_val", "_test", "_synth")):
        raise ValueError(f"name must not end in _val, _test or _synth: {text!r}")
    return text


def keep_earlier_report(path: Path, report: dict) -> None:
    """Writing the same evaluation again is fine; another model, split or other data needs its own --name."""
    if not path.is_file():
        return
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
        same = all(old.get(k) == json.loads(json.dumps(report.get(k)))
                   for k in ("model_sha256", "data", "synth_labels_sha256", "split"))
    except (ValueError, AttributeError):
        same = False
    if not same:
        raise SystemExit(f"reports/{path.name} is about another model or other data: choose another --name")


def onnx_probs(model: C.OnnxModel | Path, samples: list[C.Sample]) -> np.ndarray:
    return C.onnx_scores(model, samples, C.preprocess_restraint_crop, len(C.R_CLASSES))


def absent(files: dict) -> int:
    """Pictures that are not on this disk, with the public ones that may be left out."""
    return files["missing"] + files.get("public_missing", 0)


def require_gate_data(stats: dict, real: dict[str, list[C.Sample]], task: str, model: Path, model_sha256: str) -> None:
    """--write-gate only: the model never saw the test pictures (run_record.require_honest_test), every listed picture is there, and no val or test picture is a second copy of another one or
    of a train picture (compared after decoding, because a picture saved again has another file hash). A public train picture
    may be gone by now: then it is compared through the list that the trainer made of its decoded pictures.
    A val or test picture that the app would answer without asking the model is refused too: it is evidence of nothing."""
    from app.vision.restraint import usable_crop  # the same rule for all three models

    missing = {s: stats[s]["missing"] for s in C.SPLITS if stats[s]["missing"]}
    if missing:
        raise SystemExit(f"--write-gate refused: listed pictures are not on this disk: {missing}")
    seen: dict[str, str] = {}
    pixels: dict[str, dict[str, str]] = {s: {} for s in C.SPLITS}
    n_train = len(real["train"])
    too_small: list[str] = []
    for i, s in enumerate(real["train"] + real["val"] + real["test"]):
        img = C.read_image(s)
        if i >= n_train and not usable_crop(img):
            too_small.append(f"{'val' if i < n_train + len(real['val']) else 'test'} crop {s.rid!r}")
        key = D.pixels_sha256(img)
        if key in seen and i >= n_train:  # two copies inside train do not touch the evidence
            raise SystemExit(f"--write-gate refused: records {seen[key]!r} and {s.rid!r} are the same picture")
        seen[key] = s.rid
        pixels["train" if i < n_train else "val" if i < n_train + len(real["val"]) else "test"][key] = s.rid
    known = run_record.require_honest_test(task, model, model_sha256, real, C.RUNS)
    learned = known["pixels"]  # always there: without it the model is not known
    for split, of in (("val", ("train",)), ("test", ("train", "val"))):
        if again := pixels[split].keys() & {k for part in of for k in learned[part]}:
            raise SystemExit(f"--write-gate refused: {split} record {pixels[split][min(again)]!r} is the same picture as one this model was made with")
    if too_small:
        raise SystemExit(f"--write-gate refused: the app would not even look at {too_small[0]} (too small)")
    stats["seen_sha256"] = hashlib.sha256(json.dumps(known, sort_keys=True).encode()).hexdigest()


def evidence(stats: dict, samples: list[C.Sample], p: np.ndarray, classes: tuple[str, ...]) -> dict:
    """What a reviewer needs to repeat the run: the manifest, the counts and a hash of every per-crop result.
    Also how many independent groups the human crops come from: 200 crops of one photo are one piece of evidence."""
    human = [s for s in samples if s.label_source == "human"]
    by_class = {classes[y]: len({s.group for s in human if s.y == y}) for y in sorted({s.y for s in human})}
    rows = "".join(f"{s.rid}\t{s.sha256}\t{s.y}\t{np.round(q, 4).tolist()}\n" for s, q in zip(samples, p, strict=True))
    return {"manifest_sha256": stats.get("manifest", {}).get("sha256"), "seen_sha256": stats.get("seen_sha256"), "val_files": stats["val"], "test_files": stats["test"],
            "left_out": stats.get("manifest", {}).get("skipped_by_split"),  # records nobody scored, and why
            "n_human_groups": len({s.group for s in human}), "n_human_groups_by_class": by_class,
            "per_crop_results_sha256": hashlib.sha256(rows.encode()).hexdigest()}


def choose_threshold(y: np.ndarray, p: np.ndarray, missing: int = 0) -> tuple[float, str]:
    """``missing``: val pictures that are not on this disk. One of them could have asked for a higher limit, so then it is
    never below the default, as for the belt."""
    if not np.isin(y, C.R_UNSAFE).any():
        return 0.95, "default 0.95 (real val has no OPEN/PARTIAL crops to choose on)"
    for t in np.round(np.arange(0.95 if missing else 0.90, 0.9999, 0.005), 4):
        if false_secure(y, p, C.R_UNSAFE, C.R_SECURE, float(t))["false_secure"] == 0:
            return float(t), (f"at least 0.95, because {missing} val pictures are missing; zero false-secure on the other real val pictures"
                              if missing else "smallest threshold >= 0.90 with zero false-secure on real val")
    return NO_THRESHOLD, "no threshold < 0.9999 had zero false-secure on real val"


def block(y: np.ndarray, p: np.ndarray, thr: float, groups: np.ndarray | None = None) -> dict:
    """``groups``: the independent group of each crop. Not given: all count as one, which promises the least."""
    k = len(C.R_CLASSES)
    if len(y) == 0:
        return {"n": 0}
    groups = np.zeros(len(y), int) if groups is None else groups
    top, claimed = np.isin(p.argmax(1), C.R_SECURE), claimed_secure(p, C.R_UNSAFE, C.R_SECURE, thr)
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
        # OPEN and PARTIAL apart: many easy OPEN crops must not hide missed halfway bars
        "called_secure_by_class": {
            C.R_CLASSES[i]: {"called_secure": false_secure(y[y == i], p[y == i], C.R_UNSAFE, C.R_SECURE, thr)["false_secure"],
                             "n": int((y == i).sum())} for i in C.R_UNSAFE},
        "false_secure_note": (f"only {int(np.isin(y, C.R_UNSAFE).sum())} OPEN/PARTIAL crops: the false-secure rate "
                              "is not statistically meaningful (even 0 mistakes in 200 only shows a true rate below about "
                              "1.5 %; showing 0.5 % takes about 600 without a mistake)"
                              if np.isin(y, C.R_UNSAFE).sum() < 200 else None),
        # called closed or locked although it is open, half open or cannot be seen
        "danger": {C.R_CLASSES[i]: {"best_guess": tally(y == i, top, groups), "at_limit": tally(y == i, claimed, groups)}
                   for i in (*C.R_UNSAFE, C.R_CLASSES.index("NOT_VISIBLE"))},
        "accepted": {C.R_CLASSES[i]: tally(y == i, claimed, groups) for i in C.R_SECURE},
        # how often a truly secure crop would be called OPEN/PARTIAL (spurious HOLD; availability, not safety)
        "secure_called_hazard": (float((p[np.isin(y, C.R_SECURE)][:, C.R_UNSAFE].sum(1) >= 0.5).mean())
                                 if np.isin(y, C.R_SECURE).any() else None),
        "not_visible_called_secure": (float(np.isin(p[y == 4].argmax(1), C.R_SECURE).mean()) if (y == 4).any() else None),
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
    net = C.load_onnx(model, "restraint")  # read once: the same bytes are hashed and score both splits; before any picture is opened
    stats: dict = {}
    real = C.load_real("restraint", splits=C.SPLITS if a.write_gate else ("val", "test") if a.split == "test" else ("val",),
                       stats=stats)
    if a.write_gate:
        require_gate_data(stats, real, "restraint", model, net.sha256)
    yv = np.array([s.y for s in real["val"]], int)
    pv = onnx_probs(net, real["val"])
    thr, why = choose_threshold(yv, pv, absent(stats["val"]))
    test = real[a.split]
    y, p = (yv, pv) if a.split == "val" else (np.array([s.y for s in test], int), onnx_probs(net, test))
    srcs = np.array([s.label_source for s in test])
    origs = np.array([C.origin(s.path) for s in test])
    groups = np.array([str(s.group) for s in test], str)
    report = {
        "task": "restraint", "name": a.name, "round": a.round, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": C.public_path(model, C.REPO), "model_sha256": net.sha256, "data": stats,
        "split": "real test (group-held-out; never synthetic)" if a.split == "test" else
        "real val (it also chose the epoch and the threshold, so it flatters the model)",
        "threshold": thr, "threshold_rule": why, "threshold_works": thr < NO_THRESHOLD,
        "real_val": block(yv, pv, thr, np.array([str(s.group) for s in real["val"]], str)),
        "overall": block(y, p, thr, groups),
        "by_label_source": {s: block(y[srcs == s], p[srcs == s], thr, groups[srcs == s]) for s in SOURCES if (srcs == s).any()},
        # clip crops are consecutive frames (correlated): also report per clip / per source folder
        "by_origin": {o: block(y[origs == o], p[origs == o], thr, groups[origs == o]) for o in sorted(set(origs))},
    }
    n_h = int((srcs == "human").sum())
    report["label_warning"] = (
        None if n_h == len(test) else
        f"{len(test) - n_h} of {len(test)} {a.split} labels are NOT human-verified "
        f"({', '.join(sorted(set(srcs) - {'human'}))}); metrics on them are indicative only."
    )
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"restraint_{a.name}{'' if a.split == 'test' else '_val'}.json"
    keep_earlier_report(path, report)
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    ov = report["overall"]
    tested = {
        "test_n": ov.get("n", 0), "test_acc": ov.get("acc"), "test_bal_acc": ov.get("bal_acc_present_classes"),
        "test_ece": ov.get("ece"), "test_false_secure": ov.get("false_secure"),
        "test_n_human": n_h, "test_label_sources": {s: int((srcs == s).sum()) for s in set(srcs)},
    }
    C.append_history({
        "kind": "eval", "task": "restraint", "name": a.name, "round": a.round, "time": report["time"],
        "split": a.split, "manifest_sha256": stats.get("manifest", {}).get("sha256"),
        "model_sha256": report["model_sha256"], "threshold": thr,
        "real_val_n": report["real_val"].get("n", 0), "real_val_bal_acc": report["real_val"].get("bal_acc_present_classes"),
        "real_val_acc": report["real_val"].get("acc"),
    } | (tested if a.split == "test" else {}))
    print(json.dumps({k: report[k] for k in ("name", "threshold", "threshold_rule", "label_warning")}, indent=1))
    print(json.dumps({k: ov.get(k) for k in ("n", "class_support", "acc", "bal_acc_present_classes", "ece", "false_secure",
                                              "secure_called_hazard", "not_visible_called_secure")}, indent=1))
    if a.write_gate:
        entry = gate_entry(report, y, p, srcs, thr) | evidence(stats, test, p, C.R_CLASSES)
        write_gate("restraint_classifier.onnx", entry)
        say_verdict(entry, f"{entry['false_secure_human']} of {entry['n_human_unsafe']} human OPEN/PARTIAL crops called "
                           f"closed ({entry['false_secure_human_partial']} of {entry['n_human_partial']} halfway), "
                           f"{entry['not_visible_called_secure_human']} of {entry['n_human_not_visible']} covered bars called closed, {entry['n_human_test']} human test crops")


def few_days(entry: dict) -> list[str]:
    """Only a warning, it changes no limit: hundreds of pictures of one filming day are nearly copies of each other, so the
    counts look like far more evidence than they are."""
    n = entry["n_human_groups"]
    if n == 0:
        return ["WARNING: no test picture has a label that a person checked, so nothing was measured that counts"]
    if n == 1:
        return [f"WARNING: all {entry['n_human_test']} human test pictures come from 1 filming day (or one photo). "
                "This says nothing about another day, other light or other riders. Film at least one more test day before anyone relies on it"]
    return [f"WARNING: all human test pictures of {c} come from 1 filming day (or one photo)"
            for c, k in entry["n_human_groups_by_class"].items() if k == 1]


def say_verdict(entry: dict, measured: str) -> None:
    """The end of every --write-gate run. The last line is the verdict and nothing else."""
    for why in entry["refused_because"]:
        print(f"REFUSED, the entry gets no threshold: {why}")
    print(f"gate entry written: {measured} (needed: {entry['criteria']})")
    if entry["passed"]:
        from app.vision.model_table import gate_entry_hash

        print("the app does not accept this entry yet. After the review, put this line into the entry of this model in LOCAL_MODELS "
              f"(backend/app/vision/model_table.py), beside the sha256 {entry['model_sha256']}:")
        print(f'        gate_entry_sha256="{gate_entry_hash(entry)}",')
    for line in few_days(entry):
        print(line)
    print("PASSED" if entry["passed"] else "NOT PASSED", flush=True)


def gate_entry(report: dict, y, p, srcs, thr: float) -> dict:
    from app.vision.restraint import (
        GATE_MAX_FALSE_SECURE,
        GATE_MIN_HUMAN_COVERED,
        GATE_MIN_HUMAN_PARTIAL,
        GATE_MIN_HUMAN_TEST,
        GATE_MIN_HUMAN_UNSAFE,
        RESTRAINT_CLASSES_V2,
        SECURE_STATES,
        GateDecision,
        blind_spots,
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
    n_closed, n_recognised = n["CLOSED"] + n["LOCKED"], called["CLOSED"] + called["LOCKED"]
    print(f"recognised {n_recognised} of {n_closed} closed bars (human-labelled closed or locked, at threshold {thr:g})")
    # Each of these alone leaves the threshold empty, so the app cannot pass the entry either.
    refused = [] if report["threshold_works"] else [report["threshold_rule"]]
    if not sum(report["real_val"].get("class_support", {}).get(c, 0) for c in ("OPEN", "PARTIAL")):
        refused.append("real val has no OPEN/PARTIAL crops, so no threshold was shown to work")
    if not n_recognised:
        refused.append(f"recognised 0 of {n_closed} closed bars: a model that never says closed makes no dangerous mistake")
    refused += blind_spots(n["PARTIAL"], called["PARTIAL"], n["NOT_VISIBLE"], called["NOT_VISIBLE"])
    passed = not refused and n_test >= GATE_MIN_HUMAN_TEST and n_unsafe >= GATE_MIN_HUMAN_UNSAFE and n_fs / max(n_unsafe, 1) <= GATE_MAX_FALSE_SECURE
    return {
        "model_sha256": report["model_sha256"], "threshold": None if refused else thr, "threshold_rule": report["threshold_rule"],
        "refused_because": refused,
        "n_human_closed": n_closed, "recognised_human_closed": n_recognised,
        "n_human_test": n_test, "n_human_unsafe": n_unsafe, "false_secure_human": n_fs,
        # halfway bars apart from open ones, and covered bars: gate conditions since task 16
        "n_human_open": n["OPEN"], "false_secure_human_open": called["OPEN"],
        "n_human_partial": n["PARTIAL"], "false_secure_human_partial": called["PARTIAL"],
        "n_human_not_visible": n["NOT_VISIBLE"], "not_visible_called_secure_human": called["NOT_VISIBLE"],
        "n_ai_assisted_test": int((srcs == "ai_assisted").sum()),
        "criteria": f">= {GATE_MIN_HUMAN_TEST} human test crops, >= {GATE_MIN_HUMAN_UNSAFE} human OPEN/PARTIAL, "
                    f">= {GATE_MIN_HUMAN_PARTIAL} of them PARTIAL, >= {GATE_MIN_HUMAN_COVERED} human covered bars, "
                    f"false-secure <= {GATE_MAX_FALSE_SECURE:.1%} (halfway and covered bars also each alone), at least 1 closed bar recognised",
        "passed": bool(passed),
        "note": "The backend re-computes 'passed' from the counts; this flag is informational.",
        "evaluated": report["time"],
    }


def read_gate() -> dict:
    """gate.json, or an empty one when there is none. --write-gate also calls this before it opens a test picture: a
    damaged file must not stop the run after the test day was scored."""
    try:
        data = json.loads(GATE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"schema": 1, "models": {}}
    except (OSError, ValueError, RecursionError):  # no details: they can hold a local path
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
        raise SystemExit(f"--write-gate refused: {GATE.name} is damaged or cannot be read, so no entry can be added. "
                         "Restore it from git and run this again")
    return data


LOCK_WAIT_S = 20.0


def write_gate(filename: str, entry: dict) -> None:
    """Replace one entry of gate.json. One writer at a time, and the file is swapped in whole, so neither a second
    evaluation nor a crash can lose or damage reviewed evidence."""
    lock, tmp = GATE.with_name(GATE.name + ".lock"), GATE.with_name(f"{GATE.name}.{os.getpid()}.tmp")
    deadline = time.monotonic() + LOCK_WAIT_S
    while True:
        try:
            lock.open("x").close()
            break
        except (FileExistsError, PermissionError):  # Windows: PermissionError while the other writer removes it
            if time.monotonic() > deadline:
                raise SystemExit(f"{lock.name} exists: another evaluation is writing gate.json. If none is running, "
                                 "delete that file and run this again") from None
            time.sleep(0.05)
    try:
        _write_gate(filename, entry, tmp)
    finally:
        tmp.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)


def _write_gate(filename: str, entry: dict, tmp: Path) -> None:
    data = read_gate()
    data["models"][filename] = entry
    data["description"] = ("Safety-gate evidence written by training/eval/eval_*.py --write-gate. A model may certify "
                           "(restraint CLOSED/LOCKED, or uncapped phone evidence) only if the backend's re-check of "
                           "these HUMAN-label counts passes for the exact file sha256.")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, GATE)


if __name__ == "__main__":
    main()
