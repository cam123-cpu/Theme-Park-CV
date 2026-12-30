"""Evaluate a belt ONNX model on REAL crops of one split (default val; test is for the final check only).

    training/.venv/Scripts/python training/eval/eval_belt.py --model data/runs/b1/belt_classifier.onnx --name b1
    ... --model models/belt_classifier.onnx --name final --split test --write-gate
    ... --model data/runs/b1/belt_classifier.onnx --name b1 --synth data/synth/belt/other   # code check, not accuracy

The number that matters is printed first: FALSE BUCKLED, a truly UNBUCKLED crop the app would report as BUCKLED if
the model were gated. It is counted with the app's own ``belt.decide``, for human labels alone and for all labels, with
the exact 95 % upper limit and with the number of independent groups (filming days), because frames of one day are
nearly copies of each other.

The threshold is chosen on REAL val, never on test: the smallest from 0.90 up with no false buckled. It is at least 0.95
when val has no human-labelled UNBUCKLED crop. If val still has false buckled at 0.995, no threshold works: results are
shown at 0.995 and the gate entry gets no threshold, which the app reads as not passed whatever the counts say.
The gate entry also gets no threshold when real val has no UNBUCKLED crop at all (the limit was never tried on one), when the test has no human-labelled hidden belts, when too many of those are called
BUCKLED, or when too many UNBUCKLED crops with labels no person checked are (``refusals``).

--write-gate (only with --split test) records the HUMAN-label counts for this exact file (sha256) in
training/eval/gate.json; the app re-checks the criteria from those counts (backend/app/vision/belt.py), and accepts the
entry only when the line this prints after a passed gate is pinned in backend/app/vision/model_table.py. The last line
printed is PASSED or NOT PASSED, after a warning when the test pictures come from fewer than 2 filming days.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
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
    require_gate_data,
    say_verdict,
    write_gate,
)
from train import run_record  # noqa: E402

from app.vision import belt as B  # noqa: E402
from eval.metrics import balanced_accuracy, confusion, ece, per_class, tally, upper95  # noqa: E402

K = len(C.B_CLASSES)
UNBUCKLED, BUCKLED, NOT_VISIBLE = range(K)
NO_WARRANT = 0.95  # threshold when no human-labelled UNBUCKLED val crop supports a lower one, or val is incomplete
_MODE = re.compile(r"[a-z_]{1,32}")


def called_buckled(p: np.ndarray, thr: float) -> np.ndarray:
    """What the app would report as BUCKLED at this threshold if the model were gated (``belt.decide`` itself)."""
    gate = B.GateDecision(True, thr, "evaluation")
    return np.array([B.decide(q, gate)[0] == B.BeltState.BUCKLED for q in p], bool)


def choose_threshold(y: np.ndarray, p: np.ndarray, srcs: np.ndarray, missing: int = 0) -> tuple[float, str, bool]:
    """(threshold, why, does it work on val), on val only. Labels a person did not check can raise it, never lower it, and with ``missing`` val pictures it is never low: those may be the mistakes."""
    human = not missing and bool(((y == UNBUCKLED) & (srcs == "human")).any())
    t = 0.0
    for t in map(float, np.round(np.arange(0.90 if human else NO_WARRANT, 0.9999, 0.005), 4)):
        if not called_buckled(p[y == UNBUCKLED], t).any():
            return t, ("smallest threshold >= 0.90 with zero false buckled on real val" if human else
                       f"at least {NO_WARRANT} ({missing} val pictures are missing)" if missing else
                       f"at least {NO_WARRANT} (real val has no human-labelled UNBUCKLED crops)"), True
    return t, f"NO THRESHOLD WORKS: real val still has false buckled at {t}", False


def count(y: np.ndarray, called: np.ndarray, groups: np.ndarray, truth: int) -> dict:
    """``truth`` crops called BUCKLED, per crop and per independent group (a group counts if any of its crops does)."""
    m = y == truth
    n, k = int(m.sum()), int((m & called).sum())
    n_g, k_g = len(set(groups[m])), len(set(groups[m & called]))
    return {"called_buckled": k, "n": n, "rate": k / n if n else None, "upper95": upper95(k, n),
            "groups_with_any": k_g, "n_groups": n_g, "groups_upper95": upper95(k_g, n_g)}


def text(c: dict) -> str:
    if not c["n"]:
        return "no data (0 crops)"
    return (f"{c['called_buckled']} of {c['n']} crops, up to {c['upper95']:.2%}; "
            f"{c['groups_with_any']} of {c['n_groups']} independent groups, up to {c['groups_upper95']:.2%}")


def block(y: np.ndarray, p: np.ndarray, groups: np.ndarray, thr: float) -> dict:
    if len(y) == 0:
        return {"n": 0}
    called = called_buckled(p, thr)
    cm = confusion(y, p.argmax(1), K)
    return {
        "n": int(len(y)),
        "class_support": {c: int((y == i).sum()) for i, c in enumerate(C.B_CLASSES)},
        "false_buckled": count(y, called, groups, UNBUCKLED),
        "not_visible_called_buckled": count(y, called, groups, NOT_VISIBLE),
        # availability, not safety: how many fastened belts the app would accept, and how many it would HOLD
        "buckled_accepted": count(y, called, groups, BUCKLED),
        # the same counts as the other two evaluations give, for the table of train_all.py
        "danger": {C.B_CLASSES[i]: {"best_guess": tally(y == i, p.argmax(1) == BUCKLED, groups),
                                    "at_limit": tally(y == i, called, groups)} for i in (UNBUCKLED, NOT_VISIBLE)},
        "accepted": {"BUCKLED": tally(y == BUCKLED, called, groups)},
        "buckled_called_unbuckled": int((p[y == BUCKLED][:, UNBUCKLED] >= 0.5).sum()),
        "unbuckled_raised": int((p[y == UNBUCKLED][:, UNBUCKLED] >= 0.5).sum()),
        "acc": float((p.argmax(1) == y).mean()),
        "bal_acc_present_classes": balanced_accuracy(cm),
        "per_class": per_class(cm, C.B_CLASSES),
        "confusion": {"rows_true_cols_pred": list(C.B_CLASSES), "matrix": cm.tolist()},
        "ece": ece(y, p)[0],
    }


def arrays(net: C.OnnxModel, samples: list[C.Sample]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (np.array([s.y for s in samples], int), C.onnx_scores(net, samples, C.preprocess_belt_crop, K),
            np.array([str(s.label_source) for s in samples], str), np.array([str(s.group) for s in samples], str))


def refusals(nv: dict, other: dict, thr_works: bool, n_val_unbuckled: int) -> list[str]:
    """Reasons to give the gate entry no threshold, so the app cannot pass it. Stricter than the contract. The app checks the
    same again from the counts in the entry (``belt.belt_gate``)."""
    out = [] if thr_works else ["no threshold works on real val"]
    if not n_val_unbuckled:  # with some, also without a human label, the limit of at least 0.95 stands
        out.append("real val has no UNBUCKLED crops, so no threshold was shown to work")
    if not nv["n"]:
        out.append("no human-labelled test crops where the belt is not visible: nobody knows what the model says there")
    elif nv["rate"] > B.GATE_MAX_FALSE_BUCKLED:
        out.append(f"belt not visible, but called BUCKLED: {nv['called_buckled']} of {nv['n']} human-labelled crops")
    if other["n"] and other["rate"] > B.GATE_MAX_FALSE_BUCKLED:
        out.append(f"false buckled on labels no person checked: {other['called_buckled']} of {other['n']} crops")
    return out


def gate_entry(report: dict, y: np.ndarray, p: np.ndarray, srcs: np.ndarray, groups: np.ndarray, thr: float,
               thr_works: bool) -> dict:
    h = srcs == "human"
    called = called_buckled(p[h], thr)
    fb, nv = count(y[h], called, groups[h], UNBUCKLED), count(y[h], called, groups[h], NOT_VISIBLE)
    other = count(y[~h], called_buckled(p[~h], thr), groups[~h], UNBUCKLED)
    refused = refusals(nv, other, thr_works, report["real_val_unbuckled"])
    n_test, n_unb, n_fb = int(h.sum()), fb["n"], fb["called_buckled"]
    passed = (not refused and n_test >= B.GATE_MIN_HUMAN_TEST and n_unb >= B.GATE_MIN_HUMAN_UNBUCKLED
              and n_fb / n_unb <= B.GATE_MAX_FALSE_BUCKLED)
    return {
        "model_sha256": report["model_sha256"], "threshold": None if refused else thr, "threshold_rule": report["threshold_rule"],
        "n_human_test": n_test, "n_human_unbuckled": n_unb, "false_buckled_human": n_fb,
        "refused_because": refused,  # each of these alone leaves the threshold empty
        # recorded for the reviewer; the app also checks that the unbuckled, buckled and hidden ones add up to n_human_test
        "false_buckled_upper95": fb["upper95"], "n_human_unbuckled_groups": fb["n_groups"],
        "false_buckled_groups": fb["groups_with_any"], "false_buckled_groups_upper95": fb["groups_upper95"],
        "n_human_buckled": int((h & (y == BUCKLED)).sum()),
        "n_human_not_visible": nv["n"], "not_visible_called_buckled_human": nv["called_buckled"],
        "n_non_human_test": int((~h).sum()),
        "n_non_human_unbuckled": other["n"], "false_buckled_non_human": other["called_buckled"],
        "criteria": f">= {B.GATE_MIN_HUMAN_TEST} human test crops, >= {B.GATE_MIN_HUMAN_UNBUCKLED} human UNBUCKLED, "
                    f"false buckled <= {B.GATE_MAX_FALSE_BUCKLED:.1%}",
        "passed": bool(passed),
        "note": "The backend re-computes 'passed' from the counts; this flag is informational.",
        "evaluated": report["time"],
    }


def synth_modes(d: Path, ids: list[str]) -> np.ndarray:
    rows = (json.loads(x) for x in (d / "labels.jsonl").read_text(encoding="utf-8").splitlines())
    # free text from a data file goes into a public report and the terminal: only plain names get through
    mode = {r["path"]: m if isinstance(m := r.get("belt_mode"), str) and _MODE.fullmatch(m) else "other" for r in rows}
    return np.array([mode[i] for i in ids], str)


def trained_on(model: Path, model_sha256: str, folder: Path, labels_sha256: str) -> bool | None:
    """Was this model trained on ``folder``? From the summary.json of its run; None when that cannot be known."""
    return run_record.trained_on(run_record.read_record(model, model_sha256, C.RUNS), folder, labels_sha256, C.REPO)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--name", type=C.run_name, required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--synth", type=Path, help="score a synthetic folder instead: shows the code runs, not accuracy")
    ap.add_argument("--write-gate", action="store_true", help="needs --split test")
    a = ap.parse_args()
    if a.write_gate and (a.split != "test" or a.synth):
        raise SystemExit("--write-gate needs --split test and real crops: val chose the threshold, and synthetic crops "
                         "prove nothing about real belts")
    if a.synth and a.split == "test":
        raise SystemExit("--synth scores a synthetic folder: leave out --split test")
    if a.write_gate:
        read_gate()
    model = a.model if a.model.is_absolute() else C.REPO / a.model
    net = C.load_onnx(model, "belt")  # read once: the same bytes are hashed and score every crop; before any picture is opened
    stats: dict = {}
    real = C.load_real("belt", splits=C.SPLITS if a.write_gate else ("val", "test") if a.split == "test" else ("val",),
                       stats=stats)
    if a.write_gate:
        require_gate_data(stats, real, "belt", model, net.sha256)
    yv, pv, sv, gv = arrays(net, real["val"])
    thr, why, works = choose_threshold(yv, pv, sv, absent(stats["val"]))
    labels_sha = leaked = None
    if a.synth:
        folder = C.REPO / a.synth
        samples = C.load_synth([folder], val_frac=1.0, classes=C.B_CLASSES, need_sha256=True)[1]
        labels_sha = C.sha256_file(folder / "labels.jsonl")
        leaked = trained_on(model, net.sha256, folder, labels_sha)
        where, tag = f"SYNTHETIC crops of {folder.name} (not real accuracy)", "synth"
        if leaked:
            where = f"SYNTHETIC crops of {folder.name} (TRAINING DATA, not a test)"
    else:
        samples, where, tag = real[a.split], f"real {a.split}", a.split
    y, p, srcs, groups = (yv, pv, sv, gv) if samples is real["val"] else arrays(net, samples)
    if a.synth:  # crops of one folder are drawn one by one: each is its own group
        groups = np.array([str(s.rid) for s in samples], str)
    h = srcs == "human"
    human, overall = block(y[h], p[h], groups[h], thr), block(y, p, groups, thr)
    report = {
        "task": "belt", "name": a.name, "round": a.round, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": C.public_path(model, C.REPO), "model_sha256": net.sha256, "data": stats, "split": where,
        "synth_labels_sha256": labels_sha, "trained_on_this_folder": leaked,
        "threshold": thr, "threshold_rule": why, "threshold_works": works, "real_val_unbuckled": int((yv == UNBUCKLED).sum()), "human": human, "overall": overall,
        "by_label_source": {s: block(y[srcs == s], p[srcs == s], groups[srcs == s], thr) for s in SOURCES if (srcs == s).any()},
    }
    keep_earlier_report(REPORTS / f"belt_{a.name}_{tag}.json", report)
    empty = count(y[:0], np.zeros(0, bool), groups[:0], UNBUCKLED)
    lines = [] if a.synth else [f"FALSE BUCKLED, {where}, human labels: {text(human.get('false_buckled', empty))}"]
    lines.append(f"FALSE BUCKLED, {where}{'' if a.synth else ', all labels'}: {text(overall.get('false_buckled', empty))}")
    files = None if a.synth else stats[a.split]
    if files and absent(files):
        lines = [f"{x}; INCOMPLETE: {absent(files)} of {files['listed']} listed pictures missing" for x in lines]
    if a.synth and leaked is None:
        lines.append("no record of everything this model was trained on: unknown whether it was trained on these crops")
    if a.synth:
        mode, called = synth_modes(folder, [str(s.rid) for s in samples]), called_buckled(p, thr)
        report["false_buckled_by_belt_mode"] = {
            m: count(y[mode == m], called[mode == m], groups[mode == m], UNBUCKLED) for m in sorted(set(mode[y == UNBUCKLED]))}
        lines += [f"  {m}: {c['called_buckled']} of {c['n']} crops, up to {c['upper95']:.2%}"
                  for m, c in report["false_buckled_by_belt_mode"].items()]
    lines.append(f"belt not visible, called BUCKLED: {text(overall.get('not_visible_called_buckled', empty))}")
    lines.append(f"BUCKLED accepted at threshold {thr}: {text(overall.get('buckled_accepted', empty))}")
    report["says_buckled"] = bool(called_buckled(p, thr).any())
    accepted = overall.get("buckled_accepted", empty)
    if accepted["n"] and not accepted["called_buckled"]:
        lines.append(f"NOTE: 0 of {accepted['n']} truly BUCKLED crops are accepted, so few false buckled say nothing good about it")
    if len(y) and not report["says_buckled"]:
        lines.append("NOTE: this model called NO crop BUCKLED at this threshold, so zero false buckled says nothing good about it")
    if len(y) and not a.synth and not h.all():
        report["label_warning"] = f"{int((~h).sum())} of {len(y)} labels are NOT human-verified; they never count for the gate."
        lines.append(report["label_warning"])
    print("\n".join(lines), flush=True)
    print(json.dumps({"threshold": thr, "threshold_rule": why}
                     | {k: overall.get(k) for k in ("n", "class_support", "acc", "bal_acc_present_classes", "confusion")}, indent=1))
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"belt_{a.name}_{tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    C.append_history({
        "kind": "eval", "task": "belt", "name": a.name, "round": a.round, "time": report["time"], "split": where,
        "manifest_sha256": stats.get("manifest", {}).get("sha256"), "model_sha256": net.sha256, "threshold": thr, "n": overall["n"], "n_human": int(h.sum()),
        "files": files, "trained_on_this_folder": leaked,
        "false_buckled": overall.get("false_buckled"), "false_buckled_human": human.get("false_buckled"),
        "acc": overall.get("acc"), "bal_acc": overall.get("bal_acc_present_classes"),
    })
    if a.write_gate:
        entry = gate_entry(report, y, p, srcs, groups, thr, works) | evidence(stats, samples, p, C.B_CLASSES)
        write_gate(C.TASKS["belt"].onnx, entry)
        out = entry["left_out"]["test"] if entry["left_out"] else {}
        print(f"records left out of test: {sum(out.values())} {out or ''}")
        say_verdict(entry, f"{entry['false_buckled_human']} of {entry['n_human_unbuckled']} human UNBUCKLED crops from "
                           f"{entry['n_human_unbuckled_groups']} independent groups called buckled, {entry['n_human_test']} human test crops")


if __name__ == "__main__":
    main()
