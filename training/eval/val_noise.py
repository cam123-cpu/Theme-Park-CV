"""How much of a phone val score difference is just noise? (task 5; real VAL split only, never test)

    training/.venv/Scripts/python training/eval/val_noise.py --base p1 --runs t5_phone_base t5_phone_deg

Compares each run with the base model on the SAME val crops. Whole groups (parent photo / near-duplicate
group) are resampled, because crops of one photo are not independent. An interval that contains 0 means
this val set cannot tell the two models apart. Being outside 0 is still not proof of a better model:
several runs are compared, each run is one seed, and its epoch was chosen on this same val set.

Writes training/eval/reports/val_noise_phone.json (aggregate numbers only). ``paired_bootstrap`` is
numpy-only so the backend tests can check it without torch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train.safe_io import run_name  # noqa: E402

from eval.val_compare import is_wrist_style, load_val  # noqa: E402


def _group_counts(y: np.ndarray, ok: np.ndarray, wrist: np.ndarray, gi: np.ndarray, n_groups: int) -> np.ndarray:
    """(groups, 8): right answers and totals for positives and negatives, on all crops and on wrist-style crops."""
    cols = []
    for m in (np.ones(len(y), bool), wrist):
        for c in (1, 0):
            s = m & (y == c)
            cols += [np.bincount(gi, weights=s & ok, minlength=n_groups), np.bincount(gi, weights=s, minlength=n_groups)]
    return np.stack(cols, 1)


def _score(t: np.ndarray) -> np.ndarray:
    """Trainer's selection score from summed counts: mean of the balanced accuracy on all and on wrist-style crops."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (t[..., 0::2] / t[..., 1::2]).mean(-1)


def paired_bootstrap(y, p_base, p_run, wrist, groups, reps: int = 5000, seed: int = 0) -> dict:
    """Selection-score difference run - base with a 95% percentile interval over resampled groups."""
    y, wrist = np.asarray(y, int), np.asarray(wrist, bool)
    if not len(y) == len(p_base) == len(p_run) == len(wrist) == len(groups):
        raise ValueError("all inputs need one entry per crop")
    if any(not (wrist & (y == c)).any() for c in (0, 1)):
        raise ValueError("need wrist-style crops of both classes")
    names, gi = np.unique(np.asarray(groups, str), return_inverse=True)
    a, b = (_group_counts(y, (np.asarray(p) >= 0.5) == (y == 1), wrist, gi, len(names)) for p in (p_base, p_run))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(reps):
        w = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
        d.append(_score(w @ b) - _score(w @ a))
    d = np.array(d)
    d = d[np.isfinite(d)]  # a resample without any positive has no score
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"n": len(y), "n_positive": int(y.sum()), "n_groups": len(names), "reps": len(d),
            "diff": float(_score(b.sum(0)) - _score(a.sum(0))), "ci95": [float(lo), float(hi)],
            "separable": bool(lo > 0 or hi < 0)}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=run_name, required=True, help="run name under data/runs")
    ap.add_argument("--runs", type=run_name, nargs="+", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
    import common as C
    from eval_phone import onnx_p

    val, stats = load_val(C, "phone")
    y, wrist = np.array([s.y for s in val]), np.array([is_wrist_style(s.crop) for s in val])
    groups = [s.group for s in val]

    def score(name):
        net = C.load_onnx(C.RUNS / name / "phone_classifier.onnx")  # read once: the hashed bytes are the scored bytes
        return net.sha256, onnx_p(net, val)

    base_sha, base = score(a.base)
    rep = {"task": "phone", "split": "real val only", "base": a.base, "base_sha256": base_sha, "data": stats, "runs": {}}
    for name in a.runs:
        sha, p = score(name)
        rep["runs"][name] = {"model_sha256": sha} | paired_bootstrap(y, base, p, wrist, groups)
    out = C.REPO / "training" / "eval" / "reports" / "val_noise_phone.json"
    text = json.dumps(rep, indent=1, allow_nan=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    return rep


if __name__ == "__main__":
    main()
