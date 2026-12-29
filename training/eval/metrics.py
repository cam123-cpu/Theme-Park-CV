"""Classification metrics in numpy (no SciPy / scikit-learn: see training/requirements.txt).

All functions take integer labels ``y`` (N,) and probabilities ``p`` (N, K).
"""

from __future__ import annotations

import math

import numpy as np


def confusion(y: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    cm = np.zeros((k, k), np.int64)
    for t, q in zip(np.asarray(y, int), np.asarray(pred, int), strict=False):
        cm[t, q] += 1
    return cm


def per_class(cm: np.ndarray, names: tuple[str, ...]) -> dict:
    out = {}
    for i, n in enumerate(names):
        tp = int(cm[i, i])
        support = int(cm[i].sum())
        predicted = int(cm[:, i].sum())
        out[n] = {
            "support": support,
            "precision": (tp / predicted) if predicted else None,
            "recall": (tp / support) if support else None,
        }
    return out


def balanced_accuracy(cm: np.ndarray) -> float | None:
    rec = [cm[i, i] / cm[i].sum() for i in range(len(cm)) if cm[i].sum() > 0]
    return float(np.mean(rec)) if rec else None


def nll(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(y) == 0:
        return None
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple[float | None, list[dict]]:
    """Expected calibration error of the top-1 confidence, plus the reliability table."""
    if len(y) == 0:
        return None, []
    conf = p.max(1)
    correct = (p.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    table, e = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=False):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if not m.any():
            table.append({"lo": float(lo), "hi": float(hi), "n": 0, "conf": None, "acc": None})
            continue
        c, a = float(conf[m].mean()), float(correct[m].mean())
        e += m.mean() * abs(c - a)
        table.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()), "conf": c, "acc": a})
    return float(e), table


def claimed_secure(p: np.ndarray, unsafe: list[int], secure: list[int], threshold: float) -> np.ndarray:
    """Per crop: would ``restraint.decide`` report it as secure if the model were gated?"""
    return (np.isin(p.argmax(1), secure) & (p[:, secure].sum(1) >= threshold) & (p[:, unsafe].sum(1) < 0.5))


def tally(among: np.ndarray, called: np.ndarray, groups: np.ndarray) -> dict:
    """How many of the ``among`` crops were ``called`` so, per crop and per independent group (a filming day or photo;
    a group counts if any of its crops does). 300 frames of one day are one piece of evidence, not 300."""
    n, k = int(among.sum()), int((among & called).sum())
    n_g, k_g = len(set(groups[among])), len(set(groups[among & called]))
    return {"k": k, "n": n, "upper95": upper95(k, n), "groups_with_any": k_g, "n_groups": n_g,
            "groups_upper95": upper95(k_g, n_g)}


def false_secure(y: np.ndarray, p: np.ndarray, unsafe: list[int], secure: list[int], threshold: float) -> dict:
    """Safety metric: of the truly unsafe (OPEN/PARTIAL) crops, how many would be reported secure
    (top-1 CLOSED/LOCKED AND secure probability >= threshold AND hazard probability below 0.5, i.e.
    the backend's ``restraint.decide`` would certify them if the model were gated)."""
    y = np.asarray(y, int)
    is_unsafe = np.isin(y, unsafe)
    claimed = claimed_secure(p, unsafe, secure, threshold)
    n_unsafe = int(is_unsafe.sum())
    n_fs = int((claimed & is_unsafe).sum())
    return {
        "threshold": float(threshold),
        "n_unsafe": n_unsafe,
        "false_secure": n_fs,
        "false_secure_rate": (n_fs / n_unsafe) if n_unsafe else None,
        "n_claimed_secure": int(claimed.sum()),
        "secure_coverage": float(claimed[np.isin(y, secure)].mean()) if np.isin(y, secure).any() else None,
    }


def upper95(k: int, n: int) -> float | None:
    """The true rate could be as high as this (exact one-sided 95 % limit) after ``k`` mistakes in ``n`` crops.
    None without data, never 0. It assumes independent crops: frames of one clip are not, so it is then too low."""
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (k, n)) or not 0 <= k <= n:
        raise ValueError(f"need whole numbers with 0 <= k <= n, got k={k!r}, n={n!r}")
    k, n = int(k), int(n)
    if n == 0:
        return None
    if k == n:
        return 1.0
    i = np.arange(k + 1)
    log_choose = np.array([math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) for j in range(k + 1)])
    lo, hi = k / n, 1.0
    for _ in range(60):  # bisection: P(at most k mistakes) falls as the true rate rises
        mid = (lo + hi) / 2
        if mid >= 1.0:
            break
        tail = float(np.exp(log_choose + i * math.log(mid) + (n - i) * math.log1p(-mid)).sum())
        lo, hi = (mid, hi) if tail > 0.05 else (lo, mid)
    return hi


T_RANGE = (0.25, 10.0)


def fit_temperature(logits: np.ndarray, y: np.ndarray, below_one: bool = False) -> tuple[float, dict]:
    """(temperature minimising NLL on (logits, y), how it was found, for summary.json). A 1-D search.

    A temperature below 1 makes the exported model surer than it was trained to be, and the few val pictures it is fitted on
    also chose the epoch. So 1.0 is the lowest unless a person asks for less (``below_one``). The best value at an end of
    the range is no real optimum: that is said, because the number goes into the exported model."""
    if len(y) == 0:
        return 1.0, {"best_in_search": None, "at_edge": False, "below_one_allowed": below_one}
    best_t = _best_temperature(logits, y, np.exp(np.linspace(*np.log(T_RANGE), 400)))
    at_edge = bool(np.isclose(best_t, T_RANGE).any())
    if at_edge:
        print(f"WARNING: the temperature search ended at the edge of its range ({best_t:g}; {T_RANGE[0]:g} to {T_RANGE[1]:g}), so the best value may "
              "lie outside it. Do not trust the confidence of this model before you know why", flush=True)
    if best_t < 1.0 and not below_one:
        print(f"note: temperature {best_t:.3f} fits val best, but 1.0 is used: a lower one makes the model surer of itself, and only a "
              "person may decide that (--allow-temperature-below-1)", flush=True)
    return (best_t if below_one else max(1.0, best_t)), {"best_in_search": best_t, "at_edge": at_edge, "below_one_allowed": below_one}


def _best_temperature(logits: np.ndarray, y: np.ndarray, grid: np.ndarray) -> float:
    best, best_t = np.inf, 1.0
    for t in grid:
        z = logits / t
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        v = -lp[np.arange(len(y)), y].mean()
        if v < best:
            best, best_t = v, float(t)
    return best_t


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
