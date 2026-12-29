"""Learning curve from training/eval/history.jsonl -> training/eval/learning_curve.png.

Small multiples (one y-scale per panel): (a) per-epoch selection metric of every restraint run,
(b) real TEST accuracy / balanced accuracy per round, (c) real TEST calibration error per round.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HIST = REPO / "training" / "eval" / "history.jsonl"
RUNS = REPO / "data" / "runs"
S1, S2, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def latest_tests(recs: list[dict]) -> list[dict]:
    """The latest TEST result of every restraint run, by round (the test split grew while the data agent labelled). A result on val
    never takes its place; records from before the scripts knew splits are all test."""
    latest: dict[str, dict] = {}
    for r in recs:
        if (r.get("kind") == "eval" and r.get("task") == "restraint" and r.get("round", 0) > 0
                and r.get("split", "test") == "test"):
            latest[r["name"]] = r
    return sorted(latest.values(), key=lambda r: r["round"])


def main() -> None:
    recs = [json.loads(x) for x in HIST.read_text(encoding="utf-8").splitlines() if x.strip()]
    trains = [r for r in recs if r.get("kind") == "train" and r.get("task") == "restraint"]
    evals = latest_tests(recs)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color(INK2)
        a.tick_params(colors=INK2)
        a.grid(axis="y", color="#e6e6e6", lw=0.8)
        a.set_axisbelow(True)
    for i, t in enumerate(trains):
        summ = RUNS / t["name"] / "summary.json"
        if not summ.is_file():
            continue
        ep = json.loads(summ.read_text(encoding="utf-8"))["epochs"]
        sel = f"selection: {t.get('selection_on')}"
        ax[0].plot([e["epoch"] + 1 for e in ep], [e["sel_bal_acc"] for e in ep], lw=2, color=SERIES[i % 8],
                   marker="o", ms=4, label=f"{t['name']} ({sel})")
    ax[0].set_title("(a) per-epoch selection metric\n(balanced accuracy on the selection split)", color=INK, fontsize=10, loc="left")
    ax[0].set_xlabel("epoch", color=INK2)
    ax[0].legend(frameon=False, fontsize=8)
    if evals:
        x = [e["round"] for e in evals]
        labels = [e["name"] for e in evals]
        ax[1].plot(x, [e.get("test_acc") for e in evals], lw=2, color=S1, marker="o", ms=7, label="accuracy")
        ax[1].plot(x, [e.get("test_bal_acc") for e in evals], lw=2, color=S2, marker="s", ms=7, label="balanced acc. (present classes)")
        ax[1].set_xticks(x, [f"r{r}\n{n}" for r, n in zip(x, labels, strict=False)], fontsize=7)
        ax[1].legend(frameon=False, fontsize=8)
        n = evals[-1].get("test_n")
        src = evals[-1].get("test_label_sources")
        ax[1].set_title(f"(b) REAL test (n={n}, labels {src})", color=INK, fontsize=9, loc="left")
        ax[2].plot(x, [e.get("test_ece") for e in evals], lw=2, color=S1, marker="o", ms=7)
        ax[2].set_xticks(x, [f"r{r}" for r in x])
        ax[2].set_title("(c) REAL test expected calibration error (lower is better)", color=INK, fontsize=9, loc="left")
        ax[1].set_ylim(0, 1)
        ax[2].set_ylim(0, max(e.get("test_ece") or 0 for e in evals) * 1.3)
        ax[0].set_ylim(0, 1)
    fig.suptitle("Restraint classifier learning curve (ClearToDispatch, CPU MobileNetV3-Small)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    out = REPO / "training" / "eval" / "learning_curve.png"
    fig.savefig(out, dpi=110, facecolor="white")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
