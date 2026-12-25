"""The one table of train_all.py, built from the evaluation reports (no torch).

A mistake count is always "k of n" with the highest true rate it still allows (upper95); without pictures it is
"no data", never 0 %.
"""

from __future__ import annotations

from eval.metrics import upper95

MISTAKE = {"restraint": "called closed", "belt": "called buckled", "phone": "missed"}
HEAD = ("TASK", "CLASS", "TRAIN PICTURES", "SCORED PICTURES", "RIGHT", "DANGEROUS MISTAKES: BEST GUESS", "AT THE APP'S LIMIT")


def rate(k: int, n: int) -> str:
    u = upper95(k, n)
    return "no data" if u is None else f"{k} of {n}, up to {u:.1%}"


def _train(real: dict, drawn: int) -> str:
    return f"{real['n']} real ({real['human']} human)" + (f" + {drawn} drawn" if drawn else "")


def _at_limit(task: str, ov: dict, cls: str) -> tuple[int, int]:
    if task == "restraint":
        c = ov["called_secure_by_class"][cls]
        return c["called_secure"], c["n"]
    if task == "belt":
        return ov["false_buckled"]["called_buckled"], ov["false_buckled"]["n"]
    return ov["fn"], ov["n_positive"]


def rows(task: str, spec, report: dict, train: dict, drawn: dict[str, int], scored: dict | None) -> list[tuple[str, ...]]:
    """One row per class and one for the whole task. ``scored``: per class what the data check counted for the split
    (None for drawn pictures); a report that counts other pictures is refused."""
    ov = report["overall"]
    cm = (ov["top_answer"] if task == "phone" else ov["confusion"])["matrix"]
    out = []
    for y, c in enumerate(spec.classes):
        n = sum(cm[y])
        if scored is not None and scored[c]["n"] != n:
            raise SystemExit(f"{task}: the report scored {n} {c} pictures, but the data check counted {scored[c]['n']}")
        shown = f"{n} DRAWN" if scored is None else f"{n} ({scored[c]['human']} human, {scored[c]['groups']} groups)"
        top = limit = ""
        if y in spec.unsafe:
            k, m = _at_limit(task, ov, c)
            if m != n:
                raise SystemExit(f"{task}: the report disagrees with itself about the number of {c} pictures")
            top = f"{MISTAKE[task]}: {rate(sum(cm[y][s] for s in spec.secure), n)}"
            limit = f"{rate(k, n)} (limit {report['threshold']:g})"
        out.append((task, c, _train(train[c], drawn.get(c, 0)), shown, f"{cm[y][y]} of {n}" if n else "no data", top, limit))
    n, right = sum(map(sum, cm)), sum(cm[y][y] for y in range(len(cm)))
    out.append((task, "all", "", str(n), f"{right} of {n} = {right / n:.1%}" if n else "no data", "", ""))
    return out


def skipped(task: str, why: str) -> tuple[str, ...]:
    return (task, f"SKIPPED: {why}")


def render(title: str, body: list[tuple[str, ...]], notes: list[str]) -> str:
    full = [r for r in (HEAD, *body) if len(r) == len(HEAD)]
    w = [max(len(r[i]) for r in full) for i in range(len(HEAD))]
    lines, last = [title, ""], None
    for r in (HEAD, *body):
        if last is not None and r[0] != last:
            lines.append("-" * (sum(w) + 3 * (len(w) - 1)))
        last = r[0]
        lines.append(" | ".join(t.ljust(x) for t, x in zip(r, w, strict=False)).rstrip() if len(r) == len(HEAD)
                     else f"{r[0].ljust(w[0])} | {r[1]}")
    return "\n".join([*lines, "", *(f"* {n}" for n in notes)])
