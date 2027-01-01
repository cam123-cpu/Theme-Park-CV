"""The one table of train_all.py, built from the evaluation reports (no torch).

A mistake count is always "k of n" with the highest true rate it still allows. That limit is the one per independent
group (filming day, photo) when it is the higher one: 300 frames of one day without a mistake allow 95 %, not 1 %.
Without pictures it is "no data", never 0 %.

Phones are counted at two limits: the one the app uses for this exact model today, and the model's own, chosen on val. The
app keeps using the first one until the model has passed its gate, so the second alone can hide phones that the app drops.
"""

from __future__ import annotations

MISTAKE = {"restraint": "called closed", "belt": "called buckled", "phone": "missed"}
HEAD = ("TASK", "CLASS", "TRAIN PICTURES", "SCORED PICTURES", "RIGHT", "DANGEROUS MISTAKES: BEST GUESS", "AT THE APP'S LIMIT")


def rate(t: dict, grouped: bool = True) -> str:
    if not t["n"]:
        return "no data"
    groups = f" ({t['groups_with_any']} of {t['n_groups']} groups)" if grouped else ""
    return f"{t['k']} of {t['n']}{groups}, up to {max(t['upper95'], t['groups_upper95']):.1%}"


def _train(real: dict, drawn: int) -> str:
    return f"{real['n']} real ({real['human']} human)" + (f" + {drawn} drawn" if drawn else "")


def _both_limits(report: dict, app: dict | None, n: int, limit_at: str, own: str, grouped: bool) -> str:
    if app is None:  # a report from before both were counted
        return f"{own}; at the app's limit: not counted in this report"
    if app["n"] != n:
        raise SystemExit("phone: the report disagrees with itself about the phone pictures")
    at = f"({limit_at})"
    return (f"{MISTAKE['phone']}: {rate(app, grouped)} (the app's limit {report['app_threshold']:g}); "
            + own.replace(at, f"(the model's own {limit_at})"))


def rows(task: str, spec, report: dict, train: dict, drawn: dict[str, int], scored: dict | None) -> list[tuple[str, ...]]:
    """One row per class and one for the whole task. ``scored``: per class what the data check counted for the split
    (None for drawn pictures); a report that counts other pictures is refused."""
    ov = report["overall"]
    cm = (ov["top_answer"] if task == "phone" else ov["confusion"])["matrix"]
    limit_at = f"limit {report['threshold']:g}" if report["threshold_works"] else f"NO LIMIT WORKS, shown at {report['threshold']:g}"
    out = []
    for y, c in enumerate(spec.classes):
        n = sum(cm[y])
        if scored is not None and scored[c]["n"] != n:
            raise SystemExit(f"{task}: the report scored {n} {c} pictures, but the data check counted {scored[c]['n']}")
        shown = f"{n} DRAWN" if scored is None else f"{n} ({scored[c]['human']} human, {scored[c]['groups']} groups)"
        top = limit = ""
        if y in spec.unsafe or c == "NOT_VISIBLE":  # hidden, but called closed: as wrong as an open one
            best, at = ov["danger"][c]["best_guess"], ov["danger"][c]["at_limit"]
            if best["n"] != n or at["n"] != n or best["k"] != sum(cm[y][s] for s in spec.secure):
                raise SystemExit(f"{task}: the report disagrees with itself about the {c} pictures")
            top = f"{MISTAKE[task]}: {rate(best, scored is not None)}"
            limit = f"{MISTAKE[task]}: {rate(at, scored is not None)} ({limit_at})"
            if task == "phone":
                limit = _both_limits(report, ov["danger"][c].get("at_app_limit"), n, limit_at, limit, scored is not None)
        elif c in ov.get("accepted", {}):
            a = ov["accepted"][c]
            limit = f"accepted: {a['k']} of {a['n']}" if a["n"] else "no data"
        out.append((task, c, _train(train[c], drawn.get(c, 0)), shown, f"{cm[y][y]} of {n}" if n else "no data", top, limit))
    n, right = sum(map(sum, cm)), sum(cm[y][y] for y in range(len(cm)))
    out.append((task, "all", "", str(n), f"{right} of {n} = {right / n:.1%}" if n else "no data", "", ""))
    return out


def warnings(task: str, report: dict) -> list[str]:
    """What the evaluation says that would make the zeros in the table worthless."""
    out = []
    if not report["threshold_works"]:
        out.append(f"{task}: NO LIMIT WORKS. {report['threshold_rule']}.")
    acc = report["overall"].get("accepted", {}).values()
    if acc and any(a["n"] for a in acc) and not any(a["k"] for a in acc):
        out.append(f"{task}: at the app's limit this model accepts NOTHING, so few or no dangerous mistakes there say nothing good about it.")
    if (app := report.get("app_threshold")) is not None:
        out.append(f"{task}: 'the app's limit' is the one the app uses for this model today, gate passed or not.")
        if app != report["threshold"]:
            out[-1] += f" It is {app:g}, not the model's own {report['threshold']:g}: {report['app_threshold_reason']}."
        missed = report["overall"].get("danger", {}).get("phone", {}).get("at_app_limit", {"n": 0})
        if missed["n"] and missed["k"] == missed["n"]:
            out.append(f"{task}: at the app's limit this model finds NO phone.")
    return out


def absent(task: str, why: str) -> tuple[str, ...]:
    return (task, why)


def render(title: str, body: list[tuple[str, ...]], notes: list[str]) -> str:
    full = [r for r in (HEAD, *body) if len(r) == len(HEAD)]
    w = [max(len(r[i]) for r in full) for i in range(len(HEAD))]
    w[0] = max(w[0], *(len(r[0]) for r in body))
    lines, last = [title, ""], None
    for r in (HEAD, *body):
        if last is not None and r[0] != last:
            lines.append("-" * (sum(w) + 3 * (len(w) - 1)))
        last = r[0]
        lines.append(" | ".join(t.ljust(x) for t, x in zip(r, w, strict=False)).rstrip() if len(r) == len(HEAD)
                     else f"{r[0].ljust(w[0])} | {r[1]}")
    return "\n".join([*lines, "", *(f"* {n}" for n in notes)])
