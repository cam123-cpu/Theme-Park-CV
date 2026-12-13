"""Delta-debugging (ddmin) of a failing :class:`FuzzCase` to a minimal repro.

The case is flattened into elements (timeline events, controls, operator entries, clock gaps,
speed segments). ``ddmin`` removes chunks while the *same* failure persists: same invariant and,
for I1/I2/I6, at least one hazard type in common with the original failure. Afterwards the
duration is cut to just past the failure, the base scenario is tried as ``all_clear``, the
recovery probe is dropped (unless the failure is I6), and the operator policy is simplified.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .generator import FuzzCase
from .runner import CaseResult, run_case

LISTS = ("timeline", "controls", "operator", "gaps", "speeds")


def _elements(case: FuzzCase) -> list[tuple[str, dict[str, Any]]]:
    return [(name, e) for name in LISTS for e in getattr(case, name)]


def _rebuild(case: FuzzCase, elems: list[tuple[str, dict[str, Any]]]) -> FuzzCase:
    d = case.to_dict()
    for name in LISTS:
        d[name] = [dict(e) for n, e in elems if n == name]
    return FuzzCase.from_dict(d)


def same_failure(orig: dict[str, Any]) -> Callable[[CaseResult], bool]:
    inv = orig["inv"]
    types = set(orig.get("hazard_types") or [])

    def pred(res: CaseResult) -> bool:
        for v in res.violations:
            if v["inv"] != inv:
                continue
            if inv in ("I1", "I2") and types and not (types & set(v.get("hazard_types") or [])):
                continue
            return True
        return False

    return pred


def shrink_case(case: FuzzCase, failure: dict[str, Any], config, scenarios, *, budget: int = 160
                ) -> tuple[FuzzCase, dict[str, Any], int]:
    """Return (minimal case, its failure record, runs used)."""
    pred = same_failure(failure)
    runs = 0

    def test(c: FuzzCase) -> CaseResult | None:
        nonlocal runs
        runs += 1
        r = run_case(c, config, scenarios)
        return r if pred(r) else None

    best = case
    # 0. cut the duration right after the failure
    if failure.get("t"):
        cand = FuzzCase.from_dict({**best.to_dict(), "duration": round(min(best.duration, failure["t"] + 0.5), 2)})
        if test(cand):
            best = cand
    # 1. ddmin over elements
    elems = _elements(best)
    n = 2
    while len(elems) >= 1 and runs < budget:
        chunk = max(1, len(elems) // n)
        subsets = [elems[i:i + chunk] for i in range(0, len(elems), chunk)]
        reduced = False
        for i in range(len(subsets)):
            complement = [e for j, s in enumerate(subsets) if j != i for e in s]
            cand = _rebuild(best, complement)
            if runs >= budget:
                break
            if test(cand):
                elems, best, n = complement, cand, max(n - 1, 2)
                reduced = True
                break
        if not reduced:
            if chunk == 1:
                break
            n = min(len(elems), n * 2)
    # 2. simplifications
    simplifications: list[dict[str, Any]] = []
    if best.base != "all_clear":
        simplifications.append({"base": "all_clear"})
    if best.recovery_at is not None and failure["inv"] != "I6":
        simplifications.append({"recovery_at": None})
    simplifications += [{"policy": {"dispatch_dwell": 0.0}}, {"policy": {"auto_dispatch": False}},
                        {"policy": {"auto_confirm": False}}]
    for upd in simplifications:
        if runs >= budget:
            break
        cand_d = {**best.to_dict(), **upd}
        if "policy" in upd:
            cand_d["policy"] = {**best.policy, **upd["policy"]}
        cand = FuzzCase.from_dict(cand_d)
        if test(cand):
            best = cand
    final = run_case(best, config, scenarios)
    rec = next((v for v in final.violations if pred(final) and v["inv"] == failure["inv"]), failure)
    return best, rec, runs


__all__ = ["shrink_case", "same_failure"]
