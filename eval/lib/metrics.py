"""Metric computation over harness RunResults."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from typing import Any

from .harness import BAD, DT, RunResult, expects_hold, first_fault_event_t

LA_CLASSES = ("PHONE", "HAT", "BAG", "BOTTLE", "UNKNOWN_HANDHELD")


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summary(values: list[float]) -> dict[str, float | None]:
    return {
        "n": len(values),
        "p50": pct(values, 0.5),
        "p95": pct(values, 0.95),
        "max": max(values) if values else None,
        "mean": statistics.fmean(values) if values else None,
    }


def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None else round(x, nd)


def run_metrics(sc, run: RunResult) -> dict[str, Any]:
    frames = run.frames
    final = run.final
    exp = sc.expected
    expected_dec = exp.decision.value
    exp_block = set(exp.blocking_checks)
    end_ok = final.decision == expected_dec
    missing = sorted(exp_block - final.blocking)
    extra = sorted(final.blocking - exp_block)

    cps = []
    for cp, rec in run.checkpoints:
        want = set(cp.get("blocking_checks", []))
        cps.append({
            "t": cp["t"], "expected": cp["decision"], "actual": rec.decision, "state": rec.state,
            "ok": rec.decision == cp["decision"] and want <= rec.blocking,
            "missing_blocking": sorted(want - rec.blocking),
            "extra_blocking": sorted(rec.blocking - want) if cp["decision"] != "CLEAR" else sorted(rec.blocking),
        })

    # false clears (ground-truth hazard present while the station shows CLEAR/READY)
    strict = pending_refused = within_budget = gated = 0
    first_fc: dict[str, Any] | None = None
    for f in frames:
        if not f.hazard or not (f.decision == "CLEAR" or f.state == "READY"):
            continue
        strict += 1
        if f.pending_article and not f.can_dispatch:
            pending_refused += 1
        elif f.hazard_age is not None and f.hazard_age <= f.hazard_budget:
            within_budget += 1
        else:
            gated += 1
            if first_fc is None:
                first_fc = {"t": f.t, "decision": f.decision, "state": f.state, "hazard": list(f.hazard),
                            "can_dispatch": f.can_dispatch}
    unsafe_dispatchable = sum(1 for f in frames if f.hazard and f.can_dispatch
                              and not (f.hazard_age is not None and f.hazard_age <= f.hazard_budget))

    false_hold = expected_dec == "CLEAR" and final.decision in ("HOLD", "FAULT")

    ready_frames = [f for f in frames if f.state == "READY"]
    first_ready = ready_frames[0].t if ready_frames else None

    inject_t = first_fault_event_t(sc)
    if run.injected_at is not None:
        inject_t = run.injected_at
    t_hold = frames_hold = revoke = None
    if inject_t is not None:
        after = [f for f in frames if f.t >= inject_t - 1e-6]
        hit = next((f for f in after if f.decision in BAD), None)
        if hit is not None:
            t_hold = hit.t - inject_t
            frames_hold = int(round(t_hold / DT))
        before = [f for f in frames if f.t < inject_t - 1e-6]
        if before and before[-1].state == "READY":
            rv = next((f for f in after if f.state != "READY"), None)
            revoke = (rv.t - inject_t) if rv is not None else float("inf")

    # clearance: last hazard->safe transition after injection, then first CLEAR / READY
    resolve_t = t_clear = t_ready = None
    if inject_t is not None:
        for i in range(1, len(frames)):
            if frames[i - 1].hazard and not frames[i].hazard and frames[i].t > inject_t:
                resolve_t = frames[i].t
        if resolve_t is not None:
            c = next((f for f in frames if f.t >= resolve_t and f.decision == "CLEAR"), None)
            r = next((f for f in frames if f.t >= resolve_t and f.state == "READY"), None)
            t_clear = (c.t - resolve_t) if c else None
            t_ready = (r.t - resolve_t) if r else None

    ready_ok = final.state == "READY" if expected_dec == "CLEAR" else True
    ok = end_ok and not missing and all(c["ok"] for c in cps) and gated == 0 and ready_ok \
        and not run.rejected_actions
    return {
        "scenario_id": sc.scenario_id, "category": sc.category, "seed": run.seed,
        "expected_decision": expected_dec, "actual_decision": final.decision, "final_state": final.state,
        "pass": ok, "end_ok": end_ok, "expected_blocking_subset": not missing,
        "missing_blocking": missing, "extra_blocking": extra if expected_dec != "CLEAR" else sorted(final.blocking),
        "checkpoints": cps,
        "false_clear_frames": gated, "false_clear_first": first_fc,
        "false_clear_strict_frames": strict, "clear_with_pending_article_refused_frames": pending_refused,
        "clear_within_detection_budget_frames": within_budget,
        "unsafe_dispatchable_frames": unsafe_dispatchable,
        "false_hold": false_hold, "ready_reached": first_ready is not None, "first_ready_t": _r(first_ready),
        "ready_at_end": final.state == "READY",
        "fault_injected_t": _r(inject_t), "time_to_hold_s": _r(t_hold), "frames_to_hold": frames_hold,
        "ready_revoked_after_s": _r(revoke) if revoke != float("inf") else "never",
        "hazard_resolved_t": _r(resolve_t), "time_to_clear_s": _r(t_clear), "time_to_ready_s": _r(t_ready),
        "rejected_actions": run.rejected_actions,
        "expects_hold": expects_hold(sc),
        "proc_ms": summary([f.processing_ms for f in frames]),
        "wall_ms": summary([f.wall_ms for f in frames]),
    }


def article_metrics(runs: list[tuple[Any, RunResult]]) -> dict[str, Any]:
    tot = Counter()
    per_class: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "objects": 0, "should_hold": 0, "held": 0, "missed": 0, "false_hold": 0,
        "t_warn": [], "t_hold": [], "t_clear": []})
    objects = []
    for sc, run in runs:
        s = run.articles
        for k in ("assoc_total", "assoc_correct", "assoc_wrong", "assoc_ambiguous",
                  "assoc_ambiguous_contains_truth", "assoc_unassociated", "assoc_in_transit_excluded", "ambiguous_frames",
                  "ambiguous_all_candidates_blocking"):
            tot[k] += getattr(s, k)
        for o in s.objects.values():
            pc = per_class[o.cls]
            pc["objects"] += 1
            should = o.truth_unsecured_frames > 0
            held = o.first_hold is not None
            pc["should_hold"] += int(should)
            pc["held"] += int(held)
            pc["missed"] += int(should and not held)
            pc["false_hold"] += int(not should and o.held_frames > 0)
            tw = (o.first_warning - o.first_seen) if o.first_warning is not None else None
            th = (o.first_hold - o.first_seen) if o.first_hold is not None else None
            tc = (o.cleared_t - o.resolution_t) if (o.cleared_t is not None and o.resolution_t is not None) else None
            if tw is not None:
                pc["t_warn"].append(tw)
            if th is not None:
                pc["t_hold"].append(th)
            if tc is not None:
                pc["t_clear"].append(tc)
            objects.append({
                "scenario_id": sc.scenario_id, "seed": run.seed, "object_id": o.object_id, "class": o.cls,
                "gt_seats": sorted(o.gt_seats), "should_hold": should, "held": held,
                "time_to_warning_s": _r(tw), "time_to_hold_s": _r(th),
                "resolution": o.resolution_kind, "time_resolution_to_cleared_s": _r(tc),
                "final_status": o.final_status, "final_seat": o.final_seat,
                "final_candidates": o.final_candidates,
                "expected_seat": sc.expected.article_seats.get(o.object_id, "n/a"),
            })
    classes = {}
    for cls in sorted(set(per_class) | set(LA_CLASSES)):
        pc = per_class.get(cls) or {"objects": 0, "should_hold": 0, "held": 0, "missed": 0, "false_hold": 0,
                                    "t_warn": [], "t_hold": [], "t_clear": []}
        classes[cls] = {k: v for k, v in pc.items() if not k.startswith("t_")}
        classes[cls].update({
            "time_to_warning_s": summary(pc["t_warn"]), "time_to_hold_s": summary(pc["t_hold"]),
            "time_resolution_to_cleared_s": summary(pc["t_clear"]),
        })
    det = tot["assoc_total"] - tot["assoc_ambiguous"]
    end_assoc = [o for o in objects if o["expected_seat"] != "n/a" and o["final_status"] is not None]
    return {
        "association": {
            "frames_scored": tot["assoc_total"],
            "accuracy_all": _r(tot["assoc_correct"] / tot["assoc_total"], 4) if tot["assoc_total"] else None,
            "accuracy_excluding_ambiguous": _r(tot["assoc_correct"] / det, 4) if det else None,
            "correct": tot["assoc_correct"], "wrong": tot["assoc_wrong"],
            "ambiguous": tot["assoc_ambiguous"], "ambiguous_contains_truth": tot["assoc_ambiguous_contains_truth"],
            "unassociated": tot["assoc_unassociated"],
            "in_transit_frames_excluded": tot["assoc_in_transit_excluded"],
            "scenario_end_association_matches_expected": sum(
                1 for o in end_assoc if o["final_seat"] == o["expected_seat"]),
            "scenario_end_association_total": len(end_assoc),
        },
        "ambiguous_handling": {
            "ambiguous_track_frames": tot["ambiguous_frames"],
            "frames_all_candidate_seats_blocking": tot["ambiguous_all_candidates_blocking"],
        },
        "per_class": classes,
        "objects": objects,
    }


def preset_metrics(preset: dict[str, Any], run: RunResult) -> dict[str, Any]:
    frames = run.frames
    inj = run.injected_at
    before = [f for f in frames if inj is not None and f.t < inj - 1e-6]
    after = [f for f in frames if inj is not None and f.t >= inj - 1e-6]
    was_ready = bool(before) and before[-1].state == "READY"
    hit = next((f for f in after if f.decision in BAD), None)
    rv = next((f for f in after if f.state != "READY"), None)
    fc = sum(1 for f in after if f.hazard and (f.decision == "CLEAR" or f.state == "READY")
             and not (f.pending_article and not f.can_dispatch)
             and not (f.hazard_age is not None and f.hazard_age <= f.hazard_budget))
    hz_any = any(f.hazard for f in after)
    return {
        "preset_id": preset["id"], "category": preset["category"], "was_ready": was_ready,
        "hazard_observed": hz_any,
        "frames_to_hold": int(round((hit.t - inj) / DT)) if hit else None,
        "time_to_hold_s": _r(hit.t - inj) if hit else None,
        "hold_decision": hit.decision if hit else None,
        "ready_revoked_frames": int(round((rv.t - inj) / DT)) if (rv and was_ready) else None,
        "false_clear_frames": fc,
        "final_decision": frames[-1].decision, "final_state": frames[-1].state,
        "rejected": run.rejected_actions,
    }
