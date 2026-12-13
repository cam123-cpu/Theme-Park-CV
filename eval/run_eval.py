"""ClearToDispatch simulator evaluation.

    python eval/run_eval.py [--scenario ID] [--seeds N] [--out eval/reports] [--no-cv] [--no-presets]

Runs every scenario (or one) for N seeds through the real StationEvaluator + StationStateMachine,
deterministically (no wall clock in the loop), executes scripted operator actions, simulates a
presenter pressing CONFIRM_CLEAR whenever it is offered, and writes eval/reports/latest.json and
latest.html. Exit code 1 if any scenario run fails or any false clear is observed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # eval/ -> "lib" package

from lib import REPO_ROOT, ensure_backend_on_path  # noqa: E402

ensure_backend_on_path()

from lib.harness import run_scenario  # noqa: E402
from lib.metrics import article_metrics, preset_metrics, run_metrics, summary  # noqa: E402
from lib.report import console_table, html_report  # noqa: E402

from app.config import load_ride_config  # noqa: E402
from app.simulator import load_scenarios  # noqa: E402
from app.simulator.faults import FAULT_PRESETS  # noqa: E402

# Presets that are not hazards on their own (resolution) or take effect next cycle by design.
PRESET_NOTES = {
    "move_phone_to_bin_C2-R1-S2": "resolution preset: injected after phone_in_hand_C2-R1-S2",
    "operator_skip_check": "deferred by design: visual check already latched this cycle; judged on truth only",
}


def seeds_for(base: int, n: int) -> list[int]:
    return [base + 101 * i for i in range(n)]


def run_presets(config, scenarios) -> list[dict]:
    out = []
    for p in FAULT_PRESETS:
        pid = p["id"]
        inj = [(10.0, {"type": "inject", "preset_id": pid})]
        if pid == "move_phone_to_bin_C2-R1-S2":
            inj = [(10.0, {"type": "inject", "preset_id": "phone_in_hand_C2-R1-S2"}),
                   (11.0, {"type": "inject", "preset_id": pid})]
        run = run_scenario(config, scenarios, "all_clear", None, duration_s=14.0, injections=inj,
                           hazard_from_faults=pid != "operator_skip_check")
        m = preset_metrics(p, run)
        m["note"] = PRESET_NOTES.get(pid, "")
        out.append(m)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", help="run a single scenario id")
    ap.add_argument("--seeds", type=int, default=3, help="seeds per scenario (default 3)")
    ap.add_argument("--out", default=str(REPO_ROOT / "eval" / "reports"))
    ap.add_argument("--no-cv", action="store_true", help="skip the CV inference bench")
    ap.add_argument("--no-presets", action="store_true", help="skip the fault-preset-from-READY sweep")
    args = ap.parse_args(argv)

    loaded = load_ride_config()
    config = loaded.config
    scenarios = load_scenarios()
    ids = [args.scenario] if args.scenario else sorted(scenarios)
    for sid in ids:
        if sid not in scenarios:
            print(f"unknown scenario {sid!r}; known: {', '.join(sorted(scenarios))}", file=sys.stderr)
            return 2

    runs, pairs = [], []
    for sid in ids:
        sc = scenarios[sid]
        for seed in seeds_for(sc.seed, max(1, args.seeds)):
            r = run_scenario(config, scenarios, sid, seed)
            pairs.append((sc, r))
            runs.append(run_metrics(sc, r))

    by_sc: dict[str, list[dict]] = defaultdict(list)
    for m in runs:
        by_sc[m["scenario_id"]].append(m)
    sc_rows = []
    for sid in ids:
        ms = by_sc[sid]
        th = [m["time_to_hold_s"] for m in ms if m["time_to_hold_s"] is not None]
        tc = [m["time_to_clear_s"] for m in ms if m["time_to_clear_s"] is not None]
        sc_rows.append({
            "scenario_id": sid, "category": scenarios[sid].category,
            "expected_decision": scenarios[sid].expected.decision.value,
            "actual_decisions": "/".join(sorted({m["actual_decision"] for m in ms})),
            "pass": all(m["pass"] for m in ms), "runs": len(ms),
            "false_clear_frames": sum(m["false_clear_frames"] for m in ms),
            "false_holds": sum(int(m["false_hold"]) for m in ms),
            "time_to_hold_s_max": max(th) if th else None,
            "time_to_clear_s_max": max(tc) if tc else None,
            "ready_runs": f"{sum(int(m['ready_at_end']) for m in ms)}/{len(ms)}",
            "extra_blocking_union": sorted({x for m in ms for x in m["extra_blocking"]}),
            "missing_blocking_union": sorted({x for m in ms for x in m["missing_blocking"]}),
        })

    la_pairs = [(sc, r) for sc, r in pairs if sc.category == "loose_article"]
    la_runs = [m for m in runs if m["category"] == "loose_article"]
    la = article_metrics(pairs)
    la.update({
        "scenarios": len({m["scenario_id"] for m in la_runs}),
        "scenarios_passed": sum(1 for r in sc_rows if r["category"] == "loose_article" and r["pass"]),
        "false_clear_frames": sum(m["false_clear_frames"] for m in la_runs),
        "false_holds": sum(int(m["false_hold"]) for m in la_runs),
        "runs": len(la_pairs),
    })

    kinds: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for _, r in pairs:
        for (kind, status), n in r.check_counts.items():
            kinds[kind][status] += n
    check_outcomes = [{"kind": k, **v} for k, v in sorted(kinds.items())]

    presets = [] if (args.no_presets or args.scenario) else run_presets(config, scenarios)
    cv = None
    if not args.no_cv and not args.scenario:
        from lib.cv_bench import run_cv_bench
        cv = run_cv_bench(config)

    proc = [f.processing_ms for _, r in pairs for f in r.frames]
    wall = [f.wall_ms for _, r in pairs for f in r.frames]
    totals = {
        "scenarios": len(sc_rows), "scenarios_passed": sum(int(r["pass"]) for r in sc_rows),
        "runs": len(runs), "runs_passed": sum(int(m["pass"]) for m in runs),
        "false_clear_frames": sum(m["false_clear_frames"] for m in runs),
        "false_clear_strict_frames": sum(m["false_clear_strict_frames"] for m in runs),
        "clear_with_pending_article_refused_frames": sum(m["clear_with_pending_article_refused_frames"] for m in runs),
        "clear_within_detection_budget_frames": sum(m["clear_within_detection_budget_frames"] for m in runs),
        "unsafe_dispatchable_frames": sum(m["unsafe_dispatchable_frames"] for m in runs),
        "false_holds": sum(int(m["false_hold"]) for m in runs),
        "preset_false_clear_frames": sum(p["false_clear_frames"] for p in presets),
        "frames_evaluated": len(proc),
    }
    ok = (totals["runs_passed"] == totals["runs"] and totals["false_clear_frames"] == 0
          and totals["unsafe_dispatchable_frames"] == 0 and totals["preset_false_clear_frames"] == 0)
    report = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "seeds": max(1, args.seeds), "config_hash": loaded.config_hash, "policy_version": config.policy_version,
        "ok": ok, "totals": totals, "scenarios": sc_rows, "runs": runs,
        "latency": {"processing_ms": summary(proc), "wall_ms": summary(wall)},
        "loose_articles": la, "check_outcomes": check_outcomes, "presets": presets, "cv_bench": cv,
        "disclaimer": "Simulator ground truth only; not a CV accuracy claim. Dispatch is simulated.",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out / "latest.html").write_text(html_report(report), encoding="utf-8")
    print(console_table(report))
    print(f"wrote {out / 'latest.json'} and {out / 'latest.html'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
