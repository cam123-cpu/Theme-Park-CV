"""ClearToDispatch variation & fuzz runner (simulator ground-truth oracle).

    python eval/run_fuzz.py --n 500 --seed 1 [--minutes M] [--out eval/reports] [--workers W]
                            [--max-shrink 12] [--det-sample 0.1]
    python eval/run_fuzz.py --replay eval/reports/fuzz_repros/<file>.yaml [--trace]
    python eval/run_fuzz.py --show-case SEED     # print the generated case as JSON

Generates N random cases (eval/fuzz/generator.py), runs each through the real
SimulatorSource -> StationEvaluator -> StationStateMachine loop in parallel processes, checks the
oracle invariants I1-I6 (eval/fuzz/oracle.py), re-runs a sample in a fresh process pool with a
different PYTHONHASHSEED for determinism (I5), shrinks distinct failures to minimal repros and
writes eval/reports/fuzz_latest.json / fuzz_latest.html plus scenario YAML repros in
eval/reports/fuzz_repros/. Exit code 1 if any safety invariant (I1-I5) failed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import multiprocessing as mp
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # eval/ -> "fuzz" package

from fuzz import REPO_ROOT, ensure_backend_on_path  # noqa: E402

ensure_backend_on_path()

from fuzz import oracle as oracle_mod  # noqa: E402
from fuzz.generator import FuzzCase, generate_case  # noqa: E402
from fuzz.oracle import ALL_INVARIANTS, SAFETY_INVARIANTS  # noqa: E402
from fuzz.report import html_report, load_case_from_file, repro_yaml  # noqa: E402
from fuzz.runner import run_case  # noqa: E402
from fuzz.shrink import shrink_case  # noqa: E402

_W: dict = {}

# Triage notes for known failure signatures (inv, hazard type) -> classification text. Filled in
# after triage; unknown signatures are reported as "untriaged".
TRIAGE: dict[tuple[str, str], str] = {
    ("I4", ""): ("FIXED (DECISIONS #29, D1): CheckTransitions were keyed on status only; a WARN whose "
                 "blocks_dispatch flipped changed the decision CLEAR<->PENDING silently. "
                 "domain/evaluator.py::check_transitions now keys on (status, blocks_dispatch); "
                 "a new I4 is a regression"),
    ("I1", "article_transit"): ("FIXED (DECISIONS #29, D2): container claims are trusted only inside the "
                                "container's zone / associated seat and only at rest; the simulator reports "
                                "a moving item in HAND. A new transit I1 is a regression"),
    ("I2", "article_transit"): "FIXED (DECISIONS #29, D2): see I1 article_transit",
}


def source_fingerprint() -> str:
    import hashlib
    h = hashlib.sha256()
    for base in (REPO_ROOT / "backend" / "app", REPO_ROOT / "eval" / "fuzz", REPO_ROOT / "config"):
        for f in sorted(base.rglob("*")):
            if f.suffix in (".py", ".yaml") and f.is_file():
                h.update(str(f.relative_to(REPO_ROOT)).encode())
                h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def case_seed(base: int, i: int) -> int:
    return base * 100_000 + i


def _init_worker() -> None:
    logging.disable(logging.CRITICAL)
    from app.config import load_ride_config
    from app.simulator import load_scenarios
    _W["config"] = load_ride_config().config
    _W["scenarios"] = load_scenarios()


def _work(job: tuple[str, int, dict | None, bool]) -> dict:
    kind, seed, case_d, det = job
    cfg, scs = _W["config"], _W["scenarios"]
    case = FuzzCase.from_dict(case_d) if case_d else generate_case(seed, cfg, scs)
    t0 = time.perf_counter()
    res = run_case(case, cfg, scs)
    out = {"kind": kind, "seed": seed, "result": res.to_dict(), "wall": time.perf_counter() - t0,
           "elements": case.element_count(), "n_timeline": len(case.timeline), "base": case.base}
    if res.violations or kind != "main":
        out["case"] = case.to_dict()
    if det:  # same-process re-run
        again = run_case(case, cfg, scs)
        out["det_same_process"] = again.trace_hash == res.trace_hash
    return out


def _shrink_job(job: tuple[dict, dict]) -> dict:
    case_d, failure = job
    t0 = time.perf_counter()
    best, rec, runs = shrink_case(FuzzCase.from_dict(case_d), failure, _W["config"], _W["scenarios"])
    return {"case": best.to_dict(), "failure": rec, "runs": runs, "orig_elements": FuzzCase.from_dict(case_d)
            .element_count(), "wall": time.perf_counter() - t0}


def signature(v: dict) -> tuple:
    if v["inv"] in ("I3",):
        return (v["inv"], v["detail"].splitlines()[0][:120])
    if v["inv"] == "I4":
        return (v["inv"], v["detail"].split(" without")[0].split(" ", 1)[0], v["detail"].split(" without")[1])
    return (v["inv"], tuple(v.get("hazard_types") or []), v.get("state"))


def replay(path: Path, show_trace: bool) -> int:
    from app.config import load_ride_config
    from app.simulator import load_scenarios
    logging.disable(logging.CRITICAL)
    cfg, scs = load_ride_config().config, load_scenarios()
    case = load_case_from_file(path)
    res = run_case(case, cfg, scs, keep_trace=show_trace)
    if show_trace and res.trace:
        for row in res.trace:
            print(row)
    print(json.dumps({k: res.to_dict()[k] for k in ("violations", "dispatches", "ready_frames", "liveness",
                                                    "trace_hash")}, indent=2, default=str))
    return 1 if res.safety_violations() else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=None, help="time budget for the main pass")
    ap.add_argument("--out", default=str(REPO_ROOT / "eval" / "reports"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--max-shrink", type=int, default=12)
    ap.add_argument("--det-sample", type=float, default=0.1, help="fraction re-run for I5 in a fresh pool")
    ap.add_argument("--strict-transit", action="store_true",
                    help="K=1 for articles in transit (the default since DECISIONS #29; kept for compatibility)")
    ap.add_argument("--lenient-transit", action="store_true",
                    help="old transit allowance K=10 (caught by the frame after arrival)")
    ap.add_argument("--replay", type=Path)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--show-case", type=int)
    args = ap.parse_args(argv)

    if args.strict_transit and args.lenient_transit:
        ap.error("--strict-transit and --lenient-transit are mutually exclusive")
    if args.lenient_transit:
        os.environ["FUZZ_LENIENT_TRANSIT"] = "1"
    else:
        os.environ.pop("FUZZ_LENIENT_TRANSIT", None)
    if args.replay:
        return replay(args.replay, args.trace)
    if args.show_case is not None:
        from app.config import load_ride_config
        from app.simulator import load_scenarios
        print(json.dumps(generate_case(args.show_case, load_ride_config().config, load_scenarios()).to_dict(),
                         indent=2))
        return 0

    t_start = time.time()
    deadline = t_start + args.minutes * 60 if args.minutes else None
    det_rng = random.Random(args.seed)
    seeds = [case_seed(args.seed, i) for i in range(args.n)]
    det_set = {s for s in seeds if det_rng.random() < args.det_sample}
    results: list[dict] = []
    ctx = mp.get_context("spawn")
    fp_start = source_fingerprint()
    print(f"fuzz: {args.n} cases, {args.workers} workers, budget {args.minutes} min", flush=True)
    # I5 across processes: a second pool (started with a different PYTHONHASHSEED) re-runs the
    # sampled cases *concurrently* with the main pass, so both runs see the same code.
    det_workers = max(1, args.workers // 3)
    main_workers = max(1, args.workers - det_workers)
    old = os.environ.get("PYTHONHASHSEED")
    os.environ["PYTHONHASHSEED"] = str(random.Random(args.seed + 99).randrange(1, 2**31))
    det_pool = ctx.Pool(det_workers, initializer=_init_worker)
    if old is None:
        os.environ.pop("PYTHONHASHSEED", None)
    else:
        os.environ["PYTHONHASHSEED"] = old
    det_async = {s: det_pool.apply_async(_work, (("det", s, None, False),)) for s in seeds if s in det_set}
    det_pool.close()
    with ctx.Pool(main_workers, initializer=_init_worker) as pool:
        jobs = (("main", s, None, s in det_set) for s in seeds)
        for k, out in enumerate(pool.imap_unordered(_work, jobs, chunksize=2), 1):
            results.append(out)
            if k % 100 == 0:
                bad = sum(1 for r in results if any(v["inv"] in SAFETY_INVARIANTS for v in r["result"]["violations"]))
                print(f"  {k}/{args.n} cases, {bad} safety failures, {time.time() - t_start:.0f}s", flush=True)
            if deadline and time.time() > deadline:
                print("  time budget reached; stopping main pass", flush=True)
                pool.terminate()
                break
    main_wall = time.time() - t_start
    done_seeds = {r["seed"] for r in results}
    det_results = {}
    for s, a in det_async.items():
        if s not in done_seeds:
            continue
        try:
            det_results[s] = a.get(timeout=max(60.0, 600.0 if deadline is None else 300.0))["result"]["trace_hash"]
        except Exception:  # noqa: BLE001 - timed out / pool problem: not a determinism verdict
            pass
    det_pool.terminate()
    det_jobs = [r for r in results if r["seed"] in det_results]
    fp_end = source_fingerprint()
    code_changed = fp_start != fp_end
    if code_changed:
        print("  WARNING: backend/eval sources changed during the run; I5 verdicts are inconclusive", flush=True)
    for r in results:
        res = r["result"]
        mism = []
        if r.get("det_same_process") is False:
            mism.append("same-process re-run differs")
        if r["seed"] in det_results and det_results[r["seed"]] != res["trace_hash"]:
            mism.append("re-run in a fresh process (different PYTHONHASHSEED) differs")
        if mism and code_changed:
            res.setdefault("i5_inconclusive", mism)
        elif mism:
            res["violations"].append({"inv": "I5", "t": None, "detail": "; ".join(mism), "hazards": [],
                                      "hazard_types": [], "state": None})
            res["violation_frames"]["I5"] = 1
            if "case" not in r:
                from app.config import load_ride_config
                from app.simulator import load_scenarios
                r["case"] = generate_case(r["seed"], load_ride_config().config, load_scenarios()).to_dict()

    # aggregate
    inv = {k: {"cases": 0, "frames": 0} for k in ALL_INVARIANTS}
    sigs: dict[tuple, list[dict]] = defaultdict(list)
    for r in results:
        for v in r["result"]["violations"]:
            inv[v["inv"]]["cases"] += 1
            inv[v["inv"]]["frames"] += r["result"]["violation_frames"].get(v["inv"], 0)
            sigs[signature(v)].append({"r": r, "v": v})

    # shrink distinct signatures (smallest original case first)
    picks = []
    for sig, lst in sorted(sigs.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
        lst.sort(key=lambda x: x["r"]["elements"])
        picks.append((sig, lst[0], len(lst)))
    picks = sorted(picks, key=lambda p: (p[0][0] == "I6", -p[2]))[: args.max_shrink]
    repros = []
    if picks:
        repro_dir = Path(args.out) / "fuzz_repros"
        repro_dir.mkdir(parents=True, exist_ok=True)
        print(f"shrinking {len(picks)} distinct failure signature(s)...", flush=True)
        with ctx.Pool(args.workers, initializer=_init_worker) as pool:
            outs = pool.map(_shrink_job, [(p[1]["r"]["case"], p[1]["v"]) for p in picks])
        from app.config import load_ride_config
        from app.simulator import load_scenarios
        scs = load_scenarios()
        _ = load_ride_config()
        for (sig, _pick, count), out in zip(picks, outs, strict=True):
            case = FuzzCase.from_dict(out["case"])
            fail = out["failure"]
            rid = f"fuzz_{fail['inv'].lower()}_{case.seed}"
            path = repro_dir / f"{rid}.yaml"
            path.write_text(repro_yaml(case, fail, scs, rid), encoding="utf-8")
            key = (fail["inv"], ",".join(fail.get("hazard_types") or []))
            repros.append({
                "id": rid, "inv": fail["inv"], "seed": case.seed, "cases_with_signature": count,
                "signature": [str(x) for x in sig], "elements": case.element_count(),
                "orig_elements": out["orig_elements"], "shrink_runs": out["runs"],
                "hazard_types": fail.get("hazard_types") or [], "path": _rel(path),
                "detail": str(fail.get("detail", ""))[:1500], "failure": fail, "case": out["case"],
                "classification": TRIAGE.get(key, "untriaged"),
            })

    # coverage
    act_phase: dict[str, Counter] = defaultdict(Counter)
    act_out: dict[str, Counter] = defaultdict(Counter)
    after: dict[str, Counter] = defaultdict(Counter)
    ops: dict[str, dict] = {}
    hz = Counter()
    states, decisions = Counter(), Counter()
    phases_seen = set()
    live = Counter()
    residual = Counter()
    gen = Counter()
    for r in results:
        res = r["result"]
        for a, ph, outc, n in res["coverage_actions"]:
            act_phase[a][ph] += n
            act_out[a][outc] += n
            phases_seen.add(ph)
        for a, d, n in res["coverage_after"]:
            after[a][d] += n
        for typ, st, outc, n in res["coverage_operator"]:
            o = ops.setdefault(typ, {"states": Counter()})
            o[outc] = o.get(outc, 0) + n
            o["states"][st] += n
        hz.update(res["coverage_hazards"])
        states.update(res["states_seen"])
        decisions.update(res["decisions_seen"])
        live[res["liveness"]] += 1
        for h in res.get("recovery_residual") or []:
            residual[oracle_mod.hazard_type(h)] += 1
        gen[f"base={r['base']}"] += 1
        gen["timeline_events_total"] += r["n_timeline"]
    phase_order = ["BOARDING", "GATES_CLOSING", "OPERATOR_CHECK", "READY_WAIT", "DISPATCHED", "RETURNING",
                   "UNLOADING"]
    phases = [p for p in phase_order if p in phases_seen] + sorted(phases_seen - set(phase_order))
    totals = {
        "cases": len(results), "frames": sum(r["result"]["frames"] for r in results),
        "evaluations": sum(r["result"]["evaluations"] for r in results),
        "dispatches": sum(r["result"]["dispatches"] for r in results),
        "ready_frames": sum(r["result"]["ready_frames"] for r in results),
        "cycles_completed": sum(r["result"]["cycles"] for r in results),
        "operator_suppressed_ready_frames": sum(r["result"]["operator_suppressed_ready_frames"] for r in results),
        "safety_failures": sum(1 for r in results if any(v["inv"] in SAFETY_INVARIANTS
                                                         for v in r["result"]["violations"])),
        "liveness": dict(live), "recovery_residual_hazard_types": dict(residual),
        "strict_transit": not args.lenient_transit, "determinism_checked": len(det_jobs),
        "source_fingerprint_start": fp_start, "source_fingerprint_end": fp_end,
        "code_changed_during_run": code_changed,
        "i5_inconclusive_cases": sum(1 for r in results if r["result"].get("i5_inconclusive")),
        "wall_s": round(time.time() - t_start, 1), "main_pass_wall_s": round(main_wall, 1),
        "mean_case_wall_s": round(sum(r["wall"] for r in results) / max(1, len(results)), 3),
    }
    rep = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"), "seed": args.seed, "n_requested": args.n,
        "workers": args.workers, "totals": totals, "invariants": inv, "repros": repros,
        "failing_seeds": {k: sorted({x["r"]["seed"] for x in lst})[:50] for k, lst in
                          ((" / ".join(map(str, s)), lst) for s, lst in sigs.items())},
        "coverage": {
            "sim_phases": phases, "actions_by_phase": {a: dict(c) for a, c in act_phase.items()},
            "action_outcomes": {a: dict(c) for a, c in act_out.items()},
            "decision_after_action": {a: dict(c) for a, c in after.items()},
            "operator": {k: {**{kk: vv for kk, vv in v.items() if kk != "states"}, "states": dict(v["states"])}
                         for k, v in ops.items()},
            "hazard_frames": dict(hz), "states": dict(states), "decisions": dict(decisions),
        },
        "generator": dict(gen),
        "oracle_doc": oracle_mod.__doc__,
        "disclaimer": "Simulator ground truth only; dispatch is simulated. Not a certification or a CV accuracy claim.",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fuzz_latest.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    (out / "fuzz_latest.html").write_text(html_report(rep), encoding="utf-8")
    print(json.dumps({"totals": totals, "invariants": inv}, indent=2))
    for rp in repros:
        print(f"  repro {rp['id']}: {rp['inv']} {rp['hazard_types']} {rp['elements']} elements -> {rp['path']}")
    print(f"wrote {out / 'fuzz_latest.json'} and {out / 'fuzz_latest.html'}")
    return 1 if totals["safety_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
