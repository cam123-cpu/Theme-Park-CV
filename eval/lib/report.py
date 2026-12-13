"""Console table and self-contained HTML report."""

from __future__ import annotations

import html
import json
from typing import Any


def _f(x: Any, nd: int = 2) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def console_table(report: dict[str, Any]) -> str:
    rows = report["scenarios"]
    hdr = f"{'scenario':34} {'exp':6} {'actual':7} {'pass':5} {'FC':>3} {'FH':>3} {'t_hold':>7} {'t_clear':>7} {'READY':>6} extra_blocking"
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        lines.append(
            f"{r['scenario_id'][:34]:34} {r['expected_decision']:6} {r['actual_decisions']:7} "
            f"{('PASS' if r['pass'] else 'FAIL'):5} {r['false_clear_frames']:>3} {r['false_holds']:>3} "
            f"{_f(r['time_to_hold_s_max']):>7} {_f(r['time_to_clear_s_max']):>7} {r['ready_runs']:>6} "
            f"{','.join(r['extra_blocking_union'])[:60]}")
    t = report["totals"]
    lines.append("-" * len(hdr))
    lines.append(
        f"scenarios {t['scenarios_passed']}/{t['scenarios']} pass | runs {t['runs_passed']}/{t['runs']} | "
        f"false clears {t['false_clear_frames']} (strict {t['false_clear_strict_frames']}, "
        f"pending-refused {t['clear_with_pending_article_refused_frames']}, "
        f"within budget {t['clear_within_detection_budget_frames']}) | false holds {t['false_holds']}")
    lat = report["latency"]
    lines.append(
        f"evaluate(): processing_ms p50 {_f(lat['processing_ms']['p50'])} p95 {_f(lat['processing_ms']['p95'])} "
        f"max {_f(lat['processing_ms']['max'])} | wall_ms p50 {_f(lat['wall_ms']['p50'])} "
        f"p95 {_f(lat['wall_ms']['p95'])} max {_f(lat['wall_ms']['max'])}")
    la = report["loose_articles"]
    a = la["association"]
    lines.append(
        f"loose articles: scenarios {la['scenarios_passed']}/{la['scenarios']} pass, false clears "
        f"{la['false_clear_frames']}, false holds {la['false_holds']}, association acc {_f(a['accuracy_all'], 3)} "
        f"(excl. ambiguous {_f(a['accuracy_excluding_ambiguous'], 3)}; ambiguous frames {a['ambiguous']})")
    for cls, c in la["per_class"].items():
        lines.append(
            f"  {cls:18} objects {c['objects']:>3} should_hold {c['should_hold']:>3} held {c['held']:>3} "
            f"missed {c['missed']:>2} false_hold {c['false_hold']:>2} t_hold p50 {_f(c['time_to_hold_s']['p50'])} "
            f"t_clear p50 {_f(c['time_resolution_to_cleared_s']['p50'])}")
    if report.get("presets"):
        bad = [p for p in report["presets"] if p.get("false_clear_frames")]
        lines.append(f"fault presets from READY: {len(report['presets'])} run, false clears in {len(bad)}")
        for p in report["presets"]:
            lines.append(f"  {p['preset_id']:30} hold@{_f(p['frames_to_hold'])} frames ({_f(p['hold_decision'])}) "
                         f"READY revoked@{_f(p['ready_revoked_frames'])} FC {p['false_clear_frames']}")
    cv = report.get("cv_bench") or {}
    if cv.get("skipped"):
        lines.append(f"CV bench: skipped ({cv['skipped']})")
    elif cv:
        d = cv.get("detector_synthetic_frames", {})
        p = cv.get("pipeline_offline_clip", {})
        lv = cv.get("live_video_source", {})
        lines.append(
            f"CV bench ({cv['note']}): detector p50 {_f(d.get('latency_ms', {}).get('p50'))} ms "
            f"(~{_f(d.get('fps'), 1)} fps) | pipeline p50 {_f(p.get('pipeline_ms', {}).get('p50'))} ms | "
            f"live VideoSource {_f(lv.get('achieved_fps'))} fps (cap {_f(lv.get('fps_cap'))})")
    lines.append(f"RESULT: {'PASS' if report['ok'] else 'FAIL'}")
    return "\n".join(lines)


CSS = """
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:24px;color:#1b1f24;background:#fafafa}
h1{font-size:22px} h2{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}
table{border-collapse:collapse;font-size:12.5px;background:#fff;margin:8px 0}
th,td{border:1px solid #d8dde3;padding:4px 7px;text-align:left;vertical-align:top}
th{background:#eef1f4} .pass{color:#0a7a32;font-weight:600} .fail{color:#b3261e;font-weight:700}
.note{background:#fff7e0;border:1px solid #e9d38a;padding:8px 10px;font-size:13px;max-width:980px}
code{font-size:12px} details{margin:6px 0}
"""


def _table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    h = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = []
    for r in rows:
        tds = []
        for c in cols:
            v = r.get(c)
            cls = ""
            if c == "pass":
                cls, v = ("pass", "PASS") if v else ("fail", "FAIL")
            elif isinstance(v, (list, dict)):
                v = json.dumps(v)
            elif isinstance(v, float):
                v = f"{v:.3f}"
            tds.append(f'<td class="{cls}">{html.escape("-" if v is None else str(v))}</td>')
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f"<table><tr>{h}</tr>{''.join(body)}</table>"


def html_report(report: dict[str, Any]) -> str:
    t = report["totals"]
    la = report["loose_articles"]
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>ClearToDispatch evaluation</title>",
        f"<style>{CSS}</style></head><body>",
        "<h1>ClearToDispatch — simulator evaluation report</h1>",
        f"<p>Generated {html.escape(report['generated_at'])} · seeds per scenario: {report['seeds']} · "
        f"config {html.escape(report['config_hash'])} · policy {html.escape(report['policy_version'])}</p>",
        "<div class='note'>Simulated station only (SIMULATED_GROUND_TRUTH observations). These numbers measure the "
        "decision logic against the simulator's own ground truth; they are <b>not</b> computer-vision accuracy "
        "claims. Dispatch is simulated; this is decision support, not a safety system.</div>",
        f"<h2>Result: <span class='{'pass' if report['ok'] else 'fail'}'>{'PASS' if report['ok'] else 'FAIL'}</span></h2>",
        _table([t], list(t.keys())),
        "<h2>Scenarios</h2>",
        _table(report["scenarios"], ["scenario_id", "category", "expected_decision", "actual_decisions", "pass",
                                     "false_clear_frames", "false_holds", "time_to_hold_s_max",
                                     "time_to_clear_s_max", "ready_runs", "extra_blocking_union",
                                     "missing_blocking_union"]),
        "<h2>Runs (per seed)</h2>",
        _table(report["runs"], ["scenario_id", "seed", "pass", "expected_decision", "actual_decision",
                                "final_state", "checkpoints", "missing_blocking", "extra_blocking",
                                "false_clear_frames", "false_clear_strict_frames",
                                "clear_with_pending_article_refused_frames",
                                "clear_within_detection_budget_frames", "unsafe_dispatchable_frames", "false_hold",
                                "fault_injected_t", "time_to_hold_s", "frames_to_hold", "ready_revoked_after_s",
                                "hazard_resolved_t", "time_to_clear_s", "time_to_ready_s", "first_ready_t",
                                "rejected_actions"]),
        "<h2>Latency (StationEvaluator.evaluate)</h2>",
        _table([{"metric": k, **v} for k, v in report["latency"].items()], ["metric", "n", "p50", "p95", "max", "mean"]),
        "<h2>Loose articles</h2>",
        _table([{k: la[k] for k in ("scenarios", "scenarios_passed", "false_clear_frames", "false_holds")}],
               ["scenarios", "scenarios_passed", "false_clear_frames", "false_holds"]),
        _table([la["association"]], list(la["association"].keys())),
        _table([la["ambiguous_handling"]], list(la["ambiguous_handling"].keys())),
        _table([{"class": k, **{kk: (vv if not isinstance(vv, dict) else vv.get("p50")) for kk, vv in v.items()}}
                for k, v in la["per_class"].items()],
               ["class", "objects", "should_hold", "held", "missed", "false_hold", "time_to_warning_s",
                "time_to_hold_s", "time_resolution_to_cleared_s"]),
        "<p>Per-class times are p50 seconds.</p>",
        "<details><summary>Per-object detail</summary>",
        _table(la["objects"], ["scenario_id", "seed", "object_id", "class", "gt_seats", "expected_seat",
                               "final_seat", "final_candidates", "should_hold", "held", "time_to_warning_s",
                               "time_to_hold_s", "resolution", "time_resolution_to_cleared_s", "final_status"]),
        "</details>",
        "<h2>Check outcome counts (frames × checks, by kind)</h2>",
        _table(report["check_outcomes"], ["kind", "PASS", "WARN", "HOLD", "UNKNOWN", "NOT_APPLICABLE", "FAULT"]),
    ]
    if report.get("presets"):
        parts += ["<h2>Fault presets injected from READY (all_clear)</h2>",
                  _table(report["presets"], ["preset_id", "category", "was_ready", "hazard_observed",
                                             "frames_to_hold", "time_to_hold_s", "hold_decision",
                                             "ready_revoked_frames", "false_clear_frames", "final_decision",
                                             "final_state", "rejected"])]
    cv = report.get("cv_bench")
    if cv:
        parts += ["<h2>CV inference bench — synthetic input; no accuracy claim</h2>",
                  f"<pre>{html.escape(json.dumps(cv, indent=2))}</pre>"]
    parts += ["<h2>Metric definitions</h2><p>See <code>eval/reports/README.md</code>.</p></body></html>"]
    return "\n".join(parts)
