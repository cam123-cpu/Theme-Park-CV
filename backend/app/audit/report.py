"""Self-contained, printable HTML audit report (no external assets).

All text is HTML-escaped after invisible/format characters (Unicode category Cf, e.g. bidi
overrides U+202A-202E and U+2066-2069, zero-width U+200B-200F, U+061C, U+FEFF) and control
characters other than tab/newline are replaced by visible escapes such as ``⟨U+202E⟩``, so
text cannot be visually reordered or hidden. Cells use ``white-space: pre-wrap`` so newlines
in operator reasons are shown, not collapsed. Holds, dispatches and the final state are
derived from the audit events and cross-checked against the stored run summary.
"""

from __future__ import annotations

import time
import unicodedata
from html import escape as _html_escape
from typing import Any

from .export import DISCLAIMER, OPERATOR_ID_LABEL
from .verification import derive_facts


def visible(text: str) -> str:
    """Replace Unicode format (Cf) and control (Cc, except tab/newline) characters with ⟨U+XXXX⟩."""
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Cf" or (cat == "Cc" and ch not in "\t\n") or ch in "\u2028\u2029":
            out.append(f"\u27e8U+{ord(ch):04X}\u27e9")
        else:
            out.append(ch)
    return "".join(out)


def escape(text: Any, quote: bool = True) -> str:
    return _html_escape(visible(str(text)), quote=quote)

TIMELINE_TYPES = {
    "RUN_STARTED",
    "RUN_ENDED",
    "CONFIG_LOADED",
    "SCENARIO_LOADED",
    "DECISION_CHANGED",
    "STATE_TRANSITION",
    "DISPATCH",
    "CYCLE_EVENT",
    "FAULT_INJECTED",
    "FAULT_CLEARED",
    "SYSTEM_HEALTH",
    "OPERATOR_ACTION",
    "OPERATOR_ACTION_REJECTED",
}
MAX_CHECK_ROWS = 500

CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:#111;background:#fff;margin:24px;
font-size:13px;line-height:1.4}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;border-bottom:2px solid #222;padding-bottom:2px;margin-top:28px}
.disclaimer{border:2px solid #b00;background:#fff4f4;color:#700;padding:8px 12px;font-weight:600;margin:12px 0}
table{border-collapse:collapse;width:100%;margin:8px 0}th,td{border:1px solid #bbb;padding:3px 6px;
text-align:left;vertical-align:top;white-space:pre-wrap;overflow-wrap:anywhere}th{background:#eee}tr.override td{background:#fff3cd;font-weight:600}
tr.rejected td{background:#f3f3f3;color:#555}tr.hold td:nth-child(2){color:#a00;font-weight:600}
.src{font-family:ui-monospace,Consolas,monospace;font-size:11px;border:1px solid #888;padding:0 3px;
border-radius:3px;white-space:nowrap}.ok{color:#060;font-weight:700}.bad{color:#b00;font-weight:700}
dl{display:grid;grid-template-columns:max-content auto;gap:2px 16px}dt{font-weight:600}dd{margin:0;
white-space:pre-wrap}.warn{color:#8a5a00;font-weight:600}
.mono{font-family:ui-monospace,Consolas,monospace;font-size:11px;word-break:break-all}
@media print{body{margin:8mm}h2{page-break-after:avoid}tr{page-break-inside:avoid}}
"""


def _fmt_time(t: float | None) -> str:
    if t is None:
        return "—"
    ms = int(round((t - int(t)) * 1000)) % 1000
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) + f".{ms:03d}"


def _rel(t: float, t0: float) -> str:
    return f"+{t - t0:.1f}s"


def _conf(v: Any) -> str:
    return f"{float(v):.2f}" if isinstance(v, (int, float)) else "—"


def _src(label: str) -> str:
    return f'<span class="src">{escape(label)}</span>'


def _table(headers: list[str], rows: list[str], empty: str) -> str:
    if not rows:
        return f"<p><em>{escape(empty)}</em></p>"
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _event_row(e: dict[str, Any], t0: float, cls: str = "") -> str:
    data = e.get("data") or {}
    snap = e.get("snapshot_id")
    return (
        f'<tr class="{cls}"><td>{escape(_fmt_time(e["timestamp"]))}<br><small>{_rel(e["timestamp"], t0)}'
        f"</small></td><td>{escape(e['event_type'])}</td><td>{_src(e['source'])}</td>"
        f"<td>{_conf(data.get('confidence'))}</td><td>{escape(e['summary'])}"
        + (f"<br><small>evidence: {escape(snap)}</small>" if snap else "")
        + "</td></tr>"
    )


def render_html_report(export: dict[str, Any]) -> str:
    run = export["run"]
    events: list[dict[str, Any]] = export["events"]
    chain = export["chain_verification"]
    t0 = float(run.get("started_at") or (events[0]["timestamp"] if events else 0.0))
    headers = ["Timestamp", "Event", "Evidence source", "Confidence", "Summary"]
    title = f"ClearToDispatch audit report — {run['run_id']}"
    facts = derive_facts(events)

    def derived(label: str, value: Any, claimed: Any) -> str:
        text = f"{value} (from audit events)"
        if claimed is not None and claimed != value:
            text += f" — MISMATCH: run summary says {claimed}"
        return text

    summary_items = [
        ("Run id", run["run_id"]),
        ("Mode", run["mode"]),
        ("Scenario", run.get("scenario_id") or "—"),
        ("Video source", run.get("video_source") or "—"),
        ("Started", _fmt_time(run.get("started_at"))),
        ("Ended", _fmt_time(run.get("ended_at")) if run.get("ended_at") else "still running"),
        ("Frames", run.get("frames")),
        ("Events", len(events)),
        ("Simulated dispatches", derived("dispatches", facts["dispatches"], run.get("dispatches"))),
        ("Holds", derived("holds", facts["holds"], run.get("holds"))),
        ("Final state", derived("final state", facts["final_state"] or "—", run.get("final_state"))
         if facts["final_state"] is not None else (run.get("final_state") or "—") + " (run summary; no audited transition)"),
        ("Config hash", export.get("config_hash")),
        ("Config version", (export.get("config") or {}).get("config_version", "—")),
        ("Policy version", (export.get("config") or {}).get("policy_version", "—")),
        ("Source version", run.get("source_version")),
    ]
    summary_html = "<dl>" + "".join(
        f"<dt>{escape(k)}</dt><dd>{escape(str(v))}</dd>" for k, v in summary_items
    ) + "</dl>"

    timeline = [
        _event_row(e, t0, "hold" if (e.get("data") or {}).get("to") in ("HOLD", "FAULT") else "")
        for e in events
        if e["event_type"] in TIMELINE_TYPES
    ]

    hold_rows = []
    for e in events:
        d = e.get("data") or {}
        if e["event_type"] in ("DECISION_CHANGED", "STATE_TRANSITION") and d.get("to") in ("HOLD", "FAULT"):
            reasons = d.get("reasons") or ([d["reason"]] if d.get("reason") else [])
            blocking = d.get("blocking") or []
            detail = escape("; ".join(str(r) for r in reasons) or e["summary"])
            if blocking:
                detail += f"<br><small>checks: {escape(', '.join(str(b) for b in blocking))}</small>"
            hold_rows.append(
                f"<tr><td>{escape(_fmt_time(e['timestamp']))}</td><td>{escape(e['event_type'])} → "
                f"{escape(str(d.get('to')))}</td><td>{_src(e['source'])}</td><td>{_conf(d.get('confidence'))}"
                f"</td><td>{detail}</td></tr>"
            )

    op_rows = []
    for e in events:
        if e["event_type"] not in ("OPERATOR_ACTION", "OPERATOR_ACTION_REJECTED"):
            continue
        d = e.get("data") or {}
        action = d.get("action") or {}
        cls = "rejected" if e["event_type"] == "OPERATOR_ACTION_REJECTED" else ""
        if action.get("action_type") == "OVERRIDE" and not cls:
            cls = "override"
        op_rows.append(
            f'<tr class="{cls}"><td>{escape(_fmt_time(e["timestamp"]))}</td>'
            f"<td>{escape(str(action.get('action_type', '')))}"
            + (" (OVERRIDE)" if cls == "override" else "")
            + f"</td><td>{_src(e['source'])}</td><td>{escape(str(action.get('operator_id', '')))}</td>"
            f"<td>{escape(str(action.get('target_id') or '—'))}</td>"
            f"<td>{escape(str(action.get('reason') or '—'))}</td>"
            f"<td>{'REJECTED' if cls == 'rejected' else 'accepted'}: {escape(str(d.get('message', '')))}"
            f"</td></tr>"
        )

    art_rows = [
        _event_row(e, t0) for e in events if e["event_type"] == "ARTICLE_TRANSITION"
    ]
    health_rows = [
        _event_row(e, t0)
        for e in events
        if e["event_type"] in ("SYSTEM_HEALTH", "FAULT_INJECTED", "FAULT_CLEARED")
    ]
    check_events = [e for e in events if e["event_type"] == "CHECK_TRANSITION"]
    check_rows = [_event_row(e, t0) for e in check_events[:MAX_CHECK_ROWS]]
    check_note = (
        f"<p><em>Showing first {MAX_CHECK_ROWS} of {len(check_events)} check transitions; "
        f"see export.json for all.</em></p>"
        if len(check_events) > MAX_CHECK_ROWS
        else ""
    )

    status = chain.get("status")
    if status == "disabled":
        chain_html = (
            f'<p class="bad">NOT VERIFIED — hash chaining was disabled in this configuration '
            f'(audit.hash_chain = false); {chain["event_count"]} events cannot be checked for tampering.</p>'
        )
    elif status == "unverifiable":
        chain_html = (
            f'<p class="bad">NOT VERIFIED — {escape(str(chain.get("message") or "unverifiable (key missing)"))}. '
            f'{chain["event_count"]} events; the audit key is needed to check them.</p>'
        )
    elif status == "legacy_unkeyed":
        chain_html = (
            f'<p class="warn">LEGACY UNKEYED — NOT VERIFIED — {chain["event_count"]} events, chain internally '
            "consistent, but it is not keyed: anyone with database write access could have recomputed it.</p>"
        )
    elif status == "unverified_tail":
        chain_html = (
            f'<p class="warn">NOT FULLY VERIFIED — {escape(str(chain.get("message") or ""))} '
            f'({chain["event_count"]} events)</p>'
        )
    elif chain["ok"]:
        chain_html = (
            f'<p class="ok">VERIFIED — {chain["event_count"]} events, keyed hash chain intact'
            + (", signed manifest valid" if chain.get("manifest_status") == "valid" else "")
            + ".</p>"
        )
    else:
        chain_html = (
            f'<p class="bad">FAILED — chain broken at seq {escape(str(chain["first_bad_seq"]))}. '
            f"Events from this point may have been altered or removed.</p>"
            if chain.get("first_bad_seq") is not None
            else '<p class="bad">FAILED — the stored run does not match its signed records.</p>'
        )
        problems = chain.get("problems") or []
        if problems:
            chain_html += "<ul>" + "".join(f"<li>{escape(str(p))}</li>" for p in problems) + "</ul>"
    warnings = chain.get("warnings") or []
    if warnings:
        chain_html += '<ul class="warn">' + "".join(f"<li>{escape(str(w))}</li>" for w in warnings) + "</ul>"
    chain_html += (
        f'<p>Algorithm: {escape(chain["algorithm"])}</p>'
        f'<p>Last hash: <span class="mono">{escape(str(chain.get("last_hash")))}</span></p>'
    )

    flags = export.get("unsafe_config_flags") or []
    flags_banner = (
        '<div class="disclaimer"><strong>Unsafe configuration flags were set for this run:</strong> '
        + escape(", ".join(str(f) for f in flags)) + "</div>"
        if flags
        else ""
    )
    limitations = "".join(f"<li>{escape(x)}</li>" for x in export.get("limitations", []))
    confirm_banner = (
        '<div class="disclaimer"><strong>Operator confirmation was DISABLED in this configuration.</strong> '
        "A CLEAR decision could reach READY without an operator confirming it.</div>"
        if export.get("operator_confirmation_required") is False
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{escape(title)}</title>
<style>{CSS}</style></head><body>
<h1>{escape(title)}</h1>
<div class="disclaimer">{escape(DISCLAIMER)}</div>{confirm_banner}{flags_banner}
<p>Generated {escape(_fmt_time(export.get('exported_at')))}. Every row shows the evidence source:
{_src('SIMULATED_GROUND_TRUTH')} simulator, {_src('MODEL_INFERENCE')} camera model,
{_src('OPERATOR_CONFIRMED')} human operator, {_src('SYSTEM_HEALTH')} system.</p>
<h2>1. Run summary</h2>{summary_html}
<h2>2. Decision timeline</h2>{_table(headers, timeline, 'No decision events recorded.')}
<h2>3. Holds and faults with reasons</h2>
{_table(['Timestamp', 'Change', 'Evidence source', 'Confidence', 'Reasons'], hold_rows, 'No holds recorded.')}
<h2>4. Operator actions</h2><p>Overrides are highlighted. Rejected actions are listed with the reason.</p>
{_table(['Timestamp', 'Action', 'Evidence source', OPERATOR_ID_LABEL, 'Target', 'Reason', 'Outcome'], op_rows,
        'No operator actions recorded.')}
<h2>5. Loose-article history</h2>{_table(headers, art_rows, 'No loose-article transitions recorded.')}
<h2>6. System health and faults</h2>{_table(headers, health_rows, 'No health events recorded.')}
<h2>7. Check transitions</h2>{check_note}{_table(headers, check_rows, 'No check transitions recorded.')}
<h2>8. Audit chain verification</h2>{chain_html}
<h2>9. Limitations</h2><div class="disclaimer">{escape(DISCLAIMER)}</div><ul>{limitations}</ul>
</body></html>
"""
