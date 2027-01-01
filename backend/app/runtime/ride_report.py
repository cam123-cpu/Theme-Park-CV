"""The ride report: one page with what a park wants to know about a day. Made from counts only (runtime/ride_log.py and
the tables of scripts/ride_watch.py), so nothing about a person can be in it.

Camera, recorded clips and the simulator are never added up together."""

from __future__ import annotations

import csv
import html
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MOST_DAYS = 31
CSS = (
    "body{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:32px auto;padding:0 16px;color:#111}"
    "table{border-collapse:collapse;width:100%;margin:8px 0 28px}th,td{border-bottom:1px solid #ccc;padding:6px 10px;text-align:right}"
    "th:first-child,td:first-child{text-align:left}.practice{background:#f2b03c;padding:2px 8px;font-weight:700}small{color:#555}"
)


@dataclass(frozen=True)
class Totals:
    rides: int
    people: int
    unsure: int
    seats: int  # all seats that were sent off, full or empty
    gap: float | None  # typical seconds from one ride to the next
    seconds: float | None  # typical length of a ride


def totals(rows: list[dict[str, Any]]) -> Totals:
    """``rows``: rides of one group. The typical values are medians: one long break does not change them."""
    by_run: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_run[r["run_id"]].append(r["started_at"])
    gaps = [b - a for starts in by_run.values() for a, b in zip(sorted(starts), sorted(starts)[1:], strict=False)]
    lengths = [r["seconds"] for r in rows if r["seconds"] is not None]
    return Totals(
        len(rows), sum(r["people"] for r in rows), sum(r["seats_unsure"] for r in rows), sum(r["seats"] for r in rows),
        statistics.median(gaps) if gaps else None, statistics.median(lengths) if lengths else None,
    )  # fmt: skip


def _range(low: float, high: float, end: str = "") -> str:
    a, b = f"{low:.0f}", f"{high:.0f}"
    return f"{a}{end}" if a == b else f"{a} to {b}{end}"


def _length(s: float | None) -> str:
    return "–" if s is None else f"{s:.0f} s" if s < 120 else f"{s / 60:.1f} min"


def cells(t: Totals) -> list[str]:
    full = _range(100 * t.people / t.seats, 100 * (t.people + t.unsure) / t.seats, " %") if t.seats else "–"
    return [str(t.rides), _range(t.people, t.people + t.unsure), full, _length(t.gap), _length(t.seconds)]


def _table(first: str, rows: list[tuple[str, list[str]]], heads: list[str]) -> str:
    def line(tag: str, values: list[str]) -> str:
        return "<tr>" + "".join(f"<{tag}>{html.escape(v)}</{tag}>" for v in values) + "</tr>"

    return "<table>" + line("th", [first, *heads]) + "".join(line("td", [n, *c]) for n, c in rows) + "</table>"


HEADS = ["Rides", "People", "Seats filled", "Time between rides", "Length of a ride"]


def read_passes(folder: Path) -> list[dict[str, Any]]:
    """Every line of the camera beside the track: a pass, or how often it was not sure, or how long it could not see. Practice clips and broken lines stay out."""
    out = []
    for f in sorted(folder.glob("*.csv")):
        try:
            with f.open(newline="", encoding="utf-8") as h:
                for row in csv.DictReader(h):
                    if row.get("source") == "camera" and row.get("when"):
                        try:
                            shake = float(row.get("shake_px") or "nan")
                            time.strptime(row["when"], "%Y-%m-%d %H:%M:%S")
                            unsure, blind = int(row.get("unsure") or 0), float(row.get("not_watched_s") or 0)
                            if not (0 <= unsure < 1e6 and 0 <= blind < 1e6):
                                raise ValueError("no such number")
                        except ValueError:
                            continue
                        out.append({
                            "name": f.stem, "day": row["when"][:10], "shake": None if shake != shake else shake,
                            "passes": int(bool(row.get("pass"))), "unsure": unsure, "blind": blind,
                        })  # fmt: skip
        except (OSError, UnicodeDecodeError, csv.Error):
            continue
    return out


def report_html(rides: list[dict[str, Any]], passes: list[dict[str, Any]], now: float) -> str:
    def day(t: float) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(t))

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rides:
        groups[(r["source"], str(r["ride_name"]))].append(r)
    out = []
    for (source, name), rows in sorted(groups.items(), key=lambda g: (g[0][0] != "camera", g[0])):
        out.append(f"<h2>{html.escape(name)}</h2>")
        if source != "camera":
            out.append(f'<p><span class="practice">PRACTICE: {html.escape(source)}, not a real ride</span></p>')
        days: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            days[day(r["started_at"])].append(r)
        newest = sorted(days, reverse=True)
        out.append(_table("Day", [(d, cells(totals(days[d]))) for d in newest[:MOST_DAYS]], HEADS))
        hours: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in days[newest[0]]:
            hours[time.localtime(r["started_at"]).tm_hour].append(r)
        out.append(f"<h3>{newest[0]}, hour by hour</h3>")
        out.append(_table("Hour", [(f"{h:02d}:00", cells(totals(hours[h]))) for h in sorted(hours)], HEADS))
    if not rides:
        out.append("<p>No ride was sent off yet.</p>")
    if passes:
        by: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for p in passes:
            by[(p["day"], p["name"])].append(p)
        rows_ = []
        for (d, n), all_ in sorted(by.items(), reverse=True)[:MOST_DAYS]:
            known = [p["shake"] for p in all_ if p["shake"] is not None]
            px = [f"{statistics.median(known):.2f} px", f"{max(known):.2f} px"] if known else ["–", "–"]
            sure, maybe, blind = (sum(p[k] for p in all_) for k in ("passes", "unsure", "blind"))
            rows_.append((f"{d} {n}", [_range(sure, sure + maybe), _length(blind) if blind >= 1 else "–", *px]))
        out.append("<h2>Passes counted beside the track</h2>" + _table("Day and ride", rows_, ["Passes", "Could not see the track", "Typical shake", "Largest shake"]))
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Ride report</title>'
        f"<style>{CSS}</style></head><body><h1>Ride report</h1><p><small>Made {time.strftime('%Y-%m-%d %H:%M', time.localtime(now))}. "
        "Counts only, nothing about a person. “3 to 5” means that the app was not sure about two of them. Times are the typical "
        "(middle) value. This is no safety report and replaces no inspection.</small></p>" + "".join(out) + "</body></html>"
    )
