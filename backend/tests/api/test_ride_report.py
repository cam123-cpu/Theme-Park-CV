"""The ride report, with numbers worked out by hand."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from app.api import routes_ride_watch as rw
from app.main import AppSettings, create_app
from app.runtime.ride_report import cells, read_passes, report_html, totals

T0 = time.mktime((2027, 1, 1, 10, 0, 0, 0, 0, -1))


def ride(at, people=2, unsure=0, seats=4, seconds=60.0, source="camera", run="r", name="Coaster"):
    return {"run_id": run, "started_at": T0 + at, "ride_name": name, "source": source, "people": people,
            "seats_unsure": unsure, "seats": seats, "seconds": seconds}  # fmt: skip


def test_the_numbers_of_a_day():
    # gaps: 180, 180 and one lunch break of an hour. 2+4+3+1 people on 16 seats.
    t = totals([ride(0, 2), ride(180, 4), ride(360, 3), ride(3960, 1, seconds=None)])
    assert cells(t) == ["4", "10", "62 %", "3.0 min", "60 s"]


def test_an_unsure_seat_gives_a_range_and_two_runs_give_no_gap():
    t = totals([ride(0, 2, unsure=1, run="a"), ride(7200, 2, run="b")])
    assert cells(t) == ["2", "4 to 5", "50 to 62 %", "–", "60 s"]


def test_practice_is_never_added_to_the_camera():
    page = report_html([ride(0), ride(60, 9, source="simulator")], [], T0)
    real, practice = page.split("PRACTICE: simulator")
    assert real.count("<h2>Coaster</h2>") == 2 and "<td>1</td><td>2</td>" in real and "<td>1</td><td>9</td>" in practice


def test_hours_and_days():
    page = report_html([ride(0), ride(3600), ride(3700), ride(-86400)], [], T0)
    assert "<td>2026-12-31</td><td>1</td>" in page and "<td>2027-01-01</td><td>3</td>" in page
    assert "<td>10:00</td><td>1</td>" in page and "<td>11:00</td><td>2</td>" in page


def test_a_name_cannot_put_code_on_the_page():
    page = report_html([ride(0, name="<script>x</script>")], [{"name": "<b>", "day": "2027-01-01", "shake": 1.0, "passes": 1, "unsure": 0, "blind": 0}], T0)
    assert "<script>" not in page and "<b>" not in page


def test_passes_come_from_the_camera_only(tmp_path):
    (tmp_path / "coaster.csv").write_text(
        "when,source,pass,seconds,shake_px\n2027-01-01 10:00:00,camera,1,1.0,0.5\n2027-01-01 10:02:00,camera,2,1.0,\n"
        "2027-01-01 10:04:00,camera,3,1.0,0.9\n2027-01-01 10:04:00,clip,1,1.0,9\nhalf a line"
    )
    (tmp_path / "bad.csv").write_bytes(b"\xff\xfe\x00")
    page = report_html([], read_passes(tmp_path), T0)
    assert "<td>2027-01-01 coaster</td><td>3</td><td>–</td><td>0.70 px</td><td>0.90 px</td>" in page and "No ride was sent off yet" in page


def test_doubt_beside_the_track_reaches_the_report(tmp_path):
    (tmp_path / "coaster.csv").write_text(
        "when,source,pass,seconds,shake_px,picture,unsure,not_watched_s\n2027-01-01 10:00:00,camera,1,1.0,0.5,1280x720,,\n"
        "2027-01-01 10:02:00,camera,,,,1280x720,2,\n2027-01-01 10:04:00,camera,,,,1280x720,,90\n2027-01-01 10:05:00,camera,,,,1280x720,,nan\n"
    )
    page = report_html([], read_passes(tmp_path), T0)
    assert "<td>1 to 3</td><td>90 s</td><td>0.50 px</td>" in page


def test_the_page_opens(tmp_path, monkeypatch):
    monkeypatch.setattr(rw, "FOLDER", tmp_path)
    app = create_app(AppSettings(db_path=":memory:", autostart=False, loop_enabled=False))
    with TestClient(app) as c:
        app.state.ctx.db.insert_ride("r", 1, T0, "Coaster", "camera", 2, 0, 4)
        r = c.get("/api/rides/report.html")
    assert r.status_code == 200 and "Coaster" in r.text and "50 %" in r.text
    assert "style-src 'unsafe-inline'" in r.headers["content-security-policy"]  # or the page would have no layout
