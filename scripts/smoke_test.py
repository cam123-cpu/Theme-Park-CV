#!/usr/bin/env python3
"""End-to-end smoke test for the ClearToDispatch backend.

Starts the real backend (uvicorn) on a free port with a throwaway SQLite DB and
autostart enabled, then exercises the main demo path over HTTP + WebSocket:

  health -> scenarios -> faults -> start all_clear (speed 1) -> /ws/stream snapshot
  -> wait for CLEAR -> inject raise_lap_bar_C2-R1-S2 -> HOLD within 1.5 s wall with a
  blocking reason for seat C2-R1-S2 -> clear faults -> leaves HOLD -> export.json,
  report.html, verify chain -> "/" serves index.html (if frontend/dist exists).

Exits 0 on success, 1 on any failed check. Uses only stdlib + httpx + websockets
(both are installed by backend/requirements.txt; websockets comes with uvicorn[standard]).

Usage:  .venv/bin/python scripts/smoke_test.py [--port N] [--keep-logs] [--hold-budget 1.5]
Simulated interlock only. Not a certified safety system.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
BACKEND = REPO / "backend"
DIST_INDEX = REPO / "frontend" / "dist" / "index.html"

FAULT_ID = "raise_lap_bar_C2-R1-S2"
SEAT_ID = "C2-R1-S2"

try:
    import httpx
except ImportError:  # pragma: no cover
    print("FAIL: httpx is not installed. Run scripts/setup.sh, then .venv/bin/python scripts/smoke_test.py")
    sys.exit(1)
try:
    from websockets.sync.client import connect as ws_connect
except ImportError:  # pragma: no cover
    print("FAIL: websockets is not installed (it ships with uvicorn[standard])")
    sys.exit(1)


class SmokeFailure(Exception):
    pass


_results: list[tuple[str, bool, str]] = []


def step(name: str, ok: bool, detail: str = "") -> None:
    _results.append((name, ok, detail))
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    if not ok:
        raise SmokeFailure(f"{name}: {detail}")


def warn(msg: str) -> None:
    print(f"[WARN] {msg}", flush=True)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Stream:
    """Thin wrapper over a sync websocket that tracks the latest snapshot."""

    def __init__(self, url: str) -> None:
        # websockets>=16 wants connect() used as a context manager; enter it explicitly.
        self._stack = contextlib.ExitStack()
        self.ws = self._stack.enter_context(ws_connect(url, open_timeout=10, max_size=None))
        self.latest: dict[str, Any] | None = None

    def recv(self, timeout: float) -> dict[str, Any] | None:
        try:
            raw = self.ws.recv(timeout=timeout)
        except TimeoutError:
            return None
        msg = json.loads(raw)
        if msg.get("type") == "snapshot":
            self.latest = msg["data"]
        return msg

    def wait_snapshot(self, pred, timeout: float) -> dict[str, Any] | None:
        """Return the first snapshot satisfying pred (latest-known snapshot counts)."""
        deadline = time.monotonic() + timeout
        if self.latest is not None and pred(self.latest):
            return self.latest
        while (remaining := deadline - time.monotonic()) > 0:
            msg = self.recv(timeout=remaining)
            if msg and msg.get("type") == "snapshot" and pred(msg["data"]):
                return msg["data"]
        return None

    def drain(self) -> None:
        while self.recv(timeout=0.01) is not None:
            pass

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._stack.close()


def seat_reasons(snap: dict[str, Any], seat: str) -> list[dict[str, Any]]:
    return [
        r
        for r in snap.get("blocking_reasons", [])
        if r.get("subject_id") == seat or seat in str(r.get("check_id", ""))
    ]


def start_server(port: int, tmp: Path, log_path: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(
        {
            "CTD_DB_PATH": str(tmp / "smoke.sqlite3"),
            "CTD_UPLOAD_DIR": str(tmp / "uploads"),
            "CTD_AUTOSTART": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    cmd = [
        sys.executable, "-m", "uvicorn", "app.main:app",
        "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning", "--no-proxy-headers",
    ]
    log = open(log_path, "wb")  # noqa: SIM115 - closed by caller via proc
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    return subprocess.Popen(cmd, cwd=BACKEND, env=env, stdout=log, stderr=subprocess.STDOUT, **kwargs)


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def run_checks(base: str, ws_url: str, hold_budget: float, proc: subprocess.Popen) -> None:
    client = httpx.Client(base_url=base, timeout=15)

    # 1. health
    deadline = time.monotonic() + 60
    health = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            step("backend process started", False, f"uvicorn exited with code {proc.returncode}")
        with contextlib.suppress(httpx.HTTPError):
            r = client.get("/api/health")
            if r.status_code == 200:
                health = r.json()
                break
        time.sleep(0.25)
    step("GET /api/health", health is not None and health.get("status") == "ok", json.dumps(health)[:200])

    # 2. catalogues
    r = client.get("/api/scenarios")
    ids = [s.get("id") for s in r.json()] if r.status_code == 200 else []
    step("GET /api/scenarios", r.status_code == 200 and "all_clear" in ids, f"{len(ids)} scenarios")
    r = client.get("/api/faults")
    fids = [f.get("id") for f in r.json()] if r.status_code == 200 else []
    step("GET /api/faults", r.status_code == 200 and FAULT_ID in fids, f"{len(fids)} presets")

    # 3. start a fresh all_clear run at speed 1
    r = client.post("/api/runs", json={"mode": "SIMULATOR", "scenario_id": "all_clear", "speed": 1.0})
    snap = r.json() if r.status_code == 201 else {}
    run_id = snap.get("run_id")
    step("POST /api/runs all_clear", r.status_code == 201 and bool(run_id), f"HTTP {r.status_code} run_id={run_id}")

    # 4. websocket
    stream = Stream(ws_url)
    try:
        first = stream.recv(timeout=10)
        step(
            "WS /ws/stream first message is a snapshot",
            bool(first) and first.get("type") == "snapshot" and first["data"].get("run_id") == run_id,
            f"type={first and first.get('type')}",
        )

        clear = stream.wait_snapshot(lambda s: s["run_id"] == run_id and s["decision"] == "CLEAR", timeout=25)
        step(
            "run reaches CLEAR",
            clear is not None,
            f"frame={clear['frame_id']} state={clear['station_state']}" if clear else
            f"last decision={stream.latest and stream.latest.get('decision')}",
        )

        # 5. inject fault, time to HOLD
        stream.drain()
        t0 = time.monotonic()
        r = client.post("/api/runs/current/faults", json={"preset_id": FAULT_ID})
        step(f"POST faults {FAULT_ID}", r.status_code == 200 and r.json().get("ok") is True, f"HTTP {r.status_code}")

        def is_hold(s: dict[str, Any]) -> bool:
            return s["run_id"] == run_id and s["decision"] == "HOLD" and bool(seat_reasons(s, SEAT_ID))

        hold = stream.wait_snapshot(is_hold, timeout=max(hold_budget * 3, 5.0))
        elapsed = time.monotonic() - t0
        if hold is None:
            last = stream.latest or {}
            step(
                f"HOLD with blocking reason for {SEAT_ID}",
                False,
                f"no HOLD within {max(hold_budget * 3, 5.0):.1f}s; last decision={last.get('decision')} "
                f"reasons={[r.get('check_id') for r in last.get('blocking_reasons', [])]}",
            )
        reasons = seat_reasons(hold, SEAT_ID)
        step(
            f"HOLD within {hold_budget:.1f}s wall",
            elapsed <= hold_budget,
            f"{elapsed * 1000:.0f} ms; state={hold['station_state']}; reason='{reasons[0].get('title')}' "
            f"({reasons[0].get('check_id')})",
        )

        # 6. clear faults -> leaves HOLD (stability needs a few frames)
        r = client.delete("/api/runs/current/faults")
        step("DELETE faults", r.status_code == 200 and r.json().get("ok") is True, f"HTTP {r.status_code}")
        recovered = stream.wait_snapshot(
            lambda s: s["run_id"] == run_id and not seat_reasons(s, SEAT_ID) and s["decision"] != "HOLD",
            timeout=10,
        )
        step(
            "station leaves HOLD after clearing faults",
            recovered is not None,
            f"decision={recovered['decision']} state={recovered['station_state']}" if recovered else
            f"last decision={stream.latest and stream.latest.get('decision')}",
        )
    finally:
        stream.close()

    # 7. exports + chain verification
    r = client.get(f"/api/runs/{run_id}/export.json")
    ok = r.status_code == 200
    detail = f"HTTP {r.status_code}"
    if ok:
        body = r.json()
        events = body.get("events") if isinstance(body, dict) else None
        detail += f", {len(r.content)} bytes" + (f", {len(events)} events" if isinstance(events, list) else "")
        if isinstance(events, list):
            text = json.dumps(events)
            ok = FAULT_ID in text or SEAT_ID in text
            if not ok:
                detail += f" (no event mentions {FAULT_ID}/{SEAT_ID})"
    step("GET export.json", ok, detail)

    r = client.get(f"/api/runs/{run_id}/report.html")
    ok = r.status_code == 200 and "text/html" in r.headers.get("content-type", "") and "<html" in r.text.lower()
    step("GET report.html", ok, f"HTTP {r.status_code}, {len(r.content)} bytes")

    r = client.get(f"/api/runs/{run_id}/verify")
    v = r.json() if r.status_code == 200 else {}
    step("GET verify (hash chain)", v.get("ok") is True, json.dumps(v))

    # 8. SPA index
    if DIST_INDEX.is_file():
        r = client.get("/")
        ok = r.status_code == 200 and "text/html" in r.headers.get("content-type", "") and (
            '<div id="root"' in r.text or "<!doctype html" in r.text.lower()
        )
        step("GET / serves frontend index.html", ok, f"HTTP {r.status_code}, {len(r.content)} bytes")
        r = client.get("/api/does-not-exist")
        step("GET /api/<unknown> is 404 (not the SPA)", r.status_code == 404, f"HTTP {r.status_code}")
    else:
        warn(f"{DIST_INDEX.relative_to(REPO)} not found - skipping index check (run `npm run build` in frontend/)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=0, help="port to use (default: a free one)")
    ap.add_argument("--hold-budget", type=float, default=1.5, help="max wall seconds from inject to HOLD")
    ap.add_argument("--keep-logs", action="store_true", help="keep the temp dir with the server log")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):  # snapshot titles contain non-ASCII (em dash)
        with contextlib.suppress(Exception):
            s.reconfigure(encoding="utf-8", errors="replace")

    port = args.port or free_port()
    base = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/ws/stream"
    tmp = Path(tempfile.mkdtemp(prefix="ctd-smoke-"))
    log_path = tmp / "server.log"
    print(f"ClearToDispatch smoke test: backend on {base} (temp dir {tmp})", flush=True)

    proc = start_server(port, tmp, log_path)
    failed = False
    try:
        run_checks(base, ws_url, args.hold_budget, proc)
    except SmokeFailure:
        failed = True
    except Exception as e:  # unexpected error is a failure too
        failed = True
        print(f"[FAIL] unexpected error: {type(e).__name__}: {e}", flush=True)
    finally:
        stop_server(proc)

    passed = sum(1 for _, ok, _ in _results if ok)
    if failed:
        print(f"\nSMOKE TEST FAILED ({passed} checks passed before failure). Server log: {log_path}")
        with contextlib.suppress(Exception):
            tail = log_path.read_text(errors="replace").splitlines()[-30:]
            if tail:
                print("--- server log (tail) ---\n" + "\n".join(tail))
        return 1
    print(f"\nSMOKE TEST PASSED ({passed} checks)")
    if not args.keep_logs:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
