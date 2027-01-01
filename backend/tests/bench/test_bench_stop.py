"""Stopping the bench demo really stops it, even while a browser is still showing the video."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
import bench  # noqa: E402


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
@pytest.mark.parametrize("sig", ["SIGINT", "SIGTERM"])  # Ctrl+C, and the terminal being told to quit
def test_an_open_video_does_not_keep_the_app_alive(tmp_path, sig):
    if not (REPO / "sample_data" / "synthetic_station.mp4").is_file():
        pytest.skip("sample clip missing")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tmp_path / "log.txt"
    with log.open("w") as out:
        p = subprocess.Popen(
            [sys.executable, "scripts/bench.py", "--sample", "synthetic_station", "--port", str(port), "--no-browser"],
            cwd=REPO, stdout=out, stderr=out, start_new_session=True,
            env={**os.environ, "CTD_DB_PATH": str(tmp_path / "t.sqlite3")},
        )  # fmt: skip
    try:
        end = time.monotonic() + 60
        while "Bench demo:" not in log.read_text():
            assert p.poll() is None and time.monotonic() < end, log.read_text()
            time.sleep(0.2)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/video/stream.mjpg", timeout=20) as video:
            assert video.read(1000)
            os.kill(p.pid, getattr(signal, sig))  # only the launcher: it must take the server down with it
            p.wait(9)  # it used to take more than 10 s, or never happen
        with socket.socket() as s:
            assert s.connect_ex(("127.0.0.1", port)) != 0, "the server is still running"
        assert "Sparsity" not in log.read_text(), "the start-up chatter is back"
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


# ---------------------------------------------------------------- the laptop stays awake


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is a shell script")
@pytest.mark.parametrize("screen, flag", [(False, "-i"), (True, "-di")])
def test_a_mac_is_kept_awake_until_this_program_ends(tmp_path, monkeypatch, screen, flag):
    """A stand-in for the Mac's own program writes down how it was started."""
    said = tmp_path / "said"
    tool = tmp_path / "caffeinate"
    tool.write_text(f'#!/bin/sh\necho "$@" > "{said}.part" && mv "{said}.part" "{said}"\n', encoding="utf-8")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(bench.sys, "platform", "darwin")
    bench.stay_awake(screen=screen)
    end = time.monotonic() + 10
    while not said.exists() and time.monotonic() < end:
        time.sleep(0.02)
    assert said.read_text(encoding="utf-8").split() == [flag, "-w", str(os.getpid())]


@pytest.mark.parametrize("screen, asked", [(False, 0x80000001), (True, 0x80000003)])
def test_windows_is_asked_to_stay_awake(monkeypatch, screen, asked):
    import ctypes
    from types import SimpleNamespace

    calls = []
    windows = SimpleNamespace(kernel32=SimpleNamespace(SetThreadExecutionState=calls.append))
    monkeypatch.setattr(ctypes, "windll", windows, raising=False)
    monkeypatch.setattr(bench.sys, "platform", "win32")
    bench.stay_awake(screen=screen)
    assert calls == [asked]


def test_a_mac_without_that_program_works_all_the_same(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(bench.sys, "platform", "darwin")
    bench.stay_awake()


@pytest.mark.parametrize("script, screen", [("check_clips", False), ("rehearse", True), ("record", True), ("film_day", True)])
def test_every_long_tool_keeps_the_laptop_awake(script, screen):
    run = (
        "import runpy, sys; sys.path.insert(0, 'scripts'); import bench\n"
        "bench.stay_awake = lambda screen=False: sys.exit(f'awake, screen {screen}')\n"
        f"runpy.run_path('scripts/{script}.py', run_name='__main__')"
    )
    done = subprocess.run([sys.executable, "-c", run], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert done.stderr.strip() == f"awake, screen {screen}"
