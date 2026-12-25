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
