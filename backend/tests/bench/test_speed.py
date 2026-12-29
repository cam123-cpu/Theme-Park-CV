"""scripts/speed.py: does it tell a fast computer from a slow one, and give the right advice?"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def S():
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location("speed_script", REPO / "scripts" / "speed.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(REPO / "scripts"))


def live(gap: float, n: int = 40, level: int = 0, people: int = 2, detector: str = "yolox-nano-onnx/0.1.1rc0", slow_at=None, silent=0.0):
    """``n`` pictures, one every ``gap`` seconds, then ``silent`` seconds without any: (start, pictures, end)."""
    notes = [f"load shedding level {level}/3 (processing 200 ms/frame): x"] if level else []
    tracks = [{"kind": "person"}] * people + [{"kind": "object"}]
    out, at = [], 100.0
    for i in range(n):
        at += 0.7 if i == slow_at else gap
        out.append((at, {"frame_id": i, "notes": notes, "tracks": tracks, "model": {"detector": detector}}))
    return 100.0, out, at + silent


def test_the_limits_are_those_of_the_demo(S):
    health = yaml.safe_load((REPO / "config/rides/webcam_bench.yaml").read_text(encoding="utf-8"))["system_health"]
    assert (S.MIN_FPS, S.MAX_WAIT_S) == (health["min_fps"], health["stale_frame_timeout_ms"] / 1000)


@pytest.mark.parametrize(("pictures", "verdict"), [
    ({"gap": 0.1}, "FAST ENOUGH"),
    ({"gap": 0.1, "level": 1}, "FAST ENOUGH"),  # level 1 still looks at the hands
    ({"gap": 0.1, "level": 2}, "ONLY JUST"),
    ({"gap": 0.17}, "ONLY JUST"),  # 5.9 a second: more than the minimum, but nothing to spare
    ({"gap": 0.25}, "TOO SLOW"),
    ({"gap": 0.1, "slow_at": 20}, "TOO SLOW"),  # one long wait is enough for a FAULT
    ({"gap": 0.1, "slow_at": 0}, "TOO SLOW"),  # also when it is the first one
    ({"gap": 0.1, "silent": 0.4}, "FAST ENOUGH"),
    ({"gap": 0.1, "silent": 0.6}, "TOO SLOW"),  # or the last one
])  # fmt: skip
def test_verdict(S, pictures, verdict):
    assert S.report(S.judge(*live(**pictures))).startswith(verdict + ":")


def test_advice_fits_the_detector_in_use(S):
    large = "yolox-s-onnx/0.1.1rc0"
    assert "You can also try the larger detector" in S.report(S.judge(*live(0.1)))
    assert "you can use --better-phones" in S.report(S.judge(*live(0.1, detector=large)))
    assert "without --better-phones" in S.report(S.judge(*live(0.25, detector=large)))
    # Only just: the larger detector still finds more than the small one, but the trained phone model would get no time.
    tight = S.report(S.judge(*live(0.1, detector=large, level=2)))
    assert "only until Cam's phone model is in" in tight and "without --better-phones" not in tight
    assert "--better-phones" not in S.report(S.judge(*live(0.25)))  # it was not used, so leaving it out cannot help


def test_pictures_that_stop_halfway_are_not_called_fast(S):
    """The camera is gone after 4 good seconds. It is no question of speed then, so no advice about the detector."""
    said = S.report(S.judge(*live(0.1, silent=11)))
    assert said.startswith("TOO SLOW:") and "The pictures STOPPED" in said and "--better-phones" not in said
    assert "STOPPED" not in S.report(S.judge(*live(0.1)))


def test_empty_chairs_are_no_proof(S):
    assert "run this again with them" in S.report(S.judge(*live(0.1, people=1)))
    assert "run this again with them" not in S.report(S.judge(*live(0.1)))


def feed(messages):
    """A pretend app on a free port that sends these messages and then hangs up after a while."""
    import threading

    from websockets.sync.server import serve

    def talk(ws):
        for m in messages:
            ws.send(m)
        ws.recv()  # until the other side leaves

    server = serve(talk, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.socket.getsockname()[1]


def test_only_new_pictures_count(S, capsys):
    def message(i):
        return json.dumps({"type": "vision", "data": {"frame_id": i, "notes": None, "tracks": None, "model": None}})

    server, port = feed([message(1), message(1), "not json", "[]", '{"type": "state"}', message(2)])
    try:
        start, seen, end = S.pictures(f"ws://127.0.0.1:{port}", 1)
        assert [o["frame_id"] for _, o in seen] == [1, 2]
        assert start <= seen[0][0] and end - start == pytest.approx(1)
        assert "The pictures STOPPED" in S.report(S.judge(start, seen, end))  # this app sends no more after the second one
    finally:
        server.shutdown()
    server, port = feed([message(1)])
    try:
        assert S.main(["--port", str(port), "--seconds", "5"]) == 1  # one picture says nothing about speed
        assert "no live pictures" in capsys.readouterr().err
        assert S.main(["--port", "1"]) == 1 and "Is scripts/run_bench.sh running?" in capsys.readouterr().err
    finally:
        server.shutdown()
