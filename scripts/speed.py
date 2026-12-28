"""Is this computer fast enough for the demo? Run it in a second Terminal window while the demo runs.

    .venv/bin/python scripts/speed.py

(Windows: .venv\\Scripts\\python.) First let two people sit down: empty chairs are less work for the computer. It watches
the live pictures for 15 seconds and says whether the computer keeps up, also with --better-phones if you started the
demo with it. It is about speed only. It does not say that a model is accurate or safe.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import bench
import rehearse

MIN_FPS, MAX_WAIT_S = 5.0, 0.5  # config/rides/webcam_bench.yaml: with fewer pictures or a longer wait the app says FAULT
SPARE = 1.3  # "fast enough" needs this much more than the minimum: the demo laptop also shares its screen, gets warm, ...
PEOPLE = 2
GOOD, TIGHT, TOO_SLOW = "FAST ENOUGH", "ONLY JUST", "TOO SLOW"


def pictures(url: str, seconds: float) -> tuple[float, list[tuple[float, dict]], float]:
    """When the watching began, (when it arrived, the reading) for every new picture, and when the watching ended."""
    from websockets.sync.client import connect

    out: list[tuple[float, dict]] = []
    with connect(url, max_size=None, max_queue=None, close_timeout=2, proxy=None) as feed:  # as in rehearse.watch
        start = time.monotonic()  # connected: from here on, pictures should come
        end = start + seconds
        while (left := end - time.monotonic()) > 0:
            try:
                message = json.loads(feed.recv(timeout=left))
            except TimeoutError:
                break
            except ValueError:
                continue
            overlay = message.get("data") if isinstance(message, dict) and message.get("type") == "vision" else None
            if isinstance(overlay, dict) and (not out or overlay.get("frame_id") != out[-1][1].get("frame_id")):
                out.append((time.monotonic(), overlay))
    return start, out, end


def _notes(overlay: dict) -> list[str]:
    notes = overlay.get("notes")
    return [n for n in notes if isinstance(n, str)] if isinstance(notes, list) else []


def judge(start: float, seen: list[tuple[float, dict]], end: float) -> dict:
    """What these pictures say about the speed. Needs at least two of them. The wait before the first picture and the one
    after the last count too: when the camera stops halfway, the pictures from before it look perfectly fast."""
    times = [start, *(at for at, _ in seen), end]
    waits = [b - a for a, b in zip(times, times[1:], strict=False)]
    fps = len(seen) / max(1e-6, end - start)
    # Level 2 and 3: the app looks no longer at the hands, to save time. The screen then says "hand check paused".
    paused = sum(any(re.match(r"load shedding level [23]", n) for n in _notes(o)) for _, o in seen) / len(seen)
    detector = str((seen[-1][1].get("model") or {}).get("detector"))
    people = max(sum(isinstance(t, dict) and t.get("kind") == "person" for t in o.get("tracks") or []) for _, o in seen)
    if fps < MIN_FPS or max(waits) > MAX_WAIT_S:
        verdict = TOO_SLOW
    elif paused > 0.1 or fps < SPARE * MIN_FPS:
        verdict = TIGHT
    else:
        verdict = GOOD
    return {"verdict": verdict, "fps": fps, "longest_wait": max(waits), "paused": paused, "people": people,
            "stopped": waits[-1] > MAX_WAIT_S, "better_phones": detector.startswith("yolox-s-")}


def report(r: dict) -> str:
    """The result in plain words."""
    lines = [f"{r['verdict']}: {r['fps']:.1f} pictures a second (needed: clearly more than {MIN_FPS:g}), longest wait "
             f"{r['longest_wait']:.2f} s (at most {MAX_WAIT_S:g})"]  # fmt: skip
    if r["stopped"]:
        lines.append("The pictures STOPPED before the end. Was Pause pressed, or is the camera gone? Look at the window where the "
                     "demo runs, then run this again.")  # fmt: skip
        return "\n".join(lines)
    if r["paused"]:
        lines.append(f"In {100 * r['paused']:.0f}% of the pictures the app skipped its close look at the hands to save time, "
                     "so it misses more phones.")  # fmt: skip
    if r["verdict"] == GOOD:
        lines.append("So you can use --better-phones on this computer." if r["better_phones"] else
                     "You can also try the larger detector: start the demo with --better-phones, and run this again.")  # fmt: skip
    else:
        lines.append("Close other apps, plug in the charger, and run this again.")
        if r["better_phones"] and r["verdict"] == TOO_SLOW:
            lines.append("If it stays like this, start the demo without --better-phones.")
        elif r["better_phones"]:
            lines.append("If it stays like this, you can keep --better-phones only until Cam's phone model is in: that model "
                         "looks at nothing but the hands, so it needs that time.")  # fmt: skip
        if r["verdict"] == TOO_SLOW:
            lines.append("The screen can say FAULT, Camera fault. That also happens when the camera itself is slow, for example "
                         "in a dark room: the window where the demo runs then says so.")  # fmt: skip
    if r["people"] < PEOPLE:
        lines.append(f"The app saw at most {r['people']} {'person' if r['people'] == 1 else 'people'}. With {PEOPLE} people in "
                     "the chairs it is slower, so run this again with them.")  # fmt: skip
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Is this computer fast enough for the bench demo? The demo must be running.")
    ap.add_argument("--port", type=bench.port_number, default=os.environ.get("PORT") or "8000", help="the port the demo runs on")
    ap.add_argument("--seconds", type=int, default=15, choices=range(5, 121), metavar="5-120")
    a = ap.parse_args(argv)
    try:
        from websockets.exceptions import WebSocketException
    except ImportError:
        print("The app's packages are missing here. Run scripts/setup.sh (Windows: scripts\\setup.ps1) and use .venv's Python.",
              file=sys.stderr)  # fmt: skip
        return 1
    print(f"Watching the demo for {a.seconds} seconds ...", flush=True)
    try:
        start, seen, end = pictures(f"ws://127.0.0.1:{a.port}/ws/stream", a.seconds)
    except (OSError, WebSocketException) as e:
        print(f"No answer from the app on port {a.port} ({e}). Is scripts/run_bench.sh running? On another port? Add --port and "
              "its number.", file=sys.stderr)  # fmt: skip
        return 1
    if len(seen) < 2:
        print("The app runs, but there are no live pictures. Look at the window where the demo runs.", file=sys.stderr)
        return 1
    print(report(judge(start, seen, end)))
    if any(rehearse.RECORDED in _notes(o) for _, o in seen):
        print("The demo plays a recorded clip now, so this says nothing about your camera.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        raise SystemExit(130) from None
