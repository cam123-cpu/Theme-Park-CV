"""How long do the three crop models take? Timed through the app's own classes (task 7). No torch needed.

    <python of the app> training/eval/bench_models.py --belt data/runs/t3_b2/belt_classifier.onnx --name laptop
    ... --pace-ms 100          # one round every 100 ms, like the app at 10 pictures a second
    ... --procs 1 --seconds 600   # one long run, to see whether a warm computer slows down

One round is what two seats cost: 2 lap-bar, 2 belt and 2 phone answers, each cut out of the picture, resized, run and
turned into the app's answer. The app uses one thread per model, so this does too. The person detector, pose, tracking
and reading the video are NOT included: this is the cost of our models, not of the whole screen.

Every round is counted, also the first and the slowest; nothing is dropped as a "warm-up". Each run is a fresh process.
Reports the computer and processor model, never its network name or the user's. Writes
training/eval/reports/bench_<name>.json. The result depends on the computer, so no automatic test has a time limit.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "backend"), str(REPO / "training")]

from train.safe_io import public_path, run_name  # noqa: E402
from train.tasks import TASKS  # noqa: E402

from app.vision.belt import OnnxBeltClassifier, preprocess_belt_crop  # noqa: E402
from app.vision.phone_classifier import OnnxPhoneClassifier, preprocess_phone_crop  # noqa: E402
from app.vision.restraint import OnnxRestraintClassifier, preprocess_restraint_crop  # noqa: E402

REPORTS = REPO / "training" / "eval" / "reports"
TARGET_MS = 50.0
CLASSIFIERS = {"restraint": OnnxRestraintClassifier, "belt": OnnxBeltClassifier, "phone": OnnxPhoneClassifier}
PREPROCESS = {"restraint": preprocess_restraint_crop, "belt": preprocess_belt_crop, "phone": preprocess_phone_crop}
# Two seats side by side that fill the app's 960 x 540 working picture (the largest they can be), and the wrist crop of a
# person as tall as the picture (0.45 x 540).
FRAME_WH = (960, 540)
SEATS = ((0, 0, 480, 540), (480, 0, 960, 540))
WRISTS = ((120, 200, 363, 443), (600, 200, 843, 443))


def add_model_args(ap: argparse.ArgumentParser) -> None:
    for task in ("restraint", "phone"):
        ap.add_argument(f"--{task}", type=Path, default=REPO / "models" / TASKS[task].onnx)
    ap.add_argument("--belt", type=Path, required=True, help="no belt model is shipped yet: name a trial one")


def load_models(a: argparse.Namespace) -> dict:
    """The app's classifiers. A missing or broken file stops here: the app's stand-in answers at once, which would
    look like a very fast model."""
    paths = {t: getattr(a, t) if getattr(a, t).is_absolute() else REPO / getattr(a, t) for t in CLASSIFIERS}
    return {t: CLASSIFIERS[t](p) for t, p in paths.items()}


def model_files(models: dict) -> dict:
    """The hash is of the bytes that were loaded and timed; the file on disk may have been replaced since."""
    return {t: {"file": public_path(m.model_path, REPO), "sha256": m.sha256} for t, m in models.items()}


def new_report(file_name: str) -> Path:
    """Where to write a report. An earlier one is never replaced (a slow run could vanish behind a lucky one). Names that
    differ only in capitals are the same file on Windows and Mac. Call it before the long run; write with ``save``."""
    if REPORTS.is_dir() and file_name.casefold() in {p.name.casefold() for p in REPORTS.iterdir()}:
        raise SystemExit(f"{file_name} already exists; choose another --name")
    return REPORTS / file_name


def save(path: Path, out: dict) -> None:
    text = json.dumps(out, indent=1, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:  # "x": refuses a file that appeared during the run
        f.write(text)


# ------------------------------------------------------------------ timing


def two_seats(models: dict, frame: np.ndarray) -> dict[str, list[float]]:
    """One round, in ms: every answer for two seats (cutting, resizing, model, decision) and the whole round.
    Stops when a model did not really answer: the app's classes catch the error, and failing is fast."""
    failed = []
    ms: dict[str, list[float]] = {t: [] for t in models}
    start = time.perf_counter_ns()
    for task, box in [(t, b) for b in SEATS for t in ("restraint", "belt")] + [("phone", b) for b in WRISTS]:
        t0 = time.perf_counter_ns()
        x1, y1, x2, y2 = box
        crop = frame[y1:y2, x1:x2]
        if task == "phone":
            models[task].evidence(crop)
            ok = models[task].read_error is None
        else:
            models[task].classify(crop)
            ok = f"{task}_probs" in models[task].detail()
        ms[task].append((time.perf_counter_ns() - t0) / 1e6)
        if not ok:
            failed.append(task)
    ms["two_seats"] = [(time.perf_counter_ns() - start) / 1e6]
    if failed:
        raise SystemExit(f"no real answer from: {', '.join(sorted(set(failed)))}; a failing model is not a fast model, nothing written")
    return ms


def model_only(models: dict, inputs: dict) -> dict[str, list[float]]:
    ms = {}
    for task, m in models.items():
        t0 = time.perf_counter_ns()
        scores = m._session.run(None, {m._input: inputs[task]})[0]
        ms[task + "_model_only"] = [(time.perf_counter_ns() - t0) / 1e6]
        if not np.all(np.isfinite(scores)):
            raise SystemExit(f"{task}: the model gave scores that are not numbers, nothing written")
    return ms


def run(a: argparse.Namespace) -> dict:
    """One process: load the models, then time rounds until ``--seconds`` have passed."""
    t0 = time.perf_counter()
    models = load_models(a)
    load_ms = (time.perf_counter() - t0) * 1000
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (FRAME_WH[1], FRAME_WH[0], 3), np.uint8) for _ in range(4)]
    inputs = {t: PREPROCESS[t](frames[0][:540, :480]) for t in models}
    times: dict[str, list[float]] = {}
    busy, begin = cpu_times(), time.perf_counter()
    while (now := time.perf_counter()) - begin < a.seconds or not times:
        rounds = len(times.get("two_seats", ()))
        for part in (two_seats(models, frames[rounds % len(frames)]), model_only(models, inputs)):
            for k, v in part.items():
                times.setdefault(k, []).extend(v)
        if (rest := a.pace_ms / 1000 - (time.perf_counter() - now)) > 0:
            time.sleep(rest)
    return {"load_ms": load_ms, "other_cpu_percent": others_percent(busy, cpu_times()), "times": times,
            "models": model_files(models)}


def summary(ms: list[float]) -> dict:
    """Nothing is left out. A percentile is a time that really occurred (the next slower one, never an average)."""
    v = np.sort(np.asarray(ms, float))
    out = {"n": len(v), "median": v[math.ceil(len(v) / 2) - 1]}
    out |= {f"p{q}": v[math.ceil(len(v) * q / 100) - 1] for q in (90, 95, 99)}
    return {k: round(float(x), 2) if k != "n" else x for k, x in (out | {"slowest": v[-1]}).items()}


def report(runs: list[dict]) -> dict:
    """All runs together and each run alone, so one lucky run cannot stand for the rest."""
    every = {k: [x for r in runs for x in r["times"][k]] for k in runs[0]["times"]}
    two = np.asarray(every["two_seats"])
    s = summary(every["two_seats"])
    return {
        "ms": {k: summary(v) for k, v in every.items()},
        "target_ms": TARGET_MS,
        "two_seats_under_target": {k: s[k] < TARGET_MS for k in ("median", "p95", "p99", "slowest")},
        "two_seats_rounds_at_or_over_target": int((two >= TARGET_MS).sum()),
        "runs": [{"two_seats": summary(r["times"]["two_seats"]),
                  "first_round_ms": round(r["times"]["two_seats"][0], 2),
                  "load_all_models_ms": round(r["load_ms"], 1),
                  "other_programs_cpu_percent": r["other_cpu_percent"],
                  "median_by_tenth_of_the_run": [round(float(np.median(p)), 2) for p in
                                                 np.array_split(r["times"]["two_seats"], 10) if len(p)]} for r in runs],
    }


# ------------------------------------------------------------------ the computer (never its network name or a user name)


def cpu_times() -> tuple[float, float, float] | None:
    """(idle, total, this process) in processor-seconds; Windows only."""
    if sys.platform != "win32":
        return None
    idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    return idle.value / 1e7, (kernel.value + user.value) / 1e7, time.process_time()  # "kernel" includes idle


def others_percent(a, b) -> float | None:
    """How busy other programs kept the whole processor meanwhile; None where it cannot be measured."""
    if a is None or b is None or b[1] <= a[1]:
        return None
    idle, total, own = (y - x for x, y in zip(a, b, strict=True))
    return round(max(0.0, 100 * (total - idle - own) / total), 1)


def _registry(key: str, name: str) -> str:
    import winreg

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
        return str(winreg.QueryValueEx(k, name)[0]).strip()


def _power() -> str:
    status = (ctypes.c_ubyte * 12)()  # SYSTEM_POWER_STATUS: the first byte is 1 when plugged in
    ok = ctypes.windll.kernel32.GetSystemPowerStatus(status)
    return {0: "battery", 1: "plugged in"}.get(status[0], "unknown") if ok else "unknown"


def computer() -> dict:
    model = cpu = power = "unknown"
    try:
        if sys.platform == "win32":
            bios = r"HARDWARE\DESCRIPTION\System\BIOS"
            model = f"{_registry(bios, 'SystemManufacturer')} {_registry(bios, 'SystemProductName')}"
            cpu = _registry(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString")
            power = _power()
        elif sys.platform == "darwin":
            model, cpu = (subprocess.run(["/usr/sbin/sysctl", "-n", k], capture_output=True, text=True, check=True).stdout.strip()
                          for k in ("hw.model", "machdep.cpu.brand_string"))
        else:
            cpu = next(x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name"))
            model = Path("/sys/class/dmi/id/product_name").read_text().strip()
    except (OSError, StopIteration, subprocess.SubprocessError):
        pass  # reported as "unknown"
    import cv2
    import onnxruntime

    return {"computer_model": model, "cpu": cpu, "logical_cpus": os.cpu_count(), "power": power,
            "os": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
            "onnxruntime": onnxruntime.__version__, "opencv": cv2.__version__, "threads_per_model": 1}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    ap.add_argument("--name", type=run_name, required=True)
    ap.add_argument("--procs", type=int, default=3, help="fresh processes, one after the other")
    ap.add_argument("--seconds", type=float, default=60.0, help="per process")
    ap.add_argument("--pace-ms", type=float, default=0.0, help="start a round every so many ms (0: without a pause)")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.procs < 1 or not a.seconds > 0 or not a.pace_ms >= 0:
        ap.error("--procs must be at least 1, --seconds above 0 and --pace-ms not negative")
    if a.child:
        print(json.dumps(run(a)))
        return
    path = new_report(f"bench_{a.name}.json")
    runs = []
    for i in range(a.procs):
        r = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--child"], stdout=subprocess.PIPE, text=True)
        if r.returncode:
            raise SystemExit(f"run {i + 1} failed, nothing written")  # its own message is above
        runs.append(json.loads(r.stdout.splitlines()[-1]))
        print(f"run {i + 1} of {a.procs}: two seats {summary(runs[-1]['times']['two_seats'])}", flush=True)
    if any(r["models"] != runs[0]["models"] for r in runs):
        raise SystemExit("a model file changed between the runs, nothing written")
    out = {"name": a.name, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "computer": computer(), "models": runs[0]["models"],
           "seconds_per_run": a.seconds, "pace_ms": a.pace_ms,
           "not_included": "person detector, pose, tracking, reading the video", **report(runs)}
    save(path, out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
