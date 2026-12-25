"""One command: check the data, train the lap-bar, belt and phone models, score them, print one table.

    training/.venv/Scripts/python training/train/train_all.py                 # scores on val
    ... --check-only                 only the data check: listed, found and missing pictures per task
    ... --tasks belt phone           leave a task out
    ... --resume t4_20270102_101500  go on after a stop (finished steps are not repeated)
    ... --resume t4_20270102_101500 --final-test   score the finished models of that run on the test split. ONCE.
    ... --smoke                      a few minutes, drawn pictures in a temporary copy: shows the code runs, not that a model works

It runs the existing train_*.py and eval_*.py with the settings in recipe.json. Every run gets a new folder
data/runs/t4_<time>/ with run.json (what went in, what came out), a log per step and the table. It stops, with an exit
code other than 0, when a listed picture is missing or any step fails. It never copies a model into models/ and never
writes gate.json. Test pictures are not opened without --final-test; only whether the files exist is looked up.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import data_checks as D  # noqa: E402
from train import results_table as T  # noqa: E402
from train.tasks import TASKS  # noqa: E402

RUN = re.compile(r"t4_[0-9]{8}_[0-9]{6}")
SMOKE_MARK = "SMOKE_ONLY.txt"  # exists only in the temporary copy that smoke.py makes
SMOKE_BANNER = "SMOKE RUN ON DRAWN PICTURES: this proves the code runs, not that the model works. Ignore every score."
FINAL_WARNING = """
WARNING: --final-test opens the TEST pictures. Their score is honest only once, for models you have already chosen.
If you change a model after seeing it, you need a new test day (docs/team/CAM.md, task 11).
"""


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- the plan


def train_steps(recipe: dict, task: str, drawn_only: bool) -> list[dict]:
    """[{key, script, args}] in order, from recipe.json. ``--name`` is filled in when a step runs."""
    if task == "restraint":
        return [{"key": f"train:restraint:{s['name']}", "script": "train_restraint.py", "args": s["args"]}
                for s in recipe["restraint_stages"]]
    args = recipe[task]["args"] + (["--real"] if task == "belt" and not drawn_only else [])
    return [{"key": f"train:{task}", "script": f"train_{task}.py", "args": args}]


def synth_folders(recipe: dict, task: str, drawn_only: bool) -> list[str]:
    """Drawn sets this task trains on, plus (last) the one it is scored on when there are no real pictures."""
    out: list[str] = []
    for step in train_steps(recipe, task, drawn_only):
        on = False
        for a in step["args"]:
            on = a == "--synth" or (on and not a.startswith("--"))
            if on and a != "--synth" and a not in out:
                out.append(a)
    if drawn_only and recipe[task]["synth_test"] in out:
        raise SystemExit(f"recipe.json: {task} would be scored on the drawn pictures it is trained on")
    return out + ([recipe[task]["synth_test"]] if drawn_only else [])


def with_names(args: list[str], new: str, done: dict[str, str]) -> list[str]:
    """The recipe's arguments with this run's names: --name, and data/runs/<stage>/ of an earlier stage."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a == "--name":
            skip = True
            continue
        if m := re.fullmatch(r"data/runs/([^/]+)/best\.pt", a):
            if m[1] not in done:  # never start from an older run by accident
                raise SystemExit(f"recipe.json starts from {a}, which is not an earlier stage of this run")
            a = f"data/runs/{done[m[1]]}/best.pt"
        out.append(a)
    return ["--name", new, *out]


# --------------------------------------------------------------------------- checks


def check_task(C, task: str, recipe: dict, final: bool) -> dict:
    """All checks of one task, printed. Missing pictures are only counted here: the caller stops for all tasks at once."""
    print(f"\n== {task} ==", flush=True)
    real = D.check_real(C, task, C.SPLITS if final else ("train", "val"))
    drawn_only = task == "belt" and real["manifest_sha256"] is None
    n = {k: sum(f[k] for f in real["files"].values()) for k in ("listed", "found", "missing")}
    info = {"task": task, "real": real, "drawn_only": drawn_only, "missing": n["missing"], "synth": {}, "skip": None}
    print(f"{task} real pictures: listed={n['listed']} found={n['found']} missing={n['missing']}"
          + ("" if final else f" (of these test={real['files']['test']['listed']}, not opened)"), flush=True)
    if real["manifest_sha256"] is None and not drawn_only:
        info["skip"] = f"there is no training/data/{task}_manifest.jsonl"
        return info
    for folder in synth_folders(recipe, task, drawn_only):
        s = info["synth"][folder] = D.check_synth(C, task, folder)
        info["missing"] += s["missing"]
        print(f"{task} drawn pictures, {folder}: listed={s['listed']} found={s['found']} missing={s['missing']}", flush=True)
    if drawn_only:
        print("belt: there is no training/data/belt_manifest.jsonl, so ONLY DRAWN belts are used. The scores say nothing "
              "about real belts.", flush=True)
    if info["missing"]:
        return info
    info["skip"] = D.not_enough(task, TASKS[task], real, drawn_counts(info), drawn_only)
    if info["skip"] is None:
        for why, ids in D.picture_warnings(C, real["samples"]["train"] + real["samples"]["val"]).items():
            if ids:
                print(f"note: {len(ids)} {why} pictures, e.g. {', '.join(ids[:3])}", flush=True)
    return info


def drawn_counts(info: dict) -> dict[str, int]:
    """Drawn pictures per class that are trained on (the last folder of a drawn-only task is only scored)."""
    sets = list(info["synth"].values())
    n: dict[str, int] = {}
    for s in sets[:-1] if info["drawn_only"] else sets:
        for c, k in s["classes"].items():
            n[c] = n.get(c, 0) + k
    return n


def times_tested(C, task: str) -> int:
    """How often the test split of this task was scored before, from history.jsonl (records before task 4 have no split)."""
    p = C.REPO / "training" / "eval" / "history.jsonl"
    recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []
    recs = [r for r in recs if r.get("task") == task]
    scored = [r for r in recs if r.get("kind") == "eval"
              and (r["split"] in ("test", "real test") if "split" in r else r.get("test_n") is not None)]
    done = {(r["model_sha256"], r.get("manifest_sha256")) for r in scored}
    return len(scored) + sum(r.get("kind") == "test_use" and (r["model_sha256"], r["manifest_sha256"]) not in done for r in recs)


# --------------------------------------------------------------------------- running


def run_step(C, script: str, args: list[str], log: Path) -> None:
    """One script in its own process (no shell). Shown and logged; any exit code but 0 stops everything."""
    print(f"\n+ {script} {' '.join(args)}", flush=True)
    with log.open("a", encoding="utf-8") as f, subprocess.Popen(
        [sys.executable, "-u", str(C.REPO / script), *args], cwd=C.REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    ) as p:
        for line in p.stdout:
            f.write(line)
            print(line, end="", flush=True)
    if p.returncode:
        raise SystemExit(f"FAILED: {script} stopped with exit code {p.returncode}; nothing after it was run. Log: "
                         f"{C.public_path(log, C.REPO)}. After fixing the cause: --resume {log.parent.name}")


def read_json(path: Path, what: str) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"FAILED: {what} left no readable {path.name} ({type(e).__name__})") from e


class Run:
    """data/runs/t4_<time>/. run.json is saved after every step, so an interrupted run can go on."""

    def __init__(self, C, folder: Path, state: dict) -> None:
        self.C, self.dir, self.state = C, folder, state

    def save(self) -> None:
        write_json(self.dir / "run.json", self.state)

    def finish(self, key: str, **result) -> dict:
        self.state["steps"][key] = {**result, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self.save()
        return self.state["steps"][key]

    def log(self, key: str) -> Path:
        return self.dir / (re.sub(r"[^A-Za-z0-9]+", "_", key) + ".log")

    def model(self, task: str, key: str) -> Path:
        """The finished model of a step, if it is still the file that was made."""
        step = self.state["steps"][key]
        p = self.C.RUNS / self.C.run_name(step["name"]) / TASKS[task].onnx
        if not p.is_file() or D.file_sha256(p) != step["onnx_sha256"]:
            raise SystemExit(f"{step['name']}/{p.name} is missing or is not the file this run made; start a new run")
        return p

    def train(self, info: dict, recipe: dict) -> None:
        C, task, names = self.C, info["task"], {}
        for step in train_steps(recipe, task, info["drawn_only"]):
            key = step["key"]
            stage = key.split(":")[-1]
            if key in self.state["steps"]:
                self.model(task, key)
                print(f"\n{key}: already done", flush=True)
            else:
                base = new = f"{self.dir.name}_{stage}"
                n = 1
                while (C.RUNS / new).exists():  # an interrupted try is kept, never reused
                    n += 1
                    new = f"{base}_try{n}"
                run_step(C, f"training/train/{step['script']}", with_names(step["args"], new, names), self.log(key))
                s = read_json(C.RUNS / new / "summary.json", key)
                onnx = C.RUNS / new / TASKS[task].onnx
                if s["task"] != task or s["name"] != new or not onnx.is_file() or s["onnx_sha256"] != D.file_sha256(onnx):
                    raise SystemExit(f"FAILED: {key} did not leave the model that its summary.json describes")
                if (s["data"].get("manifest") or {}).get("sha256") != info["real"]["manifest_sha256"]:
                    raise SystemExit(f"{task}_manifest.jsonl changed after the data check; start a new run")
                self.finish(key, name=new, onnx_sha256=s["onnx_sha256"], selection_on=s["selection_on"], best_epoch=s["best_epoch"])
            names[stage] = self.state["steps"][key]["name"]

    def score(self, info: dict, recipe: dict, split: str) -> dict:
        """The evaluation report of the last model of a task, made by eval_<task>.py and checked against what went in."""
        C, task = self.C, info["task"]
        last = train_steps(recipe, task, info["drawn_only"])[-1]["key"]
        model, sha = self.model(task, last), self.state["steps"][last]["onnx_sha256"]
        name, manifest = self.state["steps"][last]["name"], info["real"]["manifest_sha256"]
        key = f"eval:{task}:{split}:{(manifest or 'drawn')[:16]}"
        tag = {"synth": "_synth", "val": "_val", "test": "_test" if task == "belt" else ""}[split]
        path = C.REPO / "training" / "eval" / "reports" / f"{task}_{name}{tag}.json"
        if key not in self.state["steps"]:
            args = ["--model", C.public_path(model, C.REPO), "--name", name]
            args += ["--synth", recipe[task]["synth_test"]] if split == "synth" else ["--split", split]
            if split == "test":  # noted before a test picture is scored, so a crash cannot hide it
                val = self.state["steps"][f"eval:{task}:val:{manifest[:16]}"]
                C.append_history({"kind": "test_use", "task": task, "run": self.dir.name, "model_sha256": sha,
                                  "manifest_sha256": manifest, "threshold": val["threshold"], "git_commit": git_commit(C.REPO),
                                  "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
            run_step(C, f"training/eval/eval_{task}.py", args, self.log(key))
            r = read_json(path, key)
            if r["model_sha256"] != sha or (r["data"].get("manifest") or {}).get("sha256") != manifest:
                raise SystemExit(f"FAILED: the report {path.name} is about another model or other data")
            self.finish(key, report=path.name, report_sha256=D.file_sha256(path), threshold=r["threshold"], model_sha256=sha)
        elif not path.is_file() or D.file_sha256(path) != self.state["steps"][key]["report_sha256"]:
            raise SystemExit(f"reports/{path.name} is missing or was changed since it was made; start a new run")
        else:
            print(f"\n{key}: already done", flush=True)
        return read_json(path, key)


def git_commit(repo: Path) -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def code_sha256(repo: Path) -> str:
    h = hashlib.sha256()
    for d in ("training/train", "training/eval", "backend/app/vision"):
        for p in sorted((repo / d).glob("*.py")):
            h.update(f"{d}/{p.name}\0".encode() + hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()


def versions() -> dict:
    out = {"python": platform.python_version()}
    for m in ("torch", "torchvision", "onnx", "onnxruntime", "numpy", "opencv-python-headless", "opencv-python"):
        try:
            out[m] = importlib.metadata.version(m)
        except importlib.metadata.PackageNotFoundError:
            continue
    return out


def inputs(C, recipe_sha: str, infos: dict[str, dict]) -> dict:
    return {"code_sha256": code_sha256(C.REPO), "recipe_sha256": recipe_sha,
            "manifests": {t: i["real"]["manifest_sha256"] for t, i in infos.items()},
            "synth": {t: {d: s["labels_sha256"] for d, s in i["synth"].items()} for t, i in infos.items()}}


def start(C, infos: dict[str, dict], inp: dict, smoke: bool) -> Run:
    folder = C.RUNS / f"t4_{time.strftime('%Y%m%d_%H%M%S')}"
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit(f"data/runs/{folder.name} exists already; try again in a second") from None
    r = Run(C, folder, {
        "run": folder.name, "smoke": smoke, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": git_commit(C.REPO),
        "versions": versions(), "inputs": inp, "tasks": list(infos),
        "data": {t: {"files": i["real"]["files"], "classes": i["real"]["classes"], "synth": i["synth"], "skipped": i["skip"],
                     "drawn_only": i["drawn_only"]} for t, i in infos.items()},
        "seen": {t: D.used_pictures(i["real"]) for t, i in infos.items()}, "steps": {}})
    r.save()
    return r


def load_run(C, name: str) -> Run:
    if not RUN.fullmatch(name) or not (C.RUNS / name / "run.json").is_file():
        raise SystemExit(f"data/runs/{name}/run.json does not exist: --resume takes the name of a train_all.py run")
    return Run(C, C.RUNS / name, read_json(C.RUNS / name / "run.json", name))


# --------------------------------------------------------------------------- the table


def table(run: Run, infos: dict[str, dict], reports: dict[str, dict], split: str, smoke: bool) -> str:
    body = []
    for t, i in infos.items():
        if t not in reports:
            body.append(T.skipped(t, i["skip"]))
            continue
        d = run.state["data"][t]  # what the model was trained on, also when the manifest has grown since
        drawn = drawn_counts({"synth": d["synth"], "drawn_only": d["drawn_only"]})
        body += T.rows(t, TASKS[t], reports[t], d["classes"]["train"], drawn, None if i["drawn_only"] else i["real"]["classes"][split])
    if smoke:  # the word "real" must not stand beside a drawn picture
        body = [tuple(c.replace(" real (", " stand-in (") for c in r) for r in body]
    notes = ["'up to X%': the true rate can still be that high (95 % limit). Pictures of one day or photo look alike, so it is really higher.",
             "'Best guess' is the model's likeliest answer. 'At the app's limit' is what the app would report if the model had passed the "
             "safety gate. No model has passed it because of this run.",
             "A model that always says 'open' or 'unbuckled' makes no dangerous mistake either: look at RIGHT for the other classes too.",
             "Only labels marked human count for the safety gate."]
    if split == "val":
        notes.insert(0, "These val pictures also chose the model and its limit, so they flatter it, above all in the last column.")
    if any(i["drawn_only"] for t, i in infos.items() if t in reports):
        notes.insert(0, "BELT: trained and scored on DRAWN pictures only. That shows the code runs. It says nothing about real belts.")
    return T.render(f"{SMOKE_BANNER + chr(10) if smoke else ''}RESULTS ON {split.upper()} ({run.dir.name})", body, notes)


def publish(run: Run, split: str, text: str) -> None:
    (run.dir / f"table_{split}.txt").write_text(text + "\n", encoding="utf-8")
    print("\n" + text + "\n", flush=True)


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Check the data, train and score all three models, print one table.")
    ap.add_argument("--tasks", nargs="+", choices=list(TASKS), help="default: all three")
    ap.add_argument("--resume", metavar="RUN", help="go on with data/runs/RUN")
    ap.add_argument("--check-only", action="store_true", help="only check the data")
    ap.add_argument("--final-test", action="store_true", help="also score on the TEST split. Once, with your final models (use --resume)")
    ap.add_argument("--smoke", action="store_true", help="tiny run on drawn pictures in a temporary copy")
    a = ap.parse_args(argv)
    if a.smoke:
        if a.tasks or a.resume or a.check_only or a.final_test:
            ap.error("--smoke goes alone")
        from train.smoke import run_smoke

        print(SMOKE_BANNER, flush=True)
        return run_smoke()
    if a.check_only and (a.final_test or a.resume):
        ap.error("--check-only does not go with --final-test or --resume")
    if a.final_test:
        print(FINAL_WARNING, flush=True)
        if not a.resume:
            print("You gave no --resume, so new models are trained and then tested without anyone looking at them first.\n", flush=True)
    try:
        import common as C
    except ModuleNotFoundError as e:
        raise SystemExit(f"{e}. Run this with the training Python: training/.venv/Scripts/python (Mac: training/.venv/bin/python)") from e

    smoke = (C.REPO / SMOKE_MARK).is_file()
    run = load_run(C, a.resume) if a.resume else None
    raw = (C.REPO / "training" / "train" / "recipe.json").read_bytes()
    recipe = json.loads(raw)
    tasks = [t for t in TASKS if t in (a.tasks or (run.state["tasks"] if run else TASKS))]
    if run and (bad := [t for t in tasks if t not in run.state["tasks"]]):
        raise SystemExit(f"{run.dir.name} was started without {', '.join(bad)}; start a new run")
    old_models = bool(run and a.final_test)  # finished models, perhaps with test pictures that arrived later
    if old_models:
        tasks = finished(run, recipe, tasks)
    if a.final_test:
        for t in tasks:
            print(f"{t}: the test split was scored {times_tested(C, t)} times before", flush=True)
    infos = {t: check_task(C, t, recipe, a.final_test) for t in tasks}
    if lost := {t: i["missing"] for t, i in infos.items() if i["missing"]}:
        raise SystemExit("\nSTOPPED, nothing was trained: pictures are listed but not on this disk ("
                         + ", ".join(f"{t}: {n} missing" for t, n in lost.items())
                         + "). Get them (Ryan's zip, unpacked in the project folder) and run this again.")
    for t, i in infos.items():
        if i["skip"]:
            print(f"\nSKIPPING {t}: {i['skip']}", flush=True)
    todo = {t: i for t, i in infos.items() if not i["skip"]}
    if a.check_only:
        print(f"\ncheck passed: 0 missing. Ready to train: {', '.join(todo) or 'nothing'}", flush=True)
        return None
    if not todo:
        raise SystemExit("\nSTOPPED: no task has enough data, so nothing was trained")
    inp = inputs(C, hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(), infos)
    if run is None:
        run = start(C, infos, inp, smoke)
    elif old_models:
        for t, i in todo.items():
            D.require_unseen(t, i["real"]["samples"]["test"], run.state["seen"][t])
    else:
        require_same(run.state["inputs"], inp)
    print(f"\nrun folder: data/runs/{run.dir.name}", flush=True)
    if not old_models:
        for i in todo.values():
            run.train(i, recipe)
    val = {t: run.score(i, recipe, "synth" if i["drawn_only"] else "val") for t, i in todo.items()}
    publish(run, "val", table(run, infos, val, "val", smoke))
    if a.final_test:
        final_test(run, infos, todo, recipe, smoke)
    return None


def final_test(run: Run, infos: dict, todo: dict, recipe: dict, smoke: bool) -> None:
    reports = {}
    for t, i in infos.items():
        if t in todo and (i["drawn_only"] or not i["real"]["files"]["test"]["listed"]):
            infos = {**infos, t: {**i, "skip": "there are no real test pictures"}}
        elif t in todo:
            reports[t] = run.score(i, recipe, "test")
    if not reports:
        raise SystemExit("no task has test pictures, so nothing was tested")
    text = table(run, infos, reports, "test", smoke)
    text += "\n" + "\n".join(f"* {t}: its test split has now been scored {times_tested(run.C, t)} times in all." for t in reports)
    publish(run, "test", text)


def finished(run: Run, recipe: dict, tasks: list[str]) -> list[str]:
    """Tasks with a finished model in this run. An unfinished one stops: it is not a final model."""
    out = []
    for t in tasks:
        d = run.state["data"][t]
        if d["skipped"] or d["drawn_only"]:
            print(f"{t}: not tested, this run has no model of real pictures", flush=True)
            continue
        if any(s["key"] not in run.state["steps"] for s in train_steps(recipe, t, False)):
            raise SystemExit(f"{t}: this run has not finished training; first run --resume {run.dir.name} without --final-test")
        out.append(t)
    if not out:
        raise SystemExit("this run has no model to test")
    return out


def require_same(old: dict, new: dict) -> None:
    """Resuming must not mix two versions of the code or the data in one result (a subset of the tasks is fine)."""
    changed = [k for k in ("code_sha256", "recipe_sha256") if old[k] != new[k]]
    changed += [f"{k} of {t}" for k in ("manifests", "synth") for t, v in new[k].items() if old[k][t] != v]
    if changed:
        raise SystemExit(f"cannot go on with this run, something changed since it started: {', '.join(changed)}. Start a new run")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
