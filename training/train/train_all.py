"""One command: check the data, train the lap-bar, belt and phone models, score them, print one table.

    training/.venv/Scripts/python training/train/train_all.py --draw          # once: draws the practice pictures
    training/.venv/Scripts/python training/train/train_all.py                 # scores on val
    ... --check-only                 only the data check: listed, found and missing pictures per task
    ... --tasks belt phone           leave a task out
    ... --resume t4_20270102_101500  go on after a stop (finished steps are not repeated)
    ... --resume t4_20270102_101500 --final-test   score the finished models of that run on the test split. ONCE.
    ... --smoke                      a few minutes, drawn pictures in a temporary copy: shows the code runs, not that a model works

It runs the existing train_*.py and eval_*.py with the settings in recipe.json. Every run gets a new folder
data/runs/t4_<time>/ with run.json (what went in, what came out), a log per step and the table. It stops, with an exit
code other than 0, when a listed picture is missing or any step fails. Only a public picture may be missing (not a val or
test picture whose label a person confirmed): it is left out and counted. It never copies a model into models/ and never
writes gate.json. Test pictures are not opened without --final-test; only whether the files exist is looked up.
"""

from __future__ import annotations

import argparse
import contextlib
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
WRONG_PYTHON = "Run this with the training Python: training/.venv/Scripts/python (Mac: training/.venv/bin/python)"
try:
    from train import data_checks as D
    from train import draw as W
    from train import results_table as T
    from train import run_record
    from train.run_files import git_commit, only_window, write_json
    from train.tasks import TASKS
except ModuleNotFoundError as e:  # a plain Python has no cv2; also for --help
    raise SystemExit(f"{e}. {WRONG_PYTHON}") from e

FORMAT = 2  # of run.json
RUN = re.compile(r"t4_[0-9]{8}_[0-9]{6}")
CODE = ("training/train", "training/eval", "backend/app/vision")  # a run keeps to one version of the Python files in these
SMOKE_MARK = "SMOKE_ONLY.txt"  # exists only in the temporary copy that smoke.py makes
SMOKE_BANNER = "SMOKE RUN ON DRAWN PICTURES: this proves the code runs, not that the model works. Ignore every score."
FINAL_WARNING = """
WARNING: --final-test opens the TEST pictures. Their score is honest only once, for models you have already chosen.
If you change a model after seeing it, you need a new test day (docs/team/CAM.md, task 11).
"""


# --------------------------------------------------------------------------- the plan


def train_steps(recipe: dict, task: str, drawn_only: bool) -> list[dict]:
    """[{key, script, args}] in order, from recipe.json. ``--name`` is filled in when a step runs."""
    if task == "restraint":
        return [{"key": f"train:restraint:{s['name']}", "script": "train_restraint.py", "args": s["args"]}
                for s in recipe["restraint_stages"]]
    args = recipe[task]["args"] + (["--real"] if task == "belt" and not drawn_only else [])
    return [{"key": f"train:{task}", "script": f"train_{task}.py", "args": args}]


def check_stage_names(C, recipe: dict) -> None:
    """Before anything is trained: a lap-bar stage name that training or scoring would refuse, perhaps hours later. The last stage is
    scored under its own name, and eval_restraint.py keeps _val, _test and _synth for its own files."""
    names = [s["name"] for s in recipe["restraint_stages"]]
    for i, n in enumerate(names):
        last = i == len(names) - 1
        try:
            C.run_name(f"t4_20270101_000000_{n}_try9" + ("_final9" if last else ""))  # the longest that this script makes of it
        except C.UnsafeData as e:
            raise SystemExit(f"recipe.json: the lap-bar stage {n!r} cannot be used in a file name: {e}. Nothing was trained") from None
        if last and f"_{n}".casefold().endswith(("_val", "_test", "_synth")):
            raise SystemExit(f"recipe.json: the last lap-bar stage is called {n!r}, and a run whose name ends in _val, _test or _synth cannot "
                             "be scored. Give it another name. Nothing was trained")
    if len({n.casefold() for n in names}) < len(names):
        raise SystemExit("recipe.json: two lap-bar stages have the same name, so the second would never be trained. Nothing was trained")


def synth_of(args: list[str]) -> list[str]:
    out, on = [], False
    for a in args:
        on = a == "--synth" or (on and not a.startswith("--"))
        if on and a != "--synth":
            out.append(a)
    return out


def synth_folders(recipe: dict, task: str, drawn_only: bool) -> list[str]:
    """Drawn sets this task trains on, plus (last) the one it is scored on when there are no real pictures."""
    out: list[str] = []
    for step in train_steps(recipe, task, drawn_only):
        out += [f for f in synth_of(step["args"]) if f not in out]
    if drawn_only and recipe[task]["synth_test"] in out:
        raise SystemExit(f"recipe.json: {task} would be scored on the drawn pictures it is trained on")
    return out + ([recipe[task]["synth_test"]] if drawn_only else [])


#: train_all.py fills these in or must not use them. argparse also takes "--init=x" and shortened names, so those stop too.
RESERVED = ("--init-sha256", "--allow-missing", "--name")


def with_names(args: list[str], new: str, done: dict[str, dict]) -> list[str]:
    """The recipe's arguments with this run's names: --name, and --init from an earlier stage of THIS run with the hash
    its checkpoint had when that stage ended. Any other starting point stops: never an older run by accident."""
    out, it = [], iter(args)
    for a in it:
        if a == "--name":
            next(it, None)
        elif a == "--init":
            v = next(it, "")
            m = re.fullmatch(r"data/runs/([^/]+)/best\.pt", v)
            if not m or m[1] not in done:
                raise SystemExit(f"recipe.json starts from {v!r}, which is not an earlier stage of this run")
            s = done[m[1]]
            out += ["--init", f"data/runs/{s['name']}/best.pt", "--init-sha256", s["best_sha256"]]
        elif a.startswith("--") and ("=" in a or any(r.startswith(a) for r in RESERVED)):
            raise SystemExit(f"recipe.json: {a!r} is not allowed here; write options in full, with the value as the next item")
        else:
            out.append(a)
    return ["--name", new, *out]


def data_of(step: dict, task: str, info: dict) -> dict:
    """What the trainer must report in summary.json if it used exactly the data that was checked."""
    folders = synth_of(step["args"])
    real = info["real"]["classes"]["train"] if task == "phone" or "--real" in step["args"] else {}
    return {"manifest": info["real"]["manifest_sha256"], "files": {s: info["real"]["files"][s] for s in ("train", "val")},
            "synth_labels_sha256": [info["synth"][f]["labels_sha256"] for f in folders],
            "train_class_counts": [(real[c]["n"] if real else 0) + sum(info["synth"][f]["trained"].get(c, 0) for f in folders)
                                   for c in TASKS[task].classes]}


def require_same_data(key: str, want: dict, data: dict) -> None:
    got = {**{k: data.get(k) for k in want}, "manifest": (data.get("manifest") or {}).get("sha256"),
           "synth_labels_sha256": data.get("synth_labels_sha256", [])}
    if bad := [f"{k}: {got[k]} instead of {want[k]}" for k in want if got[k] != want[k]]:
        raise SystemExit(f"{key} was not trained on the data that was checked, so something changed after the data check "
                         f"({'; '.join(bad)}); start a new run")


# --------------------------------------------------------------------------- checks


def check_task(C, task: str, recipe: dict, final: bool, finished_models: bool = False) -> dict:
    """All checks of one task, printed. Missing pictures and drawn sets with other settings are only noted here: the caller
    stops for all tasks at once. ``finished_models``: nothing will be trained, so how a set was drawn no longer matters."""
    print(f"\n== {task} ==", flush=True)
    real = D.check_real(C, task, C.SPLITS if final else ("train", "val"))
    drawn_only = task == "belt" and real["manifest_sha256"] is None
    n = {k: sum(f[k] for f in real["files"].values()) for k in ("listed", "found", "missing")}
    info = {"task": task, "real": real, "drawn_only": drawn_only, "missing": n["missing"], "synth": {}, "skip": None, "bad_sets": []}
    print(f"{task} real pictures: listed={n['listed']} found={n['found']} missing={n['missing']}"
          + ("" if final else f" (of these test={real['files']['test']['listed']}, not opened)"), flush=True)
    if gone := {s: f["public_missing"] for s, f in real["files"].items() if f.get("public_missing")}:
        print(f"{task} LEFT OUT: {sum(gone.values())} public pictures that are not on this disk ("
              + ", ".join(f"{s} {k}" for s, k in gone.items()) + "). Nothing is trained or scored on them.", flush=True)
    own = D.own_footage(C, task)
    print(f"{task} own footage: listed {own['listed']}, found {own['found']}\n{task} pictures under {own['folder']} that no "
          f"{task} label lists: {len(own['unlisted'])}", flush=True)
    if own["unlisted"]:
        print(f"WARNING: they are NOT used, e.g. {D.shown(own['unlisted'][:2])}. New pictures need Ryan's new labels (git merge "
              "origin/main); pictures that were taken back must be deleted here.", flush=True)
    if real["manifest_sha256"] is None and not drawn_only:
        info["skip"] = f"there is no training/data/{task}_manifest.jsonl"
        return info
    asked = {s["out"]: s for _, s in W.sets(recipe, [task])}
    for folder in synth_folders(recipe, task, drawn_only):
        if folder not in asked:
            print(f"note: recipe.json does not say how {folder} was drawn, so its settings were not checked", flush=True)
        elif not finished_models and not W.absent(C.REPO / folder) and (why := W.why_not(task, C.REPO / folder, asked[folder])):
            info["bad_sets"].append(f"{folder}: {why}")
            continue
        s = info["synth"][folder] = D.check_synth(C, task, folder)
        info["missing"] += s["missing"]
        print(f"{task} drawn pictures, {folder}: listed={s['listed']} found={s['found']} missing={s['missing']}", flush=True)
    if drawn_only:
        print("belt: there is no training/data/belt_manifest.jsonl, so ONLY DRAWN belts are used. The scores say nothing "
              "about real belts.", flush=True)
    if info["missing"] or info["bad_sets"]:
        return info
    if info["synth"]:
        frac = {"restraint": 0.05, "belt": 0.15}[task]  # the trainers' defaults; a wrong one is noticed after training
        args = train_steps(recipe, task, drawn_only)[0]["args"]
        if "--synth-val-frac" in args:
            frac = float(args[args.index("--synth-val-frac") + 1])
        scored_only = recipe[task]["synth_test"] if drawn_only else None
        D.check_usable(C, task, info["synth"], scored_only, frac)
        # the trainer says this too, but hours later: a model made from these sets would be refused by the gate and the final test
        drawn = run_record.drawn_sources([C.REPO / f for f in info["synth"] if f != scored_only], C.MANIFESTS, C.DATA_TRAIN, C.REPO)
        run_record.warn_unknown(drawn)
        run_record.warn_reused(C, task, drawn)
    info["skip"] = D.not_enough(task, TASKS[task], real, drawn_counts(info), drawn_only)
    if info["skip"] is None:
        for why, ids in D.picture_warnings(C, real["samples"]["train"] + real["samples"]["val"]).items():
            if ids:
                print(f"note: {len(ids)} {why} pictures, e.g. {D.shown(ids)}", flush=True)
    return info


def drawn_counts(info: dict) -> dict[str, int]:
    """Drawn pictures per class that are trained on (not those held out for choosing or only scored)."""
    n: dict[str, int] = {}
    for s in info["synth"].values():
        for c, k in s["trained"].items():
            n[c] = n.get(c, 0) + k
    return n


def times_tested(C, task: str) -> int:
    """How often the test split of this task was scored before, from history.jsonl (records before task 4 have no split).
    "At least": a script that writes no record, or a deleted line, is not seen."""
    p = C.REPO / "training" / "eval" / "history.jsonl"
    recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []
    recs = [r for r in recs if r.get("task") == task]
    scored = [r for r in recs if r.get("kind") == "eval"
              and (r["split"] in ("test", "real test") if "split" in r else r.get("test_n") is not None)]
    done = {(r["model_sha256"], r.get("manifest_sha256"), n) for r in scored for n in (r.get("name"), None)}
    # the note this script makes before an evaluation is the same look as the evaluation; a mining run is its own look.
    # The name of the report tells two tests with the same lists apart (older notes have no name).
    return len(scored) + sum(r.get("kind") == "test_use" and (
        "by" in r or (r["model_sha256"], r["manifest_sha256"], r.get("name")) not in done) for r in recs)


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
                         f"{C.public_path(log, C.REPO)}. After fixing the cause: --resume {log.parent.name}. "
                         f"But if the fix, or a git pull, changes recipe.json or a Python file in {', '.join(CODE)}, training cannot go on "
                         "in this run: start a new one (only --final-test of finished models still works)")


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
        """The step also gets a file of its own first: if run.json cannot be saved, --resume still knows it is done."""
        r = self.state["steps"][key] = {**result, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        write_json(self.log(key).with_suffix(".done.json"), {"key": key, "result": r})
        self.save()
        return r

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
                args = with_names(step["args"], new, names)
                if "--init" in args:
                    start, sha = args[args.index("--init") + 1], args[args.index("--init-sha256") + 1]
                    if not (C.REPO / start).is_file() or D.file_sha256(C.REPO / start) != sha:
                        raise SystemExit(f"{start} is missing or is not the file this run made; start a new run")
                run_step(C, f"training/train/{step['script']}", args, self.log(key))
                s = read_json(C.RUNS / new / "summary.json", key)
                onnx, best = C.RUNS / new / TASKS[task].onnx, C.RUNS / new / "best.pt"
                if s["task"] != task or s["name"] != new or not best.is_file() or not onnx.is_file() or s["onnx_sha256"] != D.file_sha256(onnx):
                    raise SystemExit(f"FAILED: {key} did not leave the model that its summary.json describes")
                require_same_data(key, data_of(step, task, info), s["data"])
                self.finish(key, name=new, onnx_sha256=s["onnx_sha256"], best_sha256=D.file_sha256(best), selection_on=s["selection_on"], best_epoch=s["best_epoch"])
            names[stage] = self.state["steps"][key]

    def report(self, task: str, name: str, split: str) -> Path:
        tag = {"synth": "_synth", "val": "_val", "test": "_test" if task == "belt" else ""}[split]
        return self.C.REPO / "training" / "eval" / "reports" / f"{task}_{name}{tag}.json"

    def val_step(self, task: str, model_sha256: str) -> str | None:
        """The step in which this run scored this very model on val, whatever the lists looked like then."""
        return next((k for k, s in self.state["steps"].items() if k.startswith(f"eval:{task}:val:") and s["model_sha256"] == model_sha256), None)

    def test_name(self, task: str, key: str, name: str) -> str:
        """The --name of a final test. One on other pictures than an earlier one gets a name that no report has, so the
        earlier report stays. After a crash the same test keeps its name, unless it had already written its report: the
        lists can have changed since, and then that name would be refused for ever."""
        for t in reversed(self.state["tested"].get(task, [])):
            if t.get("key") == key and (key in self.state["steps"] or not self.report(task, t["name"], "test").exists()):
                return t["name"]
        if key in self.state["steps"]:
            return name  # tested before names were written down
        n, new = 1, name
        while self.report(task, new, "test").exists() or any(t.get("name") == new for t in self.state["tested"].get(task, [])):
            n += 1
            new = f"{name}_final{n}"
        return new

    def score(self, info: dict, recipe: dict, split: str) -> dict:
        """The evaluation report of the last model of a task, made by eval_<task>.py and checked against what went in."""
        C, task = self.C, info["task"]
        last = train_steps(recipe, task, info["drawn_only"])[-1]["key"]
        model, sha = self.model(task, last), self.state["steps"][last]["onnx_sha256"]
        name, manifest = self.state["steps"][last]["name"], info["real"]["manifest_sha256"]
        key = f"eval:{task}:{split}:{(manifest or 'drawn')[:16]}"
        if split == "val":  # the lists can grow after training, but val itself was checked to be the same: never score it twice
            key = self.val_step(task, sha) or key
        elif split == "test":
            old = key  # as the first version named it: by the lists
            if old not in self.state["steps"] or info["real"]["files"]["test"].get("public_missing"):
                key = f"eval:{task}:test:{D.test_identity(info['real']['samples']['test'])}"
            name = self.test_name(task, key, name)
        path = self.report(task, name, split)
        if key not in self.state["steps"]:
            args = ["--model", C.public_path(model, C.REPO), "--name", name]
            args += ["--synth", recipe[task]["synth_test"]] if split == "synth" else ["--split", split]
            if split == "test":  # noted before a test picture is scored, so a crash cannot hide it
                val = self.state["steps"][self.val_step(task, sha)]
                self.state["tested"].setdefault(task, []).append({
                    "key": key, "name": name,
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "manifest_sha256": manifest, "code_sha256": code_sha256(C.REPO),
                    "left_out": info["real"]["left_out"], "pictures": D.labels_of(info["real"]["samples"]["test"])})
                self.save()
                C.append_history({"kind": "test_use", "task": task, "run": self.dir.name, "name": name, "model_sha256": sha,
                                  "manifest_sha256": manifest, "threshold": val["threshold"], "test_listed": info["real"]["files"]["test"]["listed"],
                                  "left_out": info["real"]["left_out"], "git_commit": git_commit(C.REPO),
                                  "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
            run_step(C, f"training/eval/eval_{task}.py", args, self.log(key))
            r = read_json(path, key)
            if r["model_sha256"] != sha or (r["data"].get("manifest") or {}).get("sha256") != manifest:
                raise SystemExit(f"FAILED: the report {path.name} is about another model or other data")
            if split == "synth" and r["synth_labels_sha256"] != info["synth"][recipe[task]["synth_test"]]["labels_sha256"]:
                raise SystemExit(f"FAILED: {recipe[task]['synth_test']} changed after the data check; start a new run")
            self.finish(key, report=path.name, report_sha256=D.file_sha256(path), threshold=r["threshold"], model_sha256=sha)
        elif not path.is_file() or D.file_sha256(path) != self.state["steps"][key]["report_sha256"]:
            raise SystemExit(f"reports/{path.name} is missing or was changed since it was made; start a new run")
        else:
            print(f"\n{key}: already done", flush=True)
        return read_json(path, key)


def code_sha256(repo: Path) -> str:
    h = hashlib.sha256()
    for d in CODE:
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


def start(C, infos: dict[str, dict], inp: dict, recipe: dict, smoke: bool) -> Run:
    folder = C.RUNS / f"t4_{time.strftime('%Y%m%d_%H%M%S')}"
    r = Run(C, folder, {
        "format": FORMAT, "recipe": recipe, "run": folder.name, "smoke": smoke, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": git_commit(C.REPO),
        "versions": versions(), "inputs": inp, "tasks": list(infos),
        "data": {t: {"files": i["real"]["files"], "classes": i["real"]["classes"], "synth": i["synth"], "skipped": i["skip"],
                     "left_out": i["real"]["left_out"], "drawn_only": i["drawn_only"]} for t, i in infos.items()},
        "seen": {t: D.used_pictures(i["real"]) for t, i in infos.items()}, "steps": {}, "tested": {}})
    try:
        folder.mkdir(parents=True)  # last, so that an error above leaves no empty run behind
    except FileExistsError:
        raise SystemExit(f"data/runs/{folder.name} exists already; try again in a second") from None
    return r


def find_run(C, name: str) -> Path:
    if not RUN.fullmatch(name) or not (C.RUNS / name / "run.json").is_file():
        raise SystemExit(f"data/runs/{name}/run.json does not exist: --resume takes the name of a train_all.py run")
    return C.RUNS / name


def load_run(C, folder: Path) -> Run:
    """Only while holding the run's lock, or it could be the state from before the other window's last step."""
    run = Run(C, folder, read_json(folder / "run.json", folder.name))
    if run.state.get("format") != FORMAT:
        raise SystemExit(f"{folder.name} was made by another version of train_all.py; start a new run")
    for p in sorted(folder.glob("*.done.json")):  # a step that ended while run.json could not be saved
        s = read_json(p, folder.name)
        run.state["steps"].setdefault(s["key"], s["result"])
    return run


# --------------------------------------------------------------------------- the table


def why_absent(run: Run, infos: dict[str, dict], t: str) -> str:
    d = run.state["data"].get(t)
    if d is None:
        return "LEFT OUT with --tasks when this run was started"
    if d["skipped"]:
        return f"SKIPPED: {d['skipped']}"
    if t in infos and infos[t]["skip"]:
        return f"SKIPPED: {infos[t]['skip']}"
    return "NOT TESTED: trained on drawn pictures only" if d["drawn_only"] else "LEFT OUT with --tasks"


def left_out(t: str, info: dict, split: str) -> list[str]:
    """A picture the model got wrong can be excluded afterwards, so the table says what was not scored."""
    parts = [f"{where}: " + ", ".join(f"{k}={n}" for k, n in info["real"]["left_out"].get(s, {}).items())
             for s, where in ((split, f"marked {split}"), ("no split", "without a split")) if info["real"]["left_out"].get(s)]
    return [f"{t}: records nobody scored, {'; '.join(parts)}."] if parts else []


def table(run: Run, infos: dict[str, dict], reports: dict[str, dict], split: str, smoke: bool, notes: list[str]) -> str:
    """Always a line for all three tasks: a table without one would look complete."""
    body, first = [], list(notes)
    for t in TASKS:
        if t not in reports:
            body.append(T.absent(t, why_absent(run, infos, t)))
            continue
        i, d = infos[t], run.state["data"][t]  # d: what the model was trained on, also when the manifest has grown since
        drawn = drawn_counts({"synth": d["synth"]})
        body += T.rows(t, TASKS[t], reports[t], d["classes"]["train"], drawn, None if i["drawn_only"] else i["real"]["classes"][split])
        first += T.warnings(t, reports[t]) + ([] if i["drawn_only"] else left_out(t, i, split))
        gone = {s: d["files"][s] for s in ("train", "val")}  # when the model was made
        if n := sum(f.get("public_missing", 0) for f in gone.values()):
            first.append(f"{t}: this model was made without {n} of the {sum(f['listed'] for f in gone.values())} listed train and val pictures, "
                         f"public ones that were not on this disk{D.many_left_out(gone, run.C.MANY_LEFT_OUT)}.")
    if smoke:  # the word "real" must not stand beside a drawn picture
        body = [tuple(c.replace(" real (", " stand-in (") for c in r) for r in body]
    if split == "val":
        first.insert(0, "These val pictures also chose the model and its limit, so they flatter it, above all in the last column.")
    if any(infos[t]["drawn_only"] for t in reports):
        first.insert(0, "BELT: trained and scored on DRAWN pictures only. That shows the code runs. It says nothing about real belts.")
    return T.render(f"{SMOKE_BANNER + chr(10) if smoke else ''}RESULTS ON {split.upper()} ({run.dir.name})", body, [
        *first,
        "'up to X%': the true rate can still be that high (95 % limit), counting each filming day or photo as one piece of evidence.",
        "'Best guess' is the model's likeliest answer. For the lap bar and the belt, 'at the app's limit' is what the app would report "
        "if the model had passed the safety gate. For phones both limits are shown, each with its name. No model has passed the gate "
        "because of this run.",
        "A model that always says 'open' or 'unbuckled' makes no dangerous mistake either: look at RIGHT and 'accepted' too.",
        "Only labels marked human count for the safety gate."])


def publish(run: Run, split: str, text: str) -> None:
    """A saved table is never replaced: another one gets the next number."""
    n, path = 1, run.dir / f"table_{split}.txt"
    while path.exists() and path.read_text(encoding="utf-8") != text + "\n":
        n += 1
        path = run.dir / f"table_{split}_{n}.txt"
    path.write_text(text + "\n", encoding="utf-8")
    print(f"\n{text}\n\nsaved as data/runs/{run.dir.name}/{path.name}\n", flush=True)


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Check the data, train and score all three models, print one table.")
    ap.add_argument("--tasks", nargs="+", choices=list(TASKS), help="default: all three")
    ap.add_argument("--resume", metavar="RUN", help="go on with data/runs/RUN")
    ap.add_argument("--check-only", action="store_true", help="only check the data")
    ap.add_argument("--draw", action="store_true", help="draw the practice pictures that are not there yet, then stop")
    ap.add_argument("--final-test", action="store_true", help="also score on the TEST split. Once, with your final models (use --resume)")
    ap.add_argument("--smoke", action="store_true", help="tiny run on drawn pictures in a temporary copy")
    a = ap.parse_args(argv)
    if a.smoke:
        if a.tasks or a.resume or a.check_only or a.final_test or a.draw:
            ap.error("--smoke goes alone")
        from train.smoke import run_smoke

        print(SMOKE_BANNER, flush=True)
        return run_smoke()
    if a.check_only and (a.final_test or a.resume):
        ap.error("--check-only does not go with --final-test or --resume")
    if a.draw and (a.final_test or a.resume or a.check_only):
        ap.error("--draw goes alone, or with --tasks")
    if a.final_test:
        print(FINAL_WARNING, flush=True)
        if not a.resume:
            print("You gave no --resume, so new models are trained and then tested without anyone looking at them first.\n", flush=True)
    try:
        import common as C
    except ModuleNotFoundError as e:
        raise SystemExit(f"{e}. {WRONG_PYTHON}") from e

    if a.draw:
        recipe = json.loads((C.REPO / "training" / "train" / "recipe.json").read_bytes())
        return W.draw(C, recipe, [t for t in TASKS if t in (a.tasks or TASKS)])
    with contextlib.ExitStack() as held:
        run_all(C, a, held)


def run_all(C, a: argparse.Namespace, held: contextlib.ExitStack) -> None:
    smoke, run = (C.REPO / SMOKE_MARK).is_file(), None
    if a.resume:
        folder = find_run(C, a.resume)
        held.enter_context(only_window(folder))
        run = load_run(C, folder)
    raw = (C.REPO / "training" / "train" / "recipe.json").read_bytes()
    # A run keeps the recipe it was started with, or a later edit of recipe.json could make the final test score an
    # earlier stage. Going on with training also needs the file to be unchanged (require_same).
    recipe = run.state["recipe"] if run else json.loads(raw)
    tasks = [t for t in TASKS if t in (a.tasks or (run.state["tasks"] if run else TASKS))]
    if run and (bad := [t for t in tasks if t not in run.state["tasks"]]):
        raise SystemExit(f"{run.dir.name} was started without {', '.join(bad)}; start a new run")
    if "restraint" in tasks:
        check_stage_names(C, recipe)
    old_models = bool(run and a.final_test)  # finished models, perhaps with test pictures that arrived later
    if old_models:
        tasks = finished(run, recipe, tasks)
    if a.final_test:
        for t in tasks:
            print(f"{t}: the test split was scored at least {times_tested(C, t)} times before", flush=True)
    infos = {t: check_task(C, t, recipe, a.final_test, old_models) for t in tasks}
    if bad := [b for i in infos.values() for b in i["bad_sets"]]:
        raise SystemExit("\nSTOPPED, nothing was trained: drawn pictures cannot be used:\n  " + "\n  ".join(bad) + f"\n{W.HOW}")
    if lost := {t: i["missing"] for t, i in infos.items() if i["missing"]}:
        raise SystemExit("\nSTOPPED, nothing was trained: pictures are listed but not on this disk ("
                         + ", ".join(f"{t}: {n} missing" for t, n in lost.items())
                         + "). Our own are in Ryan's zip (unpack it in the project folder); a public val or test picture that a person "
                         "confirmed has to be downloaded again. Then run this again.")
    for t, i in infos.items():
        if i["skip"]:
            print(f"\nSKIPPING {t}: {i['skip']}", flush=True)
    todo = {t: i for t, i in infos.items() if not i["skip"]}
    if a.check_only:
        for t, i in todo.items():
            if n := sum(f.get("public_missing", 0) for f in i["real"]["files"].values()):
                of = sum(f["listed"] for f in i["real"]["files"].values())
                print(f"\n{t}: {n} of {of} listed pictures are LEFT OUT, public ones that are not on this disk"
                      + D.many_left_out(i["real"]["files"], C.MANY_LEFT_OUT), flush=True)
        print(f"\ncheck passed: 0 missing. Ready to train: {', '.join(todo) or 'nothing'}", flush=True)
        return
    if not todo:
        raise SystemExit("\nSTOPPED: no task has enough data, so nothing was trained")
    inp = inputs(C, hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(), infos)
    notes = []
    if run is None:
        run = start(C, infos, inp, recipe, smoke)
        held.enter_context(only_window(run.dir))
        run.save()
    elif old_models:
        for t, i in todo.items():
            D.require_unseen(t, i["real"]["samples"]["test"], run.state["seen"][t])
            D.require_same_val(t, i["real"]["samples"]["val"], run.state["seen"][t])
        if inp["code_sha256"] != run.state["inputs"]["code_sha256"]:
            notes.append("THE CODE CHANGED since these models were trained; the test scores come from the new code.")
            print(f"note: {notes[0]}", flush=True)
    else:
        require_same(run.state["inputs"], inp)
        for t, i in infos.items():
            D.require_same_pictures(t, i["real"], run.state["seen"][t])
    print(f"\nrun folder: data/runs/{run.dir.name}", flush=True)
    if not old_models:
        for i in todo.values():
            run.train(i, recipe)
    val = {t: run.score(i, recipe, "synth" if i["drawn_only"] else "val") for t, i in todo.items()}
    publish(run, "val", table(run, infos, val, "val", smoke, notes))
    if a.final_test:
        final_test(run, infos, todo, recipe, smoke, notes)
    print(files_to_send(run, infos, todo, recipe, smoke), flush=True)


def files_to_send(run: Run, infos: dict, todo: dict, recipe: dict, smoke: bool) -> str:
    """The last lines of a run: the model file of each task, still exactly the file that was scored."""
    lines = ["MODEL FILES OF THE SMOKE RUN (do not send them, they learned nothing real):" if smoke else
             "FILES FOR JOSEPH (put them on the private drive, never on GitHub):"]
    for t in TASKS:
        if t not in todo:
            lines.append(f"  {t}: no file, the table says why")
            continue
        last = train_steps(recipe, t, infos[t]["drawn_only"])[-1]["key"]
        path, sha = run.model(t, last), run.state["steps"][last]["onnx_sha256"]
        lines.append(f"  {t}: {run.C.public_path(path, run.C.REPO)} (sha256 {sha[:16]}"
                     + (", trained on DRAWN belts only)" if infos[t]["drawn_only"] else ")"))
    return "\n".join(lines)


def final_test(run: Run, infos: dict, todo: dict, recipe: dict, smoke: bool, notes: list[str]) -> None:
    reports, notes = {}, list(notes)
    for t, i in todo.items():  # all tasks first: nothing is scored, and no use of the test is noted, for a model that could never pass
        if not i["drawn_only"] and i["real"]["files"]["test"]["listed"]:
            model = run.model(t, train_steps(recipe, t, False)[-1]["key"])
            seen = run_record.require_honest_test(t, model, D.file_sha256(model), i["real"]["samples"], run.C.RUNS, "--final-test")
            run_record.require_no_copies(i["real"]["samples"], seen["pixels"], "--final-test")
    for t, i in infos.items():
        if t in todo and (i["drawn_only"] or not i["real"]["files"]["test"]["listed"]):
            infos = {**infos, t: {**i, "skip": "there are no real test pictures"}}
        elif t in todo:
            if bad := D.changed_since(run.state["tested"].get(t, []), i["real"]["samples"]["test"]):
                notes.insert(0, f"{t}: NOT THE SAME TEST. {len(bad)} pictures that an earlier final test of this run scored are now "
                                f"gone or labelled otherwise: {D.shown(bad)}. If they were mistakes, this score is not honest.")
            reports[t] = run.score(i, recipe, "test")
    if not reports:
        raise SystemExit("no task has test pictures, so nothing was tested")
    text = table(run, infos, reports, "test", smoke, notes)
    text += "\n" + "\n".join(f"* {t}: its test split has now been scored at least {times_tested(run.C, t)} times in all." for t in reports)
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
