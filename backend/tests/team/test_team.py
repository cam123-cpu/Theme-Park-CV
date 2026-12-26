"""scripts/team.py: file ownership and the pre-push branch guard, run against real git repos."""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("ctd_team", REPO / "scripts" / "team.py")
team = importlib.util.module_from_spec(spec)
spec.loader.exec_module(team)


@pytest.mark.parametrize(("path", "who"), [
    ("backend/app/vision/belt.py", "cam"), ("training/train/x.py", "cam"), ("docs/MODEL_CARD_belt.md", "cam"),
    ("training/data/belt_manifest.jsonl", "ryan"), ("backend/tests/training/t.py", "ryan"),
    ("backend/app/vision/pipeline.py", "joseph"), ("frontend/src/App.tsx", "joseph"), ("AGENTS.md", "joseph"),
])  # fmt: skip
def test_owner(path, who):
    assert team.owner(path) == who


def test_owned_paths_exist_or_are_planned():
    planned = {"backend/tests/models/", "docs/FILMING.md"}
    for prefix in (p for ps in team.OWNERS.values() for p in ps if p not in planned):
        parent, name = (REPO / prefix).parent, Path(prefix).name
        assert any(f.name.startswith(name) for f in parent.iterdir()), f"stale ownership entry {prefix}"


@pytest.fixture
def clone(tmp_path):
    def git(*a, cwd):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=cwd,
                              capture_output=True, text=True)  # fmt: skip

    remote, work = tmp_path / "remote.git", tmp_path / "work"
    git("init", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    git("clone", str(remote), str(work), cwd=tmp_path)
    for rel in ("scripts/team.py", ".githooks/pre-push"):
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, work / rel)
    (work / "training/data").mkdir(parents=True)
    (work / "training/data/a.py").write_text("x = 1\n" * 20)
    run = lambda *a: git(*a, cwd=work)  # noqa: E731
    run("switch", "-c", "main")
    run("add", "-A")
    run("commit", "-m", "base")
    assert run("push", "-u", "origin", "main").returncode == 0
    subprocess.run([sys.executable, "scripts/team.py", "setup", "cam"], cwd=work, check=True, capture_output=True)
    run("switch", "-c", "cam/work")

    def commit(rel):
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text("y = 2\n")
        run("add", "-A")
        run("commit", "-m", rel)

    return run, commit


pytestmark = pytest.mark.skipif(not shutil.which("git"), reason="needs git")


def test_own_branch_and_files_can_be_pushed(clone):
    run, commit = clone
    commit("training/train/new.py")
    r = run("push", "origin", "cam/work")
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("target", ["main", "ryan/work", "joseph/x", "camille/x"])
def test_other_branches_refused(clone, target):
    run, commit = clone
    commit("training/train/new.py")
    r = run("push", "origin", f"HEAD:{target}")
    assert r.returncode != 0 and "is not yours" in r.stderr


def test_deleting_teammates_branch_refused(clone):
    run, _ = clone
    run("push", "--no-verify", "origin", "HEAD:ryan/work")
    assert run("push", "origin", "--delete", "ryan/work").returncode != 0


def test_teammates_file_refused_even_when_moved(clone):
    run, _ = clone
    Path(run("rev-parse", "--show-toplevel").stdout.strip(), "training/train").mkdir()
    run("mv", "training/data/a.py", "training/train/a.py")
    run("commit", "-m", "steal")
    r = run("push", "origin", "cam/work")
    assert r.returncode != 0 and "training/data/a.py belongs to ryan" in r.stderr


@pytest.mark.parametrize(
    ("path", "ignored"),
    [
        ("sample_data/myclip.mp4", True),
        ("day1_setup03_bar-up.mp4", True),
        ("IMG_1234.MOV", True),
        ("docs/photo.JPG", True),
        ("photo.heic", True),
        ("Screenshot 2026-12-24.png", True),
        ("consent.pdf", True),
        ("belt_classifier.onnx", True),
        ("ctd.sqlite3-wal", True),
        (".env.local", True),
        ("own_images.zip", True),  # the picture handoff, copied into the project folder to unzip it there
        ("training/train/Own_Images.ZIP", True),
        ("own_images.zip.part", True),
        ("day1.7z", True),
        ("crops.tar.gz", True),
        ("crops.tgz", True),
        ("day1.rar", True),
        ("frames.gz", True),
        ("frames.bz2", True),
        ("frames.xz", True),
        ("frames.zst", True),
        ("sample_data/synthetic_station.mp4", False),
        ("docs/img/new.png", True),
        ("training/eval/reports/failures_r3.png", True),  # contact sheets of photos of people
        ("training/eval/learning_curve.png", False),
        ("docs/img/dashboard.png", False),
        ("training/data/belt_manifest.jsonl", False),
        # less common formats of the same things
        ("demo.gif", True),  # a GIF of the demo for the README or a pitch shows whoever sat in the chairs
        ("docs/img/Demo.GIF", True),
        ("photo.webp", True),
        ("photo.bmp", True),
        ("scan.tif", True),
        ("Scan.TIFF", True),
        ("IMG_0001.HEIF", True),
        ("photo.avif", True),
        ("raw.dng", True),
        ("old_phone.3gp", True),
        ("clip.wmv", True),
        ("consent_form.docx", True),
        ("Consent.DOC", True),
        ("consent.pages", True),
        ("training/train/best.pth", True),
        ("last.ckpt", True),
        ("model.safetensors", True),
        ("photo.jfif", True),  # what Windows calls a photo saved from a web page
        ("IMG_0001.CR3", True),
        ("IMG_0001.nef", True),
        ("IMG_0001.ARW", True),
        ("clip.mpg", True),
        ("clip.MPEG", True),
        ("00001.m2ts", True),
        ("clip.3gpp", True),
        ("consent.odt", True),
        ("consent.rtf", True),
        ("weights.h5", True),
        ("model.pkl", True),
        ("model.tflite", True),
        ("server.key", True),
        ("server.pem", True),
        # ordinary project files still go in
        ("frontend/vite.config.mts", False),  # so .mts cannot be on the list, although some cameras film .MTS
        ("docs/team/NEW.md", False),
        ("frontend/src/components/bench/New.tsx", False),
        ("frontend/src/components/livecv/new.cases.json", False),
        ("training/label_tool/new.html", False),
        ("scripts/new_tool.py", False),
        ("config/rides/new_ride.yaml", False),
    ],
)
def test_git_never_picks_up_footage_photos_or_models(path, ignored):
    """The repo is public: `git add .` must not take them, wherever they were saved."""
    # core.ignorecase=false: a Mac ignores case by itself, GitHub's Linux machines do not
    cmd = ["git", "-c", "core.ignorecase=false", "check-ignore", "-q", "--no-index", path]
    assert subprocess.run(cmd, cwd=REPO).returncode == (0 if ignored else 1)


RUN_BY_A_SHELL = ("*.sh", ".githooks", "Makefile")


def _stored_line_ends() -> dict[str, tuple[str, str]]:
    """path -> (line ends as stored in git, the eol attribute) for every file a shell or make runs."""
    out = subprocess.run(
        ["git", "ls-files", "--eol", "--", *RUN_BY_A_SHELL],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    rows = {}
    for line in out.splitlines():
        info, path = line.split("\t", 1)
        stored, _worktree, *attr = info.split()
        rows[path] = (stored, " ".join(attr))
    return rows


def test_scripts_are_stored_with_unix_line_ends():
    """A Mac or Linux cannot run a script saved with Windows line ends. `make dev` and `make verify` died at once
    ("bash\\r: No such file or directory") because dev.sh and verify_all.sh were stored that way."""
    rows = _stored_line_ends()
    for must in ("scripts/setup.sh", "scripts/run_bench.sh", "scripts/dev.sh", "scripts/verify_all.sh",
                 "scripts/_common.sh", ".githooks/pre-push", "Makefile"):  # fmt: skip
        assert must in rows, f"{must} is not in the list, so this test looks at too little"
    wrong = {p: stored for p, (stored, _) in rows.items() if stored != "i/lf"}
    assert not wrong, f"stored with Windows line ends, a Mac cannot run them: {wrong}"
    # the attribute is what keeps them that way when someone commits from Windows
    unprotected = [p for p, (_, attr) in rows.items() if "eol=lf" not in attr]
    assert not unprotected, f".gitattributes does not force Unix line ends for: {unprotected}"


def test_shell_scripts_parse():
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs bash (Linux or macOS)")
    for path in _stored_line_ends():
        if path.endswith(".sh") or path.startswith(".githooks/"):
            r = subprocess.run(["bash", "-n", path], cwd=REPO, capture_output=True, text=True)
            assert r.returncode == 0 and not r.stderr, f"{path}: {r.stderr}"


# What the bash on every Mac (version 3.2) cannot do. Linux and the automatic checks run bash 5, so nothing else
# notices: scripts/dev.sh used "wait -n", and on a Mac that line did nothing.
NOT_IN_MAC_BASH = {
    "wait -n": r"\bwait\s+-[a-z]*n",
    "an associative array (declare -A)": r"\b(declare|local|typeset)\s+-[a-zA-Z]*A",
    "mapfile, readarray or coproc": r"\b(mapfile|readarray|coproc)\b",
    "${name,,} or ${name^^}": r"\$\{[A-Za-z_][A-Za-z0-9_]*(\[[^\]]*\])?(,|\^)",
    "${name@Q}": r"\$\{[A-Za-z_][A-Za-z0-9_]*(\[[^\]]*\])?@[A-Za-z]\}",
    "&>> or |&": r"&>>|\|&",
    "case fall-through (;& or ;;&)": r";;?&",
}
MAC_BASH_CANNOT = ["wait -n \"$a\" \"$b\"", "declare -A seen", "local -A m=()", "mapfile -t lines < f", "x=${name,,}",
                   "x=${arr[0]^^}", "echo ${v@Q}", "cmd &>> log", "cmd |& tee log", "a) x ;;&", "a) x ;&"]  # fmt: skip
MAC_BASH_CAN = ['for p in ${pids[@]+"${pids[@]}"}; do', "local -a list=()", 'wait "$pid"', "wait", "cmd 2>&1 | tee log",
                "a || b &", "a) x ;;", 'x="${1:-}"', "echo ${#pids[@]}", "cmd >/dev/null 2>&1 &", "declare -a seen"]  # fmt: skip


def _not_in_mac_bash(line: str) -> list[str]:
    if line.lstrip().startswith("#"):
        return []
    return [what for what, pattern in NOT_IN_MAC_BASH.items() if re.search(pattern, line)]


def test_scripts_use_only_what_the_bash_on_a_mac_can_do():
    for line in MAC_BASH_CANNOT:
        assert _not_in_mac_bash(line), f"the check misses: {line}"
    for line in MAC_BASH_CAN:
        assert not _not_in_mac_bash(line), f"the check wrongly refuses: {line}"
    bad = []
    for path in _stored_line_ends():
        text = (REPO / path).read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), 1):
            bad += [f"{path}:{number}: {what}" for what in _not_in_mac_bash(line)]
    assert not bad, f"macOS ships bash 3.2, which cannot run this: {bad}"


# "make lint", "make verify" and scripts\verify_all.ps1 also lint scripts/ and eval/. The automatic checks only lint
# backend/, so one import block in eval/run_eval.py failed that step on every computer and nothing noticed.
LINT_SETTINGS = ["--config", "pyproject.toml", "--config", "src = ['.', '../eval']"]


def test_the_lint_step_of_make_verify_passes_for_scripts_and_eval():
    r = subprocess.run([sys.executable, "-m", "ruff", "check", "--no-cache", *LINT_SETTINGS, "../scripts", "../eval"],
                       cwd=REPO / "backend", capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-500:]


@pytest.mark.parametrize("name", ["Makefile", "scripts/verify_all.sh", "scripts/verify_all.ps1"])
def test_each_lint_step_uses_the_settings_that_are_tested(name):
    text = (REPO / name).read_text(encoding="utf-8")
    assert all(part in text for part in LINT_SETTINGS), f"{name} lints with other settings than the test above"


@pytest.mark.parametrize(("platform", "command"), [("darwin", "python3"), ("linux", "python3"), ("win32", "python")])
def test_who_are_you_names_a_python_command_that_exists_on_that_computer(monkeypatch, tmp_path, platform, command):
    # A Mac has no "python" command, so the advice printed there has to say python3.
    monkeypatch.setattr(sys, "platform", platform)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.chdir(tmp_path)  # a clone where nobody ran "setup" yet
    with pytest.raises(SystemExit) as told:
        fresh.me()
    assert str(told.value) == f"Who are you? Run: {command} scripts/team.py setup joseph|cam|ryan"


def test_the_docs_never_tell_a_mac_to_run_plain_python():
    # "python scripts/..." fails on a Mac ("command not found"). The .venv's own python, or python3, works.
    plain = re.compile(r"(?<![\\/\w.-])python (?=[\w./\\-])")
    assert plain.search("with `python training/label_tool/server.py`") and not plain.search("run .venv/bin/python x.py")
    listed = subprocess.run(["git", "ls-files", "*.md"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split("\n")
    mine = [name for name in listed if name and team.owner(name) == "joseph"]  # Cam and Ryan change their own documents
    assert {"AGENTS.md", "README.md", "docs/CV_PIPELINE.md", "docs/team/CAM.md", "docs/team/RYAN.md"} <= set(mine)
    for name in mine:
        in_venv = False  # after an "activate" line, until that code block ends, "python" is the .venv's own
        for number, line in enumerate((REPO / name).read_text(encoding="utf-8").splitlines(), 1):
            in_venv = (in_venv or "activate" in line) and not line.startswith("```")
            for found in plain.finditer(line):
                assert in_venv or "Windows" in line[: found.start()], f"{name}:{number}: {line.strip()}"


def test_the_readme_does_not_promise_a_python_that_is_too_new():
    """ "3.11+" includes 3.15, for which some of the pinned parts do not exist."""
    text = (REPO / "README.md").read_text(encoding="utf-8")
    assert "3.11+" not in text and "Python environment (3.11 to 3.14;" in text
