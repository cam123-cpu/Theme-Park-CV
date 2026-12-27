"""The setup takes only a Python and a Node that the pinned packages work with, and says how to get one.

Python 3.15 is what a Mac installs today ("brew install python", the big button on python.org). No onnxruntime
exists for it, so the first run failed, its printed way out failed too, and installing 3.13 afterwards did not help
while the half-made .venv was still there. Node 20.0 to 20.18 was "Node 20 or newer" and could not build the screen.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
COMMON = REPO / "scripts" / "_common.sh"
COMMON_PS1 = REPO / "scripts" / "_common.ps1"
_spec = importlib.util.spec_from_file_location("ctd_bench_versions", REPO / "scripts" / "bench.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

BASH = shutil.which("bash")
needs_bash = pytest.mark.skipif(os.name == "nt" or not BASH, reason="needs bash and POSIX shebangs")
PWSH = shutil.which("pwsh")  # GitHub's test computers have it; a Mac usually does not
needs_pwsh = pytest.mark.skipif(os.name == "nt" or not PWSH, reason="needs PowerShell 7 and POSIX shebangs")

# A pretend Python of another version: enough for the calls the setup makes.
FAKE_PYTHON = """
import os, shutil, sys
wrapper, major, minor, args = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
sys.version_info = (major, minor, 0, "final", 0)
if args[:1] == ["-c"]:
    sys.argv = ["-c"] + args[2:]
    exec(args[1])
elif args[:2] == ["-m", "venv"]:
    os.makedirs(os.path.join(args[2], "bin"), exist_ok=True)
    open(os.path.join(args[2], "pyvenv.cfg"), "w").close()
    shutil.copy(wrapper, os.path.join(args[2], "bin", "python"))
elif args[:1] == ["-m"]:
    here = os.path.dirname(os.path.dirname(wrapper))  # the .venv folder
    with open(os.path.join(here, "calls"), "a") as f:
        f.write(" ".join(args[1:4]) + chr(10))
    has = lambda name: os.path.exists(os.path.join(here, name))
    if args[1] == "ensurepip" and not has("ensurepip-fails"):
        for name in filter(has, ("no-pip", "half-pip")):
            os.unlink(os.path.join(here, name))
    elif has("no-pip") or (has("half-pip") and args[2] == "install"):  # half unpacked: "pip --version" already works
        sys.exit("No module named pip")
"""


class Box:
    """A pretend computer: one folder of commands is the whole PATH, next to an empty project folder."""

    def __init__(self, root: Path):
        self.root, self.bin, self.repo = root, root / "bin", root / "repo"
        self.bin.mkdir()
        self.repo.mkdir()
        (root / "fake_python.py").write_text(FAKE_PYTHON, encoding="utf-8")
        # The system's own rm, by its usual place: a wrapper that comes first on PATH may not run inside the box.
        rm = next((x for x in ("/bin/rm", "/usr/bin/rm") if os.access(x, os.X_OK)), None) or shutil.which("rm")
        os.symlink(rm, self.bin / "rm")

    def command(self, path: Path, body: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!{BASH}\n{body}\n", encoding="utf-8")
        path.chmod(0o755)

    def python(self, name: str, version: tuple[int, int], folder: Path | None = None) -> None:
        fake = self.root / "fake_python.py"
        body = f'exec "{sys.executable}" "{fake}" "$0" {version[0]} {version[1]} "$@"'
        self.command((folder or self.bin) / name, body)

    def venv(self, version: tuple[int, int]) -> Path:
        """A .venv as an earlier run left it, with one file in it to see whether it was made again."""
        self.python("python", version, self.repo / ".venv" / "bin")
        (self.repo / ".venv" / "pyvenv.cfg").write_text("home = /opt/homebrew/bin\n", encoding="utf-8")
        mark = self.repo / ".venv" / "from-the-earlier-run"
        mark.write_text("x", encoding="utf-8")
        return mark

    def run(self, body: str) -> subprocess.CompletedProcess:
        script = f'set -euo pipefail\nREPO="{self.repo}"; source "{COMMON}"\n{body}'
        env = {"PATH": str(self.bin), "HOME": str(self.root)}
        return subprocess.run([BASH, "-c", script], capture_output=True, text=True, env=env)

    def run_ps(self, body: str) -> subprocess.CompletedProcess:
        """The same with the Windows helpers, which take the folder above their own as the project."""
        scripts = self.repo / "scripts"
        scripts.mkdir(exist_ok=True)
        shutil.copy(COMMON_PS1, scripts)
        (self.root / "t.ps1").write_text(f'. "{scripts / COMMON_PS1.name}"\n{body}\n', encoding="utf-8")
        cmd = [PWSH, "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(self.root / "t.ps1")]
        env = {"PATH": str(self.bin), "HOME": str(self.root), "POWERSHELL_TELEMETRY_OPTOUT": "1"}
        return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)


@pytest.fixture
def box(tmp_path):
    return Box(tmp_path)


@needs_bash
@pytest.mark.parametrize(
    ("here", "picked"),
    [
        ({"python3": (3, 15)}, "none"),  # what "brew install python" gives today
        ({"python3": (3, 9)}, "none"),  # what Apple's developer tools give
        ({"python3": (3, 10)}, "none"),
        ({"python3": (3, 11)}, "python3"),
        ({"python3": (3, 14)}, "python3"),
        ({"python3": (3, 15), "python3.13": (3, 13)}, "python3.13"),
        ({"python3": (3, 15), "python": (3, 12)}, "python"),
        ({"python3.14": (3, 14), "python3.12": (3, 12)}, "python3.12"),  # 3.13 and 3.12 before 3.14
    ],
)
def test_only_a_python_that_every_pinned_package_exists_for_is_picked(box, here, picked):
    for name, version in here.items():
        box.python(name, version)
    out = box.run("find_base_python || printf none")
    assert out.stdout == picked, out.stderr


@needs_bash
def test_a_python_named_by_hand_is_checked_the_same_way(box):
    box.python("mine", (3, 15))
    box.python("python3", (3, 13))
    assert box.run("PYTHON=mine; find_base_python").stdout == "python3"


@needs_bash
@pytest.mark.parametrize(
    ("here", "says"),
    [
        ({"python3": (3, 15)}, "python3 here is Python 3.15, which is too new"),
        ({"python3": (3, 9)}, "python3 here is Python 3.9, which is too old"),
        ({"python": (2, 7)}, "python here is Python 2.7, which is too old"),
        ({}, "There is no python3 on this computer."),
    ],
)
def test_without_a_fitting_python_it_says_which_one_is_here_and_the_line_that_fixes_it(box, here, says):
    for name, version in here.items():
        box.python(name, version)
    out = box.run("ensure_venv")
    assert out.returncode == 1
    assert says in out.stderr
    assert "It needs Python 3.11 to 3.14" in out.stderr
    assert "brew install python@3.13" in out.stderr  # never plain "brew install python": that one is 3.15
    assert not (box.repo / ".venv").exists()  # nothing half-made is left behind


@needs_bash
def test_a_venv_made_with_a_python_that_cannot_work_is_made_again(box):
    """Before: installing Python 3.13 after a failed first run changed nothing, because the 3.15 .venv was reused."""
    mark = box.venv((3, 15))
    box.python("python3", (3, 15))
    box.python("python3.13", (3, 13))
    out = box.run('ensure_venv; py_check "$VPY"')
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines()[-1] == "3.13 fits"
    assert "was made with Python 3.15, which this project cannot use; making a new one" in out.stderr
    assert not mark.exists()


@needs_bash
def test_a_bad_venv_is_kept_while_no_better_python_is_here(box):
    mark = box.venv((3, 15))
    box.python("python3", (3, 15))
    out = box.run("ensure_venv")
    assert out.returncode == 1
    assert "which is too new" in out.stderr
    assert "brew install python@3.13" in out.stderr
    assert mark.exists()


def uninstall(box: Box) -> None:
    """What "brew uninstall" leaves in a .venv: links to a Python that is not there any more."""
    python = box.repo / ".venv" / "bin" / "python"
    python.unlink()
    python.symlink_to("/opt/homebrew/opt/python@3.15/bin/python3.15")


@needs_bash
@pytest.mark.parametrize("left", ["dead links", "no Python at all"])
def test_a_venv_whose_python_is_gone_is_made_again(box, left):
    """Before: "venv created but no interpreter found in .venv", at every run, for whoever followed the advice to
    replace Python 3.15 by 3.13."""
    mark = box.venv((3, 15))
    uninstall(box)
    if left == "no Python at all":
        (box.repo / ".venv" / "bin" / "python").unlink()
    box.python("python3.13", (3, 13))
    out = box.run('ensure_venv; py_check "$VPY"')
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines()[-1] == "3.13 fits"
    assert "the Python that the .venv folder here was made with is gone; making a new one" in out.stderr
    assert not mark.exists()


@needs_bash
def test_a_venv_whose_python_is_gone_is_kept_while_no_other_python_is_here(box):
    mark = box.venv((3, 15))
    uninstall(box)
    out = box.run("ensure_venv")
    assert out.returncode == 1
    assert "There is no python3 on this computer." in out.stderr and "brew install python@3.13" in out.stderr
    assert mark.exists()


@needs_bash
def test_a_venv_whose_python_does_not_start_is_never_deleted(box):
    """Not starting can be a passing hiccup, so the script only says what to do."""
    mark = box.venv((3, 13))
    box.command(box.repo / ".venv" / "bin" / "python", "exit 3")
    box.python("python3.13", (3, 13))
    out = box.run("ensure_venv")
    assert out.returncode == 1
    assert "does not start. Delete the .venv folder (rm -rf .venv), then run this again." in out.stderr
    assert mark.exists()


@needs_bash
@pytest.mark.parametrize("version", [(3, 11), (3, 12), (3, 13), (3, 14)])
def test_a_venv_that_fits_is_left_as_it_is(box, version):
    mark = box.venv(version)
    box.python("python3.13", (3, 13))
    out = box.run('ensure_venv; py_check "$VPY"')
    assert out.returncode == 0, out.stderr
    assert out.stdout == f"{version[0]}.{version[1]} fits\n"  # and no "creating virtualenv" line
    assert mark.exists()


@needs_bash
def test_a_venv_that_this_script_did_not_make_is_never_deleted(box):
    """Before, everything without a working bin/python counted as "its Python is gone" and was deleted."""
    box.python("python3.13", (3, 13))
    venv = box.repo / ".venv"

    venv.write_text("my notes", encoding="utf-8")
    out = box.run("ensure_venv")
    assert out.returncode == 1 and "there is a file called .venv here" in out.stderr and "Rename the file" in out.stderr
    assert venv.read_text(encoding="utf-8") == "my notes"
    venv.unlink()

    (venv / "Scripts").mkdir(parents=True)
    (venv / "Scripts" / "python.exe").write_bytes(b"MZ")  # made on Windows; it cannot run here
    (venv / "pyvenv.cfg").write_text("home = C:/Python313\n", encoding="utf-8")
    out = box.run("ensure_venv")
    assert out.returncode == 1 and "does not start. Delete the .venv folder (rm -rf .venv)" in out.stderr
    assert (venv / "Scripts" / "python.exe").is_file()


@needs_bash
@pytest.mark.parametrize("inside", [[], ["my-own-file"]])
def test_a_folder_without_a_python_is_used_as_it_is(box, inside):
    """An empty folder, or one with other things in it: nothing has to go for a new .venv."""
    box.python("python3.13", (3, 13))
    (box.repo / ".venv").mkdir()
    for name in inside:
        (box.repo / ".venv" / name).write_text("x", encoding="utf-8")
    out = box.run('ensure_venv; py_check "$VPY"')
    assert out.returncode == 0 and out.stdout.splitlines()[-1] == "3.13 fits", out.stderr
    assert "gone" not in out.stderr and all((box.repo / ".venv" / name).is_file() for name in inside)


@needs_bash
@pytest.mark.parametrize("target_is_here", [False, True])
def test_a_link_whose_folder_has_no_python_is_replaced_and_its_folder_is_kept(box, target_is_here):
    box.python("python3.13", (3, 13))
    target = box.root / "another-disk"
    if target_is_here:
        target.mkdir()
        (target / "a-file").write_text("x", encoding="utf-8")
    (box.repo / ".venv").symlink_to(target)
    out = box.run('ensure_venv; py_check "$VPY"')
    assert out.returncode == 0 and out.stdout.splitlines()[-1] == "3.13 fits", out.stderr
    assert not (box.repo / ".venv").is_symlink()
    assert (target / "a-file").is_file() == target_is_here


# Ctrl+C in the first seconds of the very first setup: a .venv with a Python and without pip.
HALF_MADE = "the .venv folder here is only half made"


@needs_bash
@pytest.mark.parametrize("left", ["no-pip", "half-pip"])
def test_a_setup_that_was_stopped_halfway_is_finished_by_the_next_run(box, left):
    """Before, every later run said "No module named pip" and "pip install failed (offline? hash mismatch?)"."""
    mark = box.venv((3, 13))
    (box.repo / ".venv" / left).touch()
    (box.repo / "backend").mkdir()
    (box.repo / "backend" / "requirements.lock").write_text("x==1\n", encoding="utf-8")
    out = box.run("ensure_venv; ensure_backend_deps")
    assert out.returncode == 0, out.stderr
    assert f"{HALF_MADE} (no working pip in it): finishing it" in out.stdout and "failed" not in out.stderr
    calls = (box.repo / ".venv" / "calls").read_text(encoding="utf-8").splitlines()
    assert calls == ["pip install --help", "ensurepip --upgrade --default-pip", "pip install --help", "pip install --require-hashes"]
    assert mark.exists()

    (box.repo / ".venv" / "calls").unlink()
    out = box.run("ensure_venv; ensure_pip")  # with pip in it: one quick look and no word about it
    assert (out.returncode, out.stdout) == (0, "")
    assert (box.repo / ".venv" / "calls").read_text(encoding="utf-8") == "pip install --help\n"


@needs_bash
def test_a_half_made_venv_that_cannot_be_finished_says_what_to_do(box):
    mark = box.venv((3, 13))
    for name in ("no-pip", "ensurepip-fails"):
        (box.repo / ".venv" / name).touch()
    out = box.run("ensure_venv; ensure_pip; echo went on")
    assert out.returncode == 1 and "went on" not in out.stdout
    assert f"{HALF_MADE}. Delete it (rm -rf .venv), then run this again." in out.stderr
    assert mark.exists()


@needs_pwsh
@pytest.mark.parametrize("left", ["no-pip", "half-pip"])
@pytest.mark.parametrize("ensurepip_works", [True, False])
def test_the_windows_setup_finishes_a_half_made_venv_too(box, ensurepip_works, left):
    box.venv((3, 13))
    (box.repo / ".venv" / left).touch()
    if not ensurepip_works:
        (box.repo / ".venv" / "ensurepip-fails").touch()
    out = box.run_ps("Confirm-Pip (Get-VenvPython); Write-Host went on")
    assert (out.returncode, "went on" in out.stdout) == ((0, True) if ensurepip_works else (1, False)), out.stdout
    assert f"{HALF_MADE} (no working pip in it): finishing it" in out.stdout
    assert ("Delete the .venv folder, then run this again." in out.stdout) != ensurepip_works
    assert "Confirm-Pip $Py\n    if ($useLock) {" in COMMON_PS1.read_text(encoding="utf-8")  # right before the install


# ---- Windows ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "fits"),
    [((2, 7), False), ((3, 10), False), ((3, 11), True), ((3, 14), True), ((3, 15), False), ((4, 0), False)],
)
def test_windows_takes_the_same_pythons(version, fits):
    """The check is one line of Python inside the PowerShell file, so it can be tried without PowerShell."""
    check = re.search(r"^\$PyFits = '(.+)'$", COMMON_PS1.read_text(encoding="utf-8"), re.M)[1]
    assert check.startswith("import sys; ")
    said = []
    exec(check.removeprefix("import sys; "), {"sys": SimpleNamespace(version_info=(*version, 0), exit=said.append)})
    assert said == [0 if fits else 1]


@needs_pwsh
@pytest.mark.parametrize(
    ("here", "earlier", "code", "says"),
    [
        ({"python": (3, 15)}, None, 1, "No Python here that this project can use. It needs Python 3.11 to 3.14"),
        ({}, None, 1, "Get 3.13 from python.org/downloads/windows (not the big button"),
        ({"python": (3, 15), "python3": (3, 12)}, None, 0, "(using: python3)"),
        ({"python": (3, 13)}, (3, 15), 1, "this project cannot use. Delete the .venv folder, then run this again."),
        ({"python": (3, 12)}, (3, 13), 0, "kept"),
    ],
)
def test_the_windows_setup_picks_a_python_or_says_what_to_do(box, here, earlier, code, says):
    for name, version in here.items():
        box.python(name, version)
    mark = box.venv(earlier) if earlier else None
    out = box.run_ps("$py = Initialize-Venv; if (Test-Path $VenvDir/from-the-earlier-run) { Write-Host kept }; Write-Host $py")
    assert (out.returncode, says in out.stdout) == (code, True), out.stdout + out.stderr
    assert mark is None or mark.exists()  # it says "delete it", and never deletes by itself
    if code == 0:
        assert out.stdout.rstrip().endswith(str(box.repo / ".venv" / "bin" / "python"))


# ---- Node -----------------------------------------------------------------------------------------------------------

LOCK = json.loads((REPO / "frontend" / "package-lock.json").read_text(encoding="utf-8"))["packages"]
VITE_RANGE = LOCK["node_modules/vite"]["engines"]["node"]
GRID = [(major, minor) for major in range(16, 29) for minor in range(0, 31)]


def in_range(version: tuple[int, int, int], spec: str) -> bool:
    """Just enough of npm's range grammar for "^20.19.0 || >=22.12.0". Anything else fails loudly."""
    for part in (p.strip() for p in spec.split("||")):
        caret = re.fullmatch(r"\^(\d+)\.(\d+)\.(\d+)", part)
        at_least = re.fullmatch(r">=(\d+)\.(\d+)\.(\d+)", part)
        if caret:
            low = tuple(map(int, caret.groups()))
            if version[0] == low[0] and version >= low:
                return True
        elif at_least:
            if version >= tuple(map(int, at_least.groups())):
                return True
        else:
            raise AssertionError(
                f"the build tool's Node range has a new shape: {spec!r}. Update node_version_fits (scripts/_common.sh), "
                "node_fits (scripts/bench.py), Test-NodeVersionFits (scripts/_common.ps1), this test and the docs."
            )
    return False


def test_the_launcher_knows_which_node_builds_the_screen():
    """Held against the build tool's own range in the lock file, so an upgrade of Vite cannot pass unnoticed."""
    for major, minor in GRID:
        want = in_range((major, minor, 0), VITE_RANGE)
        assert bench.node_fits(f"v{major}.{minor}.0") is want, (major, minor)
    assert not bench.node_fits("")
    assert not bench.node_fits("22")


@needs_bash
def test_the_setup_knows_which_node_builds_the_screen(box):
    versions = " ".join(f"v{major}.{minor}.0" for major, minor in GRID)
    out = box.run(f'for v in {versions}; do node_version_fits "$v" && printf 1 || printf 0; done')
    assert out.returncode == 0, out.stderr
    assert out.stdout == "".join("1" if in_range((major, minor, 0), VITE_RANGE) else "0" for major, minor in GRID)
    odd = box.run('for v in "" junk 22 v22 22.x; do node_version_fits "$v" && printf 1 || printf 0; done')
    assert odd.stdout == "00000"
    assert box.run("node_version_fits 22.12.0 && node_version_fits v27.0.0-alpha.0.5.0").returncode == 0


@needs_pwsh
def test_the_windows_setup_knows_which_node_builds_the_screen(box):
    versions = [f"v{major}.{minor}.0" for major, minor in GRID] + ["", "junk", "22", "v22", "22.x"]
    listed = ",".join(f"'{v}'" for v in versions)
    body = f"foreach ($v in @({listed})) {{ if (Test-NodeVersionFits $v) {{ $said += '1' }} else {{ $said += '0' }} }}"
    out = box.run_ps(f"$said = ''; {body}; Write-Host $said")
    assert out.returncode == 0, out.stderr
    want = "".join("1" if in_range((major, minor, 0), VITE_RANGE) else "0" for major, minor in GRID)
    assert out.stdout.strip() == want + "00000"


def test_the_copies_of_the_node_rule_agree_and_the_project_states_it():
    def numbers(path: str, marker: str) -> list[str]:
        line = next(x for x in (REPO / path).read_text(encoding="utf-8").splitlines() if marker in x)
        return re.findall(r"\d+", line.replace("10#", ""))

    shell = numbers("scripts/_common.sh", "major > 22")
    assert shell == ["22", "22", "12", "20", "19"]
    assert numbers("scripts/bench.py", "major > 22") == shell
    assert numbers("scripts/_common.ps1", "$major -gt 22") == shell
    # Word for word, because most computers have no PowerShell to try it with (the test above is skipped there).
    assert (
        "    return (($major -gt 22) -or (($major -eq 22) -and ($minor -ge 12)) -or (($major -eq 20) -and ($minor -ge 19)))"
        in COMMON_PS1.read_text(encoding="utf-8").splitlines()
    )
    package = json.loads((REPO / "frontend" / "package.json").read_text(encoding="utf-8"))
    assert package["engines"]["node"] == VITE_RANGE == LOCK[""]["engines"]["node"]


def npm_box(box: Box, node: str | None) -> Path:
    """A project with a frontend to install, an npm that only writes down what it was asked, and this Node."""
    frontend = box.repo / "frontend"
    frontend.mkdir()
    (frontend / "package.json").write_text("{}", encoding="utf-8")
    (frontend / "package-lock.json").write_text("{}", encoding="utf-8")
    asked = box.root / "npm-was-asked"
    box.command(box.bin / "npm", f'echo "$*" >> "{asked}"')
    if node:
        box.command(box.bin / "node", f"echo {node}")
    return asked


@needs_bash
@pytest.mark.parametrize(
    ("node", "says"),
    [
        ("v20.18.3", "Node v20.18.3 is too old to build the screen."),  # "Node 20 or newer", and it cannot build
        ("v18.20.8", "Node v18.20.8 is too old to build the screen."),
        ("v22.11.0", "Node v22.11.0 is too old to build the screen."),
        (None, "There is no Node here."),
    ],
)
def test_a_node_that_cannot_build_stops_before_npm_and_says_what_to_install(box, node, says):
    asked = npm_box(box, node)
    out = box.run("ensure_frontend_deps || echo no-deps; ensure_frontend_build 1 || echo no-build")
    assert out.stdout.split() == ["no-deps", "no-build"]
    assert says in out.stderr
    assert "Node 22.12 or newer (Mac: brew install node ; others: nodejs.org)" in out.stderr
    assert out.stderr.count("WARN:") == 1  # said once, not again by the build step
    assert not asked.exists()  # npm never ran, so no wall of warnings and no crash that names the wrong fix


@needs_bash
@pytest.mark.parametrize("node", ["v20.19.0", "v22.12.0", "v26.15.1"])
def test_a_node_that_can_build_goes_on_to_npm(box, node):
    asked = npm_box(box, node)
    out = box.run("ensure_frontend_deps; ensure_frontend_build 1")
    assert out.returncode == 0, out.stderr
    assert asked.read_text(encoding="utf-8").splitlines() == ["ci --no-audit --no-fund", "run build"]
    assert "WARN" not in out.stderr


@pytest.mark.parametrize(
    ("node", "says"),
    [
        ("", "there is no Node on this computer. Install Node 22.12 or newer"),
        ("v20.18.3", "Node here is v20.18.3, which is too old. Install Node 22.12 or newer"),
        ("v26.15.1", "although Node here (v26.15.1) is new enough. The reason is in the lines above."),
    ],
)
def test_without_a_built_screen_the_launcher_names_the_node_it_found(monkeypatch, tmp_path, capsys, node, says):
    monkeypatch.setattr(bench, "DASHBOARD", tmp_path / "missing.html")
    monkeypatch.setattr(bench, "node_version", lambda: node)
    monkeypatch.setattr(bench, "probe", lambda *a, **k: pytest.fail("must stop before the camera"))
    assert bench.main(["--port", "8997"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("The screen has not been built")
    assert says in err
    assert "Node 20 " not in err
