"""When a model is missing, the app says how to get it. The command it names must be one that exists on the
computer in front of you: a Mac has no plain `python`, and the system's Python lacks this project's packages."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from app.runtime.factories import VISION_SETUP_INSTRUCTIONS
from app.vision import paths
from app.vision.detectors import UnavailableDetector, create_detector
from app.vision.pose import POSE_MODEL_FILE, create_pose_estimator
from app.vision.status import vision_status

REPO = Path(__file__).resolve().parents[3]
# `python` or `python3` as a command of its own: not the end of a path such as .venv/bin/python
BARE_PYTHON = re.compile(r"(?<![\w./\\-])python3?(?![\w.])")
BARE_PIP = re.compile(r"(?<![\w./\\-])pip3?(?![\w.])")


@pytest.mark.parametrize(
    ("platform", "command"),
    [("darwin", ".venv/bin/python"), ("linux", ".venv/bin/python"), ("win32", r".venv\Scripts\python")],
)
def test_the_python_named_is_the_projects_own(monkeypatch, platform, command):
    monkeypatch.setattr(sys, "platform", platform)
    assert paths.python_command() == command


def test_the_bare_python_check_itself_works():
    assert BARE_PYTHON.search("run python scripts/download_models.py")
    assert BARE_PYTHON.search("(python3 scripts/download_models.py --all)")
    assert not BARE_PYTHON.search(".venv/bin/python scripts/download_models.py")
    assert not BARE_PYTHON.search(r".venv\Scripts\python scripts/download_models.py")
    assert not BARE_PYTHON.search("re-run download_models.py; needs onnxruntime-python-like things")


def test_no_hint_tells_you_to_run_a_bare_python(tmp_path):
    hints = {
        "models missing (dashboard)": paths.SETUP_INSTRUCTIONS,
        "vision not installed": VISION_SETUP_INSTRUCTIONS,
        "no detector": UnavailableDetector("no weights").error,
        "no pose model": create_pose_estimator(directory=tmp_path).error,
        "vision status": str(vision_status().get("setup_instructions")),
    }
    for where, text in hints.items():
        assert "download_models.py" in text, where
        assert not BARE_PYTHON.search(text), f"{where}: {text}"


def test_the_hints_name_the_download_command_for_this_computer(tmp_path):
    assert paths.DOWNLOAD_COMMAND == f"{paths.python_command()} scripts/download_models.py"
    assert paths.SETUP_INSTRUCTIONS.startswith(paths.DOWNLOAD_COMMAND + "  (from the repo root")
    assert paths.DOWNLOAD_COMMAND in UnavailableDetector("no weights").error
    pose = create_pose_estimator(directory=tmp_path)
    assert pose.available is False
    assert pose.error == f"{POSE_MODEL_FILE} not found in {tmp_path} ({paths.DOWNLOAD_COMMAND} --all)"


def test_a_missing_onnxruntime_sends_you_to_setup_and_not_to_a_bare_pip(tmp_path, monkeypatch):
    """`pip install onnxruntime` fails on a Mac without pip, or installs next to another Python."""
    (tmp_path / "yolox_nano.onnx").write_bytes(b"not needed: the import comes first")
    monkeypatch.setenv("CTD_ALLOW_UNVERIFIED_MODELS", "1")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # as if it were not installed
    detector = create_detector(directory=tmp_path)
    assert detector.available is False
    assert detector.error == f"onnxruntime is not installed. Setup: {paths.SETUP_AGAIN}"
    assert "scripts/setup.sh" in detector.error and "setup.ps1" in detector.error
    assert not BARE_PIP.search(detector.error) and "download_models" not in detector.error
    assert BARE_PIP.search("onnxruntime is not installed (pip install onnxruntime)")  # the check itself works


def test_the_readme_gives_the_same_command():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert ".venv/bin/python scripts/download_models.py" in readme
    assert (REPO / "scripts" / "download_models.py").is_file() and (REPO / "scripts" / "setup.sh").is_file()
    assert "scripts/setup.sh" in VISION_SETUP_INSTRUCTIONS and "setup.ps1" in VISION_SETUP_INSTRUCTIONS
