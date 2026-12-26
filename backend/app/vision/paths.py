"""Filesystem locations used by the vision package."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def models_dir() -> Path:
    """Directory holding model weights (``CTD_MODELS_DIR`` overrides ``<repo>/models``)."""
    env = os.environ.get("CTD_MODELS_DIR")
    return Path(env) if env else REPO_ROOT / "models"


def sample_data_dir() -> Path:
    env = os.environ.get("CTD_SAMPLE_DATA_DIR")
    return Path(env) if env else REPO_ROOT / "sample_data"


def python_command() -> str:
    """This project's own Python, as typed from the repo root. A Mac has no plain ``python`` command, and the
    system's Python does not have this project's packages."""
    return r".venv\Scripts\python" if sys.platform == "win32" else ".venv/bin/python"


#: The command that fetches the models on this computer. It is shown on the dashboard when a model is missing.
DOWNLOAD_COMMAND = f"{python_command()} scripts/download_models.py"

#: What to do when a package of the project is missing: setup installs everything into .venv. Never a bare ``pip``:
#: a Mac may have none, and another Python's pip installs in the wrong place.
SETUP_AGAIN = (
    "run scripts/setup.sh again from the repo root (Windows: scripts\\setup.ps1), then restart the app"
)

SETUP_INSTRUCTIONS = (
    f"{DOWNLOAD_COMMAND}  (from the repo root; fetches YOLOX-Nano ONNX into models/; "
    "add --all for YOLOX-S and the MediaPipe pose model)"
)
