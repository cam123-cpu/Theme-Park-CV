"""Filesystem locations used by the vision package."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def models_dir() -> Path:
    """Directory holding model weights (``CTD_MODELS_DIR`` overrides ``<repo>/models``)."""
    env = os.environ.get("CTD_MODELS_DIR")
    return Path(env) if env else REPO_ROOT / "models"


def sample_data_dir() -> Path:
    env = os.environ.get("CTD_SAMPLE_DATA_DIR")
    return Path(env) if env else REPO_ROOT / "sample_data"


SETUP_INSTRUCTIONS = (
    "python scripts/download_models.py  (fetches YOLOX-Nano ONNX into models/; "
    "add --all for YOLOX-S and the MediaPipe pose model)"
)
