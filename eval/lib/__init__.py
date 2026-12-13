"""ClearToDispatch evaluation library (simulator scenario harness, metrics, reports, CV bench)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND = REPO_ROOT / "backend"


def ensure_backend_on_path() -> None:
    p = str(BACKEND)
    if p not in sys.path:
        sys.path.insert(0, p)
