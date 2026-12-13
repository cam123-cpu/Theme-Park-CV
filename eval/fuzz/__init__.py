"""ClearToDispatch variation & fuzz testing (simulator ground-truth oracle).

* :mod:`generator` - seeded random :class:`~generator.FuzzCase` (timeline of world actions,
  run-time controls, operator button presses / article actions / overrides, clock gaps and
  speed changes, optional recovery block).
* :mod:`oracle`    - ground-truth hazard derivation and the invariants I1-I6.
* :mod:`runner`    - deterministic closed loop SimulatorSource -> StationEvaluator ->
  StationStateMachine that executes a case and reports violations + coverage.
* :mod:`shrink`    - delta-debugging of a failing case to a minimal repro.
* :mod:`report`    - JSON/HTML report and scenario-YAML repro writer.

Only the public simulator API is used (``SimulatorSource``, ``apply_control``, ``next_frame``,
``on_station_state``, ``GroundTruth``) plus read-only inspection of ``source.world`` for the
oracle (never fed to the system under test).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND = REPO_ROOT / "backend"


def ensure_backend_on_path() -> None:
    p = str(BACKEND)
    if p not in sys.path:
        sys.path.insert(0, p)
