#!/usr/bin/env bash
# Bench demo in one command: sets everything up (pose included), then runs scripts/bench.py.
#   scripts/run_bench.sh [--camera 1] [--seats seats.json] [--reset-seats] [--sample NAME] [--port 8010]
# CTD_SKIP_SETUP=1 skips the setup step.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$REPO/scripts/_common.sh"

if [[ "${CTD_SKIP_SETUP:-0}" != "1" ]]; then
  bash "$REPO/scripts/setup.sh" --with-pose
fi
VPY="$(venv_python)" || die ".venv missing; run scripts/setup.sh"
exec "$VPY" "$REPO/scripts/bench.py" "$@"
