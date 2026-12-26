#!/usr/bin/env bash
# ClearToDispatch setup (bash: Linux, macOS, Git Bash on Windows).
#
# Idempotent and fast on re-runs:
#   1. create .venv if missing, or if its Python is gone or does not fit (it needs Python 3.11 to 3.14)
#   2. pip install backend/requirements.lock (--require-hashes; Python 3.11 or CTD_NO_LOCK=1:
#      loose backend/requirements.txt) when it changed (hash stamp in .venv)
#   3. npm ci/install in frontend/ when package-lock.json changed
#   4. npm run build when frontend/dist is missing or older than the sources
#   5. download CV models if missing (non-fatal; the app runs without them)
#
# Options / env:
#   --no-frontend     skip steps 3-4            (CTD_SKIP_FRONTEND=1)
#   --no-build        install npm deps, skip the build
#   --no-models       skip step 5               (CTD_SKIP_MODELS=1)
#   --with-pose       also install MediaPipe pose (finds hands; the phone check needs it)
#   --force-build     always rebuild the frontend
#   PYTHON=/path/to/python   interpreter used to create the venv
#   CTD_NO_LOCK=1     install the loose requirements.txt instead of the hashed lock
# Works from any cwd and with spaces in the repo path.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$REPO/scripts/_common.sh"

DO_FRONTEND=1; DO_BUILD=1; DO_MODELS=1; FORCE_BUILD=0; WITH_POSE=0
[[ "${CTD_SKIP_FRONTEND:-0}" == "1" ]] && DO_FRONTEND=0
[[ "${CTD_SKIP_MODELS:-0}" == "1" ]] && DO_MODELS=0
for arg in "$@"; do
  case "$arg" in
    --no-frontend) DO_FRONTEND=0 ;;
    --no-build) DO_BUILD=0 ;;
    --no-models) DO_MODELS=0 ;;
    --force-build) FORCE_BUILD=1 ;;
    --with-pose) WITH_POSE=1 ;;
    -h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $arg" ;;
  esac
done

ensure_venv
ensure_backend_deps
if [[ $DO_FRONTEND == 1 ]]; then
  ensure_frontend_deps || warn "frontend dependencies not installed; the dashboard will be unavailable"
  if [[ $DO_BUILD == 1 ]]; then
    ensure_frontend_build "$FORCE_BUILD" || warn "frontend build failed; the API still works (dashboard unavailable)"
  fi
fi
[[ $DO_MODELS == 1 ]] && ensure_models
if [[ $WITH_POSE == 1 ]]; then ensure_pose; fi
info "setup complete"
