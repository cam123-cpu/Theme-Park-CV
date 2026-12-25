#!/usr/bin/env bash
# Development mode: backend (uvicorn --reload, :8000) + Vite dev server (:5173) together.
# Vite proxies /api and /ws to the backend (frontend/vite.config.ts, CTD_BACKEND).
# Ctrl+C stops both. Env: PORT (backend, default 8000), VITE_PORT (default 5173).
# Extra arguments go to Vite (e.g. scripts/dev.sh --host).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$REPO/scripts/_common.sh"

PORT="${PORT:-8000}"
VITE_PORT="${VITE_PORT:-5173}"
bash "$REPO/scripts/setup.sh" --no-build --no-models
VPY="$(venv_python)"
export CTD_BACKEND="http://localhost:$PORT"

pids=()
cleanup() {
  trap - INT TERM EXIT
  local pid wpid
  for pid in "${pids[@]}"; do
    # Git Bash on Windows: kill the whole native process tree (node/vite, uvicorn reloader + worker);
    # a plain kill leaves node.exe children running.
    wpid=""
    if command -v taskkill >/dev/null 2>&1; then
      wpid="$(ps 2>/dev/null | awk -v p="$pid" '$1 == p { print $4 }')"
    fi
    if [[ -n "$wpid" ]]; then
      taskkill //F //T //PID "$wpid" >/dev/null 2>&1 || true
    else
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

(cd "$BACKEND_DIR" && exec "$VPY" -m uvicorn app.main:app --reload --host 127.0.0.1 --port "$PORT" --no-proxy-headers --timeout-graceful-shutdown 2) &
pids+=($!)
if [[ -f "$FRONTEND_DIR/package.json" ]] && have_npm; then
  (cd "$FRONTEND_DIR" && exec npm run dev -- --port "$VITE_PORT" "$@") &
  pids+=($!)
  info "backend http://localhost:$PORT  |  dashboard (hot reload) http://localhost:$VITE_PORT"
else
  warn "frontend not available; backend only on http://localhost:$PORT"
fi
# Exit when either process exits (bash >= 4.3 has wait -n).
wait -n "${pids[@]}" 2>/dev/null || wait
