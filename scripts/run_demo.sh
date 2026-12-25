#!/usr/bin/env bash
# One-command ClearToDispatch demo (bash: Linux, macOS, Git Bash on Windows).
#
#   scripts/run_demo.sh            # setup if needed, then serve everything on :8000
#   PORT=9000 scripts/run_demo.sh  # other port
#
# Runs scripts/setup.sh (venv, backend deps, frontend build if missing/stale,
# models if missing - offline is fine), then starts uvicorn serving the API, the
# WebSocket stream and the built dashboard. Ctrl+C stops it.
#
# Env: PORT (8000), CTD_HOST (127.0.0.1; the API has no authentication - 0.0.0.0 also needs the
#      LAN host name in CTD_ALLOWED_HOSTS, and an authenticating proxy, see README "Security notes"),
#      CTD_SKIP_FRONTEND=1, CTD_SKIP_MODELS=1, CTD_SKIP_SETUP=1, plus the backend's
#      CTD_DB_PATH, CTD_AUTOSTART, CTD_RIDE_CONFIG, CTD_UPLOAD_DIR, CTD_ALLOWED_HOSTS.
# Extra arguments are passed to setup.sh (e.g. --no-models, --force-build).
# Simulated interlock only. Not a certified safety system.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$REPO/scripts/_common.sh"

PORT="${PORT:-8000}"
HOST="${CTD_HOST:-127.0.0.1}"

if [[ "${CTD_SKIP_SETUP:-0}" != "1" ]]; then
  bash "$REPO/scripts/setup.sh" "$@"
fi
VPY="$(venv_python)" || die ".venv missing; run scripts/setup.sh"

if [[ ! -f "$FRONTEND_DIR/dist/index.html" ]]; then
  warn "frontend/dist not built: only the API is served (http://localhost:$PORT/docs)"
fi

if "$VPY" -c 'import socket,sys; s=socket.socket(); s.settimeout(0.5); sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)' "$PORT"; then
  die "port $PORT is already in use. Stop the other process or run with PORT=<free port>."
fi

URL_HOST="localhost"
printf '\n%s ClearToDispatch demo: http://%s:%s %s\n' "$C_B" "$URL_HOST" "$PORT" "$C_0"
printf '   API docs: http://%s:%s/docs   (Ctrl+C to stop)\n' "$URL_HOST" "$PORT"
printf '   Decision-support prototype. Simulated interlock. Not a certified safety system.\n\n'

cd "$BACKEND_DIR"
# --no-proxy-headers: never trust X-Forwarded-For (it would let a client pick its own rate-limit key).
exec "$VPY" -m uvicorn app.main:app --host "$HOST" --port "$PORT" --no-proxy-headers --timeout-graceful-shutdown 2
