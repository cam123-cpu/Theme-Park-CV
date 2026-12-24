# Shared helpers for the ClearToDispatch bash scripts. Source it; do not execute.
# Expects REPO to be set to the repository root (absolute path; spaces are fine).
# shellcheck shell=bash

: "${REPO:?REPO must be set before sourcing _common.sh}"
BACKEND_DIR="$REPO/backend"
FRONTEND_DIR="$REPO/frontend"
VENV_DIR="$REPO/.venv"

if [[ -t 1 ]]; then C_B=$'\033[1m'; C_Y=$'\033[33m'; C_R=$'\033[31m'; C_0=$'\033[0m'; else C_B=; C_Y=; C_R=; C_0=; fi
info() { printf '%s==>%s %s\n' "$C_B" "$C_0" "$*"; }
warn() { printf '%sWARN:%s %s\n' "$C_Y" "$C_0" "$*" >&2; }
die()  { printf '%sERROR:%s %s\n' "$C_R" "$C_0" "$*" >&2; exit 1; }

# Path of the venv interpreter (Windows venvs use Scripts/, POSIX venvs use bin/).
venv_python() {
  if [[ -x "$VENV_DIR/Scripts/python.exe" ]]; then printf '%s' "$VENV_DIR/Scripts/python.exe"
  elif [[ -x "$VENV_DIR/bin/python" ]]; then printf '%s' "$VENV_DIR/bin/python"
  else return 1; fi
}

# Find a usable base interpreter (>= 3.11). Prints the command words, one per line.
# Skips the Windows Store "python3" stub, which exists but cannot run.
find_base_python() {
  local cand
  local -a cands=()
  [[ -n "${PYTHON:-}" ]] && cands+=("$PYTHON")
  cands+=(python3.13 python3.12 python3.11 python3 python "py -3.13" "py -3.12" "py -3.11" "py -3")
  for cand in "${cands[@]}"; do
    # shellcheck disable=SC2086
    if $cand -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1; then
      printf '%s' "$cand"; return 0
    fi
  done
  return 1
}

ensure_venv() {
  if VPY="$(venv_python)"; then return 0; fi
  local base
  base="$(find_base_python)" || die "Python >= 3.11 not found. Install it or set PYTHON=/path/to/python."
  info "creating virtualenv in .venv (using: $base)"
  # shellcheck disable=SC2086
  $base -m venv "$VENV_DIR" || die "failed to create .venv"
  VPY="$(venv_python)" || die "venv created but no interpreter found in .venv"
  "$VPY" -m pip install --upgrade pip >/dev/null 2>&1 || warn "pip upgrade failed (continuing)"
}

file_hash() { "$VPY" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"; }

# The pinned versions have ready-made files only for Macs with an Apple chip and macOS 15 or newer.
mac_lacks_pinned() {
  [[ "$(uname -s)" == "Darwin" ]] || return 1
  [[ "$(uname -m)" == "x86_64" ]] && return 0
  local major; major="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1)"
  [[ "$major" =~ ^[0-9]+$ ]] && (( major < 15 ))
}

# Installs from backend/requirements.lock (exact pins + SHA-256, pip --require-hashes) when
# the venv is Python >= 3.12 (what the lock is resolved for). Python 3.11, or CTD_NO_LOCK=1,
# falls back to the loose backend/requirements.txt with a warning. MediaPipe is not in the
# lock (optional, installed separately with --no-deps; see README).
ensure_backend_deps() {
  local req="$BACKEND_DIR/requirements.txt" lock="$BACKEND_DIR/requirements.lock"
  local stamp="$VENV_DIR/.ctd-requirements.sha256" want have="" use_lock=0
  local -a pip_args=()
  if mac_lacks_pinned; then
    warn "Intel Mac or macOS before 15: some pinned versions do not exist for it; installing the UNPINNED requirements.txt"
    pip_args=(--only-binary opencv-python-headless,onnxruntime,numpy)  # else pip tries to build the newest from source
  elif [[ -f "$lock" && "${CTD_NO_LOCK:-0}" != "1" ]]; then
    if "$VPY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
      use_lock=1
    else
      warn "Python < 3.12: requirements.lock does not apply; installing the UNPINNED requirements.txt"
    fi
  elif [[ "${CTD_NO_LOCK:-0}" == "1" ]]; then
    warn "CTD_NO_LOCK=1: installing the UNPINNED requirements.txt (no hash checking)"
  fi
  if [[ $use_lock == 1 ]]; then want="lock:$(file_hash "$lock")"; else want="$(file_hash "$req")"; fi
  [[ -f "$stamp" ]] && have="$(cat "$stamp")"
  if [[ "$want" == "$have" ]] && "$VPY" -c 'import fastapi, uvicorn, httpx, websockets' >/dev/null 2>&1; then
    info "backend dependencies up to date"
    return 0
  fi
  if [[ $use_lock == 1 ]]; then
    info "installing backend dependencies (backend/requirements.lock, --require-hashes)"
    "$VPY" -m pip install --require-hashes -r "$lock" \
      || die "pip install from requirements.lock failed (offline? hash mismatch? see output above; CTD_NO_LOCK=1 uses the loose spec)"
  else
    info "installing backend dependencies (backend/requirements.txt)"
    "$VPY" -m pip install ${pip_args[@]+"${pip_args[@]}"} -r "$req" || die "pip install failed (offline? see output above)"
  fi
  printf '%s' "$want" >"$stamp"
}

have_npm() { command -v npm >/dev/null 2>&1; }

ensure_frontend_deps() {
  [[ -f "$FRONTEND_DIR/package.json" ]] || { warn "frontend/package.json not found; skipping frontend"; return 1; }
  have_npm || { warn "npm not found (install Node.js >= 20 for the dashboard)"; return 1; }
  local lock="$FRONTEND_DIR/package-lock.json" marker="$FRONTEND_DIR/node_modules/.package-lock.json"
  if [[ -d "$FRONTEND_DIR/node_modules" && -f "$marker" && ( ! -f "$lock" || ! "$lock" -nt "$marker" ) ]]; then
    info "frontend dependencies up to date"
    return 0
  fi
  info "installing frontend dependencies"
  if [[ -f "$lock" ]]; then
    (cd "$FRONTEND_DIR" && npm ci --no-audit --no-fund) || (cd "$FRONTEND_DIR" && npm install --no-audit --no-fund)
  else
    (cd "$FRONTEND_DIR" && npm install --no-audit --no-fund)
  fi
}

# Returns 0 if frontend/dist is missing or older than any source file.
frontend_build_stale() {
  local index="$FRONTEND_DIR/dist/index.html" p
  [[ -f "$index" ]] || return 0
  local -a srcs=()
  for p in src public index.html package.json package-lock.json vite.config.ts tsconfig.json tsconfig.app.json; do
    [[ -e "$FRONTEND_DIR/$p" ]] && srcs+=("$FRONTEND_DIR/$p")
  done
  [[ ${#srcs[@]} -eq 0 ]] && return 1
  [[ -n "$(find "${srcs[@]}" -newer "$index" -print -quit 2>/dev/null)" ]]
}

ensure_frontend_build() {
  local force="${1:-0}"
  [[ -f "$FRONTEND_DIR/package.json" ]] || return 1
  have_npm || return 1
  if [[ "$force" != "1" ]] && ! frontend_build_stale; then
    info "frontend build up to date (frontend/dist)"
    return 0
  fi
  info "building frontend (npm run build)"
  (cd "$FRONTEND_DIR" && npm run build)
}

# Optional MediaPipe pose. --no-deps because its opencv-contrib-python clashes with
# opencv-python-headless (DECISIONS #4); the rest is what it needs at run time. Non-fatal.
MEDIAPIPE_SPEC="mediapipe==1.5.0"
pose_works() {
  (cd "$BACKEND_DIR" && "$VPY" -c '
import numpy as np
from app.vision.paths import models_dir
from app.vision.pose import POSE_MODEL_FILE, MediaPipePose
p = MediaPipePose(models_dir() / POSE_MODEL_FILE)
p.estimate(np.zeros((300, 300, 3), np.uint8), (0, 0, 300, 300))
p.close()') >/dev/null 2>&1
}
ensure_pose() {
  if pose_works; then info "pose model works"; return 0; fi
  info "installing pose ($MEDIAPIPE_SPEC)"
  "$VPY" -m pip install --no-deps "$MEDIAPIPE_SPEC" \
    && "$VPY" -m pip install absl-py==2.5.1 flatbuffers==25.12.19 matplotlib==3.11.2 sounddevice==0.5.6 \
    && info "that red ERROR about opencv-contrib-python is expected, ignore it" \
    && "$VPY" "$REPO/scripts/download_models.py" --only pose_landmarker_lite.task \
    || { warn "pose install failed; the phone check will be weaker"; return 0; }
  if pose_works; then info "pose model works"
  else warn "pose is installed but does not start; the phone check will be weaker (Linux: apt-get install libegl1 libgles2)"; fi
}

ensure_models() {
  info "checking CV models (optional; only video mode needs them)"
  "$VPY" "$REPO/scripts/download_models.py" \
    || warn "model download failed (offline?). Simulator mode works; video mode will report model.health FAULT."
  return 0
}
