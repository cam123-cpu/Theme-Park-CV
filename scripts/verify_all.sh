#!/usr/bin/env bash
# CI-style verification for ClearToDispatch. Runs every gate, keeps going after a
# failure, prints a summary and exits non-zero if any gate failed.
#
#   1. ruff (backend, eval, scripts)       4. eval/run_eval.py
#   2. backend pytest                      5. scripts/smoke_test.py (real backend)
#   3. frontend typecheck + test + build
#
# Options: --skip-frontend  --skip-eval  --skip-smoke  --no-setup
# Env: EVAL_ARGS (extra args for run_eval.py, e.g. "--seeds 1 --no-cv")
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$REPO/scripts/_common.sh"

SKIP_FE=0; SKIP_EVAL=0; SKIP_SMOKE=0; DO_SETUP=1
for arg in "$@"; do
  case "$arg" in
    --skip-frontend) SKIP_FE=1 ;;
    --skip-eval) SKIP_EVAL=1 ;;
    --skip-smoke) SKIP_SMOKE=1 ;;
    --no-setup) DO_SETUP=0 ;;
    -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $arg" ;;
  esac
done

if [[ $DO_SETUP == 1 ]]; then
  bash "$REPO/scripts/setup.sh" --no-build --no-models || die "setup failed"
fi
VPY="$(venv_python)" || die ".venv missing; run scripts/setup.sh"

names=(); results=(); times=()
gate() {  # gate <name> <cmd...>
  local name="$1"; shift
  printf '\n%s==== %s ====%s\n' "$C_B" "$name" "$C_0"
  local t0=$SECONDS rc=0
  "$@" || rc=$?
  names+=("$name"); times+=($((SECONDS - t0)))
  if [[ $rc == 0 ]]; then results+=("PASS"); else results+=("FAIL (exit $rc)"); fi
}
skip() { names+=("$1"); results+=("SKIP ($2)"); times+=(0); }
in_dir() { local d="$1"; shift; (cd "$d" && "$@"); }

# backend: its own pyproject; eval + scripts: same rules (backend config, eval as an extra src root).
run_ruff() {
  local rc=0
  in_dir "$BACKEND_DIR" "$VPY" -m ruff check . || rc=1
  local -a extra=("$REPO/scripts")
  [[ -d "$REPO/eval" ]] && extra+=("$REPO/eval")
  in_dir "$BACKEND_DIR" "$VPY" -m ruff check --config pyproject.toml --config "src = ['.', '../eval']" "${extra[@]}" || rc=1
  return $rc
}
gate "ruff" run_ruff
gate "backend pytest" in_dir "$BACKEND_DIR" "$VPY" -m pytest -q

if [[ $SKIP_FE == 1 ]]; then skip "frontend" "--skip-frontend"
elif [[ ! -f "$FRONTEND_DIR/package.json" ]] || ! have_npm; then skip "frontend" "no package.json or npm"
else
  ensure_frontend_deps || true
  gate "frontend typecheck" in_dir "$FRONTEND_DIR" npm run --silent typecheck
  gate "frontend test" in_dir "$FRONTEND_DIR" npm test --silent
  gate "frontend build" in_dir "$FRONTEND_DIR" npm run --silent build
fi

if [[ $SKIP_EVAL == 1 ]]; then skip "eval" "--skip-eval"
elif [[ ! -f "$REPO/eval/run_eval.py" ]]; then skip "eval" "eval/run_eval.py missing"
else
  # shellcheck disable=SC2086
  gate "eval" "$VPY" "$REPO/eval/run_eval.py" ${EVAL_ARGS:-}
fi

if [[ $SKIP_SMOKE == 1 ]]; then skip "smoke test" "--skip-smoke"
else gate "smoke test" "$VPY" "$REPO/scripts/smoke_test.py"; fi

printf '\n%s==== summary ====%s\n' "$C_B" "$C_0"
failed=0
for i in "${!names[@]}"; do
  printf '  %-20s %-18s %4ss\n' "${names[$i]}" "${results[$i]}" "${times[$i]}"
  [[ "${results[$i]}" == FAIL* ]] && failed=1
done
if [[ $failed == 1 ]]; then printf '%sVERIFY FAILED%s\n' "$C_R" "$C_0"; exit 1; fi
printf 'VERIFY PASSED\n'
