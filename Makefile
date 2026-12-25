# ClearToDispatch - developer entry points. Needs GNU make + bash (Linux, macOS,
# or Git Bash/MSYS2 on Windows). Without make on Windows, use the scripts directly:
#   powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1
# Run from the repo root (or `make -C <repo>`); recipes quote paths, so spaces are fine.
# e2e needs Playwright browsers once: (cd frontend && npx playwright install chromium)

SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

ROOT := $(CURDIR)
ifeq ($(OS),Windows_NT)
  PY := $(ROOT)/.venv/Scripts/python.exe
else
  PY := $(ROOT)/.venv/bin/python
endif
PORT ?= 8000
export PORT

.PHONY: help setup demo dev test test-backend test-frontend e2e eval smoke lint models verify clean

help: ## list targets
	@grep -E '^[a-z-]+:.*## ' "$(ROOT)/Makefile" | awk -F':.*## ' '{printf "  make %-14s %s\n", $$1, $$2}'

setup: ## venv + backend deps + frontend deps/build + models (idempotent)
	@bash "$(ROOT)/scripts/setup.sh"

demo: ## one-command demo on http://localhost:$(PORT)
	@bash "$(ROOT)/scripts/run_demo.sh"

dev: ## backend (--reload, :$(PORT)) + Vite dev server (:5173, VITE_PORT)
	@bash "$(ROOT)/scripts/dev.sh"

test: test-backend test-frontend ## backend + frontend unit tests

test-backend: ## backend pytest
	@bash "$(ROOT)/scripts/setup.sh" --no-frontend --no-models
	cd "$(ROOT)/backend" && "$(PY)" -m pytest -q

test-frontend: ## frontend typecheck + vitest
	cd "$(ROOT)/frontend" && npm run typecheck && npm test

e2e: ## Playwright e2e on :$(PORT) and the next port (a server already on :$(PORT) is reused, without the bench test)
	@bash "$(ROOT)/scripts/setup.sh" --no-models
	@set -e; cd "$(ROOT)/frontend"; \
	if "$(PY)" -c 'import socket,sys; s=socket.socket(); s.settimeout(0.5); sys.exit(0 if s.connect_ex(("127.0.0.1",$(PORT)))==0 else 1)'; then \
	  echo "using server already on :$(PORT). The bench screen is not tested this way: stop that server to test it too"; CTD_BASE_URL=http://localhost:$(PORT) npx playwright test; \
	else \
	  CTD_E2E_PORT=$(PORT) npx playwright test; \
	fi

eval: ## simulator evaluation -> eval/reports/latest.{json,html}
	"$(PY)" "$(ROOT)/eval/run_eval.py"

smoke: ## end-to-end smoke test against a real backend on a free port
	"$(PY)" "$(ROOT)/scripts/smoke_test.py"

lint: ## ruff (backend, eval, scripts) + eslint
	cd "$(ROOT)/backend" && "$(PY)" -m ruff check .
	cd "$(ROOT)/backend" && "$(PY)" -m ruff check --config pyproject.toml --config "src = ['.', '../eval']" ../eval ../scripts
	cd "$(ROOT)/frontend" && npm run lint

models: ## download CV model weights (optional; video mode only)
	"$(PY)" "$(ROOT)/scripts/download_models.py"

verify: ## CI-style: lint, tests, frontend build, eval, smoke
	@bash "$(ROOT)/scripts/verify_all.sh"

clean: ## remove build/test artefacts (keeps .venv, node_modules, models, data)
	rm -rf "$(ROOT)/frontend/dist" "$(ROOT)/frontend/test-results" "$(ROOT)/frontend/playwright-report" \
	  "$(ROOT)/frontend/test-results/e2e-server.log" "$(ROOT)/.ruff_cache" "$(ROOT)/backend/.ruff_cache" \
	  "$(ROOT)/backend/.pytest_cache" "$(ROOT)/.pytest_cache"
	find "$(ROOT)/backend" "$(ROOT)/eval" "$(ROOT)/scripts" -type d -name __pycache__ -prune -exec rm -rf {} +
