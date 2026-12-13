# ClearToDispatch - single container serving API + WebSocket + dashboard on :8000.
# UNTESTED in the authoring environment (no Docker available there).
#   docker build -t cleartodispatch .
#   docker run --rm -p 127.0.0.1:8000:8000 cleartodispatch      -> http://localhost:8000
#   (no authentication: publish the port on 127.0.0.1 only; docker-compose.yml also applies
#   the hardening below, add it by hand to a plain `docker run`:
#     --read-only --tmpfs /tmp:size=64m,noexec,nosuid -v ctd-data:/data --memory 2g
#     --pids-limit 256 --cap-drop ALL --security-opt no-new-privileges:true)
# The container runs with a READ-ONLY root filesystem: the only writable paths are /data
# (volume: SQLite DB, audit keys + anchor log, uploads) and /tmp (tmpfs).
# Base images are pinned by digest (multi-arch index digests looked up from
# registry-1.docker.io on 2026-12-13). Refresh with e.g.
#   docker buildx imagetools inspect python:3.13-slim
# Python deps install from backend/requirements.lock with --require-hashes.
# Model weights: models/ is copied if present on the build host (run
# scripts/download_models.py first) - otherwise simulator mode still works and
# video mode reports model.health FAULT. Build arg FETCH_MODELS=1 downloads them
# during the build instead (needs network).
# Simulated interlock only. Not a certified safety system.

# ---- stage 1: frontend build ------------------------------------------------
FROM node:24-bookworm-slim@sha256:115c0283a4266dd3efe6c0cd3841738842d8fd66fb8b4fd2eebbaee2ff7d27b8 AS frontend
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- stage 2: python runtime -------------------------------------------------
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CTD_DB_PATH=/data/ctd.sqlite3 \
    CTD_UPLOAD_DIR=/data/uploads \
    CTD_AUTOSTART=1
# libglib2.0-0 / libgomp1: runtime libs for opencv-python-headless and onnxruntime.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY backend/requirements.txt backend/requirements.lock backend/
# Exact pins + SHA-256 hashes; requirements.txt stays the loose spec.
RUN pip install --require-hashes -r backend/requirements.lock

# Layout mirrors the repo: app code resolves REPO_ROOT as backend/app/../.. (= /app).
COPY backend/ backend/
COPY config/ config/
COPY sample_data/ sample_data/
COPY scripts/ scripts/
COPY models/ models/
COPY --from=frontend /src/frontend/dist frontend/dist

ARG FETCH_MODELS=0
RUN if [ "$FETCH_MODELS" = "1" ]; then python scripts/download_models.py || echo "model download failed; continuing"; fi

RUN useradd --create-home --uid 10001 ctd \
 && mkdir -p /data/uploads && chown -R ctd:ctd /data
# /data is owned by ctd in the image so a fresh named volume inherits that ownership. With
# the read-only rootfs it is (with /tmp) the only writable path; models/ and the app code
# are read-only at runtime (bake weights in at build time: FETCH_MODELS=1 or copy models/).
USER ctd
VOLUME ["/data"]
EXPOSE 8000
WORKDIR /app/backend
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2).status == 200 else 1)"
# --no-proxy-headers: X-Forwarded-For is never trusted (the rate limiter keys on the TCP peer).
# Behind docker's port mapping the peer is the bridge gateway, so all host clients share one budget.
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]
