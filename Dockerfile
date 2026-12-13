# ClearToDispatch - single container serving API + WebSocket + dashboard on :8000.
# UNTESTED in the authoring environment (no Docker available there).
#   docker build -t cleartodispatch .
#   docker run --rm -p 127.0.0.1:8000:8000 cleartodispatch      -> http://localhost:8000
#   (no authentication: publish the port on 127.0.0.1 only)
# Model weights: models/ is copied if present on the build host (run
# scripts/download_models.py first) - otherwise simulator mode still works and
# video mode reports model.health FAULT. Build arg FETCH_MODELS=1 downloads them
# during the build instead (needs network).
# Simulated interlock only. Not a certified safety system.

# ---- stage 1: frontend build ------------------------------------------------
FROM node:24-bookworm-slim AS frontend
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- stage 2: python runtime -------------------------------------------------
FROM python:3.13-slim AS runtime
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
COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt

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
 && mkdir -p /data && chown -R ctd:ctd /data /app/models
USER ctd
VOLUME ["/data"]
EXPOSE 8000
WORKDIR /app/backend
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2).status == 200 else 1)"
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
