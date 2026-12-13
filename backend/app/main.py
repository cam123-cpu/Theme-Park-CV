"""ClearToDispatch FastAPI app. Run from backend/: ``uvicorn app.main:app``.

Decision-support prototype. Simulated interlock. Not a certified safety system.

The API has no authentication: bind it to localhost (the default for uvicorn and the
docker-compose port mapping) and do not expose it on a network.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.api import routes_meta, routes_runs, routes_video, ws
from app.api.deps import API_VERSION, MAX_UPLOAD_BYTES, AppContext
from app.api.errors import install_error_handlers
from app.config.loader import REPO_ROOT, load_ride_config
from app.runtime.errors import RuntimeApiError
from app.runtime.factories import RunFactory, VideoSourcePolicy
from app.runtime.run_manager import RunManager, RunRequest
from app.storage.db import Database, default_db_path

log = logging.getLogger("cleartodispatch")


@dataclass
class AppSettings:
    config_path: str | Path | None = None
    db_path: str | None = None
    upload_dir: Path | None = None
    autostart: bool | None = None  # None -> env CTD_AUTOSTART (default on)
    loop_enabled: bool = True
    factory: RunFactory | None = None
    frontend_dist: Path | None = None
    max_upload_bytes: int = MAX_UPLOAD_BYTES
    allow_webcam: bool | None = None  # None -> env CTD_ALLOW_WEBCAM (default on: local demo)
    cors_origins: list[str] = field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )


def _env_autostart() -> bool:
    return os.environ.get("CTD_AUTOSTART", "1").strip().lower() not in ("0", "false", "no", "off")


def create_app(settings: AppSettings | None = None) -> FastAPI:
    s = settings or AppSettings()
    loaded = load_ride_config(s.config_path)  # raises ConfigError: fail loudly, never fall back
    db = Database(s.db_path or default_db_path())
    upload_dir = Path(s.upload_dir or os.environ.get("CTD_UPLOAD_DIR", REPO_ROOT / "data" / "uploads"))
    policy = VideoSourcePolicy(upload_dir=upload_dir)
    if s.allow_webcam is not None:
        policy.allow_webcam = s.allow_webcam
    manager = RunManager(loaded, db, factory=s.factory, loop_enabled=s.loop_enabled, video_policy=policy)
    ctx = AppContext(
        loaded=loaded,
        db=db,
        manager=manager,
        upload_dir=upload_dir,
        max_upload_bytes=s.max_upload_bytes,
        cors_origins=list(s.cors_origins),
    )
    autostart = _env_autostart() if s.autostart is None else s.autostart

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if autostart and manager.factory.simulator_available():
            try:
                await manager.call(manager.start_run, RunRequest(scenario_id="all_clear"))
                log.info("auto-started simulator run (scenario all_clear)")
            except RuntimeApiError as e:
                log.warning("auto-start failed: %s", e.message)
        yield
        await manager.call(manager.stop_run, "server shutdown")
        db.close()

    app = FastAPI(
        title="ClearToDispatch API",
        version=API_VERSION,
        description="Decision-support prototype. Simulated interlock. Not a certified safety system.",
        lifespan=lifespan,
    )
    app.state.ctx = ctx
    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    install_error_handlers(app)
    app.include_router(routes_meta.router)
    app.include_router(routes_runs.router)
    app.include_router(routes_video.router)
    app.include_router(ws.router)
    _mount_frontend(app, s.frontend_dist or REPO_ROOT / "frontend" / "dist")
    return app


def _mount_frontend(app: FastAPI, dist: Path) -> None:
    index = dist / "index.html"
    if not index.is_file():
        return
    root = dist.resolve()

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str) -> Any:
        if full_path.startswith(("api/", "ws/")):
            raise RuntimeApiError(404, "NOT_FOUND", f"No route for /{full_path}")
        candidate = (root / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(root):
            return FileResponse(candidate)
        return FileResponse(index)


_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Lazy ``app`` so importing this module (e.g. in tests) has no side effects."""
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(name)
