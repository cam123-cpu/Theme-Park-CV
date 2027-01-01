"""ClearToDispatch FastAPI app. Run from backend/: ``uvicorn app.main:app``.

Decision-support prototype. Simulated interlock. Not a certified safety system.

The API has no authentication: bind it to localhost (the default for uvicorn and the
docker-compose port mapping) and do not expose it on a network. Run uvicorn with
``--no-proxy-headers`` (the scripts do) so a client cannot spoof its address for the rate
limiter with X-Forwarded-For::

    uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-proxy-headers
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

from app.api import routes_audit, routes_meta, routes_ride_watch, routes_rides, routes_runs, routes_video, ws
from app.api.deps import (
    API_VERSION,
    LOOPBACK_HOSTS,
    MAX_UPLOAD_BYTES,
    UPLOAD_MAX_FILES,
    UPLOAD_QUOTA_BYTES,
    WS_MAX_CLIENTS,
    AppContext,
)
from app.api.errors import CatchAllMiddleware, install_error_handlers
from app.api.security import (
    MAX_JSON_BODY_BYTES,
    HostGuardMiddleware,
    RateLimitMiddleware,
    RequestGuardMiddleware,
    SecurityHeadersMiddleware,
    default_rules,
)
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
    allow_webcam: bool | None = None  # None -> env CTD_ALLOW_WEBCAM (default off; L4)
    # None -> env CTD_CORS_ORIGINS (comma-separated), default the Vite dev server on :5173.
    cors_origins: list[str] | None = None
    # Extra Host names (beyond localhost/127.0.0.1/[::1]) the server answers on, HTTP and
    # WebSocket (DNS-rebinding guard); env CTD_ALLOWED_HOSTS (comma-separated).
    allowed_hosts: list[str] | None = None
    max_body_bytes: int = MAX_JSON_BODY_BYTES  # every route except the streamed upload
    upload_quota_bytes: int | None = None  # None -> env CTD_UPLOAD_QUOTA_MB (default 1024)
    upload_max_files: int | None = None  # None -> env CTD_UPLOAD_MAX_FILES (default 20)
    ws_max_clients: int = WS_MAX_CLIENTS
    rate_limit: bool | None = None  # None -> env CTD_RATE_LIMIT (default on)
    rate_limits: dict[str, float] = field(default_factory=dict)  # overrides for default_rules()


DEFAULT_CORS_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")


def _env_list(name: str, default: tuple[str, ...]) -> list[str]:
    raw = os.environ.get(name)
    if raw is None:
        return list(default)
    return [x.strip() for x in raw.split(",") if x.strip()]


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as e:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from e
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _env_autostart() -> bool:
    return os.environ.get("CTD_AUTOSTART", "1").strip().lower() not in ("0", "false", "no", "off")


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def create_app(settings: AppSettings | None = None) -> FastAPI:
    s = settings or AppSettings()
    loaded = load_ride_config(s.config_path)  # raises ConfigError: fail loudly, never fall back
    db = Database(s.db_path or default_db_path())
    upload_dir = Path(s.upload_dir or os.environ.get("CTD_UPLOAD_DIR", REPO_ROOT / "data" / "uploads"))
    policy = VideoSourcePolicy(upload_dir=upload_dir)
    if s.allow_webcam is not None:
        policy.allow_webcam = s.allow_webcam
    manager = RunManager(loaded, db, factory=s.factory, loop_enabled=s.loop_enabled, video_policy=policy)
    cors_origins = list(s.cors_origins) if s.cors_origins is not None else _env_list(
        "CTD_CORS_ORIGINS", DEFAULT_CORS_ORIGINS
    )
    extra_hosts = s.allowed_hosts if s.allowed_hosts is not None else _env_list("CTD_ALLOWED_HOSTS", ())
    ctx = AppContext(
        loaded=loaded,
        db=db,
        manager=manager,
        upload_dir=upload_dir,
        max_upload_bytes=s.max_upload_bytes,
        cors_origins=cors_origins,
        upload_quota_bytes=s.upload_quota_bytes
        if s.upload_quota_bytes is not None
        else _env_int("CTD_UPLOAD_QUOTA_MB", UPLOAD_QUOTA_BYTES // (1024 * 1024)) * 1024 * 1024,
        upload_max_files=s.upload_max_files
        if s.upload_max_files is not None
        else _env_int("CTD_UPLOAD_MAX_FILES", UPLOAD_MAX_FILES),
        ws_max_clients=s.ws_max_clients,
        allowed_hosts=[*LOOPBACK_HOSTS, *extra_hosts],
    )
    rate_limit = _env_flag("CTD_RATE_LIMIT", True) if s.rate_limit is None else s.rate_limit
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
    # Middleware: the last added is outermost. Resulting order (outermost first):
    #   SecurityHeaders -> HostGuard -> CORS -> RequestGuard -> RateLimit -> CatchAll -> routes
    # Security headers wrap everything (421s, 429s, CORS preflights and 500s included); CORS
    # headers reach 429s/413s/500s so the dashboard can read them; cross-site writes are refused
    # before the rate limiter, so a hostile page cannot spend the dashboard's tokens.
    app.add_middleware(CatchAllMiddleware)  # type: ignore[arg-type]
    if rate_limit:
        app.add_middleware(RateLimitMiddleware, rules=default_rules(**s.rate_limits))  # type: ignore[arg-type]
    app.add_middleware(
        RequestGuardMiddleware,  # type: ignore[arg-type]
        cors_origins=cors_origins,
        allowed_hosts=ctx.allowed_hosts,
        max_body=s.max_body_bytes,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,  # no cookies or auth: nothing to send with credentials
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(HostGuardMiddleware, allowed_hosts=ctx.allowed_hosts)  # type: ignore[arg-type]
    app.add_middleware(SecurityHeadersMiddleware)  # type: ignore[arg-type]
    install_error_handlers(app)
    app.include_router(routes_meta.router)
    app.include_router(routes_runs.router)
    app.include_router(routes_audit.router)
    app.include_router(routes_rides.router)
    app.include_router(routes_ride_watch.router)
    app.include_router(routes_video.router)
    app.include_router(ws.router)
    _mount_frontend(app, s.frontend_dist or REPO_ROOT / "frontend" / "dist")
    return app


def _mount_frontend(app: FastAPI, dist: Path) -> None:
    index = dist / "index.html"
    if not index.is_file():
        return
    root = dist.resolve()
    fresh = {"Cache-Control": "no-cache"}

    @app.api_route("/{full_path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    async def spa(full_path: str) -> Any:
        if full_path.startswith(("api/", "ws/")):
            raise RuntimeApiError(404, "NOT_FOUND", f"No route for /{full_path}")
        candidate = (root / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(root):
            # The files in assets/ have a hash in their name. Every other one is asked for again at each visit:
            # after an update the browser went on showing the old screen without asking.
            return FileResponse(candidate, headers=None if full_path.startswith("assets/") else fresh)
        return FileResponse(index, headers=fresh)


_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Lazy ``app`` so importing this module (e.g. in tests) has no side effects."""
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(name)
