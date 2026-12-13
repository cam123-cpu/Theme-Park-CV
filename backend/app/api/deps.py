"""Shared app state accessors for routers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, Request
from starlette.requests import HTTPConnection

from app.api.security import LOOPBACK_HOSTS as LOOPBACK_HOSTS  # re-export
from app.config.loader import LoadedConfig
from app.runtime.run_manager import RunManager
from app.storage.db import Database

API_VERSION = "0.1.0"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
ALLOWED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
UPLOAD_QUOTA_BYTES = 1024 * 1024 * 1024  # total upload-dir budget (CTD_UPLOAD_QUOTA_MB)
UPLOAD_MAX_FILES = 20  # CTD_UPLOAD_MAX_FILES
WS_MAX_CLIENTS = 16
WS_MAX_PER_IP = 8  # per peer address, within WS_MAX_CLIENTS


@dataclass
class AppContext:
    loaded: LoadedConfig
    db: Database
    manager: RunManager
    upload_dir: Path
    max_upload_bytes: int = MAX_UPLOAD_BYTES
    cors_origins: list[str] = field(default_factory=list)
    extra: dict[str, object] = field(default_factory=dict)
    upload_quota_bytes: int = UPLOAD_QUOTA_BYTES
    upload_max_files: int = UPLOAD_MAX_FILES
    ws_max_clients: int = WS_MAX_CLIENTS
    ws_max_per_ip: int = WS_MAX_PER_IP
    # Host names the server answers on, HTTP and WebSocket (DNS-rebinding guard, CTD_ALLOWED_HOSTS).
    allowed_hosts: list[str] = field(default_factory=lambda: list(LOOPBACK_HOSTS))
    ws_active: int = 0
    ws_per_ip: dict[str, int] = field(default_factory=dict)
    uploads_reserved: dict[str, int] = field(default_factory=dict)  # in-progress name -> bytes
    response_cache: Any = None  # routes_runs: report/export cache for ended runs


def get_ctx(request: Request) -> AppContext:
    return request.app.state.ctx  # type: ignore[no-any-return]


def get_ctx_conn(conn: HTTPConnection) -> AppContext:
    return conn.app.state.ctx  # type: ignore[no-any-return]


Ctx = Annotated[AppContext, Depends(get_ctx)]
