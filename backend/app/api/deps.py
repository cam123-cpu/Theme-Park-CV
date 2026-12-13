"""Shared app state accessors for routers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request
from starlette.requests import HTTPConnection

from app.config.loader import LoadedConfig
from app.runtime.run_manager import RunManager
from app.storage.db import Database

API_VERSION = "0.1.0"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
ALLOWED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


@dataclass
class AppContext:
    loaded: LoadedConfig
    db: Database
    manager: RunManager
    upload_dir: Path
    max_upload_bytes: int = MAX_UPLOAD_BYTES
    cors_origins: list[str] = field(default_factory=list)
    extra: dict[str, object] = field(default_factory=dict)


def get_ctx(request: Request) -> AppContext:
    return request.app.state.ctx  # type: ignore[no-any-return]


def get_ctx_conn(conn: HTTPConnection) -> AppContext:
    return conn.app.state.ctx  # type: ignore[no-any-return]


Ctx = Annotated[AppContext, Depends(get_ctx)]
