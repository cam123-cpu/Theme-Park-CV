"""Video upload and annotated MJPEG stream."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import StreamingResponse

from app.domain.models import RunMode
from app.runtime.errors import RuntimeApiError

from .deps import ALLOWED_VIDEO_EXTENSIONS, Ctx

router = APIRouter(prefix="/api/video", tags=["video"])
CHUNK = 1024 * 1024
BOUNDARY = "frame"


def _safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._") or "upload"
    return stem[:120]


@router.post("/upload", status_code=201)
async def upload(file: Annotated[UploadFile, File()], ctx: Ctx) -> dict[str, Any]:
    original = file.filename or ""
    ext = Path(original).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise RuntimeApiError(
            415,
            "UNSUPPORTED_VIDEO_TYPE",
            f"File extension {ext or '(none)'} is not allowed.",
            {"allowed": list(ALLOWED_VIDEO_EXTENSIONS)},
        )
    ctx.upload_dir.mkdir(parents=True, exist_ok=True)
    dest = ctx.upload_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{_safe_name(original)}"
    size = 0
    try:
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(CHUNK)
                if not chunk:
                    break
                size += len(chunk)
                if size > ctx.max_upload_bytes:
                    raise RuntimeApiError(
                        413,
                        "UPLOAD_TOO_LARGE",
                        f"Upload exceeds the {ctx.max_upload_bytes // (1024 * 1024)} MB limit.",
                        {"max_bytes": ctx.max_upload_bytes},
                    )
                out.write(chunk)
    except RuntimeApiError:
        dest.unlink(missing_ok=True)
        raise
    if size == 0:
        dest.unlink(missing_ok=True)
        raise RuntimeApiError(422, "EMPTY_UPLOAD", "The uploaded file is empty.")
    return {
        "filename": dest.name,
        "original_filename": original,
        "size_bytes": size,
        "path": str(dest),
        "video_source": str(dest),
    }


@router.get("/stream.mjpg")
async def stream(
    ctx: Ctx,
    max_frames: Annotated[int | None, Query(ge=1, description="stop after N frames (testing)")] = None,
) -> StreamingResponse:
    run = ctx.manager.run
    if run is None or run.mode != RunMode.VIDEO:
        raise RuntimeApiError(404, "NOT_VIDEO_MODE", "The MJPEG stream is only available during a VIDEO run.")
    run_id = run.run_id

    async def frames() -> AsyncIterator[bytes]:
        sent = 0
        last: bytes | None = None
        while True:
            current = ctx.manager.run
            if current is None or current.run_id != run_id:
                return
            jpeg = getattr(current.source, "latest_jpeg", None)
            if jpeg is None and current.last_frame is not None:
                jpeg = current.last_frame.annotated_jpeg
            if jpeg is not None and jpeg is not last:
                last = jpeg
                yield (
                    f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode()
                    + jpeg
                    + b"\r\n"
                )
                sent += 1
                if max_frames is not None and sent >= max_frames:
                    return
            await asyncio.sleep(0.05)

    return StreamingResponse(
        frames(),
        media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
        headers={"Cache-Control": "no-cache, no-store"},
    )
