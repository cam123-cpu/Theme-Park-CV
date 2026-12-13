"""Video upload and annotated MJPEG stream."""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse

try:
    from python_multipart.multipart import MultipartParseError, MultipartParser, parse_options_header
except ImportError:  # python-multipart < 0.0.13
    from multipart.multipart import (  # type: ignore[no-redef]
        MultipartParseError,
        MultipartParser,
        parse_options_header,
    )

from app.domain.models import RunMode
from app.runtime.errors import RuntimeApiError

from .deps import ALLOWED_VIDEO_EXTENSIONS, Ctx

router = APIRouter(prefix="/api/video", tags=["video"])
BOUNDARY = "frame"


def _safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._") or "upload"
    return stem[:120]


# Multipart framing (boundaries, part headers) allowed on top of the file size limit.
MULTIPART_OVERHEAD = 16 * 1024
UPLOAD_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {"file": {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}


def _too_large(max_bytes: int) -> RuntimeApiError:
    return RuntimeApiError(
        413,
        "UPLOAD_TOO_LARGE",
        f"Upload exceeds the {max_bytes // (1024 * 1024)} MB limit.",
        {"max_bytes": max_bytes},
    )


def _unique_upload_name(original: str) -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}-{_safe_name(original)}"


class _UploadSink:
    """Streaming multipart consumer: writes the ``file`` part straight to disk (M2)."""

    def __init__(self, upload_dir: Path, max_bytes: int) -> None:
        self.upload_dir = upload_dir
        self.max_bytes = max_bytes
        self.size = 0
        self.dest: Path | None = None
        self.original = ""
        self._out: Any = None
        self._headers: dict[str, str] = {}
        self._field = b""
        self._value = b""
        self._in_file = False
        self.parts_seen = 0

    # python-multipart callbacks
    def on_part_begin(self) -> None:
        self._headers = {}
        self._in_file = False

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._field += data[start:end]

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._value += data[start:end]

    def on_header_end(self) -> None:
        self._headers[self._field.decode("latin-1").lower()] = self._value.decode("utf-8", "replace")
        self._field = b""
        self._value = b""

    def on_headers_finished(self) -> None:
        self.parts_seen += 1
        disp, params = parse_options_header(self._headers.get("content-disposition", ""))
        name = params.get(b"name", b"").decode("utf-8", "replace")
        filename = params.get(b"filename")
        if name != "file" or filename is None:
            return  # ignore other fields
        if self.dest is not None:
            raise RuntimeApiError(422, "MULTIPLE_FILES", "Upload exactly one file field named 'file'.")
        self.original = filename.decode("utf-8", "replace")
        ext = Path(self.original).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            raise RuntimeApiError(
                415,
                "UNSUPPORTED_VIDEO_TYPE",
                f"File extension {ext or '(none)'} is not allowed.",
                {"allowed": list(ALLOWED_VIDEO_EXTENSIONS)},
            )
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        dest = self.upload_dir / _unique_upload_name(self.original)
        self._out = dest.open("xb")  # never overwrite (L5)
        self.dest = dest
        self._in_file = True

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if not self._in_file:
            return
        self.size += end - start
        if self.size > self.max_bytes:
            raise _too_large(self.max_bytes)
        self._out.write(data[start:end])

    def on_part_end(self) -> None:
        if self._in_file and self._out is not None:
            self._out.close()
            self._out = None
        self._in_file = False

    def close(self) -> None:
        if self._out is not None:
            self._out.close()
            self._out = None

    def discard(self) -> None:
        self.close()
        if self.dest is not None:
            self.dest.unlink(missing_ok=True)


@router.post("/upload", status_code=201, openapi_extra=UPLOAD_OPENAPI)
async def upload(request: Request, ctx: Ctx) -> dict[str, Any]:
    """Store a clip; the body is streamed to disk with a running size check.

    Returns ``video_source = "upload:<filename>"`` to pass to ``POST /api/runs``.
    """
    max_bytes = ctx.max_upload_bytes
    length = request.headers.get("content-length")
    if length is None:
        raise RuntimeApiError(411, "LENGTH_REQUIRED", "Content-Length is required for uploads.")
    try:
        declared = int(length)
    except ValueError as e:
        raise RuntimeApiError(400, "BAD_CONTENT_LENGTH", "Content-Length must be an integer.") from e
    if declared > max_bytes + MULTIPART_OVERHEAD:
        raise _too_large(max_bytes)
    ctype, params = parse_options_header(request.headers.get("content-type", ""))
    boundary = params.get(b"boundary")
    if ctype != b"multipart/form-data" or not boundary:
        raise RuntimeApiError(
            415, "MULTIPART_REQUIRED", "Upload the clip as multipart/form-data with a 'file' field."
        )
    sink = _UploadSink(ctx.upload_dir, max_bytes)
    callbacks = {
        name: getattr(sink, name)
        for name in (
            "on_part_begin",
            "on_part_data",
            "on_part_end",
            "on_header_field",
            "on_header_value",
            "on_header_end",
            "on_headers_finished",
        )
    }
    parser = MultipartParser(boundary, callbacks, max_size=max_bytes + MULTIPART_OVERHEAD)  # type: ignore[arg-type]
    received = 0
    try:
        async for chunk in request.stream():
            received += len(chunk)
            if received > max_bytes + MULTIPART_OVERHEAD:
                raise _too_large(max_bytes)
            parser.write(chunk)
        parser.finalize()
    except RuntimeApiError:
        sink.discard()
        raise
    except MultipartParseError as e:
        sink.discard()
        raise RuntimeApiError(400, "BAD_MULTIPART", f"Malformed multipart body: {e}") from e
    except BaseException:
        sink.discard()
        raise
    sink.close()
    if sink.dest is None:
        raise RuntimeApiError(422, "FILE_REQUIRED", "No file field named 'file' in the upload.")
    if sink.size == 0:
        sink.discard()
        raise RuntimeApiError(422, "EMPTY_UPLOAD", "The uploaded file is empty.")
    source = f"upload:{sink.dest.name}"
    return {
        "filename": sink.dest.name,
        "original_filename": sink.original,
        "size_bytes": sink.size,
        "video_source": source,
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
