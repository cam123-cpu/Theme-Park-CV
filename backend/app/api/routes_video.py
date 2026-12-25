"""Video upload, MJPEG stream and latest-frame JPEG.

Frames are always privacy-filtered (face blur, or full-frame pixelation without a
person detector). ``annotate=1`` (default) serves the evidence frame with burned-in
graphics; ``annotate=0`` serves the same blurred frame WITHOUT graphics, so the
client can draw the structured ``vision`` WebSocket overlay itself. Every frame
carries its pipeline frame id (``X-Frame-Id``) to sync with ``VisionOverlay.frame_id``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import unquote_to_bytes

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response, StreamingResponse

try:
    from python_multipart.multipart import MultipartParseError, MultipartParser, parse_options_header
except ImportError:  # python-multipart < 0.0.13
    from multipart.multipart import (  # type: ignore[no-redef]
        MultipartParseError,
        MultipartParser,
        parse_options_header,
    )

from app.domain.models import RunMode
from app.runtime.actions import text_problem
from app.runtime.errors import RuntimeApiError

from .deps import ALLOWED_VIDEO_EXTENSIONS, AppContext, Ctx

router = APIRouter(prefix="/api/video", tags=["video"])
log = logging.getLogger(__name__)
BOUNDARY = "frame"
# Files this endpoint wrote (see _unique_upload_name); only these count toward / are pruned by the quota.
STORED_NAME_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}-")


def _safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._") or "upload"
    return stem[:120]


# Multipart framing (boundaries, part headers) allowed on top of the file size limit.
MULTIPART_OVERHEAD = 16 * 1024
MAX_PART_HEADER_BYTES = 8 * 1024  # one part's header block


def _decode_header_text(raw: bytes) -> str:
    """Browsers send multipart header values as raw UTF-8 (WHATWG); fall back to Latin-1."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _ext_value(raw: bytes) -> str | None:
    """RFC 5987/8187 ``charset'lang'pct-encoded`` (``filename*=UTF-8''%E2%82%AC.mp4``)."""
    charset, sep, rest = raw.partition(b"'")
    _lang, sep2, encoded = rest.partition(b"'")
    if not sep or not sep2:
        return None
    try:
        return unquote_to_bytes(encoded).decode(charset.decode("ascii").strip() or "utf-8")
    except (LookupError, UnicodeDecodeError, ValueError):
        return None


def content_disposition(raw: bytes) -> tuple[str, str | None]:
    """(field name, file name or None) from a part's raw Content-Disposition bytes.

    ``parse_options_header`` is given bytes (it maps them 1:1 through Latin-1), so non-Latin-1
    names no longer crash it; the value is then decoded as UTF-8. ``filename*`` (RFC 6266
    extended syntax, ignored by python-multipart) wins over ``filename`` when present.
    """
    _disp, params = parse_options_header(raw)
    name = _decode_header_text(params.get(b"name", b""))
    plain = params.get(b"filename")
    filename = _decode_header_text(plain) if plain is not None else None
    m = re.search(rb"""(?i)(?:^|;)\s*filename\*\s*=\s*("?)([^";]*)\1""", raw)
    if m:
        ext = _ext_value(m.group(2).strip())
        if ext is not None:
            filename = ext
    if filename is not None:  # IE-style full paths -> base name
        filename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    return name, filename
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


# ------------------------------------------------------------------ quota (M2)
def _quota_error(ctx: AppContext, message: str) -> RuntimeApiError:
    return RuntimeApiError(
        507,
        "UPLOAD_QUOTA_EXCEEDED",
        message,
        {"quota_bytes": ctx.upload_quota_bytes, "max_files": ctx.upload_max_files},
    )


def _writing(ctx: AppContext) -> set[str]:
    return ctx.extra.setdefault("uploads_writing", set())  # type: ignore[return-value]


def _canonical(path: Path) -> str:
    """Comparable on-disk identity (case-insensitive filesystems, ``./`` and symlinks)."""
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path.absolute()
    try:
        st = resolved.stat()
        if st.st_ino:  # the file itself: macOS keeps the caller's spelling in resolve(), and normcase does nothing there
            return f"{st.st_dev}:{st.st_ino}"
    except OSError:
        pass  # not on disk: compare by name
    return os.path.normcase(str(resolved))


def uploads_in_use(ctx: AppContext) -> set[str]:
    """Canonical paths (see ``_canonical``) of uploads the active run is reading (never pruned).

    Compared by on-disk identity, not by the spelling in ``upload:<name>``: on Windows/macOS
    ``upload:CLIP.MP4`` opens ``clip.mp4``, which must still count as in use."""
    run = ctx.manager.run
    if run is None:
        return set()
    sources: list[object] = [getattr(run, "video_source", None)]
    extra = getattr(run, "video_sources", None)
    if isinstance(extra, (list, tuple, set, dict)):
        sources.extend(extra.values() if isinstance(extra, dict) else extra)
    names = {s.split(":", 1)[1] for s in sources if isinstance(s, str) and s.startswith("upload:")}
    return {_canonical(ctx.upload_dir / name) for name in names if name}


def _stored_uploads(upload_dir: Path) -> list[tuple[Path, int, float]]:
    out = []
    try:
        entries = list(upload_dir.iterdir())
    except FileNotFoundError:
        return []
    for p in entries:
        if not STORED_NAME_RE.match(p.name):
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        if p.is_file():
            out.append((p, st.st_size, st.st_mtime))
    return sorted(out, key=lambda t: (t[2], t[0].name))  # oldest first


def reserve_upload(ctx: AppContext, token: str, incoming: int) -> list[str]:
    """Make room for an upload of up to ``incoming`` bytes, pruning the oldest stored uploads
    that are not in use, then reserve the space. Raises 507 if it cannot fit.

    Runs under the run-manager lock (``manager.call``) so a run cannot start on a file while it
    is being deleted. A quota or file limit of 0 disables that limit.
    """
    quota, max_files = ctx.upload_quota_bytes, ctx.upload_max_files
    if quota and incoming > quota:
        raise _quota_error(ctx, f"Upload is larger than the {quota // (1024 * 1024)} MB upload quota.")
    writing = _writing(ctx)
    files = [f for f in _stored_uploads(ctx.upload_dir) if f[0].name not in writing]
    reserved = ctx.uploads_reserved
    total = sum(size for _, size, _ in files) + sum(reserved.values())
    count = len(files) + len(reserved)
    protected = uploads_in_use(ctx)
    pruned: list[str] = []
    candidates = [f for f in files if _canonical(f[0]) not in protected]

    def over() -> bool:
        return bool((max_files and count + 1 > max_files) or (quota and total + incoming > quota))

    while over() and candidates:
        path, size, _ = candidates.pop(0)
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as e:  # e.g. open elsewhere on Windows: keep it, try the next one
            log.warning("could not prune upload %s: %s", path.name, e)
            continue
        log.info("pruned old upload %s (%d bytes) to stay within the upload quota", path.name, size)
        pruned.append(path.name)
        total -= size
        count -= 1
    if over():
        raise _quota_error(
            ctx,
            "Upload storage is full: the remaining uploads are in use by the active run. "
            "Stop the run or remove files from the upload directory.",
        )
    reserved[token] = incoming
    return pruned


class _UploadSink:
    """Streaming multipart consumer: writes the ``file`` part straight to disk (M2)."""

    def __init__(self, upload_dir: Path, max_bytes: int, on_create: Callable[[str], None] | None = None) -> None:
        self.upload_dir = upload_dir
        self.max_bytes = max_bytes
        self.on_create = on_create
        self.size = 0
        self.dest: Path | None = None
        self.original = ""
        self._out: Any = None
        self._headers: dict[str, bytes] = {}
        self._field = b""
        self._value = b""
        self._in_file = False
        self._header_bytes = 0
        self.parts_seen = 0

    # python-multipart callbacks
    def on_part_begin(self) -> None:
        self._headers = {}
        self._in_file = False
        self._header_bytes = 0

    def _count_header(self, n: int) -> None:
        self._header_bytes += n
        if self._header_bytes > MAX_PART_HEADER_BYTES:
            raise RuntimeApiError(400, "BAD_MULTIPART", "Multipart part headers are too large.")

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._count_header(end - start)
        self._field += data[start:end]

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._count_header(end - start)
        self._value += data[start:end]

    def on_header_end(self) -> None:
        # Raw bytes: decoded per header by whoever interprets it (see content_disposition).
        self._headers[self._field.decode("latin-1").lower()] = self._value
        self._field = b""
        self._value = b""

    def on_headers_finished(self) -> None:
        self.parts_seen += 1
        name, filename = content_disposition(self._headers.get("content-disposition", b""))
        if name != "file" or filename is None:
            return  # ignore other fields
        if self.dest is not None:
            raise RuntimeApiError(422, "MULTIPLE_FILES", "Upload exactly one file field named 'file'.")
        problem = text_problem("filename", filename)
        if problem:
            raise RuntimeApiError(422, "INVALID_FILENAME", problem)
        self.original = filename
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
        if self.on_create is not None:
            self.on_create(dest.name)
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
    # M2: the body can be at most Content-Length bytes (the server enforces the framing), so
    # reserve that much of the upload-dir budget up front, pruning old uploads if needed.
    token = uuid.uuid4().hex
    await ctx.manager.call(reserve_upload, ctx, token, declared)
    writing = _writing(ctx)
    created: list[str] = []

    def on_create(name: str) -> None:
        created.append(name)
        writing.add(name)

    try:
        return await _receive_upload(request, ctx, max_bytes, boundary, on_create)
    finally:
        ctx.uploads_reserved.pop(token, None)
        for name in created:
            writing.discard(name)


def _guarded(fn: Callable[..., None]) -> Callable[..., None]:
    """Parser callback wrapper: an unexpected decoding/parsing error in a callback is the
    client's malformed body (400 BAD_MULTIPART), not a server error. API errors and disk
    errors (OSError) pass through unchanged."""

    def call(*args: Any) -> None:
        try:
            fn(*args)
        except (RuntimeApiError, OSError):
            raise
        except Exception as e:
            raise RuntimeApiError(400, "BAD_MULTIPART", f"Malformed multipart body ({type(e).__name__}).") from e

    return call


async def _receive_upload(
    request: Request, ctx: AppContext, max_bytes: int, boundary: bytes, on_create: Callable[[str], None]
) -> dict[str, Any]:
    sink = _UploadSink(ctx.upload_dir, max_bytes, on_create)
    callbacks = {
        name: _guarded(getattr(sink, name))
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


AnnotateQ = Annotated[
    int,
    Query(ge=0, le=1, description="1 = burned-in graphics (default); 0 = face-blurred frame without graphics"),
]


def _video_run(ctx: AppContext) -> Any:
    run = ctx.manager.run
    if run is None or run.mode != RunMode.VIDEO:
        raise RuntimeApiError(404, "NOT_VIDEO_MODE", "Video frames are only available during a VIDEO run.")
    return run


def _latest_frame(run: Any, annotate: bool) -> tuple[int | None, bytes] | None:
    """(frame id, JPEG) of the newest frame, or None. annotate=0 never falls back to the
    annotated frame (a client asking for raw frames would draw its graphics twice)."""
    source = run.source
    if not annotate:
        getter = getattr(source, "latest_raw_jpeg", None)
        return getter() if callable(getter) else None
    getter = getattr(source, "latest_annotated_jpeg", None)
    if callable(getter):
        got = getter()
        if got is not None:
            return got
    jpeg = getattr(source, "latest_jpeg", None)
    if jpeg is None and run.last_frame is not None:
        jpeg = run.last_frame.annotated_jpeg
    return (run.frame_id, jpeg) if jpeg is not None else None


def _require_raw_support(run: Any) -> None:
    if not callable(getattr(run.source, "latest_raw_jpeg", None)):
        raise RuntimeApiError(
            409, "RAW_FRAMES_UNAVAILABLE", "This video source does not provide graphics-free frames (annotate=0)."
        )


@router.get("/frame.jpg")
async def frame_jpg(ctx: Ctx, annotate: AnnotateQ = 1) -> Response:
    """Latest processed frame as one JPEG with ``X-Frame-Id`` (privacy-filtered either way)."""
    run = _video_run(ctx)
    if not annotate:
        _require_raw_support(run)
    got = await asyncio.to_thread(_latest_frame, run, bool(annotate))
    if got is None:
        raise RuntimeApiError(503, "NO_FRAME_YET", "No processed frame is available yet; retry shortly.")
    fid, jpeg = got
    headers = {"Cache-Control": "no-cache, no-store"}
    if fid is not None:
        headers["X-Frame-Id"] = str(fid)
    return Response(content=jpeg, media_type="image/jpeg", headers=headers)


@router.get("/stream.mjpg")
async def stream(
    ctx: Ctx,
    max_frames: Annotated[int | None, Query(ge=1, le=1_000_000, description="stop after N frames (testing)")] = None,
    annotate: AnnotateQ = 1,
) -> StreamingResponse:
    run = _video_run(ctx)
    if not annotate:
        _require_raw_support(run)
    run_id = run.run_id

    async def frames() -> AsyncIterator[bytes]:
        sent = 0
        last: tuple[int | None, int] | None = None
        while True:
            current = ctx.manager.run
            if current is None or current.run_id != run_id:
                return
            got = await asyncio.to_thread(_latest_frame, current, bool(annotate)) if not annotate else _latest_frame(current, True)
            if got is not None:
                fid, jpeg = got
                key = (fid, id(jpeg))
                if key != last:
                    last = key
                    fid_header = f"X-Frame-Id: {fid}\r\n" if fid is not None else ""
                    yield (
                        f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n"
                        f"{fid_header}\r\n".encode()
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
