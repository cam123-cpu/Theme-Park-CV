"""WebSocket /ws/stream: snapshot on connect, then snapshots (<=10 Hz) and audit events."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from urllib.parse import urlsplit

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.runtime.errors import RuntimeApiError

from .deps import get_ctx_conn

router = APIRouter(tags=["stream"])
log = logging.getLogger(__name__)


def origin_allowed(websocket: WebSocket, allowed: list[str]) -> bool:
    """L3: browsers always send Origin; accept configured CORS origins or the same host.

    A missing Origin (non-browser clients, tests) is allowed: the server has no auth and is
    meant to be bound to localhost; the check only stops other web pages from connecting.
    """
    origin = websocket.headers.get("origin")
    if origin is None:
        return True
    if origin in allowed or "*" in allowed:
        return True
    host = websocket.headers.get("host")
    parsed = urlsplit(origin)
    if not host or parsed.scheme not in ("http", "https"):
        return False
    if parsed.netloc == host:
        return True
    # Local dev: a loopback page (e.g. Vite on any port, which proxies without rewriting
    # Origin) may connect to a loopback-bound server. Remote origins are still refused.
    server_host = urlsplit(f"//{host}").hostname
    return parsed.hostname in _LOOPBACK and server_host in _LOOPBACK


_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


@router.websocket("/ws/stream")
async def stream(websocket: WebSocket) -> None:
    ctx = get_ctx_conn(websocket)
    manager = ctx.manager
    if not origin_allowed(websocket, ctx.cors_origins):
        log.warning("rejected websocket from origin %r", websocket.headers.get("origin"))
        await websocket.close(code=1008)
        return
    await websocket.accept()
    queue = manager.hub.register()
    try:
        try:
            snap = await manager.call(manager.current_snapshot)
            await websocket.send_json({"type": "snapshot", "data": snap.model_dump(mode="json")})
        except RuntimeApiError as e:
            await websocket.send_json({"type": "idle", "data": e.to_dict()["error"]})

        async def sender() -> None:
            while True:
                try:
                    msg = await queue.get()
                except OverflowError:
                    # Never drop events silently: close so the client reconnects and backfills.
                    await websocket.close(code=1013, reason="stream backlog overflow; reconnect")
                    return
                await websocket.send_json(msg)

        async def receiver() -> None:
            while True:
                text = await websocket.receive_text()
                if text == "ping":
                    await websocket.send_json({"type": "pong"})

        tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                exc = t.exception()
                if exc is not None and not isinstance(exc, (WebSocketDisconnect, RuntimeError)):
                    log.info("websocket closed with %r", exc)
        finally:
            for t in tasks:
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t
    except WebSocketDisconnect:
        pass
    finally:
        manager.hub.unregister(queue)
