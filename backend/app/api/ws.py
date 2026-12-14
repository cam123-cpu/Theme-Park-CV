"""WebSocket /ws/stream: snapshot on connect, then snapshots (<=10 Hz) and audit events.

VIDEO mode also sends ``{"type": "vision", "data": VisionOverlay}`` (<= 15 Hz): the
structured tracks / keypoints / seats of the newest processed frame, for client-side
drawing (sync with ``GET /api/video/frame.jpg?annotate=0`` via ``frame_id``). Like
snapshots, vision messages are latest-only per client (never queued behind a slow
consumer, never counted toward the backlog limit); see ``app.runtime.stream``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.runtime.errors import RuntimeApiError

from .deps import LOOPBACK_HOSTS, get_ctx_conn
from .security import normalize_hosts, origin_allowed_for

router = APIRouter(tags=["stream"])
log = logging.getLogger(__name__)


# Slow-consumer guard: a send that cannot complete in this time closes the socket (the
# client reconnects and backfills from GET /api/runs/{id}/events).
WS_SEND_TIMEOUT_S = 5.0


def origin_allowed(websocket: WebSocket, allowed: list[str], allowed_hosts: list[str] | None = None) -> bool:
    """L3: accept the configured CORS origins, or a same-origin page of this server.

    * Same-origin means the Origin's host:port equals the Host header *and* that host name is
      loopback or listed in ``allowed_hosts`` (CTD_ALLOWED_HOSTS). The host-name check stops
      DNS rebinding (evil.example re-pointed at 127.0.0.1 is same-origin by Host alone).
    * Other loopback ports are no longer trusted: any local web app could otherwise drive the
      stream. The Vite dev server sends its own origin (http://localhost:5173), which is in
      the default CORS list (CTD_CORS_ORIGINS to change it).
    * A missing Origin is allowed: browsers always send one on WebSocket handshakes, so this
      only admits non-browser clients (CLI tools, tests), which can set any header anyway.
    """
    hosts = normalize_hosts(allowed_hosts if allowed_hosts is not None else LOOPBACK_HOSTS)
    return origin_allowed_for(websocket.headers.get("origin"), websocket.headers.get("host"), allowed, hosts)


@router.websocket("/ws/stream")
async def stream(websocket: WebSocket) -> None:
    ctx = get_ctx_conn(websocket)
    manager = ctx.manager
    if not origin_allowed(websocket, ctx.cors_origins, ctx.allowed_hosts):
        log.warning("rejected websocket from origin %r", websocket.headers.get("origin"))
        await websocket.close(code=1008)
        return
    if ctx.ws_active >= ctx.ws_max_clients:
        log.warning("rejected websocket: %d concurrent connections (limit)", ctx.ws_active)
        await websocket.close(code=1013)  # try again later
        return
    peer = str(((getattr(websocket, "scope", None) or {}).get("client") or ("unknown", 0))[0])
    if ctx.ws_per_ip.get(peer, 0) >= ctx.ws_max_per_ip:
        log.warning("rejected websocket: %d concurrent connections from one address (limit)", ctx.ws_max_per_ip)
        await websocket.close(code=1013)
        return
    # Counted before the first await so concurrent handshakes cannot overshoot.
    ctx.ws_active += 1
    ctx.ws_per_ip[peer] = ctx.ws_per_ip.get(peer, 0) + 1

    def release() -> None:
        ctx.ws_active -= 1
        left = ctx.ws_per_ip.get(peer, 1) - 1
        if left > 0:
            ctx.ws_per_ip[peer] = left
        else:
            ctx.ws_per_ip.pop(peer, None)

    try:
        await websocket.accept()
    except BaseException:
        release()
        raise
    queue = manager.hub.register()

    async def send(msg: dict[str, object]) -> None:
        await asyncio.wait_for(websocket.send_json(msg), timeout=WS_SEND_TIMEOUT_S)

    async def close_slow() -> None:
        log.info("closing slow websocket consumer (send blocked > %.1f s)", WS_SEND_TIMEOUT_S)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(websocket.close(code=1013, reason="slow consumer; reconnect"), timeout=1.0)

    try:
        try:
            snap = await manager.call(manager.current_snapshot)
            await send({"type": "snapshot", "data": snap.model_dump(mode="json")})
        except RuntimeApiError as e:
            await send({"type": "idle", "data": e.to_dict()["error"]})

        async def sender() -> None:
            while True:
                try:
                    msg = await queue.get()
                except OverflowError:
                    # Never drop events silently: close so the client reconnects and backfills.
                    await websocket.close(code=1013, reason="stream backlog overflow; reconnect")
                    return
                try:
                    await send(msg)
                except TimeoutError:
                    await close_slow()
                    return

        async def receiver() -> None:
            while True:
                text = await websocket.receive_text()
                if text == "ping":
                    await send({"type": "pong"})

        tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                exc = t.exception()
                if isinstance(exc, TimeoutError):  # a pong send blocked
                    await close_slow()
                elif exc is not None and not isinstance(exc, (WebSocketDisconnect, RuntimeError)):
                    log.info("websocket closed with %r", exc)
        finally:
            for t in tasks:
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t
    except TimeoutError:  # the initial snapshot send blocked
        await close_slow()
    except WebSocketDisconnect:
        pass
    finally:
        manager.hub.unregister(queue)
        release()
