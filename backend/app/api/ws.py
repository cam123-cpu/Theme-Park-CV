"""WebSocket /ws/stream: snapshot on connect, then snapshots (<=10 Hz) and audit events."""

from __future__ import annotations

import asyncio
import contextlib
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.runtime.errors import RuntimeApiError

from .deps import get_ctx_conn

router = APIRouter(tags=["stream"])
log = logging.getLogger(__name__)


@router.websocket("/ws/stream")
async def stream(websocket: WebSocket) -> None:
    ctx = get_ctx_conn(websocket)
    manager = ctx.manager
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
                msg = await queue.get()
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
