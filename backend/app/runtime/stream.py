"""In-process fan-out of snapshots and audit events to WebSocket clients."""

from __future__ import annotations

import asyncio
from typing import Any


class StreamHub:
    def __init__(self, maxsize: int = 64) -> None:
        self._maxsize = maxsize
        self._clients: set[asyncio.Queue[dict[str, Any]]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def register(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._maxsize)
        self._loop = asyncio.get_running_loop()
        self._clients.add(q)
        return q

    def unregister(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._clients.discard(q)

    def publish(self, message: dict[str, Any]) -> None:
        """Non-blocking and thread-safe; a slow client loses its oldest queued message."""
        if not self._clients:
            return
        loop = self._loop
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if loop is not None and running is not loop and not loop.is_closed():
            loop.call_soon_threadsafe(self._deliver, message)
            return
        self._deliver(message)

    def _deliver(self, message: dict[str, Any]) -> None:
        for q in list(self._clients):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(message)
            except asyncio.QueueFull:
                pass
