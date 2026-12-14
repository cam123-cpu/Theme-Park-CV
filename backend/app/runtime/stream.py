"""In-process fan-out of snapshots and audit events to WebSocket clients.

Audit events are never dropped: each client has an unbounded-in-practice FIFO of
events. Snapshots and VIDEO-mode ``vision`` overlays are coalesced ("drop-latest"): a
client only ever has the newest message of each of those types pending, they never
count toward the backlog limit, and a slow client therefore never queues them up.
If a client falls hopelessly behind (``max_backlog`` events queued) it is marked
``overflowed`` and the WebSocket handler closes it, so the client reconnects and
backfills from ``GET /api/runs/{id}/events`` instead of silently missing events.
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Any

#: Message types where only the newest pending message matters (latest-only, never queued).
COALESCED_TYPES = frozenset({"snapshot", "vision"})


class StreamClient:
    def __init__(self, max_backlog: int) -> None:
        self._items: deque[dict[str, Any]] = deque()
        self._pending: set[str] = set()  # coalesced types currently queued
        self._event = asyncio.Event()
        self._max_backlog = max_backlog
        self.overflowed = False

    def qsize(self) -> int:
        return len(self._items)

    def put(self, message: dict[str, Any]) -> None:
        if self.overflowed:
            return
        mtype = message.get("type")
        if mtype in COALESCED_TYPES:
            if mtype in self._pending:
                # Coalesce: drop the stale pending message of this type, keep ordering relative to events.
                for i in range(len(self._items) - 1, -1, -1):
                    if self._items[i].get("type") == mtype:
                        del self._items[i]
                        break
            self._pending.add(mtype)  # type: ignore[arg-type]
        elif self._backlog() >= self._max_backlog:
            self.overflowed = True
            self._items.clear()
            self._pending.clear()
        if not self.overflowed:
            self._items.append(message)
        self._event.set()

    def _backlog(self) -> int:
        """Queued messages that count toward the overflow limit (coalesced types do not)."""
        return len(self._items) - len(self._pending)

    def _popped(self, msg: dict[str, Any]) -> dict[str, Any]:
        self._pending.discard(msg.get("type"))  # type: ignore[arg-type]
        return msg

    async def get(self) -> dict[str, Any]:
        """Next message; raises ``OverflowError`` once the client has overflowed."""
        while True:
            if self.overflowed:
                raise OverflowError("stream client fell too far behind")
            if self._items:
                return self._popped(self._items.popleft())
            self._event.clear()
            await self._event.wait()

    def get_nowait(self) -> dict[str, Any]:
        if not self._items:
            raise asyncio.QueueEmpty
        return self._popped(self._items.popleft())


class StreamHub:
    def __init__(self, max_backlog: int = 20000) -> None:
        self._max_backlog = max_backlog
        self._clients: set[StreamClient] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def register(self) -> StreamClient:
        client = StreamClient(self._max_backlog)
        self._loop = asyncio.get_running_loop()
        self._clients.add(client)
        return client

    def unregister(self, client: StreamClient) -> None:
        self._clients.discard(client)

    def publish(self, message: dict[str, Any]) -> None:
        """Non-blocking and thread-safe. Events are kept in order; snapshots and vision
        overlays are coalesced (newest only)."""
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
        for client in list(self._clients):
            client.put(message)
