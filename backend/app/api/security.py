"""HTTP hardening middleware: security headers (M3) and per-client rate limiting (L2).

Both are pure ASGI middleware so streaming responses (MJPEG) and WebSockets pass through
untouched. The server has no authentication by design and is meant to be bound to
loopback; these layers limit what a hostile web page or a runaway client can do.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any

Scope = dict[str, Any]
Message = dict[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

# ------------------------------------------------------------------ headers (M3)
BASE_HEADERS: tuple[tuple[str, str], ...] = (
    ("x-content-type-options", "nosniff"),
    ("x-frame-options", "DENY"),
    ("referrer-policy", "no-referrer"),
    ("cross-origin-opener-policy", "same-origin"),
    ("cross-origin-resource-policy", "same-origin"),
    # The dashboard never uses browser devices (webcam capture, if enabled, is server-side OpenCV).
    ("permissions-policy", "camera=(), microphone=(), geolocation=(), usb=(), payment=()"),
)

# The built dashboard (frontend/dist): one module script, one stylesheet, same-origin fetches,
# a same-origin WebSocket, same-origin images (MJPEG stream, snapshot JPEGs). React ``style``
# props are applied through the CSSOM, which ``style-src 'self'`` does not block.
SPA_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; "
    "font-src 'self'; connect-src 'self'{ws}; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)
# report.html is a self-contained document with one inline <style> block and no scripts.
REPORT_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; img-src data: 'self'; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'"
)
# JSON / binary API responses never need to load anything.
API_CSP = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
# FastAPI's Swagger UI / ReDoc pages load their bundles from jsDelivr with an inline bootstrap.
DOCS_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; img-src 'self' data: https://fastapi.tiangolo.com "
    "https://cdn.redoc.ly; worker-src 'self' blob:; connect-src 'self'; object-src 'none'; "
    "base-uri 'none'; frame-ancestors 'none'"
)
DOCS_PATHS = ("/docs", "/redoc")
REPORT_PATH_RE = re.compile(r"^/api/runs/[^/]+/report\.html$")
# Host header values we are willing to echo into connect-src (anything else: plain 'self').
_HOST_RE = re.compile(r"^(?:[A-Za-z0-9.-]{1,253}|\[[0-9A-Fa-f:.]{2,45}\])(?::[0-9]{1,5})?$")


def spa_csp(host: str | None) -> str:
    """CSP for the dashboard. ``connect-src 'self'`` covers same-origin ws: in CSP3 browsers;
    the explicit ws:/wss: entries for the exact Host keep older engines working."""
    ws = ""
    if host and _HOST_RE.match(host):
        ws = f" ws://{host} wss://{host}"
    return SPA_CSP.format(ws=ws)


def csp_for(path: str, host: str | None) -> str:
    if REPORT_PATH_RE.match(path):
        return REPORT_CSP
    if path.startswith(DOCS_PATHS):
        return DOCS_CSP
    if path.startswith("/api/") or path == "/openapi.json":
        return API_CSP
    return spa_csp(host)


def _header(scope: Scope, name: bytes) -> str | None:
    for k, v in scope.get("headers") or ():
        if k == name:
            return v.decode("latin-1")
    return None


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        csp = csp_for(scope.get("path", ""), _header(scope, b"host"))

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                present = {k.lower() for k, _ in headers}
                for name, value in (*BASE_HEADERS, ("content-security-policy", csp)):
                    key = name.encode("latin-1")
                    if key not in present:
                        headers.append((key, value.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


# ---------------------------------------------------------------- rate limit (L2)
@dataclass(frozen=True)
class RateRule:
    name: str
    rate: float  # tokens per second
    burst: float
    match: Callable[[str, str], bool]  # (method, path) -> applies


MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
HEAVY_GET_RE = re.compile(r"^/api/runs/[^/]+/(?:export\.json|report\.html)$")


def default_rules(
    action_rate: float = 30.0, action_burst: float = 60.0, heavy_rate: float = 2.0, heavy_burst: float = 10.0
) -> list[RateRule]:
    """First matching rule wins. Generous enough for the dashboard and the e2e suite."""
    return [
        RateRule("export", heavy_rate, heavy_burst, lambda m, p: m == "GET" and bool(HEAVY_GET_RE.match(p))),
        RateRule(
            "actions", action_rate, action_burst, lambda m, p: m in MUTATING_METHODS and p.startswith("/api/")
        ),
    ]


class TokenBuckets:
    """Per-(rule, client) token buckets; thread-safe, bounded number of tracked clients."""

    def __init__(self, max_clients: int = 4096, clock: Callable[[], float] = time.monotonic) -> None:
        self._buckets: OrderedDict[tuple[str, str], tuple[float, float]] = OrderedDict()
        self._max = max_clients
        self._clock = clock
        self._lock = threading.Lock()

    def take(self, rule: RateRule, client: str) -> float:
        """Consume one token; returns 0 when allowed, else seconds until a token is available."""
        now = self._clock()
        key = (rule.name, client)
        with self._lock:
            tokens, last = self._buckets.pop(key, (rule.burst, now))
            tokens = min(rule.burst, tokens + (now - last) * rule.rate)
            wait = 0.0
            if tokens >= 1.0:
                tokens -= 1.0
            else:
                wait = (1.0 - tokens) / rule.rate
            self._buckets[key] = (tokens, now)
            while len(self._buckets) > self._max:
                self._buckets.popitem(last=False)
            return wait


class RateLimitMiddleware:
    def __init__(
        self, app: ASGIApp, rules: Iterable[RateRule] | None = None, buckets: TokenBuckets | None = None
    ) -> None:
        self.app = app
        self.rules = list(rules if rules is not None else default_rules())
        self.buckets = buckets or TokenBuckets()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            method = scope.get("method", "GET").upper()
            path = scope.get("path", "")
            for rule in self.rules:
                if rule.match(method, path):
                    client = (scope.get("client") or ("unknown", 0))[0]
                    wait = self.buckets.take(rule, str(client))
                    if wait > 0:
                        await _too_many(send, rule, wait)
                        return
                    break
        await self.app(scope, receive, send)


async def _too_many(send: Send, rule: RateRule, wait: float) -> None:
    retry = max(1, math.ceil(wait))
    body = json.dumps(
        {
            "error": {
                "code": "RATE_LIMITED",
                "message": f"Too many requests ({rule.name}); retry in {retry} s.",
                "detail": {"limit_per_s": rule.rate, "burst": rule.burst, "retry_after_s": retry},
            }
        }
    ).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 429,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"retry-after", str(retry).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
