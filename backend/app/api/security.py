"""HTTP hardening middleware: security headers (M3), Host allow-list (DNS rebinding),
cross-origin write refusal + body/content-type limits (CSRF), per-client rate limiting (L2).

All are pure ASGI middleware so streaming responses (MJPEG) and WebSockets pass through
untouched. The server has no authentication by design and is meant to be bound to
loopback; these layers limit what a hostile web page or a runaway client can do.

Stack (outermost first, see ``app.main.create_app``)::

    SecurityHeaders -> HostGuard -> CORS -> RequestGuard -> RateLimit -> CatchAll -> app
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
from urllib.parse import parse_qs, urlsplit

from fastapi import HTTPException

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
# Exact paths only: a prefix match would hand the loose docs CSP to e.g. /docsx (an SPA route).
DOCS_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc"})
REPORT_PATH_RE = re.compile(r"^/api/(?:runs/[^/]+|rides)/report\.html$")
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
    if path in DOCS_PATHS:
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
        path = scope.get("path", "")
        extra = [("content-security-policy", csp_for(path, _header(scope, b"host")))]
        if path.startswith("/api/"):  # pictures of people and live data: the browser must not keep a copy on the disk
            extra.append(("cache-control", "no-store"))

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                present = {k.lower() for k, _ in headers}
                for name, value in (*BASE_HEADERS, *extra):
                    key = name.encode("latin-1")
                    if key not in present:
                        headers.append((key, value.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


async def send_error(
    send: Send,
    status: int,
    code: str,
    message: str,
    detail: Any = None,
    headers: Iterable[tuple[bytes, bytes]] = (),
) -> None:
    """A complete JSON error response in the API's ``{"error": {...}}`` shape."""
    body = json.dumps({"error": {"code": code, "message": message, "detail": detail}}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                *headers,
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


# ------------------------------------------------------- Host allow-list (round 2, H)
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def host_name(value: str | None) -> str | None:
    """Host header -> lower-case host name (no port, no IPv6 brackets); None if malformed."""
    if not value:
        return None
    v = value.strip().lower()
    if not _HOST_RE.match(v):
        return None
    if v.startswith("["):
        return v[1 : v.index("]")]
    return v.split(":", 1)[0]


def normalize_hosts(hosts: Iterable[str]) -> frozenset[str]:
    return frozenset(h.strip().lower().strip("[]") for h in hosts if h and h.strip())


def host_allowed(value: str | None, allowed: frozenset[str]) -> bool:
    name = host_name(value)
    return name is not None and name in allowed


class HostGuardMiddleware:
    """DNS-rebinding guard for HTTP *and* WebSocket: the Host header must name this machine.

    A page on evil.example whose DNS is re-pointed at 127.0.0.1 is "same-origin" with the API
    as far as the browser knows, but its requests still carry ``Host: evil.example:<port>``.
    Allowed: localhost, 127.0.0.1 and [::1] on any port, plus ``CTD_ALLOWED_HOSTS``.
    """

    def __init__(self, app: ASGIApp, allowed_hosts: Iterable[str] = LOOPBACK_HOSTS) -> None:
        self.app = app
        self.allowed = normalize_hosts(allowed_hosts)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope["type"]
        if kind in ("http", "websocket"):
            host = _header(scope, b"host")
            if not host_allowed(host, self.allowed):
                if kind == "websocket":
                    await send({"type": "websocket.close", "code": 1008})  # handshake refused (403)
                    return
                await send_error(
                    send,
                    421,
                    "HOST_NOT_ALLOWED",
                    "This server only answers requests addressed to localhost; add other host names "
                    "to CTD_ALLOWED_HOSTS.",
                )
                return
        await self.app(scope, receive, send)


# ------------------------------------------------ cross-origin writes / body limits (CSRF)
MAX_JSON_BODY_BYTES = 64 * 1024
# Routes that stream their own (larger, separately limited) body.
STREAMED_BODY_PATHS = frozenset({"/api/video/upload"})


def origin_allowed_for(
    origin: str | None, host: str | None, cors_origins: Iterable[str], allowed_hosts: frozenset[str]
) -> bool:
    """Shared by the HTTP guard and the WebSocket handshake (L3).

    * A configured CORS origin (``CTD_CORS_ORIGINS``; default the Vite dev server) is allowed.
    * Same-origin: the Origin's host:port equals the Host header *and* that host name is
      allowed (loopback or ``CTD_ALLOWED_HOSTS``) - Host alone would admit DNS rebinding.
    * A missing Origin is allowed: browsers send one on every cross-origin request (and on
      WebSocket handshakes and POSTs), so only non-browser clients omit it.
    """
    if origin is None:
        return True
    cors = list(cors_origins)
    if origin in cors or "*" in cors:
        return True
    parsed = urlsplit(origin)
    if not host or parsed.scheme not in ("http", "https"):
        return False
    if parsed.netloc.lower() != host.lower():
        return False
    return (parsed.hostname or "").lower() in allowed_hosts


class _BodyTooLarge(HTTPException):
    """Raised from ``receive`` when a body without (or lying about) Content-Length overflows.
    An HTTPException so FastAPI's body reader re-raises it to the error handlers."""

    def __init__(self, limit: int) -> None:
        super().__init__(413, f"Request body exceeds {limit} bytes.")


def _is_json(content_type: str | None) -> bool:
    if not content_type:
        return False
    media = content_type.split(";", 1)[0].strip().lower()
    return media == "application/json" or (media.startswith("application/") and media.endswith("+json"))


class RequestGuardMiddleware:
    """Refuses cross-site writes (CSRF), oversized bodies and non-JSON JSON bodies.

    * POST/PUT/PATCH/DELETE whose ``Origin`` is present and neither same-origin nor a
      configured CORS origin, or whose ``Sec-Fetch-Site`` is ``cross-site`` -> 403. HTML forms
      and ``fetch(..., {mode: "no-cors"})`` can send "simple" requests (urlencoded, multipart,
      text/plain) without a CORS preflight; the side effect would happen even though the page
      cannot read the answer.
    * Request bodies are capped at ``max_body`` bytes (413), except routes in
      ``STREAMED_BODY_PATHS`` that stream with their own limit.
    * A body on any other ``/api/`` write must be ``application/json`` (415).

    Sits *outside* the rate limiter, so refused cross-site requests do not spend the
    dashboard's tokens.
    """

    def __init__(
        self,
        app: ASGIApp,
        cors_origins: Iterable[str] = (),
        allowed_hosts: Iterable[str] = LOOPBACK_HOSTS,
        max_body: int = MAX_JSON_BODY_BYTES,
    ) -> None:
        self.app = app
        self.cors_origins = list(cors_origins)
        self.allowed_hosts = normalize_hosts(allowed_hosts)
        self.max_body = max_body

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "GET").upper()
        path = scope.get("path", "")
        if method in MUTATING_METHODS:
            origin = _header(scope, b"origin")
            fetch_site = (_header(scope, b"sec-fetch-site") or "").strip().lower()
            if not origin_allowed_for(origin, _header(scope, b"host"), self.cors_origins, self.allowed_hosts) or (
                origin is None and fetch_site == "cross-site"
            ):
                await send_error(
                    send,
                    403,
                    "CROSS_ORIGIN_REFUSED",
                    "Cross-origin write refused: use the dashboard served by this server "
                    "(or add the origin to CTD_CORS_ORIGINS).",
                    {"origin": (origin or "")[:200] or None},
                )
                return
        if path in STREAMED_BODY_PATHS:
            await self.app(scope, receive, send)
            return
        length_raw = _header(scope, b"content-length")
        chunked = _header(scope, b"transfer-encoding") is not None
        length = 0
        if length_raw is not None:
            try:
                length = int(length_raw)
            except ValueError:
                await send_error(send, 400, "BAD_CONTENT_LENGTH", "Content-Length must be an integer.")
                return
            if length > self.max_body:
                await send_error(
                    send,
                    413,
                    "REQUEST_TOO_LARGE",
                    f"Request body exceeds {self.max_body} bytes.",
                    {"max_bytes": self.max_body},
                )
                return
        if (
            method in MUTATING_METHODS
            and path.startswith("/api/")
            and (length > 0 or chunked)
            and not _is_json(_header(scope, b"content-type"))
        ):
            await send_error(
                send, 415, "JSON_REQUIRED", "Send the request body as application/json.", None
            )
            return
        limit = self.max_body
        seen = 0

        async def limited_receive() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise _BodyTooLarge(limit)
            return message

        await self.app(scope, limited_receive, send)


# ---------------------------------------------------------------- rate limit (L2)
@dataclass(frozen=True)
class RateRule:
    name: str
    rate: float  # tokens per second
    burst: float
    match: Callable[[str, str], bool]  # (method, path) -> applies
    query: Callable[[str], bool] | None = None  # optional extra test on the raw query string


MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
HEAVY_GET_RE = re.compile(r"^/api/runs/[^/]+/(?:export\.json|report\.html)$|^/api/rides(?:\.csv|/report\.html)$")
VERIFY_GET_RE = re.compile(r"^/api/runs/[^/]+/verify$")
INTEGRITY_PATH = "/api/audit/integrity"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on", "t", "y"})


def _deep_query(query: str) -> bool:
    """``deep=true`` (any spelling FastAPI's bool parsing accepts) in a query string."""
    values = parse_qs(query, keep_blank_values=True).get("deep", [])
    return any(v.strip().lower() in _TRUE_VALUES for v in values)


def default_rules(
    action_rate: float = 30.0,
    action_burst: float = 60.0,
    heavy_rate: float = 2.0,
    heavy_burst: float = 10.0,
    deep_rate: float = 0.1,
    deep_burst: float = 3.0,
) -> list[RateRule]:
    """First matching rule wins. Generous enough for the dashboard (verify every 10 s) and e2e.

    ``integrity_deep`` (every stored run re-verified) is about one per 10 s per client;
    single-run ``verify`` and the shallow integrity check share the export budget's rate.
    """
    return [
        RateRule(
            "integrity_deep", deep_rate, deep_burst, lambda m, p: m == "GET" and p == INTEGRITY_PATH, _deep_query
        ),
        RateRule("export", heavy_rate, heavy_burst, lambda m, p: m == "GET" and bool(HEAVY_GET_RE.match(p))),
        RateRule(
            "verify",
            heavy_rate,
            heavy_burst,
            lambda m, p: m == "GET" and (p == INTEGRITY_PATH or bool(VERIFY_GET_RE.match(p))),
        ),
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


# Any of these means a proxy (or a client pretending to be one) is involved.
FORWARDING_HEADERS = (b"x-forwarded-for", b"forwarded", b"x-real-ip")


def client_key(scope: Scope) -> str:
    """Bucket key: the TCP peer. Run uvicorn with ``--no-proxy-headers`` (the scripts do) so
    ``scope["client"]`` is the raw peer; if forwarding headers are present anyway, every such
    request shares one bucket, so rotating a spoofed X-Forwarded-For cannot mint fresh buckets
    (and cannot drain the bucket of the dashboard, which never sends them)."""
    peer = str((scope.get("client") or ("unknown", 0))[0])
    if any(k in FORWARDING_HEADERS for k, _ in scope.get("headers") or ()):
        return "forwarded"
    return peer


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
            query: str | None = None
            for rule in self.rules:
                if not rule.match(method, path):
                    continue
                if rule.query is not None:
                    if query is None:
                        query = (scope.get("query_string") or b"").decode("latin-1")
                    if not rule.query(query):
                        continue
                wait = self.buckets.take(rule, client_key(scope))
                if wait > 0:
                    await _too_many(send, rule, wait)
                    return
                break
        await self.app(scope, receive, send)


async def _too_many(send: Send, rule: RateRule, wait: float) -> None:
    retry = max(1, math.ceil(wait))
    await send_error(
        send,
        429,
        "RATE_LIMITED",
        f"Too many requests ({rule.name}); retry in {retry} s.",
        {"limit_per_s": rule.rate, "burst": rule.burst, "retry_after_s": retry},
        [(b"retry-after", str(retry).encode())],
    )
