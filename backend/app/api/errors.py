"""Structured error responses: {"error": {"code", "message", "detail"}}."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.runtime.errors import RuntimeApiError

log = logging.getLogger(__name__)

ApiError = RuntimeApiError


def error_body(code: str, message: str, detail: Any = None) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "detail": jsonable_encoder(detail)}}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RuntimeApiError)
    async def _runtime_error(_: Request, exc: RuntimeApiError) -> JSONResponse:
        return JSONResponse(error_body(exc.code, exc.message, exc.detail), status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()
        ]
        return JSONResponse(
            error_body("VALIDATION_ERROR", "Request validation failed", errors), status_code=422
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED", 413: "REQUEST_TOO_LARGE"}.get(
            exc.status_code, f"HTTP_{exc.status_code}"
        )
        return JSONResponse(error_body(code, str(exc.detail)), status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error")
        return JSONResponse(
            error_body("INTERNAL_ERROR", "Internal server error", type(exc).__name__), status_code=500
        )


class CatchAllMiddleware:
    """Innermost middleware: turns an unhandled exception into the structured 500 *inside* the
    middleware stack, so the response still gets security headers and CORS headers.

    Starlette's own catch-all (``ServerErrorMiddleware``) sits outside every user middleware,
    so its 500 would bypass them. The exception is re-raised after the response is sent so
    Starlette still logs it (via the ``Exception`` handler) and test clients still see it.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception as exc:
            if not started:
                response = JSONResponse(
                    error_body("INTERNAL_ERROR", "Internal server error", type(exc).__name__), status_code=500
                )
                await response(scope, receive, send)
            raise
