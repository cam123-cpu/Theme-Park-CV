"""Runtime errors carrying an HTTP-friendly status and a structured payload."""

from __future__ import annotations

from typing import Any


class RuntimeApiError(Exception):
    def __init__(self, status: int, code: str, message: str, detail: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.detail = detail

    def to_dict(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message, "detail": self.detail}}


class ModuleUnavailable(RuntimeApiError):
    """A concrete module (simulator, vision, domain) could not be imported/constructed."""

    def __init__(self, code: str, message: str, detail: Any = None) -> None:
        super().__init__(503, code, message, detail)


def no_active_run() -> RuntimeApiError:
    return RuntimeApiError(404, "NO_ACTIVE_RUN", "No run is active. Start one with POST /api/runs.")
