"""ASGI middleware: request ids, structured access logs, security headers.

* ``RequestContextMiddleware`` — assigns an ``X-Request-ID`` (echoed back to the
  client and bound for logging), measures duration, and emits a structured
  access log line per request.
* ``SecurityHeadersMiddleware`` — applies conservative security headers. CSP is
  intentionally permissive enough to allow the single-file static dashboard's
  inline scripts/styles while still blocking external injection.
"""
from __future__ import annotations

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from app.core.logging import get_request_id, reset_request_id, set_request_id

logger = logging.getLogger("app.access")

_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "connect-src 'self' http://localhost:*; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    ),
}


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Request-id + access logging middleware."""

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        token = set_request_id(request_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            reset_request_id(token)

        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s -> %d (%.1fms) rid=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )
        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Append conservative security headers to every response."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        for key, value in _SECURITY_HEADERS.items():
            response.headers.setdefault(key, value)
        return response


__all__ = [
    "RequestContextMiddleware",
    "SecurityHeadersMiddleware",
    "_SECURITY_HEADERS",
]
