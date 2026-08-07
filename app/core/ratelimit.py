"""Per-IP sliding-window rate limiting.

A lightweight, dependency-free ASGI middleware. Auth endpoints get a stricter
bucket than the rest of the API. In-memory only (per-process) — for a
horizontally scaled deployment swap in a Redis-backed limiter with the same
``allow`` interface.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

_AUTH_PREFIXES = ("/api/v1/auth",)

# Buckets are keyed per (ip, kind) → deque of request timestamps.
_BUCKETS: defaultdict[tuple[str, str], deque[float]] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    # Honour a trusted reverse-proxy header when configured.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


class SlidingWindowLimiter:
    """Sliding-window rate limiter over deques of timestamps."""

    def __init__(self, limit: int, window_seconds: int = 60) -> None:
        self._limit = limit
        self._window = window_seconds

    def allow(self, key: str) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)`` for ``key``."""
        now = time.time()
        bucket = _BUCKETS[key]
        while bucket and bucket[0] <= now - self._window:
            bucket.popleft()
        if len(bucket) >= self._limit:
            retry_after = max(1, int(self._window - (now - bucket[0])) + 1)
            return False, retry_after
        bucket.append(now)
        return True, 0


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Enforce per-IP limits; global buckets for the API, strict for auth."""

    def __init__(self, app, *, global_limit: int, auth_limit: int, window: int = 60, enabled: bool = True) -> None:
        super().__init__(app)
        self._enabled = enabled
        self._global = SlidingWindowLimiter(global_limit, window)
        self._auth = SlidingWindowLimiter(auth_limit, window)

    async def dispatch(self, request: Request, call_next):
        if not self._enabled:
            return await call_next(request)

        ip = _client_ip(request)
        path = request.url.path
        is_auth = path.startswith(_AUTH_PREFIXES)
        limiter = self._auth if is_auth else self._global
        allowed, retry_after = limiter.allow((ip, "auth" if is_auth else "api"))

        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please retry shortly."},
                headers={"Retry-After": str(retry_after)},
            )
        return await call_next(request)


__all__ = ["RateLimitMiddleware", "SlidingWindowLimiter"]
