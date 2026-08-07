"""Logging configuration and request-context support.

Provides:
* ``setup_logging()`` — idempotent root-logger configuration. In JSON mode
  (``LOG_FORMAT=json``) each record is emitted as one parseable JSON object,
  which pairs naturally with the request-id middleware for tracing.
* ``request_id()`` — the current request's id (bound to a contextvar by the
  middleware), available to any log call in the same task.
"""
from __future__ import annotations

import contextvars
import json
import logging
import sys
from typing import Any

from app.core.config import settings

_request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default=""
)


def get_request_id() -> str:
    """Return the id of the current request ('' outside a request)."""
    return _request_id_var.get()


def set_request_id(value: str) -> contextvars.Token[str]:
    """Bind ``value`` as the current request id; returns a token to reset."""
    return _request_id_var.set(value)


def reset_request_id(token: contextvars.Token[str]) -> None:
    """Reset the request id to its previous value."""
    _request_id_var.reset(token)


class _JsonFormatter(logging.Formatter):
    """Emit each record as a single JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = get_request_id()
        if request_id:
            payload["request_id"] = request_id
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging() -> None:
    """Configure the root logger once (idempotent)."""
    if setup_logging._done:
        return
    setup_logging._done = True

    root = logging.getLogger()
    # Avoid duplicate handlers across reloads.
    for handler in list(root.handlers):
        root.removeHandler(handler)

    level = logging.DEBUG if settings.debug else logging.INFO
    root.setLevel(level)

    handler = logging.StreamHandler(sys.stdout)
    if settings.log_format.lower() == "json":
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
    root.addHandler(handler)


setup_logging._done = False  # type: ignore[attr-defined]


__all__ = ["setup_logging", "get_request_id", "set_request_id", "reset_request_id"]
