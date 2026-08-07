"""TLS trust configuration for corporate networks.

In environments with an SSL-inspecting proxy or a private root CA (common on
corporate networks), Python's default ``certifi`` bundle does not trust the
gateway's certificate even though the OS and ``curl`` do. This module makes the
whole process trust the same authorities the operating system does, via the
``truststore`` package — the secure equivalent of what ``curl`` already does.

Call :func:`configure_tls` once at startup (and it is invoked lazily by the LLM
client so scripts/tests are covered too). It is idempotent.
"""
from __future__ import annotations

import logging
import os

from app.core.config import settings

logger = logging.getLogger(__name__)

_configured = False


def configure_tls() -> None:
    """Apply the configured TLS trust strategy to the whole process (once)."""
    global _configured
    if _configured:
        return
    _configured = True

    # An explicit CA bundle path wins — point common HTTP stacks at it.
    if settings.ssl_ca_bundle:
        os.environ.setdefault("SSL_CERT_FILE", settings.ssl_ca_bundle)
        os.environ.setdefault("REQUESTS_CA_BUNDLE", settings.ssl_ca_bundle)
        logger.info("TLS: using CA bundle at %s", settings.ssl_ca_bundle)
        return

    # Otherwise trust the OS certificate store (includes corporate root CAs).
    if settings.ssl_use_os_truststore:
        try:
            import truststore

            truststore.inject_into_ssl()
            logger.info("TLS: using the operating-system trust store (truststore).")
        except Exception:  # pragma: no cover - falls back to certifi
            logger.warning(
                "truststore unavailable; using default certifi CA bundle. "
                "If the gateway uses a private CA, set SSL_CA_BUNDLE or install truststore.",
            )


__all__ = ["configure_tls"]
