"""GitHub App authentication (plan.md §7 Phase 4).

A GitHub App does not use a static token. Instead it:

1. signs a short-lived **App JWT** (RS256) with the app's private key, then
2. exchanges it for an **installation access token** (valid ~1 hour) scoped to
   the repositories the app is installed on.

This module implements that flow with token caching + refresh. When App
credentials are not configured it falls back to a pre-issued token (e.g. the
GitHub Actions ``GITHUB_TOKEN``), so the same client works in CI and as a
long-running service.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import httpx
import jwt

from app.core.config import settings
from app.core.tls import configure_tls

logger = logging.getLogger(__name__)

# Refresh the installation token this many seconds before it actually expires.
_EXPIRY_SKEW_SECONDS = 60
# GitHub caps the App JWT lifetime at 10 minutes; stay comfortably under it.
_APP_JWT_TTL_SECONDS = 540


def _load_private_key() -> str:
    """Return the App private key PEM from inline config or a file path."""
    if settings.github_app_private_key:
        # Support \n-escaped single-line env values.
        return settings.github_app_private_key.replace("\\n", "\n")
    if settings.github_app_private_key_path:
        return Path(settings.github_app_private_key_path).read_text(encoding="utf-8")
    raise RuntimeError("No GitHub App private key configured.")


class GitHubAppAuth:
    """Mints and caches installation access tokens for a GitHub App."""

    def __init__(
        self,
        app_id: str | None = None,
        installation_id: str | None = None,
        api_base_url: str | None = None,
    ) -> None:
        self._app_id = app_id or settings.github_app_id
        self._installation_id = installation_id or settings.github_app_installation_id
        self._api_base_url = (api_base_url or settings.github_api_base_url).rstrip("/")
        self._token: str | None = None
        self._token_expiry: float = 0.0

    @property
    def is_configured(self) -> bool:
        """True when enough App credentials are present to mint tokens."""
        has_key = bool(settings.github_app_private_key or settings.github_app_private_key_path)
        return bool(self._app_id and self._installation_id and has_key)

    def _build_app_jwt(self) -> str:
        """Create the short-lived RS256 App JWT used to request tokens."""
        now = int(time.time())
        payload = {
            "iat": now - 60,          # allow for minor clock drift
            "exp": now + _APP_JWT_TTL_SECONDS,
            "iss": self._app_id,      # the GitHub App's numeric id
        }
        return jwt.encode(payload, _load_private_key(), algorithm="RS256")

    async def get_installation_token(self, force_refresh: bool = False) -> str:
        """Return a valid installation token, refreshing it when near expiry."""
        now = time.time()
        if not force_refresh and self._token and now < self._token_expiry - _EXPIRY_SKEW_SECONDS:
            return self._token

        configure_tls()
        app_jwt = self._build_app_jwt()
        url = f"{self._api_base_url}/app/installations/{self._installation_id}/access_tokens"
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                url,
                headers={
                    "Authorization": f"Bearer {app_jwt}",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                },
            )
        resp.raise_for_status()
        data = resp.json()

        self._token = data["token"]
        # e.g. "2024-01-01T00:00:00Z" -> epoch seconds
        self._token_expiry = _parse_iso8601(data["expires_at"])
        logger.info("Minted GitHub App installation token (expires %s).", data["expires_at"])
        return self._token


def _parse_iso8601(value: str) -> float:
    """Parse an ISO-8601 UTC timestamp (``...Z``) to epoch seconds."""
    from datetime import datetime, timezone

    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


__all__ = ["GitHubAppAuth"]
