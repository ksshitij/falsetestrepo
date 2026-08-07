"""Webhook and API security primitives.

Three responsibilities live here:

1. **Inbound webhook integrity** — validate that a GitHub webhook payload was
   genuinely signed with our shared secret via HMAC-SHA256 (``X-Hub-Signature-256``).
2. **Dashboard API auth** — issue and verify OAuth2/JWT access tokens (RS256 with
   PEM keys, or HS256 with a ``JWT_SECRET`` fallback) used by the management
   dashboard, with lightweight role-based scoping, plus opaque rotating refresh
   tokens stored (hashed) in the database.
3. **Credential handling** — bcrypt password hashing/verification.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.config import settings
from app.core.db import get_session
from app.models import User

# ── GitHub Webhook HMAC verification ───────────────────────────────────

_SIGNATURE_PREFIX = "sha256="


def compute_github_signature(payload: bytes, secret: str) -> str:
    """Return the ``sha256=<hex>`` signature GitHub would send for ``payload``."""
    digest = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return f"{_SIGNATURE_PREFIX}{digest}"


async def verify_github_signature(
    request: Request,
    x_hub_signature_256: str | None = None,
) -> bytes:
    """Strictly validate an incoming GitHub webhook against its HMAC signature.

    Reads the raw request body (signatures are computed over the exact bytes,
    so we must not re-serialize the JSON), recomputes the HMAC-SHA256 digest
    with the configured secret, and compares it in constant time.

    Returns the raw request body on success so callers can parse it without a
    second read. Raises ``HTTPException`` (401/500) on any failure.
    """
    if not settings.github_webhook_secret:
        # Fail closed: never accept webhooks when no secret is configured.
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Webhook secret is not configured on the server.",
        )

    signature = x_hub_signature_256 or request.headers.get("X-Hub-Signature-256")
    if not signature:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-Hub-Signature-256 header.",
        )

    body = await request.body()
    expected = compute_github_signature(body, settings.github_webhook_secret)

    # Constant-time comparison defeats timing side-channels.
    if not hmac.compare_digest(expected, signature):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Webhook signature verification failed.",
        )

    return body


# ── OAuth2 / JWT (RS256) dashboard authentication ──────────────────────

class Role(str, Enum):
    """RBAC roles for the management dashboard (plan.md §3)."""

    ADMIN = "admin"
    LEAD_REVIEWER = "lead_reviewer"
    DEVELOPER = "developer"


def _signing_config() -> tuple[str, str]:
    """Return ``(algorithm, key)`` for minting tokens.

    RS256 with configured PEM private key, else HS256 with ``JWT_SECRET``.
    """
    if settings.jwt_private_key:
        return "RS256", settings.jwt_private_key
    if settings.jwt_secret:
        return "HS256", settings.jwt_secret
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="JWT private key or JWT_SECRET is not configured.",
    )


def _verifying_config() -> tuple[str, str]:
    """Return ``(algorithm, key)`` for verifying tokens (mirror of signing)."""
    if settings.jwt_public_key:
        return "RS256", settings.jwt_public_key
    if settings.jwt_secret:
        return "HS256", settings.jwt_secret
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="JWT public key or JWT_SECRET is not configured.",
    )


def create_access_token(
    subject: str,
    role: Role,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    """Mint a short-lived access token for ``subject`` with ``role``."""
    algorithm, key = _signing_config()

    now = datetime.now(timezone.utc)
    claims: dict[str, Any] = {
        "sub": subject,
        "role": role.value,
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "iat": now,
        "exp": now + timedelta(seconds=settings.jwt_access_token_ttl_seconds),
        "token_type": "access",
    }
    if extra_claims:
        claims.update(extra_claims)

    return jwt.encode(claims, key, algorithm=algorithm)


def decode_access_token(token: str) -> dict[str, Any]:
    """Verify and decode an access token, returning its claims."""
    algorithm, key = _verifying_config()
    try:
        return jwt.decode(
            token,
            key,
            algorithms=[algorithm],
            audience=settings.jwt_audience,
            issuer=settings.jwt_issuer,
        )
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token has expired.",
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid access token.",
        ) from exc


# ── Password hashing (bcrypt) ──────────────────────────────────────────


def hash_password(password: str) -> str:
    """Hash a plaintext password with bcrypt (cost from settings)."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(settings.bcrypt_rounds)).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Return True when ``password`` matches the stored bcrypt hash."""
    if not password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


# ── Opaque rotating refresh tokens (hash stored in DB) ─────────────────


def generate_refresh_token() -> str:
    """Return a new cryptographically random refresh token (opaque string)."""
    return secrets.token_urlsafe(48)


def hash_refresh_token(token: str) -> str:
    """Return the SHA-256 digest used for database storage (never store raw)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


_bearer_scheme = HTTPBearer(auto_error=True)
_optional_bearer_scheme = HTTPBearer(auto_error=False)


async def get_current_principal(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer_scheme),
) -> dict[str, Any]:
    """FastAPI dependency: resolve the authenticated principal from a Bearer token."""
    return decode_access_token(credentials.credentials)


_REVIEWER_ROLES = {Role.ADMIN.value, Role.LEAD_REVIEWER.value}


async def _validate_active_user(
    session: AsyncSession,
    principal: dict[str, Any],
) -> dict[str, Any]:
    """Re-check the token's subject still exists and is active in the DB.

    JWTs are short-lived but a deactivated user keeps working tokens until they
    expire; this closes that gap on every protected request.
    """
    user = await session.get(User, int(principal["sub"]))
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account unavailable or deactivated.",
        )
    principal["user_id"] = user.id
    return principal


async def require_reviewer(
    credentials: HTTPAuthorizationCredentials | None = Depends(_optional_bearer_scheme),
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Dependency guarding reviewer-only actions (HITL approvals).

    When ``auth_enabled`` is True, a valid Bearer token with an Admin or Lead
    Reviewer role is required. In dev (``auth_enabled`` False) enforcement is
    skipped and a synthetic principal is returned — never leave it off in prod.
    """
    if not settings.auth_enabled:
        return {"sub": "dev", "role": Role.LEAD_REVIEWER.value, "auth": "disabled"}

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    principal = decode_access_token(credentials.credentials)
    if principal.get("role") not in _REVIEWER_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Reviewer role (admin or lead_reviewer) required.",
        )
    return await _validate_active_user(session, principal)


def require_roles(*allowed: Role):
    """Return a dependency enforcing that the principal holds one of ``allowed``."""

    allowed_values = {role.value for role in allowed}

    async def _guard(
        principal: dict[str, Any] = Depends(get_current_principal),
    ) -> dict[str, Any]:
        if principal.get("role") not in allowed_values:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient role for this operation.",
            )
        return principal

    return _guard


async def require_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_optional_bearer_scheme),
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Dependency for any authenticated user (used by profile/settings endpoints).

    Like ``require_reviewer``, enforcement is skipped in dev when
    ``auth_enabled`` is False and a synthetic principal is returned.
    """
    if not settings.auth_enabled:
        return {"sub": "dev", "role": Role.LEAD_REVIEWER.value, "auth": "disabled"}
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    return await _validate_active_user(session, decode_access_token(credentials.credentials))


require_admin = require_roles(Role.ADMIN)


__all__ = [
    "Role",
    "compute_github_signature",
    "verify_github_signature",
    "create_access_token",
    "decode_access_token",
    "hash_password",
    "verify_password",
    "generate_refresh_token",
    "hash_refresh_token",
    "get_current_principal",
    "require_reviewer",
    "require_user",
    "require_roles",
    "require_admin",
]
