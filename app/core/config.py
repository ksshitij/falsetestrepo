"""Centralized application configuration.

All secrets and environment-specific values are loaded through a single
Pydantic ``BaseSettings`` object. Import the module-level ``settings`` singleton
anywhere in the app rather than reading ``os.environ`` directly.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve .env next to the app package so settings load regardless of the
# process working directory (uvicorn may be launched from the repo root).
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    """Strongly-typed application settings sourced from the environment / .env."""

    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ────────────────────────────────────────────────────
    app_name: str = "AI Multi-Agent Code Review System"
    environment: str = Field(default="development")
    debug: bool = Field(default=False)
    api_v1_prefix: str = "/api/v1"

    # CORS origins allowed to call the API (the Next.js dashboard dev server).
    # Comma-separated in the env, e.g. "http://localhost:3000,https://ui.example".
    cors_origins: str = Field(default="http://localhost:3000")

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    # ── LLM Gateway (OpenAI-compatible proxy) ──────────────────────────
    # A single gateway fronts every model in the catalog. Individual model
    # ids are selected per-agent (see the LLM_MODEL_* fields below).
    # NB: the gateway serves the OpenAI-compatible API under /v1 — the SDK
    # appends /chat/completions, so this base MUST include the /v1 suffix.
    llm_base_url: str = Field(default="https://genailab.tcs.in/v1")
    llm_api_key: str = Field(default="")
    llm_request_timeout: float = Field(default=90.0)
    # Resilience: retry transient gateway failures with exponential backoff.
    llm_max_retries: int = Field(default=3)
    llm_retry_base_delay: float = Field(default=0.8)

    # ── TLS trust (corporate networks / SSL inspection) ────────────────
    # Prefer the OS trust store so private/corporate root CAs are honored
    # (mirrors curl). Set ssl_ca_bundle to pin a specific PEM instead.
    ssl_use_os_truststore: bool = Field(default=True)
    ssl_ca_bundle: str = Field(default="")
    llm_verify_ssl: bool = Field(default=True)

    # ── Model assignments (from plan.md §1) ────────────────────────────
    model_triage: str = Field(default="azure/genailab-maas-gpt-4o-mini")
    model_code_reviewer: str = Field(default="genailab-maas-gpt-5.3-codex")
    model_security: str = Field(default="azure_ai/genailab-maas-DeepSeek-R1")
    model_summarizer: str = Field(default="gemini-2.5-pro")
    model_embedding: str = Field(default="azure/genailab-maas-text-embedding-3-large")
    embedding_dimensions: int = Field(default=3072)

    # ── GitHub webhook & App integration ───────────────────────────────
    github_webhook_secret: str = Field(default="")
    github_api_base_url: str = Field(default="https://api.github.com")
    github_app_id: str = Field(default="")
    # PEM contents (or a path via GITHUB_APP_PRIVATE_KEY_PATH) used to mint the
    # App JWT that is exchanged for short-lived installation access tokens.
    github_app_private_key: str = Field(default="")
    github_app_private_key_path: str = Field(default="")
    github_app_installation_id: str = Field(default="")
    # Fallback for local/dev or GitHub Actions: a pre-issued token (e.g. the
    # workflow's GITHUB_TOKEN). Used when App credentials are not configured.
    github_app_installation_token: str = Field(default="")

    # ── Human-in-the-Loop (HITL) approval checkpoint ───────────────────
    hitl_enabled: bool = Field(default=True)
    # Seconds a flagged review waits for a lead's decision before it is held
    # (findings withheld from GitHub). 0 disables the timeout (wait forever).
    hitl_timeout_seconds: int = Field(default=900)

    # ── Auth (OAuth2 / JWT RS256 or HS256) ─────────────────────────────
    # Fail closed by default: when True, reviewer/user endpoints require a
    # valid JWT. Flip to False only for throwaway local demos that use the
    # unauthenticated static dashboard / SSE stream.
    auth_enabled: bool = Field(default=True)
    jwt_algorithm: str = Field(default="RS256")
    jwt_public_key: str = Field(default="")
    jwt_private_key: str = Field(default="")
    # HS256 fallback: when no RSA keys are configured, tokens are signed with
    # JWT_SECRET. Set a long random value for production.
    jwt_secret: str = Field(default="")
    jwt_issuer: str = Field(default="ai-code-review")
    jwt_audience: str = Field(default="ai-code-review-dashboard")
    jwt_access_token_ttl_seconds: int = Field(default=3600)
    refresh_token_ttl_seconds: int = Field(default=60 * 60 * 24 * 7)
    registration_enabled: bool = Field(default=True)
    password_min_length: int = Field(default=8)
    bcrypt_rounds: int = Field(default=12)

    # ── Persistence (users, review runs, findings) ──────────────────────
    database_url: str = Field(default="sqlite+aiosqlite:///./.data/app.db")
    db_echo: bool = Field(default=False)

    # ── Offline / mock LLM ──────────────────────────────────────────────
    # Deterministic, rule-based LLM stand-in. Lets the full pipeline, SSE
    # dashboard and demo run with no API key. Never used in production.
    mock_llm: bool = Field(default=False)
    mock_llm_max_findings: int = Field(default=6)

    # ── Rate limiting (per-IP sliding window) ───────────────────────────
    rate_limit_enabled: bool = Field(default=True)
    rate_limit_global: int = Field(default=200)  # requests / minute / IP
    rate_limit_auth: int = Field(default=10)     # auth requests / minute / IP

    # ── Cost guardrail ──────────────────────────────────────────────────
    # Advisory per-PR budget. Exceeding it is recorded (never blocks a review).
    pr_cost_budget_usd: float = Field(default=1.0)

    # ── Logging ─────────────────────────────────────────────────────────
    log_format: str = Field(default="text")  # "text" | "json"

    # ── Langfuse observability ─────────────────────────────────────────
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(default="https://cloud.langfuse.com")
    langfuse_enabled: bool = Field(default=True)

    # ── ChromaDB vector store ──────────────────────────────────────────
    chroma_persist_dir: str = Field(default="./.chroma")
    chroma_collection: str = Field(default="repo_knowledge")
    chroma_host: str = Field(default="")
    chroma_port: int = Field(default=8000)

    # ── RAG retrieval ──────────────────────────────────────────────────
    rag_enabled: bool = Field(default=True)
    rag_top_k: int = Field(default=5)
    # Auto-seed a starter set of coding guidelines when the collection is empty.
    rag_seed_defaults: bool = Field(default=True)


@lru_cache
def get_settings() -> Settings:
    """Return a cached ``Settings`` instance (evaluated once per process)."""
    return Settings()


# Convenience singleton for direct imports: ``from app.core.config import settings``
settings: Settings = get_settings()
