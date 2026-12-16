import ipaddress
import re
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_LOCAL_AUTH_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_COOKIE_NAME_PATTERN = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$", re.ASCII)
_HOSTNAME_PATTERN = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$",
    re.ASCII,
)


def _is_valid_hostname(hostname: str) -> bool:
    if not hostname or len(hostname) > 253:
        return False
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return bool(_HOSTNAME_PATTERN.fullmatch(hostname))


def _validate_http_url(
    value: str,
    field_name: str,
    *,
    require_https: bool = False,
    require_path: bool = False,
    forbid_path: bool = False,
    forbid_query: bool = True,
) -> tuple[str, str, str]:
    """Validate an HTTP(S) URL and return (scheme, netloc, hostname) without exposing secrets."""
    cleaned = value.strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError(f"{field_name} must be a valid URL.")

    try:
        parsed = urlsplit(cleaned)
        port = parsed.port  # Validates numeric port syntax and range when present.
    except ValueError as error:
        raise ValueError(f"{field_name} must be a valid URL.") from error

    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"{field_name} must specify a valid port.")

    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{field_name} must not contain embedded credentials.")

    if parsed.netloc.endswith(":"):
        raise ValueError(f"{field_name} must specify a valid port.")

    scheme = parsed.scheme.lower()
    allowed_schemes = ("https",) if require_https else ("http", "https")
    if scheme not in allowed_schemes:
        expected = "https://" if require_https else "http:// or https://"
        raise ValueError(f"{field_name} must use {expected}.")

    hostname = (parsed.hostname or "").lower()
    if not parsed.netloc or not _is_valid_hostname(hostname):
        raise ValueError(f"{field_name} must include a valid hostname.")

    if parsed.fragment:
        raise ValueError(f"{field_name} must not contain a URL fragment.")
    if forbid_query and parsed.query:
        raise ValueError(f"{field_name} must not contain query parameters.")
    if forbid_path and parsed.path not in ("", "/"):
        raise ValueError(f"{field_name} must not include a URL path.")
    if require_path and (not parsed.path or parsed.path == "/"):
        raise ValueError(f"{field_name} must include a callback path (for example /auth/callback).")

    return scheme, parsed.netloc.lower(), hostname


def _validate_postgres_url(value: str) -> None:
    """Validate that DATABASE_URL is a syntactically valid PostgreSQL URL without exposing credentials."""
    cleaned = value.strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("DATABASE_URL must be a valid PostgreSQL connection URL.")

    try:
        parsed = urlsplit(cleaned)
        port = parsed.port
    except ValueError:
        raise ValueError("DATABASE_URL must be a valid PostgreSQL connection URL.") from None

    if port is not None and not (1 <= port <= 65535):
        raise ValueError("DATABASE_URL must specify a valid port.")

    if parsed.scheme.lower() not in {"postgres", "postgresql"}:
        raise ValueError("DATABASE_URL must use the postgres:// or postgresql:// scheme.")

    hostport = parsed.netloc.rsplit("@", 1)[-1]
    if not hostport or hostport.endswith(":"):
        raise ValueError("DATABASE_URL must specify a valid host and port.")

    hostname = (parsed.hostname or "").lower()
    if not _is_valid_hostname(hostname):
        raise ValueError("DATABASE_URL must include a valid hostname.")

    if not parsed.path.startswith("/"):
        raise ValueError("DATABASE_URL must specify a valid database name.")

    db_name = parsed.path.removeprefix("/")
    if not db_name or "/" in db_name:
        raise ValueError("DATABASE_URL must specify a valid database name.")

    if parsed.fragment:
        raise ValueError("DATABASE_URL must not contain a URL fragment.")


class Settings(BaseSettings):
    """Application settings, read from the environment or the `.env` file.

    The two API keys have no default, so the app fails at startup when either is
    missing instead of failing on the first request.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: SecretStr
    pinecone_api_key: SecretStr

    chat_model: str = "openai:gpt-5.6-luna"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536

    pinecone_index: str = "fieldoracle"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    chunk_size: int = 1000
    chunk_overlap: int = 150
    search_k: int = 4

    # Two-stage retrieval: fetch RERANK_CANDIDATES chunks, re-score them with a
    # cross-encoder and keep the best SEARCH_K. "none" skips the second stage.
    reranker: Literal["pinecone", "none"] = "pinecone"
    rerank_model: str = "bge-reranker-v2-m3"
    rerank_candidates: int = 20

    # The FieldSat MCP server from Level 6 Lesson 3. Port 8001, because this app uses 8000.
    fieldsat_url: str = "http://127.0.0.1:8001/mcp"

    cors_origins: list[str] = ["http://localhost:3000"]

    # Langfuse tracing. Optional: with no keys the app runs without it.
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"
    # Separates traces in Langfuse: "development" on a laptop, "production" in the deployed stack.
    langfuse_environment: str = "development"

    # Lesson 3: guardrails (core/guardrails.py). GUARDRAILS=false switches them all off, for the before/after demo.
    guardrails: bool = True
    # Input moderation calls OpenAI's Moderations endpoint. MODERATION=false skips it, for example when the
    # API key is not allowed to call it (HTTP 403), rather than recording "moderation_unavailable" on every turn.
    moderation: bool = True
    moderation_model: str = "omni-moderation-latest"
    # Output check: a fertiliser dose above this, per application, is withheld. A demo value, not agronomy advice.
    max_dose_kg_per_ha: int = 150
    # Limits per chat turn, so a confused orchestrator cannot loop and burn tokens.
    max_model_calls: int = 12
    max_tool_calls: int = 10

    # Lesson 3: the LLM-as-judge used by evals/ and post-deployment evaluation. Pin it; change it on purpose.
    judge_model: str = "openai:gpt-5.6-luna"

    # Optional PostgreSQL connection URL for persistent LangGraph storage.
    database_url: SecretStr | None = None

    # Amazon Cognito Hosted UI authentication settings (disabled by default for local dev/tests).
    auth_enabled: bool = False
    cognito_region: str | None = None
    cognito_user_pool_id: str | None = None
    cognito_client_id: str | None = None
    # Optional: leave unset for a public PKCE app client; set only for a confidential app client.
    cognito_client_secret: SecretStr | None = None
    cognito_domain: str | None = None
    cognito_redirect_uri: str | None = None
    auth_public_origin: str = "http://localhost:8000"
    auth_frontend_url: str = "http://localhost:7860"
    auth_cookie_name: str = "agrivibe_session"
    auth_cookie_secure: bool = False
    auth_cookie_same_site: Literal["lax", "strict", "none"] = "lax"
    auth_session_max_age: int = Field(default=3600, gt=0)
    auth_transaction_ttl: int = Field(default=600, gt=0)
    auth_cleanup_interval_seconds: int = Field(default=300, gt=0, le=86400)
    # Authenticated encryption keys for OAuth transaction secrets at rest (required when AUTH_ENABLED=true).
    auth_encryption_key_id: str | None = None
    auth_encryption_key: SecretStr | None = None
    auth_encryption_previous_keys: SecretStr | None = None

    @field_validator(
        "cognito_region",
        "cognito_user_pool_id",
        "cognito_client_id",
        "cognito_domain",
        "cognito_redirect_uri",
        "auth_encryption_key_id",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("cognito_client_secret", "auth_encryption_key", "auth_encryption_previous_keys", "database_url", mode="before")
    @classmethod
    def _empty_secret_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        if isinstance(value, SecretStr) and not value.get_secret_value().strip():
            return None
        return value

    @field_validator("auth_cookie_same_site", mode="before")
    @classmethod
    def _normalize_same_site(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("auth_cookie_name")
    @classmethod
    def _validate_cookie_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not _COOKIE_NAME_PATTERN.fullmatch(cleaned):
            raise ValueError("AUTH_COOKIE_NAME must be a valid RFC cookie-name token.")
        return cleaned

    @model_validator(mode="after")
    def _validate_auth_settings(self) -> "Settings":
        if self.auth_cookie_same_site == "none" and not self.auth_cookie_secure:
            raise ValueError("AUTH_COOKIE_SAME_SITE='none' requires AUTH_COOKIE_SECURE=true.")
        # RFC 6265bis: __Host- and __Secure- cookie prefixes require Secure=true.
        # Note: __Host- cookies must also be issued with Path=/ and without a Domain attribute.
        if self.auth_cookie_name.startswith(("__Host-", "__Secure-")) and not self.auth_cookie_secure:
            raise ValueError(
                "AUTH_COOKIE_NAME with '__Host-' or '__Secure-' prefix requires AUTH_COOKIE_SECURE=true."
            )

        origin_scheme, origin_netloc, origin_host = _validate_http_url(
            self.auth_public_origin, "AUTH_PUBLIC_ORIGIN", forbid_path=True
        )
        frontend_scheme, _frontend_netloc, frontend_host = _validate_http_url(
            self.auth_frontend_url, "AUTH_FRONTEND_URL", forbid_path=True
        )

        if self.cognito_domain is not None:
            _validate_http_url(self.cognito_domain, "COGNITO_DOMAIN", require_https=True, forbid_path=True)
        if self.cognito_redirect_uri is not None:
            _validate_http_url(self.cognito_redirect_uri, "COGNITO_REDIRECT_URI", require_path=True)

        if (
            self.auth_encryption_key_id is not None
            or self.auth_encryption_key is not None
            or self.auth_encryption_previous_keys is not None
        ):
            from agrivibe.auth.crypto import (
                InvalidEncryptionKeyError,
                decode_encryption_key,
                parse_previous_keys_json,
                validate_key_id,
            )

            if self.auth_encryption_key_id is not None:
                try:
                    validate_key_id(self.auth_encryption_key_id)
                except InvalidEncryptionKeyError as error:
                    raise ValueError(f"AUTH_ENCRYPTION_KEY_ID is invalid: {error}") from None

            if self.auth_encryption_key is not None:
                try:
                    decode_encryption_key(self.auth_encryption_key.get_secret_value())
                except InvalidEncryptionKeyError as error:
                    raise ValueError(f"AUTH_ENCRYPTION_KEY is invalid: {error}") from None

            previous_keys: dict[str, bytes] = {}
            if self.auth_encryption_previous_keys is not None:
                try:
                    previous_keys = parse_previous_keys_json(self.auth_encryption_previous_keys.get_secret_value())
                except InvalidEncryptionKeyError as error:
                    raise ValueError(str(error)) from None

            if self.auth_encryption_key_id is not None and self.auth_encryption_key_id in previous_keys:
                raise ValueError("AUTH_ENCRYPTION_KEY_ID must not conflict with AUTH_ENCRYPTION_PREVIOUS_KEYS.")

        if not self.auth_enabled:
            return self

        required_fields = (
            ("DATABASE_URL", self.database_url),
            ("COGNITO_REGION", self.cognito_region),
            ("COGNITO_USER_POOL_ID", self.cognito_user_pool_id),
            ("COGNITO_CLIENT_ID", self.cognito_client_id),
            ("COGNITO_DOMAIN", self.cognito_domain),
            ("COGNITO_REDIRECT_URI", self.cognito_redirect_uri),
            ("AUTH_ENCRYPTION_KEY_ID", self.auth_encryption_key_id),
            ("AUTH_ENCRYPTION_KEY", self.auth_encryption_key),
        )
        missing = [env_name for env_name, val in required_fields if not val]
        if missing:
            raise ValueError(f"AUTH_ENABLED=true requires: {', '.join(missing)}.")

        assert self.database_url is not None
        _validate_postgres_url(self.database_url.get_secret_value())

        assert self.cognito_redirect_uri is not None
        redirect_scheme, redirect_netloc, _redirect_host = _validate_http_url(
            self.cognito_redirect_uri, "COGNITO_REDIRECT_URI", require_path=True
        )
        if (redirect_scheme, redirect_netloc) != (origin_scheme, origin_netloc):
            raise ValueError("COGNITO_REDIRECT_URI must match AUTH_PUBLIC_ORIGIN.")

        if origin_host not in _LOCAL_AUTH_HOSTS:
            if origin_scheme != "https" or frontend_scheme != "https":
                raise ValueError("Non-local AUTH_PUBLIC_ORIGIN and AUTH_FRONTEND_URL must use https://.")
            if not self.auth_cookie_secure:
                raise ValueError("Non-local authentication deployments require AUTH_COOKIE_SECURE=true.")
        elif origin_host != frontend_host:
            raise ValueError(
                "When AUTH_PUBLIC_ORIGIN is local, AUTH_FRONTEND_URL must use the same local hostname "
                "(e.g. both 'localhost' or both '127.0.0.1')."
            )

        return self
