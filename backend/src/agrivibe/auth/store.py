"""PostgreSQL-backed persistence for Cognito OAuth transactions and authenticated sessions.

Reuses the shared `psycopg_pool.AsyncConnectionPool` (configured with `autocommit=True`
and `dict_row` in `agrivibe.db.postgres`) and `AuthSecretCipher` (AES-256-GCM).

Security invariants:
- Unqualified table names so PostgreSQL `search_path` isolation works automatically.
- OAuth state, transaction-binding cookie tokens, and session tokens are stored only
  as SHA-256 hex hashes, never in plaintext.
- PKCE verifiers and OIDC nonces are encrypted at rest via `AuthSecretCipher` with
  per-field AAD bound to `(transaction_id, field_name, state_hash)`.
- Transaction consumption uses a single atomic `UPDATE ... RETURNING` statement so
  concurrent callbacks cannot both consume the same transaction.
- Database and pool errors are caught and raised as sanitized `AuthStoreError` without
  exposing URLs, credentials, tokens, keys, or ciphertext.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

import psycopg
from psycopg_pool import PoolTimeout

from agrivibe.auth.crypto import AuthCryptoError, AuthSecretCipher
from agrivibe.auth.pkce import generate_opaque_token, hash_token, validate_code_verifier

DEFAULT_DB_TIMEOUT_SECONDS = 5.0

_SETUP_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS auth_transactions (
        transaction_id UUID PRIMARY KEY,
        state_hash TEXT NOT NULL UNIQUE,
        tx_cookie_hash TEXT NOT NULL UNIQUE,
        code_verifier_ciphertext TEXT NOT NULL,
        nonce_ciphertext TEXT NOT NULL,
        key_id TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        expires_at TIMESTAMPTZ NOT NULL,
        consumed_at TIMESTAMPTZ NULL,
        CONSTRAINT auth_transactions_expiry_valid CHECK (expires_at > created_at),
        CONSTRAINT auth_transactions_key_id_nonempty CHECK (length(trim(key_id)) > 0)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS auth_transactions_expires_at_idx
        ON auth_transactions (expires_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS auth_transactions_consumed_at_idx
        ON auth_transactions (consumed_at)
        WHERE consumed_at IS NOT NULL
    """,
    """
    CREATE TABLE IF NOT EXISTS auth_sessions (
        session_id UUID PRIMARY KEY,
        token_hash TEXT NOT NULL UNIQUE,
        user_id TEXT NOT NULL,
        email TEXT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        expires_at TIMESTAMPTZ NOT NULL,
        revoked_at TIMESTAMPTZ NULL,
        CONSTRAINT auth_sessions_expiry_valid CHECK (expires_at > created_at),
        CONSTRAINT auth_sessions_user_id_nonempty CHECK (length(trim(user_id)) > 0)
    )
    """,
    """
    ALTER TABLE auth_sessions
        ADD COLUMN IF NOT EXISTS email TEXT NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS auth_sessions_user_id_idx
        ON auth_sessions (user_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS auth_sessions_expires_at_idx
        ON auth_sessions (expires_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS auth_sessions_revoked_at_idx
        ON auth_sessions (revoked_at)
        WHERE revoked_at IS NOT NULL
    """,
    """
    CREATE TABLE IF NOT EXISTS chat_threads (
        thread_id TEXT PRIMARY KEY,
        owner_user_id TEXT NOT NULL,
        title TEXT NOT NULL DEFAULT 'New conversation',
        turn_count INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        last_message_at TIMESTAMPTZ NULL,
        deleting_at TIMESTAMPTZ NULL,
        CONSTRAINT chat_threads_thread_id_nonempty CHECK (length(trim(thread_id)) > 0),
        CONSTRAINT chat_threads_owner_nonempty CHECK (length(trim(owner_user_id)) > 0),
        CONSTRAINT chat_threads_turn_count_nonneg CHECK (turn_count >= 0)
    )
    """,
    """
    ALTER TABLE chat_threads
        ADD COLUMN IF NOT EXISTS title TEXT NOT NULL DEFAULT 'New conversation'
    """,
    """
    ALTER TABLE chat_threads
        ADD COLUMN IF NOT EXISTS turn_count INTEGER NOT NULL DEFAULT 0
    """,
    """
    ALTER TABLE chat_threads
        ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    """,
    """
    ALTER TABLE chat_threads
        ADD COLUMN IF NOT EXISTS last_message_at TIMESTAMPTZ NULL
    """,
    """
    ALTER TABLE chat_threads
        ADD COLUMN IF NOT EXISTS deleting_at TIMESTAMPTZ NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS chat_threads_owner_user_id_idx
        ON chat_threads (owner_user_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS chat_threads_owner_updated_idx
        ON chat_threads (owner_user_id, updated_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS chat_threads_deleting_at_idx
        ON chat_threads (deleting_at)
        WHERE deleting_at IS NOT NULL
    """,
)

_INSERT_TRANSACTION_SQL = """
    INSERT INTO auth_transactions (
        transaction_id,
        state_hash,
        tx_cookie_hash,
        code_verifier_ciphertext,
        nonce_ciphertext,
        key_id,
        created_at,
        expires_at
    )
    VALUES (
        %s,
        %s,
        %s,
        %s,
        %s,
        %s,
        CURRENT_TIMESTAMP,
        CURRENT_TIMESTAMP + make_interval(secs => %s)
    )
    RETURNING transaction_id, created_at, expires_at
"""

_CONSUME_TRANSACTION_SQL = """
    UPDATE auth_transactions
    SET consumed_at = CURRENT_TIMESTAMP
    WHERE state_hash = %s
      AND tx_cookie_hash = %s
      AND consumed_at IS NULL
      AND expires_at > CURRENT_TIMESTAMP
    RETURNING transaction_id, code_verifier_ciphertext, nonce_ciphertext, key_id
"""

_INSERT_SESSION_SQL = """
    INSERT INTO auth_sessions (
        session_id,
        token_hash,
        user_id,
        email,
        created_at,
        expires_at
    )
    VALUES (
        %s,
        %s,
        %s,
        %s,
        CURRENT_TIMESTAMP,
        CURRENT_TIMESTAMP + make_interval(secs => %s)
    )
    RETURNING session_id, user_id, email, created_at, expires_at
"""

_SELECT_SESSION_SQL = """
    SELECT session_id, user_id, email, created_at, expires_at
    FROM auth_sessions
    WHERE token_hash = %s
      AND revoked_at IS NULL
      AND expires_at > CURRENT_TIMESTAMP
"""

_REVOKE_SESSION_SQL = """
    UPDATE auth_sessions
    SET revoked_at = CURRENT_TIMESTAMP
    WHERE token_hash = %s
      AND revoked_at IS NULL
    RETURNING session_id
"""

_CLEANUP_TRANSACTIONS_SQL = """
    DELETE FROM auth_transactions
    WHERE (consumed_at IS NULL AND expires_at <= CURRENT_TIMESTAMP)
       OR (consumed_at IS NOT NULL AND consumed_at <= CURRENT_TIMESTAMP - make_interval(secs => %s))
"""

_CLEANUP_SESSIONS_SQL = """
    DELETE FROM auth_sessions
    WHERE (revoked_at IS NULL AND expires_at <= CURRENT_TIMESTAMP)
       OR (revoked_at IS NOT NULL AND revoked_at <= CURRENT_TIMESTAMP - make_interval(secs => %s))
"""

_CLAIM_OR_VERIFY_THREAD_SQL = """
    INSERT INTO chat_threads (thread_id, owner_user_id)
    VALUES (%s, %s)
    ON CONFLICT (thread_id) DO UPDATE
        SET owner_user_id = chat_threads.owner_user_id
    RETURNING owner_user_id, deleting_at
"""

DEFAULT_THREAD_TITLE = "New conversation"
MAX_THREAD_TITLE_LENGTH = 80
DEFAULT_LIST_THREADS_LIMIT = 50
MAX_LIST_THREADS_LIMIT = 200

_LIST_THREADS_SQL = """
    SELECT thread_id, owner_user_id, title, turn_count, created_at, updated_at, last_message_at
    FROM chat_threads
    WHERE owner_user_id = %s
      AND deleting_at IS NULL
    ORDER BY updated_at DESC, created_at DESC, thread_id ASC
    LIMIT %s
"""

_GET_THREAD_SQL = """
    SELECT thread_id, owner_user_id, title, turn_count, created_at, updated_at, last_message_at
    FROM chat_threads
    WHERE thread_id = %s
      AND owner_user_id = %s
      AND deleting_at IS NULL
"""

_UPDATE_THREAD_TITLE_SQL = """
    UPDATE chat_threads
    SET title = %s,
        updated_at = CURRENT_TIMESTAMP
    WHERE thread_id = %s
      AND owner_user_id = %s
      AND deleting_at IS NULL
    RETURNING thread_id, owner_user_id, title, turn_count, created_at, updated_at, last_message_at
"""

_RECORD_THREAD_TURN_INCREMENT_SQL = """
    UPDATE chat_threads
    SET title = CASE
            WHEN title = %s AND %s::text IS NOT NULL THEN %s::text
            ELSE title
        END,
        turn_count = turn_count + 1,
        last_message_at = CURRENT_TIMESTAMP,
        updated_at = CURRENT_TIMESTAMP
    WHERE thread_id = %s
      AND owner_user_id = %s
      AND deleting_at IS NULL
    RETURNING thread_id, owner_user_id, title, turn_count, created_at, updated_at, last_message_at
"""

_RECORD_THREAD_TURN_EXPLICIT_SQL = """
    UPDATE chat_threads
    SET title = CASE
            WHEN title = %s AND %s::text IS NOT NULL THEN %s::text
            ELSE title
        END,
        turn_count = %s,
        last_message_at = CURRENT_TIMESTAMP,
        updated_at = CURRENT_TIMESTAMP
    WHERE thread_id = %s
      AND owner_user_id = %s
      AND deleting_at IS NULL
    RETURNING thread_id, owner_user_id, title, turn_count, created_at, updated_at, last_message_at
"""

_MARK_THREAD_DELETING_SQL = """
    UPDATE chat_threads
    SET deleting_at = COALESCE(deleting_at, CURRENT_TIMESTAMP),
        updated_at = CURRENT_TIMESTAMP
    WHERE thread_id = %s
      AND owner_user_id = %s
    RETURNING thread_id
"""

_LIST_ABANDONED_DELETING_THREADS_SQL = """
    SELECT thread_id, owner_user_id, deleting_at
    FROM chat_threads
    WHERE deleting_at IS NOT NULL
      AND deleting_at <= CURRENT_TIMESTAMP - make_interval(secs => %s)
    ORDER BY deleting_at ASC, thread_id ASC
    LIMIT %s
"""

_REVALIDATE_DELETING_THREAD_SQL = """
    SELECT 1 AS valid
    FROM chat_threads
    WHERE thread_id = %s
      AND owner_user_id = %s
      AND deleting_at IS NOT NULL
      AND deleting_at <= CURRENT_TIMESTAMP - make_interval(secs => %s)
"""

_DELETE_THREAD_SQL = """
    DELETE FROM chat_threads
    WHERE thread_id = %s
      AND owner_user_id = %s
      AND deleting_at IS NOT NULL
    RETURNING thread_id
"""


def derive_thread_title(message: str | None, *, max_length: int = MAX_THREAD_TITLE_LENGTH) -> str:
    """Derive a clean single-line conversation title from a farmer message."""
    if not isinstance(message, str):
        return DEFAULT_THREAD_TITLE
    collapsed = " ".join(message.split())
    if not collapsed:
        return DEFAULT_THREAD_TITLE
    if len(collapsed) <= max_length:
        return collapsed
    return collapsed[: max(1, max_length - 1)].rstrip() + "…"


class AuthStoreError(Exception):
    """Sanitized persistence error for authentication transactions and sessions."""


class ThreadDeletingError(AuthStoreError):
    """Raised when a chat operation targets a conversation thread marked for deletion."""


@dataclass(frozen=True)
class OAuthTransactionRecord:
    """Metadata returned after persisting an OAuth login transaction."""

    transaction_id: UUID
    created_at: datetime
    expires_at: datetime


@dataclass(frozen=True)
class ConsumedOAuthTransaction:
    """Decrypted OAuth transaction returned once upon atomic consumption."""

    transaction_id: UUID
    code_verifier: str
    nonce: str

    def __repr__(self) -> str:
        return (
            f"ConsumedOAuthTransaction(transaction_id={self.transaction_id!r}, "
            "code_verifier='[REDACTED]', nonce='[REDACTED]')"
        )


@dataclass(frozen=True)
class AuthSession:
    """Authenticated farmer session bound to a verified Cognito `sub`."""

    session_id: UUID
    user_id: str
    created_at: datetime
    expires_at: datetime
    email: str | None = None


@dataclass(frozen=True)
class CreatedAuthSession:
    """Newly created session paired with its one-time raw opaque cookie token."""

    session: AuthSession
    raw_token: str

    def __repr__(self) -> str:
        return f"CreatedAuthSession(session={self.session!r}, raw_token='[REDACTED]')"


@dataclass(frozen=True)
class AuthCleanupResult:
    """Counts of expired/consumed transactions and expired/revoked sessions removed."""

    transactions_deleted: int
    sessions_deleted: int


@dataclass(frozen=True)
class ChatThreadRecord:
    """Persistent conversation metadata scoped to one owning farmer."""

    thread_id: str
    owner_user_id: str
    title: str
    turn_count: int
    created_at: datetime
    updated_at: datetime
    last_message_at: datetime | None = None


@dataclass(frozen=True)
class DeletingThreadCandidate:
    """Tombstoned thread candidate eligible for background deletion reconciliation."""

    thread_id: str
    owner_user_id: str
    deleting_at: datetime


def _row_to_thread_record(row: dict[str, Any]) -> ChatThreadRecord:
    return ChatThreadRecord(
        thread_id=row["thread_id"],
        owner_user_id=row["owner_user_id"],
        title=row["title"],
        turn_count=int(row["turn_count"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        last_message_at=row["last_message_at"],
    )


def transaction_aad(transaction_id: UUID, field_name: str, state_hash: str) -> str:
    """Build deterministic AAD binding encrypted transaction fields to row identity and state hash."""
    return f"auth_tx:{transaction_id}:{field_name}:{state_hash}"


def _require_non_empty_str(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or not value.strip():
        raise ValueError(f"{label} must be a non-empty string.")
    return value


def _require_positive_seconds(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer.")
    return value


def _require_non_negative_seconds(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer.")
    return value


def _require_positive_timeout(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timeout must be a finite positive number.")
    try:
        timeout_float = float(value)
    except OverflowError:
        raise ValueError("timeout must be a finite positive number.") from None
    if not math.isfinite(timeout_float) or timeout_float <= 0:
        raise ValueError("timeout must be a finite positive number.")
    return timeout_float


def _validate_user_id(user_id: str) -> str:
    if (
        not isinstance(user_id, str)
        or not user_id
        or user_id != user_id.strip()
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in user_id)
    ):
        raise ValueError("user_id must be a valid non-empty subject identifier without whitespace.")
    return user_id


class PostgresAuthStore:
    """PostgreSQL store for encrypted OAuth transactions and hashed opaque sessions."""

    def __init__(
        self,
        pool: Any,
        cipher: AuthSecretCipher,
        *,
        timeout: float = DEFAULT_DB_TIMEOUT_SECONDS,
    ) -> None:
        if pool is None:
            raise ValueError("PostgreSQL connection pool is required.")
        if not isinstance(cipher, AuthSecretCipher):
            raise ValueError("AuthSecretCipher instance is required.")
        validated_timeout = _require_positive_timeout(timeout)
        self._pool = pool
        self._cipher = cipher
        self._timeout = validated_timeout

    async def setup(self) -> None:
        """Idempotently create authentication tables and indexes in the active search_path."""
        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    for statement in _SETUP_STATEMENTS:
                        await conn.execute(statement)
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Authentication schema setup failed.") from None

    async def create_transaction(
        self,
        *,
        state: str,
        tx_cookie_token: str,
        code_verifier: str,
        nonce: str,
        ttl_seconds: int,
    ) -> OAuthTransactionRecord:
        """Persist an OAuth login transaction with hashed lookup tokens and encrypted secrets."""
        _require_non_empty_str(state, "state")
        _require_non_empty_str(tx_cookie_token, "tx_cookie_token")
        validate_code_verifier(code_verifier)
        _require_non_empty_str(nonce, "nonce")
        ttl = _require_positive_seconds(ttl_seconds, "ttl_seconds")

        transaction_id = uuid4()
        state_hash = hash_token(state)
        tx_cookie_hash = hash_token(tx_cookie_token)

        try:
            enc_verifier = self._cipher.encrypt(
                code_verifier,
                aad=transaction_aad(transaction_id, "code_verifier", state_hash),
            )
            enc_nonce = self._cipher.encrypt(
                nonce,
                aad=transaction_aad(transaction_id, "nonce", state_hash),
            )
        except Exception:
            raise AuthStoreError("Failed to encrypt OAuth transaction secrets.") from None

        if enc_verifier.key_id != enc_nonce.key_id:
            raise AuthStoreError("Failed to encrypt OAuth transaction secrets.")

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    cur = await conn.execute(
                        _INSERT_TRANSACTION_SQL,
                        (
                            transaction_id,
                            state_hash,
                            tx_cookie_hash,
                            enc_verifier.ciphertext,
                            enc_nonce.ciphertext,
                            enc_verifier.key_id,
                            ttl,
                        ),
                    )
                    row = await cur.fetchone()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to persist OAuth transaction.") from None

        if not row:
            raise AuthStoreError("Failed to persist OAuth transaction.")

        return OAuthTransactionRecord(
            transaction_id=row["transaction_id"],
            created_at=row["created_at"],
            expires_at=row["expires_at"],
        )

    async def consume_transaction(
        self,
        *,
        state: str,
        tx_cookie_token: str,
    ) -> ConsumedOAuthTransaction | None:
        """Atomically consume a matching unexpired OAuth transaction and decrypt its secrets.

        Returns None when no matching unexpired, unconsumed transaction exists.
        If decryption fails after atomic consumption, raises AuthStoreError while
        keeping the transaction consumed (fail closed).
        """
        _require_non_empty_str(state, "state")
        _require_non_empty_str(tx_cookie_token, "tx_cookie_token")

        state_hash = hash_token(state)
        tx_cookie_hash = hash_token(tx_cookie_token)

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    cur = await conn.execute(
                        _CONSUME_TRANSACTION_SQL,
                        (state_hash, tx_cookie_hash),
                    )
                    row = await cur.fetchone()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to consume OAuth transaction.") from None

        if row is None:
            return None

        transaction_id = row["transaction_id"]
        key_id = row["key_id"]
        try:
            code_verifier = self._cipher.decrypt(
                row["code_verifier_ciphertext"],
                key_id=key_id,
                aad=transaction_aad(transaction_id, "code_verifier", state_hash),
            )
            nonce = self._cipher.decrypt(
                row["nonce_ciphertext"],
                key_id=key_id,
                aad=transaction_aad(transaction_id, "nonce", state_hash),
            )
        except AuthCryptoError:
            raise AuthStoreError("Failed to decrypt consumed OAuth transaction.") from None

        return ConsumedOAuthTransaction(
            transaction_id=transaction_id,
            code_verifier=code_verifier,
            nonce=nonce,
        )

    async def create_session(
        self,
        *,
        user_id: str,
        max_age_seconds: int,
        email: str | None = None,
    ) -> CreatedAuthSession:
        """Create a server-side session for a verified Cognito `sub`, returning the raw token once."""
        validated_sub = _validate_user_id(user_id)
        max_age = _require_positive_seconds(max_age_seconds, "max_age_seconds")
        cleaned_email = email.strip() if isinstance(email, str) and email.strip() else None

        session_id = uuid4()
        raw_token = generate_opaque_token()
        token_hash = hash_token(raw_token)

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    cur = await conn.execute(
                        _INSERT_SESSION_SQL,
                        (session_id, token_hash, validated_sub, cleaned_email, max_age),
                    )
                    row = await cur.fetchone()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to create authentication session.") from None

        if not row:
            raise AuthStoreError("Failed to create authentication session.")

        session = AuthSession(
            session_id=row["session_id"],
            user_id=row["user_id"],
            created_at=row["created_at"],
            expires_at=row["expires_at"],
            email=row.get("email"),
        )
        return CreatedAuthSession(session=session, raw_token=raw_token)

    async def get_session(self, raw_token: str) -> AuthSession | None:
        """Resolve an active, unrevoked, unexpired session from its raw opaque cookie token."""
        _require_non_empty_str(raw_token, "raw_token")
        token_hash = hash_token(raw_token)

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    cur = await conn.execute(_SELECT_SESSION_SQL, (token_hash,))
                    row = await cur.fetchone()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to resolve authentication session.") from None

        if row is None:
            return None

        return AuthSession(
            session_id=row["session_id"],
            user_id=row["user_id"],
            created_at=row["created_at"],
            expires_at=row["expires_at"],
            email=row.get("email"),
        )

    async def revoke_session(self, raw_token: str) -> bool:
        """Idempotently revoke a session by its raw opaque cookie token."""
        _require_non_empty_str(raw_token, "raw_token")
        token_hash = hash_token(raw_token)

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    cur = await conn.execute(_REVOKE_SESSION_SQL, (token_hash,))
                    row = await cur.fetchone()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to revoke authentication session.") from None

        return row is not None

    async def cleanup_expired(
        self,
        *,
        consumed_transaction_retention_seconds: int,
        revoked_session_retention_seconds: int,
    ) -> AuthCleanupResult:
        """Remove expired transactions/sessions and consumed/revoked records past retention."""
        tx_retention = _require_non_negative_seconds(
            consumed_transaction_retention_seconds,
            "consumed_transaction_retention_seconds",
        )
        session_retention = _require_non_negative_seconds(
            revoked_session_retention_seconds,
            "revoked_session_retention_seconds",
        )

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    tx_cur = await conn.execute(_CLEANUP_TRANSACTIONS_SQL, (tx_retention,))
                    sess_cur = await conn.execute(_CLEANUP_SESSIONS_SQL, (session_retention,))
                    tx_deleted = tx_cur.rowcount if tx_cur.rowcount and tx_cur.rowcount > 0 else 0
                    sess_deleted = sess_cur.rowcount if sess_cur.rowcount and sess_cur.rowcount > 0 else 0
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to clean up expired authentication records.") from None

        return AuthCleanupResult(transactions_deleted=tx_deleted, sessions_deleted=sess_deleted)

    async def claim_or_verify_thread(self, *, thread_id: str, user_id: str) -> bool:
        """Atomically claim an unused thread_id for user_id, or verify existing ownership.

        Uses PostgreSQL's PRIMARY KEY on chat_threads(thread_id) so concurrent requests
        for the same unused thread_id cannot both succeed or overwrite each other.
        Returns True if user_id owns the thread, False if another user already owns it.
        """
        validated_thread = _require_non_empty_str(thread_id, "thread_id")
        validated_user = _validate_user_id(user_id)

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    cur = await conn.execute(
                        _CLAIM_OR_VERIFY_THREAD_SQL,
                        (validated_thread, validated_user),
                    )
                    row = await cur.fetchone()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to verify conversation thread ownership.") from None

        if not row:
            raise AuthStoreError("Failed to verify conversation thread ownership.")

        if row["owner_user_id"] != validated_user:
            return False

        if row.get("deleting_at") is not None:
            raise ThreadDeletingError("Conversation thread is being deleted.")

        return True

    async def list_threads(
        self,
        *,
        user_id: str,
        limit: int = DEFAULT_LIST_THREADS_LIMIT,
    ) -> list[ChatThreadRecord]:
        """List conversations owned by `user_id`, newest updated first."""
        validated_user = _validate_user_id(user_id)
        if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_LIST_THREADS_LIMIT):
            raise ValueError(f"limit must be an integer between 1 and {MAX_LIST_THREADS_LIMIT}.")

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    cur = await conn.execute(_LIST_THREADS_SQL, (validated_user, limit))
                    rows = await cur.fetchall()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to list conversation threads.") from None

        return [_row_to_thread_record(row) for row in rows]

    async def get_thread(self, *, thread_id: str, user_id: str) -> ChatThreadRecord | None:
        """Fetch metadata for one conversation thread owned by `user_id`, or None if absent/unowned."""
        validated_thread = _require_non_empty_str(thread_id, "thread_id")
        validated_user = _validate_user_id(user_id)

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    cur = await conn.execute(_GET_THREAD_SQL, (validated_thread, validated_user))
                    row = await cur.fetchone()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to load conversation thread metadata.") from None

        return _row_to_thread_record(row) if row is not None else None

    async def update_thread_title(
        self,
        *,
        thread_id: str,
        user_id: str,
        title: str,
    ) -> ChatThreadRecord | None:
        """Update a conversation's title and `updated_at` timestamp if owned by `user_id`."""
        validated_thread = _require_non_empty_str(thread_id, "thread_id")
        validated_user = _validate_user_id(user_id)
        cleaned_title = derive_thread_title(_require_non_empty_str(title, "title"))

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    cur = await conn.execute(
                        _UPDATE_THREAD_TITLE_SQL,
                        (cleaned_title, validated_thread, validated_user),
                    )
                    row = await cur.fetchone()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to update conversation thread title.") from None

        return _row_to_thread_record(row) if row is not None else None

    async def record_thread_turn(
        self,
        *,
        thread_id: str,
        user_id: str,
        first_message: str | None = None,
        turn_count: int | None = None,
    ) -> ChatThreadRecord | None:
        """Update turn count, `last_message_at`, `updated_at`, and initial title for an owned thread.

        Idempotency semantics:
        - When `turn_count` is omitted (`None`), this performs a non-idempotent increment
          (`turn_count + 1`).
        - Callers integrating `/chat` must invoke this only after a turn succeeds (never on
          failed turns) and should pass the authoritative `turn_count` from reconstructed
          checkpoint turns so retries or duplicate writes cannot drift the counter.
        """
        validated_thread = _require_non_empty_str(thread_id, "thread_id")
        validated_user = _validate_user_id(user_id)
        if turn_count is not None and (isinstance(turn_count, bool) or not isinstance(turn_count, int) or turn_count < 0):
            raise ValueError("turn_count must be a non-negative integer.")

        derived_title: str | None = None
        if first_message is not None and first_message.strip():
            derived_title = derive_thread_title(first_message)

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    if turn_count is None:
                        cur = await conn.execute(
                            _RECORD_THREAD_TURN_INCREMENT_SQL,
                            (DEFAULT_THREAD_TITLE, derived_title, derived_title, validated_thread, validated_user),
                        )
                    else:
                        cur = await conn.execute(
                            _RECORD_THREAD_TURN_EXPLICIT_SQL,
                            (
                                DEFAULT_THREAD_TITLE,
                                derived_title,
                                derived_title,
                                turn_count,
                                validated_thread,
                                validated_user,
                            ),
                        )
                    row = await cur.fetchone()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to update conversation thread metadata.") from None

        return _row_to_thread_record(row) if row is not None else None

    async def mark_thread_deleting(self, *, thread_id: str, user_id: str) -> bool:
        """Atomically mark an owned thread as deleting, preserving any existing `deleting_at` timestamp.

        Returns True if the thread exists and is owned by `user_id` (including retry on an
        already-tombstoned thread), or False if nonexistent or owned by another farmer.
        """
        validated_thread = _require_non_empty_str(thread_id, "thread_id")
        validated_user = _validate_user_id(user_id)

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    cur = await conn.execute(_MARK_THREAD_DELETING_SQL, (validated_thread, validated_user))
                    row = await cur.fetchone()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to mark conversation thread for deletion.") from None

        return row is not None

    async def list_abandoned_deleting_threads(
        self,
        *,
        min_age_seconds: int = 60,
        limit: int = DEFAULT_LIST_THREADS_LIMIT,
    ) -> list[DeletingThreadCandidate]:
        """List tombstoned threads older than `min_age_seconds` for background reconciliation."""
        min_age = _require_non_negative_seconds(min_age_seconds, "min_age_seconds")
        if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_LIST_THREADS_LIMIT):
            raise ValueError(f"limit must be an integer between 1 and {MAX_LIST_THREADS_LIMIT}.")

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    cur = await conn.execute(_LIST_ABANDONED_DELETING_THREADS_SQL, (min_age, limit))
                    rows = await cur.fetchall()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to list abandoned deleting conversation threads.") from None

        return [
            DeletingThreadCandidate(
                thread_id=row["thread_id"],
                owner_user_id=row["owner_user_id"],
                deleting_at=row["deleting_at"],
            )
            for row in rows
        ]

    async def revalidate_deleting_thread(
        self,
        *,
        thread_id: str,
        user_id: str,
        min_age_seconds: int,
    ) -> bool:
        """Revalidate after acquiring `thread_lock` that a candidate is still tombstoned, owned, and aged."""
        validated_thread = _require_non_empty_str(thread_id, "thread_id")
        validated_user = _validate_user_id(user_id)
        min_age = _require_non_negative_seconds(min_age_seconds, "min_age_seconds")

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    cur = await conn.execute(
                        _REVALIDATE_DELETING_THREAD_SQL,
                        (validated_thread, validated_user, min_age),
                    )
                    row = await cur.fetchone()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to revalidate deleting conversation thread.") from None

        return row is not None

    async def delete_thread(self, *, thread_id: str, user_id: str) -> bool:
        """Delete a tombstoned conversation thread metadata row if owned by `user_id`."""
        validated_thread = _require_non_empty_str(thread_id, "thread_id")
        validated_user = _validate_user_id(user_id)

        try:
            async with asyncio.timeout(self._timeout):
                async with self._pool.connection(timeout=self._timeout) as conn:
                    cur = await conn.execute(_DELETE_THREAD_SQL, (validated_thread, validated_user))
                    row = await cur.fetchone()
        except (psycopg.Error, PoolTimeout, TimeoutError):
            raise AuthStoreError("Failed to delete conversation thread metadata.") from None

        return row is not None
