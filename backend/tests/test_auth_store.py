"""Offline unit tests for Case 4 Phase 3.3b.2b-2, Phase 2B-1: PostgresAuthStore."""

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg_pool import PoolTimeout

from agrivibe.auth.crypto import AuthSecretCipher, EncryptedValue
from agrivibe.auth.pkce import generate_code_verifier, hash_token
from agrivibe.auth.store import (
    AuthSession,
    AuthStoreError,
    ConsumedOAuthTransaction,
    CreatedAuthSession,
    PostgresAuthStore,
    transaction_aad,
)

_KEY_0 = bytes(range(32))
_KEY_1 = bytes(range(32, 64))


class _FakeCursor:
    def __init__(self, row: dict[str, Any] | None = None, *, rowcount: int = 0):
        self._row = row
        self.rowcount = rowcount

    async def fetchone(self) -> dict[str, Any] | None:
        return self._row


class _FakeConnection:
    def __init__(self, handler):
        self._handler = handler
        self.executed: list[tuple[str, tuple[Any, ...] | None]] = []

    async def execute(self, query: str, params: tuple[Any, ...] | None = None):
        self.executed.append((query, params))
        return self._handler(query, params)


class _FakePool:
    def __init__(self, handler):
        self.conn = _FakeConnection(handler)
        self.timeouts: list[float | None] = []

    @asynccontextmanager
    async def connection(self, *, timeout: float | None = None):
        self.timeouts.append(timeout)
        yield self.conn


def _make_cipher(*, active_id: str = "k1", active_key: bytes = _KEY_1, previous: dict[str, bytes] | None = None):
    return AuthSecretCipher(active_key_id=active_id, active_key=active_key, previous_keys=previous)


# --- Schema setup ---


def test_setup_executes_unqualified_idempotent_ddl_and_partial_indexes():
    pool = _FakePool(lambda _q, _p: _FakeCursor())
    store = PostgresAuthStore(pool, _make_cipher())

    asyncio.run(store.setup())

    queries = [q for q, _ in pool.conn.executed]
    assert len(queries) == 17
    joined = "\n".join(queries)
    assert "CREATE TABLE IF NOT EXISTS auth_transactions" in joined
    assert "CREATE TABLE IF NOT EXISTS auth_sessions" in joined
    assert "ALTER TABLE auth_sessions" in joined
    assert "ADD COLUMN IF NOT EXISTS email" in joined
    assert "CREATE TABLE IF NOT EXISTS chat_threads" in joined
    assert "ALTER TABLE chat_threads" in joined
    assert "ADD COLUMN IF NOT EXISTS title" in joined
    assert "ADD COLUMN IF NOT EXISTS turn_count" in joined
    assert "ADD COLUMN IF NOT EXISTS updated_at" in joined
    assert "ADD COLUMN IF NOT EXISTS last_message_at" in joined
    assert "ADD COLUMN IF NOT EXISTS deleting_at" in joined
    assert "CREATE INDEX IF NOT EXISTS auth_transactions_expires_at_idx" in joined
    assert "CREATE INDEX IF NOT EXISTS auth_transactions_consumed_at_idx" in joined
    assert "WHERE consumed_at IS NOT NULL" in joined
    assert "CREATE INDEX IF NOT EXISTS auth_sessions_user_id_idx" in joined
    assert "CREATE INDEX IF NOT EXISTS auth_sessions_expires_at_idx" in joined
    assert "CREATE INDEX IF NOT EXISTS auth_sessions_revoked_at_idx" in joined
    assert "WHERE revoked_at IS NOT NULL" in joined
    assert "CREATE INDEX IF NOT EXISTS chat_threads_owner_user_id_idx" in joined
    assert "CREATE INDEX IF NOT EXISTS chat_threads_owner_updated_idx" in joined
    assert "CREATE INDEX IF NOT EXISTS chat_threads_deleting_at_idx" in joined
    assert "WHERE deleting_at IS NOT NULL" in joined
    # Unqualified table names so PostgreSQL search_path isolation works.
    assert "public." not in joined


# --- OAuth transaction creation & encryption ---


def test_create_transaction_hashes_state_and_cookie_and_encrypts_secrets_with_aad():
    now = datetime.now(UTC)
    captured: list[tuple[str, tuple[Any, ...]]] = []

    def handler(query: str, params: tuple[Any, ...]):
        captured.append((query, params))
        return _FakeCursor(
            {
                "transaction_id": params[0],
                "created_at": now,
                "expires_at": now + timedelta(seconds=600),
            }
        )

    cipher = _make_cipher(active_id="k1", active_key=_KEY_1)
    pool = _FakePool(handler)
    store = PostgresAuthStore(pool, cipher)

    verifier = generate_code_verifier()
    raw_state = "raw-oauth-state-secret"
    raw_cookie = "raw-tx-cookie-secret"
    raw_nonce = "raw-oidc-nonce-secret"

    record = asyncio.run(
        store.create_transaction(
            state=raw_state,
            tx_cookie_token=raw_cookie,
            code_verifier=verifier,
            nonce=raw_nonce,
            ttl_seconds=600,
        )
    )

    assert len(captured) == 1
    query, params = captured[0]
    assert "INSERT INTO auth_transactions" in query
    assert "make_interval(secs => %s)" in query

    tx_id, state_hash, cookie_hash, verifier_ct, nonce_ct, key_id, ttl = params
    assert isinstance(tx_id, UUID)
    assert record.transaction_id == tx_id
    assert state_hash == hash_token(raw_state)
    assert cookie_hash == hash_token(raw_cookie)
    assert key_id == "k1"
    assert ttl == 600

    # Plaintext secrets never appear in SQL parameters.
    serialized_params = " ".join(str(p) for p in params)
    assert raw_state not in serialized_params
    assert raw_cookie not in serialized_params
    assert verifier not in serialized_params
    assert raw_nonce not in serialized_params

    # Ciphertexts are versioned and bound to exact per-field AAD.
    assert verifier_ct.startswith("v1:")
    assert nonce_ct.startswith("v1:")
    assert cipher.decrypt(verifier_ct, key_id="k1", aad=transaction_aad(tx_id, "code_verifier", state_hash)) == verifier
    assert cipher.decrypt(nonce_ct, key_id="k1", aad=transaction_aad(tx_id, "nonce", state_hash)) == raw_nonce


# --- Atomic consumption, key rotation, replay/expiry, fail-closed decryption ---


def test_consume_transaction_uses_single_atomic_update_returning_and_supports_previous_key():
    old_cipher = _make_cipher(active_id="k0", active_key=_KEY_0)
    rotated_cipher = _make_cipher(active_id="k1", active_key=_KEY_1, previous={"k0": _KEY_0})

    tx_id = uuid4()
    raw_state = "state-rot-123"
    raw_cookie = "cookie-rot-456"
    state_hash = hash_token(raw_state)
    verifier = generate_code_verifier()
    nonce = "nonce-rot-789"

    enc_v = old_cipher.encrypt(verifier, aad=transaction_aad(tx_id, "code_verifier", state_hash))
    enc_n = old_cipher.encrypt(nonce, aad=transaction_aad(tx_id, "nonce", state_hash))

    consumed_once = False
    executed: list[tuple[str, tuple[Any, ...]]] = []

    def handler(query: str, params: tuple[Any, ...]):
        nonlocal consumed_once
        executed.append((query, params))
        if consumed_once:
            return _FakeCursor(None)
        consumed_once = True
        return _FakeCursor(
            {
                "transaction_id": tx_id,
                "code_verifier_ciphertext": enc_v.ciphertext,
                "nonce_ciphertext": enc_n.ciphertext,
                "key_id": "k0",
            }
        )

    store = PostgresAuthStore(_FakePool(handler), rotated_cipher)

    first = asyncio.run(store.consume_transaction(state=raw_state, tx_cookie_token=raw_cookie))
    assert first is not None
    assert first.transaction_id == tx_id
    assert first.code_verifier == verifier
    assert first.nonce == nonce
    assert verifier not in repr(first)
    assert nonce not in repr(first)

    # Single atomic UPDATE ... RETURNING statement (never SELECT then UPDATE).
    assert len(executed) == 1
    query, params = executed[0]
    assert "UPDATE auth_transactions" in query
    assert "SET consumed_at = CURRENT_TIMESTAMP" in query
    assert "consumed_at IS NULL" in query
    assert "expires_at > CURRENT_TIMESTAMP" in query
    assert "RETURNING transaction_id, code_verifier_ciphertext, nonce_ciphertext, key_id" in query
    assert "SELECT" not in query.upper()
    assert params == (hash_token(raw_state), hash_token(raw_cookie))

    # Replay / already-consumed or expired transaction returns None.
    second = asyncio.run(store.consume_transaction(state=raw_state, tx_cookie_token=raw_cookie))
    assert second is None


def test_consume_transaction_fails_closed_when_decryption_fails():
    tx_id = uuid4()
    pool = _FakePool(
        lambda _q, _p: _FakeCursor(
            {
                "transaction_id": tx_id,
                "code_verifier_ciphertext": "v1:tamperedpayload",
                "nonce_ciphertext": "v1:tamperednonce",
                "key_id": "k1",
            }
        )
    )
    store = PostgresAuthStore(pool, _make_cipher())

    with pytest.raises(AuthStoreError, match="Failed to decrypt consumed OAuth transaction") as exc_info:
        asyncio.run(store.consume_transaction(state="state-x", tx_cookie_token="cookie-x"))
    assert "tamperedpayload" not in str(exc_info.value)


# --- Sessions: create, lookup, revoke ---


def test_session_create_lookup_and_idempotent_revoke():
    now = datetime.now(UTC)
    rows_by_hash: dict[str, dict[str, Any]] = {}

    def handler(query: str, params: tuple[Any, ...]):
        if "INSERT INTO auth_sessions" in query:
            session_id, token_hash, user_id, email, max_age = params
            row = {
                "session_id": session_id,
                "token_hash": token_hash,
                "user_id": user_id,
                "email": email,
                "created_at": now,
                "expires_at": now + timedelta(seconds=max_age),
                "revoked": False,
            }
            rows_by_hash[token_hash] = row
            return _FakeCursor(row)
        if "SELECT session_id, user_id, email, created_at, expires_at" in query:
            (token_hash,) = params
            row = rows_by_hash.get(token_hash)
            if row is None or row["revoked"]:
                return _FakeCursor(None)
            return _FakeCursor(row)
        if "UPDATE auth_sessions" in query:
            (token_hash,) = params
            row = rows_by_hash.get(token_hash)
            if row is None or row["revoked"]:
                return _FakeCursor(None)
            row["revoked"] = True
            return _FakeCursor({"session_id": row["session_id"]})
        raise AssertionError(f"Unexpected query: {query}")

    pool = _FakePool(handler)
    store = PostgresAuthStore(pool, _make_cipher())

    created = asyncio.run(
        store.create_session(user_id="cognito-sub-farmer-1", email="  farmer@example.com ", max_age_seconds=3600)
    )
    assert isinstance(created, CreatedAuthSession)
    assert created.session.user_id == "cognito-sub-farmer-1"
    assert created.session.email == "farmer@example.com"
    assert len(created.raw_token) >= 32
    assert created.raw_token not in repr(created)

    # Blank email normalizes to None without affecting user_id.
    created_no_email = asyncio.run(
        store.create_session(user_id="cognito-sub-farmer-2", email="   ", max_age_seconds=3600)
    )
    assert created_no_email.session.email is None

    # Raw token is never stored; only its SHA-256 hash is stored.
    assert created.raw_token not in rows_by_hash
    assert hash_token(created.raw_token) in rows_by_hash

    resolved = asyncio.run(store.get_session(created.raw_token))
    assert resolved == created.session
    assert asyncio.run(store.get_session("wrong-token")) is None

    # Revocation is idempotent and invalidates subsequent lookups.
    assert asyncio.run(store.revoke_session(created.raw_token)) is True
    assert asyncio.run(store.revoke_session(created.raw_token)) is False
    assert asyncio.run(store.get_session(created.raw_token)) is None

    # Verify SQL enforces revoked_at IS NULL and expires_at > CURRENT_TIMESTAMP.
    select_queries = [q for q, _ in pool.conn.executed if "SELECT session_id" in q]
    assert len(select_queries) == 3
    assert "revoked_at IS NULL" in select_queries[0]
    assert "expires_at > CURRENT_TIMESTAMP" in select_queries[0]


# --- Cleanup SQL and retention policy ---


def test_cleanup_expired_uses_database_time_and_explicit_retention_intervals():
    def handler(query: str, _params):
        if "DELETE FROM auth_transactions" in query:
            return _FakeCursor(rowcount=3)
        if "DELETE FROM auth_sessions" in query:
            return _FakeCursor(rowcount=2)
        raise AssertionError(f"Unexpected query: {query}")

    pool = _FakePool(handler)
    store = PostgresAuthStore(pool, _make_cipher())

    result = asyncio.run(
        store.cleanup_expired(
            consumed_transaction_retention_seconds=1800,
            revoked_session_retention_seconds=43200,
        )
    )
    assert result.transactions_deleted == 3
    assert result.sessions_deleted == 2

    tx_sql, tx_params = pool.conn.executed[0]
    sess_sql, sess_params = pool.conn.executed[1]

    assert "consumed_at IS NULL AND expires_at <= CURRENT_TIMESTAMP" in tx_sql
    assert "consumed_at IS NOT NULL AND consumed_at <= CURRENT_TIMESTAMP - make_interval(secs => %s)" in tx_sql
    assert tx_params == (1800,)

    assert "revoked_at IS NULL AND expires_at <= CURRENT_TIMESTAMP" in sess_sql
    assert "revoked_at IS NOT NULL AND revoked_at <= CURRENT_TIMESTAMP - make_interval(secs => %s)" in sess_sql
    assert sess_params == (43200,)


def test_cleanup_expired_requires_explicit_retention_arguments():
    pool = _FakePool(lambda _q, _p: pytest.fail("Database must not be called when retention arguments are omitted."))
    store = PostgresAuthStore(pool, _make_cipher())

    with pytest.raises(TypeError):
        asyncio.run(store.cleanup_expired())  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        asyncio.run(store.cleanup_expired(consumed_transaction_retention_seconds=60))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        asyncio.run(store.cleanup_expired(revoked_session_retention_seconds=60))  # type: ignore[call-arg]
    assert pool.conn.executed == []


def test_cleanup_expired_retains_active_and_within_retention_records_and_is_idempotent():
    now = datetime.now(UTC)
    tx_rows = [
        {
            "name": "active_unconsumed",
            "expires_at": now + timedelta(minutes=5),
            "consumed_at": None,
        },
        {
            "name": "expired_unconsumed",
            "expires_at": now - timedelta(seconds=1),
            "consumed_at": None,
        },
        {
            "name": "consumed_within_retention_even_after_expiry",
            "expires_at": now - timedelta(minutes=10),
            "consumed_at": now - timedelta(minutes=30),
        },
        {
            "name": "consumed_past_retention",
            "expires_at": now - timedelta(hours=3),
            "consumed_at": now - timedelta(hours=2),
        },
    ]
    sess_rows = [
        {
            "name": "active_unexpired",
            "expires_at": now + timedelta(hours=2),
            "revoked_at": None,
        },
        {
            "name": "expired_unrevoked",
            "expires_at": now - timedelta(seconds=1),
            "revoked_at": None,
        },
        {
            "name": "revoked_within_retention_even_after_expiry",
            "expires_at": now - timedelta(hours=1),
            "revoked_at": now - timedelta(hours=12),
        },
        {
            "name": "revoked_past_retention",
            "expires_at": now + timedelta(hours=4),
            "revoked_at": now - timedelta(hours=36),
        },
    ]

    def handler(query: str, params: tuple[Any, ...]):
        (retention_seconds,) = params
        cutoff = now - timedelta(seconds=retention_seconds)
        if "DELETE FROM auth_transactions" in query:
            assert "consumed_at IS NULL AND expires_at <= CURRENT_TIMESTAMP" in query
            assert "consumed_at IS NOT NULL AND consumed_at <= CURRENT_TIMESTAMP - make_interval(secs => %s)" in query
            kept = [
                r
                for r in tx_rows
                if not (
                    (r["consumed_at"] is None and r["expires_at"] <= now)
                    or (r["consumed_at"] is not None and r["consumed_at"] <= cutoff)
                )
            ]
            deleted = len(tx_rows) - len(kept)
            tx_rows[:] = kept
            return _FakeCursor(rowcount=deleted)
        if "DELETE FROM auth_sessions" in query:
            assert "revoked_at IS NULL AND expires_at <= CURRENT_TIMESTAMP" in query
            assert "revoked_at IS NOT NULL AND revoked_at <= CURRENT_TIMESTAMP - make_interval(secs => %s)" in query
            kept = [
                r
                for r in sess_rows
                if not (
                    (r["revoked_at"] is None and r["expires_at"] <= now)
                    or (r["revoked_at"] is not None and r["revoked_at"] <= cutoff)
                )
            ]
            deleted = len(sess_rows) - len(kept)
            sess_rows[:] = kept
            return _FakeCursor(rowcount=deleted)
        raise AssertionError(f"Unexpected query: {query}")

    pool = _FakePool(handler)
    store = PostgresAuthStore(pool, _make_cipher())

    first = asyncio.run(
        store.cleanup_expired(
            consumed_transaction_retention_seconds=3600,
            revoked_session_retention_seconds=86400,
        )
    )
    assert first.transactions_deleted == 2
    assert first.sessions_deleted == 2
    assert [r["name"] for r in tx_rows] == [
        "active_unconsumed",
        "consumed_within_retention_even_after_expiry",
    ]
    assert [r["name"] for r in sess_rows] == [
        "active_unexpired",
        "revoked_within_retention_even_after_expiry",
    ]

    # Idempotent: repeating cleanup immediately deletes nothing and preserves retained/active rows.
    second = asyncio.run(
        store.cleanup_expired(
            consumed_transaction_retention_seconds=3600,
            revoked_session_retention_seconds=86400,
        )
    )
    assert second.transactions_deleted == 0
    assert second.sessions_deleted == 0
    assert [r["name"] for r in tx_rows] == [
        "active_unconsumed",
        "consumed_within_retention_even_after_expiry",
    ]
    assert [r["name"] for r in sess_rows] == [
        "active_unexpired",
        "revoked_within_retention_even_after_expiry",
    ]


@pytest.mark.parametrize("bad_retention", [-1, -3600, True, False, "60", 1.5, None])
def test_cleanup_expired_rejects_invalid_retention_periods_before_db(bad_retention):
    pool = _FakePool(lambda _q, _p: pytest.fail("Database must not be called for invalid retention."))
    store = PostgresAuthStore(pool, _make_cipher())

    with pytest.raises(ValueError, match="consumed_transaction_retention_seconds"):
        asyncio.run(
            store.cleanup_expired(
                consumed_transaction_retention_seconds=bad_retention,
                revoked_session_retention_seconds=60,
            )
        )
    with pytest.raises(ValueError, match="revoked_session_retention_seconds"):
        asyncio.run(
            store.cleanup_expired(
                consumed_transaction_retention_seconds=60,
                revoked_session_retention_seconds=bad_retention,
            )
        )
    assert pool.conn.executed == []


# --- Error sanitization, repr redaction, and input validation ---


@pytest.mark.parametrize(
    "db_error",
    [
        psycopg.OperationalError("connection failed: postgresql://agrivibe:super-secret-pw@postgres:5432/agrivibe"),
        PoolTimeout("pool timeout for secret-token-xyz"),
        TimeoutError("db timeout"),
    ],
)
def test_database_errors_are_sanitized_without_leaking_secrets(db_error):
    def fail(_q, _p):
        raise db_error

    store = PostgresAuthStore(_FakePool(fail), _make_cipher())
    verifier = generate_code_verifier()

    with pytest.raises(AuthStoreError) as exc_info:
        asyncio.run(
            store.create_transaction(
                state="state-secret",
                tx_cookie_token="cookie-secret",
                code_verifier=verifier,
                nonce="nonce-secret",
                ttl_seconds=600,
            )
        )
    err = str(exc_info.value)
    assert "super-secret-pw" not in err
    assert "secret-token-xyz" not in err
    assert "state-secret" not in err
    assert verifier not in err

    with pytest.raises(AuthStoreError):
        asyncio.run(store.setup())
    with pytest.raises(AuthStoreError):
        asyncio.run(store.get_session("raw-session-token"))
    with pytest.raises(AuthStoreError):
        asyncio.run(store.revoke_session("raw-session-token"))
    with pytest.raises(AuthStoreError):
        asyncio.run(
            store.cleanup_expired(
                consumed_transaction_retention_seconds=3600,
                revoked_session_retention_seconds=86400,
            )
        )


def test_invalid_inputs_are_rejected_before_touching_database():
    pool = _FakePool(lambda _q, _p: pytest.fail("Database must not be called for invalid inputs."))
    store = PostgresAuthStore(pool, _make_cipher())
    valid_verifier = generate_code_verifier()

    with pytest.raises(ValueError):
        PostgresAuthStore(None, _make_cipher())
    with pytest.raises(ValueError):
        asyncio.run(
            store.create_transaction(
                state="",
                tx_cookie_token="c",
                code_verifier=valid_verifier,
                nonce="n",
                ttl_seconds=600,
            )
        )
    with pytest.raises(ValueError):
        asyncio.run(
            store.create_transaction(
                state="s",
                tx_cookie_token="c",
                code_verifier="too-short",
                nonce="n",
                ttl_seconds=600,
            )
        )
    with pytest.raises(ValueError):
        asyncio.run(
            store.create_transaction(
                state="s",
                tx_cookie_token="c",
                code_verifier=valid_verifier,
                nonce="n",
                ttl_seconds=0,
            )
        )
    with pytest.raises(ValueError):
        asyncio.run(store.create_session(user_id=" leading-space", max_age_seconds=3600))
    with pytest.raises(ValueError):
        asyncio.run(store.create_session(user_id="sub-1", max_age_seconds=-1))
    with pytest.raises(ValueError):
        asyncio.run(store.get_session(""))
    with pytest.raises(ValueError):
        asyncio.run(store.revoke_session("   "))

    assert pool.conn.executed == []


@pytest.mark.parametrize(
    "bad_timeout",
    [
        True,
        False,
        "5",
        None,
        object(),
        float("nan"),
        float("inf"),
        float("-inf"),
        0,
        0.0,
        -1,
        -0.5,
        10**400,
    ],
)
def test_init_rejects_invalid_timeout_values(bad_timeout):
    pool = _FakePool(lambda _q, _p: _FakeCursor())
    with pytest.raises(ValueError, match="timeout"):
        PostgresAuthStore(pool, _make_cipher(), timeout=bad_timeout)


@pytest.mark.parametrize("valid_timeout", [1, 5, 0.25, 5.0])
def test_init_accepts_finite_positive_timeout_values(valid_timeout):
    pool = _FakePool(lambda _q, _p: _FakeCursor())
    store = PostgresAuthStore(pool, _make_cipher(), timeout=valid_timeout)
    asyncio.run(store.setup())
    assert pool.timeouts == [float(valid_timeout)]


def test_create_transaction_sanitizes_auth_crypto_error_without_touching_db():
    pool = _FakePool(lambda _q, _p: pytest.fail("Database must not be called when encryption fails."))
    store = PostgresAuthStore(pool, _make_cipher())
    verifier = generate_code_verifier()
    # Unpaired UTF-16 surrogate triggers AuthCryptoError inside AuthSecretCipher.encrypt().
    bad_nonce = "secret-nonce-\ud800-value"

    with pytest.raises(AuthStoreError, match="Failed to encrypt OAuth transaction secrets") as exc_info:
        asyncio.run(
            store.create_transaction(
                state="state-secret",
                tx_cookie_token="cookie-secret",
                code_verifier=verifier,
                nonce=bad_nonce,
                ttl_seconds=600,
            )
        )

    assert exc_info.value.__cause__ is None
    err = str(exc_info.value)
    assert "secret-nonce" not in err
    assert verifier not in err
    assert "UTF-8" not in err
    assert pool.conn.executed == []


def test_create_transaction_sanitizes_unexpected_encryption_backend_error(monkeypatch):
    pool = _FakePool(lambda _q, _p: pytest.fail("Database must not be called when encryption fails."))
    cipher = _make_cipher()
    verifier = generate_code_verifier()

    def boom(_plaintext: str, *, aad: bytes | str):
        raise RuntimeError(f"AESGCM internal failure key=raw-key-material pt={verifier} ct=v1:leakedct")

    monkeypatch.setattr(cipher, "encrypt", boom)
    store = PostgresAuthStore(pool, cipher)

    with pytest.raises(AuthStoreError, match="Failed to encrypt OAuth transaction secrets") as exc_info:
        asyncio.run(
            store.create_transaction(
                state="state-secret",
                tx_cookie_token="cookie-secret",
                code_verifier=verifier,
                nonce="nonce-secret",
                ttl_seconds=600,
            )
        )

    assert exc_info.value.__cause__ is None
    err = str(exc_info.value)
    assert "AESGCM" not in err
    assert "raw-key-material" not in err
    assert verifier not in err
    assert "v1:leakedct" not in err
    assert pool.conn.executed == []


def test_create_transaction_rejects_mismatched_encryption_key_ids_without_touching_db(monkeypatch):
    pool = _FakePool(lambda _q, _p: pytest.fail("Database must not be called when encryption key IDs differ."))
    cipher = _make_cipher()
    verifier = generate_code_verifier()
    responses = iter(
        [
            EncryptedValue(key_id="k1", ciphertext="v1:verifierct"),
            EncryptedValue(key_id="k2", ciphertext="v1:noncect"),
        ]
    )

    monkeypatch.setattr(cipher, "encrypt", lambda _pt, *, aad: next(responses))
    store = PostgresAuthStore(pool, cipher)

    with pytest.raises(AuthStoreError, match="Failed to encrypt OAuth transaction secrets") as exc_info:
        asyncio.run(
            store.create_transaction(
                state="state-secret",
                tx_cookie_token="cookie-secret",
                code_verifier=verifier,
                nonce="nonce-secret",
                ttl_seconds=600,
            )
        )

    err = str(exc_info.value)
    assert "k1" not in err
    assert "k2" not in err
    assert "verifierct" not in err
    assert "noncect" not in err
    assert pool.conn.executed == []


def test_dataclass_reprs_mask_sensitive_fields():
    tx = ConsumedOAuthTransaction(transaction_id=uuid4(), code_verifier="secret-ver", nonce="secret-nonce")
    assert "secret-ver" not in repr(tx)
    assert "secret-nonce" not in repr(tx)

    now = datetime.now(UTC)
    sess = CreatedAuthSession(
        session=AuthSession(session_id=uuid4(), user_id="sub-1", created_at=now, expires_at=now),
        raw_token="secret-raw-cookie-token",
    )
    assert "secret-raw-cookie-token" not in repr(sess)


def test_claim_or_verify_thread_uses_atomic_upsert_and_enforces_owner():
    owners: dict[str, str] = {}

    def handler(query: str, params: tuple[Any, ...]):
        assert "INSERT INTO chat_threads" in query
        assert "ON CONFLICT (thread_id) DO UPDATE" in query
        thread_id, user_id = params
        owner = owners.setdefault(thread_id, user_id)
        return _FakeCursor({"owner_user_id": owner})

    store = PostgresAuthStore(_FakePool(handler), _make_cipher())

    assert asyncio.run(store.claim_or_verify_thread(thread_id="thread-1", user_id="sub-alice")) is True
    assert asyncio.run(store.claim_or_verify_thread(thread_id="thread-1", user_id="sub-alice")) is True
    assert asyncio.run(store.claim_or_verify_thread(thread_id="thread-1", user_id="sub-bob")) is False
