"""Real PostgreSQL 17 integration tests for PostgresAuthStore (Case 4, Phase 2B-2B)."""

from __future__ import annotations

import asyncio

import pytest

from agrivibe.auth.crypto import AuthSecretCipher
from agrivibe.auth.pkce import generate_code_verifier, generate_nonce, generate_opaque_token, generate_state, hash_token
from agrivibe.auth.store import AuthStoreError, ConsumedOAuthTransaction, PostgresAuthStore
from agrivibe.db.postgres import database_resources
from tests.postgres_helpers import extract_test_schema, isolated_postgres_schema

_KEY_0 = bytes(range(32))
_KEY_1 = bytes(range(32, 64))

_AUTH_TABLES = frozenset({"auth_transactions", "auth_sessions", "chat_threads"})
_AUTH_INDEXES = frozenset(
    {
        "auth_transactions_expires_at_idx",
        "auth_transactions_consumed_at_idx",
        "auth_sessions_user_id_idx",
        "auth_sessions_expires_at_idx",
        "auth_sessions_revoked_at_idx",
        "chat_threads_owner_user_id_idx",
        "chat_threads_owner_updated_idx",
        "chat_threads_deleting_at_idx",
    }
)


def _make_cipher(
    *,
    active_key_id: str = "k1",
    active_key: bytes = _KEY_1,
    previous_keys: dict[str, bytes] | None = None,
) -> AuthSecretCipher:
    return AuthSecretCipher(
        active_key_id=active_key_id,
        active_key=active_key,
        previous_keys=previous_keys,
    )


# --- A. Schema isolation ---


@pytest.mark.postgres
def test_auth_store_schema_isolation_and_public_safety():
    """Auth tables/indexes live only in isolated schemas, never in public, and schemas stay isolated."""
    with isolated_postgres_schema() as url_a, isolated_postgres_schema() as url_b:
        schema_a = extract_test_schema(url_a)
        schema_b = extract_test_schema(url_b)
        assert schema_a != schema_b

        async def run():
            cipher = _make_cipher()
            raw_state = generate_state()
            raw_cookie = generate_opaque_token()
            verifier = generate_code_verifier()
            nonce = generate_nonce()

            async with (
                database_resources(url_a) as (pool_a, _store_a, _cp_a),
                database_resources(url_b) as (pool_b, _store_b, _cp_b),
            ):
                auth_a = PostgresAuthStore(pool_a, cipher)
                auth_b = PostgresAuthStore(pool_b, cipher)
                await auth_a.setup()
                await auth_b.setup()

                for pool, schema in ((pool_a, schema_a), (pool_b, schema_b)):
                    async with pool.connection() as conn:
                        t_cur = await conn.execute(
                            "SELECT table_name FROM information_schema.tables WHERE table_schema = %s",
                            (schema,),
                        )
                        schema_tables = {row["table_name"] for row in await t_cur.fetchall()}

                        i_cur = await conn.execute(
                            "SELECT indexname FROM pg_indexes WHERE schemaname = %s",
                            (schema,),
                        )
                        schema_indexes = {row["indexname"] for row in await i_cur.fetchall()}

                        pub_t_cur = await conn.execute(
                            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'",
                        )
                        public_tables = {row["table_name"] for row in await pub_t_cur.fetchall()}

                        pub_i_cur = await conn.execute(
                            "SELECT indexname FROM pg_indexes WHERE schemaname = 'public'",
                        )
                        public_indexes = {row["indexname"] for row in await pub_i_cur.fetchall()}

                    assert _AUTH_TABLES.issubset(schema_tables)
                    assert _AUTH_INDEXES.issubset(schema_indexes)
                    assert _AUTH_TABLES.isdisjoint(public_tables)
                    assert _AUTH_INDEXES.isdisjoint(public_indexes)

                # Records created in schema A must not be visible in schema B.
                await auth_a.create_transaction(
                    state=raw_state,
                    tx_cookie_token=raw_cookie,
                    code_verifier=verifier,
                    nonce=nonce,
                    ttl_seconds=600,
                )
                created_session = await auth_a.create_session(user_id="farmer-schema-a", max_age_seconds=3600)

                assert await auth_b.consume_transaction(state=raw_state, tx_cookie_token=raw_cookie) is None
                assert await auth_b.get_session(created_session.raw_token) is None

                # Schema A still resolves its own transaction and session.
                consumed_a = await auth_a.consume_transaction(state=raw_state, tx_cookie_token=raw_cookie)
                assert consumed_a is not None
                resolved_a = await auth_a.get_session(created_session.raw_token)
                assert resolved_a is not None
                assert resolved_a.user_id == "farmer-schema-a"

            assert pool_a.closed is True
            assert pool_b.closed is True

        asyncio.run(run())


# --- B. Transaction persistence across recreated pools ---


@pytest.mark.postgres
def test_auth_transaction_persists_across_recreated_pool(postgres_schema_url):
    """OAuth transactions survive closing and recreating the PostgreSQL connection pool."""

    async def run():
        cipher = _make_cipher()
        raw_state = generate_state()
        raw_cookie = generate_opaque_token()
        verifier = generate_code_verifier()
        nonce = generate_nonce()

        async with database_resources(postgres_schema_url) as (pool_a, _store_a, _cp_a):
            auth_a = PostgresAuthStore(pool_a, cipher)
            await auth_a.setup()
            created = await auth_a.create_transaction(
                state=raw_state,
                tx_cookie_token=raw_cookie,
                code_verifier=verifier,
                nonce=nonce,
                ttl_seconds=600,
            )
            del auth_a

        assert pool_a.closed is True

        async with database_resources(postgres_schema_url) as (pool_b, _store_b, _cp_b):
            auth_b = PostgresAuthStore(pool_b, cipher)
            consumed = await auth_b.consume_transaction(state=raw_state, tx_cookie_token=raw_cookie)
            assert consumed is not None
            assert consumed.transaction_id == created.transaction_id
            assert consumed.code_verifier == verifier, "Decrypted code_verifier did not match original."
            assert consumed.nonce == nonce, "Decrypted nonce did not match original."

            replay = await auth_b.consume_transaction(state=raw_state, tx_cookie_token=raw_cookie)
            assert replay is None

    asyncio.run(run())


# --- C. Hashing and encryption at rest ---


@pytest.mark.postgres
def test_auth_store_hashes_tokens_and_encrypts_secrets_in_postgres(postgres_schema_url):
    """Persisted PostgreSQL rows store only token hashes and versioned ciphertexts, never plaintext secrets."""

    async def run():
        cipher = _make_cipher(active_key_id="k1", active_key=_KEY_1)
        raw_state = generate_state()
        raw_cookie = generate_opaque_token()
        verifier = generate_code_verifier()
        nonce = generate_nonce()

        async with database_resources(postgres_schema_url) as (pool, _store, _cp):
            auth = PostgresAuthStore(pool, cipher)
            await auth.setup()

            tx = await auth.create_transaction(
                state=raw_state,
                tx_cookie_token=raw_cookie,
                code_verifier=verifier,
                nonce=nonce,
                ttl_seconds=600,
            )
            created_sess = await auth.create_session(user_id="farmer-at-rest", max_age_seconds=3600)

            async with pool.connection() as conn:
                tx_cur = await conn.execute(
                    """
                    SELECT transaction_id, state_hash, tx_cookie_hash,
                           code_verifier_ciphertext, nonce_ciphertext, key_id
                    FROM auth_transactions
                    WHERE transaction_id = %s
                    """,
                    (tx.transaction_id,),
                )
                tx_row = await tx_cur.fetchone()

                sess_cur = await conn.execute(
                    """
                    SELECT session_id, token_hash, user_id
                    FROM auth_sessions
                    WHERE session_id = %s
                    """,
                    (created_sess.session.session_id,),
                )
                sess_row = await sess_cur.fetchone()

            assert tx_row is not None
            assert sess_row is not None

            assert tx_row["state_hash"] == hash_token(raw_state), "state_hash did not match expected SHA-256."
            assert tx_row["tx_cookie_hash"] == hash_token(raw_cookie), "tx_cookie_hash did not match expected SHA-256."
            assert sess_row["token_hash"] == hash_token(created_sess.raw_token), (
                "session token_hash did not match expected SHA-256."
            )
            assert tx_row["key_id"] == "k1"

            assert tx_row["code_verifier_ciphertext"].startswith("v1:")
            assert tx_row["nonce_ciphertext"].startswith("v1:")
            assert tx_row["code_verifier_ciphertext"] != verifier, "code_verifier was stored in plaintext."
            assert tx_row["nonce_ciphertext"] != nonce, "nonce was stored in plaintext."

            tx_values = " ".join(str(v) for v in tx_row.values())
            sess_values = " ".join(str(v) for v in sess_row.values())
            assert raw_state not in tx_values, "Raw OAuth state leaked into persisted transaction row."
            assert raw_cookie not in tx_values, "Raw tx cookie leaked into persisted transaction row."
            assert verifier not in tx_values, "Plaintext code_verifier leaked into persisted transaction row."
            assert nonce not in tx_values, "Plaintext nonce leaked into persisted transaction row."
            assert created_sess.raw_token not in sess_values, "Raw session token leaked into persisted session row."

    asyncio.run(run())


# --- D. Atomic consumption under concurrency ---


@pytest.mark.postgres
def test_consume_transaction_atomic_under_five_concurrent_consumers(postgres_schema_url):
    """Exactly one of five concurrent consumers succeeds; the other four receive None."""

    async def run():
        cipher = _make_cipher()
        raw_state = generate_state()
        raw_cookie = generate_opaque_token()
        verifier = generate_code_verifier()
        nonce = generate_nonce()

        async with database_resources(postgres_schema_url, min_size=5, max_size=10) as (pool, _store, _cp):
            auth = PostgresAuthStore(pool, cipher)
            await auth.setup()
            created = await auth.create_transaction(
                state=raw_state,
                tx_cookie_token=raw_cookie,
                code_verifier=verifier,
                nonce=nonce,
                ttl_seconds=600,
            )

            results = await asyncio.gather(
                *(auth.consume_transaction(state=raw_state, tx_cookie_token=raw_cookie) for _ in range(5))
            )

            winners = [r for r in results if isinstance(r, ConsumedOAuthTransaction)]
            losers = [r for r in results if r is None]
            assert len(winners) == 1
            assert len(losers) == 4
            assert winners[0].transaction_id == created.transaction_id
            assert winners[0].code_verifier == verifier, "Winning consumer decrypted wrong code_verifier."
            assert winners[0].nonce == nonce, "Winning consumer decrypted wrong nonce."

    asyncio.run(run())


# --- E. Expiry and cookie binding ---


@pytest.mark.postgres
def test_transaction_expiry_and_cookie_binding(postgres_schema_url):
    """Mismatched cookies and expired transactions cannot consume; valid cookies still succeed."""

    async def run():
        cipher = _make_cipher()
        valid_state = generate_state()
        valid_cookie = generate_opaque_token()
        wrong_cookie = generate_opaque_token()
        valid_verifier = generate_code_verifier()
        valid_nonce = generate_nonce()

        expired_state = generate_state()
        expired_cookie = generate_opaque_token()
        expired_verifier = generate_code_verifier()
        expired_nonce = generate_nonce()

        async with database_resources(postgres_schema_url) as (pool, _store, _cp):
            auth = PostgresAuthStore(pool, cipher)
            await auth.setup()

            tx_valid = await auth.create_transaction(
                state=valid_state,
                tx_cookie_token=valid_cookie,
                code_verifier=valid_verifier,
                nonce=valid_nonce,
                ttl_seconds=600,
            )
            tx_expired = await auth.create_transaction(
                state=expired_state,
                tx_cookie_token=expired_cookie,
                code_verifier=expired_verifier,
                nonce=expired_nonce,
                ttl_seconds=600,
            )

            # Wrong transaction cookie fails and leaves the valid transaction unconsumed.
            assert await auth.consume_transaction(state=valid_state, tx_cookie_token=wrong_cookie) is None
            consumed = await auth.consume_transaction(state=valid_state, tx_cookie_token=valid_cookie)
            assert consumed is not None
            assert consumed.transaction_id == tx_valid.transaction_id

            # Backdate both created_at and expires_at (preserving expires_at > created_at CHECK).
            async with pool.connection() as conn:
                await conn.execute(
                    """
                    UPDATE auth_transactions
                    SET created_at = CURRENT_TIMESTAMP - INTERVAL '20 minutes',
                        expires_at = CURRENT_TIMESTAMP - INTERVAL '10 minutes'
                    WHERE transaction_id = %s
                    """,
                    (tx_expired.transaction_id,),
                )

            assert await auth.consume_transaction(state=expired_state, tx_cookie_token=expired_cookie) is None

            async with pool.connection() as conn:
                cur = await conn.execute(
                    "SELECT consumed_at FROM auth_transactions WHERE transaction_id = %s",
                    (tx_expired.transaction_id,),
                )
                row = await cur.fetchone()
            assert row is not None
            assert row["consumed_at"] is None

    asyncio.run(run())


# --- F. Encryption key rotation and unavailable old key ---


@pytest.mark.postgres
def test_transaction_encryption_key_rotation_and_missing_old_key(postgres_schema_url):
    """Rotated ciphers decrypt old transactions; missing old keys fail closed and stay consumed."""

    async def run():
        cipher_k0 = _make_cipher(active_key_id="k0", active_key=_KEY_0)
        cipher_k1_rotated = _make_cipher(active_key_id="k1", active_key=_KEY_1, previous_keys={"k0": _KEY_0})
        cipher_k1_only = _make_cipher(active_key_id="k1", active_key=_KEY_1)

        state_ok = generate_state()
        cookie_ok = generate_opaque_token()
        verifier_ok = generate_code_verifier()
        nonce_ok = generate_nonce()

        state_missing = generate_state()
        cookie_missing = generate_opaque_token()
        verifier_missing = generate_code_verifier()
        nonce_missing = generate_nonce()

        # Pool A: persist both transactions with original key k0.
        async with database_resources(postgres_schema_url) as (pool_a, _store_a, _cp_a):
            auth_a = PostgresAuthStore(pool_a, cipher_k0)
            await auth_a.setup()
            tx_ok = await auth_a.create_transaction(
                state=state_ok,
                tx_cookie_token=cookie_ok,
                code_verifier=verifier_ok,
                nonce=nonce_ok,
                ttl_seconds=600,
            )
            tx_missing = await auth_a.create_transaction(
                state=state_missing,
                tx_cookie_token=cookie_missing,
                code_verifier=verifier_missing,
                nonce=nonce_missing,
                ttl_seconds=600,
            )
            del auth_a

        assert pool_a.closed is True

        # Pool B: rotated cipher (active k1 + previous k0) decrypts tx_ok cleanly.
        async with database_resources(postgres_schema_url) as (pool_b, _store_b, _cp_b):
            auth_b = PostgresAuthStore(pool_b, cipher_k1_rotated)
            consumed = await auth_b.consume_transaction(state=state_ok, tx_cookie_token=cookie_ok)
            assert consumed is not None
            assert consumed.transaction_id == tx_ok.transaction_id
            assert consumed.code_verifier == verifier_ok, "Rotated cipher failed to decrypt code_verifier."
            assert consumed.nonce == nonce_ok, "Rotated cipher failed to decrypt nonce."

        # Pool C: cipher with only k1 fails closed when old key k0 is unavailable.
        async with database_resources(postgres_schema_url) as (pool_c, _store_c, _cp_c):
            auth_c_missing = PostgresAuthStore(pool_c, cipher_k1_only)
            with pytest.raises(AuthStoreError, match="Failed to decrypt consumed OAuth transaction") as exc_info:
                await auth_c_missing.consume_transaction(state=state_missing, tx_cookie_token=cookie_missing)
            err = str(exc_info.value)
            assert "k0" not in err
            assert "v1:" not in err

            # Verify row is marked consumed in PostgreSQL (fail closed).
            async with pool_c.connection() as conn:
                cur = await conn.execute(
                    "SELECT consumed_at FROM auth_transactions WHERE transaction_id = %s",
                    (tx_missing.transaction_id,),
                )
                row = await cur.fetchone()
            assert row is not None
            assert row["consumed_at"] is not None

            # Even after restoring k0, the failed-closed transaction cannot be consumed again.
            auth_c_restored = PostgresAuthStore(pool_c, cipher_k1_rotated)
            assert await auth_c_restored.consume_transaction(state=state_missing, tx_cookie_token=cookie_missing) is None

    asyncio.run(run())


# --- G. Session persistence, lifecycle, and farmer isolation ---


@pytest.mark.postgres
def test_session_persistence_lifecycle_and_farmer_isolation(postgres_schema_url):
    """Sessions persist across pool recreation, isolate farmers, revoke idempotently, and honor expiry."""

    async def run():
        cipher = _make_cipher()

        async with database_resources(postgres_schema_url) as (pool_a, _store_a, _cp_a):
            auth_a = PostgresAuthStore(pool_a, cipher)
            await auth_a.setup()
            created_1 = await auth_a.create_session(user_id="cognito-sub-farmer-1", max_age_seconds=3600)
            created_2 = await auth_a.create_session(user_id="cognito-sub-farmer-2", max_age_seconds=3600)
            del auth_a

        assert pool_a.closed is True

        async with database_resources(postgres_schema_url) as (pool_b, _store_b, _cp_b):
            auth_b = PostgresAuthStore(pool_b, cipher)

            resolved_1 = await auth_b.get_session(created_1.raw_token)
            resolved_2 = await auth_b.get_session(created_2.raw_token)
            assert resolved_1 == created_1.session
            assert resolved_2 == created_2.session
            assert resolved_1 is not None and resolved_1.user_id == "cognito-sub-farmer-1"
            assert resolved_2 is not None and resolved_2.user_id == "cognito-sub-farmer-2"
            assert await auth_b.get_session(generate_opaque_token()) is None

            # Revocation is idempotent and affects only the target session.
            assert await auth_b.revoke_session(created_1.raw_token) is True
            assert await auth_b.revoke_session(created_1.raw_token) is False
            assert await auth_b.get_session(created_1.raw_token) is None
            assert await auth_b.get_session(created_2.raw_token) == created_2.session

            # Backdate farmer 2's session (preserving expires_at > created_at CHECK) to test expiry.
            async with pool_b.connection() as conn:
                await conn.execute(
                    """
                    UPDATE auth_sessions
                    SET created_at = CURRENT_TIMESTAMP - INTERVAL '2 hours',
                        expires_at = CURRENT_TIMESTAMP - INTERVAL '1 hour'
                    WHERE session_id = %s
                    """,
                    (created_2.session.session_id,),
                )

            assert await auth_b.get_session(created_2.raw_token) is None

    asyncio.run(run())


# --- H. Cleanup and explicit retention ---


@pytest.mark.postgres
def test_cleanup_expired_respects_explicit_retention_periods(postgres_schema_url):
    """Cleanup deletes only eligible expired/past-retention rows, is idempotent, and protects active rows."""

    async def run():
        cipher = _make_cipher()

        async with database_resources(postgres_schema_url) as (pool, _store, _cp):
            auth = PostgresAuthStore(pool, cipher)
            await auth.setup()

            # Create 4 transactions covering all lifecycle states.
            tx_active = await auth.create_transaction(
                state=generate_state(),
                tx_cookie_token=generate_opaque_token(),
                code_verifier=generate_code_verifier(),
                nonce=generate_nonce(),
                ttl_seconds=600,
            )
            tx_expired = await auth.create_transaction(
                state=generate_state(),
                tx_cookie_token=generate_opaque_token(),
                code_verifier=generate_code_verifier(),
                nonce=generate_nonce(),
                ttl_seconds=600,
            )
            s_recent, c_recent = generate_state(), generate_opaque_token()
            tx_recent_consumed = await auth.create_transaction(
                state=s_recent,
                tx_cookie_token=c_recent,
                code_verifier=generate_code_verifier(),
                nonce=generate_nonce(),
                ttl_seconds=600,
            )
            assert await auth.consume_transaction(state=s_recent, tx_cookie_token=c_recent) is not None

            s_old, c_old = generate_state(), generate_opaque_token()
            tx_old_consumed = await auth.create_transaction(
                state=s_old,
                tx_cookie_token=c_old,
                code_verifier=generate_code_verifier(),
                nonce=generate_nonce(),
                ttl_seconds=600,
            )
            assert await auth.consume_transaction(state=s_old, tx_cookie_token=c_old) is not None

            # Create 4 sessions covering all lifecycle states.
            sess_active = await auth.create_session(user_id="farmer-active", max_age_seconds=3600)
            sess_expired = await auth.create_session(user_id="farmer-expired", max_age_seconds=3600)
            sess_recent_revoked = await auth.create_session(user_id="farmer-recent-revoked", max_age_seconds=3600)
            assert await auth.revoke_session(sess_recent_revoked.raw_token) is True
            sess_old_revoked = await auth.create_session(user_id="farmer-old-revoked", max_age_seconds=3600)
            assert await auth.revoke_session(sess_old_revoked.raw_token) is True

            # Deterministic timestamp setup respecting expires_at > created_at CHECK constraints.
            async with pool.connection() as conn:
                await conn.execute(
                    """
                    UPDATE auth_transactions
                    SET created_at = CURRENT_TIMESTAMP - INTERVAL '20 minutes',
                        expires_at = CURRENT_TIMESTAMP - INTERVAL '10 minutes'
                    WHERE transaction_id = %s
                    """,
                    (tx_expired.transaction_id,),
                )
                # Recently consumed (10m ago) even though expires_at has passed: must be retained under 3600s.
                await conn.execute(
                    """
                    UPDATE auth_transactions
                    SET created_at = CURRENT_TIMESTAMP - INTERVAL '40 minutes',
                        expires_at = CURRENT_TIMESTAMP - INTERVAL '30 minutes',
                        consumed_at = CURRENT_TIMESTAMP - INTERVAL '10 minutes'
                    WHERE transaction_id = %s
                    """,
                    (tx_recent_consumed.transaction_id,),
                )
                await conn.execute(
                    """
                    UPDATE auth_transactions
                    SET created_at = CURRENT_TIMESTAMP - INTERVAL '3 hours',
                        expires_at = CURRENT_TIMESTAMP - INTERVAL '2 hours 50 minutes',
                        consumed_at = CURRENT_TIMESTAMP - INTERVAL '2 hours'
                    WHERE transaction_id = %s
                    """,
                    (tx_old_consumed.transaction_id,),
                )

                await conn.execute(
                    """
                    UPDATE auth_sessions
                    SET created_at = CURRENT_TIMESTAMP - INTERVAL '2 hours',
                        expires_at = CURRENT_TIMESTAMP - INTERVAL '1 hour'
                    WHERE session_id = %s
                    """,
                    (sess_expired.session.session_id,),
                )
                # Recently revoked (12h ago) even though expires_at has passed: must be retained under 86400s.
                await conn.execute(
                    """
                    UPDATE auth_sessions
                    SET created_at = CURRENT_TIMESTAMP - INTERVAL '14 hours',
                        expires_at = CURRENT_TIMESTAMP - INTERVAL '13 hours',
                        revoked_at = CURRENT_TIMESTAMP - INTERVAL '12 hours'
                    WHERE session_id = %s
                    """,
                    (sess_recent_revoked.session.session_id,),
                )
                await conn.execute(
                    """
                    UPDATE auth_sessions
                    SET created_at = CURRENT_TIMESTAMP - INTERVAL '40 hours',
                        expires_at = CURRENT_TIMESTAMP - INTERVAL '38 hours',
                        revoked_at = CURRENT_TIMESTAMP - INTERVAL '36 hours'
                    WHERE session_id = %s
                    """,
                    (sess_old_revoked.session.session_id,),
                )

            # First cleanup with explicit retention (1h consumed tx, 24h revoked session).
            first = await auth.cleanup_expired(
                consumed_transaction_retention_seconds=3600,
                revoked_session_retention_seconds=86400,
            )
            assert first.transactions_deleted == 2
            assert first.sessions_deleted == 2

            async with pool.connection() as conn:
                tx_ids = {
                    row["transaction_id"]
                    for row in await (await conn.execute("SELECT transaction_id FROM auth_transactions")).fetchall()
                }
                sess_ids = {
                    row["session_id"]
                    for row in await (await conn.execute("SELECT session_id FROM auth_sessions")).fetchall()
                }

            assert tx_ids == {tx_active.transaction_id, tx_recent_consumed.transaction_id}
            assert sess_ids == {sess_active.session.session_id, sess_recent_revoked.session.session_id}

            # Idempotent second run with same retention deletes nothing.
            second = await auth.cleanup_expired(
                consumed_transaction_retention_seconds=3600,
                revoked_session_retention_seconds=86400,
            )
            assert second.transactions_deleted == 0
            assert second.sessions_deleted == 0

            # Zero retention removes remaining consumed/revoked records while keeping active unexpired rows.
            third = await auth.cleanup_expired(
                consumed_transaction_retention_seconds=0,
                revoked_session_retention_seconds=0,
            )
            assert third.transactions_deleted == 1
            assert third.sessions_deleted == 1

            async with pool.connection() as conn:
                tx_ids_final = {
                    row["transaction_id"]
                    for row in await (await conn.execute("SELECT transaction_id FROM auth_transactions")).fetchall()
                }
                sess_ids_final = {
                    row["session_id"]
                    for row in await (await conn.execute("SELECT session_id FROM auth_sessions")).fetchall()
                }

            assert tx_ids_final == {tx_active.transaction_id}
            assert sess_ids_final == {sess_active.session.session_id}

    asyncio.run(run())


@pytest.mark.postgres
def test_auth_session_email_persistence_and_legacy_schema_migration():
    """Idempotent email column migration preserves legacy sessions and persists verified emails across restarts."""
    with isolated_postgres_schema() as url:

        async def run():
            cipher = _make_cipher()
            legacy_raw_token = generate_opaque_token()
            legacy_token_hash = hash_token(legacy_raw_token)

            # Simulate a pre-migration auth_sessions table without the email column.
            async with database_resources(url) as (pool, _, _):
                async with pool.connection() as conn:
                    await conn.execute(
                        """
                        CREATE TABLE auth_sessions (
                            session_id TEXT PRIMARY KEY,
                            token_hash TEXT NOT NULL UNIQUE,
                            user_id TEXT NOT NULL,
                            created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                            expires_at TIMESTAMPTZ NOT NULL,
                            revoked_at TIMESTAMPTZ NULL
                        )
                        """
                    )
                    await conn.execute(
                        """
                        INSERT INTO auth_sessions (session_id, token_hash, user_id, expires_at)
                        VALUES (%s, %s, %s, CURRENT_TIMESTAMP + INTERVAL '1 hour')
                        """,
                        ("legacy-session-1", legacy_token_hash, "legacy-farmer"),
                    )

                auth = PostgresAuthStore(pool, cipher)
                await auth.setup()
                await auth.setup()  # idempotent migration

                legacy_session = await auth.get_session(legacy_raw_token)
                assert legacy_session is not None
                assert legacy_session.user_id == "legacy-farmer"
                assert legacy_session.email is None

                alice = await auth.create_session(
                    user_id="farmer-alice",
                    email="  alice@example.com  ",
                    max_age_seconds=3600,
                )
                blank = await auth.create_session(
                    user_id="farmer-blank",
                    email="   ",
                    max_age_seconds=3600,
                )
                assert alice.session.email == "alice@example.com"
                assert blank.session.email is None

            # Verify persistence across a fresh connection pool (simulated restart).
            async with database_resources(url) as (pool, _, _):
                auth = PostgresAuthStore(pool, cipher)

                alice_after = await auth.get_session(alice.raw_token)
                assert alice_after is not None
                assert alice_after.user_id == "farmer-alice"
                assert alice_after.email == "alice@example.com"

                blank_after = await auth.get_session(blank.raw_token)
                assert blank_after is not None
                assert blank_after.user_id == "farmer-blank"
                assert blank_after.email is None

                legacy_after = await auth.get_session(legacy_raw_token)
                assert legacy_after is not None
                assert legacy_after.user_id == "legacy-farmer"
                assert legacy_after.email is None

        asyncio.run(run())
