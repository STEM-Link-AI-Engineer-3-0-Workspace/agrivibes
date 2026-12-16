"""Tests for Phase 4.1: OAuth callback access-log redaction and periodic auth cleanup."""

from __future__ import annotations

import asyncio
import base64
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace

import psycopg
import pytest
from fastapi import FastAPI
from psycopg_pool import PoolClosed, PoolTimeout
from pydantic import ValidationError
from uvicorn.logging import AccessFormatter

from agrivibe import main
from agrivibe.auth.crypto import AuthSecretCipher
from agrivibe.auth.store import AuthCleanupResult, AuthStoreError, PostgresAuthStore
from agrivibe.config import Settings
from tests.fakes import load_fake_fieldsat
from tests.test_database_lifecycle import FakeLangGraphBackend, FakePool, TEST_DB_URL

_TEST_ENC_KEY = base64.urlsafe_b64encode(bytes(range(32))).decode("ascii")


def _auth_enabled_settings(*, cleanup_interval: int = 300) -> Settings:
    return Settings(
        _env_file=None,
        openai_api_key="test-key",
        pinecone_api_key="test-key",
        database_url=TEST_DB_URL,
        auth_enabled=True,
        cognito_region="ap-southeast-2",
        cognito_user_pool_id="ap-southeast-2_Hardening1",
        cognito_client_id="hardening-client",
        cognito_domain="https://agrivibe-test.auth.ap-southeast-2.amazoncognito.com",
        cognito_redirect_uri="http://localhost:8000/auth/callback",
        auth_public_origin="http://localhost:8000",
        auth_frontend_url="http://localhost:7860",
        auth_cookie_secure=False,
        auth_cookie_same_site="lax",
        auth_session_max_age=3600,
        auth_transaction_ttl=600,
        auth_cleanup_interval_seconds=cleanup_interval,
        auth_encryption_key_id="k1",
        auth_encryption_key=_TEST_ENC_KEY,
    )


# --- Task A: OAuth callback access-log redaction ---


def test_uvicorn_access_filter_is_installed_idempotently():
    access_logger = logging.getLogger("uvicorn.access")
    main.install_oauth_callback_log_filter(access_logger)
    main.install_oauth_callback_log_filter(access_logger)
    matching = [f for f in access_logger.filters if isinstance(f, main.OAuthCallbackRedactionFilter)]
    assert len(matching) == 1


def test_uvicorn_access_formatter_redacts_oauth_callback_query_params():
    redactor = main.OAuthCallbackRedactionFilter()
    formatter = AccessFormatter(fmt='%(client_addr)s - "%(request_line)s" %(status_code)s', use_colors=False)

    record = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='%s - "%s %s HTTP/%s" %d',
        args=("127.0.0.1:51234", "GET", "/auth/callback?code=SECRET_CODE_123&state=SECRET_STATE_456", "1.1", 302),
        exc_info=None,
    )
    assert redactor.filter(record) is True
    formatted = formatter.format(record)

    assert "/auth/callback?[REDACTED]" in formatted
    assert "SECRET_CODE_123" not in formatted
    assert "SECRET_STATE_456" not in formatted
    assert "302" in formatted


def test_access_filter_preserves_ordinary_paths_and_redacts_preformatted_msg_and_dict_args():
    redactor = main.OAuthCallbackRedactionFilter()
    formatter = AccessFormatter(fmt='%(client_addr)s - "%(request_line)s" %(status_code)s', use_colors=False)

    # Ordinary path remains readable.
    normal = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='%s - "%s %s HTTP/%s" %d',
        args=("127.0.0.1:51234", "GET", "/health?check=1", "1.1", 200),
        exc_info=None,
    )
    assert redactor.filter(normal) is True
    assert "/health?check=1" in formatter.format(normal)

    # Pre-formatted msg string without args.
    preformatted = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='127.0.0.1 - "GET /auth/callback?code=RAW_CODE&state=RAW_STATE HTTP/1.1" 302',
        args=(),
        exc_info=None,
    )
    assert redactor.filter(preformatted) is True
    msg_out = preformatted.getMessage()
    assert "/auth/callback?[REDACTED]" in msg_out
    assert "RAW_CODE" not in msg_out
    assert "RAW_STATE" not in msg_out

    # Dict-style args (LogRecord unwraps a 1-tuple mapping into record.args).
    dict_rec = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="GET %(path)s",
        args=({"path": "/auth/callback?error=access_denied&state=DICT_STATE"},),
        exc_info=None,
    )
    assert redactor.filter(dict_rec) is True
    dict_out = dict_rec.getMessage()
    assert "/auth/callback?[REDACTED]" in dict_out
    assert "DICT_STATE" not in dict_out


@pytest.mark.parametrize(
    "msg, args",
    [
        (object(), None),
        ("%s", (12345,)),
        ("plain", None),
    ],
)
def test_access_filter_handles_malformed_or_unexpected_records_safely(msg, args):
    redactor = main.OAuthCallbackRedactionFilter()
    record = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=msg,
        args=args,
        exc_info=None,
    )
    assert redactor.filter(record) is True


# --- Task B: Periodic authentication cleanup ---


def test_cleanup_loop_invokes_with_retention_retries_transient_errors_and_never_overlaps(caplog):
    calls: list[tuple[int, int]] = []
    active = 0
    max_active = 0
    done_event = asyncio.Event()

    class _FakeCleanupStore:
        async def cleanup_expired(
            self,
            *,
            consumed_transaction_retention_seconds: int,
            revoked_session_retention_seconds: int,
        ) -> AuthCleanupResult:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            calls.append((consumed_transaction_retention_seconds, revoked_session_retention_seconds))
            try:
                # Deliberately slower than interval_seconds (0.005s) to prove no overlap.
                await asyncio.sleep(0.02)
                if len(calls) == 1:
                    raise AuthStoreError("Failed to clean up expired authentication records.")
                if len(calls) >= 3:
                    done_event.set()
                return AuthCleanupResult(transactions_deleted=1, sessions_deleted=2)
            finally:
                active -= 1

    async def run():
        with caplog.at_level("WARNING", logger="agrivibe.main"):
            task = asyncio.create_task(
                main._run_auth_cleanup_loop(
                    _FakeCleanupStore(),  # type: ignore[arg-type]
                    interval_seconds=0.005,
                )
            )
            await asyncio.wait_for(done_event.wait(), timeout=2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run())
    assert len(calls) >= 3
    assert max_active == 1
    assert all(
        pair == (main.AUTH_CONSUMED_TRANSACTION_RETENTION_SECONDS, main.AUTH_REVOKED_SESSION_RETENTION_SECONDS)
        for pair in calls
    )
    assert "Periodic authentication cleanup failed; will retry on next interval." in caplog.text


def test_lifespan_starts_and_cancels_cleanup_task_only_when_auth_enabled(monkeypatch):
    fake_pool = FakePool(conninfo=TEST_DB_URL, min_size=1, max_size=10, open=False, kwargs={})
    fake_store = FakeLangGraphBackend(conn=fake_pool)
    fake_checkpointer = FakeLangGraphBackend(conn=fake_pool)
    fieldsat = asyncio.run(load_fake_fieldsat())

    @asynccontextmanager
    async def fake_db_resources(url: str):
        async with fake_pool:
            yield fake_pool, fake_store, fake_checkpointer

    async def fake_load_fieldsat(url: str):
        return fieldsat

    def fake_build_chat_service(settings, fs, *, checkpointer=None, store=None, farmer_lock=None):
        return SimpleNamespace(tag="chat")

    monkeypatch.setattr(main, "database_resources", fake_db_resources)
    monkeypatch.setattr(main, "load_fieldsat", fake_load_fieldsat)
    monkeypatch.setattr(main, "build_chat_service", fake_build_chat_service)

    # 1. auth_enabled=True -> cleanup task started and cleanly cancelled on shutdown.
    monkeypatch.setattr(main, "get_settings", lambda: _auth_enabled_settings(cleanup_interval=300))
    app_enabled = FastAPI()

    async def run_enabled():
        async with main.lifespan(app_enabled):
            task = app_enabled.state.auth_cleanup_task
            assert isinstance(task, asyncio.Task)
            assert not task.done()
        assert task.cancelled()
        assert app_enabled.state.auth_cleanup_task is None
        assert fake_pool.exited is True

    asyncio.run(run_enabled())

    # 2. auth_enabled=False -> no cleanup task created.
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: Settings(_env_file=None, openai_api_key="k", pinecone_api_key="k", database_url=None),
    )
    app_disabled = FastAPI()

    async def run_disabled():
        async with main.lifespan(app_disabled):
            assert app_disabled.state.auth_cleanup_task is None

    asyncio.run(run_disabled())


@pytest.mark.parametrize("bad_interval", [0, -10, 86401])
def test_auth_cleanup_interval_bounds_are_validated(bad_interval):
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            openai_api_key="test-key",
            pinecone_api_key="test-key",
            auth_cleanup_interval_seconds=bad_interval,
        )


# --- Phase 4.1.1 regression tests ---


@pytest.mark.parametrize(
    "raw_path, expected_prefix, forbidden_tokens",
    [
        (
            "/auth/callback/?code=SLASH_CODE_999&state=SLASH_STATE_888",
            "/auth/callback/?[REDACTED]",
            ["SLASH_CODE_999", "SLASH_STATE_888"],
        ),
        (
            '/auth/callback?code=QUOTE"CODE\'987&state=TRAILING_SECRET&extra=<script>',
            "/auth/callback?[REDACTED]",
            ["QUOTE", "CODE", "987", "TRAILING_SECRET", "extra", "<script>"],
        ),
        (
            '/auth/callback/?code=A"B&state=C\'D&token=E%20F G',
            "/auth/callback/?[REDACTED]",
            ['A"B', "C'D", "E%20F", "token="],
        ),
        (
            "/auth/callback?weird=1\t2\n3&state=NEWLINE_SECRET",
            "/auth/callback?[REDACTED]",
            ["weird", "NEWLINE_SECRET"],
        ),
        (
            "/auth/callback?",
            "/auth/callback?[REDACTED]",
            [],
        ),
    ],
)
def test_uvicorn_access_formatter_redacts_trailing_slash_and_malformed_queries(
    raw_path, expected_prefix, forbidden_tokens
):
    redactor = main.OAuthCallbackRedactionFilter()
    formatter = AccessFormatter(fmt='%(client_addr)s - "%(request_line)s" %(status_code)s', use_colors=False)

    record = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='%s - "%s %s HTTP/%s" %d',
        args=("127.0.0.1:51234", "GET", raw_path, "1.1", 307),
        exc_info=None,
    )
    assert redactor.filter(record) is True
    formatted = formatter.format(record)

    assert expected_prefix in formatted
    for token in forbidden_tokens:
        assert token not in formatted


def test_preformatted_msg_redacts_trailing_slash_and_embedded_quotes():
    redactor = main.OAuthCallbackRedactionFilter()
    record = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='127.0.0.1 - "GET /auth/callback/?code=Q"R\'S&state=MSG_SECRET HTTP/1.1" 307',
        args=(),
        exc_info=None,
    )
    assert redactor.filter(record) is True
    out = record.getMessage()
    assert "/auth/callback/?[REDACTED]" in out
    assert "MSG_SECRET" not in out
    assert "Q\"R'S" not in out


def test_cleanup_loop_survives_unexpected_runtime_error_and_logs_sanitized_warning(caplog):
    attempts = 0
    recovered = asyncio.Event()
    sensitive_detail = "secret-db-password-leak-check-12345"

    class _ExplodingThenHealthyStore:
        async def cleanup_expired(self, **_kwargs) -> AuthCleanupResult:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError(f"boom with {sensitive_detail}")
            recovered.set()
            return AuthCleanupResult(transactions_deleted=0, sessions_deleted=0)

    async def run():
        with caplog.at_level("WARNING", logger="agrivibe.main"):
            task = asyncio.create_task(
                main._run_auth_cleanup_loop(
                    _ExplodingThenHealthyStore(),  # type: ignore[arg-type]
                    interval_seconds=0.001,
                )
            )
            await asyncio.wait_for(recovered.wait(), timeout=2.0)
            assert not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run())
    assert attempts >= 2
    assert "unexpected RuntimeError" in caplog.text
    assert sensitive_detail not in caplog.text


@pytest.mark.parametrize(
    "driver_error",
    [
        psycopg.OperationalError("connection refused postgresql://user:secret@host/db"),
        PoolClosed("the pool is already closed"),
        PoolTimeout("couldn't get a connection after 5.00 sec"),
    ],
)
def test_cleanup_loop_retries_real_auth_store_postgres_and_pool_failures(driver_error, caplog):
    attempts = 0
    second_attempt = asyncio.Event()

    class _FailingPool:
        @asynccontextmanager
        async def connection(self, timeout=None):
            nonlocal attempts
            attempts += 1
            if attempts >= 2:
                second_attempt.set()
            raise driver_error
            yield  # pragma: no cover

    cipher = AuthSecretCipher.from_settings(_auth_enabled_settings())
    real_store = PostgresAuthStore(_FailingPool(), cipher)  # type: ignore[arg-type]

    async def run():
        with caplog.at_level("WARNING", logger="agrivibe.main"):
            task = asyncio.create_task(
                main._run_auth_cleanup_loop(real_store, interval_seconds=0.001)
            )
            await asyncio.wait_for(second_attempt.wait(), timeout=2.0)
            assert not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run())
    assert attempts >= 2
    assert "Periodic authentication cleanup failed; will retry on next interval." in caplog.text
    assert "secret" not in caplog.text


def test_shutdown_cancels_active_cleanup_before_closing_pool(monkeypatch):
    events: list[str] = []
    cleanup_started = asyncio.Event()
    fieldsat = asyncio.run(load_fake_fieldsat())

    class _TrackingPool(FakePool):
        async def __aexit__(self, exc_type, exc, tb):
            events.append("pool_closed")
            return await super().__aexit__(exc_type, exc, tb)

    fake_pool = _TrackingPool(conninfo=TEST_DB_URL, min_size=1, max_size=10, open=False, kwargs={})
    fake_store = FakeLangGraphBackend(conn=fake_pool)
    fake_checkpointer = FakeLangGraphBackend(conn=fake_pool)

    @asynccontextmanager
    async def fake_db_resources(url: str):
        async with fake_pool:
            yield fake_pool, fake_store, fake_checkpointer

    async def fake_load_fieldsat(url: str):
        return fieldsat

    def fake_build_chat_service(settings, fs, *, checkpointer=None, store=None, farmer_lock=None):
        return SimpleNamespace(tag="chat")

    async def blocking_cleanup(self, **_kwargs):
        events.append("cleanup_started")
        cleanup_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            events.append("cleanup_cancelled")
            raise

    monkeypatch.setattr(main, "database_resources", fake_db_resources)
    monkeypatch.setattr(main, "load_fieldsat", fake_load_fieldsat)
    monkeypatch.setattr(main, "build_chat_service", fake_build_chat_service)
    monkeypatch.setattr(main, "get_settings", lambda: _auth_enabled_settings(cleanup_interval=1))
    monkeypatch.setattr(PostgresAuthStore, "cleanup_expired", blocking_cleanup)

    # Override sleep inside main so the cleanup loop enters cleanup_expired immediately.
    real_sleep = asyncio.sleep

    async def immediate_sleep(_delay: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr(main.asyncio, "sleep", immediate_sleep)

    app = FastAPI()

    async def run():
        async with main.lifespan(app):
            await asyncio.wait_for(cleanup_started.wait(), timeout=2.0)
        assert app.state.auth_cleanup_task is None

    asyncio.run(run())
    assert events == ["cleanup_started", "cleanup_cancelled", "pool_closed"]


def test_stop_background_task_resets_state_even_when_task_already_failed(caplog):
    state = SimpleNamespace(auth_cleanup_task=None)
    secret_msg = "sensitive-internal-error-token"

    async def failing_coro():
        raise RuntimeError(secret_msg)

    async def run():
        task = asyncio.create_task(failing_coro())
        state.auth_cleanup_task = task
        # Wait until the task has failed.
        with pytest.raises(RuntimeError):
            await asyncio.shield(task)

        with caplog.at_level("WARNING", logger="agrivibe.main"):
            await main._stop_background_task(task, state, "auth_cleanup_task")

    asyncio.run(run())
    assert state.auth_cleanup_task is None
    assert "unexpected RuntimeError" in caplog.text
    assert secret_msg not in caplog.text


def test_repeated_lifespan_cycles_reinstall_filter_and_do_not_leak_tasks(monkeypatch):
    fieldsat = asyncio.run(load_fake_fieldsat())
    seen_tasks: list[asyncio.Task[None]] = []

    @asynccontextmanager
    async def fake_db_resources(url: str):
        pool = FakePool(conninfo=url, min_size=1, max_size=10, open=False, kwargs={})
        store = FakeLangGraphBackend(conn=pool)
        checkpointer = FakeLangGraphBackend(conn=pool)
        async with pool:
            yield pool, store, checkpointer

    async def fake_load_fieldsat(url: str):
        return fieldsat

    def fake_build_chat_service(settings, fs, *, checkpointer=None, store=None, farmer_lock=None):
        return SimpleNamespace(tag="chat")

    monkeypatch.setattr(main, "database_resources", fake_db_resources)
    monkeypatch.setattr(main, "load_fieldsat", fake_load_fieldsat)
    monkeypatch.setattr(main, "build_chat_service", fake_build_chat_service)
    monkeypatch.setattr(main, "get_settings", lambda: _auth_enabled_settings(cleanup_interval=300))

    access_logger = logging.getLogger("uvicorn.access")
    initial_handler_count = len(access_logger.handlers)
    # Simulate a custom Uvicorn log config clearing filters before lifespan startup.
    access_logger.filters.clear()

    app = FastAPI()

    async def run():
        for _ in range(3):
            async with main.lifespan(app):
                task = app.state.auth_cleanup_task
                assert isinstance(task, asyncio.Task)
                assert not task.done()
                seen_tasks.append(task)
            assert app.state.auth_cleanup_task is None

    asyncio.run(run())
    assert len(seen_tasks) == 3
    assert all(task.cancelled() for task in seen_tasks)
    matching_filters = [f for f in access_logger.filters if isinstance(f, main.OAuthCallbackRedactionFilter)]
    assert len(matching_filters) == 1
    assert len(access_logger.handlers) == initial_handler_count
