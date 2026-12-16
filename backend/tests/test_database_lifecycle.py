"""Mocked unit tests for Case 4 Phase 2.3: PostgreSQL pool lifecycle and /readyz."""

import asyncio
import base64
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg.rows import dict_row
from psycopg_pool import PoolTimeout

from agrivibe import main
from agrivibe.auth.cognito import DEFAULT_COGNITO_TIMEOUT_SECONDS, CognitoJWKSClient
from agrivibe.auth.store import AuthStoreError, PostgresAuthStore
from agrivibe.config import Settings
from agrivibe.db import postgres
from tests.fakes import load_fake_fieldsat

SECRET_PASSWORD = "ultra-secret-db-password-9876"
TEST_DB_URL = f"postgresql://agrivibe:{SECRET_PASSWORD}@postgres:5432/agrivibe"
TEST_AUTH_ENC_KEY = base64.urlsafe_b64encode(bytes(range(32))).decode("ascii")


class FakePool:
    """In-memory stand-in for psycopg_pool.AsyncConnectionPool."""

    def __init__(self, *, conninfo, min_size, max_size, open, kwargs):
        self.conninfo = conninfo
        self.min_size = min_size
        self.max_size = max_size
        self.open = open
        self.kwargs = kwargs
        self.entered = False
        self.exited = False
        self.wait_timeout: float | None = None
        self.wait_error: Exception | None = None
        self.executed_sql: list[str] = []
        self.probe_error: Exception | None = None

    async def __aenter__(self):
        self.entered = True
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.exited = True
        return False

    async def wait(self, timeout: float = 30.0) -> None:
        self.wait_timeout = timeout
        if self.wait_error is not None:
            raise self.wait_error

    @asynccontextmanager
    async def connection(self, timeout: float | None = None):
        if self.probe_error is not None:
            raise self.probe_error

        class _FakeConn:
            def __init__(self, parent: FakePool):
                self.parent = parent

            async def execute(self, sql: str):
                self.parent.executed_sql.append(sql)

        yield _FakeConn(self)


class FakeLangGraphBackend:
    """Stand-in for AsyncPostgresStore or AsyncPostgresSaver."""

    def __init__(self, *, conn, setup_error: Exception | None = None):
        self.conn = conn
        self.setup_called = False
        self.setup_error = setup_error

    async def setup(self) -> None:
        self.setup_called = True
        if self.setup_error is not None:
            raise self.setup_error


def _settings(*, database_url: str | None = TEST_DB_URL) -> Settings:
    return Settings(
        _env_file=None,
        openai_api_key="test-key",
        pinecone_api_key="test-key",
        database_url=database_url,
    )


def _auth_enabled_settings(*, database_url: str = TEST_DB_URL) -> Settings:
    return Settings(
        _env_file=None,
        openai_api_key="test-key",
        pinecone_api_key="test-key",
        database_url=database_url,
        auth_enabled=True,
        cognito_region="ap-southeast-2",
        cognito_user_pool_id="ap-southeast-2_TestPool1",
        cognito_client_id="test-client-id-123",
        cognito_domain="https://agrivibe-test.auth.ap-southeast-2.amazoncognito.com",
        cognito_redirect_uri="http://localhost:8000/auth/callback",
        auth_public_origin="http://localhost:8000",
        auth_frontend_url="http://localhost:7860",
        auth_cookie_secure=False,
        auth_cookie_same_site="lax",
        auth_session_max_age=3600,
        auth_transaction_ttl=600,
        auth_encryption_key_id="k1",
        auth_encryption_key=TEST_AUTH_ENC_KEY,
    )


def test_database_resources_configures_single_shared_pool_and_runs_setup(monkeypatch):
    created_pools: list[FakePool] = []

    def fake_pool_factory(**kwargs):
        pool = FakePool(**kwargs)
        created_pools.append(pool)
        return pool

    monkeypatch.setattr(postgres, "AsyncConnectionPool", fake_pool_factory)
    monkeypatch.setattr(postgres, "AsyncPostgresStore", lambda *, conn: FakeLangGraphBackend(conn=conn))
    monkeypatch.setattr(postgres, "AsyncPostgresSaver", lambda *, conn: FakeLangGraphBackend(conn=conn))

    async def run():
        async with postgres.database_resources(TEST_DB_URL) as (pool, store, checkpointer):
            assert len(created_pools) == 1
            assert pool.conninfo == TEST_DB_URL
            assert pool.open is False
            assert pool.min_size == postgres.DATABASE_POOL_MIN_SIZE
            assert pool.max_size == postgres.DATABASE_POOL_MAX_SIZE
            assert pool.kwargs == {
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            }
            assert pool.entered is True
            assert pool.exited is False
            assert pool.wait_timeout == postgres.DATABASE_POOL_STARTUP_TIMEOUT_SECONDS
            assert store.conn is pool
            assert checkpointer.conn is pool
            assert store.setup_called is True
            assert checkpointer.setup_called is True
        assert created_pools[0].exited is True

    asyncio.run(run())


def test_database_resources_closes_pool_when_wait_fails(monkeypatch):
    created_pools: list[FakePool] = []

    def fake_pool_factory(**kwargs):
        pool = FakePool(**kwargs)
        pool.wait_error = RuntimeError("pool wait failed")
        created_pools.append(pool)
        return pool

    monkeypatch.setattr(postgres, "AsyncConnectionPool", fake_pool_factory)

    async def run():
        with pytest.raises(RuntimeError, match="pool wait failed"):
            async with postgres.database_resources(TEST_DB_URL):
                pytest.fail("Should not enter body after pool wait failure")

    asyncio.run(run())
    assert len(created_pools) == 1
    assert created_pools[0].entered is True
    assert created_pools[0].exited is True


@pytest.mark.parametrize("failing_component", ["checkpointer", "store"])
def test_database_resources_closes_pool_when_setup_fails(monkeypatch, failing_component):
    created_pools: list[FakePool] = []

    def fake_pool_factory(**kwargs):
        pool = FakePool(**kwargs)
        created_pools.append(pool)
        return pool

    monkeypatch.setattr(postgres, "AsyncConnectionPool", fake_pool_factory)
    monkeypatch.setattr(
        postgres,
        "AsyncPostgresSaver",
        lambda *, conn: FakeLangGraphBackend(
            conn=conn,
            setup_error=RuntimeError("saver setup failed") if failing_component == "checkpointer" else None,
        ),
    )
    monkeypatch.setattr(
        postgres,
        "AsyncPostgresStore",
        lambda *, conn: FakeLangGraphBackend(
            conn=conn,
            setup_error=RuntimeError("store setup failed") if failing_component == "store" else None,
        ),
    )

    async def run():
        with pytest.raises(RuntimeError, match="setup failed"):
            async with postgres.database_resources(TEST_DB_URL):
                pytest.fail("Should not enter body after setup failure")

    asyncio.run(run())
    assert len(created_pools) == 1
    assert created_pools[0].entered is True
    assert created_pools[0].exited is True


def test_lifespan_injects_store_and_checkpointer_and_cleans_up_on_shutdown(monkeypatch):
    fake_pool = FakePool(conninfo=TEST_DB_URL, min_size=1, max_size=10, open=False, kwargs={})
    fake_store = FakeLangGraphBackend(conn=fake_pool)
    fake_checkpointer = FakeLangGraphBackend(conn=fake_pool)
    fieldsat = asyncio.run(load_fake_fieldsat())
    captured_build_args = {}

    @asynccontextmanager
    async def fake_db_resources(url: str):
        assert url == TEST_DB_URL
        async with fake_pool:
            yield fake_pool, fake_store, fake_checkpointer

    async def fake_load_fieldsat(url: str):
        return fieldsat

    def fake_build_chat_service(settings, fs, *, checkpointer=None, store=None, farmer_lock=None):
        captured_build_args["checkpointer"] = checkpointer
        captured_build_args["store"] = store
        return SimpleNamespace(tag="fake-chat-service")

    monkeypatch.setattr(main, "get_settings", lambda: _settings(database_url=TEST_DB_URL))
    monkeypatch.setattr(main, "database_resources", fake_db_resources)
    monkeypatch.setattr(main, "load_fieldsat", fake_load_fieldsat)
    monkeypatch.setattr(main, "build_chat_service", fake_build_chat_service)

    test_app = FastAPI()

    async def run():
        async with main.lifespan(test_app):
            assert test_app.state.database_pool is fake_pool
            assert test_app.state.store is fake_store
            assert test_app.state.checkpointer is fake_checkpointer
            assert test_app.state.auth_store is None
            assert test_app.state.auth_http_client is None
            assert test_app.state.jwks_client is None
            assert captured_build_args["checkpointer"] is fake_checkpointer
            assert captured_build_args["store"] is fake_store
            assert test_app.state.chat_service.tag == "fake-chat-service"
            assert fake_pool.entered is True
            assert fake_pool.exited is False

        assert fake_pool.exited is True
        assert test_app.state.database_pool is None
        assert test_app.state.store is None
        assert test_app.state.checkpointer is None

    asyncio.run(run())


def test_lifespan_closes_pool_when_fieldsat_startup_fails(monkeypatch):
    fake_pool = FakePool(conninfo=TEST_DB_URL, min_size=1, max_size=10, open=False, kwargs={})
    fake_store = FakeLangGraphBackend(conn=fake_pool)
    fake_checkpointer = FakeLangGraphBackend(conn=fake_pool)

    @asynccontextmanager
    async def fake_db_resources(url: str):
        async with fake_pool:
            yield fake_pool, fake_store, fake_checkpointer

    async def failing_fieldsat(url: str):
        raise RuntimeError("FieldSat unreachable")

    monkeypatch.setattr(main, "get_settings", lambda: _settings(database_url=TEST_DB_URL))
    monkeypatch.setattr(main, "database_resources", fake_db_resources)
    monkeypatch.setattr(main, "load_fieldsat", failing_fieldsat)

    test_app = FastAPI()

    async def run():
        with pytest.raises(RuntimeError, match="FieldSat unreachable"):
            async with main.lifespan(test_app):
                pytest.fail("Should not yield when FieldSat fails")

    asyncio.run(run())
    assert fake_pool.entered is True
    assert fake_pool.exited is True
    assert test_app.state.database_pool is None
    assert test_app.state.store is None
    assert test_app.state.checkpointer is None


def test_lifespan_without_database_url_uses_in_memory_fallback(monkeypatch):
    fieldsat = asyncio.run(load_fake_fieldsat())
    db_called = False
    captured_build_args = {}

    @asynccontextmanager
    async def unexpected_db_resources(url: str):
        nonlocal db_called
        db_called = True
        yield None, None, None

    async def fake_load_fieldsat(url: str):
        return fieldsat

    def fake_build_chat_service(settings, fs, *, checkpointer=None, store=None, farmer_lock=None):
        captured_build_args["checkpointer"] = checkpointer
        captured_build_args["store"] = store
        return SimpleNamespace(tag="in-memory-chat-service")

    monkeypatch.setattr(main, "get_settings", lambda: _settings(database_url=None))
    monkeypatch.setattr(main, "database_resources", unexpected_db_resources)
    monkeypatch.setattr(main, "load_fieldsat", fake_load_fieldsat)
    monkeypatch.setattr(main, "build_chat_service", fake_build_chat_service)

    test_app = FastAPI()

    async def run():
        async with main.lifespan(test_app):
            assert db_called is False
            assert test_app.state.database_pool is None
            assert test_app.state.store is None
            assert test_app.state.checkpointer is None
            assert test_app.state.auth_store is None
            assert test_app.state.auth_http_client is None
            assert test_app.state.jwks_client is None
            assert captured_build_args == {"checkpointer": None, "store": None}

    asyncio.run(run())


def test_lifespan_initializes_auth_store_when_auth_enabled_and_cleans_up_on_shutdown(monkeypatch):
    fake_pool = FakePool(conninfo=TEST_DB_URL, min_size=1, max_size=10, open=False, kwargs={})
    fake_store = FakeLangGraphBackend(conn=fake_pool)
    fake_checkpointer = FakeLangGraphBackend(conn=fake_pool)
    fieldsat = asyncio.run(load_fake_fieldsat())
    startup_order: list[str] = []

    @asynccontextmanager
    async def fake_db_resources(url: str):
        assert url == TEST_DB_URL
        startup_order.append("db")
        async with fake_pool:
            yield fake_pool, fake_store, fake_checkpointer

    async def fake_load_fieldsat(url: str):
        # Auth store setup must complete before FieldSat is loaded.
        assert any("CREATE TABLE IF NOT EXISTS auth_transactions" in sql for sql in fake_pool.executed_sql)
        assert any("CREATE TABLE IF NOT EXISTS auth_sessions" in sql for sql in fake_pool.executed_sql)
        startup_order.append("fieldsat")
        return fieldsat

    def fake_build_chat_service(settings, fs, *, checkpointer=None, store=None, farmer_lock=None):
        return SimpleNamespace(tag="auth-enabled-chat-service")

    monkeypatch.setattr(main, "get_settings", lambda: _auth_enabled_settings())
    monkeypatch.setattr(main, "database_resources", fake_db_resources)
    monkeypatch.setattr(main, "load_fieldsat", fake_load_fieldsat)
    monkeypatch.setattr(main, "build_chat_service", fake_build_chat_service)

    test_app = FastAPI()

    async def run():
        async with main.lifespan(test_app):
            assert startup_order == ["db", "fieldsat"]
            assert isinstance(test_app.state.auth_store, PostgresAuthStore)
            assert test_app.state.auth_store._pool is fake_pool
            assert isinstance(test_app.state.auth_http_client, httpx.AsyncClient)
            assert test_app.state.auth_http_client.follow_redirects is False
            assert test_app.state.auth_http_client.timeout.connect == 5.0
            assert test_app.state.auth_http_client.timeout.read == DEFAULT_COGNITO_TIMEOUT_SECONDS
            assert test_app.state.auth_http_client.is_closed is False
            assert isinstance(test_app.state.jwks_client, CognitoJWKSClient)
            assert test_app.state.jwks_client._http_client is test_app.state.auth_http_client
            assert test_app.state.database_pool is fake_pool
            assert test_app.state.store is fake_store
            assert test_app.state.checkpointer is fake_checkpointer
            assert fake_pool.entered is True
            assert fake_pool.exited is False
            live_http_client = test_app.state.auth_http_client

        assert fake_pool.exited is True
        assert live_http_client.is_closed is True
        assert test_app.state.auth_store is None
        assert test_app.state.auth_http_client is None
        assert test_app.state.jwks_client is None
        assert test_app.state.database_pool is None
        assert test_app.state.store is None
        assert test_app.state.checkpointer is None

    asyncio.run(run())


def test_lifespan_fails_when_auth_enabled_without_database_pool(monkeypatch):
    fieldsat_called = False

    async def unexpected_fieldsat(url: str):
        nonlocal fieldsat_called
        fieldsat_called = True
        return None

    fake_settings = SimpleNamespace(
        database_url=None,
        auth_enabled=True,
        fieldsat_url="http://fieldsat:8001/mcp",
    )
    monkeypatch.setattr(main, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(main, "load_fieldsat", unexpected_fieldsat)

    test_app = FastAPI()

    async def run():
        with pytest.raises(RuntimeError, match="Authentication requires an initialized PostgreSQL pool"):
            async with main.lifespan(test_app):
                pytest.fail("Should not yield when authentication lacks a PostgreSQL pool")

    asyncio.run(run())
    assert fieldsat_called is False
    assert test_app.state.database_pool is None
    assert test_app.state.store is None
    assert test_app.state.checkpointer is None
    assert test_app.state.auth_store is None


def test_lifespan_cleans_up_state_and_pool_when_auth_store_setup_fails(monkeypatch):
    fake_pool = FakePool(conninfo=TEST_DB_URL, min_size=1, max_size=10, open=False, kwargs={})
    fake_pool.probe_error = psycopg.OperationalError(f"auth setup failed for {TEST_DB_URL}")
    fake_store = FakeLangGraphBackend(conn=fake_pool)
    fake_checkpointer = FakeLangGraphBackend(conn=fake_pool)
    fieldsat_called = False

    @asynccontextmanager
    async def fake_db_resources(url: str):
        async with fake_pool:
            yield fake_pool, fake_store, fake_checkpointer

    async def unexpected_fieldsat(url: str):
        nonlocal fieldsat_called
        fieldsat_called = True
        return None

    monkeypatch.setattr(main, "get_settings", lambda: _auth_enabled_settings())
    monkeypatch.setattr(main, "database_resources", fake_db_resources)
    monkeypatch.setattr(main, "load_fieldsat", unexpected_fieldsat)

    test_app = FastAPI()

    async def run():
        with pytest.raises(AuthStoreError, match="Authentication schema setup failed") as exc_info:
            async with main.lifespan(test_app):
                pytest.fail("Should not yield when PostgresAuthStore.setup() fails")
        assert SECRET_PASSWORD not in str(exc_info.value)

    asyncio.run(run())
    assert fieldsat_called is False
    assert fake_pool.entered is True
    assert fake_pool.exited is True
    assert test_app.state.auth_store is None
    assert test_app.state.auth_http_client is None
    assert test_app.state.jwks_client is None
    assert test_app.state.database_pool is None
    assert test_app.state.store is None
    assert test_app.state.checkpointer is None


def test_lifespan_closes_auth_http_client_and_pool_when_jwks_init_fails(monkeypatch):
    fake_pool = FakePool(conninfo=TEST_DB_URL, min_size=1, max_size=10, open=False, kwargs={})
    fake_store = FakeLangGraphBackend(conn=fake_pool)
    fake_checkpointer = FakeLangGraphBackend(conn=fake_pool)
    created_http_clients: list[httpx.AsyncClient] = []
    fieldsat_called = False

    @asynccontextmanager
    async def fake_db_resources(url: str):
        async with fake_pool:
            yield fake_pool, fake_store, fake_checkpointer

    real_async_client = httpx.AsyncClient

    def tracking_async_client(*args, **kwargs):
        client = real_async_client(*args, **kwargs)
        created_http_clients.append(client)
        return client

    def failing_jwks_from_settings(settings, *, http_client):
        raise RuntimeError("JWKS client init failed")

    async def unexpected_fieldsat(url: str):
        nonlocal fieldsat_called
        fieldsat_called = True
        return None

    monkeypatch.setattr(main, "get_settings", lambda: _auth_enabled_settings())
    monkeypatch.setattr(main, "database_resources", fake_db_resources)
    monkeypatch.setattr(main.httpx, "AsyncClient", tracking_async_client)
    monkeypatch.setattr(main.CognitoJWKSClient, "from_settings", staticmethod(failing_jwks_from_settings))
    monkeypatch.setattr(main, "load_fieldsat", unexpected_fieldsat)

    test_app = FastAPI()

    async def run():
        with pytest.raises(RuntimeError, match="JWKS client init failed"):
            async with main.lifespan(test_app):
                pytest.fail("Should not yield when CognitoJWKSClient initialization fails")

    asyncio.run(run())
    assert fieldsat_called is False
    assert len(created_http_clients) == 1
    assert created_http_clients[0].is_closed is True
    assert fake_pool.entered is True
    assert fake_pool.exited is True
    assert test_app.state.auth_store is None
    assert test_app.state.auth_http_client is None
    assert test_app.state.jwks_client is None
    assert test_app.state.database_pool is None
    assert test_app.state.store is None
    assert test_app.state.checkpointer is None


def test_readyz_returns_200_when_database_probe_succeeds(monkeypatch):
    pool = FakePool(conninfo=TEST_DB_URL, min_size=1, max_size=10, open=False, kwargs={})
    monkeypatch.setattr(main.app.state, "database_pool", pool, raising=False)

    client = TestClient(main.app)
    response = client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert pool.executed_sql == ["SELECT 1"]


def test_readyz_returns_503_when_database_not_configured(monkeypatch):
    monkeypatch.setattr(main.app.state, "database_pool", None, raising=False)

    client = TestClient(main.app)
    ready_response = client.get("/readyz")
    health_response = client.get("/health")

    assert ready_response.status_code == 503
    assert ready_response.json() == {"detail": "Database is not ready."}
    assert health_response.status_code == 200
    assert health_response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "error",
    [
        psycopg.OperationalError(f"connection failed for {TEST_DB_URL}"),
        PoolTimeout(f"pool timeout for {TEST_DB_URL}"),
        TimeoutError(f"timed out connecting to {TEST_DB_URL}"),
    ],
)
def test_readyz_returns_503_on_database_error_without_leaking_credentials(monkeypatch, caplog, error):
    pool = FakePool(conninfo=TEST_DB_URL, min_size=1, max_size=10, open=False, kwargs={})
    pool.probe_error = error
    monkeypatch.setattr(main.app.state, "database_pool", pool, raising=False)

    client = TestClient(main.app)
    with caplog.at_level("WARNING", logger="agrivibe.main"):
        response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json() == {"detail": "Database is not ready."}
    assert SECRET_PASSWORD not in response.text
    assert SECRET_PASSWORD not in caplog.text
    assert type(error).__name__ in caplog.text


# --- Phase 4.4.3.2: Shared PoolLockBudget & thread_lock lifecycle tests ---


def test_lifespan_wires_shared_lock_budget_for_farmer_and_thread_locks_and_resets_on_shutdown(monkeypatch):
    from agrivibe.dependencies import get_farmer_lock, get_thread_lock
    from agrivibe.service.farmer_lock import PoolLockBudget, PostgresFarmerLock
    from agrivibe.service.thread_lock import PostgresThreadLock

    fake_pool = FakePool(conninfo=TEST_DB_URL, min_size=1, max_size=10, open=False, kwargs={})
    fake_store = FakeLangGraphBackend(conn=fake_pool)
    fake_checkpointer = FakeLangGraphBackend(conn=fake_pool)
    fieldsat = asyncio.run(load_fake_fieldsat())
    captured_farmer_lock = None

    @asynccontextmanager
    async def fake_db_resources(url: str):
        async with fake_pool:
            yield fake_pool, fake_store, fake_checkpointer

    async def fake_load_fieldsat(url: str):
        return fieldsat

    def fake_build_chat_service(settings, fs, *, checkpointer=None, store=None, farmer_lock=None):
        nonlocal captured_farmer_lock
        captured_farmer_lock = farmer_lock
        return SimpleNamespace(tag="chat")

    monkeypatch.setattr(main, "get_settings", lambda: _settings(database_url=TEST_DB_URL))
    monkeypatch.setattr(main, "database_resources", fake_db_resources)
    monkeypatch.setattr(main, "load_fieldsat", fake_load_fieldsat)
    monkeypatch.setattr(main, "build_chat_service", fake_build_chat_service)

    test_app = FastAPI()

    async def run():
        async with main.lifespan(test_app):
            budget = test_app.state.lock_budget
            farmer_lock = test_app.state.farmer_lock
            thread_lock = test_app.state.thread_lock

            assert isinstance(budget, PoolLockBudget)
            assert isinstance(farmer_lock, PostgresFarmerLock)
            assert isinstance(thread_lock, PostgresThreadLock)
            assert captured_farmer_lock is farmer_lock

            # Both locks must share the exact same PoolLockBudget and PostgreSQL pool.
            assert farmer_lock.lock_budget is budget
            assert thread_lock.lock_budget is budget
            assert budget.pool is fake_pool
            assert farmer_lock._pool is fake_pool
            assert thread_lock._pool is fake_pool

            # Default pool (max_size=10) reserves 4 query connections alongside 3 thread + 3 farmer locks.
            assert budget.max_thread_locks == 3
            assert budget.max_farmer_locks == 3
            assert budget.reserved_query_connections == 4

            # Dependency getters return the initialized locks.
            fake_req = SimpleNamespace(app=test_app)
            assert get_farmer_lock(fake_req) is farmer_lock  # type: ignore[arg-type]
            assert get_thread_lock(fake_req) is thread_lock  # type: ignore[arg-type]

        assert fake_pool.exited is True
        assert test_app.state.lock_budget is None
        assert test_app.state.farmer_lock is None
        assert test_app.state.thread_lock is None
        assert test_app.state.database_pool is None

    asyncio.run(run())


def test_lifespan_in_memory_mode_initializes_per_thread_and_per_farmer_async_locks(monkeypatch):
    from agrivibe.dependencies import get_farmer_lock, get_thread_lock
    from agrivibe.service.farmer_lock import PerFarmerAsyncLock
    from agrivibe.service.thread_lock import PerThreadAsyncLock

    fieldsat = asyncio.run(load_fake_fieldsat())

    async def fake_load_fieldsat(url: str):
        return fieldsat

    def fake_build_chat_service(settings, fs, *, checkpointer=None, store=None, farmer_lock=None):
        return SimpleNamespace(tag="chat")

    monkeypatch.setattr(main, "get_settings", lambda: _settings(database_url=None))
    monkeypatch.setattr(main, "load_fieldsat", fake_load_fieldsat)
    monkeypatch.setattr(main, "build_chat_service", fake_build_chat_service)

    test_app = FastAPI()

    async def run():
        async with main.lifespan(test_app):
            assert test_app.state.database_pool is None
            assert test_app.state.lock_budget is None
            assert isinstance(test_app.state.farmer_lock, PerFarmerAsyncLock)
            assert isinstance(test_app.state.thread_lock, PerThreadAsyncLock)

            fake_req = SimpleNamespace(app=test_app)
            assert get_farmer_lock(fake_req) is test_app.state.farmer_lock  # type: ignore[arg-type]
            assert get_thread_lock(fake_req) is test_app.state.thread_lock  # type: ignore[arg-type]

        assert test_app.state.lock_budget is None
        assert test_app.state.farmer_lock is None
        assert test_app.state.thread_lock is None

    asyncio.run(run())


def test_lifespan_cleans_up_lock_budget_and_pool_when_startup_fails(monkeypatch):
    fake_pool = FakePool(conninfo=TEST_DB_URL, min_size=1, max_size=10, open=False, kwargs={})
    fake_store = FakeLangGraphBackend(conn=fake_pool)
    fake_checkpointer = FakeLangGraphBackend(conn=fake_pool)

    @asynccontextmanager
    async def fake_db_resources(url: str):
        async with fake_pool:
            yield fake_pool, fake_store, fake_checkpointer

    async def failing_load_fieldsat(url: str):
        raise RuntimeError("fieldsat unavailable")

    monkeypatch.setattr(main, "get_settings", lambda: _settings(database_url=TEST_DB_URL))
    monkeypatch.setattr(main, "database_resources", fake_db_resources)
    monkeypatch.setattr(main, "load_fieldsat", failing_load_fieldsat)

    test_app = FastAPI()

    async def run():
        with pytest.raises(RuntimeError, match="fieldsat unavailable"):
            async with main.lifespan(test_app):
                pytest.fail("Should not enter app body when FieldSat startup fails")

    asyncio.run(run())
    assert fake_pool.exited is True
    assert test_app.state.lock_budget is None
    assert test_app.state.farmer_lock is None
    assert test_app.state.thread_lock is None
    assert test_app.state.database_pool is None
