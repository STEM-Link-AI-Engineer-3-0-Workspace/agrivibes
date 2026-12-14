"""Mocked unit tests for Case 4 Phase 2.3: PostgreSQL pool lifecycle and /readyz."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg.rows import dict_row
from psycopg_pool import PoolTimeout

from agrivibe import main
from agrivibe.config import Settings
from agrivibe.db import postgres
from tests.fakes import load_fake_fieldsat

SECRET_PASSWORD = "ultra-secret-db-password-9876"
TEST_DB_URL = f"postgresql://agrivibe:{SECRET_PASSWORD}@postgres:5432/agrivibe"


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

    def fake_build_chat_service(settings, fs, *, checkpointer=None, store=None):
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

    def fake_build_chat_service(settings, fs, *, checkpointer=None, store=None):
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
            assert captured_build_args == {"checkpointer": None, "store": None}

    asyncio.run(run())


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
