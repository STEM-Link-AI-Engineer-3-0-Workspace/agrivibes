import asyncio
import logging
import re
from contextlib import AsyncExitStack, asynccontextmanager, suppress

import httpx
import psycopg
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from psycopg_pool import PoolTimeout

from agrivibe.api import ask, auth, chat, feedback, knowledge, memory, threads
from agrivibe.auth.cognito import DEFAULT_COGNITO_TIMEOUT_SECONDS, CognitoJWKSClient
from agrivibe.auth.crypto import AuthSecretCipher
from agrivibe.auth.store import AuthStoreError, PostgresAuthStore
from agrivibe.core.mcp import load_fieldsat
from agrivibe.db.postgres import database_resources, probe_database
from agrivibe.dependencies import build_chat_service, get_settings
from agrivibe.service.farmer_lock import PerFarmerAsyncLock, PoolLockBudget, PostgresFarmerLock
from agrivibe.service.thread_lock import PerThreadAsyncLock, PostgresThreadLock

# Print our own INFO lines, such as how long each rerank took. Libraries stay at WARNING.
logging.basicConfig(format="%(levelname)s:     %(name)s: %(message)s")
logging.getLogger("agrivibe").setLevel(logging.INFO)
logger = logging.getLogger(__name__)

AUTH_CONSUMED_TRANSACTION_RETENTION_SECONDS = 3600
AUTH_REVOKED_SESSION_RETENTION_SECONDS = 86400
AUTH_DELETING_THREAD_GRACE_SECONDS = 60
AUTH_DELETING_THREAD_BATCH_SIZE = 50

_OAUTH_CALLBACK_QUERY_RE = re.compile(r"(/auth/callback/?)\?[^\s]*")


def redact_oauth_callback_text(text: str) -> str:
    """Replace any query string on `/auth/callback?...` or `/auth/callback/?...` with `[REDACTED]`."""
    if text.startswith("/auth/callback?"):
        return "/auth/callback?[REDACTED]"
    if text.startswith("/auth/callback/?"):
        return "/auth/callback/?[REDACTED]"
    return _OAUTH_CALLBACK_QUERY_RE.sub(r"\1?[REDACTED]", text)


class OAuthCallbackRedactionFilter(logging.Filter):
    """Logging filter that strips query parameters from `/auth/callback?...` and `/auth/callback/?...`."""

    def filter(self, record: logging.LogRecord) -> bool:
        # Never break logging if a third-party library emits an unexpected record shape.
        with suppress(Exception):
            if isinstance(record.msg, str) and "/auth/callback" in record.msg and "?" in record.msg:
                record.msg = redact_oauth_callback_text(record.msg)
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_oauth_callback_text(arg)
                    if isinstance(arg, str) and "/auth/callback" in arg and "?" in arg
                    else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: (
                        redact_oauth_callback_text(v)
                        if isinstance(v, str) and "/auth/callback" in v and "?" in v
                        else v
                    )
                    for k, v in record.args.items()
                }
        return True


def install_oauth_callback_log_filter(target_logger: logging.Logger | None = None) -> None:
    """Idempotently attach OAuthCallbackRedactionFilter to the Uvicorn access logger."""
    access_logger = target_logger or logging.getLogger("uvicorn.access")
    if not any(isinstance(f, OAuthCallbackRedactionFilter) for f in access_logger.filters):
        access_logger.addFilter(OAuthCallbackRedactionFilter())


install_oauth_callback_log_filter()


async def reconcile_abandoned_deleting_threads(
    auth_store: PostgresAuthStore,
    *,
    checkpointer: object | None,
    thread_lock: object | None,
    min_age_seconds: int = AUTH_DELETING_THREAD_GRACE_SECONDS,
    limit: int = AUTH_DELETING_THREAD_BATCH_SIZE,
) -> int:
    """Finish deletion of abandoned tombstoned threads with mandatory post-lock revalidation.

    Never holds a DB connection while waiting for a thread lock, skips busy/locked threads,
    and revalidates after acquiring the lock that the row still exists, matches the original
    owner, remains tombstoned, and still satisfies `min_age_seconds`.
    """
    candidates = await auth_store.list_abandoned_deleting_threads(
        min_age_seconds=min_age_seconds,
        limit=limit,
    )
    reconciled = 0
    for candidate in candidates:
        async with AsyncExitStack() as stack:
            if thread_lock is not None:
                try:
                    await stack.enter_async_context(thread_lock.acquire(candidate.thread_id))  # type: ignore[attr-defined]
                except TimeoutError:
                    continue
                except (psycopg.Error, PoolTimeout) as error:
                    logger.warning(
                        "Skipping abandoned thread reconciliation due to lock error (%s).",
                        type(error).__name__,
                    )
                    continue

            try:
                still_valid = await auth_store.revalidate_deleting_thread(
                    thread_id=candidate.thread_id,
                    user_id=candidate.owner_user_id,
                    min_age_seconds=min_age_seconds,
                )
                if not still_valid:
                    continue

                if checkpointer is not None:
                    await checkpointer.adelete_thread(candidate.thread_id)  # type: ignore[attr-defined]

                deleted = await auth_store.delete_thread(
                    thread_id=candidate.thread_id,
                    user_id=candidate.owner_user_id,
                )
                if deleted:
                    reconciled += 1
            except Exception as error:  # noqa: BLE001 - preserve tombstone and continue reconciling remaining threads
                logger.warning(
                    "Abandoned thread reconciliation failed (%s); tombstone preserved for retry.",
                    type(error).__name__,
                )
                continue

    return reconciled


async def _run_auth_cleanup_loop(
    auth_store: PostgresAuthStore,
    *,
    interval_seconds: float,
    consumed_transaction_retention_seconds: int = AUTH_CONSUMED_TRANSACTION_RETENTION_SECONDS,
    revoked_session_retention_seconds: int = AUTH_REVOKED_SESSION_RETENTION_SECONDS,
    checkpointer: object | None = None,
    thread_lock: object | None = None,
    deleting_thread_grace_seconds: int = AUTH_DELETING_THREAD_GRACE_SECONDS,
    deleting_thread_batch_size: int = AUTH_DELETING_THREAD_BATCH_SIZE,
) -> None:
    """Sequentially clean up expired auth records and reconcile abandoned deleting threads."""
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            result = await auth_store.cleanup_expired(
                consumed_transaction_retention_seconds=consumed_transaction_retention_seconds,
                revoked_session_retention_seconds=revoked_session_retention_seconds,
            )
            if result.transactions_deleted or result.sessions_deleted:
                logger.info(
                    "Periodic authentication cleanup removed %d expired transactions and %d expired sessions.",
                    result.transactions_deleted,
                    result.sessions_deleted,
                )
        except AuthStoreError:
            logger.warning("Periodic authentication cleanup failed; will retry on next interval.")
        except Exception as error:  # noqa: BLE001 - periodic cleanup loop must stay alive across transient errors
            logger.warning(
                "Periodic authentication cleanup encountered unexpected %s; will retry on next interval.",
                type(error).__name__,
            )

        if checkpointer is not None or thread_lock is not None:
            try:
                reconciled = await reconcile_abandoned_deleting_threads(
                    auth_store,
                    checkpointer=checkpointer,
                    thread_lock=thread_lock,
                    min_age_seconds=deleting_thread_grace_seconds,
                    limit=deleting_thread_batch_size,
                )
                if reconciled:
                    logger.info(
                        "Periodic reconciliation finalized %d abandoned deleting conversation threads.",
                        reconciled,
                    )
            except AuthStoreError:
                logger.warning("Periodic abandoned-thread reconciliation failed; will retry on next interval.")
            except Exception as error:  # noqa: BLE001 - periodic reconciliation must stay alive across transient errors
                logger.warning(
                    "Periodic abandoned-thread reconciliation encountered unexpected %s; will retry on next interval.",
                    type(error).__name__,
                )


async def _stop_background_task(task: asyncio.Task[None], state: object, attr_name: str) -> None:
    """Cancel and await a lifespan background task cleanly before closing database pools."""
    try:
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    except Exception as error:  # noqa: BLE001 - shutdown cleanup must complete before closing DB pools
        logger.warning(
            "Background task %s ended with unexpected %s during shutdown.",
            attr_name,
            type(error).__name__,
        )
    finally:
        setattr(state, attr_name, None)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once when the app starts, before the first request.

    Opens the shared PostgreSQL pool and initializes LangGraph Store/Saver when
    `DATABASE_URL` is configured, falling back to in-memory persistence otherwise.
    FieldSat is always required: the app refuses to start if it cannot be reached,
    and any opened database pool is closed cleanly on failure or shutdown.
    """
    # Re-ensure the redaction filter is attached in case a custom Uvicorn log config
    # replaced logger filters after module import.
    install_oauth_callback_log_filter()
    settings = get_settings()
    app.state.database_pool = None
    app.state.store = None
    app.state.checkpointer = None
    app.state.lock_budget = None
    app.state.farmer_lock = None
    app.state.thread_lock = None
    app.state.auth_store = None
    app.state.auth_http_client = None
    app.state.jwks_client = None
    app.state.auth_cleanup_task = None

    async with AsyncExitStack() as resources:
        store = None
        checkpointer = None
        farmer_lock = None

        if settings.database_url is not None:
            pool, store, checkpointer = await resources.enter_async_context(
                database_resources(settings.database_url.get_secret_value())
            )
            lock_budget = PoolLockBudget(pool)
            farmer_lock = PostgresFarmerLock(pool, lock_budget=lock_budget)
            thread_lock = PostgresThreadLock(pool, lock_budget=lock_budget)
            app.state.database_pool = pool
            app.state.store = store
            app.state.checkpointer = checkpointer
            app.state.lock_budget = lock_budget
            app.state.farmer_lock = farmer_lock
            app.state.thread_lock = thread_lock
            resources.callback(setattr, app.state, "database_pool", None)
            resources.callback(setattr, app.state, "store", None)
            resources.callback(setattr, app.state, "checkpointer", None)
            resources.callback(setattr, app.state, "lock_budget", None)
            resources.callback(setattr, app.state, "farmer_lock", None)
            resources.callback(setattr, app.state, "thread_lock", None)
        else:
            farmer_lock = PerFarmerAsyncLock()
            thread_lock = PerThreadAsyncLock()
            app.state.farmer_lock = farmer_lock
            app.state.thread_lock = thread_lock
            resources.callback(setattr, app.state, "farmer_lock", None)
            resources.callback(setattr, app.state, "thread_lock", None)
            logger.info("DATABASE_URL is not configured; /chat will use in-memory persistence.")

        if settings.auth_enabled:
            if app.state.database_pool is None:
                raise RuntimeError("Authentication requires an initialized PostgreSQL pool.")

            cipher = AuthSecretCipher.from_settings(settings)
            auth_store = PostgresAuthStore(
                app.state.database_pool,
                cipher,
            )
            await auth_store.setup()
            app.state.auth_store = auth_store
            resources.callback(setattr, app.state, "auth_store", None)

            auth_http_client = await resources.enter_async_context(
                httpx.AsyncClient(
                    follow_redirects=False,
                    timeout=httpx.Timeout(DEFAULT_COGNITO_TIMEOUT_SECONDS, connect=5.0),
                )
            )
            app.state.auth_http_client = auth_http_client
            resources.callback(setattr, app.state, "auth_http_client", None)

            jwks_client = CognitoJWKSClient.from_settings(
                settings,
                http_client=auth_http_client,
            )
            app.state.jwks_client = jwks_client
            resources.callback(setattr, app.state, "jwks_client", None)

            cleanup_task = asyncio.create_task(
                _run_auth_cleanup_loop(
                    auth_store,
                    interval_seconds=settings.auth_cleanup_interval_seconds,
                    consumed_transaction_retention_seconds=AUTH_CONSUMED_TRANSACTION_RETENTION_SECONDS,
                    revoked_session_retention_seconds=AUTH_REVOKED_SESSION_RETENTION_SECONDS,
                    checkpointer=checkpointer,
                    thread_lock=thread_lock,
                ),
                name="auth-cleanup",
            )
            app.state.auth_cleanup_task = cleanup_task
            resources.push_async_callback(_stop_background_task, cleanup_task, app.state, "auth_cleanup_task")

            logger.info("PostgreSQL authentication store and Cognito clients initialized.")

        fieldsat = await load_fieldsat(settings.fieldsat_url)
        print("FieldSat tools:", ", ".join(tool.name for tool in fieldsat.tools))
        app.state.chat_service = build_chat_service(
            settings,
            fieldsat,
            checkpointer=checkpointer,
            store=store,
            farmer_lock=farmer_lock,
        )
        yield


app = FastAPI(
    title="AgriVibe",
    description="The AgriVibe backend: FieldOracle's cited answers, and the agents that read FieldSat over MCP.",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(knowledge.router)
app.include_router(ask.router)
app.include_router(chat.router)
app.include_router(feedback.router)
app.include_router(auth.router)
app.include_router(memory.router)
app.include_router(threads.router)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Reports that the service is up."""
    return {"status": "ok"}


@app.get("/readyz", tags=["system"])
async def readiness(request: Request) -> dict[str, str]:
    """Reports readiness only when PostgreSQL is configured and accepts queries."""
    pool = getattr(request.app.state, "database_pool", None)
    if pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is not ready.",
        )
    try:
        await probe_database(pool)
    except (psycopg.Error, PoolTimeout, TimeoutError) as error:
        logger.warning("Database readiness check failed (%s).", type(error).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is not ready.",
        ) from error
    return {"status": "ok"}
