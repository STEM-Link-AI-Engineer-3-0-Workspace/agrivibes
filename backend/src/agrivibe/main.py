import logging
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
import psycopg
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from psycopg_pool import PoolTimeout

from agrivibe.api import ask, auth, chat, feedback, knowledge, memory
from agrivibe.auth.cognito import DEFAULT_COGNITO_TIMEOUT_SECONDS, CognitoJWKSClient
from agrivibe.auth.crypto import AuthSecretCipher
from agrivibe.auth.store import PostgresAuthStore
from agrivibe.core.mcp import load_fieldsat
from agrivibe.db.postgres import database_resources, probe_database
from agrivibe.dependencies import build_chat_service, get_settings
from agrivibe.service.farmer_lock import PerFarmerAsyncLock, PostgresFarmerLock

# Print our own INFO lines, such as how long each rerank took. Libraries stay at WARNING.
logging.basicConfig(format="%(levelname)s:     %(name)s: %(message)s")
logging.getLogger("agrivibe").setLevel(logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once when the app starts, before the first request.

    Opens the shared PostgreSQL pool and initializes LangGraph Store/Saver when
    `DATABASE_URL` is configured, falling back to in-memory persistence otherwise.
    FieldSat is always required: the app refuses to start if it cannot be reached,
    and any opened database pool is closed cleanly on failure or shutdown.
    """
    settings = get_settings()
    app.state.database_pool = None
    app.state.store = None
    app.state.checkpointer = None
    app.state.farmer_lock = None
    app.state.auth_store = None
    app.state.auth_http_client = None
    app.state.jwks_client = None

    async with AsyncExitStack() as resources:
        store = None
        checkpointer = None
        farmer_lock = None

        if settings.database_url is not None:
            pool, store, checkpointer = await resources.enter_async_context(
                database_resources(settings.database_url.get_secret_value())
            )
            farmer_lock = PostgresFarmerLock(pool)
            app.state.database_pool = pool
            app.state.store = store
            app.state.checkpointer = checkpointer
            app.state.farmer_lock = farmer_lock
            resources.callback(setattr, app.state, "database_pool", None)
            resources.callback(setattr, app.state, "store", None)
            resources.callback(setattr, app.state, "checkpointer", None)
            resources.callback(setattr, app.state, "farmer_lock", None)
        else:
            farmer_lock = PerFarmerAsyncLock()
            app.state.farmer_lock = farmer_lock
            resources.callback(setattr, app.state, "farmer_lock", None)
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
