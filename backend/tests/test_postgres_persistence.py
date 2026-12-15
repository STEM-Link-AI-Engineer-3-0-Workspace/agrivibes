"""PostgreSQL persistence test infrastructure and URL/schema safety guards (Phase 2.4a)."""

import asyncio
import os
import re
import shlex
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from agrivibe import main
from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.orchestrator.fact_extraction import ExtractedFactCandidate, ExtractedFarmerFacts
from agrivibe.agents.weather import build_weather_agent
from agrivibe.config import Settings
from agrivibe.db.postgres import database_resources
from agrivibe.service.chatting import ChatService
from tests.fakes import FakeVectorStore, ScriptedChatModel, load_fake_fieldsat

ALLOWED_TEST_DB_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
ALLOWED_TEST_DB_SCHEMES = frozenset({"postgres", "postgresql"})
REQUIRED_TEST_DB_NAME = "agrivibe_test"
TEST_SCHEMA_PATTERN = re.compile(r"^test_agrivibe_[0-9a-f]{12}$", re.ASCII)


def validate_test_database_url(raw_url: str | None) -> str:
    """Validate that TEST_DATABASE_URL points only to the dedicated local test database.

    Never includes credentials or the full URL in raised error messages.
    """
    if raw_url is None or not raw_url.strip():
        raise ValueError("TEST_DATABASE_URL must be a non-empty PostgreSQL URL.")

    cleaned = raw_url.strip()
    try:
        parsed = urlsplit(cleaned)
        _ = parsed.port  # Validates numeric port range when present.
    except ValueError as error:
        raise ValueError("TEST_DATABASE_URL is malformed.") from error

    if parsed.scheme.lower() not in ALLOWED_TEST_DB_SCHEMES:
        raise ValueError("TEST_DATABASE_URL must use the postgres:// or postgresql:// scheme.")

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise ValueError("TEST_DATABASE_URL must include a hostname.")
    if hostname not in ALLOWED_TEST_DB_HOSTS:
        raise ValueError(
            "TEST_DATABASE_URL host is not allowed; only localhost, 127.0.0.1, and ::1 are permitted."
        )

    db_name = parsed.path.lstrip("/")
    if not db_name or "/" in db_name:
        raise ValueError("TEST_DATABASE_URL must specify a valid database name.")
    if db_name != REQUIRED_TEST_DB_NAME:
        raise ValueError(f"TEST_DATABASE_URL must target the dedicated '{REQUIRED_TEST_DB_NAME}' database.")

    return cleaned


def validate_test_schema_name(schema: str) -> str:
    """Allow only fixture-generated test schema names matching test_agrivibe_<12 hex>."""
    if not isinstance(schema, str) or not TEST_SCHEMA_PATTERN.fullmatch(schema):
        raise ValueError("Refusing non-fixture schema name; expected 'test_agrivibe_<12 lowercase hex>'.")
    return schema


def _strip_search_path_options(raw_options: str) -> list[str]:
    """Remove any existing search_path directives while preserving unrelated Postgres options."""
    tokens = shlex.split(raw_options)
    kept: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "-c" and i + 1 < len(tokens) and tokens[i + 1].startswith("search_path="):
            i += 2
            continue
        if token.startswith("-csearch_path=") or token.startswith("--search_path="):
            i += 1
            continue
        kept.append(token)
        i += 1
    return kept


def with_search_path(url: str, schema: str) -> str:
    """Return a URL scoped to `schema` via `options=-csearch_path=<schema>`, preserving other params."""
    valid_schema = validate_test_schema_name(schema)
    parsed = urlsplit(url)
    existing_params = parse_qsl(parsed.query, keep_blank_values=True)

    other_params: list[tuple[str, str]] = []
    preserved_tokens: list[str] = []
    for key, value in existing_params:
        if key == "options":
            preserved_tokens.extend(_strip_search_path_options(value))
        else:
            other_params.append((key, value))

    preserved_tokens.append(f"-csearch_path={valid_schema}")
    merged_options = " ".join(preserved_tokens)
    final_params = [*other_params, ("options", merged_options)]
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(final_params), parsed.fragment))


@pytest.fixture
def postgres_schema_url():
    """Provision and tear down an isolated PostgreSQL schema for a single integration test."""
    raw_url = os.getenv("TEST_DATABASE_URL")
    if not raw_url:
        pytest.skip("TEST_DATABASE_URL is not set; skipping PostgreSQL integration test.")

    admin_url = validate_test_database_url(raw_url)
    schema = validate_test_schema_name(f"test_agrivibe_{uuid4().hex[:12]}")
    schema_created = False

    try:
        with psycopg.connect(admin_url, autocommit=True) as admin_conn:
            admin_conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        schema_created = True
        scoped_url = with_search_path(admin_url, schema)
        yield scoped_url
    finally:
        if schema_created:
            safe_schema = validate_test_schema_name(schema)
            with psycopg.connect(admin_url, autocommit=True) as cleanup_conn:
                cleanup_conn.execute(
                    sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(safe_schema))
                )


# --- Offline unit tests (no PostgreSQL server required) ---


@pytest.mark.parametrize(
    "bad_url",
    [
        None,
        "",
        "   ",
        "not-a-url",
        "http://127.0.0.1:5432/agrivibe_test",
        "sqlite:///agrivibe_test.db",
        "postgresql://user:secret-pw-123@127.0.0.1:notaport/agrivibe_test",
        "postgresql://user:secret-pw-123@127.0.0.1:5432",
        "postgresql://user:secret-pw-123@127.0.0.1:5432/",
        "postgresql://user:secret-pw-123@127.0.0.1:5432/agrivibe_test/extra",
        "postgresql:///agrivibe_test",
    ],
)
def test_rejects_missing_or_malformed_test_database_urls(bad_url):
    with pytest.raises(ValueError) as exc_info:
        validate_test_database_url(bad_url)
    assert "secret-pw-123" not in str(exc_info.value)


@pytest.mark.parametrize(
    "good_url",
    [
        "postgresql://user:pw@localhost:5432/agrivibe_test",
        "postgres://user:pw@127.0.0.1:5433/agrivibe_test",
        "postgresql://user:pw@[::1]:5432/agrivibe_test?sslmode=disable",
    ],
)
def test_accepts_only_loopback_hosts(good_url):
    assert validate_test_database_url(good_url) == good_url


@pytest.mark.parametrize(
    "disallowed_url",
    [
        "postgresql://agrivibe:secret-pw-123@postgres:5432/agrivibe_test",
        "postgresql://agrivibe:secret-pw-123@10.0.0.5:5432/agrivibe_test",
        "postgresql://agrivibe:secret-pw-123@192.168.1.20:5432/agrivibe_test",
        "postgresql://agrivibe:secret-pw-123@db.example.com:5432/agrivibe_test",
    ],
)
def test_rejects_compose_postgres_and_remote_hosts(disallowed_url):
    with pytest.raises(ValueError, match="not allowed") as exc_info:
        validate_test_database_url(disallowed_url)
    assert "secret-pw-123" not in str(exc_info.value)


@pytest.mark.parametrize(
    "wrong_db_url",
    [
        "postgresql://agrivibe:secret-pw-123@localhost:5432/agrivibe",
        "postgresql://agrivibe:secret-pw-123@127.0.0.1:5432/postgres",
        "postgresql://agrivibe:secret-pw-123@[::1]:5432/agrivibe_prod",
    ],
)
def test_rejects_non_test_database_names(wrong_db_url):
    with pytest.raises(ValueError, match="agrivibe_test") as exc_info:
        validate_test_database_url(wrong_db_url)
    assert "secret-pw-123" not in str(exc_info.value)


@pytest.mark.parametrize(
    "query",
    [
        "sslmode=disable&options=-csearch_path%3Dpublic+-cstatement_timeout%3D5000&connect_timeout=5",
        "sslmode=disable&options=-c+search_path%3Dpublic+-c+statement_timeout%3D5000&connect_timeout=5",
        (
            "sslmode=disable"
            "&options=-csearch_path%3Dpublic+-c+search_path%3Dother"
            "&options=--search_path%3Dlegacy+-cstatement_timeout%3D5000"
            "&connect_timeout=5"
        ),
    ],
)
def test_with_search_path_preserves_existing_query_params(query):
    schema = "test_agrivibe_0123456789ab"
    base_url = f"postgresql://user:pw@127.0.0.1:5433/agrivibe_test?{query}"

    scoped = with_search_path(base_url, schema)
    params = parse_qsl(urlsplit(scoped).query, keep_blank_values=True)
    param_dict = dict(params)
    options_value = param_dict["options"]

    assert sum(1 for key, _ in params if key == "options") == 1
    assert param_dict["sslmode"] == "disable"
    assert param_dict["connect_timeout"] == "5"
    assert "statement_timeout=5000" in options_value
    assert options_value.count("search_path=") == 1
    assert f"-csearch_path={schema}" in options_value
    assert "search_path=public" not in options_value
    assert "search_path=other" not in options_value
    assert "search_path=legacy" not in options_value


@pytest.mark.parametrize(
    "bad_schema",
    [
        "public",
        "pg_catalog",
        "agrivibe",
        "test_agrivibe_",
        "test_agrivibe_12345",
        "test_agrivibe_0123456789AB",
        "test_agrivibe_0123456789ag",
        "test_agrivibe_0123456789ab; DROP SCHEMA public;",
        "other_prefix_0123456789ab",
    ],
)
def test_cleanup_guard_rejects_public_and_non_fixture_schemas(bad_schema):
    with pytest.raises(ValueError, match="non-fixture schema"):
        validate_test_schema_name(bad_schema)
    with pytest.raises(ValueError, match="non-fixture schema"):
        with_search_path("postgresql://user:pw@127.0.0.1:5433/agrivibe_test", bad_schema)


def _tool_call(name: str, args: dict, call_id: str = "call-0") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


async def _make_chat_service(
    checkpointer,
    store,
    orchestrator_replies: list[AIMessage],
    *,
    fact_extractor=None,
):
    """Build a fresh ChatService + orchestrator backed by the given PostgreSQL checkpointer and store."""
    fieldsat = await load_fake_fieldsat()
    vector_store = FakeVectorStore()
    orchestrator_model = ScriptedChatModel(replies=list(orchestrator_replies))
    orchestrator = build_orchestrator(
        orchestrator_model,
        fieldsat,
        build_weather_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_farm_context_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_fieldoracle_agent(ScriptedChatModel(replies=[]), vector_store),
        build_advisory_agent(ScriptedChatModel(replies=[])),
        checkpointer=checkpointer,
        store=store,
        fact_extractor=fact_extractor,
    )
    return ChatService(orchestrator), orchestrator_model


class _PatternFarmExtractor:
    """Offline extractor for PostgreSQL persistence tests matching explicit field/crop mentions."""

    async def extract(self, farmer_segments):
        text = " ".join(farmer_segments)
        candidates: list[ExtractedFactCandidate] = []
        if "SL-PADDY-MINNERIYA" in text:
            candidates.append(
                ExtractedFactCandidate(
                    field="field_id",
                    value="SL-PADDY-MINNERIYA",
                    evidence="SL-PADDY-MINNERIYA",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            )
        if "SL-TEA-PEDRO" in text:
            candidates.append(
                ExtractedFactCandidate(
                    field="field_id",
                    value="SL-TEA-PEDRO",
                    evidence="SL-TEA-PEDRO",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            )
        if "paddy" in text.casefold():
            candidates.append(
                ExtractedFactCandidate(
                    field="crop",
                    value="paddy",
                    evidence="paddy",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            )
        if "tea" in text.casefold():
            candidates.append(
                ExtractedFactCandidate(
                    field="crop",
                    value="tea",
                    evidence="tea",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            )
        return ExtractedFarmerFacts(candidates=candidates)


@pytest.mark.postgres
def test_chat_service_memory_persists_across_recreated_backend(postgres_schema_url):
    """Real ChatService + FarmerFactExtractionMiddleware persists to PostgreSQL and survives recreated backend resources."""

    async def run():
        # Instance A: open real PostgreSQL resources, persist explicit facts via middleware, then close.
        async with database_resources(postgres_schema_url) as (_pool_a, store_a, checkpointer_a):
            service_a, _model_a = await _make_chat_service(
                checkpointer_a,
                store_a,
                [AIMessage(content="Saved your Minneriya paddy field.")],
                fact_extractor=_PatternFarmExtractor(),
            )
            reply_a = await service_a.chat(
                "My field is SL-PADDY-MINNERIYA and I grow paddy.",
                user_id="farmer-a",
            )
            thread_a = reply_a.thread_id
            saved_a = await store_a.aget(("farmers", "farmer-a"), "farm")
            assert saved_a is not None
            assert saved_a.value == {"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy"}
            del service_a, _model_a

        # Instance B: completely fresh database pool, store, checkpointer, graph, and ChatService.
        async with database_resources(postgres_schema_url) as (_pool_b, store_b, checkpointer_b):
            service_b, model_b = await _make_chat_service(
                checkpointer_b,
                store_b,
                [AIMessage(content="Hello again.")],
                fact_extractor=_PatternFarmExtractor(),
            )
            reply_b = await service_b.chat("Hi", user_id="farmer-a", thread_id=None)
            assert reply_b.thread_id != thread_a
            system_prompt = model_b.received[0][0].text
            assert "This farmer's saved field is SL-PADDY-MINNERIYA (paddy)." in system_prompt

    asyncio.run(run())


@pytest.mark.postgres
def test_low_level_store_jsonb_persistence_and_update_across_reconnect(postgres_schema_url):
    """Low-level AsyncPostgresStore JSONB persistence & update test (NOT application-level fact extraction)."""

    async def run():
        initial_facts = {
            "field_id": "SL-PADDY-MINNERIYA",
            "crop": "paddy",
            "variety": "BG 300",
            "sowing_date": "2026-10-10",
        }

        async with database_resources(postgres_schema_url) as (_pool_a, store_a, _cp_a):
            await store_a.aput(("farmers", "farmer-jsonb"), "farm", initial_facts)

        async with database_resources(postgres_schema_url) as (_pool_b, store_b, _cp_b):
            loaded = await store_b.aget(("farmers", "farmer-jsonb"), "farm")
            assert loaded is not None
            assert loaded.value == initial_facts

            updated = {**loaded.value, "variety": "BG 352"}
            await store_b.aput(("farmers", "farmer-jsonb"), "farm", updated)

        async with database_resources(postgres_schema_url) as (_pool_c, store_c, _cp_c):
            reloaded = await store_c.aget(("farmers", "farmer-jsonb"), "farm")
            assert reloaded is not None
            assert reloaded.value == {
                "field_id": "SL-PADDY-MINNERIYA",
                "crop": "paddy",
                "variety": "BG 352",
                "sowing_date": "2026-10-10",
            }

    asyncio.run(run())


@pytest.mark.postgres
def test_farmer_memory_isolation_and_low_level_adelete(postgres_schema_url):
    """Farmer isolation + low-level store.adelete() test (NOT a DELETE /memory API test)."""

    async def run():
        # Instance A: save distinct farms for farmer-a and farmer-b through FarmerFactExtractionMiddleware.
        async with database_resources(postgres_schema_url) as (_pool_a, store_a, checkpointer_a):
            service_a, _model_a = await _make_chat_service(
                checkpointer_a,
                store_a,
                [
                    AIMessage(content="Saved farmer A."),
                    AIMessage(content="Saved farmer B."),
                ],
                fact_extractor=_PatternFarmExtractor(),
            )
            reply_a = await service_a.chat("My field is SL-PADDY-MINNERIYA and I grow paddy.", user_id="farmer-a")
            reply_b = await service_a.chat("My field is SL-TEA-PEDRO and I grow tea.", user_id="farmer-b")
            thread_a, thread_b = reply_a.thread_id, reply_b.thread_id
            del service_a, _model_a

        # Instance B: verify isolation in new threads, then delete farmer-a's memory at the Store layer.
        async with database_resources(postgres_schema_url) as (_pool_b, store_b, checkpointer_b):
            service_b, model_b = await _make_chat_service(
                checkpointer_b,
                store_b,
                [AIMessage(content="Hi A."), AIMessage(content="Hi B.")],
            )
            new_a = await service_b.chat("Hi", user_id="farmer-a", thread_id=None)
            new_b = await service_b.chat("Hi", user_id="farmer-b", thread_id=None)
            assert new_a.thread_id != thread_a
            assert new_b.thread_id != thread_b

            prompt_a = model_b.received[0][0].text
            prompt_b = model_b.received[1][0].text
            assert "SL-PADDY-MINNERIYA (paddy)" in prompt_a
            assert "SL-TEA-PEDRO" not in prompt_a
            assert "SL-TEA-PEDRO (tea)" in prompt_b
            assert "SL-PADDY-MINNERIYA" not in prompt_b

            await store_b.adelete(("farmers", "farmer-a"), "farm")
            del service_b, model_b

        # Instance C: verify farmer-a's memory is gone while farmer-b's memory persists intact.
        async with database_resources(postgres_schema_url) as (_pool_c, store_c, checkpointer_c):
            assert await store_c.aget(("farmers", "farmer-a"), "farm") is None
            saved_b = await store_c.aget(("farmers", "farmer-b"), "farm")
            assert saved_b is not None
            assert saved_b.value == {"field_id": "SL-TEA-PEDRO", "crop": "tea"}

            service_c, model_c = await _make_chat_service(
                checkpointer_c,
                store_c,
                [AIMessage(content="Hi A again."), AIMessage(content="Hi B again.")],
            )
            await service_c.chat("Hi", user_id="farmer-a", thread_id=None)
            await service_c.chat("Hi", user_id="farmer-b", thread_id=None)
            assert "This farmer's saved field" not in model_c.received[0][0].text
            assert "This farmer's saved field is SL-TEA-PEDRO (tea)." in model_c.received[1][0].text

    asyncio.run(run())


@pytest.mark.postgres
def test_conversation_checkpoint_restores_across_recreated_backend(postgres_schema_url):
    """Real AsyncPostgresSaver persists conversation checkpoints across recreated backend resources."""

    async def run():
        primary_thread = f"thread-persist-{uuid4().hex[:8]}"
        other_thread = f"thread-isolated-{uuid4().hex[:8]}"
        expected_requirements = {
            "field_id": "SL-PADDY-MINNERIYA",
            "crop": "paddy",
            "problem": "check stress",
            "timeframe": "this week",
        }
        primary_config = {"configurable": {"thread_id": primary_thread}}
        other_config = {"configurable": {"thread_id": other_thread}}

        # Instance A: run Turn 1 on an explicit thread ID, verify checkpoint state, then close pool.
        async with database_resources(postgres_schema_url) as (_pool_a, store_a, checkpointer_a):
            service_a, _model_a = await _make_chat_service(
                checkpointer_a,
                store_a,
                [
                    _tool_call("save_requirements", expected_requirements, call_id="save-turn-1"),
                    AIMessage(content="Turn 1 saved."),
                ],
            )
            reply_1 = await service_a.chat(
                "Is my Minneriya field stressed?",
                user_id="farmer-a",
                thread_id=primary_thread,
            )
            assert reply_1.thread_id == primary_thread
            assert reply_1.tools_called == ["save_requirements"]
            assert reply_1.requirements == expected_requirements

            assert await checkpointer_a.aget_tuple(primary_config) is not None
            state_a = await service_a.orchestrator.aget_state(primary_config)
            assert state_a.values["requirements"] == expected_requirements
            assert [m.text for m in state_a.values["messages"] if m.type == "human"] == [
                "Is my Minneriya field stressed?"
            ]
            del service_a, _model_a

        # Instance B: completely fresh database pool, checkpointer, store, graph, and ChatService.
        async with database_resources(postgres_schema_url) as (_pool_b, store_b, checkpointer_b):
            service_b, model_b = await _make_chat_service(
                checkpointer_b,
                store_b,
                [
                    AIMessage(content="Turn 2 reply."),
                    AIMessage(content="Other thread reply."),
                ],
            )

            # Before Turn 2: verify checkpoint tuple and restored state already exist from PostgreSQL.
            assert await checkpointer_b.aget_tuple(primary_config) is not None
            pre_state = await service_b.orchestrator.aget_state(primary_config)
            assert pre_state.values["requirements"] == expected_requirements
            assert [m.text for m in pre_state.values["messages"] if m.type == "human"] == [
                "Is my Minneriya field stressed?"
            ]
            assert any(m.type == "ai" and m.text == "Turn 1 saved." for m in pre_state.values["messages"])

            # Resume the exact same thread without re-calling save_requirements.
            reply_2 = await service_b.chat(
                "What should I do next?",
                user_id="farmer-a",
                thread_id=primary_thread,
            )
            assert reply_2.thread_id == primary_thread
            assert reply_2.tools_called == []
            assert reply_2.requirements == expected_requirements
            assert reply_2.findings == {}

            # Verify the LLM on Turn 2 actually received Turn 1's conversation history plus Turn 2.
            turn_2_non_system = [
                (m.type, m.text)
                for m in model_b.received[0]
                if m.type in {"human", "ai"} and m.text
            ]
            assert turn_2_non_system == [
                ("human", "Is my Minneriya field stressed?"),
                ("ai", "Turn 1 saved."),
                ("human", "What should I do next?"),
            ]

            post_state = await service_b.orchestrator.aget_state(primary_config)
            assert [m.text for m in post_state.values["messages"] if m.type == "human"] == [
                "Is my Minneriya field stressed?",
                "What should I do next?",
            ]

            # Verify a different thread does not inherit primary_thread's checkpoint state.
            reply_other = await service_b.chat(
                "Unrelated question",
                user_id="farmer-a",
                thread_id=other_thread,
            )
            assert reply_other.thread_id == other_thread
            assert reply_other.requirements is None
            other_model_texts = [m.text for m in model_b.received[1] if m.type in {"human", "ai"}]
            assert "Is my Minneriya field stressed?" not in other_model_texts
            assert "Turn 1 saved." not in other_model_texts
            assert "What should I do next?" not in other_model_texts
            other_state = await service_b.orchestrator.aget_state(other_config)
            assert [m.text for m in other_state.values["messages"] if m.type == "human"] == [
                "Unrelated question"
            ]

    asyncio.run(run())


@pytest.mark.postgres
def test_low_level_adelete_thread_isolates_checkpoints(postgres_schema_url):
    """Low-level AsyncPostgresSaver.adelete_thread() test (NOT a REST /threads API or ownership test)."""

    async def run():
        thread_a = f"thread-del-a-{uuid4().hex[:8]}"
        thread_b = f"thread-del-b-{uuid4().hex[:8]}"
        config_a = {"configurable": {"thread_id": thread_a}}
        config_b = {"configurable": {"thread_id": thread_b}}

        # Instance A: persist checkpoints for two distinct threads, then close pool.
        async with database_resources(postgres_schema_url) as (_pool_a, store_a, checkpointer_a):
            service_a, _model_a = await _make_chat_service(
                checkpointer_a,
                store_a,
                [AIMessage(content="Reply A."), AIMessage(content="Reply B.")],
            )
            await service_a.chat("Thread A message.", user_id="farmer-a", thread_id=thread_a)
            await service_a.chat("Thread B message.", user_id="farmer-b", thread_id=thread_b)
            assert await checkpointer_a.aget_tuple(config_a) is not None
            assert await checkpointer_a.aget_tuple(config_b) is not None
            del service_a, _model_a

        # Instance B: delete only thread_a at the Checkpointer layer, then close pool.
        async with database_resources(postgres_schema_url) as (_pool_b, _store_b, checkpointer_b):
            await checkpointer_b.adelete_thread(thread_a)

        # Instance C: verify thread_a has no checkpoint while thread_b remains intact.
        async with database_resources(postgres_schema_url) as (_pool_c, store_c, checkpointer_c):
            assert await checkpointer_c.aget_tuple(config_a) is None
            assert await checkpointer_c.aget_tuple(config_b) is not None

            service_c, _model_c = await _make_chat_service(checkpointer_c, store_c, [])
            state_a = await service_c.orchestrator.aget_state(config_a)
            state_b = await service_c.orchestrator.aget_state(config_b)
            assert state_a.values.get("messages", []) == []
            assert [m.text for m in state_b.values["messages"] if m.type == "human"] == [
                "Thread B message."
            ]

    asyncio.run(run())


def _extract_test_schema(scoped_url: str) -> str:
    params = dict(parse_qsl(urlsplit(scoped_url).query, keep_blank_values=True))
    options = params.get("options", "")
    for token in shlex.split(options):
        if token.startswith("-csearch_path="):
            return validate_test_schema_name(token.removeprefix("-csearch_path="))
    raise AssertionError("Scoped URL did not contain a valid -csearch_path option.")


@pytest.mark.postgres
def test_migrations_created_in_test_schema_not_public(postgres_schema_url):
    """Verify Store and Checkpointer migrations coexist in the generated test schema, not public."""
    schema = _extract_test_schema(postgres_schema_url)
    expected_tables = {
        "store",
        "store_migrations",
        "checkpoints",
        "checkpoint_blobs",
        "checkpoint_writes",
        "checkpoint_migrations",
    }

    async def run():
        async with database_resources(postgres_schema_url) as (pool, _store, _checkpointer):
            async with pool.connection() as conn:
                schema_cur = await conn.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = %s",
                    (schema,),
                )
                schema_tables = {row["table_name"] for row in await schema_cur.fetchall()}

                public_cur = await conn.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'",
                )
                public_tables = {row["table_name"] for row in await public_cur.fetchall()}

                idx_cur = await conn.execute(
                    "SELECT indexname FROM pg_indexes WHERE schemaname = %s",
                    (schema,),
                )
                schema_indexes = {row["indexname"] for row in await idx_cur.fetchall()}

        assert expected_tables.issubset(schema_tables)
        assert "store_prefix_idx" in schema_indexes
        assert expected_tables.isdisjoint(public_tables)

    asyncio.run(run())


@pytest.mark.postgres
def test_readyz_with_real_fastapi_lifespan_and_postgres(postgres_schema_url, monkeypatch):
    """Verify FastAPI lifespan opens a real AsyncConnectionPool, /readyz passes, and shutdown closes it."""
    fieldsat = asyncio.run(load_fake_fieldsat())
    captured: dict[str, object] = {}

    async def fake_load_fieldsat(_url: str):
        return fieldsat

    def fake_build_chat_service(settings, fs, *, checkpointer=None, store=None):
        captured["checkpointer"] = checkpointer
        captured["store"] = store
        return SimpleNamespace(tag="real-pg-chat-service")

    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            openai_api_key="test-key",
            pinecone_api_key="test-key",
            database_url=postgres_schema_url,
        ),
    )
    monkeypatch.setattr(main, "load_fieldsat", fake_load_fieldsat)
    monkeypatch.setattr(main, "build_chat_service", fake_build_chat_service)

    with TestClient(main.app) as client:
        live_pool = main.app.state.database_pool
        assert isinstance(live_pool, AsyncConnectionPool)
        assert live_pool.closed is False
        assert captured["store"] is main.app.state.store
        assert captured["checkpointer"] is main.app.state.checkpointer

        health_res = client.get("/health")
        ready_res = client.get("/readyz")
        assert health_res.status_code == 200
        assert health_res.json() == {"status": "ok"}
        assert ready_res.status_code == 200
        assert ready_res.json() == {"status": "ok"}

    assert live_pool.closed is True
    assert main.app.state.database_pool is None
    assert main.app.state.store is None
    assert main.app.state.checkpointer is None

    post_shutdown_client = TestClient(main.app)
    assert post_shutdown_client.get("/readyz").status_code == 503
    assert post_shutdown_client.get("/readyz").json() == {"detail": "Database is not ready."}
    assert post_shutdown_client.get("/health").status_code == 200
    assert post_shutdown_client.get("/health").json() == {"status": "ok"}
