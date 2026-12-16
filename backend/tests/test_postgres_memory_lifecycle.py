"""Phase 4.2: End-to-end PostgreSQL 17 farmer-memory lifecycle integration tests."""

from __future__ import annotations

import asyncio
import base64
from uuid import uuid4

import httpx
import psycopg
import pytest
from fastapi import FastAPI
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.orchestrator.fact_extraction import ExtractedFactCandidate, ExtractedFarmerFacts
from agrivibe.agents.weather import build_weather_agent
from agrivibe.api.chat import router as chat_router
from agrivibe.api.memory import router as memory_router
from agrivibe.auth.crypto import AuthSecretCipher
from agrivibe.auth.store import PostgresAuthStore
from agrivibe.config import Settings
from agrivibe.db.postgres import database_resources
from agrivibe.dependencies import get_settings
from agrivibe.service.chatting import ChatService
from agrivibe.service.farmer_lock import PostgresFarmerLock
from tests.fakes import FakeVectorStore, ScriptedChatModel, load_fake_fieldsat

_TEST_ENC_KEY = base64.urlsafe_b64encode(bytes(range(32))).decode("ascii")


def _auth_settings(db_url: str) -> Settings:
    return Settings(
        _env_file=None,
        openai_api_key="test-key",
        pinecone_api_key="test-key",
        database_url=db_url,
        auth_enabled=True,
        cognito_region="ap-southeast-2",
        cognito_user_pool_id="ap-southeast-2_Lifecycle1",
        cognito_client_id="lifecycle-client",
        cognito_domain="https://agrivibe-test.auth.ap-southeast-2.amazoncognito.com",
        cognito_redirect_uri="http://localhost:8000/auth/callback",
        auth_public_origin="http://localhost:8000",
        auth_frontend_url="http://localhost:7860",
        auth_cookie_secure=False,
        auth_cookie_same_site="lax",
        auth_session_max_age=3600,
        auth_transaction_ttl=600,
        auth_encryption_key_id="k1",
        auth_encryption_key=_TEST_ENC_KEY,
    )


class _LifecycleFactExtractor:
    """Deterministic offline extractor for end-to-end PostgreSQL lifecycle tests.

    Emits explicit candidates matching the farmer's message, plus an intentionally
    unsupported `field_name` candidate on initial setup to prove evidence validation
    never invents unstated facts.
    """

    async def extract(self, farmer_segments):
        text = " ".join(farmer_segments)
        candidates: list[ExtractedFactCandidate] = []

        if "FIELD-001" in text:
            candidates.append(
                ExtractedFactCandidate(
                    field="field_id",
                    value="FIELD-001",
                    evidence="FIELD-001",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            )
            # Unsupported hallucinated candidate: must be rejected by evidence validation.
            candidates.append(
                ExtractedFactCandidate(
                    field="field_name",
                    value="Hallucinated Valley",
                    evidence="Hallucinated Valley",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            )
        if "Rice" in text:
            candidates.append(
                ExtractedFactCandidate(
                    field="crop",
                    value="Rice",
                    evidence="Rice",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            )
        if "BG 352" in text and "not BG 300" in text:
            candidates.append(
                ExtractedFactCandidate(
                    field="variety",
                    value="BG 352",
                    evidence="BG 352",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="correction",
                )
            )
            candidates.append(
                ExtractedFactCandidate(
                    field="variety",
                    value="BG 300",
                    evidence="not BG 300",
                    owner="farmer",
                    polarity="negative",
                    certainty="certain",
                    temporal="current",
                    intent="retraction",
                )
            )
        elif "BG 300" in text:
            candidates.append(
                ExtractedFactCandidate(
                    field="variety",
                    value="BG 300",
                    evidence="BG 300",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            )
        if "2026-10-10" in text:
            candidates.append(
                ExtractedFactCandidate(
                    field="sowing_date",
                    value="2026-10-10",
                    evidence="2026-10-10",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            )
        if "FIELD-002" in text:
            candidates.append(
                ExtractedFactCandidate(
                    field="field_id",
                    value="FIELD-002",
                    evidence="FIELD-002",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            )
        if "Tea" in text:
            candidates.append(
                ExtractedFactCandidate(
                    field="crop",
                    value="Tea",
                    evidence="Tea",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            )
        if "TRI 2025" in text:
            candidates.append(
                ExtractedFactCandidate(
                    field="variety",
                    value="TRI 2025",
                    evidence="TRI 2025",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            )
        if "2026-09-15" in text:
            candidates.append(
                ExtractedFactCandidate(
                    field="sowing_date",
                    value="2026-09-15",
                    evidence="2026-09-15",
                    owner="farmer",
                    polarity="positive",
                    certainty="certain",
                    temporal="current",
                    intent="assertion",
                )
            )

        return ExtractedFarmerFacts(candidates=candidates)


def _system_prompt_text(model_call: list) -> str:
    return "\n".join(str(msg.content) for msg in model_call if isinstance(msg, SystemMessage))


_ACK_HEADER = "Committed farm-memory updates for this turn:"
_NEUTRAL_REPLY = "How can I help with your farm today?"


class _PromptAwareAckChatModel(BaseChatModel):
    """Deterministic fake chat model that emits a user-visible acknowledgement ONLY
    when the incoming SystemMessage contains the committed farm-memory update header.
    """

    received: list[list] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "prompt-aware-ack"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        recorded = list(messages)
        self.received.append(recorded)
        sys_text = _system_prompt_text(recorded)
        if _ACK_HEADER in sys_text:
            after_header = sys_text.split(_ACK_HEADER, 1)[1]
            ack_items = [
                line.removeprefix("- ").strip()
                for line in after_header.splitlines()
                if line.startswith("- ")
            ]
            if ack_items:
                content = f"Noted — I've recorded your farm updates: {'; '.join(ack_items)}."
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=_NEUTRAL_REPLY))])


async def _build_instance(
    *,
    db_url: str,
    pool,
    store,
    checkpointer,
    fact_extractor=None,
):
    cipher = AuthSecretCipher(active_key_id="k1", active_key=bytes(range(32)))
    auth_store = PostgresAuthStore(pool, cipher)
    await auth_store.setup()
    farmer_lock = PostgresFarmerLock(pool)
    fieldsat = await load_fake_fieldsat()
    model = _PromptAwareAckChatModel()
    orchestrator = build_orchestrator(
        model,
        fieldsat,
        build_weather_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_farm_context_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_fieldoracle_agent(ScriptedChatModel(replies=[]), FakeVectorStore()),
        build_advisory_agent(ScriptedChatModel(replies=[])),
        checkpointer=checkpointer,
        store=store,
        fact_extractor=fact_extractor,
        farmer_lock=farmer_lock,
    )
    chat_service = ChatService(orchestrator)

    app = FastAPI()
    app.include_router(chat_router)
    app.include_router(memory_router)
    app.state.store = store
    app.state.auth_store = auth_store
    app.state.farmer_lock = farmer_lock
    app.state.chat_service = chat_service
    settings = _auth_settings(db_url)
    app.dependency_overrides[get_settings] = lambda: settings
    return app, auth_store, model


@pytest.mark.postgres
def test_postgres_full_farmer_memory_lifecycle(postgres_schema_url):
    """End-to-end PG 17 proof: extract -> restart -> retrieve -> correct & ack -> delete -> isolate & keep checkpoints."""

    async def run():
        suffix = uuid4().hex[:8]
        farmer_a = f"cognito-sub-farmer-a-{suffix}"
        farmer_b = f"cognito-sub-farmer-b-{suffix}"
        thread_a1 = f"thread-a1-{suffix}"
        thread_a2 = f"thread-a2-{suffix}"
        thread_a3 = f"thread-a3-{suffix}"
        thread_b1 = f"thread-b1-{suffix}"
        thread_b2 = f"thread-b2-{suffix}"
        extractor = _LifecycleFactExtractor()

        # --- Step A: Instance 1 — Explicit fact extraction for Farmer A and Farmer B ---
        async with database_resources(postgres_schema_url) as (pool_1, store_1, checkpointer_1):
            app_1, auth_store_1, model_1 = await _build_instance(
                db_url=postgres_schema_url,
                pool=pool_1,
                store=store_1,
                checkpointer=checkpointer_1,
                fact_extractor=extractor,
            )
            sess_a = await auth_store_1.create_session(user_id=farmer_a, max_age_seconds=3600)
            sess_b = await auth_store_1.create_session(user_id=farmer_b, max_age_seconds=3600)

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_1),
                base_url="http://localhost:8000",
                cookies={"agrivibe_session": sess_a.raw_token},
            ) as client_a1:
                resp_a1 = await client_a1.post(
                    "/chat",
                    json={
                        "message": "My field is FIELD-001, I grow Rice variety BG 300, and my sowing date is 2026-10-10.",
                        "thread_id": thread_a1,
                    },
                )
                assert resp_a1.status_code == 200
                body_a1 = resp_a1.json()
                assert body_a1["thread_id"] == thread_a1
                assert "Saved field ID: FIELD-001" in body_a1["answer"]
                assert "Saved variety: BG 300" in body_a1["answer"]
                assert "Saved sowing date: 2026-10-10" in body_a1["answer"]

            saved_a = await store_1.aget(("farmers", farmer_a), "farm")
            assert saved_a is not None
            assert saved_a.value == {
                "field_id": "FIELD-001",
                "crop": "Rice",
                "variety": "BG 300",
                "sowing_date": "2026-10-10",
            }
            assert "field_name" not in saved_a.value

            # Turn 1 system prompt must acknowledge newly persisted facts.
            turn1_sys = _system_prompt_text(model_1.received[0])
            assert "Committed farm-memory updates for this turn:" in turn1_sys
            assert "- Saved field ID: FIELD-001" in turn1_sys
            assert "- Saved crop: Rice" in turn1_sys
            assert "- Saved variety: BG 300" in turn1_sys
            assert "- Saved sowing date: 2026-10-10" in turn1_sys

            # Add nested namespace records under Farmer A to verify recursive deletion in Step D.
            await store_1.aput(("farmers", farmer_a, "notes"), "season", {"note": "Maha"})
            await store_1.aput(("farmers", farmer_a, "notes", "2026"), "pest", {"note": "leaf folder"})

            # Farmer B saves independent memory on Instance 1.
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_1),
                base_url="http://localhost:8000",
                cookies={"agrivibe_session": sess_b.raw_token},
            ) as client_b1:
                resp_b1 = await client_b1.post(
                    "/chat",
                    json={
                        "message": "My field is FIELD-002, I grow Tea variety TRI 2025, sowing date 2026-09-15.",
                        "thread_id": thread_b1,
                    },
                )
                assert resp_b1.status_code == 200

            saved_b = await store_1.aget(("farmers", farmer_b), "farm")
            assert saved_b is not None
            assert saved_b.value == {
                "field_id": "FIELD-002",
                "crop": "Tea",
                "variety": "TRI 2025",
                "sowing_date": "2026-09-15",
            }

        # --- Steps B, C, D: Instance 2 — Completely recreated PostgreSQL resources ---
        async with database_resources(postgres_schema_url) as (pool_2, store_2, checkpointer_2):
            app_2, _auth_store_2, model_2 = await _build_instance(
                db_url=postgres_schema_url,
                pool=pool_2,
                store=store_2,
                checkpointer=checkpointer_2,
                fact_extractor=extractor,
            )

            # Step B: Verify saved facts survived pool recreation and load into a brand-new thread.
            reloaded_a = await store_2.aget(("farmers", farmer_a), "farm")
            assert reloaded_a is not None
            assert reloaded_a.value == {
                "field_id": "FIELD-001",
                "crop": "Rice",
                "variety": "BG 300",
                "sowing_date": "2026-10-10",
            }

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_2),
                base_url="http://localhost:8000",
                cookies={"agrivibe_session": sess_a.raw_token},
            ) as client_a2:
                resp_new_thread = await client_a2.post(
                    "/chat",
                    json={
                        "message": "What should I inspect this week?",
                        "thread_id": thread_a2,
                    },
                )
                assert resp_new_thread.status_code == 200
                assert resp_new_thread.json()["answer"] == _NEUTRAL_REPLY
                new_thread_sys = _system_prompt_text(model_2.received[0])
                assert "FIELD-001" in new_thread_sys
                assert "Rice" in new_thread_sys
                assert "BG 300" in new_thread_sys
                assert "2026-10-10" in new_thread_sys
                assert "Committed farm-memory updates for this turn:" not in new_thread_sys

                # Step C: Explicitly correct variety from BG 300 to BG 352.
                resp_correct = await client_a2.post(
                    "/chat",
                    json={
                        "message": "Actually my variety is BG 352, not BG 300.",
                        "thread_id": thread_a2,
                    },
                )
                assert resp_correct.status_code == 200
                answer_correct = resp_correct.json()["answer"]
                assert "Updated variety: BG 300 -> BG 352" in answer_correct
                assert answer_correct != _NEUTRAL_REPLY

                corrected_a = await store_2.aget(("farmers", farmer_a), "farm")
                assert corrected_a is not None
                assert corrected_a.value == {
                    "field_id": "FIELD-001",
                    "crop": "Rice",
                    "variety": "BG 352",
                    "sowing_date": "2026-10-10",
                }
                assert corrected_a.value["variety"] != "BG 300"

                correction_sys = _system_prompt_text(model_2.received[1])
                assert "Committed farm-memory updates for this turn:" in correction_sys
                assert "- Updated variety: BG 300 -> BG 352" in correction_sys

                # Step D: Farmer A cannot delete Farmer B, then deletes own memory (root + nested).
                resp_forbid = await client_a2.delete(
                    f"/memory/{farmer_b}",
                    headers={"Origin": "http://localhost:7860"},
                )
                assert resp_forbid.status_code == 403

                resp_del = await client_a2.delete(
                    f"/memory/{farmer_a}",
                    headers={"Origin": "http://localhost:7860"},
                )
                assert resp_del.status_code == 200
                assert resp_del.json() == {
                    "user_id": farmer_a,
                    "deleted": True,
                    "deleted_count": 3,
                }
                assert await store_2.asearch(("farmers", farmer_a), limit=100) == []

        # --- Step E: Instance 3 — Verify deletion persists, Farmer B intact, checkpoints preserved, strict isolation ---
        async with database_resources(postgres_schema_url) as (pool_3, store_3, checkpointer_3):
            app_3, _auth_store_3, model_3 = await _build_instance(
                db_url=postgres_schema_url,
                pool=pool_3,
                store=store_3,
                checkpointer=checkpointer_3,
                fact_extractor=extractor,
            )

            # Farmer A's memory remains absent after resource recreation.
            assert await store_3.asearch(("farmers", farmer_a), limit=100) == []

            # Farmer B's memory remains completely intact.
            intact_b = await store_3.aget(("farmers", farmer_b), "farm")
            assert intact_b is not None
            assert intact_b.value == {
                "field_id": "FIELD-002",
                "crop": "Tea",
                "variety": "TRI 2025",
                "sowing_date": "2026-09-15",
            }

            # Existing conversation checkpoints for both farmers were NOT deleted.
            assert await checkpointer_3.aget_tuple({"configurable": {"thread_id": thread_a1}}) is not None
            assert await checkpointer_3.aget_tuple({"configurable": {"thread_id": thread_a2}}) is not None
            assert await checkpointer_3.aget_tuple({"configurable": {"thread_id": thread_b1}}) is not None

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_3),
                base_url="http://localhost:8000",
                cookies={"agrivibe_session": sess_a.raw_token},
            ) as client_a3:
                # Farmer A cannot access Farmer B's conversation thread.
                assert (
                    await client_a3.post("/chat", json={"message": "Peek", "thread_id": thread_b1})
                ).status_code == 403

                # Farmer A's new chat has no residual farm facts in prompt.
                resp_a3 = await client_a3.post("/chat", json={"message": "Hello again", "thread_id": thread_a3})
                assert resp_a3.status_code == 200
                a3_sys = _system_prompt_text(model_3.received[0])
                assert "FIELD-001" not in a3_sys
                assert "BG 352" not in a3_sys
                assert "FIELD-002" not in a3_sys

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_3),
                base_url="http://localhost:8000",
                cookies={"agrivibe_session": sess_b.raw_token},
            ) as client_b3:
                # Farmer B cannot access Farmer A's conversation thread or delete Farmer A.
                assert (
                    await client_b3.post("/chat", json={"message": "Peek", "thread_id": thread_a1})
                ).status_code == 403
                assert (
                    await client_b3.delete(f"/memory/{farmer_a}", headers={"Origin": "http://localhost:7860"})
                ).status_code == 403

                # Farmer B's new chat receives only Farmer B's facts.
                resp_b3 = await client_b3.post("/chat", json={"message": "Check my crop", "thread_id": thread_b2})
                assert resp_b3.status_code == 200
                b3_sys = _system_prompt_text(model_3.received[1])
                assert "FIELD-002" in b3_sys
                assert "Tea" in b3_sys
                assert "TRI 2025" in b3_sys
                assert "FIELD-001" not in b3_sys
                assert "BG 352" not in b3_sys

    asyncio.run(run())


@pytest.mark.postgres
def test_postgres_failed_memory_write_emits_no_acknowledgement(postgres_schema_url):
    """Real PG 17: if the PostgreSQL Store write fails, POST /chat emits no user-visible acknowledgement."""

    class _WriteFailingPostgresStoreProxy:
        def __init__(self, real_store):
            self._real_store = real_store
            self.aput_attempted = False

        async def aget(self, *args, **kwargs):
            return await self._real_store.aget(*args, **kwargs)

        async def asearch(self, *args, **kwargs):
            return await self._real_store.asearch(*args, **kwargs)

        async def aput(self, *args, **kwargs):
            self.aput_attempted = True
            raise psycopg.OperationalError("simulated PostgreSQL write failure")

        def __getattr__(self, name: str):
            return getattr(self._real_store, name)

    async def run():
        suffix = uuid4().hex[:8]
        farmer_id = f"cognito-sub-write-fail-{suffix}"
        thread_id = f"thread-write-fail-{suffix}"
        async with database_resources(postgres_schema_url) as (pool, store, checkpointer):
            await store.aput(
                ("farmers", farmer_id),
                "farm",
                {"field_id": "FIELD-001", "crop": "Rice", "variety": "BG 300", "sowing_date": "2026-10-10"},
            )

            failing_proxy = _WriteFailingPostgresStoreProxy(store)
            app, auth_store, model = await _build_instance(
                db_url=postgres_schema_url,
                pool=pool,
                store=failing_proxy,
                checkpointer=checkpointer,
                fact_extractor=_LifecycleFactExtractor(),
            )
            session = await auth_store.create_session(user_id=farmer_id, max_age_seconds=3600)

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost:8000",
                cookies={"agrivibe_session": session.raw_token},
            ) as client:
                resp = await client.post(
                    "/chat",
                    json={
                        "message": "Actually my variety is BG 352, not BG 300.",
                        "thread_id": thread_id,
                    },
                )
                assert resp.status_code == 200
                answer = resp.json()["answer"]

            assert failing_proxy.aput_attempted is True

            # Real PostgreSQL still holds the original variety.
            persisted = await store.aget(("farmers", farmer_id), "farm")
            assert persisted is not None
            assert persisted.value["variety"] == "BG 300"

            # System prompt must not include committed-update instructions.
            sys_prompt = _system_prompt_text(model.received[0])
            assert _ACK_HEADER not in sys_prompt
            assert "BG 352" not in sys_prompt

            # Actual returned assistant response must be neutral and never claim BG 352 was saved.
            assert answer == _NEUTRAL_REPLY
            assert "BG 352" not in answer
            assert "Updated variety" not in answer
            assert "recorded your farm updates" not in answer

    asyncio.run(run())


@pytest.mark.postgres
def test_postgres_delete_memory_handles_over_100_records_across_batches(postgres_schema_url):
    """Real PG 17: DELETE /memory/{user_id} deletes >100 records across multiple batches and persists."""

    async def run():
        suffix = uuid4().hex[:8]
        farmer_bulk = f"cognito-sub-bulk-{suffix}"
        farmer_other = f"cognito-sub-other-{suffix}"

        async with database_resources(postgres_schema_url) as (pool_1, store_1, checkpointer_1):
            app_1, auth_store_1, _ = await _build_instance(
                db_url=postgres_schema_url,
                pool=pool_1,
                store=store_1,
                checkpointer=checkpointer_1,
            )
            sess_bulk = await auth_store_1.create_session(user_id=farmer_bulk, max_age_seconds=3600)

            await store_1.aput(("farmers", farmer_bulk), "farm", {"field_id": "FIELD-BULK"})
            for idx in range(124):
                ns = ("farmers", farmer_bulk, "history") if idx % 2 == 0 else ("farmers", farmer_bulk, "history", "2026")
                await store_1.aput(ns, f"item-{idx:03d}", {"idx": idx})

            await store_1.aput(("farmers", farmer_other), "farm", {"field_id": "FIELD-OTHER"})

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_1),
                base_url="http://localhost:8000",
                cookies={"agrivibe_session": sess_bulk.raw_token},
            ) as client:
                res = await client.delete(
                    f"/memory/{farmer_bulk}",
                    headers={"Origin": "http://localhost:7860"},
                )
                assert res.status_code == 200
                assert res.json() == {
                    "user_id": farmer_bulk,
                    "deleted": True,
                    "deleted_count": 125,
                }

        # Recreate PostgreSQL resources and verify all 125 records are gone while sibling remains.
        async with database_resources(postgres_schema_url) as (_pool_2, store_2, _cp_2):
            assert await store_2.asearch(("farmers", farmer_bulk), limit=200) == []
            other_saved = await store_2.aget(("farmers", farmer_other), "farm")
            assert other_saved is not None
            assert other_saved.value == {"field_id": "FIELD-OTHER"}

    asyncio.run(run())
