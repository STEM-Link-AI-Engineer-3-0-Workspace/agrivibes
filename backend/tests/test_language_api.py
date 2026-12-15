from langchain_core.messages import AIMessage

from agrivibe.dependencies import get_chat_service
from agrivibe.main import app
from agrivibe.service.chatting import ChatService
from tests.fakes import ScriptedChatModel
from tests.test_chat import chat, use_orchestrator


def setup_language_chat(vector_store, translations):
    agent, models = use_orchestrator(
        vector_store,
        orchestrator=[AIMessage(content="Rainfall was 20 mm in SL-PADDY-MINNERIYA.")],
    )

    language_model = ScriptedChatModel(replies=[AIMessage(content=text) for text in translations])

    service = ChatService(
        agent,
        language_model=language_model,
    )

    app.dependency_overrides[get_chat_service] = lambda: service

    return models, language_model


def test_sinhala_message_returns_sinhala_answer(client, vector_store):
    models, language_model = setup_language_chat(
        vector_store,
        [
            "Does my field need rain?",
            "__PROTECTED_1__ සඳහා වර්ෂාපතනය __PROTECTED_0__ mm විය.",
        ],
    )

    body = chat(client, "මගේ කුඹුරට වතුර අවශ්‍යද?")

    assert body["language"] == "si"
    assert body["answer"] == "SL-PADDY-MINNERIYA සඳහා වර්ෂාපතනය 20 mm විය."
    assert body["message"] == "මගේ කුඹුරට වතුර අවශ්‍යද?"

    # The orchestrator receives the English translation.
    assert models["orchestrator"].received[0][-1].text == ("Does my field need rain?")

    assert language_model.calls == 2


def test_changed_number_returns_english_fallback(client, vector_store):
    setup_language_chat(
        vector_store,
        [
            "Does my field need rain?",
            "SL-PADDY-MINNERIYA සඳහා වර්ෂාපතනය 25 mm විය.",
        ],
    )

    body = chat(client, "මගේ කුඹුරට වතුර අවශ්‍යද?")

    assert body["language"] == "si"
    assert "Rainfall was 20 mm" in body["answer"]
    assert "25 mm" not in body["answer"]
    assert "could not be verified" in body["answer"]


def test_english_message_skips_translation(client, vector_store):
    _, language_model = setup_language_chat(
        vector_store,
        [],
    )

    body = chat(client, "Does my field need rain?")

    assert body["language"] == "en"
    assert body["answer"] == ("Rainfall was 20 mm in SL-PADDY-MINNERIYA.")
    assert language_model.calls == 0


def test_mixed_sinhala_english_message_is_detected(client, vector_store):
    setup_language_chat(
        vector_store,
        [
            "Does my Minneriya field need rain?",
            "SL-PADDY-MINNERIYA සඳහා වර්ෂාපතනය 20 mm විය.",
        ],
    )

    body = chat(
        client,
        "මගේ Minneriya field එකට rain අවශ්‍යද?",
    )

    assert body["language"] == "si"
