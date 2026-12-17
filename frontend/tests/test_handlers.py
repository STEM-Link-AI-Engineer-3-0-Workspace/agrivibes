from types import SimpleNamespace

import gradio as gr
import httpx
import pytest

import app
import settings
from api import client
from api.client import AgriVibeClient, AuthenticationRequired, BackendUnavailable, ConversationNotFound
from api.models import ChatReply, Finding, Source, Thread, ThreadSummary, Turn
from contracts import messages
from handlers import auth as auth_handlers
from handlers import chat, conversations

UPDATED = "2026-11-01T10:00:24Z"


class FakeClient:
    """Stands in for AgriVibeClient: canned replies, optional errors, and a record of each call."""

    def __init__(self, reply=None, error=None, threads=(), thread=None):
        self.reply, self.error, self.threads, self.thread, self.calls = reply, error, list(threads), thread, []

    def is_up(self):
        return self.error is None

    def chat(self, message, thread_id=None):
        self.calls.append(("chat", message, thread_id))
        if self.error:
            raise self.error
        return self.reply

    def list_threads(self):
        return self.threads

    def get_thread(self, thread_id):
        self.calls.append(("get_thread", thread_id))
        if self.thread is None:
            raise ConversationNotFound("That conversation no longer exists. Start a new one.")
        return self.thread

    def delete_thread(self, thread_id):
        self.calls.append(("delete_thread", thread_id))

    def feedback(self, trace_id, positive):
        self.calls.append(("feedback", trace_id, positive))


TURN = Turn(
    message="Should I spray?",
    answer="Wait. Heavy rain is expected. [cg-06-fertiliser-3]",
    tools_called=["list_fields", "save_requirements", "ask_weather_agent", "ask_farm_context_agent",
                  "ask_knowledge_agent", "ask_advisory_agent"],
    requirements={"field_id": "SL-PADDY-SAT-FAIL", "crop": "paddy", "problem": "spraying", "timeframe": "this week"},
    findings={
        "weather": Finding(summary="**46 mm** forecast.", data={"rainfall_forecast_next_48_hours_mm": 46.0, "heavy_rain_expected": True}),
        "farm_context": Finding(summary="Satellite data timed out.", data={}),
        "knowledge": Finding(
            summary="Do not spray before rain. [cg-06-fertiliser-3]",
            data={"found": True, "citations": ["cg-06-fertiliser-3"]},
            sources=[Source(id="cg-06-fertiliser-3", source="CG-06.pdf", page=3, text="Avoid spraying…", rerank_score=0.991)],
        ),
    },
    seconds=44.9,
)
REPLY = ChatReply(**TURN.model_dump(), thread_id="thread-1")
SUMMARY = ThreadSummary(thread_id="thread-1", title="Should I spray?", updated_at=UPDATED, turns=1)
FOLLOW_UP = Turn(message="Thanks", answer="You're welcome.", tools_called=[], seconds=2.0)
THREAD = Thread(**SUMMARY.model_dump(), history=[TURN, FOLLOW_UP])


def opening(url_thread_id=None):
    """A stand-in for the gr.Request of a page opened at /?thread=<id>."""
    return SimpleNamespace(query_params={"thread": url_thread_id} if url_thread_id else {})


def text(messages):
    """All the text in a list of chat messages, titles included, for simple `in` checks."""
    return "\n".join(m["content"] + " " + " ".join(str(v) for v in m.get("metadata", {}).values()) for m in messages)


@pytest.fixture
def fake(monkeypatch):
    def use(**kwargs):
        fake_client = FakeClient(**kwargs)
        monkeypatch.setattr(client, "agrivibe", fake_client)  # handlers look it up when they run
        return fake_client
    return use


def test_asking_shows_the_question_and_a_pending_thought_at_once():
    box, messages, question = chat.ask("  Should I spray?  ", [])

    assert box == "" and question == "Should I spray?"
    assert messages[0] == {"role": "user", "content": "Should I spray?"}
    assert messages[1]["metadata"]["status"] == "pending"


def test_an_empty_question_is_refused():
    with pytest.raises(gr.Error):
        chat.ask("   ", [])


def test_a_suggestion_is_asked_as_if_typed():
    _, messages, question = chat.suggest([], gr.SelectData(None, {"index": 0, "value": {"text": "Is it raining?"}}))
    assert question == "Is it raining?" and messages[0]["content"] == "Is it raining?"


def test_answer_fills_the_chat_the_header_and_the_sidebar(fake, caplog):
    client = fake(reply=REPLY, threads=[SUMMARY])

    messages, thread_id, turns, header, threads = chat.answer("Should I spray?", None, [])

    assert client.calls == [("chat", "Should I spray?", None)]  # no farmer id is ever sent
    assert thread_id == "thread-1" and turns == [REPLY]
    assert messages[0] == {"role": "user", "content": "Should I spray?"}
    assert any(m["content"] == "Wait. Heavy rain is expected. [1]" for m in messages)  # the citation became [1]
    assert "Used 1 source" in text(messages)
    assert "Should I spray?" in header and "SL-PADDY-SAT-FAIL" in header
    assert 'data-thread-id="thread-1"' in threads.value
    assert "Should I spray?" in threads.value
    assert "is-active" in threads.value
    assert '"farmer_id": "frm_7f3a9c2e"' in caplog.text
    assert '"specialists": {"weather": "ok", "farm_context": "no_data", "knowledge": "ok"}' in caplog.text


def test_a_backend_failure_is_shown_in_the_chat_not_a_crash(fake):
    fake(error=BackendUnavailable("AgriVibe took too long to answer."))

    messages, thread_id, turns, *_ = chat.answer("Should I spray again?", "thread-1", [TURN])

    assert "took too long" in messages[-1]["content"] and messages[-2]["content"] == "Should I spray again?"
    assert messages[0]["content"] == "Should I spray?"  # earlier turns stay
    assert thread_id == "thread-1" and turns == [TURN]  # the conversation is kept, so the farmer can try again


def test_a_deleted_conversation_starts_fresh(fake):
    fake(error=ConversationNotFound("That conversation no longer exists. Start a new one."))

    messages, thread_id, turns, *_ = chat.answer("Hi", "deleted-thread", [TURN])

    assert "no longer exists" in messages[-1]["content"]
    assert thread_id is None and turns == []


def test_opening_a_conversation_restores_it(fake):
    fake(thread=THREAD, threads=[SUMMARY])

    messages, thread_id, turns, header, _ = conversations.open_thread("thread-1")

    assert [m["content"] for m in messages if m["role"] == "user"] == ["Should I spray?", "Thanks"]
    assert messages[-1]["content"] == "You're welcome."
    assert thread_id == "thread-1" and turns == [TURN, FOLLOW_UP]
    assert "SL-PADDY-SAT-FAIL" in header  # the last field saved, even though the last turn saved none


def test_the_url_reopens_its_conversation(fake):
    fake(thread=THREAD, threads=[SUMMARY])

    alert, _, thread_id, turns, header, threads = conversations.on_load(opening("thread-1"))

    assert alert.visible is False and thread_id == "thread-1" and len(turns) == 2
    assert "Backend online" in header
    assert 'class="app-thread-item is-active" data-thread-id="thread-1"' in threads.value


def test_a_url_conversation_that_is_gone_starts_fresh(fake):
    fake(thread=None, threads=[])

    _, messages, thread_id, turns, *_ = conversations.on_load(opening("deleted-thread"))

    assert messages == [] and thread_id is None and turns == []


def test_a_plain_url_opens_a_new_conversation(fake):
    fake(threads=[SUMMARY])

    _, messages, thread_id, turns, *_ = conversations.on_load(opening())

    assert messages == [] and thread_id is None and turns == []


def test_an_offline_backend_shows_the_alert_and_keeps_the_url_conversation(fake):
    fake(error=BackendUnavailable("down"))

    alert, _, thread_id, _, header, _ = conversations.on_load(opening("thread-1"))

    assert alert.visible is True and "Backend offline" in header
    assert thread_id == "thread-1"  # the URL keeps it, so a reload reopens it once the backend is back


def test_deleting_clears_the_conversation(fake):
    client = fake(threads=[])

    messages, thread_id, turns, *_ = conversations.delete_thread("thread-1", "thread-1")

    assert ("delete_thread", "thread-1") in client.calls
    assert messages == [] and thread_id is None and turns == []


def test_deleting_an_inactive_conversation_keeps_active_chat_and_refreshes_sidebar(fake):
    client = fake(threads=[SUMMARY])

    messages, thread_id, turns, header, threads_html = conversations.delete_thread("thread-2", "thread-1")

    assert ("delete_thread", "thread-2") in client.calls
    assert messages == gr.skip() and thread_id == gr.skip() and turns == gr.skip() and header == gr.skip()
    assert threads_html.visible is True
    assert 'class="app-thread-item is-active" data-thread-id="thread-1"' in threads_html.value


def test_cancelling_the_delete_does_nothing(fake):
    client = fake()
    conversations.delete_thread(None, "thread-1")  # the browser's confirm returned null
    assert client.calls == []


def test_the_chat_sanitises_html_from_the_backend():
    # The presenters emit Markdown only and rely on this for agent and document text.
    assert app.chat.sanitize_html is True


def test_lesson2_answer_keeps_the_active_chat_without_a_saved_thread_list(fake, monkeypatch):
    monkeypatch.setattr(conversations.settings, "BACKEND_MODE", "lesson2")
    fake(reply=REPLY)

    messages, thread_id, turns, _, threads = chat.answer("Should I spray?", None, [])

    assert messages and thread_id == "thread-1" and turns == [REPLY]
    assert threads.visible is False and threads.value == ""


# 👍/👎 (Lesson 3)


def like(index, liked=True):
    return SimpleNamespace(index=index, liked=liked)


def test_a_thumbs_up_on_an_answer_is_sent_for_that_turns_trace(fake, monkeypatch):
    monkeypatch.setattr(gr, "Info", lambda *a, **k: None)
    fake_client = fake()
    turns = [TURN.model_copy(update={"trace_id": "t-1"}), FOLLOW_UP.model_copy(update={"trace_id": "t-2"})]
    shown = messages.chat_messages(turns)
    answers = [i for i, m in enumerate(shown) if m["role"] == "assistant" and not m.get("metadata")]

    chat.feedback(turns, like(answers[-1], liked=False))

    assert fake_client.calls == [("feedback", "t-2", False)]


def test_feedback_on_a_thought_or_an_untraced_reply_sends_nothing(fake):
    fake_client = fake()
    turns = [TURN]  # no trace_id: the backend runs without Langfuse

    chat.feedback(turns, like(1))
    chat.feedback(turns, like(0))

    assert fake_client.calls == []


# Authenticated sidebar refresh regressions (Phase 4.4.4.3.2A)


def test_authenticated_chat_404_forwards_cookie_to_refresh_sidebar(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "BACKEND_MODE", "fullstack")
    seen_threads_cookies: list[str | None] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/chat":
            return httpx.Response(404, json={"detail": "Conversation not found."})
        if req.url.path == "/threads":
            seen_threads_cookies.append(req.headers.get("cookie"))
            return httpx.Response(
                200,
                json=[
                    {
                        "thread_id": "thread-remaining",
                        "title": "Remaining chat",
                        "updated_at": UPDATED,
                        "turns": 1,
                    }
                ],
            )
        raise AssertionError(f"Unexpected {req.method} {req.url.path}")

    monkeypatch.setattr(
        client,
        "agrivibe",
        AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True),
    )
    req = SimpleNamespace(cookies={"agrivibe_session": "alice-tok"}, headers={}, query_params={})

    res = auth_handlers.answer_authenticated("Hi", "deleted-thread", [TURN], request=req)
    chat_msgs, tid, new_turns, _header, threads_html = res[6:]

    assert seen_threads_cookies == ["agrivibe_session=alice-tok"]
    assert "no longer exists" in chat_msgs[-1]["content"]
    assert tid is None and new_turns == []
    assert threads_html.visible is True
    assert 'data-thread-id="thread-remaining"' in threads_html.value
    assert "Remaining chat" in threads_html.value
    assert "is-active" not in threads_html.value


def test_authenticated_chat_404_propagates_401_from_sidebar_refresh(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "BACKEND_MODE", "fullstack")
    seen_calls: list[tuple[str, str, str | None]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_calls.append((req.method, req.url.path, req.headers.get("cookie")))
        if req.url.path == "/chat":
            return httpx.Response(404, json={"detail": "Conversation not found."})
        if req.url.path == "/threads":
            return httpx.Response(401, json={"detail": "Authentication required."})
        raise AssertionError(f"Unexpected {req.method} {req.url.path}")

    monkeypatch.setattr(
        client,
        "agrivibe",
        AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True),
    )
    req = SimpleNamespace(cookies={"agrivibe_session": "expired-tok"}, headers={}, query_params={})

    with pytest.raises(AuthenticationRequired):
        chat.answer("Hi", "deleted-thread", [TURN], request=req, raise_on_unauthenticated=True)
    assert seen_calls == [
        ("POST", "/chat", "agrivibe_session=expired-tok"),
        ("GET", "/threads", "agrivibe_session=expired-tok"),
    ]

    seen_calls.clear()
    res = auth_handlers.answer_authenticated("Hi", "deleted-thread", [TURN], request=req)
    assert seen_calls == [
        ("POST", "/chat", "agrivibe_session=expired-tok"),
        ("GET", "/threads", "agrivibe_session=expired-tok"),
    ]
    assert res[0].visible is True  # auth_gate visible
    assert "expired" in res[1].value.lower()
    assert res[2].visible is False  # chat_area hidden
    assert res[10].visible is False  # threads hidden


def test_authenticated_chat_success_propagates_401_from_sidebar_refresh(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "BACKEND_MODE", "fullstack")
    seen_calls: list[tuple[str, str, str | None]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_calls.append((req.method, req.url.path, req.headers.get("cookie")))
        if req.url.path == "/chat":
            return httpx.Response(
                200,
                json={
                    "message": "Should I spray?",
                    "answer": "Wait for rain to clear.",
                    "tools_called": [],
                    "requirements": None,
                    "findings": {},
                    "seconds": 0.2,
                    "trace_id": None,
                    "thread_id": "thread-1",
                },
            )
        if req.url.path == "/threads":
            return httpx.Response(401, json={"detail": "Authentication required."})
        raise AssertionError(f"Unexpected {req.method} {req.url.path}")

    monkeypatch.setattr(
        client,
        "agrivibe",
        AgriVibeClient("http://backend:8000", transport=httpx.MockTransport(handler), auth_enabled=True),
    )
    req = SimpleNamespace(cookies={"agrivibe_session": "just-expired-tok"}, headers={}, query_params={})

    with pytest.raises(AuthenticationRequired):
        chat.answer("Should I spray?", None, [], request=req, raise_on_unauthenticated=True)
    assert seen_calls == [
        ("POST", "/chat", "agrivibe_session=just-expired-tok"),
        ("GET", "/threads", "agrivibe_session=just-expired-tok"),
    ]

    seen_calls.clear()
    res = auth_handlers.answer_authenticated("Should I spray?", None, [], request=req)
    assert seen_calls == [
        ("POST", "/chat", "agrivibe_session=just-expired-tok"),
        ("GET", "/threads", "agrivibe_session=just-expired-tok"),
    ]
    assert res[0].visible is True  # auth_gate visible
    assert "expired" in res[1].value.lower()
    assert res[2].visible is False  # chat_area hidden
    assert res[10].visible is False  # threads hidden
