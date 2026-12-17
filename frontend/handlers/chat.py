"""Asking and answering: the two events behind every question.

`ask` shows the question at once, with a pending thought, without the queue. Its `.success`
then runs `answer`, which waits for the backend (up to two minutes) and fills the page.
"""

import json
import logging

import gradio as gr

import settings
from api import client
from api.client import AccessForbidden, AuthenticationRequired, BackendUnavailable, ConversationNotFound
from api.models import Turn
from contracts import messages
from handlers.conversations import header_for, thread_list

# One JSON line per chat turn, so a turn can be found and read in the terminal.
logger = logging.getLogger("agrivibe.ui")
logger.setLevel(logging.INFO)


def log_turn(**fields) -> None:
    """Writes one chat turn to the log as a single JSON line without logging auth secrets."""
    payload: dict = {"event": "chat_turn"}
    if not settings.AUTH_ENABLED:
        payload["farmer_id"] = settings.FARMER_ID
    payload.update(fields)
    logger.info(json.dumps(payload))


def ask(text: str, turns: list[Turn]):
    """Shows the question at once, with a pending thought, before the slow backend call starts."""
    question = text.strip()
    if not question:
        raise gr.Error("Type a question first.", duration=3)
    return "", messages.chat_messages(turns, pending=question), question


def suggest(turns: list[Turn], event: gr.SelectData):
    """A suggestion was clicked: ask it as if typed."""
    return ask(event.value["text"], turns)


def answer(
    question: str,
    thread_id: str | None,
    turns: list[Turn],
    request: gr.Request | None = None,
    *,
    raise_on_unauthenticated: bool = False,
):
    """Sends the question to POST /chat and fills the chat, the header and the sidebar."""
    thread_id = thread_id or None  # the hidden textbox holds "" for a new conversation
    cookie_header: str | None = None
    if settings.AUTH_ENABLED:
        from handlers.auth import extract_session_cookie

        cookie_header = extract_session_cookie(request)
        if cookie_header is None:
            log_turn(thread_id=thread_id, status="unauthenticated")
            if raise_on_unauthenticated:
                raise AuthenticationRequired("Please sign in to continue.")
            return (
                messages.chat_messages([], failed=(question, "Please sign in to continue.")),
                None,
                [],
                header_for([]),
                thread_list(None),
            )

    try:
        if settings.AUTH_ENABLED:
            reply = client.agrivibe.chat(question, thread_id, cookie_header=cookie_header)
        else:
            reply = client.agrivibe.chat(question, thread_id)
    except AuthenticationRequired as error:
        log_turn(thread_id=thread_id, status="unauthenticated")
        if raise_on_unauthenticated:
            raise
        return messages.chat_messages([], failed=(question, str(error))), None, [], header_for([]), thread_list(None)
    except AccessForbidden as error:
        log_turn(thread_id=thread_id, status="forbidden")
        return messages.chat_messages(turns, failed=(question, str(error))), None, turns, gr.skip(), gr.skip()
    except ConversationNotFound as error:
        log_turn(thread_id=thread_id, status="not_found")
        return (
            messages.chat_messages([], failed=(question, str(error))),
            None,
            [],
            header_for([]),
            thread_list(None, request=request, raise_on_unauthenticated=raise_on_unauthenticated),
        )
    except BackendUnavailable as error:
        log_turn(thread_id=thread_id, status="error", error=repr(error.__cause__))
        return messages.chat_messages(turns, failed=(question, str(error))), thread_id, turns, gr.skip(), gr.skip()

    log_turn(
        thread_id=reply.thread_id,
        status="ok",
        seconds=reply.seconds,
        field_id=reply.field_id,
        tools_called=reply.tools_called,
        specialists={name: "ok" if finding.ok else "no_data" for name, finding in reply.findings.items()},
    )
    turns = turns + [reply]
    return (
        messages.chat_messages(turns),
        reply.thread_id,
        turns,
        header_for(turns),
        thread_list(reply.thread_id, request=request, raise_on_unauthenticated=raise_on_unauthenticated),
    )


def feedback(turns: list[Turn], event: gr.LikeData, request: gr.Request | None = None) -> None:
    """👍/👎 under an answer: send it to the backend for that turn's Langfuse trace (Lesson 3)."""
    n = messages.answer_turns(turns).get(event.index if isinstance(event.index, int) else event.index[0])
    if n is None or event.liked is None or not turns[n].trace_id:
        return  # a thought or a source, an undone vote, or a reply without tracing
    try:
        if settings.AUTH_ENABLED:
            from handlers.auth import extract_session_cookie

            cookie_header = extract_session_cookie(request)
            client.agrivibe.feedback(turns[n].trace_id, positive=bool(event.liked), cookie_header=cookie_header)
        else:
            client.agrivibe.feedback(turns[n].trace_id, positive=bool(event.liked))
    except BackendUnavailable as error:
        raise gr.Error(str(error), duration=4) from error
    log_turn(thread_id=None, status="feedback", trace_id=turns[n].trace_id, positive=bool(event.liked))
    gr.Info("Thanks, your feedback was recorded.", duration=2)
