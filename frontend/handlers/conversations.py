"""The conversation list: opening the page, opening, starting and deleting conversations.

Every handler that changes the open conversation returns the same five values, in the order of
`conversation` in app.py: the chat, the thread id, the turns, the header and the sidebar list.
"""

import gradio as gr

import settings
from api import client
from api.client import AuthenticationRequired, BackendUnavailable, ConversationNotFound
from api.models import Turn
from contracts import messages, page


def header_for(turns: list[Turn], online: bool | None = True) -> str:
    """The line above the chat: the first question, and the field last saved in memory."""
    field = next((turn.field_id for turn in reversed(turns) if turn.field_id), None)
    return page.header(turns[0].message if turns else None, field, online)


def _cookie_for(request: gr.Request | None) -> str | None:
    if not settings.AUTH_ENABLED:
        return None
    from handlers.auth import extract_session_cookie

    return extract_session_cookie(request)


def thread_list(
    selected: str | None,
    request: gr.Request | None = None,
    *,
    raise_on_unauthenticated: bool = False,
):
    """The sidebar's conversations, freshly loaded, with one highlighted. Unchanged if the backend is down."""
    if settings.BACKEND_MODE == "lesson2":
        return gr.HTML(value="", visible=False)
    try:
        if settings.AUTH_ENABLED:
            threads = client.agrivibe.list_threads(cookie_header=_cookie_for(request))
        else:
            threads = client.agrivibe.list_threads()
        return gr.HTML(value=page.thread_list_html(threads, selected=selected), visible=True)
    except AuthenticationRequired:
        if raise_on_unauthenticated:
            raise
        return gr.skip()
    except BackendUnavailable:
        return gr.skip()


def opened(
    thread_id: str,
    request: gr.Request | None = None,
    *,
    raise_on_unauthenticated: bool = False,
):
    """One saved conversation, loaded from the backend."""
    if settings.AUTH_ENABLED:
        thread = client.agrivibe.get_thread(thread_id, cookie_header=_cookie_for(request))
    else:
        thread = client.agrivibe.get_thread(thread_id)
    return (
        messages.chat_messages(thread.history),
        thread_id,
        thread.history,
        header_for(thread.history),
        thread_list(thread_id, request=request, raise_on_unauthenticated=raise_on_unauthenticated),
    )


def fresh(
    request: gr.Request | None = None,
    *,
    raise_on_unauthenticated: bool = False,
):
    """A new, empty conversation. The backend still remembers the farmer's field from earlier ones."""
    return (
        [],
        None,
        [],
        header_for([]),
        thread_list(None, request=request, raise_on_unauthenticated=raise_on_unauthenticated),
    )


def on_load(request: gr.Request, *, raise_on_unauthenticated: bool = False):
    """Fills the page when it opens, with the conversation the URL names (`?thread=<id>`).

    The URL is the only place the open conversation is kept, so a refresh, a bookmark or a shared
    link all reopen it. Returns the offline alert first, then the five conversation values.
    """
    url_thread_id = request.query_params.get("thread") or None
    if not client.agrivibe.is_up():
        offline = gr.Markdown(page.offline_alert(settings.API), visible=True)
        # Keep the URL's thread: once the backend is back, a reload reopens the conversation.
        return offline, [], url_thread_id, [], header_for([], online=False), gr.skip()
    if url_thread_id:
        try:
            return (
                gr.Markdown(visible=False),
                *opened(url_thread_id, request=request, raise_on_unauthenticated=raise_on_unauthenticated),
            )
        except AuthenticationRequired:
            if raise_on_unauthenticated:
                raise
        except BackendUnavailable:  # deleted, or never existed: start fresh, and the URL drops it
            pass
    return (
        gr.Markdown(visible=False),
        *fresh(request=request, raise_on_unauthenticated=raise_on_unauthenticated),
    )


def open_thread(
    thread_id: str | None,
    request: gr.Request | None = None,
    *,
    raise_on_unauthenticated: bool = False,
):
    """Opens the conversation picked in the sidebar."""
    if not thread_id:
        return (gr.skip(),) * 5
    try:
        return opened(thread_id, request=request, raise_on_unauthenticated=raise_on_unauthenticated)
    except AuthenticationRequired:
        if raise_on_unauthenticated:
            raise
        gr.Warning("Please sign in to continue.")
        return fresh(request=request)
    except BackendUnavailable as error:
        gr.Warning(str(error))
        return fresh(request=request, raise_on_unauthenticated=raise_on_unauthenticated)


def delete_thread(
    thread_id: str | None,
    active_thread_id: str | None = None,
    request: gr.Request | None = None,
    *,
    raise_on_unauthenticated: bool = False,
):
    """Deletes one conversation (active or inactive), after the browser asked the farmer to confirm.

    - If the deleted conversation is active (or `active_thread_id` is omitted), starts a new chat.
    - If an inactive conversation is deleted from the sidebar, keeps the active chat open and
      refreshes only the sidebar list.
    """
    if not thread_id:
        return (gr.skip(),) * 5
    try:
        if settings.AUTH_ENABLED:
            from handlers.auth import extract_origin_headers

            origin, referer = extract_origin_headers(request)
            client.agrivibe.delete_thread(
                thread_id,
                cookie_header=_cookie_for(request),
                origin=origin,
                referer=referer,
            )
        else:
            client.agrivibe.delete_thread(thread_id)
    except AuthenticationRequired:
        if raise_on_unauthenticated:
            raise
        gr.Warning("Please sign in to continue.")
        return (gr.skip(),) * 5
    except ConversationNotFound:
        pass  # already gone
    except BackendUnavailable as error:
        gr.Warning(str(error))
        return (gr.skip(),) * 5
    gr.Info("Conversation deleted.")
    if active_thread_id and active_thread_id != thread_id:
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            thread_list(active_thread_id, request=request, raise_on_unauthenticated=raise_on_unauthenticated),
        )
    return fresh(request=request, raise_on_unauthenticated=raise_on_unauthenticated)
