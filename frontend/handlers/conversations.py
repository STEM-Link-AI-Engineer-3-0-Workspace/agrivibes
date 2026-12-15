
"""The conversation list: opening the page, opening, starting and deleting conversations.

The current full-stack backend supports continuing a conversation with thread_id,
but does not expose saved-conversation endpoints. In that deployment, the sidebar
is hidden while the active conversation continues to work.
"""

import gradio as gr

import settings
from api import client
from api.client import BackendUnavailable, ConversationNotFound
from api.models import Turn
from contracts import messages, page


def header_for(turns: list[Turn], online: bool | None = True) -> str:
    """The line above the chat: the first question, and the field last saved in memory."""
    field = next(
        (turn.field_id for turn in reversed(turns) if turn.field_id),
        None,
    )
    return page.header(turns[0].message if turns else None, field, online)


def thread_list(selected: str | None):
    """Shows saved conversations only when the current backend supports them."""
    backend = client.agrivibe

    if settings.BACKEND_MODE == "lesson2":
        return gr.Radio(choices=[], value=None, visible=False)

    if not getattr(backend, "supports_saved_conversations", True):
        return gr.Radio(choices=[], value=None, visible=False)

    try:
        return gr.Radio(
            choices=page.thread_choices(backend.list_threads()),
            value=selected,
        )
    except BackendUnavailable:
        return gr.skip()


def opened(thread_id: str):
    """One saved conversation, loaded from the backend."""
    thread = client.agrivibe.get_thread(thread_id)
    return (
        messages.chat_messages(thread.history),
        thread_id,
        thread.history,
        header_for(thread.history),
        thread_list(thread_id),
    )


def fresh():
    """A new, empty conversation."""
    return [], None, [], header_for([]), thread_list(None)


def on_load(request: gr.Request):
    """Fills the page when it opens."""
    url_thread_id = request.query_params.get("thread") or None

    if not client.agrivibe.is_up():
        offline = gr.Markdown(
            page.offline_alert(settings.API),
            visible=True,
        )
        return (
            offline,
            [],
            url_thread_id,
            [],
            header_for([], online=False),
            gr.skip(),
        )

    if url_thread_id:
        try:
            return gr.Markdown(visible=False), *opened(url_thread_id)
        except BackendUnavailable:
            # The backend may not support saved conversations, or the URL may be stale.
            pass

    return gr.Markdown(visible=False), *fresh()


def open_thread(thread_id: str | None):
    """Opens the conversation picked in the sidebar."""
    if not thread_id:
        return (gr.skip(),) * 5

    try:
        return opened(thread_id)
    except BackendUnavailable as error:
        gr.Warning(str(error))
        return fresh()


def delete_thread(thread_id: str | None):
    """Deletes the open conversation, after the browser asked the farmer to confirm."""
    if not thread_id:
        return (gr.skip(),) * 5

    try:
        client.agrivibe.delete_thread(thread_id)
    except ConversationNotFound:
        pass
    except BackendUnavailable as error:
        gr.Warning(str(error))
        return (gr.skip(),) * 5

    gr.Info("Conversation deleted.")
    return fresh()
