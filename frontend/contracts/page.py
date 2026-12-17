"""The text around the chat: the header, the greeting, the farmer, the offline alert, the thread list."""

import html
import re

from api.models import ThreadSummary


def header(title: str | None, field_id: str | None, online: bool | None) -> str:
    """The line above the chat: the conversation, the field in memory, and the backend's status."""
    meta = []
    if field_id:
        meta.append(f"Field `{field_id}`")
    if online is not None:
        meta.append("Backend online" if online else "Backend offline")
    heading = f"**{escape_markdown(title)}**" if title else "**New conversation**"
    return heading + ("  \n" + " · ".join(meta) if meta else "")


def greeting(name: str) -> str:
    """What the empty chat shows above the suggestions."""
    first = name.split()[0] if name.split() else "there"
    return (
        f"## Hello, {escape_markdown(first)}\n"
        "Ask about your paddy field. The agents check satellite data, the weather and the "
        "Department of Agriculture's guides before they answer."
    )


def farmer(name: str, farmer_id: str) -> str:
    """Who the app is acting for, in the sidebar."""
    return f"**{escape_markdown(name)}**  \n`{farmer_id}`"


def authenticated_farmer(email: str | None) -> str:
    """Verified farmer email shown in the sidebar when AUTH_ENABLED=true (never internal user_id)."""
    cleaned = email.strip() if isinstance(email, str) else ""
    if not cleaned:
        return "**Signed in**"
    return f"**Signed in**  \n{escape_markdown(cleaned)}"


def signed_out_farmer() -> str:
    """Sidebar indicator when authentication is enabled and no active session exists."""
    return "**Not signed in**"


def login_url(public_api: str | None) -> str:
    """Browser-facing Cognito login entry URL on the AgriVibe backend."""
    if not public_api:
        return ""
    return f"{public_api.rstrip('/')}/auth/login"


def logout_url(public_api: str | None) -> str:
    """Browser-facing logout endpoint URL for top-level POST form submission."""
    if not public_api:
        return ""
    return f"{public_api.rstrip('/')}/auth/logout"


def sign_in_prompt(*, expired: bool = False, message: str | None = None) -> str:
    """Prompt shown in the sign-in panel when authentication is required."""
    if message:
        return f"### Sign in to AgriVibe\n\n{escape_markdown(message)}"
    if expired:
        return (
            "### Your session has expired\n\n"
            "Please sign in again to continue chatting with AgriVibe."
        )
    return (
        "### Sign in to AgriVibe\n\n"
        "Sign in with your AgriVibe account to access your personalized paddy field assistant."
    )


def offline_alert(api: str) -> str:
    return f"⚠️ **The AgriVibe backend is not reachable** at `{api}`. Start it, then reload this page."


def thread_choices(threads: list[ThreadSummary]) -> list[tuple[str, str]]:
    """The conversation list as (title, thread_id) pairs, most recent first."""
    return [(thread.title, thread.thread_id) for thread in threads]


_TRASH_ICON_SVG = (
    '<svg class="app-thread-delete-icon" viewBox="0 0 24 24" width="14" height="14" '
    'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<path d="M3 6h18"/>'
    '<path d="M8 6V4h8v2"/>'
    '<path d="M19 6l-1 14H6L5 6"/>'
    '<path d="M10 11v6"/>'
    '<path d="M14 11v6"/>'
    "</svg>"
)


def thread_list_html(threads: list[ThreadSummary], selected: str | None = None) -> str:
    """Render the ChatGPT-style conversation history sidebar with per-item three-dot menus."""
    if not threads:
        return (
            '<div class="app-thread-list" role="navigation" aria-label="Conversations">'
            '<div class="app-thread-heading">Conversations</div>'
            '<div class="app-thread-empty">No conversations yet</div>'
            "</div>"
        )

    rows: list[str] = [
        '<div class="app-thread-list" role="navigation" aria-label="Conversations">',
        '<div class="app-thread-heading">Conversations</div>',
    ]
    for thread in threads:
        escaped_id = html.escape(thread.thread_id, quote=True)
        escaped_title = html.escape(thread.title or "New conversation", quote=True)
        is_active = selected is not None and thread.thread_id == selected
        item_cls = "app-thread-item is-active" if is_active else "app-thread-item"
        aria_current = ' aria-current="true"' if is_active else ""
        rows.append(
            f'<div class="{item_cls}" data-thread-id="{escaped_id}"{aria_current}>'
            f'<button type="button" class="app-thread-open" data-action="open" '
            f'data-thread-id="{escaped_id}" title="{escaped_title}">{escaped_title}</button>'
            f'<div class="app-thread-menu-wrap">'
            f'<button type="button" class="app-thread-menu-btn" data-action="menu" '
            f'data-thread-id="{escaped_id}" aria-haspopup="menu" aria-expanded="false" '
            f'aria-label="Conversation options for {escaped_title}" title="Options">&#8942;</button>'
            f'<div class="app-thread-dropdown" role="menu" data-menu-for="{escaped_id}">'
            f'<button type="button" class="app-thread-delete" role="menuitem" data-action="delete" '
            f'data-thread-id="{escaped_id}" aria-label="Delete {escaped_title}">'
            f'{_TRASH_ICON_SVG}<span>Delete</span></button>'
            f"</div>"
            f"</div>"
            "</div>"
        )
    rows.append("</div>")
    return "".join(rows)


def escape_markdown(text: str) -> str:
    """Text shown inside our own Markdown, with the characters that would format it escaped."""
    return re.sub(r"([\\`*_\[\]#<>])", r"\\\1", text)
