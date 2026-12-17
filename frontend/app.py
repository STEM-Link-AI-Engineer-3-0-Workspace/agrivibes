"""AgriVibe's Gradio frontend: the page, and which handler runs for each event.

It runs as its own process and only talks to the backend over HTTP. Start FieldSat and the
backend first (see README.md), then, in this repo:
    uv run python app.py        ->  http://127.0.0.1:7860
    uv run gradio app.py        ->  the same, reloading on every save while you edit

    settings.py    .env values and the suggestions
    api/           the backend's contract (models) and the HTTP client
    handlers/      what each event does
    contracts/     backend data → what each component shows
    theme/         the theme, the CSS and the avatar
"""

import json
import logging

import gradio as gr

import settings
from contracts import page
from handlers import auth as auth_handlers
from handlers import chat as chat_handlers
from handlers import conversations
from theme.theme import AVATAR, LAUNCH

_BRAND_LOGO_SVG = AVATAR.read_text(encoding="utf-8").strip()

logging.basicConfig(format="%(levelname)s:     %(name)s: %(message)s")


def write_url(method: str) -> str:
    """Browser JS that puts the thread id in the URL (`?thread=<id>`), or takes it out for a new chat.

    `replaceState` runs once, when the page has opened, and marks it opened. `pushState` waits
    for that mark: otherwise opening a deleted thread would push `/` over it, and Back would land
    on the dead link again.
    """
    wait = "if (!window.pageOpened) return;" if method == "pushState" else ""
    return f"""(id) => {{
        {wait}
        window.pageOpened = true;
        const url = new URL(location.href);
        if ((url.searchParams.get("thread") ?? "") === (id ?? "")) return;
        id ? url.searchParams.set("thread", id) : url.searchParams.delete("thread");
        history.{method}(null, "", url);
    }}"""


# Back and Forward change the URL without telling Gradio, so reload: on_load reads the URL again.
# Also wire delegated click/Escape handlers for the ChatGPT-style sidebar open/menu/delete actions.
PAGE_INIT_JS = """() => {
    if (!window.__agrivibeInit) {
        window.__agrivibeInit = true;
        const closeAllMenus = () => {
            document.querySelectorAll('.app-thread-menu-wrap.is-open').forEach((wrap) => {
                wrap.classList.remove('is-open');
                const btn = wrap.querySelector('[data-action="menu"]');
                if (btn) btn.setAttribute('aria-expanded', 'false');
            });
        };
        window.addEventListener('popstate', () => location.reload());
        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape') closeAllMenus();
        });
        document.addEventListener('click', (event) => {
            const btn = event.target && event.target.closest
                ? event.target.closest('[data-action][data-thread-id]')
                : null;
            if (!btn) {
                if (!event.target || !event.target.closest || !event.target.closest('.app-thread-menu-wrap')) {
                    closeAllMenus();
                }
                return;
            }
            const action = btn.getAttribute('data-action');
            const tid = btn.getAttribute('data-thread-id');
            if (!tid) return;
            if (action === 'menu') {
                event.stopPropagation();
                const wrap = btn.closest('.app-thread-menu-wrap');
                const wasOpen = wrap && wrap.classList.contains('is-open');
                closeAllMenus();
                if (wrap && !wasOpen) {
                    wrap.classList.add('is-open');
                    btn.setAttribute('aria-expanded', 'true');
                }
            } else if (action === 'open') {
                closeAllMenus();
                window.__agrivibeOpenThreadId = tid;
                const trigger = document.querySelector('#agrivibe-open-trigger button, #agrivibe-open-trigger');
                if (trigger) trigger.click();
            } else if (action === 'delete') {
                event.stopPropagation();
                closeAllMenus();
                if (!confirm('Delete this conversation and its evidence?')) return;
                window.__agrivibeDeleteThreadId = tid;
                const trigger = document.querySelector('#agrivibe-delete-trigger button, #agrivibe-delete-trigger');
                if (trigger) trigger.click();
            }
        });
    }
}"""


def submit_logout_form(url: str) -> str:
    """Browser JS that submits a top-level POST form to `/auth/logout` so Set-Cookie clears in the browser."""
    target = json.dumps(url)
    return f"""() => {{
        const form = document.createElement("form");
        form.method = "POST";
        form.action = {target};
        document.body.appendChild(form);
        form.submit();
    }}"""

with gr.Blocks(title="AgriVibe", fill_height=True) as demo:
    # The open conversation's id. The URL is its source of truth; this copy is a hidden Textbox,
    # not gr.State, because gr.State never reaches the browser, and the JS below needs to read it.
    thread_id = gr.Textbox(visible=False)
    turns = gr.State([])  # the open conversation's turns
    question = gr.State("")  # the question being answered, kept while the textbox is cleared

    # Hidden triggers bridged from the ChatGPT-style HTML sidebar list to Gradio server handlers.
    open_target = gr.Textbox(visible=False)
    delete_target = gr.Textbox(visible=False)
    open_trigger = gr.Button("Open", elem_id="agrivibe-open-trigger", elem_classes="app-hidden-trigger")
    delete_trigger = gr.Button("Delete", elem_id="agrivibe-delete-trigger", elem_classes="app-hidden-trigger")

    with gr.Sidebar(width=280, elem_classes="app-sidebar"):
        gr.HTML(
            f'<div class="app-brand"><span class="app-brand-icon" aria-hidden="true">{_BRAND_LOGO_SVG}</span><span class="app-brand-name">AgriVibe</span></div>',
            elem_classes="app-brand-block",
        )
        new = gr.Button("New chat", variant="primary", size="sm", visible=not settings.AUTH_ENABLED)
        threads = gr.HTML(
            value="",
            elem_classes="app-threads",
            visible=settings.BACKEND_MODE != "lesson2" and not settings.AUTH_ENABLED,
        )
        gr.Markdown(
            "Lesson 2: chat history stays in this page until you reload. Backend memory is lost on task replacement.",
            visible=settings.BACKEND_MODE == "lesson2",
        )
        farmer_badge = gr.Markdown(
            page.signed_out_farmer() if settings.AUTH_ENABLED else page.farmer(settings.FARMER_NAME, settings.FARMER_ID),
            elem_classes="app-farmer",
        )
        sign_out = gr.Button("Sign out", variant="secondary", size="sm", visible=False)

    with gr.Column(scale=1, elem_classes="app-main"):  # the chat column, centred at a readable width
        alert = gr.Markdown(visible=False, elem_classes="app-alert")

        with gr.Column(visible=settings.AUTH_ENABLED) as auth_gate:
            auth_prompt = gr.Markdown(page.sign_in_prompt())
            sign_in = gr.Button(
                "Sign in with AgriVibe",
                variant="primary",
                link=page.login_url(settings.PUBLIC_API) or None,
                visible=settings.AUTH_ENABLED,
            )

        with gr.Column(scale=1, visible=not settings.AUTH_ENABLED) as chat_area:
            top = gr.Markdown(page.header(None, None, None), elem_classes="app-header")
            chat = gr.Chatbot(
                show_label=False,
                placeholder=page.greeting("there" if settings.AUTH_ENABLED else settings.FARMER_NAME),
                examples=[{"text": suggestion} for suggestion in settings.SUGGESTIONS],
                buttons=["copy"],
                feedback_options=("Like", "Dislike"),  # 👍/👎 → Langfuse user_feedback score (Lesson 3)
                avatar_images=(None, AVATAR),
                scale=1,  # with fill_height, the chat takes the height the other rows leave
                elem_classes="app-chat",
            )
            box = gr.Textbox(
                placeholder="Ask about your paddy field…",
                show_label=False,
                submit_btn=True,
                max_lines=6,
                elem_classes="app-composer",
            )

    # What every handler that changes the open conversation returns, in this order.
    conversation = [chat, thread_id, turns, top, threads]
    auth_controls = [auth_gate, auth_prompt, chat_area, new, sign_out, farmer_badge]

    # Gradio's default overlay dims every output with "processing | 0.4s". Opening, starting and
    # deleting a conversation take well under a second, so these events show nothing while they run.
    quiet = {"show_progress": "hidden"}
    open_thread_js = "() => window.__agrivibeOpenThreadId || null"
    delete_thread_js = "(_target, activeId) => [window.__agrivibeDeleteThreadId || null, activeId || null]"

    if settings.AUTH_ENABLED:
        answer_event = {
            "fn": auth_handlers.answer_authenticated,
            "inputs": [question, thread_id, turns],
            "outputs": [*auth_controls, *conversation],
            "concurrency_limit": 10,
            "show_progress": "hidden",
        }
        demo.load(
            auth_handlers.load_authenticated_page,
            outputs=[alert, *auth_controls, *conversation],
            **quiet,
        ).then(None, thread_id, js=write_url("replaceState"))
        sign_out.click(
            fn=None,
            js=submit_logout_form(page.logout_url(settings.PUBLIC_API)),
            queue=False,
        )
        new.click(
            auth_handlers.fresh_authenticated,
            outputs=[*auth_controls, *conversation],
            queue=False,
            **quiet,
        )
        open_trigger.click(
            auth_handlers.open_thread_authenticated,
            inputs=[open_target],
            outputs=[*auth_controls, *conversation],
            js=open_thread_js,
            **quiet,
        )
        delete_trigger.click(
            auth_handlers.delete_thread_authenticated,
            inputs=[delete_target, thread_id],
            outputs=[*auth_controls, *conversation],
            js=delete_thread_js,
            **quiet,
        )
    else:
        answer_event = {
            "fn": chat_handlers.answer,
            "inputs": [question, thread_id, turns],
            "outputs": conversation,
            "concurrency_limit": 10,  # Gradio's default is 1: a second tab would wait for the first one's answer
            "show_progress": "hidden",  # the pending thought in the chat already shows the progress
        }
        # Opening the page settles the URL in place (a deleted thread drops out), adding no history.
        demo.load(conversations.on_load, outputs=[alert, *conversation], **quiet).then(
            None, thread_id, js=write_url("replaceState")
        )
        new.click(conversations.fresh, outputs=conversation, queue=False, **quiet)
        open_trigger.click(
            conversations.open_thread,
            inputs=[open_target],
            outputs=conversation,
            js=open_thread_js,
            **quiet,
        )
        delete_trigger.click(
            conversations.delete_thread,
            inputs=[delete_target, thread_id],
            outputs=conversation,
            js=delete_thread_js,
            **quiet,
        )

    # Every later change of conversation is a new history entry, so Back returns to it.
    thread_id.change(None, thread_id, js=write_url("pushState"))
    box.submit(chat_handlers.ask, [box, turns], [box, chat, question], queue=False).success(**answer_event)
    chat.example_select(chat_handlers.suggest, turns, [box, chat, question], queue=False).success(**answer_event)
    chat.like(chat_handlers.feedback, turns, None, queue=False)


if __name__ == "__main__":
    demo.launch(**LAUNCH, js=PAGE_INIT_JS)  # reload mode (`uv run gradio app.py`) runs this too, so the theme applies in both
