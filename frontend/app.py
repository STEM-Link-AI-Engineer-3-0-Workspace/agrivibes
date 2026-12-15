
"""AgriVibe's Gradio frontend: the page, and which handler runs for each event.

It runs as its own process and only talks to the backend over HTTP.
"""

import logging

import gradio as gr

import settings
from contracts import page
from handlers import chat as chat_handlers
from handlers import conversations
from theme.theme import AVATAR, LAUNCH

logging.basicConfig(format="%(levelname)s:     %(name)s: %(message)s")


def write_url(method: str) -> str:
    """Keep the conversation thread ID synchronized with the browser URL."""
    wait = "if (!window.pageOpened) return;" if method == "pushState" else ""
    return f"""(id) => {{
        {wait}
        window.pageOpened = true;
        const url = new URL(location.href);
        if ((url.searchParams.get("thread") ?? "") === (id ?? "")) return;
        id ? url.searchParams.set("thread", id) : url.searchParams.delete("thread");
        history.{method}(null, "", url);
    }}"""


RELOAD_ON_BACK = "() => { window.addEventListener('popstate', () => location.reload()); }"

with gr.Blocks(title="AgriVibe", fill_height=True) as demo:
    thread_id = gr.Textbox(visible=False)
    turns = gr.State([])
    question = gr.State("")

    with gr.Sidebar(width=280, elem_classes="app-sidebar"):
        gr.Markdown("### AgriVibe")
        new = gr.Button("New chat", variant="primary", size="sm")
        threads = gr.Radio(
            label="Conversations",
            choices=[],
            container=False,
            elem_classes="app-threads",
            visible=settings.BACKEND_MODE != "lesson2",
        )
        delete = gr.Button(
            "Delete conversation",
            variant="stop",
            size="sm",
            visible=settings.BACKEND_MODE != "lesson2",
        )
        gr.Markdown(
            "Lesson 2: chat history stays in this page until you reload. "
            "Backend memory is lost on task replacement.",
            visible=settings.BACKEND_MODE == "lesson2",
        )
        gr.Markdown(
            page.farmer(settings.FARMER_NAME, settings.FARMER_ID),
            elem_classes="app-farmer",
        )

    with gr.Column(scale=1, elem_classes="app-main"):
        top = gr.Markdown(
            page.header(None, None, None),
            elem_classes="app-header",
        )
        alert = gr.Markdown(visible=False, elem_classes="app-alert")
        chat = gr.Chatbot(
            show_label=False,
            placeholder=page.greeting(settings.FARMER_NAME),
            examples=[{"text": suggestion} for suggestion in settings.SUGGESTIONS],
            buttons=["copy"],
            feedback_options=("Like", "Dislike"),
            avatar_images=(None, AVATAR),
            scale=1,
            elem_classes="app-chat",
        )
        box = gr.Textbox(
            placeholder="Ask about your paddy field…",
            show_label=False,
            submit_btn=True,
            max_lines=6,
            elem_classes="app-composer",
        )

    conversation = [chat, thread_id, turns, top, threads]

    answer_event = {
        "fn": chat_handlers.answer,
        "inputs": [question, thread_id, turns],
        "outputs": conversation,
        "concurrency_limit": 10,
        "show_progress": "hidden",
    }

    quiet = {"show_progress": "hidden"}

    demo.load(
        conversations.on_load,
        outputs=[alert, *conversation],
        **quiet,
    ).then(
        None,
        thread_id,
        js=write_url("replaceState"),
    )

    thread_id.change(
        None,
        thread_id,
        js=write_url("pushState"),
    )

    box.submit(
        chat_handlers.ask,
        [box, turns],
        [box, chat, question],
        queue=False,
    ).success(**answer_event)

    chat.example_select(
        chat_handlers.suggest,
        turns,
        [box, chat, question],
        queue=False,
    ).success(**answer_event)

    chat.like(
        chat_handlers.feedback,
        turns,
        None,
        queue=False,
    )

    new.click(
        conversations.fresh,
        outputs=conversation,
        queue=False,
        **quiet,
    )

    threads.input(
        conversations.open_thread,
        threads,
        conversation,
        **quiet,
    )

    delete.click(
        conversations.delete_thread,
        thread_id,
        conversation,
        js="(id) => (id && confirm('Delete this conversation and its evidence?')) ? id : null",
        **quiet,
    )


if __name__ == "__main__":
    demo.launch(
        **{**LAUNCH, "share": True},
        js=RELOAD_ON_BACK,
    )
