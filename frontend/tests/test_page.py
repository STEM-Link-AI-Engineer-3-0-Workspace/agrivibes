from api.models import ThreadSummary
from contracts import page


def test_the_header_names_the_conversation_field_and_backend():
    assert page.header(None, None, None) == "**New conversation**"
    assert page.header("Is *my* field ok?", "SL-1", True) == "**Is \\*my\\* field ok?**  \nField `SL-1` · Backend online"


def test_the_greeting_uses_the_first_name():
    assert page.greeting("Nimal Perera").startswith("## Hello, Nimal\n")


def test_authenticated_farmer_displays_escaped_email_or_signed_in_fallback():
    assert page.authenticated_farmer("alice@example.com") == "**Signed in**  \nalice@example.com"
    assert page.authenticated_farmer("a_b*c@example.com") == "**Signed in**  \na\\_b\\*c@example.com"
    assert page.authenticated_farmer(None) == "**Signed in**"
    assert page.authenticated_farmer("   ") == "**Signed in**"


def test_thread_list_html_renders_empty_state_active_highlight_three_dot_menu_and_escapes_html():
    empty_html = page.thread_list_html([], selected=None)
    assert "No conversations yet" in empty_html
    assert "app-thread-item" not in empty_html

    items = [
        ThreadSummary(thread_id="t-1", title="<b>Paddy</b> & rice", updated_at="2026-12-17T10:00:00Z", turns=2),
        ThreadSummary(thread_id="t-2", title="Urea schedule", updated_at="2026-12-16T10:00:00Z", turns=1),
    ]
    rendered = page.thread_list_html(items, selected="t-1")
    assert 'class="app-thread-item is-active" data-thread-id="t-1" aria-current="true"' in rendered
    assert 'class="app-thread-item" data-thread-id="t-2"' in rendered
    assert 'data-action="open" data-thread-id="t-1"' in rendered

    # Three-dot vertical menu button on every row (no permanently visible bin icon on the row itself).
    assert 'class="app-thread-menu-btn" data-action="menu" data-thread-id="t-1"' in rendered
    assert 'class="app-thread-menu-btn" data-action="menu" data-thread-id="t-2"' in rendered
    assert "&#8942;" in rendered
    assert "&#128465;" not in rendered

    # Each conversation has its own dropdown menu containing the Delete option + trash SVG icon.
    assert 'class="app-thread-dropdown" role="menu" data-menu-for="t-1"' in rendered
    assert 'class="app-thread-dropdown" role="menu" data-menu-for="t-2"' in rendered
    for tid in ("t-1", "t-2"):
        dropdown_slice = rendered.split(f'data-menu-for="{tid}"', 1)[1].split("</div>", 1)[0]
        assert f'data-action="delete" data-thread-id="{tid}"' in dropdown_slice
        assert "app-thread-delete-icon" in dropdown_slice
        assert "<span>Delete</span>" in dropdown_slice

    # Escapes HTML safely
    assert "&lt;b&gt;Paddy&lt;/b&gt; &amp; rice" in rendered
    assert "<b>Paddy</b>" not in rendered
