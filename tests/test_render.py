from __future__ import annotations

from rich.console import Console

from pyter.render import (
    COMPOSER_PROMPT,
    FOOTER_SHORTCUTS,
    PRODUCT_NAME,
    render_assistant,
    render_banner,
    render_footer,
    render_header,
    render_logo,
    render_tool,
    render_user,
)


def make_console() -> Console:
    return Console(record=True, width=100, force_terminal=False, color_system=None)


def test_open_interpreter_style_header_and_composer_markers(tmp_path) -> None:  # type: ignore[no-untyped-def]
    console = make_console()
    render_header(console, cwd=tmp_path, version="0.1.0")
    render_user(console, "hello")
    render_assistant(console, "**world**")
    render_tool(console, "shell", {"command": "pwd"}, str(tmp_path))
    render_footer(console)
    output = console.export_text()
    assert ">_ " in output
    assert PRODUCT_NAME in output
    assert "(v0.1.0)" in output
    assert str(tmp_path) in output
    assert "› hello" in output
    assert "• " in output
    assert "world" in output
    assert "Ran pwd" in output
    assert FOOTER_SHORTCUTS in output
    assert CONTEXT_LEFT_TEXT in output
    assert COMPOSER_PROMPT == "› "


CONTEXT_LEFT_TEXT = "100% context left"


def test_small_logo_and_developer_banner() -> None:
    console = make_console()
    render_banner(console, version="0.1.0")
    output = console.export_text()
    assert render_logo().plain == "✦ PYTER ✦"
    assert "PYTER" in output
    assert PRODUCT_NAME in output
    assert "Terminal AI Agent" in output
    assert "Developer · Bittu Chauhan" in output
    assert "v0.1.0" in output
