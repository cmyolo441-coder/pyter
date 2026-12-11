from __future__ import annotations

from types import SimpleNamespace

import pytest

from pyter.terminal_ui import (
    ACCENT,
    ASSISTANT_MARKER,
    CONTEXT_LEFT,
    COMPOSER_PROMPT,
    FOOTER_SHORTCUTS,
    KEY_BACKSPACE,
    KEY_CTRL_C,
    KEY_CTRL_D,
    KEY_DOWN,
    KEY_ENTER,
    KEY_ESCAPE,
    KEY_LEFT,
    KEY_NEWLINE,
    KEY_PASTE,
    KEY_RIGHT,
    KEY_SHIFT_TAB,
    KEY_TAB,
    KEY_UP,
    OUTPUT_BRANCH,
    PASTE_END,
    PASTE_START,
    SPINNER_FRAMES,
    SPINNER_FRAMES_ASCII,
    TITLE_PREFIX,
    USER_MARKER,
    AnsiEscape,
    KeyEvent,
    SlashCommand,
    SlashCommandRegistry,
    Status,
    StatusBar,
    StreamRenderer,
    TerminalCapabilities,
    decode_key,
    decode_keys,
    detect_capabilities,
    format_context_left,
    format_directory,
    format_elapsed,
    format_tools,
    is_dumb_terminal,
    is_tty,
    match_command_name,
    parse_ansi,
    render_assistant,
    render_error,
    render_footer,
    render_markdown,
    render_system,
    render_title,
    render_tool,
    render_user,
    sanitize_ansi,
    spinner_frame,
    spinner_frames,
    strip_ansi,
    tool_target,
    tool_title,
    truncate_transcript,
    unicode_supported,
)


class TtyStringIO:
    def __init__(self, value: str = "", *, encoding: str = "utf-8", tty: bool = True) -> None:
        self.value = value
        self.encoding = encoding
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty

    def __bool__(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Terminal capability detection
# ---------------------------------------------------------------------------


def test_open_interpreter_style_constants() -> None:
    assert ACCENT == "#63A8F8"
    assert USER_MARKER == "›"
    assert ASSISTANT_MARKER == "•"
    assert COMPOSER_PROMPT == "› "
    assert TITLE_PREFIX == ">_ "
    assert FOOTER_SHORTCUTS == "? for shortcuts"
    assert CONTEXT_LEFT == "100% context left"
    assert OUTPUT_BRANCH == "  └ "
    assert {"Ran", "Read", "Edited", "Wrote", "Listed"} == {
        tool_title(name)
        for name in ("shell", "read_file", "replace_in_file", "write_file", "list_directory")
    }


def test_detect_capabilities_reports_color_unicode_tty_size() -> None:
    caps = detect_capabilities(
        env={
            "TERM": "xterm-256color",
            "COLORTERM": "truecolor",
            "LANG": "C.UTF-8",
            "COLUMNS": "132",
            "LINES": "43",
        },
        stream=TtyStringIO(),
        tty=True,
    )
    assert caps.color is True
    assert caps.unicode is True
    assert caps.tty is True
    assert caps.width == 132
    assert caps.height == 43
    assert caps.dumb_terminal is False
    assert caps.color_level == "truecolor"
    assert caps.is_tty and caps.color_supported and caps.unicode_supported
    assert caps.size == (132, 43)


def test_detect_capabilities_explicit_overrides() -> None:
    caps = detect_capabilities(
        env={"TERM": "xterm"},
        stream=TtyStringIO(tty=False),
        tty=True,
        width=77,
        height=22,
        unicode=True,
        color=True,
    )
    assert caps.width == 77
    assert caps.height == 22
    assert caps.tty is True
    assert caps.unicode is True
    assert caps.color is True


def test_dumb_terminal_disables_color_and_unicode() -> None:
    caps = detect_capabilities(
        env={"TERM": "dumb", "LANG": "C.UTF-8", "COLUMNS": "120", "LINES": "40"},
        stream=TtyStringIO(),
        tty=True,
    )
    assert caps.dumb_terminal is True
    assert caps.color is False
    assert caps.unicode is False
    assert caps.color_level == "none"
    assert caps.width == 120
    assert caps.height == 40
    assert is_dumb_terminal({"TERM": "dumb"}) is True
    assert is_dumb_terminal({"TERM": ""}) is True
    assert is_dumb_terminal({"TERM": "xterm"}) is False


@pytest.mark.parametrize(
    ("env_extra", "tty", "expected"),
    [
        ({}, True, True),
        ({}, False, False),
        ({"NO_COLOR": "1"}, True, False),
        ({"NO_COLOR": ""}, True, False),  # NO_COLOR="" does not disable in our check
        ({"FORCE_COLOR": "1"}, False, True),
        ({"CLICOLOR_FORCE": "1"}, False, True),
        ({"CLICOLOR": "0"}, True, False),
    ],
)
def test_color_supported_environment(env_extra: dict[str, str], tty: bool, expected: bool) -> None:
    # NO_COLOR="" does not disable per no-color conventions; adjust expectation.
    if env_extra.get("NO_COLOR") == "":
        expected = True
    env = {"TERM": "xterm-256color", **env_extra}
    caps = detect_capabilities(env=env, stream=TtyStringIO(tty=tty), tty=tty)
    assert caps.color is expected


def test_no_color_wins_over_force_color() -> None:
    caps = detect_capabilities(
        env={"TERM": "xterm", "NO_COLOR": "1", "FORCE_COLOR": "1"},
        stream=TtyStringIO(),
        tty=True,
    )
    assert caps.color is False


def test_unicode_detection_from_locale_and_encoding() -> None:
    assert unicode_supported(env={"LANG": "C.UTF-8"}, stream=SimpleNamespace(encoding=""), dumb_terminal=False)
    assert unicode_supported(env={"LC_ALL": "en_US.UTF-8"}, stream=SimpleNamespace(encoding=""), dumb_terminal=False)
    assert unicode_supported(env={}, stream=SimpleNamespace(encoding="utf-8"), dumb_terminal=False)
    assert not unicode_supported(env={"LANG": "C"}, stream=SimpleNamespace(encoding="ascii"), dumb_terminal=False)
    assert not unicode_supported(env={"LANG": "C.UTF-8"}, stream=SimpleNamespace(encoding=""), dumb_terminal=True)


def test_tty_detection_and_minimum_size() -> None:
    assert is_tty(TtyStringIO(tty=True)) is True
    assert is_tty(TtyStringIO(tty=False)) is False
    assert is_tty(object()) is False
    caps = detect_capabilities(env={"TERM": "xterm"}, stream=TtyStringIO(), width=0, height=-3, tty=True)
    assert caps.width >= 1
    assert caps.height >= 1


def test_format_directory_abbreviates_home(tmp_path) -> None:  # type: ignore[no-untyped-def]
    home = tmp_path
    child = home / "proj"
    child.mkdir()
    rendered = format_directory(child, home=home)
    assert rendered.startswith("~")
    assert rendered.endswith("proj")
    assert format_directory(home, home=home) == "~"


# ---------------------------------------------------------------------------
# ANSI escape parsing / stripping / sanitization
# ---------------------------------------------------------------------------


def test_strip_ansi_removes_csi_osc_dcs_and_sgr() -> None:
    text = (
        "\x1b[1;31mBold\x1b[0m normal \x1b[2J\x1b[38;5;1mx\x1b[0m"
        "\x1b]0;window title\x07" + " \x1b]8;;https://example.com\x1b\\label\x1b]8;;\x1b\\"
    )
    assert strip_ansi(text) == "Bold normal x label"
    stripped = strip_ansi(text)
    assert "Bold" in stripped and "normal" in stripped and "label" in stripped
    assert "\x1b" not in stripped and "\x07" not in stripped
    assert "window title" not in stripped
    assert "https://example.com" not in stripped


def test_strip_ansi_specific_sequence() -> None:
    assert strip_ansi("\x1b[1mHello\x1b[0m World") == "Hello World"
    assert strip_ansi("\x1b[31mred\x1b[0m") == "red"
    assert strip_ansi("plain") == "plain"
    assert strip_ansi("") == ""


def test_parse_ansi_returns_sequences_with_kind_params_final_payload() -> None:
    escapes = parse_ansi("a\x1b[1;31mX\x1b[0mb\x1b[2Jc\x1b]0;title\x07d")
    assert all(isinstance(escape, AnsiEscape) for escape in escapes)
    assert [e.kind for e in escapes] == ["csi", "csi", "csi", "osc"]
    assert escapes[0].raw == "\x1b[1;31m"
    assert escapes[0].params == "1;31"
    assert escapes[0].final == "m"
    assert escapes[1].raw == "\x1b[0m"
    assert escapes[2].final == "J"
    assert escapes[2].params == "2"
    assert escapes[3].payload == "0;title"
    assert escapes[3].end > escapes[3].start
    positions = [(e.start, e.end) for e in escapes]
    assert positions == sorted(positions)


def test_parse_ansi_incomplete_and_c1_sequences() -> None:
    assert parse_ansi("\x1b[31")[0].raw == "\x1b[31"
    assert strip_ansi("\x1b[31") == ""
    assert strip_ansi("x\x1b") == "x"
    assert strip_ansi("x\x9b31mY\x9b0m") == "xY"
    assert strip_ansi("\x1b7\x1b8x") == "x"
    assert strip_ansi("\x1b(Bx") == "x"


def test_sanitize_ansi_strips_escape_and_dangerous_controls() -> None:
    dirty = "\x1b[31mred\x1b[0m\x1b[2J\x07\x08\x0ehello\x7f\x9b31mx\x1b]0;t\x07\n\tkeep\r"
    clean = sanitize_ansi(dirty)
    assert clean == "redhellox\n\tkeep\r"
    for bad in ("\x1b", "\x07", "\x08", "\x0e", "\x7f", "\x9b"):
        assert bad not in clean


def test_sanitize_ansi_allow_sgr_keeps_only_styling() -> None:
    source = "\x1b[31mred\x1b[0m\x1b[2J\x1b[1;32mgreen\x1b[0m\x07x"
    sanitized = sanitize_ansi(source, allow_sgr=True)
    assert sanitized == "\x1b[31mred\x1b[0m\x1b[1;32mgreen\x1b[0mx"
    assert "\x1b[2J" not in sanitized
    assert "\x07" not in sanitized


def test_sanitize_ansi_osc_hyperlinks_optional() -> None:
    source = "\x1b]8;;https://example.com\x1b\\label\x1b]8;;\x1b\\"
    assert sanitize_ansi(source) == "label"
    kept = sanitize_ansi(source, allow_osc=True)
    assert kept == source


def test_sanitize_ansi_renders_safe_plain_text() -> None:
    text = "Hello, 世界!\nLine two\ttab."
    assert sanitize_ansi(text) == text


# ---------------------------------------------------------------------------
# Incremental streaming renderer
# ---------------------------------------------------------------------------


def test_stream_renderer_buffers_chunks_and_flushes_on_finish() -> None:
    renderer = StreamRenderer(color=False, unicode=True)
    assert renderer.feed("hello") == ""
    assert renderer.buffered == "hello"
    assert renderer.buffered_chunks == ["hello"]
    assert renderer.chunks == ["hello"]
    assert renderer.rendered == ""
    assert renderer.source == "hello"
    final = renderer.finish()
    assert final == "hello\n"
    assert renderer.rendered == "hello\n"
    assert renderer.buffer == ""
    assert renderer.finish() == ""
    assert renderer.rendered == "hello\n"


def test_stream_renderer_emits_only_completed_lines_incrementally() -> None:
    renderer = StreamRenderer()
    out1 = renderer.feed("first\nsec")
    assert out1 == "first\n"
    assert renderer.pending == "sec"
    out2 = renderer.feed("ond\nthird")
    assert out2 == "second\n"
    assert renderer.pending == "third"
    out3 = renderer.finish()
    assert out3 == "third\n"
    assert renderer.rendered == out1 + out2 + out3


def test_stream_renderer_chunking_matches_one_shot() -> None:
    source = (
        "# Title\n\nHello **world**, this is `code`.\n\n- one\n- two\n\n"
        "1. first\n2. second\n\n> quote\n\n```python\nprint('hi')\n```\nTail *em*"
    )
    chunks = ["# Ti", "tle\n\nHello **wor", "ld**, this is `co", "de`.\n\n- one\n-", " two\n\n1. first\n2. sec", "ond\n\n> quote\n\n```py", "thon\nprint('hi')\n``", "`\nTail *em*"]
    streaming = StreamRenderer(color=False, unicode=True)
    pieces = [streaming.feed(chunk) for chunk in chunks]
    pieces.append(streaming.finish())
    output = "".join(pieces)
    one_shot = render_markdown(source, color=False, unicode=True)
    assert output == one_shot
    assert streaming.source == source


def test_stream_renderer_markdownish_rendering() -> None:
    rendered = render_markdown(
        "# Heading\n\nHello **bold** and *italic* and `code`.\n\n- bullet\n- bullet2\n\n> quoted\n\n[link](https://example.com)\n\n```py\nx = 1\n```",
        color=False,
        unicode=True,
    )
    assert rendered.startswith("Heading\n")
    assert "Hello bold and italic and code." in rendered
    assert "• bullet" in rendered
    assert "│ quoted" in rendered
    assert "link (https://example.com)" in rendered
    assert "```py" in rendered
    assert "x = 1" in rendered
    assert rendered.rstrip("\n").endswith("```")


def test_stream_renderer_fenced_code_passthrough_and_unterminated_fence() -> None:
    rendered = render_markdown("```py\n**not bold**\n# not heading\n```\nafter")
    assert "**not bold**" in rendered
    assert "# not heading" in rendered
    assert rendered.rstrip("\n").endswith("after")

    streaming = StreamRenderer()
    streaming.feed("```\ninside\n")
    output = streaming.finish()
    assert "inside" in streaming.rendered
    _ = output


def test_stream_renderer_sanitizes_ansi_input_and_handles_blank_chunks() -> None:
    renderer = StreamRenderer(color=False)
    assert renderer.feed("") == ""
    renderer.feed("\x1b[31mred\x1b[0m\x1b[2J\n\x07safe\x07\n")
    renderer.finish()
    assert "\x1b" not in renderer.rendered
    assert "\x07" not in renderer.rendered
    assert "red" in renderer.rendered
    assert "safe" in renderer.rendered


def test_stream_renderer_color_and_unicode_flags() -> None:
    plain = render_markdown("- item", color=False, unicode=True)
    assert "•" in plain and "\x1b[" not in plain
    ascii_rendered = render_markdown("- item", color=False, unicode=False)
    assert "*" in ascii_rendered and "•" not in ascii_rendered
    colored = render_markdown("**bold**", color=True, unicode=True)
    assert "\x1b[1m" in colored
    assert "\x1b[0m" in colored


def test_stream_renderer_capabilities_override() -> None:
    caps = TerminalCapabilities(color=True, unicode=False, tty=True, width=80, height=24)
    rendered = render_markdown("- x", capabilities=caps)
    assert "*" in rendered
    rendered2 = render_markdown("- x", capabilities=caps, unicode=True)
    assert "•" in rendered2


def test_stream_renderer_crlf_lines() -> None:
    renderer = StreamRenderer()
    renderer.feed("one\r\ntwo\r\n")
    renderer.finish()
    assert renderer.rendered == "one\ntwo\n"


# ---------------------------------------------------------------------------
# Status / StatusBar
# ---------------------------------------------------------------------------


def test_status_bar_renders_all_fields(tmp_path) -> None:  # type: ignore[no-untyped-def]
    status = Status(
        model="gpt-4o",
        directory=tmp_path,
        permissions="auto",
        context=87,
        elapsed=63,
        tools=3,
        spinner_frame=1,
        activity="Working",
    )
    rendered = StatusBar(status, unicode=True, color=False, show_shortcuts=True).render()
    assert spinner_frames()[1] in rendered
    assert SPINNER_FRAMES[1] in rendered
    assert "model gpt-4o" in rendered
    assert f"directory {format_directory(tmp_path)}" in rendered
    assert "permissions auto" in rendered
    assert "87% context left" in rendered
    assert "1m 03s" in rendered
    assert "tools 3" in rendered
    assert FOOTER_SHORTCUTS in rendered
    assert "Working" in rendered


def test_status_defaults_context_left_and_spinner() -> None:
    rendered = StatusBar(Status(), unicode=True).render()
    assert CONTEXT_LEFT == "100% context left"
    assert CONTEXT_LEFT in rendered
    assert spinner_frame(0) in rendered
    assert "0s" in rendered


def test_status_aliases() -> None:
    status = Status()
    status.permission_mode = "read-only"
    status.approval_mode = "ask"
    assert status.permissions == "ask"
    status.cwd = "/tmp"
    assert status.directory == "/tmp"
    status.context_left = 42
    assert status.context == 42
    status.frame = 3
    assert status.spinner_frame == 3
    status.elapsed_seconds  # noqa: B018
    rendered = StatusBar(status).render()
    assert "permissions ask" in rendered


def test_context_formatting_and_clamping() -> None:
    assert format_context_left(100) == "100% context left"
    assert format_context_left(0) == "0% context left"
    assert format_context_left(42.5) == "42.5% context left"
    assert format_context_left(150) == "100% context left"
    assert format_context_left(-5) == "0% context left"
    assert format_context_left("100%") == "100% context left"
    assert format_context_left("87% context left") == "87% context left"
    assert format_context_left(None) == CONTEXT_LEFT


def test_elapsed_formatting() -> None:
    assert format_elapsed(0) == "0s"
    assert format_elapsed(59) == "59s"
    assert format_elapsed(60) == "1m 00s"
    assert format_elapsed(62) == "1m 02s"
    assert format_elapsed(3599) == "59m 59s"
    assert format_elapsed(3600 + 2 * 60 + 3) == "1h 02m 03s"
    assert format_elapsed(None) == "0s"
    assert format_elapsed("3m") == "3m"


def test_spinner_frames_cycle_and_ascii_fallback() -> None:
    assert SPINNER_FRAMES == ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
    assert spinner_frames(unicode=True) == SPINNER_FRAMES
    assert spinner_frames(unicode=False) == SPINNER_FRAMES_ASCII
    assert spinner_frame(0) == SPINNER_FRAMES[0]
    assert spinner_frame(1) == SPINNER_FRAMES[1]
    assert spinner_frame(len(SPINNER_FRAMES)) == SPINNER_FRAMES[0]
    assert spinner_frame(len(SPINNER_FRAMES) + 2) == SPINNER_FRAMES[2]
    assert spinner_frame(1, unicode=False) == SPINNER_FRAMES_ASCII[1]
    assert spinner_frame("x") == "x"


def test_tools_formatting() -> None:
    assert format_tools(0) == "0"
    assert format_tools(3) == "3"
    assert format_tools(["read_file", "shell"]) == "read_file, shell"
    assert format_tools([]) == "0"
    assert format_tools(True) == "enabled"
    assert format_tools(False) == "disabled"
    assert format_tools(None) == "0"


def test_status_bar_truncation_and_color() -> None:
    rendered = StatusBar(Status(model="x"), unicode=True).render(width=20)
    assert len(rendered) <= 21
    colored = StatusBar(Status(), color=True, unicode=True).render()
    assert colored  # ANSI optional; content still rendered
    assert CONTEXT_LEFT in strip_ansi(colored)


def test_render_footer_open_interpreter_layout() -> None:
    rendered = render_footer(width=60, color=False, unicode=True)
    assert FOOTER_SHORTCUTS in rendered
    assert CONTEXT_LEFT in rendered
    assert render_footer(color=False, context=42).find("42% context left") >= 0
    assert render_footer(color=False, context=100).find(CONTEXT_LEFT) >= 0


# ---------------------------------------------------------------------------
# Render helpers for transcript blocks + truncation
# ---------------------------------------------------------------------------


def test_render_user_block_with_marker_and_multiline() -> None:
    rendered = render_user("hello", unicode=True, color=False)
    assert rendered == "› hello"
    multi = render_user("one\ntwo", unicode=True, color=False)
    assert multi == "› one\n  two"
    assert render_user("x", unicode=False, color=False).startswith("> ")
    assert render_user("\x1b[31mx\x1b[0m", color=False).endswith("x")
    assert COMPOSER_PROMPT == "› "


def test_render_assistant_block_markdown_and_marker() -> None:
    rendered = render_assistant("**hello**\n\n- one", unicode=True, color=False)
    assert rendered.startswith("• hello")
    assert "• one" in rendered
    assert "\n  " in rendered
    assert render_assistant("", color=False) == ""
    plain = render_assistant("# Title", unicode=True, color=False)
    assert plain == "• Title"


def test_render_tool_blocks_open_interpreter_verbs_and_output_branch() -> None:
    shell = render_tool("shell", {"command": "pwd"}, "a\nb", unicode=True, color=False)
    assert shell.startswith("• Ran pwd")
    assert "\n  └ a\n    b" in shell

    read = render_tool("read_file", {"path": "x.py"}, "print(1)", unicode=True, color=False)
    assert read.startswith("• Read x.py")
    assert read.splitlines()[1] == "  └ print(1)"

    edited = render_tool("replace_in_file", {"path": "x.py"}, "", unicode=True, color=False)
    assert edited.startswith("• Edited x.py")
    assert edited.splitlines()[1] == "  └ (no output)"

    wrote = render_tool("write_file", {"path": "x.py"}, "ok", unicode=True, color=False)
    assert wrote.startswith("• Wrote x.py")

    listed = render_tool("list_directory", {"path": "."}, "a\nb", unicode=True, color=False)
    assert listed.startswith("• Listed .")
    assert listed.splitlines()[1] == "  └ a"


def test_render_tool_output_truncation_more_lines() -> None:
    output = "\n".join(f"line{n}" for n in range(1, 9))
    rendered = render_tool("shell", {"command": "seq"}, output, unicode=True, color=False)
    lines = rendered.splitlines()
    assert "  └ line1" in lines
    assert "    line5" in lines
    assert not any("line6" in line for line in lines)
    assert lines[-1] == "    … 3 more lines"

    rendered2 = render_tool("shell", {"command": "seq"}, output, max_lines=2, unicode=True, color=False)
    assert rendered2.splitlines()[-1] == "    … 6 more lines"
    rendered3 = render_tool("shell", {"command": "seq"}, output, max_lines=None, unicode=True, color=False)
    assert "line8" in rendered3


def test_render_tool_targets_and_titles() -> None:
    assert tool_title("shell") == "Ran"
    assert tool_title("read_file") == "Read"
    assert tool_title("replace_in_file") == "Edited"
    assert tool_title("write_file") == "Wrote"
    assert tool_title("list_directory") == "Listed"
    assert tool_title("custom_tool") == "Custom Tool"
    assert tool_target("shell", {"command": "ls"}) == "ls"
    assert tool_target("read_file", {"path": "a"}) == "a"
    assert tool_target("list_directory", {}) == "."


def test_render_system_and_error_blocks() -> None:
    system = render_system("Session started", unicode=True, color=False)
    assert system == "• Session started"
    error = render_error("Something failed", unicode=True, color=False)
    assert error == "• Error Something failed"
    multi_error = render_error("one\ntwo", unicode=True, color=False)
    assert multi_error.splitlines() == ["• Error one", "  two"]
    ascii_system = render_system("x", unicode=False, color=False)
    assert ascii_system == "* x"


def test_render_title_open_interpreter_header() -> None:
    rendered = render_title("Pyter", version="0.1.0", directory=".", unicode=True, color=False)
    assert rendered.startswith("  >_ Pyter (v0.1.0)")
    assert TITLE_PREFIX == ">_ "
    lines = rendered.splitlines()
    assert lines[1].strip() == format_directory(".")


def test_render_block_dispatch() -> None:
    from pyter.terminal_ui import render_block

    assert render_block("user", "x").startswith("›")
    assert render_block("assistant", "x").startswith("•")
    assert render_block("system", "x").startswith("•")
    assert render_block("error", "x").startswith("• Error")
    assert render_block("tool", "shell", args={"command": "ls"}, output="x").startswith("• Ran ls")


# ---------------------------------------------------------------------------
# Transcript truncation
# ---------------------------------------------------------------------------


def test_truncate_transcript_by_lines_keep_start_middle_end() -> None:
    text = "\n".join(["a", "b", "c", "d", "e"])
    assert truncate_transcript(text, max_lines=2, keep="end").endswith("d\ne")
    start = truncate_transcript(text, max_lines=2, keep="start")
    assert start.startswith("a\nb") and start.endswith("… 3 more lines")
    middle = truncate_transcript(text, max_lines=2, keep="middle")
    assert middle.startswith("a") and middle.endswith("e") and "more lines" in middle
    assert truncate_transcript(text, max_lines=10) == text
    assert truncate_transcript(text, max_lines=0)


def test_truncate_transcript_chars_line_width_and_marker() -> None:
    assert truncate_transcript("abcdef", max_chars=4) == "abc…"
    assert truncate_transcript("abc", max_chars=10) == "abc"
    shortened = truncate_transcript(["hello", "world"], max_line_width=3)
    assert shortened == "he…\nwo…"
    assert truncate_transcript(["hello", "world"], max_line_width=4).splitlines() == ["hel…", "wor…"]
    assert truncate_transcript("a\nb\nc", max_lines=1, marker="[... {count} omitted ...]").splitlines()[0].startswith(
        "[... 2 omitted ...]"
    )


def test_truncate_transcript_accepts_line_iterables_and_strip_ansi() -> None:
    lines = ["\x1b[31ma\x1b[0m", "b", "c"]
    assert truncate_transcript(lines, max_lines=1, strip_ansi_codes=True, keep="end").endswith("c")
    plain = truncate_transcript("\x1b[31ma\x1b[0m", strip_ansi_codes=True)
    assert plain == "a"


def test_truncate_transcript_preserves_most_recent_by_default() -> None:
    text = "\n".join(str(n) for n in range(100))
    truncated = truncate_transcript(text, max_lines=5)
    body = truncated.splitlines()
    assert body[-1] == "99"
    assert body[-5] == "95"


# ---------------------------------------------------------------------------
# Keyboard decoding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "key"),
    [
        ("\r", KEY_ENTER),
        ("\n", KEY_ENTER),
        ("\x1b[A", KEY_UP),
        ("\x1b[B", KEY_DOWN),
        ("\x1b[C", KEY_RIGHT),
        ("\x1b[D", KEY_LEFT),
        ("\x1bOA", KEY_UP),
        ("\x1bOB", KEY_DOWN),
        ("\x1bOC", KEY_RIGHT),
        ("\x1bOD", KEY_LEFT),
        ("\x1b[1;5A", KEY_UP),
        ("\x1b[1;2D", KEY_LEFT),
        ("\x1b[3~", "delete"),
        ("\x1b[H", "home"),
        ("\x1b[F", "end"),
        ("\x1b[Z", KEY_SHIFT_TAB),
        ("\x7f", KEY_BACKSPACE),
        ("\x08", KEY_BACKSPACE),
        ("\x03", KEY_CTRL_C),
        ("\x04", KEY_CTRL_D),
        ("\x1b", KEY_ESCAPE),
        ("\t", KEY_TAB),
        ("?", "?"),
        ("/", "/"),
        ("a", "a"),
        ("x", "x"),
    ],
)
def test_decode_key_core_sequences(raw: str, key: str) -> None:
    event = decode_key(raw)
    assert isinstance(event, KeyEvent)
    assert event.key == key
    assert event.raw


def test_decode_key_ctrl_and_alt_modifiers() -> None:
    ctrl_c = decode_key("\x03")
    assert ctrl_c.key == KEY_CTRL_C and ctrl_c.ctrl
    ctrl_d = decode_key("\x04")
    assert ctrl_d.key == KEY_CTRL_D and ctrl_d.ctrl
    modified = decode_key("\x1b[1;5A")
    assert modified.key == KEY_UP and modified.ctrl
    shifted = decode_key("\x1b[1;2D")
    assert shifted.key == KEY_LEFT and shifted.shift
    alt = decode_key("\x1ba")
    assert alt.key == "a" and alt.alt
    ctrl_letter = decode_key("\x01")
    assert ctrl_letter.key == "ctrl_a" and ctrl_letter.ctrl


def test_decode_key_printable_chars_question_slash() -> None:
    q = decode_key("?")
    assert q.key == "?" and q.char == "?"
    slash = decode_key("/")
    assert slash.key == "/" and slash.char == "/"
    assert slash.insert_text == "/"
    unicode_key = decode_key("é")
    assert unicode_key.key == "é" and unicode_key.char == "é"


def test_decode_keys_stream_and_multiline() -> None:
    events = decode_keys(b"a\x1b[A\x03\x04\x1b\x1b\x7f\t?/\r\nx")
    keys = [e.key for e in events]
    assert keys == ["a", KEY_UP, KEY_CTRL_C, KEY_CTRL_D, KEY_ESCAPE, KEY_BACKSPACE, KEY_TAB, "?", "/", KEY_ENTER, KEY_ENTER, "x"]
    assert events[-3].key == KEY_ENTER  # \r
    assert events[-2].key == KEY_ENTER  # \n


@pytest.mark.parametrize(
    "sequence",
    [
        "\x1b\r",
        "\x1b\n",
        "\x1b[13;2u",
        "\x1b[13;2~",
        "\x1b[13;5u",
        "\x1b[13;3u",
        "\x1b[27;2;13~",
    ],
)
def test_decode_key_multiline_enter_variants(sequence: str) -> None:
    event = decode_key(sequence, multiline=True)
    assert event.key == KEY_NEWLINE, (sequence, event)
    assert event.insert_text == "\n"
    plain = decode_key(sequence, multiline=False)
    assert plain.key == KEY_ENTER


def test_decode_key_shift_enter_not_mistaken_for_plain_enter() -> None:
    event = decode_key("\x1b[13;2u", multiline=True)
    assert event.shift is True
    assert event.key == KEY_NEWLINE


def test_decode_key_alt_enter_multiline() -> None:
    event = decode_key("\x1b\r", multiline=True)
    assert event.alt and event.key == KEY_NEWLINE


def test_decode_key_ctrl_c_and_d_via_csi_u() -> None:
    assert decode_key("\x1b[99;5u").key == KEY_CTRL_C
    assert decode_key("\x1b[100;5u").key == KEY_CTRL_D
    assert decode_key("\x1b[27;5;99~").key == KEY_CTRL_C


def test_decode_bracketed_paste_multiline() -> None:
    raw = PASTE_START + "line one\nline two\r\nline three" + PASTE_END
    events = decode_keys(raw, multiline=True)
    assert len(events) == 1
    event = events[0]
    assert event.key == KEY_PASTE
    assert event.text == "line one\nline two\r\nline three"
    assert event.char == event.text
    assert event.insert_text == event.text
    assert event.raw == raw


def test_decode_key_bytes_input() -> None:
    event = decode_key(b"\x1b[A")
    assert event.key == KEY_UP
    events = decode_keys("héllo".encode("utf-8"))
    assert [e.char for e in events] == list("héllo")


# ---------------------------------------------------------------------------
# Slash command registry
# ---------------------------------------------------------------------------


def make_registry() -> SlashCommandRegistry:
    registry = SlashCommandRegistry()
    registry.register(
        SlashCommand(
            name="model",
            description="choose what model to use",
            aliases=("m", "model-name"),
            args="[name]",
            supports_inline_args=True,
        )
    )
    registry.register("memory", description="remember things", aliases=("mem",), args="[id]")
    registry.register("mode", description="switch mode")
    registry.register("quit", description="exit", aliases=("q", "exit"))
    return registry


def test_slash_command_registration_descriptions_aliases_args() -> None:
    registry = make_registry()
    model = registry.get("model")
    assert model is not None
    assert model.description == "choose what model to use"
    assert model.aliases == ("m", "model-name")
    assert model.args == "[name]"
    assert model.argument_hint == "[name]"
    assert model.supports_inline_args is True
    assert model.usage == "/model [name]"
    assert registry.get("m") is model
    assert registry.get("/m") is model
    assert registry.get("MODEL") is model
    assert registry.get("memory").description == "remember things"  # type: ignore[union-attr]
    assert registry.get("mem") is registry.get("memory")
    assert len(registry) == 4
    assert "model" in registry
    assert registry.list()


def test_slash_command_completion_matching_exact_prefix_alias_case_insensitive() -> None:
    registry = make_registry()
    assert match_command_name("Model", "mo") == "prefix"
    assert match_command_name("model", "model") == "exact"
    assert match_command_name("model", "MODEL") == "exact"

    completions = registry.completions("m")
    names = [c.name for c in completions]
    assert "model" in names
    assert "memory" in names
    assert "mode" in names
    assert names[0] == "model"  # alias `m` exact match ranks first
    assert [c.name for c in registry.completions("model")][0] == "model"
    assert [c.name for c in registry.completions("/model")][0] == "model"
    assert [c.name for c in registry.completions("MODEL")][0] == "model"
    assert registry.completions("") == registry.list()
    assert registry.completions("nope") == []
    assert registry.completions("mem")  # alias matching
    assert [c.name for c in registry.completions("memory extra args")] == ["memory"]
    # completion uses the command token only
    assert [c.name for c in registry.completions("model foo")][0] == "model"

    assert {m.kind for m in registry.matches("mo")} == {"prefix"}


def test_slash_command_completion_ordering_exact_before_prefix_and_stable() -> None:
    registry = SlashCommandRegistry()
    registry.register("model", "x")
    registry.register("models", "x")
    registry.register("memory", "x")
    registry.register("mode", "x")
    result = registry.completions("m")
    names = [c.name for c in result]
    assert names[0] == "model"  # prefix match `m`; stable registration order
    registry2 = SlashCommandRegistry()
    registry2.register("models", "x")
    registry2.register("model", "x")
    assert [c.name for c in registry2.completions("model")][0] == "model"  # exact first
    assert [c.name for c in registry2.completions("model")][0] != "models"


def test_slash_command_parse_inline_args_and_aliases() -> None:
    registry = make_registry()
    invocation = registry.parse("/model gpt-4o")
    assert invocation is not None
    assert invocation.name == "model"
    assert invocation.args == "gpt-4o"
    assert invocation.arguments == "gpt-4o"
    assert invocation.inline_args == "gpt-4o"
    assert invocation.command is registry.get("model")
    assert invocation.canonical_name == "model"

    assert registry.parse("/model").args == ""  # type: ignore[union-attr]
    assert registry.parse("/m   spaced   args").args == "spaced   args"  # type: ignore[union-attr]
    aliased = registry.parse("/m gpt-4o")
    assert aliased is not None and aliased.canonical_name == "model" and aliased.name == "m"
    upper = registry.parse("/MODEL gpt-4o")
    assert upper is not None and upper.canonical_name == "model"

    unknown = registry.parse("/nope arg")
    assert unknown is not None
    assert unknown.command is None and unknown.canonical_name is None
    assert unknown.args == "arg"

    assert registry.parse("hello") is None
    assert registry.parse("") is None
    assert registry.parse("/").name == ""  # type: ignore[union-attr]

    tabbed = registry.parse("/model\tgpt-4o")
    assert tabbed is not None and tabbed.args == "gpt-4o"


def test_default_slash_commands() -> None:
    from pyter.terminal_ui import build_default_registry

    registry = build_default_registry()
    names = {c.name for c in registry.list()}
    expected = {
        "model",
        "new",
        "clear",
        "status",
        "pwd",
        "cd",
        "init",
        "diff",
        "review",
        "compact",
        "export",
        "copy",
        "help",
        "quit",
        "permissions",
    }
    assert expected <= names
    model = registry.get("model")
    assert model is not None and model.args
    review = registry.get("review")
    assert review is not None and review.supports_inline_args
    assert registry.get("?") is registry.get("help")
    assert registry.get("shortcuts") is registry.get("help")
    assert registry.get("exit") is registry.get("quit")
    assert registry.get("q") is registry.get("quit")
    assert registry.get("reset") is registry.get("new")
    assert registry.get("cwd") is registry.get("pwd")
    assert registry.get("m") is None  # no `m` alias by default


# ---------------------------------------------------------------------------
# Sanitization in rendered blocks
# ---------------------------------------------------------------------------


def test_render_blocks_sanitize_injected_ansi() -> None:
    nasty = "\x1b[2J\x1b[31mred\x1b[0m\x07"
    for rendered in (
        render_user(nasty, color=False),
        render_assistant(nasty, color=False),
        render_system(nasty, color=False),
        render_error(nasty, color=False),
        render_tool("shell", {"command": nasty}, nasty, color=False),
    ):
        assert "\x1b[2J" not in rendered
        assert "\x07" not in rendered
        # SGR in user content is stripped in plain mode; `red` remains
        assert "red" in rendered


def test_strip_ansi_display_width_and_unicode() -> None:
    assert strip_ansi("\x1b[31mhello\x1b[0m") == "hello"
    colored = render_user("x", color=True, unicode=True)
    assert strip_ansi(colored).startswith("› x")
