from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

PRODUCT_NAME = os.environ.get("PYTER_PRODUCT_NAME", "Pyter")
VERSION = "0.1.1"
ACCENT = "#63A8F8"  # Open Interpreter's ChatGPT Blue 200 accent.
DEVELOPER_NAME = os.environ.get("PYTER_DEVELOPER", "Bittu Chauhan")
TAGLINE = "Terminal AI Agent"
COMPOSER_PROMPT = "› "
PROMPT_PLACEHOLDER = f"Ask {PRODUCT_NAME} to do anything"
FOOTER_SHORTCUTS = "? for shortcuts"
CONTEXT_LEFT = "100% context left"


def format_directory(directory: str | os.PathLike[str]) -> str:
    """Return a compact directory label, abbreviating the user's home directory."""
    path = Path(directory).expanduser().resolve()
    try:
        relative = path.relative_to(Path.home().resolve())
    except ValueError:
        return str(path)
    if str(relative) == ".":
        return "~"
    return "~" + os.sep + str(relative)


def render_logo(product_name: str = PRODUCT_NAME) -> Text:
    """Build a compact logo mark without requiring an external art dependency."""
    logo = Text()
    logo.append("✦ ", style=ACCENT)
    logo.append(product_name.upper(), style=f"bold {ACCENT}")
    logo.append(" ✦", style=ACCENT)
    return logo


def render_banner(
    console: Console,
    *,
    version: str = VERSION,
    product_name: str = PRODUCT_NAME,
    developer_name: str = DEVELOPER_NAME,
) -> None:
    """Render a small, polished startup logo and banner."""
    details = Group(
        render_logo(product_name),
        Text(f"{product_name} · {TAGLINE}", style="bold"),
        Text(f"Developer · {developer_name}", style="dim"),
        Text(f"v{version}", style="dim"),
    )
    console.print(Panel(details, border_style=ACCENT, padding=(0, 1), expand=False))


def render_header(
    console: Console,
    *,
    cwd: str | os.PathLike[str],
    version: str = VERSION,
    product_name: str = PRODUCT_NAME,
) -> None:
    """Render the startup banner and Open Interpreter-style session header."""
    console.print()
    render_banner(console, version=version, product_name=product_name)
    title = Text("  ")
    title.append(">_ ", style=ACCENT)
    title.append(product_name, style="bold")
    title.append(f" (v{version})", style="dim")
    console.print()
    console.print(title)
    console.print(Text("     " + format_directory(cwd), style="dim"))


def render_footer(console: Console, *, context_left: str = CONTEXT_LEFT) -> None:
    """Render the composer footer shown before reading user input."""
    left = FOOTER_SHORTCUTS
    width = max(console.width, len(left) + len(context_left) + 4)
    padding = max(1, width - len(left) - len(context_left) - 4)
    console.print(Text("  " + left + (" " * padding) + context_left, style="dim"))


def render_user(console: Console, message: str) -> None:
    """Render a submitted prompt using Open Interpreter's `›` marker."""
    console.print()
    line = Text("› ", style="bold dim")
    line.append(message)
    console.print(line)


def render_assistant(console: Console, message: str) -> None:
    """Render Markdown output with Open Interpreter's `•` bullet marker."""
    if not message:
        return
    console.print()
    console.print(Text("• ", style="dim"), Markdown(message.strip()), sep="")


def render_error(console: Console, message: str) -> None:
    console.print()
    line = Text("• ", style="red bold")
    line.append("Error", style="red bold")
    line.append(" ")
    line.append(message, style="red")
    console.print(line)


def render_notice(console: Console, message: str) -> None:
    console.print(Text("• " + message, style="dim"))


def _clean_path(value: Any) -> str:
    text = str(value or "")
    return text[2:] if text.startswith("./") else text


def _tool_target(name: str, args: dict[str, Any]) -> str:
    if name == "shell":
        return str(args.get("command", ""))
    if name == "list_directory":
        return _clean_path(args.get("path", "."))
    return _clean_path(args.get("path", ""))


def _tool_title(name: str) -> str:
    return {
        "shell": "Ran",
        "read_file": "Read",
        "list_directory": "Listed",
        "write_file": "Wrote",
        "replace_in_file": "Edited",
    }.get(name, name.replace("_", " ").title())


def render_tool_request(console: Console, name: str, args: dict[str, Any]) -> None:
    """Render a concise approval request for a mutating tool call."""
    console.print()
    if name == "shell":
        line = Text("• ", style="magenta bold")
        line.append("Shell wants to run", style="bold")
        console.print(line)
        command = str(args.get("command", ""))
        console.print(Text("  └ " + command, style="magenta"))
        return
    verb = {
        "write_file": "Write file",
        "replace_in_file": "Edit file",
    }.get(name, name.replace("_", " ").title())
    line = Text("• ", style="magenta bold")
    line.append(verb, style="bold")
    line.append(" ")
    line.append(_clean_path(args.get("path", "")))
    console.print(line)


def render_tool(console: Console, name: str, args: dict[str, Any], output: str) -> None:
    """Render a completed tool call in Open Interpreter's transcript style."""
    console.print()
    line = Text("• ", style="green bold")
    line.append(_tool_title(name), style="bold")
    target = _tool_target(name, args)
    if target:
        line.append(" ")
        line.append(target)
    console.print(line)

    output_lines = output.splitlines() if output else ["(no output)"]
    max_lines = 5
    for index, output_line in enumerate(output_lines[:max_lines]):
        prefix = "  └ " if index == 0 else "    "
        console.print(Text(prefix + output_line, style="dim"))
    if len(output_lines) > max_lines:
        console.print(Text(f"    … {len(output_lines) - max_lines} more lines", style="dim"))


SHORTCUTS: list[tuple[str, str]] = [
    ("Enter", "submit"),
    ("Alt+Enter", "insert a newline"),
    ("Ctrl+D", "quit"),
    ("Ctrl+C", "cancel / clear input"),
    ("?", "shortcuts when composer is empty"),
    ("/", "slash commands — ↑/↓ or PgUp/PgDn pick, Enter run"),
    ("↑/↓ or PgUp/PgDn", "select an approval option"),
    ("Enter / 1-4", "confirm or quick-pick an approval option"),
    ("Esc", "deny the pending approval"),
]

COMMANDS: list[tuple[str, str]] = [
    ("/model [name[@effort]]", "show or change what model to use"),
    ("/effort [level]", "show or change reasoning effort"),
    ("/provider [name]", "show or switch named providers from config.toml"),
    ("/new", "start a new chat"),
    ("/resume", "resume a saved chat"),
    ("/rename [title]", "rename the current chat"),
    ("/fork", "fork the current chat"),
    ("/archive", "archive the current chat and start fresh"),
    ("/sessions", "list saved chats"),
    ("/search <query>", "search saved chats"),
    ("/clear", "clear and start a new chat"),
    ("/status", "show current session configuration"),
    ("/pwd", "show current working directory"),
    ("/cd PATH", "change current working directory"),
    ("/init", "create AGENTS.md if missing"),
    ("/diff", "show git diff including tracked changes"),
    ("/review", "review current changes and find issues"),
    ("/compact", "summarize conversation to preserve context"),
    ("/export [file]", "export conversation as Markdown"),
    ("/copy", "copy the last response when clipboard support exists"),
    ("/permissions [mode]", "show or set approval mode: ask, auto, read-only, bypass"),
    ("/help", "show commands and shortcuts"),
    ("/quit", "exit"),
]


def render_shortcuts(console: Console) -> None:
    console.print()
    shortcuts = Table(title="Shortcuts", show_header=True, header_style="bold")
    shortcuts.add_column("Key")
    shortcuts.add_column("Action")
    for key, action in SHORTCUTS:
        shortcuts.add_row(key, action)
    console.print(shortcuts)

    commands = Table(title="Slash commands", show_header=True, header_style="bold")
    commands.add_column("Command")
    commands.add_column("Description")
    for command, description in COMMANDS:
        commands.add_row(command, description)
    console.print(commands)


def render_status(console: Console, status: dict[str, Any]) -> None:
    table = Table(title="Session", show_header=False)
    table.add_column("Setting", style="bold")
    table.add_column("Value")
    for key, value in status.items():
        table.add_row(key, str(value))
    console.print()
    console.print(table)
