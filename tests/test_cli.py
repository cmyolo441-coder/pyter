from __future__ import annotations

from pathlib import Path

from rich.console import Console

from pyter.agent import Agent
from pyter.cli import COMMAND_NAMES, handle_slash_command


def make_console() -> Console:
    return Console(record=True, width=100, force_terminal=False, color_system=None)


def test_slash_model_pwd_and_unknown(tmp_path: Path) -> None:
    console = make_console()
    agent = Agent(cwd=tmp_path, client=object())
    outcome = handle_slash_command("/model test-model", agent=agent, console=console)
    assert not outcome.exit
    assert agent.model == "test-model"
    handle_slash_command("/pwd", agent=agent, console=console)
    handle_slash_command("/not-a-command", agent=agent, console=console)
    output = console.export_text()
    assert "test-model" in output
    assert str(tmp_path) in output
    assert "Unknown command" in output


def test_slash_cd_rejects_missing_directory(tmp_path: Path) -> None:
    console = make_console()
    agent = Agent(cwd=tmp_path, client=object())
    original = agent.cwd
    handle_slash_command("/cd does-not-exist", agent=agent, console=console)
    assert agent.cwd == original
    assert "Not a directory" in console.export_text()


def test_slash_cd_changes_directory(tmp_path: Path) -> None:
    child = tmp_path / "child"
    child.mkdir()
    agent = Agent(cwd=tmp_path, client=object())
    console = make_console()
    handle_slash_command("/cd child", agent=agent, console=console)
    assert agent.cwd == child


def test_slash_quit_and_review(tmp_path: Path) -> None:
    agent = Agent(cwd=tmp_path, client=object())
    console = make_console()
    quit_outcome = handle_slash_command("/quit", agent=agent, console=console)
    review_outcome = handle_slash_command("/review auth", agent=agent, console=console)
    assert quit_outcome.exit
    assert review_outcome.prompt is not None
    assert "auth" in review_outcome.prompt or "Review my current changes" in review_outcome.prompt


def test_core_commands_are_registered() -> None:
    for command in ["/model", "/new", "/clear", "/status", "/pwd", "/cd", "/help", "/quit", "/exit"]:
        assert command in COMMAND_NAMES
