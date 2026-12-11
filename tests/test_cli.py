from __future__ import annotations

import sys
from pathlib import Path

import pytest
from rich.console import Console

from pyter.agent import Agent
from pyter.cli import (
    COMMAND_NAMES,
    ApprovalSession,
    ProviderConfig,
    ProviderSession,
    _apply_provider,
    _read_providers,
    build_parser,
    handle_slash_command,
)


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


def test_parser_accepts_bypass_mode() -> None:
    args = build_parser().parse_args(["--approval-mode", "bypass"])
    assert args.approval_mode == "bypass"


def test_approval_session_auto_bypass_and_read_only() -> None:
    console = make_console()
    auto = ApprovalSession(console, "auto")
    assert auto.approve("shell", {"command": "echo hi"}) is True
    bypass = ApprovalSession(console, "bypass")
    assert bypass.approve("shell", {"command": "rm -rf /"}) is True
    read_only = ApprovalSession(console, "read-only")
    assert read_only.approve("shell", {"command": "echo hi"}) is False


def test_approval_menu_can_enable_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeStdin:
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdin", FakeStdin())
    monkeypatch.setattr("pyter.cli.choose_approval", lambda *args, **kwargs: "bypass")
    console = make_console()
    session = ApprovalSession(console, "ask")
    assert session.approve("shell", {"command": "echo hi"}) is True
    assert session.mode == "bypass"


def test_approval_menu_session_and_deny(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeStdin:
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdin", FakeStdin())
    console = make_console()
    session = ApprovalSession(console, "ask")
    monkeypatch.setattr("pyter.cli.choose_approval", lambda *args, **kwargs: "session")
    assert session.approve("write_file", {"path": "a.py"}) is True
    assert session.mode == "auto"

    denying = ApprovalSession(console, "ask")
    monkeypatch.setattr("pyter.cli.choose_approval", lambda *args, **kwargs: "deny")
    assert denying.approve("shell", {"command": "echo hi"}) is False
    assert denying.mode == "ask"


def test_slash_permissions_can_change_mode(tmp_path: Path) -> None:
    agent = Agent(cwd=tmp_path, client=object())
    console = make_console()
    session = ApprovalSession(console, "ask")
    handle_slash_command("/permissions bypass", agent=agent, console=console, approval=session)
    assert session.mode == "bypass"
    assert "bypass" in console.export_text()


def test_slash_permissions_rejects_unknown_mode(tmp_path: Path) -> None:
    agent = Agent(cwd=tmp_path, client=object())
    console = make_console()
    session = ApprovalSession(console, "ask")
    handle_slash_command("/permissions banana", agent=agent, console=console, approval=session)
    assert session.mode == "ask"
    assert "Unknown approval mode" in console.export_text()


def test_read_named_providers(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        """[provider]
name = "tokenrouter"

[providers.openrouter]
api_key = "openrouter-key"
base_url = "https://openrouter.ai/api/v1"
model = "openrouter-model"
api_mode = "responses"

[providers.tokenrouter]
api_key = "tokenrouter-key"
base_url = "https://api.tokenrouter.com/v1"
model = "deepseek/deepseek-v4.1-flash-1017-free"
api_mode = "chat_completions"
""",
        encoding="utf-8",
    )
    providers, active = _read_providers([config])
    assert active == "tokenrouter"
    assert providers["openrouter"].api_mode == "responses"
    assert providers["tokenrouter"].base_url == "https://api.tokenrouter.com/v1"
    assert providers["tokenrouter"].model == "deepseek/deepseek-v4.1-flash-1017-free"


def test_apply_provider_preserves_env_unless_forced(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = ProviderConfig(
        name="tokenrouter",
        api_key="config-key",
        base_url="https://api.tokenrouter.com/v1",
        model="config-model",
        api_mode="chat_completions",
    )
    monkeypatch.setenv("PYTER_API_KEY", "env-key")
    monkeypatch.delenv("PYTER_BASE_URL", raising=False)
    monkeypatch.delenv("PYTER_MODEL", raising=False)
    monkeypatch.delenv("PYTER_API_MODE", raising=False)

    _apply_provider(provider)
    assert __import__("os").environ["PYTER_API_KEY"] == "env-key"
    assert __import__("os").environ["PYTER_BASE_URL"] == "https://api.tokenrouter.com/v1"

    _apply_provider(provider, force=True)
    assert __import__("os").environ["PYTER_API_KEY"] == "config-key"


def test_provider_session_switches_agent(tmp_path: Path) -> None:
    agent = Agent(
        cwd=tmp_path,
        client=object(),
        model="old-model",
        api_key="old-key",
        base_url="https://old.example/v1",
    )
    providers = {
        "tokenrouter": ProviderConfig(
            name="tokenrouter",
            api_key="new-key",
            base_url="https://api.tokenrouter.com/v1",
            model="deepseek/deepseek-v4.1-flash-1017-free",
            api_mode="chat_completions",
        )
    }
    session = ProviderSession(providers, "tokenrouter")
    session.switch(agent, "tokenrouter")
    assert agent.model == "deepseek/deepseek-v4.1-flash-1017-free"
    assert agent.api_key == "new-key"
    assert agent.base_url == "https://api.tokenrouter.com/v1"
    assert agent.api_mode == "chat_completions"
    assert agent._client is None


def test_slash_provider_lists_and_switches(tmp_path: Path) -> None:
    agent = Agent(cwd=tmp_path, client=object(), model="old-model")
    console = make_console()
    providers = {
        "openrouter": ProviderConfig(name="openrouter", model="openrouter-model"),
        "tokenrouter": ProviderConfig(
            name="tokenrouter",
            model="deepseek/deepseek-v4.1-flash-1017-free",
            base_url="https://api.tokenrouter.com/v1",
            api_mode="chat_completions",
        ),
    }
    session = ProviderSession(providers, "openrouter")
    handle_slash_command("/provider", agent=agent, console=console, provider=session)
    output = console.export_text()
    assert "openrouter" in output
    assert "tokenrouter" in output

    handle_slash_command("/provider tokenrouter", agent=agent, console=console, provider=session)
    assert session.active == "tokenrouter"
    assert agent.model == "deepseek/deepseek-v4.1-flash-1017-free"

    handle_slash_command("/provider nope", agent=agent, console=console, provider=session)
    assert "Unknown provider" in console.export_text()
    assert session.active == "tokenrouter"
