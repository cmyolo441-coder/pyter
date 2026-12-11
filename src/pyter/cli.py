from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prompt_toolkit import Application, PromptSession
from prompt_toolkit.application.current import get_app
from prompt_toolkit.completion import Completer, Completion, CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.text import Text

from .agent import DEFAULT_SYSTEM_PROMPT, Agent, AgentError, copy_to_clipboard
from .effort import (
    EffortLevel,
    effort_choices,
    effort_option_details,
    parse_model_with_effort,
    validate_effort,
)
from .permissions import ApprovalMode
from .render import (
    COMMANDS,
    COMPOSER_PROMPT,
    CONTEXT_LEFT,
    FOOTER_SHORTCUTS,
    PRODUCT_NAME,
    PROMPT_PLACEHOLDER,
    VERSION,
    render_assistant,
    render_error,
    render_header,
    render_notice,
    render_shortcuts,
    render_status,
    render_tool,
    render_tool_request,
    render_user,
)
from .session import ThreadStore, default_root
from .tools import resolve_path

EXTRA_COMMANDS = [
    "/harness",
    "/permissions",
    "/provider",
    "/shortcuts",
    "/?",
    "/reset",
    "/q",
    "/cwd",
    "/exit",
]
COMMAND_NAMES = sorted(
    {
        *(entry[0].split()[0] for entry in COMMANDS),
        *EXTRA_COMMANDS,
    }
)

_COMMAND_ALIASES = {
    "?": "help",
    "shortcuts": "help",
    "exit": "quit",
    "q": "quit",
    "reset": "new",
    "cwd": "pwd",
    "reasoning": "effort",
    "reasoning-effort": "effort",
    "effort-level": "effort",
    "threads": "sessions",
    "chats": "sessions",
}

_EXTRA_COMMAND_DESCRIPTIONS = {
    "/harness": "show or switch the agent harness",
    "/permissions": "show or set the approval mode",
    "/provider": "show or switch named providers",
    "/shortcuts": "show commands and shortcuts",
    "/?": "show commands and shortcuts",
    "/reset": "start a new chat",
    "/q": "exit",
    "/cwd": "show current working directory",
    "/exit": "exit",
}

_PERMISSION_MODE_HINTS = ("ask", "auto", "read-only", "bypass")


def _slash_catalog() -> list[tuple[str, str]]:
    """``(invocation, description)`` pairs for every command the CLI handles."""
    catalog: list[tuple[str, str]] = []
    seen: set[str] = set()
    for usage, description in COMMANDS:
        name = usage.split()[0]
        catalog.append((name, description))
        seen.add(name)
    for name in EXTRA_COMMANDS:
        if name in seen:
            continue
        catalog.append((name, _EXTRA_COMMAND_DESCRIPTIONS.get(name, "")))
        seen.add(name)
    descriptions = dict(catalog)
    for alias, canonical in _COMMAND_ALIASES.items():
        invocation = "/" + alias
        if invocation in seen:
            continue
        catalog.append((invocation, descriptions.get("/" + canonical, "")))
        seen.add(invocation)
    return sorted(catalog)


class SlashCommandCompleter(Completer):
    """Open Interpreter-style ``/`` menu with descriptions and arg hints.

    Completes the command token itself (``/perm`` -> ``/permissions``) and,
    once a space follows the command, completes known inline arguments such as
    approval modes and provider names.
    """

    def __init__(self, provider_names: Callable[[], Iterable[str]] | None = None) -> None:
        self._catalog = _slash_catalog()
        self._provider_names = provider_names

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        line = document.current_line_before_cursor.lstrip()
        if not line.startswith("/"):
            return
        body = line[1:]
        if " " in body:
            yield from self._argument_completions(body)
            return
        word = body.lower()
        for invocation, description in self._catalog:
            bare = invocation[1:]
            if bare.lower().startswith(word):
                yield Completion(
                    invocation,
                    start_position=-(len(body) + 1),
                    display=FormattedText([("bold", invocation)]),
                    display_meta=description,
                )

    def _argument_completions(self, body: str) -> Iterable[Completion]:
        head, _sep, arg = body.partition(" ")
        command = _COMMAND_ALIASES.get(head.strip().lower(), head.strip().lower())
        arg_word = re.search(r"(\S*)$", arg)
        typed = arg_word.group(1) if arg_word else ""
        if command == "permissions":
            for mode in _PERMISSION_MODE_HINTS:
                if mode.startswith(typed.lower()):
                    yield Completion(
                        mode,
                        start_position=-len(typed),
                        display_meta="approval mode",
                    )
        elif command == "effort":
            for level in effort_choices():
                if level.startswith(typed.lower()):
                    yield Completion(
                        level,
                        start_position=-len(typed),
                        display_meta="reasoning effort",
                    )
        elif command == "provider" and self._provider_names is not None:
            try:
                names = list(self._provider_names())
            except Exception:
                names = []
            for name in names:
                if name.lower().startswith(typed.lower()):
                    yield Completion(
                        name,
                        start_position=-len(typed),
                        display_meta="provider",
                    )


@dataclass
class CommandOutcome:
    exit: bool = False
    prompt: str | None = None


@dataclass(frozen=True)
class ProviderConfig:
    """A named OpenAI-compatible provider from the ``[providers.*]`` tables."""

    name: str
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    api_mode: str | None = None
    max_tokens: str | None = None
    context_window: str | None = None
    allowed_models: str | None = None


def _env_int_str(value: str | None) -> int | None:
    if value in (None, ""):
        return None
    try:
        parsed = int(str(value).strip())
    except ValueError:
        return None
    return parsed if parsed > 0 else None


def _pick(mapping: dict[str, Any], *names: str) -> str | None:
    for name in names:
        value = mapping.get(name)
        if value not in (None, ""):
            return str(value)
    return None


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
        import tomli as tomllib
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        data = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as exc:
        print(f"pyter: invalid config file {path}: {exc}", file=sys.stderr)
        return {}
    return data if isinstance(data, dict) else {}


def _comma_join(value: Any) -> str | None:
    if value in (None, ""):
        return None
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value if item not in (None, "")) or None
    return str(value)


def _provider_from_table(name: str, table: dict[str, Any]) -> ProviderConfig:
    return ProviderConfig(
        name=name,
        api_key=_pick(table, "api_key", "apikey", "key"),
        base_url=_pick(table, "base_url", "api_base"),
        model=_pick(table, "model", "models"),
        api_mode=_pick(table, "api_mode", "mode"),
        max_tokens=_pick(table, "max_tokens", "max_completion_tokens"),
        context_window=_pick(table, "context_window", "max_context"),
        allowed_models=_comma_join(
            table.get("allowed_models") or table.get("allowed-models")
        ),
    )


def _read_providers(paths: list[Path]) -> tuple[dict[str, ProviderConfig], str | None]:
    """Read named providers, returning them plus the configured active name."""
    providers: dict[str, ProviderConfig] = {}
    active: str | None = None
    for path in paths:
        config = _read_toml(path)
        if not config:
            continue
        provider_section = config.get("provider")
        provider_section = provider_section if isinstance(provider_section, dict) else {}
        table = config.get("providers")
        if isinstance(table, dict):
            for name, values in table.items():
                if not isinstance(values, dict):
                    continue
                providers.setdefault(str(name), _provider_from_table(str(name), values))
        if active is None:
            requested = _pick(provider_section, "name", "provider", "default")
            if requested is None and len(providers) == 1:
                requested = next(iter(providers))
            if requested and str(requested) in providers:
                active = str(requested)
    if active is None and providers:
        active = next(iter(providers))
    return providers, active


def _apply_provider(provider: ProviderConfig, *, force: bool = False) -> None:
    """Apply one provider as a consistent bundle, preserving generic ``PYTER_*`` env."""
    values = {
        "PYTER_API_KEY": provider.api_key,
        "PYTER_BASE_URL": provider.base_url,
        "PYTER_MODEL": provider.model,
        "PYTER_API_MODE": provider.api_mode,
        "PYTER_MAX_TOKENS": provider.max_tokens,
        "PYTER_CONTEXT_WINDOW": provider.context_window,
        "PYTER_ALLOWED_MODELS": provider.allowed_models,
    }
    for env_name, value in values.items():
        if value in (None, ""):
            continue
        if force or not os.environ.get(env_name):
            os.environ[env_name] = str(value)


def _load_dotenv(path: Path) -> None:
    """Load simple KEY=VALUE lines without overriding process environment."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ[key] = value


def _set_env_if_unset(env_name: str, value: Any, alternatives: tuple[str, ...] = ()) -> None:
    if value is None or value == "":
        return
    if os.environ.get(env_name):
        return
    if any(os.environ.get(name) for name in alternatives):
        return
    if isinstance(value, (list, tuple)):
        if not value:
            return
        value = value[0]
    os.environ[env_name] = str(value)


def _load_config(path: Path) -> None:
    """Load provider settings from TOML without overriding process environment."""
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
        import tomli as tomllib
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return
    try:
        config = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as exc:
        print(f"pyter: invalid config file {path}: {exc}", file=sys.stderr)
        return
    if not isinstance(config, dict):
        return

    provider = config.get("provider")
    provider_config = provider if isinstance(provider, dict) else {}
    merged: dict[str, Any] = {**config, **provider_config}

    def pick(*names: str) -> Any:
        for name in names:
            value = merged.get(name)
            if value not in (None, ""):
                return value
        return None

    _set_env_if_unset(
        "PYTER_API_KEY",
        pick("api_key", "apikey", "key", "PYTER_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "openrouter_api_key"),
        ("PYTER_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"),
    )
    _set_env_if_unset(
        "PYTER_BASE_URL",
        pick("base_url", "api_base", "PYTER_BASE_URL", "OPENAI_BASE_URL", "OPENROUTER_BASE_URL", "openrouter_base_url"),
        ("PYTER_BASE_URL", "OPENAI_BASE_URL", "OPENROUTER_BASE_URL"),
    )
    _set_env_if_unset(
        "PYTER_MODEL",
        pick("model", "models", "PYTER_MODEL", "OPENAI_MODEL", "AI_AGENT_MODEL", "ai_agent_model"),
        ("PYTER_MODEL", "OPENAI_MODEL", "AI_AGENT_MODEL"),
    )
    _set_env_if_unset(
        "PYTER_API_MODE",
        pick("api_mode", "mode", "PYTER_API_MODE", "AI_AGENT_API_MODE", "ai_agent_api_mode"),
        ("PYTER_API_MODE", "AI_AGENT_API_MODE"),
    )
    _set_env_if_unset(
        "PYTER_MAX_TOKENS",
        pick("max_tokens", "max_completion_tokens", "PYTER_MAX_TOKENS", "AI_AGENT_MAX_TOKENS"),
        ("PYTER_MAX_TOKENS", "PYTER_MAX_COMPLETION_TOKENS", "AI_AGENT_MAX_TOKENS"),
    )
    _set_env_if_unset(
        "PYTER_CONTEXT_WINDOW",
        pick("context_window", "max_context", "PYTER_CONTEXT_WINDOW", "AI_AGENT_CONTEXT_WINDOW"),
        ("PYTER_CONTEXT_WINDOW", "PYTER_MAX_CONTEXT", "AI_AGENT_CONTEXT_WINDOW"),
    )
    allowed_models = _comma_join(
        pick("allowed_models", "allowed-models", "PYTER_ALLOWED_MODELS")
    )
    _set_env_if_unset(
        "PYTER_ALLOWED_MODELS",
        allowed_models,
        ("PYTER_ALLOWED_MODELS",),
    )


def _config_paths(cwd: Path) -> list[Path]:
    paths: list[Path] = []
    explicit = os.environ.get("PYTER_CONFIG")
    if explicit:
        explicit_path = Path(explicit).expanduser()
        paths.append(explicit_path if explicit_path.is_absolute() else cwd / explicit_path)
    paths.append(cwd / "config.toml")
    home = Path.home()
    if os.environ.get("PYTER_CONFIG_DIR"):
        paths.append(Path(os.environ["PYTER_CONFIG_DIR"]).expanduser() / "config.toml")
    xdg_config_home = Path(os.environ.get("XDG_CONFIG_HOME", home / ".config")).expanduser()
    paths.append(xdg_config_home / "pyter" / "config.toml")
    pyter_home = Path(os.environ.get("PYTER_HOME", home / ".pyter")).expanduser()
    paths.append(pyter_home / "config.toml")
    # Preserve order while avoiding reading the same file twice.
    return list(dict.fromkeys(paths))


def _split_command(raw: str) -> tuple[str, str]:
    body = raw.strip()[1:] if raw.strip().startswith("/") else raw.strip()
    command, _separator, args = body.partition(" ")
    return command.lower(), args.strip()


def _show_status(
    agent: Agent,
    console: Console,
    permission_mode: str,
    provider_name: str | None = None,
    session: _CliSession | None = None,
) -> None:
    context_used, context_window = agent.context_usage()
    render_status(
        console,
        {
            "provider": provider_name or "custom",
            "model": agent.model,
            "session": session.thread_label() if session is not None else "off",
            "reasoning effort": (
                f"{agent.effort.value} (sent)"
                if agent.supports_reasoning_effort
                else f"{agent.effort.value} (not sent — support unconfirmed)"
            ),
            "directory": str(agent.cwd),
            "tools": "enabled" if agent.tools_enabled else "disabled",
            "approval mode": permission_mode,
            "messages": len(agent.messages),
            "max steps": agent.max_steps,
            "max tokens": str(agent.max_tokens or "provider max"),
            "context window": str(context_window or "unknown"),
            "context used": f"~{context_used} tokens",
            "API key": "configured" if agent.api_key else "not configured",
            "base URL": agent.base_url or "provider default",
            "version": VERSION,
        },
    )


def _export(console: Console, agent: Agent, destination: str) -> None:
    target_name = destination or "pyter-session.md"
    try:
        target = resolve_path(agent.cwd, target_name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(agent.export_markdown(), encoding="utf-8")
    except Exception as exc:
        render_error(console, f"Could not export conversation: {exc}")
        return
    render_notice(console, f"Exported conversation to `{target}`")


def _init_agents_file(console: Console, agent: Agent) -> None:
    target = agent.cwd / "AGENTS.md"
    if target.exists():
        render_notice(console, f"`{target}` already exists")
        return
    target.write_text(
        "# Agent instructions\n\n"
        "- Read relevant files before editing.\n"
        "- Keep changes small and verify them.\n"
        "- Run relevant tests before finishing.\n",
        encoding="utf-8",
    )
    render_notice(console, f"Created `{target}`")


def _show_diff(console: Console, agent: Agent) -> None:
    if not shutil.which("git"):
        render_error(console, "git is not installed")
        return
    completed = subprocess.run(
        ["git", "diff", "--"],
        cwd=agent.cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    output = completed.stdout + completed.stderr
    if completed.returncode != 0:
        render_error(console, output.strip() or f"git diff failed with exit {completed.returncode}")
    else:
        console.print(output.rstrip() or "(no diff)")


def _session_text(message: dict[str, Any]) -> str:
    """Best-effort plain-text view of an OpenAI-style message for history."""
    content = message.get("content")
    text = ""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict)
        )
    if not text:
        names = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            name = function.get("name") if isinstance(function, dict) else None
            if name:
                names.append(str(name))
        if names:
            text = "[tool calls: " + ", ".join(names) + "]"
    return text


def _last_assistant_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict)
            )
    return ""


class _CliSession:
    """Persist the interactive chat through :mod:`pyter.session`.

    Every non-system ``agent.messages`` entry is appended to the thread's
    message history with the raw OpenAI-style payload kept in
    ``metadata["openai"]`` so ``/resume`` restores tool calls faithfully.
    All store operations are best-effort: a broken session root must never
    break the chat loop.
    """

    def __init__(self, agent: Agent) -> None:
        self.store = ThreadStore(default_root())
        self.thread_id = ""
        self.title = ""
        self._recorded = 1  # index of first non-system message
        self._model = ""
        self.new_thread(agent)

    def new_thread(self, agent: Agent) -> None:
        try:
            thread = self.store.create(cwd=str(agent.cwd), model=agent.model)
            self.thread_id = thread.id
            self.title = thread.title
            self._model = agent.model
        except Exception:
            self.thread_id = ""
            self.title = ""
        self._recorded = 1

    def record(self, agent: Agent) -> None:
        """Append messages added since the last record to the thread history."""
        if not self.thread_id:
            return
        try:
            start = min(self._recorded, len(agent.messages))
            for message in agent.messages[start:]:
                role = str(message.get("role") or "user")
                if role == "system":
                    continue
                self.store.append_message(
                    self.thread_id,
                    _session_text(message),
                    role=role,
                    metadata={"openai": message},
                )
            if agent.model != self._model:
                self.store.set_model(self.thread_id, agent.model)
                self._model = agent.model
            thread = self.store.load(self.thread_id)
            if thread.title and thread.title != self.title:
                self.title = thread.title
        except Exception:
            pass
        self._recorded = len(agent.messages)

    def load(self, agent: Agent, thread_id: str) -> bool:
        """Restore a saved thread's messages into the agent."""
        try:
            thread = self.store.load(thread_id)
            history = self.store.messages(thread_id)
        except Exception:
            return False
        restored: list[dict[str, Any]] = []
        for message in history:
            raw = (message.metadata or {}).get("openai")
            if isinstance(raw, dict) and raw.get("role"):
                restored.append(dict(raw))
            else:
                restored.append({"role": message.role, "content": message.content})
        system = {"role": "system", "content": agent.system_prompt}
        agent.messages = [system, *restored]
        agent.last_response = _last_assistant_text(restored)
        if thread.model:
            agent.model = thread.model
        self.thread_id = thread.id
        self.title = thread.title
        self._model = agent.model
        self._recorded = len(agent.messages)
        return True

    def find_thread(self, query: str) -> str | None:
        """Resolve a thread id prefix or title fragment to a thread id."""
        needle = query.strip().lower()
        if not needle:
            return None
        try:
            threads = self.store.list_threads()
        except Exception:
            return None
        for thread in threads:
            if thread.id.startswith(needle):
                return thread.id
        for thread in threads:
            title = (thread.title or "").lower()
            if title and (title == needle or needle in title):
                return thread.id
        return None

    def choose_thread(self, console: Console) -> str | None:
        """Interactive picker over saved threads; returns a thread id."""
        try:
            threads = [t for t in self.store.list_threads() if not t.archived]
        except Exception:
            threads = []
        if not threads:
            render_notice(console, "No saved sessions yet")
            return None
        options = []
        for thread in threads[:200]:
            label = thread.title or "(untitled)"
            detail = " · ".join(
                part
                for part in (thread.cwd, (thread.updated_at or "")[:10])
                if part
            )
            options.append((thread.id, label, detail))
        return _choose_option(
            "Resume session", options, current=self.thread_id or None, page_size=12
        )

    def rename(self, title: str) -> bool:
        if not self.thread_id:
            return False
        try:
            thread = self.store.rename(self.thread_id, title)
            self.title = thread.title
            return True
        except Exception:
            return False

    def fork(self) -> str | None:
        """Fork the current thread and switch to the copy."""
        if not self.thread_id:
            return None
        try:
            thread = self.store.fork(self.thread_id)
        except Exception:
            return None
        self.thread_id = thread.id
        self.title = thread.title
        return thread.id

    def archive(self, agent: Agent) -> bool:
        """Archive the current thread and start a fresh one."""
        if not self.thread_id:
            return False
        try:
            self.store.archive_thread(self.thread_id)
        except Exception:
            return False
        self.new_thread(agent)
        return True

    def checkpoint(self, summary: str) -> None:
        """Store a context checkpoint after ``/compact``."""
        if not self.thread_id or not summary:
            return
        try:
            self.store.compact(self.thread_id, summary=summary)
        except Exception:
            pass

    def note_cwd(self, cwd: Path) -> None:
        """Keep the thread's recorded directory in sync after ``/cd``."""
        if not self.thread_id:
            return
        try:
            thread = self.store.load(self.thread_id)
            thread.cwd = str(cwd)
            self.store.save(thread)
        except Exception:
            pass

    def search(self, query: str, *, limit: int = 10) -> list[Any]:
        try:
            return self.store.search(query, limit=limit)
        except Exception:
            return []

    def list_threads(self, *, limit: int = 20) -> list[Any]:
        try:
            return self.store.list_threads(limit=limit)
        except Exception:
            return []

    def thread_label(self) -> str:
        return self.title or self.thread_id or "off"


def handle_slash_command(
    raw: str,
    *,
    agent: Agent,
    console: Console,
    permission_mode: str = "ask",
    approval: ApprovalSession | None = None,
    provider: ProviderSession | None = None,
    session: _CliSession | None = None,
) -> CommandOutcome:
    """Handle a slash command, returning whether to exit or run a model prompt."""
    if approval is not None:
        permission_mode = approval.mode
    command, args = _split_command(raw)
    command = _COMMAND_ALIASES.get(command, command)

    if command in {"quit", "exit"} or command == "q":
        return CommandOutcome(exit=True)
    if command == "help":
        render_shortcuts(console)
        return CommandOutcome()
    if command == "model":
        if args:
            try:
                selection = parse_model_with_effort(args)
            except ValueError as exc:
                render_error(console, str(exc))
                return CommandOutcome()
            if (
                provider is not None
                and provider.active != args
                and args in {cfg.model for cfg in provider.providers.values() if cfg.model}
            ):
                for name, cfg in provider.providers.items():
                    if cfg.model == args and name != provider.active:
                        provider.switch(agent, name)
                        break
            agent.model = selection.model
            agent.effort = selection.effort
            _apply_model_meta(agent)
            render_notice(
                console,
                f"Model set to `{agent.model}` · effort `{agent.effort.value}`",
            )
        else:
            chosen = choose_model(console, agent, provider=provider)
            if chosen:
                picked_provider, picked_model = chosen
                if picked_provider and provider is not None and picked_provider != provider.active:
                    provider.switch(agent, picked_provider)
                agent.model = picked_model
                _apply_model_meta(agent)
                where = f" via `{picked_provider}`" if picked_provider else ""
                render_notice(console, f"Model set to `{agent.model}`{where}")
            else:
                render_notice(console, f"Current model: `{agent.model}`")
        return CommandOutcome()
    if command == "effort":
        if args:
            try:
                agent.effort = validate_effort(args)
            except ValueError as exc:
                render_error(console, str(exc))
            else:
                render_notice(console, f"Reasoning effort set to `{agent.effort.value}`")
            return CommandOutcome()
        picked = choose_effort(agent)
        if picked is not None:
            agent.effort = picked
            render_notice(console, f"Reasoning effort set to `{agent.effort.value}`")
        else:
            passthrough = "sent" if agent.supports_reasoning_effort else "not sent (support unconfirmed)"
            render_notice(
                console,
                f"Reasoning effort: `{agent.effort.value}` ({passthrough}) "
                "— use `/effort none|minimal|low|medium|high|xhigh|max|ultra`",
            )
        return CommandOutcome()
    if command == "provider":
        if provider is None or not provider.providers:
            render_notice(
                console,
                "No named providers configured; add `[providers.<name>]` tables to `config.toml`",
            )
            return CommandOutcome()
        if not args:
            picked = choose_provider(provider)
            if picked is not None:
                provider.switch(agent, picked)
                render_notice(console, f"Provider set to `{provider.active}` ({agent.model})")
                return CommandOutcome()
            names = ", ".join(f"`{name}`" for name in provider.providers)
            render_notice(console, f"Provider: `{provider.active}` · available: {names}")
            return CommandOutcome()
        target = args.strip()
        if target not in provider.providers:
            render_error(
                console,
                f"Unknown provider `{target}`; available: {', '.join(provider.providers)}",
            )
            return CommandOutcome()
        provider.switch(agent, target)
        render_notice(console, f"Provider set to `{provider.active}` ({agent.model})")
        return CommandOutcome()
    if command in {"new", "clear"}:
        agent.reset()
        if session is not None:
            session.new_thread(agent)
        if command == "clear":
            console.clear()
            render_header(console, cwd=agent.cwd, version=VERSION, product_name=PRODUCT_NAME)
        render_notice(console, "Started a new chat")
        return CommandOutcome()
    if command == "status":
        _show_status(
            agent,
            console,
            permission_mode,
            provider.active if provider is not None else None,
            session=session,
        )
        return CommandOutcome()
    if command == "pwd":
        console.print(str(agent.cwd))
        return CommandOutcome()
    if command == "cd":
        if not args:
            console.print(str(agent.cwd))
            return CommandOutcome()
        target = (agent.cwd / args).expanduser().resolve() if not Path(args).expanduser().is_absolute() else Path(args).expanduser().resolve()
        if not target.is_dir():
            render_error(console, f"Not a directory: {args}")
        else:
            agent.cwd = target
            if session is not None:
                session.note_cwd(target)
            render_notice(console, f"Directory changed to `{target}`")
        return CommandOutcome()
    if command == "init":
        _init_agents_file(console, agent)
        return CommandOutcome()
    if command == "diff":
        _show_diff(console, agent)
        return CommandOutcome()
    if command == "review":
        instruction = args or (
            "Review my current changes and find issues. Prioritize bugs, risks, "
            "behavioral regressions, and missing tests. Findings first, ordered by severity."
        )
        return CommandOutcome(prompt=instruction)
    if command == "compact":
        try:
            summary = agent.compact()
        except AgentError as exc:
            render_error(console, str(exc))
        else:
            if session is not None and isinstance(summary, str) and summary:
                session.checkpoint(summary)
            render_notice(console, "Conversation compacted")
        return CommandOutcome()
    if command == "export":
        _export(console, agent, args)
        return CommandOutcome()
    if command == "copy":
        if not agent.last_response:
            render_notice(console, "No response to copy")
        elif copy_to_clipboard(agent.last_response):
            render_notice(console, "Copied last response")
        else:
            render_error(console, "No supported clipboard tool found; use /export instead")
        return CommandOutcome()
    if command == "harness":
        if args and args.lower() != "native":
            render_error(console, "Pyter currently provides the `native` harness only")
        else:
            render_notice(console, "Active harness: `native`")
        return CommandOutcome()
    if command == "resume":
        if session is None:
            render_error(console, "Session storage is unavailable")
            return CommandOutcome()
        target = args.strip()
        if not target:
            target = session.choose_thread(console) or ""
        if not target:
            return CommandOutcome()
        resolved = session.find_thread(target) or target
        if session.load(agent, resolved):
            label = session.thread_label()
            render_notice(console, f"Resumed session `{label}`")
        else:
            render_error(console, f"No session found matching `{target}`")
        return CommandOutcome()
    if command == "rename":
        if session is None or not session.thread_id:
            render_error(console, "No active session to rename")
            return CommandOutcome()
        title = args.strip()
        if not title:
            try:
                title = console.input("Session title: ").strip()
            except (EOFError, KeyboardInterrupt):
                title = ""
        if not title:
            render_notice(console, "Title unchanged")
        elif session.rename(title):
            render_notice(console, f"Session renamed to `{title}`")
        else:
            render_error(console, "Could not rename session")
        return CommandOutcome()
    if command == "fork":
        if session is None or not session.thread_id:
            render_error(console, "No active session to fork")
            return CommandOutcome()
        new_id = session.fork()
        if new_id:
            render_notice(console, f"Forked session → `{session.thread_label()}`")
        else:
            render_error(console, "Could not fork session")
        return CommandOutcome()
    if command == "archive":
        if session is None or not session.thread_id:
            render_error(console, "No active session to archive")
            return CommandOutcome()
        if session.archive(agent):
            agent.reset()
            render_notice(console, "Session archived; started a new chat")
        else:
            render_error(console, "Could not archive session")
        return CommandOutcome()
    if command == "sessions":
        if session is None:
            render_error(console, "Session storage is unavailable")
            return CommandOutcome()
        threads = session.list_threads()
        if not threads:
            render_notice(console, "No saved sessions")
            return CommandOutcome()
        rows = []
        for thread in threads:
            marker = "●" if thread.id == session.thread_id else " "
            label = thread.title or "(untitled)"
            detail = " · ".join(
                part for part in (thread.cwd, (thread.updated_at or "")[:10]) if part
            )
            rows.append(f"{marker} {label}  —  {detail}")
        console.print("\n".join(rows))
        return CommandOutcome()
    if command == "search":
        if session is None:
            render_error(console, "Session storage is unavailable")
            return CommandOutcome()
        if not args:
            render_notice(console, "Usage: `/search <query>`")
            return CommandOutcome()
        results = session.search(args)
        if not results:
            render_notice(console, f"No matches for `{args}`")
            return CommandOutcome()
        for result in results:
            thread = getattr(result, "thread", None)
            title = getattr(thread, "title", "") or "(untitled)" if thread else "(untitled)"
            snippet = " ".join(str(getattr(result, "snippet", "") or "").split())[:100]
            console.print(f"• {title} — {snippet}")
        return CommandOutcome()
    if command == "permissions":
        if not args:
            picked = choose_permission_mode(permission_mode)
            if picked is not None:
                if approval is not None:
                    approval.mode = picked
                permission_mode = picked
                render_notice(console, f"Approval mode set to `{permission_mode}`")
            else:
                render_notice(
                    console,
                    f"Approval mode: `{permission_mode}` "
                    "(use `/permissions ask|auto|read-only|bypass`)",
                )
            return CommandOutcome()
        try:
            mode = ApprovalMode.parse(args).value
        except ValueError:
            render_error(console, f"Unknown approval mode `{args}`; use ask, auto, read-only, or bypass")
            return CommandOutcome()
        if approval is not None:
            approval.mode = mode
        permission_mode = mode
        render_notice(console, f"Approval mode set to `{permission_mode}`")
        return CommandOutcome()
    render_error(console, f"Unknown command `/{command}`; try `/help`")
    return CommandOutcome()


APPROVAL_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("once", "Allow once", "run this call, ask again next time"),
    ("session", "Allow for session", "auto-approve tools until Pyter exits"),
    ("bypass", "Bypass mode", "auto-approve everything, including hard asks"),
    ("deny", "Deny", "reject this call"),
)


def _approval_fragments(selected: int, name: str) -> FormattedText:
    fragments: list[tuple[str, str]] = [("bold", f" Approval · {name}\n")]
    for index, (_choice, label, description) in enumerate(APPROVAL_OPTIONS):
        is_selected = index == selected
        marker = "❯" if is_selected else " "
        fragments.append(("reverse bold" if is_selected else "", f" {marker} {index + 1}. {label}"))
        fragments.append(("fg:#888888", f"  — {description}\n"))
    fragments.append(
        ("fg:#888888", " ↑/↓ or PgUp/PgDn select · Enter confirm · 1-4 quick pick · Esc deny")
    )
    return FormattedText(fragments)


def choose_approval(console: Console, name: str, args: dict[str, Any]) -> str:
    """Render an inline approval menu and return the selected choice."""
    render_tool_request(console, name, args)
    if not sys.stdin.isatty():
        return "deny"
    count = len(APPROVAL_OPTIONS)
    state = {"selected": 0}

    def move(delta: int) -> None:
        state["selected"] = (state["selected"] + delta) % count

    bindings = KeyBindings()

    @bindings.add("up")
    @bindings.add("left")
    def _previous(event) -> None:  # type: ignore[no-untyped-def]
        move(-1)

    @bindings.add("down")
    @bindings.add("right")
    def _next(event) -> None:  # type: ignore[no-untyped-def]
        move(1)

    @bindings.add("pageup")
    def _page_up(event) -> None:  # type: ignore[no-untyped-def]
        move(-2)

    @bindings.add("pagedown")
    def _page_down(event) -> None:  # type: ignore[no-untyped-def]
        move(2)

    @bindings.add("home")
    def _home(event) -> None:  # type: ignore[no-untyped-def]
        state["selected"] = 0

    @bindings.add("end")
    def _end(event) -> None:  # type: ignore[no-untyped-def]
        state["selected"] = count - 1

    @bindings.add("enter")
    def _accept(event) -> None:  # type: ignore[no-untyped-def]
        event.app.exit(result=APPROVAL_OPTIONS[state["selected"]][0])

    @bindings.add("escape")
    @bindings.add("c-c")
    @bindings.add("q")
    @bindings.add("n")
    def _deny(event) -> None:  # type: ignore[no-untyped-def]
        event.app.exit(result="deny")

    @bindings.add("y")
    def _allow_once(event) -> None:  # type: ignore[no-untyped-def]
        event.app.exit(result="once")

    for number in range(1, count + 1):

        def _pick(event, number: int = number) -> None:  # type: ignore[no-untyped-def]
            event.app.exit(result=APPROVAL_OPTIONS[number - 1][0])

        bindings.add(str(number))(_pick)

    control = FormattedTextControl(
        lambda: _approval_fragments(state["selected"], name),
        focusable=True,
    )
    app: Application[Any] = Application(
        layout=Layout(Window(control, dont_extend_height=True)),
        key_bindings=bindings,
        full_screen=False,
        erase_when_done=True,
    )
    try:
        return str(app.run() or "deny")
    except (EOFError, KeyboardInterrupt):
        return "deny"


def _choose_option(
    title: str,
    options: list[tuple[str, str, str]],
    *,
    current: str | None = None,
    page_size: int = 10,
) -> str | None:
    """Render an inline selectable menu; return the chosen value or None.

    ``options`` are ``(value, label, description)`` triples.  ``current``
    pre-selects the matching value.  Returns ``None`` when stdin is not a TTY
    or the user cancels with Esc.
    """
    if not sys.stdin.isatty() or not options:
        return None
    count = len(options)
    start = next(
        (index for index, (value, _label, _desc) in enumerate(options) if value == current),
        0,
    )
    state = {"selected": start}

    def move(delta: int) -> None:
        state["selected"] = (state["selected"] + delta) % count

    def window() -> tuple[int, int]:
        selected = state["selected"]
        half = page_size // 2
        first = max(0, min(selected - half, count - page_size))
        return first, min(count, first + page_size)

    def fragments() -> FormattedText:
        parts: list[tuple[str, str]] = [("bold", f" {title}\n")]
        first, last = window()
        if first > 0:
            parts.append(("fg:#888888", f"   … {first} more above\n"))
        for index in range(first, last):
            value, label, description = options[index]
            is_selected = index == state["selected"]
            marker = "❯" if is_selected else " "
            parts.append(("reverse bold" if is_selected else "", f" {marker} {label}"))
            if value == current:
                parts.append(("fg:#63a8f8", "  (current)"))
            if description:
                parts.append(("fg:#888888", f"  — {description}"))
            parts.append(("", "\n"))
        if last < count:
            parts.append(("fg:#888888", f"   … {count - last} more below\n"))
        parts.append(
            ("fg:#888888", " ↑/↓ or PgUp/PgDn select · Enter confirm · Esc cancel")
        )
        return FormattedText(parts)

    bindings = KeyBindings()

    @bindings.add("up")
    @bindings.add("left")
    def _previous(event) -> None:  # type: ignore[no-untyped-def]
        move(-1)

    @bindings.add("down")
    @bindings.add("right")
    def _next(event) -> None:  # type: ignore[no-untyped-def]
        move(1)

    @bindings.add("pageup")
    def _page_up(event) -> None:  # type: ignore[no-untyped-def]
        state["selected"] = (state["selected"] - page_size) % count

    @bindings.add("pagedown")
    def _page_down(event) -> None:  # type: ignore[no-untyped-def]
        state["selected"] = (state["selected"] + page_size) % count

    @bindings.add("home")
    def _home(event) -> None:  # type: ignore[no-untyped-def]
        state["selected"] = 0

    @bindings.add("end")
    def _end(event) -> None:  # type: ignore[no-untyped-def]
        state["selected"] = count - 1

    @bindings.add("enter")
    def _accept(event) -> None:  # type: ignore[no-untyped-def]
        event.app.exit(result=options[state["selected"]][0])

    @bindings.add("escape")
    @bindings.add("c-c")
    @bindings.add("q")
    def _cancel(event) -> None:  # type: ignore[no-untyped-def]
        event.app.exit(result=None)

    if count <= 9:
        for number in range(1, count + 1):

            def _pick(event, number: int = number) -> None:  # type: ignore[no-untyped-def]
                event.app.exit(result=options[number - 1][0])

            bindings.add(str(number))(_pick)

    control = FormattedTextControl(fragments, focusable=True)
    app: Application[Any] = Application(
        layout=Layout(Window(control, dont_extend_height=True)),
        key_bindings=bindings,
        full_screen=False,
        erase_when_done=True,
    )
    try:
        result = app.run()
    except (EOFError, KeyboardInterrupt):
        return None
    return str(result) if result is not None else None


def _fetch_model_ids(agent: Agent) -> list[str]:
    """Best-effort model list from the configured OpenAI-compatible provider."""
    try:
        response = agent.client.models.list(timeout=8)
    except Exception:
        return []
    return _model_ids_from_response(response)


def _model_ids_from_response(response: Any) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for item in getattr(response, "data", None) or []:
        model_id = getattr(item, "id", None)
        if model_id and str(model_id) not in seen:
            seen.add(str(model_id))
            ids.append(str(model_id))
    return ids[:500]


def _fetch_provider_model_ids(provider: ProviderConfig) -> list[str]:
    """Best-effort model list for a provider config using its own credentials."""
    try:
        from openai import OpenAI

        api_key = provider.api_key or os.environ.get("PYTER_API_KEY")
        if not api_key:
            return []
        kwargs: dict[str, Any] = {"api_key": api_key}
        if provider.base_url:
            kwargs["base_url"] = provider.base_url
        client = OpenAI(**kwargs)
        response = client.models.list(timeout=8)
    except Exception:
        return []
    return _model_ids_from_response(response)


_MODEL_META_CACHE: dict[str, dict[str, dict[str, int]]] = {}


def _fetch_model_metadata(agent: Agent) -> dict[str, dict[str, int]]:
    """Best-effort per-model limits (context length, max output tokens).

    Uses the raw ``GET /models`` JSON so provider-specific fields like
    OpenRouter's ``context_length`` and ``top_provider.max_completion_tokens``
    survive (the OpenAI SDK model objects drop unknown fields).
    """
    cache_key = agent.base_url or "default"
    if cache_key in _MODEL_META_CACHE:
        return _MODEL_META_CACHE[cache_key]
    meta: dict[str, dict[str, int]] = {}
    try:
        import httpx

        base = (agent.base_url or "https://api.openai.com/v1").rstrip("/")
        headers = {"Authorization": f"Bearer {agent.api_key}"} if agent.api_key else {}
        response = httpx.get(f"{base}/models", headers=headers, timeout=8)
        if response.status_code == 200:
            for item in response.json().get("data", []) or []:
                if not isinstance(item, dict):
                    continue
                model_id = item.get("id")
                if not model_id:
                    continue
                top = item.get("top_provider") if isinstance(item.get("top_provider"), dict) else {}
                entry: dict[str, int] = {}
                for key, candidates in (
                    ("context", ("context_length", "context_window", "max_context_length")),
                    ("max_tokens", ("max_completion_tokens", "max_tokens", "max_output_tokens")),
                ):
                    value = None
                    for candidate in candidates:
                        value = item.get(candidate) or top.get(candidate)
                        if value:
                            break
                    try:
                        parsed = int(value) if value else 0
                    except (TypeError, ValueError):
                        parsed = 0
                    if parsed > 0:
                        entry[key] = parsed
                if entry:
                    meta[str(model_id)] = entry
    except Exception:
        pass
    _MODEL_META_CACHE[cache_key] = meta
    return meta


def _apply_model_meta(agent: Agent, model_id: str | None = None) -> None:
    """Fill unset ``max_tokens``/``context_window`` from provider model metadata."""
    model_id = model_id or agent.model
    info = _fetch_model_metadata(agent).get(model_id)
    if not info:
        return
    if agent.max_tokens is None and info.get("max_tokens"):
        agent.max_tokens = info["max_tokens"]
    if agent.context_window is None and info.get("context"):
        agent.context_window = info["context"]


def _parse_allowed(raw: str | None) -> set[str] | None:
    if not raw or raw.strip() == "*":
        return None
    return {part.strip().lower() for part in raw.split(",") if part.strip()}


def _allowed_models() -> set[str] | None:
    """Optional model allowlist from ``PYTER_ALLOWED_MODELS`` (comma-separated).

    Entries match exactly or as an id prefix, so ``deepseek`` allows every
    ``deepseek/...`` model while a full id pins one model.
    """
    return _parse_allowed(os.environ.get("PYTER_ALLOWED_MODELS", ""))


def _model_allowed(model_id: str, allowed: set[str]) -> bool:
    lowered = model_id.lower()
    return any(lowered == entry or lowered.startswith(entry) for entry in allowed)


_MODEL_PICK_SEP = "\x1f"


def choose_model(
    console: Console,
    agent: Agent,
    provider: "ProviderSession | None" = None,
) -> tuple[str | None, str] | None:
    """Interactive ``/model`` picker.

    Returns ``(provider_name, model_id)`` — ``provider_name`` is ``None`` when
    the model belongs to the currently active provider — or ``None`` on cancel.
    """
    if not sys.stdin.isatty():
        return None
    entries: list[tuple[str, str, list[str]]] = []
    if provider is not None and len(provider.providers) > 1:
        for name in sorted(provider.providers):
            cfg = provider.providers[name]
            ids = _fetch_provider_model_ids(cfg)
            allowed = _parse_allowed(cfg.allowed_models) or _allowed_models()
            if allowed is not None:
                ids = [mid for mid in ids if _model_allowed(mid, allowed)]
            for model_id in ids:
                entries.append((name, model_id, [name]))
    else:
        models = _fetch_model_ids(agent)
        allowed = _allowed_models()
        if allowed is not None:
            models = [mid for mid in models if _model_allowed(mid, allowed)]
        for model_id in models:
            entries.append(("", model_id, []))
    if not entries and agent.model:
        entries.append(("", agent.model, ["current model"]))
    if not entries:
        render_notice(
            console,
            "Could not fetch a model list; use `/model <name>` to set one directly",
        )
        return None
    # Free-tier models first (":free" suffix or "free" in the id), stable order kept.
    entries.sort(key=lambda entry: 0 if "free" in entry[1].lower() else 1)
    active = provider.active if provider is not None else ""
    options: list[tuple[str, str, str]] = []
    seen_values: set[str] = set()
    for provider_name, model_id, tags in entries:
        if model_id == agent.model and (not provider_name or provider_name == active):
            tags = [*tags, "current model"]
        if "free" in model_id.lower() and "free tier" not in tags:
            tags.append("free tier")
        value = f"{provider_name}{_MODEL_PICK_SEP}{model_id}" if provider_name else model_id
        if value in seen_values:
            continue
        seen_values.add(value)
        options.append((value, model_id, " · ".join(tags)))
    if agent.model not in {value.split(_MODEL_PICK_SEP)[-1] for value, _l, _d in options}:
        options.insert(0, (agent.model, agent.model, "current model"))
    options.append(("__custom__", "Enter a custom model name…", ""))
    current_value = (
        f"{active}{_MODEL_PICK_SEP}{agent.model}"
        if active and any(v.startswith(f"{active}{_MODEL_PICK_SEP}") for v, _l, _d in options)
        else agent.model
    )
    picked = _choose_option("Select a model", options, current=current_value)
    if picked is None:
        return None
    if picked == "__custom__":
        try:
            custom = PromptSession("Model name: ").prompt()
        except (EOFError, KeyboardInterrupt):
            return None
        custom = custom.strip()
        return (None, custom) if custom else None
    if _MODEL_PICK_SEP in picked:
        provider_name, model_id = picked.split(_MODEL_PICK_SEP, 1)
        if provider_name == active:
            provider_name = ""
        return (provider_name or None, model_id)
    return (None, picked)


def choose_permission_mode(current: str) -> str | None:
    """Interactive approval-mode picker for bare ``/permissions``."""
    descriptions = {
        "ask": "ask before running tools",
        "auto": "auto-approve tool calls",
        "read-only": "allow reads, deny changes",
        "bypass": "auto-approve everything",
    }
    options = [
        (mode, mode, descriptions[mode]) for mode in _PERMISSION_MODE_HINTS
    ]
    return _choose_option("Approval mode", options, current=current)


def choose_effort(agent: Agent) -> EffortLevel | None:
    """Interactive reasoning-effort picker for bare ``/effort``."""
    options = [
        (detail["value"], detail["label"], detail["description"])
        for detail in effort_option_details()
    ]
    picked = _choose_option(
        "Reasoning effort",
        options,
        current=agent.effort.value,
    )
    if picked is None:
        return None
    try:
        return validate_effort(picked)
    except ValueError:
        return None


def choose_provider(provider: ProviderSession) -> str | None:
    """Interactive provider picker for bare ``/provider``."""
    names = sorted(provider.providers)
    options = [(name, name, "") for name in names]
    picked = _choose_option("Select a provider", options, current=provider.active)
    if picked is None or picked == provider.active:
        return None
    return picked


class ApprovalSession:
    """Approval state for the interactive loop, including runtime mode changes."""

    def __init__(self, console: Console, mode: str = "ask") -> None:
        self.console = console
        self.mode = ApprovalMode.parse(mode).value

    def approve(self, name: str, args: dict[str, Any]) -> bool:
        if self.mode in {"auto", "bypass"}:
            return True
        if self.mode == "read-only":
            render_notice(self.console, f"Denied `{name}`: approval mode is `read-only`")
            return False
        if not sys.stdin.isatty():
            return False
        choice = choose_approval(self.console, name, args)
        if choice == "once":
            render_notice(self.console, f"Allowed `{name}` once")
            return True
        if choice == "session":
            self.mode = "auto"
            render_notice(self.console, "Approval mode set to `auto` for this session")
            return True
        if choice == "bypass":
            self.mode = "bypass"
            render_notice(self.console, "Bypass mode enabled for this session")
            return True
        render_notice(self.console, f"Denied `{name}`")
        return False


def make_approver(console: Console, permission_mode: str = "ask"):
    """Return an approver callback backed by a fresh approval session."""
    return ApprovalSession(console, permission_mode).approve


class ProviderSession:
    """Named provider registry plus the currently active provider."""

    def __init__(
        self,
        providers: dict[str, ProviderConfig],
        active: str | None = None,
    ) -> None:
        self.providers = providers
        self.active = active if active in providers else (next(iter(providers), None))

    def switch(self, agent: Agent, name: str) -> None:
        previous = self.providers.get(self.active) if self.active else None
        provider = self.providers[name]
        agent.reconfigure(
            model=provider.model,
            api_key=provider.api_key,
            base_url=provider.base_url,
            api_mode=provider.api_mode,
            max_tokens=_env_int_str(provider.max_tokens),
            context_window=_env_int_str(provider.context_window),
        )
        # Keep PYTER_ALLOWED_MODELS in sync so `/model` filtering follows the
        # active provider. Only replace env values this provider previously set.
        env_allowed = os.environ.get("PYTER_ALLOWED_MODELS")
        if provider.allowed_models:
            os.environ["PYTER_ALLOWED_MODELS"] = provider.allowed_models
        elif (
            previous is not None
            and previous.allowed_models
            and env_allowed == previous.allowed_models
        ):
            os.environ.pop("PYTER_ALLOWED_MODELS", None)
        self.active = name


def make_renderer(console: Console):
    def render(name: str, args: dict[str, Any], output: str) -> None:
        render_tool(console, name, args, output)

    return render


def run_turn(
    agent: Agent,
    prompt: str,
    console: Console,
    *,
    render_prompt: bool = True,
    stream: bool = True,
) -> bool:
    if render_prompt:
        render_user(console, prompt)
    # Status line keeps the turn visibly alive without pretending to be a
    # second composer; the real `›` prompt returns when the turn ends.
    render_notice(console, "Working… (Ctrl+C to cancel)")
    streamed = {"shown": False}

    def on_delta(delta: str) -> None:
        if not streamed["shown"]:
            console.print(Text("• ", style="dim"), end="")
            streamed["shown"] = True
        sys.stdout.write(delta)
        sys.stdout.flush()

    try:
        response = agent.run(prompt, on_delta=on_delta if stream else None)
    except AgentError as exc:
        render_error(console, str(exc))
        return False
    except KeyboardInterrupt:
        render_error(console, "Cancelled")
        return False
    if streamed["shown"]:
        # Tokens were already written live; just close the line.
        console.print()
    else:
        render_assistant(console, response)
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyter",
        description="Pyter: a fully Python terminal AI agent with an Open Interpreter-style interface.",
    )
    parser.add_argument("prompt", nargs="*", help="Prompt to run once; omit for interactive mode.")
    parser.add_argument("-m", "--model", default=None, help="Chat Completions or Responses model name.")
    parser.add_argument(
        "--effort",
        default=None,
        help="Reasoning effort: none, minimal, low, medium, high, xhigh, max, or ultra.",
    )
    parser.add_argument("--provider", default=None, help="Named provider from `[providers.*]` in config.toml.")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL.")
    parser.add_argument("--api-key", default=None, help="API key (PYTER_API_KEY, OPENAI_API_KEY, or OPENROUTER_API_KEY also works).")
    parser.add_argument("--cwd", default=os.getcwd(), help="Working directory for tools.")
    parser.add_argument("--no-tools", action="store_true", help="Disable local tools.")
    parser.add_argument(
        "--approval-mode",
        choices=["ask", "auto", "read-only", "bypass"],
        default=os.environ.get("PYTER_PERMISSION_MODE", "ask"),
        help="Approval mode: ask (default), auto, read-only, or bypass.",
    )
    parser.add_argument("--max-steps", type=int, default=20, help="Maximum tool/model steps per turn.")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Max output tokens per request (PYTER_MAX_TOKENS also works).",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=None,
        help="Model context window in tokens; auto-compacts near the limit (PYTER_CONTEXT_WINDOW also works).",
    )
    parser.add_argument("--system-prompt", default=None, help="Override the system prompt.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    return parser


class _PasteStore:
    """Collapse large bracketed pastes into ``[Pasted text #N +X lines]`` tokens.

    The composer shows the compact placeholder while editing; the real text
    is restored in :meth:`expand` right before the prompt is dispatched.
    """

    def __init__(self) -> None:
        self._items: dict[str, str] = {}
        self._count = 0

    def collapse(self, text: str) -> str:
        lines = text.count("\n") + 1
        if lines < 4 and len(text) <= 400:
            return text
        self._count += 1
        if lines >= 4:
            display = f"[Pasted text #{self._count} +{lines} lines]"
        else:
            display = f"[Pasted text #{self._count} +{len(text)} chars]"
        self._items[display] = text
        return display

    def expand(self, raw: str) -> str:
        for display, text in self._items.items():
            raw = raw.replace(display, text)
        return raw


def _key_bindings(paste_store: _PasteStore | None = None) -> KeyBindings:
    bindings = KeyBindings()
    store = paste_store or _PasteStore()

    @bindings.add(Keys.BracketedPaste)
    def bracketed_paste(event):  # type: ignore[no-untyped-def]
        event.current_buffer.insert_text(store.collapse(event.data or ""))

    @bindings.add("?")
    def question_mark(event):  # type: ignore[no-untyped-def]
        if event.current_buffer.text == "":
            event.app.exit(result="/help")
        else:
            event.current_buffer.insert_text("?")

    @bindings.add("escape", "enter")
    def insert_newline(event):  # type: ignore[no-untyped-def]
        event.current_buffer.insert_text("\n")

    @bindings.add("pageup")
    def page_up(event):  # type: ignore[no-untyped-def]
        # ``auto_up`` walks the completion menu when it is open.
        event.current_buffer.auto_up(count=10)

    @bindings.add("pagedown")
    def page_down(event):  # type: ignore[no-untyped-def]
        event.current_buffer.auto_down(count=10)

    @bindings.add("escape")
    def close_completion(event):  # type: ignore[no-untyped-def]
        if event.current_buffer.complete_state is not None:
            event.current_buffer.cancel_completion()

    return bindings


_COMPOSER_STYLE = Style.from_dict(
    {
        "bottom-toolbar": "fg:#6b7280",
        "prompt": "bold #63a8f8",
    }
)

_CONTEXT_FOOTER = {"text": CONTEXT_LEFT}


def _update_context_footer(agent: Agent) -> None:
    """Refresh the composer footer's context-usage hint after each turn."""
    used, window = agent.context_usage()
    if window:
        pct = max(0, min(100, round((1 - used / window) * 100)))
        _CONTEXT_FOOTER["text"] = f"{pct}% context left"
    elif used:
        _CONTEXT_FOOTER["text"] = f"~{used // 1000}k tokens"
    else:
        _CONTEXT_FOOTER["text"] = CONTEXT_LEFT


def _composer_toolbar() -> FormattedText:
    """Footer rendered by prompt_toolkit directly below the input line."""
    width = get_app().output.get_size().columns
    left = FOOTER_SHORTCUTS
    right = _CONTEXT_FOOTER["text"]
    padding = max(1, width - len(left) - len(right) - 2)
    return FormattedText([("fg:#6b7280", " " + left + (" " * padding) + right)])


def repl(
    agent: Agent,
    console: Console,
    *,
    permission_mode: str = "ask",
    approval: ApprovalSession | None = None,
    provider: ProviderSession | None = None,
) -> int:
    render_header(console, cwd=agent.cwd, version=VERSION, product_name=PRODUCT_NAME)
    approval = approval or ApprovalSession(console, permission_mode)
    session: PromptSession[str] = PromptSession(
        bottom_toolbar=_composer_toolbar,
        style=_COMPOSER_STYLE,
        complete_while_typing=True,
    )
    provider_names = (
        (lambda: provider.providers.keys()) if provider is not None else None
    )
    completer = SlashCommandCompleter(provider_names)
    paste_store = _PasteStore()
    bindings = _key_bindings(paste_store)
    session_ctx: _CliSession | None = None
    try:
        session_ctx = _CliSession(agent)
    except Exception:
        session_ctx = None

    while True:
        console.print()
        try:
            raw = session.prompt(
                COMPOSER_PROMPT,
                placeholder=PROMPT_PLACEHOLDER,
                completer=completer,
                key_bindings=bindings,
                prompt_continuation="  ",
            )
        except KeyboardInterrupt:
            console.print("^C")
            continue
        except EOFError:
            console.print()
            break
        if raw is None:
            break
        raw = paste_store.expand(raw)
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped == "?":
            raw = "/help"
            stripped = raw
        if stripped.startswith("/"):
            outcome = handle_slash_command(
                stripped,
                agent=agent,
                console=console,
                permission_mode=approval.mode,
                approval=approval,
                provider=provider,
                session=session_ctx,
            )
            if outcome.exit:
                break
            if not outcome.prompt:
                continue
            raw = outcome.prompt
            run_turn(agent, raw, console)
            if session_ctx is not None:
                session_ctx.record(agent)
            _update_context_footer(agent)
            continue
        # prompt_toolkit already leaves the submitted line on screen; rendering
        # it again produced a duplicated `› prompt` line in the transcript.
        run_turn(agent, raw, console, render_prompt=False)
        if session_ctx is not None:
            session_ctx.record(agent)
        _update_context_footer(agent)
    render_notice(console, "Goodbye")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cwd = Path(args.cwd).expanduser().resolve()
    if not cwd.is_dir():
        print(f"pyter: not a directory: {args.cwd}", file=sys.stderr)
        return 2
    config_paths = _config_paths(cwd)
    if args.effort is not None:
        try:
            validate_effort(args.effort)
        except ValueError as exc:
            print(f"pyter: {exc}", file=sys.stderr)
            return 2
    providers, active_provider = _read_providers(config_paths)
    if active_provider is not None:
        _apply_provider(providers[active_provider])
    for config_path in config_paths:
        _load_config(config_path)
    if args.provider:
        if args.provider not in providers:
            available = ", ".join(providers) or "(none configured)"
            print(f"pyter: unknown provider: {args.provider}; available: {available}", file=sys.stderr)
            return 2
        _apply_provider(providers[args.provider], force=True)
        active_provider = args.provider

    console = Console()
    approval = ApprovalSession(console, args.approval_mode)
    provider = ProviderSession(providers, active_provider)
    try:
        agent = Agent(
            model=args.model,
            cwd=cwd,
            api_key=args.api_key,
            base_url=args.base_url,
            tools_enabled=not args.no_tools,
            max_steps=max(1, args.max_steps),
            max_tokens=args.max_tokens,
            context_window=args.context_window,
            effort=args.effort,
            system_prompt=args.system_prompt or os.environ.get("PYTER_SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT,
            approver=approval.approve,
            renderer=make_renderer(console),
        )
    except ValueError as exc:
        print(f"pyter: {exc}", file=sys.stderr)
        return 2
    _apply_model_meta(agent)

    prompt = " ".join(args.prompt).strip()
    if prompt:
        render_header(console, cwd=agent.cwd, version=VERSION, product_name=PRODUCT_NAME)
        run_turn(agent, prompt, console)
        return 0
    if not sys.stdin.isatty():
        piped = sys.stdin.read().strip()
        if piped:
            render_header(console, cwd=agent.cwd, version=VERSION, product_name=PRODUCT_NAME)
            run_turn(agent, piped, console)
            return 0
    return repl(
        agent,
        console,
        permission_mode=approval.mode,
        approval=approval,
        provider=provider,
    )


if __name__ == "__main__":
    raise SystemExit(main())
