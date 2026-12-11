from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prompt_toolkit import Application, PromptSession
from prompt_toolkit.application.current import get_app
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.styles import Style
from rich.console import Console

from .agent import DEFAULT_SYSTEM_PROMPT, Agent, AgentError, copy_to_clipboard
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


def _provider_from_table(name: str, table: dict[str, Any]) -> ProviderConfig:
    return ProviderConfig(
        name=name,
        api_key=_pick(table, "api_key", "apikey", "key"),
        base_url=_pick(table, "base_url", "api_base"),
        model=_pick(table, "model", "models"),
        api_mode=_pick(table, "api_mode", "mode"),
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
) -> None:
    render_status(
        console,
        {
            "provider": provider_name or "custom",
            "model": agent.model,
            "directory": str(agent.cwd),
            "tools": "enabled" if agent.tools_enabled else "disabled",
            "approval mode": permission_mode,
            "messages": len(agent.messages),
            "max steps": agent.max_steps,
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


def handle_slash_command(
    raw: str,
    *,
    agent: Agent,
    console: Console,
    permission_mode: str = "ask",
    approval: ApprovalSession | None = None,
    provider: ProviderSession | None = None,
) -> CommandOutcome:
    """Handle a slash command, returning whether to exit or run a model prompt."""
    if approval is not None:
        permission_mode = approval.mode
    command, args = _split_command(raw)
    aliases = {
        "?": "help",
        "shortcuts": "help",
        "exit": "quit",
        "q": "quit",
        "reset": "new",
        "cwd": "pwd",
    }
    command = aliases.get(command, command)

    if command in {"quit", "exit"} or command == "q":
        return CommandOutcome(exit=True)
    if command == "help":
        render_shortcuts(console)
        return CommandOutcome()
    if command == "model":
        if args:
            agent.model = args
            render_notice(console, f"Model set to `{agent.model}`")
        else:
            render_notice(console, f"Current model: `{agent.model}`")
        return CommandOutcome()
    if command == "provider":
        if provider is None or not provider.providers:
            render_notice(
                console,
                "No named providers configured; add `[providers.<name>]` tables to `config.toml`",
            )
            return CommandOutcome()
        if not args:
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
            agent.compact()
        except AgentError as exc:
            render_error(console, str(exc))
        else:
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
    if command == "permissions":
        if not args:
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
        provider = self.providers[name]
        agent.reconfigure(
            model=provider.model,
            api_key=provider.api_key,
            base_url=provider.base_url,
            api_mode=provider.api_mode,
        )
        self.active = name


def make_renderer(console: Console):
    def render(name: str, args: dict[str, Any], output: str) -> None:
        render_tool(console, name, args, output)

    return render


def run_turn(agent: Agent, prompt: str, console: Console, *, render_prompt: bool = True) -> bool:
    if render_prompt:
        render_user(console, prompt)
    try:
        response = agent.run(prompt)
    except AgentError as exc:
        render_error(console, str(exc))
        return False
    except KeyboardInterrupt:
        render_error(console, "Cancelled")
        return False
    render_assistant(console, response)
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyter",
        description="Pyter: a fully Python terminal AI agent with an Open Interpreter-style interface.",
    )
    parser.add_argument("prompt", nargs="*", help="Prompt to run once; omit for interactive mode.")
    parser.add_argument("-m", "--model", default=None, help="Chat Completions or Responses model name.")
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
    parser.add_argument("--system-prompt", default=None, help="Override the system prompt.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    return parser


def _key_bindings() -> KeyBindings:
    bindings = KeyBindings()

    @bindings.add("?")
    def question_mark(event):  # type: ignore[no-untyped-def]
        if event.current_buffer.text == "":
            event.app.exit(result="/help")
        else:
            event.current_buffer.insert_text("?")

    @bindings.add("escape", "enter")
    def insert_newline(event):  # type: ignore[no-untyped-def]
        event.current_buffer.insert_text("\n")

    return bindings


_COMPOSER_STYLE = Style.from_dict(
    {
        "bottom-toolbar": "fg:#6b7280",
        "prompt": "bold #63a8f8",
    }
)


def _composer_toolbar() -> FormattedText:
    """Footer rendered by prompt_toolkit directly below the input line."""
    width = get_app().output.get_size().columns
    left = FOOTER_SHORTCUTS
    right = CONTEXT_LEFT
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
    completer = WordCompleter(COMMAND_NAMES, ignore_case=True)
    bindings = _key_bindings()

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
            )
            if outcome.exit:
                break
            if not outcome.prompt:
                continue
            raw = outcome.prompt
            render_user(console, raw)
            try:
                response = agent.run(raw)
            except AgentError as exc:
                render_error(console, str(exc))
            except KeyboardInterrupt:
                render_error(console, "Cancelled")
            else:
                render_assistant(console, response)
            continue
        # prompt_toolkit already leaves the submitted line on screen; rendering
        # it again produced a duplicated `› prompt` line in the transcript.
        run_turn(agent, raw, console, render_prompt=False)
    render_notice(console, "Goodbye")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cwd = Path(args.cwd).expanduser().resolve()
    if not cwd.is_dir():
        print(f"pyter: not a directory: {args.cwd}", file=sys.stderr)
        return 2
    config_paths = _config_paths(cwd)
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
    agent = Agent(
        model=args.model,
        cwd=cwd,
        api_key=args.api_key,
        base_url=args.base_url,
        tools_enabled=not args.no_tools,
        max_steps=max(1, args.max_steps),
        system_prompt=args.system_prompt or os.environ.get("PYTER_SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT,
        approver=approval.approve,
        renderer=make_renderer(console),
    )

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
