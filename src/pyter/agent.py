from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping

from .effort import EffortLevel, apply_effort, validate_effort
from .render import VERSION
from .tools import Approver, Renderer, TOOL_SCHEMAS, execute_tool


def _first_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _env_flag(*names: str) -> bool:
    for name in names:
        value = os.environ.get(name)
        if value is not None:
            return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _env_int(*names: str) -> int | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            try:
                parsed = int(str(value).strip())
            except ValueError:
                continue
            if parsed > 0:
                return parsed
    return None


DEFAULT_MODEL = _first_env("PYTER_MODEL", "OPENAI_MODEL", "AI_AGENT_MODEL") or "gpt-4o-mini"
DEFAULT_BASE_URL = _first_env("PYTER_BASE_URL", "OPENAI_BASE_URL", "OPENROUTER_BASE_URL")
DEFAULT_API_KEY = _first_env("PYTER_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")
DEFAULT_API_MODE = _first_env("PYTER_API_MODE", "AI_AGENT_API_MODE") or "chat_completions"

# Conservative context-window fallbacks (tokens) for well-known model
# families.  Used only for the auto-compaction threshold when neither the
# user nor provider metadata configured ``context_window``.
_BUILTIN_CONTEXT_WINDOWS: tuple[tuple[str, int], ...] = (
    ("gpt-5", 272_000),
    ("gpt-4.1", 1_047_576),
    ("gpt-4o", 128_000),
    ("o1", 200_000),
    ("o3", 200_000),
    ("o4", 200_000),
    ("deepseek", 131_072),
    ("qwen", 131_072),
    ("llama", 131_072),
    ("mistral", 32_768),
    ("gemini", 1_000_000),
    ("claude", 200_000),
)


def _builtin_context_window(model: str) -> int | None:
    name = model.lower()
    for needle, window in _BUILTIN_CONTEXT_WINDOWS:
        if needle in name:
            return window
    return None


def _is_context_overflow(exc: BaseException) -> bool:
    """Heuristic for provider 'context length exceeded' style errors."""
    text = str(exc).lower()
    return "context" in text and any(
        marker in text for marker in ("length", "maximum", "too long", "exceed", "limit")
    )


DEFAULT_SYSTEM_PROMPT = """You are Pyter, a careful terminal AI coding agent.
You help users inspect, edit, and test software in the current working directory.

Use tools when they help. Read relevant files before editing. Prefer small,
verifiable changes. Run tests or checks when possible. Keep responses concise.
Never claim that you ran a check or changed something unless you actually did.
Ask before irreversible or dangerous actions. Do not access files outside the
working directory unless the user explicitly permits it.

Present Markdown. Include file paths and relevant line references when useful.
"""


class AgentError(RuntimeError):
    """A user-facing agent error."""


Message = dict[str, Any]


def _message_to_assistant(message: Any) -> Message:
    """Convert an OpenAI message into a replayable Chat Completions message."""
    content = getattr(message, "content", None) or ""
    result: Message = {"role": "assistant", "content": content}
    tool_calls = getattr(message, "tool_calls", None) or []
    if tool_calls:
        serialized_calls = []
        for call in tool_calls:
            function = call.function
            serialized_calls.append(
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": function.name,
                        "arguments": function.arguments or "{}",
                    },
                }
            )
        result["tool_calls"] = serialized_calls
    return result


def _parse_arguments(raw_arguments: str | None) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _to_responses_input(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert replayable Chat Completions history to Responses API input."""
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role") or "user")
        content = message.get("content") or ""
        if role == "tool":
            converted.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id") or "",
                    "output": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                }
            )
            continue
        if role == "assistant" and message.get("tool_calls"):
            if content:
                converted.append({"role": "assistant", "content": content})
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                converted.append(
                    {
                        "type": "function_call",
                        "call_id": call.get("id") or "",
                        "name": function.get("name") or "",
                        "arguments": function.get("arguments") or "{}",
                    }
                )
            continue
        converted.append({"role": role, "content": content})
    return converted


def _to_responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") == "function" and tool.get("name"):
            converted.append(tool)
            continue
        function = tool.get("function") or {}
        converted.append(
            {
                "type": "function",
                "name": function.get("name") or tool.get("name") or "",
                "description": function.get("description") or tool.get("description") or "",
                "parameters": function.get("parameters") or tool.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return converted


def _responses_output_text(response: Any) -> str:
    output_text = _field(response, "output_text")
    if isinstance(output_text, str) and output_text:
        return output_text
    pieces: list[str] = []
    for item in _field(response, "output") or []:
        if _field(item, "type") != "message":
            continue
        for part in _field(item, "content") or []:
            text = _field(part, "text")
            if isinstance(text, str):
                pieces.append(text)
            elif text is not None:
                value = _field(text, "value")
                if isinstance(value, str):
                    pieces.append(value)
    return "".join(pieces)


class Agent:
    """A small OpenAI-compatible Chat Completions agent with local tools."""

    def __init__(
        self,
        *,
        model: str | None = None,
        cwd: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        tools_enabled: bool = True,
        max_steps: int = 20,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        approver: Approver | None = None,
        renderer: Renderer | None = None,
        client: Any | None = None,
        effort: EffortLevel | str | None = None,
        supports_reasoning_effort: bool | None = None,
        max_tokens: int | None = None,
        context_window: int | None = None,
    ) -> None:
        self.model = model or _first_env("PYTER_MODEL", "OPENAI_MODEL", "AI_AGENT_MODEL") or DEFAULT_MODEL
        effort_value = effort if effort is not None else (_first_env("PYTER_EFFORT", "AI_AGENT_EFFORT") or EffortLevel.MEDIUM)
        self.effort = validate_effort(effort_value)
        self.supports_reasoning_effort = (
            supports_reasoning_effort
            if supports_reasoning_effort is not None
            else _env_flag("PYTER_REASONING_EFFORT", "AI_AGENT_REASONING_EFFORT")
        )
        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else _env_int("PYTER_MAX_TOKENS", "PYTER_MAX_COMPLETION_TOKENS", "AI_AGENT_MAX_TOKENS")
        )
        self.context_window = (
            context_window
            if context_window is not None
            else _env_int("PYTER_CONTEXT_WINDOW", "PYTER_MAX_CONTEXT", "AI_AGENT_CONTEXT_WINDOW")
        )
        self.cwd = Path(cwd or os.getcwd()).expanduser().resolve()
        self.api_key = api_key if api_key is not None else (_first_env("PYTER_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY") or DEFAULT_API_KEY)
        self.base_url = base_url if base_url is not None else (_first_env("PYTER_BASE_URL", "OPENAI_BASE_URL", "OPENROUTER_BASE_URL") or DEFAULT_BASE_URL)
        self.api_mode = _first_env("PYTER_API_MODE", "AI_AGENT_API_MODE") or DEFAULT_API_MODE
        self.tools_enabled = tools_enabled
        self.max_steps = max(1, max_steps)
        self.system_prompt = system_prompt
        self.approver = approver
        self.renderer = renderer
        self._client = client
        self.messages: list[Message] = [{"role": "system", "content": system_prompt}]
        self.last_response = ""

    @property
    def client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise AgentError(
                "No API key found. Set PYTER_API_KEY, OPENAI_API_KEY, or OPENROUTER_API_KEY, "
                "or pass --api-key. PYTER_BASE_URL can point to an OpenAI-compatible server."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - package dependency in normal installs
            raise AgentError("The `openai` package is required. Run `pip install -e .`.") from exc
        kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self._client = OpenAI(**kwargs)
        return self._client

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.last_response = ""

    def reconfigure(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        api_mode: str | None = None,
        effort: EffortLevel | str | None = None,
        max_tokens: int | None = None,
        context_window: int | None = None,
    ) -> None:
        """Switch provider settings, discarding the cached API client."""
        if model:
            self.model = model
        if effort is not None:
            self.effort = validate_effort(effort)
        if api_key:
            self.api_key = api_key
        if base_url:
            self.base_url = base_url
        if api_mode:
            self.api_mode = api_mode
        if max_tokens is not None:
            self.max_tokens = max_tokens
        if context_window is not None:
            self.context_window = context_window
        self._client = None

    def _execute_tool_call(self, call_id: str, name: str, raw_arguments: str | None) -> str:
        args = _parse_arguments(raw_arguments)
        return execute_tool(
            name,
            args,
            cwd=self.cwd,
            approver=self.approver,
            renderer=self.renderer,
        )

    def _stream_chat_message(
        self, request: dict[str, Any], on_delta: Callable[[str], None]
    ) -> Any:
        """Run a streaming Chat Completions request, returning an assistant message.

        Content deltas are forwarded to ``on_delta`` as they arrive.  Tool-call
        deltas are accumulated silently; streamed text is still real assistant
        content, so it is safe to display even when tools follow.
        """
        content_parts: list[str] = []
        tool_calls: dict[int, dict[str, str]] = {}
        try:
            stream = self.client.chat.completions.create(**request, stream=True)
            for chunk in stream:
                for choice in getattr(chunk, "choices", None) or []:
                    delta = getattr(choice, "delta", None)
                    if delta is None:
                        continue
                    text = getattr(delta, "content", None)
                    if text:
                        content_parts.append(text)
                        on_delta(text)
                    for call in getattr(delta, "tool_calls", None) or []:
                        index = getattr(call, "index", 0) or 0
                        slot = tool_calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                        call_id = getattr(call, "id", None)
                        if call_id:
                            slot["id"] += call_id
                        function = getattr(call, "function", None)
                        if function is not None:
                            name = getattr(function, "name", None)
                            if name:
                                slot["name"] += name
                            arguments = getattr(function, "arguments", None)
                            if arguments:
                                slot["arguments"] += arguments
        except AgentError:
            raise
        except Exception as exc:
            raise AgentError(f"Model request failed: {exc}") from exc

        assembled_calls = [
            SimpleNamespace(
                id=slot["id"],
                function=SimpleNamespace(name=slot["name"], arguments=slot["arguments"] or "{}"),
            )
            for _index, slot in sorted(tool_calls.items())
        ]
        return SimpleNamespace(content="".join(content_parts) or None, tool_calls=assembled_calls)

    def _run_chat(
        self,
        tools: list[dict[str, Any]] | None,
        on_delta: Callable[[str], None] | None = None,
    ) -> str:
        compacted = False
        for _step in range(self.max_steps):
            try:
                request: dict[str, Any] = {"model": self.model, "messages": self.messages}
                request = apply_effort(request, self.effort, supported=self.supports_reasoning_effort)
                if self.max_tokens:
                    request["max_tokens"] = self.max_tokens
                if tools:
                    request["tools"] = tools
                if on_delta is not None:
                    message = self._stream_chat_message(request, on_delta)
                else:
                    response = self.client.chat.completions.create(**request)
                    message = response.choices[0].message
            except AgentError as exc:
                if self._compact_on_overflow(exc, compacted=compacted):
                    compacted = True
                    continue
                raise
            except Exception as exc:
                if self._compact_on_overflow(exc, compacted=compacted):
                    compacted = True
                    continue
                raise AgentError(f"Model request failed: {exc}") from exc

            assistant_message = _message_to_assistant(message)
            self.messages.append(assistant_message)
            tool_calls = getattr(message, "tool_calls", None) or []
            if not tool_calls:
                answer = getattr(message, "content", None) or ""
                self.last_response = answer
                return answer

            for call in tool_calls:
                function = call.function
                output = self._execute_tool_call(call.id, function.name, function.arguments)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": output,
                    }
                )

        raise AgentError(f"Reached maximum tool steps ({self.max_steps}) before a final answer.")

    def _run_responses(self, tools: list[dict[str, Any]] | None) -> str:
        responses_tools = _to_responses_tools(tools) if tools else None
        compacted = False
        for _step in range(self.max_steps):
            try:
                request: dict[str, Any] = {"model": self.model, "input": _to_responses_input(self.messages)}
                if self.supports_reasoning_effort:
                    request["reasoning"] = {"effort": self.effort.value}
                if self.max_tokens:
                    request["max_output_tokens"] = self.max_tokens
                if responses_tools:
                    request["tools"] = responses_tools
                response = self.client.responses.create(**request)
            except Exception as exc:
                if self._compact_on_overflow(exc, compacted=compacted):
                    compacted = True
                    continue
                raise AgentError(f"Model request failed: {exc}") from exc

            function_calls: list[dict[str, str]] = []
            output_text = _responses_output_text(response)
            for item in _field(response, "output") or []:
                if _field(item, "type") != "function_call":
                    continue
                arguments = _field(item, "arguments") or "{}"
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, ensure_ascii=False)
                function_calls.append(
                    {
                        "id": str(_field(item, "call_id") or _field(item, "id") or ""),
                        "name": str(_field(item, "name") or ""),
                        "arguments": arguments,
                    }
                )

            if not function_calls:
                answer = output_text or ""
                self.messages.append({"role": "assistant", "content": answer})
                self.last_response = answer
                return answer

            serialized_calls = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments"]},
                }
                for call in function_calls
            ]
            self.messages.append({"role": "assistant", "content": output_text, "tool_calls": serialized_calls})
            for call in function_calls:
                output = self._execute_tool_call(call["id"], call["name"], call["arguments"])
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": output,
                    }
                )

        raise AgentError(f"Reached maximum tool steps ({self.max_steps}) before a final answer.")

    def estimate_context_tokens(self) -> int:
        """Rough token estimate (chars/4) over the replayable message history."""
        total = 0
        for message in self.messages:
            try:
                total += len(json.dumps(message, ensure_ascii=False, default=str))
            except (TypeError, ValueError):
                total += len(str(message))
        return max(1, total // 4)

    def context_usage(self) -> tuple[int, int | None]:
        """``(estimated_tokens, context_window)`` for status displays."""
        return self.estimate_context_tokens(), self._effective_context_window()

    def _effective_context_window(self) -> int | None:
        return self.context_window or _builtin_context_window(self.model)

    def _maybe_compact(self) -> None:
        """Compact history when it approaches the effective context window."""
        window = self._effective_context_window()
        if not window:
            return
        if self.estimate_context_tokens() < int(window * 0.92):
            return
        try:
            self.compact()
        except AgentError:
            pass

    def _compact_on_overflow(self, exc: BaseException, *, compacted: bool) -> bool:
        """Compact once and ask the caller to retry after a context overflow."""
        if compacted or not _is_context_overflow(exc):
            return False
        try:
            self.compact()
        except AgentError:
            return False
        return True

    def run(self, prompt: str, *, on_delta: Callable[[str], None] | None = None) -> str:
        """Run one user turn, executing requested tools until a final answer."""
        if not prompt.strip():
            return ""
        self.messages.append({"role": "user", "content": prompt})
        self._maybe_compact()
        tools = TOOL_SCHEMAS if self.tools_enabled else None
        api_mode = self.api_mode.strip().lower().replace("-", "_")
        if api_mode in {"responses", "response", "openai_responses"}:
            return self._run_responses(tools)
        return self._run_chat(tools, on_delta=on_delta)

    def export_markdown(self) -> str:
        """Export user/assistant content in a readable Markdown transcript."""
        sections: list[str] = []
        for message in self.messages:
            role = message.get("role")
            if role == "system":
                continue
            content = message.get("content") or ""
            if not content:
                continue
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, indent=2)
            title = {"user": "You", "assistant": "Pyter", "tool": "Tool"}.get(role, str(role).title())
            sections.append(f"## {title}\n\n{content}")
        return "\n\n".join(sections).strip() + "\n"

    def compact(self) -> str:
        """Replace earlier history with a model-generated summary."""
        if len(self.messages) <= 3:
            return "Conversation is already short."
        transcript = self.export_markdown()
        instruction = "Summarize this conversation for future context. Preserve requirements, decisions, file paths, changes, tests, and unresolved work."
        try:
            if self.api_mode.strip().lower().replace("-", "_") in {"responses", "response", "openai_responses"}:
                response = self.client.responses.create(
                    model=self.model,
                    input=[
                        {"role": "system", "content": instruction},
                        {"role": "user", "content": transcript},
                    ],
                )
                summary = _responses_output_text(response)
            else:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": instruction},
                        {"role": "user", "content": transcript},
                    ],
                )
                summary = response.choices[0].message.content or ""
        except Exception as exc:
            raise AgentError(f"Could not compact conversation: {exc}") from exc
        system = self.messages[0]
        self.messages = [
            system,
            {"role": "user", "content": "Conversation summary so far:\n\n" + summary},
            {"role": "assistant", "content": "Understood."},
        ]
        return summary


def copy_to_clipboard(text: str) -> bool:
    """Copy text using a common platform clipboard command when available."""
    import shutil
    import subprocess

    candidates = [
        ["pbcopy"],
        ["wl-copy"],
        ["xclip", "-selection", "clipboard"],
        ["xsel", "--clipboard", "--input"],
        ["clip"],
    ]
    for command in candidates:
        executable = shutil.which(command[0])
        if not executable:
            continue
        try:
            completed = subprocess.run(
                [executable, *command[1:]],
                input=text,
                text=True,
                capture_output=True,
                check=False,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if completed.returncode == 0:
            return True
    return False


APP_VERSION = VERSION
