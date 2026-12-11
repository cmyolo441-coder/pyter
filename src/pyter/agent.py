from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping

from .render import VERSION
from .tools import Approver, Renderer, TOOL_SCHEMAS, execute_tool

def _first_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


DEFAULT_MODEL = _first_env("PYTER_MODEL", "OPENAI_MODEL", "AI_AGENT_MODEL") or "gpt-4o-mini"
DEFAULT_BASE_URL = _first_env("PYTER_BASE_URL", "OPENAI_BASE_URL", "OPENROUTER_BASE_URL")
DEFAULT_API_KEY = _first_env("PYTER_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")
DEFAULT_API_MODE = _first_env("PYTER_API_MODE", "AI_AGENT_API_MODE") or "chat_completions"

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
    ) -> None:
        self.model = model or _first_env("PYTER_MODEL", "OPENAI_MODEL", "AI_AGENT_MODEL") or DEFAULT_MODEL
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
    ) -> None:
        """Switch provider settings, discarding the cached API client."""
        if model:
            self.model = model
        if api_key:
            self.api_key = api_key
        if base_url:
            self.base_url = base_url
        if api_mode:
            self.api_mode = api_mode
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

    def _run_chat(self, tools: list[dict[str, Any]] | None) -> str:
        for _step in range(self.max_steps):
            try:
                request: dict[str, Any] = {"model": self.model, "messages": self.messages}
                if tools:
                    request["tools"] = tools
                response = self.client.chat.completions.create(**request)
                message = response.choices[0].message
            except Exception as exc:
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
        for _step in range(self.max_steps):
            try:
                request: dict[str, Any] = {"model": self.model, "input": _to_responses_input(self.messages)}
                if responses_tools:
                    request["tools"] = responses_tools
                response = self.client.responses.create(**request)
            except Exception as exc:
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

    def run(self, prompt: str) -> str:
        """Run one user turn, executing requested tools until a final answer."""
        if not prompt.strip():
            return ""
        self.messages.append({"role": "user", "content": prompt})
        tools = TOOL_SCHEMAS if self.tools_enabled else None
        api_mode = self.api_mode.strip().lower().replace("-", "_")
        if api_mode in {"responses", "response", "openai_responses"}:
            return self._run_responses(tools)
        return self._run_chat(tools)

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
