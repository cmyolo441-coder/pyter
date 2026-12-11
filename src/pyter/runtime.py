"""Provider-neutral agent runtime layer.

This module implements a standalone, immutable conversation model, protocol
events, turn milestones/state, OpenAI-compatible Chat Completions conversion,
response/tool-call parsing (with invalid-JSON argument recovery), sanitization,
token-estimate hooks, retry and max-steps accounting, and a single ``run_turn``
loop that can be driven by injected fakes.

It is intentionally *not* wired into :class:`pyter.agent.Agent`.  Nothing in
this module performs I/O, network calls, or tool execution on its own; all
capabilities are injected.

References reviewed: pyter ``agent``/``tools``; Open Interpreter ``codex-rs``
``protocol`` (ResponseItem/ContentItem/event shapes, TurnStarted/TurnComplete),
``core`` (session turn loop, turn state, milestones), ``core-api`` (public
facade), ``prompts``, ``context-fragments``, ``turn-milestones`` and
``tool-call-id``.  This module re-implements a small provider-neutral subset;
it does not replace Codex's production machinery (see module tests / report).
"""

from __future__ import annotations

import ast
import json
import math
import re
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from inspect import Parameter, signature
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Protocol, TypeAlias

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ConversationError(ValueError):
    """Raised when a conversation violates an invariant."""


class RetryableError(RuntimeError):
    """A model error that may be retried by ``run_turn``."""


class TurnFailedError(RuntimeError):
    """Raised only when ``run_turn(..., raise_on_failure=True)``."""


class ToolCallIdError(ConversationError):
    """Raised when a tool-call id is missing, duplicated, or mismatched."""


# ---------------------------------------------------------------------------
# Small immutable helpers
# ---------------------------------------------------------------------------

Role: TypeAlias = Literal["system", "developer", "user", "assistant", "tool"]
ROLES: frozenset[str] = frozenset({"system", "developer", "user", "assistant", "tool"})

ContentKind: TypeAlias = Literal["text", "image", "audio", "file", "json"]
CONTENT_KINDS: frozenset[str] = frozenset({"text", "image", "audio", "file", "json"})

Metadata: TypeAlias = Mapping[str, Any]

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def new_id(prefix: str = "id") -> str:
    """Return a fresh, collision-resistant identifier."""
    return _new_id(prefix)


def new_tool_call_id(prefix: str = "call") -> str:
    """Return a fresh provider-neutral tool-call id."""
    return _new_id(prefix)


def new_message_id(prefix: str = "msg") -> str:
    return _new_id(prefix)


def new_turn_id(prefix: str = "turn") -> str:
    return _new_id(prefix)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_timestamp(value: Any) -> datetime:
    if value is None:
        return _utcnow()
    if isinstance(value, datetime):
        timestamp = value
    elif isinstance(value, (int, float)) and math.isfinite(value):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            timestamp = datetime.fromisoformat(text)
        except ValueError:
            return _utcnow()
    else:
        return _utcnow()
    if timestamp.tzinfo is None:
        return timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def sanitize_text(value: Any) -> str:
    """Return safe plain text: no NULs/controls, no lone surrogates."""
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    text = text.replace("\x00", "")
    text = _CONTROL_CHARS_RE.sub("", text)
    # Re-encode to scrub lone surrogate code points that would break UTF-8.
    return text.encode("utf-8", errors="replace").decode("utf-8", errors="replace")


def _freeze(value: Any) -> Any:
    """Recursively convert mappings/lists into immutable containers."""
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _to_plain(value: Any) -> Any:
    """Inverse of ``_freeze`` producing JSON-serializable structures."""
    if isinstance(value, Mapping):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    return value


def _copy_metadata(metadata: Metadata | None) -> Mapping[str, Any]:
    if metadata is None:
        return MappingProxyType({})
    if not isinstance(metadata, Mapping):
        raise ConversationError("metadata must be a mapping")
    try:
        import copy

        cloned = copy.deepcopy(dict(metadata))
    except Exception:
        cloned = {key: repr(item) for key, item in metadata.items()}
    frozen = _freeze(cloned)
    assert isinstance(frozen, Mapping)
    return frozen


def sanitize_metadata(metadata: Metadata | None, *, _depth: int = 0) -> dict[str, Any]:
    """Return a JSON-safe recursive copy of ``metadata`` with cleaned strings."""
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise ConversationError("metadata must be a mapping")
    if _depth > 32:
        return {"truncated": True}

    def clean(value: Any, depth: int = 0) -> Any:
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, str):
            return sanitize_text(value)
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        if isinstance(value, Mapping):
            if depth > 32:
                return {"truncated": True}
            return {sanitize_text(str(key)): clean(item, depth + 1) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            if depth > 32:
                return []
            return [clean(item, depth + 1) for item in value]
        return sanitize_text(repr(value))

    return {sanitize_text(str(key)): clean(item, _depth + 1) for key, item in metadata.items()}


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class Content:
    """One immutable content part inside a message."""

    kind: ContentKind = "text"
    text: str = ""
    uri: str | None = None
    mime_type: str | None = None
    name: str | None = None
    id: str = field(default_factory=lambda: _new_id("content"))
    timestamp: datetime = field(default_factory=_utcnow)
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        kind = self.kind or "text"
        if kind not in CONTENT_KINDS:
            raise ConversationError(f"invalid content kind: {kind!r}; expected one of {sorted(CONTENT_KINDS)}")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "text", "" if self.text is None else str(self.text))
        object.__setattr__(self, "id", str(self.id or _new_id("content")))
        object.__setattr__(self, "timestamp", _normalize_timestamp(self.timestamp))
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))

    @classmethod
    def of_text(cls, text: str, **metadata_kwargs: Any) -> Content:
        return cls(kind="text", text=text, **metadata_kwargs)

    @classmethod
    def image(cls, uri: str, *, mime_type: str | None = None, **kwargs: Any) -> Content:
        return cls(kind="image", uri=uri, mime_type=mime_type, **kwargs)

    def sanitized(self) -> Content:
        return replace(
            self,
            text=sanitize_text(self.text),
            uri=None if self.uri is None else sanitize_text(self.uri),
            mime_type=None if self.mime_type is None else sanitize_text(self.mime_type),
            name=None if self.name is None else sanitize_text(self.name),
            metadata=sanitize_metadata(self.metadata),
        )

    def to_openai_part(self) -> dict[str, Any]:
        if self.kind == "text":
            return {"type": "text", "text": self.text}
        if self.kind == "image":
            url = self.uri or self.text
            image_url: dict[str, Any] = {"url": url}
            if self.mime_type:
                image_url["mime_type"] = self.mime_type
            return {"type": "image_url", "image_url": image_url}
        if self.kind == "json":
            return {"type": "text", "text": self.text}
        # audio/file have no portable Chat Completions mapping; keep text if any.
        if self.text:
            return {"type": "text", "text": self.text}
        return {"type": "text", "text": self.uri or self.name or ""}


def _content_from_mapping(value: Mapping[str, Any]) -> Content:
    kind = str(value.get("kind") or value.get("type") or "text")
    type_aliases = {
        "input_text": "text",
        "output_text": "text",
        "text": "text",
        "image_url": "image",
        "input_image": "image",
        "image": "image",
        "input_audio": "audio",
        "audio": "audio",
        "file": "file",
        "json": "json",
    }
    kind = type_aliases.get(kind, kind if kind in CONTENT_KINDS else "text")
    text = value.get("text") or value.get("content") or ""
    if isinstance(text, Sequence) and not isinstance(text, str):
        text = _extract_text_content(text)
    uri = value.get("uri") or value.get("url")
    image_url = value.get("image_url")
    if isinstance(image_url, Mapping):
        uri = image_url.get("url") or uri
    elif isinstance(image_url, str):
        uri = image_url
    return Content(
        kind=kind,  # type: ignore[arg-type]
        text=str(text or ""),
        uri=uri,
        mime_type=value.get("mime_type") or value.get("media_type"),
        name=value.get("name"),
        id=str(value.get("id") or _new_id("content")),
        timestamp=_normalize_timestamp(value.get("timestamp")),
        metadata=value.get("metadata") if isinstance(value.get("metadata"), Mapping) else {},
    )


def _normalize_content(value: Any) -> tuple[Content, ...]:
    if value is None:
        return ()
    if isinstance(value, Content):
        return (value,)
    if isinstance(value, str):
        return (Content(kind="text", text=value),)
    if isinstance(value, Mapping):
        return (_content_from_mapping(value),)
    if isinstance(value, Sequence):
        parts: list[Content] = []
        for item in value:
            if isinstance(item, Content):
                parts.append(item)
            elif isinstance(item, str):
                parts.append(Content(kind="text", text=item))
            elif isinstance(item, Mapping):
                parts.append(_content_from_mapping(item))
            elif item is None:
                continue
            else:
                parts.append(Content(kind="text", text=str(item)))
        return tuple(parts)
    return (Content(kind="text", text=str(value)),)


def _extract_text_content(value: Any) -> str:
    """Extract plain text from string / OpenAI-style content parts."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Content):
        return value.text if value.kind in {"text", "json"} else ""
    if isinstance(value, Mapping):
        kind = value.get("type") or value.get("kind") or "text"
        if kind in {"text", "input_text", "output_text", "json"}:
            text = value.get("text") or value.get("content") or ""
            return text if isinstance(text, str) else _extract_text_content(text)
        return str(value.get("text") or value.get("content") or "")
    if isinstance(value, Sequence):
        chunks: list[str] = []
        for item in value:
            chunks.append(_extract_text_content(item))
        return "".join(chunks)
    return str(value)


# ---------------------------------------------------------------------------
# ToolCall / ToolResult / Message
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class ToolCall:
    """One immutable model-requested tool invocation."""

    id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    arguments_error: str | None = None
    arguments_recovered: bool = False
    arguments_recovery: str | None = None
    id_recovered: bool = False
    type: str = "function"
    id_value: str = ""  # provider-native id alias; mirrors ``id`` when present
    timestamp: datetime = field(default_factory=_utcnow)
    metadata: Metadata = field(default_factory=dict)
    role: Role = "assistant"

    def __post_init__(self) -> None:
        call_id = sanitize_text(self.id).strip()
        recovered_id = not call_id
        if recovered_id:
            call_id = new_tool_call_id()
        name = sanitize_text(self.name).strip()
        if not name:
            raise ConversationError("tool call name must not be empty")
        args = _to_plain(self.arguments or {})
        if not isinstance(args, dict):
            raise ConversationError("tool call arguments must be a JSON object")
        raw = self.raw_arguments
        if raw == "":
            raw = json.dumps(args, ensure_ascii=False, sort_keys=True)
        object.__setattr__(self, "id", call_id)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "arguments", _freeze(args))
        object.__setattr__(self, "raw_arguments", raw)
        object.__setattr__(self, "id_recovered", bool(self.id_recovered or recovered_id))
        object.__setattr__(self, "type", self.type or "function")
        object.__setattr__(self, "id_value", self.id_value or call_id)
        object.__setattr__(self, "timestamp", _normalize_timestamp(self.timestamp))
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))
        if self.role != "assistant":
            raise ConversationError("tool calls may only belong to assistant messages")

    @property
    def call_id(self) -> str:
        return self.id

    @property
    def tool_call_id(self) -> str:
        return self.id

    @property
    def arguments_dict(self) -> dict[str, Any]:
        args = _to_plain(self.arguments)
        return args if isinstance(args, dict) else {}

    @property
    def arguments_json(self) -> str:
        return json.dumps(self.arguments_dict, ensure_ascii=False, sort_keys=True)

    def to_openai(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments_json},
        }


@dataclass(frozen=True, kw_only=True, slots=True)
class ToolResult:
    """One immutable tool output, matched to a ``ToolCall`` by ``tool_call_id``."""

    tool_call_id: str
    content: Any = ""
    id: str = field(default_factory=lambda: _new_id("tool_result"))
    name: str | None = None
    role: Role = "tool"
    is_error: bool = False
    timestamp: datetime = field(default_factory=_utcnow)
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        call_id = sanitize_text(self.tool_call_id).strip()
        if not call_id:
            raise ToolCallIdError("tool result requires a non-empty tool_call_id")
        if self.role != "tool":
            raise ConversationError("ToolResult.role must be 'tool'")
        object.__setattr__(self, "tool_call_id", call_id)
        object.__setattr__(self, "content", _normalize_content(self.content))
        object.__setattr__(self, "id", str(self.id or _new_id("tool_result")))
        object.__setattr__(self, "name", None if self.name is None else sanitize_text(self.name))
        object.__setattr__(self, "timestamp", _normalize_timestamp(self.timestamp))
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))

    @classmethod
    def from_call(
        cls,
        call: ToolCall,
        output: Any,
        *,
        is_error: bool = False,
        metadata: Metadata | None = None,
    ) -> ToolResult:
        return cls(tool_call_id=call.id, name=call.name, content=output, is_error=is_error, metadata=metadata or {})

    @property
    def output_text(self) -> str:
        return "".join(part.text if part.kind in {"text", "json"} else "" for part in self.content)

    @property
    def output(self) -> str:
        return self.output_text

    @property
    def call_id(self) -> str:
        return self.tool_call_id

    @property
    def content_text(self) -> str:
        return self.output_text

    def sanitized(self) -> ToolResult:
        return replace(
            self,
            content=tuple(part.sanitized() for part in self.content),
            name=None if self.name is None else sanitize_text(self.name),
            metadata=sanitize_metadata(self.metadata),
        )

    def to_message(self, **kwargs: Any) -> Message:
        metadata = {"is_error": self.is_error, **_to_plain(self.metadata), **kwargs.pop("metadata", {})}
        return Message(
            role="tool",
            content=self.content,
            tool_call_id=self.tool_call_id,
            name=self.name,
            id=kwargs.pop("id", self.id),
            timestamp=kwargs.pop("timestamp", self.timestamp),
            metadata=metadata,
            **kwargs,
        )

    def to_openai(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": "tool", "tool_call_id": self.tool_call_id, "content": self.output_text}
        if self.name:
            out["name"] = self.name
        return out


@dataclass(frozen=True, kw_only=True, slots=True)
class Message:
    """One immutable ordered transcript message."""

    role: Role
    content: Any = ""
    id: str = field(default_factory=lambda: _new_id("msg"))
    timestamp: datetime = field(default_factory=_utcnow)
    metadata: Metadata = field(default_factory=dict)
    name: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ConversationError(f"invalid role: {self.role!r}; expected one of {sorted(ROLES)}")
        object.__setattr__(self, "content", _normalize_content(self.content))
        object.__setattr__(self, "id", sanitize_text(self.id).strip() or _new_id("msg"))
        object.__setattr__(self, "timestamp", _normalize_timestamp(self.timestamp))
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))
        object.__setattr__(self, "name", None if self.name is None else sanitize_text(self.name))
        calls = tuple(self.tool_calls or ())
        for call in calls:
            if not isinstance(call, ToolCall):
                raise ConversationError("Message.tool_calls must contain ToolCall instances")
        object.__setattr__(self, "tool_calls", calls)
        if self.tool_calls and self.role != "assistant":
            raise ConversationError("only assistant messages may carry tool_calls")
        if self.role == "tool":
            call_id = sanitize_text(self.tool_call_id or "").strip()
            if not call_id:
                raise ToolCallIdError("tool messages require tool_call_id")
            object.__setattr__(self, "tool_call_id", call_id)
        elif self.tool_call_id is not None:
            object.__setattr__(self, "tool_call_id", sanitize_text(self.tool_call_id).strip() or None)

    # -- constructors ------------------------------------------------------
    @classmethod
    def system(cls, content: Any, **kwargs: Any) -> Message:
        return cls(role="system", content=content, **kwargs)

    @classmethod
    def developer(cls, content: Any, **kwargs: Any) -> Message:
        return cls(role="developer", content=content, **kwargs)

    @classmethod
    def user(cls, content: Any, **kwargs: Any) -> Message:
        return cls(role="user", content=content, **kwargs)

    @classmethod
    def assistant(
        cls,
        content: Any = "",
        tool_calls: Sequence[ToolCall] = (),
        **kwargs: Any,
    ) -> Message:
        return cls(role="assistant", content=content, tool_calls=tuple(tool_calls), **kwargs)

    @classmethod
    def tool_result(
        cls,
        tool_call_id: str,
        content: Any = "",
        *,
        name: str | None = None,
        is_error: bool = False,
        **kwargs: Any,
    ) -> Message:
        metadata = {"is_error": is_error, **kwargs.pop("metadata", {})}
        return cls(role="tool", content=content, tool_call_id=tool_call_id, name=name, metadata=metadata, **kwargs)

    @classmethod
    def from_tool_result(cls, result: ToolResult, **kwargs: Any) -> Message:
        return result.to_message(**kwargs)

    # -- accessors ---------------------------------------------------------
    @property
    def output_text(self) -> str:
        return "".join(part.text if part.kind in {"text", "json"} else "" for part in self.content)

    @property
    def text(self) -> str:
        return self.output_text

    @property
    def content_text(self) -> str:
        return self.output_text

    @property
    def message_id(self) -> str:
        return self.id

    @property
    def is_error(self) -> bool:
        return bool(self.metadata.get("is_error"))

    def sanitized(self) -> Message:
        return replace(
            self,
            content=tuple(part.sanitized() for part in self.content),
            name=None if self.name is None else sanitize_text(self.name),
            metadata=sanitize_metadata(self.metadata),
            tool_calls=tuple(
                replace(
                    call,
                    arguments=_to_plain(call.arguments),
                    raw_arguments=sanitize_text(call.raw_arguments),
                    arguments_error=None if call.arguments_error is None else sanitize_text(call.arguments_error),
                    metadata=sanitize_metadata(call.metadata),
                )
                for call in self.tool_calls
            ),
        )

    def to_openai(self) -> dict[str, Any]:
        return message_to_openai(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "content": [_content_to_dict(part) for part in self.content],
            "timestamp": self.timestamp.isoformat(),
            "metadata": _to_plain(self.metadata),
        }


def _content_to_dict(part: Content) -> dict[str, Any]:
    return {
        "kind": part.kind,
        "text": part.text,
        "uri": part.uri,
        "mime_type": part.mime_type,
        "name": part.name,
        "id": part.id,
        "timestamp": part.timestamp.isoformat(),
        "metadata": _to_plain(part.metadata),
    }


def message_to_openai(message: Message | ToolResult | Mapping[str, Any]) -> dict[str, Any]:
    """Convert one message to an OpenAI-compatible Chat Completions message."""
    if isinstance(message, ToolResult):
        return message.to_openai()
    if isinstance(message, Mapping):
        message = _message_from_mapping(message)
    if message.role == "tool":
        out: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.output_text,
        }
        if message.name:
            out["name"] = message.name
        return out

    content: str | list[dict[str, Any]]
    parts = list(message.content)
    if all(part.kind == "text" for part in parts):
        content = "".join(part.text for part in parts)
    elif not parts:
        content = ""
    else:
        content = [part.to_openai_part() for part in parts]

    out = {"role": message.role, "content": content}
    if message.name:
        out["name"] = message.name
    if message.role == "assistant" and message.tool_calls:
        out["tool_calls"] = [call.to_openai() for call in message.tool_calls]
    return out


def _message_from_mapping(value: Mapping[str, Any]) -> Message:
    role = str(value.get("role") or "user")
    if role not in ROLES:
        raise ConversationError(f"invalid role: {role!r}")
    kwargs: dict[str, Any] = {}
    metadata = value.get("metadata") if isinstance(value.get("metadata"), Mapping) else {}
    content = value.get("content", "")
    if role == "assistant":
        raw_calls = value.get("tool_calls") or []
        calls = [call if isinstance(call, ToolCall) else parse_tool_call(call, index=i) for i, call in enumerate(raw_calls)]
        kwargs["tool_calls"] = calls
    if role == "tool":
        kwargs["tool_call_id"] = value.get("tool_call_id") or value.get("call_id") or value.get("id") or ""
    return Message(
        role=role,  # type: ignore[arg-type]
        content=content,
        id=str(value.get("id") or value.get("message_id") or _new_id("msg")),
        timestamp=_normalize_timestamp(value.get("timestamp") or value.get("created_at")),
        metadata=metadata,
        name=value.get("name"),
        **kwargs,
    )


def _coerce_message(value: Message | ToolResult | Mapping[str, Any]) -> Message:
    if isinstance(value, Message):
        return value
    if isinstance(value, ToolResult):
        return value.to_message()
    if isinstance(value, Mapping):
        return _message_from_mapping(value)
    raise ConversationError(f"expected Message, ToolResult, or mapping; got {type(value).__name__}")


# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------

TokenEstimator: TypeAlias = Callable[[Message], int]


def default_token_estimator(message: Message) -> int:
    """Rough provider-neutral estimate; override with a real tokenizer hook."""
    if not isinstance(message, Message):
        text = sanitize_text(message)
        return max(1, math.ceil(len(text) / 4)) if text else 0
    chunks = [message.output_text, message.name or "", message.role]
    for call in message.tool_calls:
        chunks.extend([call.name, call.arguments_json])
    if message.role == "tool":
        chunks.append(message.tool_call_id or "")
    total_chars = sum(len(chunk) for chunk in chunks)
    call_overhead = len(message.tool_calls) * 8
    return (max(1, math.ceil(total_chars / 4)) if total_chars else 0) + 3 + call_overhead


def estimate_tokens(
    messages: Message | ToolResult | Iterable[Message | ToolResult] | str,
    estimator: TokenEstimator | None = None,
) -> int:
    """Estimate tokens using ``estimator`` or ``default_token_estimator``."""
    hook = estimator or default_token_estimator
    if isinstance(messages, str):
        wrapped = Message.user(messages)
        return int(hook(wrapped))
    if isinstance(messages, (Message, ToolResult)):
        message = messages if isinstance(messages, Message) else messages.to_message()
        return int(hook(message))
    total = 0
    for item in messages:
        message = item if isinstance(item, Message) else item.to_message() if isinstance(item, ToolResult) else _coerce_message(item)
        total += int(hook(message))
    return total


def _scan_conversation(messages: Sequence[Message]) -> tuple[list[str], dict[str, ToolCall], set[str], set[str]]:
    """Return (all_message_ids, pending_calls, seen_call_ids, answered_call_ids)."""
    seen_message_ids: list[str] = []
    pending: dict[str, ToolCall] = {}
    seen_calls: set[str] = set()
    answered: set[str] = set()
    for message in messages:
        seen_message_ids.append(message.id)
        if message.role == "assistant":
            for call in message.tool_calls:
                pending[call.id] = call
                seen_calls.add(call.id)
        elif message.role == "tool":
            call_id = message.tool_call_id or ""
            if call_id in pending:
                pending.pop(call_id)
                answered.add(call_id)
    return seen_message_ids, pending, seen_calls, answered


def pending_tool_calls(messages: Conversation | Iterable[Message | ToolResult | Mapping[str, Any]]) -> list[ToolCall]:
    """Tool calls that still need matching tool results, in call order."""
    if isinstance(messages, Conversation):
        msgs = list(messages.messages)
    else:
        msgs = [_coerce_message(item) for item in messages]
    pending: dict[str, ToolCall] = {}
    for message in msgs:
        if message.role == "assistant":
            for call in message.tool_calls:
                pending[call.id] = call
        elif message.role == "tool":
            pending.pop(message.tool_call_id or "", None)
        elif pending:
            # Invalid conversations may have gaps; report what remains.
            pass
    return list(pending.values())


def find_tool_call(messages: Iterable[Message], call_id: str) -> ToolCall | None:
    for message in messages:
        for call in message.tool_calls:
            if call.id == call_id:
                return call
    return None


def find_tool_result(messages: Iterable[Message], call_id: str) -> Message | None:
    for message in messages:
        if message.role == "tool" and message.tool_call_id == call_id:
            return message
    return None


def validate_conversation(
    messages: Conversation | Iterable[Message | ToolResult | Mapping[str, Any]],
    *,
    allow_pending_tool_calls: bool = False,
    require_complete_tool_calls: bool | None = None,
) -> None:
    """Check ordered-transcript invariants; raise ``ConversationError``.

    Invariants:
    * roles/ids are valid; message ids and tool-call ids are unique;
    * tool-calling assistant messages only carry function tool calls;
    * every ``tool`` message has a matching, previously requested, not-yet
      answered ``tool_call_id``; no orphaned/duplicated results;
    * no message (incl. user/assistant/system) intervenes between a tool call
      and all of its results; results appear after their call;
    * results name the requesting tool when a name is present;
    * pending calls at the end are allowed only when requested;
    * leading system/developer messages precede user/assistant content;
    * final validation requires all tool calls to be answered unless
      ``allow_pending_tool_calls`` is set.
    """
    if require_complete_tool_calls is not None:
        allow_pending_tool_calls = not require_complete_tool_calls
    if isinstance(messages, Conversation):
        msgs = list(messages.messages)
    else:
        msgs = [_coerce_message(item) for item in messages]

    seen_message_ids: set[str] = set()
    seen_call_ids: set[str] = set()
    pending: dict[str, ToolCall] = {}
    non_system_seen = False
    leading_zone = True

    for index, message in enumerate(msgs):
        where = f"message[{index}]"
        if message.role not in ROLES:
            raise ConversationError(f"{where}: invalid role {message.role!r}")
        if not message.id:
            raise ConversationError(f"{where}: missing message id")
        if message.id in seen_message_ids:
            raise ConversationError(f"{where}: duplicate message id {message.id!r}")
        seen_message_ids.add(message.id)

        if message.role in {"system", "developer"}:
            if non_system_seen:
                raise ConversationError(f"{where}: {message.role} messages must precede user/assistant messages")
        elif message.role == "user":
            non_system_seen = True
            leading_zone = False
        elif message.role == "assistant":
            non_system_seen = True
            leading_zone = False
        elif message.role == "tool":
            non_system_seen = True
            leading_zone = False

        if pending and message.role != "tool":
            missing = ", ".join(pending)
            raise ConversationError(
                f"{where}: {message.role} message before answering tool call(s): {missing}"
            )

        if message.role == "assistant":
            call_ids_in_message: set[str] = set()
            for call in message.tool_calls:
                if call.type != "function":
                    raise ConversationError(f"{where}: unsupported tool call type {call.type!r}")
                if not call.id:
                    raise ConversationError(f"{where}: tool call missing id")
                if not call.name:
                    raise ConversationError(f"{where}: tool call {call.id!r} missing name")
                if call.id in call_ids_in_message:
                    raise ConversationError(f"{where}: duplicate tool-call id in message {call.id!r}")
                if call.id in seen_call_ids:
                    raise ConversationError(f"{where}: duplicate tool-call id {call.id!r}")
                call_ids_in_message.add(call.id)
                seen_call_ids.add(call.id)
                pending[call.id] = call
        elif message.role == "tool":
            call_id = message.tool_call_id or ""
            if not call_id:
                raise ConversationError(f"{where}: tool message missing tool_call_id")
            if call_id not in seen_call_ids:
                raise ConversationError(f"{where}: orphaned tool result; no matching tool call {call_id!r}")
            if call_id not in pending:
                raise ConversationError(
                    f"{where}: duplicate or out-of-order tool result for tool_call_id {call_id!r}"
                )
            requested = pending.pop(call_id)
            if message.name and message.name != requested.name:
                raise ConversationError(
                    f"{where}: tool result name {message.name!r} does not match requested name {requested.name!r}"
                )

    if pending and not allow_pending_tool_calls:
        missing = ", ".join(pending)
        raise ConversationError(f"unanswered tool call(s): {missing}")
    _ = leading_zone


def sanitize_conversation(
    messages: Conversation | Iterable[Message | ToolResult | Mapping[str, Any]],
    *,
    unanswered_result: str = "ERROR: tool call did not return a result",
    orphaned_results: Literal["drop", "keep-as-user"] = "drop",
) -> Conversation:
    """Return a valid ordered transcript, repairing recoverable invariants.

    * sanitize text + recursive metadata;
    * drop empty ids by minting ids; drop orphaned/duplicated tool results;
    * insert synthetic error results for dangling tool calls (matching ids);
    * flush pending calls before any intervening message;
    * preserve insertion order otherwise.
    """
    if isinstance(messages, Conversation):
        raw_items: list[Any] = list(messages.messages)
    else:
        raw_items = list(messages)

    out: list[Message] = []
    pending: dict[str, ToolCall] = {}
    seen_message_ids: set[str] = set()
    seen_call_ids: set[str] = set()

    def unique_message_id(candidate: Any) -> str:
        base = sanitize_text(candidate).strip() or _new_id("msg")
        message_id = base
        while message_id in seen_message_ids:
            message_id = _new_id("msg")
        seen_message_ids.add(message_id)
        return message_id

    def flush_pending() -> None:
        for call_id, call in list(pending.items()):
            synthetic = ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=unanswered_result,
                is_error=True,
                metadata={"synthetic": True, "reason": "unanswered_tool_call"},
            )
            out.append(synthetic.to_message(id=unique_message_id(None)))
        pending.clear()

    def sanitize_part(part: Content) -> Content:
        return part.sanitized()

    for raw in raw_items:
        try:
            message = _coerce_message(raw)
        except ConversationError:
            continue

        cleaned_content = tuple(sanitize_part(part) for part in message.content)
        cleaned_metadata = sanitize_metadata(message.metadata)
        common = {
            "id": unique_message_id(message.id),
            "timestamp": message.timestamp,
            "metadata": cleaned_metadata,
            "name": None if message.name is None else sanitize_text(message.name),
        }

        if message.role == "assistant":
            flush_pending()
            cleaned_calls: list[ToolCall] = []
            for call in message.tool_calls:
                call_id = sanitize_text(call.id).strip() or new_tool_call_id()
                if call_id in seen_call_ids or any(existing.id == call_id for existing in cleaned_calls):
                    call_id = new_tool_call_id()
                recovered_call = replace(
                    call,
                    id=call_id,
                    name=sanitize_text(call.name).strip() or call.name or "unknown_tool",
                    raw_arguments=sanitize_text(call.raw_arguments),
                    arguments=_to_plain(call.arguments),
                    arguments_error=None if call.arguments_error is None else sanitize_text(call.arguments_error),
                    metadata=sanitize_metadata(call.metadata),
                )
                seen_call_ids.add(call_id)
                cleaned_calls.append(recovered_call)
                pending[call_id] = recovered_call
            out.append(
                Message(
                    role="assistant",
                    content=cleaned_content,
                    tool_calls=tuple(cleaned_calls),
                    **common,  # type: ignore[arg-type]
                )
            )
        elif message.role == "tool":
            call_id = sanitize_text(message.tool_call_id or "").strip()
            if call_id not in pending:
                if orphaned_results == "keep-as-user":
                    out.append(Message(role="user", content=cleaned_content, **common))  # type: ignore[arg-type]
                continue
            requested = pending.pop(call_id)
            name = common["name"] or requested.name
            if name != requested.name:
                name = requested.name
            out.append(
                Message(
                    role="tool",
                    content=cleaned_content,
                    tool_call_id=call_id,
                    **{**common, "name": name},  # type: ignore[arg-type]
                )
            )
        elif message.role == "system":
            flush_pending()
            out.append(Message(role="system", content=cleaned_content, **common))  # type: ignore[arg-type]
        elif message.role == "developer":
            flush_pending()
            out.append(Message(role="developer", content=cleaned_content, **common))  # type: ignore[arg-type]
        else:
            flush_pending()
            out.append(Message(role="user", content=cleaned_content, **common))  # type: ignore[arg-type]

    flush_pending()

    # System/developer ordering: keep leading instructions first, preserving order.
    leading: list[Message] = []
    rest: list[Message] = []
    for message in out:
        if not rest and message.role in {"system", "developer"}:
            leading.append(message)
        else:
            rest.append(message)
    ordered = [*leading, *rest]

    conversation = Conversation()
    conversation._messages.extend(ordered)
    return conversation


class Conversation:
    """Ordered, append-only-validated transcript of immutable messages."""

    def __init__(
        self,
        messages: Iterable[Message | ToolResult | Mapping[str, Any]] | None = None,
        *,
        validate: bool = True,
        token_estimator: TokenEstimator | None = None,
    ) -> None:
        self._messages: list[Message] = []
        self.token_estimator = token_estimator
        if messages:
            for message in messages:
                self.append(message) if validate else self._messages.append(_coerce_message(message))
            if not validate:
                validate_conversation(self._messages)
            elif validate:
                validate_conversation(self._messages)

    # -- construction ------------------------------------------------------
    @classmethod
    def from_messages(
        cls,
        messages: Conversation | Iterable[Message | ToolResult | Mapping[str, Any]],
        *,
        sanitize: bool = False,
        validate: bool = True,
        token_estimator: TokenEstimator | None = None,
    ) -> Conversation:
        if isinstance(messages, Conversation):
            cloned = cls(validate=False, token_estimator=token_estimator or messages.token_estimator)
            cloned._messages.extend(messages.messages)
            return cloned
        if sanitize:
            return sanitize_conversation(messages)
        return cls(messages, validate=validate, token_estimator=token_estimator)

    def clone(self) -> Conversation:
        cloned = Conversation(validate=False, token_estimator=self.token_estimator)
        cloned._messages.extend(self._messages)
        return cloned

    # -- append ------------------------------------------------------------
    def append(self, message: Message | ToolResult | Mapping[str, Any]) -> Message:
        msg = _coerce_message(message)
        current = self._messages
        if msg.id in {existing.id for existing in current}:
            raise ConversationError(f"duplicate message id {msg.id!r}")

        pending = pending_tool_calls(current)
        pending_ids = [call.id for call in pending]

        if msg.role == "tool":
            call_id = msg.tool_call_id or ""
            if not call_id:
                raise ToolCallIdError("tool message requires tool_call_id")
            matching = next((call for call in pending if call.id == call_id), None)
            if matching is None:
                all_calls = find_tool_call(current, call_id)
                if all_calls is None:
                    raise ToolCallIdError(f"orphaned tool result; no matching tool call {call_id!r}")
                raise ToolCallIdError(f"duplicate or out-of-order tool result for tool_call_id {call_id!r}")
            if msg.name and msg.name != matching.name:
                raise ConversationError(
                    f"tool result name {msg.name!r} does not match requested name {matching.name!r}"
                )
        elif pending_ids:
            raise ConversationError(
                f"cannot append {msg.role} message before answering tool call(s): {', '.join(pending_ids)}"
            )

        if msg.role in {"system", "developer"} and current:
            non_system_seen = any(item.role in {"user", "assistant", "tool"} for item in current)
            if msg.role == "system" and non_system_seen:
                raise ConversationError("system messages must precede user/assistant messages")
            if msg.role == "developer" and non_system_seen:
                raise ConversationError("developer messages must precede user/assistant messages")

        if msg.role == "assistant" and msg.tool_calls:
            existing_call_ids = {
                call.id for item in current if item.role == "assistant" for call in item.tool_calls
            }
            new_call_ids: set[str] = set()
            for call in msg.tool_calls:
                if call.id in existing_call_ids or call.id in new_call_ids:
                    raise ToolCallIdError(f"duplicate tool-call id {call.id!r}")
                if call.type != "function":
                    raise ConversationError(f"unsupported tool call type {call.type!r}")
                new_call_ids.add(call.id)

        self._messages.append(msg)
        return msg

    def append_user(self, content: Any, **kwargs: Any) -> Message:
        return self.append(Message.user(content, **kwargs))

    def append_assistant(self, content: Any = "", tool_calls: Sequence[ToolCall] = (), **kwargs: Any) -> Message:
        return self.append(Message.assistant(content, tool_calls=tool_calls, **kwargs))

    def append_system(self, content: Any, **kwargs: Any) -> Message:
        return self.append(Message.system(content, **kwargs))

    def append_tool_result(self, result: ToolResult | str, **kwargs: Any) -> Message:
        if isinstance(result, str):
            call_id = kwargs.pop("tool_call_id", kwargs.pop("call_id", ""))
            result = ToolResult(tool_call_id=call_id, content=result, **kwargs)
        return self.append(result.to_message())

    def append_tool_call_result(
        self,
        call: ToolCall,
        output: Any,
        *,
        is_error: bool = False,
        metadata: Metadata | None = None,
    ) -> Message:
        return self.append(ToolResult.from_call(call, output, is_error=is_error, metadata=metadata).to_message())

    def prepended(self, message: Message | ToolResult | Mapping[str, Any]) -> Conversation:
        msg = _coerce_message(message)
        rebuilt = Conversation(validate=False, token_estimator=self.token_estimator)
        rebuilt.append(msg)
        for existing in self._messages:
            rebuilt.append(existing)
        return rebuilt

    # -- queries -----------------------------------------------------------
    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    @property
    def transcript(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    @property
    def ordered(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    def ordered_transcript(self) -> list[Message]:
        return list(self._messages)

    def ordered_by_timestamp(self) -> list[Message]:
        return sorted(self._messages, key=lambda message: (message.timestamp, message.id))

    def snapshot(self) -> Conversation:
        return self.clone()

    def __iter__(self) -> Iterator[Message]:
        return iter(self._messages)

    def __len__(self) -> int:
        return len(self._messages)

    def __getitem__(self, index: int | slice) -> Message | list[Message]:
        return self._messages[index]

    def get(self, message_id: str) -> Message | None:
        return next((message for message in self._messages if message.id == message_id), None)

    get_by_id = get

    def query(
        self,
        *,
        role: Role | Sequence[Role] | None = None,
        id: str | None = None,
        message_id: str | None = None,
        name: str | None = None,
        tool_call_id: str | None = None,
        kind: ContentKind | None = None,
        metadata: Mapping[str, Any] | None = None,
        predicate: Callable[[Message], bool] | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        reverse: bool = False,
        limit: int | None = None,
    ) -> list[Message]:
        roles: set[str] | None
        if role is None:
            roles = None
        elif isinstance(role, str):
            roles = {role}
        else:
            roles = set(role)
        wanted_id = id or message_id
        results: list[Message] = []
        for message in self._messages:
            if roles is not None and message.role not in roles:
                continue
            if wanted_id is not None and message.id != wanted_id:
                continue
            if name is not None and message.name != name:
                continue
            if tool_call_id is not None:
                call_match = any(call.id == tool_call_id for call in message.tool_calls)
                result_match = message.role == "tool" and message.tool_call_id == tool_call_id
                if not (call_match or result_match):
                    continue
            if kind is not None and not any(part.kind == kind for part in message.content):
                continue
            if metadata is not None and not _metadata_matches(message.metadata, metadata):
                continue
            if since is not None and message.timestamp < _normalize_timestamp(since):
                continue
            if until is not None and message.timestamp > _normalize_timestamp(until):
                continue
            if predicate is not None and not predicate(message):
                continue
            results.append(message)
        if reverse:
            results.reverse()
        if limit is not None:
            results = results[: max(0, limit)]
        return results

    def by_role(self, role: Role) -> list[Message]:
        return self.query(role=role)

    def system_messages(self) -> list[Message]:
        return self.query(role="system")

    def user_messages(self) -> list[Message]:
        return self.query(role="user")

    def assistant_messages(self) -> list[Message]:
        return self.query(role="assistant")

    def tool_messages(self) -> list[Message]:
        return self.query(role="tool")

    def tool_results(self, tool_call_id: str | None = None) -> list[Message]:
        return self.query(role="tool", tool_call_id=tool_call_id)

    def tool_result_for(self, tool_call_id: str) -> Message | None:
        found = find_tool_result(self._messages, tool_call_id)
        return found

    def tool_calls(self) -> list[ToolCall]:
        return [call for message in self._messages if message.role == "assistant" for call in message.tool_calls]

    def find_tool_call(self, call_id: str) -> ToolCall | None:
        return find_tool_call(self._messages, call_id)

    def pending_tool_calls(self) -> list[ToolCall]:
        return pending_tool_calls(self._messages)

    def last(self, role: Role | None = None) -> Message | None:
        for message in reversed(self._messages):
            if role is None or message.role == role:
                return message
        return None

    @property
    def last_message(self) -> Message | None:
        return self._messages[-1] if self._messages else None

    @property
    def last_assistant(self) -> Message | None:
        return self.last("assistant")

    @property
    def last_user(self) -> Message | None:
        return self.last("user")

    @property
    def last_response(self) -> str:
        message = self.last("assistant")
        return message.output_text if message else ""

    def slice(self, start: int = 0, end: int | None = None) -> Conversation:
        rebuilt = Conversation(validate=False, token_estimator=self.token_estimator)
        rebuilt._messages.extend(self._messages[start:end])
        return rebuilt

    def copy_with_messages(self, messages: Iterable[Message]) -> Conversation:
        rebuilt = Conversation(validate=False, token_estimator=self.token_estimator)
        rebuilt._messages.extend(messages)
        validate_conversation(rebuilt._messages)
        return rebuilt

    # -- invariants / sanitization / tokens --------------------------------
    def validate(self, *, allow_pending_tool_calls: bool = False) -> None:
        validate_conversation(self._messages, allow_pending_tool_calls=allow_pending_tool_calls)

    check_invariants = validate

    def sanitized(self) -> Conversation:
        return sanitize_conversation(self._messages)

    sanitize = sanitized

    def token_estimate(self, estimator: TokenEstimator | None = None) -> int:
        hook = estimator or self.token_estimator
        return estimate_tokens(self._messages, hook)

    estimated_tokens = token_estimate

    # -- OpenAI conversion -------------------------------------------------
    def to_openai_messages(
        self,
        *,
        system_prompt: str | None = None,
        sanitize: bool = False,
    ) -> list[dict[str, Any]]:
        return to_openai_messages(self, system_prompt=system_prompt, sanitize=sanitize)

    def to_openai(self, *, system_prompt: str | None = None, sanitize: bool = False) -> list[dict[str, Any]]:
        return self.to_openai_messages(system_prompt=system_prompt, sanitize=sanitize)


def _metadata_matches(metadata: Mapping[str, Any], wanted: Mapping[str, Any]) -> bool:
    for key, value in wanted.items():
        if key not in metadata or _to_plain(metadata[key]) != _to_plain(value):
            return False
    return True


def _messages_from_input(messages: Conversation | Iterable[Message | ToolResult | Mapping[str, Any]] | None) -> list[Message]:
    if messages is None:
        return []
    if isinstance(messages, Conversation):
        return list(messages.messages)
    return [_coerce_message(item) for item in messages]


def to_openai_messages(
    messages: Conversation | Iterable[Message | ToolResult | Mapping[str, Any]] | None,
    *,
    system_prompt: str | None = None,
    sanitize: bool = False,
    allow_pending_tool_calls: bool = False,
) -> list[dict[str, Any]]:
    """Convert ordered conversation history to Chat Completions messages.

    * inserts ``system_prompt`` first when given;
    * emits assistant ``tool_calls`` (id/type/function{name,arguments}) with
      JSON-string arguments; emits ``tool`` results with matching
      ``tool_call_id``; preserves insertion order;
    * ``sanitize=True`` repairs orphans/dangling calls before conversion;
    * validates conversation invariants.
    """
    source_messages = _messages_from_input(messages)
    if sanitize:
        converted = sanitize_conversation(source_messages).messages
    else:
        converted = tuple(source_messages)
        validate_conversation(converted, allow_pending_tool_calls=allow_pending_tool_calls)

    out: list[dict[str, Any]] = []
    if system_prompt:
        out.append({"role": "system", "content": sanitize_text(system_prompt)})
    for message in converted:
        out.append(message_to_openai(message))
    return out


# ---------------------------------------------------------------------------
# Tool-call argument parsing + recovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class ParsedArguments:
    arguments: Mapping[str, Any] = field(default_factory=dict)
    raw: str = ""
    error: str | None = None
    recovered: bool = False
    recovery: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "arguments", _freeze(_to_plain(self.arguments or {})))
        object.__setattr__(self, "raw", "" if self.raw is None else str(self.raw))

    @property
    def value(self) -> dict[str, Any]:
        value = _to_plain(self.arguments)
        return value if isinstance(value, dict) else {}

    @property
    def invalid(self) -> bool:
        return self.error is not None

    @property
    def ok(self) -> bool:
        return self.error is None


def _json_loads_object(text: str) -> dict[str, Any]:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("arguments JSON is not an object")
    return value


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    match = re.search(r"```(?:json|JSON|js|javascript)?\s*(.*?)```", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def _extract_json_substring(raw: str) -> str | None:
    start = raw.find("{")
    if start == -1:
        return None
    end = raw.rfind("}")
    if end > start:
        return raw[start : end + 1]
    return raw[start:]


def _raw_decode_object(raw: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    start = raw.find("{")
    while start != -1:
        try:
            value, _end = decoder.raw_decode(raw[start:])
        except json.JSONDecodeError:
            start = raw.find("{", start + 1)
            continue
        if isinstance(value, dict):
            return value
        start = raw.find("{", start + 1)
    return None


def _remove_trailing_commas(text: str) -> str:
    return re.sub(r",\s*([}\]])", r"\1", text)


def _repair_truncated_json(text: str) -> str:
    """Best-effort close of an unterminated JSON object/string."""
    s = text.strip()
    start = s.find("{")
    if start > 0:
        s = s[start:]
    in_string = False
    escape = False
    stack: list[str] = []
    last_significant = ""
    for char in s:
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            last_significant = char
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            stack.append("}")
        elif char == "[":
            stack.append("]")
        elif char in "}]":
            if stack and stack[-1] == char:
                stack.pop()
            elif stack and char == "}" and stack[-1] == "]":
                stack.pop()
                stack.pop() if stack and stack[-1] == "}" else None
        if not char.isspace():
            last_significant = char
    if in_string:
        s += '"'
    stripped = s.rstrip()
    if stripped.endswith(","):
        s = stripped[:-1]
        stripped = s.rstrip()
    if stripped.endswith(":"):
        s += " null"
    elif last_significant == ",":
        s = re.sub(r",\s*$", "", s)
    s = _remove_trailing_commas(s)
    while stack:
        closer = stack.pop()
        s = _remove_trailing_commas(s.rstrip())
        if s.rstrip().endswith(","):
            s = s.rstrip()[:-1]
        if s.rstrip().endswith(":"):
            s += " null"
        s += closer
    return s


def _single_quote_object(raw: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    candidate = match.group(0) if match else raw.strip()
    try:
        value = ast.literal_eval(candidate)
    except (SyntaxError, ValueError):
        return None
    if not isinstance(value, dict):
        return None
    # Ensure JSON-serializable content.
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return None
    return value


def parse_tool_arguments(raw_arguments: Any, *, recover: bool = True) -> ParsedArguments:
    """Parse tool-call arguments into a JSON object with recovery.

    Recovery order for a non-empty invalid JSON string:
    markdown fences → raw JSON object scan → JSON substring → trailing commas
    → truncated JSON closing → single-quoted Python-style dict → ``{}``.

    Invalid JSON is *not* raised; ``arguments`` falls back to ``{}`` (or a
    salvaged object), ``raw`` preserves the original text, ``error`` records
    what went wrong, ``recovered`` marks recovery, and ``recovery`` names the
    recovery path.  Valid non-object JSON (e.g. ``[1,2]``) is invalid for
    function arguments and recovered as ``{}``.
    """
    if raw_arguments is None:
        return ParsedArguments(arguments={}, raw="", error="empty arguments", recovered=True, recovery="empty")
    if isinstance(raw_arguments, Mapping):
        args = _to_plain(raw_arguments)
        raw = json.dumps(args, ensure_ascii=False)
        return ParsedArguments(arguments=args, raw=raw)
    if isinstance(raw_arguments, (list, tuple, int, float, bool)):
        raw = json.dumps(raw_arguments, ensure_ascii=False)
        original_raw = raw
    else:
        original_raw = raw_arguments if isinstance(raw_arguments, str) else str(raw_arguments)
        raw = original_raw

    if not raw.strip():
        return ParsedArguments(arguments={}, raw=raw, error="empty arguments", recovered=True, recovery="empty")

    first_error: str
    try:
        return ParsedArguments(arguments=_json_loads_object(raw), raw=raw)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        first_error = str(exc)

    if recover:
        bases: list[str] = []
        stripped = _strip_code_fences(raw)
        if stripped != raw.strip():
            bases.append(stripped)
        extracted = _extract_json_substring(stripped)
        if extracted and extracted not in bases:
            bases.append(extracted)
        bases.append(raw)

        tried: set[str] = {raw}
        recovery_attempts: list[tuple[str, str]] = []
        for base in bases:
            recovery_attempts.append(("fenced_json", base))
            recovery_attempts.append(("json_substring", base))
            recovery_attempts.append(("trailing_comma", _remove_trailing_commas(base)))
            recovery_attempts.append(("truncated_json", _repair_truncated_json(base)))
            recovery_attempts.append(("truncated_json_trailing_comma", _repair_truncated_json(_remove_trailing_commas(base))))

        # Raw-decode scan of the original + stripped forms.
        for recovery_name, base in [("raw_decode", raw), ("raw_decode", stripped)]:
            try:
                found = _raw_decode_object(base)
            except Exception:
                found = None
            if found is not None:
                return ParsedArguments(arguments=found, raw=original_raw, error=None, recovered=True, recovery="raw_decode")
            _ = recovery_name

        for recovery_name, candidate in recovery_attempts:
            if candidate in tried or not candidate.strip():
                continue
            tried.add(candidate)
            try:
                args = _json_loads_object(candidate)
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
            return ParsedArguments(
                arguments=args,
                raw=original_raw,
                error=None,
                recovered=True,
                recovery=recovery_name,
            )

        single_quoted = _single_quote_object(stripped)
        if single_quoted is not None:
            return ParsedArguments(
                arguments=single_quoted,
                raw=original_raw,
                error=None,
                recovered=True,
                recovery="single_quoted",
            )

    return ParsedArguments(
        arguments={},
        raw=original_raw,
        error=f"invalid JSON arguments: {first_error}",
        recovered=recover,
        recovery="empty_object_fallback" if recover else None,
    )


# Alias matching the historical naming in agents.
def parse_arguments(raw_arguments: Any, *, recover: bool = True) -> ParsedArguments:
    return parse_tool_arguments(raw_arguments, recover=recover)


# ---------------------------------------------------------------------------
# Response + tool-call parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class AssistantResponse:
    """Provider-neutral parsed assistant response."""

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    id: str = field(default_factory=lambda: _new_id("response"))
    timestamp: datetime = field(default_factory=_utcnow)
    metadata: Metadata = field(default_factory=dict)
    role: Role = "assistant"
    finish_reason: str | None = None
    deltas: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "content", _extract_text_content(self.content))
        calls = tuple(self.tool_calls or ())
        for call in calls:
            if not isinstance(call, ToolCall):
                raise ConversationError("AssistantResponse.tool_calls must contain ToolCall instances")
        object.__setattr__(self, "tool_calls", calls)
        object.__setattr__(self, "id", str(self.id or _new_id("response")))
        object.__setattr__(self, "timestamp", _normalize_timestamp(self.timestamp))
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))
        if self.role != "assistant":
            raise ConversationError("AssistantResponse.role must be 'assistant'")

    @property
    def final_response(self) -> str:
        return self.content

    @property
    def final(self) -> bool:
        return not self.tool_calls

    @property
    def is_final(self) -> bool:
        return not self.tool_calls

    def to_message(self, **kwargs: Any) -> Message:
        return Message.assistant(
            self.content,
            tool_calls=self.tool_calls,
            metadata={**_to_plain(self.metadata), "response_id": self.id, "finish_reason": self.finish_reason},
            **kwargs,
        )


# Natural alias.
ModelResponse: TypeAlias = AssistantResponse
FinalResponse: TypeAlias = AssistantResponse


def parse_tool_call(
    raw_call: Any,
    *,
    index: int = 0,
    recover_invalid_json: bool = True,
    metadata: Metadata | None = None,
) -> ToolCall:
    """Parse an OpenAI-compatible or provider-neutral tool call.

    Accepts ``{"id","type","function":{"name","arguments"}}`` (Chat
    Completions), flat ``{"id","name","arguments"}``, ``call_id``/``tool_call_id``
    aliases, object attributes, and JSON-string or mapping arguments.  Missing
    ids are recovered with freshly generated ``call_*`` ids; invalid JSON
    arguments recover per :func:`parse_tool_arguments`.
    """
    if isinstance(raw_call, ToolCall):
        return raw_call

    if isinstance(raw_call, Mapping):
        payload: Mapping[str, Any] = raw_call
    else:
        payload = {
            key: getattr(raw_call, key)
            for key in (
                "id",
                "call_id",
                "tool_call_id",
                "name",
                "arguments",
                "raw_arguments",
                "type",
                "metadata",
                "timestamp",
                "function",
            )
            if getattr(raw_call, key, None) is not None
        }

    function = payload.get("function")
    function_payload: Mapping[str, Any] = function if isinstance(function, Mapping) else {}
    if not isinstance(function, Mapping) and function is not None:
        function_payload = {
            key: getattr(function, key)
            for key in ("name", "arguments", "id", "call_id")
            if getattr(function, key, None) is not None
        }

    call_id = (
        payload.get("id")
        or payload.get("call_id")
        or payload.get("tool_call_id")
        or function_payload.get("id")
        or function_payload.get("call_id")
    )
    id_recovered = not call_id
    if not call_id:
        call_id = new_tool_call_id()

    name = payload.get("name") or function_payload.get("name") or payload.get("tool_name")
    if isinstance(name, Mapping):
        name = name.get("name")
    if not name:
        raise ConversationError(f"tool call[{index}] missing function name")
    name = sanitize_text(str(name)).strip()

    raw_arguments = (
        payload.get("arguments")
        if payload.get("arguments") is not None
        else payload.get("raw_arguments")
        if payload.get("raw_arguments") is not None
        else function_payload.get("arguments")
        if function_payload.get("arguments") is not None
        else payload.get("parameters")
        if payload.get("parameters") is not None
        else "{}"
    )
    parsed = parse_tool_arguments(raw_arguments, recover=recover_invalid_json)
    raw_text = parsed.raw

    call_metadata = payload.get("metadata") if isinstance(payload.get("metadata"), Mapping) else {}
    merged_metadata = {**_to_plain(call_metadata), **(metadata or {})}
    if parsed.error or parsed.recovered:
        merged_metadata = {
            **merged_metadata,
            "arguments_error": parsed.error,
            "arguments_recovered": parsed.recovered,
            "arguments_recovery": parsed.recovery,
            "raw_arguments": parsed.raw,
        }
    if id_recovered:
        merged_metadata = {**merged_metadata, "id_recovered": True}

    return ToolCall(
        id=sanitize_text(str(call_id)).strip(),
        name=name,
        arguments=parsed.value,
        raw_arguments=raw_text if isinstance(raw_text, str) else json.dumps(raw_text, ensure_ascii=False),
        arguments_error=parsed.error,
        arguments_recovered=parsed.recovered,
        arguments_recovery=parsed.recovery,
        id_recovered=id_recovered,
        type=str(payload.get("type") or "function"),
        timestamp=_normalize_timestamp(payload.get("timestamp")),
        metadata=merged_metadata,
    )


def parse_tool_calls(
    response_or_message: Any,
    *,
    recover_invalid_json: bool = True,
) -> list[ToolCall]:
    """Parse all tool calls from a response/message (OpenAI-compatible)."""
    message = _response_message_payload(response_or_message)
    raw_calls = message.get("tool_calls") or message.get("calls") or []
    if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes)):
        raise ConversationError("tool_calls must be a sequence")
    calls = [call for call in raw_calls]
    if not calls and message.get("function_call"):
        function_call = message["function_call"]
        calls = [{"function": function_call}]
    return [parse_tool_call(call, index=index, recover_invalid_json=recover_invalid_json) for index, call in enumerate(calls)]


def _response_message_payload(response: Any) -> dict[str, Any]:
    """Extract a mutable message-shaped dict from OpenAI-style responses."""
    if isinstance(response, AssistantResponse):
        return {
            "content": response.content,
            "tool_calls": [call.to_openai() for call in response.tool_calls],
            "role": response.role,
            "id": response.id,
            "metadata": _to_plain(response.metadata),
            "finish_reason": response.finish_reason,
        }
    if isinstance(response, Message):
        return {
            "content": response.output_text,
            "tool_calls": [call.to_openai() for call in response.tool_calls],
            "role": response.role,
            "id": response.id,
            "name": response.name,
            "metadata": _to_plain(response.metadata),
        }
    if isinstance(response, str):
        return {"content": response, "tool_calls": []}
    if isinstance(response, Mapping):
        payload = dict(response)
    else:
        payload = {
            key: getattr(response, key)
            for key in ("id", "content", "tool_calls", "role", "name", "metadata", "finish_reason", "choices", "message", "delta")
            if getattr(response, key, None) is not None
        }

    if "choices" in payload:
        choices = payload.get("choices") or []
        if not choices:
            return {"content": "", "tool_calls": [], "id": payload.get("id", "")}
        first = choices[0]
        if isinstance(first, Mapping):
            choice = first
        else:
            choice = {
                key: getattr(first, key)
                for key in ("message", "delta", "finish_reason", "index")
                if getattr(first, key, None) is not None
            }
        message = choice.get("message") or choice.get("delta") or {}
        if not isinstance(message, Mapping):
            message = {
                key: getattr(message, key)
                for key in ("content", "tool_calls", "role", "name", "id")
                if getattr(message, key, None) is not None
            }
        merged = dict(message)
        if payload.get("id") and "id" not in merged:
            merged["id"] = payload["id"]
        if choice.get("finish_reason") and "finish_reason" not in merged:
            merged["finish_reason"] = choice["finish_reason"]
        return merged
    if "message" in payload:
        message = payload["message"]
        if not isinstance(message, Mapping):
            message = {
                key: getattr(message, key)
                for key in ("content", "tool_calls", "role", "name", "id")
                if getattr(message, key, None) is not None
            }
        return dict(message)
    return payload


def parse_response(response: Any, *, recover_invalid_json: bool = True) -> AssistantResponse:
    """Parse a final response and tool calls from OpenAI-compatible output."""
    if isinstance(response, AssistantResponse):
        return response
    message = _response_message_payload(response)
    response_id = message.get("id") or _new_id("response")
    metadata = message.get("metadata") if isinstance(message.get("metadata"), Mapping) else {}
    finish_reason = message.get("finish_reason")
    return AssistantResponse(
        content=_extract_text_content(message.get("content")),
        tool_calls=tuple(parse_tool_calls(message, recover_invalid_json=recover_invalid_json)),
        id=str(response_id),
        metadata=_to_plain(metadata),
        finish_reason=str(finish_reason) if finish_reason else None,
    )


def parse_final_response(response: Any) -> str:
    """Return only the final assistant text of a response."""
    if isinstance(response, str):
        return response
    return parse_response(response).content


def parse_tool_calls_from_text(raw: str) -> list[ToolCall]:
    """Recover tool calls from a JSON string containing calls (invalid-safe)."""
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        recovered = _raw_decode_object(raw)
        value = recovered
    if isinstance(value, Mapping):
        value = value.get("tool_calls") or value.get("calls") or [value]
    if not isinstance(value, list):
        return []
    return [parse_tool_call(call, index=i) for i, call in enumerate(value)]


# ---------------------------------------------------------------------------
# Protocol events
# ---------------------------------------------------------------------------


class TurnMilestone(Enum):
    """Canonical milestones a turn passes through, in pipeline order."""

    TURN_STARTED = "turn_started"
    STATUS = "status"
    WARNING = "warning"
    ASSISTANT_DELTA = "assistant_delta"
    ASSISTANT_FINAL = "assistant_final"
    TOOL_REQUESTED = "tool_requested"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_RESOLVED = "approval_resolved"
    TOOL_STARTED = "tool_started"
    TOOL_OUTPUT = "tool_output"
    TOOL_COMPLETED = "tool_completed"
    TURN_COMPLETED = "turn_completed"
    TURN_FAILED = "turn_failed"

    @property
    def order(self) -> int:
        return MILESTONE_ORDER[self]

    @property
    def rank(self) -> int:
        return MILESTONE_ORDER[self]


MILESTONE_ORDER: dict[TurnMilestone, int] = {
    TurnMilestone.TURN_STARTED: 0,
    TurnMilestone.STATUS: 5,
    TurnMilestone.WARNING: 5,
    TurnMilestone.ASSISTANT_DELTA: 10,
    TurnMilestone.ASSISTANT_FINAL: 20,
    TurnMilestone.TOOL_REQUESTED: 30,
    TurnMilestone.APPROVAL_REQUESTED: 40,
    TurnMilestone.APPROVAL_RESOLVED: 50,
    TurnMilestone.TOOL_STARTED: 60,
    TurnMilestone.TOOL_OUTPUT: 70,
    TurnMilestone.TOOL_COMPLETED: 80,
    TurnMilestone.TURN_COMPLETED: 100,
    TurnMilestone.TURN_FAILED: 100,
}

# Canonical pipeline skeleton (repeating assistant→tool cycles elided).
MILESTONE_PIPELINE: tuple[TurnMilestone, ...] = (
    TurnMilestone.TURN_STARTED,
    TurnMilestone.ASSISTANT_DELTA,
    TurnMilestone.ASSISTANT_FINAL,
    TurnMilestone.TOOL_REQUESTED,
    TurnMilestone.APPROVAL_REQUESTED,
    TurnMilestone.APPROVAL_RESOLVED,
    TurnMilestone.TOOL_STARTED,
    TurnMilestone.TOOL_OUTPUT,
    TurnMilestone.TOOL_COMPLETED,
    TurnMilestone.ASSISTANT_FINAL,
    TurnMilestone.TURN_COMPLETED,
)

MILESTONE_ALIASES = MILESTONE_ORDER


def milestone_order(milestone: TurnMilestone | str) -> int:
    if isinstance(milestone, str):
        milestone = TurnMilestone(milestone)
    return MILESTONE_ORDER[milestone]


@dataclass(frozen=True, kw_only=True, slots=True)
class MilestoneRecord:
    milestone: TurnMilestone
    timestamp: datetime = field(default_factory=_utcnow)
    call_id: str | None = None
    approval_id: str | None = None
    name: str | None = None
    seq: int = 0
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _normalize_timestamp(self.timestamp))
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))

    @property
    def kind(self) -> TurnMilestone:
        return self.milestone

    @property
    def order(self) -> int:
        return MILESTONE_ORDER[self.milestone]

    @property
    def tool_call_id(self) -> str | None:
        return self.call_id


def _milestone_record(
    value: TurnMilestone | MilestoneRecord | str,
    *,
    seq: int = 0,
    timestamp: datetime | None = None,
    call_id: str | None = None,
    approval_id: str | None = None,
    name: str | None = None,
    metadata: Metadata | None = None,
) -> MilestoneRecord:
    if isinstance(value, MilestoneRecord):
        return value
    if isinstance(value, str):
        value = TurnMilestone(value)
    return MilestoneRecord(
        milestone=value,
        timestamp=timestamp or _utcnow(),
        call_id=call_id,
        approval_id=approval_id,
        name=name,
        seq=seq,
        metadata=metadata or {},
    )


def ordered_milestones(
    milestones: Iterable[TurnMilestone | MilestoneRecord | str],
    *,
    stable: bool = True,
) -> list[MilestoneRecord]:
    """Stable sort by canonical order, timestamp, insertion order."""
    _ = stable
    records = [_milestone_record(item, seq=index) for index, item in enumerate(milestones)]
    return sorted(
        records,
        key=lambda record: (
            MILESTONE_ORDER[record.milestone],
            record.timestamp,
            record.seq,
        ),
    )


def sort_milestones(milestones: Iterable[TurnMilestone | MilestoneRecord | str]) -> list[MilestoneRecord]:
    return ordered_milestones(milestones)


def validate_milestones(
    milestones: Iterable[TurnMilestone | MilestoneRecord | str],
    *,
    require_terminal: bool = True,
) -> None:
    """Validate realistic milestone streams; raise ``ConversationError``.

    Global checks: starts with ``turn_started``; ends with ``turn_completed``
    or ``turn_failed`` (unless disabled); per-call checks: ``tool_requested``
    precedes approvals/start/output/completed; approvals match approval ids;
    ``tool_output`` follows ``tool_started``; ``tool_completed`` follows
    ``tool_requested`` and is not duplicated; approval-gated calls need a
    resolved approval; completed calls receive no later per-call events.
    ``status``/``warning`` may appear anywhere.
    """
    records = [
        _milestone_record(item, seq=index) if not isinstance(item, MilestoneRecord) else replace(item, seq=index)
        for index, item in enumerate(milestones)
    ]
    meaningful = [record for record in records if record.milestone not in {TurnMilestone.STATUS, TurnMilestone.WARNING}]
    if not meaningful:
        raise ConversationError("no milestones recorded")
    if meaningful[0].milestone != TurnMilestone.TURN_STARTED:
        raise ConversationError("first milestone must be turn_started")
    terminal = {TurnMilestone.TURN_COMPLETED, TurnMilestone.TURN_FAILED}
    if require_terminal:
        if meaningful[-1].milestone not in terminal:
            raise ConversationError("last milestone must be turn_completed or turn_failed")
    for record in records:
        if record.milestone in terminal:
            break
    # No per-call event may follow a terminal milestone (status/warning exempt).
    seen_terminal = False
    for record in records:
        if seen_terminal and record.milestone not in {TurnMilestone.STATUS, TurnMilestone.WARNING}:
            raise ConversationError(f"milestone {record.milestone.value} after terminal milestone")
        if record.milestone in terminal:
            seen_terminal = True

    @dataclass
    class CallTrace:
        requested: bool = False
        approval_requested: bool = False
        approval_resolved: bool = False
        approval_approved: bool | None = None
        approval_ids: set[str] = field(default_factory=set)
        started: bool = False
        output: bool = False
        completed: bool = False

    calls: dict[str, CallTrace] = {}

    def trace(call_id: str | None, milestone_name: str) -> CallTrace:
        if not call_id:
            raise ConversationError(f"{milestone_name}: missing call_id")
        return calls.setdefault(call_id, CallTrace())

    pending_approvals: dict[str, str] = {}  # approval_id -> call_id
    for record in records:
        milestone = record.milestone
        if milestone in {TurnMilestone.STATUS, TurnMilestone.WARNING}:
            continue
        if milestone in terminal or milestone == TurnMilestone.TURN_STARTED:
            continue
        if milestone == TurnMilestone.ASSISTANT_DELTA or milestone == TurnMilestone.ASSISTANT_FINAL:
            continue

        if milestone == TurnMilestone.TOOL_REQUESTED:
            call = trace(record.call_id, milestone.value)
            if call.requested:
                raise ConversationError(f"tool_requested duplicated for call {record.call_id!r}")
            call.requested = True
            continue

        call = trace(record.call_id, milestone.value)
        if not call.requested:
            raise ConversationError(f"{milestone.value}: no prior tool_requested for call {record.call_id!r}")
        if call.completed:
            raise ConversationError(f"{milestone.value}: call {record.call_id!r} already completed")

        if milestone == TurnMilestone.APPROVAL_REQUESTED:
            if call.approval_requested:
                raise ConversationError(f"approval_requested duplicated for call {record.call_id!r}")
            call.approval_requested = True
            approval_id = record.approval_id or record.call_id
            if approval_id:
                pending_approvals[approval_id] = record.call_id or ""
                call.approval_ids.add(approval_id)
        elif milestone == TurnMilestone.APPROVAL_RESOLVED:
            if not call.approval_requested:
                raise ConversationError(f"approval_resolved without approval_requested for call {record.call_id!r}")
            approval_id = record.approval_id or record.call_id
            if approval_id and approval_id in pending_approvals:
                pending_approvals.pop(approval_id)
            if call.approval_resolved:
                raise ConversationError(f"approval_resolved duplicated for call {record.call_id!r}")
            call.approval_resolved = True
            approved = record.metadata.get("approved")
            if approved is None:
                approved = record.metadata.get("approval_approved")
            call.approval_approved = bool(approved) if approved is not None else True
        elif milestone == TurnMilestone.TOOL_STARTED:
            if call.approval_requested and not call.approval_resolved:
                raise ConversationError(f"tool_started before approval_resolved for call {record.call_id!r}")
            if call.approval_resolved and call.approval_approved is False:
                raise ConversationError(f"tool_started after denied approval for call {record.call_id!r}")
            if call.started:
                raise ConversationError(f"tool_started duplicated for call {record.call_id!r}")
            call.started = True
        elif milestone == TurnMilestone.TOOL_OUTPUT:
            if not call.started:
                raise ConversationError(f"tool_output before tool_started for call {record.call_id!r}")
            call.output = True
        elif milestone == TurnMilestone.TOOL_COMPLETED:
            denied = call.approval_resolved and call.approval_approved is False
            if not call.started and not denied:
                raise ConversationError(f"tool_completed before tool_started for call {record.call_id!r}")
            if call.approval_requested and not call.approval_resolved:
                raise ConversationError(f"tool_completed before approval_resolved for call {record.call_id!r}")
            call.completed = True

    unfinished = [call_id for call_id, call in calls.items() if call.requested and not call.completed]
    if require_terminal and unfinished:
        raise ConversationError(f"tool call(s) missing tool_completed: {', '.join(unfinished)}")


def check_milestone_order(milestones: Iterable[TurnMilestone | MilestoneRecord | str]) -> bool:
    try:
        validate_milestones(milestones)
    except ConversationError:
        return False
    return True


@dataclass(frozen=True, kw_only=True, slots=True)
class ProtocolEvent:
    """Base class for immutable provider-neutral protocol events."""

    id: str = field(default_factory=lambda: _new_id("event"))
    timestamp: datetime = field(default_factory=_utcnow)
    turn_id: str = ""
    metadata: Metadata = field(default_factory=dict)

    TYPE: ClassVar[str] = "protocol_event"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.STATUS

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", str(self.id or _new_id("event")))
        object.__setattr__(self, "timestamp", _normalize_timestamp(self.timestamp))
        object.__setattr__(self, "turn_id", str(self.turn_id or ""))
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))

    @property
    def event_type(self) -> str:
        return self.TYPE

    @property
    def type(self) -> str:
        return self.TYPE

    @property
    def kind(self) -> str:
        return self.TYPE

    @property
    def milestone(self) -> TurnMilestone:
        return self.MILESTONE


Event = ProtocolEvent


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnStarted(ProtocolEvent):
    TYPE: ClassVar[str] = "turn_started"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.TURN_STARTED
    prompt: str = ""
    history_length: int = 0
    max_steps: int = 1
    max_retries: int = 0
    tools: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        ProtocolEvent.__post_init__(self)
        object.__setattr__(self, "tools", tuple(_to_plain(tool) for tool in self.tools or ()))


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnCompleted(ProtocolEvent):
    TYPE: ClassVar[str] = "turn_completed"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.TURN_COMPLETED
    final_response: str = ""
    steps: int = 0
    retries: int = 0
    tool_calls: int = 0
    new_messages: int = 0
    response: str = ""

    def __post_init__(self) -> None:
        ProtocolEvent.__post_init__(self)
        if not self.final_response and self.response:
            object.__setattr__(self, "final_response", self.response)


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnFailed(ProtocolEvent):
    TYPE: ClassVar[str] = "turn_failed"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.TURN_FAILED
    error: str = ""
    error_type: str = "Error"
    steps: int = 0
    retries: int = 0
    tool_calls: int = 0
    reason: str = ""

    def __post_init__(self) -> None:
        ProtocolEvent.__post_init__(self)
        if not self.reason and self.error:
            object.__setattr__(self, "reason", self.error)


@dataclass(frozen=True, kw_only=True, slots=True)
class AssistantDelta(ProtocolEvent):
    TYPE: ClassVar[str] = "assistant_delta"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.ASSISTANT_DELTA
    delta: str = ""
    content: str = ""
    index: int = 0
    message_id: str = ""

    def __post_init__(self) -> None:
        ProtocolEvent.__post_init__(self)
        if not self.content and self.delta:
            object.__setattr__(self, "content", self.delta)


@dataclass(frozen=True, kw_only=True, slots=True)
class AssistantFinal(ProtocolEvent):
    TYPE: ClassVar[str] = "assistant_final"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.ASSISTANT_FINAL
    content: str = ""
    message_id: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    final: bool = True
    final_response: str = ""

    def __post_init__(self) -> None:
        ProtocolEvent.__post_init__(self)
        calls = tuple(self.tool_calls or ())
        object.__setattr__(self, "tool_calls", calls)
        if not self.final_response:
            object.__setattr__(self, "final_response", self.content)
        object.__setattr__(self, "final", not calls if self.final else self.final)


@dataclass(frozen=True, kw_only=True, slots=True)
class ToolRequested(ProtocolEvent):
    TYPE: ClassVar[str] = "tool_requested"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.TOOL_REQUESTED
    call_id: str = ""
    name: str = ""
    arguments: Mapping[str, Any] = field(default_factory=dict)
    tool_call: ToolCall | None = None

    def __post_init__(self) -> None:
        ProtocolEvent.__post_init__(self)
        if self.tool_call is not None:
            if not self.call_id:
                object.__setattr__(self, "call_id", self.tool_call.id)
            if not self.name:
                object.__setattr__(self, "name", self.tool_call.name)
            if not self.arguments:
                object.__setattr__(self, "arguments", _to_plain(self.tool_call.arguments))
        object.__setattr__(self, "arguments", _freeze(_to_plain(self.arguments or {})))
        if not self.call_id:
            raise ToolCallIdError("ToolRequested requires call_id")

    @property
    def tool_call_id(self) -> str:
        return self.call_id


@dataclass(frozen=True, kw_only=True, slots=True)
class ToolStarted(ProtocolEvent):
    TYPE: ClassVar[str] = "tool_started"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.TOOL_STARTED
    call_id: str = ""
    name: str = ""
    arguments: Mapping[str, Any] = field(default_factory=dict)
    tool_call: ToolCall | None = None

    def __post_init__(self) -> None:
        ProtocolEvent.__post_init__(self)
        if self.tool_call is not None:
            if not self.call_id:
                object.__setattr__(self, "call_id", self.tool_call.id)
            if not self.name:
                object.__setattr__(self, "name", self.tool_call.name)
            if not self.arguments:
                object.__setattr__(self, "arguments", _to_plain(self.tool_call.arguments))
        object.__setattr__(self, "arguments", _freeze(_to_plain(self.arguments or {})))
        if not self.call_id:
            raise ToolCallIdError("ToolStarted requires call_id")

    @property
    def tool_call_id(self) -> str:
        return self.call_id


@dataclass(frozen=True, kw_only=True, slots=True)
class ToolOutput(ProtocolEvent):
    TYPE: ClassVar[str] = "tool_output"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.TOOL_OUTPUT
    call_id: str = ""
    name: str = ""
    output: str = ""
    chunk: str = ""
    is_error: bool = False
    stream: str = "stdout"
    sequence: int = 0

    def __post_init__(self) -> None:
        ProtocolEvent.__post_init__(self)
        if not self.output and self.chunk:
            object.__setattr__(self, "output", self.chunk)
        if not self.chunk and self.output:
            object.__setattr__(self, "chunk", self.output)
        if not self.call_id:
            raise ToolCallIdError("ToolOutput requires call_id")

    @property
    def tool_call_id(self) -> str:
        return self.call_id


@dataclass(frozen=True, kw_only=True, slots=True)
class ToolCompleted(ProtocolEvent):
    TYPE: ClassVar[str] = "tool_completed"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.TOOL_COMPLETED
    call_id: str = ""
    name: str = ""
    result: ToolResult | None = None
    output: str = ""
    is_error: bool = False
    duration_seconds: float | None = None

    def __post_init__(self) -> None:
        ProtocolEvent.__post_init__(self)
        if self.result is not None:
            if not self.call_id:
                object.__setattr__(self, "call_id", self.result.tool_call_id)
            if not self.name:
                object.__setattr__(self, "name", self.result.name or "")
            if not self.output:
                object.__setattr__(self, "output", self.result.output_text)
            object.__setattr__(self, "is_error", self.result.is_error or self.is_error)
        if not self.call_id:
            raise ToolCallIdError("ToolCompleted requires call_id")

    @property
    def tool_call_id(self) -> str:
        return self.call_id


@dataclass(frozen=True, kw_only=True, slots=True)
class ApprovalRequested(ProtocolEvent):
    TYPE: ClassVar[str] = "approval_requested"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.APPROVAL_REQUESTED
    approval_id: str = ""
    call_id: str = ""
    name: str = ""
    arguments: Mapping[str, Any] = field(default_factory=dict)
    tool_call: ToolCall | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        ProtocolEvent.__post_init__(self)
        if self.tool_call is not None:
            if not self.call_id:
                object.__setattr__(self, "call_id", self.tool_call.id)
            if not self.name:
                object.__setattr__(self, "name", self.tool_call.name)
            if not self.arguments:
                object.__setattr__(self, "arguments", _to_plain(self.tool_call.arguments))
        object.__setattr__(self, "arguments", _freeze(_to_plain(self.arguments or {})))
        if not self.approval_id:
            object.__setattr__(self, "approval_id", _new_id("approval"))
        if not self.call_id:
            raise ToolCallIdError("ApprovalRequested requires call_id")

    @property
    def tool_call_id(self) -> str:
        return self.call_id


@dataclass(frozen=True, kw_only=True, slots=True)
class ApprovalResolved(ProtocolEvent):
    TYPE: ClassVar[str] = "approval_resolved"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.APPROVAL_RESOLVED
    approval_id: str = ""
    call_id: str = ""
    name: str = ""
    approved: bool = False
    decision: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        ProtocolEvent.__post_init__(self)
        if not self.decision:
            object.__setattr__(self, "decision", "approved" if self.approved else "denied")
        if not self.approval_id:
            object.__setattr__(self, "approval_id", _new_id("approval"))
        if not self.call_id:
            raise ToolCallIdError("ApprovalResolved requires call_id")

    @property
    def tool_call_id(self) -> str:
        return self.call_id


@dataclass(frozen=True, kw_only=True, slots=True)
class Status(ProtocolEvent):
    TYPE: ClassVar[str] = "status"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.STATUS
    message: str = ""
    status: str = "status"
    level: str = "info"

    @property
    def text(self) -> str:
        return self.message


@dataclass(frozen=True, kw_only=True, slots=True)
class Warning(ProtocolEvent):
    TYPE: ClassVar[str] = "warning"
    MILESTONE: ClassVar[TurnMilestone] = TurnMilestone.WARNING
    message: str = ""
    code: str = "warning"
    level: str = "warning"

    @property
    def text(self) -> str:
        return self.message


# ``*Event`` aliases for callers that prefer explicit names.
TurnStartedEvent = TurnStarted
TurnCompletedEvent = TurnCompleted
TurnFailedEvent = TurnFailed
AssistantDeltaEvent = AssistantDelta
AssistantFinalEvent = AssistantFinal
ToolRequestedEvent = ToolRequested
ToolStartedEvent = ToolStarted
ToolOutputEvent = ToolOutput
ToolCompletedEvent = ToolCompleted
ApprovalRequestedEvent = ApprovalRequested
ApprovalResolvedEvent = ApprovalResolved
StatusEvent = Status
WarningEvent = Warning

EVENT_MILESTONE: dict[str, TurnMilestone] = {
    cls.TYPE: cls.MILESTONE
    for cls in (
        TurnStarted,
        TurnCompleted,
        TurnFailed,
        AssistantDelta,
        AssistantFinal,
        ToolRequested,
        ToolStarted,
        ToolOutput,
        ToolCompleted,
        ApprovalRequested,
        ApprovalResolved,
        Status,
        Warning,
    )
}


def event_to_milestone(event: ProtocolEvent) -> TurnMilestone:
    return EVENT_MILESTONE.get(event.event_type, event.MILESTONE)


# ---------------------------------------------------------------------------
# TurnState
# ---------------------------------------------------------------------------

TurnStatus = Literal["created", "running", "completed", "failed"]


@dataclass
class TurnState:
    """Mutable per-turn accounting: milestones, ids, retries, max-steps."""

    turn_id: str = field(default_factory=new_turn_id)
    max_steps: int = 20
    max_retries: int = 0
    steps: int = 0
    retries: int = 0
    tool_calls: int = 0
    completed_tool_calls: int = 0
    failed_tool_calls: int = 0
    status: TurnStatus = "created"
    milestones: list[MilestoneRecord] = field(default_factory=list)
    events: list[ProtocolEvent] = field(default_factory=list)
    requested_tool_call_ids: list[str] = field(default_factory=list)
    started_tool_call_ids: list[str] = field(default_factory=list)
    completed_tool_call_ids: list[str] = field(default_factory=list)
    failed_tool_call_ids: list[str] = field(default_factory=list)
    pending_tool_calls: dict[str, ToolCall] = field(default_factory=dict)
    approvals_requested: dict[str, str] = field(default_factory=dict)  # approval_id -> call_id
    approvals_resolved: dict[str, bool] = field(default_factory=dict)
    created_at: datetime = field(default_factory=_utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.max_steps = max(1, int(self.max_steps))
        self.max_retries = max(0, int(self.max_retries))
        if self.steps < 0:
            raise ValueError("steps must not be negative")
        if self.retries < 0:
            raise ValueError("retries must not be negative")

    # -- capacity ----------------------------------------------------------
    @property
    def steps_remaining(self) -> int:
        return max(0, self.max_steps - self.steps)

    @property
    def retries_remaining(self) -> int:
        return max(0, self.max_retries - self.retries)

    @property
    def retries_left(self) -> int:
        return self.retries_remaining

    @property
    def can_run_step(self) -> bool:
        return self.steps < self.max_steps

    @property
    def can_run_more_steps(self) -> bool:
        return self.can_run_step

    @property
    def can_retry(self) -> bool:
        return self.retries < self.max_retries

    @property
    def retry_allowed(self) -> bool:
        return self.can_retry

    @property
    def max_steps_reached(self) -> bool:
        return not self.can_run_step

    @property
    def max_steps_exceeded(self) -> bool:
        return self.steps >= self.max_steps

    @property
    def retries_exhausted(self) -> bool:
        return not self.can_retry

    @property
    def pending_tool_call_ids(self) -> list[str]:
        return list(self.pending_tool_calls)

    @property
    def unanswered_tool_call_ids(self) -> list[str]:
        return self.pending_tool_call_ids

    @property
    def requested_tool_calls(self) -> list[str]:
        return list(self.requested_tool_call_ids)

    @property
    def tool_call_ids(self) -> list[str]:
        return list(self.requested_tool_call_ids)

    @property
    def seen_tool_call_ids(self) -> set[str]:
        return set(self.requested_tool_call_ids)

    @property
    def total_tool_calls(self) -> int:
        return self.tool_calls

    # -- steps / retries ---------------------------------------------------
    def begin(self) -> None:
        self.status = "running"

    def record_step(self, *, count: int = 1) -> int:
        """Account one model request/step, refusing to exceed ``max_steps``."""
        if count < 0:
            raise ValueError("count must not be negative")
        if self.steps + count > self.max_steps:
            raise ConversationError(
                f"max-steps accounting: cannot record {count} step(s); "
                f"steps={self.steps} max_steps={self.max_steps}"
            )
        self.steps += count
        return self.steps

    def start_step(self) -> int:
        return self.record_step()

    def record_retry(self, error: BaseException | str | None = None) -> int:
        """Account one retry; refuses when ``retries >= max_retries``."""
        if not self.can_retry:
            raise ConversationError(
                f"retry accounting: retries={self.retries} max_retries={self.max_retries}"
            )
        self.retries += 1
        if error is not None:
            self.metadata["last_retry_error"] = str(error)
        return self.retries

    def reset_retry(self) -> None:
        self.retries = 0

    def record_tool_call(self, call: ToolCall | str) -> str:
        return self.register_tool_call(call)

    def register_tool_call(self, call: ToolCall | str, name: str = "tool") -> str:
        """Register a unique tool-call id; reject duplicates."""
        if isinstance(call, ToolCall):
            call_id = call.id
            call_name = call.name
        else:
            call_id = call
            call_name = name
        call_id = sanitize_text(call_id).strip()
        if not call_id:
            raise ToolCallIdError("tool-call id must not be empty")
        if call_id in self.requested_tool_call_ids:
            raise ToolCallIdError(f"duplicate tool-call id {call_id!r}")
        self.requested_tool_call_ids.append(call_id)
        self.tool_calls += 1
        if isinstance(call, ToolCall):
            self.pending_tool_calls[call_id] = call
        else:
            self.pending_tool_calls[call_id] = ToolCall(id=call_id, name=call_name, arguments={})
        return call_id

    def ensure_unique_tool_call_id(self, proposed: str | None = None, prefix: str = "call") -> str:
        """Return ``proposed`` when unused, otherwise a fresh unique id."""
        base = sanitize_text(proposed or "").strip() or new_tool_call_id(prefix)
        if base not in self.requested_tool_call_ids:
            return base
        while True:
            candidate = new_tool_call_id(prefix)
            if candidate not in self.requested_tool_call_ids:
                return candidate

    def start_tool_call(self, call_id: str) -> None:
        if call_id not in self.pending_tool_calls:
            if call_id in self.completed_tool_call_ids:
                raise ToolCallIdError(f"tool call {call_id!r} already completed")
            raise ToolCallIdError(f"cannot start unknown tool call {call_id!r}")
        if call_id in self.started_tool_call_ids:
            raise ToolCallIdError(f"tool call {call_id!r} already started")
        self.started_tool_call_ids.append(call_id)

    def complete_tool_call(self, call_id: str, *, is_error: bool = False) -> None:
        if call_id not in self.requested_tool_call_ids:
            raise ToolCallIdError(f"cannot complete unknown tool call {call_id!r}")
        if call_id in self.completed_tool_call_ids:
            raise ToolCallIdError(f"tool call {call_id!r} already completed")
        self.pending_tool_calls.pop(call_id, None)
        self.completed_tool_calls += 1
        self.completed_tool_call_ids.append(call_id)
        if is_error:
            self.failed_tool_calls += 1
            self.failed_tool_call_ids.append(call_id)

    def complete(self, final_response: str = "") -> None:
        self.status = "completed"
        self.metadata["final_response"] = final_response

    def fail(self, error: BaseException | str, *, error_type: str | None = None) -> None:
        self.status = "failed"
        self.metadata["error"] = str(error)
        if error_type:
            self.metadata["error_type"] = error_type

    # -- milestones --------------------------------------------------------
    def record_milestone(
        self,
        milestone: TurnMilestone | str,
        *,
        call_id: str | None = None,
        approval_id: str | None = None,
        name: str | None = None,
        metadata: Metadata | None = None,
        timestamp: datetime | None = None,
    ) -> MilestoneRecord:
        if isinstance(milestone, str):
            milestone = TurnMilestone(milestone)
        record = MilestoneRecord(
            milestone=milestone,
            timestamp=timestamp or _utcnow(),
            call_id=call_id,
            approval_id=approval_id,
            name=name,
            seq=len(self.milestones),
            metadata=metadata or {},
        )
        self.milestones.append(record)
        return record

    def record_event(self, event: ProtocolEvent) -> MilestoneRecord:
        self.events.append(event)
        call_id = getattr(event, "call_id", None) or (
            event.tool_call.id if getattr(event, "tool_call", None) is not None else None
        )
        approval_id = getattr(event, "approval_id", None)
        name = getattr(event, "name", None)
        event_metadata = _to_plain(event.metadata)
        if isinstance(event, ApprovalResolved):
            event_metadata = {
                **event_metadata,
                "approved": event.approved,
                "approval_approved": event.approved,
                "decision": event.decision,
            }
        elif isinstance(event, ToolCompleted):
            event_metadata = {**event_metadata, "is_error": event.is_error}
        return self.record_milestone(
            event_to_milestone(event),
            call_id=call_id,
            approval_id=approval_id,
            name=name,
            timestamp=event.timestamp,
            metadata=event_metadata,
        )

    def ordered_milestones(self) -> list[MilestoneRecord]:
        return ordered_milestones(self.milestones)

    def check_milestone_order(self) -> None:
        validate_milestones(self.milestones)

    def validate_milestones(self) -> None:
        validate_milestones(self.milestones)


# ---------------------------------------------------------------------------
# Tool + approval plumbing
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class ToolSpec:
    name: str
    description: str = ""
    parameters: Mapping[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    requires_approval: bool = False
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ConversationError("tool name must not be empty")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "parameters", _freeze(_to_plain(self.parameters or {})))
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))

    @classmethod
    def from_openai(cls, schema: Mapping[str, Any]) -> ToolSpec:
        fn = schema.get("function") if isinstance(schema.get("function"), Mapping) else schema
        assert isinstance(fn, Mapping)
        return cls(
            name=str(fn.get("name") or schema.get("name") or ""),
            description=str(fn.get("description") or schema.get("description") or ""),
            parameters=fn.get("parameters") or fn.get("input_schema") or {"type": "object", "properties": {}},
            requires_approval=bool(
                schema.get("requires_approval")
                or schema.get("approval_required")
                or fn.get("requires_approval")
                or fn.get("approval_required")
            ),
            metadata=schema.get("metadata") if isinstance(schema.get("metadata"), Mapping) else {},
        )

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": _to_plain(self.parameters) or {"type": "object", "properties": {}},
            },
        }


def _tool_name(tool: Any) -> str:
    if isinstance(tool, ToolSpec):
        return tool.name
    if isinstance(tool, Mapping):
        fn = tool.get("function") if isinstance(tool.get("function"), Mapping) else {}
        return str(tool.get("name") or fn.get("name") or "")
    return str(getattr(tool, "name", "") or "")


def tool_to_openai(tool: Any) -> dict[str, Any]:
    """Convert provider-neutral/OpenAI tool schemas to Chat Completions form."""
    if isinstance(tool, ToolSpec):
        return tool.to_openai()
    if isinstance(tool, Mapping):
        if tool.get("type") == "function" and isinstance(tool.get("function"), Mapping):
            fn = dict(tool["function"])
            fn.setdefault("name", tool.get("name") or fn.get("name") or "")
            fn.setdefault("description", tool.get("description") or "")
            fn.setdefault("parameters", fn.get("input_schema") or {"type": "object", "properties": {}})
            fn.pop("requires_approval", None)
            fn.pop("approval_required", None)
            return {"type": "function", "function": fn}
        fn = {
            "name": tool.get("name") or "",
            "description": tool.get("description") or "",
            "parameters": tool.get("parameters")
            or tool.get("input_schema")
            or {"type": "object", "properties": {}},
        }
        return {"type": "function", "function": fn}
    if isinstance(tool, str):
        return {"type": "function", "function": {"name": tool, "description": "", "parameters": {"type": "object", "properties": {}}}}
    return ToolSpec.from_openai(
        {
            "name": getattr(tool, "name", ""),
            "description": getattr(tool, "description", ""),
            "parameters": getattr(tool, "parameters", {"type": "object", "properties": {}}),
        }
    ).to_openai()


def _flag_from_mapping(value: Any, *names: str) -> bool:
    if not isinstance(value, Mapping):
        return False
    return any(bool(value.get(name)) for name in names)


def tool_requires_approval(tool_or_name: Any, tools: Sequence[Any] = (), call: ToolCall | None = None) -> bool:
    """Check whether ``call`` requires approval according to tool schemas."""
    name = _tool_name(tool_or_name) or (call.name if call else "")
    selected: Any = tool_or_name
    if isinstance(tool_or_name, str):
        selected = None
        for candidate in tools:
            if _tool_name(candidate) == name:
                selected = candidate
                break
    flag_names = ("requires_approval", "approval_required", "x_requires_approval", "requires-approval")
    if isinstance(selected, ToolSpec) and selected.requires_approval:
        return True
    if isinstance(selected, Mapping):
        if _flag_from_mapping(selected, *flag_names):
            return True
        if _flag_from_mapping(selected.get("function"), *flag_names):
            return True
        if _flag_from_mapping(selected.get("metadata"), *flag_names):
            return True
    elif selected is not None:
        if any(bool(getattr(selected, flag, False)) for flag in flag_names):
            return True
    if call is not None and _flag_from_mapping(call.metadata, *flag_names):
        return True
    return False


@dataclass(frozen=True, kw_only=True, slots=True)
class ApprovalResolution:
    approved: bool
    decision: str = ""
    reason: str = ""
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))
        if not self.decision:
            object.__setattr__(self, "decision", "approved" if self.approved else "denied")

    @property
    def allowed(self) -> bool:
        return self.approved

    @property
    def denied(self) -> bool:
        return not self.approved


Approver: TypeAlias = Callable[[ToolCall], bool] | Callable[[str, Mapping[str, Any]], bool] | Callable[[ToolCall], ApprovalResolution]


def _positional_arity(fn: Callable[..., Any]) -> int | None:
    try:
        params = list(signature(fn).parameters.values())
    except (TypeError, ValueError):
        return None
    count = 0
    for param in params:
        if param.kind == Parameter.VAR_POSITIONAL:
            return 99
        if param.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD):
            count += 1
    return count


def _accepts_at_least(fn: Callable[..., Any], count: int) -> bool:
    arity = _positional_arity(fn)
    return arity is None or arity >= count


def _prefer_name_args(fn: Callable[..., Any]) -> bool:
    """Whether to invoke ``fn`` as ``fn(tool_name, arguments)`` vs ``fn(call)``."""
    try:
        params = list(signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    positional = [p for p in params if p.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)]
    if any(p.kind == Parameter.VAR_POSITIONAL for p in params):
        return True
    if len(positional) < 2:
        return False
    required = [p for p in positional if p.default is Parameter.empty]
    if len(required) >= 2:
        return True
    first_name = positional[0].name.lower()
    second_name = positional[1].name.lower()
    return first_name in {"name", "tool_name", "command"} or second_name in {"args", "arguments", "params", "parameters"}


def _approval_resolution(value: Any) -> ApprovalResolution:
    if isinstance(value, ApprovalResolution):
        return value
    if value is None:
        return ApprovalResolution(approved=False, decision="denied", reason="no approver")
    if isinstance(value, bool):
        return ApprovalResolution(approved=value)
    if isinstance(value, Mapping):
        approved = bool(
            value.get("approved", value.get("approve", value.get("allowed", value.get("allow", value.get("ok", False)))))
        )
        return ApprovalResolution(
            approved=approved,
            decision=str(value.get("decision") or ("approved" if approved else "denied")),
            reason=str(value.get("reason") or value.get("message") or ""),
            metadata=value.get("metadata") if isinstance(value.get("metadata"), Mapping) else {},
        )
    if isinstance(value, str):
        approved = value.strip().lower() in {"approved", "approve", "allow", "allowed", "yes", "ok", "true", "accept", "accepted"}
        return ApprovalResolution(approved=approved, decision=value, reason="" if approved else value)
    if hasattr(value, "approved"):
        return ApprovalResolution(
            approved=bool(getattr(value, "approved")),
            decision=str(getattr(value, "decision", "") or ("approved" if getattr(value, "approved") else "denied")),
            reason=str(getattr(value, "reason", "") or ""),
        )
    return ApprovalResolution(approved=bool(value))


def invoke_approver(
    approver: Any,
    call: ToolCall,
    *,
    approval_id: str | None = None,
    reason: str = "",
) -> ApprovalResolution:
    if approver is None:
        return ApprovalResolution(approved=False, decision="denied", reason="no approver")
    try:
        if callable(approver):
            if _prefer_name_args(approver):
                verdict = approver(call.name, call.arguments_dict)
            elif _accepts_at_least(approver, 1):
                verdict = approver(call)
            else:
                verdict = approver()
        elif hasattr(approver, "approve"):
            verdict = approver.approve(call)
        elif hasattr(approver, "check"):
            verdict = approver.check(call.name, call.arguments_dict)
        elif hasattr(approver, "request_approval"):
            verdict = approver.request_approval(call)
        else:
            verdict = False
    except Exception as exc:
        return ApprovalResolution(approved=False, decision="error", reason=f"approver error: {exc}")
    return _approval_resolution(verdict)


# ---------------------------------------------------------------------------
# Tool executor plumbing
# ---------------------------------------------------------------------------

ToolExecutor: TypeAlias = Callable[[ToolCall], ToolResult | str | Mapping[str, Any] | Any]


def invoke_tool_executor(tool_executor: Any, call: ToolCall, **context: Any) -> Any:
    if tool_executor is None:
        raise ConversationError("no tool_executor provided")
    if callable(tool_executor):
        if _prefer_name_args(tool_executor):
            return tool_executor(call.name, call.arguments_dict)
        if _accepts_at_least(tool_executor, 1):
            return tool_executor(call)
        return tool_executor()
    for attr in ("execute", "run", "call", "invoke", "execute_tool"):
        method = getattr(tool_executor, attr, None)
        if callable(method):
            if _prefer_name_args(method):
                return method(call.name, call.arguments_dict)
            return method(call)
    raise ConversationError(f"tool executor has no callable execute/run/call/invoke: {tool_executor!r}")


def coerce_tool_result(raw: Any, call: ToolCall) -> ToolResult:
    """Convert executor output into a ``ToolResult`` matched to ``call.id``."""
    if isinstance(raw, ToolResult):
        result = raw
        if result.tool_call_id != call.id:
            result = replace(result, tool_call_id=call.id)
        if result.name is None:
            result = replace(result, name=call.name)
        return result
    if isinstance(raw, Content):
        return ToolResult(tool_call_id=call.id, name=call.name, content=(raw,))
    if isinstance(raw, str):
        return ToolResult(tool_call_id=call.id, name=call.name, content=raw)
    if isinstance(raw, Mapping):
        content = raw.get("content", raw.get("output", raw.get("result", raw.get("text", ""))))
        if content is None:
            content = ""
        return ToolResult(
            tool_call_id=call.id,
            name=str(raw.get("name") or call.name),
            content=content,
            is_error=bool(raw.get("is_error", raw.get("error", False))),
            metadata=raw.get("metadata") if isinstance(raw.get("metadata"), Mapping) else {},
        )
    if raw is None:
        return ToolResult(tool_call_id=call.id, name=call.name, content="")
    return ToolResult(tool_call_id=call.id, name=call.name, content=sanitize_text(raw))


# ---------------------------------------------------------------------------
# Model client plumbing
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, slots=True)
class ModelRequest:
    """Provider-neutral model request; messages are OpenAI-compatible dicts."""

    messages: tuple[Mapping[str, Any], ...] = ()
    tools: tuple[Mapping[str, Any], ...] = ()
    system_prompt: str | None = None
    turn_id: str = ""
    step: int = 0
    attempt: int = 0
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "messages", tuple(dict(message) for message in self.messages))
        object.__setattr__(self, "tools", tuple(dict(tool) for tool in self.tools))
        object.__setattr__(self, "metadata", _copy_metadata(self.metadata))

    @property
    def openai_messages(self) -> list[dict[str, Any]]:
        return [dict(message) for message in self.messages]

    def to_openai_kwargs(self, *, model: str | None = None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"messages": self.openai_messages}
        if self.tools:
            kwargs["tools"] = [dict(tool) for tool in self.tools]
        if model:
            kwargs["model"] = model
        return kwargs


class ModelClient(Protocol):
    """Minimal injected model client."""

    def complete(self, request: ModelRequest) -> Any: ...  # pragma: no cover


def invoke_model_client(model_client: Any, request: ModelRequest) -> Any:
    if model_client is None:
        raise ConversationError("no model_client provided")
    if callable(model_client):
        arity = _positional_arity(model_client)
        if arity == 1:
            return model_client(request)
        return model_client(request)
    if hasattr(model_client, "complete"):
        return model_client.complete(request)
    if hasattr(model_client, "create"):
        return model_client.create(**request.to_openai_kwargs())
    if hasattr(model_client, "chat"):
        completions = model_client.chat.completions
        kwargs = request.to_openai_kwargs(model=request.metadata.get("model"))
        return completions.create(**kwargs)
    if hasattr(model_client, "generate"):
        return model_client.generate(request)
    raise ConversationError(f"model client has no callable complete/create/chat/generate: {model_client!r}")


# ---------------------------------------------------------------------------
# run_turn
# ---------------------------------------------------------------------------

EventSink: TypeAlias = Callable[[ProtocolEvent], None]


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnResult:
    status: Literal["completed", "failed"]
    response: str
    history: Conversation
    events: tuple[ProtocolEvent, ...] = ()
    state: TurnState = field(default_factory=TurnState)
    error: str = ""
    error_type: str = ""
    new_messages: tuple[Message, ...] = ()

    @property
    def final_response(self) -> str:
        return self.response

    @property
    def output(self) -> str:
        return self.response

    @property
    def messages(self) -> tuple[Message, ...]:
        return self.history.messages

    @property
    def milestones(self) -> list[MilestoneRecord]:
        return list(self.state.milestones)

    @property
    def steps(self) -> int:
        return self.state.steps

    @property
    def retries(self) -> int:
        return self.state.retries

    @property
    def tool_calls(self) -> int:
        return self.state.tool_calls

    @property
    def ok(self) -> bool:
        return self.status == "completed"

    @property
    def failed(self) -> bool:
        return self.status == "failed"


def _default_retryable(exc: BaseException) -> bool:
    if isinstance(exc, RetryableError):
        return True
    name = type(exc).__name__.lower()
    return any(token in name for token in ("retryable", "ratelimit", "rate_limit", "timeout", "temporar"))


def run_turn(
    *,
    model_client: Any,
    tool_executor: Any = None,
    approver: Any = None,
    history: Conversation | Iterable[Message | ToolResult | Mapping[str, Any]] | None = None,
    tools: Sequence[Any] = (),
    system_prompt: str | None = None,
    max_steps: int = 20,
    max_retries: int = 0,
    retryable: Callable[[BaseException], bool] | None = None,
    sanitize: bool = True,
    emit: EventSink | None = None,
    on_event: EventSink | None = None,
    turn_id: str | None = None,
    metadata: Metadata | None = None,
    token_estimator: TokenEstimator | None = None,
    approval_policy: Literal["declared", "all", "none"] = "declared",
    approval_required_tools: Sequence[str] = (),
    raise_on_failure: bool = False,
) -> TurnResult:
    """Run one provider-neutral agent turn.

    Flow: conversation → (request → response → tools → next request)* →
    final → history.  Model client, tool executor, approver are injected;
    ``history`` is not mutated.  Emits protocol events + milestones.

    * ``max_steps`` bounds model requests (tool-call steps included);
      ``max_steps`` must be ≥ 1.  On exhaustion with pending tool calls, a
      final conversation remains valid because requested calls were answered;
      the turn returns ``status="failed"`` with ``error_type="MaxStepsExceeded"``.
    * ``max_retries`` bounds retryable model-client failures per turn; retries
      are counted separately from steps.  Retryable errors are those for which
      ``retryable(exc)`` is true; default accepts ``RetryableError``.
    * tools are OpenAI-compatible function schemas or ``ToolSpec`` objects.
    * approval is requested for calls whose tool schema marks
      ``requires_approval`` / ``approval_required`` (or call metadata), for
      names in ``approval_required_tools``, or for every call when
      ``approval_policy="all"``; ``"none"`` disables approval.
      Denied calls are not executed; a matching ``is_error`` tool result is
      appended.  No approver means declared-required tools are denied.
    """
    turn_id = turn_id or new_turn_id()
    max_steps = max(1, int(max_steps))
    max_retries = max(0, int(max_retries))
    state = TurnState(turn_id=turn_id, max_steps=max_steps, max_retries=max_retries, metadata=dict(metadata or {}))
    state.begin()

    sinks = [sink for sink in (emit, on_event) if sink is not None]

    def emit_event(event: ProtocolEvent) -> None:
        state.record_event(event)
        for sink in sinks:
            sink(event)

    # Build conversation (defensive copy; incoming history is never mutated).
    if isinstance(history, Conversation):
        incoming_messages = list(history.messages)
        token_hook = token_estimator or history.token_estimator
    else:
        incoming_messages = [_coerce_message(item) for item in (history or [])]
        token_hook = token_estimator
    if sanitize:
        working = sanitize_conversation(incoming_messages)
    else:
        working = Conversation(incoming_messages, validate=True)
    if token_estimator is not None:
        working.token_estimator = token_estimator
    elif token_hook is not None:
        working.token_estimator = token_hook

    original_messages = list(working.messages)
    original_ids = {message.id for message in original_messages}
    _ = token_hook

    if system_prompt:
        system_text = sanitize_text(system_prompt)
        if not (original_messages and original_messages[0].role in {"system", "developer"}):
            # Prepend, reusing Conversation invariants.
            working = working.prepended(Message.system(system_text, metadata={"source": "system_prompt"}))
        elif original_messages[0].role == "system":
            # An explicitly provided system_prompt takes precedence.
            rest = Conversation(validate=False)
            rest._messages.extend(original_messages[1:])
            working = rest.prepended(Message.system(system_text, metadata={"source": "system_prompt"}))
            # Re-validate the rest after removing the leading system.
            validate_conversation(working._messages)
    working.token_estimator = token_hook

    tools_openai = [tool_to_openai(tool) for tool in tools]
    tool_specs = list(tools)
    tool_names_requiring_approval = set(approval_required_tools)

    emit_event(
        TurnStarted(
            turn_id=turn_id,
            metadata=_copy_metadata(metadata or {}),
            history_length=len(original_messages),
            max_steps=max_steps,
            max_retries=max_retries,
            tools=tuple(tools_openai),
        )
    )
    emit_event(Status(turn_id=turn_id, message="turn started", status="started"))

    steps = 0
    retries = 0
    new_messages_start = len(working.messages)

    def failed(error: BaseException | str, error_type: str | None = None) -> TurnResult:
        message = sanitize_text(error if isinstance(error, str) else str(error))
        type_name = error_type or (type(error).__name__ if isinstance(error, BaseException) else "TurnFailed")
        state.fail(message, error_type=type_name)
        emit_event(
            TurnFailed(
                turn_id=turn_id,
                error=message,
                error_type=type_name,
                steps=state.steps,
                retries=state.retries,
                tool_calls=state.tool_calls,
                metadata={"history_length": len(working.messages)},
            )
        )
        result = TurnResult(
            status="failed",
            response="",
            history=working.clone(),
            events=tuple(state.events),
            state=state,
            error=message,
            error_type=type_name,
            new_messages=tuple(working.messages[new_messages_start:]),
        )
        if raise_on_failure:
            raise TurnFailedError(message) from (error if isinstance(error, BaseException) else None)
        return result

    while state.steps < max_steps:
        request = ModelRequest(
            messages=tuple(
                dict(message)
                for message in to_openai_messages(
                    working.messages,
                    sanitize=sanitize,
                )
            ),
            tools=tuple(tools_openai),
            turn_id=turn_id,
            step=state.steps,
            attempt=state.retries,
            metadata={"retry_count": retries, "max_steps": max_steps, **(metadata or {})},
        )

        emit_event(Status(turn_id=turn_id, message=f"model request (step {state.steps + 1}/{max_steps})", status="waiting_model"))

        retryable_check = retryable or _default_retryable
        while True:
            try:
                raw_response = invoke_model_client(model_client, request)
                break
            except Exception as exc:
                if state.retries < max_retries and retryable_check(exc):
                    state.record_retry(exc)
                    retries = state.retries
                    retry_metadata = {"step": state.steps, "retries": state.retries, "max_retries": max_retries}
                    emit_event(
                        Warning(
                            turn_id=turn_id,
                            message=f"model request failed; retrying ({state.retries}/{max_retries}): {exc}",
                            code="model_retry",
                            metadata=retry_metadata,
                        )
                    )
                    emit_event(
                        Status(
                            turn_id=turn_id,
                            message=f"retrying model request ({state.retries}/{max_retries})",
                            status="retrying",
                            metadata=retry_metadata,
                        )
                    )
                    # Rebuild request attempt counter.
                    request = replace(request, attempt=state.retries)
                    continue
                return failed(exc, type(exc).__name__)

        state.record_step()
        steps = state.steps
        response = parse_response(raw_response, recover_invalid_json=True)

        # Recover invalid JSON arguments was already applied in parsing; warn.
        for call in response.tool_calls:
            if call.arguments_recovered and call.arguments_error:
                emit_event(
                    Warning(
                        turn_id=turn_id,
                        message=f"recovered invalid JSON arguments for tool call {call.id} ({call.name}): {call.arguments_error}",
                        code="invalid_json_arguments_recovered",
                        metadata={"call_id": call.id, "raw_arguments": call.raw_arguments, "recovery": call.arguments_recovery},
                    )
                )
            elif call.arguments_recovered:
                emit_event(
                    Warning(
                        turn_id=turn_id,
                        message=f"recovered tool-call arguments for {call.id} ({call.name})",
                        code="arguments_recovered",
                        metadata={"call_id": call.id, "recovery": call.arguments_recovery},
                    )
                )

        # Ensure unique tool-call ids within batch + conversation, preserving order.
        known_call_ids = {call.id for call in working.tool_calls()}
        seen_this_batch: set[str] = set()
        repaired_calls: list[ToolCall] = []
        for call in response.tool_calls:
            call_id = call.id
            if call_id in known_call_ids or call_id in seen_this_batch:
                replacement = call_id
                while replacement in known_call_ids or replacement in seen_this_batch:
                    replacement = new_tool_call_id()
                emit_event(
                    Warning(
                        turn_id=turn_id,
                        message=f"duplicate tool-call id {call_id!r}; recovered as {replacement!r}",
                        code="duplicate_tool_call_id",
                        metadata={"original_call_id": call_id, "recovered_call_id": replacement},
                    )
                )
                call = replace(call, id=call_id and replacement or replacement, id_value=replacement)
                call_id = replacement
            seen_this_batch.add(call_id)
            known_call_ids.add(call_id)
            repaired_calls.append(call)
        response_calls = tuple(repaired_calls)
        if response_calls != response.tool_calls:
            response = replace(response, tool_calls=response_calls)

        # Assistant message: preserve content + all tool_calls in order.
        assistant_message = response.to_message()
        working.append(assistant_message)

        for delta_index, delta in enumerate(response.deltas):
            emit_event(
                AssistantDelta(
                    turn_id=turn_id,
                    delta=delta,
                    content=delta,
                    index=delta_index,
                    message_id=assistant_message.id,
                )
            )

        emit_event(
            AssistantFinal(
                turn_id=turn_id,
                content=response.content,
                message_id=assistant_message.id,
                tool_calls=response_calls,
                final=not response_calls,
                final_response=response.content if not response_calls else "",
                metadata=_to_plain(response.metadata),
            )
        )

        if not response_calls:
            final_response = response.content
            state.complete(final_response)
            emit_event(
                TurnCompleted(
                    turn_id=turn_id,
                    final_response=final_response,
                    steps=state.steps,
                    retries=state.retries,
                    tool_calls=state.tool_calls,
                    new_messages=len(working.messages) - new_messages_start,
                    metadata={"history_length": len(working.messages)},
                )
            )
            return TurnResult(
                status="completed",
                response=final_response,
                history=working.clone(),
                events=tuple(state.events),
                state=state,
                new_messages=tuple(working.messages[new_messages_start:]),
            )

        # Execute every requested tool; output/error becomes matching tool result.
        for call in response_calls:
            state.register_tool_call(call)

            emit_event(
                ToolRequested(
                    turn_id=turn_id,
                    call_id=call.id,
                    name=call.name,
                    arguments=call.arguments_dict,
                    tool_call=call,
                    metadata=_to_plain(call.metadata),
                )
            )

            requires_approval = False
            if approval_policy != "none":
                requires_approval = tool_requires_approval(call.name, tool_specs, call=call)
                if call.name in tool_names_requiring_approval:
                    requires_approval = True
                if approval_policy == "all":
                    requires_approval = True
                # Find matching spec; check explicit flags on the call too.
                for spec in tool_specs:
                    if _tool_name(spec) != call.name:
                        continue
                    requires_approval = requires_approval or tool_requires_approval(spec, call=call)

            approved = True
            if requires_approval:
                approval_id = _new_id("approval")
                emit_event(
                    ApprovalRequested(
                        turn_id=turn_id,
                        approval_id=approval_id,
                        call_id=call.id,
                        name=call.name,
                        arguments=call.arguments_dict,
                        tool_call=call,
                        reason="tool requires approval",
                    )
                )
                resolution = invoke_approver(approver, call, approval_id=approval_id, reason="tool requires approval")
                approved = resolution.approved
                state.approvals_requested[approval_id] = call.id
                state.approvals_resolved[approval_id] = approved
                emit_event(
                    ApprovalResolved(
                        turn_id=turn_id,
                        approval_id=approval_id,
                        call_id=call.id,
                        name=call.name,
                        approved=approved,
                        decision=resolution.decision,
                        reason=resolution.reason,
                        metadata=_to_plain(resolution.metadata),
                    )
                )

            if not approved:
                denied_result = ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    content=f"ERROR: permission denied for {call.name}",
                    is_error=True,
                    metadata={"approval_denied": True, "reason": resolution.reason if requires_approval else ""},
                )
                working.append(denied_result.to_message())
                state.complete_tool_call(call.id, is_error=True)
                emit_event(
                    ToolCompleted(
                        turn_id=turn_id,
                        call_id=call.id,
                        name=call.name,
                        result=denied_result,
                        output=denied_result.output_text,
                        is_error=True,
                        metadata={"approval_denied": True},
                    )
                )
                continue

            emit_event(
                ToolStarted(
                    turn_id=turn_id,
                    call_id=call.id,
                    name=call.name,
                    arguments=call.arguments_dict,
                    tool_call=call,
                )
            )
            state.start_tool_call(call.id)

            try:
                raw_tool_result = invoke_tool_executor(tool_executor, call, turn_id=turn_id, step=state.steps)
                result = coerce_tool_result(raw_tool_result, call)
            except Exception as exc:
                result = ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    content=f"ERROR: {exc}",
                    is_error=True,
                    metadata={"exception_type": type(exc).__name__},
                )

            if result.name is None:
                result = replace(result, name=call.name)
            working.append(result.to_message())
            state.complete_tool_call(call.id, is_error=result.is_error)

            emit_event(
                ToolOutput(
                    turn_id=turn_id,
                    call_id=call.id,
                    name=call.name,
                    output=result.output_text,
                    chunk=result.output_text,
                    is_error=result.is_error,
                )
            )
            emit_event(
                ToolCompleted(
                    turn_id=turn_id,
                    call_id=call.id,
                    name=call.name,
                    result=result,
                    output=result.output_text,
                    is_error=result.is_error,
                    metadata=_to_plain(result.metadata),
                )
            )

    return failed(
        f"Reached maximum tool steps ({max_steps}) before a final answer.",
        "MaxStepsExceeded",
    )


__all__ = [
    "ApprovalRequested",
    "ApprovalRequestedEvent",
    "ApprovalResolution",
    "ApprovalResolved",
    "ApprovalResolvedEvent",
    "Approver",
    "AssistantDelta",
    "AssistantDeltaEvent",
    "AssistantFinal",
    "AssistantFinalEvent",
    "AssistantResponse",
    "Conversation",
    "ConversationError",
    "Content",
    "Event",
    "EventSink",
    "FinalResponse",
    "MILESTONE_ALIASES",
    "MILESTONE_ORDER",
    "MILESTONE_PIPELINE",
    "Metadata",
    "Message",
    "MilestoneRecord",
    "ModelClient",
    "ModelRequest",
    "ModelResponse",
    "ParsedArguments",
    "ProtocolEvent",
    "RetryableError",
    "Role",
    "Status",
    "StatusEvent",
    "ToolCall",
    "ToolCallIdError",
    "ToolCompleted",
    "ToolCompletedEvent",
    "ToolExecutor",
    "ToolOutput",
    "ToolOutputEvent",
    "ToolRequested",
    "ToolRequestedEvent",
    "ToolResult",
    "ToolSpec",
    "ToolStarted",
    "ToolStartedEvent",
    "TurnCompleted",
    "TurnCompletedEvent",
    "TurnFailed",
    "TurnFailedError",
    "TurnFailedEvent",
    "TurnMilestone",
    "TurnResult",
    "TurnStarted",
    "TurnStartedEvent",
    "TurnState",
    "Warning",
    "WarningEvent",
    "check_milestone_order",
    "coerce_tool_result",
    "default_token_estimator",
    "estimate_tokens",
    "find_tool_call",
    "find_tool_result",
    "invoke_approver",
    "invoke_model_client",
    "invoke_tool_executor",
    "milestone_order",
    "new_id",
    "new_message_id",
    "new_tool_call_id",
    "new_turn_id",
    "ordered_milestones",
    "parse_arguments",
    "parse_final_response",
    "parse_response",
    "parse_tool_arguments",
    "parse_tool_call",
    "parse_tool_calls",
    "parse_tool_calls_from_text",
    "pending_tool_calls",
    "run_turn",
    "sanitize_conversation",
    "sanitize_metadata",
    "sanitize_text",
    "sort_milestones",
    "to_openai_messages",
    "tool_requires_approval",
    "tool_to_openai",
    "validate_conversation",
    "validate_milestones",
]
