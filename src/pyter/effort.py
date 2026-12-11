"""Reusable reasoning-effort, model-selection, and slash-command helpers.

This module is intentionally provider-neutral and side-effect free.  It does not
call a model provider, verify provider capabilities, or guarantee that a server
honors a forwarded option.

OpenAI-compatible Chat Completions requests can receive ``reasoning_effort``
only when the caller explicitly says support was confirmed.  Forwarding a field
is not proof that a particular provider or model implements it.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shlex
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Iterable, Mapping

REASONING_EFFORT_FIELD = "reasoning_effort"
REASONING_EFFORT_PARAM = REASONING_EFFORT_FIELD
DEFAULT_EFFORT = "medium"
DEFAULT_MODEL = "gpt-4o-mini"

PROVIDER_PASSTHROUGH_NOTE = (
    "OpenAI-compatible `reasoning_effort` is passed through only when support is "
    "explicitly confirmed; this does not verify or claim that the provider honors it."
)
PROVIDER_HONESTY_NOTE = PROVIDER_PASSTHROUGH_NOTE
NO_PROVIDER_HONORS_CLAIM = PROVIDER_PASSTHROUGH_NOTE


def _norm_word(value: str) -> str:
    """Normalize user spelling without changing the canonical wire value."""
    value = value.strip().lower()
    value = re.sub(r"[\s_]+", "-", value)
    return value


class EffortLevel(str, Enum):
    """Reasoning effort levels used by the CLI/runtime.

    Canonical values are stable strings for requests, display, and persistence.
    The set includes both commonly supported levels and newer/extended levels;
    callers must only forward them to providers known to accept them.
    """

    NONE = "none"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"
    ULTRA = "ultra"

    @property
    def wire_value(self) -> str:
        return self.value

    @property
    def serialized_value(self) -> str:
        return self.value

    @property
    def persistence_value(self) -> str:
        return self.value

    @property
    def label(self) -> str:
        return EFFORT_LABELS[self]

    @property
    def display(self) -> str:
        return self.label

    @property
    def description(self) -> str:
        return EFFORT_DESCRIPTIONS[self]

    @property
    def aliases(self) -> tuple[str, ...]:
        canonical = self.value
        return tuple(
            alias
            for alias, target in EFFORT_ALIASES.items()
            if target is self and alias != canonical
        )

    def serialize(self) -> str:
        return serialize_effort(self)

    @classmethod
    def deserialize(cls, value: Any) -> EffortLevel:
        return deserialize_effort(value)

    def to_json(self) -> str:
        return effort_to_json(self)

    @classmethod
    def from_json(cls, value: str) -> EffortLevel:
        return effort_from_json(value)

    def __str__(self) -> str:
        return self.value


EFFORT_LEVELS: tuple[EffortLevel, ...] = tuple(EffortLevel)
EFFORT_VALUES: tuple[str, ...] = tuple(level.value for level in EffortLevel)
EFFORT_CHOICES: tuple[str, ...] = EFFORT_VALUES
EFFORT_DISPLAY: Mapping[EffortLevel, str]

EFFORT_LABELS: Mapping[EffortLevel, str] = {
    EffortLevel.NONE: "No reasoning",
    EffortLevel.MINIMAL: "Minimal",
    EffortLevel.LOW: "Low",
    EffortLevel.MEDIUM: "Medium",
    EffortLevel.HIGH: "High",
    EffortLevel.XHIGH: "Extra high",
    EffortLevel.MAX: "Maximum",
    EffortLevel.ULTRA: "Ultra",
}
EFFORT_DISPLAY = EFFORT_LABELS

EFFORT_DESCRIPTIONS: Mapping[EffortLevel, str] = {
    EffortLevel.NONE: "Do not request extra reasoning when the provider supports it.",
    EffortLevel.MINIMAL: "Smallest supported reasoning effort.",
    EffortLevel.LOW: "Faster responses with lighter reasoning.",
    EffortLevel.MEDIUM: "Balanced reasoning effort.",
    EffortLevel.HIGH: "More thorough reasoning.",
    EffortLevel.XHIGH: "Extended reasoning when supported.",
    EffortLevel.MAX: "Maximum reasoning when supported.",
    EffortLevel.ULTRA: "Highest advertised reasoning tier when supported.",
}


def _build_aliases() -> dict[str, EffortLevel]:
    aliases: dict[str, EffortLevel] = {}
    for level in EffortLevel:
        aliases[_norm_word(level.value)] = level
    extras: dict[str, EffortLevel] = {
        # None
        "off": EffortLevel.NONE,
        "no": EffortLevel.NONE,
        "disabled": EffortLevel.NONE,
        "disable": EffortLevel.NONE,
        "no-reasoning": EffortLevel.NONE,
        "no-reason": EffortLevel.NONE,
        "without-reasoning": EffortLevel.NONE,
        "zero": EffortLevel.NONE,
        # Minimal
        "min": EffortLevel.MINIMAL,
        "mini": EffortLevel.MINIMAL,
        "smallest": EffortLevel.MINIMAL,
        "tiny": EffortLevel.MINIMAL,
        "fastest": EffortLevel.MINIMAL,
        # Low
        "l": EffortLevel.LOW,
        "lo": EffortLevel.LOW,
        "light": EffortLevel.LOW,
        "brief": EffortLevel.LOW,
        "quick": EffortLevel.LOW,
        "short": EffortLevel.LOW,
        # Medium
        "m": EffortLevel.MEDIUM,
        "med": EffortLevel.MEDIUM,
        "mid": EffortLevel.MEDIUM,
        "middle": EffortLevel.MEDIUM,
        "normal": EffortLevel.MEDIUM,
        "default": EffortLevel.MEDIUM,
        "standard": EffortLevel.MEDIUM,
        "balanced": EffortLevel.MEDIUM,
        "moderate": EffortLevel.MEDIUM,
        # High
        "h": EffortLevel.HIGH,
        "hi": EffortLevel.HIGH,
        "deep": EffortLevel.HIGH,
        "thorough": EffortLevel.HIGH,
        "detailed": EffortLevel.HIGH,
        "full": EffortLevel.HIGH,
        # Extra high
        "x": EffortLevel.XHIGH,
        "xh": EffortLevel.XHIGH,
        "x-high": EffortLevel.XHIGH,
        "extra-high": EffortLevel.XHIGH,
        "extra-high-reasoning": EffortLevel.XHIGH,
        "extended": EffortLevel.XHIGH,
        "extreme": EffortLevel.XHIGH,
        "long": EffortLevel.XHIGH,
        # Maximum
        "maximum": EffortLevel.MAX,
        "maximal": EffortLevel.MAX,
        "highest": EffortLevel.MAX,
    }
    for alias, level in extras.items():
        normalized = _norm_word(alias)
        existing = aliases.get(normalized)
        if existing is not None and existing is not level:
            raise RuntimeError(f"conflicting effort alias {alias!r}")
        aliases[normalized] = level
    return aliases


EFFORT_ALIASES: Mapping[str, EffortLevel] = _build_aliases()
EFFORT_ALIAS_MAP = EFFORT_ALIASES
EFFORT_ALIAS = EFFORT_ALIASES


def _invalid_effort(value: Any) -> ValueError:
    valid = ", ".join(EFFORT_VALUES)
    rendered = repr(value)
    if isinstance(value, str) and value.strip():
        rendered = value.strip()
    return ValueError(
        f"Invalid effort {rendered!r}. Valid levels: {valid}. "
        f"Aliases include: {', '.join(sorted(EFFORT_ALIASES)[:16])}…; try /help."
    )


def validate_effort(value: EffortLevel | str, *, field_name: str = "effort") -> EffortLevel:
    """Return an :class:`EffortLevel`, raising ``ValueError`` for invalid input."""
    if isinstance(value, EffortLevel):
        return value
    if isinstance(value, str):
        key = _norm_word(value)
        if key in EFFORT_ALIASES:
            return EFFORT_ALIASES[key]
    error = _invalid_effort(value)
    if field_name != "effort":
        return_value = str(error).replace("Invalid effort", f"Invalid {field_name}", 1)
        raise ValueError(return_value)
    raise error


def parse_effort(value: EffortLevel | str | None, *, default: EffortLevel | None = None) -> EffortLevel:
    """Parse effort with an optional default used only when *value* is ``None``."""
    if value is None:
        if default is not None:
            return validate_effort(default)
        raise _invalid_effort(value)
    return validate_effort(value)


def is_valid_effort(value: Any) -> bool:
    try:
        validate_effort(value)
    except (TypeError, ValueError):
        return False
    return True


def try_parse_effort(value: Any, *, default: EffortLevel | None = None) -> EffortLevel | None:
    try:
        return parse_effort(value, default=default)
    except (TypeError, ValueError):
        return None


def effort_options(levels: Iterable[EffortLevel | str] | None = None) -> list[EffortLevel]:
    """Return selectable effort levels in stable, low-to-high order.

    *levels* can restrict/reorder options (for provider-advertised support);
    invalid levels are rejected.  With no argument, all known levels are returned.
    """
    if levels is None:
        return list(EffortLevel)
    return [validate_effort(level) for level in levels]


def effort_choices() -> list[str]:
    """Return canonical persistence/wire values for CLI completion."""
    return [level.value for level in EffortLevel]


def effort_option_details() -> list[dict[str, Any]]:
    """Return display metadata in addition to the canonical ``effort_options``."""
    return [
        {
            "level": level,
            "name": level.value,
            "value": level.value,
            "label": level.label,
            "description": level.description,
            "aliases": list(level.aliases),
        }
        for level in EffortLevel
    ]


def cycle_effort(
    current: EffortLevel | str | None,
    options: Iterable[EffortLevel | str] | None = None,
    *,
    reverse: bool = False,
    wrap: bool = True,
) -> EffortLevel:
    """Cycle *current* through validated *options* (all levels by default).

    Unknown current members in a restricted list anchor to the first option;
    invalid effort spellings raise ``ValueError``.  Cycling wraps by default.
    """
    choices = effort_options(options)
    if not choices:
        raise ValueError("cycle_effort requires at least one effort option")
    # Preserve caller order while removing duplicates.
    unique: list[EffortLevel] = []
    for choice in choices:
        if choice not in unique:
            unique.append(choice)
    choices = unique
    if current is None:
        return choices[-1] if reverse else choices[0]
    current_level = validate_effort(current)
    if current_level not in choices:
        return choices[0]
    index = choices.index(current_level)
    movement = -1 if reverse else 1
    next_index = index + movement
    if wrap:
        next_index %= len(choices)
    else:
        next_index = max(0, min(len(choices) - 1, next_index))
    return choices[next_index]


def format_effort(
    effort: EffortLevel | str | None,
    *,
    supported: bool = False,
    verbose: bool = False,
    include_passthrough_note: bool | None = None,
    model: str | None = None,
) -> str:
    """Return human-readable effort text without claiming provider honoring.

    ``supported`` refers only to caller-confirmed parameter support.  It affects
    optional passthrough wording, not provider behavior.  ``verbose`` appends
    explicit provider-neutral passthrough honesty.
    """
    level = parse_effort(effort, default=EffortLevel.MEDIUM) if effort is None else validate_effort(effort)
    base = f"{level.label} ({level.value})"
    if model:
        base += f" for `{model}`"
    show_note = verbose if include_passthrough_note is None else include_passthrough_note
    if not show_note:
        return base
    if supported:
        detail = (
            f"`{REASONING_EFFORT_FIELD}` passthrough requested as `{level.value}` "
            "because support was confirmed; provider honoring is not verified."
        )
    else:
        detail = f"`{REASONING_EFFORT_FIELD}` is not sent; provider support is not confirmed."
    return f"{base} — {detail} {PROVIDER_PASSTHROUGH_NOTE}"


def serialize_effort(level: EffortLevel | str) -> str:
    """Serialize to the canonical stable persistence/wire string."""
    return validate_effort(level).value


def deserialize_effort(value: Any) -> EffortLevel:
    """Restore effort serialized by :func:`serialize_effort`.

    Accepts canonical values and documented aliases.  A JSON string, or a
    mapping containing ``effort``/``level``/``value``, is also accepted for
    simple persistence envelopes.
    """
    if isinstance(value, EffortLevel):
        return value
    if isinstance(value, Mapping):
        for key in ("effort", "level", "value", "name"):
            if key in value:
                return deserialize_effort(value[key])
        raise _invalid_effort(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith('"') and stripped.endswith('"'):
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise _invalid_effort(value) from exc
            return validate_effort(decoded)
        return validate_effort(stripped)
    raise _invalid_effort(value)


def effort_to_json(level: EffortLevel | str) -> str:
    return json.dumps(serialize_effort(level), ensure_ascii=False)


def effort_from_json(value: str) -> EffortLevel:
    try:
        decoded = json.loads(value)
    except (json.JSONDecodeError, TypeError) as exc:
        raise _invalid_effort(value) from exc
    return deserialize_effort(decoded)


# Friendly persistence aliases.
serialize = serialize_effort
deserialize = deserialize_effort
serialize_effort_persistence = serialize_effort
deserialize_effort_persistence = deserialize_effort


@dataclass(frozen=True)
class ModelWithEffort:
    """Provider-neutral model + reasoning-effort selection."""

    model: str
    effort: EffortLevel | str = EffortLevel.MEDIUM
    supports_reasoning_effort: bool = False
    provider: str | None = None
    base_url: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        object.__setattr__(self, "model", self.model.strip())
        object.__setattr__(self, "effort", validate_effort(self.effort))
        if not isinstance(self.supports_reasoning_effort, bool):
            raise ValueError("supports_reasoning_effort must be a boolean")
        if self.provider is not None:
            if not isinstance(self.provider, str) or not self.provider.strip():
                raise ValueError("provider must be a non-empty string or None")
            object.__setattr__(self, "provider", self.provider.strip())
        if self.base_url is not None:
            if not isinstance(self.base_url, str) or not self.base_url.strip():
                raise ValueError("base_url must be a non-empty string or None")
            object.__setattr__(self, "base_url", self.base_url.strip())

    @property
    def name(self) -> str:
        return self.model

    @property
    def model_name(self) -> str:
        return self.model

    @property
    def effort_level(self) -> EffortLevel:
        effort = validate_effort(self.effort)
        return effort

    @property
    def supported(self) -> bool:
        return self.supports_reasoning_effort

    def model_settings(self, **overrides: Any) -> dict[str, Any]:
        return model_settings(self, **overrides)

    def serialize(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "effort": serialize_effort(validate_effort(self.effort)),
            "supports_reasoning_effort": self.supports_reasoning_effort,
            "provider": self.provider,
            "base_url": self.base_url,
        }

    @classmethod
    def deserialize(cls, value: Mapping[str, Any]) -> ModelWithEffort:
        return cls(
            model=value["model"],
            effort=value.get("effort", EffortLevel.MEDIUM),
            supports_reasoning_effort=value.get("supports_reasoning_effort", False),
            provider=value.get("provider"),
            base_url=value.get("base_url"),
        )

    @classmethod
    def parse(cls, value: str, effort: EffortLevel | str | None = None, **kwargs: Any) -> ModelWithEffort:
        return parse_model_with_effort(value, effort, **kwargs)


# Common concise aliases for callers.
ModelSelection = ModelWithEffort
ModelEffort = ModelWithEffort
ModelEffortSelection = ModelWithEffort


def apply_effort(
    settings: Mapping[str, Any],
    effort: EffortLevel | str | None,
    *,
    supported: bool | None = None,
    supports_reasoning_effort: bool | None = None,
    reasoning_key: str = REASONING_EFFORT_FIELD,
) -> dict[str, Any]:
    """Return a copy of *settings* with ``reasoning_effort`` applied iff supported.

    Unsupported requests have any existing ``reasoning_effort`` removed.  No
    provider-specific fields are added.  This function cannot verify that an
    OpenAI-compatible provider honors the field, only whether to forward it.
    """
    result = dict(settings)
    is_supported = False
    if supported is not None:
        is_supported = supported
    if supports_reasoning_effort is not None:
        is_supported = supports_reasoning_effort
    if not isinstance(is_supported, bool):
        raise ValueError("supported/supports_reasoning_effort must be a boolean")
    key = reasoning_key or REASONING_EFFORT_FIELD
    if not is_supported:
        result.pop(key, None)
        return result
    if effort is None:
        if key in result:
            result[key] = validate_effort(result[key]).value
        return result
    result[key] = validate_effort(effort).value
    return result


def model_settings(
    model: str | ModelWithEffort,
    effort: EffortLevel | str | None = None,
    *,
    supports_reasoning_effort: bool | None = None,
    extra: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Build provider-neutral Chat Completions model settings.

    Returns ``{"model": ...}`` plus optional ``reasoning_effort``.  The latter
    is included only when *supports_reasoning_effort* (or selection metadata)
    explicitly says it is supported.  Additional caller *extra*/*overrides*
    cannot bypass that check.  No claim is made that a provider honors it.
    """
    if isinstance(model, ModelWithEffort):
        model_name = model.model
        if effort is None:
            effort = model.effort
        if supports_reasoning_effort is None:
            supports_reasoning_effort = model.supports_reasoning_effort
    elif isinstance(model, str):
        if not model.strip():
            raise ValueError("model must be a non-empty string")
        model_name = model.strip()
    else:
        raise ValueError("model must be a string or ModelWithEffort")
    supported = bool(supports_reasoning_effort)
    settings: dict[str, Any] = {"model": model_name}
    if extra:
        settings.update(dict(extra))
    settings.update(overrides)
    settings["model"] = model_name
    return apply_effort(
        settings,
        effort,
        supported=supported,
    )


_MODEL_EFFORT_FLAG_RE = re.compile(
    r"(?:^|\s)(?P<flag>--effort|--reasoning|--reasoning-effort|--reasoning_effort)(?:=(?P<equals>\S+)|\s+(?P<value>\S+))"
)


def _extract_effort_flag(text: str) -> tuple[str, EffortLevel | None]:
    match = _MODEL_EFFORT_FLAG_RE.search(text)
    if not match:
        return text.strip(), None
    value = match.group("equals") or match.group("value")
    if not value:
        raise ValueError("Missing reasoning effort after model effort flag")
    effort = validate_effort(value)
    cleaned = (text[: match.start()] + " " + text[match.end() :]).strip()
    return cleaned, effort


def parse_model_with_effort(
    value: str | ModelWithEffort,
    effort: EffortLevel | str | None = None,
    *,
    supports_reasoning_effort: bool | None = None,
    provider: str | None = None,
    base_url: str | None = None,
) -> ModelWithEffort:
    """Parse a model name with optional effort into :class:`ModelWithEffort`.

    Supported provider-neutral syntaxes::

        model
        model@high
        model:high          (only when ``high`` is a valid effort alias)
        model high          (only when ``high`` is a valid effort alias)
        model --effort high
        model --effort=high
        model --reasoning high
        model --reasoning=high

    Names containing provider namespaces such as ``llama3:8b`` remain intact
    unless their suffix is actually a valid effort alias.  An explicitly invalid
    ``model@effort`` suffix is rejected.  A separate *effort* argument, when
    supplied, overrides effort embedded in *value*.  ``@`` separators split
    from the right, so model names containing ``@`` can still take effort.
    """
    if isinstance(value, ModelWithEffort):
        selection = value
        return ModelWithEffort(
            model=selection.model,
            effort=validate_effort(effort) if effort is not None else selection.effort,
            supports_reasoning_effort=(
                selection.supports_reasoning_effort
                if supports_reasoning_effort is None
                else supports_reasoning_effort
            ),
            provider=selection.provider if provider is None else provider,
            base_url=selection.base_url if base_url is None else base_url,
        )
    if not isinstance(value, str) or not value.strip():
        raise ValueError("model must be a non-empty string")
    model_text = value.strip()
    embedded_effort: EffortLevel | None = None

    # Explicit flags accepted in CLI-style inline args.
    model_text, flag_effort = _extract_effort_flag(model_text)
    embedded_effort = flag_effort
    if flag_effort is not None:
        # Once an explicit effort flag has consumed its value, only the model
        # itself may remain; reject leftovers instead of silently dropping them.
        remaining = model_text.strip()
        if re.search(r"\s", remaining):
            raise ValueError(
                "Unexpected model argument. Use model@effort, model:effort, "
                "or --effort <level>."
            )
        model_text = remaining

    # ``model@effort``.  Invalid explicitly marked effort is an error.
    if "@" in model_text:
        possible_model, possible_effort = model_text.rsplit("@", 1)
        if not possible_model.strip():
            raise ValueError("model name before '@effort' must not be empty")
        if not possible_effort.strip():
            raise ValueError("reasoning effort after '@' must not be empty")
        at_effort = validate_effort(possible_effort.strip())
        embedded_effort = flag_effort if flag_effort is not None else at_effort
        model_text = possible_model.strip()
    elif embedded_effort is None:
        # Shorthand `model:effort`; leave namespaced model names (llama3:8b) intact.
        if ":" in model_text:
            possible_model, possible_effort = model_text.rsplit(":", 1)
            if possible_model.strip() and is_valid_effort(possible_effort.strip()):
                embedded_effort = validate_effort(possible_effort.strip())
                model_text = possible_model.strip()
        if embedded_effort is None and re.search(r"\s", model_text.strip()):
            tokens = shlex.split(model_text.strip())
            if len(tokens) == 2:
                model_text = tokens[0]
                embedded_effort = validate_effort(tokens[1])
            elif len(tokens) > 1:
                # Preserve provider model names with spaces? Models normally do not
                # contain spaces; fail clearly instead of silently dropping args.
                raise ValueError(
                    "Unexpected model argument. Use model@effort, model:effort, "
                    "or --effort <level>."
                )

    if not model_text.strip():
        raise ValueError("model must not be empty")
    selected_effort = validate_effort(effort) if effort is not None else embedded_effort
    return ModelWithEffort(
        model=model_text.strip(),
        effort=selected_effort or EffortLevel.MEDIUM,
        supports_reasoning_effort=bool(supports_reasoning_effort),
        provider=provider,
        base_url=base_url,
    )


def _slash_name(value: str) -> str:
    value = value.strip()
    if value.startswith("/"):
        value = value[1:]
    return value.lower()


@dataclass(frozen=True)
class SlashCommandSpec:
    """Reusable specification for a slash command."""

    name: str
    description: str
    aliases: tuple[str, ...] = ()
    args: str = ""
    usage: str | None = None
    supports_inline_args: bool = True
    category: str = "General"

    def __post_init__(self) -> None:
        name = self.name.strip()
        if not name:
            raise ValueError("slash command name must not be empty")
        if not name.startswith("/"):
            name = "/" + name
        name = name.lower()
        object.__setattr__(self, "name", name)
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("slash command description must not be empty")
        normalized_aliases: list[str] = []
        for alias in self.aliases:
            alias_name = alias.strip()
            if not alias_name:
                raise ValueError("slash command aliases must not be empty")
            if not alias_name.startswith("/"):
                alias_name = "/" + alias_name
            alias_name = alias_name.lower()
            if alias_name != name and alias_name not in normalized_aliases:
                normalized_aliases.append(alias_name)
        object.__setattr__(self, "aliases", tuple(normalized_aliases))
        object.__setattr__(self, "args", self.args.strip())
        usage = self.usage
        if usage is None or not usage.strip():
            usage = self.name + ((" " + self.args) if self.args else "")
        object.__setattr__(self, "usage", usage.strip())

    @property
    def command(self) -> str:
        return self.name[1:]

    @property
    def canonical_name(self) -> str:
        return self.name

    @property
    def inline_args(self) -> bool:
        return self.supports_inline_args

    @property
    def takes_args(self) -> bool:
        return bool(self.args) or self.supports_inline_args

    @property
    def match_names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


SlashCommand = SlashCommandSpec


SLASH_COMMANDS: tuple[SlashCommandSpec, ...] = (
    SlashCommandSpec(
        "/effort",
        "show or change reasoning effort",
        aliases=("/reasoning", "/reasoning-effort", "/effort-level"),
        args="[level]",
        usage="/effort [none|minimal|low|medium|high|xhigh|max|ultra]",
        category="Model",
    ),
    SlashCommandSpec(
        "/model",
        "choose what model and reasoning effort to use",
        aliases=("/m", "/models"),
        args="[name[@effort]] [--effort level]",
        usage="/model [name[@effort]] [--effort level]",
        category="Model",
    ),
    SlashCommandSpec(
        "/subagents",
        "switch between this session's subagents",
        aliases=("/subagent", "/multiagents", "/multi-agents", "/agent-picker"),
        args="[query]",
        category="Agents",
    ),
    SlashCommandSpec(
        "/agents",
        "open the agent command center, roles, and configuration",
        aliases=("/agent", "/roles", "/agent-center"),
        args="[query]",
        category="Agents",
    ),
    SlashCommandSpec(
        "/status",
        "show current session configuration, effort, permissions, harness, and token usage",
        aliases=("/info", "/settings", "/session", "/stats"),
        supports_inline_args=False,
        category="Session",
    ),
    SlashCommandSpec(
        "/new",
        "start a new chat during a conversation",
        aliases=("/reset", "/new-chat", "/new-session"),
        args="[name]",
        category="Session",
    ),
    SlashCommandSpec(
        "/resume",
        "resume a saved chat",
        aliases=("/r", "/load", "/sessions", "/history"),
        args="[session-id-or-name]",
        category="Session",
    ),
    SlashCommandSpec(
        "/export",
        "export the conversation as markdown",
        aliases=("/save", "/transcript", "/save-chat", "/export-chat"),
        args="[file]",
        category="Session",
    ),
    SlashCommandSpec(
        "/permissions",
        "choose what the agent is allowed to do",
        aliases=("/perms", "/approval", "/approvals", "/approval-mode"),
        args="[mode]",
        category="Safety",
    ),
    SlashCommandSpec(
        "/harness",
        "inspect or switch the active agent harness when supported",
        aliases=("/runtime", "/backend", "/harness-mode"),
        args="[name]",
        category="Runtime",
    ),
    SlashCommandSpec(
        "/clear",
        "clear the terminal and start a new chat",
        aliases=("/cls",),
        args="[name]",
        category="Session",
    ),
    SlashCommandSpec(
        "/compact",
        "summarize conversation to prevent hitting the context limit",
        aliases=("/compress", "/summarize", "/condense"),
        supports_inline_args=False,
        category="Session",
    ),
    SlashCommandSpec(
        "/review",
        "review my current changes and find issues",
        aliases=("/rev", "/review-changes", "/code-review"),
        args="[focus]",
        category="Code",
    ),
    SlashCommandSpec(
        "/diff",
        "show git diff (including untracked files when supported)",
        aliases=("/d", "/changes", "/git-diff"),
        supports_inline_args=False,
        category="Code",
    ),
    SlashCommandSpec(
        "/pwd",
        "show current working directory",
        aliases=("/cwd", "/dir", "/directory", "/where"),
        supports_inline_args=False,
        category="Workspace",
    ),
    SlashCommandSpec(
        "/cd",
        "change current working directory",
        aliases=("/chdir",),
        args="[path]",
        category="Workspace",
    ),
    SlashCommandSpec(
        "/quit",
        "exit",
        aliases=("/exit", "/q", "/close"),
        supports_inline_args=False,
        category="Session",
    ),
    SlashCommandSpec(
        "/help",
        "show commands and shortcuts",
        aliases=("/?", "/shortcuts"),
        args="[command]",
        category="General",
    ),
)

COMMAND_SPECS = SLASH_COMMANDS
COMMANDS = SLASH_COMMANDS  # Compatible name; this module does not modify shared CLI commands.
REQUIRED_COMMANDS: tuple[str, ...] = (
    "/effort",
    "/model",
    "/subagents",
    "/agents",
    "/status",
    "/new",
    "/resume",
    "/export",
    "/permissions",
    "/harness",
    "/clear",
    "/compact",
    "/review",
    "/diff",
    "/pwd",
    "/cd",
    "/quit",
)


def _build_command_lookup(commands: Iterable[SlashCommandSpec]) -> dict[str, SlashCommandSpec]:
    lookup: dict[str, SlashCommandSpec] = {}
    for command in commands:
        for name in command.match_names:
            key = _slash_name(name)
            existing = lookup.get(key)
            if existing is not None and existing.name != command.name:
                raise RuntimeError(f"conflicting slash command alias {name!r}")
            lookup[key] = command
    return lookup


COMMAND_LOOKUP = _build_command_lookup(SLASH_COMMANDS)
COMMAND_ALIASES = {
    key: command.name
    for key, command in COMMAND_LOOKUP.items()
    if key != command.command
}
COMMAND_NAMES = sorted(COMMAND_LOOKUP)


def resolve_command(name: str, commands: Iterable[SlashCommandSpec] | None = None) -> SlashCommandSpec | None:
    """Resolve canonical name or alias, case-insensitively, with/without ``/``."""
    key = _slash_name(name)
    if commands is None:
        return COMMAND_LOOKUP.get(key)
    return _build_command_lookup(commands).get(key)


@dataclass(frozen=True)
class ParsedCommand:
    """Parsed slash command including raw + tokenized inline arguments."""

    raw: str
    is_slash_command: bool
    known: bool
    name: str = ""
    invoked_name: str = ""
    args: str = ""
    argv: tuple[str, ...] = ()
    spec: SlashCommandSpec | None = None
    alias_of: str | None = None
    error: str | None = None
    suggestions: tuple[str, ...] = ()
    has_inline_args: bool = False
    argv_error: str | None = None

    @property
    def command(self) -> str:
        return self.name

    @property
    def canonical_name(self) -> str:
        return self.spec.name if self.spec else self.name

    @property
    def slash_name(self) -> str:
        return ("/" + self.name) if self.name and not self.name.startswith("/") else self.name

    @property
    def args_list(self) -> list[str]:
        return list(self.argv)

    @property
    def inline_args(self) -> str:
        return self.args

    @property
    def is_alias(self) -> bool:
        return self.alias_of is not None

    @property
    def unknown(self) -> bool:
        return self.is_slash_command and not self.known

    @property
    def unknown_command(self) -> bool:
        return self.unknown


def _split_args(args: str) -> tuple[tuple[str, ...], str | None]:
    if not args.strip():
        return (), None
    try:
        return tuple(shlex.split(args, posix=True)), None
    except ValueError as exc:
        return tuple(args.split()), f"Could not parse inline arguments: {exc}"


def _unknown_command(raw: str, invoked: str, args: str, *, commands: Mapping[str, SlashCommandSpec]) -> ParsedCommand:
    suggestions = difflib.get_close_matches(invoked, sorted(commands), n=3, cutoff=0.45)
    pretty = "/" + invoked if invoked else "/"
    error = f"Unknown command `{pretty}`; try `/help`."
    if suggestions:
        error += " Did you mean " + ", ".join("`/" + item + "`" for item in suggestions) + "?"
    argv, argv_error = _split_args(args)
    return ParsedCommand(
        raw=raw,
        is_slash_command=True,
        known=False,
        name=invoked,
        invoked_name=invoked,
        args=args,
        argv=argv,
        error=error,
        suggestions=tuple(suggestions),
        has_inline_args=bool(args.strip()),
        argv_error=argv_error,
    )


def parse_command(
    raw: str,
    *,
    commands: Iterable[SlashCommandSpec] | None = None,
    require_slash: bool = True,
) -> ParsedCommand:
    """Parse a slash command, aliases, and inline args; never rejects unknowns.

    Unknown *slash* commands return ``known=False`` plus a user-facing error and
    close-match suggestions.  Ordinary prose returns ``is_slash_command=False``
    rather than being misclassified as an unknown command.  By default, commands
    must begin with `/`; ``require_slash=False`` permits command-only input.
    """
    if raw is None:  # type: ignore[unreachable]
        raise ValueError("raw command must be a string")
    if not isinstance(raw, str):
        raise ValueError("raw command must be a string")
    stripped = raw.strip()
    has_slash = stripped.startswith("/")
    if not has_slash:
        if require_slash:
            return ParsedCommand(raw=raw, is_slash_command=False, known=False)
        body = stripped
    else:
        body = stripped[1:]
    match = re.match(r"(?P<invoked>\S+)(?:\s+(?P<args>.*))?$", body, flags=re.DOTALL)
    if match is None:
        return _unknown_command(raw, "", "", commands=_build_command_lookup(commands or SLASH_COMMANDS))
    invoked_raw = match.group("invoked")
    args = (match.group("args") or "").strip()
    invoked = invoked_raw.lower()
    lookup = _build_command_lookup(commands or SLASH_COMMANDS)
    spec = lookup.get(invoked)
    if spec is None:
        return _unknown_command(raw, invoked, args, commands=lookup)
    argv, argv_error = _split_args(args)
    alias_of = spec.name if invoked != spec.command else None
    return ParsedCommand(
        raw=raw,
        is_slash_command=has_slash or known if False else has_slash or not require_slash,
        known=True,
        name=spec.command,
        invoked_name=invoked,
        args=args,
        argv=argv,
        spec=spec,
        alias_of=alias_of,
        error=argv_error,
        has_inline_args=bool(args),
        argv_error=argv_error,
    )


def parse_slash_command(raw: str, **kwargs: Any) -> ParsedCommand:
    return parse_command(raw, **kwargs)


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def render_help(
    query: str | None = None,
    *,
    commands: Iterable[SlashCommandSpec] | None = None,
    include_shortcuts: bool = True,
    show_provider_note: bool = True,
) -> str:
    """Render Markdown help for all or one command, including aliases and args.

    Unknown query commands return an explicit unknown-command message plus help.
    """
    command_list = tuple(commands) if commands is not None else SLASH_COMMANDS
    title = "# Slash commands"
    unknown_prefix = ""
    selected = list(command_list)
    if query and query.strip():
        trimmed = query.strip()
        slash_query = trimmed if trimmed.startswith("/") else "/" + trimmed
        # Permit `/help /model` and `render_help("/model arg")`.
        parsed = parse_command(slash_query, commands=command_list)
        if not parsed.known:
            unknown_prefix = (parsed.error or f"Unknown command `{trimmed}`.") + "\n\n"
            selected = list(command_list)
        else:
            selected = [parsed.spec] if parsed.spec else list(command_list)
            title = f"# Help: `{parsed.spec.name}`" if parsed.spec else title
    lines = [title, ""]
    if unknown_prefix:
        lines.insert(0, unknown_prefix.rstrip())
        lines.insert(1, "")
    lines += [
        "| Command | Aliases | Args | Description |",
        "| --- | --- | --- | --- |",
    ]
    for spec in selected:
        aliases = ", ".join(f"`{alias}`" for alias in spec.aliases) or "—"
        args = f"`{spec.args}`" if spec.args else "—"
        command = f"`{spec.name}`"
        lines.append(
            "| "
            + " | ".join(
                (
                    _md_cell(command),
                    _md_cell(aliases) if aliases != "—" else aliases,
                    _md_cell(args) if args != "—" else args,
                    _md_cell(spec.description),
                )
            )
            + " |"
        )
    lines.append("")
    if any(spec.name == "/effort" for spec in selected):
        levels = ", ".join(f"`{level.value}`" for level in EffortLevel)
        lines += ["**Reasoning effort levels:** " + levels, ""]
        alias_examples = ", ".join(f"`{alias}`" for alias in ("med", "m", "hi", "x-high", "maximum"))
        lines += [f"Common aliases include {alias_examples}.", ""]
    if include_shortcuts:
        lines += [
            "**Shortcuts:** `?` opens help when supported; `Ctrl+C` cancels/clears input; `Ctrl+D` quits.",
            "",
        ]
    lines += [
        "Unknown `/commands` are rejected with suggestions; inline arguments follow the command "
        "(for example `/effort high`, `/model gpt-4o@high`, `/export notes.md`, `/cd ~/project`).",
    ]
    if show_provider_note:
        lines += ["", PROVIDER_PASSTHROUGH_NOTE]
    return "\n".join(lines).strip() + "\n"


# ------------------------------- Subagents ---------------------------------

MIN_SUBAGENT_CONCURRENCY = 1
MAX_SUBAGENT_CONCURRENCY = 32
RECOMMENDED_SUBAGENT_CONCURRENCY = 8
RECOMMENDED_CONCURRENCY = RECOMMENDED_SUBAGENT_CONCURRENCY
MIN_CONCURRENCY = MIN_SUBAGENT_CONCURRENCY
MAX_CONCURRENCY = MAX_SUBAGENT_CONCURRENCY
DEFAULT_SUBAGENT_CONCURRENCY = RECOMMENDED_SUBAGENT_CONCURRENCY

DEFAULT_SUBAGENT_ROLES: tuple[str, ...] = (
    "explorer",
    "researcher",
    "planner",
    "implementer",
    "reviewer",
    "tester",
    "docs",
    "summarizer",
)
SUBAGENT_ROLES = DEFAULT_SUBAGENT_ROLES
SUBAGENT_ROLE_DESCRIPTIONS: Mapping[str, str] = {
    "explorer": "Locate relevant files, symbols, and existing patterns.",
    "researcher": "Gather evidence and summarize findings with sources.",
    "planner": "Break work into a careful implementation plan.",
    "implementer": "Propose or make narrowly scoped changes when permissions allow.",
    "reviewer": "Review correctness, risks, regressions, and missing tests.",
    "tester": "Identify and run or recommend relevant checks.",
    "docs": "Check documentation accuracy and coverage.",
    "summarizer": "Condense outputs without inventing results.",
}
DEFAULT_OUTPUT_DESTINATION = "subagent-results.md"
OUTPUT_DESTINATION = DEFAULT_OUTPUT_DESTINATION
OUTPUT_DESTINATIONS = ("return", "inline", "file", "markdown", "json", "stdout", "clipboard", "none")


def validate_concurrency(
    value: int,
    *,
    minimum: int = MIN_SUBAGENT_CONCURRENCY,
    maximum: int = MAX_SUBAGENT_CONCURRENCY,
    field_name: str = "concurrency",
) -> int:
    """Validate integer subagent concurrency in ``1..32`` (recommended: 8)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{field_name} must be an integer between {minimum} and {maximum}; got {value!r}"
        )
    if not minimum <= value <= maximum:
        raise ValueError(
            f"{field_name} must be between {minimum} and {maximum}; got {value}. "
            f"Recommended: {RECOMMENDED_SUBAGENT_CONCURRENCY}."
        )
    return value


def validate_roles(roles: Iterable[str] | str) -> tuple[str, ...]:
    """Validate a non-empty set of unique role names; comma-separated strings work."""
    if isinstance(roles, str):
        raw_roles = [part.strip() for part in roles.split(",")]
    elif isinstance(roles, Iterable):
        raw_roles = list(roles)
    else:
        raise ValueError("roles must be an iterable of non-empty role names")
    if not raw_roles:
        raise ValueError("roles must contain at least one role")
    normalized: list[str] = []
    seen: set[str] = set()
    for role in raw_roles:
        if not isinstance(role, str):
            raise ValueError(f"role names must be strings; got {role!r}")
        name = role.strip()
        if not name:
            raise ValueError("role names must not be empty")
        key = name.casefold()
        if key in seen:
            raise ValueError(f"duplicate subagent role: {name}")
        seen.add(key)
        normalized.append(name)
    return tuple(normalized)


def _validate_output_destination(value: str | os.PathLike[str]) -> str:
    if isinstance(value, Path):
        rendered = os.fspath(value)
    elif isinstance(value, os.PathLike):
        rendered = os.fsdecode(os.fspath(value))
    elif isinstance(value, str):
        rendered = value
    else:
        raise ValueError("output_destination must be a non-empty path or destination string")
    rendered = rendered.strip()
    if not rendered:
        raise ValueError("output_destination must not be empty")
    return rendered


@dataclass(frozen=True)
class SubagentEffortConfig:
    """Effort, concurrency, roles, safety, and output for subagent runs.

    ``read_only`` defaults to true.  ``output_destination`` names where results
    should be delivered; this helper does not write files or dispatch agents.
    Concurrency must be an integer from 1 through 32; 8 is recommended.
    """

    effort: EffortLevel | str = EffortLevel.MEDIUM
    concurrency: int = RECOMMENDED_SUBAGENT_CONCURRENCY
    roles: tuple[str, ...] = DEFAULT_SUBAGENT_ROLES
    read_only: bool = True
    output_destination: str = DEFAULT_OUTPUT_DESTINATION

    MIN_CONCURRENCY: ClassVar[int] = MIN_SUBAGENT_CONCURRENCY
    MAX_CONCURRENCY: ClassVar[int] = MAX_SUBAGENT_CONCURRENCY
    RECOMMENDED_CONCURRENCY: ClassVar[int] = RECOMMENDED_SUBAGENT_CONCURRENCY
    RECOMMENDED_SUBAGENT_CONCURRENCY: ClassVar[int] = RECOMMENDED_SUBAGENT_CONCURRENCY
    MIN_SUBAGENT_CONCURRENCY: ClassVar[int] = MIN_SUBAGENT_CONCURRENCY
    MAX_SUBAGENT_CONCURRENCY: ClassVar[int] = MAX_SUBAGENT_CONCURRENCY

    def __post_init__(self) -> None:
        object.__setattr__(self, "effort", validate_effort(self.effort))
        object.__setattr__(self, "concurrency", validate_concurrency(self.concurrency))
        object.__setattr__(self, "roles", validate_roles(self.roles))
        if not isinstance(self.read_only, bool):
            raise ValueError("read_only must be a boolean")
        object.__setattr__(self, "output_destination", _validate_output_destination(self.output_destination))

    @property
    def effort_level(self) -> EffortLevel:
        return validate_effort(self.effort)

    @property
    def max_concurrency(self) -> int:
        return self.concurrency

    @property
    def recommended_concurrency(self) -> int:
        return RECOMMENDED_SUBAGENT_CONCURRENCY

    @property
    def permissions(self) -> str:
        return "read-only" if self.read_only else "ask"

    def serialize(self) -> dict[str, Any]:
        return serialize_subagent_config(self)


def serialize_subagent_config(config: SubagentEffortConfig) -> dict[str, Any]:
    """Return JSON-safe persistence data for a subagent effort configuration."""
    return {
        "effort": serialize_effort(config.effort_level),
        "concurrency": config.concurrency,
        "roles": list(config.roles),
        "read_only": config.read_only,
        "output_destination": config.output_destination,
    }


@dataclass(frozen=True)
class SubagentResult:
    """One subagent result rendered by :func:`format_subagent_results`."""

    role: str
    status: str = "completed"
    output: str = ""
    task: str | None = None
    error: str | None = None
    output_destination: str | None = None
    effort: EffortLevel | str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("role must be a non-empty string")
        object.__setattr__(self, "role", self.role.strip())
        if not isinstance(self.status, str) or not self.status.strip():
            raise ValueError("status must be a non-empty string")
        object.__setattr__(self, "status", self.status.strip())
        if self.output is None:
            object.__setattr__(self, "output", "")
        elif not isinstance(self.output, str):
            object.__setattr__(self, "output", str(self.output))
        if self.effort is not None:
            object.__setattr__(self, "effort", validate_effort(self.effort))


def _result_value(result: SubagentResult | Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    if isinstance(result, Mapping):
        for key in keys:
            if key in result and result[key] is not None:
                return result[key]
        return default
    for key in keys:
        value = getattr(result, key, None)
        if value is not None:
            return value
    return default


def _result_list(result: SubagentResult | Mapping[str, Any], *keys: str) -> list[str]:
    value = _result_value(result, *keys, default=[])
    if value in (None, ""):
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable):
        rendered: list[str] = []
        for item in value:
            if isinstance(item, Mapping):
                rendered.append(json.dumps(item, ensure_ascii=False, sort_keys=True))
            else:
                rendered.append(str(item))
        return rendered
    return [str(value)]


def format_subagent_results(
    results: Iterable[SubagentResult | Mapping[str, Any]],
    *,
    output_destination: str | None = None,
    title: str = "Subagent results",
    include_metadata: bool = True,
) -> str:
    """Render subagent outputs as readable Markdown; never dispatches agents."""
    rendered_results = list(results)
    lines = [f"## {title.strip() or 'Subagent results'}", ""]
    destination = output_destination
    if destination is None and rendered_results:
        destination = _result_value(rendered_results[0], "output_destination", default=None)
    # An explicitly passed destination always wins over per-result metadata.
    if include_metadata and destination:
        lines += [f"**Output destination:** `{destination}`", ""]
    if not rendered_results:
        lines.append("No subagent results.")
        return "\n".join(lines).strip() + "\n"

    for index, result in enumerate(rendered_results, start=1):
        role = str(_result_value(result, "role", "name", "agent", "subagent", default="unknown role"))
        status = str(_result_value(result, "status", "state", default="completed"))
        output_raw = _result_value(
            result,
            "output",
            "result",
            "summary",
            "content",
            "response",
            default="",
        )
        output = output_raw if isinstance(output_raw, str) else json.dumps(output_raw, ensure_ascii=False, indent=2)
        task = _result_value(result, "task", "prompt", "request", default=None)
        error = _result_value(result, "error", "failure", default=None)
        result_effort = _result_value(result, "effort", "reasoning_effort", default=None)
        result_destination = _result_value(result, "output_destination", "destination", default=None)
        heading = f"### {index}. {role} — {status}"
        lines += [heading, ""]
        if include_metadata and task:
            lines += [f"**Task:** {task}", ""]
        if include_metadata and result_effort:
            try:
                effort_text = format_effort(validate_effort(str(result_effort)))
            except ValueError:
                effort_text = str(result_effort)
            lines += [f"**Effort:** {effort_text}", ""]
        extra_sections: list[tuple[str, list[str]]] = []
        if include_metadata:
            extra_sections = [
                ("Findings", _result_list(result, "findings")),
                ("Blockers", _result_list(result, "blockers")),
                ("Tests", _result_list(result, "tests")),
                ("Commands run", _result_list(result, "commands_run")),
                ("Files read", _result_list(result, "files_read")),
                ("Files changed", _result_list(result, "files_changed")),
                ("Artifacts", _result_list(result, "artifacts")),
            ]
        has_extra = any(items for _label, items in extra_sections)
        if output.strip():
            lines += [output.strip(), ""]
        elif not error and not has_extra:
            lines += ["(no output)", ""]
        if error:
            lines += [f"**Error:** {error}", ""]
        confidence = _result_value(result, "confidence", default=None)
        if include_metadata and confidence not in (None, ""):
            lines += [f"**Confidence:** {confidence}", ""]
        for label, items in extra_sections:
            if not items:
                continue
            lines += [f"**{label}:**", ""]
            lines += [f"- {item}" for item in items]
            lines.append("")
        if include_metadata and result_destination and result_destination != destination:
            lines += [f"**Output destination:** `{result_destination}`", ""]
    return "\n".join(lines).strip() + "\n"


def format_status(status: Mapping[str, Any] | ModelWithEffort | None = None, **overrides: Any) -> str:
    """Render session status as a Markdown table.

    Common keys include ``model``, ``effort``/``reasoning_effort``, ``permissions``,
    ``harness``, ``cwd``/``directory``, ``session``/``session_id``, ``messages``,
    ``tools``, ``provider``, ``base_url``, ``subagents``, and ``version``.
    Unknown keys are retained.  Secret-like keys are redacted.
    """
    values: dict[str, Any] = {}
    if isinstance(status, ModelWithEffort):
        values.update(
            {
                "model": status.model,
                "effort": status.effort,
                "provider": status.provider,
                "supports_reasoning_effort": status.supports_reasoning_effort,
            }
        )
    elif status is not None:
        if not isinstance(status, Mapping):
            raise ValueError("status must be a mapping, ModelWithEffort, or None")
        values.update(status)
    values.update(overrides)

    # Normalize model selection objects in the model field.
    if isinstance(values.get("model"), ModelWithEffort):
        selection = values.pop("model")
        values["model"] = selection.model
        values.setdefault("effort", selection.effort)
        values.setdefault("supports_reasoning_effort", selection.supports_reasoning_effort)
        if selection.provider:
            values.setdefault("provider", selection.provider)
    if "model" in values and isinstance(values["model"], str) and "@" in values["model"]:
        try:
            selection = parse_model_with_effort(values["model"])
        except ValueError:
            pass
        else:
            values["model"] = selection.model
            values.setdefault("effort", selection.effort)

    label_overrides = {
        "effort": "Reasoning effort",
        "reasoning_effort": "Reasoning effort",
        "model_reasoning_effort": "Reasoning effort",
        "effort_level": "Reasoning effort",
        "cwd": "Working directory",
        "directory": "Working directory",
        "working_directory": "Working directory",
        "permission_mode": "Permissions",
        "approval_mode": "Permissions",
        "permissions": "Permissions",
        "harness": "Harness",
        "model": "Model",
        "session_id": "Session ID",
        "session": "Session",
        "api_key": "API key",
        "base_url": "Base URL",
        "messages": "Messages",
        "tools": "Tools",
        "max_steps": "Max steps",
        "supports_reasoning_effort": "Reasoning effort passthrough",
    }
    lines = ["## Session status", "", "| Setting | Value |", "| --- | --- |"]
    if not values:
        lines += ["| Status | No session data provided |"]
    for key, value in values.items():
        if value is None:
            rendered = "not set"
        elif key in {"effort", "reasoning_effort", "model_reasoning_effort", "effort_level"}:
            rendered = format_effort(validate_effort(str(value)))
        elif key.lower() in {"api_key", "key", "token", "secret", "password"} or any(
            marker in key.lower() for marker in ("api_key", "token", "secret", "password")
        ):
            rendered = "configured (value hidden)" if value else "not configured"
        elif isinstance(value, bool):
            rendered = "enabled" if value else "disabled"
        elif isinstance(value, (list, tuple, set)):
            rendered = ", ".join(str(item) for item in value)
        elif isinstance(value, Mapping):
            rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
        elif isinstance(value, EffortLevel):
            rendered = format_effort(value)
        elif isinstance(value, os.PathLike):
            rendered = os.fsdecode(os.fspath(value))
        else:
            rendered = str(value)
        key_label = label_overrides.get(key, key.replace("_", " ").replace("-", " ").title())
        lines.append(f"| {_md_cell(key_label)} | {_md_cell(rendered)} |")

    has_effort = any(
        key in values
        for key in ("effort", "reasoning_effort", "model_reasoning_effort", "effort_level")
    )
    if has_effort:
        lines += ["", PROVIDER_PASSTHROUGH_NOTE]
    return "\n".join(lines).strip() + "\n"


__all__ = [
    "COMMANDS",
    "COMMAND_ALIASES",
    "COMMAND_LOOKUP",
    "COMMAND_NAMES",
    "COMMAND_SPECS",
    "DEFAULT_EFFORT",
    "DEFAULT_MODEL",
    "DEFAULT_OUTPUT_DESTINATION",
    "DEFAULT_SUBAGENT_CONCURRENCY",
    "DEFAULT_SUBAGENT_ROLES",
    "EFFORT_ALIASES",
    "EFFORT_CHOICES",
    "EFFORT_DESCRIPTIONS",
    "EFFORT_DISPLAY",
    "EFFORT_LABELS",
    "EFFORT_LEVELS",
    "EFFORT_VALUES",
    "MAX_CONCURRENCY",
    "MAX_SUBAGENT_CONCURRENCY",
    "MIN_CONCURRENCY",
    "MIN_SUBAGENT_CONCURRENCY",
    "ModelEffort",
    "ModelEffortSelection",
    "ModelSelection",
    "ModelWithEffort",
    "NO_PROVIDER_HONORS_CLAIM",
    "OUTPUT_DESTINATION",
    "PROVIDER_HONESTY_NOTE",
    "PROVIDER_PASSTHROUGH_NOTE",
    "REASONING_EFFORT_FIELD",
    "REASONING_EFFORT_PARAM",
    "RECOMMENDED_CONCURRENCY",
    "RECOMMENDED_SUBAGENT_CONCURRENCY",
    "REQUIRED_COMMANDS",
    "SLASH_COMMANDS",
    "SUBAGENT_ROLES",
    "SUBAGENT_ROLE_DESCRIPTIONS",
    "EffortLevel",
    "ParsedCommand",
    "SlashCommand",
    "SlashCommandSpec",
    "SubagentEffortConfig",
    "SubagentResult",
    "apply_effort",
    "cycle_effort",
    "deserialize_effort",
    "effort_choices",
    "effort_option_details",
    "effort_options",
    "effort_to_json",
    "effort_from_json",
    "format_effort",
    "format_status",
    "format_subagent_results",
    "is_valid_effort",
    "model_settings",
    "parse_command",
    "parse_effort",
    "parse_model_with_effort",
    "parse_slash_command",
    "render_help",
    "resolve_command",
    "serialize_effort",
    "serialize_subagent_config",
    "try_parse_effort",
    "validate_concurrency",
    "validate_effort",
    "validate_roles",
]
