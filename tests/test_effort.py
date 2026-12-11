from __future__ import annotations

import json
from pathlib import Path

import pytest

from pyter.effort import (
    DEFAULT_SUBAGENT_ROLES,
    MAX_SUBAGENT_CONCURRENCY,
    MIN_SUBAGENT_CONCURRENCY,
    PROVIDER_PASSTHROUGH_NOTE,
    REASONING_EFFORT_FIELD,
    RECOMMENDED_SUBAGENT_CONCURRENCY,
    REQUIRED_COMMANDS,
    SLASH_COMMANDS,
    EffortLevel,
    ModelWithEffort,
    SlashCommandSpec,
    SubagentEffortConfig,
    SubagentResult,
    apply_effort,
    cycle_effort,
    deserialize_effort,
    effort_options,
    effort_to_json,
    effort_from_json,
    format_effort,
    format_status,
    format_subagent_results,
    is_valid_effort,
    model_settings,
    parse_command,
    parse_effort,
    parse_model_with_effort,
    render_help,
    resolve_command,
    serialize_effort,
    serialize_subagent_config,
    validate_concurrency,
    validate_effort,
    validate_roles,
)


# ------------------------------- Effort levels ------------------------------


def test_effort_levels_are_stable_and_complete() -> None:
    assert [level.value for level in EffortLevel] == [
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
        "ultra",
    ]
    assert EffortLevel.MEDIUM.value == "medium"
    assert EffortLevel.MEDIUM.wire_value == "medium"
    assert EffortLevel.MEDIUM.serialized_value == "medium"
    assert EffortLevel.MEDIUM.persistence_value == "medium"
    assert str(EffortLevel.MEDIUM) == "medium"
    assert effort_options() == list(EffortLevel)
    assert [level.value for level in effort_options(["high", "low", "high"])] == ["high", "low", "high"]


def test_effort_display_and_descriptions() -> None:
    assert EffortLevel.LOW.label == "Low"
    assert EffortLevel.LOW.display == "Low"
    assert EffortLevel.XHIGH.label == "Extra high"
    assert EffortLevel.MAX.display == "Maximum"
    assert EffortLevel.HIGH.description
    assert format_effort(EffortLevel.XHIGH) == "Extra high (xhigh)"
    assert format_effort("hi") == "High (high)"
    assert format_effort("x-high", model="gpt-4o") == "Extra high (xhigh) for `gpt-4o`"
    assert format_effort(None) == "Medium (medium)"
    with pytest.raises(ValueError):
        format_effort("not-an-effort")


@pytest.mark.parametrize(
    ("alias", "level"),
    [
        ("none", EffortLevel.NONE),
        ("off", EffortLevel.NONE),
        ("no-reasoning", EffortLevel.NONE),
        ("min", EffortLevel.MINIMAL),
        ("minimal", EffortLevel.MINIMAL),
        ("l", EffortLevel.LOW),
        ("low", EffortLevel.LOW),
        ("light", EffortLevel.LOW),
        ("m", EffortLevel.MEDIUM),
        ("med", EffortLevel.MEDIUM),
        ("mid", EffortLevel.MEDIUM),
        ("normal", EffortLevel.MEDIUM),
        ("standard", EffortLevel.MEDIUM),
        ("balanced", EffortLevel.MEDIUM),
        ("default", EffortLevel.MEDIUM),
        ("h", EffortLevel.HIGH),
        ("hi", EffortLevel.HIGH),
        ("high", EffortLevel.HIGH),
        ("deep", EffortLevel.HIGH),
        ("x", EffortLevel.XHIGH),
        ("xh", EffortLevel.XHIGH),
        ("x-high", EffortLevel.XHIGH),
        ("x_high", EffortLevel.XHIGH),
        ("x high", EffortLevel.XHIGH),
        ("xhigh", EffortLevel.XHIGH),
        ("extra-high", EffortLevel.XHIGH),
        ("extra_high", EffortLevel.XHIGH),
        ("extra high", EffortLevel.XHIGH),
        ("extreme", EffortLevel.XHIGH),
        ("maximum", EffortLevel.MAX),
        ("maximal", EffortLevel.MAX),
        ("highest", EffortLevel.MAX),
        ("max", EffortLevel.MAX),
        ("ultra", EffortLevel.ULTRA),
        (" HIGH ", EffortLevel.HIGH),
        ("Med", EffortLevel.MEDIUM),
    ],
)
def test_effort_aliases(alias: str, level: EffortLevel) -> None:
    assert validate_effort(alias) is level
    assert parse_effort(alias) is level
    assert is_valid_effort(alias)
    assert serialize_effort(alias) == level.value


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        "   ",
        "bogus",
        "highh",
        "hih",
        "high " + "x",
        "0",
        "-1",
        "medium-high-plus",
        "x-highh",
        "extra-high " + "extra",
        "none please",
        "high\nlow",
    ],
)
def test_invalid_effort_strings_raise_value_error(invalid: str) -> None:
    assert not is_valid_effort(invalid)
    with pytest.raises(ValueError, match="[Ee]ffort|[Aa]lias|[Vv]alid"):
        validate_effort(invalid)
    with pytest.raises(ValueError):
        parse_effort(invalid)
    with pytest.raises(ValueError):
        serialize_effort(invalid)
    with pytest.raises(ValueError):
        deserialize_effort(invalid)


@pytest.mark.parametrize("invalid", [None, 0, 1, 1.5, True, False, [], {}, ("high",)])
def test_invalid_effort_values_raise_value_error(invalid: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        validate_effort(invalid)  # type: ignore[arg-type]
    assert not is_valid_effort(invalid)
    with pytest.raises((TypeError, ValueError)):
        serialize_effort(invalid)  # type: ignore[arg-type]


def test_effort_level_names_matching_canonical_value_case_insensitively() -> None:
    assert validate_effort(EffortLevel.HIGH.name) is EffortLevel.HIGH
    assert validate_effort("HIGH") is EffortLevel.HIGH
    with pytest.raises(ValueError):
        validate_effort("HIGH-not-an-alias")


def test_validate_effort_accepts_existing_level_and_field_name() -> None:
    assert validate_effort(EffortLevel.LOW) is EffortLevel.LOW
    with pytest.raises(ValueError, match="reasoning_effort"):
        validate_effort("wat", field_name="reasoning_effort")


def test_persistence_serialization_round_trip() -> None:
    assert serialize_effort(EffortLevel.XHIGH) == "xhigh"
    assert serialize_effort("x-high") == "xhigh"
    assert deserialize_effort(serialize_effort(EffortLevel.HIGH)) is EffortLevel.HIGH
    assert deserialize_effort("extra-high") is EffortLevel.XHIGH
    assert deserialize_effort({"effort": "high"}) is EffortLevel.HIGH
    assert deserialize_effort({"level": "low"}) is EffortLevel.LOW
    assert deserialize_effort({"value": "max"}) is EffortLevel.MAX
    assert deserialize_effort(json.dumps(serialize_effort(EffortLevel.MEDIUM))) is EffortLevel.MEDIUM
    assert effort_from_json(effort_to_json(EffortLevel.ULTRA)) is EffortLevel.ULTRA
    assert json.loads(effort_to_json(EffortLevel.MINIMAL)) == "minimal"
    assert EffortLevel.HIGH.serialize() == "high"
    assert EffortLevel.HIGH.deserialize("hi") is EffortLevel.HIGH
    assert EffortLevel.MEDIUM.to_json() == '"medium"'
    assert EffortLevel.MEDIUM.from_json('"medium"') is EffortLevel.MEDIUM


def test_model_with_effort_persistence_serialization() -> None:
    selection = ModelWithEffort(
        "gpt-4o",
        "x-high",
        supports_reasoning_effort=True,
        provider="openai-compatible",
    )
    serialized = selection.serialize()
    assert serialized["effort"] == "xhigh"
    assert json.dumps(serialized)
    restored = ModelWithEffort.deserialize(serialized)
    assert restored == selection


# ----------------------------- Model selection ------------------------------


def test_model_with_effort_validation_and_settings() -> None:
    selection = ModelWithEffort(" gpt-4o ", effort="hi", supports_reasoning_effort=True, provider=" local ")
    assert selection.model == "gpt-4o"
    assert selection.effort is EffortLevel.HIGH
    assert selection.provider == "local"
    assert selection.model_settings()["model"] == "gpt-4o"
    assert selection.model_settings()[REASONING_EFFORT_FIELD] == "high"
    assert ModelWithEffort("x").effort is EffortLevel.MEDIUM
    with pytest.raises(ValueError):
        ModelWithEffort("")
    with pytest.raises(ValueError):
        ModelWithEffort("x", effort="not-real")
    with pytest.raises(ValueError):
        ModelWithEffort("x", supports_reasoning_effort="yes")  # type: ignore[arg-type]


def test_model_settings_omits_reasoning_effort_unless_explicitly_supported() -> None:
    assert model_settings("gpt-4o", EffortLevel.HIGH) == {"model": "gpt-4o"}
    assert model_settings("gpt-4o", EffortLevel.HIGH, supports_reasoning_effort=False) == {"model": "gpt-4o"}
    assert model_settings("gpt-4o", EffortLevel.HIGH, supports_reasoning_effort=True) == {
        "model": "gpt-4o",
        "reasoning_effort": "high",
    }
    assert model_settings(ModelWithEffort("gpt-4o", "high", supports_reasoning_effort=True)) == {
        "model": "gpt-4o",
        "reasoning_effort": "high",
    }


def test_model_settings_is_provider_neutral_and_preserves_extra_settings() -> None:
    settings = model_settings(
        "gpt-4o",
        "maximum",
        supports_reasoning_effort=True,
        extra={"temperature": 0.2, "reasoning_effort": "low"},
        max_tokens=100,
    )
    assert settings == {
        "model": "gpt-4o",
        "temperature": 0.2,
        REASONING_EFFORT_FIELD: "max",
        "max_tokens": 100,
    }
    assert not ({"reasoning", "thinking", "extra_body", "reasoning_options"} & settings.keys())
    unsupported = model_settings("gpt-4o", extra={REASONING_EFFORT_FIELD: "high"}, temperature=0)
    assert REASONING_EFFORT_FIELD not in unsupported
    with pytest.raises(ValueError):
        model_settings("", "high")


def test_apply_effort_only_adds_reasoning_effort_when_supported() -> None:
    original = {"model": "gpt-4o", "temperature": 0.3, REASONING_EFFORT_FIELD: "low"}
    untouched = apply_effort(original, EffortLevel.HIGH)
    assert untouched == {"model": "gpt-4o", "temperature": 0.3}
    assert original[REASONING_EFFORT_FIELD] == "low"  # input is never mutated
    assert REASONING_EFFORT_FIELD not in apply_effort(original, EffortLevel.HIGH, supported=False)
    assert apply_effort(original, EffortLevel.HIGH, supported=True) == {
        "model": "gpt-4o",
        "temperature": 0.3,
        REASONING_EFFORT_FIELD: "high",
    }
    assert apply_effort(original, "x-high", supports_reasoning_effort=True)[REASONING_EFFORT_FIELD] == "xhigh"
    assert apply_effort(original, "high", supported=True, reasoning_key="reasoning_effort")[
        "reasoning_effort"
    ] == "high"
    with pytest.raises(ValueError):
        apply_effort(original, "invalid", supported=True)


def test_reasoning_effort_passthrough_honesty() -> None:
    settings = model_settings("gpt-4o", "high", supports_reasoning_effort=True)
    assert list(settings).count(REASONING_EFFORT_FIELD) == 1
    # We can construct a request; nothing in this module claims a provider read it.
    rendered = format_effort("high", supported=True, verbose=True) + render_help("effort") + format_status(
        {"model": "gpt-4o", "effort": "high", "supports_reasoning_effort": True}
    )
    lowered = rendered.lower()
    assert "not verified" in lowered or "not confirmed" in lowered or "not verified" in PROVIDER_PASSTHROUGH_NOTE.lower()
    assert "provider honors it" in lowered or "provider honoring" in lowered or "honors it" in lowered
    assert "provider supports it" not in lowered
    assert "provider accepts it" not in lowered
    assert "guaranteed" not in lowered.replace("not guaranteed", "")
    assert PROVIDER_PASSTHROUGH_NOTE.lower().find("does not verify or claim") >= 0
    assert "only when" in PROVIDER_PASSTHROUGH_NOTE


@pytest.mark.parametrize(
    ("raw", "model", "effort"),
    [
        ("gpt-4o", "gpt-4o", EffortLevel.MEDIUM),
        (" gpt-4o ", "gpt-4o", EffortLevel.MEDIUM),
        ("gpt-4o@high", "gpt-4o", EffortLevel.HIGH),
        ("gpt-4o@hi", "gpt-4o", EffortLevel.HIGH),
        ("gpt-4o@x-high", "gpt-4o", EffortLevel.XHIGH),
        ("gpt-4o@xhigh", "gpt-4o", EffortLevel.XHIGH),
        ("gpt-4o@maximum", "gpt-4o", EffortLevel.MAX),
        ("gpt-4o@off", "gpt-4o", EffortLevel.NONE),
        ("gpt-4o@HIGH", "gpt-4o", EffortLevel.HIGH),
        ("gpt-4o:high", "gpt-4o", EffortLevel.HIGH),
        ("gpt-4o:xhigh", "gpt-4o", EffortLevel.XHIGH),
        ("gpt-4o high", "gpt-4o", EffortLevel.HIGH),
        ("gpt-4o x-high", "gpt-4o", EffortLevel.XHIGH),
        ("gpt-4o --effort high", "gpt-4o", EffortLevel.HIGH),
        ("gpt-4o --effort=high", "gpt-4o", EffortLevel.HIGH),
        ("gpt-4o --reasoning high", "gpt-4o", EffortLevel.HIGH),
        ("gpt-4o --reasoning=xhigh", "gpt-4o", EffortLevel.XHIGH),
        ("gpt-4o --reasoning-effort high", "gpt-4o", EffortLevel.HIGH),
        ("gpt-4o --reasoning-effort=high", "gpt-4o", EffortLevel.HIGH),
        ("gpt-4o@high --effort low", "gpt-4o", EffortLevel.LOW),
        ("gpt-4o@high --effort=low", "gpt-4o", EffortLevel.LOW),
        ("llama3:8b", "llama3:8b", EffortLevel.MEDIUM),
        ("llama3:8b@high", "llama3:8b", EffortLevel.HIGH),
        ("openai/gpt-4o@high", "openai/gpt-4o", EffortLevel.HIGH),
        ("org@team/model@high", "org@team/model", EffortLevel.HIGH),
    ],
)
def test_parse_model_with_effort(raw: str, model: str, effort: EffortLevel) -> None:
    parsed = parse_model_with_effort(raw)
    assert isinstance(parsed, ModelWithEffort)
    assert parsed.model == model
    assert parsed.effort is effort
    assert parsed.model_settings() == {"model": model}


def test_parse_model_with_effort_separate_arguments_and_metadata() -> None:
    parsed = parse_model_with_effort(
        "gpt-4o@low",
        "high",
        supports_reasoning_effort=True,
        provider="openai-compatible",
        base_url="http://localhost:11434/v1",
    )
    assert parsed.model == "gpt-4o"
    assert parsed.effort is EffortLevel.HIGH  # explicit argument wins over embedded effort
    assert parsed.supports_reasoning_effort is True
    assert parsed.provider == "openai-compatible"
    assert parsed.base_url == "http://localhost:11434/v1"
    assert parsed.model_settings()[REASONING_EFFORT_FIELD] == "high"
    assert ModelWithEffort.parse("gpt-4o@high").effort is EffortLevel.HIGH
    existing = ModelWithEffort("gpt-4o", "low", supports_reasoning_effort=True)
    assert parse_model_with_effort(existing, effort="high").effort is EffortLevel.HIGH
    assert parse_model_with_effort(existing, effort="high").supports_reasoning_effort is True


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        "   ",
        "gpt-4o@",
        "gpt-4o@bogus",
        "gpt-4o@highh",
        "@high",
        "gpt-4o bogus",
        "gpt-4o bogus extra",
        "gpt-4o --effort",
        "gpt-4o --effort=bogus",
        "gpt-4o --effort bogus",
        "gpt-4o --reasoning=bogus",
        "gpt-4o --effort high extra",
    ],
)
def test_parse_model_with_effort_rejects_invalid_values(invalid: str) -> None:
    with pytest.raises(ValueError):
        parse_model_with_effort(invalid)


def test_parse_model_with_effort_rejects_non_strings() -> None:
    for invalid in (None, 3, [], {}, True):
        with pytest.raises(ValueError):
            parse_model_with_effort(invalid)  # type: ignore[arg-type]


def test_cycle_effort_forward_reverse_restricted_wrap_and_invalid() -> None:
    assert cycle_effort(EffortLevel.MEDIUM) is EffortLevel.HIGH
    assert cycle_effort("med") is EffortLevel.HIGH
    assert cycle_effort(EffortLevel.MEDIUM, reverse=True) is EffortLevel.LOW
    assert cycle_effort(EffortLevel.MAX) is EffortLevel.ULTRA
    assert cycle_effort(EffortLevel.ULTRA) is EffortLevel.NONE  # wraps
    assert cycle_effort(EffortLevel.NONE, reverse=True) is EffortLevel.ULTRA
    assert cycle_effort(EffortLevel.ULTRA, wrap=False) is EffortLevel.ULTRA
    assert cycle_effort(EffortLevel.NONE, reverse=True, wrap=False) is EffortLevel.NONE
    assert cycle_effort(EffortLevel.MEDIUM, [EffortLevel.LOW, EffortLevel.HIGH]) is EffortLevel.LOW
    assert cycle_effort(EffortLevel.MEDIUM, ["low", "high"]) is EffortLevel.LOW
    assert cycle_effort(EffortLevel.HIGH, [EffortLevel.LOW, EffortLevel.HIGH]) is EffortLevel.LOW
    assert cycle_effort(EffortLevel.HIGH, [EffortLevel.LOW, EffortLevel.HIGH], wrap=False) is EffortLevel.HIGH
    assert cycle_effort(None) is EffortLevel.NONE
    assert cycle_effort(None, reverse=True) is EffortLevel.ULTRA
    with pytest.raises(ValueError):
        cycle_effort("invalid")
    with pytest.raises(ValueError):
        cycle_effort(EffortLevel.LOW, ["invalid"])
    with pytest.raises(ValueError):
        cycle_effort(EffortLevel.LOW, [])


# ------------------------------ Slash commands ------------------------------


def test_slash_command_specs_required_commands_aliases_args_and_inline_args() -> None:
    by_name = {spec.name: spec for spec in SLASH_COMMANDS}
    assert isinstance(SLASH_COMMANDS[0], SlashCommandSpec)
    for command in REQUIRED_COMMANDS:
        assert command in by_name, command
        spec = by_name[command]
        assert spec.description
        assert spec.usage
        assert spec.command == command[1:]
        assert isinstance(spec.aliases, tuple)
        assert isinstance(spec.supports_inline_args, bool)
        assert spec.inline_args == spec.supports_inline_args
    assert len(REQUIRED_COMMANDS) == 17
    assert set(REQUIRED_COMMANDS) <= set(by_name)
    assert by_name["/effort"].aliases
    assert by_name["/model"].aliases
    assert by_name["/subagents"].aliases
    assert by_name["/agents"].aliases
    assert by_name["/export"].args == "[file]"
    assert by_name["/cd"].args == "[path]"
    assert by_name["/review"].args == "[focus]"
    assert by_name["/effort"].supports_inline_args
    assert by_name["/model"].supports_inline_args
    assert by_name["/resume"].supports_inline_args
    assert by_name["/export"].supports_inline_args
    assert by_name["/cd"].supports_inline_args
    assert by_name["/review"].supports_inline_args
    assert not by_name["/quit"].supports_inline_args
    assert not by_name["/diff"].supports_inline_args


def test_command_spec_aliases_and_conflicts() -> None:
    spec = SlashCommandSpec(
        name="effort",
        description="test",
        aliases=("reasoning", "/reasoning-effort"),
        args="[level]",
        usage="/effort [level]",
    )
    assert spec.name == "/effort"
    assert spec.aliases == ("/reasoning", "/reasoning-effort")
    assert spec.match_names == ("/effort", "/reasoning", "/reasoning-effort")
    assert resolve_command("reasoning") is not None
    assert resolve_command("/REASONING") is not None or resolve_command("REASONING") is not None


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("/reasoning", "/effort"),
        ("reasoning", "/effort"),
        ("/effort-level", "/effort"),
        ("/m", "/model"),
        ("/models", "/model"),
        ("/subagent", "/subagents"),
        ("/multiagents", "/subagents"),
        ("/multi-agents", "/subagents"),
        ("/agent-picker", "/subagents"),
        ("/agent", "/agents"),
        ("/roles", "/agents"),
        ("/agent-center", "/agents"),
        ("/info", "/status"),
        ("/settings", "/status"),
        ("/session", "/status"),
        ("/reset", "/new"),
        ("/new-chat", "/new"),
        ("/r", "/resume"),
        ("/load", "/resume"),
        ("/sessions", "/resume"),
        ("/save", "/export"),
        ("/transcript", "/export"),
        ("/export-chat", "/export"),
        ("/perms", "/permissions"),
        ("/approval", "/permissions"),
        ("/approvals", "/permissions"),
        ("/approval-mode", "/permissions"),
        ("/runtime", "/harness"),
        ("/backend", "/harness"),
        ("/harness-mode", "/harness"),
        ("/cls", "/clear"),
        ("/compress", "/compact"),
        ("/summarize", "/compact"),
        ("/rev", "/review"),
        ("/review-changes", "/review"),
        ("/d", "/diff"),
        ("/changes", "/diff"),
        ("/git-diff", "/diff"),
        ("/cwd", "/pwd"),
        ("/dir", "/pwd"),
        ("/directory", "/pwd"),
        ("/chdir", "/cd"),
        ("/exit", "/quit"),
        ("/q", "/quit"),
        ("/close", "/quit"),
    ],
)
def test_command_aliases(alias: str, canonical: str) -> None:
    resolved = resolve_command(alias)
    assert resolved is not None
    assert resolved.name == canonical
    parsed = parse_command(alias if alias.startswith("/") else "/" + alias)
    assert parsed.known
    assert parsed.name == canonical[1:]
    assert parsed.spec == resolved
    assert parsed.alias_of == canonical
    assert parsed.is_alias


def test_command_alias_case_insensitive_and_slash_optional_for_resolution() -> None:
    assert resolve_command("EFFORT") == resolve_command("/effort")
    parsed = parse_command("  /EfFoRt   HIGH  ")
    assert parsed.known
    assert parsed.name == "effort"
    assert parsed.args == "HIGH"


def test_parse_command_args_argv_inline_args_and_whitespace() -> None:
    parsed = parse_command("/effort   high   extra  ")
    assert parsed.is_slash_command
    assert parsed.known
    assert parsed.name == "effort"
    assert parsed.invoked_name == "effort"
    assert parsed.args == "high   extra"
    assert parsed.inline_args == "high   extra"
    assert parsed.args_list == ["high", "extra"]
    assert parsed.argv == ("high", "extra")
    assert parsed.has_inline_args
    assert parse_command("/effort").args == ""
    assert parse_command("/effort").argv == ()
    assert not parse_command("/effort").has_inline_args
    assert parse_command("/effort\t high").args == "high"
    assert parse_command("/model gpt-4o@high").args == "gpt-4o@high"
    assert parse_command("/model gpt-4o --effort high").argv == ("gpt-4o", "--effort", "high")
    assert parse_command("/model gpt-4o --effort=high").argv == ("gpt-4o", "--effort=high")
    assert parse_command('/export "my file.md"').argv == ("my file.md",)
    assert parse_command("/export 'my file.md'").args == "'my file.md'"
    assert parse_command("/cd ~/My\\ Documents").argv == ("~/My Documents",)
    assert parse_command("/review auth and billing").args == "auth and billing"
    assert parse_command("/review auth and billing").argv == ("auth", "and", "billing")
    assert parse_command("/new session name").args == "session name"


def test_parse_command_quoted_args_error_is_reported_not_raised() -> None:
    parsed = parse_command('/export "unterminated')
    assert parsed.known
    assert parsed.args == '"unterminated'
    assert parsed.error
    assert parsed.argv_error
    assert parsed.argv == ('"unterminated',)


def test_parse_command_unknown_commands_and_suggestions() -> None:
    parsed = parse_command("/effrt high extra")
    assert parsed.is_slash_command
    assert not parsed.known
    assert parsed.unknown
    assert parsed.name == "effrt"
    assert parsed.invoked_name == "effrt"
    assert parsed.args == "high extra"
    assert parsed.argv == ("high", "extra")
    assert parsed.has_inline_args
    assert parsed.error and "Unknown command" in parsed.error
    assert "/help" in parsed.error
    assert "effort" in parsed.suggestions or any("effort" in item for item in parsed.suggestions)
    assert parse_command("/definitely-not-real").error
    assert parse_command("/definitely-not-real").known is False
    assert parse_command("/").known is False
    assert parse_command("/").is_slash_command
    assert parse_command("/").error
    with pytest.raises(ValueError):
        parse_command(None)  # type: ignore[arg-type]


def test_parse_command_ordinary_prose_is_not_unknown_slash_command() -> None:
    parsed = parse_command("hello /effort high")
    assert not parsed.is_slash_command
    assert not parsed.known
    assert parsed.error is None
    assert parsed.args == ""
    assert parse_command("").is_slash_command is False


def test_render_help_lists_required_commands_aliases_args_and_inline_examples() -> None:
    help_text = render_help()
    for command in REQUIRED_COMMANDS:
        assert command in help_text
    assert "Aliases" in help_text
    assert "Args" in help_text
    assert "/reasoning" in help_text
    assert "/multiagents" in help_text
    assert "[level]" in help_text
    assert "[name[@effort]]" in help_text
    assert "[file]" in help_text
    assert "[path]" in help_text
    assert "/effort high" in help_text
    assert "Unknown `/commands`" in help_text
    for level in EffortLevel:
        assert level.value in help_text
    assert PROVIDER_PASSTHROUGH_NOTE in help_text
    assert PROVIDER_PASSTHROUGH_NOTE.lower().find("not verified") >= 0 or "not verify" in PROVIDER_PASSTHROUGH_NOTE.lower()


def test_render_help_query_alias_unknown_and_custom_commands() -> None:
    effort_help = render_help("effort")
    assert "/effort" in effort_help
    assert "| `/model`" not in effort_help  # no unrelated commands in table
    assert "/reasoning" in effort_help
    alias_help = render_help("/reasoning")
    assert alias_help.startswith("# Help: `/effort`") or "`/effort`" in alias_help
    unknown = render_help("definitely-not-real")
    assert "Unknown command" in unknown
    assert "/effort" in unknown  # full help follows
    custom = render_help(commands=[SlashCommandSpec("/hello", "say hello", aliases=("hi",), args="[name]")])
    assert "/hello" in custom
    assert "/hi" in custom
    assert "| `/effort`" not in custom


def test_format_status_renders_configuration_and_honesty_and_redacts_secrets() -> None:
    rendered = format_status(
        {
            "model": "gpt-4o",
            "effort": "x-high",
            "permissions": "read-only",
            "harness": "native",
            "cwd": "/tmp/project",
            "session_id": "abc123",
            "messages": 4,
            "tools": "enabled",
            "base_url": "http://localhost:11434/v1",
            "provider": "openai-compatible",
            "version": "0.1.0",
            "api_key": "super-secret",
            "subagents": {"concurrency": 8, "read_only": True},
        }
    )
    assert rendered.startswith("## Session status")
    assert "gpt-4o" in rendered
    assert "Extra high (xhigh)" in rendered
    assert "read-only" in rendered
    assert "native" in rendered
    assert "/tmp/project" in rendered
    assert "abc123" in rendered
    assert "http://localhost:11434/v1" in rendered
    assert "super-secret" not in rendered
    assert "configured (value hidden)" in rendered
    assert PROVIDER_PASSTHROUGH_NOTE in rendered
    lowered = rendered.lower()
    assert "not verified" in lowered or "not verify" in lowered
    assert "honors it" in lowered or "honoring it" in lowered or "honors" in lowered


def test_format_status_aliases_overrides_model_selection_and_empty() -> None:
    rendered = format_status(
        {"model": "gpt-4o", "reasoning_effort": "high", "approval_mode": "ask"},
        permissions="auto",
    )
    assert "Reasoning effort" in rendered
    assert "High (high)" in rendered
    assert "auto" in rendered
    selected = format_status(ModelWithEffort("gpt-4o", "high", supports_reasoning_effort=True))
    assert "gpt-4o" in selected
    assert "High (high)" in selected
    model_style = format_status({"model": ModelWithEffort("gpt-4o", "low")})
    assert "Low (low)" in model_style
    embedded = format_status({"model": "gpt-4o@high"})
    assert "gpt-4o" in embedded
    assert "High (high)" in embedded
    empty = format_status()
    assert "No session data provided" in empty
    with pytest.raises(ValueError):
        format_status({"effort": "invalid"})


# --------------------------------- Subagents --------------------------------


def test_subagent_effort_config_defaults_read_only_roles_output_destination() -> None:
    config = SubagentEffortConfig()
    assert config.effort is EffortLevel.MEDIUM
    assert config.concurrency == RECOMMENDED_SUBAGENT_CONCURRENCY == 8
    assert config.roles == DEFAULT_SUBAGENT_ROLES
    assert len(config.roles) >= 1
    assert config.read_only is True
    assert config.permissions == "read-only"
    assert config.output_destination == "subagent-results.md"
    assert SubagentEffortConfig.RECOMMENDED_CONCURRENCY == 8
    assert SubagentEffortConfig.MIN_CONCURRENCY == 1
    assert SubagentEffortConfig.MAX_CONCURRENCY == 32
    assert MIN_SUBAGENT_CONCURRENCY == 1
    assert MAX_SUBAGENT_CONCURRENCY == 32
    assert RECOMMENDED_SUBAGENT_CONCURRENCY == 8


def test_subagent_effort_config_custom_effort_roles_output_destination_and_serialization(tmp_path: Path) -> None:
    output = tmp_path / "reports" / "agents.md"
    config = SubagentEffortConfig(
        effort="x-high",
        concurrency=32,
        roles=("reviewer", "tester", "researcher"),
        read_only=False,
        output_destination=output,
    )
    assert config.effort is EffortLevel.XHIGH
    assert config.roles == ("reviewer", "tester", "researcher")
    assert config.read_only is False
    assert config.output_destination == str(output)
    assert SubagentEffortConfig(roles="reviewer, tester").roles == ("reviewer", "tester")  # type: ignore[arg-type]
    persisted = serialize_subagent_config(config)
    assert persisted == {
        "effort": "xhigh",
        "concurrency": 32,
        "roles": ["reviewer", "tester", "researcher"],
        "read_only": False,
        "output_destination": str(output),
    }
    assert json.dumps(config.serialize())
    assert config.serialize() == persisted


@pytest.mark.parametrize("concurrency", [1, 2, 8, 16, 31, 32])
def test_concurrency_validation_accepts_inclusive_range_1_to_32(concurrency: int) -> None:
    assert validate_concurrency(concurrency) == concurrency
    assert SubagentEffortConfig(concurrency=concurrency).concurrency == concurrency


@pytest.mark.parametrize(
    "invalid",
    [-100, -1, 0, 33, 34, 100, 1.5, 8.0, "8", "1", "32", None, True, False, [], {}],
)
def test_concurrency_validation_rejects_invalid_values(invalid: object) -> None:
    with pytest.raises(ValueError):
        validate_concurrency(invalid)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SubagentEffortConfig(concurrency=invalid)  # type: ignore[arg-type]


def test_concurrency_validation_recommended_is_8_not_only_boundary() -> None:
    assert validate_concurrency(RECOMMENDED_SUBAGENT_CONCURRENCY) == 8
    assert RECOMMENDED_SUBAGENT_CONCURRENCY == 8
    assert RECOMMENDED_SUBAGENT_CONCURRENCY != MIN_SUBAGENT_CONCURRENCY
    assert RECOMMENDED_SUBAGENT_CONCURRENCY != MAX_SUBAGENT_CONCURRENCY
    with pytest.raises(ValueError, match="1"):
        validate_concurrency(0)
    with pytest.raises(ValueError, match="32"):
        validate_concurrency(33)


@pytest.mark.parametrize(
    "roles",
    [
        [],
        [""],
        ["reviewer", ""],
        ["reviewer", "   "],
        ["reviewer", "reviewer"],
        ["Reviewer", "reviewer"],
        [1],
        [None],
        "reviewer,,tester",
        "reviewer, reviewer",
    ],
)
def test_roles_validation_rejects_empty_duplicate_and_invalid_roles(roles: object) -> None:
    with pytest.raises(ValueError):
        validate_roles(roles)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SubagentEffortConfig(roles=roles)  # type: ignore[arg-type]


def test_roles_validation_strips_names_and_rejects_invalid_effort_and_read_only() -> None:
    assert validate_roles([" reviewer ", "tester", "docs"]) == ("reviewer", "tester", "docs")
    assert validate_roles("reviewer, tester") == ("reviewer", "tester")
    assert SubagentEffortConfig(roles=["reviewer"]).roles == ("reviewer",)
    with pytest.raises(ValueError):
        SubagentEffortConfig(effort="not-real")
    with pytest.raises(ValueError):
        SubagentEffortConfig(read_only="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SubagentEffortConfig(output_destination="")
    with pytest.raises(ValueError):
        SubagentEffortConfig(output_destination="   ")
    with pytest.raises(ValueError):
        SubagentEffortConfig(output_destination=None)  # type: ignore[arg-type]


def test_format_subagent_results_empty_and_simple_results() -> None:
    empty = format_subagent_results([], output_destination="subagent-results.md")
    assert "No subagent results." in empty
    assert "subagent-results.md" in empty
    rendered = format_subagent_results(
        [
            SubagentResult(
                role="reviewer",
                status="completed",
                output="Found one regression.",
                task="Review auth changes",
                effort="high",
                output_destination="review.md",
            ),
            {
                "role": "tester",
                "status": "failed",
                "summary": "Two checks failed.",
                "error": "pytest exited 1",
                "output_destination": "test-report.md",
            },
        ],
        output_destination="subagent-results.md",
    )
    assert rendered.startswith("## Subagent results")
    assert "Output destination" in rendered
    assert "subagent-results.md" in rendered
    assert "### 1. reviewer — completed" in rendered
    assert "Found one regression." in rendered
    assert "Review auth changes" in rendered
    assert "High (high)" in rendered
    assert "### 2. tester — failed" in rendered
    assert "Two checks failed." in rendered
    assert "pytest exited 1" in rendered
    assert "review.md" in rendered or "test-report.md" in rendered


def test_format_subagent_results_unknown_output_and_metadata_toggle() -> None:
    assert "(no output)" in format_subagent_results([{"role": "explorer"}])
    rendered = format_subagent_results(
        [{"name": "explorer", "result": {"files": 2}, "effort": "hi"}],
        include_metadata=False,
    )
    assert "explorer" in rendered
    assert '"files": 2' in rendered
    assert "Output destination" not in rendered
    with pytest.raises(ValueError):
        SubagentResult(role="", output="x")
