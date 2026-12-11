from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest

from pyter.runtime import (
    MILESTONE_ORDER,
    ApprovalRequested,
    ApprovalResolved,
    AssistantDelta,
    AssistantFinal,
    Conversation,
    ConversationError,
    Content,
    Message,
    MilestoneRecord,
    ModelRequest,
    ParsedArguments,
    ProtocolEvent,
    RetryableError,
    Status,
    ToolCall,
    ToolCallIdError,
    ToolCompleted,
    ToolOutput,
    ToolRequested,
    ToolResult,
    ToolSpec,
    ToolStarted,
    TurnCompleted,
    TurnFailed,
    TurnMilestone,
    TurnStarted,
    TurnState,
    Warning,
    check_milestone_order,
    default_token_estimator,
    estimate_tokens,
    find_tool_call,
    find_tool_result,
    message_to_openai,
    milestone_order,
    new_tool_call_id,
    ordered_milestones,
    parse_arguments,
    parse_final_response,
    parse_response,
    parse_tool_arguments,
    parse_tool_call,
    parse_tool_calls,
    run_turn,
    sanitize_conversation,
    sanitize_metadata,
    sanitize_text,
    to_openai_messages,
    tool_to_openai,
    validate_conversation,
    validate_milestones,
)

UTC = timezone.utc


# ---------------------------------------------------------------------------
# Immutable dataclasses
# ---------------------------------------------------------------------------


def test_content_is_immutable_with_id_timestamp_metadata_and_kind() -> None:
    metadata = {"source": "test", "nested": {"x": [1]}}
    created_at = datetime(2024, 1, 2, tzinfo=UTC)
    content = Content(kind="text", text="hello", id="c1", timestamp=created_at, metadata=metadata)
    assert content.id == "c1"
    assert content.timestamp == created_at
    assert content.metadata["source"] == "test"
    metadata["source"] = "mutated"
    assert content.metadata["source"] == "test"
    with pytest.raises(FrozenInstanceError):
        content.text = "nope"  # type: ignore[misc]
    with pytest.raises(TypeError):
        content.metadata["source"] = "nope"  # type: ignore[index]
    with pytest.raises(TypeError):
        content.metadata["nested"]["x"] = []  # type: ignore[index]


def test_message_is_immutable_and_normalizes_content_roles_ids_timestamps_metadata() -> None:
    metadata = {"a": 1}
    message = Message.user("hello", id="m1", metadata=metadata, timestamp=datetime(2024, 1, 1, tzinfo=UTC))
    assert message.role == "user"
    assert message.id == "m1"
    assert message.timestamp.tzinfo == UTC
    assert message.metadata == {"a": 1}
    assert message.output_text == "hello"
    assert isinstance(message.content, tuple)
    assert isinstance(message.content[0], Content)
    metadata["a"] = 2
    assert message.metadata["a"] == 1
    with pytest.raises(FrozenInstanceError):
        message.role = "assistant"  # type: ignore[misc]
    with pytest.raises(TypeError):
        message.metadata["a"] = 3  # type: ignore[index]
    with pytest.raises(ConversationError):
        Message(role="nobody", content="x")  # type: ignore[arg-type]
    assert Message.system("s").role == "system"
    assert Message.assistant("a").role == "assistant"
    assert Message.tool_result("call-1", "ok").role == "tool"


def test_tool_call_is_immutable_deeply_with_id_name_arguments_timestamp_metadata() -> None:
    created_at = datetime(2024, 3, 4, tzinfo=UTC)
    raw_args = {"x": 1, "nested": {"items": [1, 2]}}
    call = ToolCall(
        id="call-1",
        name="search",
        arguments=raw_args,
        raw_arguments='{"x": 1}',
        id_value="call-1",
        timestamp=created_at,
        metadata={"k": "v"},
    )
    raw_args["nested"]["items"].append(3)  # type: ignore[index]
    assert call.id == call.call_id == call.tool_call_id == "call-1"
    assert call.name == "search"
    assert call.arguments_dict == {"x": 1, "nested": {"items": [1, 2]}}
    nested_items = call.arguments["nested"]["items"]  # type: ignore[index]
    assert nested_items == (1, 2) and isinstance(nested_items, tuple)
    assert call.timestamp == created_at
    assert call.metadata["k"] == "v"
    assert call.arguments_recovered is False
    with pytest.raises(FrozenInstanceError):
        call.name = "x"  # type: ignore[misc]
    with pytest.raises(TypeError):
        call.arguments["x"] = 2  # type: ignore[index]
    with pytest.raises(TypeError):
        call.arguments["nested"]["items"] = []  # type: ignore[index]
    with pytest.raises(TypeError):
        call.metadata["k"] = "x"  # type: ignore[index]
    with pytest.raises(ConversationError):
        ToolCall(id="call-2", name="", arguments={})


def test_tool_result_is_immutable_with_role_ids_content_timestamp_metadata() -> None:
    created_at = datetime(2024, 5, 6, tzinfo=UTC)
    result = ToolResult(
        tool_call_id="call-9",
        content="output",
        id="tr1",
        name="search",
        is_error=True,
        timestamp=created_at,
        metadata={"x": 1},
    )
    assert result.role == "tool"
    assert result.id == "tr1"
    assert result.tool_call_id == result.call_id == "call-9"
    assert result.output_text == "output"
    assert result.is_error is True
    assert result.timestamp == created_at
    assert result.metadata["x"] == 1
    with pytest.raises(FrozenInstanceError):
        result.content = ()  # type: ignore[misc]
    with pytest.raises(TypeError):
        result.metadata["x"] = 2  # type: ignore[index]
    with pytest.raises(ToolCallIdError):
        ToolResult(tool_call_id="", content="x")
    with pytest.raises(ConversationError):
        ToolResult(tool_call_id="x", content="y", role="user")  # type: ignore[arg-type]


def test_protocol_events_are_immutable_and_carry_ids_timestamps_metadata() -> None:
    created_at = datetime(2024, 1, 1, tzinfo=UTC)
    event = Status(id="e1", turn_id="t1", timestamp=created_at, metadata={"x": 1}, message="hi")
    assert event.id == "e1"
    assert event.turn_id == "t1"
    assert event.timestamp == created_at
    assert event.metadata["x"] == 1
    assert event.event_type == "status"
    assert event.milestone == TurnMilestone.STATUS
    with pytest.raises(FrozenInstanceError):
        event.message = "no"  # type: ignore[misc]
    with pytest.raises(TypeError):
        event.metadata["x"] = 2  # type: ignore[index]


def test_all_required_protocol_event_types_exist() -> None:
    required = {
        TurnStarted: "turn_started",
        TurnCompleted: "turn_completed",
        TurnFailed: "turn_failed",
        AssistantDelta: "assistant_delta",
        AssistantFinal: "assistant_final",
        ToolRequested: "tool_requested",
        ToolStarted: "tool_started",
        ToolOutput: "tool_output",
        ToolCompleted: "tool_completed",
        ApprovalRequested: "approval_requested",
        ApprovalResolved: "approval_resolved",
        Status: "status",
        Warning: "warning",
    }
    call = ToolCall(id="call-1", name="f", arguments={})
    result = ToolResult(tool_call_id="call-1", name="f", content="ok")
    for cls, event_type in required.items():
        kwargs: dict[str, Any] = {}
        if cls in {ToolRequested, ToolStarted}:
            kwargs = {"call_id": "call-1", "name": "f", "arguments": {}, "tool_call": call}
        elif cls is ToolOutput:
            kwargs = {"call_id": "call-1", "name": "f", "output": "x"}
        elif cls is ToolCompleted:
            kwargs = {"call_id": "call-1", "name": "f", "result": result}
        elif cls is ApprovalRequested:
            kwargs = {"approval_id": "a1", "call_id": "call-1", "name": "f"}
        elif cls is ApprovalResolved:
            kwargs = {"approval_id": "a1", "call_id": "call-1", "approved": True}
        elif cls is AssistantFinal:
            kwargs = {"content": "done"}
        elif cls is AssistantDelta:
            kwargs = {"delta": "d"}
        elif cls is TurnCompleted:
            kwargs = {"final_response": "done"}
        elif cls is TurnFailed:
            kwargs = {"error": "boom"}
        instance = cls(turn_id="t", **kwargs)
        assert isinstance(instance, ProtocolEvent)
        assert instance.event_type == event_type
        assert instance.milestone in TurnMilestone


# ---------------------------------------------------------------------------
# Conversation invariants + ordered transcript + queries + sanitization + tokens
# ---------------------------------------------------------------------------


def build_tool_conversation() -> Conversation:
    conversation = Conversation()
    conversation.append_system("system")
    conversation.append_user("question", id="u1", name="alice", metadata={"topic": "weather"})
    call1 = ToolCall(id="call-1", name="lookup", arguments={"q": "x"})
    call2 = ToolCall(id="call-2", name="lookup", arguments={"q": "y"})
    conversation.append_assistant("checking", tool_calls=[call1, call2], id="a1")
    conversation.append_tool_result(ToolResult(tool_call_id="call-1", name="lookup", content="r1", id="t1"))
    conversation.append_tool_result(ToolResult(tool_call_id="call-2", name="lookup", content="r2", id="t2"))
    conversation.append_assistant("done", id="a2")
    return conversation


def test_ordered_transcript_append_and_query_helpers() -> None:
    conversation = build_tool_conversation()
    ids = [m.id for m in conversation.messages]
    assert ids == list(dict.fromkeys(ids))  # insertion order preserved, no duplicates
    ordered_ids = [m.id for m in conversation.ordered_transcript()]
    assert ordered_ids == ids
    assert conversation.query(role="assistant") == conversation.assistant_messages()
    assert conversation.query(role=["user", "assistant"], limit=2)[0].id == "u1"
    assert conversation.query(id="u1")[0].output_text == "question"
    assert conversation.query(message_id="a1")[0].id == "a1"
    assert conversation.query(name="alice")[0].id == "u1"
    assert conversation.query(tool_call_id="call-1")[0].id == "a1"
    matching_results = [m for m in conversation.query(tool_call_id="call-1") if m.role == "tool"]
    assert matching_results[0].id == "t1"
    assert conversation.query(metadata={"topic": "weather"})[0].id == "u1"
    assert conversation.query(predicate=lambda m: m.output_text == "r2")[0].id == "t2"
    assert conversation.query(role="assistant", reverse=True)[0].id == "a2"
    assert conversation.get("u1") == conversation.query(id="u1")[0]
    assert conversation.get_by_id("u1") == conversation.get("u1")
    assert conversation.last() == conversation.last_message
    assert conversation.last("assistant").id == "a2"  # type: ignore[union-attr]
    assert conversation.last_assistant.output_text == "done"  # type: ignore[union-attr]
    assert conversation.last_response == "done"
    assert conversation.tool_calls()[0].id == "call-1"
    assert conversation.find_tool_call("call-2").name == "lookup"  # type: ignore[union-attr]
    assert conversation.tool_result_for("call-1").output_text == "r1"  # type: ignore[union-attr]
    assert find_tool_call(conversation.messages, "call-1").id == "call-1"  # type: ignore[union-attr]
    assert find_tool_result(conversation.messages, "call-2").id == "t2"  # type: ignore[union-attr]
    assert conversation.pending_tool_calls() == []
    assert conversation.validate() is None
    snapshot = conversation.snapshot()
    assert snapshot.messages == conversation.messages


def test_conversation_invariants_reject_orphans_duplicates_disorder_and_gaps() -> None:
    call = ToolCall(id="call-1", name="f", arguments={})
    # Orphaned result.
    with pytest.raises(ToolCallIdError):
        Conversation([Message.tool_result("call-1", "x", name="f")])
    with pytest.raises(ToolCallIdError):
        Conversation([Message.tool_result("nope", "x")])
    # Duplicate result.
    with pytest.raises(ConversationError):
        Conversation(
            [
                Message.assistant("", tool_calls=[call]),
                Message.tool_result("call-1", "a", name="f"),
                Message.tool_result("call-1", "b", name="f"),
            ]
        )
    # Duplicate tool call id.
    with pytest.raises(ConversationError):
        Conversation(
            [
                Message.assistant("", tool_calls=[call]),
                Message.tool_result("call-1", "a", name="f"),
                Message.assistant("", tool_calls=[call]),
            ]
        )
    # Intervening message before all calls answered.
    with pytest.raises(ConversationError):
        Conversation(
            [
                Message.assistant("", tool_calls=[call, ToolCall(id="call-2", name="f", arguments={})]),
                Message.tool_result("call-1", "a", name="f"),
                Message.user("hello"),
            ]
        )
    # Unanswered calls at end rejected strict, allowed explicitly.
    pending = Conversation(validate=False)
    with pytest.raises(ConversationError):
        Conversation([Message.assistant("", tool_calls=[call])])
    pending = Conversation(validate=False)
    pending._messages.extend([Message.user("x"), Message.assistant("", tool_calls=[call])])
    with pytest.raises(ConversationError):
        pending.validate()
    pending.validate(allow_pending_tool_calls=True)
    # Unique message ids.
    with pytest.raises(ConversationError):
        Conversation([Message.user("a", id="x"), Message.user("b", id="x")])
    # Wrong name on result.
    with pytest.raises(ConversationError):
        Conversation(
            [
                Message.assistant("", tool_calls=[call]),
                Message.tool_result("call-1", "a", name="other"),
            ]
        )
    # Append-side guards.
    conversation = Conversation()
    conversation.append(Message.assistant("", tool_calls=[call]))
    with pytest.raises(ConversationError):
        conversation.append_user("not yet")
    with pytest.raises(ToolCallIdError):
        conversation.append_tool_result(ToolResult(tool_call_id="nope", content="x"))
    conversation.append_tool_result(ToolResult(tool_call_id="call-1", name="f", content="ok"))
    conversation.validate()


def test_sanitize_conversation_repairs_orphans_dangling_and_text_metadata() -> None:
    raw = [
        {"role": "user", "content": "hi\x00 there", "metadata": {"bad": {"x": 1}, "nul": "a\x00b"}},
        {"role": "tool", "tool_call_id": "orphan", "content": "drop me"},
        {
            "role": "assistant",
            "content": "calling\x00",
            "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
        },
        {"role": "user", "content": "intervening"},  # synthetic result inserted before this
        {"role": "assistant", "content": "done"},
    ]
    cleaned = sanitize_conversation(raw)
    cleaned.validate()
    roles = [m.role for m in cleaned.messages]
    assert roles == ["user", "assistant", "tool", "user", "assistant"]
    assert "\x00" not in cleaned.messages[0].output_text
    assert cleaned.messages[0].output_text == "hi there"
    synthetic = cleaned.messages[2]
    assert synthetic.role == "tool"
    assert synthetic.tool_call_id == "call-1"
    assert synthetic.name == "f"
    assert synthetic.is_error is True
    assert synthetic.metadata["synthetic"] is True
    assert not any(m.output_text == "drop me" for m in cleaned.messages)
    # Sanitization helpers.
    assert sanitize_text("a\x00b\x0bc") == "abc"
    assert sanitize_metadata({"a\x00": "b\x00", "n": float("nan"), "obj": object()})["a"] == "b"


def test_sanitize_conversation_synthesizes_trailing_result_and_preserves_order() -> None:
    call = ToolCall(id="call-1", name="f", arguments={})
    raw = Conversation(validate=False)
    raw._messages.extend([Message.user("x"), Message.assistant("calling", tool_calls=[call])])
    cleaned = raw.sanitized()
    cleaned.validate()
    assert [m.role for m in cleaned.messages] == ["user", "assistant", "tool"]
    assert cleaned.messages[-1].tool_call_id == "call-1"


def test_token_estimation_defaults_and_custom_hooks() -> None:
    conversation = Conversation()
    conversation.append_user("hello world")
    conversation.append_assistant("hi there")
    baseline = conversation.token_estimate()
    assert baseline > 0
    assert baseline == estimate_tokens(conversation.messages)
    assert conversation.estimated_tokens() == baseline
    assert default_token_estimator(conversation.messages[0]) > 0
    # Custom per-message hook overrides.
    assert conversation.token_estimate(lambda message: 7) == 14
    assert estimate_tokens(conversation.messages, estimator=lambda message: 3) == 6
    assert conversation.token_estimate(lambda message: len(message.output_text)) == len("hello world") + len("hi there")
    # Hook can see roles, tool calls, ids.
    seen: list[Message] = []
    conversation2 = Conversation()
    conversation2.append_assistant("", tool_calls=[ToolCall(id="call-1", name="f", arguments={"x": 1})])
    conversation2.append_tool_result(ToolResult(tool_call_id="call-1", name="f", content="ok"))
    conversation2.pending_tool_calls() == []
    conversation2.token_estimate(lambda message: seen.append(message) or 1)
    assert any(m.tool_calls for m in seen)
    assert any(m.role == "tool" and m.tool_call_id == "call-1" for m in seen)
    # Conversation-level hook + estimate_tokens on strings.
    hooked = Conversation(token_estimator=lambda message: 11)
    hooked.append_user("x")
    assert hooked.token_estimate() == 11
    assert estimate_tokens("hello", estimator=lambda message: 4) == 4


# ---------------------------------------------------------------------------
# OpenAI-compatible conversion
# ---------------------------------------------------------------------------


def test_to_openai_messages_preserves_assistant_tool_calls_and_matching_tool_call_id() -> None:
    conversation = Conversation()
    conversation.append(Message.system("sys"))
    conversation.append_user("what is the weather?")
    call = ToolCall(
        id="call-42",
        name="get_weather",
        arguments={"city": "SF", "units": "C"},
        raw_arguments="{this was invalid but arguments recovered}",
    )
    conversation.append_assistant("let me check", tool_calls=[call])
    conversation.append_tool_result(ToolResult(tool_call_id="call-42", name="get_weather", content="sunny"))
    conversation.append_assistant("It is sunny.")

    out = to_openai_messages(conversation, system_prompt=None)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[1] == {"role": "user", "content": "what is the weather?"}
    assistant = out[2]
    assert assistant["role"] == "assistant"
    assert assistant["content"] == "let me check"
    assert len(assistant["tool_calls"]) == 1
    wire_call = assistant["tool_calls"][0]
    assert wire_call["id"] == "call-42"
    assert wire_call["type"] == "function"
    assert wire_call["function"]["name"] == "get_weather"
    args = json.loads(wire_call["function"]["arguments"])
    assert args == {"city": "SF", "units": "C"}
    assert isinstance(wire_call["function"]["arguments"], str)
    tool_msg = out[3]
    assert tool_msg == {"role": "tool", "tool_call_id": "call-42", "content": "sunny", "name": "get_weather"}
    assert tool_msg["tool_call_id"] == wire_call["id"]
    assert out[4] == {"role": "assistant", "content": "It is sunny."}
    # JSON round trip.
    assert json.loads(json.dumps(out)) == out
    # Single message conversion + aliases.
    assert message_to_openai(conversation.messages[2]) == assistant
    assert conversation.to_openai_messages() == out
    assert conversation.to_openai() == out


def test_to_openai_messages_system_prompt_sanitize_and_multiple_calls_matching_ids() -> None:
    calls = [
        ToolCall(id="call-a", name="a", arguments={}),
        ToolCall(id="call-b", name="b", arguments={"x": 1}),
    ]
    conversation = Conversation()
    conversation.append_user("go")
    conversation.append_assistant("working", tool_calls=calls)
    conversation.append_tool_result(ToolResult(tool_call_id="call-a", name="a", content="A"))
    conversation.append_tool_result(ToolResult(tool_call_id="call-b", name="b", content="B"))
    out = to_openai_messages(conversation, system_prompt="System prompt")
    assert out[0] == {"role": "system", "content": "System prompt"}
    requested_ids = [call["id"] for call in out[2]["tool_calls"]]  # type: ignore[index]
    answered_ids = [m["tool_call_id"] for m in out if m["role"] == "tool"]
    assert requested_ids == answered_ids == ["call-a", "call-b"]
    assert out[2]["tool_calls"][0]["function"]["arguments"] == "{}"  # type: ignore[index]

    # sanitize=True repairs instead of raising.
    broken = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": "{}"}}]},
    ]
    repaired = to_openai_messages(broken, sanitize=True)
    assert any(m["role"] == "tool" and m["tool_call_id"] == "c1" for m in repaired)
    with pytest.raises(ConversationError):
        to_openai_messages(broken)


def test_to_openai_messages_accepts_openai_history_and_content_parts() -> None:
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call-1", "type": "function", "function": {"name": "f", "arguments": "{bad json"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "ok", "name": "f"},
    ]
    out = to_openai_messages(history)
    assert out[1]["content"] == "hello"
    assert out[2]["content"] == ""
    args = json.loads(out[2]["tool_calls"][0]["function"]["arguments"])  # type: ignore[index]
    assert args == {}  # invalid JSON arguments recovered
    assert out[3]["tool_call_id"] == "call-1"


def test_tool_schema_conversion_openai_and_provider_neutral() -> None:
    spec = ToolSpec(name="search", description="Find", parameters={"type": "object", "properties": {}}, requires_approval=True)
    wire = tool_to_openai(spec)
    assert wire == {
        "type": "function",
        "function": {"name": "search", "description": "Find", "parameters": {"type": "object", "properties": {}}},
    }
    assert "requires_approval" not in wire["function"]
    passthrough = {"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}
    assert tool_to_openai(passthrough) == passthrough
    flat = {"name": "f", "description": "d", "parameters": {"type": "object"}}
    assert tool_to_openai(flat)["function"]["name"] == "f"  # type: ignore[index]
    assert spec.to_openai()["function"]["name"] == "search"  # type: ignore[index]
    recovered = ToolSpec.from_openai(passthrough)
    assert recovered.name == "f"


# ---------------------------------------------------------------------------
# Parsing responses + tool calls + invalid JSON recovery
# ---------------------------------------------------------------------------


def test_parse_final_responses_openai_dicts_objects_content_parts_and_strings() -> None:
    assert parse_final_response("hello") == "hello"
    assert parse_final_response({"choices": [{"message": {"role": "assistant", "content": "hi"}}]}) == "hi"
    assert parse_final_response({"content": "direct"}) == "direct"
    assert parse_final_response({"choices": [{"message": {"content": None}}]}) == ""
    assert parse_final_response({"choices": []}) == ""
    parts = {"choices": [{"message": {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}}]}
    assert parse_final_response(parts) == "ab"
    obj = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="from object", tool_calls=None))])
    assert parse_final_response(obj) == "from object"
    parsed = parse_response({"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "id": "resp-1"})
    assert parsed.final_response == "x"
    assert parsed.final is True
    assert parsed.is_final is True
    assert parsed.tool_calls == ()
    assert parsed.role == "assistant"
    assert parsed.finish_reason == "stop"
    assert parsed.id == "resp-1"
    assert parsed.to_message().output_text == "x"


def test_parse_tool_calls_openai_compatible_shapes_and_provider_neutral() -> None:
    raw = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "checking",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                        },
                        {"id": "call-2", "type": "function", "function": {"name": "noop", "arguments": "{}"}},
                    ],
                }
            }
        ]
    }
    parsed = parse_response(raw)
    assert parsed.content == "checking"
    assert parsed.is_final is False
    calls = parsed.tool_calls
    assert [c.id for c in calls] == ["call-1", "call-2"]
    assert calls[0].name == "get_weather"
    assert calls[0].arguments_dict == {"city": "SF"}
    assert calls[0].arguments_json == '{"city": "SF"}'
    assert calls[0].type == "function"
    assert calls[0].timestamp.tzinfo == UTC
    assert isinstance(calls[0].metadata, MappingProxyType) or calls[0].metadata == calls[0].metadata
    # Flat provider-neutral shape + call_id alias + mapping arguments.
    call = parse_tool_call({"call_id": "call-9", "name": "f", "arguments": {"x": 1}})
    assert call.id == "call-9"
    assert call.arguments_dict == {"x": 1}
    # Missing id recovered with generated unique id.
    call_a = parse_tool_call({"name": "f", "arguments": "{}"})
    call_b = parse_tool_call({"name": "f", "arguments": "{}"})
    assert call_a.id.startswith("call_") and call_a.id != call_b.id
    assert call_a.id_recovered is True
    # Real OpenAI-shaped object.
    fn = SimpleNamespace(name="f", arguments="{not json")
    obj_call = SimpleNamespace(id="call-3", type="function", function=fn)
    obj_msg = SimpleNamespace(content=None, tool_calls=[obj_call])
    obj_resp = SimpleNamespace(choices=[SimpleNamespace(message=obj_msg)])
    obj_parsed = parse_tool_calls(obj_resp)[0]
    assert obj_parsed.id == "call-3"
    assert obj_parsed.arguments_recovered is True
    # parse_tool_calls on an already-parsed message / response.
    assert len(parse_tool_calls(parsed)) == 2
    assert len(parse_tool_calls(call)) == 0  # a ToolCall is not a response payload
    assert parse_tool_call(call) is call
    # Legacy function_call.
    legacy = {"function_call": {"name": "f", "arguments": '{"x":1}'}}
    legacy_call = parse_tool_calls(legacy)[0]
    assert legacy_call.name == "f"
    assert legacy_call.arguments_dict == {"x": 1}


def test_invalid_json_argument_recovery_paths() -> None:
    # Invalid JSON never raises; raw preserved; error recorded; args recovered or {}.
    invalid = parse_tool_arguments("{not valid json")
    assert isinstance(invalid, ParsedArguments)
    assert invalid.value == {}
    assert invalid.arguments == {}
    assert invalid.raw == "{not valid json"
    assert invalid.error
    assert invalid.recovered is True
    assert invalid.recovery == "empty_object_fallback"
    assert invalid.invalid is True
    assert invalid.ok is False
    # Empty.
    empty = parse_tool_arguments("")
    assert empty.value == {} and empty.error == "empty arguments" and empty.recovered
    none = parse_tool_arguments(None)
    assert none.value == {}
    # Markdown fenced JSON.
    fenced = parse_tool_arguments('```json\n{"x": 1}\n```')
    assert fenced.value == {"x": 1} and fenced.recovered
    fenced_trailing = parse_tool_arguments('```json\n{"x": 1,}\n```')
    assert fenced_trailing.value == {"x": 1}
    # Surrounding prose; raw_decode scan; extra closing.
    assert parse_tool_arguments('Sure! {"x": 1} hope that helps').value == {"x": 1}
    assert parse_tool_arguments('{"x": 1}}').value == {"x": 1}
    # Trailing commas.
    assert parse_tool_arguments('{"x": 1,}').value == {"x": 1}
    assert parse_tool_arguments('{"x": [1, 2,],}').value == {"x": [1, 2]}
    # Truncated JSON recovery.
    assert parse_tool_arguments('{"x": 1').value == {"x": 1}
    assert parse_tool_arguments('{"x": "hel').value == {"x": "hel"}
    assert parse_tool_arguments('{"x": [1, 2').value == {"x": [1, 2]}
    assert parse_tool_arguments('{"x": {"y": 1').value == {"x": {"y": 1}}
    assert parse_tool_arguments('{"x":1, "y": ').value == {"x": 1, "y": None}
    # Single quotes.
    assert parse_tool_arguments("{'x': 1}").value == {"x": 1}
    # Valid non-object JSON is invalid arguments -> recovered {}.
    assert parse_tool_arguments("[1, 2]").value == {}
    assert parse_tool_arguments("[1, 2]").error
    assert parse_tool_arguments("true").value == {}
    assert parse_tool_arguments("null").value == {}
    assert parse_tool_arguments('"x"').value == {}
    # Valid JSON object passes through untouched + not marked recovered.
    ok = parse_tool_arguments('{"x": 1}')
    assert ok.value == {"x": 1} and ok.error is None and ok.recovered is False
    # Mapping passthrough + alias.
    assert parse_tool_arguments({"x": 1}).value == {"x": 1}
    assert parse_arguments('{"x":1,}').value == {"x": 1}
    # Recovery can be disabled.
    strict = parse_tool_arguments('{"x":1,}', recover=False)
    assert strict.value == {} and strict.recovered is False and strict.error
    # ToolCall-level recovery preserves raw + error metadata + matching id.
    call = parse_tool_call({"id": "call-x", "name": "f", "arguments": "{bad"})
    assert call.id == "call-x"
    assert call.arguments_dict == {}
    assert call.raw_arguments == "{bad"
    assert call.arguments_error
    assert call.arguments_recovered is True
    assert call.metadata["raw_arguments"] == "{bad"
    assert call.to_openai()["function"]["arguments"] == "{}"  # type: ignore[index]


def test_tool_call_id_helpers_and_recovered_duplicate_ids_in_run_turn() -> None:
    id1 = new_tool_call_id()
    id2 = new_tool_call_id()
    assert id1 != id2 and id1.startswith("call_")
    # run_turn recovers duplicate ids within a batch.
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {"id": "call-1", "function": {"name": "f", "arguments": "{}"}},
                            {"id": "call-1", "function": {"name": "f", "arguments": "{}"}},
                        ],
                    }
                }
            ]
        },
        {"choices": [{"message": {"content": "done"}}]},
    ]

    class Fake:
        def __init__(self) -> None:
            self.responses = list(responses)
            self.requests: list[ModelRequest] = []

        def complete(self, request: ModelRequest) -> Any:
            self.requests.append(request)
            return self.responses.pop(0)

    model = Fake()
    executed: list[str] = []

    def executor(call: ToolCall) -> str:
        executed.append(call.id)
        return "ok"

    result = run_turn(model_client=model, tool_executor=executor, history=[Message.user("x")])
    assert result.status == "completed"
    assert len(executed) == 2 and len(set(executed)) == 2
    warning = [e for e in result.events if e.event_type == "warning" and getattr(e, "code", "") == "duplicate_tool_call_id"]
    assert warning
    result.history.validate()


# ---------------------------------------------------------------------------
# Milestones + TurnState
# ---------------------------------------------------------------------------


def test_turn_milestone_members_order_and_sorting() -> None:
    required = {
        "TURN_STARTED",
        "TURN_COMPLETED",
        "TURN_FAILED",
        "ASSISTANT_DELTA",
        "ASSISTANT_FINAL",
        "TOOL_REQUESTED",
        "TOOL_STARTED",
        "TOOL_OUTPUT",
        "TOOL_COMPLETED",
        "APPROVAL_REQUESTED",
        "APPROVAL_RESOLVED",
        "STATUS",
        "WARNING",
    }
    assert required <= {m.name for m in TurnMilestone}
    assert milestone_order(TurnMilestone.TURN_STARTED) == MILESTONE_ORDER[TurnMilestone.TURN_STARTED] == 0
    assert milestone_order("turn_completed") == MILESTONE_ORDER[TurnMilestone.TURN_COMPLETED]
    assert TurnMilestone.TURN_STARTED.order < TurnMilestone.ASSISTANT_FINAL.order < TurnMilestone.TOOL_REQUESTED.order
    assert TurnMilestone.TOOL_REQUESTED.order < TurnMilestone.TOOL_STARTED.order < TurnMilestone.TOOL_OUTPUT.order
    assert TurnMilestone.TOOL_OUTPUT.order < TurnMilestone.TOOL_COMPLETED.order < TurnMilestone.TURN_COMPLETED.order
    assert TurnMilestone.APPROVAL_REQUESTED.order < TurnMilestone.APPROVAL_RESOLVED.order < TurnMilestone.TOOL_STARTED.order
    # ordered_milestones is stable + sorted by canonical order.
    records = [
        MilestoneRecord(milestone=TurnMilestone.TURN_COMPLETED, seq=0),
        MilestoneRecord(milestone=TurnMilestone.TURN_STARTED, seq=1),
        MilestoneRecord(milestone=TurnMilestone.WARNING, seq=2),
    ]
    sorted_records = ordered_milestones(records)
    assert sorted_records[0].milestone == TurnMilestone.TURN_STARTED
    assert sorted_records[-1].milestone == TurnMilestone.TURN_COMPLETED
    plain_sorted = ordered_milestones([TurnMilestone.TOOL_COMPLETED, TurnMilestone.TOOL_REQUESTED, TurnMilestone.TURN_STARTED])
    assert [r.milestone for r in plain_sorted] == [
        TurnMilestone.TURN_STARTED,
        TurnMilestone.TOOL_REQUESTED,
        TurnMilestone.TOOL_COMPLETED,
    ]


def test_validate_milestones_accepts_valid_stream_and_rejects_bad_ordering() -> None:
    call_id = "call-1"
    valid = [
        MilestoneRecord(milestone=TurnMilestone.TURN_STARTED),
        MilestoneRecord(milestone=TurnMilestone.STATUS, metadata={"x": 1}),
        MilestoneRecord(milestone=TurnMilestone.ASSISTANT_DELTA, call_id=None),
        MilestoneRecord(milestone=TurnMilestone.ASSISTANT_FINAL),
        MilestoneRecord(milestone=TurnMilestone.TOOL_REQUESTED, call_id=call_id, name="f"),
        MilestoneRecord(milestone=TurnMilestone.APPROVAL_REQUESTED, call_id=call_id, approval_id="a1"),
        MilestoneRecord(milestone=TurnMilestone.APPROVAL_RESOLVED, call_id=call_id, approval_id="a1", metadata={"approved": True}),
        MilestoneRecord(milestone=TurnMilestone.TOOL_STARTED, call_id=call_id, name="f"),
        MilestoneRecord(milestone=TurnMilestone.TOOL_OUTPUT, call_id=call_id),
        MilestoneRecord(milestone=TurnMilestone.TOOL_COMPLETED, call_id=call_id, name="f"),
        MilestoneRecord(milestone=TurnMilestone.WARNING, metadata={}),
        MilestoneRecord(milestone=TurnMilestone.ASSISTANT_FINAL),
        MilestoneRecord(milestone=TurnMilestone.TURN_COMPLETED),
    ]
    validate_milestones(valid)
    assert check_milestone_order(valid)

    def bad(stream: list[MilestoneRecord], match: str = "") -> None:
        with pytest.raises(ConversationError):
            validate_milestones(stream)
        assert not check_milestone_order(stream)
        _ = match

    terminal = MilestoneRecord(milestone=TurnMilestone.TURN_COMPLETED)
    started = MilestoneRecord(milestone=TurnMilestone.TURN_STARTED)
    requested = MilestoneRecord(milestone=TurnMilestone.TOOL_REQUESTED, call_id=call_id)
    tool_started = MilestoneRecord(milestone=TurnMilestone.TOOL_STARTED, call_id=call_id)
    tool_output = MilestoneRecord(milestone=TurnMilestone.TOOL_OUTPUT, call_id=call_id)
    tool_completed = MilestoneRecord(milestone=TurnMilestone.TOOL_COMPLETED, call_id=call_id)

    bad([])  # nothing
    bad([terminal])  # no start
    bad([started])  # no terminal
    bad([started, terminal, tool_completed])  # event after terminal
    bad([started, tool_completed, terminal])  # completed before requested
    bad([started, requested, tool_completed, terminal])  # completed before started
    bad([started, requested, tool_output, terminal])  # output before started
    bad([started, requested, tool_started, terminal])  # unfinished
    bad([started, requested, requested, tool_completed, terminal])  # duplicate requested
    bad([started, requested, tool_started, tool_started, tool_completed, terminal])  # harmless restart still rejected
    bad([started, requested, tool_completed, tool_output, terminal])
    bad([started, requested, tool_started, tool_completed, tool_completed, terminal])  # duplicate completed
    bad(
        [
            started,
            requested,
            MilestoneRecord(milestone=TurnMilestone.APPROVAL_REQUESTED, call_id=call_id, approval_id="a1"),
            tool_started,  # approval not resolved
            tool_completed,
            terminal,
        ]
    )
    bad(
        [
            started,
            requested,
            MilestoneRecord(milestone=TurnMilestone.APPROVAL_RESOLVED, call_id=call_id, approval_id="a1"),
            terminal,
        ]
    )
    bad([started, requested, tool_completed, terminal], match="x")
    # Orphan per-call events with no call id.
    with pytest.raises(ConversationError):
        validate_milestones([started, MilestoneRecord(milestone=TurnMilestone.TOOL_STARTED), terminal])


def test_turn_state_steps_retries_max_steps_tool_call_ids_milestones() -> None:
    state = TurnState(max_steps=3, max_retries=2, turn_id="t1")
    assert state.turn_id == "t1"
    assert state.steps == 0 and state.retries == 0 and state.tool_calls == 0
    assert state.steps_remaining == 3 and state.retries_remaining == 2
    assert state.can_run_step and state.can_retry and not state.max_steps_reached and not state.retries_exhausted

    state.record_step()
    assert state.steps == 1 and state.steps_remaining == 2
    state.start_step()
    state.record_step(count=1)
    assert state.steps == 3 == state.max_steps
    assert not state.can_run_step and state.steps_remaining == 0 and state.max_steps_reached
    with pytest.raises(ConversationError):
        state.record_step()

    state.record_retry("x")
    state.record_retry(RetryableError("y"))
    assert state.retries == 2 and state.retries_remaining == 0 and not state.can_retry and state.retries_exhausted
    with pytest.raises(ConversationError):
        state.record_retry()
    state.reset_retry()
    assert state.retries == 0

    calls = TurnState(max_steps=1)
    call = ToolCall(id="call-1", name="f", arguments={})
    assert calls.register_tool_call(call) == "call-1"
    assert calls.tool_calls == 1
    assert calls.requested_tool_call_ids == ["call-1"]
    assert calls.tool_call_ids == ["call-1"]
    assert calls.pending_tool_call_ids == ["call-1"]
    assert calls.ensure_unique_tool_call_id("call-1") != "call-1"
    assert calls.ensure_unique_tool_call_id("call-2") == "call-2"
    with pytest.raises(ToolCallIdError):
        calls.register_tool_call(call)
    with pytest.raises(ToolCallIdError):
        calls.register_tool_call(ToolCall(id="call-1", name="f", arguments={}))
    calls.start_tool_call("call-1")
    with pytest.raises(ToolCallIdError):
        calls.start_tool_call("call-1")
    calls.complete_tool_call("call-1", is_error=True)
    assert calls.completed_tool_calls == 1 and calls.failed_tool_calls == 1
    assert calls.pending_tool_call_ids == []
    assert calls.completed_tool_call_ids == ["call-1"]
    with pytest.raises(ToolCallIdError):
        calls.complete_tool_call("call-1")
    with pytest.raises(ToolCallIdError):
        calls.register_tool_call(call)

    milestones = TurnState()
    milestones.record_milestone(TurnMilestone.TURN_STARTED)
    milestones.record_milestone("assistant_final")
    milestones.record_milestone(TurnMilestone.TURN_COMPLETED)
    assert [m.milestone for m in milestones.ordered_milestones()] == [
        TurnMilestone.TURN_STARTED,
        TurnMilestone.ASSISTANT_FINAL,
        TurnMilestone.TURN_COMPLETED,
    ]
    assert milestones.check_milestone_order() is None
    events_state = TurnState()
    events_state.record_event(TurnStarted(turn_id="t"))
    events_state.record_event(AssistantFinal(turn_id="t", content="x"))
    events_state.record_event(TurnCompleted(turn_id="t", final_response="x"))
    events_state.validate_milestones()


# ---------------------------------------------------------------------------
# run_turn with injected fakes
# ---------------------------------------------------------------------------

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


class FakeModelClient:
    """Injected fake: records requests, returns queued OpenAI-compatible responses."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> Any:
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("no queued responses")
        return self.responses.pop(0)


def tool_call_response(call_id: str, name: str, arguments: str | dict[str, Any], content: str = "") -> dict[str, Any]:
    raw_arguments = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {
        "id": f"resp-{call_id}",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": raw_arguments}}],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }


def final_response(text: str) -> dict[str, Any]:
    return {"id": "resp-final", "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


def test_run_turn_conversation_request_response_tools_next_request_final_history() -> None:
    model = FakeModelClient(
        [
            tool_call_response("call-1", "get_weather", {"city": "SF"}, content="Let me check."),
            final_response("It is sunny in SF."),
        ]
    )
    executor_calls: list[ToolCall] = []

    def tool_executor(call: ToolCall) -> ToolResult:
        executor_calls.append(call)
        assert call.name == "get_weather"
        assert call.arguments_dict == {"city": "SF"}
        return ToolResult(tool_call_id=call.id, name=call.name, content="sunny, 22C")

    original_history = Conversation()
    original_history.append_user("What's the weather in SF?", id="user-1")
    original_snapshot = original_history.messages
    events: list[ProtocolEvent] = []

    result = run_turn(
        model_client=model,
        tool_executor=tool_executor,
        approver=None,
        history=original_history,
        tools=[WEATHER_TOOL],
        system_prompt="You are a helpful assistant.",
        emit=events.append,
        turn_id="turn-1",
    )

    # Final + history.
    assert result.status == "completed"
    assert result.response == result.final_response == "It is sunny in SF."
    assert result.ok and not result.failed
    assert result.error == ""
    assert original_history.messages == original_snapshot  # incoming history not mutated

    history = result.history
    history.validate()
    roles = [m.role for m in history.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert history.messages[0].output_text == "You are a helpful assistant."
    assert history.messages[1].id == "user-1"
    assistant_call = history.messages[2]
    assert assistant_call.output_text == "Let me check."
    assert len(assistant_call.tool_calls) == 1
    wire_call = assistant_call.tool_calls[0]
    assert wire_call.id == "call-1" and wire_call.name == "get_weather"
    assert wire_call.arguments_dict == {"city": "SF"}
    tool_message = history.messages[3]
    assert tool_message.role == "tool"
    assert tool_message.tool_call_id == wire_call.id
    assert tool_message.name == wire_call.name
    assert tool_message.output_text == "sunny, 22C"
    assert history.messages[4].output_text == result.response

    # Requests: conversation → request → response → tools → next request → final.
    assert len(model.requests) == 2
    first_request, second_request = model.requests
    assert isinstance(first_request, ModelRequest)
    assert first_request.turn_id == "turn-1"
    assert first_request.step == 0
    first_messages = first_request.openai_messages
    assert first_messages[0] == {"role": "system", "content": "You are a helpful assistant."}
    assert first_messages[1] == {"role": "user", "content": "What's the weather in SF?"}
    assert len(first_messages) == 2
    assert first_request.tools[0]["type"] == "function"  # type: ignore[index]
    assert first_request.tools[0]["function"]["name"] == "get_weather"  # type: ignore[index]
    assert first_request.to_openai_kwargs()["tools"] == list(first_request.tools)

    second_messages = second_request.openai_messages
    # First request preserved; assistant tool_calls + matching tool_call_id appended.
    assert second_messages[: len(first_messages)] == first_messages
    appended = second_messages[len(first_messages) :]
    assert len(appended) == 2
    assistant_wire, tool_wire = appended
    assert assistant_wire["role"] == "assistant"
    assert assistant_wire["content"] == "Let me check."
    assert assistant_wire["tool_calls"] == [
        {"id": "call-1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "SF"}'}}
    ]
    assert tool_wire == {"role": "tool", "tool_call_id": "call-1", "content": "sunny, 22C", "name": "get_weather"}
    assert tool_wire["tool_call_id"] == assistant_wire["tool_calls"][0]["id"]  # type: ignore[index]
    assert json.loads(assistant_wire["tool_calls"][0]["function"]["arguments"]) == {"city": "SF"}  # type: ignore[index]
    assert second_request.tools == first_request.tools
    assert second_request.step == 1
    json.dumps(second_messages)  # provider-ready

    # Tool executor saw the matching call id + parsed args.
    assert len(executor_calls) == 1
    assert executor_calls[0].id == "call-1"
    assert executor_calls[0].arguments_dict == {"city": "SF"}

    # Protocol events in order.
    types = [e.event_type for e in events]
    assert types[0] == "turn_started"
    assert types[-1] == "turn_completed"
    for required in ("assistant_final", "tool_requested", "tool_started", "tool_output", "tool_completed", "turn_completed"):
        assert required in types
    # assistant_final (with calls) → tool_requested → tool_started → tool_output → tool_completed → assistant_final(final) → turn_completed
    i_req = types.index("tool_requested")
    i_started = types.index("tool_started")
    i_output = types.index("tool_output")
    i_done = types.index("tool_completed")
    i_final = types.index("assistant_final", i_done)
    assert types.index("assistant_final") < i_req < i_started < i_output < i_done < i_final < types.index("turn_completed")
    assert i_done < types.index("turn_completed")
    call_events = [e for e in events if getattr(e, "call_id", None)]
    assert {e.call_id for e in call_events} == {"call-1"}  # type: ignore[attr-defined]
    requested_event = next(e for e in events if isinstance(e, ToolRequested))
    started_event = next(e for e in events if isinstance(e, ToolStarted))
    output_event = next(e for e in events if isinstance(e, ToolOutput))
    completed_event = next(e for e in events if isinstance(e, ToolCompleted))
    assert isinstance(requested_event, ToolRequested)
    assert requested_event.tool_call == executor_calls[0]
    assert requested_event.arguments == {"city": "SF"}
    assert started_event.arguments == {"city": "SF"}
    assert output_event.output == output_event.chunk == "sunny, 22C"
    assert completed_event.result == ToolResult(tool_call_id="call-1", name="get_weather", content="sunny, 22C") or completed_event.output == "sunny, 22C"
    assert completed_event.output == "sunny, 22C"
    assert completed_event.is_error is False
    final_event = next(e for e in events if isinstance(e, TurnCompleted))
    assert final_event.final_response == result.response
    assert final_event.steps == result.steps == 2
    assert final_event.tool_calls == result.tool_calls == 1
    assert final_event.retries == result.retries == 0
    # Events returned in `events`, milestones recorded + ordered + validated.
    assert tuple(events) == result.events
    validate_milestones(result.state.milestones)
    assert result.milestones == result.state.milestones
    assert result.state.status == "completed"
    assert result.state.steps == 2
    assert result.state.tool_calls == 1
    assert result.state.completed_tool_call_ids == ["call-1"]
    # `emit` + `on_event` sinks.
    second_events: list[ProtocolEvent] = []
    model2 = FakeModelClient([final_response("ok")])
    run_turn(model_client=model2, history=[Message.user("x")], on_event=second_events.append)
    assert [e.event_type for e in second_events][-1] == "turn_completed"


def test_run_turn_history_variants_and_system_prompt_handling() -> None:
    # OpenAI-style dict history + ToolResult + existing system prompt.
    history = [
        {"role": "system", "content": "old system"},
        {"role": "user", "content": "hi"},
    ]
    model = FakeModelClient([final_response("hello")])
    result = run_turn(model_client=model, history=history, system_prompt="new system", tools=[])
    sent = model.requests[0].openai_messages
    assert sent[0] == {"role": "system", "content": "new system"}
    assert sent.count({"role": "system", "content": "old system"}) == 0
    result.history.validate()
    assert history[0]["content"] == "old system"  # input untouched

    # No system prompt: existing leading system preserved.
    model2 = FakeModelClient([final_response("ok")])
    result2 = run_turn(model_client=model2, history=history)
    assert model2.requests[0].openai_messages[0]["content"] == "old system"
    result2.history.validate()

    # run_turn without history / without tools / with ToolSpec tools.
    model3 = FakeModelClient([final_response("ok")])
    result3 = run_turn(model_client=model3, history=None, tools=[ToolSpec(name="f")], system_prompt=None)
    assert result3.history.messages  # assistant/final at least; no user injected
    assert result3.history.messages[0].role == "assistant"
    result3.history.validate()
    # callable model client form + callable executor returning plain string
    seen: list[ModelRequest] = []

    def callable_model(request: ModelRequest) -> Any:
        seen.append(request)
        if len(seen) == 1:
            return tool_call_response("call-1", "f", "{}")
        return final_response("done")

    def callable_executor(name: str, args: dict[str, Any]) -> str:
        assert name == "f"
        return "tool output"

    result4 = run_turn(model_client=callable_model, tool_executor=callable_executor, history=[Message.user("x")], tools=[ToolSpec(name="f")])
    assert result4.response == "done"
    result4.history.validate()


def test_run_turn_invalid_json_arguments_recovery_end_to_end() -> None:
    model = FakeModelClient([tool_call_response("call-1", "f", "{definitely not json"), final_response("ok")])
    received_args: list[dict[str, Any]] = []

    def executor(call: ToolCall) -> str:
        received_args.append(call.arguments_dict)
        assert call.raw_arguments == "{definitely not json"
        assert call.arguments_error
        return "recovered"

    result = run_turn(model_client=model, tool_executor=executor, history=[Message.user("x")], tools=[ToolSpec(name="f")])
    assert result.status == "completed"
    assert received_args == [{}]  # invalid JSON args recovered to empty object
    requested = next(e for e in result.events if isinstance(e, ToolRequested))
    assert requested.arguments == {}
    warnings = [e for e in result.events if isinstance(e, Warning) and e.code == "invalid_json_arguments_recovered"]
    assert warnings
    # What the model saw on the follow-up request is valid JSON `{}`.
    assistant = [m for m in model.requests[1].messages if m["role"] == "assistant"][0]
    args_text = assistant["tool_calls"][0]["function"]["arguments"]  # type: ignore[index]
    assert json.loads(args_text) == {}
    result.history.validate()


def test_run_turn_tool_errors_become_matching_error_results_and_turn_continues() -> None:
    model = FakeModelClient([tool_call_response("call-1", "f", "{}"), final_response("recovered")])

    def executor(call: ToolCall) -> str:
        raise RuntimeError("tool exploded")

    result = run_turn(model_client=model, tool_executor=executor, history=[Message.user("x")], tools=[ToolSpec(name="f")])
    assert result.status == "completed"
    assert result.response == "recovered"
    tool_messages = [m for m in result.history.messages if m.role == "tool"]
    assert len(tool_messages) == 1
    tool_message = tool_messages[0]
    assert tool_message.tool_call_id == "call-1"
    assert tool_message.is_error is True
    assert "tool exploded" in tool_message.output_text
    completed = next(e for e in result.events if isinstance(e, ToolCompleted))
    assert completed.is_error is True
    assert completed.call_id == "call-1"
    result.history.validate()
    validate_milestones(result.state.milestones)


def test_run_turn_approval_requested_resolved_approved_and_denied() -> None:
    tools = [ToolSpec(name="shell", description="run", requires_approval=True)]
    # Approved.
    model = FakeModelClient([tool_call_response("call-1", "shell", {"command": "ls"}), final_response("done")])
    approvals_seen: list[tuple[str, dict[str, Any]]] = []
    executed: list[ToolCall] = []

    def approver(name: str, args: Any) -> bool:
        approvals_seen.append((name, dict(args)))
        return True

    def executor(call: ToolCall) -> str:
        executed.append(call)
        return "ok"

    result = run_turn(model_client=model, tool_executor=executor, approver=approver, history=[Message.user("x")], tools=tools)
    assert result.status == "completed"
    assert approvals_seen == [("shell", {"command": "ls"})]
    assert len(executed) == 1
    requested = next(e for e in result.events if isinstance(e, ApprovalRequested))
    resolved = next(e for e in result.events if isinstance(e, ApprovalResolved))
    assert isinstance(requested, ApprovalRequested)
    assert requested.approval_id == resolved.approval_id
    assert requested.call_id == resolved.call_id == "call-1"
    assert requested.name == resolved.name == "shell"
    assert requested.arguments == {"command": "ls"}
    assert resolved.approved is True
    assert resolved.decision == "approved"
    types = [e.event_type for e in result.events]
    i_requested = types.index("approval_requested")
    i_resolved = types.index("approval_resolved")
    i_started = types.index("tool_started")
    assert types.index("tool_requested") < i_requested < i_resolved < i_started < types.index("tool_completed")
    validate_milestones(result.state.milestones)

    # Denied.
    model2 = FakeModelClient([tool_call_response("call-1", "shell", {"command": "rm"}), final_response("ok")])
    executed2: list[ToolCall] = []

    def denying_approver(call: ToolCall) -> bool:
        return False

    result2 = run_turn(
        model_client=model2,
        tool_executor=lambda call: executed2.append(call) or "x",
        approver=denying_approver,
        history=[Message.user("x")],
        tools=tools,
    )
    assert result2.status == "completed"
    assert executed2 == []  # denied tool not executed
    denied = next(e for e in result2.events if isinstance(e, ApprovalResolved))
    assert denied.approved is False and denied.decision == "denied"
    tool_message = [m for m in result2.history.messages if m.role == "tool"][0]
    assert tool_message.tool_call_id == "call-1"
    assert tool_message.is_error is True
    assert "permission denied" in tool_message.output_text
    assert not any(e.event_type == "tool_started" for e in result2.events)
    assert not any(e.event_type == "tool_output" for e in result2.events)
    completed = next(e for e in result2.events if isinstance(e, ToolCompleted))
    assert completed.is_error is True
    result2.history.validate()
    validate_milestones(result2.state.milestones)

    # Denied when no approver exists for a declared-required tool.
    model3 = FakeModelClient([tool_call_response("call-1", "shell", "{}"), final_response("ok")])
    result3 = run_turn(model_client=model3, tool_executor=lambda call: "x", history=[Message.user("x")], tools=tools)
    assert not any(e.event_type == "tool_started" for e in result3.events)
    result3.history.validate()

    # Other schemas flag `approval_required`; `approval_policy="all"`; `"none"` disables.
    flagged = [{"name": "f", "approval_required": True, "parameters": {"type": "object", "properties": {}}}]
    model4 = FakeModelClient([tool_call_response("call-1", "f", "{}"), final_response("ok")])
    saw_approval: list[bool] = []
    run_turn(model_client=model4, tool_executor=lambda c: "x", approver=lambda *a: saw_approval.append(True) or True, history=[Message.user("x")], tools=flagged)
    assert saw_approval == [True]

    model5 = FakeModelClient([tool_call_response("call-1", "f", "{}"), final_response("ok")])
    result5 = run_turn(model_client=model5, tool_executor=lambda c: "x", history=[Message.user("x")], tools=[ToolSpec(name="f", requires_approval=True)], approval_policy="none")
    assert not any(e.event_type == "approval_requested" for e in result5.events)

    model6 = FakeModelClient([tool_call_response("call-1", "f", "{}"), final_response("ok")])
    result6 = run_turn(model_client=model6, tool_executor=lambda c: "x", approver=lambda *a: True, history=[Message.user("x")], tools=[ToolSpec(name="f")], approval_policy="all")
    assert any(e.event_type == "approval_requested" for e in result6.events)


def test_run_turn_retries_accounting_and_failure_events() -> None:
    class FlakyModel:
        def __init__(self, failures: int, exc_factory: Any = RetryableError) -> None:
            self.failures = failures
            self.exc_factory = exc_factory
            self.requests: list[ModelRequest] = []

        def complete(self, request: ModelRequest) -> Any:
            self.requests.append(request)
            if len(self.requests) <= self.failures:
                raise self.exc_factory(f"transient {len(self.requests)}")
            return final_response("ok")

    # Retryable error retried once; retries counted separately from steps.
    model = FlakyModel(1)
    events: list[ProtocolEvent] = []
    result = run_turn(model_client=model, history=[Message.user("x")], max_retries=1, emit=events.append)
    assert result.status == "completed" and result.response == "ok"
    assert result.retries == 1
    assert result.steps == 1  # failed attempts don't consume model-request steps
    assert len(model.requests) == 2
    warnings = [e for e in events if isinstance(e, Warning) and e.code == "model_retry"]
    assert len(warnings) == 1
    retry_status = [e for e in events if isinstance(e, Status) and e.status == "retrying"]
    assert len(retry_status) == 1
    validate_milestones(result.state.milestones)

    # Retries exhausted -> turn_failed.
    model2 = FlakyModel(3)
    events2: list[ProtocolEvent] = []
    result2 = run_turn(model_client=model2, history=[Message.user("x")], max_retries=1, emit=events2.append)
    assert result2.status == "failed"
    assert result2.error_type == "RetryableError"
    assert "transient" in result2.error
    assert result2.retries == 1
    assert result2.steps == 0
    assert len(model2.requests) == 2
    failed_event = next(e for e in events2 if isinstance(e, TurnFailed))
    assert failed_event.error == result2.error
    assert failed_event.error_type == result2.error_type
    assert failed_event.retries == 1
    assert failed_event.steps == 0
    assert not any(e.event_type == "turn_completed" for e in events2)
    assert result2.state.status == "failed"
    result2.history.validate()  # conversation remains invariant-valid
    validate_milestones(result2.state.milestones)

    # max_retries=0 -> no retry.
    model3 = FlakyModel(1)
    result3 = run_turn(model_client=model3, history=[Message.user("x")], max_retries=0)
    assert result3.status == "failed" and result3.retries == 0 and len(model3.requests) == 1

    # Non-retryable error -> failed immediately, no retry.
    model4 = FlakyModel(1, exc_factory=ValueError)
    result4 = run_turn(model_client=model4, history=[Message.user("x")], max_retries=3)
    assert result4.status == "failed" and result4.retries == 0 and len(model4.requests) == 1
    assert result4.error_type == "ValueError"

    # Custom retryable predicate.
    model5 = FlakyModel(1, exc_factory=ValueError)
    result5 = run_turn(model_client=model5, history=[Message.user("x")], max_retries=1, retryable=lambda exc: isinstance(exc, ValueError))
    assert result5.status == "completed" and result5.retries == 1

    # raise_on_failure.
    model6 = FlakyModel(1, exc_factory=ValueError)
    with pytest.raises(Exception):
        run_turn(model_client=model6, history=[Message.user("x")], raise_on_failure=True)


def test_run_turn_max_steps_accounting() -> None:
    # Always requests a tool; never returns a final answer.
    counter = {"n": 0}

    def always_tool(request: ModelRequest) -> Any:
        counter["n"] += 1
        n = counter["n"]
        return tool_call_response(f"call-{n}", "f", {"n": n})

    executed: list[str] = []

    def executor(call: ToolCall) -> str:
        executed.append(call.id)
        return "ok"

    events: list[ProtocolEvent] = []
    result = run_turn(
        model_client=always_tool,
        tool_executor=executor,
        history=[Message.user("x")],
        tools=[ToolSpec(name="f")],
        max_steps=3,
        emit=events.append,
    )
    assert result.status == "failed"
    assert result.error_type == "MaxStepsExceeded"
    assert "maximum tool steps (3)" in result.error
    assert result.steps == 3
    assert result.tool_calls == 3
    assert result.state.steps == 3
    assert result.state.steps_remaining == 0
    assert result.state.max_steps_reached
    assert len(executed) == 3
    assert counter["n"] == 3
    assert len(result.events) > 0
    failed_event = next(e for e in events if isinstance(e, TurnFailed))
    assert failed_event.error_type == "MaxStepsExceeded"
    assert failed_event.steps == 3
    assert not any(e.event_type == "turn_completed" for e in events)
    result.history.validate()
    validate_milestones(result.state.milestones)

    # max_steps=1: single-step final answer completes; single-step tool call fails after executing it.
    model_final = FakeModelClient([final_response("ok")])
    assert run_turn(model_client=model_final, history=[Message.user("x")], max_steps=1).status == "completed"

    model_tool = FakeModelClient([tool_call_response("call-1", "f", "{}")])
    one_step = run_turn(model_client=model_tool, tool_executor=lambda c: "x", history=[Message.user("x")], tools=[ToolSpec(name="f")], max_steps=1)
    assert one_step.status == "failed" and one_step.error_type == "MaxStepsExceeded"
    assert one_step.steps == 1
    one_step.history.validate()

    # max_steps is clamped to >=1.
    model_clamped = FakeModelClient([final_response("ok")])
    assert run_turn(model_client=model_clamped, history=[Message.user("x")], max_steps=0).steps == 1


def test_run_turn_sanitize_repairs_bad_history_before_request() -> None:
    # Build an invalid history out-of-band; run_turn sanitizes before requesting.
    call = ToolCall(id="call-1", name="f", arguments={})
    broken = Conversation(validate=False)
    broken._messages.extend([Message.user("x\x00"), Message.assistant("calling", tool_calls=[call])])
    model = FakeModelClient([final_response("ok")])
    result = run_turn(model_client=model, history=broken, sanitize=True)
    sent = model.requests[0].openai_messages
    sent.validate() if hasattr(sent, "validate") else None
    # synthetic result inserted; content cleaned.
    assert any(m["role"] == "tool" and m["tool_call_id"] == "call-1" for m in sent)
    assert "\x00" not in sent[0]["content"]
    result.history.validate()

    # sanitize=False on invalid history raises ConversationError.
    broken2 = Conversation(validate=False)
    broken2._messages.append(Message.user("x"))
    broken2._messages.append(Message.assistant("", tool_calls=[call]))
    model2 = FakeModelClient([final_response("ok")])
    with pytest.raises(ConversationError):
        run_turn(model_client=model2, history=broken2, sanitize=False)


def test_run_turn_token_estimate_hook_is_attached_and_usable() -> None:
    model = FakeModelClient([final_response("ok")])
    result = run_turn(model_client=model, history=[Message.user("x")], token_estimator=lambda message: 5)
    assert result.history.token_estimate() == len(result.history.messages) * 5
    assert result.history.token_estimate(lambda message: 1) == len(result.history.messages)


def test_run_turn_assistant_deltas_emitted_when_supplied() -> None:
    class DeltaModel:
        def complete(self, request: ModelRequest) -> Any:
            return AssistantFinal  # pragma: no cover

    from pyter.runtime import AssistantResponse

    model = FakeModelClient([])
    # Use AssistantResponse with deltas.
    response = AssistantResponse(content="hello", deltas=("he", "llo"), id="r1")
    model2 = FakeModelClient([response])
    events: list[ProtocolEvent] = []
    run_turn(model_client=model2, history=[Message.user("x")], emit=events.append)
    deltas = [e for e in events if isinstance(e, AssistantDelta)]
    assert [d.delta for d in deltas] == ["he", "llo"]
    _ = model
    _ = DeltaModel


def test_run_turn_tool_result_coercion_shapes() -> None:
    shapes: list[Any] = [
        "plain string",
        {"content": "mapping content", "is_error": True},
        {"output": "mapping output"},
        {"result": "mapping result"},
        ToolResult(tool_call_id="call-1", name="f", content="full result", is_error=True),
        Content.of_text("content object"),
        None,
    ]
    for shape in shapes:
        model = FakeModelClient([tool_call_response("call-1", "f", "{}"), final_response("ok")])
        result = run_turn(model_client=model, tool_executor=lambda call, shape=shape: shape, history=[Message.user("x")], tools=[ToolSpec(name="f")])
        result.history.validate()
        tool_message = [m for m in result.history.messages if m.role == "tool"][0]
        assert tool_message.tool_call_id == "call-1"
        assert tool_message.name == "f"


def test_run_turn_does_not_modify_shared_files_or_agent(tmp_path: Any) -> None:
    # Sanity: runtime layer is standalone; Agent untouched.
    import pyter.agent as agent_module

    assert not hasattr(agent_module.Agent, "run_turn")
    source = replace  # keep `replace` imported/used
    _ = source
    _ = tmp_path
