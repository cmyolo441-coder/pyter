from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pyter.agent import Agent


@dataclass
class FakeFunction:
    name: str
    arguments: str


@dataclass
class FakeToolCall:
    id: str
    function: FakeFunction


@dataclass
class FakeMessage:
    content: str | None
    tool_calls: list[FakeToolCall] = field(default_factory=list)


@dataclass
class FakeChoice:
    message: FakeMessage


@dataclass
class FakeResponse:
    choices: list[FakeChoice]


class FakeCompletions:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def create(self, **request: Any) -> FakeResponse:
        self.requests.append(request)
        return self.responses.pop(0)


class FakeChat:
    def __init__(self, completions: FakeCompletions) -> None:
        self.completions = completions


class FakeClient:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.completions = FakeCompletions(responses)
        self.chat = FakeChat(self.completions)


def test_agent_runs_tools_and_returns_final_answer(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hello from file\n", encoding="utf-8")
    client = FakeClient(
        [
            FakeResponse(
                choices=[
                    FakeChoice(
                        FakeMessage(
                            None,
                            [FakeToolCall("call-1", FakeFunction("read_file", '{"path":"hello.txt"}'))],
                        )
                    )
                ]
            ),
            FakeResponse(choices=[FakeChoice(FakeMessage("The file says hello."))]),
        ]
    )
    rendered: list[tuple[str, dict[str, Any], str]] = []
    agent = Agent(cwd=tmp_path, client=client, renderer=lambda name, args, output: rendered.append((name, args, output)))
    answer = agent.run("read hello.txt")
    assert answer == "The file says hello."
    assert agent.last_response == answer
    assert len(client.completions.requests) == 2
    assert "tools" in client.completions.requests[0]
    second_messages = client.completions.requests[1]["messages"]
    tool_messages = [message for message in second_messages if message["role"] == "tool"]
    assert tool_messages[0]["tool_call_id"] == "call-1"
    assert "1: hello from file" in tool_messages[0]["content"]
    assert rendered[0][0] == "read_file"


def test_agent_can_disable_tools(tmp_path: Path) -> None:
    client = FakeClient([FakeResponse(choices=[FakeChoice(FakeMessage("ok"))])])
    agent = Agent(cwd=tmp_path, client=client, tools_enabled=False)
    assert agent.run("hello") == "ok"
    assert "tools" not in client.completions.requests[0]


def test_mutating_tools_are_denied_without_approver(tmp_path: Path) -> None:
    client = FakeClient(
        [
            FakeResponse(
                choices=[
                    FakeChoice(
                        FakeMessage(
                            None,
                            [FakeToolCall("call-1", FakeFunction("write_file", '{"path":"x","content":"x"}'))],
                        )
                    )
                ]
            ),
            FakeResponse(choices=[FakeChoice(FakeMessage("done"))]),
        ]
    )
    agent = Agent(cwd=tmp_path, client=client)
    assert agent.run("write") == "done"
    assert not (tmp_path / "x").exists()
    tool_output = [m for m in agent.messages if m["role"] == "tool"][0]["content"]
    assert tool_output == "ERROR: permission denied for write_file"


def test_reset_and_export(tmp_path: Path) -> None:
    agent = Agent(cwd=tmp_path, client=FakeClient([FakeResponse(choices=[FakeChoice(FakeMessage("ok"))])]))
    agent.run("hello")
    exported = agent.export_markdown()
    assert "## You" in exported
    assert "## Pyter" in exported
    agent.reset()
    assert len(agent.messages) == 1
    assert agent.last_response == ""
