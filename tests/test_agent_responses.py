from __future__ import annotations

from pathlib import Path
from typing import Any

from pyter.agent import Agent
from pyter.cli import _load_config, _load_dotenv


class FakeResponses:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def create(self, **request: Any) -> dict[str, Any]:
        self.requests.append(request)
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = FakeResponses(responses)


def test_responses_api_mode_runs_tools_and_returns_final_answer(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hello\n", encoding="utf-8")
    client = FakeClient(
        [
            {
                "output_text": "",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call-1",
                        "name": "read_file",
                        "arguments": '{"path":"hello.txt"}',
                    }
                ],
            },
            {
                "output_text": "done",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}],
            },
        ]
    )
    agent = Agent(cwd=tmp_path, client=client)
    agent.api_mode = "responses"

    assert agent.run("read hello.txt") == "done"
    assert len(client.responses.requests) == 2
    second_input = client.responses.requests[1]["input"]
    function_calls = [item for item in second_input if item.get("type") == "function_call"]
    function_outputs = [item for item in second_input if item.get("type") == "function_call_output"]
    assert function_calls[0]["call_id"] == "call-1"
    assert "hello" in function_outputs[0]["output"]
    assert client.responses.requests[0]["tools"]


def test_openrouter_and_agent_environment_aliases(monkeypatch: Any) -> None:
    for name in (
        "PYTER_API_KEY",
        "OPENAI_API_KEY",
        "PYTER_MODEL",
        "OPENAI_MODEL",
        "PYTER_BASE_URL",
        "OPENAI_BASE_URL",
        "PYTER_API_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("AI_AGENT_MODEL", "test-model")
    monkeypatch.setenv("AI_AGENT_API_MODE", "responses")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

    agent = Agent()
    assert agent.api_key == "test-key"
    assert agent.model == "test-model"
    assert agent.api_mode == "responses"
    assert agent.base_url == "https://openrouter.ai/api/v1"


def test_load_dotenv_does_not_override_process_environment(tmp_path: Path, monkeypatch: Any) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("PYTER_DOTENV_TEST=from-file\n", encoding="utf-8")
    monkeypatch.setenv("PYTER_DOTENV_TEST", "from-process")
    _load_dotenv(env_file)
    assert __import__("os").environ["PYTER_DOTENV_TEST"] == "from-process"

    monkeypatch.delenv("PYTER_DOTENV_TEST")
    _load_dotenv(env_file)
    assert __import__("os").environ["PYTER_DOTENV_TEST"] == "from-file"


def test_load_toml_provider_config(tmp_path: Path, monkeypatch: Any) -> None:
    for name in (
        "PYTER_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "PYTER_BASE_URL",
        "OPENAI_BASE_URL",
        "OPENROUTER_BASE_URL",
        "PYTER_MODEL",
        "OPENAI_MODEL",
        "AI_AGENT_MODEL",
        "PYTER_API_MODE",
        "AI_AGENT_API_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        """[provider]
OPENROUTER_API_KEY = "test-key"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
AI_AGENT_MODEL = "test-model"
AI_AGENT_API_MODE = "responses"
""",
        encoding="utf-8",
    )

    _load_config(config_file)

    assert __import__("os").environ["PYTER_API_KEY"] == "test-key"
    assert __import__("os").environ["PYTER_BASE_URL"] == "https://openrouter.ai/api/v1"
    assert __import__("os").environ["PYTER_MODEL"] == "test-model"
    assert __import__("os").environ["PYTER_API_MODE"] == "responses"


def test_load_toml_config_does_not_override_process_environment(tmp_path: Path, monkeypatch: Any) -> None:
    config_file = tmp_path / "config.toml"
    config_file.write_text('[provider]\nmodel = "file-model"\n', encoding="utf-8")
    monkeypatch.setenv("PYTER_MODEL", "process-model")
    _load_config(config_file)
    assert __import__("os").environ["PYTER_MODEL"] == "process-model"
