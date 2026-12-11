from __future__ import annotations

from pathlib import Path

import pytest

from pyter.tools import ToolError, execute_tool, read_file, replace_in_file, resolve_path, run_shell, write_file


def test_read_file_returns_numbered_lines(tmp_path: Path) -> None:
    target = tmp_path / "hello.txt"
    target.write_text("one\ntwo\nthree\n", encoding="utf-8")
    assert read_file(tmp_path, "hello.txt", offset=2, limit=1) == "2: two\n… 1 more lines"


def test_list_read_write_and_replace(tmp_path: Path) -> None:
    write_file(tmp_path, "nested/hello.txt", "hello world\nhello again\n")
    target = tmp_path / "nested" / "hello.txt"
    assert target.read_text(encoding="utf-8") == "hello world\nhello again\n"
    replace_in_file(tmp_path, "nested/hello.txt", "hello world", "hi")
    assert target.read_text(encoding="utf-8") == "hi\nhello again\n"
    with pytest.raises(ToolError, match="old_string was not found"):
        replace_in_file(tmp_path, "nested/hello.txt", "hello world", "hi")
    replace_in_file(tmp_path, "nested/hello.txt", "hello again", "hi again")
    assert target.read_text(encoding="utf-8") == "hi\nhi again\n"


def test_replace_in_file_requires_unambiguous_match(tmp_path: Path) -> None:
    target = tmp_path / "repeat.txt"
    target.write_text("x x", encoding="utf-8")
    with pytest.raises(ToolError, match="occurs 2 times"):
        replace_in_file(tmp_path, "repeat.txt", "x", "y")
    replace_in_file(tmp_path, "repeat.txt", "x", "y", replace_all=True)
    assert target.read_text(encoding="utf-8") == "y y"


def test_paths_cannot_escape_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTER_ALLOW_OUTSIDE", raising=False)
    with pytest.raises(ToolError, match="escapes working directory"):
        resolve_path(tmp_path, "../outside.txt")
    monkeypatch.setenv("PYTER_ALLOW_OUTSIDE", "1")
    assert resolve_path(tmp_path, "../outside.txt").name == "outside.txt"


def test_mutating_tool_requires_approval(tmp_path: Path) -> None:
    output = execute_tool(
        "write_file",
        {"path": "x.txt", "content": "nope"},
        cwd=tmp_path,
        approver=lambda _name, _args: False,
    )
    assert output == "ERROR: permission denied for write_file"
    assert not (tmp_path / "x.txt").exists()


def test_shell_returns_output_and_exit_code(tmp_path: Path) -> None:
    output = run_shell(tmp_path, "python -c \"print('hello')\"")
    assert "[exit code 0]" in output
    assert "hello" in output
