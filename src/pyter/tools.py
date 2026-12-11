from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Callable

MAX_OUTPUT_CHARS = 20_000
MUTATING_TOOLS = {"shell", "write_file", "replace_in_file"}


class ToolError(RuntimeError):
    """A recoverable tool error returned to the model."""


Approver = Callable[[str, dict[str, Any]], bool]
Renderer = Callable[[str, dict[str, Any], str], None]


def allow_outside() -> bool:
    return os.environ.get("PYTER_ALLOW_OUTSIDE") == "1"


def resolve_path(cwd: str | os.PathLike[str], path: str | os.PathLike[str]) -> Path:
    """Resolve `path` under `cwd`, rejecting workspace escapes by default."""
    root = Path(cwd).expanduser().resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve(strict=False)
    if not allow_outside():
        if resolved != root and root not in resolved.parents:
            raise ToolError(f"Path escapes working directory: {path}")
    return resolved


def relative_display(cwd: Path, target: Path) -> str:
    try:
        return str(target.relative_to(cwd.resolve()))
    except ValueError:
        return str(target)


def read_file(
    cwd: Path,
    path: str,
    offset: int = 1,
    limit: int = 200,
) -> str:
    """Read a UTF-8 text file with 1-based line numbering."""
    target = resolve_path(cwd, path)
    if not target.is_file():
        raise ToolError(f"Not a file: {path}")
    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f"File is not UTF-8 text: {path}") from exc
    except OSError as exc:
        raise ToolError(f"Could not read {path}: {exc}") from exc

    lines = text.splitlines()
    if not lines:
        return "(empty file)"
    start = max(0, offset - 1)
    selected = lines[start : start + max(1, limit)]
    if not selected:
        return f"(no lines at offset {offset}; file has {len(lines)} lines)"
    numbered = [f"{number}: {line}" for number, line in enumerate(selected, start=start + 1)]
    output = "\n".join(numbered)
    if start + len(selected) < len(lines):
        output += f"\n… {len(lines) - (start + len(selected))} more lines"
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n… output truncated"
    return output


def list_directory(cwd: Path, path: str = ".", limit: int = 100) -> str:
    """List files and directories inside the working directory."""
    target = resolve_path(cwd, path)
    if not target.is_dir():
        raise ToolError(f"Not a directory: {path}")
    try:
        entries = sorted(target.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
    except OSError as exc:
        raise ToolError(f"Could not list {path}: {exc}") from exc
    if not entries:
        return "(empty directory)"
    lines = [entry.name + ("/" if entry.is_dir() else "") for entry in entries[: max(1, limit)]]
    if len(entries) > len(lines):
        lines.append(f"… {len(entries) - len(lines)} more entries")
    return "\n".join(lines)


def write_file(cwd: Path, path: str, content: str) -> str:
    """Write a UTF-8 file, creating parent directories."""
    target = resolve_path(cwd, path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise ToolError(f"Could not write {path}: {exc}") from exc
    return f"Wrote {relative_display(cwd.resolve(), target)} ({len(content.encode('utf-8'))} bytes)"


def replace_in_file(
    cwd: Path,
    path: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
) -> str:
    """Replace exact text in a UTF-8 file, requiring an unambiguous match."""
    target = resolve_path(cwd, path)
    if not target.is_file():
        raise ToolError(f"Not a file: {path}")
    if old_string == new_string:
        raise ToolError("old_string and new_string must differ")
    if old_string == "":
        raise ToolError("old_string must not be empty")
    try:
        original = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f"File is not UTF-8 text: {path}") from exc
    except OSError as exc:
        raise ToolError(f"Could not read {path}: {exc}") from exc

    count = original.count(old_string)
    if count == 0:
        raise ToolError("old_string was not found")
    if count > 1 and not replace_all:
        raise ToolError(f"old_string occurs {count} times; add context or set replace_all=true")
    replacement_count = count if replace_all else 1
    updated = original.replace(old_string, new_string, replacement_count)
    try:
        target.write_text(updated, encoding="utf-8")
    except OSError as exc:
        raise ToolError(f"Could not write {path}: {exc}") from exc
    return f"Edited {relative_display(cwd.resolve(), target)} ({replacement_count} replacement(s))"


def run_shell(cwd: Path, command: str, timeout_seconds: int = 120) -> str:
    """Run a shell command in `cwd`, capturing output and returning exit status."""
    if not command.strip():
        raise ToolError("command must not be empty")
    timeout = min(max(1, int(timeout_seconds)), 600)
    try:
        completed = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        output = (stdout + stderr).strip()
        result = f"[timed out after {timeout}s; exit status unknown]"
        if output:
            result += "\n" + output
        return truncate_output(result)
    except OSError as exc:
        raise ToolError(f"Could not run command: {exc}") from exc

    parts = []
    if completed.stdout:
        parts.append(completed.stdout.rstrip())
    if completed.stderr:
        parts.append(completed.stderr.rstrip())
    output = "\n".join(part for part in parts if part)
    result = f"[exit code {completed.returncode}]"
    if output:
        result += "\n" + output
    return truncate_output(result)


def truncate_output(output: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(output) <= limit:
        return output
    omitted = len(output) - limit
    return output[:limit] + f"\n… output truncated ({omitted} characters omitted)"


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file inside the working directory with numbered lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to the working directory."},
                    "offset": {"type": "integer", "minimum": 1, "description": "1-based starting line."},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500, "description": "Maximum lines."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "List files and directories inside the working directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path, relative to the working directory."},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a UTF-8 file, creating parent directories. Requires approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_in_file",
            "description": "Replace exact text in a UTF-8 file. Requires approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell",
            "description": "Run a shell command in the working directory. Requires approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                "required": ["command"],
            },
        },
    },
]


def execute_tool(
    name: str,
    args: dict[str, Any],
    *,
    cwd: str | os.PathLike[str],
    approver: Approver | None = None,
    renderer: Renderer | None = None,
) -> str:
    """Execute a model-requested tool with optional approval and rendering."""
    working_directory = Path(cwd).expanduser().resolve()
    try:
        if name in MUTATING_TOOLS:
            if approver is None or not approver(name, args):
                return f"ERROR: permission denied for {name}"
        if name == "read_file":
            output = read_file(
                working_directory,
                str(args["path"]),
                offset=int(args.get("offset", 1)),
                limit=int(args.get("limit", 200)),
            )
        elif name == "list_directory":
            output = list_directory(
                working_directory,
                str(args.get("path", ".")),
                limit=int(args.get("limit", 100)),
            )
        elif name == "write_file":
            output = write_file(working_directory, str(args["path"]), str(args["content"]))
        elif name == "replace_in_file":
            output = replace_in_file(
                working_directory,
                str(args["path"]),
                str(args["old_string"]),
                str(args["new_string"]),
                replace_all=bool(args.get("replace_all", False)),
            )
        elif name == "shell":
            output = run_shell(
                working_directory,
                str(args["command"]),
                timeout_seconds=int(args.get("timeout_seconds", 120)),
            )
        else:
            output = f"ERROR: unknown tool: {name}"
    except (ToolError, KeyError, TypeError, ValueError) as exc:
        output = f"ERROR: {exc}"
    if renderer:
        renderer(name, args, output)
    return output
