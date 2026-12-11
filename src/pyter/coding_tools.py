"""Safe, workspace-rooted Python coding tools.

This module is intentionally self-contained apart from sharing :class:`ToolError`
with :mod:`pyter.tools`.  It never edits shared tool registration or agent
state.  Paths are resolved beneath a workspace root, symlink escapes are
rejected, mutations use temporary-file-plus-rename atomic replacement, and
mutation helpers require an explicit confirmation hook.

Open Interpreter parity notes
-----------------------------
The patch parser/applier implements the Open Interpreter ``apply_patch`` hunks
(``*** Begin Patch`` / ``*** Add File`` / ``*** Delete File`` /
``*** Update File`` / ``*** Move to`` / ``@@`` / ``*** End of File`` /
``*** End Patch``) and common unified diffs, including add/delete/update,
renames, context, removals/additions, hunk placement, whitespace-tolerant
matching, CRLF/LF/CR newline preservation, and atomic replacement.  It is not a
complete reimplementation of Codex's streaming parser, exec-server sandbox,
snapshot bookkeeping, binary patching, or submodule handling.  See
``CODE_MODE_AVAILABLE`` for the separate code-mode note.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Iterator, Sequence

try:  # Keep the error hierarchy compatible with pyter.tools without editing it.
    from .tools import ToolError
except Exception:  # pragma: no cover - only used when embedded standalone

    class ToolError(RuntimeError):  # type: ignore[no-redef]
        """A recoverable tool error returned to the model."""


# ---------------------------------------------------------------------------
# Errors, results, confirmation
# ---------------------------------------------------------------------------


class CodingToolError(ToolError):
    """Base class for safe coding-tool failures."""


class PathEscapeError(CodingToolError):
    """Raised when a path is not contained by the workspace root."""


class ConfirmationRequired(CodingToolError):
    """Raised when a mutation has no explicit confirmation hook."""


class ConfirmationDenied(CodingToolError):
    """Raised when a confirmation hook returns false or rejects."""


class PatchError(CodingToolError):
    """Raised for malformed patches, failed hunks, or invalid patch paths."""


class GitError(CodingToolError):
    """Raised when a Git command cannot complete successfully."""


class WorktreeError(GitError):
    """Raised for invalid, unsafe, or failed worktree operations."""


class CommandError(CodingToolError):
    """Raised when a command cannot be started or its inputs are invalid."""


@dataclass(frozen=True)
class ConfirmationRequest:
    """Information passed to explicit mutation confirmation hooks."""

    operation: str
    path: Path
    relative_path: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


Confirmation = ConfirmationRequest
ConfirmHook = Callable[[ConfirmationRequest], bool]


@dataclass(frozen=True)
class EditResult:
    """Result of an exact edit."""

    path: Path
    relative_path: str
    operation: str
    replacements: int = 1
    bytes_written: int = 0


@dataclass(frozen=True)
class PatchChange:
    """One committed patch change."""

    operation: str
    path: str
    original_path: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PatchResult:
    """Result of applying a patch."""

    added: list[str]
    updated: list[str]
    deleted: list[str]
    moved: list[tuple[str, str]]
    changes: list[PatchChange]

    @property
    def changed_files(self) -> list[str]:
        files: set[str] = set()
        for name in self.added + self.updated + self.deleted:
            files.add(name)
        for old, new in self.moved:
            files.add(old)
            files.add(new)
        return sorted(files)


@dataclass(frozen=True)
class TreeEntry:
    """A single entry returned by :func:`list_tree`."""

    path: str
    name: str
    kind: str
    size: int | None
    depth: int
    symlink: bool = False


@dataclass(frozen=True)
class GrepMatch:
    """A matching line returned by :func:`grep_files`."""

    path: str
    line_number: int
    line: str
    match: str | None = None
    match_start: int | None = None
    match_end: int | None = None


@dataclass(frozen=True)
class CommandResult:
    """Captured result of :func:`run_command`; non-zero exits are not raised."""

    command: list[str]
    shell_command: str | None
    cwd: Path
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    truncated_stdout: bool
    truncated_stderr: bool
    duration_seconds: float
    shell: str | None = None

    @property
    def truncated(self) -> bool:
        return self.truncated_stdout or self.truncated_stderr

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    @property
    def output(self) -> str:
        """Combined output without inventing ordering across separate streams."""

        parts = []
        if self.stdout:
            parts.append(self.stdout.rstrip())
        if self.stderr:
            parts.append(self.stderr.rstrip())
        return "\n".join(part for part in parts if part)


@dataclass(frozen=True)
class GitStatusEntry:
    """One porcelain v1 status record."""

    path: str
    index_status: str
    worktree_status: str
    original_path: str | None = None

    @property
    def staged(self) -> bool:
        return self.index_status not in (" ", "?", "")

    @property
    def unstaged(self) -> bool:
        return self.worktree_status not in (" ", "")

    @property
    def untracked(self) -> bool:
        return self.index_status == "?" and self.worktree_status == "?"


@dataclass(frozen=True)
class GitLogEntry:
    """One Git commit returned by :func:`git_log`."""

    commit: str
    short_commit: str
    author: str
    author_email: str
    date: str
    subject: str


@dataclass(frozen=True)
class WorktreeInfo:
    """A Git worktree registration."""

    path: Path
    head: str | None = None
    branch: str | None = None
    bare: bool = False
    detached: bool = False
    locked: bool = False
    lock_reason: str | None = None
    prunable: bool = False
    prune_reason: str | None = None
    current: bool = False


@dataclass(frozen=True)
class FileState:
    """Snapshot state for one regular file."""

    path: str
    size: int
    mtime_ns: int
    sha256: str


@dataclass(frozen=True)
class FileWatcherDiff:
    """Difference between two :class:`FileWatcher` snapshots."""

    added: list[str]
    removed: list[str]
    modified: list[str]

    @property
    def changed(self) -> list[str]:
        return sorted(self.added + self.removed + self.modified)

    @property
    def empty(self) -> bool:
        return not (self.added or self.removed or self.modified)


# OI code-mode uses a V8 JavaScript runtime host plus a grpc session protocol.
# A small pure-Python shim would either be unsafe or would not implement parity,
# so this module deliberately exposes no fake ``code_mode`` executor.
code_mode_available = False
CODE_MODE_AVAILABLE = False
CODE_MODE_UNAVAILABLE_REASON = (
    "Open Interpreter code-mode requires its JavaScript runtime/V8 host and "
    "session protocol; no safe pure-Python equivalent is implemented."
)


# ---------------------------------------------------------------------------
# Path safety and newline-preserving I/O
# ---------------------------------------------------------------------------

MAX_OUTPUT_CHARS = 20_000
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_FILE_BYTES = 2_000_000

_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:")
_LINE_BREAK_RE = re.compile(r"\r\n|\n|\r")
_OS_NAME = os.name


def _root(root: str | os.PathLike[str] | None = None) -> Path:
    base = Path(root).expanduser() if root is not None else Path.cwd()
    try:
        resolved = base.resolve(strict=False)
    except OSError as exc:
        raise CodingToolError(f"Could not resolve workspace root {base}: {exc}") from exc
    if not resolved.is_dir():
        raise CodingToolError(f"Workspace root is not a directory: {base}")
    return resolved


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


def _relative_display(root: Path, target: Path) -> str:
    try:
        return target.relative_to(root).as_posix()
    except ValueError:
        return str(target)


def _relative_posix(root: Path, target: Path) -> str:
    try:
        rel = target.relative_to(root).as_posix()
    except ValueError:
        rel = target.as_posix()
    return rel or "."


def _reject_raw_path_tricks(raw_path: str) -> None:
    if "\x00" in raw_path:
        raise PathEscapeError("NUL bytes are not allowed in paths")
    if raw_path == "":
        return
    if raw_path.startswith("~"):
        raise PathEscapeError(f"User-home expansion is not allowed: {raw_path!r}")
    if raw_path.startswith("\\\\") or raw_path.startswith("//"):
        raise PathEscapeError(f"UNC paths are not allowed: {raw_path!r}")
    if _WINDOWS_DRIVE_RE.match(raw_path):
        raise PathEscapeError(f"Windows drive paths are not allowed: {raw_path!r}")

    # Check both POSIX and Windows separators.  Rejecting parent components is
    # stricter than required for contained a/../b paths, but avoids ambiguous
    # symlink and lexical-normalization tricks across platforms.
    pieces = raw_path.replace("\\", "/").split("/")
    if any(piece == ".." for piece in pieces):
        raise PathEscapeError(f"Path escapes workspace root: {raw_path!r}")


def _reject_symlink_components(root: Path, candidate_abs: Path, original_path: str) -> None:
    try:
        relative_parts = candidate_abs.relative_to(root).parts
    except ValueError as exc:
        raise PathEscapeError(f"Path escapes workspace root: {original_path!r}") from exc
    current = root
    for part in relative_parts:
        if part in ("", "."):
            continue
        current = current / part
        if current.is_symlink():
            raise PathEscapeError(f"Symlinked paths are not allowed: {original_path!r}")


def _safe_path(
    root: Path,
    raw_path: str | os.PathLike[str],
    *,
    allow_root: bool = False,
) -> Path:
    """Return a contained, lexical absolute path, rejecting symlink components."""

    original = os.fspath(raw_path)
    if not isinstance(original, str):
        raise PathEscapeError("Only UTF-8/string filesystem paths are supported")
    if original == "":
        original = "."
    _reject_raw_path_tricks(original)

    p = Path(original).expanduser() if original == "." else Path(original)
    # ``expanduser`` is deliberately not called for arbitrary raw paths.
    p = Path(original)
    if p.is_absolute():
        candidate = p
    else:
        candidate = root / p

    try:
        candidate_abs = Path(os.path.abspath(os.fspath(candidate)))
    except OSError as exc:
        raise PathEscapeError(f"Could not normalize path {original!r}: {exc}") from exc

    root_resolved = root.resolve(strict=False)
    try:
        resolved_candidate = Path(os.path.realpath(os.fspath(candidate_abs), strict=False))
    except OSError as exc:
        raise PathEscapeError(f"Could not resolve path {original!r}: {exc}") from exc

    if resolved_candidate == root_resolved:
        if not allow_root:
            raise PathEscapeError(f"Path refers to workspace root, not an entry: {original!r}")
    elif not _is_relative_to(resolved_candidate, root_resolved):
        raise PathEscapeError(f"Path escapes workspace root: {original!r}")

    if not _is_relative_to(candidate_abs, root):
        # Normally ``realpath`` above catches this.  Keep a lexical check too.
        try:
            candidate_abs.relative_to(root)
        except ValueError as exc:
            if resolved_candidate != root_resolved and not _is_relative_to(resolved_candidate, root_resolved):
                raise PathEscapeError(f"Path escapes workspace root: {original!r}") from exc
            # Absolute contained paths are allowed; lexical ``..`` was rejected.
            candidate_abs = root / resolved_candidate.relative_to(root_resolved)

    _reject_symlink_components(root, candidate_abs, original)
    return candidate_abs


def _safe_patch_path(root: Path, raw_path: str, *, operation: str) -> Path:
    """Validate a patch path without allowing absolute/escaping destinations."""

    if raw_path.strip() == "":
        raise PatchError(f"{operation}: empty path")
    value = raw_path.strip()
    # Unified diffs sometimes prefix repository paths with a/ or b/.
    if value.startswith(("a/", "b/")):
        value = value[2:]
    if value == "/dev/null":
        raise PatchError(f"{operation}: /dev/null is not a workspace path")
    if value.startswith(("a/", "b/")) and value[2:].startswith("/"):
        raise PatchError(f"{operation}: absolute paths are not allowed: {raw_path!r}")

    # Patch format paths are workspace-relative in this safe variant.  An
    # absolute path is accepted only if it canonicalizes inside ``root``.
    try:
        safe = _safe_path(root, value)
    except PathEscapeError as exc:
        raise PatchError(f"{operation}: {exc}") from exc
    if not _is_relative_to(safe, root):
        raise PatchError(f"{operation}: path escapes workspace root: {raw_path!r}")
    return safe


def _read_bytes(path: Path, *, what: str = "file") -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise CodingToolError(f"Could not read {what} {path}: {exc}") from exc


def _read_utf8(path: Path) -> str:
    data = _read_bytes(path)
    if b"\x00" in data:
        raise CodingToolError(f"File is binary (NUL byte), not UTF-8 text: {path}")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CodingToolError(f"File is not UTF-8 text: {path}") from exc


def _detect_newline(text: str) -> str:
    match = _LINE_BREAK_RE.search(text)
    return match.group(0) if match else "\n"


def _normalize_newlines(text: str) -> str:
    return _LINE_BREAK_RE.sub("\n", text)


def _ends_with_line_break(text: str) -> bool:
    return bool(text) and (text.endswith("\n") or text.endswith("\r"))


def _split_lines(text: str) -> list[str]:
    if text == "":
        return []
    lines = _LINE_BREAK_RE.split(text)
    if lines and _ends_with_line_break(text):
        lines.pop()
    return lines


def _split_normalized_with_final(text: str) -> tuple[list[str], bool]:
    """Split normalized-LF text, returning lines and original/final trailing state."""

    if text == "":
        return [], False
    trailing = text.endswith("\n")
    body = text[:-1] if trailing else text
    return body.split("\n"), trailing


def _restore_newline(text_normalized_lf: str, newline: str) -> str:
    if newline == "\n":
        return text_normalized_lf
    return text_normalized_lf.replace("\n", newline)


def _render_normalized_result(result_lines: list[str], trailing: bool, newline: str) -> str:
    output = "\n".join(result_lines)
    if result_lines and trailing:
        output += "\n"
    return _restore_newline(output, newline)


def _atomic_write_bytes(path: Path, data: bytes, *, replace: bool = True, mode: int | None = None) -> None:
    """Write bytes to a temporary sibling and atomically rename into place."""

    path = Path(path)
    parent = path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CodingToolError(f"Could not create parent directory for {path}: {exc}") from exc

    # Re-check containment-independent symlink conditions immediately before
    # touching the destination.  Callers have already checked workspace roots.
    if os.path.lexists(os.fspath(path)) and path.is_symlink():
        raise PathEscapeError(f"Refusing to replace symlink: {path}")
    if os.path.lexists(os.fspath(path)) and path.is_dir():
        raise CodingToolError(f"Refusing to replace directory: {path}")

    fd: int | None = None
    tmp_name: str | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(dir=os.fspath(parent), prefix=f".{path.name}.", suffix=".tmp")
        with os.fdopen(fd, "wb") as handle:
            fd = None
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp_name, stat.S_IMODE(mode))
        if replace:
            os.replace(tmp_name, path)
            tmp_name = None
        else:
            # O_EXCL-style creation would avoid replacement races, but portable
            # no-replace rename is not universally available.  Check here; the
            # caller also rejected existing targets during validation.
            if os.path.lexists(os.fspath(path)):
                raise CodingToolError(f"Refusing to overwrite existing path: {path}")
            os.replace(tmp_name, path)
            tmp_name = None
    except OSError as exc:
        raise CodingToolError(f"Could not write {path}: {exc}") from exc
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _atomic_write_text(path: Path, text: str, *, replace: bool = True, mode: int | None = None) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"), replace=replace, mode=mode)


def _require_confirmation(
    confirm: ConfirmHook | None,
    *,
    operation: str,
    root: Path,
    path: Path,
    summary: str,
    details: dict[str, Any] | None = None,
) -> None:
    relative_path = _relative_display(root, path)
    if confirm is None:
        raise ConfirmationRequired(
            f"{operation} requires explicit confirmation hook; refusing {relative_path}"
        )
    request = ConfirmationRequest(
        operation=operation,
        path=path,
        relative_path=relative_path,
        summary=summary,
        details=details or {},
    )
    try:
        approved = confirm(request)
    except Exception as exc:
        raise ConfirmationDenied(f"{operation} confirmation failed for {relative_path}: {exc}") from exc
    if not approved:
        raise ConfirmationDenied(f"{operation} was not confirmed for {relative_path}")


def _file_mode(path: Path) -> int | None:
    try:
        return path.stat().st_mode
    except OSError:
        return None


# ---------------------------------------------------------------------------
# File discovery, tree listing, reading
# ---------------------------------------------------------------------------


def _is_hidden_component(name: str) -> bool:
    return name.startswith(".") and name not in (".", "..")


def _relative_is_hidden(rel: str) -> bool:
    return any(_is_hidden_component(part) for part in rel.split("/"))


def _normalize_glob_pattern(pattern: str) -> str:
    pat = pattern.replace("\\", "/")
    if pat.startswith("./"):
        pat = pat[2:]
    return pat


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a pathname glob, including recursive ``**``, to regex."""

    pat = _normalize_glob_pattern(pattern)
    i = 0
    out = ["(?s:"]
    n = len(pat)
    while i < n:
        c = pat[i]
        if c == "*":
            if i + 1 < n and pat[i + 1] == "*":
                # ``**/`` matches zero or more complete directories.  Bare
                # ``**`` matches across separators.
                if i + 2 < n and pat[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and pat[j] in ("!", "^"):
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape("["))
                i += 1
            else:
                stuff = pat[i + 1 : j]
                if stuff.startswith("!"):
                    stuff = "^" + stuff[1:]
                elif stuff.startswith("^"):
                    stuff = "\\" + stuff
                # Escape backslashes; pathname globs in this API use ``/``.
                stuff = stuff.replace("\\", r"\\")
                out.append("[" + stuff + "]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    out.append(")\\Z")
    return re.compile("".join(out))


def _match_glob(rel_path: str, pattern: str, *, case_sensitive: bool = True, match_basename: bool = True) -> bool:
    rel = _normalize_glob_pattern(rel_path)
    if rel.startswith("./"):
        rel = rel[2:]
    pat = _normalize_glob_pattern(pattern)
    if pat.endswith("/"):
        pat = pat + "**"
    flags = 0 if case_sensitive else re.IGNORECASE

    def fullmatch(value: str, p: str) -> bool:
        try:
            return re.compile(_glob_to_regex(p).pattern, flags=flags).fullmatch(value) is not None
        except re.error as exc:
            raise CodingToolError(f"Invalid glob pattern {pattern!r}: {exc}") from exc

    if fullmatch(rel, pat):
        return True
    if match_basename and "/" not in pat:
        basename = rel.rsplit("/", 1)[-1]
        if fullmatch(basename, pat):
            return True
    if pat.startswith("**/") and fullmatch(rel, pat[3:]):
        return True
    return False


def _match_filters(
    rel_to_scan: str,
    rel_to_root: str,
    patterns: Sequence[str] | None,
    *,
    case_sensitive: bool,
) -> bool:
    if not patterns:
        return True
    name = rel_to_scan.rsplit("/", 1)[-1]
    for pattern in patterns:
        if _match_glob(rel_to_scan, pattern, case_sensitive=case_sensitive):
            return True
        if _match_glob(rel_to_root, pattern, case_sensitive=case_sensitive, match_basename=False):
            return True
        if _match_glob(name, pattern, case_sensitive=case_sensitive, match_basename=True):
            return True
    return False


def _path_matches_any(rel_to_scan: str, rel_to_root: str, patterns: Sequence[str] | None, *, case_sensitive: bool) -> bool:
    if not patterns:
        return False
    return _match_filters(rel_to_scan, rel_to_root, patterns, case_sensitive=case_sensitive)


def _walk_directory(
    directory: Path,
    scan_dir: Path,
    root: Path,
    *,
    hidden: bool,
) -> Iterator[tuple[Path, str, str, str, bool]]:
    """Yield filesystem entries without following symlinks or hidden filtering.

    Yield ``(absolute_path, kind, rel_to_root, rel_to_scan, is_hidden)``.
    Hidden filtering is left to callers after checking directory pruning.
    """

    try:
        with os.scandir(directory) as it:
            children = sorted(list(it), key=lambda entry: entry.name.lower())
    except OSError:
        return

    for child in children:
        name = child.name
        path = Path(child.path)
        rel_to_root = _relative_posix(root, path)
        rel_to_scan = _relative_posix(scan_dir, path)
        is_hidden = _relative_is_hidden(rel_to_root) or _relative_is_hidden(rel_to_scan)
        if child.is_symlink():
            kind = "symlink"
        elif child.is_dir(follow_symlinks=False):
            kind = "dir"
        elif child.is_file(follow_symlinks=False):
            kind = "file"
        else:
            kind = "other"

        yield path, kind, rel_to_root, rel_to_scan, is_hidden

        if kind == "dir" and not child.is_symlink():
            if hidden or not _is_hidden_component(name):
                yield from _walk_directory(path, scan_dir, root, hidden=hidden)


def _iter_files(
    scan_dir: Path,
    root: Path,
    *,
    hidden: bool,
    include_dirs: bool = False,
) -> Iterator[tuple[Path, str, str, str]]:
    # A separate recursion (rather than filtering output from ``_walk_directory``)
    # prevents hidden directory subtrees from being scanned when hidden=False.
    def recurse(directory: Path) -> Iterator[tuple[Path, str, str, str]]:
        try:
            with os.scandir(directory) as it:
                children = sorted(list(it), key=lambda entry: entry.name.lower())
        except OSError:
            return
        for child in children:
            name = child.name
            if not hidden and _is_hidden_component(name):
                continue
            path = Path(child.path)
            rel_to_root = _relative_posix(root, path)
            rel_to_scan = _relative_posix(scan_dir, path)
            if child.is_symlink():
                if include_dirs:
                    yield path, "symlink", rel_to_root, rel_to_scan
                continue
            if child.is_dir(follow_symlinks=False):
                if include_dirs:
                    yield path, "dir", rel_to_root, rel_to_scan
                yield from recurse(path)
            elif child.is_file(follow_symlinks=False):
                yield path, "file", rel_to_root, rel_to_scan
            elif include_dirs:
                yield path, "other", rel_to_root, rel_to_scan

    if scan_dir.is_file():
        rel = _relative_posix(root, scan_dir)
        yield scan_dir, "file", rel, scan_dir.name
        return
    yield from recurse(scan_dir)


def list_tree(
    root: str | os.PathLike[str] | None = None,
    path: str | os.PathLike[str] = ".",
    *,
    max_depth: int | None = None,
    limit: int | None = None,
    hidden: bool = False,
) -> list[TreeEntry]:
    """List a directory tree beneath ``root`` without following symlinks."""

    workspace = _root(root)
    scan_dir = _safe_path(workspace, path, allow_root=True)
    if not scan_dir.exists():
        raise CodingToolError(f"Not a directory: {path}")
    if scan_dir.is_symlink():
        raise PathEscapeError(f"Symlinked paths are not allowed: {path!r}")
    if scan_dir.is_file():
        stat_result = scan_dir.stat()
        return [
            TreeEntry(
                path=_relative_posix(workspace, scan_dir),
                name=scan_dir.name,
                kind="file",
                size=stat_result.st_size,
                depth=0,
            )
        ]
    if not scan_dir.is_dir():
        raise CodingToolError(f"Not a directory: {path}")
    if max_depth is not None and max_depth < 0:
        raise CodingToolError("max_depth must be non-negative")
    if limit is not None and limit < 1:
        raise CodingToolError("limit must be positive")

    entries: list[TreeEntry] = []
    max_entries = limit

    def recurse(directory: Path, depth: int) -> None:
        if max_entries is not None and len(entries) >= max_entries:
            return
        try:
            with os.scandir(directory) as it:
                children = sorted(list(it), key=lambda entry: entry.name.lower())
        except OSError:
            return
        for child in children:
            if max_entries is not None and len(entries) >= max_entries:
                return
            name = child.name
            if not hidden and _is_hidden_component(name):
                continue
            child_path = Path(child.path)
            rel_root = _relative_posix(workspace, child_path)
            if child.is_symlink():
                kind = "symlink"
                size = None
            elif child.is_dir(follow_symlinks=False):
                kind = "dir"
                size = None
            elif child.is_file(follow_symlinks=False):
                kind = "file"
                try:
                    size = child.stat(follow_symlinks=False).st_size
                except OSError:
                    size = None
            else:
                kind = "other"
                size = None

            entries.append(
                TreeEntry(
                    path=rel_root,
                    name=name,
                    kind=kind,
                    size=size,
                    depth=depth + 1,
                    symlink=kind == "symlink",
                )
            )
            if kind == "dir" and child_path.is_dir() and not child_path.is_symlink():
                if max_depth is None or depth + 1 < max_depth:
                    recurse(child_path, depth + 1)

    recurse(scan_dir, 0)
    return entries


def read_lines(
    root: str | os.PathLike[str] | None = None,
    path: str | os.PathLike[str] = "",
    *,
    offset: int = 1,
    limit: int | None = None,
    start_line: int | None = None,
    end_line: int | None = None,
    max_lines: int | None = None,
) -> list[str]:
    """Read UTF-8 lines from a workspace file.

    ``offset`` is 1-based.  ``limit`` is maximum lines.  ``start_line`` /
    ``end_line`` are an inclusive convenience range; ``max_lines`` aliases
    ``limit`` when ``limit`` is not set.  Returned lines have no terminators.
    """

    workspace = _root(root)
    target = _safe_path(workspace, path)
    if not target.is_file():
        raise CodingToolError(f"Not a file: {path}")
    if target.is_symlink():
        raise PathEscapeError(f"Symlinked paths are not allowed: {path!r}")
    if start_line is not None:
        offset = start_line
    if max_lines is not None and limit is None:
        limit = max_lines
    if offset < 1:
        raise CodingToolError("offset/start_line must be at least 1")
    if limit is not None and limit < 0:
        raise CodingToolError("limit must be non-negative")
    if end_line is not None:
        if end_line < offset:
            return []
        inclusive_count = end_line - offset + 1
        limit = inclusive_count if limit is None else min(limit, inclusive_count)

    lines = _split_lines(_read_utf8(target))
    start = offset - 1
    stop = None if limit is None else start + limit
    return lines[start:stop]


def read_chunks(
    root: str | os.PathLike[str] | None = None,
    path: str | os.PathLike[str] = "",
    *,
    chunk_size: int = 8192,
    start: int = 0,
    max_chunks: int | None = None,
) -> list[bytes]:
    """Read a workspace file as bounded byte chunks.

    This mirrors file-system streaming reads while returning a materialized
    list.  ``start`` is a byte offset; ``chunk_size`` must be positive.
    """

    workspace = _root(root)
    target = _safe_path(workspace, path)
    if not target.is_file():
        raise CodingToolError(f"Not a file: {path}")
    if target.is_symlink():
        raise PathEscapeError(f"Symlinked paths are not allowed: {path!r}")
    if chunk_size < 1:
        raise CodingToolError("chunk_size must be positive")
    if start < 0:
        raise CodingToolError("start must be non-negative")
    if max_chunks is not None and max_chunks < 0:
        raise CodingToolError("max_chunks must be non-negative")
    if max_chunks == 0:
        return []

    chunks: list[bytes] = []
    with target.open("rb") as handle:
        if start:
            handle.seek(start)
        while True:
            if max_chunks is not None and len(chunks) >= max_chunks:
                break
            block = handle.read(chunk_size)
            if not block:
                break
            chunks.append(block)
    return chunks


def glob_files(
    root: str | os.PathLike[str] | None = None,
    pattern: str = "*",
    *,
    path: str | os.PathLike[str] = ".",
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    case_sensitive: bool = True,
    hidden: bool = False,
    limit: int | None = None,
    match_directories: bool = False,
) -> list[str]:
    """Find workspace files (and optionally directories) matching a glob."""

    if not pattern:
        raise CodingToolError("pattern must not be empty")
    if limit is not None and limit < 1:
        raise CodingToolError("limit must be positive")
    workspace = _root(root)
    scan_dir = _safe_path(workspace, path, allow_root=True)
    if not scan_dir.is_dir():
        raise CodingToolError(f"Not a directory: {path}")
    if scan_dir.is_symlink():
        raise PathEscapeError(f"Symlinked paths are not allowed: {path!r}")

    matches: list[str] = []
    # Match relative to scan_dir while returning workspace-relative paths.
    for abs_path, kind, rel_root, rel_scan in _iter_files(
        scan_dir,
        workspace,
        hidden=hidden,
        include_dirs=match_directories,
    ):
        if kind == "symlink":
            continue
        if kind == "dir" and not match_directories:
            continue
        if kind == "other":
            continue
        if not hidden and _relative_is_hidden(rel_scan):
            continue
        if not _match_glob(rel_scan, pattern, case_sensitive=case_sensitive):
            continue
        if not _match_filters(rel_scan, rel_root, include, case_sensitive=case_sensitive):
            continue
        if _path_matches_any(rel_scan, rel_root, exclude, case_sensitive=case_sensitive):
            continue
        matches.append(rel_root)
        if limit is not None and len(matches) >= limit:
            break
    return matches


def _looks_binary(data: bytes) -> bool:
    if b"\x00" in data:
        return True
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def grep_files(
    root: str | os.PathLike[str] | None = None,
    pattern: str = "",
    *,
    path: str | os.PathLike[str] = ".",
    regex: bool = False,
    mode: str | None = None,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    case_sensitive: bool = True,
    hidden: bool = False,
    limit: int | None = None,
    max_matches: int | None = None,
    max_matches_per_file: int | None = None,
    max_file_bytes: int | None = DEFAULT_MAX_FILE_BYTES,
    max_line_chars: int | None = None,
    binary_skip: bool = True,
) -> list[GrepMatch]:
    """Search UTF-8 text files for a literal string or regular expression."""

    if pattern == "":
        raise CodingToolError("pattern must not be empty")
    if mode is not None:
        normalized = mode.lower().replace("-", "_")
        if normalized in ("literal", "fixed", "fixed_string", "fixed_strings", "string"):
            regex = False
        elif normalized in ("regex", "regexp", "regular_expression", "re"):
            regex = True
        else:
            raise CodingToolError(f"Unsupported grep mode: {mode!r}")
    if limit is not None and max_matches is not None:
        raise CodingToolError("Use only one of limit or max_matches")
    result_limit = limit if limit is not None else max_matches
    if result_limit is not None and result_limit < 1:
        raise CodingToolError("limit/max_matches must be positive")
    if max_matches_per_file is not None and max_matches_per_file < 1:
        raise CodingToolError("max_matches_per_file must be positive")
    if max_file_bytes is not None and max_file_bytes < 1:
        raise CodingToolError("max_file_bytes must be positive")
    if max_line_chars is not None and max_line_chars < 1:
        raise CodingToolError("max_line_chars must be positive")

    flags = 0 if case_sensitive else re.IGNORECASE
    compiled: re.Pattern[str] | None
    if regex:
        try:
            compiled = re.compile(pattern, flags=flags)
        except re.error as exc:
            raise CodingToolError(f"Invalid regular expression {pattern!r}: {exc}") from exc
    else:
        compiled = None
    literal_needle = pattern if case_sensitive else pattern.casefold()

    workspace = _root(root)
    safe_path = _safe_path(workspace, path, allow_root=True)
    if safe_path.is_file():
        scan_dir = safe_path.parent
        candidates: Iterable[tuple[Path, str, str, str]]
        candidates = [(safe_path, "file", _relative_posix(workspace, safe_path), safe_path.name)]
    elif safe_path.is_dir():
        scan_dir = safe_path
        candidates = _iter_files(scan_dir, workspace, hidden=hidden)
    else:
        raise CodingToolError(f"Not a file or directory: {path}")
    if safe_path.is_symlink():
        raise PathEscapeError(f"Symlinked paths are not allowed: {path!r}")

    matches: list[GrepMatch] = []
    for abs_path, kind, rel_root, rel_scan in candidates:
        if kind != "file":
            continue
        if not hidden and _relative_is_hidden(rel_root):
            continue
        if not _match_filters(rel_scan, rel_root, include, case_sensitive=case_sensitive):
            continue
        if _path_matches_any(rel_scan, rel_root, exclude, case_sensitive=case_sensitive):
            continue
        try:
            if max_file_bytes is not None and abs_path.stat().st_size > max_file_bytes:
                continue
            data = abs_path.read_bytes()
        except OSError:
            continue
        if max_file_bytes is not None and len(data) > max_file_bytes:
            continue
        if binary_skip and _looks_binary(data):
            continue
        if binary_skip:
            text = data.decode("utf-8")
        else:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                continue

        per_file = 0
        for line_number, line in enumerate(_split_lines(text), start=1):
            if regex:
                assert compiled is not None
                m = compiled.search(line)
                if m is None:
                    continue
                match_text = m.group(0)
                match_start: int | None = m.start()
                match_end: int | None = m.end()
            else:
                haystack = line if case_sensitive else line.casefold()
                start_idx = haystack.find(literal_needle)
                if start_idx < 0:
                    continue
                match_text = line[start_idx : start_idx + len(pattern)]
                match_start = start_idx
                match_end = start_idx + len(pattern)

            returned_line = line
            if max_line_chars is not None and len(returned_line) > max_line_chars:
                returned_line = returned_line[:max_line_chars] + "…"
            matches.append(
                GrepMatch(
                    path=rel_root,
                    line_number=line_number,
                    line=returned_line,
                    match=match_text,
                    match_start=match_start,
                    match_end=match_end,
                )
            )
            per_file += 1
            if max_matches_per_file is not None and per_file >= max_matches_per_file:
                break
            if result_limit is not None and len(matches) >= result_limit:
                return matches
        if result_limit is not None and len(matches) >= result_limit:
            return matches
    return matches


# ---------------------------------------------------------------------------
# Confirmed exact editing
# ---------------------------------------------------------------------------


def _edit_result(operation: str, root: Path, path: Path, replacements: int, written: int) -> EditResult:
    return EditResult(
        path=path,
        relative_path=_relative_display(root, path),
        operation=operation,
        replacements=replacements,
        bytes_written=written,
    )


def replace_exact(
    root: str | os.PathLike[str] | None,
    path: str | os.PathLike[str],
    old_string: str,
    new_string: str,
    *,
    replace_all: bool = False,
    confirm: ConfirmHook | None = None,
) -> EditResult:
    """Replace an exact UTF-8 string after explicit confirmation."""

    workspace = _root(root)
    target = _safe_path(workspace, path)
    if not target.is_file():
        raise CodingToolError(f"Not a file: {path}")
    if target.is_symlink():
        raise PathEscapeError(f"Symlinked paths are not allowed: {path!r}")
    if old_string == "":
        raise CodingToolError("old_string must not be empty")
    if old_string == new_string:
        raise CodingToolError("old_string and new_string must differ")

    original = _read_utf8(target)
    count = original.count(old_string)
    if count == 0:
        raise CodingToolError("old_string was not found")
    if count > 1 and not replace_all:
        raise CodingToolError(f"old_string occurs {count} times; add context or set replace_all=true")
    replacement_count = count if replace_all else 1
    updated = original.replace(old_string, new_string, replacement_count)
    relative = _relative_display(workspace, target)
    _require_confirmation(
        confirm,
        operation="replace_exact",
        root=workspace,
        path=target,
        summary=f"Replace {replacement_count} occurrence(s) in {relative}",
        details={
            "old_string": old_string,
            "new_string": new_string,
            "replace_all": replace_all,
            "occurrences": count,
        },
    )
    payload = updated.encode("utf-8")
    _atomic_write_bytes(target, payload, replace=True, mode=_file_mode(target))
    return _edit_result("replace_exact", workspace, target, replacement_count, len(payload))


def _insert_exact(
    operation: str,
    root: str | os.PathLike[str] | None,
    path: str | os.PathLike[str],
    anchor: str,
    insertion: str,
    *,
    after: bool,
    confirm: ConfirmHook | None,
) -> EditResult:
    workspace = _root(root)
    target = _safe_path(workspace, path)
    if not target.is_file():
        raise CodingToolError(f"Not a file: {path}")
    if target.is_symlink():
        raise PathEscapeError(f"Symlinked paths are not allowed: {path!r}")
    if anchor == "":
        raise CodingToolError("anchor must not be empty")
    original = _read_utf8(target)
    count = original.count(anchor)
    if count == 0:
        raise CodingToolError("anchor was not found")
    if count > 1:
        raise CodingToolError(f"anchor occurs {count} times; add context")

    match_start = original.find(anchor)
    insertion_offset = match_start + len(anchor) if after else match_start
    updated = original[:insertion_offset] + insertion + original[insertion_offset:]
    relative = _relative_display(workspace, target)
    _require_confirmation(
        confirm,
        operation=operation,
        root=workspace,
        path=target,
        summary=f"Insert {len(insertion)} character(s) {'after' if after else 'before'} anchor in {relative}",
        details={"anchor": anchor, "insertion": insertion, "position": "after" if after else "before"},
    )
    payload = updated.encode("utf-8")
    _atomic_write_bytes(target, payload, replace=True, mode=_file_mode(target))
    return _edit_result(operation, workspace, target, 1, len(payload))


def insert_before(
    root: str | os.PathLike[str] | None,
    path: str | os.PathLike[str],
    anchor: str,
    insertion: str,
    *,
    confirm: ConfirmHook | None = None,
) -> EditResult:
    """Insert text immediately before a unique exact anchor."""

    return _insert_exact("insert_before", root, path, anchor, insertion, after=False, confirm=confirm)


def insert_after(
    root: str | os.PathLike[str] | None,
    path: str | os.PathLike[str],
    anchor: str,
    insertion: str,
    *,
    confirm: ConfirmHook | None = None,
) -> EditResult:
    """Insert text immediately after a unique exact anchor."""

    return _insert_exact("insert_after", root, path, anchor, insertion, after=True, confirm=confirm)


def create_file(
    root: str | os.PathLike[str] | None,
    path: str | os.PathLike[str],
    content: str = "",
    *,
    confirm: ConfirmHook | None = None,
    create_parents: bool = True,
) -> EditResult:
    """Atomically create a new UTF-8 file after explicit confirmation."""

    workspace = _root(root)
    target = _safe_path(workspace, path)
    if os.path.lexists(os.fspath(target)):
        raise CodingToolError(f"Refusing to overwrite existing path: {path}")
    relative = _relative_display(workspace, target)
    _require_confirmation(
        confirm,
        operation="create_file",
        root=workspace,
        path=target,
        summary=f"Create {relative} ({len(content.encode('utf-8'))} bytes)",
        details={"content": content, "create_parents": create_parents, "size": len(content.encode("utf-8"))},
    )
    if not create_parents and not target.parent.is_dir():
        raise CodingToolError(f"Parent directory does not exist: {target.parent}")
    payload = content.encode("utf-8")
    _atomic_write_bytes(target, payload, replace=False)
    return _edit_result("create_file", workspace, target, 1, len(payload))


def delete_file(
    root: str | os.PathLike[str] | None,
    path: str | os.PathLike[str],
    *,
    confirm: ConfirmHook | None = None,
) -> EditResult:
    """Delete one regular workspace file after explicit confirmation."""

    workspace = _root(root)
    target = _safe_path(workspace, path, allow_root=True)
    if target == workspace:
        raise CodingToolError(f"Refusing to delete non-file or directory: {path}")
    if target.is_symlink():
        raise PathEscapeError(f"Symlinked paths are not allowed: {path!r}")
    if not target.exists():
        raise CodingToolError(f"Not a file: {path}")
    if not target.is_file():
        raise CodingToolError(f"Refusing to delete non-file or directory: {path}")
    relative = _relative_display(workspace, target)
    try:
        size = target.stat().st_size
    except OSError:
        size = 0
    _require_confirmation(
        confirm,
        operation="delete_file",
        root=workspace,
        path=target,
        summary=f"Delete {relative}",
        details={"size": size},
    )
    try:
        target.unlink()
    except OSError as exc:
        raise CodingToolError(f"Could not delete {path}: {exc}") from exc
    return _edit_result("delete_file", workspace, target, 1, 0)


# ---------------------------------------------------------------------------
# Patch parsing and application
# ---------------------------------------------------------------------------

BEGIN_PATCH_MARKER = "*** Begin Patch"
END_PATCH_MARKER = "*** End Patch"
ADD_FILE_MARKER = "*** Add File: "
DELETE_FILE_MARKER = "*** Delete File: "
UPDATE_FILE_MARKER = "*** Update File: "
MOVE_TO_MARKER = "*** Move to: "
EOF_MARKER = "*** End of File"
EMPTY_CHANGE_CONTEXT_MARKER = "@@"
CHANGE_CONTEXT_MARKER = "@@ "


@dataclass
class _OiChunk:
    change_context: str | None = None
    old_lines: list[str] = field(default_factory=list)
    new_lines: list[str] = field(default_factory=list)
    context_line_indices: list[tuple[int, int]] = field(default_factory=list)
    is_end_of_file: bool = False

    def push_context_line(self, text: str) -> None:
        self.context_line_indices.append((len(self.old_lines), len(self.new_lines)))
        self.old_lines.append(text)
        self.new_lines.append(text)


@dataclass
class _OiAddFile:
    path: str
    contents: str


@dataclass
class _OiDeleteFile:
    path: str


@dataclass
class _OiUpdateFile:
    path: str
    move_path: str | None
    chunks: list[_OiChunk]


def _push_oi_context(chunk: _OiChunk, text: str) -> None:
    chunk.push_context_line(text)


def _parse_oi_patch(patch: str) -> list[_OiAddFile | _OiDeleteFile | _OiUpdateFile]:
    if not isinstance(patch, str):
        raise PatchError("patch must be a string")
    raw_lines = patch.strip().splitlines()
    if not raw_lines:
        raise PatchError("The first line of the patch must be '*** Begin Patch'")
    if raw_lines[0].strip() != BEGIN_PATCH_MARKER:
        raise PatchError("The first line of the patch must be '*** Begin Patch'")
    if raw_lines[-1].strip() != END_PATCH_MARKER:
        raise PatchError("The last line of the patch must be '*** End Patch'")

    hunks: list[_OiAddFile | _OiDeleteFile | _OiUpdateFile] = []
    i = 1
    n = len(raw_lines)

    def ensure_update_not_empty(line: str, line_number: int) -> None:
        if hunks and isinstance(hunks[-1], _OiUpdateFile):
            last = hunks[-1]
            if not last.chunks and last.move_path is None:
                raise PatchError(
                    f"Update file hunk for path '{last.path}' is empty (line {line_number})"
                )
            if last.chunks and not last.chunks[-1].old_lines and not last.chunks[-1].new_lines:
                raise PatchError(
                    f"Unexpected line found in update hunk: {line!r}; every content line must start "
                    "with ' ' (context), '+' (added), or '-' (removed)"
                )

    while i < n:
        raw_line = raw_lines[i]
        trimmed = raw_line.strip()
        update_line = raw_line.rstrip()
        line_number = i + 1

        if trimmed == END_PATCH_MARKER:
            ensure_update_not_empty(trimmed, line_number)
            i += 1
            break

        if trimmed.startswith(ADD_FILE_MARKER):
            if hunks and isinstance(hunks[-1], _OiUpdateFile):
                last_chunks = hunks[-1].chunks
                if not last_chunks and hunks[-1].move_path is None:
                    raise PatchError(f"Update file hunk for path '{hunks[-1].path}' is empty")
                if last_chunks and not last_chunks[-1].old_lines and not last_chunks[-1].new_lines:
                    raise PatchError("Update hunk does not contain any lines")
            add_path = trimmed[len(ADD_FILE_MARKER) :].strip()
            i += 1
            contents = ""
            while i < n and raw_lines[i].startswith("+"):
                contents += raw_lines[i][1:] + "\n"
                i += 1
            hunks.append(_OiAddFile(path=add_path, contents=contents))
            continue

        if trimmed.startswith(DELETE_FILE_MARKER):
            hunks.append(_OiDeleteFile(path=trimmed[len(DELETE_FILE_MARKER) :].strip()))
            i += 1
            continue

        if trimmed.startswith(UPDATE_FILE_MARKER):
            update_path = trimmed[len(UPDATE_FILE_MARKER) :].strip()
            hunks.append(_OiUpdateFile(path=update_path, move_path=None, chunks=[]))
            i += 1
            mode_update = hunks[-1]
            assert isinstance(mode_update, _OiUpdateFile)

            while i < n:
                raw_line = raw_lines[i]
                trimmed = raw_line.strip()
                update_line = raw_line.rstrip()
                line_number = i + 1

                if trimmed == END_PATCH_MARKER or trimmed.startswith(
                    (ADD_FILE_MARKER, DELETE_FILE_MARKER, UPDATE_FILE_MARKER)
                ):
                    ensure_update_not_empty(trimmed, line_number)
                    break

                if mode_update.chunks and mode_update.chunks[-1].is_end_of_file:
                    if update_line == "":
                        i += 1
                        continue
                    if update_line != EMPTY_CHANGE_CONTEXT_MARKER and not update_line.startswith(CHANGE_CONTEXT_MARKER):
                        raise PatchError(
                            f"Expected update hunk to start with a @@ context marker, got {raw_line!r} "
                            f"(line {line_number})"
                        )

                if not mode_update.chunks and mode_update.move_path is None and trimmed.startswith(MOVE_TO_MARKER):
                    mode_update.move_path = trimmed[len(MOVE_TO_MARKER) :].strip()
                    i += 1
                    continue

                if (
                    update_line == EMPTY_CHANGE_CONTEXT_MARKER
                    or update_line.startswith(CHANGE_CONTEXT_MARKER)
                ) and mode_update.chunks and not mode_update.chunks[-1].old_lines and not mode_update.chunks[-1].new_lines:
                    raise PatchError(
                        f"Unexpected line found in update hunk: {raw_line!r}; every content line must start "
                        "with ' ', '+', or '-'"
                    )

                if update_line == EMPTY_CHANGE_CONTEXT_MARKER:
                    mode_update.chunks.append(_OiChunk())
                    i += 1
                    continue

                if update_line.startswith(CHANGE_CONTEXT_MARKER):
                    mode_update.chunks.append(_OiChunk(change_context=update_line[len(CHANGE_CONTEXT_MARKER) :]))
                    i += 1
                    continue

                if update_line == EOF_MARKER:
                    if not mode_update.chunks:
                        raise PatchError("Update hunk does not contain any lines")
                    if not mode_update.chunks[-1].old_lines and not mode_update.chunks[-1].new_lines:
                        raise PatchError("Update hunk does not contain any lines")
                    mode_update.chunks[-1].is_end_of_file = True
                    i += 1
                    continue

                if raw_line == "":
                    if not mode_update.chunks:
                        mode_update.chunks.append(_OiChunk())
                    mode_update.chunks[-1].push_context_line("")
                    i += 1
                    continue

                if raw_line.startswith(" "):
                    if not mode_update.chunks:
                        mode_update.chunks.append(_OiChunk())
                    mode_update.chunks[-1].push_context_line(raw_line[1:])
                    i += 1
                    continue

                if raw_line.startswith("+"):
                    if not mode_update.chunks:
                        mode_update.chunks.append(_OiChunk())
                    mode_update.chunks[-1].new_lines.append(raw_line[1:])
                    i += 1
                    continue

                if raw_line.startswith("-"):
                    if not mode_update.chunks:
                        mode_update.chunks.append(_OiChunk())
                    mode_update.chunks[-1].old_lines.append(raw_line[1:])
                    i += 1
                    continue

                if mode_update.chunks and (
                    mode_update.chunks[-1].old_lines or mode_update.chunks[-1].new_lines
                ):
                    raise PatchError(
                        f"Expected update hunk to start with a @@ context marker, got {raw_line!r}"
                    )
                raise PatchError(
                    f"Unexpected line found in update hunk at line {line_number}: {raw_line!r}; "
                    "every content line must start with ' ', '+', or '-'"
                )

            if trimmed == END_PATCH_MARKER:
                # The outer patch loop will not see this terminator if it was
                # consumed by break; validate and stop here.
                ensure_update_not_empty(trimmed, i + 1)
                if not mode_update.chunks and mode_update.move_path is None:
                    raise PatchError(f"Update file hunk for path '{mode_update.path}' is empty")
                i += 1
                break
            continue

        raise PatchError(
            f"Invalid hunk header at line {line_number}: {trimmed!r}; expected Add/Delete/Update File marker"
        )

    if i >= n and (not raw_lines or raw_lines[-1].strip() != END_PATCH_MARKER):
        raise PatchError("The last line of the patch must be '*** End Patch'")
    return hunks


def _normalise_seek(s: str) -> str:
    table = {
        ord("\u2010"): "-",
        ord("\u2011"): "-",
        ord("\u2012"): "-",
        ord("\u2013"): "-",
        ord("\u2014"): "-",
        ord("\u2015"): "-",
        ord("\u2212"): "-",
        ord("\u2018"): "'",
        ord("\u2019"): "'",
        ord("\u201A"): "'",
        ord("\u201B"): "'",
        ord("\u201C"): '"',
        ord("\u201D"): '"',
        ord("\u201E"): '"',
        ord("\u201F"): '"',
        ord("\u00A0"): " ",
        ord("\u2002"): " ",
        ord("\u2003"): " ",
        ord("\u2004"): " ",
        ord("\u2005"): " ",
        ord("\u2006"): " ",
        ord("\u2007"): " ",
        ord("\u2008"): " ",
        ord("\u2009"): " ",
        ord("\u200A"): " ",
        ord("\u202F"): " ",
        ord("\u205F"): " ",
        ord("\u3000"): " ",
    }
    return s.strip().translate(table)


def _find_with_passes(lines: list[str], pattern: list[str], start: int, eof: bool = False) -> int | None:
    if not pattern:
        return max(0, min(start, len(lines)))
    if len(pattern) > len(lines):
        return None
    start = max(0, min(start, len(lines)))
    pattern_len = len(pattern)
    end = len(lines) - pattern_len + 1

    def scan(matcher: Callable[[str, str], bool], scan_start: int) -> int | None:
        for i in range(scan_start, max(scan_start, end)):
            if i + pattern_len > len(lines):
                break
            ok = True
            for p_idx, pat in enumerate(pattern):
                if not matcher(lines[i + p_idx], pat):
                    ok = False
                    break
            if ok:
                return i
        return None

    def scan_passes(scan_start: int) -> int | None:
        found = scan(lambda a, b: a == b, scan_start)
        if found is not None:
            return found
        found = scan(lambda a, b: a.rstrip() == b.rstrip(), scan_start)
        if found is not None:
            return found
        found = scan(lambda a, b: a.strip() == b.strip(), scan_start)
        if found is not None:
            return found
        found = scan(lambda a, b: _normalise_seek(a) == _normalise_seek(b), scan_start)
        if found is not None:
            return found
        return None

    if not eof:
        return scan_passes(start)

    actual_eof_start = max(len(lines) - pattern_len, start)
    found = scan_passes(actual_eof_start)
    if found is not None:
        return found

    # ``*** End of File`` refers to the last content, not necessarily a final
    # blank line.  Keep the strict EOF attempt above, then retry at EOF after
    # excluding trailing blank lines.
    content_len = len(lines)
    while content_len > 0 and lines[content_len - 1].strip() == "":
        content_len -= 1
    trimmed_eof_start = max(0, content_len - pattern_len)
    search_start = max(trimmed_eof_start, start)
    if search_start == actual_eof_start:
        return None
    return scan_passes(search_start)


def _compute_replacements(original_lines: list[str], path: str, chunks: list[_OiChunk]) -> list[tuple[int, int, list[str]]]:
    replacements: list[tuple[int, int, list[str]]] = []
    line_index = 0

    for chunk in chunks:
        if chunk.change_context is not None:
            idx = _find_with_passes(original_lines, [chunk.change_context], line_index, eof=False)
            if idx is None:
                raise PatchError(f"Failed to find context {chunk.change_context!r} in {path}")
            line_index = idx + 1

        if not chunk.old_lines:
            replacements.append((len(original_lines), 0, list(chunk.new_lines)))
            continue

        pattern = list(chunk.old_lines)
        new_slice = list(chunk.new_lines)
        found = _find_with_passes(original_lines, pattern, line_index, eof=chunk.is_end_of_file)
        if found is None and pattern and pattern[-1] == "":
            pattern = pattern[:-1]
            if new_slice and new_slice[-1] == "":
                new_slice = new_slice[:-1]
            found = _find_with_passes(original_lines, pattern, line_index, eof=chunk.is_end_of_file)

        if found is None:
            expected = "\n".join(chunk.old_lines)
            raise PatchError(f"Failed to find expected lines in {path}:\n{expected}")

        start_idx = found
        old_start = 0
        new_start = 0
        for old_context, new_context in chunk.context_line_indices:
            if old_context >= len(pattern) or new_context >= len(new_slice):
                break
            if old_start != old_context or new_start != new_context:
                replacements.append(
                    (
                        start_idx + old_start,
                        old_context - old_start,
                        new_slice[new_start:new_context],
                    )
                )
            old_start = old_context + 1
            new_start = new_context + 1
        if old_start != len(pattern) or new_start != len(new_slice):
            replacements.append(
                (
                    start_idx + old_start,
                    len(pattern) - old_start,
                    new_slice[new_start:],
                )
            )
        line_index = start_idx + len(pattern)

    replacements.sort(key=lambda item: item[0])
    return replacements


def _apply_replacements(original_lines: list[str], replacements: list[tuple[int, int, list[str]]]) -> list[str]:
    result: list[str] = []
    source_index = 0
    for start_idx, old_len, new_segment in replacements:
        if start_idx < source_index:
            raise PatchError("Patch contains overlapping replacements")
        if start_idx + old_len > len(original_lines):
            raise PatchError("Patch replacement extends past end of file")
        result.extend(original_lines[source_index:start_idx])
        result.extend(new_segment)
        source_index = start_idx + old_len
    result.extend(original_lines[source_index:])
    return result


def _apply_oi_chunks(original: str, chunks: list[_OiChunk], path: str) -> str:
    if not chunks:
        return original
    newline = _detect_newline(original)
    normalized = _normalize_newlines(original)
    original_lines, trailing = _split_normalized_with_final(normalized)
    replacements = _compute_replacements(original_lines, path, chunks)
    result_lines = _apply_replacements(original_lines, replacements)
    return _render_normalized_result(result_lines, trailing, newline)


@dataclass
class _UnifiedHunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: list[tuple[str, str]]
    new_no_newline_at_eof: bool = False
    old_no_newline_at_eof: bool = False


@dataclass
class _UnifiedFile:
    old_path: str | None
    new_path: str | None
    hunks: list[_UnifiedHunk] = field(default_factory=list)
    rename_from: str | None = None
    rename_to: str | None = None
    add: bool = False
    delete: bool = False


_HUNK_HEADER_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@(?:\s(.*))?$")


def _clean_unified_path(raw: str) -> str | None:
    value = raw.strip()
    if value == "/dev/null":
        return None
    if "\t" in value:
        value = value.split("\t", 1)[0]
    if value == "":
        raise PatchError("Empty unified diff path")
    if value.startswith('"') or value.endswith('"'):
        raise PatchError(f"Quoted unified diff paths are not supported: {raw!r}")
    if value.startswith(("a/", "b/")):
        value = value[2:]
    return value


def _apply_unified_hunks(original_lines: list[str], hunks: list[_UnifiedHunk], path: str) -> list[str]:
    result = list(original_lines)
    delta = 0

    for hunk in hunks:
        old_segment = [text for prefix, text in hunk.lines if prefix in (" ", "-")]
        new_segment = [text for prefix, text in hunk.lines if prefix in (" ", "+")]
        hint = max(0, (hunk.old_start - 1 if hunk.old_start > 0 else 0) + delta)
        if old_segment:
            found = _find_with_passes(result, old_segment, hint, eof=False)
            if found is None:
                found = _find_with_passes(result, old_segment, 0, eof=False)
            if found is None:
                expected = "\n".join(old_segment)
                raise PatchError(f"Failed to find hunk context in {path}:\n{expected}")
            start_idx = found
        else:
            # Unified pure-insertion hunks address the position after old_start
            # original lines.  Clamp to current file boundaries.
            if hunk.old_count == 0:
                pos = max(0, hunk.old_start + delta)
            else:
                pos = hint
            start_idx = min(len(result), max(0, pos))
            if hunk.old_start == 0 and hunk.old_count == 0:
                start_idx = 0
            elif hunk.old_start >= 1 and hunk.old_count == 0 and not result:
                start_idx = 0
            elif hunk.old_start >= len(original_lines) and hunk.old_count == 0:
                start_idx = len(result)

        removed_len = len(old_segment)
        result[start_idx : start_idx + removed_len] = new_segment
        delta += len(new_segment) - removed_len
    return result


def _render_unified_result(
    original: str,
    result_lines: list[str],
    *,
    output_no_newline: bool | None = None,
) -> str:
    newline = _detect_newline(original)
    trailing = original.endswith(("\n", "\r")) if original else False
    if output_no_newline is not None:
        trailing = not output_no_newline
    return _render_normalized_result(result_lines, trailing, newline)


def _apply_unified_to_string(original: str, hunks: list[_UnifiedHunk], path: str, *, output_no_newline: bool | None = None) -> str:
    newline = _detect_newline(original)
    normalized = _normalize_newlines(original)
    original_lines, trailing = _split_normalized_with_final(normalized)
    result_lines = _apply_unified_hunks(original_lines, hunks, path)
    if output_no_newline is not None:
        trailing = not output_no_newline
    return _render_normalized_result(result_lines, trailing, newline)


def _parse_unified_diff(patch: str) -> list[_UnifiedFile]:
    if not isinstance(patch, str):
        raise PatchError("patch must be a string")
    lines = _normalize_newlines(patch).split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    files: list[_UnifiedFile] = []
    i = 0
    n = len(lines)

    rename_from: str | None = None
    rename_to: str | None = None
    while i < n:
        line = lines[i]
        if line.startswith("diff --git "):
            rename_from = None
            rename_to = None
            i += 1
            # Capture rename-only or rename-with-contents metadata until the
            # next file header/hunk.
            while i < n and not lines[i].startswith(("--- ", "diff --git ", "@@ ")):
                if lines[i].startswith("rename from "):
                    rename_from = lines[i][len("rename from ") :].strip()
                elif lines[i].startswith("rename to "):
                    rename_to = lines[i][len("rename to ") :].strip()
                elif lines[i].startswith("*** "):
                    break
                i += 1
            if i < n and lines[i].startswith("@@ ") and rename_from and rename_to:
                raise PatchError("Malformed rename hunk without ---/+++ headers")
            if (i >= n or not lines[i].startswith("--- ")) and rename_from and rename_to:
                files.append(
                    _UnifiedFile(
                        old_path=rename_from,
                        new_path=rename_to,
                        rename_from=rename_from,
                        rename_to=rename_to,
                    )
                )
            continue

        if not line.startswith("--- "):
            i += 1
            continue

        old_path = _clean_unified_path(line[4:])
        if i + 1 >= n or not lines[i + 1].startswith("+++ "):
            raise PatchError(f"Malformed unified diff: expected +++ after {line!r}")
        new_path = _clean_unified_path(lines[i + 1][4:])
        i += 2
        hunks: list[_UnifiedHunk] = []
        while i < n and lines[i].startswith("@@"):
            header = lines[i]
            match = _HUNK_HEADER_RE.match(header)
            if match is None:
                raise PatchError(f"malformed unified hunk header: {header!r}")
            old_start = int(match.group(1))
            old_count = int(match.group(2)) if match.group(2) is not None else 1
            new_start = int(match.group(3))
            new_count = int(match.group(4)) if match.group(4) is not None else 1
            i += 1
            hunk_lines: list[tuple[str, str]] = []
            hunk = _UnifiedHunk(old_start, old_count, new_start, new_count, hunk_lines)
            while i < n:
                current = lines[i]
                if current.startswith("@@"):
                    break
                if current.startswith("diff --git "):
                    break
                if current.startswith("--- ") and i + 1 < n and lines[i + 1].startswith("+++ "):
                    break
                if current.startswith("\\ No newline at end of file"):
                    # The marker applies to the preceding +/- line.  Track
                    # output-side no-final-newline for rendering; matching does
                    # not require reading original terminators beyond content.
                    if hunk_lines:
                        prev_prefix, _prev_text = hunk_lines[-1]
                        if prev_prefix in ("+", " "):
                            hunk.new_no_newline_at_eof = True
                        if prev_prefix in ("-", " "):
                            hunk.old_no_newline_at_eof = True
                    i += 1
                    continue
                if current == "":
                    # Git emits a single leading space for blank context.  Be
                    # lenient with producers that strip it.
                    hunk_lines.append((" ", ""))
                    i += 1
                    continue
                prefix = current[0]
                if prefix not in (" ", "+", "-"):
                    break
                hunk_lines.append((prefix, current[1:]))
                i += 1
            hunks.append(hunk)

        files.append(
            _UnifiedFile(
                old_path=old_path,
                new_path=new_path,
                hunks=hunks,
                rename_from=rename_from,
                rename_to=rename_to,
                add=old_path is None,
                delete=new_path is None,
            )
        )
        rename_from = None
        rename_to = None

    if not files:
        first_line = lines[0].strip() if lines else ""
        if first_line.startswith(("--- ", "+++ ", "diff --git ", "@@ ")):
            raise PatchError("No unified diff file headers found")
        raise PatchError(
            "The first line of the patch must be '*** Begin Patch' or a unified diff header; "
            "No unified diff file headers found"
        )
    return files


@dataclass
class _AddPlanned:
    path: Path
    relative_path: str
    original_path: str | None
    original: bytes | None
    original_mode: int | None
    content: bytes
    mode: int | None = None


@dataclass
class _UpdatePlanned:
    path: Path
    relative_path: str
    original: bytes
    original_mode: int | None
    content: bytes


@dataclass
class _DeletePlanned:
    path: Path
    relative_path: str
    original: bytes
    original_mode: int | None


@dataclass
class _MovePlanned:
    source: Path
    target: Path
    relative_source: str
    relative_target: str
    original: bytes
    original_mode: int | None
    content: bytes


_PlannedChange = _AddPlanned | _UpdatePlanned | _DeletePlanned | _MovePlanned


def _existing_bytes_for_update(root: Path, source: Path, relative: str) -> bytes:
    if source.is_symlink():
        raise PatchError(f"Symlinked patch targets are not allowed: {relative}")
    if not source.exists():
        raise PatchError(f"Update target does not exist: {relative}")
    if not source.is_file():
        raise PatchError(f"Update target is not a regular file: {relative}")
    data = _read_bytes(source, what="patch target")
    if b"\x00" in data:
        raise PatchError(f"Cannot patch binary file with NUL bytes: {relative}")
    return data


def _decode_patch_source(data: bytes, relative: str) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PatchError(f"Patch target is not UTF-8 text: {relative}") from exc


def _check_new_target(root: Path, target: Path, relative: str, operation: str) -> None:
    if os.path.lexists(os.fspath(target)):
        raise PatchError(f"{operation}: target already exists: {relative}")
    if target.is_symlink():
        raise PatchError(f"{operation}: symlinked targets are not allowed: {relative}")


def _same_path(a: Path, b: Path) -> bool:
    return os.path.normcase(os.fspath(a)) == os.path.normcase(os.fspath(b))


def _patch_safe_path(root: Path, patch_path: str, operation: str) -> Path:
    return _safe_patch_path(root, patch_path, operation=operation)


def _plan_oi_changes(root: Path, hunks: list[_OiAddFile | _OiDeleteFile | _OiUpdateFile]) -> list[_PlannedChange]:
    changes: list[_PlannedChange] = []
    seen_targets: set[Path] = set()
    seen_sources: set[Path] = set()

    def note_target(target: Path, operation: str) -> None:
        if target in seen_targets:
            raise PatchError(f"{operation}: duplicate target in patch: {_relative_display(root, target)}")
        seen_targets.add(target)

    for hunk in hunks:
        if isinstance(hunk, _OiAddFile):
            relative = _relative_display(root, root / hunk.path)
            target = _patch_safe_path(root, hunk.path, "Add File")
            relative = _relative_display(root, target)
            note_target(target, "Add File")
            _check_new_target(root, target, relative, "Add File")
            content = hunk.contents.encode("utf-8")
            changes.append(_AddPlanned(target, relative, None, None, None, content))
            continue

        if isinstance(hunk, _OiDeleteFile):
            source = _patch_safe_path(root, hunk.path, "Delete File")
            relative = _relative_display(root, source)
            note_target(source, "Delete File")
            original = _existing_bytes_for_update(root, source, relative)
            changes.append(_DeletePlanned(source, relative, original, _file_mode(source)))
            continue

        source = _patch_safe_path(root, hunk.path, "Update File")
        source_relative = _relative_display(root, source)
        original = _existing_bytes_for_update(root, source, source_relative)
        original_text = _decode_patch_source(original, source_relative)
        updated_text = _apply_oi_chunks(original_text, hunk.chunks, source_relative)
        updated_bytes = updated_text.encode("utf-8")

        if hunk.move_path:
            target = _patch_safe_path(root, hunk.move_path, "Move to")
            target_relative = _relative_display(root, target)
            if _same_path(source, target):
                raise PatchError(f"Move to: source and destination are identical: {source_relative}")
            _check_new_target(root, target, target_relative, "Move to")
            note_target(source, "Update File")
            note_target(target, "Move to")
            changes.append(
                _MovePlanned(
                    source=source,
                    target=target,
                    relative_source=source_relative,
                    relative_target=target_relative,
                    original=original,
                    original_mode=_file_mode(source),
                    content=updated_bytes,
                )
            )
        else:
            note_target(source, "Update File")
            if source in seen_sources:
                raise PatchError(f"Update File: duplicate source in patch: {source_relative}")
            seen_sources.add(source)
            changes.append(
                _UpdatePlanned(
                    path=source,
                    relative_path=source_relative,
                    original=original,
                    original_mode=_file_mode(source),
                    content=updated_bytes,
                )
            )

    return changes


def _unified_relative_path(value: str) -> str:
    if value.startswith(("a/", "b/")):
        return value[2:]
    return value


def _plan_unified_changes(root: Path, files: list[_UnifiedFile]) -> list[_PlannedChange]:
    changes: list[_PlannedChange] = []
    seen_targets: set[Path] = set()

    def note_target(target: Path, operation: str) -> None:
        if target in seen_targets:
            raise PatchError(f"{operation}: duplicate target in patch: {_relative_display(root, target)}")
        seen_targets.add(target)

    for file in files:
        rename_source = file.rename_from or file.old_path
        rename_target = file.rename_to or file.new_path
        rename_only = (
            file.rename_from is not None
            and file.rename_to is not None
            and not file.hunks
            and file.old_path == file.rename_from
            and file.new_path == file.rename_to
        )

        if rename_only:
            source_path = _patch_safe_path(root, _unified_relative_path(file.rename_from or ""), "rename from")
            target_path = _patch_safe_path(root, _unified_relative_path(file.rename_to or ""), "rename to")
            source_rel = _relative_display(root, source_path)
            target_rel = _relative_display(root, target_path)
            original = _existing_bytes_for_update(root, source_path, source_rel)
            _check_new_target(root, target_path, target_rel, "rename to")
            note_target(source_path, "rename")
            note_target(target_path, "rename")
            changes.append(_MovePlanned(source_path, target_path, source_rel, target_rel, original, _file_mode(source_path), original))
            continue

        if file.old_path is None:
            if file.new_path is None:
                raise PatchError("Unified diff has neither source nor destination")
            target = _patch_safe_path(root, file.new_path, "Add File")
            rel = _relative_display(root, target)
            _check_new_target(root, target, rel, "Add File")
            note_target(target, "Add File")
            empty = "" if file.add else ""
            if not file.hunks:
                content = b""
            else:
                rendered = _apply_unified_to_string(empty, file.hunks, rel, output_no_newline=file.hunks[-1].new_no_newline_at_eof)
                content = rendered.encode("utf-8")
            changes.append(_AddPlanned(target, rel, None, None, None, content))
            continue

        source = _patch_safe_path(root, file.old_path, "Update File")
        source_rel = _relative_display(root, source)
        original = _existing_bytes_for_update(root, source, source_rel)
        original_text = _decode_patch_source(original, source_rel)

        if file.delete:
            note_target(source, "Delete File")
            # Validate removals when hunks are present, but Git may emit a
            # header-only deletion for an empty file.
            if file.hunks:
                _apply_unified_to_string(original_text, file.hunks, source_rel)
            changes.append(_DeletePlanned(source, source_rel, original, _file_mode(source)))
            continue

        if file.new_path is None:
            raise PatchError(f"Delete target has no /dev/null header: {source_rel}")

        if _same_path(source, source):
            pass
        target_path = _patch_safe_path(root, file.new_path, "Update File destination")
        target_rel = _relative_display(root, target_path)

        output_no_newline = file.hunks[-1].new_no_newline_at_eof if file.hunks else None
        updated_text = _apply_unified_to_string(original_text, file.hunks, source_rel, output_no_newline=output_no_newline)
        updated = updated_text.encode("utf-8")

        if not _same_path(source, target_path):
            _check_new_target(root, target_path, target_rel, "rename to")
            note_target(source, "rename")
            note_target(target_path, "rename")
            changes.append(_MovePlanned(source, target_path, source_rel, target_rel, original, _file_mode(source), updated))
        else:
            note_target(source, "Update File")
            changes.append(_UpdatePlanned(source, source_rel, original, _file_mode(source), updated))

    return changes


def _paths_for_change(change: _PlannedChange) -> list[tuple[Path, bytes | None, int | None]]:
    if isinstance(change, _AddPlanned):
        return [(change.path, None, None)]
    if isinstance(change, _UpdatePlanned):
        return [(change.path, change.original, change.original_mode)]
    if isinstance(change, _DeletePlanned):
        return [(change.path, change.original, change.original_mode)]
    return [
        (change.source, change.original, change.original_mode),
        (change.target, None, None),
    ]


def _commit_changes(changes: list[_PlannedChange]) -> PatchResult:
    added: list[str] = []
    updated: list[str] = []
    deleted: list[str] = []
    moved: list[tuple[str, str]] = []
    patch_changes: list[PatchChange] = []

    affected: list[Path] = []
    for change in changes:
        for path, _original, _mode in _paths_for_change(change):
            if path not in affected:
                affected.append(path)

    snapshots: dict[Path, tuple[bool, bytes | None, int | None]] = {}
    for path in affected:
        exists = os.path.lexists(os.fspath(path))
        snapshots[path] = (
            exists,
            _read_bytes(path) if exists and path.is_file() and not path.is_symlink() else None,
            _file_mode(path) if exists else None,
        )

    touched: list[Path] = []

    def mark(path: Path) -> None:
        if path not in touched:
            touched.append(path)

    try:
        for change in changes:
            if isinstance(change, _AddPlanned):
                _atomic_write_bytes(change.path, change.content, replace=False, mode=change.mode)
                mark(change.path)
                added.append(change.relative_path)
                patch_changes.append(PatchChange("add", change.relative_path))
            elif isinstance(change, _UpdatePlanned):
                _atomic_write_bytes(change.path, change.content, replace=True, mode=change.original_mode)
                mark(change.path)
                updated.append(change.relative_path)
                patch_changes.append(PatchChange("update", change.relative_path))
            elif isinstance(change, _DeletePlanned):
                try:
                    change.path.unlink()
                except OSError as exc:
                    raise CodingToolError(f"Could not delete patch target {change.relative_path}: {exc}") from exc
                mark(change.path)
                deleted.append(change.relative_path)
                patch_changes.append(PatchChange("delete", change.relative_path))
            elif isinstance(change, _MovePlanned):
                _atomic_write_bytes(change.target, change.content, replace=False, mode=change.original_mode)
                mark(change.target)
                try:
                    change.source.unlink()
                except OSError as exc:
                    raise CodingToolError(f"Could not remove move source {change.relative_source}: {exc}") from exc
                mark(change.source)
                moved.append((change.relative_source, change.relative_target))
                patch_changes.append(PatchChange("move", change.relative_target, change.relative_source))
            else:  # pragma: no cover - exhaustiveness guard
                raise PatchError(f"Unknown planned change: {change!r}")
    except Exception:
        # Best-effort rollback for partial multi-file patches.  Individual file
        # replacement itself is atomic; rollback restores pre-patch contents.
        for path in reversed(touched):
            existed, original, mode = snapshots.get(path, (False, None, None))
            try:
                if existed:
                    if original is None:
                        # We only snapshot regular files in this safe module.
                        pass
                    else:
                        _atomic_write_bytes(path, original, replace=True, mode=mode)
                elif os.path.lexists(os.fspath(path)):
                    if path.is_dir() and not path.is_symlink():
                        shutil.rmtree(path)
                    else:
                        path.unlink()
            except Exception:
                pass
        # Restore sources/targets not in touched as a defensive measure.
        for path, (existed, original, mode) in snapshots.items():
            if path in touched:
                continue
            if existed and original is not None and not os.path.lexists(os.fspath(path)):
                try:
                    _atomic_write_bytes(path, original, replace=True, mode=mode)
                except Exception:
                    pass
        raise

    return PatchResult(added=added, updated=updated, deleted=deleted, moved=moved, changes=patch_changes)


def _looks_like_oi_patch(patch_text: str) -> bool:
    stripped = patch_text.strip()
    return stripped.startswith(BEGIN_PATCH_MARKER) or BEGIN_PATCH_MARKER in stripped[:200]


def apply_patch(
    root: str | os.PathLike[str] | None,
    patch: str,
    *,
    confirm: ConfirmHook | None = None,
    format: str | None = None,
) -> PatchResult:
    """Apply an Open Interpreter or common unified diff patch safely.

    ``format`` may be ``"openinterpreter"``/``"oi"``/``"apply_patch"`` or
    ``"unified"``/``"unified_diff"``/``"diff"``.  If omitted, the patch marker
    chooses Open Interpreter format and otherwise unified diff is attempted.

    All hunks are parsed and checked before any filesystem mutation.  Paths are
    resolved beneath ``root``; absolute escapes, ``..`` escapes, symlinked
    components, unsafe patch targets, malformed hunks, and failed context match
    are rejected.  Individual files are replaced atomically, and validation
    failures change nothing.  Commit failures trigger best-effort rollback.
    """

    workspace = _root(root)
    if not isinstance(patch, str):
        raise PatchError("patch must be a string")
    if patch.strip() == "":
        raise PatchError("patch must not be empty")

    patch_kind = (format or "").lower().replace("-", "_")
    use_oi = _looks_like_oi_patch(patch) if not patch_kind else patch_kind in (
        "openinterpreter",
        "open_interpreter",
        "oi",
        "apply_patch",
        "applypatch",
        "codex",
    )
    if patch_kind in ("unified", "unified_diff", "diff", "git"):
        use_oi = False
    elif patch_kind and patch_kind not in (
        "openinterpreter",
        "open_interpreter",
        "oi",
        "apply_patch",
        "applypatch",
        "codex",
    ):
        raise PatchError(f"Unsupported patch format: {format!r}")

    if use_oi:
        oi_hunks = _parse_oi_patch(patch)
        changes = _plan_oi_changes(workspace, oi_hunks)
    else:
        unified_files = _parse_unified_diff(patch)
        changes = _plan_unified_changes(workspace, unified_files)

    if confirm is not None:
        affected_paths: list[Path] = []
        for change in changes:
            for path, _original, _mode in _paths_for_change(change):
                if path not in affected_paths:
                    affected_paths.append(path)
        first_path = affected_paths[0] if affected_paths else workspace
        _require_confirmation(
            confirm,
            operation="apply_patch",
            root=workspace,
            path=first_path,
            summary=f"Apply patch affecting {len(affected_paths)} path(s)",
            details={"paths": [_relative_display(workspace, p) for p in affected_paths], "changes": len(changes)},
        )

    return _commit_changes(changes)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

_SHELL_ALIASES = {
    "system": "system",
    "default": "system",
    "shell": "system",
    "sh": "sh",
    "bash": "bash",
    "zsh": "zsh",
    "fish": "fish",
    "powershell": "powershell",
    "powershell.exe": "powershell",
    "pwsh": "pwsh",
    "pwsh.exe": "pwsh",
    "cmd": "cmd",
    "cmd.exe": "cmd",
    "none": "none",
    "false": "none",
}


def _truncate_output(output: str, limit: int | None, *, stream: str) -> tuple[str, bool]:
    if limit is None or len(output) <= limit:
        return output, False
    if limit < 0:
        raise CommandError("max_output_chars must be non-negative")
    omitted = len(output) - limit
    marker = f"\n… {stream} output truncated ({omitted} characters omitted)"
    return output[:limit] + marker, True


def _command_env(env_allowlist: Sequence[str] | None, env_overrides: dict[str, str] | None) -> dict[str, str]:
    if env_allowlist is None:
        result = dict(os.environ)
    else:
        allowed = set(env_allowlist)
        result = {key: value for key, value in os.environ.items() if key in allowed}
    if env_overrides:
        for key, value in env_overrides.items():
            if "\x00" in key or "\x00" in value:
                raise CommandError("NUL bytes are not allowed in environment variables")
            result[str(key)] = str(value)
    return result


def _shell_kind(shell: str | bool | None) -> str | None:
    if shell is None or shell is False:
        return None
    if shell is True:
        return "system"
    value = os.fspath(shell) if isinstance(shell, os.PathLike) else str(shell)
    key = value.lower().replace("\\", "/").rsplit("/", 1)[-1]
    if key.endswith(".exe"):
        key = key[:-4]
    key = key + ".exe" if key in ("cmd", "powershell", "pwsh") and os.name == "nt" else key
    if key == "cmd.exe":
        key = "cmd"
    if key == "powershell.exe":
        key = "powershell"
    if key == "pwsh.exe":
        key = "pwsh"
    kind = _SHELL_ALIASES.get(key, _SHELL_ALIASES.get(value.lower(), key))
    if kind == "none":
        return None
    return kind


def _kill_process_tree(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    if _OS_NAME == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        process.kill()
    except OSError:
        pass


def _output_bytes(value: str | bytes | None) -> bytes:
    if value is None:
        return b""
    if isinstance(value, bytes):
        return value
    return value.encode("utf-8", errors="replace")


def run_command(
    command: str | Sequence[str],
    *,
    root: str | os.PathLike[str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
    max_output_chars: int | None = MAX_OUTPUT_CHARS,
    env_allowlist: Sequence[str] | None = None,
    env: dict[str, str] | None = None,
    shell: str | bool | None = None,
    timeout_seconds: float | None = None,
    output_limit: int | None = None,
) -> CommandResult:
    """Run a command with checked cwd, timeout, truncation, env, shell choice.

    ``command`` may be an argv list (recommended).  With ``shell=None`` a
    string is tokenized with :mod:`shlex`, not interpreted by a shell.  Choose
    ``shell="sh"``, ``"bash"``, ``"zsh"``, ``"fish"``, ``"powershell"``,
    ``"pwsh"``, ``"cmd"``, ``"system"``, or ``shell=True`` explicitly.  For
    shell modes a string command is required.  ``shell="none"`` forces argv
    mode.  ``shell`` is never enabled implicitly.

    Non-zero exits are returned, not raised.  Timed-out processes are killed
    (including their POSIX process group when available) and ``timed_out`` is
    set.  ``max_output_chars`` applies independently to stdout and stderr;
    omitted output is marked.  ``timeout_seconds`` and ``output_limit`` are
    aliases.  Output is decoded as UTF-8 with replacement.

    ``cwd`` must name an existing directory beneath ``root``.  ``env_allowlist``
    filters inherited environment variables; ``env`` explicitly overrides or
    adds variables.  Environment values are not logged.  Checking ``cwd`` is
    not a sandbox: arbitrary shell commands can otherwise access the machine,
    so callers must separately enforce execution policy.
    """

    workspace = _root(root)
    if timeout_seconds is not None:
        timeout = timeout_seconds
    if output_limit is not None:
        max_output_chars = output_limit
    if timeout is not None:
        if timeout <= 0:
            raise CommandError("timeout must be positive or None")
        timeout = float(timeout)
    if max_output_chars is not None and max_output_chars < 0:
        raise CommandError("max_output_chars must be non-negative")

    if isinstance(command, (str, bytes, os.PathLike)):
        command_text = os.fspath(command)
        if isinstance(command_text, bytes):
            command_text = command_text.decode("utf-8", errors="replace")
        command_text = str(command_text)
    else:
        command_text = None
    if command_text is not None and command_text.strip() == "":
        raise CommandError("command must not be empty")
    if not isinstance(command, str) and command_text is not None:
        raise CommandError("command paths are not accepted; provide a string or argv list")
    if isinstance(command, Sequence) and not isinstance(command, str) and len(command) == 0:
        raise CommandError("command must not be empty")

    shell_kind = _shell_kind(shell)
    shell_command: str | None = None
    if shell_kind:
        if command_text is None:
            # Shell commands can also be supplied as a one-element argv list or
            # an argv list that is joined explicitly.  Prefer requiring a
            # string for clarity, but accept list + shell by safely shell
            # quoting argv rather than concatenating raw strings.
            argv_input = [os.fspath(part) for part in command]
            if len(argv_input) == 1:
                shell_command = str(argv_input[0])
            else:
                shell_command = shlex.join(str(part) for part in argv_input) if os.name == "posix" else " ".join(str(part) for part in argv_input)
        else:
            shell_command = command_text
        if shell_command.strip() == "":
            raise CommandError("command must not be empty")

        if shell_kind == "system":
            if os.name == "nt":
                argv = [os.environ.get("COMSPEC", "cmd.exe"), "/C", shell_command]
            else:
                shell_path = os.environ.get("SHELL", "/bin/sh")
                # ``shell=True`` in Python uses /bin/sh; honoring SHELL would
                # accidentally select a user login shell.  Use /bin/sh unless
                # the caller named a shell explicitly.
                shell_path = "/bin/sh" if shell is True or shell == "system" else shell_path
                argv = [shell_path, "-c", shell_command]
        elif shell_kind in ("sh", "bash", "zsh", "fish"):
            argv = [shell_kind, "-c", shell_command]
        elif shell_kind in ("powershell", "pwsh"):
            exe = "powershell" if shell_kind == "powershell" else "pwsh"
            argv = [exe, "-NoProfile", "-Command", shell_command]
        elif shell_kind == "cmd":
            exe = os.environ.get("COMSPEC", "cmd.exe") if os.name == "nt" else "cmd"
            argv = [exe, "/C", shell_command]
        else:
            raise CommandError(f"Unsupported shell: {shell!r}")
    else:
        if command_text is not None:
            try:
                argv = shlex.split(command_text, posix=os.name != "nt")
            except ValueError as exc:
                raise CommandError(f"Could not parse command string: {exc}") from exc
        else:
            argv = [os.fspath(part) for part in command]  # type: ignore[union-attr]
            if any(isinstance(part, bytes) for part in command):  # type: ignore[union-attr]
                raise CommandError("argv entries must be strings, not bytes")
            argv = [str(part) for part in argv]
        shell_command = None
    if not argv or any(part == "" for part in argv):
        raise CommandError("command contains empty argv entries")
    if any("\x00" in part for part in argv):
        raise CommandError("NUL bytes are not allowed in command arguments")

    if cwd is None:
        command_cwd = workspace
    else:
        cwd_path = os.fspath(cwd)
        if isinstance(cwd_path, bytes):
            raise CommandError("cwd must be a string or os.PathLike[str], not bytes")
        try:
            command_cwd = _safe_path(workspace, cwd_path, allow_root=True)
        except PathEscapeError as exc:
            raise CommandError(f"cwd checks failed: {exc}") from exc
    if not command_cwd.is_dir():
        raise CommandError(f"cwd is not an existing directory inside workspace root: {cwd}")
    if command_cwd.is_symlink():
        raise CommandError(f"cwd symlinks are not allowed: {cwd}")

    env_block = _command_env(env_allowlist, env)
    started = time.monotonic()
    popen_kwargs: dict[str, Any] = {}
    if _OS_NAME == "posix":
        popen_kwargs["start_new_session"] = True
    try:
        process: subprocess.Popen[bytes] = subprocess.Popen(
            argv,
            cwd=os.fspath(command_cwd),
            env=env_block,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            **popen_kwargs,
        )
    except OSError as exc:
        raise CommandError(f"Could not run command {argv[0]!r}: {exc}") from exc

    timed_out = False
    try:
        raw_stdout, raw_stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        partial_stdout = _output_bytes(exc.output or exc.stdout)
        partial_stderr = _output_bytes(exc.stderr)
        # On a heavily loaded system a very short timeout can expire before the
        # child has emitted anything. Give already-flushed output a brief chance
        # to arrive before terminating, while preserving output read so far.
        if not partial_stdout and not partial_stderr:
            try:
                late_stdout, late_stderr = process.communicate(timeout=0.1)
                partial_stdout = _output_bytes(late_stdout) or partial_stdout
                partial_stderr = _output_bytes(late_stderr) or partial_stderr
            except subprocess.TimeoutExpired as late_exc:
                partial_stdout = _output_bytes(late_exc.output or late_exc.stdout) or partial_stdout
                partial_stderr = _output_bytes(late_exc.stderr) or partial_stderr
        raw_stdout = partial_stdout
        raw_stderr = partial_stderr
        _kill_process_tree(process)
        try:
            remaining_stdout, remaining_stderr = process.communicate(timeout=5)
            raw_stdout = remaining_stdout or partial_stdout
            raw_stderr = remaining_stderr or partial_stderr
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError:
                pass
            try:
                remaining_stdout, remaining_stderr = process.communicate(timeout=5)
                raw_stdout = remaining_stdout or partial_stdout
                raw_stderr = remaining_stderr or partial_stderr
            except subprocess.TimeoutExpired:
                pass
    duration = time.monotonic() - started
    stdout = (raw_stdout or b"").decode("utf-8", errors="replace")
    stderr = (raw_stderr or b"").decode("utf-8", errors="replace")
    stdout, stdout_truncated = _truncate_output(stdout, max_output_chars, stream="stdout")
    stderr, stderr_truncated = _truncate_output(stderr, max_output_chars, stream="stderr")
    return CommandResult(
        command=list(argv),
        shell_command=shell_command,
        cwd=command_cwd,
        returncode=process.returncode if not timed_out else None,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        truncated_stdout=stdout_truncated,
        truncated_stderr=stderr_truncated,
        duration_seconds=duration,
        shell=shell_kind,
    )


# ---------------------------------------------------------------------------
# Git
# ---------------------------------------------------------------------------

_GIT_ENV_REMOVE = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CEILING_DIRECTORIES",
    "GIT_CONFIG",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
    "GIT_OBJECT_DIRECTORY",
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_GRAFT_FILE",
    "GIT_NO_REPLACE_OBJECTS",
    "GIT_REPLACE_REF_BASE",
    "GIT_PREFIX",
    "GIT_SHALLOW_FILE",
    "GIT_COMMON_DIR",
)


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    for name in _GIT_ENV_REMOVE:
        env.pop(name, None)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_PAGER"] = "cat"
    env["PAGER"] = "cat"
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    return env


def _run_git(root: Path, args: Sequence[str], *, check: bool = True, timeout: float = 30.0) -> CommandResult:
    argv = [
        "git",
        "-c",
        f"core.hooksPath={os.devnull}",
        "-c",
        "core.fsmonitor=",
        "-c",
        "attr.tree=",
        "-c",
        "core.attributesFile=",
        "--no-pager",
        *[str(arg) for arg in args],
    ]
    if shutil.which("git") is None:
        raise GitError("Git executable is not available on PATH")
    try:
        completed = subprocess.run(
            argv,
            cwd=os.fspath(root),
            env=_git_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"Git command timed out: git {' '.join(args)}") from exc
    except OSError as exc:
        raise GitError(f"Could not run Git: {exc}") from exc

    stdout = (completed.stdout or b"").decode("utf-8", errors="replace")
    stderr = (completed.stderr or b"").decode("utf-8", errors="replace")
    result = CommandResult(
        command=argv,
        shell_command=None,
        cwd=root,
        returncode=completed.returncode,
        stdout=stdout,
        stderr=stderr,
        timed_out=False,
        truncated_stdout=False,
        truncated_stderr=False,
        duration_seconds=0.0,
    )
    if check and completed.returncode != 0:
        message = stderr.strip() or stdout.strip() or f"git {' '.join(args)} failed"
        raise GitError(f"Git command failed ({completed.returncode}): {message}")
    return result


def _git_repo_dir(root: str | os.PathLike[str] | None) -> Path:
    workspace = _root(root)
    return workspace


def git_root(root: str | os.PathLike[str] | None = None) -> Path:
    """Return the canonical Git repository/worktree root."""

    workspace = _root(root)
    result = _run_git(workspace, ["rev-parse", "--show-toplevel"], check=False)
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip() or "not a Git repository"
        raise GitError(f"Could not find Git root for {workspace}: {message}")
    value = result.stdout.strip()
    if not value:
        raise GitError(f"Could not find Git root for {workspace}: empty output")
    try:
        return Path(value).resolve(strict=False)
    except OSError:
        return Path(value).absolute()


def git_status(root: str | os.PathLike[str] | None = None) -> list[GitStatusEntry]:
    """Return parsed ``git status --porcelain=v1 -z`` entries."""

    workspace = _root(root)
    result = _run_git(
        workspace,
        ["status", "--porcelain=v1", "-z", "--untracked-files=all", "--find-renames"],
    )
    output = result.stdout
    entries: list[GitStatusEntry] = []
    parts = output.split("\x00")
    i = 0
    while i < len(parts):
        record = parts[i]
        i += 1
        if not record:
            continue
        if len(record) < 3:
            raise GitError(f"Could not parse Git status record: {record!r}")
        xy = record[:2]
        path = record[3:] if len(record) >= 3 else ""
        original_path: str | None = None
        x, y = xy[0], xy[1]
        # Porcelain v1 -z rename/copy records are XY NEW\0OLD\0.
        if x in ("R", "C") or y in ("R", "C"):
            if i < len(parts):
                original_path = parts[i]
                i += 1
        entries.append(
            GitStatusEntry(
                path=path,
                index_status=x,
                worktree_status=y,
                original_path=original_path,
            )
        )
    return entries


def git_diff(
    root: str | os.PathLike[str] | None = None,
    *,
    path: str | os.PathLike[str] | None = None,
    staged: bool = False,
    cached: bool | None = None,
    revision: str | None = None,
    context_lines: int | None = None,
    max_output_chars: int | None = None,
) -> str:
    """Return a Git diff, optionally staged and/or restricted to a safe path."""

    workspace = _root(root)
    args = ["diff", "--no-ext-diff", "--no-color"]
    if context_lines is not None:
        if context_lines < 0:
            raise GitError("context_lines must be non-negative")
        args.append(f"--unified={context_lines}")
    if cached is not None:
        staged = cached
    if staged:
        args.append("--staged")
    if revision is not None:
        if revision.startswith("-") or "\x00" in revision:
            raise GitError("Unsafe Git revision")
        args.append(revision)
    if path is not None:
        try:
            safe = _safe_path(workspace, path)
        except PathEscapeError as exc:
            raise GitError(f"path checks failed: {exc}") from exc
        relative = _relative_display(workspace, safe)
        args.extend(["--", relative])
    result = _run_git(workspace, args)
    if max_output_chars is not None:
        truncated, _ = _truncate_output(result.stdout, max_output_chars, stream="stdout")
        return truncated
    return result.stdout


def git_current_branch(root: str | os.PathLike[str] | None = None) -> str | None:
    """Return current branch name, or ``None`` for detached HEAD."""

    workspace = _root(root)
    result = _run_git(workspace, ["branch", "--show-current"])
    branch = result.stdout.strip()
    return branch or None


def git_changed_files(root: str | os.PathLike[str] | None = None) -> list[str]:
    """Return sorted repo-relative paths changed in index, worktree, or untracked."""

    changed: set[str] = set()
    for entry in git_status(root):
        changed.add(entry.path)
    return sorted(changed)


def git_log(
    root: str | os.PathLike[str] | None = None,
    *,
    limit: int = 20,
    path: str | os.PathLike[str] | None = None,
    revision: str | None = None,
) -> list[GitLogEntry]:
    """Return recent commits, newest first."""

    workspace = _root(root)
    if limit < 1:
        raise GitError("limit must be positive")
    fmt = "%H%x1f%h%x1f%an%x1f%ae%x1f%aI%x1f%s%x1e"
    args = ["log", f"-n{limit}", f"--format={fmt}"]
    if revision is not None:
        if revision.startswith("-") or "\x00" in revision:
            raise GitError("Unsafe Git revision")
        args.append(revision)
    if path is not None:
        try:
            safe = _safe_path(workspace, path)
        except PathEscapeError as exc:
            raise GitError(f"path checks failed: {exc}") from exc
        relative = _relative_display(workspace, safe)
        args.extend(["--", relative])
    result = _run_git(workspace, args)
    entries: list[GitLogEntry] = []
    for raw_record in result.stdout.split("\x1e"):
        if not raw_record.strip("\r\n"):
            continue
        record = raw_record.lstrip("\r\n")
        fields = record.split("\x1f", 5)
        if len(fields) != 6:
            if not raw_record.strip():
                continue
            raise GitError(f"Could not parse Git log record: {raw_record!r}")
        commit, short_commit, author, author_email, date, subject = fields
        subject = subject.rstrip("\r\n")
        entries.append(GitLogEntry(commit, short_commit, author, author_email, date, subject))
    return entries


# ---------------------------------------------------------------------------
# Worktrees
# ---------------------------------------------------------------------------


def _parse_worktree_porcelain(output: str, current_root: Path) -> list[WorktreeInfo]:
    output = output.replace("\r\n", "\n").replace("\r", "\n")
    records = re.split(r"\n\s*\n", output.strip()) if output.strip() else []
    worktrees: list[WorktreeInfo] = []
    current_resolved = current_root.resolve(strict=False)

    for record in records:
        info: dict[str, Any] = {
            "path": None,
            "head": None,
            "branch": None,
            "bare": False,
            "detached": False,
            "locked": False,
            "lock_reason": None,
            "prunable": False,
            "prune_reason": None,
        }
        for line in record.split("\n"):
            if not line:
                continue
            key, _, value = line.partition(" ")
            if key == "worktree":
                info["path"] = value
            elif key == "HEAD":
                info["head"] = value
            elif key == "branch":
                branch = value
                if branch.startswith("refs/heads/"):
                    branch = branch[len("refs/heads/") :]
                info["branch"] = branch
            elif key == "detached":
                info["detached"] = True
            elif key == "bare":
                info["bare"] = True
            elif key == "locked":
                info["locked"] = True
                info["lock_reason"] = value or None
            elif key == "prunable":
                info["prunable"] = True
                info["prune_reason"] = value or None
        if not info["path"]:
            continue
        path = Path(str(info["path"])).resolve(strict=False)
        worktrees.append(
            WorktreeInfo(
                path=path,
                head=info["head"],
                branch=info["branch"],
                bare=bool(info["bare"]),
                detached=bool(info["detached"]),
                locked=bool(info["locked"]),
                lock_reason=info["lock_reason"],
                prunable=bool(info["prunable"]),
                prune_reason=info["prune_reason"],
                current=path == current_resolved,
            )
        )
    worktrees.sort(key=lambda item: str(item.path))
    return worktrees


def worktree_list(root: str | os.PathLike[str] | None = None) -> list[WorktreeInfo]:
    """List Git worktrees for the repository containing ``root``."""

    workspace = _root(root)
    result = _run_git(workspace, ["worktree", "list", "--porcelain"])
    return _parse_worktree_porcelain(result.stdout, workspace)


def _validate_worktree_name(name: str) -> str:
    if name == "":
        raise WorktreeError("worktree name must not be empty")
    if name.startswith("-") or name.startswith("~"):
        raise WorktreeError("unsafe worktree name")
    if "\x00" in name or "\n" in name or "\r" in name:
        raise WorktreeError("unsafe worktree name")
    if any(part == ".." for part in name.replace("\\", "/").split("/")):
        raise WorktreeError("worktree name escapes workspace root")
    return name


def _validate_branch_name(root: Path, branch: str) -> None:
    if branch == "":
        raise WorktreeError("branch must not be empty")
    if branch.startswith("-") or "\x00" in branch or "\n" in branch or "\r" in branch:
        raise WorktreeError("unsafe branch name")
    check = _run_git(root, ["check-ref-format", "--branch", branch], check=False)
    if check.returncode != 0:
        message = check.stderr.strip() or check.stdout.strip() or "invalid branch name"
        raise WorktreeError(f"Invalid branch name {branch!r}: {message}")


def _worktree_destination(workspace: Path, name: str, path: str | os.PathLike[str] | None) -> tuple[Path, str]:
    if path is not None:
        raw_dest = os.fspath(path)
        if isinstance(raw_dest, bytes):
            raise WorktreeError("worktree path must be str or os.PathLike[str]")
        try:
            dest = _safe_path(workspace, raw_dest)
        except PathEscapeError as exc:
            raise WorktreeError(str(exc)) from exc
        return dest, raw_dest
    safe_name = _validate_worktree_name(os.fspath(name) if isinstance(name, os.PathLike) else str(name))
    if os.path.isabs(safe_name) or _WINDOWS_DRIVE_RE.match(safe_name):
        try:
            dest = _safe_path(workspace, safe_name)
        except PathEscapeError as exc:
            raise WorktreeError(str(exc)) from exc
    elif "/" in safe_name or "\\" in safe_name:
        try:
            dest = _safe_path(workspace, safe_name)
        except PathEscapeError as exc:
            raise WorktreeError(str(exc)) from exc
    else:
        try:
            dest = _safe_path(workspace, Path(".worktrees") / safe_name)
        except PathEscapeError as exc:
            raise WorktreeError(str(exc)) from exc
    return dest, safe_name


def worktree_create(
    root: str | os.PathLike[str] | None = None,
    name: str = "feature",
    *,
    branch: str | None = None,
    base: str = "HEAD",
    path: str | os.PathLike[str] | None = None,
    directory: str | os.PathLike[str] | None = None,
) -> WorktreeInfo:
    """Create a linked Git worktree beneath ``root``.

    Simple ``name`` values are placed in ``root/.worktrees/name``.  ``path``
    (or ``directory``) may choose another destination, but it must remain
    beneath the workspace root and must not exist.  If ``branch`` is supplied,
    a new branch is created from ``base``; otherwise Git creates a detached
    worktree at ``base``.  Base/revision names beginning with ``-`` and NUL are
    rejected.  No deletion/force operation is performed.
    """

    workspace = _root(root)
    repo_root = git_root(workspace)
    if path is not None and directory is not None:
        raise WorktreeError("Use only one of path or directory")
    explicit_path = path if path is not None else directory
    destination, _name = _worktree_destination(workspace, name, explicit_path)
    if os.path.lexists(os.fspath(destination)):
        raise WorktreeError(f"Worktree destination already exists: {destination}")
    if destination == repo_root or repo_root in destination.parents and destination == repo_root:
        raise WorktreeError("Cannot replace repository root")
    if branch is not None:
        _validate_branch_name(repo_root, branch)
    if base == "" or base.startswith("-") or "\x00" in base:
        raise WorktreeError("Unsafe Git base revision")
    if not _is_relative_to(destination, workspace):
        raise WorktreeError("Worktree destination escapes workspace root")

    args = ["worktree", "add"]
    if branch:
        args.extend(["-b", branch])
    else:
        args.append("--detach")
    args.extend([os.fspath(destination), base])
    try:
        _run_git(repo_root, args)
    except GitError as exc:
        raise WorktreeError(str(exc)) from exc

    # ``git worktree list`` paths are canonical; find our newly registered
    # checkout by canonical destination rather than returning synthetic data.
    resolved_destination = destination.resolve(strict=False)
    for info in worktree_list(workspace):
        if info.path == resolved_destination:
            return info
    # Some Git versions return a registration path with platform aliases; fall
    # back to honest minimal output rather than claiming verification.
    return WorktreeInfo(path=resolved_destination, branch=branch, detached=branch is None)


def _registered_worktree(root: Path, target: Path) -> WorktreeInfo:
    resolved = target.resolve(strict=False)
    for info in worktree_list(root):
        if info.path == resolved:
            return info
    raise WorktreeError(f"Not a registered worktree in this repository: {target}")


def worktree_remove(
    root: str | os.PathLike[str] | None = None,
    name: str | os.PathLike[str] = "feature",
    *,
    force: bool = False,
    directory: str | os.PathLike[str] | None = None,
    path: str | os.PathLike[str] | None = None,
) -> bool:
    """Remove a registered worktree; never force unless ``force=True``.

    With ``force=False`` (the default), Git refuses dirty, untracked, locked,
    or otherwise unsafe removal.  ``force=True`` explicitly requests
    ``git worktree remove --force``; it is never inferred.  The repository's
    primary worktree cannot be removed, and targets must remain inside the
    workspace root.  Locked worktrees are not unlocked.  No directory tree is
    recursively deleted by this function; Git performs any removal only after
    its own checks.
    """

    workspace = _root(root)
    repo_root = git_root(workspace)
    if directory is not None or path is not None:
        if directory is not None and path is not None:
            raise WorktreeError("Use only one of directory or path")
        raw_dest = os.fspath(directory if directory is not None else path or "")
        if isinstance(raw_dest, bytes):
            raise WorktreeError("worktree path must be str or os.PathLike[str]")
        try:
            target = _safe_path(workspace, raw_dest)
        except PathEscapeError as exc:
            raise WorktreeError(str(exc)) from exc
    else:
        raw_name = os.fspath(name)
        if isinstance(raw_name, bytes):
            raise WorktreeError("worktree name must be str or os.PathLike[str]")
        target, _ = _worktree_destination(workspace, str(raw_name), None)

    if not _is_relative_to(target, workspace):
        raise WorktreeError("Worktree removal target escapes workspace root")
    info = _registered_worktree(workspace, target)
    if info.bare:
        raise WorktreeError("Refusing to remove bare repository")
    if info.path == repo_root:
        raise WorktreeError("Refusing to remove the primary repository worktree")
    if info.path == workspace.resolve(strict=False):
        raise WorktreeError("Refusing to remove the current workspace worktree")
    # Never permit removing outside-root worktrees even when force=True.
    if not _is_relative_to(info.path, workspace.resolve(strict=False)):
        raise WorktreeError("Registered worktree is outside workspace root")

    args = ["worktree", "remove"]
    if force:
        args.append("--force")
    args.append(os.fspath(info.path))
    try:
        _run_git(repo_root, args)
    except GitError as exc:
        message = str(exc)
        if not force:
            message += " (pass force=True only when forced removal is explicitly requested)"
        raise WorktreeError(message) from exc
    return True


# ---------------------------------------------------------------------------
# File watcher
# ---------------------------------------------------------------------------


class FileWatcher:
    """Simple polling watcher based on repeatable snapshot/diff scans."""

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        path: str | os.PathLike[str] = ".",
        *,
        hidden: bool = False,
        include: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        case_sensitive: bool = True,
        max_file_bytes: int | None = None,
    ) -> None:
        self.root = _root(root)
        self.scan_dir = _safe_path(self.root, path, allow_root=True)
        if not self.scan_dir.is_dir():
            raise CodingToolError(f"Not a directory: {path}")
        if self.scan_dir.is_symlink():
            raise PathEscapeError(f"Symlinked paths are not allowed: {path!r}")
        self.hidden = hidden
        self.include = list(include) if include is not None else None
        self.exclude = list(exclude) if exclude is not None else None
        self.case_sensitive = case_sensitive
        self.max_file_bytes = max_file_bytes
        if max_file_bytes is not None and max_file_bytes < 1:
            raise CodingToolError("max_file_bytes must be positive")
        self._last_snapshot: dict[str, FileState] | None = None

    def snapshot(self) -> dict[str, FileState]:
        """Return current regular-file states keyed by workspace-relative path."""

        result: dict[str, FileState] = {}
        for abs_path, kind, rel_root, rel_scan in _iter_files(self.scan_dir, self.root, hidden=self.hidden):
            if kind != "file":
                continue
            if not self.hidden and _relative_is_hidden(rel_root):
                continue
            if not _match_filters(rel_scan, rel_root, self.include, case_sensitive=self.case_sensitive):
                continue
            if _path_matches_any(rel_scan, rel_root, self.exclude, case_sensitive=self.case_sensitive):
                continue
            if abs_path.is_symlink():
                continue
            try:
                stat_result = abs_path.stat()
                if self.max_file_bytes is not None and stat_result.st_size > self.max_file_bytes:
                    continue
                data = abs_path.read_bytes()
                if self.max_file_bytes is not None and len(data) > self.max_file_bytes:
                    continue
                mtime_ns = stat_result.st_mtime_ns
            except OSError:
                continue
            digest = hashlib.sha256(data).hexdigest()
            result[rel_root] = FileState(path=rel_root, size=len(data), mtime_ns=mtime_ns, sha256=digest)
        return result

    @staticmethod
    def diff(previous: dict[str, FileState], current: dict[str, FileState]) -> FileWatcherDiff:
        """Compare two snapshots by content digest, size, and path."""

        previous_keys = set(previous)
        current_keys = set(current)
        added = sorted(current_keys - previous_keys)
        removed = sorted(previous_keys - current_keys)
        modified = sorted(
            key
            for key in previous_keys & current_keys
            if previous[key].sha256 != current[key].sha256
            or previous[key].size != current[key].size
            or previous[key].mtime_ns != current[key].mtime_ns
        )
        return FileWatcherDiff(added=added, removed=removed, modified=modified)

    def scan(self) -> FileWatcherDiff:
        """Snapshot current state, diff against previous scan, and remember it."""

        current = self.snapshot()
        previous = self._last_snapshot if self._last_snapshot is not None else {}
        difference = self.diff(previous, current) if self._last_snapshot is not None else FileWatcherDiff(
            added=sorted(current), removed=[], modified=[]
        )
        self._last_snapshot = current
        return difference

    def reset(self, snapshot: dict[str, FileState] | None = None) -> None:
        """Set the baseline for later :meth:`scan` calls."""

        self._last_snapshot = self.snapshot() if snapshot is None else dict(snapshot)

    def check(self) -> FileWatcherDiff:
        """Alias for :meth:`scan`."""

        return self.scan()


__all__ = [
    "CODE_MODE_AVAILABLE",
    "CODE_MODE_UNAVAILABLE_REASON",
    "CodingToolError",
    "CommandError",
    "CommandResult",
    "Confirmation",
    "ConfirmationDenied",
    "ConfirmationRequired",
    "ConfirmationRequest",
    "ConfirmHook",
    "EditResult",
    "FileState",
    "FileWatcher",
    "FileWatcherDiff",
    "GitError",
    "GitLogEntry",
    "GitStatusEntry",
    "GrepMatch",
    "MAX_OUTPUT_CHARS",
    "PatchChange",
    "PatchError",
    "PatchResult",
    "PathEscapeError",
    "TreeEntry",
    "WorktreeError",
    "WorktreeInfo",
    "apply_patch",
    "code_mode_available",
    "create_file",
    "delete_file",
    "git_changed_files",
    "git_current_branch",
    "git_diff",
    "git_log",
    "git_root",
    "git_status",
    "glob_files",
    "grep_files",
    "insert_after",
    "insert_before",
    "list_tree",
    "read_chunks",
    "read_lines",
    "replace_exact",
    "run_command",
    "worktree_create",
    "worktree_list",
    "worktree_remove",
]
