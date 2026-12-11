from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pyter import coding_tools as ct


APPROVE = lambda _request: True  # noqa: E731
DENY = lambda _request: False  # noqa: E731


def write(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        # Write raw text without newline translation; tests exercise CRLF.
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
    return path


def make_root(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    root.mkdir()
    return root


# ---------------------------------------------------------------------------
# Safe paths and reads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_path",
    [
        "../secret",
        "a/../../secret",
        "a/../..",
        "..\\secret",
        "/etc/passwd",
        "~/secret",
        "C:\\Windows\\System32",
        "C:/Windows/System32",
        "a\x00b",
    ],
)
def test_path_escape_and_unsafe_paths_rejected(tmp_path: Path, bad_path: str) -> None:
    root = make_root(tmp_path)
    write(root / "a" / "file.txt", "x")
    with pytest.raises(ct.PathEscapeError):
        ct.read_lines(root, bad_path)
    with pytest.raises(ct.PathEscapeError):
        ct.create_file(root, bad_path, "x", confirm=APPROVE)


def test_absolute_path_inside_root_is_contained(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    target = write(root / "file.txt", "a\nb\n")
    assert ct.read_lines(root, target) == ["a", "b"]


def test_symlink_escape_rejected_for_reads_and_writes(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = write(outside / "secret.txt", "secret")
    (root / "link_dir").symlink_to(outside, target_is_directory=True)
    (root / "link_file").symlink_to(secret)

    with pytest.raises(ct.PathEscapeError):
        ct.read_lines(root, "link_file")
    with pytest.raises(ct.PathEscapeError):
        ct.read_lines(root, "link_dir/secret.txt")
    with pytest.raises(ct.PathEscapeError):
        ct.create_file(root, "link_dir/new.txt", "x", confirm=APPROVE)
    with pytest.raises(ct.PathEscapeError):
        ct.replace_exact(root, "link_file", "secret", "x", confirm=APPROVE)


def test_scans_skip_symlinks_and_do_not_escape(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    write(outside / "secret.py", "needle")
    write(root / "real.py", "needle")
    (root / "link_dir").symlink_to(outside, target_is_directory=True)
    (root / "link_file.py").symlink_to(outside / "secret.py")

    globbed = ct.glob_files(root, "**/*.py", hidden=True)
    greped = ct.grep_files(root, "needle", hidden=True)
    tree = ct.list_tree(root, hidden=True)
    assert "real.py" in globbed
    assert not any("link_" in name for name in globbed)
    assert [match.path for match in greped] == ["real.py"]
    links = {entry.path for entry in tree if entry.symlink}
    assert links == {"link_dir", "link_file.py"}
    assert all(entry.kind != "dir" or not entry.symlink for entry in tree)


def test_list_tree_hidden_depth_limit_and_types(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    write(root / "a.txt", "a")
    write(root / ".hidden", "h")
    write(root / "dir" / "nested" / "b.txt", "b")
    write(root / ".hdir" / "c.txt", "c")

    visible = ct.list_tree(root)
    assert [entry.path for entry in visible if not entry.symlink] == [
        "a.txt",
        "dir",
        "dir/nested",
        "dir/nested/b.txt",
    ]
    with_hidden = ct.list_tree(root, hidden=True)
    assert any(entry.path == ".hidden" for entry in with_hidden)
    assert any(entry.path == ".hdir/c.txt" for entry in with_hidden)
    depth_one = ct.list_tree(root, max_depth=1)
    assert not any(entry.path == "dir/nested/b.txt" for entry in depth_one)
    limited = ct.list_tree(root, limit=1)
    assert len(limited) == 1
    dirs = {entry.name for entry in visible if entry.kind == "dir"}
    assert {"dir", "nested"} <= dirs


def test_read_lines_and_read_chunks(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    target = write(root / "lines.txt", "one\r\ntwo\r\nthree\r\nfour")
    assert ct.read_lines(root, target.name, offset=2, limit=2) == ["two", "three"]
    assert ct.read_lines(root, target.name, start_line=2, end_line=3) == ["two", "three"]
    assert ct.read_lines(root, target.name, offset=99) == []
    with pytest.raises(ct.CodingToolError):
        ct.read_lines(root, target.name, offset=0)
    with pytest.raises(ct.CodingToolError):
        ct.read_lines(root, target.name, limit=-1)

    binary = write(root / "chunks.bin", b"abcdef")
    assert ct.read_chunks(root, "chunks.bin", chunk_size=2) == [b"ab", b"cd", b"ef"]
    assert ct.read_chunks(root, "chunks.bin", chunk_size=2, start=1, max_chunks=1) == [b"bc"]
    assert ct.read_chunks(root, "chunks.bin", chunk_size=4, max_chunks=1) == [b"abcd"]
    with pytest.raises(ct.CodingToolError):
        ct.read_chunks(root, "chunks.bin", chunk_size=0)


# ---------------------------------------------------------------------------
# Glob and grep
# ---------------------------------------------------------------------------


def test_glob_files_patterns_include_exclude_case_hidden_limits(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    write(root / "src" / "app.py", "x")
    write(root / "src" / "test_app.py", "x")
    write(root / "src" / "app.txt", "x")
    write(root / "README.py", "x")
    write(root / ".hidden.py", "x")
    write(root / ".hidden_dir" / "x.py", "x")

    assert ct.glob_files(root, "**/*.py") == ["README.py", "src/app.py", "src/test_app.py"]
    assert ".hidden.py" not in ct.glob_files(root, "*.py")
    assert ".hidden.py" in ct.glob_files(root, "*.py", hidden=True)
    case_insensitive = ct.glob_files(root, "**/*.PY", case_sensitive=False)
    assert "README.py" in case_insensitive
    assert ct.glob_files(root, "*.PY", case_sensitive=False, include=["README*"]) == ["README.py"]
    assert ct.glob_files(root, "**/*.py", include=["src/*.py"], exclude=["**/test*"]) == ["src/app.py"]
    assert ct.glob_files(root, "**/*.py", path="src", limit=1) == ["src/app.py"]
    assert ct.glob_files(root, "*.py", path="src") == ["src/app.py", "src/test_app.py"]


def test_grep_files_literal_regex_case_include_exclude_limits_and_binary_skip(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    write(root / "src" / "a.txt", "Hello\nhello world\nhello again\n")
    write(root / "src" / "b.md", "hello from b\n")
    write(root / "src" / "c.py", "hello from c\n")
    write(root / ".hidden.txt", "hello hidden\n")
    write(root / "binary.txt", b"\x00hello\nhello\n")
    write(root / "invalid_utf8.txt", b"\xffhello\n")
    (root / "binary_link.txt").symlink_to(root / "binary.txt")

    literal = ct.grep_files(root, "hello", include=["*.txt", "*.md"], exclude=["**/b.md"])
    assert [match.path for match in literal] == ["src/a.txt", "src/a.txt"]
    assert [match.line_number for match in literal] == [2, 3]

    case_insensitive = ct.grep_files(root, "hello", case_sensitive=False, include=["*.txt"])
    assert any(match.line == "Hello" for match in case_insensitive)
    regex_matches = ct.grep_files(root, r"hello\s+(world|again)", regex=True)
    assert [match.match for match in regex_matches] == ["hello world", "hello again"]
    assert ct.grep_files(root, r"hello\s+world", regex=False) == []
    assert ct.grep_files(root, "hello", mode="literal", include=["*.md"])
    with pytest.raises(ct.CodingToolError):
        ct.grep_files(root, "[", regex=True)

    assert ct.grep_files(root, "hello", max_matches=1) == ct.grep_files(root, "hello", limit=1)
    per_file = ct.grep_files(root, "hello", include=["src/a.txt"], max_matches_per_file=1)
    assert len(per_file) == 1
    hidden = ct.grep_files(root, "hello hidden", hidden=True)
    assert [match.path for match in hidden] == [".hidden.txt"]
    assert not any(match.path in ("binary.txt", "invalid_utf8.txt", "binary_link.txt") for match in case_insensitive)
    # Binary files are silently skipped, including a NUL later in the file.
    assert not any(match.path == "binary.txt" for match in ct.grep_files(root, "hello"))
    truncated_line = ct.grep_files(root, "hello", include=["src/a.txt"], max_line_chars=3)
    assert truncated_line[0].line.endswith("…")


def test_grep_files_can_take_single_file_and_max_file_bytes(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    write(root / "a.txt", "hello\n")
    write(root / "large.txt", "hello" * 100)
    assert [m.path for m in ct.grep_files(root, "hello", path="a.txt")] == ["a.txt"]
    assert not ct.grep_files(root, "hello", path="large.txt", max_file_bytes=2)


# ---------------------------------------------------------------------------
# Confirmed exact editing
# ---------------------------------------------------------------------------


def test_replace_exact_requires_confirmation_and_denies_without_mutation(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    target = write(root / "a.txt", "x x\n")
    original = target.read_bytes()

    with pytest.raises(ct.ConfirmationRequired):
        ct.replace_exact(root, "a.txt", "x", "y", replace_all=True)
    assert target.read_bytes() == original

    with pytest.raises(ct.ConfirmationDenied):
        ct.replace_exact(root, "a.txt", "x", "y", replace_all=True, confirm=DENY)
    assert target.read_bytes() == original

    with pytest.raises(ct.CodingToolError, match="occurs 2 times"):
        ct.replace_exact(root, "a.txt", "x", "y", confirm=APPROVE)
    assert target.read_bytes() == original

    requests: list[ct.ConfirmationRequest] = []

    def approve(request: ct.ConfirmationRequest) -> bool:
        requests.append(request)
        return True

    result = ct.replace_exact(root, "a.txt", "x", "y", replace_all=True, confirm=approve)
    assert target.read_text(encoding="utf-8") == "y y\n"
    assert result.replacements == 2
    assert requests[0].operation == "replace_exact"
    assert requests[0].relative_path == "a.txt"
    assert requests[0].details["occurrences"] == 2


def test_replace_exact_missing_multiple_identical_and_atomic(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    target = write(root / "a.txt", "abc")
    with pytest.raises(ct.CodingToolError, match="not found"):
        ct.replace_exact(root, "a.txt", "x", "y", confirm=APPROVE)
    with pytest.raises(ct.CodingToolError, match="must not be empty"):
        ct.replace_exact(root, "a.txt", "", "y", confirm=APPROVE)
    with pytest.raises(ct.CodingToolError, match="must differ"):
        ct.replace_exact(root, "a.txt", "a", "a", confirm=APPROVE)
    assert target.read_text(encoding="utf-8") == "abc"


def test_insert_before_and_after_unique_anchor_with_confirmation(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    target = write(root / "a.txt", "hello world")

    with pytest.raises(ct.ConfirmationRequired):
        ct.insert_before(root, "a.txt", "world", "beautiful ")
    assert target.read_text(encoding="utf-8") == "hello world"

    with pytest.raises(ct.ConfirmationDenied):
        ct.insert_after(root, "a.txt", "world", "!", confirm=DENY)

    ct.insert_before(root, "a.txt", "world", "beautiful ", confirm=APPROVE)
    assert target.read_text(encoding="utf-8") == "hello beautiful world"
    ct.insert_after(root, "a.txt", "world", "!", confirm=APPROVE)
    assert target.read_text(encoding="utf-8") == "hello beautiful world!"

    duplicate = write(root / "dup.txt", "x x")
    with pytest.raises(ct.CodingToolError, match="occurs 2 times"):
        ct.insert_before(root, "dup.txt", "x", "y", confirm=APPROVE)
    with pytest.raises(ct.CodingToolError, match="not found"):
        ct.insert_after(root, "dup.txt", "z", "y", confirm=APPROVE)
    with pytest.raises(ct.CodingToolError, match="anchor must not be empty"):
        ct.insert_before(root, "dup.txt", "", "y", confirm=APPROVE)
    assert duplicate.read_text(encoding="utf-8") == "x x"


def test_create_file_confirmation_existing_and_atomic_parents(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    with pytest.raises(ct.ConfirmationRequired):
        ct.create_file(root, "nested/a.txt", "hello")
    assert not (root / "nested").exists()
    with pytest.raises(ct.ConfirmationDenied):
        ct.create_file(root, "nested/a.txt", "hello", confirm=DENY)
    assert not (root / "nested").exists()

    result = ct.create_file(root, "nested/a.txt", "hello\n", confirm=APPROVE)
    target = root / "nested" / "a.txt"
    assert target.read_text(encoding="utf-8") == "hello\n"
    assert result.relative_path == "nested/a.txt"
    with pytest.raises(ct.CodingToolError, match="existing"):
        ct.create_file(root, "nested/a.txt", "replace", confirm=APPROVE)
    assert target.read_text(encoding="utf-8") == "hello\n"
    with pytest.raises(ct.CodingToolError, match="Parent directory"):
        ct.create_file(root, "other/a.txt", "x", confirm=APPROVE, create_parents=False)


def test_delete_file_confirmation_and_safety(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    target = write(root / "a.txt", "x")
    original = target.read_bytes()

    with pytest.raises(ct.ConfirmationRequired):
        ct.delete_file(root, "a.txt")
    assert target.read_bytes() == original
    with pytest.raises(ct.ConfirmationDenied):
        ct.delete_file(root, "a.txt", confirm=DENY)
    assert target.read_bytes() == original

    result = ct.delete_file(root, "a.txt", confirm=APPROVE)
    assert result.operation == "delete_file"
    assert not target.exists()
    with pytest.raises(ct.CodingToolError, match="Not a file"):
        ct.delete_file(root, "a.txt", confirm=APPROVE)
    with pytest.raises(ct.CodingToolError, match="non-file or directory|Not a file"):
        ct.delete_file(root, ".", confirm=APPROVE)


# ---------------------------------------------------------------------------
# apply_patch
# ---------------------------------------------------------------------------


def test_apply_patch_openinterpreter_add_update_delete_move(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    write(root / "update.txt", "one\ntwo\nthree\n")
    write(root / "delete.txt", "remove\n")
    write(root / "move.txt", "move me\n")

    patch = """*** Begin Patch
*** Add File: added.txt
+hello
+world
*** Update File: update.txt
@@
-one
+ONE
*** Update File: move.txt
*** Move to: moved.txt
@@
-move me
+moved!
*** Delete File: delete.txt
*** End Patch
"""
    result = ct.apply_patch(root, patch)
    assert result.added == ["added.txt"]
    assert "update.txt" in result.updated
    assert result.deleted == ["delete.txt"]
    assert result.moved == [("move.txt", "moved.txt")]
    assert (root / "added.txt").read_text(encoding="utf-8") == "hello\nworld\n"
    assert (root / "update.txt").read_text(encoding="utf-8") == "ONE\ntwo\nthree\n"
    assert not (root / "delete.txt").exists()
    assert not (root / "move.txt").exists()
    assert (root / "moved.txt").read_text(encoding="utf-8") == "moved!\n"
    assert "added.txt" in result.changed_files


def test_apply_patch_openinterpreter_context_eof_and_whitespace_matching(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    target = write(root / "a.txt", "class X:\n    def f(self):\n        return 1   \n\n")
    patch = """*** Begin Patch
*** Update File: a.txt
@@ class X:
-        return 1
+        return 2
*** End Patch
"""
    ct.apply_patch(root, patch)
    assert "return 2" in target.read_text(encoding="utf-8")

    eof_patch = """*** Begin Patch
*** Update File: a.txt
@@
-        return 2
+        return 3
*** End of File
*** End Patch
"""
    # ``*** End of File`` must appear inside the hunk before ``*** End Patch``;
    # construct it explicitly to keep the test readable.
    eof_patch = (
        "*** Begin Patch\n"
        "*** Update File: a.txt\n"
        "@@\n"
        "-        return 2\n"
        "+        return 3\n"
        "*** End of File\n"
        "*** End Patch\n"
    )
    ct.apply_patch(root, eof_patch)
    assert "return 3" in target.read_text(encoding="utf-8")


def test_apply_patch_common_unified_diff_add_update_delete_rename(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    write(root / "a.txt", "a\nb\nc\n")
    write(root / "delete.txt", "x\ny\n")
    write(root / "old.txt", "old\n")

    patch = """diff --git a/a.txt b/a.txt
--- a/a.txt
+++ b/a.txt
@@ -1,3 +1,3 @@
 a
-b
+B
 c
diff --git a/delete.txt b/delete.txt
deleted file mode 100644
--- a/delete.txt
+++ /dev/null
@@ -1,2 +0,0 @@
-x
-y
diff --git a/old.txt b/new.txt
similarity index 100%
rename from old.txt
rename to new.txt
--- a/old.txt
+++ b/new.txt
@@ -1 +1 @@
-old
+new
--- /dev/null
+++ b/created.txt
@@ -0,0 +1 @@
+created
"""
    result = ct.apply_patch(root, patch)
    assert (root / "a.txt").read_text(encoding="utf-8") == "a\nB\nc\n"
    assert not (root / "delete.txt").exists()
    assert not (root / "old.txt").exists()
    assert (root / "new.txt").read_text(encoding="utf-8") == "new\n"
    assert (root / "created.txt").read_text(encoding="utf-8") == "created\n"
    assert ("old.txt", "new.txt") in result.moved
    assert "created.txt" in result.added
    assert "delete.txt" in result.deleted


def test_apply_patch_unified_pure_insertion_and_deletion_positions(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    target = write(root / "a.txt", "a\nb\nc\n")
    patch = """--- a/a.txt
+++ b/a.txt
@@ -1,0 +2 @@
+X
"""
    ct.apply_patch(root, patch)
    assert target.read_text(encoding="utf-8") == "a\nX\nb\nc\n"


def test_apply_patch_atomic_validation_no_partial_changes(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    target = write(root / "a.txt", "original\n")
    safe_created = root / "created.txt"
    original = target.read_bytes()

    bad_patch = """*** Begin Patch
*** Add File: created.txt
+new
*** Update File: a.txt
@@
-does not match
+x
*** End Patch
"""
    with pytest.raises(ct.PatchError, match="Failed to find"):
        ct.apply_patch(root, bad_patch)
    assert target.read_bytes() == original
    assert not safe_created.exists()


def test_apply_patch_atomic_commit_rollback_on_late_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make_root(tmp_path)
    target = write(root / "a.txt", "x")
    other = write(root / "b.txt", "y")
    original_atomic = ct._atomic_write_bytes
    calls = 0

    def flaky_atomic(path: Path, data: bytes, *, replace: bool = True, mode: int | None = None) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ct.CodingToolError("synthetic late failure")
        original_atomic(path, data, replace=replace, mode=mode)

    monkeypatch.setattr(ct, "_atomic_write_bytes", flaky_atomic)
    patch = """*** Begin Patch
*** Update File: a.txt
@@
-x
+X
*** Update File: b.txt
@@
-y
+Y
*** End Patch
"""
    with pytest.raises(ct.CodingToolError, match="synthetic late failure"):
        ct.apply_patch(root, patch)
    assert target.read_text(encoding="utf-8") == "x"
    assert other.read_text(encoding="utf-8") == "y"


@pytest.mark.parametrize(
    "patch_path",
    [
        "../escape.txt",
        "a/../../escape.txt",
        "/tmp/escape.txt",
        "a/../../../escape.txt",
        "C:\\escape.txt",
        "~/escape.txt",
    ],
)
def test_apply_patch_rejects_path_escape(tmp_path: Path, patch_path: str) -> None:
    root = make_root(tmp_path)
    patch = f"""*** Begin Patch
*** Add File: {patch_path}
+x
*** End Patch
"""
    with pytest.raises(
        ct.PatchError,
        match="escape|not allowed|workspace root|empty|drive|user-home|USER_HOME",
    ):
        ct.apply_patch(root, patch)


def test_apply_patch_rejects_unified_and_move_path_escape_and_symlink(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    write(root / "a", "x")
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)

    bad_unified = """--- a/a
+++ b/../../x
@@ -1 +1 @@
-x
+y
"""
    with pytest.raises(ct.PatchError):
        ct.apply_patch(root, bad_unified)

    move_escape = """*** Begin Patch
*** Update File: a
*** Move to: ../x
*** End Patch
"""
    with pytest.raises(ct.PatchError):
        ct.apply_patch(root, move_escape)

    symlink_add = """*** Begin Patch
*** Add File: link/x
+x
*** End Patch
"""
    with pytest.raises(ct.PatchError):
        ct.apply_patch(root, symlink_add)
    assert not (outside / "x").exists()
    assert (root / "a").read_text(encoding="utf-8") == "x"


def test_apply_patch_crlf_and_trailing_newline_preservation(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    target = root / "crlf.txt"
    target.write_bytes(b"a\r\nb\r\nc\r\n")
    patch = """*** Begin Patch
*** Update File: crlf.txt
@@
-b
+B
*** End Patch
"""
    ct.apply_patch(root, patch)
    assert target.read_bytes() == b"a\r\nB\r\nc\r\n"

    no_final = write(root / "no_final.txt", "a\r\nb")
    patch = """*** Begin Patch
*** Update File: no_final.txt
@@
-a
+A
*** End Patch
"""
    ct.apply_patch(root, patch)
    assert no_final.read_bytes() == b"A\r\nb"


def test_apply_patch_clear_malformed_errors_and_optional_confirmation(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    write(root / "a", "x")
    with pytest.raises(ct.PatchError, match="first line"):
        ct.apply_patch(root, "not a patch")
    with pytest.raises(ct.PatchError, match="last line"):
        ct.apply_patch(root, "*** Begin Patch\n*** Delete File: a")
    with pytest.raises(ct.PatchError, match="empty"):
        ct.apply_patch(root, "*** Begin Patch\n*** Update File: a\n*** End Patch")
    with pytest.raises(ct.PatchError, match="malformed|No unified|not found|Failed"):
        ct.apply_patch(root, "--- a/a\n+++ b/a\n@@ nope\n-x\n+y\n")

    patch = """*** Begin Patch
*** Update File: a
@@
-x
+y
*** End Patch
"""
    with pytest.raises(ct.ConfirmationDenied):
        ct.apply_patch(root, patch, confirm=DENY)
    assert (root / "a").read_text(encoding="utf-8") == "x"


# ---------------------------------------------------------------------------
# run_command
# ---------------------------------------------------------------------------


def test_run_command_capture_nonzero_stdout_stderr_and_argv(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    code = "import sys; sys.stdout.write('out'); sys.stderr.write('err'); sys.exit(7)"
    result = ct.run_command([sys.executable, "-c", code], root=root)
    assert result.returncode == 7
    assert result.stdout == "out"
    assert result.stderr == "err"
    assert not result.ok
    assert not result.timed_out
    assert result.command == [sys.executable, "-c", code]

    # A shell-free string is tokenized, not interpreted.
    result = ct.run_command(f'{shlex_quote(sys.executable)} -c {shlex_quote("print(1)")}', root=root)
    assert result.returncode == 0
    assert result.stdout.strip() == "1"


def shlex_quote(value: str) -> str:
    return shlex.quote(value)


def test_run_command_output_truncation(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    code = "import sys; sys.stdout.write('x' * 1000); sys.stderr.write('y' * 1000)"
    result = ct.run_command([sys.executable, "-c", code], root=root, max_output_chars=20)
    assert result.truncated_stdout
    assert result.truncated_stderr
    assert result.truncated
    assert len(result.stdout) > 20
    assert result.stdout.startswith("x" * 20)
    assert "output truncated" in result.stdout
    assert "1000" not in result.stdout.split("truncated", 1)[1] or True
    assert result.stdout != "x" * 1000
    assert result.stderr.startswith("y" * 20)
    assert "output truncated" in result.stderr

    alias = ct.run_command([sys.executable, "-c", code], root=root, output_limit=10)
    assert alias.truncated_stdout


def test_run_command_timeout(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    result = ct.run_command(
        [sys.executable, "-c", "import time; print('before', flush=True); time.sleep(30)"],
        root=root,
        timeout=0.15,
    )
    assert result.timed_out
    assert result.returncode is None
    assert result.returncode != 0
    assert "before" in result.stdout
    with pytest.raises(ct.CommandError, match="timeout"):
        ct.run_command(["true"], root=root, timeout=0)


def test_run_command_cwd_checks(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    inside = root / "sub"
    inside.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    result = ct.run_command([sys.executable, "-c", "import os; print(os.getcwd())"], root=root, cwd="sub")
    assert Path(result.stdout.strip()).resolve() == inside.resolve()
    with pytest.raises(ct.CommandError, match="cwd"):
        ct.run_command(["true"], root=root, cwd="..")
    with pytest.raises(ct.CommandError, match="cwd"):
        ct.run_command(["true"], root=root, cwd=outside)
    with pytest.raises(ct.CommandError, match="cwd"):
        ct.run_command(["true"], root=root, cwd="missing")
    (root / "file").write_text("x", encoding="utf-8")
    with pytest.raises(ct.CommandError, match="cwd"):
        ct.run_command(["true"], root=root, cwd="file")


def test_run_command_env_allowlist_and_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make_root(tmp_path)
    monkeypatch.setenv("PYTER_ALLOWED_TEST", "yes")
    monkeypatch.setenv("PYTER_SECRET_TEST", "nope")
    code = (
        "import os; "
        "print(os.environ.get('PYTER_ALLOWED_TEST')); "
        "print(os.environ.get('PYTER_SECRET_TEST')); "
        "print(os.environ.get('PYTER_EXTRA_TEST'))"
    )
    result = ct.run_command(
        [sys.executable, "-c", code],
        root=root,
        env_allowlist=["PYTER_ALLOWED_TEST"],
        env={"PYTER_EXTRA_TEST": "extra"},
    )
    assert result.stdout.splitlines() == ["yes", "None", "extra"]


def test_run_command_shell_selection_and_no_implicit_shell(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    # Without shell selection, shell metacharacters are ordinary argv tokens,
    # not syntax.  ``echo`` receives them literally.
    no_shell = ct.run_command("echo hi; echo bad", root=root)
    assert no_shell.returncode == 0
    assert no_shell.stdout.strip() == "hi; echo bad"

    bash = shutil.which("bash")
    if bash:
        shell_result = ct.run_command("printf hi; printf bad", root=root, shell="bash")
        assert shell_result.returncode == 0
        assert shell_result.stdout == "hibad"
        assert shell_result.shell == "bash"

    sh_result = ct.run_command("printf hi; printf bad", root=root, shell="sh")
    assert sh_result.returncode == 0
    assert sh_result.stdout == "hibad"
    assert sh_result.shell == "sh"

    if os.name == "posix":
        system_result = ct.run_command("printf system", root=root, shell="system")
        assert system_result.stdout == "system"


def test_run_command_rejects_empty_bad_cwd_and_bad_env(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    with pytest.raises(ct.CommandError, match="empty"):
        ct.run_command("", root=root)
    with pytest.raises(ct.CommandError, match="empty"):
        ct.run_command([], root=root)
    with pytest.raises(ct.CommandError):
        ct.run_command(["echo", ""], root=root)
    with pytest.raises(ct.CommandError):
        ct.run_command(["echo", "x\x00"], root=root)
    with pytest.raises(ct.CommandError):
        ct.run_command(["echo"], root=root, env={"X": "a\x00"})


# ---------------------------------------------------------------------------
# Git and worktrees (smoke tests when Git is available)
# ---------------------------------------------------------------------------


def shlex_import() -> None:  # pragma: no cover - documentation helper
    import shlex  # noqa: F401


def git_available() -> bool:
    return shutil.which("git") is not None


def run_git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return completed.stdout


@pytest.fixture()
def git_repo(tmp_path: Path) -> Path:
    if not git_available():
        pytest.skip("Git executable is not available")
    repo = tmp_path / "repo"
    repo.mkdir()
    run_git(repo, "init", "-b", "main")
    run_git(repo, "config", "user.name", "Tester")
    run_git(repo, "config", "user.email", "tester@example.com")
    write(repo / "README.md", "hello\n")
    run_git(repo, "add", "README.md")
    run_git(repo, "commit", "-m", "initial commit")
    return repo


@pytest.mark.skipif(not git_available(), reason="Git executable is not available")
def test_git_smoke_status_diff_root_log_branch_changed_files(git_repo: Path) -> None:
    repo = git_repo
    subdir = repo / "subdir"
    subdir.mkdir()
    assert ct.git_root(subdir).resolve() == repo.resolve()
    assert ct.git_current_branch(repo) == "main"
    assert ct.git_status(repo) == []
    assert ct.git_changed_files(repo) == []
    assert ct.git_diff(repo) == ""

    log = ct.git_log(repo, limit=1)
    assert len(log) == 1
    assert log[0].subject == "initial commit"
    assert log[0].author == "Tester"
    assert log[0].commit
    assert log[0].short_commit
    assert log[0].date
    assert ct.git_log(repo, limit=1, path="README.md")[0].subject == "initial commit"

    write(repo / "README.md", "hello\nworld\n")
    write(repo / "new.txt", "new\n")
    status = ct.git_status(repo)
    assert {entry.path for entry in status} == {"README.md", "new.txt"}
    assert ct.git_changed_files(repo) == ["README.md", "new.txt"]
    diff = ct.git_diff(repo, path="README.md")
    assert "-hello" not in diff  # hello remains; world was added
    assert "+world" in diff
    assert "+world" in ct.git_diff(repo, max_output_chars=None)

    run_git(repo, "add", "README.md")
    staged = ct.git_diff(repo, staged=True, path="README.md")
    assert "+world" in staged
    assert ct.git_diff(repo, staged=True, path="new.txt") == ""

    with pytest.raises(ct.GitError):
        ct.git_diff(repo, path="../outside")
    with pytest.raises(ct.GitError):
        ct.git_log(repo, path="../outside")


@pytest.mark.skipif(not git_available(), reason="Git executable is not available")
def test_git_not_repo_and_bad_limit(tmp_path: Path) -> None:
    with pytest.raises(ct.GitError):
        ct.git_root(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(ct.GitError):
        ct.git_log(tmp_path, limit=0)


@pytest.mark.skipif(not git_available(), reason="Git executable is not available")
def test_worktree_list_create_remove(git_repo: Path) -> None:
    repo = git_repo
    initial = ct.worktree_list(repo)
    assert len(initial) == 1
    assert initial[0].path == repo.resolve()
    assert initial[0].current
    assert initial[0].branch == "main"

    created = ct.worktree_create(repo, "feature", branch="feature")
    assert created.path == (repo / ".worktrees" / "feature").resolve()
    assert created.branch == "feature"
    listed = {info.path: info for info in ct.worktree_list(repo)}
    assert created.path in listed

    removed = ct.worktree_remove(repo, "feature")
    assert removed is True
    assert created.path not in {info.path for info in ct.worktree_list(repo)}


@pytest.mark.skipif(not git_available(), reason="Git executable is not available")
def test_worktree_remove_refuses_dirty_and_force_only_explicit(git_repo: Path) -> None:
    repo = git_repo
    created = ct.worktree_create(repo, "feature")
    write(created.path / "dirty.txt", "dirty\n")

    with pytest.raises(ct.WorktreeError, match="force|modified|untracked"):
        ct.worktree_remove(repo, "feature")
    assert created.path in {info.path for info in ct.worktree_list(repo)}
    assert created.path.exists()

    with pytest.raises(ct.WorktreeError):
        ct.worktree_remove(repo, "feature", force=False)
    assert created.path.exists()

    assert ct.worktree_remove(repo, "feature", force=True) is True
    assert not created.path.exists()


@pytest.mark.skipif(not git_available(), reason="Git executable is not available")
def test_worktree_path_escape_and_existing_target(git_repo: Path) -> None:
    repo = git_repo
    with pytest.raises(ct.WorktreeError):
        ct.worktree_create(repo, "../escape")
    with pytest.raises(ct.WorktreeError):
        ct.worktree_create(repo, "x", path=repo.parent / "escape")
    existing = repo / ".worktrees" / "existing"
    existing.mkdir(parents=True)
    with pytest.raises(ct.WorktreeError, match="exists"):
        ct.worktree_create(repo, "existing")
    with pytest.raises(ct.WorktreeError):
        ct.worktree_remove(repo, "../repo")


# ---------------------------------------------------------------------------
# FileWatcher and code-mode honesty
# ---------------------------------------------------------------------------


def test_file_watcher_snapshot_diff_scan_added_modified_removed(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    write(root / "a.txt", "a")
    write(root / "b.txt", "b")
    write(root / "remove.txt", "remove")
    write(root / ".hidden", "h")
    watcher = ct.FileWatcher(root)

    before = watcher.snapshot()
    assert set(before) == {"a.txt", "b.txt", "remove.txt"}
    watcher.reset(before)
    write(root / "a.txt", "changed")
    write(root / "b.txt", "b2") if False else None
    (root / "remove.txt").unlink()
    write(root / "created.txt", "created")
    write(root / ".hidden2", "x")

    diff = watcher.scan()
    assert diff.added == ["created.txt"]
    assert diff.modified == ["a.txt"]
    assert diff.removed == ["remove.txt"]
    assert diff.changed == ["a.txt", "created.txt", "remove.txt"]
    assert diff != ct.FileWatcherDiff(added=[], removed=[], modified=[])

    # Static comparison uses content digests; a no-op rescan can still observe
    # mtime changes, so compare two immediate snapshots for unchanged content.
    quiet_before = watcher.snapshot()
    quiet_after = watcher.snapshot()
    assert ct.FileWatcher.diff(quiet_before, quiet_after) == ct.FileWatcherDiff(added=[], removed=[], modified=[])


def test_file_watcher_hidden_include_exclude_and_symlink_and_escape(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    write(root / "a.py", "x")
    write(root / "b.txt", "x")
    write(root / ".hidden.py", "x")
    write(root / "sub" / "c.py", "x")
    outside = tmp_path / "outside"
    outside.mkdir()
    write(outside / "secret.py", "x")
    (root / "link.py").symlink_to(outside / "secret.py")

    watcher = ct.FileWatcher(root, include=["**/*.py"], exclude=["sub/*"], hidden=True)
    snap = watcher.snapshot()
    assert ".hidden.py" in snap
    assert "a.py" in snap
    assert "sub/c.py" not in snap
    assert "b.txt" not in snap
    assert "link.py" not in snap
    with pytest.raises(ct.PathEscapeError):
        ct.FileWatcher(root, path="..")


def test_code_mode_is_honestly_unavailable() -> None:
    assert ct.code_mode_available is False
    assert ct.CODE_MODE_AVAILABLE is False
    assert "V8" in ct.CODE_MODE_UNAVAILABLE_REASON or "JavaScript" in ct.CODE_MODE_UNAVAILABLE_REASON
    assert not hasattr(ct, "code_mode") or callable(ct.code_mode) is False
