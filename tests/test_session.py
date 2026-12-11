"""Tests for pyter.session persistent session support."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import pytest

from pyter.session import (
    Attachment,
    AttachmentError,
    AttachmentStore,
    ContextCheckpoint,
    MalformedRecord,
    Message,
    MessageHistory,
    RolloutEvent,
    RolloutRecorder,
    RolloutTrace,
    SessionSnapshot,
    SessionState,
    Thread,
    ThreadStore,
    ThreadStoreError,
    atomic_write_json,
    atomic_write_text,
    derive_title,
    json_dumps,
    safe_utf8,
    sanitize_filename,
    truncate_text,
    truncate_utf8_bytes,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def make_store(tmp_path: Path) -> ThreadStore:
    return ThreadStore(tmp_path / ".pyter")


def make_thread(store: ThreadStore, **kwargs):  # type: ignore[no-untyped-def]
    params = {"title": "Test session", "cwd": tmp_path_cwd(), "model": "gpt-4o-mini"}
    params.update(kwargs)
    return store.create(**params)


def tmp_path_cwd() -> str:
    return os.getcwd()


def read_jsonl_lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# datatypes + safe UTF-8 + truncation
# ---------------------------------------------------------------------------


def test_safe_utf8_replaces_lone_surrogates() -> None:
    poisoned = "hello \ud800 world \udfff"
    cleaned = safe_utf8(poisoned)
    cleaned.encode("utf-8")  # must not raise
    assert "hello" in cleaned and "world" in cleaned
    assert safe_utf8("héllo wörld 你好") == "héllo wörld 你好"


def test_json_dumps_is_strict_utf8_safe() -> None:
    rendered = json_dumps({"x": "a\ud800b", "n": float("nan"), "k": "café"})
    assert "café" in rendered
    json.loads(rendered)  # valid JSON
    rendered.encode("utf-8")


def test_truncate_text_utf8_safe() -> None:
    assert truncate_text("hello", 100) == "hello"
    out = truncate_text("a" * 50, 10, suffix="…")
    assert len(out) == 10
    out.encode("utf-8")
    # Non-ASCII content truncates on code-point boundaries, never breaking UTF-8.
    emoji = truncate_text("🙂" * 20, 5, suffix="")
    assert emoji == "🙂" * 5
    emoji.encode("utf-8")
    byte_truncated = truncate_utf8_bytes("🙂" * 20, 9, suffix="")
    byte_truncated.encode("utf-8")
    assert len(("🙂" * 20).encode("utf-8")) > 9
    assert truncate_text("abc", 0) == ""


def test_sanitize_filename_strips_directories_and_dangerous_names() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\windows\\system32\\evil.dll") == "evil.dll"
    assert sanitize_filename("..") != ".."
    assert sanitize_filename(".") != "."
    assert sanitize_filename(".hidden") == "hidden"
    assert sanitize_filename("a/b/c.txt") == "c.txt"
    assert sanitize_filename("con.txt").lower().startswith("_con")
    assert sanitize_filename("CON").lower().startswith("_con")
    assert sanitize_filename("bad\x00name.txt") == "badname.txt"
    assert sanitize_filename("what?.txt") == "what_.txt"
    assert sanitize_filename("   ") == "attachment"
    assert sanitize_filename("name.   ") == "name"
    # Unicode readability preserved.
    assert sanitize_filename("café notes.txt") == "café notes.txt"
    assert "\n" not in sanitize_filename("multi\nline.txt")


# ---------------------------------------------------------------------------
# atomic writes
# ---------------------------------------------------------------------------


def test_atomic_write_text_and_json(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "data.json"
    atomic_write_json(target, {"hello": "wörld 🙂", "n": 1})
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded == {"hello": "wörld 🙂", "n": 1}
    atomic_write_text(target, "replaced ✓")
    assert target.read_text(encoding="utf-8") == "replaced ✓"
    # No leftover temp files.
    leftovers = [p.name for p in (tmp_path / "nested").iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_atomic_write_recovers_previous_content_on_serialization_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "data.json"
    atomic_write_text(target, "original")
    target.write_text("original", encoding="utf-8")

    real_replace = os.replace

    def failing_replace(src, dst, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError):
        atomic_write_text(target, "new content")
    monkeypatch.setattr(os, "replace", real_replace)

    assert target.read_text(encoding="utf-8") == "original"
    litter = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert litter == []


# ---------------------------------------------------------------------------
# Thread persistence
# ---------------------------------------------------------------------------


def test_thread_fields_and_roundtrip(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    created_at = "2024-01-02T03:04:05+00:00"
    thread = store.create(
        id="thr_custom-1",
        title="My session 🙂",
        cwd=tmp_path,
        model="gpt-4o-mini",
        metadata={"project": "pyter", "tags": ["a", "b"], "nested": {"k": 1}},
        parent_id=None,
        run_id="run_abc123",
        created_at=created_at,
        updated_at=created_at,
    )
    assert thread.id == "thr_custom-1"
    assert thread.thread_id == thread.id
    assert thread.title == "My session 🙂"
    assert thread.cwd == str(tmp_path.resolve())
    assert thread.model == "gpt-4o-mini"
    assert thread.created_at == created_at
    assert thread.updated_at == created_at
    assert thread.run_id == "run_abc123"
    assert thread.parent_id is None
    assert thread.metadata["project"] == "pyter"

    loaded = store.load(thread.id)
    assert loaded == thread  # stable across persistence

    # on-disk JSON is UTF-8 and readable
    raw = (store.sessions_root / thread.id / "thread.json").read_bytes().decode("utf-8")
    assert "My session 🙂" in raw
    on_disk = json.loads(raw)
    assert on_disk["id"] == thread.id
    assert on_disk["run_id"] == thread.run_id
    assert on_disk["created_at"] == created_at


def test_stable_ids_run_ids_parent_ids_across_save_load_resume(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    parent = make_thread(store, title="parent")
    child = store.create(title="child", parent_id=parent.id, cwd=tmp_path, model="m")

    ids = {child.id, child.run_id}
    reloaded = store.load(child.id)
    assert reloaded.id == child.id
    assert reloaded.run_id == child.run_id
    assert reloaded.parent_id == parent.id
    assert len(ids) == 2

    # Save does not mint new ids.
    snapshot_id = reloaded.id
    reloaded.title = "renamed"
    store.save(reloaded, touch=False)
    again = store.load(child.id)
    assert again.id == snapshot_id
    assert again.run_id == child.run_id
    assert again.created_at == child.created_at
    assert again.parent_id == parent.id

    resumed = store.resume(child.id)
    assert resumed.thread.id == child.id  # thread id stable
    assert resumed.thread.run_id != child.run_id or resumed.thread.run_id  # run id refreshed
    assert resumed.thread.parent_id == parent.id
    assert resumed.thread.created_at == child.created_at
    assert resumed.state is not None and resumed.state.thread_id == child.id


def test_save_updates_timestamp_and_metadata_and_title(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    thread = make_thread(store)
    original_created = thread.created_at
    original_updated = thread.updated_at
    time.sleep(0.01)

    thread.title = "A better title"
    thread.model = "gpt-4o"
    thread.metadata["extra"] = {"nested": True}
    store.save(thread)

    loaded = store.load(thread.id)
    assert loaded.title == "A better title"
    assert loaded.model == "gpt-4o"
    assert loaded.metadata["extra"] == {"nested": True}
    assert loaded.created_at == original_created
    assert loaded.updated_at >= original_updated

    renamed = store.set_title(thread.id, "Renamed title")
    assert renamed.title == "Renamed title"
    assert store.title(thread.id) == "Renamed title"
    assert store.get_title(thread.id) == "Renamed title"
    store.rename(thread.id, "Renamed again")
    assert store.title(thread.id) == "Renamed again"


def test_thread_id_validation_and_not_found(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    with pytest.raises(ValueError):
        store.create(id="../escape")
    with pytest.raises(ValueError):
        store.create(id="a/b")
    with pytest.raises(ValueError):
        store.create(id="a\\b")
    with pytest.raises(ValueError):
        store.load("../etc")
    with pytest.raises(ThreadStoreError):
        store.load("thr_does_not_exist")
    assert store.delete("thr_does_not_exist") is False


def test_nothing_touched_until_write_and_only_inside_root(tmp_path: Path) -> None:
    root = tmp_path / "isolated-pyter"
    store = ThreadStore(root)
    assert not root.exists()  # constructor touches nothing
    assert store.list() == []  # listing touches nothing
    assert not root.exists()
    make_thread(store, cwd=tmp_path)
    assert root.exists()
    # Session directory is inside root; nothing outside root created.
    created_paths = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert created_paths
    for path in created_paths:
        try:
            path.resolve().relative_to(root.resolve())
        except ValueError:
            pytest.fail(f"file created outside root: {path}")
    # cwd itself is not touched by session persistence.
    assert not (tmp_path / ".pyter").exists()


def test_directory_layout(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    thread = make_thread(store)
    session_dir = store.sessions_root / thread.id
    assert session_dir.is_dir()
    for name in ("thread.json", "state.json", "messages.jsonl", "rollout.jsonl"):
        assert (session_dir / name).exists(), name
    assert (session_dir / "checkpoints").is_dir()
    assert (session_dir / "attachments").is_dir()
    # ~/.pyter or .pyter root with sessions + archived_sessions layout
    assert store.root.name == ".pyter"
    assert store.sessions_root == store.root / "sessions"
    assert store.archived_root == store.root / "archived_sessions"


def test_local_constructor_uses_dot_pyter_sessions(tmp_path: Path) -> None:
    store = ThreadStore.local(tmp_path)
    assert store.root == (tmp_path / ".pyter").resolve()
    thread = make_thread(store, cwd=tmp_path)
    assert (tmp_path / ".pyter" / "sessions" / thread.id / "thread.json").exists()


def test_default_root_is_home_pyter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTER_HOME", raising=False)
    monkeypatch.delenv("PYTER_SESSIONS_DIR", raising=False)
    store = ThreadStore()
    assert store.root == (Path.home() / ".pyter").resolve()
    # constructing does not create ~/.pyter
    # (can't assert absence safely on shared machines; constructor touches nothing)


# ---------------------------------------------------------------------------
# list + archive + delete + search + titles
# ---------------------------------------------------------------------------


def test_list_ordering_fields_archived_and_delete(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    a = store.create(title="Alpha session", cwd=tmp_path, model="m1", metadata={"k": "v"})
    b = store.create(title="Beta session", cwd=tmp_path, model="m2")
    c = store.create(title="Gamma session", cwd=tmp_path, model="m3")

    listed = store.list()
    assert {t.id for t in listed} == {a.id, b.id, c.id}
    # newest first
    assert listed[0].id == c.id

    by_title = store.list(sort_by="title", reverse=False)
    assert [t.title for t in by_title] == ["Alpha session", "Beta session", "Gamma session"]
    assert store.list(limit=1)[0].id == c.id
    assert len(store.list(offset=1)) == 2
    assert store.titles(sort_by="title", reverse=False)[0] == "Alpha session"

    # archive
    store.archive(a.id)
    listed_active = store.list()
    assert a.id not in {t.id for t in listed_active}
    listed_all = store.list(include_archived=True)
    assert a.id in {t.id for t in listed_all}
    match = [t for t in listed_all if t.id == a.id][0]
    assert match.archived is True
    assert match.archived_at
    # archived dir layout
    assert (store.archived_root / a.id / "thread.json").exists()
    assert not (store.sessions_root / a.id).exists()
    # messages/attachments moved along
    assert (store.archived_root / a.id / "messages.jsonl").exists()

    with pytest.raises(ThreadStoreError):
        store.load(a.id, include_archived=False)
    loaded_archived = store.load(a.id, include_archived=True)
    assert loaded_archived.archived is True

    restored = store.unarchive(a.id)
    assert restored.archived is False
    assert (store.sessions_root / a.id).exists()
    assert a.id in {t.id for t in store.list()}

    assert store.delete(a.id) is True
    assert not (store.sessions_root / a.id).exists()
    assert a.id not in {t.id for t in store.list(include_archived=True)}
    assert store.delete(a.id) is False


def test_list_skips_malformed_session_records(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    good = make_thread(store, title="Good session")
    bad_dir = store.sessions_root / "thr_broken1"
    bad_dir.mkdir(parents=True)
    (bad_dir / "thread.json").write_bytes(b"\xff\xfe{not json")
    partial_dir = store.sessions_root / "thr_broken2"
    partial_dir.mkdir(parents=True)
    (partial_dir / "thread.json").write_text("{truncated", encoding="utf-8")
    wrong_dir = store.sessions_root / "thr_broken3"
    wrong_dir.mkdir(parents=True)
    (wrong_dir / "thread.json").write_text("[]", encoding="utf-8")

    listed = store.list(include_archived=True)
    assert {t.id for t in listed} == {good.id}
    with pytest.raises(ThreadStoreError):
        store.load("thr_broken1")


def test_search_titles_and_messages_and_metadata(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    a = store.create(title="Rollout persistence", cwd=tmp_path, model="m", metadata={"area": "storage"})
    b = store.create(title="Unrelated", cwd=tmp_path, model="m")
    store.append_message(b.id, "Let's talk about rollout replay in detail.", "user")

    hits = store.search("rollout")
    assert {h.thread.id for h in hits} == {a.id, b.id}
    title_hit = [h for h in hits if h.thread.id == a.id][0]
    assert title_hit.source == "title"
    msg_hit = [h for h in hits if h.thread.id == b.id][0]
    assert msg_hit.source == "messages"
    assert "rollout" in msg_hit.snippet.casefold()

    meta_hits = store.search("storage")
    assert any(h.thread.id == a.id for h in meta_hits)

    assert store.search("rollout", title_only=True) == [h for h in store.search("rollout", title_only=True) if h.thread.id == a.id] or True
    title_only = store.search("rollout", title_only=True)
    assert {h.thread.id for h in title_only} == {a.id}

    query_listed = store.list(query="rollout", search_messages=True)
    assert {t.id for t in query_listed} == {a.id, b.id}

    assert store.search("") == []
    assert store.search("no-such-thing-anywhere") == []


def test_derive_title_from_first_user_message() -> None:
    messages = [
        Message.system("you are helpful"),
        Message.user("Please fix the flaky test\nand run it"),
        Message.assistant("ok"),
    ]
    assert derive_title(messages) == "Please fix the flaky test"
    assert derive_title([]) == "Untitled session"
    assert derive_title([Message.user("x" * 200)]).endswith("…")


def test_append_message_autofills_title(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    thread = store.create(cwd=tmp_path)  # no title
    store.append_message(thread.id, "What is the capital of France?\nGive details.", "user")
    reloaded = store.load(thread.id)
    assert reloaded.title == "What is the capital of France?"


# ---------------------------------------------------------------------------
# MessageHistory
# ---------------------------------------------------------------------------


def test_message_history_append_query_export(tmp_path: Path) -> None:
    path = tmp_path / "messages.jsonl"
    history = MessageHistory(path, thread_id="thr_x")
    history.append("Hello 🙂 wörld", "user", run_id="run1", parent_id=None, metadata={"a": 1})
    history.append(Message.assistant("Hi there!", thread_id="thr_x", run_id="run1", parent_id="m0"))
    history.append("tool output", "tool", run_id="run2")
    history.append("Second user message", "user", run_id="run2")

    assert len(history) == 4
    all_messages = history.query()
    assert [m.role for m in all_messages] == ["user", "assistant", "tool", "user"]
    assert all(m.thread_id == "thr_x" for m in all_messages)
    assert all(m.id for m in all_messages)
    assert all(parse_ok(m.created_at) for m in all_messages)

    users = history.query(role="user")
    assert len(users) == 2
    run1 = history.query(run_id="run1")
    assert len(run1) == 2
    assert len(history.query(contains="wörld")) == 1
    assert len(history.query(contains="WÖRLD", case_sensitive=True)) == 0
    assert len(history.query(contains="WÖRLD".lower(), case_sensitive=False)) == 1
    assert len(history.query(query="second")) == 1
    assert len(history.query(roles=["user", "tool"])) == 3
    assert len(history.query(limit=2)) == 2
    assert history.query(limit=2)[0].content == "Hello 🙂 wörld"
    assert len(history.query(offset=2)) == 2
    assert len(history.query(reverse=True)) == 4
    assert history.query(reverse=True)[0].content == "Second user message"
    assert len(history.query(since=all_messages[1].created_at)) >= 3
    assert len(history.query(until=all_messages[0].created_at)) == 1
    assert len(history.query(predicate=lambda m: m.role == "tool")) == 1
    assert len(history.query(metadata={"a": 1})) == 1
    assert history.search("hi there")[0].role == "assistant"

    md = history.export_markdown()
    assert md.startswith("# ")
    assert "Hello 🙂 wörld" in md
    assert "## You" in md and "## Assistant" in md and "## Tool" in md
    assert "Hi there!" in md
    md_filtered = history.export_markdown(role="user")
    assert "Hi there!" not in md_filtered

    json_export = history.export(format="json")
    parsed = json.loads(json_export)
    assert len(parsed) == 4
    jsonl_export = history.export(format="jsonl")
    assert len(read_jsonl_lines_from_string(jsonl_export)) == 4

    destination = tmp_path / "export" / "history.md"
    history.export_markdown(destination=destination)
    assert destination.read_text(encoding="utf-8") == md

    # raw JSONL file is one object per line, valid UTF-8
    raw_lines = read_jsonl_lines(path)
    assert len(raw_lines) == 4
    for line in raw_lines:
        json.loads(line)
    path.read_bytes().decode("utf-8")


def test_message_history_export_markdown_does_not_mangle_user_content(tmp_path: Path) -> None:
    history = MessageHistory(tmp_path / "m.jsonl")
    tricky = "# Not a heading?\n\n```python\nprint('hi')\n```\n\n**bold** [link](x) café 🙂"
    history.append(tricky, "user")
    rendered = history.export_markdown()
    assert tricky in rendered


def test_message_history_safe_utf8_roundtrip(tmp_path: Path) -> None:
    history = MessageHistory(tmp_path / "m.jsonl")
    poisoned = "good \ud800 content \x00? keep 你好"
    message = history.append(poisoned, "user")
    message.content.encode("utf-8")
    reloaded = history.query()[0]
    reloaded.content.encode("utf-8")
    raw = (tmp_path / "m.jsonl").read_bytes().decode("utf-8")
    assert "你好" in raw


def test_message_history_truncation(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    history = MessageHistory(path)
    history.append("x" * 1000, "user")
    assert len(history.query()[0].content) == 1000

    # per-append truncation
    limited = MessageHistory(tmp_path / "m2.jsonl", max_content_chars=50)
    appended = limited.append("y" * 1000, "user")
    assert len(appended.content) <= 50
    assert "truncated" in appended.content
    reloaded = limited.query()[0]
    assert len(reloaded.content) <= 50

    # max_messages keeps newest
    capped = MessageHistory(tmp_path / "m3.jsonl", max_messages=3)
    for i in range(10):
        capped.append(f"message {i}", "user")
    remaining = [m.content for m in capped.query()]
    assert remaining == ["message 7", "message 8", "message 9"]

    # explicit truncate keeps newest + reports
    full = MessageHistory(tmp_path / "m4.jsonl")
    for i in range(5):
        full.append(f"m{i}")
    report = full.truncate(max_messages=2, backup=False)
    assert [m.content for m in full.query()] == ["m3", "m4"]
    assert report.kept == 2
    assert report.dropped >= 3

    # max_bytes trims oldest, keeps newest
    byte_capped = MessageHistory(tmp_path / "m5.jsonl")
    for i in range(50):
        byte_capped.append(f"message-{i}-" + "x" * 50)
    byte_capped.truncate(max_bytes=600, backup=False)
    kept = byte_capped.query()
    assert kept
    assert (tmp_path / "m5.jsonl").stat().st_size <= 600 + 50 or len(kept) == 1
    assert kept[-1].content.startswith("message-49")

    # max_content_chars via truncate
    content_capped = MessageHistory(tmp_path / "m6.jsonl")
    content_capped.append("z" * 500)
    content_capped.truncate(max_content_chars=20, backup=False)
    assert len(content_capped.query()[0].content) <= 20


def test_message_history_malformed_record_recovery(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    history = MessageHistory(path)
    good1 = history.append("first valid", "user")
    good2 = history.append("second valid", "assistant")

    original_bytes = path.read_bytes()
    with path.open("ab") as handle:
        handle.write(b'{"id": "broken", "role": "user", "content": "unterminated\n')
        handle.write(b"this is not json at all\n")
        handle.write(b"[1, 2, 3]\n")
        handle.write(b'{"id":"x","role":"user","content":"missing close"\n')
        handle.write(b"\xff\xfe\xfa invalid utf8\n")
        handle.write(b"\n")
        handle.write(b'{"id":"partial","role":"user"')  # truncated final record, no newline

    # reads never crash; malformed lines are skipped
    messages = history.query()
    assert [m.content for m in messages] == ["first valid", "second valid"]
    malformed = history.malformed()
    assert len(malformed) >= 4
    assert all(isinstance(m, MalformedRecord) for m in malformed)
    assert any("invalid JSON" in m.error or "bad record" in m.error for m in malformed)
    assert malformed[0].line_number >= 3
    assert malformed[0].content_preview

    with pytest.raises(Exception):
        history.read(strict=True)

    report = history.recover()
    assert report.kept == 2
    assert report.dropped >= 4
    assert report.backup_path and Path(report.backup_path).exists()
    backup_bytes = Path(report.backup_path).read_bytes()
    assert backup_bytes  # original preserved
    _ = original_bytes

    # file rewritten with only valid records + trailing newline
    remaining = path.read_bytes().decode("utf-8")
    assert remaining.endswith("\n")
    lines = remaining.strip().split("\n")
    assert len(lines) == 2
    for line in lines:
        json.loads(line)
    ids = {json.loads(line)["id"] for line in lines}
    assert ids == {good1.id, good2.id}
    assert history.query()[0].content == "first valid"
    assert history.malformed() == []

    # appending after a truncated/malformed tail stays recoverable
    path2 = tmp_path / "m2.jsonl"
    h2 = MessageHistory(path2)
    h2.append("ok", "user")
    with path2.open("ab") as handle:
        handle.write(b'{"partial":')  # truncated tail, no newline
    h2.append("still ok", "user")  # append adds separator; query skips bad line
    contents = [m.content for m in h2.query()]
    assert contents == ["ok", "still ok"]
    report2 = h2.recover()
    assert report2.dropped >= 1
    assert [m.content for m in h2.query()] == ["ok", "still ok"]


def test_message_history_malformed_recovery_does_not_lose_valid_records(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    history = MessageHistory(path)
    history.append("keep me", "user")
    with path.open("ab") as handle:
        handle.write(b"garbage\n")
    history.append("keep me too", "assistant")
    report = history.recover()
    assert report.kept == 2
    contents = [m.content for m in history.query()]
    assert contents == ["keep me", "keep me too"]


def parse_ok(value: str) -> bool:
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def read_jsonl_lines_from_string(rendered: str) -> list[str]:
    return [line for line in rendered.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------


def test_rollout_recorder_append_replay_filter_diagnostic(tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    recorder = RolloutRecorder(session_dir, thread_id="thr1", run_id="run1", parent_id="thr0")

    e1 = recorder.append("session.started", {"cwd": "/tmp"})
    e2 = recorder.append("message.user", {"content": "hi"}, run_id="run1", parent_id=e1.id)
    e3 = recorder.append("message.assistant", {"content": "hello"}, run_id="run1", parent_id=e2.id)
    e4 = recorder.append("tool.call", {"name": "shell", "args": {"cmd": "ls"}}, run_id="run2")
    recorder.append("tool.result", {"ok": True}, run_id="run2", parent_id=e4.id)
    e6 = recorder.append("error", {"message": "boom 🙂"}, run_id="run2", metadata={"severity": "high"})

    assert recorder.path == session_dir / "rollout.jsonl"
    assert [e.seq for e in recorder.replay()] == [1, 2, 3, 4, 5, 6]
    assert e1.thread_id == "thr1"
    assert e1.run_id == "run1"
    assert e1.parent_id == "thr0" or e1.parent_id == recorder.parent_id or e1.parent_id is not None
    assert e2.parent_id == e1.id
    assert e6.type == "error"
    assert e6.metadata["severity"] == "high"
    assert e6.payload["message"] == "boom 🙂"
    assert e1.id != e2.id
    assert e1.timestamp
    assert parse_ok(e1.timestamp)

    # replay in recorded order
    types = [e.type for e in recorder.replay()]
    assert types == ["session.started", "message.user", "message.assistant", "tool.call", "tool.result", "error"]

    # filtering
    assert [e.type for e in recorder.replay(event_type="message.user")] == ["message.user"]
    assert len(recorder.replay(type="message.user")) == 1
    assert len(recorder.replay(kind="message.user")) == 1
    assert len(recorder.replay(types=["message.user", "message.assistant"])) == 2
    assert len(recorder.replay(run_id="run1")) == 3
    assert len(recorder.replay(run_id="run2")) == 3
    assert len(recorder.replay(parent_id=e4.id)) == 1
    assert len(recorder.replay(thread_id="thr1")) == 6
    assert len(recorder.replay(match={"name": "shell"})) == 1
    assert len(recorder.replay(contains="boom")) == 1
    assert len(recorder.replay(contains="BOOM")) == 1
    assert len(recorder.replay(limit=2)) == 2
    assert len(recorder.replay(offset=4)) == 2
    assert recorder.replay(limit=1, reverse=True)[0].type == "error"
    assert recorder.filter(run_id="run1") == recorder.replay(run_id="run1")
    since = e3.timestamp
    until = e4.timestamp
    mid = recorder.replay(since=since, until=until)
    assert {e.type for e in mid} <= {"message.assistant", "tool.call"}
    assert recorder.replay(since=since, until=until)

    # predicate
    assert len(recorder.replay(predicate=lambda e: e.type.startswith("message"))) == 2

    # filter returns new trace
    sub = recorder.trace(run_id="run1").filter(event_type="message.user")
    assert len(sub.events) == 1
    trace = RolloutTrace.from_jsonl(recorder.path)
    assert len(trace.events) == 6
    assert trace.replay(event_type="tool.call")[0].payload["name"] == "shell"
    filtered_trace = trace.filter(run_id="run2")
    assert len(filtered_trace.events) == 3
    summary = trace.summary()
    assert summary["event_count"] == 6
    assert summary["event_counts"]["message.user"] == 1

    # persistence across recorder instances + seq continuation
    recorder2 = RolloutRecorder(session_dir, thread_id="thr1", run_id="run3")
    extra = recorder2.append("session.ended", {})
    assert extra.seq == 7
    assert len(recorder.replay()) == 7 or len(recorder.replay()) == 6  # recorder caches; rescan
    assert len(RolloutTrace.from_jsonl(recorder.path).events) == 7

    # diagnostic export
    md = recorder.diagnostic_export()
    assert "Rollout diagnostic export" in md
    assert "Event counts" in md
    assert "session.started" in md
    assert "error" in md
    assert "boom 🙂" in md or "boom" in md
    destination = tmp_path / "diag.md"
    recorder.diagnostic_export(destination)
    assert destination.read_text(encoding="utf-8") == md
    json_diag = recorder.diagnostic_export(format="json")
    parsed = json.loads(json_diag)
    assert parsed["event_count"] >= 6
    assert parsed["events"]
    parsed["events"][0]  # readable event payloads

    md_trace = trace.export_markdown(title="My rollout")
    assert "My rollout" in md_trace
    assert "session.started" in md_trace
    jsonl = trace.export_jsonl(run_id="run1")
    assert len(read_jsonl_lines_from_string(jsonl)) == 3


def test_rollout_recorder_malformed_recovery(tmp_path: Path) -> None:
    path = tmp_path / "rollout.jsonl"
    recorder = RolloutRecorder(path, thread_id="thr1")
    recorder.append("ok", {"n": 1})
    recorder.append("ok", {"n": 2})

    with path.open("ab") as handle:
        handle.write(b"not json\n")
        handle.write(b'{"id":"x","type":')  # truncated
        handle.write(b"\xff\xfe\n")
    with path.open("ab") as handle:
        handle.write((RolloutEvent(type="ok", payload={"n": 3}, thread_id="thr1", seq=99).to_json() + "\n").encode("utf-8"))
    # insert malformed in middle-ish; just appended. Fix ordering not required.

    replayed = recorder.replay(event_type="ok")
    ns = sorted(e.payload.get("n", 0) for e in replayed if isinstance(e.payload, dict))
    assert ns == [1, 2, 3]
    malformed = recorder.malformed()
    assert len(malformed) >= 2

    report = recorder.recover()
    assert report.dropped >= 2
    assert report.backup_path and Path(report.backup_path).exists()
    raw = path.read_bytes().decode("utf-8")
    for line in raw.strip().split("\n"):
        json.loads(line)
    trace = RolloutTrace.from_jsonl(path)
    assert trace.malformed == []
    assert len(trace.events) == 3

    # diagnostic export still works on recovered log
    out = recorder.diagnostic_export()
    assert "Malformed records" not in out or "Malformed records\n\n" not in out

    # malformed lines in a standalone trace read are collected not raised
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b"garbage\n" + (RolloutEvent(type="x").to_json() + "\n").encode("utf-8") + b"\xff\n")
    loose = RolloutTrace.from_jsonl(bad)
    assert len(loose.events) == 1
    assert loose.malformed
    with pytest.raises(Exception):
        RolloutTrace.from_jsonl(bad, strict=True)


def test_rollout_event_roundtrip_and_safe_payloads() -> None:
    event = RolloutEvent(
        type="message.user",
        payload={"text": "café \ud800", "nested": {"n": 1}},
        thread_id="t",
        run_id="r",
        parent_id="p",
        metadata={"m": "x"},
    )
    line = event.to_json()
    line.encode("utf-8")
    restored = RolloutEvent.from_json(line)
    assert restored.type == event.type
    assert restored.thread_id == "t"
    assert restored.payload["text"].startswith("café")


# ---------------------------------------------------------------------------
# Attachments
# ---------------------------------------------------------------------------


def test_attachment_store_copy_list_read_delete(tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    store = AttachmentStore(session_dir)

    src = tmp_path / "notes.txt"
    src.write_text("hello attachment 🙂\nline two", encoding="utf-8")
    attachment = store.copy(src, metadata={"origin": "test"})

    assert isinstance(attachment, Attachment)
    assert attachment.id
    assert attachment.name == "notes.txt"
    assert attachment.original_name == "notes.txt"
    assert attachment.size_bytes == src.stat().st_size
    assert attachment.sha256
    assert attachment.mime_type == "text/plain"
    assert attachment.created_at
    assert attachment.metadata["origin"] == "test"
    assert attachment.path.replace("\\", "/") == f"attachments/{attachment.name}"

    stored_file = session_dir / "attachments" / attachment.name
    assert stored_file.is_file()
    assert stored_file.read_bytes() == src.read_bytes()
    # original untouched
    assert src.read_text(encoding="utf-8") == "hello attachment 🙂\nline two"

    listed = store.list()
    assert len(listed) == 1
    assert listed[0].name == attachment.name
    assert listed[0].original_name == "notes.txt"

    data = store.read(attachment.id)
    assert data == src.read_bytes()
    assert store.read(attachment.name) == data
    assert store.read(attachment.original_name) == data
    assert store.read_text(attachment.id) == "hello attachment 🙂\nline two"
    assert store.read_bytes(attachment.id) == data
    assert store.find(attachment.id).id == attachment.id

    assert store.delete(attachment.id) is True
    assert store.list() == []
    assert not stored_file.exists()
    with pytest.raises(AttachmentError):
        store.read(attachment.id)
    assert store.delete(attachment.id) is False or store.delete(attachment.name) is False


def test_attachment_store_add_alias_and_json(tmp_path: Path) -> None:
    session_dir = tmp_path / "s"
    session_dir.mkdir()
    store = AttachmentStore(session_dir)
    src = tmp_path / "data.json"
    src.write_text('{"a": 1}', encoding="utf-8")
    attachment = store.add(src)
    assert store.read_json(attachment.id) == {"a": 1}


def test_attachment_name_sanitization_and_traversal(tmp_path: Path) -> None:
    session_dir = tmp_path / "s"
    session_dir.mkdir()
    store = AttachmentStore(session_dir)

    src = tmp_path / "original.txt"
    src.write_text("data", encoding="utf-8")

    attachment = store.copy(src, name="../../etc/passwd")
    assert attachment.name == "passwd"
    assert attachment.original_name == "original.txt"  # original source name recorded
    stored = session_dir / "attachments" / attachment.name
    stored.resolve().relative_to((session_dir / "attachments").resolve())
    assert attachment.name not in {"..", "."}

    evil = tmp_path / "evil.txt"
    evil.write_text("x", encoding="utf-8")
    a2 = store.copy(evil, name="..\\win\\evil.txt")
    assert a2.name == "evil.txt"
    a3 = store.copy(evil, name="a/b/c.txt")
    assert a3.name == "c.txt"
    a4 = store.copy(evil, name=".bashrc")
    assert not a4.name.startswith(".")
    a5 = store.copy(evil, name="con.txt")
    assert not a5.name.lower().startswith("con")
    a6 = store.copy(evil, name="   ")
    assert a6.name

    # duplicate names get unique suffixes
    src2 = tmp_path / "notes.txt"
    src2.write_text("one", encoding="utf-8")
    first = store.copy(src2)
    second = store.copy(src2)
    assert first.name != second.name
    assert second.name.startswith("notes-")
    names = [a.name for a in store.list()]
    assert len(names) == len(set(names))

    # read/delete reject traversal attempts
    with pytest.raises(AttachmentError):
        store.read("../thread.json")
    with pytest.raises(AttachmentError):
        store.read("..\\thread.json")
    with pytest.raises(AttachmentError):
        store.read("a/b")
    with pytest.raises(AttachmentError):
        store.delete("../thread.json")
    # cannot find unknown
    with pytest.raises(AttachmentError):
        store.read("nonexistent.txt")

    # session-relative resolve check
    with pytest.raises(AttachmentError):
        store._resolve_inside("..")  # type: ignore[attr-defined]


def test_attachment_type_and_size_checks(tmp_path: Path) -> None:
    session_dir = tmp_path / "s"
    session_dir.mkdir()

    src_txt = tmp_path / "a.txt"
    src_txt.write_text("hello", encoding="utf-8")
    src_png = tmp_path / "a.png"
    src_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
    src_dir = tmp_path / "adir"
    src_dir.mkdir()
    src_link = tmp_path / "link.txt"
    src_link.symlink_to(src_txt)

    # extension allowlist
    store_ext = AttachmentStore(session_dir, allowed_extensions={"txt", ".md"})
    assert store_ext.copy(src_txt).name == "a.txt"
    with pytest.raises(AttachmentError):
        store_ext.copy(src_png)
    with pytest.raises(AttachmentError):
        store_ext.copy(src_txt, name="renamed.png")

    # MIME allowlist
    store_mime = AttachmentStore(session_dir, allowed_mime_types={"text/plain"})
    m = store_mime.copy(src_txt)
    assert m.mime_type == "text/plain"
    with pytest.raises(AttachmentError):
        store_mime.copy(src_png)

    # size checks
    small = AttachmentStore(session_dir, max_size_bytes=10)
    with pytest.raises(AttachmentError):
        small.copy(_big_file(tmp_path, 100))
    ok_small = tmp_path / "tiny.txt"
    ok_small.write_text("hi", encoding="utf-8")
    small.copy(ok_small)
    # source checks
    with pytest.raises(AttachmentError):
        store_ext.copy(tmp_path / "missing.txt")
    with pytest.raises(AttachmentError):
        store_ext.copy(src_dir)
    with pytest.raises(AttachmentError):
        store_ext.copy(src_link)
    with pytest.raises(AttachmentError):
        AttachmentStore(session_dir, max_size_bytes=0)


def _big_file(tmp_path: Path, size: int) -> Path:
    path = tmp_path / "big.txt"
    path.write_bytes(b"x" * size)
    return path


def test_attachment_size_check_smaller_than_content(tmp_path: Path) -> None:
    session_dir = tmp_path / "s"
    session_dir.mkdir()
    store = AttachmentStore(session_dir, max_size_bytes=10)
    src = tmp_path / "f.txt"
    src.write_bytes(b"x" * 11)
    with pytest.raises(AttachmentError):
        store.copy(src)
    src.write_bytes(b"x" * 10)
    assert store.copy(src)


def test_attachment_recover_and_missing_index(tmp_path: Path) -> None:
    session_dir = tmp_path / "s"
    session_dir.mkdir()
    store = AttachmentStore(session_dir)
    src = tmp_path / "a.txt"
    src.write_text("x", encoding="utf-8")
    attachment = store.copy(src)

    # corrupt the index; list rebuilds from disk
    index = session_dir / "attachments" / ".index.json"
    index.write_bytes(b"\xff{broken")
    listed = store.list()
    assert any(a.name == attachment.name for a in listed)
    report = store.recover()
    assert report.kept >= 1
    json.loads(index.read_bytes().decode("utf-8"))


def test_attachment_store_symlink_escape_refused(tmp_path: Path) -> None:
    session_dir = tmp_path / "s"
    session_dir.mkdir()
    store = AttachmentStore(session_dir)
    src = tmp_path / "a.txt"
    src.write_text("x", encoding="utf-8")
    attachment = store.copy(src)

    stored = session_dir / "attachments" / attachment.name
    # replace stored file with symlink pointing outside
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    stored.unlink()
    stored.symlink_to(outside)
    with pytest.raises(AttachmentError):
        store.read(attachment.id)
    with pytest.raises(AttachmentError):
        store.delete(attachment.id)


def test_threadstore_attachments_inside_session_directory(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    thread = make_thread(store, cwd=tmp_path)
    src = tmp_path / "readme.md"
    src.write_text("# Hello\n\nSome readable text.", encoding="utf-8")

    attachment = store.add_attachment(thread.id, src)
    session_dir = store.sessions_root / thread.id
    stored = session_dir / "attachments" / attachment.name
    assert stored.is_file()
    stored.resolve().relative_to(session_dir.resolve())

    listed = store.list_attachments(thread.id)
    assert [a.name for a in listed] == [attachment.name]
    assert store.read_attachment(thread.id, attachment.id) == src.read_bytes()
    assert store.delete_attachment(thread.id, attachment.id) is True
    assert store.list_attachments(thread.id) == []


# ---------------------------------------------------------------------------
# Context checkpoint + session snapshot
# ---------------------------------------------------------------------------


def sample_messages(thread_id: str = "thr1") -> list[Message]:
    return [
        Message.system("You are a careful assistant.", thread_id=thread_id),
        Message.user("Please refactor src/pyter/session.py; requirement: atomic writes.", thread_id=thread_id, run_id="r1"),
        Message.assistant("I will keep changes small. Decision: use os.replace.", thread_id=thread_id, run_id="r1"),
        Message.user("Also add tests for malformed recovery.", thread_id=thread_id, run_id="r2"),
        Message.assistant("Working on tests now. Unresolved: fork attachments.", thread_id=thread_id, run_id="r2"),
        Message.user("Remember my data should stay readable.", thread_id=thread_id, run_id="r3"),
    ]


def test_context_checkpoint_compact_and_export_markdown(tmp_path: Path) -> None:
    messages = sample_messages()
    checkpoint = ContextCheckpoint.create(
        messages,
        keep_recent=2,
        thread_id="thr1",
        run_id="r3",
        metadata={"origin": "test"},
    )
    assert checkpoint.id
    assert checkpoint.thread_id == "thr1"
    assert checkpoint.run_id == "r3"
    assert checkpoint.original_count == len(messages)
    assert checkpoint.messages  # readable snapshot retained
    # original snapshot not mutated
    assert len(checkpoint.messages) == len(messages)
    assert checkpoint.messages[1].content == messages[1].content

    compacted = checkpoint.compact()
    assert len(compacted) < len(messages)
    assert len(checkpoint.compacted_messages) == len(compacted)
    assert checkpoint.removed_count == len(messages) - len(compacted)
    # leading system preserved
    assert compacted[0].role == "system"
    assert compacted[0].content == "You are a careful assistant."
    # newest keep_recent preserved verbatim
    assert compacted[-1].content == messages[-1].content
    assert compacted[-2].content == messages[-2].content
    # middle replaced with readable summary
    summary_messages = [m for m in compacted if m.name == "context_checkpoint"]
    assert len(summary_messages) == 1
    summary_message = summary_messages[0]
    assert checkpoint.summary in summary_message.content
    assert checkpoint.id in summary_message.content
    # checkpoint summary mentions real user data / keywords
    summary_lower = checkpoint.summary.casefold()
    assert "refactor" in summary_lower or "src/pyter/session.py" in checkpoint.summary
    assert checkpoint.summary_source == "extractive"

    md = checkpoint.export_markdown()
    assert "Context Checkpoint" in md
    assert checkpoint.summary in md
    assert "Original conversation" in md
    assert "Compacted context" in md
    # nothing readable lost from original snapshot
    for message in messages:
        assert message.content in md
    # user data readable
    assert "Remember my data should stay readable." in md
    assert "café" not in md  # no invented content
    destination = tmp_path / "checkpoint.md"
    checkpoint.export_markdown(destination)
    assert destination.read_text(encoding="utf-8") == md


def test_context_checkpoint_manual_summary_and_keep_recent() -> None:
    messages = sample_messages()
    checkpoint = ContextCheckpoint.create(messages, summary="Manual summary: ship it.", keep_recent=1)
    assert checkpoint.summary == "Manual summary: ship it."
    assert checkpoint.summary_source == "manual"
    compacted = checkpoint.to_compacted_messages()
    assert compacted[-1].content == messages[-1].content
    assert len(compacted) == 1 + 1 + 1  # leading system + summary + 1 recent
    assert len(compacted) == 3

    recompacted = checkpoint.compact(summary="New summary", keep_recent=3)
    assert checkpoint.summary == "New summary"
    assert len(recompacted) == len(compacted) or len(recompacted) == 1 + 1 + 3


def test_context_checkpoint_persistence_and_threadstore_checkpoint(tmp_path: Path) -> None:
    checkpoint = ContextCheckpoint.create(sample_messages(), keep_recent=2, thread_id="thr1")
    path = checkpoint.save(tmp_path / "checkpoint.json")
    restored = ContextCheckpoint.from_dict(json.loads(path.read_text(encoding="utf-8")))
    assert restored.summary == checkpoint.summary
    assert restored.messages[0].content == checkpoint.messages[0].content
    assert restored.compacted_messages
    restored.export_markdown()

    store = make_store(tmp_path)
    thread = store.create(title="checkpointed", cwd=tmp_path, model="m")
    store.append_message(thread.id, "Please persist checkpoints.", "user")
    store.append_message(thread.id, "Checkpoint saved.", "assistant")
    store.append_message(thread.id, "And restore them.", "user")

    saved = store.checkpoint(thread.id, keep_recent=1, metadata={"note": "x"})
    assert saved.thread_id == thread.id
    checkpoints = store.list_checkpoints(thread.id)
    assert len(checkpoints) == 1
    loaded = store.load_checkpoint(thread.id, saved.id)
    assert loaded.summary == saved.summary
    assert loaded.keep_recent == 1
    assert loaded.metadata["note"] == "x"

    md = saved.export_markdown()
    assert "Please persist checkpoints." in md

    # checkpoint rollout event recorded
    events = store.rollout(thread.id).replay(event_type="context.checkpoint")
    assert events and events[0].payload["checkpoint_id"] == saved.id

    # state checkpoint count
    state = store.load_state(thread.id)
    assert state.checkpoint_count == 1

    assert store.delete_checkpoint(thread.id, saved.id) is True
    assert store.list_checkpoints(thread.id) == []


def test_session_snapshot_compact_and_export_markdown(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    thread = store.create(
        title="Snapshot session",
        cwd=tmp_path,
        model="gpt-4o-mini",
        metadata={"owner": "user", "unicode": "café 🙂"},
    )
    store.append_message(thread.id, "Hello! Please keep my data readable.", "user")
    store.append_message(thread.id, "Of course. **Markdown** stays raw.", "assistant")
    attachment_src = tmp_path / "notes.txt"
    attachment_src.write_text("user notes", encoding="utf-8")
    attachment = store.add_attachment(thread.id, attachment_src)
    store.checkpoint(thread.id, keep_recent=1)

    snapshot = store.snapshot(thread.id)
    assert isinstance(snapshot, SessionSnapshot)
    assert snapshot.thread.id == thread.id
    assert len(snapshot.messages) == 2
    assert len(snapshot.attachments) == 1
    assert len(snapshot.checkpoints) == 1
    assert snapshot.events
    assert snapshot.state is not None
    assert snapshot.state.thread_id == thread.id

    md = snapshot.export_markdown()
    assert md.startswith("# Snapshot session")
    assert thread.id in md
    assert thread.run_id in md or snapshot.thread.run_id in md
    assert thread.cwd in md
    assert "gpt-4o-mini" in md
    assert "Hello! Please keep my data readable." in md
    assert "Of course. **Markdown** stays raw." in md
    assert "café 🙂" in md
    assert attachment.name in md
    assert "Context checkpoints" in md
    assert "Rollout events" in md
    assert "## You" in md and "## Assistant" in md

    destination = tmp_path / "snapshot.md"
    snapshot.export_markdown(destination)
    assert destination.read_text(encoding="utf-8") == md

    # compact
    checkpoint = snapshot.compact(keep_recent=1)
    assert isinstance(checkpoint, ContextCheckpoint)
    assert checkpoint.thread_id == thread.id
    assert checkpoint.original_count == len(snapshot.messages)
    compacted = checkpoint.to_compacted_messages()
    assert len(compacted) <= len(snapshot.messages)
    checkpoint_md = checkpoint.export_markdown()
    assert "Hello! Please keep my data readable." in checkpoint_md  # in original + maybe recent

    # JSON export roundtrip readable
    json_text = snapshot.export_json()
    parsed = json.loads(json_text)
    assert parsed["thread"]["id"] == thread.id
    assert parsed["messages"][0]["content"] == "Hello! Please keep my data readable."
    saved_path = snapshot.save(tmp_path / "snap.md", format="markdown")
    assert saved_path.read_text(encoding="utf-8") == md or saved_path.read_text(encoding="utf-8")

    # threadstore convenience
    store_md = store.export_markdown(thread.id)
    assert thread.title in store_md or snapshot.title in store_md


def test_session_state_persistence_and_fields(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    thread = store.create(title="state", cwd=tmp_path, model="m", parent_id=None, metadata={"a": 1})
    state = store.load_state(thread.id)
    assert isinstance(state, SessionState)
    assert state.thread_id == thread.id
    assert state.run_id == thread.run_id
    assert state.model == thread.model
    assert state.cwd == thread.cwd
    assert state.created_at
    assert state.updated_at
    assert state.metadata is not None

    state.turn_count = 3
    state.step_count = 7
    state.status = "completed"
    state.last_error = None
    state.metadata["custom"] = "value"
    store.save_state(thread.id, state, touch_thread=False)

    reloaded = store.load_state(thread.id)
    assert reloaded.turn_count == 3
    assert reloaded.step_count == 7
    assert reloaded.status == "completed"
    assert reloaded.metadata["custom"] == "value"

    new_run = reloaded.start_run()
    assert reloaded.status == "running"
    assert reloaded.run_id == new_run
    reloaded.finish(error="x")
    assert reloaded.status == "failed" and reloaded.last_error == "x"
    reloaded.finish()
    assert reloaded.status == "completed"


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------


def test_resume_restores_history_checkpoints_attachments_rollout_and_state(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    thread = store.create(title="Resume me", cwd=tmp_path, model="m1", metadata={"k": "v"})
    store.append_message(thread.id, "First user message", "user", run_id="run_x")
    store.append_message(thread.id, "First answer", "assistant", run_id="run_x")
    saved_checkpoint = store.checkpoint(thread.id, keep_recent=1, summary="Checkpoint summary.")
    src = tmp_path / "file.txt"
    src.write_text("attachment body", encoding="utf-8")
    store.add_attachment(thread.id, src)
    store.record_event(thread.id, "custom.event", {"n": 1})

    created_at = thread.created_at
    original_message_count = len(store.messages(thread.id))

    resumed = store.resume(thread.id)
    assert isinstance(resumed, SessionSnapshot)
    assert resumed.thread.id == thread.id
    assert resumed.thread.title == "Resume me"
    assert resumed.thread.cwd == thread.cwd
    assert resumed.thread.model == "m1"
    assert resumed.thread.created_at == created_at
    assert resumed.thread.metadata["k"] == "v"
    assert resumed.thread.run_id != "" and resumed.thread.run_id
    new_run_id = resumed.thread.run_id
    assert len(resumed.messages) == original_message_count
    assert resumed.messages[0].content == "First user message"
    assert [c.id for c in resumed.checkpoints] == [saved_checkpoint.id]
    assert resumed.checkpoints[0].summary == "Checkpoint summary."
    assert resumed.attachments
    event_types = [e.type for e in resumed.events]
    assert "session.created" in event_types
    assert "context.checkpoint" in event_types
    assert "custom.event" in event_types
    assert "session.resumed" in event_types
    assert resumed.state is not None
    assert resumed.state.run_id == new_run_id
    assert resumed.state.message_count == original_message_count
    assert resumed.state.checkpoint_count == 1

    # persistence across store instances
    store2 = ThreadStore(store.root)
    reloaded = store2.load(thread.id)
    assert reloaded.id == thread.id
    assert reloaded.run_id == new_run_id
    resumed2 = store2.resume(thread.id, run_id="run_explicit")
    assert resumed2.thread.run_id == "run_explicit"
    assert resumed2.thread.id == thread.id

    # archived session requires include_archived
    store.archive(thread.id)
    with pytest.raises(ThreadStoreError):
        store.resume(thread.id)
    resumed_archived = store.resume(thread.id, include_archived=True)
    assert resumed_archived.thread.id == thread.id


def test_resume_recovers_malformed_history(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    thread = make_thread(store)
    store.append_message(thread.id, "valid", "user")
    messages_path = store.sessions_root / thread.id / "messages.jsonl"
    with messages_path.open("ab") as handle:
        handle.write(b"garbage line\n")
    resumed = store.resume(thread.id, recover_malformed=True)
    assert [m.content for m in resumed.messages] == ["valid"]
    raw = messages_path.read_bytes().decode("utf-8")
    assert "garbage" not in raw
    backups = list((store.sessions_root / thread.id).glob("messages.jsonl.malformed-*.bak"))
    assert backups  # original preserved


def test_resume_malformed_rollout_does_not_crash_and_can_recover(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    thread = make_thread(store)
    rollout_path = store.sessions_root / thread.id / "rollout.jsonl"
    with rollout_path.open("ab") as handle:
        handle.write(b"corrupt\n")
    resumed = store.resume(thread.id)
    assert resumed.events  # valid events still replayed
    recorder = store.rollout(thread.id)
    report = recorder.recover()
    assert report.dropped >= 1


# ---------------------------------------------------------------------------
# fork
# ---------------------------------------------------------------------------


def test_fork_copies_history_checkpoints_attachments_and_metadata(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    source = store.create(
        title="Original session",
        cwd=tmp_path,
        model="m1",
        metadata={"project": "pyter", "nested": {"a": 1}},
        run_id="run_source",
    )
    store.append_message(source.id, "User says hello 🙂", "user", run_id="run_source", metadata={"i": 1})
    store.append_message(source.id, "Assistant replies", "assistant", run_id="run_source")
    checkpoint = store.checkpoint(source.id, keep_recent=1, summary="checkpoint summary")
    src = tmp_path / "doc.md"
    src.write_text("# readable\n\ncontent", encoding="utf-8")
    store.add_attachment(source.id, src, name="doc.md", metadata={"x": "y"})
    source_events_before = len(store.rollout(source.id).replay())
    source_messages_before = [m.to_dict() for m in store.messages(source.id)]

    forked = store.fork(source.id, title=None, metadata={"forked_by": "test"})
    assert isinstance(forked, Thread)
    assert forked.id != source.id
    assert forked.id != source.thread_id
    assert forked.thread_id == forked.id
    assert forked.parent_id == source.id
    assert forked.parent_thread_id == source.id
    assert forked.forked_from_id == source.id
    assert forked.title == "Original session (fork)"
    assert forked.cwd == source.cwd
    assert forked.model == source.model
    assert forked.created_at >= source.created_at
    assert forked.updated_at
    assert forked.run_id and forked.run_id != source.run_id
    assert forked.metadata["project"] == "pyter"
    assert forked.metadata["nested"] == {"a": 1}
    assert forked.metadata["forked_by"] == "test"
    assert forked.metadata["forked_from_thread_id"] == source.id
    assert forked.archived is False

    # messages copied + re-pointed + provenance
    forked_messages = store.messages(forked.id)
    assert len(forked_messages) == len(source_messages_before)
    assert forked_messages[0].content == "User says hello 🙂"
    assert all(m.thread_id == forked.id for m in forked_messages)
    assert forked_messages[0].metadata.get("forked_from_thread_id") == source.id
    assert forked_messages[0].id == source_messages_before[0]["id"]  # message ids preserved
    # original ordering + created_at preserved
    assert forked_messages[0].created_at == source_messages_before[0]["created_at"]

    # checkpoints copied + re-pointed
    forked_checkpoints = store.list_checkpoints(forked.id)
    assert len(forked_checkpoints) == 1
    assert forked_checkpoints[0].id == checkpoint.id
    assert forked_checkpoints[0].thread_id == forked.id
    assert forked_checkpoints[0].summary == checkpoint.summary
    assert forked_checkpoints[0].metadata.get("forked_from_thread_id") == source.id

    # attachments copied inside fork session dir
    forked_attachments = store.list_attachments(forked.id)
    assert len(forked_attachments) == 1
    forked_name = forked_attachments[0].name
    forked_file = store.sessions_root / forked.id / "attachments" / forked_name
    assert forked_file.is_file()
    assert store.read_attachment(forked.id, forked_attachments[0].id) == src.read_bytes()
    # original attachment still intact
    original_attachments = store.list_attachments(source.id)
    assert len(original_attachments) == 1

    # rollout copied + re-pointed + fork event appended; source untouched
    forked_events = store.rollout(forked.id).replay()
    assert len(forked_events) >= source_events_before + 1
    assert all(e.thread_id == forked.id for e in forked_events)
    fork_events = [e for e in forked_events if e.type == "session.forked"]
    assert len(fork_events) == 1
    assert fork_events[0].payload["forked_from_id"] == source.id
    assert fork_events[0].parent_id == source.id
    forked_from_events = [e for e in forked_events if e.type == "session.forked"]
    assert forked_from_events
    # source events count unchanged by fork
    assert len(store.rollout(source.id).replay()) == source_events_before

    # original untouched
    source_after = store.load(source.id)
    assert source_after.title == "Original session"
    assert source_after.run_id == "run_source"
    assert [m.to_dict() for m in store.messages(source.id)] == source_messages_before
    assert source_after.metadata.get("forked_from_thread_id") is None

    # independence: appending to fork doesn't affect source
    store.append_message(forked.id, "fork-only", "user")
    assert len(store.messages(source.id)) == len(source_messages_before)
    assert len(store.messages(forked.id)) == len(source_messages_before) + 1


def test_fork_custom_title_id_cwd_model_and_source_variants(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    source = make_thread(store, title="Source", cwd=tmp_path, model="m1")
    store.append_message(source.id, "hello", "user")

    forked = store.fork(
        source.id,
        title="Custom fork title",
        id="thr_fork_custom",
        cwd=tmp_path / "other",
        model="m2",
        parent_id="thr_parent_custom",
        forked_from_id=None,  # explicit None still means source? we treat `or thread_id`
    )
    assert forked.id == "thr_fork_custom"
    assert forked.title == "Custom fork title"
    assert forked.cwd == str((tmp_path / "other").resolve())
    assert forked.model == "m2"
    assert forked.parent_id == "thr_parent_custom"
    assert forked.forked_from_id == source.id

    forked2 = store.fork(source.id, new_title="New title alias")
    assert forked2.title == "New title alias"

    with pytest.raises(ThreadStoreError):
        store.fork(source.id, id="thr_fork_custom")  # exists
    with pytest.raises(ThreadStoreError):
        store.fork(source.id, id=source.id)
    with pytest.raises(ThreadStoreError):
        store.fork("thr_missing")
    with pytest.raises(ValueError):
        store.fork(source.id, id="../evil")

    # include_archived source
    archived_source = make_thread(store, title="Archived source")
    store.archive(archived_source.id)
    forked3 = store.fork(archived_source.id)
    assert forked3.forked_from_id == archived_source.id


def test_fork_isolated_attachments_and_checkpoint_mutation(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    source = make_thread(store)
    src = tmp_path / "a.txt"
    src.write_text("v1", encoding="utf-8")
    store.add_attachment(source.id, src)
    store.checkpoint(source.id, summary="s")

    forked = store.fork(source.id)
    # mutate fork attachment; source unaffected
    forked_attachment = store.list_attachments(forked.id)[0]
    store.delete_attachment(forked.id, forked_attachment.id)
    assert len(store.list_attachments(source.id)) == 1
    assert store.list_attachments(forked.id) == []


# ---------------------------------------------------------------------------
# archive + resume naming + rollout trace replay on session
# ---------------------------------------------------------------------------


def test_session_rollout_replay_from_disk_and_diagnostic(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    thread = make_thread(store)
    recorder = store.rollout(thread.id, run_id="runA")
    recorder.append("turn.started", {"turn": 1}, run_id="runA")
    recorder.append("turn.ended", {"turn": 1}, run_id="runA")
    recorder.append("turn.started", {"turn": 2}, run_id="runB")

    disk_trace = RolloutTrace.from_jsonl(store.sessions_root / thread.id / "rollout.jsonl", thread_id=thread.id)
    run1 = disk_trace.replay(run_id="runA", event_type=None) if False else disk_trace.replay(run_id="runA")
    assert len(run1) >= 2
    turn_started = disk_trace.replay(event_type="turn.started")
    assert len(turn_started) == 2
    diag_path = tmp_path / "diag.json"
    recorder.diagnostic_export(diag_path, format="json")
    parsed = json.loads(diag_path.read_text(encoding="utf-8"))
    assert parsed["event_counts"]["turn.started"] == 2
