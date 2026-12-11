"""Persistent sessions for Pyter.

Pure-Python session persistence inspired by Open Interpreter's ``codex-rs``
thread-store, rollout, message-history, history, rollout-trace, state,
thread-context-ids, and attachment-store crates.  Nothing in this module reads
or writes application files outside an explicitly configured session root.

Directory layout (root defaults to ``~/.pyter``; ``.pyter`` inside a project
works too, e.g. ``ThreadStore(Path(".pyter"))``)::

    <root>/
      sessions/<thread_id>/
        thread.json          Thread metadata (atomic JSON)
        state.json           SessionState (atomic JSON)
        messages.jsonl       MessageHistory, one Message per line
        rollout.jsonl        RolloutRecorder event log, one RolloutEvent per line
        checkpoints/<id>.json  ContextCheckpoint snapshots
        attachments/         AttachmentStore copied files
        attachments/.index.json
      archived_sessions/<thread_id>/...

All writes are UTF-8.  File rewrites are atomic (temp file + ``os.replace`` +
``fsync``).  JSONL appends are single writes terminated by ``\\n``.  Malformed
records are skipped on reads and can be recovered (rewritten without them,
with a backup) via ``recover()``.

This module is intentionally *not* wired into the Pyter CLI or agent.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SessionError(RuntimeError):
    """Base error for session persistence."""


class ThreadStoreError(SessionError):
    """Error raised by ThreadStore."""


class MessageHistoryError(SessionError):
    """Error raised by MessageHistory."""


class RolloutError(SessionError):
    """Error raised by rollout recording/replay."""


class AttachmentError(SessionError):
    """Error raised by AttachmentStore."""


class MalformedRecordError(SessionError):
    """Raised in strict mode when a persisted record cannot be parsed."""


# ---------------------------------------------------------------------------
# IDs and timestamps
# ---------------------------------------------------------------------------

_ID_RE = re.compile(r"[A-Za-z0-9_.-]+")
_FILENAME_UNSAFE_RE = re.compile(r'[\x00-\x1f\x7f<>:"/\\|?*]+')
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_WS_RE = re.compile(r"\s+")
_SCHEMA_VERSION = 1

# Windows reserved device names (case-insensitive), still checked on POSIX for
# portability of session directories and attachment files.
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{n}" for n in range(1, 10)),
    *(f"LPT{n}" for n in range(1, 10)),
}


def new_id(prefix: str = "id") -> str:
    """Return a fresh, filesystem-safe, URL-safe id with a readable prefix."""
    clean_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "", prefix) or "id"
    return f"{clean_prefix}_{uuid.uuid4().hex}"


def new_thread_id() -> str:
    return new_id("thr")


def new_run_id() -> str:
    return new_id("run")


def new_message_id() -> str:
    return new_id("msg")


def new_checkpoint_id() -> str:
    return new_id("chk")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_now() -> str:
    return utc_now().isoformat()


def isoformat(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def parse_timestamp(value: str | datetime | None) -> datetime | None:
    """Parse an ISO-8601 timestamp, returning None when it cannot be read."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def timestamp_key(value: str | datetime | None) -> float:
    parsed = parse_timestamp(value)
    if parsed is None:
        return 0.0
    return parsed.timestamp()


def validate_id(value: str, kind: str = "id") -> str:
    """Validate an id that will be embedded in a filesystem path."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{kind} must be a non-empty string")
    if value in {".", ".."} or value.startswith("."):
        raise ValueError(f"unsafe {kind}: {value!r}")
    if value.strip() != value or not _ID_RE.fullmatch(value):
        raise ValueError(
            f"unsafe {kind}: {value!r}; use letters, digits, '_', '-', or '.' only"
        )
    if os.sep in value or (os.altsep and os.altsep in value) or "/" in value or "\\" in value:
        raise ValueError(f"unsafe {kind}: {value!r}")
    if _CONTROL_RE.search(value) or "\x00" in value:
        raise ValueError(f"unsafe {kind}: {value!r}")
    return value


# ---------------------------------------------------------------------------
# Safe UTF-8, JSON, truncation
# ---------------------------------------------------------------------------


def safe_utf8(text: Any) -> str:
    """Return *text* as a string that can always be encoded as strict UTF-8.

    Lone surrogates (and any other unencodable content) are replaced with
    U+FFFD.  Valid user data is left byte-for-byte intact at the character
    level.  Nothing is silently dropped from readable input.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="replace")
    except Exception:
        return str(text)


def safe_json_value(value: Any) -> Any:
    """Convert *value* into a strictly JSON-serializable, UTF-8-safe value."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return safe_utf8(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        import math

        if not math.isfinite(value):
            return None
        return value
    if isinstance(value, (list, tuple)):
        return [safe_json_value(item) for item in value]
    if isinstance(value, dict):
        return {safe_utf8(str(key)): safe_json_value(val) for key, val in value.items()}
    return safe_utf8(str(value))


def json_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = False) -> str:
    return json.dumps(
        safe_json_value(obj),
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
        sort_keys=sort_keys,
    )


def truncate_text(text: str, max_chars: int | None, *, suffix: str = "…[truncated]") -> str:
    """Truncate *text* to at most *max_chars* characters, safe for UTF-8.

    ``None`` disables truncation.  Truncation happens on Unicode code-point
    boundaries (never inside a UTF-8 byte sequence); it may split a grapheme
    cluster but never produces invalid UTF-8.  A truncation suffix is included
    within the character budget when there is room.
    """
    text = safe_utf8(text)
    if max_chars is None:
        return text
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if len(suffix) >= max_chars:
        return suffix[:max_chars]
    return text[: max_chars - len(suffix)] + suffix


def truncate_utf8_bytes(text: str, max_bytes: int | None, *, suffix: str = "…[truncated]") -> str:
    """Truncate *text* so its UTF-8 encoding is at most *max_bytes* bytes."""
    text = safe_utf8(text)
    if max_bytes is None:
        return text
    if max_bytes <= 0:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    suffix_bytes = suffix.encode("utf-8")
    if len(suffix_bytes) >= max_bytes:
        return suffix_bytes[:max_bytes].decode("utf-8", errors="ignore")
    budget = max_bytes - len(suffix_bytes)
    return encoded[:budget].decode("utf-8", errors="ignore") + suffix


def sanitize_filename(name: Any, *, default: str = "attachment", max_length: int = 128) -> str:
    """Sanitize *name* into a single safe, readable file name component.

    Strips any directory portion, control characters, leading dots, trailing
    dots/spaces, and characters that are unsafe on common filesystems.  Unicode
    letters and spaces are preserved.  The result never escapes its directory,
    is never ``.``/``..``, and never collides with a reserved device name.
    """
    raw = safe_utf8(str(name)).replace("\x00", "")
    raw = raw.replace("\\", "/").rsplit("/", 1)[-1]
    raw = _CONTROL_RE.sub("", raw).strip()
    raw = _FILENAME_UNSAFE_RE.sub("_", raw)
    raw = raw.strip().strip(".").rstrip(". ").strip()
    raw = _WS_RE.sub(" ", raw)
    if raw in {"", ".", ".."} or raw.lstrip(".") == "":
        raw = default
    if raw.upper().split(".", 1)[0].rstrip(". ").upper() in _WINDOWS_RESERVED:
        raw = "_" + raw
    if len(raw) > max_length:
        stem, dot, ext = raw.rpartition(".")
        if dot and stem and len(ext) <= 16:
            keep = max(1, max_length - len(ext) - 1)
            raw = stem[:keep] + "." + ext
        else:
            raw = raw[:max_length]
        raw = raw.strip().rstrip(". ").strip() or default
    return raw or default


# ---------------------------------------------------------------------------
# Atomic file writing + JSONL reading
# ---------------------------------------------------------------------------


def _fsync_directory(directory: Path) -> None:
    try:
        fd = os.open(str(directory), getattr(os, "O_DIRECTORY", 0) or os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    """Write *data* to *path* atomically (temp file + os.replace + fsync)."""
    target = Path(path)
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(parent), prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    _fsync_directory(parent)


def atomic_write_text(path: str | os.PathLike[str], text: str, *, encoding: str = "utf-8") -> None:
    if encoding.lower().replace("_", "-") in {"utf-8", "utf8"}:
        payload = safe_utf8(text).encode("utf-8")
    else:  # pragma: no cover - only UTF-8 is used internally
        payload = text.encode(encoding)
    atomic_write_bytes(path, payload)


def atomic_write_json(path: str | os.PathLike[str], obj: Any, *, indent: int | None = 2) -> None:
    atomic_write_text(path, json_dumps(obj, indent=indent) + "\n", encoding="utf-8")


@dataclass
class MalformedRecord:
    """A persisted record that could not be read back."""

    line_number: int
    error: str
    content_preview: str = ""
    raw: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_number": self.line_number,
            "error": safe_utf8(self.error),
            "content_preview": safe_utf8(self.content_preview),
        }


@dataclass
class RecoveryReport:
    """Result of ``recover()`` on a JSONL log."""

    path: str
    kept: int
    dropped: int
    malformed: list[MalformedRecord] = field(default_factory=list)
    backup_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "kept": self.kept,
            "dropped": self.dropped,
            "malformed": [m.to_dict() for m in self.malformed],
            "backup_path": self.backup_path,
        }


def _read_jsonl_raw_lines(path: Path) -> list[tuple[int, str, str | None]]:
    """Return ``(line_number, decoded_text, error)`` per physical line.

    Bytes are split on ``\\n`` (safe inside UTF-8) and each line is decoded
    with ``errors="replace"``; undecodable bytes are reported but never crash
    reading.  Splitting on b"\\n" never splits a multi-byte character because
    0x0A never appears inside a UTF-8 multi-byte sequence.
    """
    if not path.exists():
        return []
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise SessionError(f"could not read {path}: {exc}") from exc
    lines: list[tuple[int, str, str | None]] = []
    raw_lines = data.split(b"\n")
    if raw_lines and raw_lines[-1] == b"":
        raw_lines.pop()
    for number, raw in enumerate(raw_lines, start=1):
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        error = None
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            text = raw.decode("utf-8", errors="replace")
            error = f"invalid UTF-8: {exc}"
        lines.append((number, text, error))
    return lines


def _preview(text: str, max_chars: int = 160) -> str:
    one_line = _CONTROL_RE.sub(" ", safe_utf8(text)).strip()
    return truncate_text(one_line, max_chars, suffix="…")


# ---------------------------------------------------------------------------
# Attachments
# ---------------------------------------------------------------------------

DEFAULT_MAX_ATTACHMENT_BYTES = 50 * 1024 * 1024  # 50 MiB


@dataclass
class Attachment:
    """A local file copied into a session directory."""

    id: str = field(default_factory=lambda: new_id("att"))
    name: str = "attachment"
    original_name: str = ""
    path: str = ""  # relative to session directory, e.g. "attachments/notes.txt"
    mime_type: str | None = None
    size_bytes: int = 0
    sha256: str | None = None
    created_at: str = field(default_factory=iso_now)
    metadata: dict[str, Any] = field(default_factory=dict)
    kind: str = "file"

    def __post_init__(self) -> None:
        self.id = safe_utf8(self.id)
        self.name = safe_utf8(self.name)
        self.original_name = safe_utf8(self.original_name or self.name)
        self.path = safe_utf8(self.path)
        self.metadata = dict(self.metadata or {})

    # Convenient aliases -------------------------------------------------
    @property
    def filename(self) -> str:
        return self.name

    @property
    def content_type(self) -> str | None:
        return self.mime_type

    @property
    def type(self) -> str | None:
        return self.mime_type

    @property
    def size(self) -> int:
        return self.size_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "original_name": self.original_name,
            "path": self.path,
            "mime_type": self.mime_type,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "created_at": self.created_at,
            "metadata": safe_json_value(self.metadata),
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Attachment:
        return cls(
            id=str(data.get("id") or new_id("att")),
            name=str(data.get("name") or data.get("filename") or "attachment"),
            original_name=str(data.get("original_name") or data.get("name") or ""),
            path=str(data.get("path") or ""),
            mime_type=data.get("mime_type") or data.get("content_type"),
            size_bytes=int(data.get("size_bytes") or data.get("size") or 0),
            sha256=data.get("sha256"),
            created_at=str(data.get("created_at") or iso_now()),
            metadata=dict(data.get("metadata") or {}),
            kind=str(data.get("kind") or "file"),
        )


class AttachmentStore:
    """Copy, list, read, and delete local attachments inside a session directory.

    Files are copied into ``<session_dir>/attachments/``.  Original names are
    sanitized to a single safe component; stored files can never escape the
    attachments directory.  ``allowed_extensions`` / ``allowed_mime_types``
    restrict what may be added (``None`` allows any safe type);
    ``max_size_bytes`` caps per-file size; symlinks and non-regular files are
    rejected.  An ``.index.json`` file inside the attachments directory records
    original names, MIME types, sizes, checksums, and per-attachment metadata;
    ``list()`` can rebuild it from disk.
    """

    INDEX_NAME = ".index.json"
    ATTACHMENTS_DIRNAME = "attachments"

    def __init__(
        self,
        session_dir: str | os.PathLike[str],
        *,
        max_size_bytes: int = DEFAULT_MAX_ATTACHMENT_BYTES,
        allowed_extensions: Iterable[str] | None = None,
        allowed_mime_types: Iterable[str] | None = None,
        allowed_types: Iterable[str] | None = None,
    ) -> None:
        self.session_dir = Path(session_dir).expanduser().resolve()
        self.attachments_dir = self.session_dir / self.ATTACHMENTS_DIRNAME
        if max_size_bytes <= 0:
            raise AttachmentError("max_size_bytes must be positive")
        self.max_size_bytes = int(max_size_bytes)
        if allowed_types and not allowed_extensions:
            # Accept extensions (".txt") or MIME types ("text/plain").
            extensions = {v for v in allowed_types if "/" not in v}
            mimes = {v for v in allowed_types if "/" in v}
            allowed_extensions = extensions or None
            if mimes and allowed_mime_types is None:
                allowed_mime_types = mimes
        self.allowed_extensions = (
            None
            if allowed_extensions is None
            else {ext.lower().lstrip(".") for ext in allowed_extensions}
        )
        self.allowed_mime_types = (
            None
            if allowed_mime_types is None
            else {mime.lower() for mime in allowed_mime_types}
        )

    # -- paths ----------------------------------------------------------
    @property
    def root(self) -> Path:
        return self.attachments_dir

    @property
    def index_path(self) -> Path:
        return self.attachments_dir / self.INDEX_NAME

    def _ensure_dir(self) -> None:
        self.attachments_dir.mkdir(parents=True, exist_ok=True)
        if self.attachments_dir.is_symlink():
            raise AttachmentError("attachments directory must not be a symlink")

    def _resolve_inside(self, name: str, *, root: Path | None = None) -> Path:
        """Resolve *name* inside *root* (default attachments dir), safely."""
        base = (root or self.attachments_dir).resolve()
        if "\x00" in name:
            raise AttachmentError("name contains NUL byte")
        candidate = name
        # Reject any path separators outright; only single components allowed.
        if "/" in candidate or "\\" in candidate:
            raise AttachmentError(f"name must be a single path component: {name!r}")
        if candidate in {"", ".", ".."}:
            raise AttachmentError(f"unsafe name: {name!r}")
        target = (base / candidate).resolve(strict=False)
        try:
            target.relative_to(base)
        except ValueError as exc:
            raise AttachmentError(f"name escapes attachments directory: {name!r}") from exc
        if target == base:
            raise AttachmentError(f"name escapes attachments directory: {name!r}")
        return target

    def _resolve_session_relative(self, relpath: str) -> Path:
        """Resolve a session-relative path (e.g. attachments/foo) safely."""
        if "\x00" in relpath:
            raise AttachmentError("name contains NUL byte")
        root = self.session_dir.resolve()
        target = (root / relpath).resolve(strict=False)
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise AttachmentError(f"path escapes session directory: {relpath!r}") from exc
        return target

    # -- index ------------------------------------------------------------
    def _load_index(self) -> dict[str, Any]:
        try:
            raw = self.index_path.read_bytes().decode("utf-8", errors="replace")
            data = json.loads(raw)
        except (OSError, ValueError):
            return {"attachments": []}
        if not isinstance(data, dict) or not isinstance(data.get("attachments"), list):
            return {"attachments": []}
        return data

    def _save_index(self, attachments: list[Attachment]) -> None:
        self._ensure_dir()
        atomic_write_json(self.index_path, {"attachments": [a.to_dict() for a in attachments]})

    def _stored_name_for_attachment(self, attachment: Attachment) -> str:
        if attachment.path:
            rel = attachment.path
            # e.g. "attachments/foo.txt" -> "foo.txt"
            name = rel.replace("\\", "/").rsplit("/", 1)[-1]
            if name:
                return name
        return attachment.name

    # -- checks -----------------------------------------------------------
    def _check_type(self, filename: str, mime_type: str | None) -> None:
        extension = Path(filename).suffix.lower().lstrip(".")
        if self.allowed_extensions is not None and extension not in self.allowed_extensions:
            raise AttachmentError(
                f"extension {extension!r} not allowed; allowed: {sorted(self.allowed_extensions)}"
            )
        if self.allowed_mime_types is not None:
            candidate = (mime_type or "").lower()
            if candidate not in self.allowed_mime_types:
                raise AttachmentError(
                    f"MIME type {candidate!r} not allowed; allowed: {sorted(self.allowed_mime_types)}"
                )

    def _check_size(self, size_bytes: int, name: str = "") -> None:
        if size_bytes < 0:
            raise AttachmentError("size must not be negative")
        if size_bytes > self.max_size_bytes:
            raise AttachmentError(
                f"attachment {name!r} is {size_bytes} bytes; "
                f"max allowed is {self.max_size_bytes}"
            )

    # -- copy -------------------------------------------------------------
    def copy(
        self,
        source: str | os.PathLike[str],
        *,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
        mime_type: str | None = None,
    ) -> Attachment:
        """Copy local file *source* into the session attachments directory."""
        src = Path(source).expanduser()
        if "\x00" in str(source):
            raise AttachmentError("source name contains NUL byte")
        if src.is_symlink():
            raise AttachmentError(f"source is a symlink: {src}")
        if not src.exists():
            raise AttachmentError(f"source does not exist: {src}")
        if not src.is_file():
            raise AttachmentError(f"source is not a regular file: {src}")

        try:
            source_size = src.stat().st_size
        except OSError as exc:
            raise AttachmentError(f"could not stat source: {src}: {exc}") from exc
        self._check_size(source_size, src.name)

        original_name = src.name
        desired_name = sanitize_filename(name if name is not None else original_name)
        guessed_mime = mimetypes.guess_type(desired_name)[0]
        effective_mime = mime_type or guessed_mime
        self._check_type(desired_name, effective_mime)

        self._ensure_dir()
        existing_names = {a.name for a in self.list()}
        on_disk = {p.name for p in self.attachments_dir.iterdir() if p.name != self.INDEX_NAME}
        taken = existing_names | on_disk
        stored_name = _unique_name(desired_name, taken)

        destination = self._resolve_inside(stored_name)
        if destination.is_symlink():
            raise AttachmentError("destination is a symlink")

        # Source inside our own attachments dir? Refuse no-op/duplicate copy
        # only if it points at an already-stored file; otherwise copying
        # another session's file is allowed.
        try:
            src_resolved = src.resolve()
        except OSError:
            src_resolved = src.absolute()
        if src_resolved == destination:
            raise AttachmentError("source is already this attachment")

        tmp_fd, tmp_name = tempfile.mkstemp(
            dir=str(self.attachments_dir), prefix=".copy-", suffix=".tmp"
        )
        os.close(tmp_fd)
        try:
            shutil.copyfile(src, tmp_name)
            copied_size = os.stat(tmp_name).st_size
            self._check_size(copied_size, src.name)
            os.replace(tmp_name, destination)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

        sha256 = _sha256_file(destination)
        relative = f"{self.ATTACHMENTS_DIRNAME}/{stored_name}"
        attachment = Attachment(
            id=new_id("att"),
            name=stored_name,
            original_name=original_name,
            path=relative,
            mime_type=effective_mime,
            size_bytes=copied_size,
            sha256=sha256,
            metadata=dict(metadata or {}),
        )
        attachments = [a for a in self.list() if a.name != stored_name]
        attachments.append(attachment)
        self._save_index(attachments)
        _fsync_directory(self.attachments_dir)
        return attachment

    add = copy
    add_attachment = copy
    attach = copy

    # -- list / read / delete --------------------------------------------
    def list(self) -> list[Attachment]:
        """Return known attachments, sorted by name. Rebuilds from disk."""
        if not self.attachments_dir.exists():
            return []
        index = self._load_index()
        recorded: dict[str, Attachment] = {}
        for raw in index.get("attachments", []):
            if not isinstance(raw, dict):
                continue
            try:
                att = Attachment.from_dict(raw)
            except (ValueError, TypeError, KeyError):
                continue
            recorded[att.name] = att

        result: list[Attachment] = []
        for att in recorded.values():
            stored = self._stored_name_for_attachment(att)
            try:
                stored_path = self._resolve_inside(stored)
            except AttachmentError:
                continue
            if stored_path.is_symlink() or not stored_path.is_file():
                # Keep listing readable but honest; recover() can rebuild.
                att.metadata.setdefault("missing_on_disk", True)
                result.append(att)
                continue
            actual_size = stored_path.stat().st_size
            if actual_size != att.size_bytes:
                att.size_bytes = actual_size
            result.append(att)
        # Recover files on disk that are not in the index (malformed index...).
        known = {a.name for a in result}
        for entry in sorted(self.attachments_dir.iterdir()):
            if not entry.is_file() or entry.is_symlink():
                continue
            if entry.name == self.INDEX_NAME or entry.name.startswith("."):
                continue
            if entry.name in known:
                continue
            try:
                size = entry.stat().st_size
            except OSError:
                size = 0
            result.append(
                Attachment(
                    id=new_id("att"),
                    name=entry.name,
                    original_name=entry.name,
                    path=f"{self.ATTACHMENTS_DIRNAME}/{entry.name}",
                    mime_type=mimetypes.guess_type(entry.name)[0],
                    size_bytes=size,
                    sha256=_sha256_file(entry),
                )
            )
        result.sort(key=lambda a: a.name.lower())
        return result

    list_attachments = list

    def find(self, name_or_id: str | Attachment) -> Attachment:
        if isinstance(name_or_id, Attachment):
            needle = name_or_id.id or name_or_id.name
            also_name = name_or_id.name
        else:
            needle = safe_utf8(name_or_id)
            also_name = needle
        for att in self.list():
            if att.id == needle or att.name == needle or att.original_name == needle:
                return att
            if also_name and att.name == also_name:
                return att
        # Name matching is case-sensitive; fall back to casefold matching.
        folded = needle.casefold()
        for att in self.list():
            if att.name.casefold() == folded or att.original_name.casefold() == folded:
                return att
        # Consult raw recorded index for entries list() could not stat
        # (missing on disk, symlink, or escape); reads/deletes must reject
        # those loudly rather than silently claiming absence.
        for raw in self._load_index().get("attachments", []):
            if not isinstance(raw, dict):
                continue
            try:
                att = Attachment.from_dict(raw)
            except (ValueError, TypeError, KeyError):
                continue
            if att.id == needle or att.name == needle or att.original_name == needle:
                return att
            if att.name.casefold() == folded or att.original_name.casefold() == folded:
                return att
        raise AttachmentError(f"attachment not found: {name_or_id!r}")

    def read(self, name_or_id: str | Attachment) -> bytes:
        """Return the raw bytes of an attachment, checking size containment."""
        attachment = self.find(name_or_id)
        stored = self._stored_name_for_attachment(attachment)
        target = self._resolve_inside(stored)
        if target.is_symlink():
            raise AttachmentError("attachment file is a symlink")
        if not target.is_file():
            raise AttachmentError(f"attachment file missing on disk: {target}")
        size = target.stat().st_size
        self._check_size(size, attachment.name)
        data = target.read_bytes()
        return data

    read_bytes = read

    def read_text(self, name_or_id: str | Attachment, *, encoding: str = "utf-8") -> str:
        """Read an attachment as text. Undecodable bytes are U+FFFD-replaced."""
        data = self.read(name_or_id)
        if encoding.lower().replace("_", "-") in {"utf-8", "utf8"}:
            return data.decode("utf-8", errors="replace")
        return data.decode(encoding, errors="replace")

    def read_json(self, name_or_id: str | Attachment) -> Any:
        return json.loads(self.read_text(name_or_id))

    def delete(self, name_or_id: str | Attachment) -> bool:
        """Remove an attachment's file and index entry. Returns success."""
        if isinstance(name_or_id, str):
            raw = name_or_id
            if raw in {"", ".", ".."} or "/" in raw or "\\" in raw or "\x00" in raw:
                raise AttachmentError(f"unsafe name: {name_or_id!r}")
        try:
            attachment = self.find(name_or_id)
        except AttachmentError:
            return False
        stored = self._stored_name_for_attachment(attachment)
        target = self._resolve_inside(stored)
        if target.is_symlink():
            raise AttachmentError("refusing to delete symlink")
        if target.is_file():
            target.unlink()
        attachments = [a for a in self.list() if a.id != attachment.id and a.name != attachment.name]
        self._save_index(attachments)
        return True

    remove = delete

    def recover(self) -> RecoveryReport:
        """Rebuild the index from files actually on disk; drop stale entries."""
        kept = self.list()
        self._save_index(kept)
        return RecoveryReport(
            path=str(self.attachments_dir),
            kept=len(kept),
            dropped=0,
        )

    def session_path(self, attachment: Attachment) -> Path:
        """Absolute on-disk path for *attachment*, verified inside session."""
        if attachment.path:
            target = self._resolve_session_relative(attachment.path)
        else:
            target = self._resolve_inside(attachment.name)
        return target


def _unique_name(desired: str, taken: set[str]) -> str:
    if desired not in taken:
        return desired
    stem, dot, ext = desired.rpartition(".")
    if not dot or not stem:
        stem, ext, dot = desired, "", ""
    suffix_ext = f".{ext}" if dot else ""
    index = 1
    while f"{stem}-{index}{suffix_ext}" in taken:
        index += 1
    return f"{stem}-{index}{suffix_ext}"


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
    except OSError:
        return ""
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------

KNOWN_ROLES = {"system", "user", "assistant", "tool", "developer", "event", "checkpoint"}
ROLE_TITLES = {
    "system": "System",
    "user": "You",
    "assistant": "Assistant",
    "tool": "Tool",
    "developer": "Developer",
    "event": "Event",
    "checkpoint": "Checkpoint",
    "summary": "Summary",
}


@dataclass
class Message:
    """One persisted conversation message."""

    content: str
    role: str = "user"
    id: str = field(default_factory=new_message_id)
    thread_id: str = ""
    run_id: str | None = None
    parent_id: str | None = None
    name: str | None = None
    attachments: list[Attachment] = field(default_factory=list)
    created_at: str = field(default_factory=iso_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.content = safe_utf8(self.content if self.content is not None else "")
        self.role = (safe_utf8(self.role) or "user").strip().lower() or "user"
        self.id = safe_utf8(self.id) or new_message_id()
        self.thread_id = safe_utf8(self.thread_id)
        self.run_id = self.run_id or None
        self.parent_id = self.parent_id or None
        self.metadata = dict(self.metadata or {})
        self.attachments = [
            a if isinstance(a, Attachment) else Attachment.from_dict(a) for a in (self.attachments or [])
        ]

    # Constructors -------------------------------------------------------
    @classmethod
    def user(cls, content: str, **kwargs: Any) -> Message:
        return cls(content=content, role="user", **kwargs)

    @classmethod
    def assistant(cls, content: str, **kwargs: Any) -> Message:
        return cls(content=content, role="assistant", **kwargs)

    @classmethod
    def system(cls, content: str, **kwargs: Any) -> Message:
        return cls(content=content, role="system", **kwargs)

    @classmethod
    def tool(cls, content: str, **kwargs: Any) -> Message:
        return cls(content=content, role="tool", **kwargs)

    # Serialization ------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "thread_id": self.thread_id,
            "run_id": self.run_id,
            "parent_id": self.parent_id,
            "role": self.role,
            "content": safe_utf8(self.content),
            "name": self.name,
            "attachments": [a.to_dict() for a in self.attachments],
            "created_at": self.created_at,
            "metadata": safe_json_value(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        """Build a Message from persisted data, tolerating missing fields."""
        if not isinstance(data, dict):
            raise ValueError("message record must be a JSON object")
        raw_content = data.get("content", "")
        if raw_content is None:
            content = ""
        elif isinstance(raw_content, str):
            content = raw_content
        else:
            content = json_dumps(raw_content, indent=2)
        attachments_raw = data.get("attachments") or []
        attachments: list[Attachment] = []
        if isinstance(attachments_raw, list):
            for item in attachments_raw:
                if isinstance(item, dict):
                    attachments.append(Attachment.from_dict(item))
                elif isinstance(item, str):
                    attachments.append(Attachment(id=item, name=item, original_name=item))
        return cls(
            id=str(data.get("id") or new_message_id()),
            thread_id=str(data.get("thread_id") or ""),
            run_id=data.get("run_id"),
            parent_id=data.get("parent_id"),
            role=str(data.get("role") or "user"),
            content=safe_utf8(content),
            name=data.get("name"),
            attachments=attachments,
            created_at=str(data.get("created_at") or iso_now()),
            metadata=dict(data.get("metadata") or {}),
        )

    def copy(self, **changes: Any) -> Message:
        data = self.to_dict()
        data.update(changes)
        return Message.from_dict(data)


# ---------------------------------------------------------------------------
# MessageHistory
# ---------------------------------------------------------------------------


def render_message_markdown(
    message: Message,
    *,
    include_metadata: bool = False,
    include_attachments: bool = True,
    include_ids: bool = False,
    max_content_chars: int | None = None,
) -> str:
    """Render one message as readable Markdown. User content is not escaped."""
    title = ROLE_TITLES.get(message.role, message.role.title() if message.role else "Message")
    if message.name:
        title = f"{title} ({message.name})"
    lines = [f"## {title}"]
    stamp = message.created_at or ""
    meta_bits: list[str] = []
    if stamp:
        meta_bits.append(stamp)
    if include_ids:
        meta_bits.append(f"id `{message.id}`")
        if message.run_id:
            meta_bits.append(f"run `{message.run_id}`")
        if message.parent_id:
            meta_bits.append(f"parent `{message.parent_id}`")
    if meta_bits:
        lines.append("")
        lines.append("*" + " · ".join(meta_bits) + "*")
    lines.append("")
    content = message.content
    if max_content_chars is not None:
        content = truncate_text(content, max_content_chars)
    lines.append(content if content != "" else "*(empty)*")
    if include_attachments and message.attachments:
        lines.append("")
        lines.append("**Attachments:**")
        for attachment in message.attachments:
            desc = attachment.original_name or attachment.name
            if attachment.mime_type:
                desc += f" ({attachment.mime_type})"
            if attachment.size_bytes:
                desc += f" · {attachment.size_bytes} bytes"
            location = attachment.path or attachment.name
            lines.append(f"- `{desc}` — `{location}`")
    if include_metadata and message.metadata:
        lines.append("")
        lines.append("**Metadata:**")
        lines.append("")
        lines.append("```json")
        lines.append(json_dumps(message.metadata, indent=2))
        lines.append("```")
    return "\n".join(lines)


def _message_sort_value(message: Message, sort_by: str) -> Any:
    if sort_by == "created_at":
        return timestamp_key(message.created_at)
    if sort_by == "id":
        return message.id
    if sort_by == "role":
        return message.role
    if sort_by == "content":
        return message.content
    return timestamp_key(message.created_at)


class MessageHistory:
    """Append-only JSONL message history with query, export, and recovery.

    Every line is one JSON-serialized :class:`Message`.  Reading never fails on
    malformed lines, invalid UTF-8, truncated records, or records missing
    optional fields: unreadable lines are skipped (and can be inspected via
    :meth:`malformed` or repaired via :meth:`recover`).  All text is written
    as safe UTF-8.  ``max_content_chars`` truncates each appended message;
    ``max_messages`` / ``max_bytes`` cap total history size (oldest entries are
    dropped first; the newest entry is always retained).
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        thread_id: str = "",
        max_content_chars: int | None = None,
        max_messages: int | None = None,
        max_bytes: int | None = None,
        max_line_bytes: int | None = None,
    ) -> None:
        self.path = Path(path)
        self.thread_id = safe_utf8(thread_id)
        self.max_content_chars = max_content_chars
        self.max_messages = max_messages
        self.max_bytes = max_bytes
        self.max_line_bytes = max_line_bytes

    # -- reading ----------------------------------------------------------
    def _iter_lines(self) -> list[tuple[int, str, str | None]]:
        return _read_jsonl_raw_lines(self.path)

    def read_raw(self, *, include_malformed: bool = False) -> list[dict[str, Any]]:
        """Return raw JSON objects; malformed lines are skipped unless requested.

        Even when *include_malformed* is true, only parseable JSON objects are
        returned; use :meth:`malformed` to inspect unreadable lines.
        """
        records: list[dict[str, Any]] = []
        for _n, text, _err in self._iter_lines():
            if not text.strip():
                continue
            try:
                parsed = json.loads(text)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                records.append(parsed)
        return records

    def _scan(self, strict: bool = False) -> tuple[list[Message], list[MalformedRecord]]:
        messages: list[Message] = []
        malformed: list[MalformedRecord] = []
        for number, text, decode_error in self._iter_lines():
            if not text.strip():
                if decode_error:
                    malformed.append(
                        MalformedRecord(line_number=number, error=decode_error, content_preview=_preview(text))
                    )
                # Blank lines are skipped silently (unless invalid UTF-8).
                continue
            try:
                parsed = json.loads(text)
            except ValueError as exc:
                err = f"invalid JSON: {exc}"
                if decode_error:
                    err = f"{decode_error}; {err}"
                malformed.append(
                    MalformedRecord(line_number=number, error=err, content_preview=_preview(text), raw=None)
                )
                if strict:
                    raise MalformedRecordError(f"{self.path}:{number}: {err}") from exc
                continue
            if decode_error:
                # JSON may still parse after U+FFFD replacement; accept it but
                # note the damaged byte sequences. Recovery would rewrite it.
                malformed.append(
                    MalformedRecord(line_number=number, error=decode_error, content_preview=_preview(text))
                )
            if not isinstance(parsed, dict):
                malformed.append(
                    MalformedRecord(
                        line_number=number,
                        error="record must be a JSON object",
                        content_preview=_preview(text),
                    )
                )
                if strict:
                    raise MalformedRecordError(f"{self.path}:{number}: not a JSON object")
                continue
            try:
                message = Message.from_dict(parsed)
            except (ValueError, TypeError, KeyError) as exc:
                malformed.append(
                    MalformedRecord(line_number=number, error=f"bad record: {exc}", content_preview=_preview(text))
                )
                if strict:
                    raise MalformedRecordError(f"{self.path}:{number}: {exc}") from exc
                continue
            messages.append(message)
        return messages, malformed

    def read(self, *, strict: bool = False, recover: bool = False) -> list[Message]:
        messages, _malformed = self._scan(strict=strict)
        if recover:
            self.recover()
            messages, _malformed = self._scan()
        return messages

    def messages(self, **kwargs: Any) -> list[Message]:
        return self.query(**kwargs)

    def malformed(self) -> list[MalformedRecord]:
        _messages, malformed = self._scan()
        return malformed

    def __iter__(self) -> Iterator[Message]:
        return iter(self.query())

    def __len__(self) -> int:
        return len(self.query())

    # -- appending ---------------------------------------------------------
    def append(
        self,
        content: str | Message,
        role: str = "user",
        *,
        id: str | None = None,
        thread_id: str | None = None,
        run_id: str | None = None,
        parent_id: str | None = None,
        name: str | None = None,
        attachments: list[Attachment] | list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
        created_at: str | None = None,
        max_content_chars: int | None = None,
    ) -> Message:
        """Append a message and return it. Content may itself be a Message."""
        if isinstance(content, Message):
            message = content
            if thread_id is not None:
                message.thread_id = thread_id
            if run_id is not None:
                message.run_id = run_id
            if parent_id is not None:
                message.parent_id = parent_id
        else:
            message = Message(
                content=safe_utf8(content),
                role=role,
                id=id or new_message_id(),
                thread_id=thread_id if thread_id is not None else self.thread_id,
                run_id=run_id,
                parent_id=parent_id,
                name=name,
                created_at=created_at or iso_now(),
                metadata=dict(metadata or {}),
                attachments=[
                    a if isinstance(a, Attachment) else Attachment.from_dict(a)
                    for a in (attachments or [])
                ],
            )
        if not message.thread_id and self.thread_id:
            message.thread_id = self.thread_id
        message.content = safe_utf8(message.content)
        limit = max_content_chars if max_content_chars is not None else self.max_content_chars
        if limit is not None:
            message.content = truncate_text(message.content, limit)

        line = json_dumps(message.to_dict()) + "\n"
        encoded = safe_utf8(line).encode("utf-8")
        if self.max_line_bytes is not None and len(encoded) - 1 > self.max_line_bytes:
            # Truncate content (never metadata) to fit per-line byte cap.
            overhead = len(encoded) - len(message.content.encode("utf-8")) - 1
            budget = max(0, self.max_line_bytes - overhead)
            message.content = truncate_utf8_bytes(message.content, budget, suffix="…[truncated]")
            encoded = (json_dumps(message.to_dict()) + "\n").encode("utf-8")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_leading_newline = False
        if self.path.exists() and self.path.stat().st_size > 0:
            try:
                with self.path.open("rb") as handle:
                    handle.seek(-1, os.SEEK_END)
                    needs_leading_newline = handle.read(1) != b"\n"
            except OSError:
                needs_leading_newline = False
        with self.path.open("ab") as handle:
            handle.write((b"\n" if needs_leading_newline else b"") + encoded)
            handle.flush()
            os.fsync(handle.fileno())

        if self.max_messages is not None or self.max_bytes is not None:
            self.truncate(max_messages=self.max_messages, max_bytes=self.max_bytes, backup=False)
        return message

    def append_user(self, content: str, **kwargs: Any) -> Message:
        return self.append(content, "user", **kwargs)

    def append_assistant(self, content: str, **kwargs: Any) -> Message:
        return self.append(content, "assistant", **kwargs)

    # -- querying ----------------------------------------------------------
    def query(
        self,
        *,
        role: str | None = None,
        roles: Sequence[str] | None = None,
        thread_id: str | None = None,
        run_id: str | None = None,
        parent_id: str | None = None,
        name: str | None = None,
        contains: str | None = None,
        text: str | None = None,
        query: str | None = None,
        case_sensitive: bool = False,
        since: str | datetime | None = None,
        until: str | datetime | None = None,
        created_after: str | datetime | None = None,
        created_before: str | datetime | None = None,
        has_attachments: bool | None = None,
        metadata: dict[str, Any] | None = None,
        predicate: Callable[[Message], bool] | None = None,
        limit: int | None = None,
        offset: int = 0,
        reverse: bool = False,
        sort_by: str | None = None,
    ) -> list[Message]:
        """Return messages matching the given filters, oldest first."""
        needle = contains if contains is not None else (text if text is not None else query)
        since_dt = parse_timestamp(since) or parse_timestamp(created_after)
        until_dt = parse_timestamp(until) or parse_timestamp(created_before)
        roles_lower = {r.lower() for r in roles} if roles else None
        role_lower = role.lower() if role else None

        def match(message: Message) -> bool:
            if role_lower and message.role.lower() != role_lower:
                return False
            if roles_lower and message.role.lower() not in roles_lower:
                return False
            if thread_id is not None and message.thread_id != thread_id:
                return False
            if run_id is not None and message.run_id != run_id:
                return False
            if parent_id is not None and message.parent_id != parent_id:
                return False
            if name is not None and (message.name or "") != name:
                return False
            if has_attachments is not None and bool(message.attachments) != has_attachments:
                return False
            if since_dt is not None:
                created = parse_timestamp(message.created_at)
                if created is None or created < since_dt:
                    return False
            if until_dt is not None:
                created = parse_timestamp(message.created_at)
                if created is None or created > until_dt:
                    return False
            if needle:
                haystack = message.content
                needle_cmp = needle
                if not case_sensitive:
                    haystack = haystack.casefold()
                    needle_cmp = needle.casefold()
                if needle_cmp not in haystack:
                    return False
            if metadata:
                for key, value in metadata.items():
                    if message.metadata.get(key) != value:
                        return False
            if predicate is not None and not predicate(message):
                return False
            return True

        all_messages, _malformed = self._scan()
        selected = [m for m in all_messages if match(m)]
        if sort_by:
            selected.sort(key=lambda m: _message_sort_value(m, sort_by))
        if reverse:
            selected.reverse()
        if offset:
            selected = selected[offset:]
        if limit is not None:
            selected = selected[: max(0, limit)]
        return selected

    def search(self, query: str, **kwargs: Any) -> list[Message]:
        return self.query(query=query, **kwargs)

    def export(
        self,
        destination: str | os.PathLike[str] | None = None,
        *,
        format: str = "markdown",
        **query_kwargs: Any,
    ) -> str:
        """Export matching messages; *format* is markdown|json|jsonl."""
        fmt = (format or "markdown").lower().lstrip(".")
        if fmt in {"md", "markdown"}:
            rendered = self.export_markdown(**query_kwargs)
        elif fmt == "json":
            rendered = self.export_json(**query_kwargs)
        elif fmt == "jsonl":
            rendered = self.export_jsonl(**query_kwargs)
        else:
            raise MessageHistoryError(f"unknown export format: {format!r}")
        if destination is not None:
            atomic_write_text(destination, rendered, encoding="utf-8")
        return rendered

    def export_markdown(
        self,
        *,
        title: str | None = None,
        include_metadata: bool = False,
        include_attachments: bool = True,
        include_ids: bool = False,
        max_content_chars: int | None = None,
        destination: str | os.PathLike[str] | None = None,
        **query_kwargs: Any,
    ) -> str:
        """Render matching messages as readable Markdown (user data unescaped)."""
        messages = self.query(**query_kwargs)
        heading = title or (f"Conversation {self.thread_id}" if self.thread_id else "Conversation")
        sections = [f"# {heading}", ""]
        if not messages:
            sections.append("*(no messages)*")
        for message in messages:
            sections.append(
                render_message_markdown(
                    message,
                    include_metadata=include_metadata,
                    include_attachments=include_attachments,
                    include_ids=include_ids,
                    max_content_chars=max_content_chars,
                )
            )
            sections.append("")
        rendered = "\n".join(sections).rstrip() + "\n"
        if destination is not None:
            atomic_write_text(destination, rendered, encoding="utf-8")
        return rendered

    def export_json(self, *, indent: int | None = 2, **query_kwargs: Any) -> str:
        messages = self.query(**query_kwargs)
        return json_dumps([m.to_dict() for m in messages], indent=indent) + "\n"

    def export_jsonl(self, **query_kwargs: Any) -> str:
        messages = self.query(**query_kwargs)
        if not messages:
            return ""
        return "\n".join(json_dumps(m.to_dict()) for m in messages) + "\n"

    # -- truncation ---------------------------------------------------------
    def truncate(
        self,
        *,
        max_messages: int | None = None,
        max_bytes: int | None = None,
        max_content_chars: int | None = None,
        backup: bool = True,
    ) -> RecoveryReport:
        """Rewrite history keeping the newest *max_messages* and *max_bytes*.

        Oldest records are dropped first; the newest record is always retained
        (its content may itself be truncated to fit ``max_bytes`` /
        ``max_content_chars``).  Malformed lines are dropped.  When *backup* is
        true and the file changes, a ``.truncate-<ts>.bak`` copy is saved.
        """
        if not self.path.exists():
            return RecoveryReport(path=str(self.path), kept=0, dropped=0)
        original_bytes = self.path.read_bytes()
        messages, malformed = self._scan()
        original_count = len(messages)
        if max_content_chars is not None:
            for message in messages:
                message.content = truncate_text(message.content, max_content_chars)
        if max_messages is not None:
            if max_messages <= 0:
                messages = []
            else:
                messages = messages[-max_messages:]

        def rendered_lines(items: list[Message]) -> list[str]:
            return [json_dumps(m.to_dict()) + "\n" for m in items]

        if max_bytes is not None and messages:
            lines = rendered_lines(messages)
            total = sum(len(line.encode("utf-8")) for line in lines)
            while len(messages) > 1 and total > max_bytes:
                removed = lines.pop(0)
                messages.pop(0)
                total -= len(removed.encode("utf-8"))
            if messages and total > max_bytes:
                # Try truncating the remaining (newest) message's content.
                newest = messages[-1]
                original_content = newest.content
                # Binary-search the largest content that fits.
                line = rendered_lines([newest])[0]
                excess = len(line.encode("utf-8")) - max_bytes
                if excess > 0:
                    current_len = len(original_content.encode("utf-8"))
                    target_len = max(0, current_len - excess - 32)
                    newest.content = truncate_utf8_bytes(original_content, target_len, suffix="…[truncated]")
                    lines = rendered_lines(messages)
                    total = sum(len(part.encode("utf-8")) for part in lines)
                    while len(messages) > 1 and total > max_bytes:
                        removed = lines.pop(0)
                        messages.pop(0)
                        total -= len(removed.encode("utf-8"))
                        lines = rendered_lines(messages)
                        total = sum(len(part.encode("utf-8")) for part in lines)
            lines = rendered_lines(messages)
        else:
            lines = rendered_lines(messages)

        new_bytes = "".join(lines).encode("utf-8")
        backup_path = None
        if new_bytes != original_bytes:
            if backup and original_bytes:
                stamp = utc_now().strftime("%Y%m%dT%H%M%S%fZ")
                backup_file = self.path.with_name(self.path.name + f".truncate-{stamp}.bak")
                backup_file.write_bytes(original_bytes)
                backup_path = str(backup_file)
            atomic_write_bytes(self.path, new_bytes)
        dropped = original_count - len(messages) + len(malformed)
        return RecoveryReport(
            path=str(self.path),
            kept=len(messages),
            dropped=max(0, dropped),
            malformed=malformed,
            backup_path=backup_path,
        )

    # -- recovery -----------------------------------------------------------
    def recover(self, *, backup: bool = True) -> RecoveryReport:
        """Rewrite the file keeping only readable, valid records.

        Unreadable lines, invalid UTF-8, truncated final records, and malformed
        JSON are removed.  Valid records are normalized (re-serialized as safe
        UTF-8 JSON).  Original bytes are preserved in ``<name>.malformed-<ts>.bak``
        when *backup* is true.  Returns a :class:`RecoveryReport`.
        """
        if not self.path.exists():
            return RecoveryReport(path=str(self.path), kept=0, dropped=0)
        original_bytes = self.path.read_bytes()
        messages, malformed = self._scan()
        backup_path = None
        if backup and (malformed or not original_bytes.endswith(b"\n") or original_bytes != b""):
            # Only write backup if rewriting changes something.
            new_preview = ("\n".join(json_dumps(m.to_dict()) for m in messages)).encode("utf-8")
            _ = new_preview
        rendered = "".join(json_dumps(m.to_dict()) + "\n" for m in messages)
        if rendered.encode("utf-8") != original_bytes:
            if backup and original_bytes:
                stamp = utc_now().strftime("%Y%m%dT%H%M%S%fZ")
                backup_file = self.path.with_name(self.path.name + f".malformed-{stamp}.bak")
                backup_file.write_bytes(original_bytes)
                backup_path = str(backup_file)
            atomic_write_bytes(self.path, rendered.encode("utf-8"))
        return RecoveryReport(
            path=str(self.path),
            kept=len(messages),
            dropped=len(malformed),
            malformed=malformed,
            backup_path=backup_path,
        )

    recover_malformed = recover
    repair = recover

    def clear(self, *, backup: bool = False) -> None:
        if self.path.exists():
            if backup:
                stamp = utc_now().strftime("%Y%m%dT%H%M%S%fZ")
                shutil.copyfile(self.path, self.path.with_name(self.path.name + f".clear-{stamp}.bak"))
            atomic_write_bytes(self.path, b"")


# ---------------------------------------------------------------------------
# Rollout events + trace
# ---------------------------------------------------------------------------


@dataclass
class RolloutEvent:
    """One append-only event in a session rollout log."""

    type: str
    payload: Any = field(default_factory=dict)
    thread_id: str = ""
    run_id: str | None = None
    parent_id: str | None = None
    id: str = field(default_factory=lambda: new_id("evt"))
    timestamp: str = field(default_factory=iso_now)
    seq: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.type = safe_utf8(self.type or "event").strip() or "event"
        self.payload = safe_json_value(self.payload if self.payload is not None else {})
        self.thread_id = safe_utf8(self.thread_id)
        self.run_id = self.run_id or None
        self.parent_id = self.parent_id or None
        self.id = safe_utf8(self.id) or new_id("evt")
        self.timestamp = safe_utf8(self.timestamp) or iso_now()
        try:
            self.seq = int(self.seq or 0)
        except (TypeError, ValueError):
            self.seq = 0
        self.metadata = dict(self.metadata or {})

    @property
    def event_type(self) -> str:
        return self.type

    @property
    def kind(self) -> str:
        return self.type

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "timestamp": self.timestamp,
            "thread_id": self.thread_id,
            "run_id": self.run_id,
            "parent_id": self.parent_id,
            "seq": self.seq,
            "payload": safe_json_value(self.payload),
            "metadata": safe_json_value(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RolloutEvent:
        if not isinstance(data, dict):
            raise ValueError("rollout event must be a JSON object")
        event_type = str(data.get("type") or data.get("event_type") or data.get("kind") or "event")
        return cls(
            id=str(data.get("id") or new_id("evt")),
            type=event_type,
            timestamp=str(data.get("timestamp") or data.get("ts") or iso_now()),
            thread_id=str(data.get("thread_id") or ""),
            run_id=data.get("run_id"),
            parent_id=data.get("parent_id"),
            seq=int(data.get("seq") or data.get("ordinal") or 0),
            payload=data.get("payload") if "payload" in data else data.get("item", data.get("data", {})),
            metadata=dict(data.get("metadata") or {}),
        )

    def to_json(self) -> str:
        return json_dumps(self.to_dict())

    @classmethod
    def from_json(cls, line: str) -> RolloutEvent:
        return cls.from_dict(json.loads(line))


def _payload_matches(payload: Any, match: dict[str, Any]) -> bool:
    if not isinstance(payload, dict):
        return False
    return all(payload.get(key) == value for key, value in match.items())


def _event_matches(
    event: RolloutEvent,
    *,
    event_type: str | None = None,
    type: str | None = None,  # noqa: A002 - mirrors common filter naming
    kind: str | None = None,
    types: Iterable[str] | None = None,
    run_id: str | None = None,
    thread_id: str | None = None,
    parent_id: str | None = None,
    since: str | datetime | None = None,
    until: str | datetime | None = None,
    match: dict[str, Any] | None = None,
    contains: str | None = None,
    predicate: Callable[[RolloutEvent], bool] | None = None,
) -> bool:
    wanted_type = event_type or type or kind
    if wanted_type is not None and event.type != wanted_type:
        return False
    if types is not None and event.type not in set(types):
        return False
    if run_id is not None and event.run_id != run_id:
        return False
    if thread_id is not None and event.thread_id != thread_id:
        return False
    if parent_id is not None and event.parent_id != parent_id:
        return False
    since_dt = parse_timestamp(since)
    if since_dt is not None:
        event_dt = parse_timestamp(event.timestamp)
        if event_dt is None or event_dt < since_dt:
            return False
    until_dt = parse_timestamp(until)
    if until_dt is not None:
        event_dt = parse_timestamp(event.timestamp)
        if event_dt is None or event_dt > until_dt:
            return False
    if match and not _payload_matches(event.payload, match):
        return False
    if contains:
        rendered = event.type + "\n" + json_dumps(event.payload)
        if contains.casefold() not in rendered.casefold():
            return False
    if predicate is not None and not predicate(event):
        return False
    return True


def _event_order(event: RolloutEvent) -> tuple[int, float, str]:
    return (event.seq or 0, timestamp_key(event.timestamp), event.id)


@dataclass
class RolloutTrace:
    """An in-memory replay of a rollout event log."""

    events: list[RolloutEvent] = field(default_factory=list)
    thread_id: str | None = None
    malformed: list[MalformedRecord] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.events = [
            e if isinstance(e, RolloutEvent) else RolloutEvent.from_dict(e) for e in self.events
        ]

    # -- construction -------------------------------------------------------
    @classmethod
    def from_events(cls, events: Iterable[RolloutEvent], **kwargs: Any) -> RolloutTrace:
        return cls(events=list(events), **kwargs)

    @classmethod
    def from_jsonl(
        cls,
        path: str | os.PathLike[str],
        *,
        recover: bool = False,
        strict: bool = False,
        thread_id: str | None = None,
    ) -> RolloutTrace:
        trace = cls(thread_id=thread_id)
        events, malformed = _scan_rollout(Path(path), strict=strict)
        trace.events = events
        trace.malformed = malformed
        if recover:
            recorder = RolloutRecorder(Path(path), thread_id=thread_id or "")
            report = recorder.recover()
            trace.events, _ = _scan_rollout(Path(path))
            trace.malformed = []
            trace.metadata["recovery"] = report.to_dict()
        return trace

    @classmethod
    def load(cls, path: str | os.PathLike[str], **kwargs: Any) -> RolloutTrace:
        return cls.from_jsonl(path, **kwargs)

    # -- replay + filtering --------------------------------------------------
    def replay(self, **filters: Any) -> list[RolloutEvent]:
        """Return events in stable recorded order, optionally filtered."""
        events = sorted(self.events, key=_event_order)
        return [e for e in events if _event_matches(e, **filters)]

    def filter(self, **filters: Any) -> RolloutTrace:
        """Return a new trace containing only matching events."""
        return RolloutTrace(
            events=self.replay(**filters),
            thread_id=self.thread_id,
            metadata=dict(self.metadata),
        )

    def filtered(self, **filters: Any) -> list[RolloutEvent]:
        return self.replay(**filters)

    def event_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for event in self.events:
            counts[event.type] = counts.get(event.type, 0) + 1
        return dict(sorted(counts.items()))

    def summary(self) -> dict[str, Any]:
        ordered = self.replay()
        return {
            "event_count": len(ordered),
            "event_counts": self.event_counts(),
            "malformed_count": len(self.malformed),
            "first_timestamp": ordered[0].timestamp if ordered else None,
            "last_timestamp": ordered[-1].timestamp if ordered else None,
            "thread_id": self.thread_id,
            "run_ids": sorted({e.run_id for e in ordered if e.run_id}),
            "event_types": sorted(self.event_counts()),
        }

    # -- exports --------------------------------------------------------------
    def to_jsonl(self, **filters: Any) -> str:
        events = self.replay(**filters)
        if not events:
            return ""
        return "\n".join(e.to_json() for e in events) + "\n"

    def export_jsonl(
        self,
        destination: str | os.PathLike[str] | None = None,
        **filters: Any,
    ) -> str:
        rendered = self.to_jsonl(**filters)
        if destination is not None:
            atomic_write_text(destination, rendered, encoding="utf-8")
        return rendered

    def export_json(self, *, indent: int | None = 2, **filters: Any) -> str:
        return json_dumps([e.to_dict() for e in self.replay(**filters)], indent=indent) + "\n"

    def export_markdown(self, *, title: str | None = None, **filters: Any) -> str:
        return render_rollout_markdown(self.replay(**filters), title=title or "Rollout trace", malformed=self.malformed)

    def diagnostic_export(
        self,
        destination: str | os.PathLike[str] | None = None,
        *,
        format: str = "markdown",
    ) -> str:
        return _render_diagnostic(self, destination=destination, format=format)


def _scan_rollout(path: Path, *, strict: bool = False) -> tuple[list[RolloutEvent], list[MalformedRecord]]:
    events: list[RolloutEvent] = []
    malformed: list[MalformedRecord] = []
    for number, text, decode_error in _read_jsonl_raw_lines(path):
        if not text.strip():
            if decode_error:
                malformed.append(MalformedRecord(line_number=number, error=decode_error, content_preview=_preview(text)))
            continue
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            err = f"invalid JSON: {exc}"
            if decode_error:
                err = f"{decode_error}; {err}"
            malformed.append(MalformedRecord(line_number=number, error=err, content_preview=_preview(text)))
            if strict:
                raise MalformedRecordError(f"{path}:{number}: {err}") from exc
            continue
        if decode_error:
            malformed.append(MalformedRecord(line_number=number, error=decode_error, content_preview=_preview(text)))
        if not isinstance(parsed, dict):
            malformed.append(
                MalformedRecord(line_number=number, error="record must be a JSON object", content_preview=_preview(text))
            )
            if strict:
                raise MalformedRecordError(f"{path}:{number}: not a JSON object")
            continue
        try:
            event = RolloutEvent.from_dict(parsed)
        except (ValueError, TypeError, KeyError) as exc:
            malformed.append(
                MalformedRecord(line_number=number, error=f"bad record: {exc}", content_preview=_preview(text))
            )
            if strict:
                raise MalformedRecordError(f"{path}:{number}: {exc}") from exc
            continue
        events.append(event)
    return events, malformed


def render_rollout_markdown(
    events: Sequence[RolloutEvent],
    *,
    title: str = "Rollout",
    malformed: Sequence[MalformedRecord] | None = None,
    include_payloads: bool = True,
) -> str:
    lines = [f"# {title}", ""]
    if not events:
        lines.append("*(no events)*")
    for event in events:
        lines.append(f"## {event.type} · seq {event.seq}")
        lines.append("")
        bits = [event.timestamp]
        if event.thread_id:
            bits.append(f"thread `{event.thread_id}`")
        if event.run_id:
            bits.append(f"run `{event.run_id}`")
        if event.parent_id:
            bits.append(f"parent `{event.parent_id}`")
        lines.append("*" + " · ".join(b for b in bits if b) + "*")
        lines.append("")
        if include_payloads:
            if isinstance(event.payload, str):
                lines.append(event.payload)
            elif event.payload in ({}, [], None, ""):
                lines.append("*(empty payload)*")
            else:
                lines.append("```json")
                lines.append(json_dumps(event.payload, indent=2))
                lines.append("```")
        if event.metadata:
            lines.append("")
            lines.append("**Metadata:** `" + json_dumps(event.metadata) + "`")
        lines.append("")
    if malformed:
        lines.append("## Malformed records")
        lines.append("")
        for record in malformed:
            lines.append(f"- line {record.line_number}: {record.error}; preview: `{_preview(record.content_preview)}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _render_diagnostic(
    trace: RolloutTrace,
    *,
    destination: str | os.PathLike[str] | None = None,
    format: str = "markdown",
    source_path: str | None = None,
    recovered: list[MalformedRecord] | None = None,
) -> str:
    fmt = (format or "markdown").lower()
    summary = trace.summary()
    diagnostic = {
        **summary,
        "source_path": source_path,
        "malformed": [m.to_dict() for m in trace.malformed],
        "recovered": [m.to_dict() for m in (recovered or [])],
        "events": [e.to_dict() for e in trace.replay()],
    }
    if fmt == "json":
        rendered = json_dumps(diagnostic, indent=2) + "\n"
    elif fmt in {"jsonl"}:
        rendered = trace.to_jsonl()
    elif fmt in {"md", "markdown"}:
        lines = [
            "# Rollout diagnostic export",
            "",
            f"- Source: `{source_path or '(memory)'}`",
            f"- Thread: `{trace.thread_id or '(unknown)'}`",
            f"- Events: {summary['event_count']}",
            f"- Malformed records: {len(trace.malformed)}",
            f"- First timestamp: {summary['first_timestamp'] or '(none)'}",
            f"- Last timestamp: {summary['last_timestamp'] or '(none)'}",
            "",
            "## Event counts",
            "",
            "| Type | Count |",
            "| --- | ---: |",
        ]
        for event_type, count in summary["event_counts"].items():
            lines.append(f"| {event_type} | {count} |")
        if not summary["event_counts"]:
            lines.append("| *(none)* | 0 |")
        if trace.malformed:
            lines.extend(["", "## Malformed records", ""])
            for record in trace.malformed:
                lines.append(f"- line {record.line_number}: {record.error}; `{_preview(record.content_preview)}`")
        lines.extend(["", render_rollout_markdown(trace.replay(), title="Events", malformed=[]).rstrip(), ""])
        rendered = "\n".join(lines).rstrip() + "\n"
    else:
        raise RolloutError(f"unknown diagnostic format: {format!r}")
    if destination is not None:
        atomic_write_text(destination, rendered, encoding="utf-8")
    return rendered


class RolloutRecorder:
    """Append-only JSONL rollout event recorder with replay + diagnostics.

    ``path`` is the event-log file (or a session directory, in which case
    ``rollout.jsonl`` inside it is used).  Sequence numbers are monotonic per
    log; timestamps are UTC ISO-8601.  Reading replays in recorded order.
    Malformed lines are skipped; :meth:`recover` rewrites the log without them
    (keeping a backup); :meth:`malformed` inspects what was skipped.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        thread_id: str = "",
        run_id: str | None = None,
        parent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        p = Path(path)
        if p.exists() and p.is_dir():
            p = p / "rollout.jsonl"
        elif not p.suffix and not p.exists() and p.name != "rollout.jsonl":
            # A session directory that does not exist yet.
            if p.suffix != ".jsonl" and p.suffix != ".json":
                p = p / "rollout.jsonl"
        self.path = p
        self.thread_id = safe_utf8(thread_id)
        self.run_id = run_id
        self.parent_id = parent_id
        self.metadata = dict(metadata or {})
        self._seq = self._scan_max_seq()

    @classmethod
    def for_session(cls, session_dir: str | os.PathLike[str], **kwargs: Any) -> RolloutRecorder:
        return cls(Path(session_dir) / "rollout.jsonl", **kwargs)

    # -- append -------------------------------------------------------------
    def _scan_max_seq(self) -> int:
        events, _malformed = _scan_rollout(self.path)
        return max((e.seq for e in events), default=0)

    @property
    def seq(self) -> int:
        return self._seq

    def append(
        self,
        event_or_type: str | RolloutEvent | None = None,
        payload: Any = None,
        *,
        type: str | None = None,  # noqa: A002 - parity with event field
        event_type: str | None = None,
        thread_id: str | None = None,
        run_id: str | None = None,
        parent_id: str | None = None,
        id: str | None = None,
        timestamp: str | None = None,
        seq: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RolloutEvent:
        """Append one event and return it. *payload* may be any JSON value."""
        if isinstance(event_or_type, RolloutEvent):
            event = event_or_type
            if thread_id is not None:
                event.thread_id = thread_id
            if run_id is not None:
                event.run_id = run_id
            if parent_id is not None:
                event.parent_id = parent_id
        else:
            chosen_type = event_or_type or type or event_type or "event"
            event = RolloutEvent(
                type=safe_utf8(chosen_type),
                payload={} if payload is None else payload,
                id=id or new_id("evt"),
                timestamp=timestamp or iso_now(),
                thread_id=thread_id if thread_id is not None else self.thread_id,
                run_id=run_id if run_id is not None else self.run_id,
                parent_id=parent_id if parent_id is not None else self.parent_id,
                metadata=dict(metadata or {}),
            )
        if not event.thread_id and self.thread_id:
            event.thread_id = self.thread_id
        if event.run_id is None:
            event.run_id = self.run_id
        if event.parent_id is None:
            event.parent_id = self.parent_id
        if event.thread_id == "" and self.thread_id:
            event.thread_id = self.thread_id
        if seq is not None:
            event.seq = seq
        elif event.seq <= 0:
            event.seq = self._seq + 1
        self._seq = max(self._seq, event.seq)

        encoded = (event.to_json() + "\n").encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_leading_newline = False
        if self.path.exists() and self.path.stat().st_size > 0:
            try:
                with self.path.open("rb") as handle:
                    handle.seek(-1, os.SEEK_END)
                    needs_leading_newline = handle.read(1) != b"\n"
            except OSError:
                needs_leading_newline = False
        with self.path.open("ab") as handle:
            handle.write((b"\n" if needs_leading_newline else b"") + encoded)
            handle.flush()
            os.fsync(handle.fileno())
        return event

    record = append
    log = append
    append_event = append

    def append_many(self, events: Iterable[RolloutEvent | tuple[str, Any]]) -> list[RolloutEvent]:
        recorded = []
        for item in events:
            if isinstance(item, RolloutEvent):
                recorded.append(self.append(item))
            else:
                event_type, payload = item
                recorded.append(self.append(event_type, payload))
        return recorded

    # -- replay + filtering --------------------------------------------------
    def read_events(self, *, recover: bool = False, strict: bool = False) -> list[RolloutEvent]:
        events, _malformed = _scan_rollout(self.path, strict=strict)
        if recover:
            self.recover()
            events, _malformed = _scan_rollout(self.path)
        return sorted(events, key=_event_order)

    def malformed(self) -> list[MalformedRecord]:
        _events, malformed = _scan_rollout(self.path)
        return malformed

    def replay(self, **filters: Any) -> list[RolloutEvent]:
        """Replay recorded events in order, optionally filtered.

        Filters: ``event_type``/``type``/``kind``, ``types``, ``run_id``,
        ``thread_id``, ``parent_id``, ``since``, ``until``, ``match`` (payload
        subset), ``contains``, ``predicate``, plus ``offset``/``limit`` and
        ``reverse``.  Malformed records are skipped.
        """
        offset = int(filters.pop("offset", 0) or 0)
        limit = filters.pop("limit", None)
        reverse = bool(filters.pop("reverse", False))
        events = [e for e in self.read_events() if _event_matches(e, **filters)]
        if reverse:
            events.reverse()
        if offset:
            events = events[offset:]
        if limit is not None:
            events = events[: max(0, int(limit))]
        return events

    def filter(self, **filters: Any) -> list[RolloutEvent]:
        return self.replay(**filters)

    def query(self, **filters: Any) -> list[RolloutEvent]:
        return self.replay(**filters)

    def trace(self, **filters: Any) -> RolloutTrace:
        return RolloutTrace(events=self.replay(**filters), thread_id=self.thread_id or None, malformed=self.malformed())

    # -- diagnostics + recovery ----------------------------------------------
    def diagnostic_export(
        self,
        destination: str | os.PathLike[str] | None = None,
        *,
        format: str = "markdown",
    ) -> str:
        """Export a readable diagnostic report (markdown or JSON)."""
        events, malformed = _scan_rollout(self.path)
        trace = RolloutTrace(
            events=sorted(events, key=_event_order),
            thread_id=self.thread_id or None,
            malformed=malformed,
        )
        return _render_diagnostic(trace, destination=destination, format=format, source_path=str(self.path))

    def recover(self, *, backup: bool = True) -> RecoveryReport:
        """Rewrite the log keeping only valid events; backup original bytes."""
        if not self.path.exists():
            return RecoveryReport(path=str(self.path), kept=0, dropped=0)
        original_bytes = self.path.read_bytes()
        events, malformed = _scan_rollout(self.path)
        ordered = sorted(events, key=_event_order)
        rendered = "".join(e.to_json() + "\n" for e in ordered)
        backup_path = None
        if rendered.encode("utf-8") != original_bytes:
            if backup and original_bytes:
                stamp = utc_now().strftime("%Y%m%dT%H%M%S%fZ")
                backup_file = self.path.with_name(self.path.name + f".malformed-{stamp}.bak")
                backup_file.write_bytes(original_bytes)
                backup_path = str(backup_file)
            atomic_write_bytes(self.path, rendered.encode("utf-8"))
            self._seq = max((e.seq for e in ordered), default=0)
        return RecoveryReport(
            path=str(self.path),
            kept=len(ordered),
            dropped=len(malformed),
            malformed=malformed,
            backup_path=backup_path,
        )

    recover_malformed = recover
    repair = recover


# ---------------------------------------------------------------------------
# Context checkpoints + session snapshots
# ---------------------------------------------------------------------------


def _message_copy(message: Message) -> Message:
    return Message.from_dict(message.to_dict())


def _as_message(value: Message | dict[str, Any]) -> Message:
    if isinstance(value, Message):
        return _message_copy(value)
    return Message.from_dict(value)


def extractive_summary(messages: Sequence[Message], *, max_items: int = 12, max_chars_per_item: int = 240) -> str:
    """Build a readable extractive summary without a model.

    Preserves user requests, decisions, file paths, and unresolved work when
    possible; every kept fragment quotes actual user data (nothing invented).
    """
    if not messages:
        return "No earlier conversation."
    keywords = (
        "decid", "require", "must", "should", "todo", "unresolved", "fix", "test",
        "file", "path", "error", "fail", "change", "implement", "preserve", ".py", ".md",
    )
    candidates: list[tuple[int, str]] = []
    for message in messages:
        content = message.content.strip()
        if not content:
            continue
        first_line = content.splitlines()[0].strip() if content.splitlines() else content
        snippet = truncate_text(first_line, max_chars_per_item, suffix="…")
        score = sum(1 for keyword in keywords if keyword in content.casefold())
        if message.role == "user":
            score += 3
        elif message.role == "assistant":
            score += 1
        candidates.append((score, f"- **{message.role}:** {snippet}"))
    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen = [text for _score, text in candidates[:max_items]]
    if not chosen:
        return "Earlier conversation contained no readable text."
    return "\n".join(chosen)


@dataclass
class ContextCheckpoint:
    """A compactable checkpoint of conversation context.

    ``messages`` is a readable snapshot of the messages seen at checkpoint
    time; ``summary`` summarizes what was removed.  ``compacted_messages`` is
    the resulting shorter context: leading system/developer messages are kept,
    the oldest middle messages are replaced by a clearly-marked summary
    message, and the newest ``keep_recent`` messages are retained verbatim.
    No user message content is altered inside the retained/recent messages;
    nothing readable is silently discarded from ``messages`` itself.
    """

    id: str = field(default_factory=new_checkpoint_id)
    thread_id: str = ""
    run_id: str | None = None
    parent_id: str | None = None
    created_at: str = field(default_factory=iso_now)
    summary: str = ""
    messages: list[Message] = field(default_factory=list)
    compacted_messages: list[Message] = field(default_factory=list)
    keep_recent: int = 5
    original_count: int = 0
    removed_count: int = 0
    summary_source: str = "extractive"  # or "manual" / "model" / "none"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.summary = safe_utf8(self.summary)
        self.messages = [_as_message(m) for m in (self.messages or [])]
        self.compacted_messages = [_as_message(m) for m in (self.compacted_messages or [])]
        self.original_count = self.original_count or len(self.messages)
        if not self.removed_count:
            self.removed_count = max(0, self.original_count - len(self.compacted_messages))

    # -- construction -------------------------------------------------------
    @classmethod
    def create(
        cls,
        messages: Iterable[Message | dict[str, Any]],
        *,
        summary: str | None = None,
        keep_recent: int = 5,
        thread_id: str = "",
        run_id: str | None = None,
        parent_id: str | None = None,
        checkpoint_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> ContextCheckpoint:
        original = [_as_message(m) for m in messages]
        checkpoint = cls(
            id=checkpoint_id or new_checkpoint_id(),
            thread_id=thread_id or (original[0].thread_id if original else ""),
            run_id=run_id or (original[-1].run_id if original else None),
            parent_id=parent_id,
            created_at=created_at or iso_now(),
            summary="",  # filled below
            messages=original,
            keep_recent=max(0, int(keep_recent)),
            summary_source="manual" if summary is not None else "extractive",
            metadata=dict(metadata or {}),
            original_count=len(original),
        )
        checkpoint.compact(summary=summary)
        return checkpoint

    # -- compaction ----------------------------------------------------------
    def compact(self, *, summary: str | None = None, keep_recent: int | None = None) -> list[Message]:
        """Build (and store) the compacted message list; return it.

        *summary* overrides the checkpoint summary; *keep_recent* overrides how
        many trailing messages are kept verbatim.
        """
        if keep_recent is not None:
            self.keep_recent = max(0, int(keep_recent))
        original = [_as_message(m) for m in (self.messages or [])]
        if summary is not None:
            self.summary = safe_utf8(summary)
            self.summary_source = "manual"
        elif not self.summary:
            self.summary = extractive_summary(original, max_items=12)
            self.summary_source = "extractive"

        # Leading system/developer instructions are always preserved.
        lead_count = 0
        for message in original:
            if message.role in {"system", "developer"}:
                lead_count += 1
            else:
                break
        leading = original[:lead_count]
        rest = original[lead_count:]

        keep = min(self.keep_recent, len(rest))
        recent = rest[len(rest) - keep :] if keep else []
        middle = rest[: len(rest) - keep] if keep else rest

        if middle:
            summary_message = Message(
                role="system",
                name="context_checkpoint",
                thread_id=original[0].thread_id if original else self.thread_id,
                run_id=original[-1].run_id if original else self.run_id,
                content=(
                    "Conversation checkpoint summary so far "
                    f"(checkpoint `{self.id}`; {len(middle)} earlier message(s) condensed):\n\n"
                    + self.summary
                ),
                metadata={"checkpoint_id": self.id, "kind": "context_checkpoint"},
            )
            compacted = [*leading, summary_message, *recent]
        else:
            compacted = [*leading, *recent]
        self.compacted_messages = compacted
        self.original_count = len(original)
        self.removed_count = max(0, len(original) - len(compacted))
        return [_message_copy(m) for m in compacted]

    def to_compacted_messages(self) -> list[Message]:
        if not self.compacted_messages:
            self.compact()
        return [_message_copy(m) for m in self.compacted_messages]

    # -- markdown --------------------------------------------------------------
    def export_markdown(
        self,
        destination: str | os.PathLike[str] | None = None,
        *,
        include_original: bool = True,
        include_compacted: bool = True,
        include_metadata: bool = False,
    ) -> str:
        """Render the checkpoint as readable Markdown."""
        lines = [
            "# Context Checkpoint",
            "",
            f"- Checkpoint ID: `{self.id}`",
            f"- Thread ID: `{self.thread_id}`" if self.thread_id else "- Thread ID: *(none)*",
            f"- Run ID: `{self.run_id}`" if self.run_id else "- Run ID: *(none)*",
            f"- Created: {self.created_at}",
            f"- Original messages: {self.original_count or len(self.messages)}",
            f"- Keep recent: {self.keep_recent}",
            f"- Removed messages: {self.removed_count}",
            f"- Summary source: {self.summary_source}",
            "",
            "## Summary",
            "",
            self.summary or "*(no summary)*",
            "",
        ]
        if self.metadata:
            lines.extend(["## Checkpoint metadata", "", "```json", json_dumps(self.metadata, indent=2), "```", ""])
        if include_original:
            lines.append("## Original conversation")
            lines.append("")
            if self.messages:
                for message in self.messages:
                    lines.append(render_message_markdown(message, include_metadata=include_metadata))
                    lines.append("")
            else:
                lines.extend(["*(no messages)*", ""])
        if include_compacted:
            lines.append("## Compacted context")
            lines.append("")
            compacted = self.to_compacted_messages()
            if compacted:
                for message in compacted:
                    lines.append(render_message_markdown(message, include_metadata=include_metadata))
                    lines.append("")
            else:
                lines.extend(["*(no messages)*", ""])
        rendered = "\n".join(lines).rstrip() + "\n"
        if destination is not None:
            atomic_write_text(destination, rendered, encoding="utf-8")
        return rendered

    render_markdown = export_markdown

    # -- persistence ------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "id": self.id,
            "thread_id": self.thread_id,
            "run_id": self.run_id,
            "parent_id": self.parent_id,
            "created_at": self.created_at,
            "summary": safe_utf8(self.summary),
            "messages": [m.to_dict() for m in self.messages],
            "compacted_messages": [m.to_dict() for m in self.compacted_messages],
            "keep_recent": self.keep_recent,
            "original_count": self.original_count,
            "removed_count": self.removed_count,
            "summary_source": self.summary_source,
            "metadata": safe_json_value(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContextCheckpoint:
        return cls(
            id=str(data.get("id") or new_checkpoint_id()),
            thread_id=str(data.get("thread_id") or ""),
            run_id=data.get("run_id"),
            parent_id=data.get("parent_id"),
            created_at=str(data.get("created_at") or iso_now()),
            summary=safe_utf8(data.get("summary") or ""),
            messages=[_as_message(m) for m in data.get("messages") or []],
            compacted_messages=[_as_message(m) for m in data.get("compacted_messages") or []],
            keep_recent=int(data.get("keep_recent") or 0),
            original_count=int(data.get("original_count") or 0),
            removed_count=int(data.get("removed_count") or 0),
            summary_source=str(data.get("summary_source") or "extractive"),
            metadata=dict(data.get("metadata") or {}),
        )

    def save(self, destination: str | os.PathLike[str]) -> Path:
        target = Path(destination)
        atomic_write_json(target, self.to_dict())
        return target


@dataclass
class SessionSnapshot:
    """Full readable snapshot of a session at a point in time."""

    thread: Thread
    messages: list[Message] = field(default_factory=list)
    checkpoints: list[ContextCheckpoint] = field(default_factory=list)
    events: list[RolloutEvent] = field(default_factory=list)
    state: SessionState | None = None
    attachments: list[Attachment] = field(default_factory=list)
    captured_at: str = field(default_factory=iso_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.messages = [_as_message(m) for m in self.messages]
        self.checkpoints = [
            c if isinstance(c, ContextCheckpoint) else ContextCheckpoint.from_dict(c)
            for c in self.checkpoints
        ]
        self.events = [e if isinstance(e, RolloutEvent) else RolloutEvent.from_dict(e) for e in self.events]
        self.attachments = [a if isinstance(a, Attachment) else Attachment.from_dict(a) for a in self.attachments]

    @property
    def thread_id(self) -> str:
        return self.thread.id

    @property
    def title(self) -> str:
        return self.thread.title

    @classmethod
    def capture(
        cls,
        source: ThreadStore | str | os.PathLike[str],
        thread_id: str | None = None,
        **kwargs: Any,
    ) -> SessionSnapshot:
        """Capture from a ThreadStore + id or a session directory."""
        if isinstance(source, ThreadStore):
            if thread_id is None:
                raise ValueError("thread_id required when capturing from a ThreadStore")
            return source.snapshot(thread_id, **kwargs)
        return cls.from_session_dir(source, **kwargs)

    @classmethod
    def from_session_dir(cls, session_dir: str | os.PathLike[str], **kwargs: Any) -> SessionSnapshot:
        directory = Path(session_dir)
        thread_raw = (directory / "thread.json").read_bytes().decode("utf-8", errors="replace")
        thread_data = json.loads(thread_raw)
        thread = Thread.from_dict(thread_data)
        history = MessageHistory(directory / "messages.jsonl", thread_id=thread.id)
        recorder = RolloutRecorder(directory / "rollout.jsonl", thread_id=thread.id)
        checkpoints = _load_checkpoints_from_dir(directory / "checkpoints")
        attachments = AttachmentStore(directory).list()
        state = None
        state_path = directory / "state.json"
        if state_path.exists():
            try:
                state = SessionState.from_dict(json.loads(state_path.read_text(encoding="utf-8", errors="replace")))
            except (ValueError, TypeError):
                state = None
        if state is None:
            state = SessionState.new(thread)
        return cls(
            thread=thread,
            messages=history.query(),
            checkpoints=checkpoints,
            events=recorder.replay(),
            state=state,
            attachments=attachments,
            **kwargs,
        )

    # -- compaction -----------------------------------------------------------
    def compact(
        self,
        *,
        summary: str | None = None,
        keep_recent: int = 5,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ContextCheckpoint:
        """Create a ContextCheckpoint for this snapshot's messages."""
        return ContextCheckpoint.create(
            self.messages,
            summary=summary,
            keep_recent=keep_recent,
            thread_id=self.thread.id,
            run_id=run_id or self.thread.run_id,
            parent_id=self.thread.parent_id,
            metadata=metadata,
        )

    def compacted_messages(self, **kwargs: Any) -> list[Message]:
        return self.compact(**kwargs).to_compacted_messages()

    # -- markdown + json --------------------------------------------------------
    def export_markdown(
        self,
        destination: str | os.PathLike[str] | None = None,
        *,
        include_messages: bool = True,
        include_checkpoints: bool = True,
        include_events: bool = True,
        include_attachments: bool = True,
        include_metadata: bool = True,
        max_content_chars: int | None = None,
    ) -> str:
        """Render the whole session as readable Markdown; user data stays raw."""
        thread = self.thread
        lines: list[str] = []
        lines.append(f"# {thread.title or 'Untitled session'}")
        lines.append("")
        lines.append(f"- Thread ID: `{thread.id}`")
        lines.append(f"- Run ID: `{thread.run_id}`" if thread.run_id else "- Run ID: *(none)*")
        lines.append(f"- Parent ID: `{thread.parent_id}`" if thread.parent_id else "- Parent ID: *(none)*")
        if thread.forked_from_id:
            lines.append(f"- Forked from: `{thread.forked_from_id}`")
        lines.append(f"- CWD: `{thread.cwd}`" if thread.cwd else "- CWD: *(none)*")
        lines.append(f"- Model: `{thread.model}`" if thread.model else "- Model: *(none)*")
        lines.append(f"- Created: {thread.created_at}")
        lines.append(f"- Updated: {thread.updated_at}")
        if thread.archived:
            lines.append("- Archived: yes" + (f" ({thread.archived_at})" if thread.archived_at else ""))
        lines.append(f"- Captured: {self.captured_at}")
        lines.append(f"- Messages: {len(self.messages)}")
        lines.append(f"- Checkpoints: {len(self.checkpoints)}")
        lines.append(f"- Rollout events: {len(self.events)}")
        lines.append(f"- Attachments: {len(self.attachments)}")
        lines.append("")
        if include_metadata and (thread.metadata or self.metadata):
            lines.append("## Metadata")
            lines.append("")
            lines.append("```json")
            lines.append(json_dumps({"thread": thread.metadata, "snapshot": self.metadata}, indent=2))
            lines.append("```")
            lines.append("")
        if include_attachments and self.attachments:
            lines.append("## Attachments")
            lines.append("")
            for attachment in self.attachments:
                desc = attachment.original_name or attachment.name
                extra = []
                if attachment.mime_type:
                    extra.append(attachment.mime_type)
                extra.append(f"{attachment.size_bytes} bytes")
                location = attachment.path or attachment.name
                lines.append(f"- `{desc}` ({'; '.join(extra)}) — `{location}`")
            lines.append("")
        if include_checkpoints and self.checkpoints:
            lines.append("## Context checkpoints")
            lines.append("")
            for checkpoint in self.checkpoints:
                lines.append(f"### Checkpoint `{checkpoint.id}` — {checkpoint.created_at}")
                lines.append("")
                lines.append(checkpoint.summary or "*(no summary)*")
                lines.append("")
        if include_messages:
            lines.append("## Conversation")
            lines.append("")
            if self.messages:
                for message in self.messages:
                    lines.append(
                        render_message_markdown(
                            message,
                            include_metadata=include_metadata,
                            include_attachments=include_attachments,
                            max_content_chars=max_content_chars,
                        )
                    )
                    lines.append("")
            else:
                lines.extend(["*(no messages)*", ""])
        if include_events and self.events:
            lines.append("## Rollout events")
            lines.append("")
            body = render_rollout_markdown(self.events, title="Events").splitlines()
            # Re-heading: render_rollout_markdown starts with "# Events"; drop it.
            if body and body[0].startswith("# "):
                body = body[1:]
                if body and body[0] == "":
                    body = body[1:]
            lines.extend(body)
            lines.append("")
        rendered = "\n".join(lines).rstrip() + "\n"
        if destination is not None:
            atomic_write_text(destination, rendered, encoding="utf-8")
        return rendered

    render_markdown = export_markdown

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "captured_at": self.captured_at,
            "thread": self.thread.to_dict(),
            "messages": [m.to_dict() for m in self.messages],
            "checkpoints": [c.to_dict() for c in self.checkpoints],
            "events": [e.to_dict() for e in self.events],
            "state": self.state.to_dict() if self.state else None,
            "attachments": [a.to_dict() for a in self.attachments],
            "metadata": safe_json_value(self.metadata),
        }

    def export_json(self, destination: str | os.PathLike[str] | None = None, *, indent: int | None = 2) -> str:
        rendered = json_dumps(self.to_dict(), indent=indent) + "\n"
        if destination is not None:
            atomic_write_text(destination, rendered, encoding="utf-8")
        return rendered

    def save(self, destination: str | os.PathLike[str], *, format: str = "markdown") -> Path:
        target = Path(destination)
        if format.lower() in {"json"}:
            self.export_json(target)
            return target
        if format.lower() in {"md", "markdown"}:
            self.export_markdown(target)
            return target
        raise SessionError(f"unknown snapshot format: {format!r}")


def _load_checkpoints_from_dir(directory: Path) -> list[ContextCheckpoint]:
    if not directory.exists():
        return []
    checkpoints: list[ContextCheckpoint] = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            checkpoints.append(ContextCheckpoint.from_dict(data))
        except (ValueError, TypeError, KeyError, OSError):
            continue
    checkpoints.sort(key=lambda c: (timestamp_key(c.created_at), c.id))
    return checkpoints


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


@dataclass
class SessionState:
    """Runtime + persisted state for one session."""

    thread_id: str
    run_id: str = field(default_factory=new_run_id)
    parent_id: str | None = None
    status: str = "idle"  # idle|running|completed|failed|archived
    created_at: str = field(default_factory=iso_now)
    updated_at: str = field(default_factory=iso_now)
    model: str = ""
    cwd: str = ""
    turn_count: int = 0
    step_count: int = 0
    message_count: int = 0
    checkpoint_count: int = 0
    last_error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.metadata = dict(self.metadata or {})

    @classmethod
    def new(
        cls,
        thread: Thread | str,
        *,
        run_id: str | None = None,
        parent_id: str | None = None,
        model: str | None = None,
        cwd: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SessionState:
        if isinstance(thread, Thread):
            return cls(
                thread_id=thread.id,
                run_id=run_id or thread.run_id or new_run_id(),
                parent_id=parent_id if parent_id is not None else thread.parent_id,
                model=model if model is not None else thread.model,
                cwd=cwd if cwd is not None else thread.cwd,
                metadata=dict(metadata or thread.metadata.get("session_state", {}) or {}),
            )
        return cls(thread_id=thread, run_id=run_id or new_run_id(), parent_id=parent_id, metadata=dict(metadata or {}))

    def touch(self) -> None:
        self.updated_at = iso_now()

    def start_run(self, run_id: str | None = None) -> str:
        self.run_id = run_id or new_run_id()
        self.status = "running"
        self.last_error = None
        self.touch()
        return self.run_id

    def finish(self, *, error: str | None = None) -> None:
        self.status = "failed" if error else "completed"
        self.last_error = error
        self.touch()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "thread_id": self.thread_id,
            "run_id": self.run_id,
            "parent_id": self.parent_id,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "model": self.model,
            "cwd": self.cwd,
            "turn_count": self.turn_count,
            "step_count": self.step_count,
            "message_count": self.message_count,
            "checkpoint_count": self.checkpoint_count,
            "last_error": self.last_error,
            "metadata": safe_json_value(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionState:
        if not isinstance(data, dict):
            raise ValueError("session state must be a JSON object")
        return cls(
            thread_id=str(data.get("thread_id") or ""),
            run_id=str(data.get("run_id") or new_run_id()),
            parent_id=data.get("parent_id"),
            status=str(data.get("status") or "idle"),
            created_at=str(data.get("created_at") or iso_now()),
            updated_at=str(data.get("updated_at") or iso_now()),
            model=str(data.get("model") or ""),
            cwd=str(data.get("cwd") or ""),
            turn_count=int(data.get("turn_count") or 0),
            step_count=int(data.get("step_count") or 0),
            message_count=int(data.get("message_count") or 0),
            checkpoint_count=int(data.get("checkpoint_count") or 0),
            last_error=data.get("last_error"),
            metadata=dict(data.get("metadata") or {}),
        )


# ---------------------------------------------------------------------------
# Thread
# ---------------------------------------------------------------------------


@dataclass
class Thread:
    """Persistent session/thread metadata."""

    id: str = field(default_factory=new_thread_id)
    title: str = ""
    cwd: str = ""
    created_at: str = field(default_factory=iso_now)
    updated_at: str = field(default_factory=iso_now)
    model: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    parent_id: str | None = None
    run_id: str = field(default_factory=new_run_id)
    forked_from_id: str | None = None
    archived: bool = False
    archived_at: str | None = None
    schema_version: int = _SCHEMA_VERSION

    def __post_init__(self) -> None:
        self.id = validate_id(safe_utf8(self.id) or new_thread_id(), "thread id")
        self.title = safe_utf8(self.title)
        self.cwd = safe_utf8(self.cwd)
        self.created_at = safe_utf8(self.created_at) or iso_now()
        self.updated_at = safe_utf8(self.updated_at) or self.created_at
        self.model = safe_utf8(self.model)
        self.metadata = dict(self.metadata or {})
        self.parent_id = self.parent_id or None
        self.run_id = safe_utf8(self.run_id) or new_run_id()
        self.forked_from_id = self.forked_from_id or None

    # Aliases matching Open Interpreter naming ---------------------------
    @property
    def thread_id(self) -> str:
        return self.id

    @property
    def name(self) -> str:
        return self.title

    @name.setter
    def name(self, value: str) -> None:
        self.title = safe_utf8(value)

    @property
    def parent_thread_id(self) -> str | None:
        return self.parent_id

    @property
    def session_id(self) -> str:
        return self.id

    def touch(self, when: str | None = None) -> None:
        self.updated_at = when or iso_now()

    def set_title(self, title: str, *, touch: bool = True) -> None:
        self.title = safe_utf8(title)
        if touch:
            self.touch()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "thread_id": self.id,
            "title": safe_utf8(self.title),
            "name": safe_utf8(self.title),
            "cwd": safe_utf8(self.cwd),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "model": safe_utf8(self.model),
            "metadata": safe_json_value(self.metadata),
            "parent_id": self.parent_id,
            "parent_thread_id": self.parent_id,
            "run_id": self.run_id,
            "forked_from_id": self.forked_from_id,
            "archived": self.archived,
            "archived_at": self.archived_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Thread:
        if not isinstance(data, dict):
            raise ValueError("thread record must be a JSON object")
        return cls(
            id=str(data.get("id") or data.get("thread_id") or new_thread_id()),
            title=safe_utf8(data.get("title") or data.get("name") or ""),
            cwd=safe_utf8(data.get("cwd") or ""),
            created_at=str(data.get("created_at") or iso_now()),
            updated_at=str(data.get("updated_at") or data.get("created_at") or iso_now()),
            model=safe_utf8(data.get("model") or ""),
            metadata=dict(data.get("metadata") or {}),
            parent_id=data.get("parent_id") or data.get("parent_thread_id"),
            run_id=str(data.get("run_id") or new_run_id()),
            forked_from_id=data.get("forked_from_id"),
            archived=bool(data.get("archived", False)),
            archived_at=data.get("archived_at"),
            schema_version=int(data.get("schema_version") or _SCHEMA_VERSION),
        )


def derive_title(messages: Sequence[Message], *, max_chars: int = 80, fallback: str = "Untitled session") -> str:
    """Derive a readable title from the first user message."""
    for message in messages:
        if message.role != "user":
            continue
        content = message.content.strip()
        if not content:
            continue
        first_line = content.splitlines()[0].strip()
        if first_line:
            return truncate_text(first_line, max_chars, suffix="…")
    return fallback


# ---------------------------------------------------------------------------
# ThreadStore
# ---------------------------------------------------------------------------

SESSIONS_DIRNAME = "sessions"
ARCHIVED_DIRNAME = "archived_sessions"
THREAD_FILE = "thread.json"
STATE_FILE = "state.json"
MESSAGES_FILE = "messages.jsonl"
ROLLOUT_FILE = "rollout.jsonl"
CHECKPOINTS_DIRNAME = "checkpoints"


@dataclass
class SessionSearchResult:
    thread: Thread
    snippet: str = ""
    score: int = 0
    source: str = "title"  # title|messages|metadata|id
    match: str = ""

    @property
    def title(self) -> str:
        return self.thread.title


def default_root() -> Path:
    """Default session root: ``$PYTER_HOME`` or ``~/.pyter`` (no writes)."""
    explicit = os.environ.get("PYTER_SESSIONS_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()
    home = os.environ.get("PYTER_HOME")
    if home:
        return Path(home).expanduser().resolve()
    return (Path("~").expanduser() / ".pyter").resolve()


class ThreadStore:
    """JSON + JSONL persistent thread store on the local filesystem."""

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = Path(root).expanduser().resolve() if root is not None else default_root()
        # NOTE: nothing is created here; writes create directories on demand.

    # -- constructors -----------------------------------------------------
    @classmethod
    def local(cls, cwd: str | os.PathLike[str] | None = None, *, name: str = ".pyter") -> ThreadStore:
        """Store under ``<cwd>/.pyter`` (or custom *name*)."""
        base = Path(cwd).expanduser().resolve() if cwd else Path.cwd().resolve()
        return cls(base / name)

    @classmethod
    def in_directory(cls, directory: str | os.PathLike[str]) -> ThreadStore:
        return cls(directory)

    # -- layout ------------------------------------------------------------
    @property
    def sessions_root(self) -> Path:
        return self.root / SESSIONS_DIRNAME

    @property
    def archived_root(self) -> Path:
        return self.root / ARCHIVED_DIRNAME

    @property
    def history_path(self) -> Path:
        return self.root / "history.jsonl"

    def session_dir(self, thread_id: str, *, archived: bool = False, find: bool = False) -> Path:
        validate_id(thread_id, "thread id")
        if find:
            found = self.find_session_dir(thread_id)
            if found is not None:
                return found
        base = self.archived_root if archived else self.sessions_root
        return base / thread_id

    def find_session_dir(self, thread_id: str, *, include_archived: bool = True) -> Path | None:
        validate_id(thread_id, "thread id")
        active = self.sessions_root / thread_id
        if active.is_dir() and (active / THREAD_FILE).exists():
            return active
        if include_archived:
            archived = self.archived_root / thread_id
            if archived.is_dir() and (archived / THREAD_FILE).exists():
                return archived
        # Tolerate a session dir missing thread.json? No - require metadata.
        return None

    def session_dirs(self, *, include_archived: bool = True) -> list[Path]:
        dirs: list[Path] = []
        for base in (self.sessions_root, self.archived_root if include_archived else None):
            if base is None or not base.exists():
                continue
            for child in base.iterdir():
                if child.is_dir() and not child.is_symlink() and (child / THREAD_FILE).exists():
                    dirs.append(child)
        return dirs

    def exists(self, thread_id: str, *, include_archived: bool = True) -> bool:
        return self.find_session_dir(thread_id, include_archived=include_archived) is not None

    # -- create / save / load -----------------------------------------------
    def create(
        self,
        *,
        id: str | None = None,
        thread_id: str | None = None,
        title: str = "",
        cwd: str | os.PathLike[str] | None = None,
        model: str = "",
        metadata: dict[str, Any] | None = None,
        parent_id: str | None = None,
        run_id: str | None = None,
        forked_from_id: str | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
        archived: bool = False,
    ) -> Thread:
        """Create + persist a new thread. Never touches anything outside root."""
        tid = id or thread_id or new_thread_id()
        validate_id(tid, "thread id")
        if self.exists(tid):
            raise ThreadStoreError(f"thread already exists: {tid}")
        if parent_id:
            validate_id(parent_id, "parent id")
        if forked_from_id:
            validate_id(forked_from_id, "forked_from id")
        now = iso_now()
        thread = Thread(
            id=tid,
            title=safe_utf8(title),
            cwd=str(Path(cwd).expanduser().resolve()) if cwd else os.getcwd(),
            created_at=created_at or now,
            updated_at=updated_at or created_at or now,
            model=safe_utf8(model),
            metadata=dict(metadata or {}),
            parent_id=parent_id,
            run_id=run_id or new_run_id(),
            forked_from_id=forked_from_id,
            archived=archived,
        )
        self.save(thread, touch=False)
        self._init_session_files(thread)
        self._record(thread, "session.created", {"title": thread.title, "cwd": thread.cwd, "model": thread.model})
        return thread

    def _init_session_files(self, thread: Thread) -> None:
        session_dir = self._session_dir_for_thread(thread)
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / CHECKPOINTS_DIRNAME).mkdir(exist_ok=True)
        (session_dir / AttachmentStore.ATTACHMENTS_DIRNAME).mkdir(exist_ok=True)
        messages = session_dir / MESSAGES_FILE
        if not messages.exists():
            atomic_write_bytes(messages, b"")
        rollout = session_dir / ROLLOUT_FILE
        if not rollout.exists():
            atomic_write_bytes(rollout, b"")
        state_path = session_dir / STATE_FILE
        if not state_path.exists():
            atomic_write_json(state_path, SessionState.new(thread).to_dict())

    def _session_dir_for_thread(self, thread: Thread) -> Path:
        archived = bool(thread.archived)
        return self.session_dir(thread.id, archived=archived)

    def save(self, thread: Thread, *, touch: bool = True, create_ok: bool = True) -> Thread:
        """Persist *thread* atomically. Returns the saved thread."""
        if not isinstance(thread, Thread):
            raise ThreadStoreError("save() expects a Thread")
        validate_id(thread.id, "thread id")
        if touch:
            thread.touch()
        existing = self.find_session_dir(thread.id)
        if existing is not None:
            directory = existing
        else:
            if not create_ok:
                raise ThreadStoreError(f"thread not found: {thread.id}")
            directory = self._session_dir_for_thread(thread)
        directory.mkdir(parents=True, exist_ok=True)
        # If archived flag changed, keep on-disk location in sync.
        desired = self._session_dir_for_thread(thread)
        if existing is not None and directory != desired:
            # Move between active/archived if caller toggled flag + save.
            desired.parent.mkdir(parents=True, exist_ok=True)
            if desired.exists():
                raise ThreadStoreError(f"destination exists: {desired}")
            shutil.move(str(directory), str(desired))
            directory = desired
        atomic_write_json(directory / THREAD_FILE, thread.to_dict())
        return thread

    def load(self, thread_id: str, *, include_archived: bool = True, strict: bool = True) -> Thread:
        directory = self.find_session_dir(thread_id, include_archived=include_archived)
        if directory is None:
            raise ThreadStoreError(f"thread not found: {thread_id}")
        path = directory / THREAD_FILE
        try:
            raw = path.read_bytes().decode("utf-8", errors="replace")
            data = json.loads(raw)
        except (OSError, ValueError) as exc:
            raise ThreadStoreError(f"malformed thread record {path}: {exc}") from exc
        try:
            thread = Thread.from_dict(data)
        except (ValueError, TypeError, KeyError) as exc:
            raise ThreadStoreError(f"malformed thread record {path}: {exc}") from exc
        if thread.id != thread_id:
            # Trust the on-disk id only when it matches; directory name wins
            # for safety, but id must remain stable.
            thread.id = validate_id(thread_id, "thread id")
        return thread

    get = load
    load_thread = load

    def archive(self, thread_id: str) -> Thread:
        """Move a session to ``archived_sessions`` and mark it archived."""
        validate_id(thread_id, "thread id")
        source = self.find_session_dir(thread_id, include_archived=True)
        if source is None:
            raise ThreadStoreError(f"thread not found: {thread_id}")
        if source.parent == self.archived_root:
            return self._load_from_dir(source)
        thread = self._load_from_dir(source)
        # record event into rollout before moving
        try:
            recorder = RolloutRecorder(source / ROLLOUT_FILE, thread_id=thread_id, run_id=thread.run_id)
            recorder.append("session.archived", {"title": thread.title}, run_id=thread.run_id)
        except Exception:
            pass
        dest = self.archived_root / thread_id
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise ThreadStoreError(f"archived session already exists: {dest}")
        shutil.move(str(source), str(dest))
        thread.archived = True
        thread.archived_at = iso_now()
        thread.touch()
        atomic_write_json(dest / THREAD_FILE, thread.to_dict())
        return thread

    archive_thread = archive

    def unarchive(self, thread_id: str) -> Thread:
        """Restore an archived session to the active sessions directory."""
        validate_id(thread_id, "thread id")
        source = self.find_session_dir(thread_id, include_archived=True)
        if source is None:
            raise ThreadStoreError(f"thread not found: {thread_id}")
        if source.parent == self.sessions_root:
            return self._load_from_dir(source)
        thread = self._load_from_dir(source)
        dest = self.sessions_root / thread_id
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise ThreadStoreError(f"session already exists: {dest}")
        shutil.move(str(source), str(dest))
        thread.archived = False
        thread.archived_at = None
        thread.touch()
        atomic_write_json(dest / THREAD_FILE, thread.to_dict())
        try:
            recorder = RolloutRecorder(dest / ROLLOUT_FILE, thread_id=thread_id, run_id=thread.run_id)
            recorder.append("session.unarchived", {}, run_id=thread.run_id)
        except Exception:
            pass
        return thread

    unarchive_thread = unarchive

    def delete(self, thread_id: str, *, include_archived: bool = True) -> bool:
        """Remove a session directory. Refuses anything outside session roots."""
        directory = self.find_session_dir(thread_id, include_archived=include_archived)
        if directory is None:
            return False
        roots = [self.sessions_root.resolve(), self.archived_root.resolve()]
        resolved = directory.resolve()
        if not any(_is_relative_to(resolved, root) for root in roots):
            raise ThreadStoreError(f"refusing to delete outside session roots: {directory}")
        if directory.is_symlink():
            raise ThreadStoreError("refusing to delete symlink")
        shutil.rmtree(directory)
        return True

    remove = delete
    delete_thread = delete

    # -- listing + search -----------------------------------------------------
    def list(
        self,
        *,
        include_archived: bool = False,
        query: str | None = None,
        search_messages: bool = False,
        archived: bool | None = None,
        limit: int | None = None,
        offset: int = 0,
        sort_by: str = "updated_at",
        reverse: bool = True,
        recover_malformed: bool = True,
    ) -> list[Thread]:
        """List threads, newest first. Malformed session records are skipped."""
        if archived is not None:
            include_archived = archived
        threads: list[Thread] = []
        for directory in self.session_dirs(include_archived=include_archived):
            if not directory.resolve().is_relative_to(self.root.resolve()):
                continue
            try:
                thread = self._load_from_dir(directory)
            except (SessionError, ValueError, TypeError, KeyError, OSError, json.JSONDecodeError):
                if recover_malformed:
                    continue
                raise
            if not include_archived and thread.archived:
                continue
            if query and not _thread_matches(thread, query, directory, search_messages=search_messages):
                continue
            threads.append(thread)
        reverse_actual = reverse
        if sort_by == "title":
            threads.sort(key=lambda t: (t.title.casefold(), t.id))
        elif sort_by == "created_at":
            threads.sort(key=lambda t: (timestamp_key(t.created_at), t.id))
        elif sort_by == "updated_at":
            threads.sort(key=lambda t: (timestamp_key(t.updated_at), t.id))
        elif sort_by == "id":
            threads.sort(key=lambda t: t.id)
        elif sort_by == "cwd":
            threads.sort(key=lambda t: t.cwd)
        else:
            threads.sort(key=lambda t: (timestamp_key(t.updated_at), t.id))
        if reverse_actual:
            threads.reverse()
        if offset:
            threads = threads[offset:]
        if limit is not None:
            threads = threads[: max(0, limit)]
        return threads

    def list_threads(self, **kwargs: Any) -> list[Thread]:
        return self.list(**kwargs)

    def list_archived(self, **kwargs: Any) -> list[Thread]:
        return self.list(include_archived=True, archived=True, **kwargs)

    def titles(self, **kwargs: Any) -> list[str]:
        return [t.title for t in self.list(**kwargs)]

    def _load_from_dir(self, directory: Path) -> Thread:
        data = json.loads((directory / THREAD_FILE).read_bytes().decode("utf-8", errors="replace"))
        return Thread.from_dict(data)

    def search(
        self,
        query: str,
        *,
        include_archived: bool = False,
        limit: int | None = None,
        offset: int = 0,
        search_messages: bool = True,
        title_only: bool = False,
    ) -> list[SessionSearchResult]:
        """Case-insensitive search over title, id, cwd, metadata, + messages."""
        needle = safe_utf8(query).casefold().strip()
        if not needle:
            return []
        results: list[SessionSearchResult] = []
        for directory in self.session_dirs(include_archived=include_archived):
            try:
                thread = self._load_from_dir(directory)
            except (SessionError, ValueError, TypeError, KeyError, OSError, json.JSONDecodeError):
                continue
            if not include_archived and thread.archived:
                continue
            haystacks: list[tuple[str, str, int]] = [
                (thread.title, "title", 5),
                (thread.id, "id", 4),
                (thread.cwd, "cwd", 1),
                (thread.model, "model", 1),
                (json_dumps(thread.metadata), "metadata", 1),
            ]
            snippet = ""
            source = "title"
            score = 0
            for text, label, weight in haystacks:
                if needle in safe_utf8(text).casefold():
                    score += weight
                    source = label
                    snippet = _snippet(text, query)
                    break
            if not score and search_messages and not title_only:
                history = MessageHistory(directory / MESSAGES_FILE, thread_id=thread.id)
                for message in history.query():
                    if needle in message.content.casefold():
                        score += 2
                        source = "messages"
                        snippet = _snippet(message.content, query)
                        break
            if score:
                results.append(SessionSearchResult(thread=thread, snippet=snippet, score=score, source=source, match=query))
        results.sort(key=lambda r: (-r.score, -timestamp_key(r.thread.updated_at), r.thread.id))
        if offset:
            results = results[offset:]
        if limit is not None:
            results = results[: max(0, limit)]
        return results

    find = search

    # -- titles ---------------------------------------------------------------
    def set_title(self, thread_id: str, title: str, *, touch: bool = True) -> Thread:
        thread = self.load(thread_id)
        thread.title = safe_utf8(title)
        if touch:
            thread.touch()
        self.save(thread, touch=False)
        return thread

    rename = set_title
    update_title = set_title

    def title(self, thread_id: str) -> str:
        return self.load(thread_id).title

    def get_title(self, thread_id: str) -> str:
        return self.title(thread_id)

    def set_metadata(self, thread_id: str, metadata: dict[str, Any], *, merge: bool = True) -> Thread:
        thread = self.load(thread_id)
        if merge:
            thread.metadata.update(metadata)
        else:
            thread.metadata = dict(metadata)
        self.save(thread)
        return thread

    def set_model(self, thread_id: str, model: str) -> Thread:
        thread = self.load(thread_id)
        thread.model = safe_utf8(model)
        self.save(thread)
        return thread

    # -- messages ---------------------------------------------------------------
    def messages(self, thread_id: str, **query_kwargs: Any) -> list[Message]:
        directory = self._require_session_dir(thread_id)
        return MessageHistory(directory / MESSAGES_FILE, thread_id=thread_id).query(**query_kwargs)

    def append_message(
        self,
        thread_id: str,
        content: str | Message,
        role: str = "user",
        **kwargs: Any,
    ) -> Message:
        directory = self._require_session_dir(thread_id)
        history = MessageHistory(directory / MESSAGES_FILE, thread_id=thread_id)
        message = history.append(content, role, thread_id=thread_id, **kwargs)
        # Update session bookkeeping.
        thread = self.load(thread_id)
        if not thread.title:
            thread.title = derive_title(history.query(limit=50))
            if thread.title == "Untitled session":
                thread.title = ""
        self.save(thread, touch=True)
        self._sync_state_counts(thread_id)
        return message

    def message_history(self, thread_id: str) -> MessageHistory:
        directory = self._require_session_dir(thread_id)
        return MessageHistory(directory / MESSAGES_FILE, thread_id=thread_id)

    def _require_session_dir(self, thread_id: str) -> Path:
        directory = self.find_session_dir(thread_id)
        if directory is None:
            raise ThreadStoreError(f"thread not found: {thread_id}")
        return directory

    def _sync_state_counts(self, thread_id: str) -> None:
        try:
            state = self.load_state(thread_id)
        except SessionError:
            return
        directory = self._require_session_dir(thread_id)
        messages = MessageHistory(directory / MESSAGES_FILE, thread_id=thread_id).query()
        checkpoints = _load_checkpoints_from_dir(directory / CHECKPOINTS_DIRNAME)
        state.message_count = len(messages)
        state.checkpoint_count = len(checkpoints)
        state.touch()
        self.save_state(thread_id, state, touch_thread=False)

    # -- state ---------------------------------------------------------------
    def load_state(self, thread_id: str) -> SessionState:
        directory = self._require_session_dir(thread_id)
        path = directory / STATE_FILE
        if not path.exists():
            thread = self.load(thread_id)
            return SessionState.new(thread)
        try:
            return SessionState.from_dict(json.loads(path.read_bytes().decode("utf-8", errors="replace")))
        except (ValueError, TypeError, KeyError) as exc:
            raise ThreadStoreError(f"malformed session state {path}: {exc}") from exc

    def save_state(self, thread_id: str, state: SessionState, *, touch_thread: bool = True) -> SessionState:
        directory = self._require_session_dir(thread_id)
        state.thread_id = thread_id
        state.touch()
        atomic_write_json(directory / STATE_FILE, state.to_dict())
        if touch_thread:
            thread = self.load(thread_id)
            thread.touch()
            self.save(thread, touch=False)
        return state

    # -- checkpoints -------------------------------------------------------------
    def save_checkpoint(self, thread_id: str, checkpoint: ContextCheckpoint, *, checkpoint_id: str | None = None) -> ContextCheckpoint:
        directory = self._require_session_dir(thread_id)
        if checkpoint_id:
            checkpoint.id = validate_id(checkpoint_id, "checkpoint id")
        validate_id(checkpoint.id, "checkpoint id")
        checkpoint.thread_id = checkpoint.thread_id or thread_id
        checkpoint.run_id = checkpoint.run_id or self.load(thread_id).run_id
        checkpoints_dir = directory / CHECKPOINTS_DIRNAME
        checkpoints_dir.mkdir(exist_ok=True)
        atomic_write_json(checkpoints_dir / f"{checkpoint.id}.json", checkpoint.to_dict())
        thread = self.load(thread_id)
        thread.touch()
        self.save(thread, touch=False)
        self._sync_state_counts(thread_id)
        return checkpoint

    add_checkpoint = save_checkpoint

    def checkpoint(
        self,
        thread_id: str,
        *,
        summary: str | None = None,
        keep_recent: int = 5,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        checkpoint_id: str | None = None,
    ) -> ContextCheckpoint:
        """Create + persist a ContextCheckpoint from current history."""
        directory = self._require_session_dir(thread_id)
        thread = self.load(thread_id)
        history = MessageHistory(directory / MESSAGES_FILE, thread_id=thread_id)
        checkpoint = ContextCheckpoint.create(
            history.query(),
            summary=summary,
            keep_recent=keep_recent,
            thread_id=thread_id,
            run_id=run_id or thread.run_id,
            metadata=metadata,
            checkpoint_id=checkpoint_id,
        )
        self.save_checkpoint(thread_id, checkpoint)
        self._record(thread, "context.checkpoint", {"checkpoint_id": checkpoint.id, "keep_recent": checkpoint.keep_recent})
        return checkpoint

    compact = checkpoint

    def list_checkpoints(self, thread_id: str) -> list[ContextCheckpoint]:
        directory = self._require_session_dir(thread_id)
        return _load_checkpoints_from_dir(directory / CHECKPOINTS_DIRNAME)

    def load_checkpoint(self, thread_id: str, checkpoint_id: str) -> ContextCheckpoint:
        validate_id(checkpoint_id, "checkpoint id")
        directory = self._require_session_dir(thread_id)
        path = directory / CHECKPOINTS_DIRNAME / f"{checkpoint_id}.json"
        if not path.exists():
            raise ThreadStoreError(f"checkpoint not found: {checkpoint_id}")
        return ContextCheckpoint.from_dict(json.loads(path.read_bytes().decode("utf-8", errors="replace")))

    def delete_checkpoint(self, thread_id: str, checkpoint_id: str) -> bool:
        validate_id(checkpoint_id, "checkpoint id")
        directory = self._require_session_dir(thread_id)
        path = directory / CHECKPOINTS_DIRNAME / f"{checkpoint_id}.json"
        if not path.exists():
            return False
        path.unlink()
        self._sync_state_counts(thread_id)
        return True

    # -- rollout ---------------------------------------------------------------
    def rollout(self, thread_id: str, **kwargs: Any) -> RolloutRecorder:
        directory = self._require_session_dir(thread_id)
        kwargs.setdefault("thread_id", thread_id)
        return RolloutRecorder(directory / ROLLOUT_FILE, **kwargs)

    def _record(self, thread: Thread, event_type: str, payload: Any = None, **kwargs: Any) -> RolloutEvent:
        recorder = self.rollout(thread.id, run_id=thread.run_id)
        return recorder.append(event_type, payload or {}, **kwargs)

    def record_event(
        self,
        thread_id: str,
        event_type: str,
        payload: Any = None,
        **kwargs: Any,
    ) -> RolloutEvent:
        thread = self.load(thread_id)
        kwargs.setdefault("run_id", thread.run_id)
        return self.rollout(thread_id).append(event_type, payload or {}, **kwargs)

    # -- attachments -------------------------------------------------------------
    def attachments(
        self,
        thread_id: str,
        *,
        max_size_bytes: int = DEFAULT_MAX_ATTACHMENT_BYTES,
        allowed_extensions: Iterable[str] | None = None,
        allowed_mime_types: Iterable[str] | None = None,
    ) -> AttachmentStore:
        directory = self._require_session_dir(thread_id)
        return AttachmentStore(
            directory,
            max_size_bytes=max_size_bytes,
            allowed_extensions=allowed_extensions,
            allowed_mime_types=allowed_mime_types,
        )

    def add_attachment(
        self,
        thread_id: str,
        source: str | os.PathLike[str],
        **kwargs: Any,
    ) -> Attachment:
        store_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in {"max_size_bytes", "allowed_extensions", "allowed_mime_types"}}
        store = self.attachments(thread_id, **store_kwargs)
        attachment = store.copy(source, **kwargs)
        thread = self.load(thread_id)
        thread.touch()
        self.save(thread, touch=False)
        return attachment

    def list_attachments(self, thread_id: str) -> list[Attachment]:
        return self.attachments(thread_id).list()

    def read_attachment(self, thread_id: str, name_or_id: str | Attachment) -> bytes:
        return self.attachments(thread_id).read(name_or_id)

    def delete_attachment(self, thread_id: str, name_or_id: str | Attachment) -> bool:
        return self.attachments(thread_id).delete(name_or_id)

    # -- snapshots ---------------------------------------------------------------
    def snapshot(self, thread_id: str, *, include_archived: bool = True, **kwargs: Any) -> SessionSnapshot:
        directory = self.find_session_dir(thread_id, include_archived=include_archived)
        if directory is None:
            raise ThreadStoreError(f"thread not found: {thread_id}")
        return SessionSnapshot.from_session_dir(directory, **kwargs)

    def session_snapshot(self, thread_id: str, **kwargs: Any) -> SessionSnapshot:
        return self.snapshot(thread_id, **kwargs)

    def export_markdown(
        self,
        thread_id: str,
        destination: str | os.PathLike[str] | None = None,
        **kwargs: Any,
    ) -> str:
        snapshot = self.snapshot(thread_id)
        return snapshot.export_markdown(destination, **kwargs)

    # -- resume -----------------------------------------------------------------
    def resume(
        self,
        thread_id: str,
        *,
        run_id: str | None = None,
        parent_id: str | None = None,
        include_archived: bool = False,
        recover_malformed: bool = True,
        status: str = "running",
        metadata: dict[str, Any] | None = None,
    ) -> SessionSnapshot:
        """Reopen a persisted session: history, checkpoints, rollout, attachments.

        Thread id, created timestamps, messages, checkpoints, attachments, and
        metadata are preserved.  A *new* run id is allocated (pass *run_id* to
        reuse one); ``thread.run_id`` + ``state.run_id`` are updated.  Parent
        ids recorded on existing messages are untouched; *parent_id* sets the
        thread's parent when provided.  Malformed history lines are skipped
        (and rewritten out when *recover_malformed*).  Emits a
        ``session.resumed`` rollout event.
        """
        directory = self.find_session_dir(thread_id, include_archived=include_archived)
        if directory is None:
            raise ThreadStoreError(f"thread not found: {thread_id}")
        thread = self._load_from_dir(directory)

        history = MessageHistory(directory / MESSAGES_FILE, thread_id=thread_id)
        if recover_malformed:
            recovery = history.recover()
            if recovery.dropped:
                pass  # recovery report is available via history.malformed()
        messages = history.query()

        resumed_run_id = run_id or new_run_id()
        thread.run_id = resumed_run_id
        if parent_id is not None:
            if parent_id:
                validate_id(parent_id, "parent id")
            thread.parent_id = parent_id or None
        if metadata:
            thread.metadata.update(metadata)
        thread.touch()
        atomic_write_json(directory / THREAD_FILE, thread.to_dict())

        checkpoints = _load_checkpoints_from_dir(directory / CHECKPOINTS_DIRNAME)

        recorder = RolloutRecorder(directory / ROLLOUT_FILE, thread_id=thread_id, run_id=resumed_run_id)
        recorder.append(
            "session.resumed",
            {
                "message_count": len(messages),
                "checkpoint_count": len(checkpoints),
                "run_id": resumed_run_id,
            },
            run_id=resumed_run_id,
            parent_id=parent_id if parent_id is not None else thread.parent_id,
        )

        # Session state -------------------------------------------------
        state_path = directory / STATE_FILE
        state: SessionState | None = None
        if state_path.exists():
            try:
                state = SessionState.from_dict(json.loads(state_path.read_bytes().decode("utf-8", errors="replace")))
            except (ValueError, TypeError, KeyError):
                state = None
        if state is None:
            state = SessionState.new(thread)
        state.thread_id = thread_id
        state.run_id = resumed_run_id
        state.parent_id = thread.parent_id
        state.status = status
        state.model = thread.model
        state.cwd = thread.cwd
        state.message_count = len(messages)
        state.checkpoint_count = len(checkpoints)
        state.last_error = None
        state.touch()
        atomic_write_json(state_path, state.to_dict())

        attachments = AttachmentStore(directory).list()
        events = recorder.replay()

        return SessionSnapshot(
            thread=thread,
            messages=messages,
            checkpoints=checkpoints,
            events=events,
            state=state,
            attachments=attachments,
            metadata={"resumed": True, "run_id": resumed_run_id},
        )

    def reopen(self, thread_id: str, **kwargs: Any) -> SessionSnapshot:
        return self.resume(thread_id, **kwargs)

    # -- fork -------------------------------------------------------------------
    def fork(
        self,
        thread_id: str,
        *,
        title: str | None = None,
        new_title: str | None = None,
        id: str | None = None,
        thread_id_new: str | None = None,
        new_thread_id: str | None = None,
        run_id: str | None = None,
        parent_id: str | None = None,
        forked_from_id: str | None = None,
        cwd: str | os.PathLike[str] | None = None,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
        include_archived: bool = True,
        copy_messages: bool = True,
        copy_attachments: bool = True,
        copy_checkpoints: bool = True,
        copy_rollout: bool = True,
    ) -> Thread:
        """Fork *thread_id* into a new independent thread; source untouched.

        The new thread gets a fresh id + run id, ``parent_id`` /
        ``forked_from_id`` pointing at the source (unless overridden),
        ``created_at``/``updated_at`` set to now, and a title of
        ``"<source title> (fork)"`` unless *title* is given.  Messages,
        checkpoints, rollout events, attachments, and session metadata are
        copied; copied records are re-pointed at the new thread id and marked
        with ``forked_from_*`` provenance.  Original created timestamps inside
        copied messages are preserved.
        """
        source_dir = self.find_session_dir(thread_id, include_archived=include_archived)
        if source_dir is None:
            raise ThreadStoreError(f"thread not found: {thread_id}")
        source = self._load_from_dir(source_dir)

        new_id_value = id or new_thread_id or thread_id_new or new_id("thr")
        validate_id(new_id_value, "thread id")
        if self.exists(new_id_value):
            raise ThreadStoreError(f"thread already exists: {new_id_value}")
        if new_id_value == thread_id:
            raise ThreadStoreError("fork id must differ from source id")

        now = iso_now()
        chosen_title = title if title is not None else new_title
        if chosen_title is None:
            base = source.title or "Untitled session"
            chosen_title = f"{base} (fork)"

        merged_metadata = dict(source.metadata)
        merged_metadata.update(metadata or {})
        merged_metadata["forked_from_thread_id"] = thread_id
        merged_metadata.setdefault("fork_root_thread_id", source.metadata.get("fork_root_thread_id") or thread_id)

        forked = Thread(
            id=new_id_value,
            title=safe_utf8(chosen_title),
            cwd=str(Path(cwd).expanduser().resolve()) if cwd else source.cwd,
            created_at=now,
            updated_at=now,
            model=model if model is not None else source.model,
            metadata=merged_metadata,
            parent_id=(parent_id if parent_id is not None else thread_id),
            run_id=run_id or new_run_id(),
            forked_from_id=forked_from_id or thread_id,
            archived=False,
        )
        dest_dir = self.session_dir(new_id_value, archived=False)
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / CHECKPOINTS_DIRNAME).mkdir(exist_ok=True)
        (dest_dir / AttachmentStore.ATTACHMENTS_DIRNAME).mkdir(exist_ok=True)

        atomic_write_json(dest_dir / THREAD_FILE, forked.to_dict())

        # -- messages ------------------------------------------------------
        dest_messages = dest_dir / MESSAGES_FILE
        source_messages = source_dir / MESSAGES_FILE
        copied_messages = MessageHistory(source_messages, thread_id=thread_id).query() if source_messages.exists() else []
        if copy_messages:
            out_lines: list[str] = []
            for message in copied_messages:
                m = _message_copy(message)
                original_thread = m.thread_id or thread_id
                original_message_id = m.id
                m.thread_id = new_id_value
                m.metadata = dict(m.metadata or {})
                m.metadata["forked_from_thread_id"] = original_thread
                m.metadata["forked_from_message_id"] = original_message_id
                m.metadata["forked_from_thread_message_id"] = original_message_id
                out_lines.append(json_dumps(m.to_dict()) + "\n")
            atomic_write_bytes(dest_messages, "".join(out_lines).encode("utf-8"))
        else:
            atomic_write_bytes(dest_messages, b"")

        # -- attachments ------------------------------------------------------
        dest_attachments_dir = dest_dir / AttachmentStore.ATTACHMENTS_DIRNAME
        source_attachments_dir = source_dir / AttachmentStore.ATTACHMENTS_DIRNAME
        if copy_attachments and source_attachments_dir.exists():
            source_store = AttachmentStore(source_dir)
            recorded = source_store.list()
            copied: list[Attachment] = []
            for attachment in recorded:
                src_file = source_store._resolve_inside(source_store._stored_name_for_attachment(attachment))
                if not src_file.is_file() or src_file.is_symlink():
                    continue
                stored_name = source_store._stored_name_for_attachment(attachment)
                dest_file = dest_attachments_dir / stored_name
                shutil.copyfile(src_file, dest_file)
                new_attachment = Attachment(
                    id=attachment.id,
                    name=attachment.name,
                    original_name=attachment.original_name,
                    path=f"{AttachmentStore.ATTACHMENTS_DIRNAME}/{stored_name}",
                    mime_type=attachment.mime_type,
                    size_bytes=dest_file.stat().st_size,
                    sha256=_sha256_file(dest_file),
                    created_at=attachment.created_at,
                    metadata=dict(attachment.metadata or {}),
                    kind=attachment.kind,
                )
                new_attachment.metadata["forked_from_thread_id"] = thread_id
                copied.append(new_attachment)
            if copied:
                atomic_write_json(
                    dest_attachments_dir / AttachmentStore.INDEX_NAME,
                    {"attachments": [a.to_dict() for a in copied]},
                )

        # -- checkpoints ------------------------------------------------------
        if copy_checkpoints:
            source_checkpoints = _load_checkpoints_from_dir(source_dir / CHECKPOINTS_DIRNAME)
            for checkpoint in source_checkpoints:
                cloned = ContextCheckpoint.from_dict(checkpoint.to_dict())
                original_checkpoint_thread = cloned.thread_id or thread_id
                cloned.thread_id = new_id_value
                cloned.metadata = dict(cloned.metadata or {})
                cloned.metadata["forked_from_thread_id"] = original_checkpoint_thread
                cloned.metadata["forked_from_checkpoint_id"] = checkpoint.id
                for msg in cloned.messages:
                    msg.thread_id = new_id_value
                for msg in cloned.compacted_messages:
                    msg.thread_id = new_id_value
                atomic_write_json(dest_dir / CHECKPOINTS_DIRNAME / f"{cloned.id}.json", cloned.to_dict())

        # -- rollout ------------------------------------------------------------
        dest_rollout = dest_dir / ROLLOUT_FILE
        copied_events: list[RolloutEvent] = []
        if copy_rollout:
            source_rollout = source_dir / ROLLOUT_FILE
            if source_rollout.exists():
                events, _malformed = _scan_rollout(source_rollout)
                copied_events = sorted(events, key=_event_order)
                out = []
                for event in copied_events:
                    cloned = RolloutEvent.from_dict(event.to_dict())
                    original_event_thread = cloned.thread_id or thread_id
                    cloned.thread_id = new_id_value
                    cloned.metadata = dict(cloned.metadata or {})
                    cloned.metadata["forked_from_thread_id"] = original_event_thread
                    cloned.metadata["forked_from_event_id"] = event.id
                    out.append(cloned.to_json() + "\n")
                atomic_write_bytes(dest_rollout, "".join(out).encode("utf-8"))
            else:
                atomic_write_bytes(dest_rollout, b"")
        else:
            atomic_write_bytes(dest_rollout, b"")

        recorder = RolloutRecorder(dest_rollout, thread_id=new_id_value, run_id=forked.run_id)
        recorder.append(
            "session.forked",
            {
                "forked_from_id": thread_id,
                "source_thread_id": thread_id,
                "new_thread_id": new_id_value,
                "messages_copied": len(copied_messages) if copy_messages else 0,
            },
            parent_id=thread_id,
            run_id=forked.run_id,
        )

        # -- session state -------------------------------------------------------
        source_state: SessionState | None = None
        if (source_dir / STATE_FILE).exists():
            try:
                source_state = SessionState.from_dict(
                    json.loads((source_dir / STATE_FILE).read_bytes().decode("utf-8", errors="replace"))
                )
            except (ValueError, TypeError, KeyError):
                source_state = None
        state = SessionState(
            thread_id=new_id_value,
            run_id=forked.run_id,
            parent_id=thread_id,
            status="idle",
            model=forked.model,
            cwd=forked.cwd,
            turn_count=source_state.turn_count if source_state else 0,
            step_count=source_state.step_count if source_state else 0,
            message_count=len(copied_messages) if copy_messages else 0,
            checkpoint_count=len(copied_events) if copy_rollout else 0,  # replaced below
            metadata=dict(source_state.metadata) if source_state else {},
        )
        state.metadata["forked_from_thread_id"] = thread_id
        state.checkpoint_count = len(_load_checkpoints_from_dir(dest_dir / CHECKPOINTS_DIRNAME))
        atomic_write_json(dest_dir / STATE_FILE, state.to_dict())

        return forked

    def copy_thread(self, thread_id: str, **kwargs: Any) -> Thread:
        return self.fork(thread_id, **kwargs)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _thread_matches(thread: Thread, query: str, directory: Path, *, search_messages: bool = False) -> bool:
    needle = safe_utf8(query).casefold().strip()
    if not needle:
        return True
    if needle in thread.title.casefold():
        return True
    if needle in thread.id.casefold():
        return True
    if needle in thread.cwd.casefold():
        return True
    if needle in thread.model.casefold():
        return True
    if needle in json_dumps(thread.metadata).casefold():
        return True
    if search_messages:
        history = MessageHistory(directory / MESSAGES_FILE, thread_id=thread.id)
        for message in history.query():
            if needle in message.content.casefold():
                return True
    return False


def _snippet(text: str, query: str, *, max_chars: int = 160) -> str:
    """Return a readable snippet around the first case-insensitive match."""
    text = safe_utf8(text)
    needle = safe_utf8(query)
    index = text.casefold().find(needle.casefold().strip())
    if index < 0:
        return _preview(text, max_chars)
    start = max(0, index - max_chars // 3)
    end = min(len(text), index + len(needle) + max_chars // 3)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return prefix + text[start:end].strip() + suffix


__all__ = [
    "Attachment",
    "AttachmentError",
    "AttachmentStore",
    "ContextCheckpoint",
    "DEFAULT_MAX_ATTACHMENT_BYTES",
    "MalformedRecord",
    "MalformedRecordError",
    "Message",
    "MessageHistory",
    "MessageHistoryError",
    "RecoveryReport",
    "RolloutError",
    "RolloutEvent",
    "RolloutRecorder",
    "RolloutTrace",
    "SessionError",
    "SessionSearchResult",
    "SessionSnapshot",
    "SessionState",
    "Thread",
    "ThreadStore",
    "ThreadStoreError",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_text",
    "derive_title",
    "iso_now",
    "json_dumps",
    "new_id",
    "new_run_id",
    "new_thread_id",
    "safe_json_value",
    "safe_utf8",
    "sanitize_filename",
    "truncate_text",
    "truncate_utf8_bytes",
    "utc_now",
]
