"""In-process parallel subagent framework for Pyter.

This module is intentionally provider-neutral.  It does not import an LLM client,
does not share conversation history between tasks, and does not invoke any external
agent harness.  A caller supplies an async runner that receives a fresh
:class:`SubagentRequest` and returns a :class:`SubagentResult`, a plain string, or a
mapping matching the result schema.

Important safety invariant
-------------------------
``NO_SHARED_MODIFICATIONS`` is part of every rendered subagent system prompt.
Parallel agents must work on disjoint workspace partitions.  The helpers in this
module can *recommend* disjoint partitions and *detect* conflicting
``files_changed`` reports, but actual filesystem isolation must be enforced by the
runner/tool layer.  Prompt instructions alone are not a sandbox.

Result schema
-------------
``SubagentResult`` always contains ``summary``, ``files_read``, ``files_changed``,
``commands_run``, ``tests``, ``findings``, ``blockers``, ``confidence``, and
``artifacts``.  Lists contain strings unless a caller explicitly stores richer
stringifiable evidence in a plain returned mapping; normalization converts common
scalar list entries to strings.  ``confidence`` is clamped to ``0.0..1.0``.
"""

from __future__ import annotations

import asyncio
import copy
import fnmatch
import inspect
import json
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Awaitable, Callable, Iterable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Public constants and schemas
# ---------------------------------------------------------------------------

NO_SHARED_MODIFICATIONS = """NO_SHARED_MODIFICATIONS

- Work only inside your assigned workspace partition; if no partition is assigned,
  do not assume exclusive ownership of any shared file.
- Never modify shared files, shared configuration, lockfiles, generated artifacts,
  another agent's files, or files outside your assigned scope.
- Never revert, overwrite, reformat, delete, rename, or "fix" edits made by others;
  adjust your own work to accommodate them.
- Do not share or mutate conversation history, globals, caches, notes, or other
  mutable in-memory state across agents.  Your context is fresh and private.
- Keep all changes disjoint.  If progress requires touching a shared file or a file
  owned by another agent, stop and report it in `blockers` (and `findings`) instead
  of making the change.
- Report every file you changed accurately in `files_changed`.  Report suspected
  overlaps or conflicts; do not silently resolve them.
- Do not spawn other agents unless explicitly allowed.  The caller, not the
  subagent, owns coordination, conflict detection, and final merging."""

RESULT_FIELDS: tuple[str, ...] = (
    "summary",
    "files_read",
    "files_changed",
    "commands_run",
    "tests",
    "findings",
    "blockers",
    "confidence",
    "artifacts",
)

RESULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": True,
    "properties": {
        "summary": {"type": "string", "description": "Concise completed work and answer."},
        "files_read": {"type": "array", "items": {"type": "string"}},
        "files_changed": {"type": "array", "items": {"type": "string"}},
        "commands_run": {"type": "array", "items": {"type": "string"}},
        "tests": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Checks run and outcomes; do not claim checks that were not run.",
        },
        "findings": {"type": "array", "items": {"type": "string"}},
        "blockers": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "artifacts": {"type": "array", "items": {"type": "string"}},
    },
    "required": list(RESULT_FIELDS),
}

READ_ONLY_TOOLS: tuple[str, ...] = ("read_file", "list_directory")
MUTATING_TOOLS: tuple[str, ...] = ("write_file", "replace_in_file")
SHELL_TOOLS: tuple[str, ...] = ("shell",)
ALL_TOOLS: tuple[str, ...] = READ_ONLY_TOOLS + MUTATING_TOOLS + SHELL_TOOLS

# Pyter itself currently exposes these local tools.  Extra names in role allowlists
# are capability requests for an integration; this module does not implement them.
PYTER_TOOL_NAMES: tuple[str, ...] = ALL_TOOLS


class SubagentState(str, Enum):
    """Lifecycle state for a subagent task."""

    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    CANCELED = "cancelled"  # spelling alias
    TIMED_OUT = "timed_out"
    TIMEOUT = "timed_out"  # alias
    SKIPPED = "skipped"
    BLOCKED = "blocked"

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.value


class PermissionMode(str, Enum):
    READ_ONLY = "read-only"
    MUTATING = "mutating"


# ---------------------------------------------------------------------------
# Roles
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SubagentRole:
    """A named subagent role with prompt and least-privilege tool permissions."""

    name: str
    description: str
    system_prompt: str
    read_only: bool = True
    tool_allowlist: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        name = self.name.strip()
        if not name:
            raise ValueError("SubagentRole.name must not be blank")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "tool_allowlist", tuple(self.tool_allowlist))

    @property
    def permission_mode(self) -> PermissionMode:
        return PermissionMode.READ_ONLY if self.read_only else PermissionMode.MUTATING

    @property
    def permissions(self) -> PermissionMode:
        return self.permission_mode

    @property
    def allowed_tools(self) -> tuple[str, ...]:
        return self.tool_allowlist

    @property
    def can_mutate(self) -> bool:
        return not self.read_only

    @property
    def mutating(self) -> bool:
        return not self.read_only

    @property
    def mutating_allowed(self) -> bool:
        return not self.read_only


_EXPLORE_PROMPT = """You are an `explore` subagent. Answer one specific,
well-scoped question about the workspace using read-only inspection. Find relevant
files, symbols, call sites, and constraints quickly. Cite concrete paths and line
references when available. Distinguish observed facts from inference. Do not edit,
run mutating commands, or expand scope. Return concise findings and blockers."""

_GENERAL_PROMPT = """You are a `general` subagent. Complete one independent,
well-scoped task in a fresh context. Read relevant files and project instructions
before editing. Make small verifiable changes only inside your assigned workspace
partition. Do not assume other agents are absent: you are not alone in the
workspace, must not revert or overwrite others' work, and must accommodate changes
made by others. Verify your work with targeted checks when possible. Report exact
files changed, commands run, tests, findings, blockers, confidence, and artifacts."""

_CODE_REVIEW_PROMPT = """You are a `code-review` subagent. Perform read-only
review of the assigned code or changes. Prioritize correctness, regressions,
security, data loss, concurrency, error handling, API compatibility, performance,
and missing tests. Report findings ordered by severity. Every finding needs concrete
evidence (path/symbol/line when available), impact, and a practical recommendation.
Separate verified issues from inference. Do not modify files or dismiss a failure
without evidence."""

_TEST_PROMPT = """You are a `test` subagent. Run or design targeted checks for
the assigned scope. Prefer the smallest test that answers the question; compare
under identical conditions; re-run relevant tests; capture exact commands and
results. Investigate failures rather than hiding, skipping, weakening, or rewriting
checks to make them pass. If writing tests is explicitly permitted, write only in
your assigned partition and do not alter shared test configuration. Report what was
not checked, flakiness, failures, blockers, and confidence."""

_DOCS_PROMPT = """You are a `docs` subagent. Improve accurate, concise
documentation for the assigned scope. Read existing documentation and source before
editing. Match project style and terminology; update affected examples/references;
never invent behavior, APIs, results, or citations. Edit only your assigned workspace
partition. Verify code snippets and links when possible. Report files changed,
checks run, blockers, and unresolved questions."""

_RESEARCH_PROMPT = """You are a `research` subagent. Answer one focused research
question using available read-only sources. Prefer primary sources; record source
paths or URLs and what each source supports; separate verified facts, inference,
contradictions, and uncertainty. Never fabricate sources, quotes, numbers, or
results. Respect source freshness and scope. No modifications. Return a concise
summary, findings, artifacts (existing evidence only), blockers, and calibrated
confidence."""

_SECURITY_PROMPT = """You are a `security` subagent. Perform read-only security
review of the assigned scope. Look for injection, authentication/authorization
errors, secrets exposure, unsafe file/shell/network behavior, privilege escalation,
path traversal, sandbox escapes, sensitive-data handling, dependency/supply-chain
risks, and insecure defaults. Report evidence, severity, impact, reachability, and
remediation; never print secrets; do not exploit live systems; do not modify files.
Calibrate confidence and list anything not checked."""

_PERFORMANCE_PROMPT = """You are a `performance` subagent. Analyze or measure
performance for the assigned scope. Establish a small reproducible baseline; run
comparisons under identical conditions; inspect algorithmic complexity, CPU, memory,
I/O, latency, contention, and unnecessary work; distinguish measurement from
inference; avoid optimizing without evidence. Do not make shared or source changes
unless explicitly assigned disjoint ownership. Report commands, measurements,
findings, artifacts, blockers, and confidence."""


ROLES: dict[str, SubagentRole] = {
    "explore": SubagentRole(
        name="explore",
        description="Fast read-only codebase exploration for well-scoped questions.",
        system_prompt=_EXPLORE_PROMPT,
        read_only=True,
        tool_allowlist=READ_ONLY_TOOLS,
    ),
    "general": SubagentRole(
        name="general",
        description="General-purpose independent worker; mutating only in assigned disjoint scope.",
        system_prompt=_GENERAL_PROMPT,
        read_only=False,
        tool_allowlist=ALL_TOOLS,
    ),
    "code-review": SubagentRole(
        name="code-review",
        description="Read-only correctness, regression, security, and test review.",
        system_prompt=_CODE_REVIEW_PROMPT,
        read_only=True,
        tool_allowlist=READ_ONLY_TOOLS,
    ),
    "test": SubagentRole(
        name="test",
        description="Run targeted tests and report exact results; no hiding failures.",
        system_prompt=_TEST_PROMPT,
        read_only=False,  # shell checks may create caches; NO_SHARED_MODIFICATIONS still applies
        tool_allowlist=READ_ONLY_TOOLS + SHELL_TOOLS,
    ),
    "docs": SubagentRole(
        name="docs",
        description="Update accurate documentation inside an assigned disjoint partition.",
        system_prompt=_DOCS_PROMPT,
        read_only=False,
        tool_allowlist=READ_ONLY_TOOLS + MUTATING_TOOLS,
    ),
    "research": SubagentRole(
        name="research",
        description="Read-only, source-grounded research with calibrated uncertainty.",
        system_prompt=_RESEARCH_PROMPT,
        read_only=True,
        tool_allowlist=READ_ONLY_TOOLS,
    ),
    "security": SubagentRole(
        name="security",
        description="Read-only security review with evidence and remediation.",
        system_prompt=_SECURITY_PROMPT,
        read_only=True,
        tool_allowlist=READ_ONLY_TOOLS,
    ),
    "performance": SubagentRole(
        name="performance",
        description="Measurement-driven performance analysis; no unowned changes.",
        system_prompt=_PERFORMANCE_PROMPT,
        read_only=False,  # permits benchmarks/shell, not shared modifications
        tool_allowlist=READ_ONLY_TOOLS + SHELL_TOOLS,
    ),
}

BUILTIN_ROLES: dict[str, SubagentRole] = ROLES
SUBAGENT_ROLES: dict[str, SubagentRole] = ROLES
DEFAULT_ROLE_NAME = "general"
ROLE_NAMES: tuple[str, ...] = tuple(ROLES)

_ROLE_ALIASES = {
    "code_review": "code-review",
    "code-reviewer": "code-review",
    "review": "code-review",
    "default": "general",
    "worker": "general",
    "explorer": "explore",
}


def list_roles() -> list[SubagentRole]:
    """Return built-in roles in stable order."""
    return [ROLES[name] for name in ROLE_NAMES]


def get_role(role: str | SubagentRole | None = None) -> SubagentRole:
    """Resolve a built-in role name or return an already constructed custom role."""
    if role is None:
        return ROLES[DEFAULT_ROLE_NAME]
    if isinstance(role, SubagentRole):
        return role
    key = role.strip()
    key = _ROLE_ALIASES.get(key, key)
    key = _ROLE_ALIASES.get(key.replace("_", "-"), key.replace("_", "-"))
    if key in ROLES:
        return ROLES[key]
    lower = key.lower()
    lower = _ROLE_ALIASES.get(lower, lower)
    if lower in ROLES:
        return ROLES[lower]
    raise ValueError(f"unknown subagent role: {role!r}; choose from {', '.join(ROLE_NAMES)}")


def role_system_prompt(
    role: str | SubagentRole = DEFAULT_ROLE_NAME,
    *,
    extra_instructions: str | None = None,
    workspace_partition: Sequence[str] | None = None,
    shared_context_note: str | None = None,
) -> str:
    """Render a complete provider-neutral system prompt for a role."""
    resolved = get_role(role)
    sections = [resolved.system_prompt.strip(), NO_SHARED_MODIFICATIONS]
    if resolved.read_only:
        sections.append("Permission: read-only. Do not change files or external state.")
    else:
        sections.append("Permission: mutating is allowed only inside disjoint assigned scope; shared modifications are forbidden.")
    if resolved.tool_allowlist:
        sections.append(
            "Tool allowlist (a runner must enforce this, not merely rely on this prompt):\n"
            + "\n".join(f"- {tool}" for tool in resolved.tool_allowlist)
        )
    else:
        sections.append("Tool allowlist: no tools are granted.")
    if workspace_partition is not None:
        if workspace_partition:
            owned = "\n".join(f"- {path}" for path in workspace_partition)
        else:
            owned = "- (empty partition: make no file changes)"
        sections.append("Assigned workspace partition (own only these paths; do not touch anything else):\n" + owned)
    if shared_context_note:
        sections.append(shared_context_note)
    sections.append("Output schema (return this shape; omit nothing; use empty lists/0 when not applicable):\n" + json.dumps(RESULT_SCHEMA, indent=2))
    if extra_instructions:
        sections.append("Additional instructions:\n" + extra_instructions.strip())
    return "\n\n".join(section for section in sections if section.strip())


# ---------------------------------------------------------------------------
# Tasks, results, requests, configuration
# ---------------------------------------------------------------------------

@dataclass
class SubagentTask:
    """One independent unit of work for a fresh subagent context."""

    prompt: str
    role: str | SubagentRole = DEFAULT_ROLE_NAME
    id: str = field(default_factory=lambda: f"task-{uuid.uuid4().hex}")
    name: str | None = None
    context: Any = None  # per-task starting context; never shared or mutated
    workspace_partition: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    timeout_seconds: float | None = None
    retries: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    system_prompt_extra: str | None = None
    cleanup: Callable[["SubagentResult"], Awaitable[None] | None] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("SubagentTask.prompt must be a non-empty string")
        if not self.id:
            self.id = f"task-{uuid.uuid4().hex}"
        self.workspace_partition = list(self.workspace_partition)
        self.depends_on = list(self.depends_on)
        self.metadata = dict(self.metadata)

    @property
    def task_id(self) -> str:
        return self.id

    @property
    def dependencies(self) -> list[str]:
        return self.depends_on

    @property
    def instruction(self) -> str:
        return self.prompt


@dataclass
class SubagentResult:
    """Provider-neutral result returned by a subagent."""

    summary: str = ""
    files_read: list[str] = field(default_factory=list)
    files_changed: list[str] = field(default_factory=list)
    commands_run: list[str] = field(default_factory=list)
    tests: list[str] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    confidence: float = 0.0
    artifacts: list[str] = field(default_factory=list)
    task_id: str = ""
    role: str = ""
    state: SubagentState = SubagentState.COMPLETED
    error: str | None = None
    attempts: int = 1
    duration_seconds: float = 0.0
    changed_approach_recommendation: str | None = None
    exception: BaseException | None = None

    def __post_init__(self) -> None:
        self.summary = "" if self.summary is None else str(self.summary)
        self.files_read = _string_list(self.files_read)
        self.files_changed = _string_list(self.files_changed)
        self.commands_run = _string_list(self.commands_run)
        self.tests = _string_list(self.tests)
        self.findings = _string_list(self.findings)
        self.blockers = _string_list(self.blockers)
        self.artifacts = _string_list(self.artifacts)
        self.confidence = _clamp_confidence(self.confidence)
        self.state = _coerce_state(self.state, SubagentState.COMPLETED)
        self.attempts = max(0, int(self.attempts or 0))
        self.duration_seconds = max(0.0, float(self.duration_seconds or 0.0))

    def to_dict(self, *, include_exception: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "summary": self.summary,
            "files_read": list(self.files_read),
            "files_changed": list(self.files_changed),
            "commands_run": list(self.commands_run),
            "tests": list(self.tests),
            "findings": list(self.findings),
            "blockers": list(self.blockers),
            "confidence": self.confidence,
            "artifacts": list(self.artifacts),
            "task_id": self.task_id,
            "role": self.role,
            "state": self.state.value,
            "error": self.error,
            "attempts": self.attempts,
            "duration_seconds": self.duration_seconds,
            "changed_approach_recommendation": self.changed_approach_recommendation,
        }
        if include_exception:
            data["exception"] = repr(self.exception) if self.exception else None
        return data

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], **defaults: Any) -> "SubagentResult":
        values = {field_name: raw[field_name] for field_name in RESULT_FIELDS if field_name in raw}
        for key in (
            "task_id",
            "role",
            "state",
            "error",
            "attempts",
            "duration_seconds",
            "changed_approach_recommendation",
            "exception",
        ):
            if key in raw:
                values[key] = raw[key]
        values.update({key: value for key, value in defaults.items() if key not in values or values[key] in (None, "")})
        return cls(**values)


@dataclass
class SubagentRequest:
    """Fresh per-attempt input passed to an async provider-neutral runner."""

    task_id: str
    task: SubagentTask
    role: SubagentRole
    system_prompt: str
    messages: list[dict[str, str]]  # freshly allocated; never shared conversation
    prompt: str
    shared_context: Any = None  # read-only snapshot; runner must not mutate
    workspace_partition: tuple[str, ...] = ()
    dependency_results: Mapping[str, SubagentResult] = field(default_factory=dict)
    attempt: int = 1
    max_attempts: int = 1
    changed_approach_recommendation: str | None = None
    previous_error: str | None = None
    previous_result: SubagentResult | None = None
    timeout_seconds: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def context(self) -> Any:
        return self.task.context

    @property
    def task_prompt(self) -> str:
        return self.prompt


@dataclass
class SubagentProgress:
    task_id: str
    event: str
    state: SubagentState
    role: str
    message: str = ""
    attempt: int = 0
    error: str | None = None
    result: SubagentResult | None = None
    changed_approach_recommendation: str | None = None
    timestamp: float = field(default_factory=time.time)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class SubagentConfig:
    """Defaults for :class:`SubagentManager`."""

    runner: Callable[[SubagentRequest], Awaitable[Any] | Any] | None = None
    concurrency: int = 8
    timeout_seconds: float | None = None
    retries: int = 0
    retry_backoff_seconds: float = 0.0
    shared_context: Any = None  # shared read-only snapshot, never per-task conversation
    progress_callbacks: list[Callable[[SubagentProgress], Awaitable[None] | None]] = field(default_factory=list)
    on_progress: Callable[[SubagentProgress], Awaitable[None] | None] | None = None
    cleanup_callbacks: list[Callable[[SubagentResult], Awaitable[None] | None]] = field(default_factory=list)
    return_exceptions: bool = True
    workspace_root: str | os.PathLike[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if int(self.concurrency) < 1:
            raise ValueError("concurrency must be >= 1")
        if int(self.retries) < 0:
            raise ValueError("retries must be >= 0")
        if self.timeout_seconds is not None and float(self.timeout_seconds) <= 0:
            raise ValueError("timeout_seconds must be positive or None")
        if float(self.retry_backoff_seconds) < 0:
            raise ValueError("retry_backoff_seconds must be >= 0")
        self.progress_callbacks = list(self.progress_callbacks)
        self.cleanup_callbacks = list(self.cleanup_callbacks)
        self.metadata = dict(self.metadata)

    @property
    def shared_read_only_context(self) -> Any:
        return self.shared_context


AsyncRunner = Callable[[SubagentRequest], Awaitable[Any] | Any]
ProgressCallback = Callable[[SubagentProgress], Awaitable[None] | None]
CleanupCallback = Callable[[SubagentResult], Awaitable[None] | None]

_UNSET = object()


class SubagentError(RuntimeError):
    """A subagent framework error."""


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [_stringify(value)]
    if isinstance(value, Iterable):
        return [_stringify(item) for item in value]
    return [_stringify(value)]


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, os.PathLike):
        return os.fsdecode(os.fspath(value))
    if isinstance(value, Mapping) or isinstance(value, (list, tuple, set)):
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        except TypeError:
            return str(value)
    return str(value)


def _clamp_confidence(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return max(0.0, min(1.0, number))


def _coerce_state(value: Any, default: SubagentState = SubagentState.COMPLETED) -> SubagentState:
    if isinstance(value, SubagentState):
        return value
    if value is None:
        return default
    text = str(value).strip()
    for state in SubagentState:
        if text == state.value or text.upper() == state.name or text == state.name:
            return state
    return default


def _read_only_copy(value: Any) -> Any:
    """Recursively snapshot shared input into read-only mappings/sequences."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _read_only_copy(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_read_only_copy(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_read_only_copy(item) for item in value)
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def _plain_data(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain_data(item) for item in value]
    return value


def _render_context(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    value = _plain_data(value)
    try:
        return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str)
    except TypeError:
        return str(value)


def _fresh_messages(
    *,
    task: SubagentTask,
    system_prompt: str,
    shared_context: Any = None,
    attempt: int = 1,
    max_attempts: int = 1,
    changed_approach_recommendation: str | None = None,
    previous_error: str | None = None,
    previous_result: SubagentResult | None = None,
    dependency_results: Mapping[str, SubagentResult] | None = None,
) -> list[dict[str, str]]:
    """Build a new message list for one attempt; never reuse conversation history."""
    context_sections: list[str] = []
    if shared_context is not None:
        context_sections.append(
            "<shared_read_only_context>\n"
            + _render_context(shared_context)
            + "\n</shared_read_only_context>\nTreat this context as immutable reference material; do not modify it."
        )
    if task.context is not None:
        context_sections.append(
            "<task_context>\n" + _render_context(task.context) + "\n</task_context>"
        )
    if dependency_results:
        rendered_dependencies = {
            task_id: result.to_dict()
            for task_id, result in dependency_results.items()
        }
        context_sections.append(
            "<dependency_results_read_only>\n"
            + _render_context(rendered_dependencies)
            + "\n</dependency_results_read_only>"
        )
    user_parts = [*context_sections, "<task>\n" + task.prompt.strip() + "\n</task>"]
    if attempt > 1:
        retry_note = [
            f"<retry attempt=\"{attempt}\" max_attempts=\"{max_attempts}\">",
            "A previous attempt did not complete successfully. Retry with a changed approach, not a repeat of identical steps.",
        ]
        if previous_error:
            retry_note.append("Previous error/result:\n" + previous_error)
        if previous_result is not None:
            retry_note.append("Previous result summary:\n" + (previous_result.summary or previous_result.error or ""))
            if previous_result.blockers:
                retry_note.append("Previous blockers:\n" + "\n".join(previous_result.blockers))
        if changed_approach_recommendation:
            retry_note.append("Changed approach recommendation:\n" + changed_approach_recommendation)
        retry_note.append(
            "Choose a materially different method, narrower scope, better evidence, or smaller check; address the cause; do not repeat failed tool calls unchanged."
        )
        retry_note.append("</retry>")
        user_parts.append("\n".join(retry_note))
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(part for part in user_parts if part)},
    ]


def recommend_changed_approach(
    error: Any,
    *,
    attempt: int = 1,
    task: SubagentTask | None = None,
    result: SubagentResult | None = None,
) -> str:
    """Return a concrete recommendation for a retry to change approach.

    Retries should not replay the identical prompt/tool sequence.  The recommendation
    is deliberately specific but provider-neutral; an integration can replace it with
    model-generated advice while preserving the requirement that attempt N+1 differs.
    """
    error_text = str(error or (result.error if result else "") or (result.summary if result else "") or "unknown failure")
    lowered = error_text.lower()
    attempt_note = f"Retry attempt {attempt + 1}: choose a changed approach, not an identical retry."
    if isinstance(error, asyncio.TimeoutError) or "timed out" in lowered or "timeout" in lowered:
        detail = (
            "Reduce scope; inspect partial evidence; run a smaller check; split the task; "
            "avoid the long/full-suite command; use narrower searches and shorter reads."
        )
    elif "cancel" in lowered:
        detail = "Confirm cancellation was not requested; resume from a clean fresh context with a smaller independent slice."
    elif "permission" in lowered or "denied" in lowered or "read-only" in lowered or "read_only" in lowered:
        detail = "Use only allowed read-only tools; avoid mutating operations; report required permission/shared changes as blockers."
    elif "not found" in lowered or "no such file" in lowered or "not a file" in lowered or "not a directory" in lowered:
        detail = "Verify paths first; list parent directories; search for renamed/moved files; narrow to confirmed existing targets."
    elif "conflict" in lowered or "overlap" in lowered or "owned by" in lowered:
        detail = "Inspect current file state; avoid shared paths; shrink your partition; report coordination needs instead of overwriting."
    elif "test" in lowered or "assert" in lowered or "failure" in lowered or "failed" in lowered:
        detail = (
            "Re-run only the smallest failing check; inspect actual output; isolate the cause; "
            "change hypothesis or test scope rather than repeating the same command."
        )
    elif "json" in lowered or "schema" in lowered or "parse" in lowered:
        detail = "Return only schema-valid output; simplify fields; verify required keys; reduce unsupported extra output."
    elif result and result.commands_run:
        previous_commands = "; ".join(result.commands_run[-3:])
        detail = (
            "Do not repeat previously failed commands unchanged. Choose a different diagnostic, "
            "smaller reproduction, or alternate tool. Previous commands included: " + previous_commands
        )
    else:
        detail = (
            "Use a different method/tool; verify assumptions first; gather targeted evidence; "
            "decompose into a smaller task; address the reported error before retrying."
        )
    scope = ""
    if task is not None:
        scope = f" Task scope: {task.prompt[:240]}"
    return attempt_note + " " + detail + f" Previous error: {error_text[:800]}." + scope


def _format_exception(exc: BaseException) -> str:
    message = str(exc)
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def _clone_result(result: SubagentResult) -> SubagentResult:
    """Copy result data without attempting to deepcopy an exception object."""
    return SubagentResult(
        summary=result.summary,
        files_read=list(result.files_read),
        files_changed=list(result.files_changed),
        commands_run=list(result.commands_run),
        tests=list(result.tests),
        findings=list(result.findings),
        blockers=list(result.blockers),
        confidence=result.confidence,
        artifacts=list(result.artifacts),
        task_id=result.task_id,
        role=result.role,
        state=result.state,
        error=result.error,
        attempts=result.attempts,
        duration_seconds=result.duration_seconds,
        changed_approach_recommendation=result.changed_approach_recommendation,
        exception=result.exception,
    )


def _normalize_result(
    raw: Any,
    *,
    task_id: str,
    role: str,
    attempts: int = 1,
    duration_seconds: float = 0.0,
) -> SubagentResult:
    if isinstance(raw, SubagentResult):
        result = _clone_result(raw)
    elif isinstance(raw, str):
        result = SubagentResult(summary=raw)
    elif raw is None:
        result = SubagentResult(summary="")
    elif isinstance(raw, Mapping):
        result = SubagentResult.from_mapping(raw)
    else:
        result = SubagentResult(summary=str(raw))
    if not result.task_id:
        result.task_id = task_id
    if not result.role:
        result.role = role
    if result.attempts in (0, None):  # type: ignore[comparison-overlap]
        result.attempts = attempts
    if not result.duration_seconds:
        result.duration_seconds = duration_seconds
    if result.state == SubagentState.PENDING or result.state == SubagentState.QUEUED or result.state == SubagentState.RUNNING:
        result.state = SubagentState.COMPLETED
    return result


def _failed_result(
    *,
    task_id: str,
    role: str,
    error: Any,
    state: SubagentState = SubagentState.FAILED,
    attempts: int = 1,
    duration_seconds: float = 0.0,
    recommendation: str | None = None,
    exception: BaseException | None = None,
    summary: str = "",
) -> SubagentResult:
    error_text = _format_exception(error) if isinstance(error, BaseException) else str(error or "subagent failed")
    blockers = [error_text]
    if recommendation:
        blockers.append("Changed approach recommendation: " + recommendation)
    return SubagentResult(
        summary=summary,
        blockers=blockers,
        confidence=0.0,
        task_id=task_id,
        role=role,
        state=state,
        error=error_text,
        attempts=attempts,
        duration_seconds=duration_seconds,
        changed_approach_recommendation=recommendation,
        exception=exception,
    )


def _cancelled_result(*, task_id: str, role: str, attempts: int = 0, message: str = "cancelled") -> SubagentResult:
    return SubagentResult(
        summary="",
        blockers=[message],
        confidence=0.0,
        task_id=task_id,
        role=role,
        state=SubagentState.CANCELLED,
        error=message,
        attempts=attempts,
        changed_approach_recommendation=recommend_changed_approach(message, attempt=max(1, attempts)),
    )


def _skipped_result(*, task_id: str, role: str, message: str, attempts: int = 0) -> SubagentResult:
    return SubagentResult(
        summary="",
        blockers=[message],
        confidence=0.0,
        task_id=task_id,
        role=role,
        state=SubagentState.SKIPPED,
        error=message,
        attempts=attempts,
    )


# ---------------------------------------------------------------------------
# Workspace partitioning and conflict detection
# ---------------------------------------------------------------------------

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        "dist",
        "build",
    }
)


def normalize_changed_path(path: str | os.PathLike[str], *, root: str | os.PathLike[str] | None = None, case_sensitive: bool | None = None) -> str:
    """Normalize a reported path for conflict comparison.

    Slashes, leading ``./``, ``.``/``..`` segments, duplicate separators, and optional
    root-relative absolute paths are normalized.  Case folding defaults to Windows
    behavior on Windows and case-sensitive matching elsewhere.
    """
    raw = os.fsdecode(os.fspath(path)).strip()
    raw = raw.replace("\\", "/")
    if not raw:
        return ""
    root_path = Path(root).expanduser().resolve() if root is not None else None
    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve(strict=False)
        if root_path is not None:
            try:
                display = resolved.relative_to(root_path).as_posix()
            except ValueError:
                display = resolved.as_posix()
        else:
            display = resolved.as_posix()
    else:
        # Normalize lexical segments without resolving symlinks for ordinary relative paths.
        normalized = os.path.normpath(raw).replace(os.sep, "/").replace("\\", "/")
        display = normalized
        if root_path is not None:
            try:
                display = (root_path / raw).resolve(strict=False).relative_to(root_path).as_posix()
            except ValueError:
                display = normalized
    while display.startswith("./"):
        display = display[2:]
    if display == ".":
        display = ""
    if case_sensitive is None:
        case_sensitive = os.name != "nt"
    return display if case_sensitive else display.lower()


def _display_changed_path(path: str | os.PathLike[str], root: str | os.PathLike[str] | None = None) -> str:
    raw = os.fsdecode(os.fspath(path)).strip().replace("\\", "/")
    if not raw:
        return ""
    candidate = Path(raw).expanduser()
    if candidate.is_absolute() and root is not None:
        try:
            root_path = Path(root).expanduser().resolve()
            return candidate.resolve(strict=False).relative_to(root_path).as_posix()
        except ValueError:
            return candidate.resolve(strict=False).as_posix()
    normalized = os.path.normpath(raw).replace(os.sep, "/").replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def partition_paths(paths: Iterable[str | os.PathLike[str]], num_partitions: int = 8) -> list[list[str]]:
    """Split unique paths into ``num_partitions`` disjoint, balanced lists.

    Assignment is round-robin.  No path appears in two partitions.  Paths are
    returned as POSIX-style strings; callers can prefix a workspace root.
    """
    if int(num_partitions) < 1:
        raise ValueError("num_partitions must be >= 1")
    num_partitions = int(num_partitions)
    seen: set[str] = set()
    unique: list[str] = []
    for path in paths:
        text = os.fsdecode(os.fspath(path)).replace("\\", "/").strip()
        if not text:
            continue
        while text.startswith("./"):
            text = text[2:]
        normalized = os.path.normpath(text).replace(os.sep, "/").replace("\\", "/")
        if normalized in seen:
            continue
        seen.add(normalized)
        unique.append(normalized)
    partitions: list[list[str]] = [[] for _ in range(num_partitions)]
    for index, path in enumerate(unique):
        partitions[index % num_partitions].append(path)
    return partitions


partition_files = partition_paths


def _matches_glob(relative_path: str, pattern: str) -> bool:
    """Match POSIX relative paths, including ``**/`` matching zero directories."""
    if fnmatch.fnmatch(relative_path, pattern):
        return True
    if pattern.startswith("**/") and fnmatch.fnmatch(relative_path, pattern[3:]):
        return True
    if pattern.endswith("/**") and fnmatch.fnmatch(relative_path, pattern[:-3]):
        return True
    if "/**/" in pattern and fnmatch.fnmatch(relative_path, pattern.replace("/**/", "/")):
        return True
    return False


def partition_workspace(
    root: str | os.PathLike[str] = ".",
    num_partitions: int = 8,
    *,
    patterns: Sequence[str] | None = None,
    ignore_dirs: Sequence[str] = tuple(sorted(DEFAULT_IGNORED_DIRS)),
    include_hidden: bool = False,
) -> list[list[str]]:
    """Return disjoint relative file lists partitioning a workspace.

    ``patterns`` are optional :mod:`fnmatch` globs matched against POSIX paths
    relative to ``root`` (for example ``"src/**/*.py"`` or ``"tests/*.py"``).
    If ``patterns`` is omitted, every non-ignored regular file is included.
    Symlinked directories are not followed.  No files are created or changed.
    """
    if int(num_partitions) < 1:
        raise ValueError("num_partitions must be >= 1")
    root_path = Path(root).expanduser().resolve()
    if root_path.is_file():
        return partition_paths([root_path.name], num_partitions)
    if not root_path.is_dir():
        return [[] for _ in range(int(num_partitions))]
    ignored = set(ignore_dirs)
    files: list[str] = []
    for directory, dirnames, filenames in os.walk(root_path, followlinks=False):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in ignored
            and (include_hidden or not name.startswith("."))
            and name != "__pycache__"
        )
        for filename in sorted(filenames):
            if not include_hidden and filename.startswith("."):
                continue
            absolute = Path(directory) / filename
            try:
                relative = absolute.relative_to(root_path).as_posix()
            except ValueError:  # pragma: no cover - os.walk remains under root
                continue
            if patterns:
                if not any(_matches_glob(relative, pattern) for pattern in patterns):
                    continue
            files.append(relative)
    return partition_paths(files, int(num_partitions))


partition_workspace_files = partition_workspace


def partitioned_tasks(
    prompt: str,
    root: str | os.PathLike[str] = ".",
    num_partitions: int = 8,
    *,
    role: str | SubagentRole = "general",
    patterns: Sequence[str] | None = None,
    shared_context: Any = None,  # accepted by caller; this helper does not inject it
) -> list[SubagentTask]:
    """Create independent tasks with disjoint ``workspace_partition`` assignments.

    ``prompt`` should tell agents what to do; each generated task's prompt receives
    an explicit ownership list appended by this helper.  Shared context, if any, must
    be passed separately to :meth:`SubagentManager.run_parallel`.
    """
    partitions = partition_workspace(root, num_partitions, patterns=patterns)
    tasks: list[SubagentTask] = []
    for index, partition in enumerate(partitions, start=1):
        ownership = "\n".join(f"- {path}" for path in partition) if partition else "- (no files assigned; do not modify shared files)"
        tasks.append(
            SubagentTask(
                id=f"partition-{index}",
                name=f"workspace-partition-{index}",
                prompt=(
                    prompt.strip()
                    + "\n\nAssigned workspace partition (only these paths may be changed):\n"
                    + ownership
                    + "\n"
                    + NO_SHARED_MODIFICATIONS
                ),
                role=role,
                workspace_partition=partition,
            )
        )
    return tasks


@dataclass
class SubagentConflict:
    """A file changed by more than one parallel result."""

    file: str
    task_ids: list[str]

    @property
    def path(self) -> str:
        return self.file

    @property
    def agents(self) -> list[str]:
        return self.task_ids

    @property
    def results(self) -> list[str]:  # pragma: no cover - alias
        return self.task_ids

    def to_dict(self) -> dict[str, Any]:
        return {"file": self.file, "path": self.file, "task_ids": list(self.task_ids)}


Conflict = SubagentConflict


def detect_conflicts(
    results: Iterable[SubagentResult | Mapping[str, Any] | BaseException],
    *,
    root: str | os.PathLike[str] | None = None,
    case_sensitive: bool | None = None,
) -> list[SubagentConflict]:
    """Detect overlapping ``files_changed`` across parallel agents.

    Paths are compared after lexical normalization (and root-relative resolution when
    ``root`` is supplied); leading ``./``, slash direction, and duplicate separators
    do not hide conflicts.  Repeated mentions within one result are not conflicts.
    Failed/cancelled results still count if they honestly report changes.
    """
    claims: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(results):
        if isinstance(raw, BaseException):
            continue
        if isinstance(raw, SubagentResult):
            result = raw
            files_changed = result.files_changed
            task_id = result.task_id or f"result-{index}"
        elif isinstance(raw, Mapping):
            files_changed = _string_list(raw.get("files_changed", []))
            task_id = str(raw.get("task_id") or raw.get("id") or f"result-{index}")
        else:  # pragma: no cover - defensive
            continue
        per_task_seen: set[str] = set()
        for changed_file in files_changed:
            key = normalize_changed_path(changed_file, root=root, case_sensitive=case_sensitive)
            if not key or key in per_task_seen:
                continue
            per_task_seen.add(key)
            entry = claims.setdefault(
                key,
                {"file": _display_changed_path(changed_file, root=root), "task_ids": []},
            )
            if task_id not in entry["task_ids"]:
                entry["task_ids"].append(task_id)
    conflicts = [
        SubagentConflict(file=entry["file"], task_ids=list(entry["task_ids"]))
        for entry in claims.values()
        if len(entry["task_ids"]) > 1
    ]
    return sorted(conflicts, key=lambda conflict: conflict.file)


detect_file_conflicts = detect_conflicts
detect_files_changed_conflicts = detect_conflicts


def _ordered_unique(items: Iterable[Any], *, key: Callable[[Any], str] | None = None) -> list[Any]:
    seen: set[str] = set()
    output: list[Any] = []
    for item in items:
        marker = key(item) if key else _stringify(item)
        if marker in seen:
            continue
        seen.add(marker)
        output.append(item)
    return output


@dataclass
class MergedSubagentResult:
    """Merged output across parallel results, retaining conflicts and provenance."""

    summary: str = ""
    files_read: list[str] = field(default_factory=list)
    files_changed: list[str] = field(default_factory=list)
    commands_run: list[str] = field(default_factory=list)
    tests: list[str] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    confidence: float = 0.0
    artifacts: list[str] = field(default_factory=list)
    conflicts: list[SubagentConflict] = field(default_factory=list)
    results: list[SubagentResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "summary": self.summary,
            "files_read": list(self.files_read),
            "files_changed": list(self.files_changed),
            "commands_run": list(self.commands_run),
            "tests": list(self.tests),
            "findings": list(self.findings),
            "blockers": list(self.blockers),
            "confidence": self.confidence,
            "artifacts": list(self.artifacts),
            "conflicts": [conflict.to_dict() for conflict in self.conflicts],
            "results": [result.to_dict() for result in self.results],
        }
        return data


def merge_results(
    results: Iterable[SubagentResult | Mapping[str, Any] | BaseException],
    *,
    root: str | os.PathLike[str] | None = None,
    case_sensitive: bool | None = None,
    include_task_prefix: bool = False,  # retained for callers; output preserves evidence verbatim
) -> MergedSubagentResult:
    """Merge result schemas, de-duplicate output, preserve findings, and detect conflicts.

    Summaries are concatenated under per-task headings.  Lists are merged in first-
    seen order and de-duplicated.  Conflict messages are appended to ``blockers``
    while remaining available as structured ``conflicts``.  Confidence is the mean
    reported confidence across results; failed/cancelled results normally contribute
    zero because they initialize confidence to zero.  No files are changed and no
    automatic conflict resolution is attempted.
    """
    normalized: list[SubagentResult] = []
    for index, raw in enumerate(results):
        if isinstance(raw, BaseException):
            normalized.append(
                _failed_result(task_id=f"result-{index}", role="", error=_format_exception(raw), exception=raw)
            )
            continue
        if isinstance(raw, SubagentResult):
            item = _clone_result(raw)
        elif isinstance(raw, Mapping):
            item = SubagentResult.from_mapping(raw, task_id=raw.get("task_id", f"result-{index}"))
        else:  # pragma: no cover - defensive
            item = SubagentResult(summary=str(raw), task_id=f"result-{index}")
        if not item.task_id:
            item.task_id = f"result-{index}"
        normalized.append(item)

    if not normalized:
        return MergedSubagentResult()

    summaries: list[str] = []
    for index, result in enumerate(normalized, start=1):
        title = result.task_id or result.role or f"result-{index}"
        body = result.summary.strip()
        if not body and result.error:
            body = "Failed: " + result.error
        if body:
            summaries.append(f"### {title}\n\n{body}")

    files_read = _ordered_unique(file for result in normalized for file in result.files_read)
    files_changed = _ordered_unique(file for result in normalized for file in result.files_changed)
    commands_run = _ordered_unique(command for result in normalized for command in result.commands_run)
    tests = _ordered_unique(test for result in normalized for test in result.tests)
    findings = _ordered_unique(finding for result in normalized for finding in result.findings)
    blockers = _ordered_unique(blocker for result in normalized for blocker in result.blockers)
    artifacts = _ordered_unique(artifact for result in normalized for artifact in result.artifacts)
    conflicts = detect_conflicts(normalized, root=root, case_sensitive=case_sensitive)
    for conflict in conflicts:
        blockers.append(
            f"Conflict: {conflict.file} was changed by multiple agents: {', '.join(conflict.task_ids)}"
        )
    confidence = _clamp_confidence(sum(result.confidence for result in normalized) / len(normalized))
    return MergedSubagentResult(
        summary="\n\n".join(summaries),
        files_read=[str(item) for item in files_read],
        files_changed=[str(item) for item in files_changed],
        commands_run=[str(item) for item in commands_run],
        tests=[str(item) for item in tests],
        findings=[str(item) for item in findings],
        blockers=[str(item) for item in blockers],
        confidence=confidence,
        artifacts=[str(item) for item in artifacts],
        conflicts=conflicts,
        results=normalized,
    )


merge_subagent_results = merge_results


# ---------------------------------------------------------------------------
# Tracked manager
# ---------------------------------------------------------------------------

@dataclass
class SubagentSnapshot:
    id: str
    name: str | None
    role: str
    state: SubagentState
    prompt: str
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    attempts: int = 0
    error: str | None = None
    result: SubagentResult | None = None
    workspace_partition: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    progress_events: list[SubagentProgress] = field(default_factory=list)

    @property
    def task_id(self) -> str:
        return self.id

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task_id": self.id,
            "name": self.name,
            "role": self.role,
            "state": self.state.value,
            "prompt": self.prompt,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "attempts": self.attempts,
            "error": self.error,
            "result": self.result.to_dict() if self.result else None,
            "workspace_partition": list(self.workspace_partition),
            "depends_on": list(self.depends_on),
            "metadata": dict(self.metadata),
            "progress_events": list(self.progress_events),
        }


@dataclass
class _TrackedSubagent:
    id: str
    task: SubagentTask
    role: SubagentRole
    created_at: float
    state: SubagentState = SubagentState.PENDING
    result: SubagentResult | None = None
    error: str | None = None
    attempts: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    asyncio_task: asyncio.Task[Any] | None = None
    cancel_requested: bool = False
    progress_events: list[SubagentProgress] = field(default_factory=list)
    started_monotonic: float | None = None

    def snapshot(self) -> SubagentSnapshot:
        return SubagentSnapshot(
            id=self.id,
            name=self.task.name,
            role=self.role.name,
            state=self.state,
            prompt=self.task.prompt,
            created_at=self.created_at,
            started_at=self.started_at,
            finished_at=self.finished_at,
            attempts=self.attempts,
            error=self.error,
            result=_clone_result(self.result) if self.result else None,
            workspace_partition=list(self.task.workspace_partition),
            depends_on=list(self.task.depends_on),
            metadata=dict(self.task.metadata),
            progress_events=list(self.progress_events),
        )


class SubagentManager:
    """Manage many independent in-process asyncio subagents.

    Every task and retry receives a fresh message list and private context.  The
    manager stores only per-task bookkeeping/results, never a shared conversation.
    ``shared_context`` is deep-copied once per invocation and exposed read-only where
    Python can enforce it; runners remain responsible for not mutating nested data.

    ``runner`` is an injected async callable receiving :class:`SubagentRequest`.
    Returning ``SubagentResult``, ``str``, or a result mapping is supported.  No
    provider SDK or external agent harness is imported or called.
    """

    def __init__(
        self,
        runner: AsyncRunner | None = None,
        *,
        config: SubagentConfig | None = None,
        concurrency: int | None = None,
        timeout_seconds: float | None | object = _UNSET,
        retries: int | None = None,
        retry_backoff_seconds: float | None = None,
        shared_context: Any = _UNSET,
        on_progress: ProgressCallback | None = None,
        progress_callbacks: Sequence[ProgressCallback] | None = None,
        cleanup_callbacks: Sequence[CleanupCallback] | None = None,
        return_exceptions: bool | None = None,
        workspace_root: str | os.PathLike[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        base = config or SubagentConfig(runner=runner)
        self.config = base
        self.runner = runner if runner is not None else base.runner
        self.concurrency = int(concurrency if concurrency is not None else base.concurrency)
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        self.timeout_seconds = base.timeout_seconds if timeout_seconds is _UNSET else timeout_seconds  # type: ignore[assignment]
        if self.timeout_seconds is not None and float(self.timeout_seconds) <= 0:
            raise ValueError("timeout_seconds must be positive or None")
        self.retries = int(retries if retries is not None else base.retries)
        if self.retries < 0:
            raise ValueError("retries must be >= 0")
        self.retry_backoff_seconds = float(retry_backoff_seconds if retry_backoff_seconds is not None else base.retry_backoff_seconds)
        self.shared_context = base.shared_context if shared_context is _UNSET else shared_context
        self.return_exceptions = base.return_exceptions if return_exceptions is None else return_exceptions
        self.workspace_root = workspace_root if workspace_root is not None else base.workspace_root
        self.metadata = {**base.metadata, **dict(metadata or {})}
        self._progress_callbacks: list[ProgressCallback] = [*base.progress_callbacks, *(progress_callbacks or [])]
        if base.on_progress is not None:
            self._progress_callbacks.append(base.on_progress)
        if on_progress is not None:
            self._progress_callbacks.append(on_progress)
        self._cleanup_callbacks: list[CleanupCallback] = [*base.cleanup_callbacks, *(cleanup_callbacks or [])]
        self._tasks: dict[str, _TrackedSubagent] = {}
        self._names: dict[str, str] = {}
        self._semaphore: asyncio.Semaphore | None = None
        self._closed = False

    # -- progress -------------------------------------------------------
    def add_progress_callback(self, callback: ProgressCallback) -> None:
        self._progress_callbacks.append(callback)

    def remove_progress_callback(self, callback: ProgressCallback) -> bool:
        if callback not in self._progress_callbacks:
            return False
        self._progress_callbacks.remove(callback)
        return True

    on_progress = add_progress_callback  # concise alias; removal uses remove_progress_callback

    async def _emit(
        self,
        tracked: _TrackedSubagent,
        event: str,
        *,
        message: str = "",
        attempt: int = 0,
        error: str | None = None,
        result: SubagentResult | None = None,
        changed_approach_recommendation: str | None = None,
        callbacks: Sequence[ProgressCallback] | None = None,
    ) -> None:
        progress = SubagentProgress(
            task_id=tracked.id,
            event=event,
            state=tracked.state,
            role=tracked.role.name,
            message=message,
            attempt=attempt or tracked.attempts,
            error=error,
            result=_clone_result(result) if result else None,
            changed_approach_recommendation=changed_approach_recommendation,
            metadata=dict(tracked.task.metadata),
        )
        tracked.progress_events.append(progress)
        all_callbacks = [*self._progress_callbacks, *(callbacks or [])]
        for callback in all_callbacks:
            try:
                outcome = callback(progress)
                if inspect.isawaitable(outcome):
                    await outcome
            except asyncio.CancelledError:
                # A progress callback must not silently cancel the subagent unless the
                # subagent itself was cancelled; report callback cancellation separately.
                continue
            except Exception:
                # Progress rendering/reporting must not change task semantics.
                continue

    # -- registration ---------------------------------------------------
    def _coerce_task(self, task: SubagentTask | str | Mapping[str, Any]) -> SubagentTask:
        if isinstance(task, SubagentTask):
            # Copy to keep caller-owned tasks and per-run conversation/context separate.
            cloned = copy.deepcopy(task)
            cloned.metadata = dict(task.metadata)
            return cloned
        if isinstance(task, str):
            return SubagentTask(prompt=task)
        if isinstance(task, Mapping):
            data = dict(task)
            if "prompt" not in data and "instruction" in data:
                data["prompt"] = data.pop("instruction")
            if "id" not in data and "task_id" in data:
                data["id"] = data.pop("task_id")
            if "depends_on" not in data and "dependencies" in data:
                data["depends_on"] = data.pop("dependencies")
            return SubagentTask(**data)
        raise TypeError("tasks must be SubagentTask, string prompt, or mapping")

    def _new_id(self, requested: str | None = None) -> str:
        if requested:
            if requested in self._tasks:
                raise ValueError(f"duplicate subagent task id: {requested}")
            return requested
        while True:
            candidate = f"task-{uuid.uuid4().hex}"
            if candidate not in self._tasks:
                return candidate

    def _register(self, task: SubagentTask) -> _TrackedSubagent:
        task_id = self._new_id(task.id)
        task.id = task_id
        role = get_role(task.role)
        tracked = _TrackedSubagent(id=task_id, task=task, role=role, created_at=time.time())
        self._tasks[task_id] = tracked
        if task.name:
            self._names[task.name] = task_id
        return tracked

    def _sem(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.concurrency)
        return self._semaphore

    # -- execution ------------------------------------------------------
    def _effective_retries(self, task: SubagentTask) -> int:
        value = task.retries if task.retries is not None else self.retries
        if int(value) < 0:
            raise ValueError("retries must be >= 0")
        return int(value)

    def _effective_timeout(self, task: SubagentTask) -> float | None:
        value = task.timeout_seconds if task.timeout_seconds is not None else self.timeout_seconds
        if value is None:
            return None
        value = float(value)
        if value <= 0:
            raise ValueError("timeout_seconds must be positive or None")
        return value

    async def _invoke(self, runner: AsyncRunner | None, request: SubagentRequest) -> Any:
        if runner is None:
            raise SubagentError(
                "No async runner configured. Pass runner=...; Pyter's synchronous Agent "
                "is not called implicitly. Integration must adapt a provider to SubagentRequest."
            )
        outcome = runner(request)
        if not inspect.isawaitable(outcome):
            raise TypeError("Subagent runner must be async / return an awaitable")
        return await outcome

    async def _run_one(
        self,
        tracked: _TrackedSubagent,
        *,
        runner: AsyncRunner | None,
        shared_context: Any = None,
        dependency_results: Mapping[str, SubagentResult] | None = None,
        progress_callbacks: Sequence[ProgressCallback] | None = None,
    ) -> SubagentResult:
        task = tracked.task
        role = tracked.role
        max_attempts = 1 + self._effective_retries(task)
        timeout_seconds = self._effective_timeout(task)
        started_monotonic = time.monotonic()
        previous_error: str | None = None
        previous_result: SubagentResult | None = None
        recommendation: str | None = None
        system_prompt = role_system_prompt(
            role,
            extra_instructions=task.system_prompt_extra,
            workspace_partition=task.workspace_partition,
        )
        # Read-only snapshot per *task*, not per shared conversation.  Each attempt
        # receives its own freshly rendered messages and request object.
        read_only_shared = _read_only_copy(shared_context)
        read_only_dependencies = MappingProxyType(dict(dependency_results or {}))
        metadata = {**self.metadata, **task.metadata, "role_read_only": role.read_only}

        for attempt in range(1, max_attempts + 1):
            tracked.attempts = attempt
            await self._emit(
                tracked,
                "attempt_started",
                message=f"attempt {attempt}/{max_attempts}",
                attempt=attempt,
                callbacks=progress_callbacks,
            )
            messages = _fresh_messages(
                task=copy.deepcopy(task),
                system_prompt=system_prompt,
                shared_context=read_only_shared,
                attempt=attempt,
                max_attempts=max_attempts,
                changed_approach_recommendation=recommendation,
                previous_error=previous_error,
                previous_result=previous_result,
                dependency_results=read_only_dependencies,
            )
            request = SubagentRequest(
                task_id=tracked.id,
                task=copy.deepcopy(task),
                role=role,
                system_prompt=system_prompt,
                messages=messages,
                prompt=task.prompt,
                shared_context=read_only_shared,
                workspace_partition=tuple(task.workspace_partition),
                dependency_results=read_only_dependencies,
                attempt=attempt,
                max_attempts=max_attempts,
                changed_approach_recommendation=recommendation if attempt > 1 else None,
                previous_error=previous_error,
                previous_result=_clone_result(previous_result) if previous_result else None,
                timeout_seconds=timeout_seconds,
                metadata=metadata,
            )

            try:
                if timeout_seconds is None:
                    raw = await self._invoke(runner, request)
                else:
                    raw = await asyncio.wait_for(self._invoke(runner, request), timeout=timeout_seconds)
                result = _normalize_result(
                    raw,
                    task_id=tracked.id,
                    role=role.name,
                    attempts=attempt,
                    duration_seconds=time.monotonic() - started_monotonic,
                )
                result.attempts = attempt
                result.duration_seconds = time.monotonic() - started_monotonic
                result.task_id = tracked.id
                if not result.role:
                    result.role = role.name
            except asyncio.CancelledError:
                raise
            except (asyncio.TimeoutError, TimeoutError) as exc:
                error_text = f"timed out after {timeout_seconds}s" if timeout_seconds is not None else _format_exception(exc)
                recommendation = recommend_changed_approach(exc, attempt=attempt, task=task, result=previous_result)
                previous_error = error_text
                previous_result = None
                if attempt < max_attempts:
                    await self._emit(
                        tracked,
                        "retrying",
                        message="timeout; retry with changed approach",
                        attempt=attempt,
                        error=error_text,
                        changed_approach_recommendation=recommendation,
                        callbacks=progress_callbacks,
                    )
                    if self.retry_backoff_seconds:
                        await asyncio.sleep(self.retry_backoff_seconds)
                    continue
                return _failed_result(
                    task_id=tracked.id,
                    role=role.name,
                    error=error_text,
                    state=SubagentState.TIMED_OUT,
                    attempts=attempt,
                    duration_seconds=time.monotonic() - started_monotonic,
                    recommendation=recommendation,
                    exception=exc,
                )
            except Exception as exc:
                error_text = _format_exception(exc)
                recommendation = recommend_changed_approach(exc, attempt=attempt, task=task, result=previous_result)
                previous_error = error_text
                previous_result = None
                if attempt < max_attempts:
                    await self._emit(
                        tracked,
                        "retrying",
                        message="exception; retry with changed approach",
                        attempt=attempt,
                        error=error_text,
                        changed_approach_recommendation=recommendation,
                        callbacks=progress_callbacks,
                    )
                    if self.retry_backoff_seconds:
                        await asyncio.sleep(self.retry_backoff_seconds)
                    continue
                return _failed_result(
                    task_id=tracked.id,
                    role=role.name,
                    error=error_text,
                    attempts=attempt,
                    duration_seconds=time.monotonic() - started_monotonic,
                    recommendation=recommendation,
                    exception=exc,
                )

            await self._emit(tracked, "attempt_completed", attempt=attempt, result=result, callbacks=progress_callbacks)

            if result.state in (SubagentState.FAILED, SubagentState.TIMED_OUT):
                error_text = (
                    result.error
                    or result.summary
                    or (result.blockers[0] if result.blockers else "")
                    or "subagent failed"
                )
                recommendation = recommend_changed_approach(error_text, attempt=attempt, task=task, result=result)
                previous_error = error_text
                previous_result = result
                if attempt < max_attempts:
                    await self._emit(
                        tracked,
                        "retrying",
                        message="failed result; retry with changed approach",
                        attempt=attempt,
                        error=error_text,
                        result=result,
                        changed_approach_recommendation=recommendation,
                        callbacks=progress_callbacks,
                    )
                    if self.retry_backoff_seconds:
                        await asyncio.sleep(self.retry_backoff_seconds)
                    continue
                result.changed_approach_recommendation = result.changed_approach_recommendation or recommendation
                if recommendation and not any(recommendation in blocker for blocker in result.blockers):
                    result.blockers.append("Changed approach recommendation: " + recommendation)
                result.error = result.error or error_text
                return result

            if result.state == SubagentState.CANCELLED:
                return result
            if result.state == SubagentState.SKIPPED:
                return result
            result.state = SubagentState.COMPLETED if result.state == SubagentState.COMPLETED else result.state
            return result

        # Defensive; the loop always returns or raises.
        return _failed_result(  # pragma: no cover
            task_id=tracked.id,
            role=role.name,
            error="retry loop exhausted",
            attempts=max_attempts,
            recommendation=recommend_changed_approach("retry loop exhausted", attempt=max_attempts, task=task),
        )

    async def _cleanup_task(
        self,
        tracked: _TrackedSubagent,
        result: SubagentResult,
        *,
        callbacks: Sequence[CleanupCallback] | None = None,
        progress_callbacks: Sequence[ProgressCallback] | None = None,
    ) -> None:
        cleanup_callbacks = [*self._cleanup_callbacks, *(callbacks or [])]
        if tracked.task.cleanup is not None:
            cleanup_callbacks.append(tracked.task.cleanup)
        for callback in cleanup_callbacks:
            try:
                outcome = callback(_clone_result(result))
                if inspect.isawaitable(outcome):
                    await outcome
            except asyncio.CancelledError:
                try:
                    await self._emit(tracked, "cleanup_failed", error="cleanup cancelled", result=result, callbacks=progress_callbacks)
                except asyncio.CancelledError:
                    pass
            except Exception as exc:
                try:
                    await self._emit(tracked, "cleanup_failed", error=_format_exception(exc), result=result, callbacks=progress_callbacks)
                except asyncio.CancelledError:
                    pass
                except Exception:
                    pass
        try:
            await self._emit(tracked, "cleanup", message="task context cleaned up", result=result, callbacks=progress_callbacks)
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def _execute_tracked(
        self,
        tracked: _TrackedSubagent,
        *,
        runner: AsyncRunner | None,
        semaphore: asyncio.Semaphore,
        shared_context: Any = None,
        dependency_results: Mapping[str, SubagentResult] | None = None,
        progress_callbacks: Sequence[ProgressCallback] | None = None,
        cleanup_callbacks: Sequence[CleanupCallback] | None = None,
    ) -> SubagentResult:
        result: SubagentResult
        try:
            async with semaphore:
                tracked.state = SubagentState.RUNNING
                tracked.started_at = time.time()
                tracked.started_monotonic = time.monotonic()
                await self._emit(tracked, "started", message="subagent started", callbacks=progress_callbacks)
                result = await self._run_one(
                    tracked,
                    runner=runner,
                    shared_context=shared_context,
                    dependency_results=dependency_results,
                    progress_callbacks=progress_callbacks,
                )
                tracked.result = result
                tracked.state = result.state
                tracked.error = result.error
                tracked.finished_at = time.time()
                event = "completed" if result.state == SubagentState.COMPLETED else result.state.value
                await self._emit(
                    tracked,
                    event,
                    message=result.summary or result.error or "",
                    error=result.error,
                    result=result,
                    callbacks=progress_callbacks,
                )
                return result
        except asyncio.CancelledError as exc:
            result = _cancelled_result(
                task_id=tracked.id,
                role=tracked.role.name,
                attempts=tracked.attempts,
                message="cancelled" if tracked.cancel_requested else "cancelled by caller",
            )
            result.exception = exc
            tracked.result = result
            tracked.state = SubagentState.CANCELLED
            tracked.error = result.error
            tracked.finished_at = time.time()
            try:
                await self._emit(tracked, "cancelled", error=result.error, result=result, callbacks=progress_callbacks)
            except asyncio.CancelledError:
                pass
            return result
        except Exception as exc:
            error_text = _format_exception(exc)
            recommendation = recommend_changed_approach(exc, attempt=max(1, tracked.attempts), task=tracked.task)
            result = _failed_result(
                task_id=tracked.id,
                role=tracked.role.name,
                error=error_text,
                attempts=max(1, tracked.attempts),
                recommendation=recommendation,
                exception=exc,
            )
            tracked.result = result
            tracked.state = SubagentState.FAILED
            tracked.error = error_text
            tracked.finished_at = time.time()
            try:
                await self._emit(tracked, "failed", error=error_text, result=result, callbacks=progress_callbacks)
            except asyncio.CancelledError:
                pass
            return result
        finally:
            # Per-task context is caller-owned after a deep copy; no shared conversation
            # remains in `messages`.  Run registered cleanup hooks on every exit path.
            try:
                cleanup_result = tracked.result or _failed_result(
                    task_id=tracked.id,
                    role=tracked.role.name,
                    error="task exited without result",
                )
                await asyncio.shield(self._cleanup_task(tracked, cleanup_result, callbacks=cleanup_callbacks, progress_callbacks=progress_callbacks))
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    async def _execute_with_dependencies(
        self,
        tracked: _TrackedSubagent,
        *,
        tracked_map: Mapping[str, _TrackedSubagent],
        runner: AsyncRunner | None,
        semaphore: asyncio.Semaphore,
        shared_context: Any = None,
        progress_callbacks: Sequence[ProgressCallback] | None = None,
        cleanup_callbacks: Sequence[CleanupCallback] | None = None,
    ) -> SubagentResult:
        task_id = tracked.id
        role_name = tracked.role.name
        try:
            dependency_results: dict[str, SubagentResult] = {}
            failed_dependencies: list[str] = []
            for dependency_id in tracked.task.depends_on:
                dependency = tracked_map.get(dependency_id)
                if dependency is None or dependency.asyncio_task is None:
                    failed_dependencies.append(f"unknown or unscheduled dependency: {dependency_id}")
                    continue
                dependency_result = await dependency.asyncio_task
                if isinstance(dependency_result, BaseException):  # defensive
                    failed_dependencies.append(f"{dependency_id}: {_format_exception(dependency_result)}")
                    continue
                dependency_results[dependency_id] = dependency_result
                if dependency_result.state != SubagentState.COMPLETED:
                    failed_dependencies.append(
                        f"dependency {dependency_id} ended {dependency_result.state.value}: {dependency_result.error or dependency_result.summary}"
                    )
            if failed_dependencies:
                message = "; ".join(failed_dependencies)
                result = _skipped_result(
                    task_id=task_id,
                    role=role_name,
                    message="skipped because dependencies did not complete: " + message,
                    attempts=0,
                )
                tracked.result = result
                tracked.state = SubagentState.SKIPPED
                tracked.error = result.error
                tracked.finished_at = time.time()
                await self._emit(tracked, "skipped", error=result.error, result=result, callbacks=progress_callbacks)
                try:
                    await self._cleanup_task(tracked, result, callbacks=cleanup_callbacks, progress_callbacks=progress_callbacks)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass
                return result
            return await self._execute_tracked(
                tracked,
                runner=runner,
                semaphore=semaphore,
                shared_context=shared_context,
                dependency_results=dependency_results,
                progress_callbacks=progress_callbacks,
                cleanup_callbacks=cleanup_callbacks,
            )
        except asyncio.CancelledError as exc:
            result = _cancelled_result(task_id=task_id, role=role_name, attempts=tracked.attempts)
            result.exception = exc
            tracked.result = result
            tracked.state = SubagentState.CANCELLED
            tracked.error = result.error
            tracked.finished_at = time.time()
            try:
                await self._emit(tracked, "cancelled", error=result.error, result=result, callbacks=progress_callbacks)
                await self._cleanup_task(tracked, result, callbacks=cleanup_callbacks, progress_callbacks=progress_callbacks)
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
            return result

    # -- scheduling -----------------------------------------------------
    def spawn(
        self,
        task: SubagentTask | str | Mapping[str, Any],
        *,
        runner: AsyncRunner | None = None,
        shared_context: Any = _UNSET,
        on_progress: ProgressCallback | None = None,
        progress_callbacks: Sequence[ProgressCallback] | None = None,
        cleanup_callbacks: Sequence[CleanupCallback] | None = None,
        semaphore: asyncio.Semaphore | None = None,
    ) -> str:
        """Start an independent tracked task and return its id immediately.

        Requires a running event loop.  ``depends_on`` entries may refer to ids or
        names of tasks already registered.  Use :meth:`run_parallel` for dependency
        graphs that need topological scheduling.
        """
        cloned = self._coerce_task(task)
        tracked = self._register(cloned)
        tracked.state = SubagentState.QUEUED
        tracked_map = self._tasks
        # Resolve `name` references to ids for already registered tasks.
        resolved_dependencies: list[str] = []
        for dependency in tracked.task.depends_on:
            resolved_dependencies.append(self._names.get(dependency, dependency))
        tracked.task.depends_on = resolved_dependencies
        callbacks = [*(progress_callbacks or [])]
        if on_progress is not None:
            callbacks.append(on_progress)
        actual_shared_context = self.shared_context if shared_context is _UNSET else shared_context
        actual_runner = runner if runner is not None else self.runner
        actual_semaphore = semaphore or self._sem()
        asyncio_task = asyncio.create_task(
            self._execute_with_dependencies(
                tracked,
                tracked_map=tracked_map,
                runner=actual_runner,
                semaphore=actual_semaphore,
                shared_context=actual_shared_context,
                progress_callbacks=callbacks,
                cleanup_callbacks=list(cleanup_callbacks or []),
            ),
            name=f"pyter-subagent-{tracked.id}",
        )
        tracked.asyncio_task = asyncio_task
        return tracked.id

    async def join(
        self,
        task_id: str | Iterable[str] | None = None,
        *,
        timeout: float | None = None,
        return_exceptions: bool = True,
    ) -> Any:
        """Wait for one task, a set of tasks, or all tasks; return SubagentResult(s)."""
        if task_id is None:
            ids = list(self._tasks)
            single = False
        elif isinstance(task_id, str):
            ids = [task_id]
            single = True
        else:
            ids = list(task_id)
            single = False
        for id_ in ids:
            if id_ not in self._tasks:
                raise KeyError(f"unknown subagent task id: {id_}")
        if not ids:
            return [] if not single else None

        async def wait_one(id_: str) -> SubagentResult:
            tracked = self._tasks[id_]
            if tracked.asyncio_task is None:
                if tracked.result is not None:
                    return tracked.result
                raise SubagentError(f"task has not been started: {id_}")
            try:
                if timeout is None:
                    result = await asyncio.shield(tracked.asyncio_task)
                else:
                    result = await asyncio.wait_for(asyncio.shield(tracked.asyncio_task), timeout=timeout)
            except asyncio.TimeoutError as exc:
                if return_exceptions:
                    return _failed_result(task_id=id_, role=tracked.role.name, error="join timed out", state=SubagentState.TIMED_OUT, exception=exc)
                raise
            if isinstance(result, SubagentResult):
                return result
            if isinstance(result, BaseException):  # defensive
                if return_exceptions:
                    return _failed_result(task_id=id_, role=tracked.role.name, error=_format_exception(result), exception=result)
                raise result
            return _normalize_result(result, task_id=id_, role=tracked.role.name)

        async def gather() -> list[SubagentResult]:
            if return_exceptions:
                raw_results = await asyncio.gather(*(wait_one(id_) for id_ in ids), return_exceptions=True)
                output: list[SubagentResult] = []
                for index, raw in enumerate(raw_results):
                    if isinstance(raw, SubagentResult):
                        output.append(raw)
                    elif isinstance(raw, BaseException):
                        tracked = self._tasks.get(ids[index])
                        output.append(
                            _failed_result(
                                task_id=ids[index],
                                role=tracked.role.name if tracked else "",
                                error=_format_exception(raw),
                                exception=raw,
                            )
                        )
                    else:
                        output.append(_normalize_result(raw, task_id=ids[index], role=""))
                return output
            return list(await asyncio.gather(*(wait_one(id_) for id_ in ids)))

        if timeout is None:
            results = await gather()
        else:
            # `wait_one` applies per-task timeout; no extra outer timeout, so one
            # slow task does not prevent already completed results from returning.
            results = await gather()
        return results[0] if single else results

    def cancel(self, task_id: str) -> bool:
        """Request cancellation for a pending/running task.  Returns whether cancel was requested."""
        tracked = self._tasks.get(task_id)
        if tracked is None:
            raise KeyError(f"unknown subagent task id: {task_id}")
        if tracked.asyncio_task is None:
            tracked.cancel_requested = True
            tracked.state = SubagentState.CANCELLED
            tracked.result = _cancelled_result(task_id=task_id, role=tracked.role.name, attempts=tracked.attempts)
            tracked.error = tracked.result.error
            tracked.finished_at = time.time()
            return False
        if tracked.asyncio_task.done():
            return False
        tracked.cancel_requested = True
        tracked.state = SubagentState.CANCELLED  # reflect requested cancellation; result is finalized on join
        return bool(tracked.asyncio_task.cancel())

    cancel_task = cancel

    def result(self, task_id: str, *, default: SubagentResult | None = None) -> SubagentResult | None:
        """Return a completed result, or ``default``/``None`` while pending.

        Unknown ids raise ``KeyError``.  This is a synchronous result accessor;
        use :meth:`join` to wait.
        """
        tracked = self._tasks.get(task_id)
        if tracked is None:
            raise KeyError(f"unknown subagent task id: {task_id}")
        return _clone_result(tracked.result) if tracked.result is not None else default

    def list(self, *, state: SubagentState | str | None = None, role: str | None = None) -> list[SubagentSnapshot]:
        """List per-task snapshots; optionally filter by state and/or role."""
        if isinstance(state, str):
            state = _coerce_state(state, SubagentState.PENDING)
        snapshots = [tracked.snapshot() for tracked in self._tasks.values()]
        if state is not None:
            snapshots = [snapshot for snapshot in snapshots if snapshot.state == state]
        if role is not None:
            snapshots = [snapshot for snapshot in snapshots if snapshot.role == role]
        return sorted(snapshots, key=lambda snapshot: snapshot.created_at)

    def get(self, task_id: str) -> SubagentSnapshot | None:
        tracked = self._tasks.get(task_id)
        return tracked.snapshot() if tracked else None

    # -- top-level parallel API ----------------------------------------
    async def run_parallel(
        self,
        tasks: Iterable[SubagentTask | str | Mapping[str, Any]],
        concurrency: int = 8,
        return_exceptions: bool = True,
        *,
        shared_context: Any = _UNSET,
        runner: AsyncRunner | None = None,
        timeout_seconds: float | None = None,
        retries: int | None = None,
        on_progress: ProgressCallback | None = None,
        progress_callbacks: Sequence[ProgressCallback] | None = None,
        cleanup_callbacks: Sequence[CleanupCallback] | None = None,
    ) -> list[SubagentResult]:
        """Run independent tasks concurrently with a per-call semaphore.

        * ``concurrency`` caps *active runners*, not merely task creation.  It must
          be >= 1.  Defaults to 8.  Tasks waiting on dependencies hold no permit.
        * ``return_exceptions=True`` converts runner exceptions, timeouts, cancelled
          tasks, and failed results into per-task results while preserving successes.
          With ``False``, the first failed/cancelled/timed-out/skipped task raises;
          runner exceptions are re-raised when possible; other failures raise
          :class:`SubagentError`; cancellation raises :class:`asyncio.CancelledError`.
        * Every task/attempt gets fresh messages and private context.  ``shared_context``
          overrides configured shared read-only context for this call.  It is copied;
          no mutable conversation is shared.  Dependency outputs are read-only inputs.
        * ``timeout_seconds`` overrides per-attempt timeout only when supplied;
          per-task ``timeout_seconds`` takes precedence.  Retry counts come from
          per-task ``retries`` or manager config; ``retries`` overrides manager
          defaults for this call when supplied.  Retry attempts include a changed-
          approach recommendation.  Timeouts/cancellation are cleaned up.
        * Unknown dependencies and dependency cycles are rejected before any task
          starts.  A task whose dependency did not complete is ``SKIPPED`` (or raises
          when ``return_exceptions=False``).
        * ``on_progress``/``progress_callbacks`` receive :class:`SubagentProgress`.
          Callbacks may be sync or async and callback failures do not change results.
        * Registered per-task/manager ``cleanup`` callbacks run on every exit.  Task
          records remain available for inspection unless :meth:`cleanup` is called.

        Note: concurrency limits in-process async runners; it cannot make a runner's
        internal tools thread-safe.  Shared files require disjoint partitions and
        external enforcement.  ``NO_SHARED_MODIFICATIONS`` does not itself sandbox.
        """
        if int(concurrency) < 1:
            raise ValueError("concurrency must be >= 1")
        concurrency = int(concurrency)
        if timeout_seconds is not None and float(timeout_seconds) <= 0:
            raise ValueError("timeout_seconds must be positive or None")
        if retries is not None and int(retries) < 0:
            raise ValueError("retries must be >= 0")

        raw_tasks = [self._coerce_task(item) for item in tasks]
        if not raw_tasks:
            return []
        normalized_tasks = _normalize_task_graph(raw_tasks)
        actual_shared_context = self.shared_context if shared_context is _UNSET else shared_context
        actual_shared_context = _read_only_copy(actual_shared_context)
        actual_runner = runner if runner is not None else self.runner
        extra_callbacks = [*(progress_callbacks or [])]
        if on_progress is not None:
            extra_callbacks.append(on_progress)
        actual_cleanup_callbacks = list(cleanup_callbacks or [])
        semaphore = asyncio.Semaphore(concurrency)

        tracked_list = [self._register(copy.deepcopy(task)) for task in normalized_tasks]
        tracked_map = {tracked.id: tracked for tracked in tracked_list}
        # Re-resolve references after all ids/names are known.  _normalize_task_graph
        # normally did this; retain name mappings across explicit ids/names.
        name_to_id = {tracked.task.name: tracked.id for tracked in tracked_list if tracked.task.name}
        for tracked in tracked_list:
            tracked.task.depends_on = [name_to_id.get(dep, dep) for dep in tracked.task.depends_on]

        # Apply call-level retry defaults only where a task did not explicitly choose.
        saved_retries = self.retries
        if retries is not None:
            self.retries = int(retries)
        saved_timeout = self.timeout_seconds
        if timeout_seconds is not None:
            self.timeout_seconds = float(timeout_seconds)
        try:
            _check_dependency_cycles({tracked.id: list(tracked.task.depends_on) for tracked in tracked_list})
            asyncio_tasks: list[asyncio.Task[SubagentResult]] = []
            for tracked in tracked_list:
                tracked.state = SubagentState.QUEUED
                asyncio_task = asyncio.create_task(
                    self._execute_with_dependencies(
                        tracked,
                        tracked_map=tracked_map,
                        runner=actual_runner,
                        semaphore=semaphore,
                        shared_context=actual_shared_context,
                        progress_callbacks=extra_callbacks,
                        cleanup_callbacks=actual_cleanup_callbacks,
                    ),
                    name=f"pyter-subagent-{tracked.id}",
                )
                tracked.asyncio_task = asyncio_task
                asyncio_tasks.append(asyncio_task)

            try:
                raw_results = await asyncio.gather(*asyncio_tasks, return_exceptions=True)
            except asyncio.CancelledError:
                for asyncio_task in asyncio_tasks:
                    asyncio_task.cancel()
                await asyncio.gather(*asyncio_tasks, return_exceptions=True)
                raise
        finally:
            if retries is not None:
                self.retries = saved_retries
            if timeout_seconds is not None:
                self.timeout_seconds = saved_timeout

        results: list[SubagentResult] = []
        for tracked, raw in zip(tracked_list, raw_results):
            if isinstance(raw, SubagentResult):
                result = raw
            elif isinstance(raw, BaseException):
                result = _failed_result(task_id=tracked.id, role=tracked.role.name, error=_format_exception(raw), exception=raw)
                tracked.result = result
                tracked.state = SubagentState.FAILED
                tracked.error = result.error
            else:
                result = _normalize_result(raw, task_id=tracked.id, role=tracked.role.name)
            results.append(result)

        if return_exceptions:
            return results
        _raise_first_failure(results)
        return results

    # -- cleanup --------------------------------------------------------
    async def cleanup(
        self,
        *,
        cancel: bool = True,
        clear: bool = False,
        close: bool = False,
    ) -> None:
        """Cancel pending work, await cleanup hooks, and optionally forget records.

        Completed per-task conversations are not retained; only bookkeeping/results
        remain until ``clear=True``.  Manager-level shared context is not mutated.
        """
        tasks = [tracked.asyncio_task for tracked in self._tasks.values() if tracked.asyncio_task is not None]
        pending = [task for task in tasks if task is not None and not task.done()]
        if cancel:
            for tracked in self._tasks.values():
                if tracked.asyncio_task is not None and not tracked.asyncio_task.done():
                    tracked.cancel_requested = True
                    tracked.asyncio_task.cancel()
        if pending or tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if clear:
            self._tasks.clear()
            self._names.clear()
        if close:
            self._closed = True

    async def aclose(self) -> None:
        await self.cleanup(cancel=True, clear=True, close=True)

    async def __aenter__(self) -> "SubagentManager":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.cleanup(cancel=True, clear=True, close=True)


def _check_dependency_cycles(graph: Mapping[str, Sequence[str]]) -> None:
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node: str, trail: list[str]) -> None:
        if node in visited:
            return
        if node in visiting:
            cycle = trail[trail.index(node) :] + [node] if node in trail else trail + [node]
            raise ValueError("dependency cycle detected: " + " -> ".join(cycle))
        visiting.add(node)
        for dependency in graph.get(node, ()):
            visit(dependency, [*trail, node])
        visiting.remove(node)
        visited.add(node)

    for task_id in graph:
        visit(task_id, [])


def _normalize_task_graph(tasks: list[SubagentTask]) -> list[SubagentTask]:
    """Validate ids/dependencies, clone tasks, resolve names, reject cycles."""
    cloned = copy.deepcopy(tasks)
    ids: set[str] = set()
    name_to_id: dict[str, str] = {}
    for task in cloned:
        if not task.id:
            task.id = f"task-{uuid.uuid4().hex}"
        if task.id in ids:
            raise ValueError(f"duplicate subagent task id: {task.id}")
        ids.add(task.id)
        if task.name:
            if task.name in name_to_id:
                raise ValueError(f"duplicate subagent task name: {task.name}")
            name_to_id[task.name] = task.id
    for task in cloned:
        task.depends_on = [name_to_id.get(dependency, dependency) for dependency in task.depends_on]
    known = ids
    for task in cloned:
        for dependency in task.depends_on:
            if dependency not in known:
                raise ValueError(f"task {task.id} has unknown dependency {dependency!r}")
    _check_dependency_cycles({task.id: list(task.depends_on) for task in cloned})
    return cloned


def _raise_first_failure(results: Sequence[SubagentResult]) -> None:
    for result in results:
        if result.state == SubagentState.COMPLETED:
            continue
        if result.state == SubagentState.CANCELLED:
            raise asyncio.CancelledError(result.error or "subagent cancelled")
        if result.state == SubagentState.TIMED_OUT:
            raise asyncio.TimeoutError(result.error or "subagent timed out")
        if result.exception is not None:
            raise result.exception
        message = result.error or result.summary or "; ".join(result.blockers) or result.state.value
        raise SubagentError(f"subagent {result.task_id or '<unknown>'} {result.state.value}: {message}")


async def run_8_parallel(
    tasks: Iterable[SubagentTask | str | Mapping[str, Any]],
    *,
    runner: AsyncRunner | None = None,
    manager: SubagentManager | None = None,
    return_exceptions: bool = True,
    shared_context: Any = _UNSET,
    timeout_seconds: float | None = None,
    retries: int | None = None,
    on_progress: ProgressCallback | None = None,
    progress_callbacks: Sequence[ProgressCallback] | None = None,
    cleanup_callbacks: Sequence[CleanupCallback] | None = None,
) -> list[SubagentResult]:
    """Convenience: run ``tasks`` with concurrency=8 (at most 8 active at once).

    With no ``manager``, a fresh in-process manager is created.  ``runner`` may be
    supplied either way; no provider or shared conversation is created implicitly.
    """
    own_manager = manager is None
    actual_manager = manager or SubagentManager(runner=runner)
    if manager is not None and runner is not None:
        # Do not mutate a caller-owned manager; per-call runner is passed through.
        pass
    try:
        return await actual_manager.run_parallel(
            tasks,
            concurrency=8,
            return_exceptions=return_exceptions,
            shared_context=shared_context,
            runner=runner,
            timeout_seconds=timeout_seconds,
            retries=retries,
            on_progress=on_progress,
            progress_callbacks=progress_callbacks,
            cleanup_callbacks=cleanup_callbacks,
        )
    finally:
        if own_manager:
            await actual_manager.cleanup(cancel=True)


def run_8_parallel_sync(*args: Any, **kwargs: Any) -> list[SubagentResult]:  # pragma: no cover - convenience
    """Synchronous wrapper around :func:`run_8_parallel` for non-async callers."""
    return asyncio.run(run_8_parallel(*args, **kwargs))


__all__ = [
    "NO_SHARED_MODIFICATIONS",
    "RESULT_FIELDS",
    "RESULT_SCHEMA",
    "READ_ONLY_TOOLS",
    "MUTATING_TOOLS",
    "SHELL_TOOLS",
    "ALL_TOOLS",
    "PYTER_TOOL_NAMES",
    "PermissionMode",
    "SubagentRole",
    "SubagentTask",
    "SubagentResult",
    "SubagentState",
    "SubagentConfig",
    "SubagentRequest",
    "SubagentProgress",
    "SubagentManager",
    "SubagentError",
    "SubagentConflict",
    "MergedSubagentResult",
    "AsyncRunner",
    "ProgressCallback",
    "CleanupCallback",
    "ROLES",
    "BUILTIN_ROLES",
    "SUBAGENT_ROLES",
    "ROLE_NAMES",
    "DEFAULT_ROLE_NAME",
    "list_roles",
    "get_role",
    "role_system_prompt",
    "recommend_changed_approach",
    "partition_paths",
    "partition_files",
    "partition_workspace",
    "partition_workspace_files",
    "partitioned_tasks",
    "partition_paths",
    "normalize_changed_path",
    "detect_conflicts",
    "detect_file_conflicts",
    "detect_files_changed_conflicts",
    "merge_results",
    "merge_subagent_results",
    "run_8_parallel",
    "run_8_parallel_sync",
]
