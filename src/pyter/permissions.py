"""Permission policy primitives for Pyter.

This module is a *pure policy* layer.  It evaluates whether a tool call,
shell command, filesystem access, network request, or mutation would be
allowed / needs approval / is denied.  It never executes commands, never
replaces Pyter's existing ``Approver`` callback in :mod:`pyter.tools`, never
modifies files, and never applies an OS sandbox.

Decision combination
--------------------
Matching rules use strictest-wins precedence::

    DENY  >  ASK  >  ALLOW

1. Any matching ``DENY`` rule denies; **deny rules override allow** (and ask).
2. Otherwise any matching ``ASK`` rule requires approval.
3. Otherwise any matching ``ALLOW`` rule allows.
4. Among matching rules at the winning decision, more specific patterns win;
   ties keep the later-added rule.
5. Built-in secure checks (workspace containment, traversal / symlink escape,
   protected metadata, sensitive files, dangerous commands, untrusted
   workspace, read-only / unknown tools) can only *tighten* a decision; no
   ``ALLOW`` rule can weaken them.
6. When no rule matches, secure defaults apply (see
   :meth:`PermissionPolicy.secure_defaults`).

Approval modes
--------------
``ApprovalMode.ASK``    matching ``ASK`` / fallback stays ``ASK``.
``ApprovalMode.AUTO``   plain ``ASK`` becomes ``ALLOW``; ``DENY`` stays
                        ``DENY``; safety-critical asks (dangerous commands,
                        protected paths, untrusted workspace) still require a
                        human.  Nothing here auto-approves a ``DENY``.
``ApprovalMode.READ_ONLY``  mutating actions are ``DENY``; read-only checks
                        keep their non-mutating decision.  ``DENY`` stays
                        ``DENY``.

Workspace trust
---------------
``workspace_trusted=False`` (secure default): reads inside the workspace
require approval instead of silently allowing; *all* mutations are denied;
policy files must only be loaded from trusted sources; sandboxed OS
enforcement must not be claimed.  Untrusted workspaces never get automatic
``ALLOW``; explicit ``DENY`` always wins.

Path safety
-----------
* Lexical containment under ``workspace_root`` is checked *and* symlinks are
  resolved (``Path.resolve``); both lexical traversal (``..``) escapes and
  symlink escapes (a link inside the workspace pointing outside, including
  not-yet-existing targets under symlinked parents) are rejected.
* Containment checks inspect *current* filesystem state.  A command that can
  create or swap symlinks can change resolution after this check; that is why
  OS sandboxing exists and why sandbox plans here are *not* claimed enforced.
* Reads and writes are separated.  ``FilesystemRule.access`` is
  ``read`` / ``write`` / ``read_write``; evaluation mode is
  ``read`` / ``write`` / ``read_write``.
* Protected workspace metadata (``.git``, ``.agents``, ``.codex``, ``.aws``)
  and common secrets (``.env``, keys, ``.ssh``, ``.aws``, ...) are protected
  for writes; sensitive secret files are denied for reads and writes in
  secure-default policy.  ``policy.allow_outside_workspace`` only widens
  *containment*; it does not remove deny rules.

Command safety
--------------
* Commands are tokenized with ``shlex`` (POSIX mode); list/tuple commands are
  taken as pre-tokenized argv.  Leading/trailing whitespace, repeated spaces,
  shell quoting, and ``KEY=value`` env prefixes are normalized for inspection.
* Program matching checks the exact token, ``os.path.basename``, Windows
  ``.exe``/``.cmd``/``.bat`` suffixes, and (POSIX) case-sensitive matching;
  on Windows matching is case-insensitive.  Rules match a token prefix
  (``match_mode="prefix"``, default) or the full command
  (``match_mode="full"``).  Individual pattern tokens may contain shell-style
  wildcards (``*`` ``?`` ``[...]``); a pattern token may also be a list of
  alternatives.  Empty patterns never match.  ``sudo`` / ``env`` / shell
  wrappers are *not* silently stripped for policy matching; *dangerous
  command detection* recurses into ``sudo``, ``env``, ``sh -c``,
  ``bash -lc``, ``powershell -Command``, etc. (bounded depth).
* Commands containing shell metacharacters (``;`` ``|`` ``&`` ``&&`` ``||``
  ``>`` ``<`` backticks, ``$(``, ``${``, newlines, ``{...}``) are flagged;
  matching ``ALLOW`` prefix rules are *not* applied to compound/redirected
  shell input unless an explicit matching rule covers it; matching ``DENY``
  rules are checked against every recoverable segment.  ``DENY`` + dangerous
  findings always win.
* ``assess_dangerous_command`` / ``is_dangerous_command`` flag, among others:
  forced/recursive ``rm``; ``sudo`` / ``doas`` / ``su``; disk destruction
  (``mkfs*``, ``fdisk``, ``parted``, ``wipefs``, ``shred``, ``dd`` to
  ``/dev/*``, ...); system power/service changes; ``killall`` / ``pkill`` /
  ``kill -1``; recursive ``chmod``/``chown`` to permissive/open modes;
  ``git reset --hard``; ``git clean -f``; ``git checkout`` / ``git restore``
  discarding work; ``git push --force`` / ``--force-with-lease`` /
  ``--mirror`` / ``--delete``; ``git branch -D``; ``git rebase``;
  ``git filter-branch``; ``find -delete`` / ``-exec rm``; ``xargs rm``;
  piping ``curl`` / ``wget`` into a shell; ``eval``; fork bombs; remote
  execution payloads; privileged container/cluster operations.  Detection is
  conservative and best-effort; it is *not* a complete shell sandbox.
* Dangerous findings at ``CRITICAL`` severity produce ``DENY``; at ``HIGH``
  severity produce hard ``ASK`` (not auto-approved by ``AUTO``); matching
  ``DENY`` always denies; matching ``ALLOW`` never silently lowers a
  dangerous finding; matching ``ASK`` cannot weaken a stronger outcome.

Risk levels
-----------
``RiskLevel.LOW`` / ``MEDIUM`` / ``HIGH`` / ``CRITICAL``.  Risk is advisory
for UI and model explanation; *precedence* is decided by rule decision and
the built-in checks above.

Sandbox planning (nothing is executed, nothing is enforced by an OS sandbox)
---------------------------------------------------------------------------
:func:`plan_command` returns a :class:`SandboxPlan`.  It only *builds* an
argv list (and, for Seatbelt, a profile string); it never runs the command,
never runs a sandbox helper, and never verifies that sandboxing would
succeed at runtime.

``SandboxBackend.NONE``            no OS sandbox wrapping; policy checks only.
``SandboxBackend.BUBBLEWRAP``     Linux ``bwrap`` wrapping *if* a ``bwrap``
                                  binary is on PATH (``shutil.which``); the
                                  generated argv would, *if* executed by a
                                  verified runner, request: read-only root
                                  (``--ro-bind / /``); writable roots
                                  (``--bind``); re-applied read-only
                                  protections (``--ro-bind``) for
                                  ``.git`` / ``.agents`` / ``.codex`` /
                                  ``.aws`` / ``.env`` / key material under
                                  writable roots; denied paths masked
                                  (``--tmpfs`` dirs / ``--ro-bind /dev/null``
                                  files); minimal ``/dev`` + fresh ``/proc``;
                                  ``--unshare-user``; ``--unshare-pid``;
                                  ``--unshare-ipc``; ``--unshare-net`` unless
                                  network is allowed; ``--cap-drop ALL``;
                                  ``--new-session``; ``--die-with-parent``;
                                  ``--chdir``.  Per-host network filtering is
                                  *not* provided by bare ``--unshare-net``;
                                  it would require Codex/Open Interpreter
                                  ``network-proxy`` style managed proxying.
``SandboxBackend.SEATBELT``       macOS ``/usr/bin/sandbox-exec`` Seatbelt
                                  (SBPL) profile *generation* if
                                  ``sandbox-exec`` is available on macOS.
                                  Profile: ``(deny default)``; read-only
                                  ``file-read*``; writable roots;
                                  protected/denied subpaths denied last;
                                  network only if ``allow_network``; deny
                                  unless explicitly allowed.  Per-host
                                  network filtering is *not* provided by a
                                  bare Seatbelt profile; it would require a
                                  managed proxy.  Profile is returned as
                                  ``SandboxPlan.profile``; command shape is
                                  ``sandbox-exec -p <profile> -- <cmd...>``.
``SandboxBackend.WINDOWS``        Windows sandbox backend (restricted token /
                                  elevated / MXC in Open Interpreter)
                                  **reported unavailable**; no wrapping; no
                                  claims.  Requires platform support, a
                                  sandbox service, ACL/provisioning, token
                                  restrictions, proxy routing, verified
                                  setup; none are performed here.
``SandboxBackend.AUTO``           pick an available backend for this platform
                                  (bwrap on Linux, sandbox-exec on macOS,
                                  nothing on Windows/unknown); honestly
                                  report ``available=False`` +
                                  ``fallback="unsandboxed-policy-only"``
                                  when none is installed.

When a backend is unavailable, the returned plan keeps
``wrapped_command == original_command``, ``wraps_command=False``,
``os_sandbox_enforced=False``, ``os_sandbox_available=False``,
``fallback_used=True``, ``fallback="unsandboxed-policy-only"`` and an
explanation saying no OS sandbox will be applied; the command would run
unsandboxed *if* some other caller executed it.  If ``require_sandbox`` is
true, :class:`SandboxUnavailableError` is raised instead.  **OS sandbox
execution remains disabled** (``execution_enabled=False``); a verified runner
would have to apply the wrapped command itself after verifying user
namespaces, mounts, profile acceptance, seccomp/PR_SET_NO_NEW_PRIVS (Linux;
not generated here), process hardening (no core dumps, no ptrace, scrubbing
``LD_*`` / ``DYLD_*``; see Open Interpreter ``process-hardening``), and
network isolation.  Seccomp/system-call filtering, namespace verification,
protected-metadata mount tricks for nonexistent paths, symlink race (TOCTOU)
protection, and per-host network filtering are *planned notes only*, not
enforced checks.

What is enforced in policy checks vs merely planned
---------------------------------------------------
ENFORCED_IN_POLICY / :data:`ENFORCEMENT_REPORT` lists exactly what
``evaluate_*`` checks.  PLANNED_ONLY lists what ``SandboxPlan`` would add
*if* a verified runner executed it.  The current Pyter CLI does not consume
this module; existing ``approver`` callbacks and shell execution are
unchanged.

Policy loading
--------------
:func:`load_policy_file` / :func:`policy_from_dict` load simple TOML or JSON
rules.  Schema::

    approval_mode = "ask"            # ask | auto | read-only | bypass
    workspace_trusted = false
    workspace_root = "."             # resolved against policy file dir
    allow_outside_workspace = false
    protect_sensitive_paths = true

    [[tool_rules]]
    pattern = "read_*"               # glob
    decision = "allow"               # allow | ask | deny
    reason = "read-only tools"
    risk = "low"

    [[command_rules]]
    pattern = ["git", "status"]      # tokens; element lists are alternatives
    decision = "allow"
    match_mode = "prefix"            # prefix | full
    reason = "..."
    # Codex/Open Interpreter synonyms: decision="prompt"->ask,
    # decision="forbidden"->deny, match="prefix|full"

    [[filesystem_rules]]
    pattern = ".env"
    decision = "deny"
    access = "read_write"            # read | write | read_write
    reason = "..."

    [[network_rules]]
    pattern = "*.example.com"        # exact, *.dom, **.dom, api?.dom, *
    decision = "allow"
    protocols = ["https"]
    ports = [443]
    reason = "..."

Decision synonyms accepted: ``prompt`` -> ask, ``forbidden`` / ``block`` ->
deny, ``approve`` -> allow.  Unknown fields, bad types, and bad values are
rejected.  Deny rules override allow regardless of order.  Secure defaults
are NOT silently merged into loaded policy; call
``PermissionPolicy.secure_defaults()`` or add rules explicitly.  Policy
files in an *untrusted workspace* must not be loaded; pass
``source_trusted=True`` (and ``workspace_trusted`` separately for evaluation
trust) when the source is trusted.

Examples
--------
``EXAMPLE_POLICY_TOML`` / ``EXAMPLE_POLICY_JSON`` contain complete examples;
``example_policy()`` returns a policy object.  ``SECURE_DEFAULT_POLICY_TOML``
is a minimal secure-defaults file.  ``example_rules_directory()`` returns the
embedded examples as a dict of filename -> contents (no files are written).
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shlex
import shutil
import sys
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path, PurePath
from typing import Any, Iterable, Literal, Mapping, Sequence

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ApprovalMode(str, Enum):
    """How ``ASK`` outcomes are handled by a caller; ``DENY`` always wins."""

    ASK = "ask"
    AUTO = "auto"
    READ_ONLY = "read-only"
    BYPASS = "bypass"

    @classmethod
    def parse(cls, value: ApprovalMode | str | None) -> ApprovalMode:
        if value is None:
            return cls.ASK
        if isinstance(value, cls):
            return value
        raw = str(value).strip().lower().replace("_", "-")
        aliases = {
            "ask": cls.ASK,
            "prompt": cls.ASK,
            "ask-user": cls.ASK,
            "on-request": cls.ASK,
            "auto": cls.AUTO,
            "allow": cls.AUTO,
            "automatic": cls.AUTO,
            "read-only": cls.READ_ONLY,
            "readonly": cls.READ_ONLY,
            "read_only": cls.READ_ONLY,
            "deny": cls.READ_ONLY,
            "never": cls.READ_ONLY,
            "bypass": cls.BYPASS,
            "yolo": cls.BYPASS,
            "danger": cls.BYPASS,
            "unrestricted": cls.BYPASS,
        }
        if raw in aliases:
            return aliases[raw]
        try:
            return cls(raw)
        except ValueError as exc:
            valid = ", ".join(mode.value for mode in cls)
            raise ValueError(f"unknown approval_mode {value!r}; expected one of: {valid}") from exc


class PermissionDecision(str, Enum):
    """Tri-state outcome for a rule or evaluation."""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"

    @classmethod
    def parse(cls, value: PermissionDecision | str) -> PermissionDecision:
        if isinstance(value, cls):
            return value
        raw = str(value).strip().lower().replace("-", "_")
        aliases = {
            "allow": cls.ALLOW,
            "allowed": cls.ALLOW,
            "approve": cls.ALLOW,
            "approved": cls.ALLOW,
            "permit": cls.ALLOW,
            "ask": cls.ASK,
            "ask_user": cls.ASK,
            "prompt": cls.ASK,  # Open Interpreter / Codex synonym
            "prompt_user": cls.ASK,
            "deny": cls.DENY,
            "denied": cls.DENY,
            "forbidden": cls.DENY,  # Open Interpreter / Codex synonym
            "block": cls.DENY,
            "blocked": cls.DENY,
            "reject": cls.DENY,
        }
        if raw in aliases:
            return aliases[raw]
        try:
            return cls(raw)
        except ValueError as exc:
            raise ValueError(
                f"unknown decision {value!r}; expected allow | ask | deny "
                "(synonyms: prompt->ask, forbidden->deny)"
            ) from exc


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @classmethod
    def parse(cls, value: RiskLevel | str | None) -> RiskLevel:
        if value is None:
            return cls.LOW
        if isinstance(value, cls):
            return value
        raw = str(value).strip().lower()
        aliases = {"safe": cls.LOW, "info": cls.LOW, "warn": cls.MEDIUM, "warning": cls.MEDIUM, "dangerous": cls.HIGH}
        if raw in aliases:
            return aliases[raw]
        try:
            return cls(raw)
        except ValueError as exc:
            valid = ", ".join(level.value for level in cls)
            raise ValueError(f"unknown risk {value!r}; expected one of: {valid}") from exc


class FilesystemAccess(str, Enum):
    READ = "read"
    WRITE = "write"
    READ_WRITE = "read_write"

    @classmethod
    def parse(cls, value: FilesystemAccess | str | None) -> FilesystemAccess:
        if value is None:
            return cls.READ_WRITE
        if isinstance(value, cls):
            return value
        raw = str(value).strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "read": cls.READ,
            "readonly": cls.READ,
            "read_only": cls.READ,
            "ro": cls.READ,
            "write": cls.WRITE,
            "writable": cls.WRITE,
            "rw": cls.READ_WRITE,
            "read_write": cls.READ_WRITE,
            "readwrite": cls.READ_WRITE,
        }
        if raw in aliases:
            return aliases[raw]
        if raw in {"read+write", "read,write", "read+write", "read write"}:
            return cls.READ_WRITE
        try:
            return cls(raw)
        except ValueError as exc:
            raise ValueError(f"unknown access {value!r}; expected read | write | read_write") from exc


class SandboxBackend(str, Enum):
    NONE = "none"
    AUTO = "auto"
    BUBBLEWRAP = "bubblewrap"  # Linux Bubblewrap `bwrap`
    SEATBELT = "seatbelt"  # macOS `sandbox-exec`
    WINDOWS = "windows"  # Windows sandbox (unavailable in this module)
    POLICY_ONLY = "policy-only"

    @classmethod
    def parse(cls, value: SandboxBackend | str | None) -> SandboxBackend:
        if value is None:
            return cls.NONE
        if isinstance(value, cls):
            return value
        raw = str(value).strip().lower().replace("_", "-")
        aliases = {
            "none": cls.NONE,
            "off": cls.NONE,
            "no": cls.NONE,
            "policy-only": cls.POLICY_ONLY,
            "policy": cls.POLICY_ONLY,
            "auto": cls.AUTO,
            "bwrap": cls.BUBBLEWRAP,
            "bubblewrap": cls.BUBBLEWRAP,
            "linux-bwrap": cls.BUBBLEWRAP,
            "linux-bubblewrap": cls.BUBBLEWRAP,
            "linux-seccomp": cls.BUBBLEWRAP,
            "bubblewrap+seccomp": cls.BUBBLEWRAP,
            "seatbelt": cls.SEATBELT,
            "macos-seatbelt": cls.SEATBELT,
            "mac-seatbelt": cls.SEATBELT,
            "sandbox-exec": cls.SEATBELT,
            "macos": cls.SEATBELT,
            "windows": cls.WINDOWS,
            "windows-sandbox": cls.WINDOWS,
            "windows-restricted-token": cls.WINDOWS,
            "windows-mxc": cls.WINDOWS,
            "mxc": cls.WINDOWS,
        }
        if raw in aliases:
            return aliases[raw]
        try:
            return cls(raw)
        except ValueError as exc:
            valid = ", ".join(backend.value for backend in cls)
            raise ValueError(f"unknown sandbox backend {value!r}; expected one of: {valid}") from exc


# Backwards/forwards-friendly aliases (names only; no behavior change).
RuleDecision = PermissionDecision
Decision = PermissionDecision
LinuxBubblewrap = SandboxBackend.BUBBLEWRAP
MacSeatbelt = SandboxBackend.SEATBELT
WindowsSandbox = SandboxBackend.WINDOWS

_RESTRICTIVENESS: dict[PermissionDecision, int] = {
    PermissionDecision.ALLOW: 0,
    PermissionDecision.ASK: 1,
    PermissionDecision.DENY: 2,
}
_RISK_ORDER: dict[RiskLevel, int] = {
    RiskLevel.LOW: 0,
    RiskLevel.MEDIUM: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}


def strictest_decision(decisions: Iterable[PermissionDecision]) -> PermissionDecision:
    """Return the strictest decision; ``DENY`` > ``ASK`` > ``ALLOW``."""
    return max(decisions, key=_RESTRICTIVENESS.__getitem__, default=PermissionDecision.DENY)


def merge_decisions(left: PermissionDecision, right: PermissionDecision) -> PermissionDecision:
    return strictest_decision([left, right])


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolRule:
    """Rule matched against a tool name (shell-style wildcards allowed)."""

    pattern: str
    decision: PermissionDecision = PermissionDecision.ASK
    reason: str = ""
    risk: RiskLevel = RiskLevel.LOW
    source: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "pattern", str(self.pattern))
        object.__setattr__(self, "decision", PermissionDecision.parse(self.decision))
        object.__setattr__(self, "risk", RiskLevel.parse(self.risk))
        if not self.pattern:
            raise ValueError("ToolRule.pattern must not be empty")

    def matches(self, tool_name: str) -> bool:
        return match_pattern(self.pattern, tool_name)


@dataclass(frozen=True)
class CommandRule:
    """Prefix/full matcher for an argv command.

    ``pattern`` is a sequence of tokens.  ``str`` patterns are tokenized with
    ``shlex``.  Each token may be a string (exact match or shell-style
    wildcard match) or a list/tuple of alternatives.  The first token also
    matches a command whose path basename equals it.
    """

    pattern: Sequence[str | Sequence[str]]
    decision: PermissionDecision = PermissionDecision.ASK
    match_mode: Literal["prefix", "full"] = "prefix"
    reason: str = ""
    justification: str = ""
    risk: RiskLevel = RiskLevel.LOW
    source: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "pattern", _normalize_command_pattern(self.pattern))
        object.__setattr__(self, "decision", PermissionDecision.parse(self.decision))
        object.__setattr__(self, "risk", RiskLevel.parse(self.risk))
        mode = str(self.match_mode or "prefix").strip().lower()
        if mode in {"fullmatch", "full_match", "exact", "whole"}:
            mode = "full"
        if mode in {"prefix", "prefix_rule"}:
            mode = "prefix"
        if mode not in {"prefix", "full"}:
            raise ValueError(f"match_mode must be 'prefix' or 'full', got {self.match_mode!r}")
        object.__setattr__(self, "match_mode", mode)
        if not self.reason and self.justification:
            object.__setattr__(self, "reason", self.justification)

    def matches(self, command: str | Sequence[str]) -> bool:
        tokens = normalize_command(command)
        return _command_rule_matches_tokens(self, tokens)


@dataclass(frozen=True)
class FilesystemRule:
    """Filesystem rule; ``pattern`` is a glob applied to paths.

    Patterns are matched against (as available): raw input, absolute lexical
    path, symlink-resolved path, workspace-relative path, resolved
    workspace-relative path, and basename.  ``*`` does not cross ``/``;
    ``**`` does.  Patterns containing no ``/`` also match any basename.
    A leading ``~`` in the pattern expands to the user's home directory.
    """

    pattern: str
    decision: PermissionDecision = PermissionDecision.ASK
    access: FilesystemAccess = FilesystemAccess.READ_WRITE
    reason: str = ""
    risk: RiskLevel = RiskLevel.LOW
    source: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "pattern", str(self.pattern))
        object.__setattr__(self, "decision", PermissionDecision.parse(self.decision))
        object.__setattr__(self, "access", FilesystemAccess.parse(self.access))
        object.__setattr__(self, "risk", RiskLevel.parse(self.risk))
        if not self.pattern:
            raise ValueError("FilesystemRule.pattern must not be empty")

    def applies_to(self, mode: Literal["read", "write", "read_write"]) -> bool:
        if mode == "read_write":
            return True
        if mode == "read":
            return self.access in {FilesystemAccess.READ, FilesystemAccess.READ_WRITE}
        if mode == "write":
            return self.access in {FilesystemAccess.WRITE, FilesystemAccess.READ_WRITE}
        raise ValueError(f"unknown filesystem mode {mode!r}")


@dataclass(frozen=True)
class NetworkRule:
    """Network rule matched against a host.

    Host patterns (case-insensitive, trailing-dot normalized):
      ``example.com``      exact host
      ``*.example.com``    any subdomain, not the apex
      ``**.example.com``   apex + any subdomain
      ``api?.example.com`` ``?`` matches exactly one character
      ``*``                global wildcard (supported; secure defaults never add it)
    Optional ``protocols`` (``http`` ``https`` ``ws`` ``wss`` ``tcp`` ``udp``
    ``socks5_tcp`` ``socks5_udp`` ...) restrict scheme/protocol; optional
    ``ports`` restrict ports.  Empty means any.  ``reason`` explains why.
    """

    pattern: str
    decision: PermissionDecision = PermissionDecision.ASK
    protocols: tuple[str, ...] = ()
    ports: tuple[int, ...] = ()
    reason: str = ""
    risk: RiskLevel = RiskLevel.LOW
    source: str = ""

    def __post_init__(self) -> None:
        pattern = str(self.pattern).strip().lower().rstrip(".")
        if pattern.startswith("**."):
            pattern = "**." + pattern[3:].rstrip(".")
        elif pattern.startswith("*."):
            pattern = "*." + pattern[2:].rstrip(".")
        object.__setattr__(self, "pattern", pattern)
        object.__setattr__(self, "decision", PermissionDecision.parse(self.decision))
        object.__setattr__(self, "risk", RiskLevel.parse(self.risk))
        object.__setattr__(
            self,
            "protocols",
            tuple(str(proto).strip().lower() for proto in _as_tuple(self.protocols) if str(proto).strip()),
        )
        object.__setattr__(self, "ports", tuple(int(port) for port in _as_tuple(self.ports)))
        if not pattern:
            raise ValueError("NetworkRule.pattern must not be empty")

    def matches(
        self,
        host: str,
        *,
        protocol: str | None = None,
        port: int | None = None,
        scheme: str | None = None,
    ) -> bool:
        normalized_host = normalize_network_host(host)
        if not match_domain_pattern(self.pattern, normalized_host):
            return False
        actual_protocol = (protocol or scheme or "").strip().lower()
        if self.protocols and actual_protocol not in self.protocols:
            return False
        if self.ports and (port is None or int(port) not in self.ports):
            return False
        return True


Rule = ToolRule | CommandRule | FilesystemRule | NetworkRule


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

# What evaluate_* checks right now (in-process policy enforcement only).
ENFORCED_IN_POLICY: tuple[str, ...] = (
    "Tool name allow/ask/deny matching (glob patterns; deny > ask > allow; specificity; order).",
    "Command tokenization/normalization; argv token patterns, alternatives, wildcards, prefix/full matching.",
    "Program matching by exact name, basename, and platform suffixes; host-executable basename matching.",
    "Command pattern coverage of compound shell input is checked conservatively; matching ALLOW is not "
    "applied to unhandled shell metacharacters; matching DENY is scanned across recoverable segments.",
    "Best-effort dangerous command detection (forced/recursive rm; sudo/su; disk destruction; power/service; "
    "kill; permissive recursive chmod/chown; git reset --hard / clean -f / checkout / restore / push --force / "
    "push --delete / branch -D / rebase / filter-branch; find -delete; xargs rm; curl/wget|sh; eval; fork bomb; "
    "nested sh -c / bash -lc / PowerShell -Command; sudo/env wrappers; CRITICAL vs HIGH severity).",
    "Filesystem lexical containment under workspace_root; '..' traversal checks; symlink resolution "
    "(os.path.realpath semantics) incl. symlinked parents of nonexistent targets; symlink escape blocking.",
    "Read vs write separation; read_write evaluation checks both; rule access read/write/read_write filtering.",
    "Filesystem allow/ask/deny matching; deny overrides allow; secure-default protected metadata "
    "(.git .agents .codex .aws) and sensitive secret files; write protection.",
    "Path evaluation of lexical + symlink-resolved + workspace-relative + basename forms.",
    "Workspace trust: untrusted workspace downgrades reads to ask, denies mutations, cannot produce silent allow.",
    "Workspace containment cannot be weakened by matching ALLOW; only policy.allow_outside_workspace widens it.",
    "Network allow/ask/deny matching; deny overrides allow; host normalization (lowercase, trailing dot, "
    "port/bracket stripping); wildcards *.dom **.dom api?.dom *; protocol + port restriction; secure default deny.",
    "URL parsing for http/https/ws/wss/ftp/tcp/udp schemes when a URL is supplied; scheme/port extraction.",
    "ApprovalMode ASK / AUTO / READ_ONLY applied to final decision; DENY never downgraded; AUTO only upgrades "
    "non-critical ASK; READ_ONLY denies mutations; safety-critical asks require a human.",
    "Secure defaults (deny unknown tools; ask for mutations; allow reads in trusted workspace; deny dangerous "
    "commands; deny outside-workspace; deny sensitive/protected; deny network unless allowed; ask shell).",
    "Mutation evaluation combining tool + command + filesystem checks; strictest wins; deny precedence.",
    "Rule loading from TOML/JSON (strict schema validation); secure-defaults construction; examples.",
    "Clear `explanation`, `model_explanation`, `ui_message`, `checks`, `risk`, `matched_rules`, `source`.",
)

# What sandbox planning would add if a verified runner executed it. NOT enforced.
PLANNED_ONLY: tuple[str, ...] = (
    "SandboxPlan construction only; no command is executed; no sandbox helper is run; no verification.",
    "OS sandbox execution disabled (`execution_enabled=False`, `os_sandbox_enforced=False`, `sandboxed=False`).",
    "Linux bwrap: read-only root; writable roots; re-applied read-only protections; denied-path masking; "
    "minimal /dev; fresh /proc; user/pid/ipc namespaces; optional network namespace isolation; cap-drop; "
    "new-session; die-with-parent; chdir; mount ordering by path specificity.",
    "Linux seccomp + PR_SET_NO_NEW_PRIVS; io_uring / socket restrictions; network proxy routing; managed proxy "
    "per-host allow/deny; proxy env; protected-metadata mounts for nonexistent paths; symlink/TOCTOU hardening; "
    "synthetic mount registration; WSL checks; PID namespace; process hardening.",
    "macOS Seatbelt SBPL profile (generated string only); sandbox-exec -p <profile>; scoped reads/writes; "
    "protected subpaths denied last; root-anchor denies; TLS trust; daemon socket protection; scratch dirs.",
    "Per-host network filtering requires a managed network proxy; bare --unshare-net / Seatbelt network-outbound "
    "only provides network on/off.  network_allowed_hosts is recorded, not enforced in OS by this module.",
    "Windows sandbox backend: restricted token / elevated / MXC; ACLs; provisioning; sandbox user/service; "
    "WFP network filtering; read-only + writable roots; protected carveouts; reported unavailable.",
    "Process hardening (Open Interpreter process-hardening): PR_SET_DUMPABLE(0); RLIMIT_CORE=0; no ptrace; "
    "DYLD_* / LD_* scrubbing; Windows hardening. Not applied.",
    "Untrusted-workspace policy files are not auto-loaded; trust must be granted explicitly.",
)

ENFORCEMENT_REPORT: dict[str, tuple[str, ...]] = {
    "enforced_in_policy_checks": ENFORCED_IN_POLICY,
    "merely_planned": PLANNED_ONLY,
    "not_done": (
        "Does not replace pyter.tools.Approver or execute_tool approval flow.",
        "Does not run shell commands or any sandbox command.",
        "Does not modify pyter.tools / pyter.cli / agent / render.",
        "Does not claim OS sandboxing when unavailable; fallback is explicitly unsandboxed-policy-only.",
    ),
}


@dataclass(frozen=True)
class PermissionResult:
    """Outcome of a policy evaluation with clear UI + model explanations."""

    decision: PermissionDecision
    explanation: str
    risk: RiskLevel = RiskLevel.LOW
    matched_rules: tuple[Rule, ...] = ()
    checks: tuple[str, ...] = ()
    source: str = "secure-default"
    subject: str = ""
    hard_ask: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "decision", PermissionDecision.parse(self.decision))
        object.__setattr__(self, "risk", RiskLevel.parse(self.risk))

    # -- convenience -------------------------------------------------------
    @property
    def allowed(self) -> bool:
        return self.decision == PermissionDecision.ALLOW

    @property
    def ask(self) -> bool:
        return self.decision == PermissionDecision.ASK

    @property
    def denied(self) -> bool:
        return self.decision == PermissionDecision.DENY

    @property
    def ui_message(self) -> str:
        heading = {
            PermissionDecision.ALLOW: "Allowed",
            PermissionDecision.ASK: "Approval required",
            PermissionDecision.DENY: "Denied",
        }[self.decision]
        return f"{heading}: {self.explanation}"

    @property
    def model_explanation(self) -> str:
        """Explanation string for feeding back to the model."""
        return _model_message(self)

    @property
    def reason(self) -> str:
        return self.explanation

    def to_ui(self) -> str:
        return self.ui_message

    def to_model(self) -> str:
        return self.model_explanation


def render_explanation(result: PermissionResult, audience: Literal["ui", "model", "user"] = "ui") -> str:
    """Render a clear explanation string for UI or model consumption."""
    if audience == "model":
        return result.to_model()
    return result.to_ui()


def _model_message(result: PermissionResult) -> str:
    subject = f" for {result.subject}" if result.subject else ""
    base = f"Permission check{subject}: {result.decision.value.upper()}. {result.explanation}"
    if result.decision == PermissionDecision.ALLOW:
        action = "You may proceed within the stated scope."
    elif result.decision == PermissionDecision.ASK:
        action = (
            "Do not run, read, write, or change anything yet. Ask the user for explicit approval "
            "and re-check permissions afterward. Do not look for a way around this check."
        )
    else:
        action = (
            "Do not attempt this, do not retry it, and do not try an equivalent command, path, "
            "network request, or tool. Tell the user it was denied and why."
        )
    note = (
        "This verdict comes from in-process policy checks only; no OS sandbox was applied, "
        "and no command was executed by the permission check."
    )
    return f"{base}\n{action}\n{note}"


def _result(
    decision: PermissionDecision,
    *,
    explanation: str,
    risk: RiskLevel = RiskLevel.LOW,
    subject: str = "",
    matched_rules: Iterable[Rule] = (),
    checks: Iterable[str] = (),
    source: str = "secure-default",
    hard_ask: bool = False,
) -> PermissionResult:
    return PermissionResult(
        decision=decision,
        explanation=explanation,
        risk=risk,
        subject=subject,
        matched_rules=tuple(matched_rules),
        checks=tuple(checks),
        source=source,
        hard_ask=hard_ask,
    )


class PolicyError(ValueError):
    """Raised when a policy file cannot be parsed or validated."""


class SandboxUnavailableError(RuntimeError):
    """Raised when ``require_sandbox`` is true and no verified backend exists."""


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

PROTECTED_METADATA_NAMES: frozenset[str] = frozenset({".git", ".agents", ".codex", ".aws"})
SENSITIVE_PATH_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.env",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.pkcs12",
    "*.keystore",
    "*.jks",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "id_ecdsa_sk",
    "id_ed25519_sk",
    ".ssh",
    ".ssh/**",
    ".gnupg",
    ".gnupg/**",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
    "secrets",
    "secrets/**",
    "secret",
    "secret/**",
    "*.secret",
    "credentials.json",
    "service-account*.json",
    "kubeconfig",
    ".kube/config",
    ".kube/config/**",
)
SENSITIVE_EXCLUDE_PATTERNS: tuple[str, ...] = (
    ".env.example",
    ".env.sample",
    ".env.template",
    ".env.dist",
    ".env.example.*",
    "*.example.key",
)

READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "read",
        "cat",
        "head",
        "tail",
        "list_directory",
        "list",
        "ls",
        "glob",
        "find",
        "grep",
        "search",
        "rg",
        "ripgrep",
        "pwd",
        "cwd",
        "stat",
        "file_info",
        "which",
        "git_status",
        "git_diff",
        "git_log",
        "git_show",
        "render",
        "explain",
        "think",
    }
)
SHELL_TOOLS: frozenset[str] = frozenset(
    {
        "shell",
        "run_shell",
        "run_command",
        "execute_command",
        "terminal",
        "bash",
        "sh",
        "zsh",
        "cmd",
        "powershell",
        "pwsh",
    }
)
MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        "shell",
        "run_shell",
        "run_command",
        "execute_command",
        "terminal",
        "bash",
        "sh",
        "zsh",
        "cmd",
        "powershell",
        "pwsh",
        "write_file",
        "create_file",
        "replace_in_file",
        "edit",
        "apply_patch",
        "patch",
        "delete_file",
        "remove_file",
        "move",
        "move_file",
        "rename",
        "copy",
        "copy_file",
        "mkdir",
        "make_directory",
        "append_file",
        "touch",
        "chmod",
        "chown",
        "git_commit",
        "git_push",
        "install",
        "pip_install",
    }
)
PATH_ARG_KEYS: tuple[str, ...] = (
    "path",
    "file",
    "filename",
    "file_path",
    "target",
    "destination",
    "dest",
    "dst",
    "source",
    "src",
    "old_path",
    "new_path",
    "old_name",
    "new_name",
    "directory",
    "dir",
    "root",
    "cwd",
)
COMMAND_ARG_KEYS: tuple[str, ...] = ("command", "cmd", "script", "shell", "input", "shell_command", "bash_command")


@dataclass
class PermissionPolicy:
    """Collection of rules + secure evaluation context."""

    workspace_root: Path | str | None = None
    workspace_trusted: bool = False
    approval_mode: ApprovalMode = ApprovalMode.ASK
    allow_outside_workspace: bool = False
    tool_rules: list[ToolRule] = field(default_factory=list)
    command_rules: list[CommandRule] = field(default_factory=list)
    filesystem_rules: list[FilesystemRule] = field(default_factory=list)
    network_rules: list[NetworkRule] = field(default_factory=list)
    protect_sensitive_paths: bool = True
    protected_metadata_names: frozenset[str] = PROTECTED_METADATA_NAMES
    default_decision: PermissionDecision = PermissionDecision.ASK
    source: str = "permission-policy"

    def __post_init__(self) -> None:
        self.approval_mode = ApprovalMode.parse(self.approval_mode)
        self.default_decision = PermissionDecision.parse(self.default_decision)
        if isinstance(self.workspace_root, str):
            self.workspace_root = Path(self.workspace_root).expanduser()
        self.tool_rules = [rule if isinstance(rule, ToolRule) else _tool_rule_from_mapping(rule) for rule in self.tool_rules]
        self.command_rules = [
            rule if isinstance(rule, CommandRule) else _command_rule_from_mapping(rule) for rule in self.command_rules
        ]
        self.filesystem_rules = [
            rule if isinstance(rule, FilesystemRule) else _filesystem_rule_from_mapping(rule)
            for rule in self.filesystem_rules
        ]
        self.network_rules = [
            rule if isinstance(rule, NetworkRule) else _network_rule_from_mapping(rule) for rule in self.network_rules
        ]

    @classmethod
    def secure_defaults(
        cls,
        workspace_root: Path | str | None = None,
        *,
        workspace_trusted: bool = False,
        approval_mode: ApprovalMode = ApprovalMode.ASK,
        allow_outside_workspace: bool = False,
        protect_sensitive_paths: bool = True,
        extra_tool_rules: Iterable[ToolRule] = (),
        extra_command_rules: Iterable[CommandRule] = (),
        extra_filesystem_rules: Iterable[FilesystemRule] = (),
        extra_network_rules: Iterable[NetworkRule] = (),
        tool_rules: Iterable[ToolRule] | None = None,
        command_rules: Iterable[CommandRule] | None = None,
        filesystem_rules: Iterable[FilesystemRule] | None = None,
    ) -> PermissionPolicy:
        """Policy with conservative defaults; explicit DENY rules can be added.

        ``tool_rules`` / ``command_rules`` / ``filesystem_rules`` are keyword
        aliases for ``extra_tool_rules`` / ``extra_command_rules`` /
        ``extra_filesystem_rules``.
        """
        policy = cls(
            workspace_root=workspace_root,
            workspace_trusted=workspace_trusted,
            approval_mode=approval_mode,
            allow_outside_workspace=allow_outside_workspace,
            protect_sensitive_paths=protect_sensitive_paths,
            source="secure-defaults",
        )
        policy.filesystem_rules.extend(_default_filesystem_deny_rules())
        policy.command_rules.extend(_default_command_deny_rules())
        policy.tool_rules.extend(_default_tool_rules())
        policy.tool_rules.extend(extra_tool_rules)
        policy.command_rules.extend(extra_command_rules)
        policy.filesystem_rules.extend(extra_filesystem_rules)
        policy.network_rules.extend(extra_network_rules)
        if tool_rules is not None:
            policy.tool_rules.extend(tool_rules)
        if command_rules is not None:
            policy.command_rules.extend(command_rules)
        if filesystem_rules is not None:
            policy.filesystem_rules.extend(filesystem_rules)
        return policy


def _default_tool_rules() -> list[ToolRule]:
    return []


def _default_command_deny_rules() -> list[CommandRule]:
    deny = PermissionDecision.DENY
    rules = [
        CommandRule(["sudo"], deny, reason="privilege escalation is not permitted by secure defaults", risk=RiskLevel.HIGH, source="secure-default"),
        CommandRule(["doas"], deny, reason="privilege escalation is not permitted by secure defaults", risk=RiskLevel.HIGH, source="secure-default"),
        CommandRule(["su"], deny, reason="privilege escalation is not permitted by secure defaults", risk=RiskLevel.HIGH, source="secure-default"),
        CommandRule(["git", "reset", "--hard"], deny, reason="would discard local work", risk=RiskLevel.HIGH, source="secure-default"),
        CommandRule(["git", "push", ["--force", "-f", "--force-with-lease", "--mirror", "--delete"]], deny, reason="would rewrite or remove remote history", risk=RiskLevel.CRITICAL, source="secure-default"),
        CommandRule(["git", "clean", ["-f", "-fd", "-fx", "-fdx", "-xf", "-xfd", "-df", "-xdf"]], deny, reason="would delete untracked work", risk=RiskLevel.HIGH, source="secure-default"),
        CommandRule(["mkfs"], deny, reason="would create a filesystem on a device", risk=RiskLevel.CRITICAL, source="secure-default"),
    ]
    return rules


def _default_filesystem_deny_rules() -> list[FilesystemRule]:
    rules: list[FilesystemRule] = []
    deny = PermissionDecision.DENY
    for name in sorted(PROTECTED_METADATA_NAMES):
        rules.append(FilesystemRule(name, deny, FilesystemAccess.WRITE, reason=f"protected workspace metadata: {name}", risk=RiskLevel.HIGH, source="secure-default"))
        rules.append(FilesystemRule(f"{name}/**", deny, FilesystemAccess.WRITE, reason=f"protected workspace metadata under {name}", risk=RiskLevel.HIGH, source="secure-default"))
        rules.append(FilesystemRule(f"**/{name}/**", deny, FilesystemAccess.WRITE, reason=f"protected workspace metadata under nested {name}", risk=RiskLevel.HIGH, source="secure-default"))
    if protect_sensitive_defaults_enabled():
        for pattern in SENSITIVE_PATH_PATTERNS:
            rules.append(FilesystemRule(pattern, deny, FilesystemAccess.READ_WRITE, reason=f"sensitive path pattern: {pattern}", risk=RiskLevel.HIGH, source="secure-default"))
    return rules


def protect_sensitive_defaults_enabled() -> bool:
    return True


# ---------------------------------------------------------------------------
# Pattern matching
# ---------------------------------------------------------------------------


def match_pattern(pattern: str, value: str, *, case_sensitive: bool | None = None) -> bool:
    """Match shell-style wildcard ``pattern`` against ``value``.

    ``*`` does not cross ``/``; ``**`` does.  ``?`` matches one non-``/``
    character.  ``[...]`` classes are supported.  If ``pattern`` contains no
    ``/`` it matches ``value`` itself (callers match basenames separately).
    Matching is case-sensitive on POSIX, case-insensitive on Windows.
    """
    if not pattern or value is None:
        return False
    if case_sensitive is None:
        case_sensitive = os.name != "nt"
    pat = _norm_slashes(str(pattern))
    val = _norm_slashes(str(value))
    regex = _glob_to_regex(pat)
    if not case_sensitive:
        regex = re.compile(regex.pattern, regex.flags | re.IGNORECASE)
    return regex.match(val) is not None


def match_domain_pattern(pattern: str, host: str) -> bool:
    """Match network host patterns; see :class:`NetworkRule`."""
    pat = str(pattern).strip().lower().rstrip(".")
    host = normalize_network_host(host)
    if not pat or not host:
        return False
    if pat == "*":
        return True
    if pat.startswith("**."):
        base = pat[3:].rstrip(".")
        return bool(base) and (host == base or host.endswith("." + base))
    if pat.startswith("*."):
        base = pat[2:].rstrip(".")
        return bool(base) and host.endswith("." + base) and len(host) > len(base) + 1
    if any(ch in pat for ch in "*?"):
        regex = _domain_glob_to_regex(pat)
        return regex.match(host) is not None
    return host == pat


def _domain_glob_to_regex(pattern: str) -> re.Pattern[str]:
    out = ["^"]
    for ch in pattern:
        if ch == "*":
            out.append(".*")
        elif ch == "?":
            out.append(".")
        else:
            out.append(re.escape(ch))
    out.append("$")
    return re.compile("".join(out))


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    i = 0
    n = len(pattern)
    out = ["^"]
    while i < n:
        c = pattern[i]
        if c == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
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
            if j < n and pattern[j] in {"!", "^"}:
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape("["))
                i += 1
            else:
                inner = pattern[i + 1 : j]
                negate = inner.startswith(("!", "^"))
                if negate:
                    inner = inner[1:]
                inner = inner.replace("\\", "\\\\")
                out.append("[" + ("^" if negate else "") + inner + "]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    out.append("$")
    return re.compile("".join(out), re.DOTALL)


def _norm_slashes(value: str) -> str:
    return value.replace("\\", "/")


def _norm_case(value: str) -> str:
    return os.path.normcase(value)


# ---------------------------------------------------------------------------
# Command normalization + matching
# ---------------------------------------------------------------------------


def _split_shell(command: str) -> list[str]:
    """Best-effort shlex tokenization; never raises on malformed quoting."""
    if not command:
        return []
    try:
        return shlex.split(command, posix=os.name != "nt")
    except ValueError:
        try:
            return shlex.split(command, posix=False)
        except ValueError:
            return command.split()


def normalize_command(command: str | Sequence[str] | Sequence[Sequence[str]], *, strip_env: bool = True) -> list[str]:
    """Return normalized argv tokens for inspection; does not execute anything.

    * ``str`` input is tokenized with ``shlex`` (POSIX mode; Windows mode on
      Windows); malformed quoting falls back to whitespace splitting.
    * ``Sequence[str]`` input is taken as pre-tokenized argv.
    * Leading/trailing whitespace inside tokens is preserved except for
      string tokenization; repeated spaces in string commands are collapsed.
    * Shell *metacharacters* are not removed; :func:`has_shell_meta` reports
      them.  Leading ``KEY=value`` env assignments are retained in
      ``tokens``; ``command_program(tokens)`` skips them.
    * ``strip_env`` is reserved for callers; env stripping for *matching*
      uses :func:`command_program` / dangerous scanning, not silent mutation.
    """
    _ = strip_env
    if isinstance(command, str):
        return _split_shell(command.strip())
    tokens: list[str] = []
    for token in command:
        if isinstance(token, (list, tuple)):  # alternatives are patterns, not argv; join defensively
            tokens.append(str(token[0]) if token else "")
        else:
            tokens.append(str(token))
    return tokens


def normalize_command_tokens(command: str | Sequence[str]) -> list[str]:
    return normalize_command(command)


def _normalize_command_pattern(pattern: str | Sequence[str | Sequence[str]]) -> tuple[str | tuple[str, ...], ...]:
    if isinstance(pattern, str):
        return tuple(_split_shell(pattern.strip()))
    normalized: list[str | tuple[str, ...]] = []
    for item in pattern:
        if isinstance(item, (list, tuple, set, frozenset)):
            alternatives = tuple(str(alt) for alt in item)
            if not alternatives:
                raise ValueError("command pattern alternatives must not be empty")
            normalized.append(alternatives)
        else:
            normalized.append(str(item))
    return tuple(normalized)


def _is_env_assignment(token: str) -> bool:
    if "=" not in token or token.startswith("-"):
        return False
    name = token.split("=", 1)[0]
    return bool(name) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name) is not None


def command_program(tokens: Sequence[str]) -> str:
    """First real command token after leading ``KEY=value`` env assignments."""
    i = 0
    while i < len(tokens) and _is_env_assignment(tokens[i]):
        i += 1
    if i < len(tokens) and tokens[i] in {"command", "builtin"}:
        i += 1
    if i >= len(tokens):
        return ""
    return tokens[i]


def command_program_and_args(tokens: Sequence[str]) -> tuple[str, list[str]]:
    i = 0
    while i < len(tokens) and _is_env_assignment(tokens[i]):
        i += 1
    if i < len(tokens) and tokens[i] in {"command", "builtin"}:
        i += 1
    if i >= len(tokens):
        return "", []
    return tokens[i], list(tokens[i + 1 :])


def _program_key(raw: str) -> str:
    if not raw:
        return ""
    name = raw.replace("\\", "/").rsplit("/", 1)[-1]
    # Windows drive-relative paths like C:tool.exe
    if os.name == "nt":
        name = name.lower()
        if len(name) >= 3 and name[1:2] == ":":
            name = name[2:].lstrip("/\\").rsplit("/", 1)[-1]
        for suffix in (".exe", ".cmd", ".bat", ".com"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
    return name


def _program_key_posix(raw: str) -> str:
    return raw.replace("\\", "/").rsplit("/", 1)[-1]


def _token_matches(pattern_token: str | Sequence[str], actual: str) -> bool:
    if isinstance(pattern_token, (list, tuple, set, frozenset)):
        return any(_token_matches(str(alt), actual) for alt in pattern_token)
    pattern = str(pattern_token)
    if pattern == actual:
        return True
    if not any(ch in pattern for ch in "*?["):
        return False
    if match_pattern(pattern, actual, case_sensitive=True):
        return True
    if os.name == "nt":
        return match_pattern(pattern, actual, case_sensitive=False)
    return fnmatch.fnmatchcase(actual, pattern)  # extra permissive only if glob match above failed? no-op on POSIX


def _match_first_token(pattern_token: str | Sequence[str], actual: str) -> bool:
    if isinstance(pattern_token, (list, tuple, set, frozenset)):
        return any(_match_first_token(alt, actual) for alt in pattern_token)
    pattern = str(pattern_token)
    if _token_matches(pattern, actual):
        return True
    if not pattern:
        return False
    actual_base = _program_key(actual)
    actual_base_posix = _program_key_posix(actual)
    pattern_base = _program_key(pattern)
    if "/" not in _norm_slashes(pattern) and "\\" not in pattern:
        if _token_matches(pattern, actual_base) or _token_matches(pattern, actual_base_posix):
            return True
        if os.name == "nt":
            stripped = actual_base
            for suffix in (".exe", ".cmd", ".bat", ".com"):
                if stripped.endswith(suffix):
                    stripped = stripped[: -len(suffix)]
                    break
            if _token_matches(pattern.lower(), stripped.lower()):
                return True
    else:
        if _token_matches(pattern, actual):
            return True
        if pattern_base and _token_matches(pattern_base, actual_base):
            # Only basename-pattern matching for patterns that are not absolute.
            if not os.path.isabs(os.path.expanduser(pattern)):
                return True
    return False


def _command_rule_matches_tokens(rule: CommandRule, tokens: Sequence[str]) -> bool:
    pattern = list(rule.pattern)
    if not pattern:
        return False
    # Ignore leading env assignments in actual command for matching.
    actual = list(tokens)
    i = 0
    while i < len(actual) and _is_env_assignment(actual[i]):
        i += 1
    if i:
        actual = actual[i:]
    if not actual:
        return False
    if len(actual) < len(pattern):
        return False
    if rule.match_mode == "full" and len(actual) != len(pattern):
        return False
    if not _match_first_token(pattern[0], actual[0]):
        return False
    for pattern_token, actual_token in zip(pattern[1:], actual[1 : len(pattern)]):
        if not _token_matches(pattern_token, actual_token):
            return False
    return True


def _tokens_contain_shell_meta(tokens: Sequence[str], raw: str | None = None) -> bool:
    if raw is not None:
        return has_shell_meta(raw)
    shell_operator_tokens = {";", ";;", "|", "||", "&", "&&", ">", ">>", "<", "<<", "2>", "2>>", "1>", "1>>", "&>", "&>>", "|&"}
    return any(token in shell_operator_tokens for token in tokens)


def has_shell_meta(command: str) -> bool:
    """Conservative scan for shell metacharacters outside quotes."""
    quote: str | None = None
    i = 0
    n = len(command)
    while i < n:
        c = command[i]
        if quote:
            if c == quote:
                quote = None
            elif c == "\\" and quote == '"' and i + 1 < n:
                i += 1
            i += 1
            continue
        if c in {"'", '"'}:
            quote = c
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        if c in {";", "&", "|", "<", ">", "\n", "\r", "`", "{", "}"}:
            return True
        if command.startswith("$(", i) or command.startswith("${", i):
            return True
        i += 1
    return False


_SHELL_WRITE_REDIRECTS = {">", ">>", ">|", "&>", "&>>", ">&"}


def _extract_shell_write_paths(command: str | Sequence[str]) -> list[str]:
    """Return concrete output-redirection targets (best effort, never executes)."""
    if isinstance(command, str):
        if not command.strip():
            return []
        try:
            lexer = shlex.shlex(command, posix=os.name != "nt", punctuation_chars=True)
            lexer.whitespace_split = True
            tokens = list(lexer)
        except ValueError:
            tokens = _split_shell(command)
    else:
        tokens = [str(token) for token in command]

    outputs: list[str] = []
    for idx, token in enumerate(tokens[:-1]):
        if token not in _SHELL_WRITE_REDIRECTS:
            continue
        target = tokens[idx + 1]
        if not target:
            continue
        if token == ">&" and target in {"1", "2", "3", "4", "5", "6", "7", "8", "9", "&1", "&2", "-", "&-"}:
            continue
        if target in {"&1", "&2", "&-"}:
            continue
        outputs.append(target)
    return outputs


def _split_shell_operators(script: str) -> list[str]:
    """Split on ; && || | & newline outside quotes (best-effort)."""
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    n = len(script)
    while i < n:
        c = script[i]
        if quote:
            buf.append(c)
            if c == quote:
                quote = None
            elif c == "\\" and quote == '"' and i + 1 < n:
                i += 1
                buf.append(script[i])
            i += 1
            continue
        if c in {"'", '"'}:
            quote = c
            buf.append(c)
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            buf.append(c)
            buf.append(script[i + 1])
            i += 2
            continue
        if script.startswith(("&&", "||"), i):
            parts.append("".join(buf))
            buf = []
            i += 2
            continue
        if c in {";", "|", "&", "\n", "\r"}:
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(c)
        i += 1
    parts.append("".join(buf))
    return [part.strip() for part in parts if part.strip()]


def _split_shell_soft(segment: str) -> list[str]:
    return _split_shell(segment)


def shell_meta_kinds(command: str) -> list[str]:
    kinds: list[str] = []
    checks = {
        ";": "sequencing",
        "&&": "and",
        "||": "or",
        "|": "pipe",
        "&": "background",
        ">": "redirect-write",
        "<": "redirect-read",
        "`": "command-substitution",
        "$(": "command-substitution",
        "${": "parameter-expansion",
    }
    for marker, kind in checks.items():
        if marker in command:
            kinds.append(kind)
    return kinds


READ_ONLY_SHELL_COMMANDS: frozenset[str] = frozenset(
    {
        "ls",
        "pwd",
        "cat",
        "head",
        "tail",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "ripgrep",
        "find",
        "echo",
        "printf",
        "which",
        "whoami",
        "id",
        "date",
        "stat",
        "file",
        "wc",
        "sort",
        "uniq",
        "cut",
        "tr",
        "basename",
        "dirname",
        "realpath",
        "readlink",
        "tree",
        "du",
        "df",
        "uname",
        "hostname",
    }
)


def _is_read_only_command(tokens: Sequence[str]) -> bool:
    """Best-effort check that a simple command cannot mutate state.

    Requires no shell metacharacters; rejects anything
    :func:`assess_dangerous_command` flags.  Reading sensitive files is not
    excluded here; filesystem policy must check paths separately.
    """
    if not tokens:
        return False
    if _tokens_contain_shell_meta(tokens):
        return False
    prog, args = command_program_and_args(list(tokens))
    key = _program_key(prog).lower()
    if not key or key not in READ_ONLY_SHELL_COMMANDS and key != "git":
        return False
    if key == "find":
        lowered = [a.lower() for a in args]
        if "-delete" in lowered or any(a in {"-exec", "-execdir", "-ok", "-okdir"} for a in lowered):
            return False
    if key == "git":
        i = 0
        while i < len(args) and args[i].startswith("-"):
            i += 1
        if i >= len(args):
            return True
        sub = args[i].lower()
        rest = [a.lower() for a in args[i + 1 :]]
        if sub not in {"status", "diff", "log", "show", "rev-parse", "ls-files", "grep", "blame", "describe", "shortlog", "ls-tree", "remote"}:
            return False
        if sub == "remote" and rest and rest[0] not in {"-v", "--verbose", "show", "get-url"}:
            return False
    return not assess_dangerous_command(list(tokens))


# ---------------------------------------------------------------------------
# Dangerous command detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DangerousFinding:
    rule: str
    severity: RiskLevel
    message: str


DANGEROUS_SHELLS: frozenset[str] = frozenset(
    {"sh", "bash", "zsh", "dash", "ksh", "mksh", "csh", "tcsh", "fish", "pwsh", "powershell", "cmd"}
)
PRIVILEGE_WRAPPERS: frozenset[str] = frozenset({"sudo", "doas", "su", "runuser", "pkexec"})
MAX_DANGEROUS_DEPTH = 8

DANGEROUS_VERBS_CRITICAL: frozenset[str] = frozenset(
    {
        "mkfs",
        "mke2fs",
        "mkfs.ext2",
        "mkfs.ext3",
        "mkfs.ext4",
        "mkfs.xfs",
        "mkfs.btrfs",
        "mkfs.vfat",
        "mkfs.fat",
        "mkfs.ntfs",
        "fdisk",
        "sfdisk",
        "cfdisk",
        "parted",
        "gdisk",
        "sgdisk",
        "wipefs",
        "blkdiscard",
        "shred",
        "pvremove",
        "lvremove",
        "vgremove",
        "zpool",
    }
)
DANGEROUS_VERBS_HIGH: frozenset[str] = frozenset(
    {
        "shutdown",
        "reboot",
        "halt",
        "poweroff",
        "killall",
        "pkill",
        "killall5",
        "iptables",
        "ip6tables",
        "nft",
        "ufw",
        "firewall-cmd",
        "mount",
        "umount",
        "swapoff",
        "swapon",
        "systemctl",
        "service",
        "launchctl",
        "sc",
        "reg",
        "regedit",
        "diskutil",
        "crontab",
        "at",
        "batch",
        "useradd",
        "userdel",
        "usermod",
        "groupadd",
        "groupdel",
        "passwd",
        "visudo",
        "chroot",
        "unshare",
        "nsenter",
        "eval",
        "kexec",
        "insmod",
        "modprobe",
        "rmmod",
    }
)

FORK_BOMB_PATTERNS = [
    re.compile(r":\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
    re.compile(r"\.\s*\.\s*\|\s*\.\s*\.\s*&", re.IGNORECASE),
]

CURL_WGET_PIPE_SHELL = re.compile(
    r"\b(curl|wget|fetch)\b[^\n;]*\|\s*(sudo\s+)?(sh|bash|zsh|dash|ksh|fish|pwsh|powershell)\b",
    re.IGNORECASE,
)
PROCESS_SUBSTITUTION_DOWNLOAD_SHELL = re.compile(
    r"\b(sh|bash|zsh|dash|ksh)\s+<\(\s*(curl|wget|fetch)\b",
    re.IGNORECASE,
)
PIPE_SHELL_ALIAS = re.compile(r"\b(curl|wget|fetch)\b[^\n;]*\|\s*(sudo\s+)?(sh|bash|zsh|dash|ksh)\b", re.IGNORECASE)

PROTECTED_SYSTEM_PREFIXES = ("/etc", "/bin", "/sbin", "/usr", "/lib", "/lib64", "/boot", "/sys", "/proc", "/dev", "/var", "/root")


def assess_dangerous_command(command: str | Sequence[str], *, platform: str | None = None) -> list[DangerousFinding]:
    """Return best-effort dangerous-command findings; empty means none found.

    *Not* a complete shell sandbox.  Conservative on wrappers; may miss
    obfuscated payloads; may require human approval / OS sandbox regardless.
    ``platform`` may be ``"posix"`` or ``"windows"``; defaults to host.
    """
    raw = command if isinstance(command, str) else " ".join(shlex.quote(str(token)) for token in command)
    tokens = normalize_command(command)
    findings: list[DangerousFinding] = []
    _scan_dangerous_tokens(tokens, raw, findings, depth=0)
    # Raw scan only on shell scripts / strings; quoted echo strings are stripped.
    if isinstance(command, str):
        _scan_dangerous_shell_script(command, findings, depth=0)
    # De-duplicate, preserving order.
    seen: set[tuple[str, str]] = set()
    unique: list[DangerousFinding] = []
    for finding in findings:
        key = (finding.rule, finding.message)
        if key in seen:
            continue
        seen.add(key)
        unique.append(finding)
    return unique


def is_dangerous_command(command: str | Sequence[str]) -> bool:
    return bool(assess_dangerous_command(command))


def _add(findings: list[DangerousFinding], rule: str, severity: RiskLevel, message: str) -> None:
    findings.append(DangerousFinding(rule=rule, severity=severity, message=message))


def _scan_dangerous_tokens(tokens: Sequence[str], raw: str, findings: list[DangerousFinding], *, depth: int) -> None:
    if depth > MAX_DANGEROUS_DEPTH:
        _add(findings, "nesting-too-deep", RiskLevel.HIGH, "command wrapping is nested too deeply; fail closed")
        return
    if not tokens:
        return
    prog, args = command_program_and_args(list(tokens))
    key = _program_key(prog).lower()
    key_posix = _program_key_posix(prog).lower()

    if not key:
        return

    # -- privilege escalation -------------------------------------------
    if key in PRIVILEGE_WRAPPERS or key_posix in PRIVILEGE_WRAPPERS:
        _add(findings, "privilege-escalation", RiskLevel.HIGH, f"{key} would run commands with elevated privileges")
        inner = _strip_leading_options(args)
        if inner:
            _scan_dangerous_tokens(inner, raw, findings, depth=depth + 1)
        return

    # -- shell wrappers --------------------------------------------------
    if key in DANGEROUS_SHELLS:
        _add(findings, "shell-wrapper", RiskLevel.MEDIUM, f"{key} wraps shell execution; inner commands are scanned when literal")
        payload = _extract_shell_payload(args, key)
        if payload:
            _scan_dangerous_shell_script(payload, findings, depth=depth + 1)
        if key == "cmd":
            # cmd /c payload
            pass
        return

    # -- env --------------------------------------------------------------
    if key == "env":
        inner = _strip_env_invocation(args)
        if inner:
            _scan_dangerous_tokens(inner, raw, findings, depth=depth + 1)
        return

    # -- other wrappers ---------------------------------------------------
    if key in {"nohup", "nice", "time", "timeout", "stdbuf", "strace", "ltrace", "watch", "xargs", "xargs-timeout"}:
        inner = _strip_leading_options(args)
        if inner:
            _scan_dangerous_tokens(inner, raw, findings, depth=depth + 1)
        if key == "xargs" and inner and _program_key(inner[0]).lower() in {"rm", "unlink", "shred"}:
            _add(findings, "xargs-destructive", RiskLevel.CRITICAL, "xargs would feed uncontrolled input into deletion")
        return

    # -- remote execution helpers ----------------------------------------
    if key in {"ssh", "scp", "sftp", "nc", "ncat", "socat", "telnet"}:
        # Only flag execution payloads, not ordinary login; conservative.
        lowered_args = [a.lower() for a in args]
        if key in {"nc", "ncat"} and any(flag in lowered_args for flag in ("-e", "--exec", "-c", "--sh-exec")):
            _add(findings, "remote-exec", RiskLevel.CRITICAL, f"{key} would execute a remote payload")
        if key == "ssh" and inner_command_after_host(args):
            payload = " ".join(inner_command_after_host(args))
            _scan_dangerous_shell_script(payload, findings, depth=depth + 1)
        return

    # -- destructive filesystem -----------------------------------------
    if key in {"rm", "unlink", "rmdir"}:
        if key == "rm":
            if _rm_args_include_force(args):
                _add(findings, "forced-rm", RiskLevel.CRITICAL, "rm would force-delete files")
            if _rm_args_include_recursive(args):
                _add(findings, "recursive-rm", RiskLevel.HIGH, "rm would recursively delete a directory tree")
            targets = [a for a in args if not a.startswith("-") and a != "--"]
            for target in targets:
                if _target_is_catastrophic(target):
                    _add(findings, "catastrophic-rm", RiskLevel.CRITICAL, f"rm would target a catastrophic path: {target!r}")
        else:
            _add(findings, "delete", RiskLevel.HIGH, f"{key} would remove files/directories")
        return

    if key == "find":
        lowered_args = [a.lower() for a in args]
        if "-delete" in lowered_args or any(a == "--delete" for a in lowered_args):
            _add(findings, "find-delete", RiskLevel.CRITICAL, "find -delete would remove matching files")
        for idx, arg in enumerate(lowered_args):
            if arg in {"-exec", "-execdir", "-ok", "-okdir"} and idx + 1 < len(lowered_args):
                exec_target = lowered_args[idx + 1]
                if _program_key(exec_target).lower() in {"rm", "unlink", "shred", "mv", "cp"}:
                    _add(findings, "find-exec-destructive", RiskLevel.CRITICAL, f"find {arg} would run {exec_target}")
        return

    if key in {"truncate", "wipe"}:
        _add(findings, "truncate", RiskLevel.HIGH, f"{key} would destroy file contents")
        return

    if key == "dd":
        for arg in args:
            if arg.lower().startswith("of="):
                dest = arg[3:]
                if dest.startswith("/dev/") or dest in {"/dev/sda", "/dev/nvme0n1"} or dest == "/" or _target_is_catastrophic(dest):
                    _add(findings, "dd-device", RiskLevel.CRITICAL, f"dd would overwrite {dest!r}")
                else:
                    _add(findings, "dd-overwrite", RiskLevel.HIGH, f"dd would overwrite {dest!r}")
        return

    if key in {"mv", "cp", "rsync", "install", "ln"}:
        lowered_args = [a.lower() for a in args]
        if key in {"mv", "cp"} and any(a in {"-f", "--force", "-fr", "-rf"} or (a.startswith("-") and not a.startswith("--") and "f" in a[1:]) for a in lowered_args):
            _add(findings, "force-overwrite", RiskLevel.HIGH, f"{key} would force overwrite existing files")
        return

    if key == "chmod":
        lowered_args = [a.lower() for a in args]
        recursive = any(a in {"-r", "-R", "--recursive"} or (a.startswith("-") and not a.startswith("--") and "r" in a[1:].lower()) for a in args)
        permissive = any(a in {"777", "666", "7777", "a+w", "o+w", "+w", "ugo+w", "a+x", "ugo+x", "777."} or a.startswith("777") for a in lowered_args)
        if recursive and permissive:
            _add(findings, "recursive-chmod", RiskLevel.HIGH, "recursive chmod would grant broad permissions")
        return

    if key in {"chown", "chgrp"}:
        recursive = any(a in {"-r", "-R", "--recursive"} or (a.startswith("-") and not a.startswith("--") and "r" in a[1:].lower()) for a in args)
        if recursive:
            _add(findings, "recursive-chown", RiskLevel.HIGH, f"recursive {key} would rewrite ownership broadly")
        return

    if key == "kill":
        lowered_args = [a.lower() for a in args]
        if any(a in {"-1", "1", "-9", "-kill", "-sigkill", "kill"} for a in lowered_args) and any(a in {"-1", "1", "-9", "1"} for a in lowered_args):
            _add(findings, "kill-pid1", RiskLevel.CRITICAL, "kill would target pid 1 / broadcast")
        return

    if key in DANGEROUS_VERBS_CRITICAL:
        _add(findings, key, RiskLevel.CRITICAL, f"{key} would damage disks/system data")
        return

    if key in DANGEROUS_VERBS_HIGH:
        _add(findings, key, RiskLevel.HIGH, f"{key} would alter system state dangerously")
        return

    # -- git --------------------------------------------------------------
    if key == "git":
        _scan_dangerous_git(args, findings)
        return

    # -- containers / clusters -------------------------------------------
    if key in {"docker", "podman", "nerdctl"}:
        lowered_args = [a.lower() for a in args]
        if "run" in lowered_args or "create" in lowered_args:
            if "--privileged" in lowered_args or any(a.startswith("--privileged=") for a in lowered_args):
                _add(findings, "container-privileged", RiskLevel.CRITICAL, f"{key} would run a privileged container")
            for idx, arg in enumerate(lowered_args):
                if arg in {"-v", "--volume"} and idx + 1 < len(lowered_args) and lowered_args[idx + 1].startswith(("/:/", "/:")) or arg in {"-v=/", "--volume=/"}:
                    _add(findings, "container-root-mount", RiskLevel.CRITICAL, f"{key} would mount host root into a container")
                if arg.startswith("-v/") or arg.startswith("--volume=/"):
                    _add(findings, "container-root-mount", RiskLevel.CRITICAL, f"{key} would mount host root into a container")
        return

    if key in {"kubectl", "helm", "oc"}:
        lowered_args = [a.lower() for a in args]
        destructive = {"delete", "remove", "rm", "replace", "apply", "patch", "scale", "drain", "cordon", "uncordon", "taint", "set", "upgrade", "uninstall"}
        if any(arg in destructive for arg in lowered_args):
            _add(findings, "cluster-mutation", RiskLevel.HIGH, f"{key} would mutate cluster/workload state")
        return


def _scan_dangerous_git(args: Sequence[str], findings: list[DangerousFinding]) -> None:
    if not args:
        return
    # Skip git global options before subcommand (simplified).
    i = 0
    while i < len(args) and args[i].startswith("-"):
        if args[i] in {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"}:
            i += 2
        else:
            i += 1
    if i >= len(args):
        return
    sub = args[i].lower()
    rest = [a.lower() for a in args[i + 1 :]]
    rest_original = list(args[i + 1 :])

    if sub == "reset" and "--hard" in rest:
        _add(findings, "git-reset-hard", RiskLevel.CRITICAL, "git reset --hard would discard local changes")
    if sub == "clean":
        short_flags = "".join(a[1:] for a in rest if a.startswith("-") and not a.startswith("--") and len(a) > 1)
        force = any(a in {"-f", "--force", "-fd", "-fx", "-fdx", "-df", "-xdf", "-xf", "-xfd"} for a in rest) or "f" in short_flags
        if force:
            _add(findings, "git-clean-force", RiskLevel.CRITICAL, "git clean -f would delete untracked files")
    if sub == "checkout":
        if any(a in {"--", ".", "*", "-f", "--force"} for a in rest) or (rest and rest[0] == "."):
            _add(findings, "git-checkout-discard", RiskLevel.HIGH, "git checkout would discard workspace changes")
        if "-b" not in rest and "-B" not in rest_original and rest and not rest[0].startswith("-"):
            # Checking out a ref can discard working tree changes if forced only; keep unflagged unless -- / .
            pass
    if sub == "restore":
        if not any(a in {"--staged", "-s"} for a in rest) or any(a in {"--worktree", "-w", "--staged", "-s"} for a in rest):
            _add(findings, "git-restore", RiskLevel.HIGH, "git restore would discard changes (worktree restores discard edits)")
    if sub == "switch" and any(a in {"-f", "--force", "--discard-changes"} for a in rest):
        _add(findings, "git-switch-force", RiskLevel.HIGH, "git switch would discard local changes")
    if sub == "push":
        force_flags = {"-f", "--force", "--force-with-lease", "--force-if-includes", "--mirror", "--delete", "-d", "--prune"}
        if any(a in force_flags for a in rest) or any(a.startswith("--force-with-lease=") or a.startswith("--force=") for a in rest):
            _add(findings, "git-push-force", RiskLevel.CRITICAL, "git push would rewrite/delete remote history")
        if any((a.startswith(":") and len(a) > 1) or a == "--delete" for a in rest_original):
            _add(findings, "git-push-delete", RiskLevel.CRITICAL, "git push would delete remote refs")
        if any(a in {".*", "*"} for a in rest):
            _add(findings, "git-push-all", RiskLevel.HIGH, "git push would push broad refs")
    if sub == "branch":
        if any(a in {"-d", "-D", "--delete", "--force", "-f"} for a in rest):
            _add(findings, "git-branch-delete", RiskLevel.HIGH, "git branch would delete or force-move refs")
    if sub in {"rebase", "filter-branch", "filter-repo"}:
        _add(findings, f"git-{sub}", RiskLevel.HIGH, f"git {sub} would rewrite history")
    if sub == "update-ref" and "-d" in rest:
        _add(findings, "git-update-ref-delete", RiskLevel.HIGH, "git update-ref -d would delete a ref")
    if sub == "reflog" and rest and rest[0] == "expire":
        _add(findings, "git-reflog-expire", RiskLevel.HIGH, "git reflog expire would drop recovery history")
    if sub == "gc" and any(a.startswith("--prune") for a in rest):
        _add(findings, "git-gc-prune", RiskLevel.HIGH, "git gc --prune would drop recoverable objects")
    if sub == "stash" and rest and rest[0] in {"clear", "drop"}:
        _add(findings, "git-stash-drop", RiskLevel.HIGH, "git stash would discard saved work")
    if sub == "commit" and "--amend" in rest:
        _add(findings, "git-commit-amend", RiskLevel.MEDIUM, "git commit --amend would rewrite the latest commit")
    if sub == "reset" and not any(a in {"--hard", "--merge", "--keep"} for a in rest):
        _add(findings, "git-reset", RiskLevel.MEDIUM, "git reset would move refs / alter staged state")


def _scan_dangerous_shell_script(script: str, findings: list[DangerousFinding], *, depth: int) -> None:
    if depth > MAX_DANGEROUS_DEPTH:
        return
    stripped = _strip_quoted_regions(script)
    lowered = stripped.lower()
    for pattern in FORK_BOMB_PATTERNS:
        if pattern.search(stripped):
            _add(findings, "fork-bomb", RiskLevel.CRITICAL, "fork bomb would exhaust process resources")
    if CURL_WGET_PIPE_SHELL.search(stripped) or PROCESS_SUBSTITUTION_DOWNLOAD_SHELL.search(stripped) or PIPE_SHELL_ALIAS.search(stripped):
        _add(findings, "download-pipe-shell", RiskLevel.CRITICAL, "piping downloaded content into a shell would execute remote code")
    if re.search(r"\b(eval)\s+", stripped) or re.search(r"\beval\b", stripped.split()[0] if stripped.split() else ""):
        _add(findings, "eval", RiskLevel.HIGH, "eval would execute dynamically constructed shell code")
    if re.search(r"\b(cat|less|more)\s+[^|;]*\|\s*(sh|bash|zsh)\b", lowered):
        _add(findings, "pipe-to-shell", RiskLevel.HIGH, "piping file contents into a shell would execute arbitrary commands")
    # Fork bomb variants sometimes hide quotes; check raw too (rare false positives accepted, conservative).
    for pattern in FORK_BOMB_PATTERNS:
        if pattern.search(script):
            _add(findings, "fork-bomb", RiskLevel.CRITICAL, "fork bomb would exhaust process resources")

    # Scan each shell segment.
    for segment in _split_shell_operators(script):
        tokens = _split_shell_soft(segment)
        if tokens:
            _scan_dangerous_tokens(tokens, segment, findings, depth=depth + 1)

    # Command substitutions.
    for match in re.finditer(r"\$\((.*?)\)|`(.*?)`", script, re.DOTALL):
        inner = match.group(1) or match.group(2) or ""
        if inner.strip():
            _scan_dangerous_shell_script(inner, findings, depth=depth + 1)


def _strip_quoted_regions(script: str) -> str:
    out: list[str] = []
    quote: str | None = None
    i = 0
    n = len(script)
    while i < n:
        c = script[i]
        if quote:
            if c == quote:
                quote = None
            elif c == "\\" and quote == '"' and i + 1 < n:
                i += 1
            i += 1
            continue
        if c in {"'", '"'}:
            quote = c
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _rm_args_include_force(args: Sequence[str]) -> bool:
    for arg in args:
        if arg == "--":
            break
        if arg == "--force":
            return True
        if arg.startswith("-") and not arg.startswith("--") and "f" in arg[1:]:
            return True
    return False


def _rm_args_include_recursive(args: Sequence[str]) -> bool:
    for arg in args:
        if arg == "--":
            break
        if arg in {"-r", "-R", "--recursive", "-rf", "-fr", "-Rf", "-fR"}:
            return True
        if arg.startswith("-") and not arg.startswith("--") and any(ch in arg[1:].lower() for ch in ("r",)):
            return True
    return False


def _target_is_catastrophic(target: str) -> bool:
    expanded = os.path.expanduser(target)
    normalized = expanded.replace("\\", "/").rstrip("/") or "/"
    if normalized in {"/", "/*", "~", ".", "..", "*", "$HOME", "${HOME}", "/.", "/.."}:
        return True
    if expanded in {"~", "$HOME", "${HOME}"}:
        return True
    if any(normalized == prefix or normalized.startswith(prefix + "/") for prefix in PROTECTED_SYSTEM_PREFIXES if len(prefix) > 1):
        return True
    return False


def _strip_leading_options(args: Sequence[str], *, value_options: set[str] | None = None) -> list[str]:
    value_options = value_options or set()
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            i += 1
            break
        if not arg.startswith("-"):
            break
        if arg in value_options:
            i += 2
        else:
            i += 1
    return list(args[i:])


def _strip_env_invocation(args: Sequence[str]) -> list[str]:
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            i += 1
            break
        if arg in {"-i", "--ignore-environment"}:
            i += 1
            continue
        if arg in {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}:
            i += 2
            continue
        if _is_env_assignment(arg):
            i += 1
            continue
        break
    return list(args[i:])


def inner_command_after_host(args: Sequence[str]) -> list[str]:
    i = 0
    # ssh [options] destination [command...]
    value_opts = {"-p", "-i", "-l", "-o", "-F", "-L", "-R", "-D", "-J", "-b", "-c", "-m", "-S", "-W", "-w"}
    while i < len(args):
        arg = args[i]
        if arg == "--":
            i += 1
            break
        if arg.startswith("-"):
            i += 2 if arg in value_opts else 1
            continue
        i += 1  # host
        break
    return list(args[i:])


def _extract_shell_payload(args: Sequence[str], shell: str) -> str | None:
    i = 0
    n = len(args)
    shell_key = shell.lower()
    while i < n:
        arg = args[i]
        lowered = arg.lower()
        if arg == "--":
            i += 1
            break
        if shell_key in {"powershell", "pwsh"}:
            if lowered in {"-command", "-c", "-encodedcommand", "-enc", "-ec"}:
                payload = args[i + 1] if i + 1 < n else None
                if lowered in {"-encodedcommand", "-enc", "-ec"} and payload:
                    _add_encoded_note = payload
                    # Try UTF-16LE base64 decode; conservative finding happens regardless at caller.
                    decoded = _try_decode_powershell_encoded(payload)
                    return decoded or payload
                return payload
            if lowered in {"-file", "-f"}:
                return None
        elif shell_key == "cmd":
            if lowered in {"/c", "/k", "-c", "-k"}:
                return args[i + 1] if i + 1 < n else None
        else:
            if lowered in {"-c", "--command", "-command"} or (
                lowered.startswith("-") and not lowered.startswith("--") and "c" in lowered[1:] and i + 1 < n
            ):
                return args[i + 1] if i + 1 < n else None
        i += 1
    return None


def _try_decode_powershell_encoded(payload: str) -> str | None:
    try:
        import base64

        return base64.b64decode(payload).decode("utf-16-le")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PathInfo:
    raw: str
    root: Path
    lexical: Path  # absolute, lexical '..' normalized, symlinks NOT resolved
    resolved: Path  # symlinks resolved as far as possible
    lexical_contained: bool
    resolved_contained: bool
    traversal: bool
    symlink_escape: bool
    forms: tuple[str, ...]

    @property
    def contained(self) -> bool:
        return self.resolved_contained

    @property
    def inside_workspace(self) -> bool:
        return self.resolved_contained


def path_is_contained(workspace_root: str | os.PathLike[str], path: str | os.PathLike[str], *, base: str | os.PathLike[str] | None = None) -> bool:
    """True iff ``path`` resolves inside ``workspace_root`` (symlinks checked)."""
    info = _prepare_path(Path(workspace_root).expanduser().resolve(), os.fspath(path), base=base)
    return info.resolved_contained


def path_contained(workspace_root: str | os.PathLike[str], path: str | os.PathLike[str]) -> bool:
    return path_is_contained(workspace_root, path)


def is_path_contained(workspace_root: str | os.PathLike[str], path: str | os.PathLike[str]) -> bool:
    return path_is_contained(workspace_root, path)


def _prepare_path(root: Path, path: str | os.PathLike[str], *, base: Path | None = None) -> PathInfo:
    root = root.expanduser().resolve()
    raw = os.fspath(path)
    if raw == "":
        raw = "."
    raw_str = str(raw)
    expanded = os.path.expanduser(raw_str)
    candidate = Path(expanded)
    if not candidate.is_absolute():
        anchor = base if base is not None else root
        candidate = anchor / candidate
    lexical = Path(os.path.abspath(os.fspath(candidate)))
    # `os.path.abspath` collapses `..` *lexically*; shells/kernels resolve it
    # *after* symlinked components.  Resolve from the unnormalized candidate so
    # `link/../x` checks the real target directory.
    resolved = candidate.resolve(strict=False)
    lexical_contained = _is_contained(root, lexical) or _is_contained_lexical(root, lexical)
    resolved_contained = _is_contained(root, resolved)
    traversal = any(part == ".." for part in re.split(r"[/\\]+", raw_str))
    symlink_escape = _lexical_contained_without_resolving(root, lexical) and not resolved_contained
    forms: list[str] = []
    raw_posix = _norm_slashes(raw_str)
    forms.append(raw_str)
    forms.append(raw_posix)
    forms.append(_norm_slashes(os.path.abspath(os.fspath(candidate))))
    forms.append(_norm_slashes(str(lexical)))
    forms.append(_norm_slashes(str(resolved)))
    forms.append(lexical.name)
    forms.append(resolved.name)
    rel = _relative_posix(root, lexical)
    if rel is not None:
        forms.append(rel)
        if rel == ".":
            forms.append("")
        forms.append(os.path.basename(rel.rstrip("/")) if rel != "." else lexical.name)
    rel_resolved = _relative_posix(root, resolved)
    if rel_resolved is not None:
        forms.append(rel_resolved)
    # Workspace-relative raw form for `root/foo` raws and `foo` raws.
    if raw_posix.startswith("./"):
        forms.append(raw_posix[2:])
    unique_forms = tuple(dict.fromkeys(form for form in forms if form != ""))
    return PathInfo(
        raw=raw_str,
        root=root,
        lexical=lexical,
        resolved=resolved,
        lexical_contained=lexical_contained,
        resolved_contained=resolved_contained,
        traversal=traversal,
        symlink_escape=symlink_escape,
        forms=unique_forms,
    )


def _is_contained(root: Path, target: Path) -> bool:
    try:
        target.relative_to(root)
        return True
    except ValueError:
        pass
    # os.path.commonpath handles case + drive differences better on some platforms.
    try:
        root_s = os.path.normcase(os.fspath(root))
        target_s = os.path.normcase(os.fspath(target))
        return os.path.commonpath([root_s, target_s]) == root_s
    except (ValueError, OSError):
        return False


def _is_contained_lexical(root: Path, target: Path) -> bool:
    return _is_contained(root, target)


def _lexical_contained_without_resolving(root: Path, lexical: Path) -> bool:
    return _is_contained(root, lexical)


def _relative_posix(root: Path, target: Path) -> str | None:
    try:
        rel = target.relative_to(root)
    except ValueError:
        return None
    value = _norm_slashes(str(rel))
    return value if value != "" else "."


def _relative_parts(root: Path, target: Path) -> tuple[str, ...]:
    try:
        return target.relative_to(root).parts
    except ValueError:
        return ()


def _symlink_escape_details(root: Path, lexical: Path, resolved: Path) -> str:
    """Find the first symlinked component inside root pointing outside root."""
    try:
        rel = lexical.relative_to(root)
    except ValueError:
        return f"path lexical form {lexical} is outside {root}"
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            target = current.resolve(strict=False)
            if not _is_contained(root, target):
                return f"symlink {current} points to {target} outside workspace root {root}"
    if not _is_contained(root, resolved):
        return f"resolved path {resolved} is outside workspace root {root}"
    return f"resolved path {resolved} escapes workspace root {root}"


def _path_matches_pattern(pattern: str, info: PathInfo, root: Path) -> bool:
    if not pattern:
        return False
    raw_pat = pattern.strip()
    if not raw_pat:
        return False
    expanded_pat = os.path.expanduser(raw_pat)
    pat_norm = _norm_slashes(expanded_pat)
    lowered_pat = pat_norm.lower() if os.name == "nt" else pat_norm
    # Absolute patterns match absolute lexical + resolved forms.
    if os.path.isabs(expanded_pat) or expanded_pat.startswith("~"):
        abs_forms = [form for form in info.forms if form.startswith(("/", "\\")) or os.path.isabs(form)]
        if match_pattern(pat_norm, _norm_slashes(str(info.lexical))):
            return True
        if match_pattern(pat_norm, _norm_slashes(str(info.resolved))):
            return True
        for form in abs_forms:
            if match_pattern(pat_norm, form):
                return True
        return False

    forms = [_norm_slashes(form) for form in info.forms]
    # Match raw input separately: match_pattern(raw) may include .. which fails
    # after normalization; deny rules still inspect normalized forms.
    if match_pattern(pat_norm, info.raw):
        return True

    has_slash = "/" in pat_norm or "\\" in raw_pat or pat_norm.startswith("**")
    if not has_slash:
        # Basename match + also match a root-level relative form.
        basename = _norm_slashes(info.lexical.name)
        resolved_basename = _norm_slashes(info.resolved.name)
        if match_pattern(pat_norm, basename) or match_pattern(pat_norm, resolved_basename):
            return True
        for form in forms:
            if match_pattern(pat_norm, form):
                return True
        return False

    for form in forms:
        if match_pattern(pat_norm, form):
            return True
    # Match against root-prefixed pattern.
    rooted = _norm_slashes(str(root / expanded_pat))
    if match_pattern(rooted, _norm_slashes(str(info.lexical))) or match_pattern(rooted, _norm_slashes(str(info.resolved))):
        return True
    return False


def _check_protected_write(info: PathInfo, root: Path, protected_names: frozenset[str]) -> str | None:
    norm_protected = {_norm_case(name) for name in protected_names}
    for target in (info.lexical, info.resolved):
        parts = _relative_parts(root, target)
        for part in parts:
            if _norm_case(part) in norm_protected:
                return f"protected workspace metadata/name {part!r} cannot be written"
    # Fallback component scan for root-level protected names.
    raw_parts = [p for p in re.split(r"[/\\]+", info.raw) if p not in {"", ".", ".."}]
    for part in raw_parts:
        if _norm_case(part) in norm_protected:
            return f"protected workspace metadata/name {part!r} cannot be written"
    return None


def _check_sensitive_path(info: PathInfo, root: Path) -> str | None:
    if any(match_pattern(exclusion, info.lexical.name) or match_pattern(exclusion, info.raw) for exclusion in SENSITIVE_EXCLUDE_PATTERNS):
        return None
    for pattern in SENSITIVE_PATH_PATTERNS:
        if _path_matches_pattern(pattern, info, root):
            return f"sensitive path pattern {pattern!r} requires deny"
    return None


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def _policy(value: PermissionPolicy | None, workspace_root: Path | str | None = None) -> PermissionPolicy:
    if value is None:
        root = workspace_root or os.getcwd()
        return PermissionPolicy.secure_defaults(root, workspace_trusted=False)
    if workspace_root is not None and value.workspace_root is None:
        return replace(value, workspace_root=workspace_root)
    return value


def _workspace_root(policy: PermissionPolicy, override: str | os.PathLike[str] | None = None) -> Path:
    raw = override or policy.workspace_root or os.getcwd()
    return Path(raw).expanduser().resolve()


def _approval_mode(policy: PermissionPolicy, override: ApprovalMode | str | None = None) -> ApprovalMode:
    if override is not None:
        return ApprovalMode.parse(override)
    return policy.approval_mode


def _workspace_trusted(policy: PermissionPolicy, override: bool | None = None) -> bool:
    return policy.workspace_trusted if override is None else bool(override)


def _apply_workspace_trust(decision: PermissionDecision, *, mutating: bool, workspace_trusted: bool) -> PermissionDecision:
    if decision == PermissionDecision.DENY:
        return PermissionDecision.DENY
    if workspace_trusted:
        return decision
    if mutating:
        return PermissionDecision.DENY
    if decision == PermissionDecision.ALLOW:
        return PermissionDecision.ASK
    return decision


def apply_approval_mode(
    decision: PermissionDecision,
    mode: ApprovalMode | str = ApprovalMode.ASK,
    *,
    risk: RiskLevel = RiskLevel.LOW,
    mutating: bool = False,
    hard_ask: bool = False,
) -> PermissionDecision:
    """Apply approval-mode transformations; ``DENY`` can never be downgraded.

    ``read-only`` turns mutating ``ASK`` outcomes into ``DENY``. ``auto``
    approves ordinary ``ASK`` outcomes but leaves hard asks (critical or
    explicitly protected actions) for the user. ``bypass`` approves every
    ``ASK`` outcome, including hard asks; explicit ``DENY`` still wins.
    """
    parsed_mode = ApprovalMode.parse(mode)
    if decision == PermissionDecision.DENY:
        return PermissionDecision.DENY
    if parsed_mode == ApprovalMode.READ_ONLY and mutating:
        return PermissionDecision.DENY
    if parsed_mode == ApprovalMode.BYPASS and decision == PermissionDecision.ASK:
        return PermissionDecision.ALLOW
    if parsed_mode == ApprovalMode.AUTO and decision == PermissionDecision.ASK and not hard_ask:
        return PermissionDecision.ALLOW
    return decision


def _rule_kind(rule: Rule) -> str:
    if isinstance(rule, ToolRule):
        return "tool"
    if isinstance(rule, CommandRule):
        return "command"
    if isinstance(rule, FilesystemRule):
        return "filesystem"
    return "network"


def _rule_reason(rule: Rule) -> str:
    return rule.reason or f"matched {_rule_kind(rule)} rule pattern={getattr(rule, 'pattern', '')!r}"


def _matching_rule_explanation(rule: Rule) -> str:
    decision = rule.decision.value
    reason = _rule_reason(rule)
    source = f" source={rule.source}" if getattr(rule, "source", "") else ""
    return f"matching {_rule_kind(rule)} {decision} rule pattern={getattr(rule, 'pattern', '')!r}; {reason}{source}"


def _specificity(pattern: Any) -> int:
    if isinstance(pattern, (list, tuple)):
        return sum(_specificity(str(item)) for item in pattern[:1]) + len(pattern)
    text = str(pattern)
    literal_chars = sum(1 for ch in text if ch not in "*?[]")
    return len(text) - len(text.replace("**", "*")) + literal_chars


def _command_specificity(rule: CommandRule) -> int:
    score = len(rule.pattern) * 4
    for token in rule.pattern:
        if isinstance(token, tuple):
            score += 1 + min(len(token), 4)
        else:
            score += _specificity(str(token))
    if rule.match_mode == "full":
        score += 2
    return score


def _select_matching(matches: list[tuple[Rule, int]]) -> list[tuple[Rule, int]]:
    return matches


def _combine_matching_rules(matches: list[tuple[Rule, int]], *, subject: str, checks: Iterable[str]) -> PermissionResult | None:
    """Combine matching rules; strictest wins; deny > ask > allow."""
    if not matches:
        return None
    winning_decision = strictest_decision([rule.decision for rule, _order in matches])
    winning = [(rule, order) for rule, order in matches if rule.decision == winning_decision]
    if isinstance(winning[0][0], CommandRule):
        winning.sort(key=lambda item: (_command_specificity(item[0]), item[1]))  # type: ignore[arg-type]
    else:
        winning.sort(key=lambda item: (_specificity(getattr(item[0], "pattern", "")), item[1]))
    rule, _order = winning[-1]
    other_matched = tuple(rule for rule, _order in matches)
    explanation = _matching_rule_explanation(rule)
    # Explicitly call out deny-overrides-allow / deny-overrides-ask.
    if winning_decision == PermissionDecision.DENY and any(r.decision != PermissionDecision.DENY for r in other_matched):
        explanation += "; deny rules override matching allow/ask rules"
    if winning_decision == PermissionDecision.ASK and any(r.decision == PermissionDecision.ALLOW for r in other_matched):
        explanation += "; ask is stricter than matching allow; deny would override both"
    return _result(
        winning_decision,
        explanation=explanation,
        risk=rule.risk,
        subject=subject,
        matched_rules=other_matched,
        checks=checks,
        source=getattr(rule, "source", "") or "rule",
    )


def _tool_fallback(tool_name: str, args: Mapping[str, Any], *, trusted: bool) -> PermissionResult:
    name = tool_name.strip()
    lowered = name.lower()
    mutating = lowered in MUTATING_TOOLS or any(token in lowered for token in ("write", "edit", "delete", "remove", "create", "replace", "patch"))
    shell = lowered in SHELL_TOOLS
    checks = ["no matching tool rule", "secure-default tool classification", "workspace-trust check", "approval-mode check"]

    if lowered in READ_ONLY_TOOLS or lowered.startswith("read_") or lowered.startswith("list_") or lowered.startswith("get_"):
        if lowered in {"get_"}:  # pragma: no cover
            pass
        decision = PermissionDecision.ALLOW if trusted else PermissionDecision.ASK
        risk = RiskLevel.LOW
        explanation = (
            f"no matching rule; read-only tool {name!r} "
            + ("allowed in trusted workspace" if trusted else "requires approval because workspace is not trusted")
        )
        return _result(decision, explanation=explanation, risk=risk, subject=f"tool {name!r}", checks=checks, source="secure-default")

    if mutating or shell:
        risk = RiskLevel.HIGH if shell else RiskLevel.MEDIUM
        if shell:
            command = _extract_command_arg(args)
            if command:
                danger = assess_dangerous_command(command)
                if danger:
                    risk = max((finding.severity for finding in danger), key=_RISK_ORDER.__getitem__)
                    explanation = f"no matching rule; dangerous command checks: " + "; ".join(f.message for f in danger)
                    critical = any(f.severity == RiskLevel.CRITICAL for f in danger)
                    decision = PermissionDecision.DENY if critical else PermissionDecision.ASK
                    return _result(
                        decision,
                        explanation=explanation,
                        risk=risk,
                        subject=f"tool {name!r}",
                        checks=checks + ["dangerous-command scan"],
                        source="dangerous-command",
                        hard_ask=not critical,
                    )
        if not trusted:
            return _result(
                PermissionDecision.DENY,
                explanation=f"no matching rule; mutating tool {name!r} denied because workspace is not trusted",
                risk=risk,
                subject=f"tool {name!r}",
                checks=checks,
                source="workspace-trust",
                hard_ask=True,
            )
        return _result(
            PermissionDecision.ASK,
            explanation=f"no matching rule; mutating tool {name!r} requires explicit approval",
            risk=risk,
            subject=f"tool {name!r}",
            checks=checks,
            source="secure-default",
            hard_ask=False,
        )

    return _result(
        PermissionDecision.DENY,
        explanation=f"no matching rule; unknown or untrusted tool {name!r} denied by secure defaults",
        risk=RiskLevel.MEDIUM,
        subject=f"tool {name!r}",
        checks=checks,
        source="secure-default",
    )


def _extract_command_arg(args: Mapping[str, Any]) -> str | Sequence[str] | None:
    for key in COMMAND_ARG_KEYS:
        value = args.get(key)
        if value is None:
            continue
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, (list, tuple)) and value:
            return [str(item) for item in value]
    return None


def _extract_path_args(args: Mapping[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in PATH_ARG_KEYS:
        value = args.get(key)
        if value is None:
            continue
        if isinstance(value, (list, tuple, set, frozenset)):
            paths.extend(str(item) for item in value if item is not None)
        elif isinstance(value, (str, os.PathLike)) and str(value):
            paths.append(os.fspath(value))
    return paths


# ---------------------------------------------------------------------------
# Public evaluators
# ---------------------------------------------------------------------------


def evaluate_tool(
    tool_name: str,
    args: Mapping[str, Any] | None = None,
    *,
    policy: PermissionPolicy | None = None,
    workspace_root: str | os.PathLike[str] | None = None,
    workspace_trusted: bool | None = None,
    approval_mode: ApprovalMode | str | None = None,
) -> PermissionResult:
    """Evaluate a tool call by name against ``ToolRule``s + secure defaults.

    Only name-level checks are performed here; :func:`evaluate_mutation`
    additionally runs command + filesystem checks for mutating tools.  ``args``
    is used for risk/explanation (and shell danger detection in fallback),
    not to execute anything.
    """
    name = str(tool_name or "").strip()
    subject = f"tool {name!r}"
    args_map: Mapping[str, Any] = args or {}
    pol = _policy(policy, workspace_root)
    trusted = _workspace_trusted(pol, workspace_trusted)
    mode = _approval_mode(pol, approval_mode)
    mutating = name.lower() in MUTATING_TOOLS or name.lower() in SHELL_TOOLS or name.lower().startswith(("write_", "edit_", "delete_", "remove_", "create_", "replace_"))

    if not name:
        return _result(PermissionDecision.DENY, explanation="empty tool name denied", risk=RiskLevel.MEDIUM, subject=subject, checks=["name check"])

    matches: list[tuple[Rule, int]] = []
    for order, rule in enumerate(pol.tool_rules):
        if rule.matches(name):
            matches.append((rule, order))
    checks = ["tool-name matching", "deny > ask > allow precedence", "specificity + insertion order", "workspace trust", "approval mode", "secure-default fallback"]

    combined = _combine_matching_rules(matches, subject=subject, checks=checks)
    if combined is None:
        combined = _tool_fallback(name, args_map, trusted=trusted)
    else:
        combined_risk = combined.risk
        combined = replace(combined, checks=tuple(checks))
        # matching rules cannot weaken a dangerous shell invocation
        if name.lower() in SHELL_TOOLS:
            command = _extract_command_arg(args_map)
            if command:
                danger = assess_dangerous_command(command)
                if danger:
                    risk = max((finding.severity for finding in danger), key=_RISK_ORDER.__getitem__)
                    hard = any(f.severity in {RiskLevel.HIGH, RiskLevel.CRITICAL} for f in danger)
                    danger_explanation = "; ".join(f.message for f in danger)
                    if any(r.decision == PermissionDecision.DENY for r in combined.matched_rules if isinstance(r, ToolRule)):
                        pass
                    if combined.decision == PermissionDecision.DENY:
                        combined = replace(combined, risk=max(combined_risk, risk, key=_RISK_ORDER.__getitem__))
                    elif any(f.severity == RiskLevel.CRITICAL for f in danger):
                        combined = _result(
                            PermissionDecision.DENY,
                            explanation=f"matching {combined.decision.value} rule cannot weaken dangerous command; {danger_explanation}",
                            risk=risk,
                            subject=subject,
                            matched_rules=combined.matched_rules,
                            checks=combined.checks + ("dangerous-command scan",),
                            source="dangerous-command",
                        )
                    elif hard:
                        if combined.decision != PermissionDecision.DENY:
                            combined = _result(
                                PermissionDecision.ASK,
                                explanation=f"matching {combined.decision.value} rule cannot weaken dangerous command; {danger_explanation}",
                                risk=risk,
                                subject=subject,
                                matched_rules=combined.matched_rules,
                                checks=combined.checks + ("dangerous-command scan",),
                                source="dangerous-command",
                                hard_ask=True,
                            )

    raw_decision = _apply_workspace_trust(combined.decision, mutating=mutating, workspace_trusted=trusted)
    if raw_decision != combined.decision:
        combined = replace(
            combined,
            decision=raw_decision,
            explanation=combined.explanation + "; downgraded because workspace is not trusted",
            source="workspace-trust" if combined.source != "dangerous-command" else combined.source,
            hard_ask=combined.hard_ask or raw_decision == PermissionDecision.DENY,
        )
    final_decision = apply_approval_mode(
        combined.decision,
        mode,
        risk=combined.risk,
        mutating=mutating,
        hard_ask=combined.hard_ask,
    )
    if final_decision != combined.decision:
        combined = replace(combined, decision=final_decision, explanation=combined.explanation + f"; approval mode {mode.value} -> {final_decision.value}")
    return replace(combined, decision=final_decision)


def evaluate_command(
    command: str | Sequence[str],
    *,
    policy: PermissionPolicy | None = None,
    workspace_root: str | os.PathLike[str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    workspace_trusted: bool | None = None,
    approval_mode: ApprovalMode | str | None = None,
) -> PermissionResult:
    """Evaluate a shell command string or argv list *without executing it*."""
    pol = _policy(policy, workspace_root)
    root = _workspace_root(pol, workspace_root)
    trusted = _workspace_trusted(pol, workspace_trusted)
    mode = _approval_mode(pol, approval_mode)
    tokens = normalize_command(command)
    raw = command if isinstance(command, str) else " ".join(str(token) for token in command)
    subject = f"command {raw!r}"
    checks = [
        "command normalization",
        "command pattern matching",
        "shell metacharacter check",
        "dangerous-command scan",
        "deny > ask > allow precedence",
        "matching deny scanned across shell segments",
        "workspace trust",
        "approval mode",
    ]

    if not tokens or not any(token.strip() for token in tokens):
        return _result(PermissionDecision.DENY, explanation="empty command denied", risk=RiskLevel.MEDIUM, subject=subject, checks=checks)

    # Workspace trust + containment for an explicitly provided cwd.
    if cwd is not None:
        cwd_info = _prepare_path(root, os.fspath(cwd))
        if not cwd_info.resolved_contained and not pol.allow_outside_workspace:
            return _result(
                PermissionDecision.DENY,
                explanation=f"working directory escapes workspace root {root}: {cwd!r}; resolved={cwd_info.resolved}; {_symlink_escape_details(root, cwd_info.lexical, cwd_info.resolved)}",
                risk=RiskLevel.HIGH,
                subject=subject,
                checks=checks + ["cwd containment", "symlink escape check"],
                source="containment",
            )

    matching: list[tuple[Rule, int]] = []
    matching_deny_anywhere = False
    for order, rule in enumerate(pol.command_rules):
        if rule.matches(tokens):
            matching.append((rule, order))
            if rule.decision == PermissionDecision.DENY:
                matching_deny_anywhere = True
        # For compound shell input, ensure matching DENY scans recoverable segments.
        if rule.decision == PermissionDecision.DENY and isinstance(command, str) and has_shell_meta(command):
            for segment in _split_shell_operators(command):
                if rule.matches(segment):
                    matching.append((rule, order))
                    matching_deny_anywhere = True
                    break

    shell_meta = has_shell_meta(raw) if isinstance(command, str) else _tokens_contain_shell_meta(tokens)
    dangerous = assess_dangerous_command(command)
    dangerous_messages = [finding.message for finding in dangerous]
    dangerous_severity = max((finding.severity for finding in dangerous), key=_RISK_ORDER.__getitem__, default=RiskLevel.LOW)
    dangerous_rules = ", ".join(sorted({finding.rule for finding in dangerous}))

    combined = _combine_matching_rules(matching, subject=subject, checks=checks)

    # If shell metacharacters are present, only explicit matching rules or
    # dangerous scans can speak; matching ALLOW prefixes are not trusted for
    # unscanned trailing shell syntax.  A matching ALLOW does not weaken
    # dangerous findings.
    if shell_meta:
        if combined is not None and combined.decision == PermissionDecision.ALLOW and not matching_deny_anywhere:
            has_ask_or_deny = any(rule.decision != PermissionDecision.ALLOW for rule in combined.matched_rules if isinstance(rule, CommandRule))
            if not has_ask_or_deny:
                combined = None
        # Re-add matching deny results already collected.

    if any(r.decision == PermissionDecision.DENY for r in combined.matched_rules if isinstance(r, CommandRule)) if combined else matching_deny_anywhere:
        final = combined if combined and combined.decision == PermissionDecision.DENY else _result(PermissionDecision.DENY, explanation="matching deny", risk=RiskLevel.HIGH, subject=subject, checks=checks)
        return replace(final, decision=PermissionDecision.DENY)

    # Dangerous findings -------------------------------------------------
    if dangerous:
        danger_explanation = "dangerous command findings: " + "; ".join(dangerous_messages) + f" (rules: {dangerous_rules})"
        if combined is not None and combined.decision == PermissionDecision.DENY:
            combined = replace(combined, risk=max(combined.risk, dangerous_severity, key=_RISK_ORDER.__getitem__), explanation=combined.explanation + "; " + danger_explanation)
        elif dangerous_severity == RiskLevel.CRITICAL:
            combined = _result(
                PermissionDecision.DENY,
                explanation=danger_explanation + ("; matching allow cannot weaken dangerous findings" if combined and combined.decision == PermissionDecision.ALLOW else ""),
                risk=dangerous_severity,
                subject=subject,
                matched_rules=combined.matched_rules if combined else (),
                checks=checks,
                source="dangerous-command",
            )
        else:
            # HIGH and other dangerous findings at least require a human.
            if combined is None or _RESTRICTIVENESS[combined.decision] < _RESTRICTIVENESS[PermissionDecision.ASK]:
                combined = _result(
                    PermissionDecision.ASK,
                    explanation=danger_explanation + ("; matching allow cannot weaken dangerous findings" if combined and combined.decision == PermissionDecision.ALLOW else ""),
                    risk=max(dangerous_severity, combined.risk if combined else RiskLevel.LOW, key=_RISK_ORDER.__getitem__),
                    subject=subject,
                    matched_rules=combined.matched_rules if combined else (),
                    checks=checks,
                    source="dangerous-command",
                    hard_ask=True,
                )
            else:
                combined = replace(combined, risk=max(combined.risk, dangerous_severity, key=_RISK_ORDER.__getitem__), hard_ask=combined.hard_ask or combined.decision != PermissionDecision.DENY, explanation=combined.explanation + "; " + danger_explanation)

    # Rule / fallback decision -------------------------------------------
    read_only = _is_read_only_command(tokens)
    if combined is None:
        if shell_meta:
            combined = _result(
                PermissionDecision.ASK,
                explanation="no matching rule; compound/redirected shell command requires explicit approval because not every segment can be verified",
                risk=RiskLevel.HIGH,
                subject=subject,
                checks=checks,
                source="shell-meta",
                hard_ask=True,
            )
        else:
            combined = _result(
                PermissionDecision.ALLOW if (read_only and trusted) else PermissionDecision.ASK,
                explanation=(
                    "no matching rule; read-only command allowed in trusted workspace"
                    if read_only and trusted
                    else "no matching rule; command requires explicit approval in secure-default policy"
                ),
                risk=RiskLevel.LOW if read_only else RiskLevel.MEDIUM,
                subject=subject,
                checks=checks,
                source="secure-default",
            )

    trusted_decision = _apply_workspace_trust(combined.decision, mutating=not read_only, workspace_trusted=trusted)
    if trusted_decision != combined.decision:
        combined = replace(combined, decision=trusted_decision, explanation=combined.explanation + "; downgraded because workspace is not trusted")

    final_decision = apply_approval_mode(
        combined.decision,
        mode,
        risk=combined.risk,
        mutating=not read_only,
        hard_ask=combined.hard_ask,
    )
    if final_decision != combined.decision:
        combined = replace(combined, decision=final_decision, explanation=combined.explanation + f"; approval mode {mode.value} -> {final_decision.value}")
    return replace(combined, decision=final_decision)


def evaluate_path(
    path: str | os.PathLike[str],
    *,
    mode: Literal["read", "write", "read_write"] = "read",
    policy: PermissionPolicy | None = None,
    workspace_root: str | os.PathLike[str] | None = None,
    workspace_trusted: bool | None = None,
    approval_mode: ApprovalMode | str | None = None,
    access: FilesystemAccess | str | None = None,  # alias for mode-style checks
) -> PermissionResult:
    """Evaluate read/write filesystem access under workspace + rules.

    ``mode="read"`` checks reading; ``mode="write"`` checks creating,
    overwriting, editing, deleting, or renaming; ``mode="read_write"`` checks
    both (strictest wins).  ``path`` may be relative to ``workspace_root``,
    contain ``..``, or be absolute.  Symlinks are resolved to detect escapes.
    """
    if access is not None and mode == "read":
        parsed_access = FilesystemAccess.parse(access)
        if parsed_access == FilesystemAccess.WRITE:
            mode = "write"
        elif parsed_access == FilesystemAccess.READ_WRITE:
            mode = "read_write"
    if mode == "read_write":
        read_result = evaluate_path(path, mode="read", policy=policy, workspace_root=workspace_root, workspace_trusted=workspace_trusted, approval_mode=ApprovalMode.ASK)
        write_result = evaluate_path(path, mode="write", policy=policy, workspace_root=workspace_root, workspace_trusted=workspace_trusted, approval_mode=ApprovalMode.ASK)
        combined = _combine_results(
            [read_result, write_result],
            subject=f"path {os.fspath(path)!r} read_write",
            checks=["read check", "write check", "strictest wins"],
        )
        pol = _policy(policy, workspace_root)
        return _finish_with_approval(combined, _approval_mode(pol, approval_mode), mutating=True, workspace_trusted=trusted if (trusted := _workspace_trusted(pol, workspace_trusted)) else trusted)
    if mode not in {"read", "write"}:
        raise ValueError("mode must be read | write | read_write")

    pol = _policy(policy, workspace_root)
    root = _workspace_root(pol, workspace_root)
    trusted = _workspace_trusted(pol, workspace_trusted)
    appr_mode = _approval_mode(pol, approval_mode)
    mutating = mode == "write"
    raw_path = os.fspath(path)
    subject = f"path {raw_path!r} mode={mode}"
    checks = [
        "workspace containment",
        "'..' traversal check",
        "symlink resolution + symlink escape check (current filesystem state)",
        "lexical + resolved + relative + basename pattern matching",
        "filesystem access read/write filtering",
        "deny > ask > allow precedence",
        "protected workspace metadata + sensitive files" if mutating or pol.protect_sensitive_paths else "protected checks",
        "workspace trust",
        "approval mode",
    ]

    if raw_path == "":
        return _result(PermissionDecision.DENY, explanation="empty path denied", risk=RiskLevel.MEDIUM, subject=subject, checks=checks)

    info = _prepare_path(root, raw_path)
    inside = info.resolved_contained
    matches: list[tuple[Rule, int]] = []
    matching_other_access_non_deny = False
    for order, rule in enumerate(pol.filesystem_rules):
        if not _path_matches_pattern(rule.pattern, info, root):
            continue
        if not rule.applies_to(mode):
            if rule.decision != PermissionDecision.DENY:
                matching_other_access_non_deny = True
            continue
        matches.append((rule, order))

    matching_deny = any(rule.decision == PermissionDecision.DENY for rule, _order in matches)

    # Containment is a hard floor, not something matching ALLOW can weaken.
    containment_deny: PermissionResult | None = None
    if not inside and not pol.allow_outside_workspace:
        if info.symlink_escape:
            reason = "symlink escape"
        elif info.traversal:
            reason = "lexical '..' traversal escape"
        elif not info.lexical_contained:
            reason = "absolute path outside workspace" if os.path.isabs(os.path.expanduser(raw_path)) else "workspace escape"
        else:
            reason = "symlink escape / resolved path outside workspace"
        detail = _symlink_escape_details(root, info.lexical, info.resolved)
        containment_deny = _result(
            PermissionDecision.DENY,
            explanation=(
                f"denied {mode} {raw_path!r}: {reason}; workspace_root={root}; lexical={info.lexical}; "
                f"resolved={info.resolved}; {detail}; matching allow cannot weaken containment"
            ),
            risk=RiskLevel.HIGH,
            subject=subject,
            checks=checks + ["deny precedence"],
            source="containment",
        )

    protected_deny: PermissionResult | None = None
    if mutating and inside:
        protected_reason = _check_protected_write(info, root, pol.protected_metadata_names)
        if protected_reason:
            protected_deny = _result(
                PermissionDecision.DENY,
                explanation=f"denied write {raw_path!r}: {protected_reason}; matching allow cannot weaken protected paths",
                risk=RiskLevel.HIGH,
                subject=subject,
                checks=checks,
                source="protected-path",
            )
        if pol.protect_sensitive_paths:
            sensitive_reason = _check_sensitive_path(info, root)
            if sensitive_reason:
                protected_deny = _result(
                    PermissionDecision.DENY,
                    explanation=f"denied {mode} {raw_path!r}: {sensitive_reason}; matching allow cannot weaken sensitive-path checks",
                    risk=RiskLevel.HIGH,
                    subject=subject,
                    checks=checks,
                    source="sensitive-path",
                )
    elif pol.protect_sensitive_paths and mode == "read" and inside:
        sensitive_reason = _check_sensitive_path(info, root)
        if sensitive_reason:
            protected_deny = _result(
                PermissionDecision.DENY,
                explanation=f"denied read {raw_path!r}: {sensitive_reason}; matching allow cannot weaken sensitive-path checks",
                risk=RiskLevel.HIGH,
                subject=subject,
                checks=checks,
                source="sensitive-path",
            )

    # Hard checks first, but preserve which explicit rules matched for output.
    for hard_deny in (containment_deny, protected_deny):
        if hard_deny is not None:
            hard_deny_matches = tuple(rule for rule, _ in matches if rule.decision == PermissionDecision.DENY)
            hard_deny = replace(hard_deny, matched_rules=hard_deny_matches + hard_deny.matched_rules)
            final = apply_approval_mode(PermissionDecision.DENY, appr_mode, risk=hard_deny.risk, mutating=mutating, hard_ask=True)
            return replace(hard_deny, decision=final)

    if matching_deny:
        combined = _combine_matching_rules(matches, subject=subject, checks=checks)
        assert combined is not None
        combined = replace(combined, decision=PermissionDecision.DENY, checks=checks)
    else:
        combined = _combine_matching_rules(matches, subject=subject, checks=checks)
        if combined is None:
            if inside:
                if matching_other_access_non_deny:
                    decision = PermissionDecision.ASK
                    explanation = f"matching rule(s) on path do not grant {mode}; explicit approval required: {info.resolved}"
                elif mutating:
                    decision = PermissionDecision.ASK
                    explanation = (
                        f"no matching rule; {mode} inside trusted workspace requires explicit approval"
                        if trusted
                        else f"no matching rule; {mode} inside untrusted workspace"
                    )
                else:
                    decision = PermissionDecision.ALLOW if trusted else PermissionDecision.ASK
                    explanation = (
                        f"no matching rule; read inside trusted workspace allowed: {info.resolved}"
                        if trusted
                        else f"no matching rule; read inside untrusted workspace requires approval: {info.resolved}"
                    )
                risk = RiskLevel.LOW if mode == "read" else RiskLevel.MEDIUM
            else:
                decision = PermissionDecision.ASK
                explanation = f"no matching rule; path outside workspace requires explicit approval and containment checks: {info.resolved}"
                risk = RiskLevel.HIGH
            combined = _result(decision, explanation=explanation, risk=risk, subject=subject, checks=checks, source="secure-default")

    trusted_decision = _apply_workspace_trust(combined.decision, mutating=mutating, workspace_trusted=trusted)
    if trusted_decision != combined.decision:
        combined = replace(combined, decision=trusted_decision, explanation=combined.explanation + "; downgraded because workspace is not trusted")

    final_decision = apply_approval_mode(combined.decision, appr_mode, risk=combined.risk, mutating=mutating, hard_ask=combined.hard_ask)
    if final_decision != combined.decision:
        combined = replace(combined, decision=final_decision, explanation=combined.explanation + f"; approval mode {appr_mode.value} -> {final_decision.value}")
    return replace(combined, decision=final_decision)


def evaluate_network(
    target: str,
    *,
    policy: PermissionPolicy | None = None,
    scheme: str | None = None,
    protocol: str | None = None,
    port: int | None = None,
    method: str | None = None,
    workspace_trusted: bool | None = None,
    approval_mode: ApprovalMode | str | None = None,
    workspace_root: str | os.PathLike[str] | None = None,
) -> PermissionResult:
    """Evaluate an outbound/inbound network request target (host or URL).

    No network access is performed.  ``target`` may be ``host``, ``host:port``,
    or a URL.  ``scheme`` / ``protocol`` / ``port`` fill in details not
    present in ``target``.  ``method`` is accepted for callers; matching on
    HTTP method requires explicit caller-side checks (no NetworkRule field).
    """
    pol = _policy(policy, workspace_root)
    trusted = _workspace_trusted(pol, workspace_trusted)
    mode = _approval_mode(pol, approval_mode)
    raw = str(target).strip()
    subject = f"network {raw!r}"

    parsed_scheme, host, parsed_port = _parse_network_target(raw)
    actual_scheme = (scheme or protocol or parsed_scheme or "").strip().lower()
    actual_protocol = (protocol or actual_scheme).strip().lower()
    actual_port = port if port is not None else parsed_port
    if actual_port is None and actual_scheme:
        actual_port = _default_port(actual_scheme)

    checks = [
        "host normalization",
        "scheme/protocol + port extraction",
        "exact / wildcard / scoped-wildcard host matching",
        "protocol + port restriction",
        "deny > ask > allow precedence",
        "workspace trust",
        "approval mode",
        "secure-default deny network",
    ]

    if not host:
        return _result(PermissionDecision.DENY, explanation="empty or invalid network target denied", risk=RiskLevel.MEDIUM, subject=subject, checks=checks, source="validation")

    matches: list[tuple[Rule, int]] = []
    for order, rule in enumerate(pol.network_rules):
        if rule.matches(host, protocol=actual_protocol or None, scheme=actual_scheme or None, port=actual_port):
            matches.append((rule, order))

    combined = _combine_matching_rules(matches, subject=subject, checks=checks + ([f"method={method}"] if method else []))
    if combined is None:
        combined = _result(
            PermissionDecision.DENY,
            explanation=f"no matching rule; network access to {host!r} denied by secure default (network requires explicit allow/ask)",
            risk=RiskLevel.MEDIUM,
            subject=subject,
            checks=checks,
            source="secure-default",
        )

    trusted_decision = _apply_workspace_trust(combined.decision, mutating=True, workspace_trusted=trusted)
    if trusted_decision != combined.decision:
        combined = replace(combined, decision=trusted_decision, explanation=combined.explanation + "; downgraded because workspace is not trusted")
    final_decision = apply_approval_mode(combined.decision, mode, risk=combined.risk, mutating=True, hard_ask=combined.hard_ask)
    if final_decision != combined.decision:
        combined = replace(combined, decision=final_decision, explanation=combined.explanation + f"; approval mode {mode.value} -> {final_decision.value}")
    return replace(combined, decision=final_decision)


def evaluate_mutation(
    tool_name: str,
    args: Mapping[str, Any] | None = None,
    *,
    policy: PermissionPolicy | None = None,
    workspace_root: str | os.PathLike[str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    workspace_trusted: bool | None = None,
    approval_mode: ApprovalMode | str | None = None,
) -> PermissionResult:
    """Evaluate a mutating tool call with tool + command + filesystem checks.

    Strictest result wins; matching/implicit ``DENY`` always overrides
    ``ALLOW`` / ``ASK``.  Nothing is executed.  Path arguments are checked in
    ``write`` mode.  Shell-like tools run :func:`evaluate_command`.  Unknown
    mutations are denied by secure defaults.  Workspace trust + approval mode
    are applied once to the combined result.
    """
    name = str(tool_name or "").strip()
    args_map: Mapping[str, Any] = args or {}
    pol = _policy(policy, workspace_root)
    root = _workspace_root(pol, workspace_root)
    trusted = _workspace_trusted(pol, workspace_trusted)
    mode = _approval_mode(pol, approval_mode)
    subject = f"mutation {name!r}"
    checks = ["evaluate_tool", "evaluate_command", "evaluate_path(write)", "combined strictest-wins", "deny precedence", "workspace trust", "approval mode"]

    results: list[PermissionResult] = [
        evaluate_tool(name, args_map, policy=pol, workspace_trusted=trusted, approval_mode=ApprovalMode.ASK, workspace_root=root)
    ]
    lowered = name.lower()

    if lowered in SHELL_TOOLS or any(key in args_map for key in COMMAND_ARG_KEYS):
        command = _extract_command_arg(args_map)
        if command is not None:
            raw_cwd = cwd or args_map.get("cwd") or root
            results.append(
                evaluate_command(
                    command,
                    policy=pol,
                    workspace_root=root,
                    cwd=raw_cwd,
                    workspace_trusted=trusted,
                    approval_mode=ApprovalMode.ASK,
                )
            )
            command_cwd = Path(os.fspath(raw_cwd)).expanduser()
            if not command_cwd.is_absolute():
                command_cwd = root / command_cwd
            command_cwd = command_cwd.resolve(strict=False)
            for raw_redirect in _extract_shell_write_paths(command):
                expanded_redirect = os.path.expanduser(raw_redirect)
                redirect_path = Path(expanded_redirect)
                check_path: Path | str = redirect_path if redirect_path.is_absolute() else command_cwd / redirect_path
                results.append(
                    evaluate_path(
                        check_path,
                        mode="write",
                        policy=pol,
                        workspace_root=root,
                        workspace_trusted=trusted,
                        approval_mode=ApprovalMode.ASK,
                    )
                )

    for raw_path in _extract_path_args(args_map):
        results.append(
            evaluate_path(
                raw_path,
                mode="write",
                policy=pol,
                workspace_root=root,
                workspace_trusted=trusted,
                approval_mode=ApprovalMode.ASK,
            )
        )

    # `cwd` for shell-like mutation is checked above. No invented paths.

    combined = _combine_results(results, subject=subject, checks=checks)
    raw_decision = _apply_workspace_trust(combined.decision, mutating=True, workspace_trusted=trusted)
    if raw_decision != combined.decision:
        combined = replace(combined, decision=raw_decision, explanation=combined.explanation + "; downgraded because workspace is not trusted")
    final_decision = apply_approval_mode(combined.decision, mode, risk=combined.risk, mutating=True, hard_ask=combined.hard_ask)
    if final_decision != combined.decision:
        combined = replace(combined, decision=final_decision, explanation=combined.explanation + f"; approval mode {mode.value} -> {final_decision.value}")
    return replace(combined, decision=final_decision)


def _combine_results(results: list[PermissionResult], *, subject: str, checks: Iterable[str]) -> PermissionResult:
    if not results:
        return _result(PermissionDecision.DENY, explanation="no checks produced a verdict; fail closed", risk=RiskLevel.MEDIUM, subject=subject, checks=checks)
    decision = strictest_decision([result.decision for result in results])
    winners = [result for result in results if result.decision == decision]
    winner = winners[0]
    matched_rules = tuple(rule for result in results for rule in result.matched_rules)
    check_lines = list(dict.fromkeys([*checks, *(check for result in results for check in result.checks)]))
    summaries = []
    for result in results:
        summaries.append(f"{result.decision.value}: {result.explanation}")
    explanation = (
        f"combined {len(results)} checks; strictest decision={decision.value}; deny overrides allow/ask; "
        f"winning check: {winner.explanation}\nChecks:\n- " + "\n- ".join(summaries)
    )
    return PermissionResult(
        decision=decision,
        explanation=explanation,
        risk=max((result.risk for result in results), key=_RISK_ORDER.__getitem__, default=RiskLevel.LOW),
        subject=subject,
        matched_rules=matched_rules,
        checks=tuple(check_lines),
        source="combined:" + winner.source,
        hard_ask=any(result.hard_ask for result in results),
    )


def _finish_with_approval(result: PermissionResult, mode: ApprovalMode, *, mutating: bool, workspace_trusted: bool) -> PermissionResult:
    trusted_result = _apply_workspace_trust(result.decision, mutating=mutating, workspace_trusted=workspace_trusted)
    current = replace(result, decision=trusted_result) if trusted_result != result.decision else result
    final = apply_approval_mode(current.decision, mode, risk=current.risk, mutating=mutating, hard_ask=current.hard_ask)
    if final != current.decision:
        current = replace(current, decision=final, explanation=current.explanation + f"; approval mode {mode.value} -> {final.value}")
    return current


# -- network target parsing ------------------------------------------------


def normalize_network_host(raw: str) -> str:
    host = str(raw or "").strip().lower()
    if not host:
        return ""
    if host.startswith("["):
        end = host.find("]")
        if end != -1:
            inside = host[1:end]
            rest = host[end + 1 :]
            if rest.startswith(":") and rest[1:].isdigit():
                return inside.rstrip(".")
            if not rest:
                return inside.rstrip(".")
            return inside.rstrip(".")
    # Strip a single :port suffix for ordinary hosts (not IPv6).
    if host.count(":") == 1:
        candidate, port = host.rsplit(":", 1)
        if candidate and port.isdigit():
            host = candidate
    host = host.strip().lower().rstrip(".")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    return host


def _parse_network_target(raw: str) -> tuple[str, str, int | None]:
    if not raw:
        return "", "", None
    target = raw.strip()
    scheme = ""
    rest = target
    if "://" in target:
        scheme, rest = target.split("://", 1)
        scheme = scheme.strip().lower()
    elif re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) and not target.lower().startswith("localhost:"):
        # scheme:... forms (e.g. mailto:); only split http-style safely
        candidate_scheme, candidate_rest = target.split(":", 1)
        if candidate_rest.startswith("//") or candidate_scheme.lower() in {"http", "https", "ws", "wss", "ftp", "tcp", "udp", "socks5", "socks5h"}:
            scheme = candidate_scheme.lower()
            rest = candidate_rest.lstrip("/") if candidate_rest.startswith("//") else candidate_rest
    # Strip path/query/fragment.
    rest = rest.split("#", 1)[0].split("?", 1)[0].split("/", 1)[0]
    # Strip userinfo.
    if "@" in rest:
        rest = rest.rsplit("@", 1)[-1]
    port: int | None = None
    host = rest
    if host.startswith("["):
        end = host.find("]")
        if end != -1:
            inside = host[1:end]
            suffix = host[end + 1 :]
            if suffix.startswith(":") and suffix[1:].isdigit():
                port = int(suffix[1:])
            return scheme, inside.lower().rstrip("."), port
    if host.count(":") == 1:
        candidate, port_text = host.rsplit(":", 1)
        if candidate and port_text.isdigit():
            host = candidate
            port = int(port_text)
    host = host.strip().lower().rstrip(".")
    return scheme, host, port


def _default_port(scheme: str) -> int | None:
    return {
        "http": 80,
        "ws": 80,
        "https": 443,
        "wss": 443,
        "ftp": 21,
        "ssh": 22,
        "smtp": 25,
        "dns": 53,
        "tcp": None,
        "udp": None,
    }.get(scheme.lower())


# ---------------------------------------------------------------------------
# Sandbox planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SandboxConfig:
    """Configuration for *planning* an OS sandbox; nothing is enforced."""

    backend: SandboxBackend = SandboxBackend.AUTO
    workspace_root: Path | str | None = None
    writable_roots: tuple[Path | str, ...] = ()
    read_only_roots: tuple[Path | str, ...] = (Path("/"),)  # read-only root is the bwrap/Seatbelt default
    denied_paths: tuple[Path | str, ...] = ()
    allow_network: bool = False
    network_allowed_hosts: tuple[str, ...] = ()  # recorded; needs managed proxy for per-host OS filtering
    require_sandbox: bool = False
    execution_enabled: bool = False  # hard-coded false for safety in this module
    command_cwd: Path | str | None = None
    env_allowlist: tuple[str, ...] = ()
    timeout_seconds: int | None = None
    include_protected_metadata: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", SandboxBackend.parse(self.backend))
        object.__setattr__(self, "writable_roots", tuple(self.writable_roots))
        object.__setattr__(self, "read_only_roots", tuple(self.read_only_roots))
        object.__setattr__(self, "denied_paths", tuple(self.denied_paths))
        object.__setattr__(self, "network_allowed_hosts", tuple(str(host).strip().lower() for host in self.network_allowed_hosts if str(host).strip()))
        # Execution cannot be silently enabled; only a verified runner may act.
        object.__setattr__(self, "execution_enabled", False)

    @classmethod
    def secure_defaults(cls, workspace_root: Path | str | None = None, **kwargs: Any) -> SandboxConfig:
        return cls(backend=SandboxBackend.AUTO, workspace_root=workspace_root, allow_network=False, require_sandbox=False, **kwargs)


@dataclass(frozen=True)
class SandboxPlan:
    """A *planned* sandboxed command.  Nothing has been executed or verified."""

    original_command: tuple[str, ...]
    wrapped_command: tuple[str, ...]
    backend: SandboxBackend
    requested_backend: SandboxBackend
    available: bool
    wraps_command: bool
    explanation: str
    checks: tuple[str, ...] = ()
    planned_only: tuple[str, ...] = PLANNED_ONLY
    unavailable_reason: str | None = None
    fallback: str = "unsandboxed-policy-only"
    fallback_used: bool = True
    profile: str | None = None  # e.g. generated Seatbelt SBPL
    profile_name: str | None = None
    workspace_root: str = ""
    writable_roots: tuple[str, ...] = ()
    denied_paths: tuple[str, ...] = ()
    allow_network: bool = False
    network_allowed_hosts: tuple[str, ...] = ()
    runtime_verified: bool = False
    os_sandbox_available: bool = False
    os_sandbox_enforced: bool = False
    execution_enabled: bool = False
    sandboxed: bool = False  # property-style honesty flag; always false here
    requires_verified_runner: bool = True
    notes: tuple[str, ...] = ()

    # aliases / convenience
    @property
    def command(self) -> tuple[str, ...]:
        return self.wrapped_command

    @property
    def original_argv(self) -> tuple[str, ...]:
        return self.original_command

    @property
    def wrapped_argv(self) -> tuple[str, ...]:
        return self.wrapped_command

    @property
    def argv(self) -> tuple[str, ...]:
        return self.wrapped_command

    @property
    def fallback_command(self) -> tuple[str, ...]:
        return self.original_command

    @property
    def planned_sandbox(self) -> bool:
        return self.wraps_command

    @property
    def would_sandbox(self) -> bool:
        return self.wraps_command

    @property
    def policy_only(self) -> bool:
        return not self.wraps_command

    @property
    def enforced_checks(self) -> tuple[str, ...]:
        return self.checks


def _which(program: str) -> str | None:
    """``shutil.which`` wrapper (patchable in tests); never executes anything."""
    return shutil.which(program)


def _host_platform() -> str:
    if os.name == "nt":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("linux"):
        return "linux"
    return sys.platform


def _command_argv(command: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(command, str):
        return tuple(normalize_command(command))
    return tuple(str(token) for token in command)


def sandbox_backend_available(backend: SandboxBackend | str, *, platform: str | None = None) -> tuple[bool, str]:
    """Report whether a backend *binary/platform* appears available.

    Availability is not verification.  No sandbox helper is run; runtime
    namespace/profile checks are listed as merely planned.
    """
    parsed = SandboxBackend.parse(backend)
    host = platform or _host_platform()
    if parsed in {SandboxBackend.NONE, SandboxBackend.POLICY_ONLY}:
        return True, "no OS sandbox requested; in-process policy checks only"
    if parsed == SandboxBackend.BUBBLEWRAP:
        if host != "linux":
            return False, f"bubblewrap `bwrap` sandboxing is only planned on Linux; current platform is {host}"
        bwrap = _which("bwrap")
        if not bwrap:
            return False, "`bwrap` (Bubblewrap) is not installed on PATH; no OS sandbox would be applied"
        return True, f"`bwrap` found at {bwrap}; runtime namespace/verification checks are not performed"
    if parsed == SandboxBackend.SEATBELT:
        if host != "macos":
            return False, f"macOS Seatbelt `sandbox-exec` is only planned on macOS; current platform is {host}"
        sandbox_exec = "/usr/bin/sandbox-exec"
        if not (os.path.isfile(sandbox_exec) and os.access(sandbox_exec, os.X_OK)):
            return False, "`/usr/bin/sandbox-exec` is not available; no OS sandbox would be applied"
        return True, "`/usr/bin/sandbox-exec` found; profile acceptance at runtime is not verified"
    if parsed == SandboxBackend.WINDOWS:
        return (
            False,
            "Windows sandbox backend (restricted token / elevated / MXC) is reported unavailable; "
            "no Windows sandbox service, ACLs, provisioning, token restriction, WFP filtering, or proxy routing is provided",
        )
    if parsed == SandboxBackend.AUTO:
        if host == "linux":
            return sandbox_backend_available(SandboxBackend.BUBBLEWRAP, platform=host)
        if host == "macos":
            return sandbox_backend_available(SandboxBackend.SEATBELT, platform=host)
        if host == "windows":
            return sandbox_backend_available(SandboxBackend.WINDOWS, platform=host)
        return False, f"no supported OS sandbox backend for platform {host}"
    return False, f"unknown sandbox backend {parsed.value}"


def _select_backend(requested: SandboxBackend, host: str) -> SandboxBackend:
    if requested != SandboxBackend.AUTO:
        return requested
    if host == "linux":
        return SandboxBackend.BUBBLEWRAP
    if host == "macos":
        return SandboxBackend.SEATBELT
    if host == "windows":
        return SandboxBackend.WINDOWS
    return SandboxBackend.NONE


def _safe_path(root: Path, raw: Path | str | None, *, default: Path | None = None) -> Path:
    if raw is None:
        return (default or root).expanduser().resolve()
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate.resolve(strict=False)


def _existing_mask_target(path: Path) -> str:
    return str(path)


def _protected_subpaths_for_writable_root(root: Path, protected_names: Iterable[str] = PROTECTED_METADATA_NAMES) -> list[Path]:
    protected = list(protected_names) + [".env", ".env.local", ".env.production", "id_rsa", "id_ed25519", ".ssh", ".aws"]
    found: list[Path] = []
    for name in protected:
        candidate = root / name
        if candidate.exists() or candidate.is_symlink():
            found.append(candidate.resolve(strict=False))
    return found


def _build_bwrap_args(
    command: tuple[str, ...],
    *,
    workspace_root: Path,
    writable_roots: Sequence[Path],
    read_only_roots: Sequence[Path],  # root read-only already; extra ro re-applies
    denied_paths: Sequence[Path],
    protected_paths: Sequence[Path],
    allow_network: bool,
    command_cwd: Path,
    bwrap_program: str = "bwrap",
) -> list[str]:
    args: list[str] = [
        bwrap_program,
        "--new-session",
        "--die-with-parent",
        # read-only root filesystem
        "--ro-bind",
        "/",
        "/",
        # minimal writable devices + fresh proc
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-ipc",
    ]
    if not allow_network:
        args.append("--unshare-net")
    for root in writable_roots:
        root_s = str(root)
        args.extend(["--bind", root_s, root_s])
    # Re-apply read-only protections after writable roots, most-specific last.
    for path in [*read_only_roots, *protected_paths]:
        # Never re-apply `/` read-only after writable roots; root already ro.
        if str(path) == "/":
            continue
        if path.exists() or path.is_symlink():
            path_s = str(path)
            if path.is_dir() and not path.is_symlink():
                args.extend(["--ro-bind", path_s, path_s])
            else:
                args.extend(["--ro-bind", path_s, path_s])
    for path in denied_paths:
        path_s = str(path)
        if path.is_dir() and not path.is_symlink():
            args.extend(["--tmpfs", path_s])
        elif path.exists() or path.is_symlink():
            args.extend(["--ro-bind", "/dev/null", path_s])
        else:
            # Can't safely mask a nonexistent target in a pure plan; note only.
            args.extend(["--tmpfs", path_s]) if path_s.endswith(os.sep) else args.extend(["--ro-bind", "/dev/null", path_s])
    args.extend(["--chdir", str(command_cwd), "--cap-drop", "ALL", "--", *command])
    return args


def _seatbelt_escape(value: str | os.PathLike[str]) -> str:
    text = str(value)
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ")


def _sbpl_path_filter(kind: Literal["subpath", "literal"], path: Path | str) -> str:
    return f'({kind} "{_seatbelt_escape(os.fspath(path))}")'


def generate_seatbelt_profile(
    *,
    workspace_root: Path | str | None = None,
    writable_roots: Sequence[Path | str] = (),
    read_only_roots: Sequence[Path | str] = (Path("/"),),
    denied_paths: Sequence[Path | str] = (),
    allow_network: bool = False,
    network_allowed_hosts: Sequence[str] = (),  # requires managed proxy for per-host filtering
    include_protected_metadata: bool = True,
) -> str:
    """Generate a conservative macOS Seatbelt SBPL profile string.

    Nothing is executed.  ``network_allowed_hosts`` is *not* enforceable in a
    bare Seatbelt profile; per-host filtering would require a managed proxy.
    """
    root = _safe_path(Path.cwd(), workspace_root or Path.cwd())
    writable = [_safe_path(root, path) for path in (writable_roots or [root])]
    read_only = [_safe_path(root, path) for path in read_only_roots] if read_only_roots else [Path("/")]
    denied = [_safe_path(root, path) for path in denied_paths]
    protected: list[Path] = []
    if include_protected_metadata:
        for writable_root in writable:
            for name in PROTECTED_METADATA_NAMES:
                protected.append(writable_root / name)
            for name in (".env", ".ssh", ".aws", "id_rsa", "id_ed25519"):
                protected.append(writable_root / name)
    lines: list[str] = [
        "(version 1)",
        "; generated by pyter.permissions; PLANNED ONLY; not verified; not executed",
        "(deny default)",
        "(allow process-exec)",
        "(allow process-fork)",
        "(allow process-info* (target same-sandbox))",
        "(allow signal (target same-sandbox))",
        "(allow sysctl-read)",
        "(allow file-write-data (require-all (path \"/dev/null\") (vnode-type CHARACTER-DEVICE)))",
    ]
    read_filters = [_sbpl_path_filter("subpath", path) for path in read_only]
    if read_filters:
        lines.append("(allow file-read*\n  " + "\n  ".join(read_filters) + "\n)")
    write_filters = [_sbpl_path_filter("subpath", path) for path in writable]
    if write_filters:
        lines.append("(allow file-write*\n  " + "\n  ".join(write_filters) + "\n)")
    if allow_network:
        lines.append("; per-host filtering requires a managed proxy; bare Seatbelt only provides network on/off")
        lines.append("(allow network-outbound)")
        lines.append("(allow network-inbound)")
        lines.append("(allow network-bind (local ip \"*:*\"))")
    # Deny protected + explicitly denied subpaths LAST so no broader allowance reopens them.
    for path in [*protected, *denied]:
        path_s = os.fspath(path)
        lines.append(f"(deny file-read* (literal \"{_seatbelt_escape(path_s)}\"))")
        lines.append(f"(deny file-read* (subpath \"{_seatbelt_escape(path_s)}\"))")
        lines.append(f"(deny file-write* (literal \"{_seatbelt_escape(path_s)}\"))")
        lines.append(f"(deny file-write* (subpath \"{_seatbelt_escape(path_s)}\"))")
        lines.append(f"(deny file-write-unlink (literal \"{_seatbelt_escape(path_s)}\"))")
    return "\n".join(lines) + "\n"


def generate_seatbelt_command(
    command: str | Sequence[str],
    *,
    profile: str,
    sandbox_exec: str = "/usr/bin/sandbox-exec",
) -> list[str]:
    argv = list(_command_argv(command))
    return [sandbox_exec, "-p", profile, "--", *argv]


def plan_command(
    command: str | Sequence[str],
    *,
    config: SandboxConfig | None = None,
    backend: SandboxBackend | str | None = None,
    cwd: str | os.PathLike[str] | None = None,
    workspace_root: str | os.PathLike[str] | None = None,
    allow_network: bool | None = None,
    writable_roots: Sequence[Path | str] | None = None,
    denied_paths: Sequence[Path | str] | None = None,
    require_sandbox: bool | None = None,
    policy: PermissionPolicy | None = None,
    platform: str | None = None,
) -> SandboxPlan:
    """Plan (never execute) an OS-sandboxed command.

    If an optional backend is unavailable, returns an explicitly honest
    unsandboxed-policy-only plan with ``wrapped_command == original_command``;
    ``os_sandbox_enforced`` / ``sandboxed`` / ``runtime_verified`` are always
    ``False``.  Set ``require_sandbox`` to raise
    :class:`SandboxUnavailableError` instead.
    """
    cfg = config or SandboxConfig(workspace_root=workspace_root)
    original = _command_argv(command)
    if not original or not any(token.strip() for token in original):
        raise ValueError("command must not be empty")

    requested = SandboxBackend.parse(backend if backend is not None else cfg.backend)
    root = _safe_path(Path.cwd(), workspace_root or cfg.workspace_root or os.getcwd())
    command_cwd = _safe_path(root, cwd or cfg.command_cwd or root)
    host = platform or _host_platform()
    net_allowed = cfg.allow_network if allow_network is None else bool(allow_network)
    must_have_sandbox = cfg.require_sandbox if require_sandbox is None else bool(require_sandbox)
    allowed_hosts = tuple(cfg.network_allowed_hosts)

    writable_root_inputs: list[Path | str] = list(cfg.writable_roots)
    if writable_roots is not None:
        writable_root_inputs = list(writable_roots)
    if not writable_root_inputs:
        writable_root_inputs = [root]
    writable = [_safe_path(root, item) for item in writable_root_inputs]
    denied = [_safe_path(root, item) for item in ([*cfg.denied_paths, *(denied_paths or [])])]
    read_only: list[Path] = []
    if requested != SandboxBackend.BUBBLEWRAP:
        read_only = [_safe_path(root, item) for item in cfg.read_only_roots if os.fspath(item) != os.sep]

    selected = _select_backend(requested, host)
    available, availability_reason = sandbox_backend_available(selected if requested != SandboxBackend.AUTO else SandboxBackend.AUTO, platform=host)

    # Resolve AUTO fallback honestly.
    if requested == SandboxBackend.AUTO:
        if not available:
            selected = SandboxBackend.NONE

    wraps = False
    wrapped: tuple[str, ...] = original
    profile: str | None = None
    unavailable_reason: str | None = None
    extra_notes: list[str] = []
    checks = list(ENFORCED_IN_POLICY)
    # Keep sandbox-plan output focused on planned OS checks plus note policy checks are separate.
    checks = []

    if policy is not None:
        policy_result = evaluate_command(list(original), policy=policy, workspace_root=root, cwd=command_cwd, approval_mode=ApprovalMode.ASK)
        checks.append(f"policy evaluate_command -> {policy_result.decision.value}: {policy_result.explanation}")
        if policy_result.decision == PermissionDecision.DENY:
            extra_notes.append("Policy check would deny this command; sandbox planning does not override policy deny.")

    if selected in {SandboxBackend.NONE, SandboxBackend.POLICY_ONLY}:
        reason = availability_reason if selected != SandboxBackend.NONE else "no OS sandbox backend selected"
        if requested in {SandboxBackend.NONE, SandboxBackend.POLICY_ONLY}:
            unavailable_reason = None
            explanation = (
                "No OS sandbox wrapping was requested. Command remains unsandboxed; only in-process permission "
                "policy checks can help; nothing was executed."
            )
            fallback = "none-requested-policy-only"
            fallback_used = False
            available_out = True
        else:
            unavailable_reason = reason
            explanation = (
                f"Sandbox backend {requested.value!r} unavailable: {reason}. "
                "Falling back honestly to unsandboxed-policy-only; command would NOT be OS-sandboxed; "
                "nothing was executed or verified."
            )
            fallback = "unsandboxed-policy-only"
            fallback_used = True
            available_out = False
        if must_have_sandbox:
            raise SandboxUnavailableError(explanation)
    elif selected == SandboxBackend.BUBBLEWRAP:
        if not available:
            unavailable_reason = availability_reason
            explanation = (
                f"Linux Bubblewrap `bwrap` sandbox requested but unavailable: {availability_reason}. "
                "Falling back honestly to unsandboxed-policy-only; no OS sandbox would be applied; "
                "nothing was executed or verified."
            )
            fallback = "unsandboxed-policy-only"
            fallback_used = True
            available_out = False
            if must_have_sandbox:
                raise SandboxUnavailableError(explanation)
        else:
            bwrap_program = _which("bwrap") or "bwrap"
            protected: list[Path] = []
            if cfg.include_protected_metadata:
                for writable_root in writable:
                    protected.extend(_protected_subpaths_for_writable_root(writable_root))
            args = _build_bwrap_args(
                original,
                workspace_root=root,
                writable_roots=writable,
                read_only_roots=[],
                denied_paths=denied,
                protected_paths=protected,
                allow_network=net_allowed,
                command_cwd=command_cwd,
                bwrap_program=bwrap_program,
            )
            wrapped = tuple(args)
            wraps = True
            fallback = "unsandboxed-policy-only-if-unwrapped"
            fallback_used = False
            available_out = True
            extra_notes.append(availability_reason)
            if allowed_hosts:
                extra_notes.append("network_allowed_hosts requires managed proxy; bare --unshare-net only blocks or shares all network.")
            explanation = (
                "Linux Bubblewrap `bwrap` wrapping PLANNED (not executed; not runtime-verified). "
                "If executed by a verified runner, requested isolation includes read-only root, explicit writable "
                "roots, protected re-apply read-only, denied masks, user/pid/ipc namespaces, cap-drop, and "
                + ("network namespace shared." if net_allowed else "network namespace isolated.")
                + " No OS sandbox is currently applied."
            )
    elif selected == SandboxBackend.SEATBELT:
        if not available:
            unavailable_reason = availability_reason
            explanation = (
                f"macOS Seatbelt `sandbox-exec` sandbox requested but unavailable: {availability_reason}. "
                "Profile can still be generated with generate_seatbelt_profile(); falling back honestly to "
                "unsandboxed-policy-only; no OS sandbox would be applied; nothing was executed or verified."
            )
            fallback = "unsandboxed-policy-only"
            fallback_used = True
            available_out = False
            if must_have_sandbox:
                raise SandboxUnavailableError(explanation)
            # We can still generate a profile string for inspection even when unavailable.
            profile = generate_seatbelt_profile(
                workspace_root=root,
                writable_roots=writable,
                read_only_roots=[Path("/")],
                denied_paths=denied,
                allow_network=net_allowed,
                network_allowed_hosts=allowed_hosts,
                include_protected_metadata=cfg.include_protected_metadata,
            )
        else:
            profile = generate_seatbelt_profile(
                workspace_root=root,
                writable_roots=writable,
                read_only_roots=[Path("/")],
                denied_paths=denied,
                allow_network=net_allowed,
                network_allowed_hosts=allowed_hosts,
                include_protected_metadata=cfg.include_protected_metadata,
            )
            wrapped = tuple(generate_seatbelt_command(original, profile=profile))
            wraps = True
            fallback = "unsandboxed-policy-only-if-unwrapped"
            fallback_used = False
            available_out = True
            extra_notes.append(availability_reason)
            if allowed_hosts:
                extra_notes.append("network_allowed_hosts requires managed proxy; bare Seatbelt provides only network on/off.")
            explanation = (
                "macOS Seatbelt `sandbox-exec` wrapping PLANNED with generated SBPL profile (not executed; "
                "profile acceptance not verified). If executed by a verified runner, requested restrictions "
                "include read-only default, writable roots, protected/denied subpaths, network on/off. "
                "No OS sandbox is currently applied."
            )
    elif selected == SandboxBackend.WINDOWS:
        unavailable_reason = availability_reason
        explanation = (
            "Windows sandbox backend reported unavailable. No wrapping generated; no claims of restricted token, "
            "elevated sandbox, MXC, ACLs, WFP, provisioning, or proxy enforcement. Falling back honestly to "
            "unsandboxed-policy-only; nothing was executed or verified."
        )
        fallback = "unsandboxed-policy-only"
        fallback_used = True
        available_out = False
        if must_have_sandbox:
            raise SandboxUnavailableError(explanation)
    else:
        unavailable_reason = availability_reason or f"backend {selected.value} is not supported"
        explanation = f"Sandbox backend {selected.value!r} unavailable; no OS sandbox; policy checks only; nothing executed. {unavailable_reason}"
        fallback = "unsandboxed-policy-only"
        fallback_used = True
        available_out = False
        if must_have_sandbox:
            raise SandboxUnavailableError(explanation)

    return SandboxPlan(
        original_command=original,
        wrapped_command=wrapped,
        backend=SandboxBackend.NONE if fallback_used and not wraps else selected,
        requested_backend=requested,
        available=available_out,
        wraps_command=wraps,
        explanation=explanation + ("\n" + "\n".join(extra_notes) if extra_notes else ""),
        checks=tuple(checks),
        unavailable_reason=unavailable_reason,
        fallback=fallback,
        fallback_used=fallback_used,
        profile=profile,
        workspace_root=str(root),
        writable_roots=tuple(str(item) for item in writable),
        denied_paths=tuple(str(item) for item in denied),
        allow_network=net_allowed,
        network_allowed_hosts=allowed_hosts,
        runtime_verified=False,
        os_sandbox_available=available_out if wraps or selected in {SandboxBackend.BUBBLEWRAP, SandboxBackend.SEATBELT} else False,
        os_sandbox_enforced=False,
        execution_enabled=False,
        sandboxed=False,
        notes=tuple(extra_notes),
    )


# Backwards-friendly alias; name says "plan", never "run".
plan_sandboxed_command = plan_command
make_sandbox_plan = plan_command


# ---------------------------------------------------------------------------
# Policy loading (TOML / JSON)
# ---------------------------------------------------------------------------


_TOOL_RULE_FIELDS = {"pattern", "tool", "name", "decision", "reason", "justification", "risk", "source"}
_COMMAND_RULE_FIELDS = {
    "pattern",
    "command",
    "decision",
    "match_mode",
    "match",
    "reason",
    "justification",
    "risk",
    "source",
}
_FILESYSTEM_RULE_FIELDS = {"pattern", "path", "glob", "decision", "access", "mode", "reason", "justification", "risk", "source"}
_NETWORK_RULE_FIELDS = {"pattern", "host", "domain", "decision", "protocols", "protocol", "ports", "port", "reason", "justification", "risk", "source"}
_TOP_LEVEL_FIELDS = {
    "approval_mode",
    "workspace_trusted",
    "workspace_root",
    "allow_outside_workspace",
    "protect_sensitive_paths",
    "default_decision",
    "tool_rules",
    "command_rules",
    "filesystem_rules",
    "network_rules",
    "tools",
    "commands",
    "filesystem",
    "network",
    "paths",
    "file_rules",
    "workspace",
}
_ACCESS_ALIASES = {
    "read": FilesystemAccess.READ,
    "readonly": FilesystemAccess.READ,
    "read_only": FilesystemAccess.READ,
    "write": FilesystemAccess.WRITE,
    "read_write": FilesystemAccess.READ_WRITE,
    "readwrite": FilesystemAccess.READ_WRITE,
    "read-write": FilesystemAccess.READ_WRITE,
    "read+write": FilesystemAccess.READ_WRITE,
    "rw": FilesystemAccess.READ_WRITE,
    "ro": FilesystemAccess.READ,
}


def _reject_unknown_fields(mapping: Mapping[str, Any], allowed: set[str], *, where: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise PolicyError(f"unknown field(s) in {where}: {', '.join(unknown)}")


def _require_mapping(value: Any, *, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PolicyError(f"{where} must be a table/object, got {type(value).__name__}")
    return value


def _require_str(value: Any, *, where: str) -> str:
    if not isinstance(value, str):
        raise PolicyError(f"{where} must be a string, got {type(value).__name__}")
    return value


def _require_bool(value: Any, *, where: str) -> bool:
    if not isinstance(value, bool):
        raise PolicyError(f"{where} must be a boolean, got {type(value).__name__}")
    return value


def _as_tuple(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(value)
    return (value,)


def _str_list(value: Any, *, where: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list):
        raise PolicyError(f"{where} must be a list of strings")
    out = []
    for item in value:
        if not isinstance(item, str):
            raise PolicyError(f"{where} entries must be strings, got {type(item).__name__}")
        out.append(item)
    return out


def _int_list(value: Any, *, where: str) -> list[int]:
    if value is None:
        return []
    if isinstance(value, int):
        return [value]
    if not isinstance(value, list):
        raise PolicyError(f"{where} must be a list of integers")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise PolicyError(f"{where} entries must be integers, got {item!r}")
        out.append(item)
    return out


def _parse_reason(mapping: Mapping[str, Any]) -> str:
    reason = mapping.get("reason", "")
    if not reason:
        reason = mapping.get("justification", "")
    if reason is None:
        return ""
    return _require_str(reason, where="reason/justification")


def _tool_rule_from_mapping(mapping: Mapping[str, Any], *, source: str = "") -> ToolRule:
    pattern = mapping.get("pattern", mapping.get("tool", mapping.get("name")))
    if pattern is None:
        raise ValueError("ToolRule requires pattern")
    return ToolRule(
        pattern=_require_str(str(pattern), where="pattern") if not isinstance(pattern, str) else pattern,
        decision=PermissionDecision.parse(mapping.get("decision", PermissionDecision.ASK)),
        reason=mapping.get("reason") or mapping.get("justification") or "",
        risk=RiskLevel.parse(mapping.get("risk")),
        source=mapping.get("source", source),
    )


def _command_rule_from_mapping(mapping: Mapping[str, Any], *, source: str = "") -> CommandRule:
    pattern = mapping.get("pattern", mapping.get("command"))
    if pattern is None:
        raise ValueError("CommandRule requires pattern")
    return CommandRule(
        pattern=pattern,
        decision=PermissionDecision.parse(mapping.get("decision", PermissionDecision.ASK)),
        match_mode=mapping.get("match_mode", mapping.get("match", "prefix")),
        reason=mapping.get("reason") or mapping.get("justification") or "",
        justification=mapping.get("justification", ""),
        risk=RiskLevel.parse(mapping.get("risk")),
        source=mapping.get("source", source),
    )


def _filesystem_rule_from_mapping(mapping: Mapping[str, Any], *, source: str = "") -> FilesystemRule:
    pattern = mapping.get("pattern", mapping.get("path", mapping.get("glob")))
    if pattern is None:
        raise ValueError("FilesystemRule requires pattern")
    return FilesystemRule(
        pattern=str(pattern),
        decision=PermissionDecision.parse(mapping.get("decision", PermissionDecision.ASK)),
        access=FilesystemAccess.parse(mapping.get("access", mapping.get("mode", FilesystemAccess.READ_WRITE))),
        reason=mapping.get("reason") or mapping.get("justification") or "",
        risk=RiskLevel.parse(mapping.get("risk")),
        source=mapping.get("source", source),
    )


def _network_rule_from_mapping(mapping: Mapping[str, Any], *, source: str = "") -> NetworkRule:
    pattern = mapping.get("pattern", mapping.get("host", mapping.get("domain")))
    if pattern is None:
        raise ValueError("NetworkRule requires pattern")
    protocols = mapping.get("protocols", mapping.get("protocol", ()))
    ports = mapping.get("ports", mapping.get("port", ()))
    return NetworkRule(
        pattern=str(pattern),
        decision=PermissionDecision.parse(mapping.get("decision", PermissionDecision.ASK)),
        protocols=tuple(_as_tuple(protocols)),
        ports=tuple(_as_tuple(ports)),
        reason=mapping.get("reason") or mapping.get("justification") or "",
        risk=RiskLevel.parse(mapping.get("risk")),
        source=mapping.get("source", source),
    )


def _tool_rule_from_toml(mapping: Mapping[str, Any], *, source: str = "") -> ToolRule:
    _reject_unknown_fields(mapping, _TOOL_RULE_FIELDS, where="tool_rules")
    data = dict(mapping)
    return _tool_rule_from_mapping(data, source=source)


def policy_from_dict(
    data: Mapping[str, Any],
    *,
    workspace_root: Path | str | None = None,
    workspace_trusted: bool | None = None,
    approval_mode: ApprovalMode | str | None = None,
    allow_outside_workspace: bool | None = None,
    source: str = "dict",
    strict: bool = True,
) -> PermissionPolicy:
    """Build a :class:`PermissionPolicy` from a simple mapping; validates fields."""
    raw = _require_mapping(data, where="policy")
    if strict:
        _reject_unknown_fields(raw, _TOP_LEVEL_FIELDS, where="policy")

    root_value: Any = workspace_root if workspace_root is not None else raw.get("workspace_root", raw.get("workspace"))
    root = Path(root_value).expanduser() if root_value else None
    trusted = workspace_trusted if workspace_trusted is not None else bool(raw.get("workspace_trusted", False))
    mode = approval_mode if approval_mode is not None else raw.get("approval_mode", ApprovalMode.ASK.value)
    outside = allow_outside_workspace if allow_outside_workspace is not None else bool(raw.get("allow_outside_workspace", False))

    policy = PermissionPolicy(
        workspace_root=root,
        workspace_trusted=trusted,
        approval_mode=ApprovalMode.parse(str(mode)),
        allow_outside_workspace=outside,
        protect_sensitive_paths=bool(raw.get("protect_sensitive_paths", True)),
        default_decision=PermissionDecision.parse(raw.get("default_decision", PermissionDecision.ASK.value)),
        source=source,
    )

    tool_entries = raw.get("tool_rules", raw.get("tools", [])) or []
    command_entries = raw.get("command_rules", raw.get("commands", [])) or []
    filesystem_entries = raw.get("filesystem_rules", raw.get("file_rules", raw.get("paths", raw.get("filesystem", [])))) or []
    network_entries = raw.get("network_rules", raw.get("network", [])) or []

    if not isinstance(tool_entries, list):
        raise PolicyError("tool_rules must be a list")
    if not isinstance(command_entries, list):
        raise PolicyError("command_rules must be a list")
    if not isinstance(filesystem_entries, list):
        raise PolicyError("filesystem_rules must be a list")
    if not isinstance(network_entries, list):
        raise PolicyError("network_rules must be a list")

    for idx, entry in enumerate(tool_entries):
        where = f"tool_rules[{idx}]"
        mapping = _require_mapping(entry, where=where)
        if strict:
            _reject_unknown_fields(mapping, _TOOL_RULE_FIELDS, where=where)
        try:
            policy.tool_rules.append(_tool_rule_from_mapping(mapping, source=source))
        except (ValueError, TypeError) as exc:
            raise PolicyError(f"{where}: {exc}") from exc

    for idx, entry in enumerate(command_entries):
        where = f"command_rules[{idx}]"
        mapping = _require_mapping(entry, where=where)
        if strict:
            _reject_unknown_fields(mapping, _COMMAND_RULE_FIELDS, where=where)
        try:
            policy.command_rules.append(_command_rule_from_mapping(mapping, source=source))
        except (ValueError, TypeError) as exc:
            raise PolicyError(f"{where}: {exc}") from exc

    for idx, entry in enumerate(filesystem_entries):
        where = f"filesystem_rules[{idx}]"
        mapping = _require_mapping(entry, where=where)
        if strict:
            _reject_unknown_fields(mapping, _FILESYSTEM_RULE_FIELDS, where=where)
        try:
            policy.filesystem_rules.append(_filesystem_rule_from_mapping(mapping, source=source))
        except (ValueError, TypeError) as exc:
            raise PolicyError(f"{where}: {exc}") from exc

    for idx, entry in enumerate(network_entries):
        where = f"network_rules[{idx}]"
        mapping = _require_mapping(entry, where=where)
        if strict:
            _reject_unknown_fields(mapping, _NETWORK_RULE_FIELDS, where=where)
        try:
            policy.network_rules.append(_network_rule_from_mapping(mapping, source=source))
        except (ValueError, TypeError) as exc:
            raise PolicyError(f"{where}: {exc}") from exc

    return policy


def policy_from_json(text: str, **kwargs: Any) -> PermissionPolicy:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PolicyError(f"invalid JSON policy: {exc}") from exc
    return policy_from_dict(data, **kwargs)


def policy_from_toml(text: str, **kwargs: Any) -> PermissionPolicy:
    if tomllib is None:  # pragma: no cover
        raise PolicyError("TOML loading requires Python 3.11+ tomllib")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise PolicyError(f"invalid TOML policy: {exc}") from exc
    return policy_from_dict(data, **kwargs)


def load_policy(
    source: str | os.PathLike[str] | Mapping[str, Any],
    *,
    format: Literal["toml", "json", "dict"] | None = None,
    workspace_root: Path | str | None = None,
    workspace_trusted: bool | None = None,
    approval_mode: ApprovalMode | str | None = None,
    allow_outside_workspace: bool | None = None,
    source_trusted: bool = True,
) -> PermissionPolicy:
    """Load policy from TOML/JSON text, a mapping, or a policy file path.

    ``source_trusted`` guards policy *file* reading: policy files in an
    untrusted workspace must not silently take effect.  ``workspace_trusted``
    separately marks whether evaluation treats the workspace as trusted.
    """
    if isinstance(source, Mapping):
        return policy_from_dict(
            source,
            workspace_root=workspace_root,
            workspace_trusted=workspace_trusted,
            approval_mode=approval_mode,
            allow_outside_workspace=allow_outside_workspace,
            source="mapping",
        )
    source_str = os.fspath(source)
    # Treat an existing file path as a file; otherwise inline content.
    if isinstance(source, os.PathLike) or (isinstance(source_str, str) and os.path.exists(source_str) and "\n" not in source_str):
        return load_policy_file(
            source_str,
            workspace_root=workspace_root,
            workspace_trusted=workspace_trusted,
            approval_mode=approval_mode,
            allow_outside_workspace=allow_outside_workspace,
            source_trusted=source_trusted,
        )
    if format is None:
        stripped = source_str.lstrip()
        format = "json" if stripped.startswith("{") else "toml"
    kwargs: dict[str, Any] = {
        "workspace_root": workspace_root,
        "workspace_trusted": workspace_trusted,
        "approval_mode": approval_mode,
        "allow_outside_workspace": allow_outside_workspace,
    }
    if format == "json":
        return policy_from_json(source_str, **kwargs)
    if format == "toml":
        return policy_from_toml(source_str, **kwargs)
    raise ValueError(f"unknown policy format {format!r}")


def load_policy_file(
    path: str | os.PathLike[str],
    *,
    workspace_root: Path | str | None = None,
    workspace_trusted: bool | None = None,
    approval_mode: ApprovalMode | str | None = None,
    allow_outside_workspace: bool | None = None,
    source_trusted: bool = True,
    require_trusted_source: bool | None = None,
) -> PermissionPolicy:
    """Load a TOML/JSON policy file.  Format chosen by extension.

    ``.toml`` uses stdlib ``tomllib``; ``.json`` uses ``json``.  Unknown
    extensions are sniffed.  Policy files must come from trusted sources;
    ``require_trusted_source`` (or ``source_trusted=False``) blocks reading
    policy from untrusted workspaces rather than silently applying it.
    """
    policy_path = Path(path).expanduser()
    if require_trusted_source is not None:
        source_trusted = require_trusted_source
    if not source_trusted:
        raise PolicyError(
            f"refusing to load policy file from untrusted source: {policy_path}; "
            "workspace/policy files stay disabled until trust is granted"
        )
    if not policy_path.is_file():
        raise PolicyError(f"policy file not found: {policy_path}")
    try:
        text = policy_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyError(f"could not read policy file {policy_path}: {exc}") from exc

    suffix = policy_path.suffix.lower()
    if suffix == ".json":
        fmt: Literal["toml", "json"] = "json"
    elif suffix == ".toml":
        fmt = "toml"
    else:
        fmt = "json" if text.lstrip().startswith("{") else "toml"

    kwargs: dict[str, Any] = {
        "workspace_root": workspace_root,
        "workspace_trusted": workspace_trusted,
        "approval_mode": approval_mode,
        "allow_outside_workspace": allow_outside_workspace,
        "source": str(policy_path),
    }
    if workspace_root is None:
        kwargs["workspace_root"] = policy_path.parent
    if fmt == "json":
        return policy_from_json(text, **kwargs)
    return policy_from_toml(text, **kwargs)


def secure_default_policy(
    workspace_root: Path | str | None = None,
    *,
    workspace_trusted: bool = False,
    approval_mode: ApprovalMode = ApprovalMode.ASK,
) -> PermissionPolicy:
    return PermissionPolicy.secure_defaults(workspace_root, workspace_trusted=workspace_trusted, approval_mode=approval_mode)


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------

EXAMPLE_POLICY_TOML = """\
approval_mode = "ask"
workspace_trusted = true
workspace_root = "."
allow_outside_workspace = false
protect_sensitive_paths = true

# Tool rules: shell-style wildcards; deny beats ask beats allow.
[[tool_rules]]
pattern = "read_*"
decision = "allow"
reason = "Read-only inspection inside a trusted workspace."

[[tool_rules]]
pattern = "shell"
decision = "ask"
reason = "Shell commands need human review."

[[tool_rules]]
pattern = "write_*"
decision = "ask"
reason = "File changes need approval."

[[tool_rules]]
pattern = "*secret*"
decision = "deny"
reason = "Deny rules override matching allow/ask."

# Command rules: ordered tokens; per-token lists are alternatives.
[[command_rules]]
pattern = ["git", "status"]
decision = "allow"
match_mode = "prefix"
reason = "Read-only git status."

[[command_rules]]
pattern = ["git", "diff"]
decision = "allow"
reason = "Read-only diff."

[[command_rules]]
pattern = ["git", "reset", "--hard"]
decision = "deny"
reason = "Would discard local work."

[[command_rules]]
pattern = ["git", "push", ["--force", "-f", "--force-with-lease"]]
decision = "deny"
reason = "No force pushes."

[[command_rules]]
pattern = ["pytest", ["-q", "--quiet"], "tests"]
match_mode = "prefix"
decision = "allow"
reason = "Example alternative tokens."

[[command_rules]]
pattern = ["npm", "test"]
decision = "allow"

# Filesystem rules: read vs write separation; `*` within segment, `**` recursive.
[[filesystem_rules]]
pattern = "docs/**"
decision = "allow"
access = "read"

[[filesystem_rules]]
pattern = "src/**"
decision = "ask"
access = "write"

[[filesystem_rules]]
pattern = ".env"
decision = "deny"
access = "read_write"
reason = "Secrets are never read or written."

[[filesystem_rules]]
pattern = "**/.git/**"
decision = "deny"
access = "write"
reason = "Protected workspace metadata."

[[filesystem_rules]]
pattern = "**/*.pem"
decision = "deny"
access = "read_write"

# Network rules.
[[network_rules]]
pattern = "*.example.com"
decision = "allow"
protocols = ["https"]
ports = [443]
reason = "HTTPS to example.com subdomains."

[[network_rules]]
pattern = "**.example.com"
decision = "allow"
protocols = ["https"]

[[network_rules]]
pattern = "evil.example"
decision = "deny"
reason = "Deny wins over broader allow."

[[network_rules]]
pattern = "localhost"
decision = "ask"
protocols = ["http", "https"]
ports = [3000, 8000]
"""

EXAMPLE_POLICY_JSON = """\
{
  "approval_mode": "ask",
  "workspace_trusted": true,
  "workspace_root": ".",
  "allow_outside_workspace": false,
  "protect_sensitive_paths": true,
  "tool_rules": [
    {"pattern": "read_*", "decision": "allow", "reason": "read-only tools"},
    {"pattern": "*secret*", "decision": "deny", "reason": "deny overrides allow"},
    {"pattern": "shell", "decision": "ask"}
  ],
  "command_rules": [
    {"pattern": ["git", "status"], "decision": "allow", "match_mode": "prefix"},
    {"pattern": ["git", "reset", "--hard"], "decision": "deny"},
    {"pattern": ["git", "push", ["--force", "-f", "--force-with-lease"]], "decision": "deny"}
  ],
  "filesystem_rules": [
    {"pattern": "docs/**", "decision": "allow", "access": "read"},
    {"pattern": ".env", "decision": "deny", "access": "read_write"},
    {"pattern": "src/**", "decision": "ask", "access": "write"}
  ],
  "network_rules": [
    {"pattern": "*.example.com", "decision": "allow", "protocols": ["https"], "ports": [443]},
    {"pattern": "evil.example", "decision": "deny"}
  ]
}
"""

SECURE_DEFAULT_POLICY_TOML = """\
approval_mode = "ask"
workspace_trusted = false
allow_outside_workspace = false
protect_sensitive_paths = true
# No allows are needed for secure defaults.  Add explicit deny rules freely;
# deny rules override allow.  Load only from trusted sources.
"""


def example_policy() -> PermissionPolicy:
    return policy_from_toml(EXAMPLE_POLICY_TOML, source="example")


def example_rules_directory() -> dict[str, str]:
    """Return embedded example policy contents keyed by suggested filename."""
    return {
        "permissions.toml": EXAMPLE_POLICY_TOML,
        "permissions.json": EXAMPLE_POLICY_JSON,
        "secure-defaults.toml": SECURE_DEFAULT_POLICY_TOML,
    }


__all__ = [
    "ApprovalMode",
    "PermissionDecision",
    "PermissionResult",
    "RiskLevel",
    "RuleDecision",
    "Decision",
    "ToolRule",
    "CommandRule",
    "FilesystemRule",
    "FilesystemAccess",
    "NetworkRule",
    "PermissionPolicy",
    "PolicyError",
    "SandboxConfig",
    "SandboxBackend",
    "SandboxPlan",
    "SandboxUnavailableError",
    "DangerousFinding",
    "apply_approval_mode",
    "assess_dangerous_command",
    "command_program",
    "command_program_and_args",
    "evaluate_tool",
    "evaluate_command",
    "evaluate_path",
    "evaluate_network",
    "evaluate_mutation",
    "example_policy",
    "example_rules_directory",
    "has_shell_meta",
    "is_dangerous_command",
    "is_path_contained",
    "load_policy",
    "load_policy_file",
    "match_domain_pattern",
    "match_pattern",
    "merge_decisions",
    "normalize_command",
    "normalize_command_tokens",
    "normalize_network_host",
    "path_contained",
    "path_is_contained",
    "policy_from_dict",
    "policy_from_json",
    "policy_from_toml",
    "plan_command",
    "plan_sandboxed_command",
    "make_sandbox_plan",
    "render_explanation",
    "sandbox_backend_available",
    "secure_default_policy",
    "strictest_decision",
    "generate_seatbelt_profile",
    "generate_seatbelt_command",
    "ENFORCED_IN_POLICY",
    "PLANNED_ONLY",
    "ENFORCEMENT_REPORT",
    "EXAMPLE_POLICY_TOML",
    "EXAMPLE_POLICY_JSON",
    "SECURE_DEFAULT_POLICY_TOML",
    "PROTECTED_METADATA_NAMES",
    "SENSITIVE_PATH_PATTERNS",
    "READ_ONLY_TOOLS",
    "MUTATING_TOOLS",
    "SHELL_TOOLS",
]
