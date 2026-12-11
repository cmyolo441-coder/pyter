"""Pure-Python reusable terminal UI primitives in Open Interpreter's style.

This module is intentionally self-contained: it renders strings (with optional
ANSI styling) and never takes over a terminal.  It provides

* terminal capability detection (color, Unicode, TTY, width, height, dumb
  terminal),
* ANSI escape parsing / stripping / sanitization,
* :class:`StreamRenderer`, an incremental Markdown-ish streaming renderer with
  buffered chunks and :meth:`StreamRenderer.finish`,
* :class:`Status` / :class:`StatusBar` rendering (model, directory,
  permissions, context, elapsed, tools, spinner frames),
* keyboard decoding for Enter, Ctrl+C, Ctrl+D, Escape, arrows, Backspace,
  Tab, ``?``, ``/``, multiline input where feasible,
* a slash-command registry with descriptions, aliases, inline args, and
  completion matching,
* render helpers for user / assistant / tool / system / error blocks and
  transcript truncation.

Open Interpreter-style chrome preserved here: ``›``, ``•``, ``>_``,
``? for shortcuts``, ``100% context left``, accent ``#63A8F8``, tool verbs
``Ran`` / ``Read`` / ``Edited`` / ``Wrote`` / ``Listed``, and the ``  └ ``
output branch.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

try:  # optional, shipped with prompt_toolkit; pure fallback below
    from wcwidth import wcswidth as _wcswidth
except Exception:  # pragma: no cover - wcwidth always ships with prompt_toolkit
    _wcswidth = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Constants (Open Interpreter / pyter style)
# ---------------------------------------------------------------------------

ACCENT = "#63A8F8"  # Open Interpreter's ChatGPT Blue 200 accent.
ACCENT_RGB = (0x63, 0xA8, 0xF8)

# Markers
USER_MARKER = "›"
ASSISTANT_MARKER = "•"
SYSTEM_MARKER = "•"
ERROR_MARKER = "•"
TITLE_PREFIX = ">_ "
COMPOSER_PROMPT = USER_MARKER + " "
FOOTER_SHORTCUTS = "? for shortcuts"
CONTEXT_LEFT = "100% context left"
CONTEXT_LABEL = CONTEXT_LEFT

# Open Interpreter spinner frames (braille), plus ASCII fallback.
SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
SPINNER_FRAMES_UNICODE = SPINNER_FRAMES
SPINNER_FRAMES_ASCII: tuple[str, ...] = ("-", "\\", "|", "/")
ASCII_SPINNER_FRAMES = SPINNER_FRAMES_ASCII
SPINNER_INTERVAL = 0.1  # seconds per frame, matching Open Interpreter

OUTPUT_BRANCH = "  └ "  # Open Interpreter output branch prefix
OUTPUT_INDENT = "    "  # continuation indent for tool output lines
OUTPUT_BRANCH_ASCII = "  + "
OUTPUT_INDENT_ASCII = "    "
OUTPUT_BRANCH_UNICODE = OUTPUT_BRANCH

# Open Interpreter-style tool verbs.
TOOL_TITLES: dict[str, str] = {
    # Open Interpreter / pyter canonical names
    "shell": "Ran",
    "read_file": "Read",
    "list_directory": "Listed",
    "write_file": "Wrote",
    "replace_in_file": "Edited",
    # common aliases
    "run": "Ran",
    "exec": "Ran",
    "execute": "Ran",
    "bash": "Ran",
    "sh": "Ran",
    "command": "Ran",
    "run_shell": "Ran",
    "shell_command": "Ran",
    "read": "Read",
    "cat": "Read",
    "open_file": "Read",
    "list": "Listed",
    "ls": "Listed",
    "list_dir": "Listed",
    "list_directory_contents": "Listed",
    "write": "Wrote",
    "create_file": "Wrote",
    "write_file_contents": "Wrote",
    "edit": "Edited",
    "edit_file": "Edited",
    "apply_patch": "Edited",
    "replace": "Edited",
    "patch": "Edited",
}
TOOL_TITLES.setdefault("read", "Read")

RAN = "Ran"
READ = "Read"
EDITED = "Edited"
WROTE = "Wrote"
LISTED = "Listed"

TOOL_OUTPUT_MAX_LINES = 5
TOOL_OUTPUT_MAX_LINES_DEFAULT = TOOL_OUTPUT_MAX_LINES

DEFAULT_WIDTH = 80
DEFAULT_HEIGHT = 24

# ANSI SGR codes
RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
ITALIC = "\x1b[3m"
UNDERLINE = "\x1b[4m"
REVERSE = "\x1b[7m"
RED = "\x1b[31m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
MAGENTA = "\x1b[35m"
CYAN = "\x1b[36m"
ACCENT_ANSI = "\x1b[38;2;{r};{g};{b}m".format(
    r=ACCENT_RGB[0], g=ACCENT_RGB[1], b=ACCENT_RGB[2]
)

ESCAPE = "\x1b"
ESC = ESCAPE
BEL = "\x07"

DUMB_TERMINAL_VALUES = {"dumb", "unknown", ""}
NO_COLOR_ENV = "NO_COLOR"
FORCE_COLOR_ENV = "FORCE_COLOR"
CLICOLOR_ENV = "CLICOLOR"
CLICOLOR_FORCE_ENV = "CLICOLOR_FORCE"
TERM_ENV = "TERM"
COLORTERM_ENV = "COLORTERM"
COLUMNS_ENV = "COLUMNS"
LINES_ENV = "LINES"

# ---------------------------------------------------------------------------
# Terminal capability detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TerminalCapabilities:
    """What the current terminal can render."""

    color: bool = False
    unicode: bool = True
    tty: bool = False
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    dumb_terminal: bool = False
    color_level: str = "none"  # "none" | "ansi16" | "ansi256" | "truecolor"
    stream: Any = None

    # convenient aliases
    @property
    def is_tty(self) -> bool:
        return self.tty

    @property
    def is_dumb(self) -> bool:
        return self.dumb_terminal

    @property
    def dumb(self) -> bool:
        return self.dumb_terminal

    @property
    def unicode_supported(self) -> bool:
        return self.unicode

    @property
    def color_supported(self) -> bool:
        return self.color

    @property
    def size(self) -> tuple[int, int]:
        return (self.width, self.height)


Capabilities = TerminalCapabilities
TerminalCapability = TerminalCapabilities


def _environ(env: Mapping[str, str] | None = None) -> Mapping[str, str]:
    return os.environ if env is None else env


def _env_flag(env: Mapping[str, str], name: str) -> bool:
    value = env.get(name)
    return value is not None and value != ""


def _env_disabled(value: str | None) -> bool:
    return value is not None and value.strip().lower() in {"0", "false", "no", "off"}


def _env_force_color(env: Mapping[str, str]) -> bool:
    for name in (FORCE_COLOR_ENV, CLICOLOR_FORCE_ENV):
        value = env.get(name)
        if value is None or value == "":
            continue
        if _env_disabled(value):
            continue
        return True
    return False


def is_dumb_terminal(env: Mapping[str, str] | None = None) -> bool:
    """True when ``TERM`` marks the terminal as dumb (or unset/empty)."""
    env = _environ(env)
    term = env.get(TERM_ENV)
    if term is None:
        return True
    return term.strip().lower() in {"dumb", ""}


def is_tty(stream: Any = None) -> bool:
    """Whether ``stream`` (default stdout) is attached to a terminal."""
    stream = sys.stdout if stream is None else stream
    try:
        return bool(stream.isatty())
    except Exception:
        return False


def _stream_encoding(stream: Any) -> str:
    try:
        return str(getattr(stream, "encoding", "") or "")
    except Exception:
        return ""


def _is_utf8(encoding: str) -> bool:
    normalized = encoding.strip().lower().replace("_", "-")
    return normalized in {"utf-8", "utf8", "utf-8-sig", "u8"} or normalized.endswith("utf-8")


def unicode_supported(
    env: Mapping[str, str] | None = None,
    stream: Any = None,
    *,
    dumb_terminal: bool | None = None,
) -> bool:
    """Best-effort detection of Unicode output support."""
    env = _environ(env)
    dumb = is_dumb_terminal(env) if dumb_terminal is None else dumb_terminal
    if dumb:
        return False

    encoding = _stream_encoding(sys.stdout if stream is None else stream)
    if encoding:
        return _is_utf8(encoding)

    for key in ("LC_ALL", "LC_CTYPE", "LANG"):
        value = env.get(key)
        if value:
            lowered = value.lower().replace("-", "").replace("_", "")
            return "utf8" in lowered

    if env.get("PYTHONUTF8") == "1":
        return True
    if env.get("PYTHONUTF8") == "0":
        return False

    if os.name == "nt":
        # Modern Windows Terminal / PowerShell handle UTF-8; legacy cmd often
        # uses a legacy code page.  Be conservative unless explicitly UTF-8.
        term_program = env.get("WT_SESSION") or env.get("TERM_PROGRAM")
        return bool(term_program)

    try:
        import locale

        preferred = locale.getpreferredencoding(False) or ""
    except Exception:
        preferred = ""
    if preferred:
        return _is_utf8(preferred)
    return True


def _positive_int(value: str | int | None) -> int | None:
    if value is None:
        return None
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def terminal_width(
    env: Mapping[str, str] | None = None,
    stream: Any = None,
    *,
    default: int = DEFAULT_WIDTH,
) -> int:
    env_source = _environ(env)
    explicit = _positive_int(env_source.get(COLUMNS_ENV))
    if explicit:
        return explicit
    if env is not None and env is not os.environ:
        return default
    try:
        size = shutil.get_terminal_size(fallback=(default, DEFAULT_HEIGHT))
    except Exception:
        return default
    width = int(size.columns or default)
    return max(1, width)


def terminal_height(
    env: Mapping[str, str] | None = None,
    stream: Any = None,
    *,
    default: int = DEFAULT_HEIGHT,
) -> int:
    env_source = _environ(env)
    explicit = _positive_int(env_source.get(LINES_ENV))
    if explicit:
        return explicit
    if env is not None and env is not os.environ:
        return default
    try:
        size = shutil.get_terminal_size(fallback=(DEFAULT_WIDTH, default))
    except Exception:
        return default
    height = int(size.lines or default)
    return max(1, height)


def terminal_size(
    env: Mapping[str, str] | None = None,
    stream: Any = None,
    *,
    width: int | None = None,
    height: int | None = None,
) -> tuple[int, int]:
    env = _environ(env)
    w = width or _positive_int(env.get(COLUMNS_ENV)) or terminal_width(env, stream)
    h = height or _positive_int(env.get(LINES_ENV)) or terminal_height(env, stream)
    return max(1, int(w)), max(1, int(h))


def _color_level(env: Mapping[str, str], dumb: bool, color: bool) -> str:
    if not color or dumb:
        return "none"
    colorterm = env.get(COLORTERM_ENV, "").strip().lower()
    term = env.get(TERM_ENV, "").strip().lower()
    if colorterm in {"truecolor", "24bit", "24-bit"} or "truecolor" in term:
        return "truecolor"
    if colorterm in {"yes", "true"}:
        return "truecolor"
    if "256color" in term or "256-color" in term or colorterm == "256":
        return "ansi256"
    force_value = ""
    for name in (FORCE_COLOR_ENV, CLICOLOR_FORCE_ENV):
        value = env.get(name)
        if value and not _env_disabled(value):
            force_value = value.strip().lower()
            break
    if force_value == "3":
        return "truecolor"
    if force_value == "2":
        return "ansi256"
    if "256" in term:
        return "ansi256"
    return "ansi16"


def color_supported(
    env: Mapping[str, str] | None = None,
    stream: Any = None,
    *,
    tty: bool | None = None,
    dumb_terminal: bool | None = None,
) -> bool:
    """Whether ANSI color output should be emitted."""
    env = _environ(env)
    dumb = is_dumb_terminal(env) if dumb_terminal is None else dumb_terminal
    is_terminal = is_tty(sys.stdout if stream is None else stream) if tty is None else tty

    if _env_flag(env, NO_COLOR_ENV):
        return False
    if _env_force_color(env):
        return True
    if env.get(CLICOLOR_ENV, "").strip() == "0":
        return False
    if dumb:
        return False
    if not is_terminal:
        return False
    term = env.get(TERM_ENV, "").strip().lower()
    if term in {"dumb", ""}:
        return False
    return True


def detect_capabilities(
    *,
    env: Mapping[str, str] | None = None,
    stream: Any = None,
    width: int | None = None,
    height: int | None = None,
    tty: bool | None = None,
    is_tty: bool | None = None,  # alias for tty
    unicode: bool | None = None,
    color: bool | None = None,
    dumb_terminal: bool | None = None,
) -> TerminalCapabilities:
    """Detect terminal capabilities, with explicit overrides for testing.

    ``env`` defaults to ``os.environ``; ``stream`` defaults to ``sys.stdout``.
    ``COLUMNS`` / ``LINES`` are honored unless ``width`` / ``height`` are
    passed explicitly.  ``TERM=dumb`` disables color and Unicode and reports
    ``dumb_terminal=True``.  ``NO_COLOR`` disables color; ``FORCE_COLOR`` /
    ``CLICOLOR_FORCE`` force it; ``CLICOLOR=0`` disables it.
    """
    env = _environ(env)
    output = sys.stdout if stream is None else stream
    dumb = is_dumb_terminal(env) if dumb_terminal is None else dumb_terminal
    terminal = is_tty(output) if tty is None and is_tty is None else bool(tty if tty is not None else is_tty)

    w, h = terminal_size(env, output, width=width, height=height)
    unicode_flag = unicode_supported(env, output, dumb_terminal=dumb) if unicode is None else unicode
    color_flag = color_supported(env, output, tty=terminal, dumb_terminal=dumb) if color is None else color

    return TerminalCapabilities(
        color=bool(color_flag),
        unicode=bool(unicode_flag),
        tty=terminal,
        width=max(1, int(w)),
        height=max(1, int(h)),
        dumb_terminal=bool(dumb),
        color_level=_color_level(env, dumb, bool(color_flag)),
        stream=output,
    )


detect_terminal_capabilities = detect_capabilities
terminal_capabilities = detect_capabilities
get_terminal_capabilities = detect_capabilities


def _apply_capabilities(
    color: bool | None,
    unicode: bool | None,
    capabilities: TerminalCapabilities | None,
    *,
    color_default: bool = False,
    unicode_default: bool = True,
) -> tuple[bool, bool]:
    if capabilities is not None:
        color = capabilities.color if color is None else color
        unicode = capabilities.unicode if unicode is None else unicode
    return (color_default if color is None else bool(color), unicode_default if unicode is None else bool(unicode))

# ---------------------------------------------------------------------------
# ANSI escape parsing / stripping / sanitization
# ---------------------------------------------------------------------------

ESCAPE_CSI = "csi"
ESCAPE_OSC = "osc"
ESCAPE_DCS = "dcs"
ESCAPE_SOS = "sos"
ESCAPE_PM = "pm"
ESCAPE_APC = "apc"
ESCAPE_CHARSET = "charset"
ESCAPE_SINGLE = "escape"
ESCAPE_KIND = ESCAPE_SINGLE

# Standard ANSI CSI regex (also exposed for callers); scanner below is the
# source of truth and handles incomplete / unusual sequences.
ANSI_CSI_RE = re.compile(r"\x1B(?:\[[0-?]*[ -/]*[@-~]|\x9B[0-?]*[ -/]*[@-~])")
ANSI_OSC_RE = re.compile(r"\x1B\].*?(?:\x07|\x1B\\|\x9C)")
ANSI_PATTERN = re.compile(
    r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~]|\].*?(?:\x07|\x1B\\))"
)


@dataclass(frozen=True)
class AnsiEscape:
    """A single ANSI escape sequence found in a string."""

    kind: str
    raw: str
    start: int
    end: int
    params: str = ""
    final: str = ""
    payload: str = ""
    content: str = ""

    @property
    def sequence(self) -> str:
        return self.raw

    @property
    def code(self) -> str:
        return self.raw

    @property
    def type(self) -> str:
        return self.kind

    @property
    def intermediates(self) -> str:
        return self.params

    def __str__(self) -> str:  # pragma: no cover - debugging aid
        return self.raw


AnsiToken = AnsiEscape
AnsiSequence = AnsiEscape


def _scan_csi(text: str, i: int, j: int) -> AnsiEscape:
    n = len(text)
    start_params = j
    k = j
    while k < n:
        ch = text[k]
        if "@" <= ch <= "~":
            params = text[start_params:k]
            # split trailing intermediates from parameter bytes
            param_match = re.match(r"[0-?]*", params)
            params_part = param_match.group(0) if param_match else ""
            return AnsiEscape(
                kind=ESCAPE_CSI,
                raw=text[i : k + 1],
                start=i,
                end=k + 1,
                params=params_part,
                final=ch,
                payload=params,
                content=params,
            )
        k += 1
    return AnsiEscape(
        kind=ESCAPE_CSI,
        raw=text[i:n],
        start=i,
        end=n,
        params=text[start_params:n],
        payload=text[start_params:n],
    )


def _scan_string(text: str, i: int, j: int, kind: str) -> AnsiEscape:
    n = len(text)
    k = j
    while k < n:
        ch = text[k]
        if kind == ESCAPE_OSC and ch == BEL:
            payload = text[j:k]
            return AnsiEscape(kind=kind, raw=text[i : k + 1], start=i, end=k + 1, payload=payload, content=payload)
        if ch == "\x9c":  # ST
            payload = text[j:k]
            return AnsiEscape(kind=kind, raw=text[i : k + 1], start=i, end=k + 1, payload=payload, content=payload)
        if ch == ESCAPE and k + 1 < n and text[k + 1] == "\\":
            payload = text[j:k]
            return AnsiEscape(kind=kind, raw=text[i : k + 2], start=i, end=k + 2, payload=payload, content=payload)
        k += 1
    payload = text[j:n]
    return AnsiEscape(kind=kind, raw=text[i:n], start=i, end=n, payload=payload, content=payload)


def _scan_escape(text: str, i: int) -> AnsiEscape:
    """Scan one escape sequence beginning at ``i`` (ESC or C1 introducer)."""
    n = len(text)
    ch = text[i]
    if ch == "\x9b":
        return _scan_csi(text, i, i + 1)
    if ch == "\x9d":
        return _scan_string(text, i, i + 1, ESCAPE_OSC)
    if ch == "\x90":
        return _scan_string(text, i, i + 1, ESCAPE_DCS)
    if ch == "\x98":
        return _scan_string(text, i, i + 1, ESCAPE_SOS)
    if ch == "\x9e":
        return _scan_string(text, i, i + 1, ESCAPE_PM)
    if ch == "\x9f":
        return _scan_string(text, i, i + 1, ESCAPE_APC)

    # ch == ESCAPE
    if i + 1 >= n:
        return AnsiEscape(kind=ESCAPE_SINGLE, raw=ch, start=i, end=n)
    nxt = text[i + 1]
    if nxt == "[":
        return _scan_csi(text, i, i + 2)
    if nxt == "]":
        return _scan_string(text, i, i + 2, ESCAPE_OSC)
    if nxt == "P":
        return _scan_string(text, i, i + 2, ESCAPE_DCS)
    if nxt == "X":
        return _scan_string(text, i, i + 2, ESCAPE_SOS)
    if nxt == "^":
        return _scan_string(text, i, i + 2, ESCAPE_PM)
    if nxt == "_":
        return _scan_string(text, i, i + 2, ESCAPE_APC)

    k = i + 1
    while k < n and " " <= text[k] <= "/":
        k += 1
    if k < n and "@" <= text[k] <= "~":
        kind = ESCAPE_CHARSET if text[i + 1] in "()*+" else ESCAPE_SINGLE
        return AnsiEscape(kind=kind, raw=text[i : k + 1], start=i, end=k + 1)
    # Two-character escape (ESC + single byte), e.g. ESC 7, ESC 8, ESC =.
    return AnsiEscape(kind=ESCAPE_SINGLE, raw=text[i : i + 2], start=i, end=i + 2)


def iter_ansi(text: str) -> Iterator[AnsiEscape]:
    """Yield every ANSI escape sequence in ``text``."""
    if not text:
        return
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == ESCAPE or ch in {"\x9b", "\x9d", "\x90", "\x98", "\x9e", "\x9f"}:
            escape = _scan_escape(text, i)
            yield escape
            i = max(escape.end, i + 1)
        else:
            i += 1


iter_ansi_escapes = iter_ansi
parse_ansi_escapes = iter_ansi


def parse_ansi(text: str) -> list[AnsiEscape]:
    """Return all ANSI escape sequences contained in ``text``."""
    return list(iter_ansi(text))


def _rebuild_without_ansi(text: str, *, keep: Any = None, clean_controls: bool = False) -> str:
    out: list[str] = []
    pos = 0
    for escape in iter_ansi(text):
        plain = text[pos : escape.start]
        out.append(_clean_controls(plain) if clean_controls else plain)
        if keep is not None and keep(escape):
            out.append(escape.raw)
        pos = escape.end
    tail = text[pos:]
    out.append(_clean_controls(tail) if clean_controls else tail)
    return "".join(out)


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences, leaving printable text (and controls)."""
    if not text:
        return ""
    return _rebuild_without_ansi(text)


strip_ansi_escapes = strip_ansi
ansi_strip = strip_ansi
remove_ansi = strip_ansi


def _clean_controls(text: str, *, preserve_whitespace: bool = True) -> str:
    allowed = {"\n", "\r", "\t"} if preserve_whitespace else set()
    out: list[str] = []
    for ch in text:
        if ch in allowed:
            out.append(ch)
            continue
        codepoint = ord(ch)
        if codepoint < 0x20 or codepoint == 0x7F or 0x80 <= codepoint <= 0x9F:
            continue
        if codepoint == 0xFFFD:
            out.append(ch)
            continue
        out.append(ch)
    return "".join(out)


def sanitize_ansi(
    text: str,
    *,
    allow_sgr: bool = False,
    allow_osc: bool = False,
    strip_control: bool = True,
    preserve_whitespace: bool = True,
) -> str:
    """Sanitize terminal output: remove escape sequences and stray controls.

    ``allow_sgr=True`` keeps only harmless SGR styling sequences
    (``ESC [ ... m``).  ``allow_osc=True`` keeps OSC hyperlink sequences.
    Dangerous control bytes (BEL, backspace, shift-out, DEL, C1, etc.) are
    removed; newline / carriage return / tab are preserved unless
    ``preserve_whitespace=False``.  ``strip_control=False`` leaves ordinary
    control bytes in printable segments alone while still removing escapes.
    """
    if not text:
        return ""

    def keep(escape: AnsiEscape) -> bool:
        if allow_sgr and escape.kind == ESCAPE_CSI and escape.final == "m":
            return True
        if allow_osc and escape.kind == ESCAPE_OSC:
            payload = escape.payload or ""
            return payload.startswith("8;") or payload.startswith("8;;")
        return False

    if not strip_control:
        return _rebuild_without_ansi(text, keep=keep, clean_controls=False)
    return _sanitize_with_controls(text, keep=keep, preserve_whitespace=preserve_whitespace)


def _sanitize_with_controls(text: str, *, keep: Any, preserve_whitespace: bool = True) -> str:
    out: list[str] = []
    pos = 0
    for escape in iter_ansi(text):
        plain = text[pos : escape.start]
        out.append(_clean_controls(plain, preserve_whitespace=preserve_whitespace))
        if keep(escape):
            out.append(escape.raw)
        pos = escape.end
    out.append(_clean_controls(text[pos:], preserve_whitespace=preserve_whitespace))
    return "".join(out)


sanitize_ansi_escapes = sanitize_ansi
ansi_sanitize = sanitize_ansi

# ---------------------------------------------------------------------------
# Display width + truncation
# ---------------------------------------------------------------------------


def _fallback_cell_width(ch: str) -> int:
    if ch in {"\x1b", "\x07"}:
        return 0
    if unicodedata.combining(ch):
        return 0
    east_asian = unicodedata.east_asian_width(ch)
    if east_asian in {"W", "F"}:
        return 2
    if unicodedata.category(ch) in {"Cc", "Cf", "Mn", "Me"}:
        return 0
    return 1


def display_width(text: str, *, expand_tabs: bool = True) -> int:
    """Width of ``text`` in terminal cells, ignoring ANSI escape sequences."""
    if not text:
        return 0
    plain = strip_ansi(text)
    if expand_tabs:
        plain = plain.expandtabs(4)
    if _wcswidth is not None:
        width = _wcswidth(plain)
        if width >= 0:
            return width
    return sum(_fallback_cell_width(ch) for ch in plain)


def truncate_line(
    text: str,
    max_width: int,
    *,
    ellipsis: str = "…",
    unicode: bool = True,
    preserve_ansi: bool = True,
) -> str:
    """Truncate a single line to ``max_width`` display cells, adding ellipsis."""
    if max_width <= 0:
        return ""
    if not text:
        return ""
    if display_width(text) <= max_width:
        return text

    if not unicode and ellipsis == "…":
        ellipsis = "..."
    ellipsis_width = display_width(ellipsis)
    if ellipsis_width >= max_width:
        return ellipsis[:max_width] if not preserve_ansi else _truncate_ansi_cells(ellipsis, max_width)
    return _truncate_ansi_cells(text, max_width - ellipsis_width, preserve_ansi=preserve_ansi) + ellipsis + (
        RESET if preserve_ansi and "\x1b" in text else ""
    )


def _truncate_ansi_cells(text: str, max_width: int, *, preserve_ansi: bool = True) -> str:
    if max_width <= 0:
        return ""
    out: list[str] = []
    cells = 0
    saw_ansi = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == ESCAPE or ch in {"\x9b", "\x9d", "\x90", "\x98", "\x9e", "\x9f"}:
            if not preserve_ansi:
                i += 1
                continue
            escape = _scan_escape(text, i)
            out.append(escape.raw)
            saw_ansi = True
            i = max(escape.end, i + 1)
            continue
        if ch == "\n":
            break
        ch_width = _fallback_cell_width(ch.expandtabs(4)[:1] if ch == "\t" else ch)
        if ch == "\t":
            ch_width = 4
        if cells + ch_width > max_width:
            break
        out.append(ch)
        cells += ch_width
        i += 1
    _ = saw_ansi
    return "".join(out)


def _truncate_cells_plain(text: str, max_width: int) -> str:
    return _truncate_ansi_cells(strip_ansi(text), max_width, preserve_ansi=False)


def truncate_display(text: str, max_width: int, *, ellipsis: str = "…") -> str:
    return truncate_line(text, max_width, ellipsis=ellipsis, preserve_ansi=False)


def truncate_transcript(
    transcript: str | Iterable[str],
    *,
    max_lines: int | None = None,
    max_chars: int | None = None,
    max_line_width: int | None = None,
    keep: str = "end",  # "start" | "end" | "middle"
    ellipsis: str = "…",
    marker: str | None = None,
    strip_ansi_codes: bool = False,
    max_output_lines: int | None = None,  # alias for max_lines
    max_output_chars: int | None = None,  # alias for max_chars
) -> str:
    """Truncate a transcript by lines / chars / per-line width.

    ``keep="end"`` retains the most recent lines; ``keep="start"`` retains the
    beginning; ``keep="middle"`` keeps both head and tail.  An omission marker
    records how many lines were dropped.  ``marker`` may contain
    ``{count}`` / ``{n}`` / ``{omitted}`` placeholders.
    """
    if max_lines is None:
        max_lines = max_output_lines
    if max_chars is None:
        max_chars = max_output_chars
    if isinstance(transcript, str):
        text = strip_ansi(transcript) if strip_ansi_codes else transcript
        lines = text.splitlines()
    else:
        lines = [strip_ansi(line) if strip_ansi_codes else line for line in transcript]

    if max_line_width is not None:
        lines = [truncate_line(line, max_line_width, ellipsis=ellipsis) for line in lines]

    omitted_lines = 0
    if max_lines is not None:
        max_lines = max(0, int(max_lines))
        if len(lines) > max_lines:
            omitted_lines = len(lines) - max_lines
            if max_lines == 0:
                lines = []
                insertion = None
            elif keep == "start":
                insertion = len(lines[:max_lines])  # end
                lines = lines[:max_lines]
                insertion = len(lines)
            elif keep == "middle":
                head = max_lines // 2
                tail = max_lines - head
                insertion = head
                lines = lines[:head] + lines[len(lines) - tail :] if tail else lines[:head]
            else:  # keep == "end"
                insertion = 0
                lines = lines[-max_lines:]

            marker_template = marker if marker is not None else ellipsis
            if omitted_lines:
                rendered_marker = _format_omission_marker(
                    marker_template, omitted_lines, ellipsis=ellipsis, keep=keep
                )
                if insertion is None:
                    lines = [rendered_marker] if rendered_marker else []
                elif rendered_marker:
                    lines.insert(insertion, rendered_marker)

    result = "\n".join(lines)
    if max_chars is not None:
        max_chars = max(0, int(max_chars))
        if len(result) > max_chars:
            if max_chars == 0:
                result = ""
            else:
                ellipsis_text = ellipsis or ""
                if len(ellipsis_text) >= max_chars:
                    result = ellipsis_text[:max_chars]
                else:
                    result = result[: max_chars - len(ellipsis_text)].rstrip() + ellipsis_text
    return result


def _format_omission_marker(template: str, count: int, *, ellipsis: str, keep: str) -> str:
    if template == ellipsis:
        if keep == "start":
            return f"{ellipsis} {count} more lines"
        if keep == "middle":
            return f"{ellipsis} {count} more lines {ellipsis}"
        return f"{ellipsis} {count} earlier lines"
    try:
        return template.format(count=count, n=count, omitted=count, omitted_lines=count)
    except (KeyError, IndexError, ValueError):
        return template


truncate_output = truncate_transcript

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------


def ansi_style(text: str, *codes: str, enabled: bool = True) -> str:
    """Wrap ``text`` in ANSI SGR ``codes`` when ``enabled``."""
    if not enabled or not text:
        return text
    prefix = "".join(code for code in codes if code)
    if not prefix:
        return text
    return prefix + text + RESET


def style(text: str, *codes: str, color: bool = True) -> str:
    return ansi_style(text, *codes, enabled=color)


def accent(text: str, *, color: bool = True) -> str:
    return ansi_style(text, ACCENT_ANSI, enabled=color)


def accent_color() -> str:
    return ACCENT


def bold(text: str, *, color: bool = True) -> str:
    return ansi_style(text, BOLD, enabled=color)


def dim(text: str, *, color: bool = True) -> str:
    return ansi_style(text, DIM, enabled=color)


def red(text: str, *, color: bool = True) -> str:
    return ansi_style(text, RED, enabled=color)


def green(text: str, *, color: bool = True) -> str:
    return ansi_style(text, GREEN, enabled=color)


def error_style(text: str, *, color: bool = True) -> str:
    return ansi_style(text, RED, BOLD, enabled=color)


# ---------------------------------------------------------------------------
# Markdown-ish rendering
# ---------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_BULLET_RE = re.compile(r"^(\s*)([-*+])\s+(.*)$")
_NUMBERED_RE = re.compile(r"^(\s*)(\d+[.)])\s+(.*)$")
_QUOTE_RE = re.compile(r"^(\s*)>\s?(.*)$")
_HR_RE = re.compile(r"^\s{0,3}(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})$")
_FENCE_RE = re.compile(r"^\s{0,3}(```+|~~~+)\s*(.*)$")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_BOLD_RE = re.compile(r"\*\*([^*\n]+)\*\*|__([^_\n]+)__")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)([^*\n]+)(?<!\*)\*(?!\*)|(?<!_)_(?!_)([^_\n]+)(?<!_)_(?!_)")


def _render_inline(text: str, *, color: bool, unicode: bool) -> str:
    """Render Markdown-ish inline markup inside one line."""
    rendered = sanitize_ansi(text)
    placeholders: list[str] = []

    def stash(value: str) -> str:
        placeholders.append(value)
        return f"\x00{len(placeholders) - 1}\x00"

    def inline_code(match: re.Match[str]) -> str:
        body = match.group(1)
        return stash(ansi_style(body, REVERSE, enabled=color))

    rendered = _INLINE_CODE_RE.sub(inline_code, rendered)

    def link(match: re.Match[str]) -> str:
        label, url = match.group(1), match.group(2)
        if color:
            body = ansi_style(label, UNDERLINE, enabled=color) + ansi_style(f" ({url})", DIM, enabled=color)
        else:
            body = label if label == url else f"{label} ({url})"
        return stash(body)

    rendered = _LINK_RE.sub(link, rendered)

    def bold_match(match: re.Match[str]) -> str:
        body = match.group(1) if match.group(1) is not None else match.group(2)
        return ansi_style(body or "", BOLD, enabled=color)

    rendered = _BOLD_RE.sub(bold_match, rendered)

    def italic_match(match: re.Match[str]) -> str:
        body = match.group(1) if match.group(1) is not None else match.group(2)
        return ansi_style(body or "", ITALIC, enabled=color)

    rendered = _ITALIC_RE.sub(italic_match, rendered)

    for index, value in enumerate(placeholders):
        rendered = rendered.replace(f"\x00{index}\x00", value)
    return rendered


def _render_markdown_line(
    line: str,
    *,
    color: bool,
    unicode: bool,
    in_code: bool,
) -> str:
    sanitized = sanitize_ansi(line)
    if in_code:
        return ansi_style(sanitized, DIM, enabled=color)

    if _HR_RE.match(sanitized):
        rule = ("─" * 24) if unicode else ("-" * 24)
        return ansi_style(rule, DIM, enabled=color)

    heading = _HEADING_RE.match(sanitized)
    if heading:
        level = len(heading.group(1))
        body = _render_inline(heading.group(2), color=color, unicode=unicode)
        styled = ansi_style(body, BOLD, enabled=color)
        if level == 1 and color:
            styled = ansi_style(body, BOLD, ACCENT_ANSI, enabled=color)
        return styled

    bullet = _BULLET_RE.match(sanitized)
    if bullet:
        indent, _marker, body = bullet.groups()
        marker = "•" if unicode else "*"
        return indent + marker + " " + _render_inline(body, color=color, unicode=unicode)

    numbered = _NUMBERED_RE.match(sanitized)
    if numbered:
        indent, number, body = numbered.groups()
        return indent + number + " " + _render_inline(body, color=color, unicode=unicode)

    quote = _QUOTE_RE.match(sanitized)
    if quote:
        indent, body = quote.groups()
        branch = "│" if unicode else "|"
        return indent + branch + " " + _render_inline(body, color=color, unicode=unicode)

    return _render_inline(sanitized, color=color, unicode=unicode)


def render_markdown(
    text: str,
    *,
    color: bool | None = None,
    unicode: bool | None = None,
    width: int | None = None,
    capabilities: TerminalCapabilities | None = None,
) -> str:
    """Render a complete Markdown-ish document to a string."""
    renderer = StreamRenderer(color=color, unicode=unicode, width=width, capabilities=capabilities)
    renderer.feed(text)
    renderer.finish()
    return renderer.rendered


# ---------------------------------------------------------------------------
# Incremental streaming renderer
# ---------------------------------------------------------------------------


class StreamRenderer:
    """Incremental Markdown-ish renderer for streamed chunks.

    Chunks are appended verbatim to :attr:`source`.  :meth:`feed` (alias
    :meth:`push`, :meth:`write`, :meth:`append`) returns rendered output for
    every line completed by the new chunk; incomplete trailing lines remain
    buffered.  :meth:`finish` flushes any remaining buffered line and returns
    the final rendered piece.  ``rendered`` holds everything emitted so far.

    Rendering keeps prose readable, converts Markdown-ish headings / bullets /
    quotes, renders inline emphasis / code / links, tracks fenced code blocks
    (```` ``` ```` or ``~~~``), preserves code contents, sanitizes raw ANSI
    escapes in source, and emits ANSI styling only when ``color=True``.
    """

    def __init__(
        self,
        *,
        color: bool | None = None,
        unicode: bool | None = None,
        width: int | None = None,
        capabilities: TerminalCapabilities | None = None,
        markdown: bool = True,
    ) -> None:
        use_color, use_unicode = _apply_capabilities(color, unicode, capabilities)
        self.color = use_color
        self.unicode = use_unicode
        self.width = width
        self.markdown = markdown
        self.chunks: list[str] = []  # raw chunks as fed
        self.buffered_chunks = self.chunks  # alias
        self.source = ""  # full raw source accumulated
        self.buffer = ""  # partial trailing line not yet rendered
        self.rendered = ""  # all rendered output emitted so far
        self.rendered_chunks: list[str] = []
        self.finished = False
        self.in_code_fence = False
        self.fence_marker = ""

    # -- intake ---------------------------------------------------------
    @property
    def pending(self) -> str:
        return self.buffer

    @property
    def buffered(self) -> str:
        return self.buffer

    @property
    def output(self) -> str:
        return self.rendered

    @property
    def in_code(self) -> bool:
        return self.in_code_fence

    def feed(self, chunk: str) -> str:
        """Buffer ``chunk`` and render every line it completes; returns output."""
        if self.finished:
            raise RuntimeError("StreamRenderer.finish() already called")
        if chunk is None:
            raise TypeError("chunk must be str, not None")
        if not isinstance(chunk, str):
            chunk = str(chunk)
        if chunk == "":
            return ""
        self.chunks.append(chunk)
        self.source += chunk

        data = self.buffer + chunk
        self.buffer = ""

        out: list[str] = []
        while True:
            newline_index = data.find("\n")
            if newline_index < 0:
                break
            line = data[:newline_index]
            if line.endswith("\r"):
                line = line[:-1]
            data = data[newline_index + 1 :]
            rendered_line = self._render_complete_line(line)
            out.append(rendered_line + "\n")
        self.buffer = data
        piece = "".join(out)
        if piece:
            self.rendered += piece
            self.rendered_chunks.append(piece)
        return piece

    push = feed
    write = feed
    append = feed

    def _render_complete_line(self, line: str) -> str:
        if not self.markdown:
            return sanitize_ansi(line)

        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)
            marker_char = marker[0]
            if not self.in_code_fence:
                self.in_code_fence = True
                self.fence_marker = marker_char
                return ansi_style(sanitize_ansi(line), DIM, enabled=self.color)
            if marker_char == self.fence_marker:
                self.in_code_fence = False
                self.fence_marker = ""
                return ansi_style(sanitize_ansi(line), DIM, enabled=self.color)

        rendered = _render_markdown_line(
            line,
            color=self.color,
            unicode=self.unicode,
            in_code=self.in_code_fence,
        )
        return rendered

    def render(self, chunk: str | None = None) -> str:
        """Render ``chunk`` if given; otherwise return rendered output so far.

        Unlike :meth:`feed`, calling ``render()`` with no chunk does not
        flush the partial line; call :meth:`finish` for final output.
        """
        if chunk is not None:
            return self.feed(chunk)
        return self.rendered

    def snapshot(self) -> str:
        """Rendered output for currently completed lines."""
        return self.rendered

    def pending_preview(self) -> str:
        """Rendered form of the un-committed partial line, without flushing."""
        if not self.buffer:
            return ""
        return _render_markdown_line(
            self.buffer,
            color=self.color,
            unicode=self.unicode,
            in_code=self.in_code_fence,
        )

    def finish(self) -> str:
        """Flush buffered content; return the final rendered piece.

        Any partial last line (no trailing newline) is rendered.  An
        unterminated code fence does not hide content already streamed; no
        synthetic closing fence is injected into rendered output.  Calling
        :meth:`finish` again returns ``""``.
        """
        if self.finished:
            return ""
        self.finished = True
        out: list[str] = []
        if self.buffer:
            line = self.buffer
            if line.endswith("\r"):
                line = line[:-1]
            self.buffer = ""
            rendered_line = self._render_complete_line(line)
            out.append(rendered_line + "\n" if rendered_line else "")
        piece = "".join(out)
        if piece:
            self.rendered += piece
            self.rendered_chunks.append(piece)
        return piece

    close = finish
    flush = finish
    end = finish

    def reset(self) -> None:
        self.chunks.clear()
        self.source = ""
        self.buffer = ""
        self.rendered = ""
        self.rendered_chunks.clear()
        self.finished = False
        self.in_code_fence = False
        self.fence_marker = ""

# ---------------------------------------------------------------------------
# Status / StatusBar
# ---------------------------------------------------------------------------

SPINNER = SPINNER_FRAMES


def spinner_frames(*, unicode: bool = True) -> tuple[str, ...]:
    """Spinner animation frames (Open Interpreter braille, ASCII fallback)."""
    return SPINNER_FRAMES if unicode else SPINNER_FRAMES_ASCII


def spinner_frame(frame: int | str = 0, *, unicode: bool = True) -> str:
    """Return the spinner glyph for ``frame`` (an index or explicit glyph)."""
    if isinstance(frame, str):
        return frame
    frames = spinner_frames(unicode=unicode)
    return frames[frame % len(frames)] if frames else ""


def format_elapsed(elapsed: float | int | str | timedelta | None, *, compact: bool = True) -> str:
    """Format elapsed seconds like Open Interpreter (`0s`, `1m 02s`, `1h 02m 03s`)."""
    if elapsed is None:
        return "0s"
    if isinstance(elapsed, str):
        return elapsed
    if isinstance(elapsed, timedelta):
        seconds = int(elapsed.total_seconds())
    else:
        try:
            seconds = int(float(elapsed))
        except (TypeError, ValueError):
            return str(elapsed)
    seconds = max(0, seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        minutes = seconds // 60
        remainder = seconds % 60
        return f"{minutes}m {remainder:02d}s"
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    remainder = seconds % 60
    return f"{hours}h {minutes:02d}m {remainder:02d}s"


fmt_elapsed_compact = format_elapsed


def format_context_left(value: int | float | str | None = 100) -> str:
    """Format remaining context as ``N% context left`` (clamped 0–100)."""
    if value is None:
        return CONTEXT_LEFT
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return CONTEXT_LEFT
        if stripped.endswith("context left"):
            return stripped
        percent = stripped[:-1].strip() if stripped.endswith("%") else stripped
        try:
            numeric = float(percent)
        except ValueError:
            return stripped
        value = numeric
    numeric = float(value)
    numeric = min(100.0, max(0.0, numeric))
    if numeric.is_integer():
        rendered = str(int(numeric))
    else:
        rendered = f"{numeric:.1f}".rstrip("0").rstrip(".")
    return f"{rendered}% context left"


def context_left(value: int | float | str | None = 100) -> str:
    return format_context_left(value)


def format_directory(directory: str | os.PathLike[str] | None, *, home: str | os.PathLike[str] | None = None) -> str:
    """Compact directory label, abbreviating the user's home directory."""
    if directory is None or str(directory) == "":
        return "."
    path = Path(directory).expanduser().resolve()
    home_path = Path(home).expanduser().resolve() if home is not None else Path.home().resolve()
    try:
        relative = path.relative_to(home_path)
    except ValueError:
        return str(path)
    if str(relative) == ".":
        return "~"
    return "~" + os.sep + str(relative)


def format_tools(tools: int | bool | Sequence[str] | Mapping[str, Any] | None) -> str:
    if tools is None:
        return "0"
    if isinstance(tools, bool):
        return "enabled" if tools else "disabled"
    if isinstance(tools, int):
        return str(max(0, tools))
    if isinstance(tools, Mapping):
        return str(len(tools))
    if isinstance(tools, str):
        return tools
    values = list(tools)
    if not values:
        return "0"
    if all(isinstance(item, str) for item in values):
        return ", ".join(values)  # type: ignore[arg-type]
    return str(len(values))


@dataclass
class Status:
    """Status-bar fields rendered by :class:`StatusBar`."""

    model: str | None = None
    directory: str | os.PathLike[str] | None = None
    permissions: str | None = "ask"  # approval / permission mode
    context: int | float | str | None = 100  # percent remaining
    elapsed: float | int | str | timedelta | None = 0
    tools: int | bool | Sequence[str] | Mapping[str, Any] | None = None
    spinner_frame: int | str = 0
    activity: str | None = "Working"
    spinner: bool = True
    extra: list[str] = field(default_factory=list)

    # convenience aliases -------------------------------------------------
    @property
    def permission_mode(self) -> str | None:
        return self.permissions

    @permission_mode.setter
    def permission_mode(self, value: str | None) -> None:
        self.permissions = value

    @property
    def approval_mode(self) -> str | None:
        return self.permissions

    @approval_mode.setter
    def approval_mode(self, value: str | None) -> None:
        self.permissions = value

    @property
    def cwd(self) -> str | os.PathLike[str] | None:
        return self.directory

    @cwd.setter
    def cwd(self, value: str | os.PathLike[str] | None) -> None:
        self.directory = value

    @property
    def context_left(self) -> int | float | str | None:
        return self.context

    @context_left.setter
    def context_left(self, value: int | float | str | None) -> None:
        self.context = value

    @property
    def frame(self) -> int | str:
        return self.spinner_frame

    @frame.setter
    def frame(self, value: int | str) -> None:
        self.spinner_frame = value

    @property
    def elapsed_seconds(self) -> float:
        if isinstance(self.elapsed, timedelta):
            return self.elapsed.total_seconds()
        try:
            return float(self.elapsed or 0)
        except (TypeError, ValueError):
            return 0.0


class StatusBar:
    """Render an Open Interpreter-style status line."""

    def __init__(
        self,
        status: Status | None = None,
        *,
        color: bool | None = None,
        unicode: bool | None = None,
        width: int | None = None,
        show_shortcuts: bool = False,
        capabilities: TerminalCapabilities | None = None,
        separator: str = " · ",
        **status_fields: Any,
    ) -> None:
        if status is None:
            status = Status(**status_fields)
        elif status_fields:
            for key, value in status_fields.items():
                if hasattr(status, key):
                    setattr(status, key, value)
                else:  # pragma: no cover - defensive
                    raise TypeError(f"unknown status field: {key}")
        self.status = status
        use_color, use_unicode = _apply_capabilities(color, unicode, capabilities)
        self.color = use_color
        self.unicode = use_unicode
        self.width = width
        self.show_shortcuts = show_shortcuts
        self.separator = separator

    # -- rendering -------------------------------------------------------
    def segments(self, *, unicode: bool | None = None) -> list[str]:
        unicode_flag = self.unicode if unicode is None else unicode
        status = self.status
        parts: list[str] = []

        if status.spinner or status.activity:
            spinner = spinner_frame(status.spinner_frame, unicode=unicode_flag) if status.spinner else ""
            activity = status.activity or "Working"
            elapsed = format_elapsed(status.elapsed)
            head = f"{activity} ({elapsed})"
            if spinner:
                head = f"{spinner} {head}"
            parts.append(head)
        elif status.elapsed:
            parts.append(f"({format_elapsed(status.elapsed)})")

        if status.model:
            parts.append(f"model {status.model}")
        if status.directory not in (None, ""):
            parts.append(f"directory {format_directory(status.directory)}")
        if status.permissions:
            parts.append(f"permissions {status.permissions}")
        parts.append(format_context_left(status.context))
        if status.tools is not None:
            parts.append(f"tools {format_tools(status.tools)}")
        if self.show_shortcuts:
            parts.append(FOOTER_SHORTCUTS)
        parts.extend(status.extra)
        return parts

    def render(
        self,
        *,
        width: int | None = None,
        color: bool | None = None,
        unicode: bool | None = None,
        show_shortcuts: bool | None = None,
    ) -> str:
        use_color = self.color if color is None else color
        use_unicode = self.unicode if unicode is None else unicode
        shortcuts = self.show_shortcuts if show_shortcuts is None else show_shortcuts
        renderer = StatusBar(
            Status(
                model=self.status.model,
                directory=self.status.directory,
                permissions=self.status.permissions,
                context=self.status.context,
                elapsed=self.status.elapsed,
                tools=self.status.tools,
                spinner_frame=self.status.spinner_frame,
                activity=self.status.activity,
                spinner=self.status.spinner,
                extra=list(self.status.extra),
            ),
            color=use_color,
            unicode=use_unicode,
            show_shortcuts=shortcuts,
            separator=self.separator,
        )
        parts = renderer.segments(unicode=use_unicode)
        line = renderer.separator.join(parts)
        effective_width = width if width is not None else self.width
        if effective_width:
            line = truncate_line(line, max(1, int(effective_width)), unicode=use_unicode, preserve_ansi=False)
        if not use_color or not line:
            return line
        # Keep coloring light: accent spinner, dim everything else would need
        # per-segment rebuilding; style whole line dim + accent leading spinner.
        if parts and renderer.status.spinner:
            leading = spinner_frame(renderer.status.spinner_frame, unicode=use_unicode)
            if leading and line.startswith(leading):
                return accent(leading, color=True) + ansi_style(line[len(leading) :], DIM, enabled=True)
        return ansi_style(line, DIM, enabled=True)

    __str__ = render  # type: ignore[assignment]

    def __call__(self, *args: Any, **kwargs: Any) -> str:
        return self.render(*args, **kwargs)


def render_status(status: Status | None = None, **kwargs: Any) -> str:
    """Render a :class:`Status` into a status-bar string."""
    bar_keys = {"color", "unicode", "width", "show_shortcuts", "capabilities", "separator"}
    bar_kwargs = {key: kwargs.pop(key) for key in list(kwargs) if key in bar_keys}
    status = status or Status(**kwargs)
    return StatusBar(status, **bar_kwargs).render()


render_status_bar = render_status
render_statusline = render_status


def render_footer(
    *,
    context_left_value: int | float | str | None = 100,
    context: int | float | str | None = None,
    width: int | None = None,
    color: bool | None = None,
    unicode: bool | None = None,
    show_shortcuts: bool = True,
    capabilities: TerminalCapabilities | None = None,
) -> str:
    """Render Open Interpreter's composer footer.

    Left side: ``? for shortcuts``.  Right side: ``N% context left``
    (``100% context left`` at full context).
    """
    use_color, _use_unicode = _apply_capabilities(color, unicode, capabilities)
    left = FOOTER_SHORTCUTS if show_shortcuts else ""
    right = format_context_left(context_left_value if context is None else context)
    gap = 4
    if width:
        available = max(1, int(width))
        padding = max(1, available - len(left) - len(right) - 4)
        line = "  " + left + (" " * padding) + right if left else "  " + right
        line = truncate_line(line, available, preserve_ansi=False)
    else:
        padding = max(1, gap - 1)
        line = "  " + left + (" " * padding) + right if left else "  " + right
    return ansi_style(line, DIM, enabled=use_color)


render_composer_footer = render_footer

# ---------------------------------------------------------------------------
# Render helpers for transcript blocks
# ---------------------------------------------------------------------------


def _flags(
    color: bool | None,
    unicode: bool | None,
    capabilities: TerminalCapabilities | None,
) -> tuple[bool, bool]:
    return _apply_capabilities(color, unicode, capabilities)


def _sanitize_block(message: str) -> str:
    return sanitize_ansi(str(message))


def _prefix_lines(message: str, first_prefix: str, rest_prefix: str) -> list[str]:
    lines = message.splitlines() or [""]
    out = [first_prefix + lines[0]]
    out.extend(rest_prefix + line if line else "" for line in lines[1:])
    return out


def render_user(
    message: str,
    *,
    color: bool | None = None,
    unicode: bool | None = None,
    capabilities: TerminalCapabilities | None = None,
) -> str:
    """Render a submitted user prompt with Open Interpreter's ``›`` marker."""
    use_color, use_unicode = _flags(color, unicode, capabilities)
    marker = USER_MARKER if use_unicode else ">"
    prefix = marker + " "
    body = _sanitize_block(message).rstrip("\n")
    lines = _prefix_lines(body, prefix, " " * len(prefix))
    rendered = "\n".join(lines)
    if not use_color:
        return rendered
    # match pyter render.py: bold dim marker, plain body
    split_at = len(prefix)
    first_line_end = rendered.find("\n")
    first_line = rendered if first_line_end < 0 else rendered[:first_line_end]
    rest = "" if first_line_end < 0 else rendered[first_line_end:]
    first_marker, first_body = first_line[:split_at], first_line[split_at:]
    return ansi_style(first_marker, BOLD, DIM, enabled=True) + first_body + rest


def render_assistant(
    message: str,
    *,
    color: bool | None = None,
    unicode: bool | None = None,
    width: int | None = None,
    capabilities: TerminalCapabilities | None = None,
) -> str:
    """Render assistant Markdown output with Open Interpreter's ``•`` marker."""
    use_color, use_unicode = _flags(color, unicode, capabilities)
    if not message:
        return ""
    marker = ASSISTANT_MARKER if use_unicode else "*"
    prefix = marker + " "
    rendered_markdown = render_markdown(
        message.strip(),
        color=use_color,
        unicode=use_unicode,
        width=width,
        capabilities=capabilities,
    ).rstrip("\n")
    lines = _prefix_lines(rendered_markdown, prefix, " " * len(prefix))
    body = "\n".join(lines)
    if not use_color:
        return body
    first_line_end = body.find("\n")
    first_line = body if first_line_end < 0 else body[:first_line_end]
    rest = "" if first_line_end < 0 else body[first_line_end:]
    return ansi_style(prefix, DIM, enabled=True) + first_line[len(prefix) :] + rest


def tool_title(name: str) -> str:
    """Open Interpreter verb for a tool name (``Ran`` / ``Read`` / ...)."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key in TOOL_TITLES:
        return TOOL_TITLES[key]
    return name.replace("_", " ").replace("-", " ").title() or name


_tool_title = tool_title


def tool_target(name: str, args: Mapping[str, Any] | None = None) -> str:
    """Best-effort target rendered after the tool verb."""
    args = args or {}
    key = name.strip().lower().replace("-", "_")
    if key in {"shell", "run", "exec", "execute", "bash", "sh", "command", "shell_command"}:
        return str(args.get("command", args.get("cmd", args.get("script", ""))))
    if key in {"list_directory", "list_dir", "list", "ls", "listed"}:
        return str(args.get("path", args.get("directory", args.get("dir", "."))))
    for candidate in ("path", "file", "filename", "file_path", "filepath", "target"):
        if candidate in args:
            return str(args[candidate])
    return ""


_tool_target = tool_target


def render_tool(
    name: str,
    args: Mapping[str, Any] | None = None,
    output: str = "",
    *,
    max_lines: int | None = TOOL_OUTPUT_MAX_LINES,
    color: bool | None = None,
    unicode: bool | None = None,
    capabilities: TerminalCapabilities | None = None,
) -> str:
    """Render a completed tool call in Open Interpreter's transcript style.

    ``• Ran cmd`` / ``• Read path`` / ``• Edited path`` / ``• Wrote path`` /
    ``• Listed path``; output lines follow under ``  └ `` with ``    ``
    continuation, truncated to ``max_lines`` with ``… N more lines``.
    """
    use_color, use_unicode = _flags(color, unicode, capabilities)
    marker = ASSISTANT_MARKER if use_unicode else "*"
    branch = OUTPUT_BRANCH if use_unicode else OUTPUT_BRANCH_ASCII
    continuation = OUTPUT_INDENT if use_unicode else OUTPUT_INDENT_ASCII

    args = args or {}
    verb = tool_title(name)
    target = tool_target(name, args)

    header = marker + " "
    title_part = verb
    if target:
        title_part += " " + sanitize_ansi(str(target)).replace("\n", " ").strip()
    title_part = sanitize_ansi(title_part)
    lines_out = [header + title_part]

    output_text = _sanitize_block(output or "").rstrip("\n")
    output_lines = output_text.splitlines() if output_text else ["(no output)"]
    output_lines = [line if line.strip() else "" for line in output_lines]

    if max_lines is not None:
        max_lines = max(0, int(max_lines))
        hidden = max(0, len(output_lines) - max_lines)
        shown = output_lines[:max_lines]
    else:
        hidden = 0
        shown = output_lines

    for index, output_line in enumerate(shown):
        prefix = branch if index == 0 else continuation
        lines_out.append(prefix + output_line)
    if hidden:
        lines_out.append(continuation + f"… {hidden} more lines")

    rendered = "\n".join(lines_out)
    if not use_color:
        return rendered

    # Rebuild with styling per segment.
    styled_lines: list[str] = []
    for index, line in enumerate(lines_out):
        if index == 0:
            stripped_marker = marker + " "
            rest = line[len(stripped_marker) :]
            verb_part, _sep, target_part = rest.partition(" ")
            styled = ansi_style(stripped_marker, GREEN, BOLD, enabled=True)
            styled += ansi_style(verb_part, BOLD, enabled=True)
            if target_part:
                styled += " " + target_part
            styled_lines.append(styled)
            continue
        if line.startswith(branch):
            prefix = branch
        elif line.startswith(continuation):
            prefix = continuation
        else:  # pragma: no cover - defensive
            prefix = ""
        prefix_len = len(prefix)
        content = line[prefix_len:]
        styled_lines.append(ansi_style(line[:prefix_len], DIM, enabled=True) + ansi_style(content, DIM, enabled=True))
    return "\n".join(styled_lines)


render_tool_call = render_tool
render_tool_block = render_tool


def render_system(
    message: str,
    *,
    color: bool | None = None,
    unicode: bool | None = None,
    capabilities: TerminalCapabilities | None = None,
) -> str:
    """Render a system / notice block with Open Interpreter's ``•`` marker."""
    use_color, use_unicode = _flags(color, unicode, capabilities)
    marker = SYSTEM_MARKER if use_unicode else "*"
    prefix = marker + " "
    body = _sanitize_block(message).strip("\n")
    rendered = "\n".join(_prefix_lines(body, prefix, " " * len(prefix)))
    return ansi_style(rendered, DIM, enabled=use_color) if use_color else rendered


render_notice = render_system
render_system_block = render_system


def render_error(
    message: str,
    *,
    color: bool | None = None,
    unicode: bool | None = None,
    capabilities: TerminalCapabilities | None = None,
) -> str:
    """Render an error block: ``• Error message``."""
    use_color, use_unicode = _flags(color, unicode, capabilities)
    marker = ERROR_MARKER if use_unicode else "*"
    prefix = marker + " "
    error_prefix = "Error "
    body = _sanitize_block(message).strip("\n") or ""
    first = prefix + error_prefix + (body.splitlines() or [""])[0]
    rest_lines = (body.splitlines() or [""])[1:]
    lines = [first, *((" " * len(prefix)) + line if line else "" for line in rest_lines)]
    rendered = "\n".join(lines)
    if not use_color:
        return rendered
    first_line, sep, rest = rendered.partition("\n")
    # Style only the leading marker + Error label; keep message readable red.
    marker_part = prefix
    label = error_prefix
    message_part = first_line[len(prefix) + len(label) :]
    styled_first = (
        ansi_style(marker_part, RED, BOLD, enabled=True)
        + ansi_style(label, RED, BOLD, enabled=True)
        + ansi_style(message_part, RED, enabled=True)
    )
    styled_rest = ansi_style(sep + rest, RED, enabled=True) if rest else ""
    return styled_first + styled_rest


render_error_block = render_error


def render_title(
    product_name: str = "Pyter",
    version: str | None = None,
    directory: str | os.PathLike[str] | None = None,
    *,
    color: bool | None = None,
    unicode: bool | None = None,
    capabilities: TerminalCapabilities | None = None,
) -> str:
    """Render an Open Interpreter ``>_ Name (vX)`` title (+ directory)."""
    use_color, _use_unicode = _flags(color, unicode, capabilities)
    name_prefix = TITLE_PREFIX
    version_part = f" (v{version})" if version else ""
    line = name_prefix + product_name + version_part
    rendered = ["  " + line]
    if directory not in (None, ""):
        rendered.append("     " + format_directory(directory))
    output = "\n".join(rendered)
    if not use_color:
        return output
    head, _sep, tail = output.partition("\n")
    styled_head = (
        ansi_style(name_prefix, ACCENT_ANSI, enabled=True)
        + ansi_style(product_name, BOLD, enabled=True)
        + ansi_style(version_part, DIM, enabled=True)
        + ("" if not head.startswith("  ") else "")
    )
    # retain leading two spaces
    styled_head = "  " + styled_head
    if tail:
        styled_head += "\n" + ansi_style(tail, DIM, enabled=True)
    return styled_head


render_header = render_title


def render_block(
    kind: str,
    message: str,
    *,
    args: Mapping[str, Any] | None = None,
    output: str = "",
    color: bool | None = None,
    unicode: bool | None = None,
    capabilities: TerminalCapabilities | None = None,
) -> str:
    """Dispatch to a render helper by block kind."""
    kind_key = kind.strip().lower()
    if kind_key in {"user", "prompt", "human"}:
        return render_user(message, color=color, unicode=unicode, capabilities=capabilities)
    if kind_key in {"assistant", "bot", "ai", "model"}:
        return render_assistant(message, color=color, unicode=unicode, capabilities=capabilities)
    if kind_key in {"tool", "tool_call", "tool_result"}:
        name = message
        return render_tool(name, args, output, color=color, unicode=unicode, capabilities=capabilities)
    if kind_key in {"system", "notice", "info"}:
        return render_system(message, color=color, unicode=unicode, capabilities=capabilities)
    if kind_key in {"error", "exception", "failure"}:
        return render_error(message, color=color, unicode=unicode, capabilities=capabilities)
    raise ValueError(f"unknown block kind: {kind}")

# ---------------------------------------------------------------------------
# Keyboard decoding
# ---------------------------------------------------------------------------

KEY_ENTER = "enter"
KEY_NEWLINE = "newline"  # shift+enter / alt+enter style insertion when multiline
KEY_CTRL_C = "ctrl_c"
KEY_CTRL_D = "ctrl_d"
KEY_ESCAPE = "escape"
KEY_UP = "up"
KEY_DOWN = "down"
KEY_LEFT = "left"
KEY_RIGHT = "right"
KEY_BACKSPACE = "backspace"
KEY_TAB = "tab"
KEY_SHIFT_TAB = "shift_tab"
KEY_QUESTION = "?"
KEY_SLASH = "/"
KEY_SPACE = "space"
KEY_DELETE = "delete"
KEY_HOME = "home"
KEY_END = "end"
KEY_PASTE = "paste"
KEY_CHAR = "char"

ENTER = KEY_ENTER
CTRL_C = KEY_CTRL_C
CTRL_D = KEY_CTRL_D
ESCAPE_KEY = KEY_ESCAPE
ARROW_UP = KEY_UP
ARROW_DOWN = KEY_DOWN
ARROW_LEFT = KEY_LEFT
ARROW_RIGHT = KEY_RIGHT
BACKSPACE = KEY_BACKSPACE
TAB = KEY_TAB

PASTE_START = "\x1b[200~"
PASTE_END = "\x1b[201~"


@dataclass(frozen=True)
class KeyEvent:
    """One decoded key press."""

    key: str
    char: str | None = None
    ctrl: bool = False
    alt: bool = False
    shift: bool = False
    raw: str = ""
    text: str | None = None

    # aliases --------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.key

    @property
    def key_name(self) -> str:
        return self.key

    @property
    def type(self) -> str:
        return self.key

    @property
    def value(self) -> str | None:
        return self.char if self.char is not None else self.text

    @property
    def sequence(self) -> str:
        return self.raw

    @property
    def insert_text(self) -> str | None:
        """Text this key would insert, if any."""
        if self.key == KEY_PASTE:
            return self.text or self.char or ""
        if self.char is not None and len(self.char) == 1 and self.char >= " ":
            return self.char
        if self.key == KEY_ENTER:
            return "\n"
        if self.key == KEY_NEWLINE:
            return "\n"
        if self.key == KEY_TAB:
            return "\t"
        return None

    def matches(self, key: str) -> bool:
        normalized = key.strip().lower().replace("+", "_").replace("-", "_")
        event_key = self.key.lower().replace("+", "_").replace("-", "_")
        return event_key == normalized or self.char == key or self.key == key


KeyPress = KeyEvent
Key = KeyEvent

_CSI_FINAL_KEYS = {
    "A": KEY_UP,
    "B": KEY_DOWN,
    "C": KEY_RIGHT,
    "D": KEY_LEFT,
    "H": KEY_HOME,
    "F": KEY_END,
    "Z": KEY_SHIFT_TAB,
    "a": KEY_UP,  # shift+up in some terminals
    "b": KEY_DOWN,
    "c": KEY_RIGHT,
    "d": KEY_LEFT,
}

_TILDE_KEYS = {
    "1": KEY_HOME,
    "2": "insert",
    "3": KEY_DELETE,
    "4": KEY_END,
    "5": "page_up",
    "6": "page_down",
    "7": KEY_HOME,
    "8": KEY_END,
    "11": "f1",
    "12": "f2",
    "13": "f3",
    "14": "f4",
    "15": "f5",
}

_SS3_KEYS = {
    "A": KEY_UP,
    "B": KEY_DOWN,
    "C": KEY_RIGHT,
    "D": KEY_LEFT,
    "H": KEY_HOME,
    "F": KEY_END,
    "P": "f1",
    "Q": "f2",
    "R": "f3",
    "S": "f4",
}


def _modifier_flags(mask_value: int) -> tuple[bool, bool, bool]:
    """xterm modifier mask value (1 + bits) → (shift, alt, ctrl)."""
    bits = max(0, mask_value - 1)
    shift = bool(bits & 1)
    alt = bool(bits & 2)
    ctrl = bool(bits & 4)
    return shift, alt, ctrl


def _special_key(name: str, raw: str, *, shift=False, alt=False, ctrl=False) -> KeyEvent:
    return KeyEvent(key=name, raw=raw, shift=shift, alt=alt, ctrl=ctrl)


def _newline_event(raw: str, *, shift=False, alt=False, ctrl=False, multiline=False) -> KeyEvent:
    # Multiline composition uses a distinct `newline` key when supported.
    key = KEY_NEWLINE if multiline else KEY_ENTER
    return KeyEvent(key=key, raw=raw, shift=shift, alt=alt, ctrl=ctrl, char="\n" if key == KEY_NEWLINE else None)


def _decode_csi(s: str, i: int, multiline: bool) -> tuple[KeyEvent, int] | None:
    """Decode a CSI sequence at ``i`` (pointing at ESC); return event + length."""
    n = len(s)
    rest = s[i + 2 :]
    if not rest:
        return None

    final_char = rest[0]
    if final_char in _CSI_FINAL_KEYS and len(rest) >= 1:
        raw = s[i : i + 3]
        return _special_key(_CSI_FINAL_KEYS[final_char], raw), 3
    if final_char == "Z":
        return _special_key(KEY_SHIFT_TAB, s[i : i + 3], shift=True), 3

    # CSI 1 ; <modifier> <final>
    match = re.match(r"1;(\d+)([ABCDHF])", rest)
    if match:
        modifier, final = match.groups()
        shift, alt, ctrl = _modifier_flags(int(modifier))
        name = _CSI_FINAL_KEYS.get(final, final.lower())
        raw = s[i : i + 2 + match.end()]
        return _special_key(name, raw, shift=shift, alt=alt, ctrl=ctrl), 2 + match.end()

    match = re.match(r"(\d+);(\d+)([ABCDHF])", rest)
    if match:
        _number, modifier, final = match.groups()
        shift, alt, ctrl = _modifier_flags(int(modifier))
        name = _CSI_FINAL_KEYS.get(final, final.lower())
        raw = s[i : i + 2 + match.end()]
        return _special_key(name, raw, shift=shift, alt=alt, ctrl=ctrl), 2 + match.end()

    # CSI 27 ; modifier ; code ~   (xterm modifyOtherKeys)
    match = re.match(r"27;(\d+);(\d+)~", rest)
    if match:
        modifier_str, code_str = match.groups()
        shift, alt, ctrl = _modifier_flags(int(modifier_str))
        code = int(code_str)
        raw = s[i : i + 2 + match.end()]
        if code in {10, 13}:
            wants_newline = multiline and (shift or alt or ctrl)
            return _newline_event(raw, shift=shift, alt=alt, ctrl=ctrl, multiline=wants_newline), 2 + match.end()
        if ctrl and code in {99, 67}:
            return _special_key(KEY_CTRL_C, raw, shift=shift, alt=alt, ctrl=True), 2 + match.end()
        if ctrl and code in {100, 68}:
            return _special_key(KEY_CTRL_D, raw, shift=shift, alt=alt, ctrl=True), 2 + match.end()
        if code == 9:
            return _special_key(KEY_SHIFT_TAB if shift else KEY_TAB, raw, shift=shift, alt=alt, ctrl=ctrl), 2 + match.end()
        try:
            char = chr(code)
        except ValueError:
            return None
        return KeyEvent(key=char, char=char, raw=raw, shift=shift, alt=alt, ctrl=ctrl), 2 + match.end()

    # CSI number ; modifier ~   (tilde keys, shift+enter variants)
    match = re.match(r"(\d+);(\d+)~", rest)
    if match:
        number, modifier = match.groups()
        shift, alt, ctrl = _modifier_flags(int(modifier))
        raw = s[i : i + 2 + match.end()]
        if number == "13":
            # Shift+Enter in some terminals arrives as CSI 13 ; <mod> ~
            wants_newline = multiline and (shift or alt or ctrl)
            return _newline_event(raw, shift=shift, alt=alt, ctrl=ctrl, multiline=wants_newline), 2 + match.end()
        name = _TILDE_KEYS.get(number, f"key_{number}")
        return _special_key(name, raw, shift=shift, alt=alt, ctrl=ctrl), 2 + match.end()

    match = re.match(r"(\d+)~", rest)
    if match:
        number = match.group(1)
        raw = s[i : i + 2 + match.end()]
        name = _TILDE_KEYS.get(number, f"key_{number}")
        return _special_key(name, raw), 2 + match.end()

    # CSI-u / kitty keyboard protocol: CSI codepoint ; modifier u
    match = re.match(r"(\d+)(?:;(\d+))?u", rest)
    if match:
        codepoint_str, modifier_str = match.groups()
        codepoint = int(codepoint_str)
        shift, alt, ctrl = _modifier_flags(int(modifier_str)) if modifier_str else (False, False, False)
        raw = s[i : i + 2 + match.end()]
        if ctrl and codepoint in {99, 67}:  # Ctrl+C
            return _special_key(KEY_CTRL_C, raw, shift=shift, alt=alt, ctrl=True), 2 + match.end()
        if ctrl and codepoint in {100, 68}:  # Ctrl+D
            return _special_key(KEY_CTRL_D, raw, shift=shift, alt=alt, ctrl=True), 2 + match.end()
        if codepoint in {10, 13}:
            wants_newline = multiline and (shift or alt or ctrl)
            if wants_newline:
                return _newline_event(raw, shift=shift, alt=alt, ctrl=ctrl, multiline=True), 2 + match.end()
            return _newline_event(raw, shift=shift, alt=alt, ctrl=ctrl, multiline=False), 2 + match.end()
        if codepoint == 9:
            return _special_key(KEY_SHIFT_TAB if shift else KEY_TAB, raw, shift=shift, alt=alt, ctrl=ctrl), 2 + match.end()
        if codepoint == 27:
            return _special_key(KEY_ESCAPE, raw, shift=shift, alt=alt, ctrl=ctrl), 2 + match.end()
        if codepoint == 127:
            return _special_key(KEY_BACKSPACE, raw, shift=shift, alt=alt, ctrl=ctrl), 2 + match.end()
        try:
            char = chr(codepoint)
        except ValueError:
            return None
        if ctrl and char.lower() == "c":
            return _special_key(KEY_CTRL_C, raw, shift=shift, alt=alt, ctrl=True), 2 + match.end()
        if ctrl and char.lower() == "d":
            return _special_key(KEY_CTRL_D, raw, shift=shift, alt=alt, ctrl=True), 2 + match.end()
        return KeyEvent(key=char, char=char, raw=raw, shift=shift, alt=alt, ctrl=ctrl), 2 + match.end()

    return None


def _decode_at(s: str, i: int, multiline: bool) -> tuple[KeyEvent, int]:
    ch = s[i]
    raw_one = ch

    if ch == "\x03":
        return _special_key(KEY_CTRL_C, raw_one, ctrl=True), 1
    if ch == "\x04":
        return _special_key(KEY_CTRL_D, raw_one, ctrl=True), 1
    if ch == "\r":
        return _newline_event(raw_one, multiline=False), 1
    if ch == "\n":
        return _newline_event(raw_one, multiline=False), 1
    if ch == "\x7f":
        return _special_key(KEY_BACKSPACE, raw_one), 1
    if ch == "\x08":
        return _special_key(KEY_BACKSPACE, raw_one, ctrl=False), 1
    if ch == "\t":
        return _special_key(KEY_TAB, raw_one), 1
    if ch == "\x1b":
        # Possible escape sequence; caller normally uses decode_keys scanning.
        return _special_key(KEY_ESCAPE, raw_one), 1
    if ch == "?":
        return KeyEvent(key=KEY_QUESTION, char="?", raw=raw_one), 1
    if ch == "/":
        return KeyEvent(key=KEY_SLASH, char="/", raw=raw_one), 1
    if ch == " ":
        return KeyEvent(key=KEY_SPACE, char=" ", raw=raw_one), 1
    if ord(ch) < 0x20:
        codepoint = ord(ch)
        if 1 <= codepoint <= 26:
            letter = chr(ord("a") + codepoint - 1)
            special = {
                "\x03": KEY_CTRL_C,
                "\x04": KEY_CTRL_D,
                "\x09": KEY_TAB,
                "\x0d": KEY_ENTER,
                "\x0a": KEY_ENTER,
            }.get(ch)
            if special:
                return _special_key(special, raw_one, ctrl=special.startswith("ctrl")), 1
            return _special_key(f"ctrl_{letter}", raw_one, ctrl=True), 1
        return _special_key(f"ctrl_{codepoint}", raw_one, ctrl=True), 1
    return KeyEvent(key=ch, char=ch, raw=raw_one), 1


def _decode_escape(s: str, i: int, multiline: bool) -> tuple[KeyEvent, int]:
    """Decode escape-led input at ``i`` (s[s_i] == ESCAPE)."""
    n = len(s)
    if i + 1 >= n:
        return _special_key(KEY_ESCAPE, s[i]), 1

    nxt = s[i + 1]

    # Bracketed paste
    if s.startswith(PASTE_START, i):
        end = s.find(PASTE_END, i + len(PASTE_START))
        if end < 0:
            payload = s[i + len(PASTE_START) :]
            consumed = n - i
            return KeyEvent(key=KEY_PASTE, char=payload, text=payload, raw=s[i:]), consumed
        payload = s[i + len(PASTE_START) : end]
        raw = s[i : end + len(PASTE_END)]
        return KeyEvent(key=KEY_PASTE, char=payload, text=payload, raw=raw), end + len(PASTE_END) - i

    # Alt+Enter variants
    if nxt in {"\r", "\n"}:
        return _newline_event(s[i : i + 2], alt=True, multiline=multiline), 2

    if nxt == "[":
        decoded = _decode_csi(s, i, multiline)
        if decoded is not None:
            return decoded
        # unknown CSI: swallow through final byte
        j = i + 2
        while j < n and not ("@" <= s[j] <= "~"):
            j += 1
        if j < n:
            j += 1
        raw = s[i:j]
        return _special_key("unknown_escape", raw), max(1, j - i)
        # incomplete CSI
    if nxt == "O":
        # SS3 arrows / function keys
        if i + 2 < n:
            final = s[i + 2]
            if final in _SS3_KEYS:
                return _special_key(_SS3_KEYS[final], s[i : i + 3]), 3
            if final == "Z":
                return _special_key(KEY_SHIFT_TAB, s[i : i + 3], shift=True), 3
        return _special_key(KEY_ESCAPE, s[i]), 1

    # Alt+key
    event, _consumed = _decode_at(s, i + 1, multiline)
    return KeyEvent(
        key=event.key,
        char=event.char,
        ctrl=event.ctrl,
        alt=True,
        shift=event.shift,
        raw=s[i : i + 1 + _consumed],
        text=event.text,
    ), 1 + _consumed


def decode_keys(
    data: str | bytes | bytearray,
    *,
    multiline: bool = False,
) -> list[KeyEvent]:
    """Decode a raw byte/string stream into keyboard events.

    Recognizes Enter (``\\r`` / ``\\n``), Ctrl+C, Ctrl+D, Escape, arrows
    (CSI + SS3 + xterm-modified forms), Backspace (``\\x7f`` / ``\\x08``),
    Tab, ``?``, ``/``, other printable characters, Ctrl+letter, Alt+key,
    Shift+Tab, common editing keys, kitty / xterm shift+enter sequences,
    and bracketed paste.  With ``multiline=True``, shift/alt/ctrl+enter
    variants are reported as ``newline`` when the terminal provides them;
    plain Enter still submits.
    """
    if isinstance(data, (bytes, bytearray)):
        s = bytes(data).decode("utf-8", errors="replace")
    else:
        s = data
    events: list[KeyEvent] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == ESCAPE:
            event, consumed = _decode_escape(s, i, multiline)
        else:
            event, consumed = _decode_at(s, i, multiline)
        events.append(event)
        i += max(1, consumed)
    return events


def decode_key(sequence: str | bytes, *, multiline: bool = False) -> KeyEvent:
    """Decode a single key sequence; returns an empty event for empty input."""
    events = decode_keys(sequence, multiline=multiline)
    if not events:
        return KeyEvent(key="empty", raw="")
    return events[0]


decode_key_event = decode_key
decode_input = decode_keys

# ---------------------------------------------------------------------------
# Slash command registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlashCommand:
    """A registered slash command."""

    name: str
    description: str
    aliases: tuple[str, ...] = ()
    args: str | None = None  # inline args hint, e.g. "[name]", "PATH", "[file]"
    supports_inline_args: bool | None = None  # default: inferred from args
    hidden: bool = False

    def __post_init__(self) -> None:
        normalized_name = self.name.lstrip("/").lower()
        object.__setattr__(self, "name", normalized_name)
        normalized_aliases = tuple(alias.lstrip("/").lower() for alias in self.aliases)
        object.__setattr__(self, "aliases", normalized_aliases)
        if self.supports_inline_args is None:
            object.__setattr__(self, "supports_inline_args", bool(self.args))

    # convenient aliases ---------------------------------------------------
    @property
    def command(self) -> str:
        return self.name

    @property
    def usage(self) -> str:
        return "/" + self.name + (f" {self.args}" if self.args else "")

    @property
    def argument_hint(self) -> str | None:
        return self.args

    @property
    def inline_args(self) -> str | None:
        return self.args

    @property
    def arg_hint(self) -> str | None:
        return self.args

    @property
    def invocation(self) -> str:
        return self.usage

    @property
    def takes_args(self) -> bool:
        return bool(self.supports_inline_args or self.args)


SlashCommandSpec = SlashCommand
CommandSpec = SlashCommand

MATCH_EXACT = "exact"
MATCH_PREFIX = "prefix"


@dataclass(frozen=True)
class SlashCommandMatch:
    command: SlashCommand
    kind: str = MATCH_PREFIX  # "exact" | "prefix"
    matched: str | None = None  # alias/name that matched
    matched_alias: str | None = None
    highlight_indices: tuple[int, ...] = ()

    @property
    def name(self) -> str:
        return self.command.name

    @property
    def description(self) -> str:
        return self.command.description


@dataclass(frozen=True)
class SlashInvocation:
    """A parsed slash command line."""

    raw: str
    name: str  # name as typed (without leading `/`, before args)
    args: str  # inline arguments, stripped
    command: SlashCommand | None  # registered command or None
    canonical_name: str | None  # canonical command name when registered
    is_slash_command: bool = True

    @property
    def invoked_name(self) -> str:
        return self.name

    @property
    def raw_name(self) -> str:
        return self.name

    @property
    def arguments(self) -> str:
        return self.args

    @property
    def inline_args(self) -> str:
        return self.args


SlashCommandInvocation = SlashInvocation


def match_command_name(command: str, lowercase_filter: str) -> str | None:
    """Open Interpreter matching: exact first, then prefix (case-insensitive)."""
    name = command.lstrip("/").lower()
    query = lowercase_filter.lstrip("/").lower()
    if name == query:
        return MATCH_EXACT
    if name.startswith(query):
        return MATCH_PREFIX
    return None


def _command_names(command: SlashCommand) -> list[str]:
    return [command.name, *command.aliases]


class SlashCommandRegistry:
    """Registry of slash commands with aliases, descriptions, args, matching."""

    def __init__(self, commands: Iterable[SlashCommand | Mapping[str, Any]] | None = None) -> None:
        self._commands: list[SlashCommand] = []
        self._by_name: dict[str, SlashCommand] = {}
        if commands:
            for command in commands:
                self.register(command)

    # -- registration ----------------------------------------------------
    def register(
        self,
        command: SlashCommand | Mapping[str, Any] | str,
        description: str = "",
        *,
        aliases: Iterable[str] = (),
        args: str | None = None,
        argument_hint: str | None = None,
        inline_args: str | None = None,
        supports_inline_args: bool | None = None,
        hidden: bool = False,
    ) -> SlashCommand:
        if isinstance(command, SlashCommand):
            spec = command
        elif isinstance(command, Mapping):
            payload = dict(command)
            payload.setdefault("description", description)
            spec = SlashCommand(**payload)
        else:
            spec = SlashCommand(
                name=command,
                description=description,
                aliases=tuple(aliases),
                args=args or argument_hint or inline_args,
                supports_inline_args=supports_inline_args,
                hidden=hidden,
            )

        name = spec.name
        # Replace any existing registration with the same name/aliases.
        self.unregister(name)
        self._commands.append(spec)
        self._by_name[name] = spec
        for alias in spec.aliases:
            self._by_name[alias.lstrip("/").lower()] = spec
        return spec

    add = register

    def unregister(self, name: str) -> SlashCommand | None:
        key = name.lstrip("/").lower()
        existing = self._by_name.get(key)
        if existing is None:
            return None
        if existing in self._commands:
            self._commands.remove(existing)
        for registered_key in [k for k, v in self._by_name.items() if v is existing]:
            del self._by_name[registered_key]
        return existing

    def clear(self) -> None:
        self._commands.clear()
        self._by_name.clear()

    # -- lookup ------------------------------------------------------------
    @property
    def commands(self) -> list[SlashCommand]:
        return list(self._commands)

    def list(self, *, include_hidden: bool = True) -> list[SlashCommand]:
        return [c for c in self._commands if include_hidden or not c.hidden]

    def get(self, name: str) -> SlashCommand | None:
        """Return a command by canonical name or alias (leading `/` ok)."""
        return self._by_name.get(name.lstrip("/").lower())

    resolve = get

    def find(self, name: str) -> SlashCommand | None:
        return self.get(name)

    def __contains__(self, name: str) -> bool:
        return self.get(name) is not None

    def __len__(self) -> int:
        return len(self._commands)

    # -- matching / completion --------------------------------------------
    def match(self, query: str, *, limit: int | None = None, include_aliases: bool = True) -> list[SlashCommandMatch]:
        return self.matches(query, limit=limit, include_aliases=include_aliases)

    def matches(
        self,
        query: str,
        *,
        limit: int | None = None,
        include_aliases: bool = True,
        include_hidden: bool = False,
    ) -> list[SlashCommandMatch]:
        """Completion matching, exact-first then prefix, stable order.

        ``query`` may include a leading ``/``; only the command token before
        any inline args is considered.  Both canonical names and aliases are
        matched when ``include_aliases=True``.
        """
        raw = query.strip()
        if raw.startswith("/"):
            raw = raw[1:]
        token = raw.split()[0] if raw.split() else raw
        token = token.split("\x00")[0].lower()

        if token == "":
            results = [
                SlashCommandMatch(command=c, kind=MATCH_EXACT, matched=c.name)
                for c in self._commands
                if include_hidden or not c.hidden
            ]
            return results if limit is None else results[: max(0, limit)]

        exact: list[SlashCommandMatch] = []
        prefix: list[SlashCommandMatch] = []
        for command in self._commands:
            if command.hidden and not include_hidden:
                continue
            names = [command.name] if not include_aliases else _command_names(command)
            best_kind = None
            best_matched = None
            for candidate in names:
                kind = match_command_name(candidate, token)
                if kind == MATCH_EXACT:
                    best_kind = MATCH_EXACT
                    best_matched = candidate
                    break
                if kind == MATCH_PREFIX and best_kind is None:
                    best_kind = MATCH_PREFIX
                    best_matched = candidate
            if best_kind == MATCH_EXACT:
                exact.append(
                    SlashCommandMatch(
                        command=command,
                        kind=MATCH_EXACT,
                        matched=best_matched,
                        matched_alias=None if best_matched == command.name else best_matched,
                        highlight_indices=tuple(range(len(token))),
                    )
                )
            elif best_kind == MATCH_PREFIX:
                prefix.append(
                    SlashCommandMatch(
                        command=command,
                        kind=MATCH_PREFIX,
                        matched=best_matched,
                        matched_alias=None if best_matched == command.name else best_matched,
                        highlight_indices=tuple(range(len(token))),
                    )
                )
        results = [*exact, *prefix]
        return results if limit is None else results[: max(0, limit)]

    def completions(self, query: str, *, limit: int | None = None, include_aliases: bool = True) -> list[SlashCommand]:
        """Completion candidates for ``query`` (slash commands, name+alias match)."""
        return [match.command for match in self.matches(query, limit=limit, include_aliases=include_aliases)]

    complete = completions

    def completion_matches(self, query: str, *, limit: int | None = None) -> list[SlashCommandMatch]:
        return self.matches(query, limit=limit)

    def filtered_items(self, query: str, *, limit: int | None = None) -> list[SlashCommand]:
        return self.completions(query, limit=limit)

    def filtered(self, query: str, *, limit: int | None = None) -> list[SlashCommandMatch]:
        return self.matches(query, limit=limit)

    # -- parsing ------------------------------------------------------------
    def parse(self, text: str) -> SlashInvocation | None:
        """Parse ``text`` into a slash invocation; None if not slash input."""
        stripped = text.strip()
        if not stripped.startswith("/"):
            return None
        body = stripped[1:]
        raw_name, _sep, args = body.partition(" ")
        raw_name = raw_name.strip()
        args = args.strip()
        # tolerate `/command\targ`
        if not _sep and "\t" in body:
            raw_name, _sep, args = body.partition("\t")
            raw_name = raw_name.strip()
            args = args.strip()
        name_key = raw_name.lower()
        command = self.get(name_key)
        return SlashInvocation(
            raw=stripped,
            name=name_key,
            args=args,
            command=command,
            canonical_name=command.name if command else None,
            is_slash_command=True,
        )

    parse_invocation = parse


def default_slash_commands() -> list[SlashCommand]:
    """Open Interpreter / pyter-style built-in slash commands."""
    return [
        SlashCommand("model", "show or change what model to use", args="[name]", supports_inline_args=True),
        SlashCommand("new", "start a new chat", aliases=("reset",)),
        SlashCommand("clear", "clear and start a new chat"),
        SlashCommand("status", "show current session configuration"),
        SlashCommand("pwd", "show current working directory", aliases=("cwd",)),
        SlashCommand("cd", "change current working directory", args="PATH", supports_inline_args=True),
        SlashCommand("init", "create AGENTS.md if missing"),
        SlashCommand("diff", "show git diff including tracked changes"),
        SlashCommand(
            "review",
            "review current changes and find issues",
            args="[instructions]",
            supports_inline_args=True,
        ),
        SlashCommand("compact", "summarize conversation to preserve context"),
        SlashCommand("export", "export conversation as Markdown", args="[file]", supports_inline_args=True),
        SlashCommand("copy", "copy the last response when clipboard support exists"),
        SlashCommand("help", "show commands and shortcuts", aliases=("?", "shortcuts")),
        SlashCommand("quit", "exit", aliases=("exit", "q")),
        SlashCommand("harness", "choose agent harness", args="[native]", supports_inline_args=True),
        SlashCommand("permissions", "choose what the agent is allowed to do", args="[mode]", supports_inline_args=True),
    ]


def build_default_registry() -> SlashCommandRegistry:
    return SlashCommandRegistry(default_slash_commands())


default_registry = build_default_registry


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------


__all__ = [
    # constants / style
    "ACCENT",
    "ACCENT_ANSI",
    "ACCENT_RGB",
    "ASSISTANT_MARKER",
    "BOLD",
    "COMPOSER_PROMPT",
    "CONTEXT_LEFT",
    "CONTEXT_LABEL",
    "DIM",
    "ERROR_MARKER",
    "ESCAPE",
    "FOOTER_SHORTCUTS",
    "ITALIC",
    "OUTPUT_BRANCH",
    "OUTPUT_BRANCH_ASCII",
    "OUTPUT_BRANCH_UNICODE",
    "OUTPUT_INDENT",
    "OUTPUT_INDENT_ASCII",
    "RESET",
    "RAN",
    "READ",
    "EDITED",
    "WROTE",
    "LISTED",
    "SPINNER",
    "SPINNER_FRAMES",
    "SPINNER_FRAMES_ASCII",
    "SPINNER_FRAMES_UNICODE",
    "ASCII_SPINNER_FRAMES",
    "SYSTEM_MARKER",
    "TITLE_PREFIX",
    "TOOL_OUTPUT_MAX_LINES",
    "TOOL_TITLES",
    "UNDERLINE",
    "USER_MARKER",
    # terminal capabilities
    "TerminalCapabilities",
    "TerminalCapability",
    "Capabilities",
    "detect_capabilities",
    "detect_terminal_capabilities",
    "terminal_capabilities",
    "get_terminal_capabilities",
    "color_supported",
    "unicode_supported",
    "is_dumb_terminal",
    "is_tty",
    "terminal_width",
    "terminal_height",
    "terminal_size",
    # ANSI escape parsing / stripping / sanitization
    "AnsiEscape",
    "AnsiToken",
    "AnsiSequence",
    "ANSI_CSI_RE",
    "ANSI_OSC_RE",
    "ANSI_PATTERN",
    "iter_ansi",
    "iter_ansi_escapes",
    "parse_ansi",
    "parse_ansi_escapes",
    "strip_ansi",
    "strip_ansi_escapes",
    "remove_ansi",
    "ansi_strip",
    "sanitize_ansi",
    "sanitize_ansi_escapes",
    "ansi_sanitize",
    # truncation / width
    "display_width",
    "truncate_line",
    "truncate_display",
    "truncate_transcript",
    "truncate_output",
    # styling
    "accent",
    "accent_color",
    "ansi_style",
    "bold",
    "dim",
    "green",
    "red",
    "style",
    # streaming markdown
    "StreamRenderer",
    "render_markdown",
    # status
    "Status",
    "StatusBar",
    "render_status",
    "render_status_bar",
    "render_statusline",
    "render_footer",
    "render_composer_footer",
    "spinner_frame",
    "spinner_frames",
    "format_elapsed",
    "fmt_elapsed_compact",
    "format_context_left",
    "context_left",
    "format_directory",
    "format_tools",
    # keyboard
    "KeyEvent",
    "KeyPress",
    "Key",
    "KEY_ENTER",
    "KEY_NEWLINE",
    "KEY_CTRL_C",
    "KEY_CTRL_D",
    "KEY_ESCAPE",
    "KEY_UP",
    "KEY_DOWN",
    "KEY_LEFT",
    "KEY_RIGHT",
    "KEY_BACKSPACE",
    "KEY_TAB",
    "KEY_SHIFT_TAB",
    "KEY_QUESTION",
    "KEY_SLASH",
    "KEY_SPACE",
    "KEY_DELETE",
    "KEY_HOME",
    "KEY_END",
    "KEY_PASTE",
    "KEY_CHAR",
    "ENTER",
    "CTRL_C",
    "CTRL_D",
    "ESCAPE_KEY",
    "ARROW_UP",
    "ARROW_DOWN",
    "ARROW_LEFT",
    "ARROW_RIGHT",
    "BACKSPACE",
    "TAB",
    "PASTE_START",
    "PASTE_END",
    "decode_key",
    "decode_key_event",
    "decode_keys",
    "decode_input",
    # slash commands
    "SlashCommand",
    "SlashCommandSpec",
    "CommandSpec",
    "SlashCommandMatch",
    "SlashInvocation",
    "SlashCommandInvocation",
    "SlashCommandRegistry",
    "match_command_name",
    "default_slash_commands",
    "build_default_registry",
    "default_registry",
    # render helpers
    "render_user",
    "render_assistant",
    "render_tool",
    "render_tool_call",
    "render_tool_block",
    "render_system",
    "render_system_block",
    "render_notice",
    "render_error",
    "render_error_block",
    "render_block",
    "render_title",
    "render_header",
    "tool_title",
    "tool_target",
]
