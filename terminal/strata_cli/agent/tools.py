"""The tools the agent may call, and the one folder they may touch.

A tool returns the text the model reads next, never raises for something the model can fix: a missing file, a path outside the workspace
and a refused command all come back as words, so the model can correct itself in the next step. `ToolError` is that channel.

Every path is resolved against the workspace and must stay inside it: `..`, an absolute path elsewhere, and a symbolic link that points out
of the folder are refused before any file is opened. The three tools that change something (write, edit, run a command) ask first, unless
the run was started with `--approval auto`.
"""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    from strata_control.childenv import quiet_crash_env
except ImportError:                                     # a thin bundle ships without strata_control
    def quiet_crash_env(env: dict) -> dict:
        return env


MAX_READ_BYTES = 512 * 1024
MAX_WRITE_BYTES = 512 * 1024
MAX_RESULT_CHARS = 20_000
MAX_ENTRIES = 500
MAX_MATCHES = 100
MAX_SCAN_FILES = 2000
MAX_SCAN_BYTES = 32 * 1024 * 1024
MAX_COMMAND_SECONDS = 600
MAX_COMMAND_CHARS = 4000

#: Folders a search never walks into: their contents are not the user's work and would fill the result.
SKIP_DIRS = frozenset({".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "env", "build", "dist",
                       "target", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode", ".next", ".tox"})


class ToolError(ValueError):
    """What the model reads instead of a result: a problem it can usually fix itself."""


@dataclass
class Workspace:
    """The one folder a run may read and change."""

    root: Path

    def __post_init__(self) -> None:
        root = Path(self.root).expanduser()
        if not root.is_dir():
            raise ToolError(f"There is no folder {root}.")
        self.root = root.resolve()

    def resolve(self, raw: Any) -> Path:
        if not isinstance(raw, str) or not raw.strip():
            raise ToolError("A path is needed (use '.' for the workspace folder).")
        given = Path(raw.strip()).expanduser()
        candidate = given if given.is_absolute() else self.root / given
        resolved = candidate.resolve()
        if not self._inside(resolved):
            raise ToolError(f"{raw} is outside the workspace ({self.root}); this run may only touch files inside it.")
        return resolved

    def _inside(self, path: Path) -> bool:
        root, other = os.path.normcase(str(self.root)), os.path.normcase(str(path))
        return other == root or other.startswith(root + os.sep)

    def relative(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.root)).replace(os.sep, "/") or "."
        except ValueError:
            return str(path)


@dataclass
class Context:
    """What a tool needs besides its arguments: the workspace, and the answer to "may I?"."""

    workspace: Workspace
    approve: Callable[[str, str], bool]
    max_result: int = MAX_RESULT_CHARS


def _clip(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[stopped at {limit:,} characters: {len(text) - limit:,} more were left out]"


def _text(args: dict, name: str, *, default: str | None = None) -> str:
    value = args.get(name, default)
    if not isinstance(value, str):
        raise ToolError(f"{name} must be a string.")
    return value


def _number(args: dict, name: str, default: int, *, low: int, high: int) -> int:
    value = args.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError(f"{name} must be a number.")
    return max(low, min(high, int(value)))


def _read_text(path: Path) -> str:
    if not path.exists():
        raise ToolError(f"{path.name} does not exist.")
    if path.is_dir():
        raise ToolError(f"{path.name} is a folder, not a file.")
    try:
        size = path.stat().st_size
    except OSError as e:
        raise ToolError(f"{path.name} cannot be read ({e}).") from None
    if size > MAX_READ_BYTES:
        raise ToolError(f"{path.name} is {size:,} bytes, more than the {MAX_READ_BYTES:,}-byte read limit; "
                        "read it in pieces with start_line and max_lines.")
    try:
        with path.open("rb") as handle:
            head = handle.read(4096)
            if b"\x00" in head:
                raise ToolError(f"{path.name} looks like a binary file, so it is not read as text.")
            rest = handle.read()
    except OSError as e:
        raise ToolError(f"{path.name} cannot be read ({e}).") from None
    return (head + rest).decode("utf-8", "replace")


def list_files(ws: Workspace, args: dict, ctx: Context) -> str:
    path = ws.resolve(_text(args, "path", default="."))
    if not path.exists():
        raise ToolError(f"{ws.relative(path)} does not exist.")
    if path.is_file():
        return f"{ws.relative(path)} is a file ({path.stat().st_size:,} bytes); read it with read_file."
    try:
        entries = sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
    except OSError as e:
        raise ToolError(f"{ws.relative(path)} cannot be listed ({e}).") from None
    lines = [f"{ws.relative(path)}: {len(entries)} entr{'y' if len(entries) == 1 else 'ies'}"]
    for entry in entries[:MAX_ENTRIES]:
        try:
            is_dir = entry.is_dir()
            size = "" if is_dir else f"{entry.stat().st_size:,} bytes"
        except OSError:
            is_dir, size = False, ""
        lines.append(f"  {entry.name}{'/' if is_dir else ''}{'  ' + size if size else ''}")
    if len(entries) > MAX_ENTRIES:
        lines.append(f"  ... {len(entries) - MAX_ENTRIES:,} more")
    return "\n".join(lines)


def read_file(ws: Workspace, args: dict, ctx: Context) -> str:
    path = ws.resolve(_text(args, "path"))
    text = _read_text(path)
    lines = text.splitlines()
    start = _number(args, "start_line", 1, low=1, high=10 ** 9)
    count = _number(args, "max_lines", 400, low=1, high=4000)
    chunk = lines[start - 1:start - 1 + count]
    if not chunk:
        raise ToolError(f"{ws.relative(path)} has {len(lines)} lines; start_line {start} is past the end.")
    width = len(str(start + len(chunk) - 1))
    body = "\n".join(f"{start + i:>{width}}  {line}" for i, line in enumerate(chunk))
    shown = f"lines {start}-{start + len(chunk) - 1} of {len(lines)}"
    return _clip(f"{ws.relative(path)} ({shown}):\n{body}", ctx.max_result)


def write_file(ws: Workspace, args: dict, ctx: Context) -> str:
    path = ws.resolve(_text(args, "path"))
    content = _text(args, "content")
    if len(content.encode("utf-8")) > MAX_WRITE_BYTES:
        raise ToolError(f"The content is more than the {MAX_WRITE_BYTES:,}-byte write limit; write the file in pieces.")
    if path.is_dir():
        raise ToolError(f"{ws.relative(path)} is a folder.")
    existed = path.exists()
    if not ctx.approve("write", f"{ws.relative(path)} ({len(content.splitlines())} lines"
                                f"{', replacing the file' if existed else ', new file'})"):
        raise ToolError("The user did not allow this write. Say what you wanted to change and ask how to continue.")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="")
    except OSError as e:
        raise ToolError(f"{ws.relative(path)} cannot be written ({e}).") from None
    return f"Wrote {ws.relative(path)}: {len(content.splitlines())} lines, {len(content.encode('utf-8')):,} bytes" \
           f"{' (replaced)' if existed else ' (new)'}."


def edit_file(ws: Workspace, args: dict, ctx: Context) -> str:
    path = ws.resolve(_text(args, "path"))
    old = _text(args, "old_text")
    new = _text(args, "new_text")
    if not old:
        raise ToolError("old_text is empty; it must be the exact text to replace.")
    text = _read_text(path)
    found = text.count(old)
    if found == 0:
        raise ToolError(f"old_text does not appear in {ws.relative(path)}; read the file again and copy the exact text.")
    if found > 1:
        raise ToolError(f"old_text appears {found} times in {ws.relative(path)}; include more of the surrounding text so it is unique.")
    if len((text[:text.index(old)] + new + text[text.index(old) + len(old):]).encode("utf-8")) > MAX_WRITE_BYTES:
        raise ToolError(f"The result would be more than the {MAX_WRITE_BYTES:,}-byte write limit.")
    if not ctx.approve("edit", f"{ws.relative(path)} (replace {len(old.splitlines())} line(s) with {len(new.splitlines())})"):
        raise ToolError("The user did not allow this edit. Say what you wanted to change and ask how to continue.")
    updated = text[:text.index(old)] + new + text[text.index(old) + len(old):]
    try:
        path.write_text(updated, encoding="utf-8", newline="")
    except OSError as e:
        raise ToolError(f"{ws.relative(path)} cannot be written ({e}).") from None
    line = text[:text.index(old)].count("\n") + 1
    return f"Edited {ws.relative(path)}: one replacement at line {line}, now {len(updated.splitlines())} lines."


def search_files(ws: Workspace, args: dict, ctx: Context) -> str:
    pattern = _text(args, "pattern")
    if not pattern:
        raise ToolError("pattern is empty; give a regular expression to find.")
    try:
        expression = re.compile(pattern)
    except re.error as e:
        raise ToolError(f"pattern is not a valid regular expression ({e}).") from None
    path = ws.resolve(_text(args, "path", default="."))
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = []
        for folder, dirs, names in os.walk(path):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            files.extend(Path(folder) / name for name in sorted(names))
    else:
        raise ToolError(f"{ws.relative(path)} does not exist.")
    wanted = _text(args, "glob", default="") or ""
    limit = _number(args, "max_results", 50, low=1, high=MAX_MATCHES)
    hits, scanned, size = [], 0, 0
    for file in files:
        if wanted and not fnmatch.fnmatch(file.name, wanted):
            continue
        scanned += 1
        if scanned > MAX_SCAN_FILES or size > MAX_SCAN_BYTES:
            hits.append(f"[stopped after {scanned - 1:,} files and {size:,} bytes: narrow the path or use glob]")
            break
        try:
            if file.stat().st_size > MAX_READ_BYTES:
                continue
            with file.open("rb") as handle:
                raw = handle.read()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        size += len(raw)
        for number, line in enumerate(raw.decode("utf-8", "replace").splitlines(), 1):
            if expression.search(line):
                hits.append(f"{ws.relative(file)}:{number}: {line.strip()[:300]}")
                if len(hits) >= limit:
                    break
        if len(hits) >= limit:
            break
    if not hits:
        return f"No match for {pattern!r} in {ws.relative(path)} ({scanned} files searched)."
    head = f"{len(hits)} match{'es' if len(hits) != 1 else ''} for {pattern!r} in {ws.relative(path)}:"
    return _clip("\n".join([head, *hits]), ctx.max_result)


def run_command(ws: Workspace, args: dict, ctx: Context) -> str:
    command = _text(args, "command").strip()
    if not command:
        raise ToolError("command is empty.")
    if len(command) > MAX_COMMAND_CHARS:
        raise ToolError(f"The command is longer than {MAX_COMMAND_CHARS:,} characters.")
    seconds = _number(args, "timeout_seconds", 120, low=1, high=MAX_COMMAND_SECONDS)
    if not ctx.approve("command", command):
        raise ToolError("The user did not allow this command. Say what you wanted to run and why, and ask how to continue.")
    env = {name: value for name, value in os.environ.items() if not name.upper().startswith("STRATA_")}
    quiet_crash_env(env)                                     # a command that starts an engine must not start a debugger on the user's machine
    started = time.monotonic()
    try:
        done = subprocess.run(command, shell=True, cwd=str(ws.root), capture_output=True, timeout=seconds, env=env)
    except subprocess.TimeoutExpired as e:
        output = _command_text(e.stdout)
        return _clip(f"The command did not finish within {seconds} seconds and was stopped."
                     + (f"\n--- output so far ---\n{output}" if output else ""), ctx.max_result)
    except OSError as e:
        raise ToolError(f"The command could not be started ({e}).") from None
    took = time.monotonic() - started
    parts = [f"exit code: {done.returncode} ({took:.1f} s)"]
    out, err = _command_text(done.stdout), _command_text(done.stderr)
    if out:
        parts += ["--- output ---", out]
    if err:
        parts += ["--- errors ---", err]
    if not out and not err:
        parts.append("(no output)")
    return _clip("\n".join(parts), ctx.max_result)


def _command_text(raw: bytes | str | None) -> str:
    if raw is None:
        return ""
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    return text.strip()


@dataclass(frozen=True)
class Tool:
    name: str
    summary: str            # one line, for the model's instructions and for --list-tools
    parameters: dict
    run: Callable[[Workspace, dict, Context], str]
    changes: bool = False   # asks for approval (unless --approval auto)

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.summary, "parameters": self.parameters}}


TOOLS: tuple[Tool, ...] = (
    Tool("list_files", "List the entries of a folder inside the workspace.",
         {"type": "object", "properties": {"path": {"type": "string", "description": "folder, relative to the workspace (default '.')"}}},
         list_files),
    Tool("read_file", "Read a text file with line numbers. Read it before you change it.",
         {"type": "object", "required": ["path"],
          "properties": {"path": {"type": "string", "description": "file, relative to the workspace"},
                         "start_line": {"type": "integer", "description": "first line, counted from 1 (default 1)"},
                         "max_lines": {"type": "integer", "description": "how many lines to read (default 400)"}}},
         read_file),
    Tool("search_files", "Find a regular expression in the files of a folder, one match per line.",
         {"type": "object", "required": ["pattern"],
          "properties": {"pattern": {"type": "string", "description": "a Python regular expression"},
                         "path": {"type": "string", "description": "folder or file to search (default '.')"},
                         "glob": {"type": "string", "description": "only files whose name matches, for example *.py"},
                         "max_results": {"type": "integer", "description": "stop after this many matches (default 50)"}}},
         search_files),
    Tool("write_file", "Write a whole text file, creating it or replacing what it holds.",
         {"type": "object", "required": ["path", "content"],
          "properties": {"path": {"type": "string", "description": "file, relative to the workspace"},
                         "content": {"type": "string", "description": "the whole new content"}}},
         write_file, changes=True),
    Tool("edit_file", "Replace one exact piece of text in a file. old_text must appear exactly once.",
         {"type": "object", "required": ["path", "old_text", "new_text"],
          "properties": {"path": {"type": "string", "description": "file, relative to the workspace"},
                         "old_text": {"type": "string", "description": "the exact text to replace, copied from read_file"},
                         "new_text": {"type": "string", "description": "the text to put in its place"}}},
         edit_file, changes=True),
    Tool("run_command", "Run a shell command in the workspace and read its output.",
         {"type": "object", "required": ["command"],
          "properties": {"command": {"type": "string", "description": "the command line, run by the shell of this computer"},
                         "timeout_seconds": {"type": "integer", "description": "stop it after this many seconds (default 120, at most 600)"}}},
         run_command, changes=True),
)

BY_NAME = {tool.name: tool for tool in TOOLS}


def schemas() -> list[dict]:
    return [tool.schema() for tool in TOOLS]


def run(name: str, args: dict, ctx: Context) -> tuple[bool, str]:
    """(worked, the text the model reads). A tool that cannot run says why, so the model can take another way."""
    tool = BY_NAME.get(name)
    if tool is None:
        return False, f"There is no tool called {name!r}. The tools are: {', '.join(sorted(BY_NAME))}."
    try:
        return True, tool.run(ctx.workspace, args, ctx)
    except ToolError as e:
        return False, str(e)
    except Exception as e:                                   # noqa: BLE001 - a tool's own bug is the model's next sentence, never a crash
        return False, f"The tool {name} failed ({type(e).__name__}: {e})."
