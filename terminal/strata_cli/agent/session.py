"""The transcript of a run on disk, so `--resume` continues a task instead of starting it again.

A session is one JSON Lines file: a header line (schema, id, when it started, the workspace and the model) and then one line per event -
the messages exactly as they were sent, the task, and how the run ended. `--resume` reads the messages back and continues the conversation;
nothing else is stored, and the API key never is.

The folder is owner-only: `${XDG_STATE_HOME:-~/.local/state}/strata/agent/sessions` on Linux and macOS,
`%LOCALAPPDATA%\\Strata\\agent\\sessions` on Windows, or `STRATA_AGENT_DIR` when it names an absolute folder.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

try:
    from strata_control.private_files import private_mkdir
except ImportError:                                     # a thin bundle ships without strata_control
    def private_mkdir(path, *, parents=False, exist_ok=True):
        path.mkdir(mode=0o700, parents=parents, exist_ok=exist_ok)
        return path


NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
SCHEMA = 1


class SessionError(ValueError):
    def __init__(self, message: str, exit_code: int = 2):
        super().__init__(message)
        self.exit_code = exit_code


def directory(*, create: bool = False) -> Path:
    explicit = os.environ.get("STRATA_AGENT_DIR")
    if explicit:
        folder = Path(explicit).expanduser()
        if not folder.is_absolute():
            raise SessionError("STRATA_AGENT_DIR must be an absolute folder")
        folder = folder / "sessions"
    elif os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        folder = (Path(base) if base else Path.home() / "AppData" / "Local") / "Strata" / "agent" / "sessions"
    else:
        folder = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "strata" / "agent" / "sessions"
    if create:
        private_mkdir(folder, parents=True, exist_ok=True)
    return folder


def _name(value: str) -> str:
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise SessionError("a session name uses lowercase a-z, 0-9, '.', '_' or '-' and starts with a letter or digit")
    return value


def _line(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


@dataclass
class Session:
    id: str
    path: Path
    header: dict

    @property
    def workspace(self) -> str:
        value = self.header.get("workspace")
        return value if isinstance(value, str) else ""

    def append(self, event: dict) -> None:
        """Add one line. A session that cannot be written is reported by the caller and never stops the task."""
        try:
            with self.path.open("ab") as handle:
                handle.write(_line(event))
        except OSError as e:
            raise SessionError(f"the session {self.id} cannot be written ({e})", 5) from None

    def events(self) -> list[dict]:
        out: list[dict] = []
        try:
            raw = self.path.read_bytes()
        except OSError as e:
            raise SessionError(f"the session {self.id} cannot be read ({e})", 5) from None
        for line in raw.decode("utf-8", "replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except ValueError:
                continue                              # a line cut by a crash keeps the rest usable
            if isinstance(value, dict):
                out.append(value)
        return out

    def messages(self) -> list[dict]:
        return [event["message"] for event in self.events()
                if event.get("type") == "message" and isinstance(event.get("message"), dict)]


def create(workspace: str, model: str, *, ident: str | None = None) -> Session:
    folder = directory(create=True)
    if ident is not None:
        _name(ident)
        path = folder / f"{ident}.jsonl"
        if path.exists():
            raise SessionError(f"the session {ident} already exists", 5)
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        ident, path = stamp, folder / f"{stamp}.jsonl"
        for n in range(2, 100):
            if not path.exists():
                break
            ident, path = f"{stamp}-{n}", folder / f"{stamp}-{n}.jsonl"
    header = {"schema_version": SCHEMA, "type": "header", "id": ident, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "workspace": workspace, "model": model}
    try:
        path.write_bytes(_line(header))
        os.chmod(path, 0o600)
    except OSError as e:
        raise SessionError(f"a session cannot be started in {folder} ({e})", 5) from None
    return Session(ident, path, header)


def load(name: str) -> Session:
    ident = _name(name)
    path = directory() / f"{ident}.jsonl"
    if not path.is_file():
        raise SessionError(f"there is no session called {ident}; strata agent --list-sessions shows the ones there are", 5)
    header = _header(path)
    if header is None:
        raise SessionError(f"the session {ident} has no readable header", 5)
    return Session(ident, path, header)


def _header(path: Path) -> dict | None:
    try:
        with path.open("rb") as handle:
            first = handle.readline(65536)
    except OSError:
        return None
    try:
        value = json.loads(first.decode("utf-8", "replace"))
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("schema_version") != SCHEMA or not isinstance(value.get("id"), str):
        return None
    return value


def listing() -> list[dict]:
    """Every readable session, newest first: {id, created, workspace, model, path, bytes}."""
    folder = directory()
    rows: list[dict] = []
    try:
        files = sorted(folder.glob("*.jsonl"))
    except OSError:
        return rows
    for path in files:
        header = _header(path)
        if header is None:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        rows.append({"id": header["id"], "created": header.get("created") or "", "workspace": header.get("workspace") or "",
                     "model": header.get("model") or "", "path": str(path), "bytes": size})
    rows.sort(key=lambda row: row["created"], reverse=True)
    return rows


def latest() -> Session | None:
    rows = listing()
    return load(rows[0]["id"]) if rows else None
