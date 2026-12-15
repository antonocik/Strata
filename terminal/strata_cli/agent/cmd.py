"""`strata agent`: a task run on the model Strata serves, with tools that touch one folder.

This is the command the rest of the package exists for. It resolves which server to talk to (a saved connection, a running `strata launch`,
or `--url`), builds the conversation and the tools, streams the answer, asks before a change when the approval rule says so, and keeps the
transcript in a session file.

`--plan` prints the same setup without sending anything. Without a task on the command line, a task is read from stdin (a pipe), or, at a
terminal, the command stays open for more tasks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
from pathlib import Path
from typing import Any

from strata_cli import connections
from strata_cli.agent import loop, protocol, session
from strata_cli.agent import tools as T

DEFAULT_URL = "http://127.0.0.1:8095"
DEFAULT_CONTEXT = 32768
DEFAULT_STEPS = 40
MAX_STEPS = 500

EXAMPLES = """\
examples:
  strata agent "the tests in tests/test_app.py fail: find out why and fix it"
  strata agent --workspace ~/code/site "add a link to the changelog in the footer"
  strata agent --approval read-only "explain what this project does"
  strata agent --yes --max-steps 60 "bump the version to 0.3.0 everywhere"
  strata agent --plan "..."                  show the server, workspace, tools and rules, and send nothing
  strata agent --list-tools | --list-sessions
  strata agent --resume                      continue the newest session
"""


def add_parser(sp: argparse._SubParsersAction) -> None:
    p = sp.add_parser("agent", help="run a task on a served model with tools (read, edit, search, run commands)",
                      description="Run one task on the model Strata serves, with tools limited to one folder. "
                                  "Nothing is downloaded and no server is started.",
                      epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt", nargs="*", help="the task, in your own words; without it, stdin or an interactive session")
    p.add_argument("--workspace", metavar="DIR", help="the folder the agent may read and change (default: the current folder)")
    p.add_argument("--url", metavar="URL", help="the server root, for example http://127.0.0.1:8095")
    p.add_argument("--connection", metavar="NAME", help="use the address and key reference of a saved connection (strata connection list)")
    p.add_argument("--model", metavar="NAME", help="the model id to ask for (default: the one the server lists)")
    p.add_argument("--key-env", metavar="NAME", help="the environment variable that holds the API key")
    p.add_argument("--approval", choices=("ask", "auto", "read-only"), default=None,
                   help="ask: writing and commands need a yes (default); auto: everything is allowed; read-only: only reading, listing and searching")
    p.add_argument("--yes", action="store_true", help="same as --approval auto")
    p.add_argument("--max-steps", type=int, default=DEFAULT_STEPS, metavar="N",
                   help=f"stop after this many requests and ask for a summary (default {DEFAULT_STEPS}, at most {MAX_STEPS})")
    p.add_argument("--max-tokens", type=int, metavar="N", help="the longest answer of one step (default: an eighth of the window, up to 4096)")
    p.add_argument("--context", type=int, metavar="N", help=f"the model's context window, for the budget (default {DEFAULT_CONTEXT})")
    p.add_argument("--timeout", type=float, default=600.0, metavar="SECONDS", help="how long one step may take (default 600)")
    p.add_argument("--session", metavar="NAME", help="the session to use: an existing one is continued, a new name is created")
    p.add_argument("--resume", nargs="?", const="", metavar="NAME", help="continue a session: the newest, or the one named")
    p.add_argument("--list-sessions", action="store_true", help="list the saved sessions and stop")
    p.add_argument("--list-tools", action="store_true", help="list the tools the agent may call and stop")
    p.add_argument("--plan", action="store_true", help="show the server, workspace, tools and rules; send nothing")
    p.add_argument("--output", choices=("human", "json", "jsonl"), default="human",
                   help="human words, one JSON object at the end, or one JSON event per line")
    p.add_argument("--json", action="store_true", help="alias for --output json")
    p.add_argument("--quiet", action="store_true", help="suppress the progress lines (the answer is still printed)")


def run(a: argparse.Namespace) -> int:
    machine = a.output in ("json", "jsonl") or a.json
    output = "json" if a.json else a.output
    try:
        if a.list_tools:
            return _list_tools(machine)
        if a.list_sessions:
            return _list_sessions(machine)
        setup = _setup(a, output)
        if a.plan:
            return _plan(setup, machine)
        reporter = _Reporter(output, a.quiet)
        return _run_tasks(a, setup, reporter)
    except protocol.ServerError as e:
        return _fail(str(e), e.exit_code, output)
    except (connections.ConnectionError, session.SessionError) as e:
        return _fail(str(e), getattr(e, "exit_code", 2), output)
    except KeyboardInterrupt:
        return _fail("interrupted; the session keeps what was done so far", 130, output)
    except ValueError as e:
        return _fail(str(e), getattr(e, "exit_code", 2), output)
    except BrokenPipeError:
        return 0
    except OSError as e:
        return _fail(f"a file operation failed ({e})", 6, output)


# -- what the command needs before a task ---------------------------------------------------------------------------------

def _workspace_folder(raw: str | None) -> Path:
    folder = Path(raw).expanduser() if raw else Path.cwd()
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder")
    return folder.resolve()


def _checked_url(value: str) -> str:
    parts = urllib.parse.urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{value} is not an http(s) server address")
    if "@" in parts.netloc:
        raise ValueError("put the API key in an environment variable (--key-env), not in the address")
    return value.rstrip("/")


def _setup(a: argparse.Namespace, output: str) -> dict:
    """The server, the key, the model and the workspace, resolved the same way `strata connect` resolves them."""
    info: dict[str, Any] = {}
    if not a.url:
        try:
            from strata_cli.launch.cmd import launch_info
            info = launch_info() or {}
        except Exception:                                    # noqa: BLE001 - no saved launch is not an error here
            info = {}
    url = a.url or info.get("url") or os.environ.get("STRATA_URL") or DEFAULT_URL
    credential = a.key_env or ""
    if a.connection:
        saved, _revision = connections.load(a.connection)
        url = a.url or (saved["url"] + saved["prefix"])
        credential = credential or saved["credential_env"]
    url = _checked_url(url)
    key = (os.environ.get(credential) if credential else "") or info.get("key") or os.environ.get("STRATA_API_KEY") or ""
    context = a.context or info.get("context") or DEFAULT_CONTEXT
    if context < 2048:
        raise ValueError("--context must be at least 2048 tokens")
    approval = "auto" if a.yes else (a.approval or "ask")
    model = a.model or info.get("model") or ""
    if not model and not a.plan:
        model = protocol.served_model(url, key) or "strata"
    steps = max(1, min(MAX_STEPS, a.max_steps))
    max_tokens = a.max_tokens or min(4096, max(256, context // 8))
    if max_tokens >= context:
        raise ValueError("--max-tokens must be smaller than --context")
    workspace = _workspace_folder(a.workspace)
    return {"url": url, "key": key, "model": model or "(the model the server lists)", "context": context,
            "approval": approval, "max_steps": steps, "max_tokens": max_tokens, "timeout": a.timeout,
            "workspace": workspace, "output": output, "session": a.session, "resume": a.resume}


def _settings(setup: dict, emit, approve) -> loop.Settings:
    return loop.Settings(url=setup["url"], key=setup["key"], model=setup["model"],
                         workspace=T.Workspace(setup["workspace"]), approval=setup["approval"],
                         max_steps=setup["max_steps"], max_tokens=setup["max_tokens"], context=setup["context"],
                         timeout=setup["timeout"], emit=emit, approve=approve)


# -- the commands that stop before a task ---------------------------------------------------------------------------------

def _list_tools(machine: bool) -> int:
    if machine:
        print(json.dumps({"schema_version": 1, "ok": True,
                          "tools": [{"name": t.name, "summary": t.summary, "changes": t.changes} for t in T.TOOLS]}))
        return 0
    width = max(len(t.name) for t in T.TOOLS)
    print(f"{'Tool':<{width}}  Changes  What it does")
    for tool in T.TOOLS:
        print(f"{tool.name:<{width}}  {'yes' if tool.changes else 'no':<7}  {tool.summary}")
    return 0


def _list_sessions(machine: bool) -> int:
    rows = session.listing()
    if machine:
        print(json.dumps({"schema_version": 1, "ok": True, "sessions": rows, "folder": str(session.directory())}))
        return 0
    if not rows:
        print(f"No sessions yet. They are kept in {session.directory()}.")
        return 0
    for row in rows:
        print(f"{row['id']}  {row['created']}  {row['workspace']}  ({row['bytes']:,} bytes)")
    print(f"\nContinue one: strata agent --resume ID      Folder: {session.directory()}")
    return 0


def _plan(setup: dict, machine: bool) -> int:
    from strata_cli.agent.prompt import system_prompt
    prompt = system_prompt(T.Workspace(setup["workspace"]), setup["approval"])
    if machine:
        print(json.dumps({"schema_version": 1, "ok": True, "plan": {
            "url": setup["url"], "model": setup["model"], "workspace": str(setup["workspace"]),
            "approval": setup["approval"], "max_steps": setup["max_steps"], "max_tokens": setup["max_tokens"],
            "context": setup["context"], "timeout": setup["timeout"],
            "tools": [t.name for t in T.TOOLS]}, "system_prompt": prompt}))
        return 0
    print(f"Workspace: {setup['workspace']}")
    print(f"Server:    {setup['url']}")
    print(f"Model:     {setup['model']}")
    print(f"Approval:  {setup['approval']}")
    print(f"Limits:    {setup['max_steps']} steps, {setup['max_tokens']} answer tokens, a {setup['context']:,}-token window")
    print(f"Tools:     {', '.join(t.name for t in T.TOOLS)}")
    print("\nThe model is told:\n")
    print(prompt)
    print("\nNothing was sent. Remove --plan to run a task.")
    return 0


# -- the run --------------------------------------------------------------------------------------------------------------

def _tasks_from(a: argparse.Namespace) -> list[str]:
    """The task words, or stdin when the command is piped; [] means "ask at the terminal"."""
    words = [w for w in a.prompt if w.strip()]
    if words:
        return [" ".join(words)]
    if not sys.stdin.isatty():
        try:
            piped = sys.stdin.read().strip()
        except (OSError, ValueError, UnicodeError):
            piped = ""
        if not piped:
            raise ValueError("no task: write one after the command, or pipe it in")
        return [piped]
    return []


def _open_session(setup: dict) -> tuple[session.Session, list[dict]]:
    if setup["resume"] is not None:
        saved = session.load(setup["resume"]) if setup["resume"] else session.latest()
        if saved is None:
            raise session.SessionError("there is no session to continue yet; run a task first", 5)
        return saved, saved.messages()
    if setup["session"]:
        try:
            saved = session.load(setup["session"])
            return saved, saved.messages()
        except session.SessionError:
            return session.create(str(setup["workspace"]), setup["model"], ident=setup["session"]), []
    return session.create(str(setup["workspace"]), setup["model"]), []


def _run_tasks(a: argparse.Namespace, setup: dict, reporter: "_Reporter") -> int:
    tasks = _tasks_from(a)
    if not tasks and setup["output"] != "human":
        raise ValueError("an interactive session writes words; give the task on the command line for --output json or jsonl")
    saved, messages = _open_session(setup)
    if setup["resume"] is not None and not a.workspace and saved.workspace:
        setup["workspace"] = _workspace_folder(saved.workspace)      # a continued session keeps working where it started
    setup["session_id"] = saved.id
    reporter.session = saved.id
    _with_system_prompt(messages, setup)

    def emit(event: dict) -> None:
        reporter.event(event)
        message = event.get("message")
        if event.get("type") == "message" and isinstance(message, dict) and message.get("role") != "system":
            _save(saved, event)

    settings = _settings(setup, emit, reporter.confirm)
    agent = loop.Agent(settings, messages)
    reporter.header(setup)

    if not tasks:
        return _interactive(setup, agent, saved, reporter)

    outcome = _one_task(agent, tasks[0], saved, reporter)
    return _finish(outcome, setup, reporter)


def _with_system_prompt(messages: list[dict], setup: dict) -> None:
    """A continued session stores no system message (its workspace may have moved), so the instructions are made fresh for this run."""
    from strata_cli.agent.prompt import system_prompt
    prompt = system_prompt(T.Workspace(setup["workspace"]), setup["approval"])
    if messages and messages[0].get("role") == "system":
        messages[0] = {"role": "system", "content": prompt}
    else:
        messages.insert(0, {"role": "system", "content": prompt})


def _one_task(agent: loop.Agent, task: str, saved: session.Session, reporter: "_Reporter") -> loop.Outcome:
    _save(saved, {"type": "task", "text": task})
    try:
        outcome = agent.run(task)
    except KeyboardInterrupt:
        reporter.event({"type": "notice", "text": "interrupted; the session keeps what was done so far"})
        _save(saved, {"type": "outcome", "status": "interrupted"})
        raise
    _save(saved, {"type": "outcome", "status": outcome.status, "steps": outcome.steps})
    return outcome


def _interactive(setup: dict, agent: loop.Agent, saved: session.Session, reporter: "_Reporter") -> int:
    last = 0
    while True:
        try:
            line = input("> ")
        except EOFError:
            print()
            return last
        except KeyboardInterrupt:
            print()
            continue
        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            if _slash(line, setup, agent, saved, reporter):
                return last
            continue
        try:
            outcome = _one_task(agent, line, saved, reporter)
            last = _finish(outcome, setup, reporter, final=False)
        except KeyboardInterrupt:
            reporter.event({"type": "notice", "text": "interrupted"})
            last = 130
        except protocol.ServerError as e:
            reporter.event({"type": "notice", "text": str(e)})
            last = e.exit_code


def _slash(line: str, setup: dict, agent: loop.Agent, saved: session.Session, reporter: "_Reporter") -> bool:
    """One `/` command. True means leave."""
    word = line.split()[0].lower()
    if word in ("/exit", "/quit"):
        return True
    if word == "/help":
        reporter.event({"type": "notice", "text": "/exit  leave   /tools  the tools   /session  this session   "
                                                         "/auto /ask /read-only  the approval rule   /new  forget the conversation"})
        return False
    if word == "/tools":
        for tool in T.TOOLS:
            reporter.event({"type": "notice", "text": f"{tool.name}{' (asks)' if tool.changes else ''}: {tool.summary}"})
        return False
    if word == "/session":
        reporter.event({"type": "notice", "text": f"session {saved.id}: {saved.path}"})
        return False
    if word == "/new":
        agent.messages = [{"role": "system", "content": agent.messages[0]["content"]}]
        reporter.event({"type": "notice", "text": "the conversation starts again; the session file keeps what was written"})
        return False
    if word in ("/auto", "/ask", "/read-only"):
        setup["approval"] = word[1:]
        agent.auto = setup["approval"] == "auto"
        agent.read_only = setup["approval"] == "read-only"
        reporter.event({"type": "notice", "text": f"approval is now {setup['approval']}"})
        return False
    reporter.event({"type": "notice", "text": f"there is no {word} command; /help lists them"})
    return False


def _finish(outcome: loop.Outcome, setup: dict, reporter: "_Reporter", *, final: bool = True) -> int:
    code = 0 if outcome.status == "done" else 1
    reporter.done(outcome, setup, final=final)
    return code


def _save(saved: session.Session, event: dict) -> None:
    if getattr(saved, "failed", False):
        return
    try:
        saved.append(event)
    except session.SessionError as e:
        saved.failed = True                                  # one warning, not one per message
        print(f"strata: {e}; this run is not being saved", file=sys.stderr)


def _fail(message: str, code: int, output: str) -> int:
    if output in ("json", "jsonl"):
        print(json.dumps({"schema_version": 1, "ok": False, "error": {"code": code, "message": message}}, ensure_ascii=False))
    else:
        print(f"strata: {message}", file=sys.stderr)
    return code


class _Reporter:
    """The events of a run, as words a person reads or as one JSON object per line."""

    def __init__(self, output: str, quiet: bool, out=None, err=None):
        self.output = output
        self.quiet = quiet
        self.out = out or sys.stdout
        self.err = err or sys.stderr
        self.session = ""
        self.inline = False
        self.thinking = False

    def event(self, event: dict) -> None:
        if self.output == "jsonl":
            print(json.dumps(event, ensure_ascii=False), file=self.out, flush=True)
            return
        kind = event.get("type")
        if kind == "text":
            if self.output != "human":
                return                                    # the JSON output carries the answer at the end
            self.inline = True
            self.out.write(event.get("text") or "")
            self.out.flush()
        elif kind == "reasoning":
            if not self.thinking and not self.quiet:
                self.thinking = True
                self._err("(thinking)")
        elif kind == "step":
            self.thinking = False
            self._line()
            self._err(f"step {event['step']} of {event['max']}")
        elif kind == "tool":
            self.thinking = False
            self._line()
            self._err(f"  {event['name']} {json.dumps(event.get('arguments') or {}, ensure_ascii=False)[:200]}")
        elif kind == "result":
            first = (event.get("text") or "").strip().splitlines()
            head = first[0][:120] if first else ""
            self._err(f"  {'ok' if event.get('ok') else 'failed'}, {event.get('chars', 0):,} characters"
                      + (f": {head}" if head else ""))
        elif kind == "notice":
            self._line()
            self._err(f"  {event.get('text')}")

    def header(self, setup: dict) -> None:
        if self.quiet or self.output != "human":
            return
        print(f"Strata agent: {setup['workspace']}", file=self.err)
        print(f"model {setup['model']} at {setup['url']}, approval {setup['approval']}, session {setup.get('session_id', '')}",
              file=self.err)
        print("Type a task. /help lists the commands, /exit leaves.", file=self.err)

    def done(self, outcome: loop.Outcome, setup: dict, *, final: bool = True) -> None:
        if self.output == "jsonl":
            print(json.dumps({"type": "done", "status": outcome.status, "steps": outcome.steps,
                              "tool_calls": outcome.calls, "usage": outcome.usage,
                              "session": self.session, "workspace": str(setup["workspace"])}, ensure_ascii=False),
                  file=self.out, flush=True)
            return
        if self.output == "json":
            print(json.dumps({"schema_version": 1, "ok": outcome.status == "done", "status": outcome.status,
                              "text": outcome.text, "steps": outcome.steps, "tool_calls": outcome.calls,
                              "usage": outcome.usage, "session": self.session, "model": setup["model"],
                              "workspace": str(setup["workspace"]), "url": setup["url"]}, ensure_ascii=False))
            return
        self._line()
        if not outcome.text.strip():
            print("(the model gave no answer)", file=self.err)
        if outcome.status != "done":
            print(f"stopped after {outcome.steps} steps without finishing", file=self.err)
        if final and not self.quiet:
            print(f"session {self.session}: strata agent --resume {self.session}", file=self.err)

    def confirm(self, kind: str, what: str) -> Any:
        """The person's answer for one change: True, False, or "always" for the rest of the run."""
        if not sys.stdin.isatty():
            return False
        print(f"\nAllow this {kind}?", file=self.err)
        print(f"  {what}", file=self.err)
        print("[y] yes  [n] no  [a] always for this run: ", file=self.err, end="", flush=True)
        answer = sys.stdin.readline().strip().lower()
        if answer in ("a", "always"):
            return "always"
        return answer in ("y", "yes")

    def _err(self, text: str) -> None:
        if not self.quiet:
            print(text, file=self.err, flush=True)

    def _line(self) -> None:
        if self.inline:
            print(file=self.out, flush=True)
            self.inline = False
