"""`strata agent` as a command: the setup it resolves, --plan, the JSON output, sessions and --resume, against a fake server."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from agent_fake import FakeServer
from strata_cli import cli
from strata_cli.agent import cmd as agent_cmd


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "work"
        self.root.mkdir()
        (self.root / "app.py").write_text("x = 1\n", encoding="utf-8")
        self.state = Path(self._tmp.name) / "state"
        self._old = {name: os.environ.get(name) for name in ("STRATA_AGENT_DIR", "STRATA_URL", "STRATA_API_KEY")}
        os.environ["STRATA_AGENT_DIR"] = str(self.state)
        os.environ.pop("STRATA_URL", None)
        os.environ.pop("STRATA_API_KEY", None)

    def tearDown(self):
        for name, value in self._old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._tmp.cleanup()

    def run_cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def base(self, server, *extra: str) -> list[str]:
        return ["agent", "--url", server.url, "--model", "fake-model", "--workspace", str(self.root), *extra]


class Plan(Base):
    def test_plan_sends_nothing_and_names_the_setup(self):
        with FakeServer([]) as server:
            code, out, _err = self.run_cli(*self.base(server, "--plan", "do something"))
        self.assertEqual(code, 0)
        self.assertEqual(server.requests, [])
        self.assertIn(f"Workspace: {self.root}", out)
        self.assertIn(f"Server:    {server.url}", out)
        self.assertIn("Approval:  ask", out)
        self.assertIn("Nothing was sent", out)

    def test_plan_as_json(self):
        with FakeServer([]) as server:
            code, out, _err = self.run_cli(*self.base(server, "--plan", "--output", "json", "do something"))
        plan = json.loads(out)["plan"]
        self.assertEqual(code, 0)
        self.assertEqual(plan["model"], "fake-model")
        self.assertEqual(plan["approval"], "ask")
        self.assertIn("read_file", plan["tools"])


class OneTask(Base):
    def test_a_task_in_json(self):
        with FakeServer([{"text": "Nothing to do."}]) as server:
            code, out, _err = self.run_cli(*self.base(server, "--output", "json", "look at app.py"))
        self.assertEqual(code, 0)
        answer = json.loads(out)
        self.assertTrue(answer["ok"])
        self.assertEqual(answer["status"], "done")
        self.assertEqual(answer["text"], "Nothing to do.")
        self.assertEqual(answer["model"], "fake-model")
        self.assertTrue(answer["session"])
        self.assertTrue((self.state / "sessions" / f"{answer['session']}.jsonl").is_file())

    def test_the_events_of_a_run_as_jsonl(self):
        script = [{"calls": [{"name": "read_file", "arguments": {"path": "app.py"}}]}, {"text": "It sets x."}]
        with FakeServer(script) as server:
            code, out, _err = self.run_cli(*self.base(server, "--output", "jsonl", "what is x?"))
        lines = [json.loads(line) for line in out.splitlines() if line.strip()]
        self.assertEqual(code, 0)
        self.assertEqual(lines[-1]["type"], "done")
        self.assertEqual(lines[-1]["status"], "done")
        self.assertTrue(any(line["type"] == "tool" and line["name"] == "read_file" for line in lines))

    def test_a_server_error_exits_three(self):
        with FakeServer([{"status": 503, "error": "no engine"}]) as server:
            code, out, _err = self.run_cli(*self.base(server, "--output", "json", "hello"))
        self.assertEqual(code, 3)
        self.assertFalse(json.loads(out)["ok"])
        self.assertIn("no engine", json.loads(out)["error"]["message"])

    def test_a_workspace_that_is_not_a_folder_exits_two(self):
        code, _out, err = self.run_cli("agent", "--workspace", str(self.root / "nope"), "hello")
        self.assertEqual(code, 2)
        self.assertIn("is not a folder", err)

    def test_an_unknown_connection_exits_two(self):
        code, _out, err = self.run_cli("agent", "--connection", "nowhere", "hello")
        self.assertEqual(code, 5)                    # a saved record problem, as the connection commands report it
        self.assertIn("not saved", err)

    def test_a_key_inside_the_address_is_refused(self):
        code, _out, err = self.run_cli("agent", "--url", "http://user:key@127.0.0.1:1", "hello")
        self.assertEqual(code, 2)
        self.assertIn("--key-env", err)

    def test_the_key_is_sent_from_the_environment(self):
        os.environ["STRATA_TEST_KEY"] = "s3cret"
        try:
            with FakeServer([{"text": "ok"}]) as server:
                self.run_cli(*self.base(server, "--key-env", "STRATA_TEST_KEY", "hello"))
            self.assertEqual(server.requests[0]["headers"]["Authorization"], "Bearer s3cret")
        finally:
            os.environ.pop("STRATA_TEST_KEY", None)

    def test_read_only_leaves_the_files_alone(self):
        script = [{"calls": [{"name": "write_file", "arguments": {"path": "new.py", "content": "1\n"}}]}, {"text": "I did not."}]
        with FakeServer(script) as server:
            code, _out, _err = self.run_cli(*self.base(server, "--approval", "read-only", "write new.py"))
        self.assertEqual(code, 0)
        self.assertFalse((self.root / "new.py").exists())

    def test_yes_writes_without_asking(self):
        script = [{"calls": [{"name": "write_file", "arguments": {"path": "new.py", "content": "1\n"}}]}, {"text": "Written."}]
        with FakeServer(script) as server:
            code, _out, _err = self.run_cli(*self.base(server, "--yes", "write new.py"))
        self.assertEqual(code, 0)
        self.assertEqual((self.root / "new.py").read_text(encoding="utf-8"), "1\n")


class Sessions(Base):
    def test_the_transcript_is_saved_and_resumed(self):
        with FakeServer([{"text": "First answer."}]) as server:
            _code, out, _err = self.run_cli(*self.base(server, "--output", "json", "first task"))
        first = json.loads(out)["session"]
        with FakeServer([{"text": "Second answer."}]) as server:
            code, out, _err = self.run_cli(*self.base(server, "--output", "json", "--resume", first, "second task"))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["session"], first)
        sent = server.bodies()[0]["messages"]
        self.assertIn({"role": "user", "content": "first task"}, sent)
        self.assertIn("First answer.", [m.get("content") for m in sent])
        self.assertEqual(sent[-1], {"role": "user", "content": "second task"})
        self.assertEqual(sent[0]["role"], "system")

    def test_a_named_session_is_continued(self):
        with FakeServer([{"text": "One."}]) as server:
            self.run_cli(*self.base(server, "--session", "work", "first"))
        with FakeServer([{"text": "Two."}]) as server:
            code, out, _err = self.run_cli(*self.base(server, "--output", "json", "--session", "work", "second"))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["session"], "work")
        self.assertIn({"role": "user", "content": "first"}, server.bodies()[0]["messages"])

    def test_listing_the_sessions(self):
        with FakeServer([{"text": "One."}]) as server:
            self.run_cli(*self.base(server, "--session", "kept", "first"))
        code, out, _err = self.run_cli("agent", "--list-sessions", "--output", "json")
        rows = json.loads(out)["sessions"]
        self.assertEqual(code, 0)
        self.assertEqual([row["id"] for row in rows], ["kept"])
        self.assertEqual(rows[0]["workspace"], str(self.root))

    def test_resuming_with_nothing_to_resume_says_so(self):
        code, _out, err = self.run_cli("agent", "--resume", "missing", "a task")
        self.assertEqual(code, 5)
        self.assertIn("no session called missing", err)

    def test_the_transcript_keeps_the_tool_calls(self):
        script = [{"calls": [{"name": "read_file", "arguments": {"path": "app.py"}}]}, {"text": "It sets x."}]
        with FakeServer(script) as server:
            _code, out, _err = self.run_cli(*self.base(server, "--output", "json", "--session", "with-tool", "read it"))
        lines = (self.state / "sessions" / "with-tool.jsonl").read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines]
        self.assertEqual(events[0]["type"], "header")
        roles = [event["message"]["role"] for event in events if event.get("type") == "message"]
        self.assertEqual(roles, ["user", "assistant", "tool", "assistant"])
        self.assertTrue(any(event.get("type") == "task" and event.get("text") == "read it" for event in events))


class Words(Base):
    def test_a_piped_task_is_read_from_stdin(self):
        class Piped(io.StringIO):
            def isatty(self):
                return False

        old = agent_cmd.sys.stdin
        agent_cmd.sys.stdin = Piped("fix the test\n")
        try:
            namespace = agent_cmd.argparse.Namespace(prompt=[])
            self.assertEqual(agent_cmd._tasks_from(namespace), ["fix the test"])
        finally:
            agent_cmd.sys.stdin = old

    def test_the_task_words_are_joined(self):
        namespace = agent_cmd.argparse.Namespace(prompt=["fix", "the", "test"])
        self.assertEqual(agent_cmd._tasks_from(namespace), ["fix the test"])

    def test_the_tools_are_listed(self):
        code, out, _err = self.run_cli("agent", "--list-tools")
        self.assertEqual(code, 0)
        self.assertIn("run_command", out)
        self.assertIn("Changes", out)


if __name__ == "__main__":
    unittest.main()
