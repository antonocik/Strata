"""The agent loop against a real HTTP server that plays a scripted model: tool calls, approvals, the step limit, the context budget."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_fake import FakeServer
from strata_cli.agent import loop, protocol
from strata_cli.agent import tools as T


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "src").mkdir()
        (self.root / "src" / "app.py").write_text("def main():\n    return 1\n", encoding="utf-8")
        self.events: list[dict] = []
        self.asked: list[tuple[str, str]] = []
        self.answer: object = True

    def tearDown(self):
        self._tmp.cleanup()

    def _approve(self, kind, what):
        self.asked.append((kind, what))
        return self.answer

    def agent(self, server, **kw) -> loop.Agent:
        settings = loop.Settings(url=server.url, key="test-key", model="fake-model", workspace=T.Workspace(self.root),
                                 approval=kw.pop("approval", "auto"), emit=self.events.append,
                                 approve=self._approve, **{"max_steps": 8, "max_tokens": 512, "context": 32768, **kw})
        return loop.Agent(settings)


class OneAnswer(Base):
    def test_text_only_ends_the_run(self):
        with FakeServer([{"text": "All done.", "reasoning": "thinking"}]) as server:
            outcome = self.agent(server).run("say done")
        self.assertEqual(outcome.status, "done")
        self.assertEqual(outcome.text, "All done.")
        self.assertEqual(outcome.steps, 1)
        self.assertEqual(outcome.usage["total_tokens"], 15)
        body = server.bodies()[0]
        self.assertEqual(body["model"], "fake-model")
        self.assertIs(body["stream"], True)
        self.assertEqual(body["tool_choice"], "auto")
        self.assertEqual([tool["function"]["name"] for tool in body["tools"]], [tool.name for tool in T.TOOLS])
        self.assertEqual(server.requests[0]["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertEqual(body["messages"][-1], {"role": "user", "content": "say done"})

    def test_a_whole_completion_without_streaming_is_read_too(self):
        with FakeServer([{"no_stream": True, "text": "Whole answer."}]) as server:
            outcome = self.agent(server).run("hello")
        self.assertEqual(outcome.text, "Whole answer.")

    def test_a_server_error_is_reported(self):
        with FakeServer([{"status": 500, "error": "the engine stopped"}]) as server:
            with self.assertRaises(protocol.ServerError) as cm:
                self.agent(server).run("hello")
        self.assertEqual(cm.exception.exit_code, 3)
        self.assertIn("the engine stopped", str(cm.exception))

    def test_a_refused_key_says_so(self):
        with FakeServer([{"status": 401, "error": "bad key"}]) as server:
            with self.assertRaises(protocol.ServerError) as cm:
                self.agent(server).run("hello")
        self.assertIn("refused the API key", str(cm.exception))


class Tools(Base):
    def test_a_tool_call_runs_and_its_result_goes_back(self):
        script = [{"calls": [{"name": "read_file", "arguments": {"path": "src/app.py"}}]},
                  {"text": "The file returns 1."}]
        with FakeServer(script) as server:
            outcome = self.agent(server).run("what does app.py do?")
        self.assertEqual(outcome.status, "done")
        self.assertEqual(outcome.calls[0]["name"], "read_file")
        self.assertTrue(outcome.calls[0]["ok"])
        second = server.bodies()[1]["messages"]
        assistant = next(m for m in second if m["role"] == "assistant")
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_1")
        self.assertEqual(assistant["tool_calls"][0]["type"], "function")
        result = next(m for m in second if m["role"] == "tool")
        self.assertEqual(result["tool_call_id"], "call_1")
        self.assertIn("def main", result["content"])

    def test_arguments_that_are_not_json_are_reported_not_run(self):
        script = [{"calls": [{"name": "read_file", "raw": "{not json"}]}, {"text": "Sorry."}]
        with FakeServer(script) as server:
            outcome = self.agent(server).run("read it")
        self.assertFalse(outcome.calls[0]["ok"])
        result = next(m for m in server.bodies()[1]["messages"] if m["role"] == "tool")
        self.assertIn("not valid JSON", result["content"])

    def test_an_unknown_tool_names_the_ones_there_are(self):
        script = [{"calls": [{"name": "delete_everything", "arguments": {}}]}, {"text": "I cannot."}]
        with FakeServer(script) as server:
            self.agent(server).run("delete it")
        result = next(m for m in server.bodies()[1]["messages"] if m["role"] == "tool")
        self.assertIn("There is no tool called", result["content"])
        self.assertIn("read_file", result["content"])

    def test_two_calls_in_one_answer_both_run(self):
        script = [{"calls": [{"name": "read_file", "arguments": {"path": "src/app.py"}},
                             {"name": "list_files", "arguments": {"path": "."}}]},
                  {"text": "Done."}]
        with FakeServer(script) as server:
            outcome = self.agent(server).run("look")
        self.assertEqual([call["name"] for call in outcome.calls], ["read_file", "list_files"])
        results = [m for m in server.bodies()[1]["messages"] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in results], ["call_1", "call_2"])


class Approval(Base):
    def test_a_refused_write_is_not_made(self):
        self.answer = False
        script = [{"calls": [{"name": "write_file", "arguments": {"path": "new.py", "content": "x = 1\n"}}]},
                  {"text": "I did not write it."}]
        with FakeServer(script) as server:
            outcome = self.agent(server, approval="ask").run("write new.py")
        self.assertFalse((self.root / "new.py").exists())
        self.assertEqual(self.asked[0][0], "write")
        self.assertIn("did not allow", next(m for m in server.bodies()[1]["messages"] if m["role"] == "tool")["content"])
        self.assertEqual(outcome.status, "done")

    def test_always_stops_the_questions_for_the_rest_of_the_run(self):
        self.answer = "always"
        script = [{"calls": [{"name": "write_file", "arguments": {"path": "a.py", "content": "1\n"}}]},
                  {"calls": [{"name": "write_file", "arguments": {"path": "b.py", "content": "2\n"}}]},
                  {"text": "Both written."}]
        with FakeServer(script) as server:
            self.agent(server, approval="ask").run("write both")
        self.assertEqual(len(self.asked), 1)
        self.assertTrue((self.root / "a.py").is_file())
        self.assertTrue((self.root / "b.py").is_file())

    def test_read_only_refuses_changes_without_asking(self):
        script = [{"calls": [{"name": "run_command", "arguments": {"command": "echo hi"}}]}, {"text": "Read only."}]
        with FakeServer(script) as server:
            self.agent(server, approval="read-only").run("run it")
        self.assertEqual(self.asked, [])
        self.assertIn("read-only", next(m for m in server.bodies()[1]["messages"] if m["role"] == "tool")["content"])

    def test_without_a_person_to_ask_a_change_is_refused(self):
        with FakeServer([{"calls": [{"name": "write_file", "arguments": {"path": "x.py", "content": "1\n"}}]},
                         {"text": "Okay."}]) as server:
            agent = self.agent(server, approval="ask")
            agent.settings.approve = None
            agent.run("write it")
        self.assertFalse((self.root / "x.py").exists())
        self.assertTrue(any("nobody can answer" in event.get("text", "") for event in self.events))


class Steps(Base):
    def test_the_step_limit_asks_for_a_summary_without_tools(self):
        script = [{"calls": [{"name": "read_file", "arguments": {"path": "src/app.py"}}]}, {"text": "Summary of what I saw."}]
        with FakeServer(script) as server:
            outcome = self.agent(server, max_steps=1).run("look at it")
        self.assertEqual(outcome.status, "step_limit")
        self.assertEqual(outcome.text, "Summary of what I saw.")
        self.assertEqual(len(server.requests), 2)
        self.assertNotIn("tools", server.bodies()[1])
        self.assertTrue(any("step limit" in (m.get("content") or "") for m in server.bodies()[1]["messages"]
                            if m["role"] == "system"))


class Budget(Base):
    def test_a_long_conversation_is_trimmed_before_it_overflows(self):
        (self.root / "big.txt").write_text("x" * 6000 + "\n", encoding="utf-8")
        script = [{"calls": [{"name": "read_file", "arguments": {"path": "big.txt"}}]},
                  {"calls": [{"name": "read_file", "arguments": {"path": "big.txt"}}]},
                  {"text": "Done."}]
        with FakeServer(script) as server:
            agent = self.agent(server, context=4096, max_tokens=1024)
            outcome = agent.run("read it twice")
        self.assertEqual(outcome.status, "done")
        sent = server.bodies()[2]["messages"]
        self.assertTrue(any(str(m.get("content") or "").startswith(loop.TRIM_MARK) for m in sent),
                        "the older tool result should have been trimmed")
        self.assertLessEqual(len(json.dumps(sent)) // 4, agent._limit())
        self.assertTrue(any("trimmed" in event.get("text", "") for event in self.events))

    def test_one_huge_result_is_cut_to_fit(self):
        (self.root / "huge.txt").write_text("y" * 30000 + "\n", encoding="utf-8")
        script = [{"calls": [{"name": "read_file", "arguments": {"path": "huge.txt"}}]}, {"text": "Done."}]
        with FakeServer(script) as server:
            agent = self.agent(server, context=4096, max_tokens=1024)
            agent.run("read it")
            self.assertLessEqual(agent.estimate(), agent._limit() + 50)
        result = next(m for m in server.bodies()[1]["messages"] if m["role"] == "tool")
        self.assertLess(len(result["content"]), 30000)

    def test_the_budget_leaves_room_for_the_answer(self):
        with FakeServer([{"text": "ok"}]) as server:
            agent = self.agent(server, context=8192, max_tokens=1024)
        self.assertEqual(agent._limit(), 8192 - 1024 - 512)
        self.assertGreaterEqual(agent._result_limit(), 2000)


class Events(Base):
    def test_the_text_arrives_in_pieces_and_the_run_says_what_it_did(self):
        with FakeServer([{"calls": [{"name": "list_files", "arguments": {"path": "."}}]}, {"text": "There are two files."}]) as server:
            self.agent(server).run("look")
        kinds = [event["type"] for event in self.events]
        self.assertIn("step", kinds)
        self.assertIn("tool", kinds)
        self.assertIn("result", kinds)
        self.assertEqual("".join(event["text"] for event in self.events if event["type"] == "text"), "There are two files.")
        self.assertEqual([event["message"]["role"] for event in self.events if event["type"] == "message"],
                         ["user", "assistant", "tool", "assistant"])


if __name__ == "__main__":
    unittest.main()
