"""The agent's tools, and the workspace that keeps every one of them inside one folder."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

from strata_cli.agent import tools as T


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "src").mkdir()
        (self.root / "src" / "app.py").write_text("def main():\n    return 1\n", encoding="utf-8")
        (self.root / "README.md").write_text("hello\n", encoding="utf-8")
        self.ws = T.Workspace(self.root)
        self.asked: list[tuple[str, str]] = []
        self.allowed: object = True
        self.ctx = T.Context(workspace=self.ws, approve=self._approve)

    def tearDown(self):
        self._tmp.cleanup()

    def _approve(self, kind, what):
        self.asked.append((kind, what))
        return self.allowed


class Read(Base):
    def test_numbers_the_lines(self):
        self.assertEqual(T.read_file(self.ws, {"path": "src/app.py"}, self.ctx),
                         "src/app.py (lines 1-2 of 2):\n1  def main():\n2      return 1")

    def test_a_window_of_a_file(self):
        (self.root / "long.txt").write_text("\n".join(f"line {n}" for n in range(1, 11)), encoding="utf-8")
        text = T.read_file(self.ws, {"path": "long.txt", "start_line": 4, "max_lines": 2}, self.ctx)
        self.assertIn("lines 4-5 of 10", text)
        self.assertIn("4  line 4", text)
        self.assertNotIn("line 6", text)

    def test_past_the_end_says_so(self):
        with self.assertRaises(T.ToolError) as cm:
            T.read_file(self.ws, {"path": "src/app.py", "start_line": 99}, self.ctx)
        self.assertIn("has 2 lines", str(cm.exception))

    def test_a_binary_file_is_not_read(self):
        (self.root / "image.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
        with self.assertRaises(T.ToolError) as cm:
            T.read_file(self.ws, {"path": "image.bin"}, self.ctx)
        self.assertIn("binary", str(cm.exception))

    def test_a_missing_file_says_so(self):
        with self.assertRaises(T.ToolError) as cm:
            T.read_file(self.ws, {"path": "nope.py"}, self.ctx)
        self.assertIn("does not exist", str(cm.exception))


class Containment(Base):
    def test_a_path_above_the_workspace_is_refused(self):
        for path in ("../secret.txt", "/etc/passwd", "src/../../outside.txt"):
            with self.assertRaises(T.ToolError, msg=path) as cm:
                T.read_file(self.ws, {"path": path}, self.ctx)
            self.assertIn("outside the workspace", str(cm.exception))

    def test_a_link_out_of_the_workspace_is_refused(self):
        outside = Path(self._tmp.name).parent / "strata-agent-outside.txt"
        outside.write_text("secret\n", encoding="utf-8")
        try:
            link = self.root / "link.txt"
            try:
                os.symlink(outside, link)
            except (OSError, NotImplementedError, AttributeError):
                self.skipTest("this system does not make symbolic links here")
            with self.assertRaises(T.ToolError) as cm:
                T.read_file(self.ws, {"path": "link.txt"}, self.ctx)
            self.assertIn("outside the workspace", str(cm.exception))
        finally:
            outside.unlink(missing_ok=True)

    def test_a_nested_path_inside_is_allowed(self):
        self.assertIn("def main", T.read_file(self.ws, {"path": "src/./app.py"}, self.ctx))

    def test_an_empty_path_is_refused(self):
        with self.assertRaises(T.ToolError):
            T.read_file(self.ws, {"path": "  "}, self.ctx)


class Write(Base):
    def test_a_new_file_asks_first(self):
        text = T.write_file(self.ws, {"path": "src/new.py", "content": "x = 1\n"}, self.ctx)
        self.assertEqual(self.asked[0][0], "write")
        self.assertIn("(new)", text)
        self.assertEqual((self.root / "src" / "new.py").read_text(encoding="utf-8"), "x = 1\n")

    def test_a_refused_write_writes_nothing(self):
        self.allowed = False
        with self.assertRaises(T.ToolError) as cm:
            T.write_file(self.ws, {"path": "new.py", "content": "x"}, self.ctx)
        self.assertIn("did not allow", str(cm.exception))
        self.assertFalse((self.root / "new.py").exists())

    def test_the_folders_are_made(self):
        T.write_file(self.ws, {"path": "a/b/c.txt", "content": "deep\n"}, self.ctx)
        self.assertTrue((self.root / "a" / "b" / "c.txt").is_file())

    def test_a_folder_is_not_a_file(self):
        with self.assertRaises(T.ToolError) as cm:
            T.write_file(self.ws, {"path": "src", "content": "x"}, self.ctx)
        self.assertIn("is a folder", str(cm.exception))


class Edit(Base):
    def test_one_exact_replacement(self):
        text = T.edit_file(self.ws, {"path": "src/app.py", "old_text": "return 1", "new_text": "return 2"}, self.ctx)
        self.assertIn("one replacement at line 2", text)
        self.assertIn("return 2", (self.root / "src" / "app.py").read_text(encoding="utf-8"))

    def test_text_that_is_not_there_says_so(self):
        with self.assertRaises(T.ToolError) as cm:
            T.edit_file(self.ws, {"path": "src/app.py", "old_text": "return 9", "new_text": "x"}, self.ctx)
        self.assertIn("does not appear", str(cm.exception))

    def test_text_that_appears_twice_is_refused(self):
        (self.root / "twice.txt").write_text("a\na\n", encoding="utf-8")
        with self.assertRaises(T.ToolError) as cm:
            T.edit_file(self.ws, {"path": "twice.txt", "old_text": "a", "new_text": "b"}, self.ctx)
        self.assertIn("appears 2 times", str(cm.exception))

    def test_an_empty_old_text_is_refused(self):
        with self.assertRaises(T.ToolError):
            T.edit_file(self.ws, {"path": "src/app.py", "old_text": "", "new_text": "x"}, self.ctx)


class Search(Base):
    def test_finds_a_pattern_with_its_place(self):
        text = T.search_files(self.ws, {"pattern": r"def \w+"}, self.ctx)
        self.assertIn("src/app.py:1: def main():", text)

    def test_a_glob_narrows_it(self):
        (self.root / "notes.txt").write_text("def other():\n", encoding="utf-8")
        text = T.search_files(self.ws, {"pattern": "def ", "glob": "*.txt"}, self.ctx)
        self.assertIn("notes.txt", text)
        self.assertNotIn("app.py", text)

    def test_no_match_says_so(self):
        self.assertIn("No match", T.search_files(self.ws, {"pattern": "nothing_here"}, self.ctx))

    def test_a_bad_expression_is_reported(self):
        with self.assertRaises(T.ToolError) as cm:
            T.search_files(self.ws, {"pattern": "("}, self.ctx)
        self.assertIn("not a valid regular expression", str(cm.exception))

    def test_version_control_folders_are_skipped(self):
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config").write_text("secret_marker\n", encoding="utf-8")
        self.assertIn("No match", T.search_files(self.ws, {"pattern": "secret_marker"}, self.ctx))


class List(Base):
    def test_lists_folders_and_files(self):
        text = T.list_files(self.ws, {"path": "."}, self.ctx)
        self.assertIn("2 entries", text)
        self.assertIn("src/", text)
        self.assertIn("README.md", text)


class Command(Base):
    def _python(self, code: str) -> str:
        return f'"{sys.executable}" -c "{code}"'

    def test_runs_in_the_workspace_and_reports_the_exit_code(self):
        text = T.run_command(self.ws, {"command": self._python("import os;print(os.getcwd())")}, self.ctx)
        self.assertIn("exit code: 0", text)
        self.assertIn(str(self.root), text.replace("\\\\", "\\"))
        self.assertEqual(self.asked[0][0], "command")

    def test_a_failing_command_shows_its_exit_code_and_errors(self):
        text = T.run_command(self.ws, {"command": self._python("import sys;sys.stderr.write('boom');sys.exit(3)")}, self.ctx)
        self.assertIn("exit code: 3", text)
        self.assertIn("--- errors ---", text)
        self.assertIn("boom", text)

    def test_a_refused_command_does_not_run(self):
        self.allowed = False
        with self.assertRaises(T.ToolError) as cm:
            T.run_command(self.ws, {"command": self._python("open('made.txt','w').write('x')")}, self.ctx)
        self.assertIn("did not allow", str(cm.exception))
        self.assertFalse((self.root / "made.txt").exists())

    def test_the_server_key_is_not_given_to_the_command(self):
        os.environ["STRATA_TEST_SECRET"] = "do-not-leak"
        try:
            text = T.run_command(self.ws, {"command": self._python(
                "import os;print(os.environ.get('STRATA_TEST_SECRET','missing'))")}, self.ctx)
        finally:
            os.environ.pop("STRATA_TEST_SECRET", None)
        self.assertIn("missing", text)

    def test_the_output_is_cut_with_a_note(self):
        ctx = T.Context(workspace=self.ws, approve=self._approve, max_result=100)
        text = T.run_command(self.ws, {"command": self._python("print('x'*500)")}, ctx)
        self.assertIn("stopped at 100 characters", text)

    def test_a_command_that_starts_an_engine_gets_the_quiet_crash_environment(self):
        saved = os.environ.pop("STRATA_BACKTRACE", None)
        try:
            text = T.run_command(self.ws, {"command": self._python(
                "import os;print(os.environ.get('GGML_NO_BACKTRACE','missing'))")}, self.ctx)
        finally:
            if saved is not None:
                os.environ["STRATA_BACKTRACE"] = saved
        self.assertIn("1", text)


class Registry(unittest.TestCase):
    def test_every_tool_has_a_schema_and_a_unique_name(self):
        names = [tool.name for tool in T.TOOLS]
        self.assertEqual(len(names), len(set(names)))
        for tool in T.TOOLS:
            self.assertEqual(tool.schema()["function"]["name"], tool.name)
            self.assertEqual(tool.schema()["type"], "function")

    def test_an_unknown_tool_names_the_others(self):
        ws = T.Workspace(Path(tempfile.mkdtemp()))
        ok, text = T.run("nope", {}, T.Context(workspace=ws, approve=lambda kind, what: True))
        self.assertFalse(ok)
        self.assertIn("read_file", text)

    def test_a_tool_error_becomes_words_not_a_crash(self):
        ws = T.Workspace(Path(tempfile.mkdtemp()))
        ok, text = T.run("read_file", {"path": "missing.py"}, T.Context(workspace=ws, approve=lambda kind, what: True))
        self.assertFalse(ok)
        self.assertIn("does not exist", text)

    def test_a_workspace_that_is_not_a_folder_is_refused(self):
        with self.assertRaises(T.ToolError):
            T.Workspace(Path(tempfile.gettempdir()) / "strata-agent-no-such-folder")


if __name__ == "__main__":
    unittest.main()
