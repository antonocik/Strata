"""The conversation: the task, the model's steps, the tools it asks for, and where a run stops.

One step is one request. The model answers with text, with tool calls, or with both; every call is run and its result goes back as a `tool`
message that names the call, so the next step reads what actually happened. A step with no tool call ends the run: that answer is the result.

Three bounds keep a local model on a small context window honest:

- `max_steps`: after that many requests the tools are taken away and the model is asked for a summary of what it has.
- The context budget: older tool output is replaced with a line that says how much was removed, then whole old turns are dropped, so a long
  run does not overflow the window and the server's prompt does not grow without end.
- `max_tokens`: the room the answer itself may use, kept out of the budget above.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from strata_cli.agent import protocol
from strata_cli.agent import tools as T
from strata_cli.agent.prompt import system_prompt


#: How a tool result that was removed for room starts: a test and a reader can tell it from a real result.
TRIM_MARK = "[removed"
KEEP_TAIL = 2          # the last answer and the results of its calls are never trimmed: the step in progress needs them whole


@dataclass
class Settings:
    url: str
    model: str
    workspace: T.Workspace
    key: str = ""
    approval: str = "ask"          # ask | auto | read-only
    max_steps: int = 40
    max_tokens: int = 2048
    context: int = 32768
    timeout: float = 600.0
    approve: Callable[[str, str], Any] | None = None    # a person's answer; "always" allows the rest of the run
    emit: Callable[[dict], None] | None = None


@dataclass
class Outcome:
    status: str                    # done | step_limit
    text: str
    steps: int = 0
    calls: list[dict] = field(default_factory=list)     # {step, name, arguments, ok, chars}
    usage: dict = field(default_factory=dict)


class Agent:
    def __init__(self, settings: Settings, messages: list[dict] | None = None):
        self.settings = settings
        self.messages: list[dict] = messages if messages is not None else [
            {"role": "system", "content": system_prompt(settings.workspace, settings.approval)}]
        self.auto = settings.approval == "auto"
        self.read_only = settings.approval == "read-only"
        self.steps = 0
        self.calls: list[dict] = []
        self.usage: dict = {}
        self._trimmed = False

    # -- the run ---------------------------------------------------------------------------------------------------
    def run(self, task: str) -> Outcome:
        """One task, to its end or to the step limit. A server error is raised, so the command can report it and keep the transcript."""
        self.messages.append({"role": "user", "content": task})
        self._say({"type": "message", "message": self.messages[-1]})
        for step in range(1, self.settings.max_steps + 1):
            self.steps = step
            self._fit()
            self._say({"type": "step", "step": step, "max": self.settings.max_steps})
            reply = protocol.chat(self.settings.url, self.settings.key, self._body(),
                                  timeout=self.settings.timeout, on_delta=self._delta)
            if reply.usage:
                self.usage = reply.usage
            assistant: dict = {"role": "assistant", "content": reply.text}
            if reply.calls:
                assistant["tool_calls"] = [{"id": call.id, "type": "function",
                                            "function": {"name": call.name, "arguments": call.arguments}}
                                           for call in reply.calls]
            self.messages.append(assistant)
            self._say({"type": "message", "message": assistant})
            if not reply.calls:
                return Outcome("done", reply.text, self.steps, self.calls, self.usage)
            for call in reply.calls:
                self._run_call(call, step)
        return self._summarise()

    def _run_call(self, call: protocol.Call, step: int) -> None:
        arguments, why = call.arguments_object()
        self._say({"type": "tool", "step": step, "name": call.name, "arguments": arguments if arguments is not None else {}})
        tool = T.BY_NAME.get(call.name)
        if why:
            ok, text = False, f"The arguments of {call.name} cannot be used: {why}. Call it again with a JSON object."
        elif tool is not None and tool.changes and self.read_only:
            ok, text = False, (f"{call.name} is refused: this run is read-only, so only reading, listing and searching are allowed. "
                               "Describe the change you propose in your answer instead.")
        else:
            context = T.Context(workspace=self.settings.workspace, approve=self._approve, max_result=self._result_limit())
            ok, text = T.run(call.name, arguments, context)
        self.calls.append({"step": step, "name": call.name, "arguments": arguments or {}, "ok": ok, "chars": len(text)})
        self._say({"type": "result", "step": step, "name": call.name, "ok": ok, "chars": len(text), "text": text})
        self.messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
        self._say({"type": "message", "message": self.messages[-1]})

    def _summarise(self) -> Outcome:
        """The step limit was reached: ask for the summary with no tools, so the run still ends with words the user can use."""
        self._say({"type": "notice", "text": f"The step limit of {self.settings.max_steps} was reached; asking for a summary."})
        note = {"role": "system", "content": f"The step limit of {self.settings.max_steps} has been reached and no tool can be called now. "
                                             "Answer the user's task with what you already have: what you changed, what you ran, and what is "
                                             "left. Do not write tool calls."}
        first = 1 if self.messages and self.messages[0].get("role") == "system" else 0
        self.messages.insert(first, note)
        self._fit()
        reply = protocol.chat(self.settings.url, self.settings.key, self._body(tools=False),
                              timeout=self.settings.timeout, on_delta=self._delta)
        if reply.usage:
            self.usage = reply.usage
        assistant = {"role": "assistant", "content": reply.text}
        self.messages.append(assistant)
        self._say({"type": "message", "message": assistant})
        self.messages = [message for message in self.messages if message is not note]
        return Outcome("step_limit", reply.text, self.steps, self.calls, self.usage)

    # -- the request ------------------------------------------------------------------------------------------------
    def _body(self, *, tools: bool = True) -> dict:
        body: dict = {"model": self.settings.model, "messages": self.messages,
                      "max_tokens": self.settings.max_tokens}
        if tools:
            body["tools"] = T.schemas()
            body["tool_choice"] = "auto"
        return body

    def _delta(self, kind: str, text: str) -> None:
        self._say({"type": kind, "text": text})

    def _say(self, event: dict) -> None:
        if self.settings.emit is not None:
            self.settings.emit(event)

    # -- approval ---------------------------------------------------------------------------------------------------
    def _approve(self, kind: str, what: str) -> bool:
        if self.auto:
            return True
        if self.read_only:
            self._say({"type": "notice", "text": f"{kind} refused: this run is read-only."})
            return False
        if self.settings.approve is None:
            self._say({"type": "notice", "text": f"{kind} refused: nobody can answer the question (no terminal). "
                                                  "Use --approval auto to allow it."})
            return False
        answer = self.settings.approve(kind, what)
        if answer == "always":
            self.auto = True
            self._say({"type": "notice", "text": "The rest of this run is allowed without asking."})
            return True
        return bool(answer)

    # -- the context budget -----------------------------------------------------------------------------------------
    def _limit(self) -> int:
        return max(1024, self.settings.context - self.settings.max_tokens - 512)

    def _result_limit(self) -> int:
        """No single tool result may take more than half of what the answer leaves of the window, so one big file cannot push the
        conversation over the window on its own."""
        room = max(1024, self.settings.context - self.settings.max_tokens)
        return max(2000, min(T.MAX_RESULT_CHARS, room * 2))

    def estimate(self) -> int:
        """Roughly the tokens of the next prompt: four characters to a token, which is close enough for a budget with a margin."""
        return max(1, len(json.dumps(self.messages, ensure_ascii=False)) // 4)

    def _fit(self) -> None:
        limit = self._limit()
        trimmed = False
        for index in range(1, max(1, len(self.messages) - KEEP_TAIL)):
            if self.estimate() <= limit:
                break
            message = self.messages[index]
            content = message.get("content")
            if message.get("role") == "tool" and isinstance(content, str) and not content.startswith(TRIM_MARK):
                message["content"] = f"{TRIM_MARK}: {len(content):,} characters of an older tool result were removed to fit " \
                                     "the context window]"
                trimmed = True
        while self.estimate() > limit:
            index = self._trim_candidate()
            if index is None:
                break
            dropped = self.messages.pop(index)
            if dropped.get("role") == "assistant" and dropped.get("tool_calls"):
                while index < len(self.messages) and self.messages[index].get("role") == "tool":
                    self.messages.pop(index)
            trimmed = True
        if self.estimate() > limit:
            trimmed = self._cut_the_last_results(limit) or trimmed
        if trimmed and not self._trimmed:
            self._trimmed = True
            self._say({"type": "notice", "text": f"The conversation was trimmed to stay inside the {self.settings.context:,}-token "
                                                  "window: older tool output was left out."})

    def _cut_the_last_results(self, limit: int) -> bool:
        """The last resort, when the newest tool result is bigger than the whole budget: keep the start of it and say it was cut."""
        cut = False
        for index in range(len(self.messages) - 1, 0, -1):
            if self.estimate() <= limit:
                break
            message = self.messages[index]
            content = message.get("content")
            if message.get("role") != "tool" or not isinstance(content, str) or content.startswith(TRIM_MARK):
                continue
            keep = max(400, len(content) - (self.estimate() - limit) * 4 - 200)
            if keep >= len(content):
                continue
            message["content"] = content[:keep] + f"\n[cut: {len(content) - keep:,} characters were left out to fit the context window]"
            cut = True
        return cut

    def _trim_candidate(self) -> int | None:
        """The oldest message that can go: never one of the last few, never a tool result on its own (its call goes with it), and never the
        task itself while there is other history to drop first."""
        if len(self.messages) <= KEEP_TAIL + 2:
            return None
        for index in range(1, len(self.messages) - KEEP_TAIL):
            message = self.messages[index]
            if message.get("role") in ("tool", "system"):
                continue
            if index == 1 and message.get("role") == "user" and len(self.messages) > KEEP_TAIL + 3:
                continue
            return index
        return None
