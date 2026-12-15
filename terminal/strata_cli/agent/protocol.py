"""One turn against Strata's OpenAI-compatible chat endpoint, read as a stream, in the standard library.

The loop needs four things from a turn: the text as it arrives (so a long answer is visible while it is written), the thinking, the tool
calls with their arguments assembled from their deltas, and the usage. Everything HTTP lives here so `loop.py` holds only the conversation.

The endpoint is the one `strata serve` and `strata launch` publish: `POST /v1/chat/completions` with `"stream": true`, server-sent events,
`data: {...}` per line and `data: [DONE]` at the end. A server that answers the same request without streaming (a proxy that buffers, or
another OpenAI-compatible server) is read as one whole answer.
"""

from __future__ import annotations

import http.client
import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

from strata_control import loopback


class ServerError(Exception):
    """A turn that could not be read: no server, a refused key, an error body, a timeout."""

    def __init__(self, message: str, exit_code: int = 3, *, status: int | None = None):
        super().__init__(message)
        self.exit_code = exit_code
        self.status = status


@dataclass
class Call:
    """One tool call of one answer. `arguments` stays the raw text the model wrote: a cut or invalid one is reported, never repaired."""

    id: str
    name: str
    arguments: str = ""

    def arguments_object(self) -> tuple[dict | None, str | None]:
        """(the arguments, why they cannot be used). An empty string is an empty object: a tool that takes nothing writes nothing."""
        text = (self.arguments or "").strip()
        if not text:
            return {}, None
        try:
            value = json.loads(text)
        except ValueError as e:
            return None, f"the arguments are not valid JSON ({e})"
        if not isinstance(value, dict):
            return None, "the arguments are not a JSON object"
        return value, None


@dataclass
class Reply:
    text: str = ""
    reasoning: str = ""
    calls: list[Call] = field(default_factory=list)
    finish: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    model: str = ""


def chat_url(url: str) -> str:
    return url.rstrip("/") + "/v1/chat/completions"


def models_url(url: str) -> str:
    return url.rstrip("/") + "/v1/models"


def _headers(key: str, *, stream: bool) -> dict[str, str]:
    headers = {"Content-Type": "application/json",
               "Accept": "text/event-stream" if stream else "application/json",
               "User-Agent": "Strata-Agent/1"}
    if key:
        headers["Authorization"] = "Bearer " + key
    return headers


def _message_of(body: bytes) -> str:
    """The server's own words when it sends an error object, otherwise nothing (the status is the sentence)."""
    try:
        value = json.loads(body.decode("utf-8", "replace"))
    except (ValueError, UnicodeError):
        return ""
    if isinstance(value, dict):
        error = value.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
        if isinstance(error, str):
            return error
    return ""


def _why(status: int, detail: str) -> str:
    if status in (401, 403):
        text = "The server refused the API key."
    elif status == 404:
        text = "The server has no chat endpoint at this address, or not the model asked for."
    elif status == 429:
        text = "The server is busy (too many requests)."
    elif status >= 500:
        text = "The server failed the request (HTTP %d)." % status
    else:
        text = "The server refused the request (HTTP %d)." % status
    return text + (" " + detail.strip()[:400] if detail.strip() else "")


def chat(url: str, key: str, body: dict, *, timeout: float = 600.0,
         on_delta: Callable[[str, str], None] | None = None) -> Reply:
    """Send one turn and read it. `on_delta("text"|"reasoning", piece)` is called as the answer arrives."""
    payload = dict(body)
    payload["stream"] = True
    request = urllib.request.Request(chat_url(url), data=json.dumps(payload).encode("utf-8"),
                                     headers=_headers(key, stream=True), method="POST")
    try:
        response = loopback.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            detail = _message_of(e.read(65536))
        except OSError:
            detail = ""
        raise ServerError(_why(e.code, detail), 3, status=e.code) from None
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", e)
        raise ServerError(f"The server could not be reached at {url}. Is it running? (strata launch --status) [{reason}]", 3) from None
    except (socket.timeout, TimeoutError):
        raise ServerError(f"The server did not answer within {timeout:.0f} seconds.", 3) from None
    except OSError as e:
        raise ServerError(f"The request to {url} failed: {e}", 3) from None
    try:
        with response:
            content_type = (response.headers.get("Content-Type") or "").lower()
            if "text/event-stream" in content_type:
                return _read_stream(response, on_delta)
            return _read_whole(response)
    except (socket.timeout, TimeoutError):
        raise ServerError(f"The server stopped answering for {timeout:.0f} seconds.", 3) from None
    except (http.client.HTTPException, ConnectionError) as e:      # a connection cut mid-answer
        raise ServerError(f"The answer was cut off ({type(e).__name__}).", 3) from None


def _absorb(item: dict, reply: Reply, calls: dict[int, Call],
            on_delta: Callable[[str, str], None] | None) -> None:
    """One `data:` object of the stream, or one whole completion: text, thinking, a tool call's pieces, usage."""
    if not isinstance(item, dict):
        return
    if isinstance(item.get("model"), str) and item["model"]:
        reply.model = item["model"]
    if isinstance(item.get("usage"), dict):
        reply.usage = item["usage"]
    choices = item.get("choices") or []
    if not isinstance(choices, list) or not choices:
        return
    choice = choices[0] if isinstance(choices[0], dict) else {}
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        message = choice.get("message")
        delta = message if isinstance(message, dict) else {}
    text = delta.get("content")
    if isinstance(text, str) and text:
        reply.text += text
        if on_delta:
            on_delta("text", text)
    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        reply.reasoning += reasoning
        if on_delta:
            on_delta("reasoning", reasoning)
    for piece in delta.get("tool_calls") or []:
        if not isinstance(piece, dict):
            continue
        index = piece.get("index")
        if not isinstance(index, int):
            index = len(calls)
        call = calls.setdefault(index, Call(id="", name=""))
        if isinstance(piece.get("id"), str) and piece["id"]:
            call.id = piece["id"]
        function = piece.get("function") if isinstance(piece.get("function"), dict) else {}
        if isinstance(function.get("name"), str) and function["name"]:
            call.name = function["name"]
        if isinstance(function.get("arguments"), str):
            call.arguments += function["arguments"]
    finish = choice.get("finish_reason")
    if isinstance(finish, str) and finish:
        reply.finish = finish


def _finish_calls(reply: Reply, calls: dict[int, Call]) -> None:
    """The calls in the order the model wrote them, each with an id: the tool result has to name the call it answers."""
    reply.calls = [calls[i] for i in sorted(calls) if calls[i].name]
    for n, call in enumerate(reply.calls, 1):
        if not call.id:
            call.id = f"call_{n}"


def _read_stream(response, on_delta: Callable[[str, str], None] | None) -> Reply:
    reply, calls = Reply(), {}
    for raw in response:
        line = raw.decode("utf-8", "replace").strip()
        if not line or line.startswith(":"):          # keep-alive comments
            continue
        if line.startswith("data:"):
            data = line[5:].strip()
        elif line.startswith("{"):                    # a server that ignores "stream": true
            data = line
        else:
            continue
        if data == "[DONE]":
            break
        try:
            item = json.loads(data)
        except ValueError:
            continue
        _absorb(item, reply, calls, on_delta)
    _finish_calls(reply, calls)
    if not reply.finish and not reply.text and not reply.calls:
        raise ServerError("The server closed the answer before it wrote anything.", 3)
    return reply


def _read_whole(response) -> Reply:
    raw = response.read()
    try:
        value = json.loads(raw.decode("utf-8", "replace"))
    except (ValueError, UnicodeError):
        raise ServerError("The server's answer is not JSON.", 3) from None
    if not isinstance(value, dict):
        raise ServerError("The server's answer is not a completion.", 3)
    if value.get("error"):
        raise ServerError(_why(200, _message_of(raw)), 3)
    reply, calls = Reply(), {}
    _absorb(value, reply, calls, None)
    _finish_calls(reply, calls)
    return reply


def served_model(url: str, key: str = "", *, timeout: float = 5.0) -> str:
    """The model id the server lists, or "" when it cannot be read (the caller has a fallback)."""
    request = urllib.request.Request(models_url(url), headers=_headers(key, stream=False))
    try:
        with loopback.urlopen(request, timeout=timeout) as response:
            value = json.loads(response.read(65536).decode("utf-8", "replace"))
    except (OSError, ValueError, socket.timeout, TimeoutError):
        return ""
    rows = value.get("data") if isinstance(value, dict) else None
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"]:
            return row["id"]
    return ""
