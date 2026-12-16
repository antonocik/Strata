"""A fake OpenAI-compatible server for the agent tests: scripted answers over real HTTP, no model and no GPU.

Each answer in the script is one turn:

    {"text": "...", "reasoning": "...", "calls": [{"name": "read_file", "arguments": {"path": "a.py"}}],
     "usage": {...}, "finish": "stop"}
    {"status": 500, "error": "the engine stopped"}          an error answer
    {"no_stream": True, "text": "..."}                      a whole completion instead of server-sent events

The text and the arguments are sent in several pieces, the way a real stream arrives, so a test proves the client assembles them.
Every request is kept in `.requests` (path, headers, body), so a test can read what the agent sent.
"""

from __future__ import annotations

import json
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _Server(ThreadingHTTPServer):
    """http.server's server_bind asks socket.getfqdn for the address, which stalled for half a minute on some CI runners."""

    daemon_threads = True

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def _pieces(text: str, count: int = 3) -> list[str]:
    if not text:
        return []
    size = max(1, len(text) // count + 1)
    return [text[i:i + size] for i in range(0, len(text), size)]


def _whole(turn: dict) -> dict:
    message: dict = {"role": "assistant", "content": turn.get("text") or ""}
    if turn.get("reasoning"):
        message["reasoning_content"] = turn["reasoning"]
    if turn.get("calls"):
        message["tool_calls"] = [{"id": call.get("id") or f"call_{i + 1}", "type": "function",
                                  "function": {"name": call["name"],
                                               "arguments": call["raw"] if "raw" in call else json.dumps(call.get("arguments") or {})}}
                                 for i, call in enumerate(turn["calls"])]
    return {"id": "fake-1", "object": "chat.completion", "model": turn.get("model") or "fake-model",
            "choices": [{"index": 0, "message": message,
                         "finish_reason": turn.get("finish") or ("tool_calls" if turn.get("calls") else "stop")}],
            "usage": turn.get("usage") or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):                 # no request lines in the test output
        pass

    def _json(self, status: int, value: dict) -> None:
        raw = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.split("?")[0].rstrip("/").endswith("/v1/models"):
            self._json(200, {"object": "list", "data": [{"id": "fake-model", "object": "model"}]})
        else:
            self._json(404, {"error": {"message": "no such path"}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except ValueError:
            body = {"_unreadable": raw.decode("utf-8", "replace")}
        owner: FakeServer = self.server.owner
        owner.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        if not self.path.split("?")[0].rstrip("/").endswith("/v1/chat/completions"):
            return self._json(404, {"error": {"message": "no such path"}})
        if not owner.script:
            return self._json(500, {"error": {"message": "the fake server has no answer left"}})
        turn = owner.script.pop(0)
        if turn.get("status"):
            return self._json(turn["status"], {"error": {"message": turn.get("error") or "failed"}})
        if turn.get("no_stream"):
            return self._json(200, _whole(turn))
        self._stream(turn)

    def _stream(self, turn: dict) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def send(value: dict) -> None:
            self.wfile.write(b"data: " + json.dumps(value).encode("utf-8") + b"\n\n")
            self.wfile.flush()

        self.wfile.write(b": keep-alive\n\n")
        send({"id": "fake-1", "model": turn.get("model") or "fake-model",
              "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
        for piece in _pieces(turn.get("reasoning") or ""):
            send({"choices": [{"index": 0, "delta": {"reasoning_content": piece}}]})
        for piece in _pieces(turn.get("text") or ""):
            send({"choices": [{"index": 0, "delta": {"content": piece}}]})
        for index, call in enumerate(turn.get("calls") or []):
            send({"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": index, "id": call.get("id") or f"call_{index + 1}", "type": "function",
                 "function": {"name": call["name"], "arguments": ""}}]}}]})
            for piece in _pieces(call.get("raw") if "raw" in call else json.dumps(call.get("arguments") or {})):
                send({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": index, "function": {"arguments": piece}}]}}]})
        send({"choices": [{"index": 0, "delta": {},
                           "finish_reason": turn.get("finish") or ("tool_calls" if turn.get("calls") else "stop")}],
              "usage": turn.get("usage") or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class FakeServer:
    def __init__(self, script: list[dict]):
        self.script = list(script)
        self.requests: list[dict] = []
        self.httpd = _Server(("127.0.0.1", 0), _Handler)
        self.httpd.owner = self
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "FakeServer":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def bodies(self) -> list[dict]:
        return [row["body"] for row in self.requests]
