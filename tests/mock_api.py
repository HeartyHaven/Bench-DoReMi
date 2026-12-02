"""A local stand-in for the three kinds of API, so that the provider code can be tested without keys or network.

It plays a fixed two-step script: the first request is answered with a `run_python` tool call, every later request with a
`finish` tool call. All request bodies are kept in `server.requests`.
"""
import json, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CODE = "print(target.describe()['n_params'])"
REPORT = {"problem_detected": True, "repair_made": False, "note": "mock"}


def _sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body: bytes, ctype="application/json", code=200):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        srv = self.server; srv.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
        if srv.fail_next:
            srv.fail_next -= 1
            return self._send(json.dumps({"error": {"message": "overloaded", "type": "overloaded_error"}}).encode(), code=srv.fail_code)
        first = srv.answered == 0; srv.answered += 1
        name, args = ("run_python", {"code": CODE}) if first else ("finish", {"report": REPORT})
        if self.path.endswith("/chat/completions"):
            msg = {"role": "assistant", "content": "thinking aloud" if first else None,
                   "tool_calls": [{"id": f"call_{len(srv.requests)}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
            out = {"id": "c1", "object": "chat.completion", "created": 0, "model": body.get("model"),
                   "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}],
                   "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "completion_tokens_details": {"reasoning_tokens": 5},
                             "prompt_tokens_details": {"cached_tokens": 40}}}
            return self._send(json.dumps(out).encode())
        if self.path.endswith("/v1/messages"):
            tid = f"toolu_{len(srv.requests)}"
            ev = [{"type": "message_start", "message": {"id": "m1", "type": "message", "role": "assistant", "model": body.get("model"), "content": [],
                                                        "stop_reason": None, "stop_sequence": None,
                                                        "usage": {"input_tokens": 100, "output_tokens": 1, "cache_read_input_tokens": 40, "cache_creation_input_tokens": 10}}},
                  {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                  {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "thinking aloud"}},
                  {"type": "content_block_stop", "index": 0},
                  {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": tid, "name": name, "input": {}}},
                  {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": json.dumps(args)}},
                  {"type": "content_block_stop", "index": 1},
                  {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 20}},
                  {"type": "message_stop"}]
            return self._send(_sse(ev), ctype="text/event-stream")
        if ":generateContent" in self.path:
            if srv.reject_json_schema and "parametersJsonSchema" in json.dumps(body):
                srv.answered -= 1
                return self._send(json.dumps({"error": {"code": 400, "message": 'Invalid JSON payload received. Unknown name "parametersJsonSchema"'}}).encode(), code=400)
            out = {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": name, "args": args}, "thoughtSignature": "sig=="}]},
                                   "finishReason": "STOP"}],
                   "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 15, "thoughtsTokenCount": 5, "cachedContentTokenCount": 40}}
            return self._send(json.dumps(out).encode())
        self._send(b'{"error": "unknown path"}', code=404)


class MockAPI:
    def __enter__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.requests = []; self.server.answered = 0; self.server.fail_next = 0; self.server.fail_code = 529; self.server.reject_json_schema = False
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        return self

    def __exit__(self, *a):
        self.server.shutdown(); self.server.server_close()

    @property
    def requests(self):
        return self.server.requests
