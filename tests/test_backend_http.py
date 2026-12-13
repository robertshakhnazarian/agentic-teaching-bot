"""Checks the real OpenAI-compatible client code path against a tiny local HTTP
server that mimics vLLM / llama-server's /v1/chat/completions endpoint."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llm_backend import LLMError, OpenAICompatibleBackend


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # /v1/models
        self._send({"object": "list", "data": [{"id": "test-model", "object": "model"}]})

    def do_POST(self):  # /v1/chat/completions
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        last = body["messages"][-1]["content"]
        self._send({"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": f"<think>hmm</think>echo: {last}"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}})


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_openai_compatible_roundtrip(server):
    be = OpenAICompatibleBackend(base_url=server, model="test-model", name="llamacpp")
    assert be.health()
    out = be.generate([{"role": "user", "content": "hi"}], temperature=0.1, max_tokens=10)
    assert out == "echo: hi"  # <think> stripped
    assert be.calls == 1 and be.total_completion_tokens == 3


def test_backend_unreachable_raises_llmerror():
    be = OpenAICompatibleBackend(base_url="http://127.0.0.1:9/v1", timeout=2)
    assert not be.health()
    with pytest.raises(LLMError):
        be.generate([{"role": "user", "content": "hi"}])
