"""Kiểm thử OllamaChat với một server HTTP giả lập API /api/chat của Ollama."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent import Agent, AgentLLMError, OllamaChat
from agent.tools import registry


class FakeOllama(BaseHTTPRequestHandler):
    requests_seen = []
    status = 200

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests_seen.append(body)
        if FakeOllama.status != 200:
            self.send_response(FakeOllama.status)
            self.end_headers()
            self.wfile.write(b'{"error": "registry.ollama.ai/library/x does not support tools"}')
            return
        has_tool_result = any(m["role"] == "tool" for m in body["messages"])
        if has_tool_result:
            msg = {"role": "assistant", "content": "Điểm trung bình là 3,63 – Xuất sắc."}
        else:   # lần đầu: yêu cầu gọi tool, arguments là object như Ollama thật
            msg = {"role": "assistant", "content": "", "tool_calls": [{"function": {
                "name": "calculate_gpa",
                "arguments": {"scores": [8.5, 7.8, 6.9, 9.0], "credits": [3, 3, 2, 4]}}}]}
        data = json.dumps({"model": body["model"], "message": msg, "done": True}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    FakeOllama.requests_seen = []
    FakeOllama.status = 200
    srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_end_to_end_with_fake_ollama(server):
    bot = Agent(OllamaChat("qwen2.5:3b", url=server), registry.subset(["calculate_gpa"]))
    res = bot.run("8.5 (3TC), 7.8 (3TC), 6.9 (2TC), 9.0 (4TC) thì GPA bao nhiêu?")
    assert res.answer.startswith("Điểm trung bình là 3,63")
    assert res.tools_used == ["calculate_gpa"]

    first, second = FakeOllama.requests_seen
    assert first["tools"][0]["function"]["name"] == "calculate_gpa"
    assert first["stream"] is False and first["options"]["num_ctx"] > 2048
    tool_msg = second["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_name"] == "calculate_gpa"
    assert json.loads(tool_msg["content"])["gpa4"] == 3.63


def test_model_without_tool_support(server):
    FakeOllama.status = 400
    with pytest.raises(AgentLLMError, match="không hỗ trợ tool"):
        OllamaChat("gemma", url=server).chat([{"role": "user", "content": "hi"}], tools=[{}])


def test_ollama_not_running():
    with pytest.raises(AgentLLMError, match="Không kết nối được Ollama"):
        OllamaChat(url="http://127.0.0.1:9").chat([{"role": "user", "content": "hi"}])
