"""
agent/llm.py - Client gọi Ollama /api/chat có hỗ trợ tool calling.

Khác với rag_core.call_llm (chỉ gửi 1 prompt, nhận 1 chuỗi), client này
gửi cả lịch sử hội thoại + danh sách tool, và nhận về một message có thể
chứa `tool_calls` (mô hình muốn gọi công cụ) thay vì câu trả lời.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "300"))
# Giới hạn số token sinh ra mỗi lần gọi. Không có giới hạn, Qwen 3B thỉnh thoảng rơi vào vòng
# lặp lặp chữ và Ollama sinh mãi (tự dời ngữ cảnh), GPU chạy 100% tới khi hết LLM_TIMEOUT.
LLM_NUM_PREDICT = int(os.getenv("LLM_NUM_PREDICT", "1024"))
# Mặc định dùng cùng model với chế độ RAG; máy mạnh nên thử qwen2.5:7b (gọi tool ổn định hơn)
AGENT_MODEL = os.getenv("AGENT_MODEL", "qwen2.5:3b")


class AgentLLMError(RuntimeError):
    """Lỗi khi gọi mô hình ngôn ngữ cho agent."""


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatReply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class ChatModel(Protocol):
    """Giao diện tối thiểu mà Agent cần. Test dùng một lớp giả có cùng hàm chat()."""

    model: str

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatReply: ...


# Qwen đôi khi in lời gọi tool ra văn bản thay vì trả về tool_calls, ví dụ:
#   <tool_call>{"name": "search_handbook", "arguments": {"query": "..."}}</tool_call>
_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.S)


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            val = json.loads(raw)
            return val if isinstance(val, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def parse_text_tool_calls(content: str, known_tools: set[str]) -> list[ToolCall]:
    """Nhặt lời gọi tool bị in ra dưới dạng văn bản (phương án dự phòng)."""
    if not content or not known_tools:
        return []
    blobs = _TOOL_TAG_RE.findall(content)
    if not blobs:
        stripped = content.strip().strip("`")
        if stripped.startswith("json"):
            stripped = stripped[4:]
        m = _JSON_OBJ_RE.search(stripped)
        # Chỉ chấp nhận khi cả câu trả lời gần như chỉ là một object JSON
        if m and len(m.group(0)) >= 0.8 * len(stripped.strip()):
            blobs = [m.group(0)]
    calls = []
    for blob in blobs:
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("name") in known_tools:
            calls.append(ToolCall(obj["name"], _parse_args(obj.get("arguments")
                                                           or obj.get("parameters"))))
    return calls


class OllamaChat:
    """Gọi Ollama /api/chat (không stream), có truyền danh sách tool."""

    def __init__(self, model: str = AGENT_MODEL, url: str = OLLAMA_URL,
                 temperature: float = 0.1, num_ctx: int = OLLAMA_NUM_CTX,
                 timeout: int = LLM_TIMEOUT):
        self.model = model
        self.url = url.rstrip("/")
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout = timeout

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatReply:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx,
                        "num_predict": LLM_NUM_PREDICT},
        }
        if tools:
            payload["tools"] = tools
        try:
            resp = requests.post(f"{self.url}/api/chat", json=payload,
                                 timeout=(5, self.timeout))
        except requests.ConnectionError:
            raise AgentLLMError(f"Không kết nối được Ollama tại {self.url}. "
                                "Hãy mở Ollama hoặc chạy: ollama serve") from None
        except requests.Timeout:
            raise AgentLLMError(f"Ollama không trả lời sau {self.timeout} giây.") from None

        if resp.status_code == 404:
            raise AgentLLMError(f"Ollama chưa có model {self.model}. "
                                f"Hãy chạy: ollama pull {self.model}")
        if resp.status_code == 400 and "does not support tools" in resp.text:
            raise AgentLLMError(f"Model {self.model} không hỗ trợ tool calling. "
                                "Hãy dùng qwen2.5:3b, qwen2.5:7b hoặc llama3.1.")
        if not resp.ok:
            raise AgentLLMError(f"Ollama báo lỗi {resp.status_code}: {resp.text[:300]}")

        msg = resp.json().get("message", {}) or {}
        calls = [ToolCall(tc.get("function", {}).get("name", ""),
                          _parse_args(tc.get("function", {}).get("arguments")))
                 for tc in msg.get("tool_calls") or []]
        return ChatReply(content=(msg.get("content") or "").strip(),
                         tool_calls=[c for c in calls if c.name])
