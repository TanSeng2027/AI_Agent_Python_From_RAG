"""
Gói agent: nâng hệ thống RAG thành AI agent biết tự chọn và gọi công cụ.

    from agent import create_agent
    bot = create_agent()
    result = bot.run("Em được 7.5 (3 TC) và 5.0 (2 TC), có bị cảnh báo học vụ không?")
    print(result.answer, result.tools_used)
"""

from .core import Agent, AgentEvent, AgentResult
from .llm import AGENT_MODEL, AgentLLMError, ChatReply, OllamaChat, ToolCall
from .tool_registry import ToolOutput, ToolRegistry
from .tools import registry as default_registry


def create_agent(model: str | None = None, tools: list[str] | None = None,
                 **kwargs) -> Agent:
    """Tạo agent dùng Ollama và bộ công cụ mặc định (hoặc một phần bộ công cụ)."""
    reg = default_registry.subset(tools) if tools else default_registry
    return Agent(OllamaChat(model or AGENT_MODEL), reg, **kwargs)


__all__ = ["Agent", "AgentEvent", "AgentResult", "AgentLLMError", "ChatReply", "OllamaChat",
           "ToolCall", "ToolOutput", "ToolRegistry", "create_agent", "default_registry",
           "AGENT_MODEL"]
