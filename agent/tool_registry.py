from __future__ import annotations

import inspect
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, get_type_hints

from pydantic import BaseModel, ValidationError, create_model


@dataclass
class ToolOutput:
    """Kết quả một lần chạy tool.

    content: văn bản gửi lại cho LLM đọc.
    data:    dữ liệu có cấu trúc cho giao diện (ví dụ danh sách đoạn trích nguồn).
    """
    content: str
    data: dict[str, Any] = field(default_factory=dict)
    ok: bool = True
    elapsed: float = 0.0


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., Any]
    args_model: type[BaseModel]

    def schema(self) -> dict:
        params = _inline_refs(self.args_model.model_json_schema())
        params.pop("title", None)
        for p in params.get("properties", {}).values():
            p.pop("title", None)
        return {"type": "function",
                "function": {"name": self.name, "description": self.description,
                             "parameters": params}}


def _inline_refs(schema: dict) -> dict:
    """Thay các "$ref" bằng định nghĩa thật: mô hình nhỏ đọc schema phẳng dễ hơn."""
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                ref = node["$ref"].split("/")[-1]
                return walk(dict(defs.get(ref, {})))
            # bỏ "title": "..." do Pydantic tự sinh (giữ lại tham số tên title nếu có)
            return {k: walk(v) for k, v in node.items()
                    if not (k == "title" and isinstance(v, str))}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def _to_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False, default=str)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # ---------------- đăng ký ----------------
    def tool(self, func: Callable | None = None, *, name: str | None = None):
        """Decorator, dùng được cả hai kiểu @registry.tool và @registry.tool(name=...)."""
        def register(f: Callable) -> Callable:
            self.add(f, name=name)
            return f
        return register(func) if func is not None else register

    def add(self, func: Callable, name: str | None = None) -> Tool:
        tool_name = name or func.__name__
        doc = inspect.getdoc(func) or ""
        if not doc:
            raise ValueError(f"Tool {tool_name} cần docstring để LLM biết khi nào dùng.")
        hints = get_type_hints(func, include_extras=True)
        fields = {}
        for pname, param in inspect.signature(func).parameters.items():
            ann = hints.get(pname, Any)
            default = ... if param.default is inspect.Parameter.empty else param.default
            fields[pname] = (ann, default)
        model = create_model(f"{tool_name}_args", **fields)
        t = Tool(tool_name, doc, func, model)
        self._tools[tool_name] = t
        return t

    # ---------------- tra cứu ----------------
    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self, only: list[str] | None = None) -> list[dict]:
        return [t.schema() for n, t in self._tools.items() if only is None or n in only]

    def subset(self, names: list[str]) -> "ToolRegistry":
        sub = ToolRegistry()
        sub._tools = {n: t for n, t in self._tools.items() if n in names}
        return sub

    # ---------------- thực thi ----------------
    def execute(self, name: str, arguments: dict[str, Any] | None) -> ToolOutput:
        """Chạy tool. Không bao giờ ném lỗi: lỗi được trả về dạng văn bản để
        LLM đọc và tự sửa tham số ở bước sau."""
        t0 = time.time()
        tool = self._tools.get(name)
        if tool is None:
            return ToolOutput(f"LỖI: không có công cụ '{name}'. "
                              f"Các công cụ hợp lệ: {', '.join(self._tools)}.", ok=False)
        try:
            args = tool.args_model(**(arguments or {}))
        except ValidationError as e:
            problems = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}"
                                 for err in e.errors())
            return ToolOutput(f"LỖI tham số khi gọi {name}: {problems}", ok=False,
                              elapsed=time.time() - t0)
        try:
            result = tool.func(**{k: getattr(args, k) for k in tool.args_model.model_fields})
        except Exception as e:  # lỗi bên trong tool (ví dụ chưa có chỉ mục)
            return ToolOutput(f"LỖI khi chạy {name}: {e}", ok=False, elapsed=time.time() - t0)

        out = result if isinstance(result, ToolOutput) else ToolOutput(_to_text(result))
        out.elapsed = time.time() - t0
        return out
