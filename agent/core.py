"""
agent/core.py - Vòng lặp agent (kiểu ReAct: suy nghĩ -> hành động -> quan sát).

    câu hỏi ─► LLM (kèm danh sách tool)
                 │
                 ├─ muốn gọi tool? ──► chạy tool ──► gửi kết quả lại cho LLM ──┐
                 │                                                            │
                 │◄───────────────────────────────────────────────────────────┘
                 │   (lặp tối đa max_steps lần)
                 └─ trả lời luôn ───► câu trả lời cuối + nguồn

Agent.stream() là một generator: mỗi bước sinh ra một AgentEvent để giao diện
hiển thị "agent đang làm gì" theo thời gian thực. Agent.run() chạy hết và trả
về kết quả tổng hợp.

Lớp "rào chắn" (guardrail) cho mô hình nhỏ:
  - Nếu mô hình trả lời mà chưa có lần gọi công cụ nào THÀNH CÔNG (chưa gọi,
    gọi tên tool không tồn tại, hoặc tool báo lỗi), agent tự tra sổ tay rồi cho
    mô hình trả lời lại (tránh bịa từ kiến thức chung).
  - Chặn gọi lặp một tool với cùng tham số; giới hạn số bước; cắt bớt kết quả tool dài.
  - Nhận cả lời gọi tool bị in ra dạng văn bản (parse_text_tool_calls).
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

from .llm import ChatModel, ToolCall, parse_text_tool_calls
from .prompts import (CONDENSE_PROMPT, FORCE_ANSWER_PROMPT, REPEATED_CALL_MSG, SYSTEM_PROMPT,
                      TRANSLATE_PROMPT, UNGROUNDED_ARGS_MSG, UNKNOWN_SECTION_MSG)
from .tool_registry import ToolOutput, ToolRegistry

MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "6"))
MAX_CALLS_PER_STEP = 4
MAX_TOOL_CHARS = 6000          # cắt kết quả tool trước khi gửi lại cho LLM
HISTORY_TURNS = 3              # số lượt hỏi-đáp trước đó gửi kèm (cho câu hỏi nối tiếp)
HISTORY_MAX_CHARS = 1500
AUTO_SEARCH = os.getenv("AGENT_AUTO_SEARCH", "1") == "1"
# Có lịch sử hội thoại thì viết lại câu hỏi thành câu đầy đủ rồi mới chạy agent (không gửi
# lịch sử cho agent). Gửi thẳng lịch sử thì Qwen 3B bắt chước câu trả lời cũ: hỏi "xếp loại
# xuất sắc" sau câu "7,8 quy ra thang 4" thì 3/3 lần chèn lại "7,8 = 3,5" vào câu trả lời.
CONDENSE_QUESTION = os.getenv("AGENT_CONDENSE", "1") == "1"
CONDENSE_ANSWER_CHARS = 300    # phần câu trả lời cũ đưa vào bước viết lại
# Tool không cung cấp nội dung để trả lời -> gọi xong vẫn chưa tính là "có căn cứ".
# (Qwen 3B từng gọi list_documents cho câu "Ban cán sự lớp có nhiệm vụ gì?" rồi bịa
# câu trả lời từ danh sách tên văn bản.)
NON_GROUNDING_TOOLS = frozenset({"list_documents", "get_today"})

# Công cụ tính toán: mọi con số trong tham số phải có nguồn gốc (câu hỏi, lịch sử, kết quả
# công cụ trước). Qwen 3B từng tự bịa cả danh sách 19 điểm cho câu "đăng ký 18 tín chỉ,
# không đạt 10", hoặc tự đặt "năm 4" khi người dùng không nói năm mấy.
GROUNDED_ARG_TOOLS = frozenset({"convert_grade", "calculate_gpa", "check_academic_warning"})
# Kết quả tra cứu chứa hàng loạt ngưỡng (0,8; 1,0; năm 2...), nếu coi là bằng chứng thì
# số bịa vẫn lọt qua. Chỉ kết quả công cụ tính toán (vd điểm TB vừa tính) mới được dùng tiếp.
# read_section chỉ được đọc mục đã xuất hiện trong kết quả search_handbook của câu hỏi này.
# Không có ràng buộc này, Qwen 3B hỏi "điều kiện học bổng" thì gọi thẳng read_section(123)
# (số tự nghĩ ra) và trả lời bằng nội dung một Điều không liên quan (3/3 lần).
_SECTION_ID_RE = re.compile(r"section_id=(\d+)")
EVIDENCE_EXCLUDED_TOOLS = frozenset({"search_handbook", "read_section", "list_documents"})
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
_NUM_WORDS = {"nhất": 1, "một": 1, "đầu": 1, "hai": 2, "ba": 3, "tư": 4, "bốn": 4, "sáu": 6,
              "bảy": 7, "tám": 8}


def _numbers_in(text: str) -> set[float]:
    """Mọi con số xuất hiện trong văn bản (0,75 và 0.75 như nhau; "năm nhất" -> 1)."""
    nums = {float(m.replace(",", ".")) for m in _NUM_RE.findall(text or "")}
    words = set(re.findall(r"\w+", (text or "").lower()))
    nums |= {v for w, v in _NUM_WORDS.items() if w in words}
    return nums


def _arg_numbers(value) -> list[float]:
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, str):
        v = value.strip().replace(",", ".")
        return [float(v)] if _NUM_RE.fullmatch(v) else []     # "B+" -> không kiểm tra
    if isinstance(value, (list, tuple)):
        return [n for x in value for n in _arg_numbers(x)]
    if isinstance(value, dict):
        return [n for x in value.values() for n in _arg_numbers(x)]
    return []


def ungrounded_args(arguments: dict, evidence: str) -> dict[str, list]:
    """Các tham số chứa con số KHÔNG xuất hiện trong evidence (0 luôn hợp lệ = "không có")."""
    known = _numbers_in(evidence)
    bad = {}
    for name, value in (arguments or {}).items():
        missing = [n for n in _arg_numbers(value)
                   if n != 0 and not any(abs(n - k) < 1e-9 for k in known)]
        if missing:
            bad[name] = sorted(set(missing))
    return bad

HISTORY_NOTE_CHARS = 400
HISTORY_SKIP_TOOLS = frozenset({"search_handbook", "read_section", "list_documents", "get_today"})      # phần ghi chú "số liệu đã dùng" trong lịch sử

# Câu xã giao: không cần tra sổ tay. (?=\s|$) để "hi" không khớp nhầm "hiện tại".
_GREETING_RE = re.compile(
    r"^(?:xin chào|chào|hello|hi|alo|cảm ơn|cám ơn|thanks|thank you|ok|oke|bye|tạm biệt"
    r"|bạn|nhé|nha|ạ|bot|nhiều)(?=\s|$)\s*")
_ABOUT_BOT = {"bạn là ai", "bạn tên gì", "bạn tên là gì", "bạn làm được gì",
              "bạn giúp được gì", "bạn có thể làm gì", "bạn có thể giúp gì"}


def is_small_talk(question: str) -> bool:
    """True nếu câu hỏi chỉ là chào hỏi/cảm ơn hoặc hỏi về chính trợ lý.

    Bỏ dần từng từ chào hỏi ở đầu câu; kiểm tra _ABOUT_BOT trước mỗi lần bỏ để
    "xin chào bạn là ai" -> "bạn là ai" (chứ không bỏ luôn chữ "bạn")."""
    s = " ".join(re.sub(r"[!.,?~:;]+", " ", question.lower()).split())
    while True:
        if s == "" or s in _ABOUT_BOT:
            return True
        m = _GREETING_RE.match(s)
        if not m:
            return False
        s = s[m.end():]


@dataclass
class AgentEvent:
    """Một sự kiện trong quá trình agent làm việc.

    type: "step" | "tool_call" | "tool_result" | "guardrail" | "answer" | "done" | "error"
    """
    type: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AgentResult:
    answer: str
    steps: list[dict]
    tools_used: list[str]          # các tool đã chạy THÀNH CÔNG (theo thứ tự)
    sources: list[dict]
    llm_calls: int
    elapsed: float
    model: str
    tools_failed: list[str] = field(default_factory=list)   # gọi sai tên/tham số, tool lỗi
    tool_calls: list[dict] = field(default_factory=list)    # [{name, arguments}] đã thành công


# Câu "nội bộ" mà mô hình nhỏ đôi khi viết ra dù prompt đã cấm (vd sau khi tra không thấy).
_META_SENTENCE_RE = re.compile(
    r"[^.!?\n]*\b(?:gọi lại công cụ|gọi công cụ|thử từ khoá khác|thử từ khóa khác)[^.!?\n]*[.!?]?",
    re.IGNORECASE)


_HISTORY_NOTE_RE = re.compile(r"\(Số liệu đã dùng ở lượt này:.*?\)\)?\s*$", re.S)


def clean_answer(text: str) -> str:
    """Bỏ các câu mô hình nói về việc gọi công cụ, câu đó vô nghĩa với người dùng."""
    cleaned = _HISTORY_NOTE_RE.sub("", text)
    cleaned = _META_SENTENCE_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned if cleaned else text.strip()


def _short(text: str, n: int = 400) -> str:
    text = text or ""
    return text if len(text) <= n else text[:n] + " …"


def _history_note(tool_calls: list[dict] | None) -> str:
    """Ghi chú ngắn các lời gọi tool của một lượt trước, để câu hỏi nối tiếp
    ("Nếu em là năm 3 thì sao?") dùng lại được số liệu dù câu trả lời không nhắc lại."""
    parts = []
    for c in tool_calls or []:
        if not isinstance(c, dict) or not c.get("name") or c["name"] in HISTORY_SKIP_TOOLS:
            continue
        args = json.dumps(c.get("arguments") or {}, ensure_ascii=False)
        parts.append(f"{c['name']}({_short(args, 200)})")
    if not parts:
        return ""
    return _short("(Số liệu đã dùng ở lượt này: " + "; ".join(parts) + ")", HISTORY_NOTE_CHARS)


# --- sửa tham số check_academic_warning -------------------------------------------------
# Qwen 3B với câu "... năm 2, điểm tích lũy 1.3. Em có bị cảnh báo không?" (3/3 lần) đưa 1,3
# vào ô điểm HỌC KỲ, bỏ mất điểm học kỳ 1,22 vừa tính bằng calculate_gpa.
_CUMULATIVE_RE = re.compile(r"tích\s*l(?:ũy|uỹ|uy)\D{0,25}?(\d+(?:[.,]\d+)?)", re.IGNORECASE)


def _as_float(v) -> float | None:
    try:
        return None if v is None or isinstance(v, bool) else float(str(v).replace(",", "."))
    except ValueError:
        return None


def repair_warning_args(args: dict, question: str,
                        semester_gpa: float | None) -> tuple[dict, list[str]]:
    """Điền điểm tích lũy người dùng đã nói rõ, và điểm học kỳ vừa tính, nếu mô hình bỏ sót
    hoặc đặt nhầm ô. Trả (tham số mới, các thay đổi)."""
    a, notes = dict(args or {}), []
    m = _CUMULATIVE_RE.search(unicodedata.normalize("NFC", question or ""))
    cum = float(m.group(1).replace(",", ".")) if m else None
    if cum is not None and cum <= 4 and _as_float(a.get("diem_tb_tich_luy")) is None:
        a["diem_tb_tich_luy"] = cum
        notes.append(f"diem_tb_tich_luy={cum} (người dùng nói \"tích lũy\")")
        hk = _as_float(a.get("diem_tb_hoc_ky"))
        if hk is not None and abs(hk - cum) < 1e-9:       # đặt nhầm điểm tích lũy vào ô học kỳ
            a["diem_tb_hoc_ky"] = semester_gpa
            notes.append(f"diem_tb_hoc_ky={semester_gpa} (không phải điểm tích lũy)")
    if _as_float(a.get("diem_tb_hoc_ky")) is None and semester_gpa is not None:
        a["diem_tb_hoc_ky"] = semester_gpa
        notes.append(f"diem_tb_hoc_ky={semester_gpa} (kết quả calculate_gpa)")
    return a, notes


# Công cụ trả bi_canh_bao = null (thiếu dữ liệu) nhưng mô hình vẫn kết luận "chưa bị cảnh báo".
_NO_WARNING_RE = re.compile(r"[^.!?\n]*\b(?:chưa|không)\s+bị\s+cảnh\s+báo[^.!?\n]*[.!?]?",
                            re.IGNORECASE)
UNDECIDED_SENTENCE = "Chưa đủ thông tin để kết luận có bị cảnh báo học tập hay không."


# Chữ chỉ có trong tiếng Việt (có dấu). Câu trả lời dài mà gần như không có chữ nào như vậy
# thì nhiều khả năng mô hình đã trôi sang tiếng Anh (gặp khi kết quả công cụ là JSON dài).
_VI_CHARS = set("ăâđêôơưàáạảãằắặẳẵầấậẩẫèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹ")


def looks_not_vietnamese(text: str) -> bool:
    words = re.findall(r"[^\W\d_]+", (text or "").lower())
    if len(words) < 12:
        return False
    vi = sum(1 for w in words if any(ch in _VI_CHARS for ch in w))
    return vi / len(words) < 0.15


def fix_undecided_warning(answer: str) -> str:
    return _NO_WARNING_RE.sub(UNDECIDED_SENTENCE, answer, count=1) if answer else answer


def _requested_section(call: ToolCall) -> int | None:
    try:
        return int((call.arguments or {}).get("section_id"))
    except (TypeError, ValueError):
        return None        # để registry báo lỗi tham số như bình thường


def _transcript(history: list[dict]) -> str:
    """Lịch sử dạng văn bản cho bước viết lại câu hỏi (câu trả lời cũ cắt ngắn)."""
    lines = []
    for m in history[-2 * HISTORY_TURNS:]:
        if m.get("role") == "user" and m.get("content"):
            lines.append("Người dùng: " + _short(m["content"], HISTORY_MAX_CHARS))
        elif m.get("role") == "assistant" and m.get("content"):
            text = _short(m["content"], CONDENSE_ANSWER_CHARS)
            note = _history_note(m.get("tool_calls"))
            lines.append("Trợ lý: " + text + ("\n" + note if note else ""))
    return "\n".join(lines)


def _clean_condensed(text: str, question: str) -> str:
    """Lấy câu hỏi từ đầu ra của bước viết lại; hỏng thì dùng câu gốc."""
    t = (text or "").strip().strip('"\'“”').strip()
    t = re.sub(r"^(?:câu hỏi(?: mới)?(?: đã viết lại)?|viết lại)\s*:\s*", "", t, flags=re.I)
    t = t.split("\n")[0].strip().strip('"“”')
    # quá dài/rỗng => mô hình đã trả lời thay vì viết lại
    if not t or len(t) > max(250, 3 * len(question)):
        return question
    return t


class Agent:
    def __init__(self, llm: ChatModel, registry: ToolRegistry,
                 max_steps: int = MAX_STEPS, auto_search: bool = AUTO_SEARCH,
                 system_prompt: str = SYSTEM_PROMPT, condense: bool = CONDENSE_QUESTION):
        self.llm = llm
        self.registry = registry
        self.max_steps = max_steps
        self.auto_search = auto_search
        self.system_prompt = system_prompt
        self.condense = condense

    def condense_question(self, question: str, history: list[dict] | None) -> str:
        """Câu hỏi nối tiếp -> câu hỏi đầy đủ. Không có lịch sử / câu xã giao thì giữ nguyên."""
        transcript = _transcript(history or [])
        if not transcript or is_small_talk(question):
            return question
        prompt = CONDENSE_PROMPT.format(transcript=transcript, question=question)
        reply = self.llm.chat([{"role": "user", "content": prompt}], None)
        return _clean_condensed(reply.content, question)

    # ------------------------------------------------------------
    def _build_messages(self, question: str, history: list[dict] | None) -> list[dict]:
        msgs = [{"role": "system", "content": self.system_prompt}]
        for m in (history or [])[-2 * HISTORY_TURNS:]:
            if m.get("role") not in ("user", "assistant") or not m.get("content"):
                continue
            content = m["content"]
            note = _history_note(m.get("tool_calls")) if m["role"] == "assistant" else ""
            if note:   # ghi chú đặt cuối nhưng không bị cắt mất khi câu trả lời dài
                # -3: phần " …" do _short thêm vào và dấu xuống dòng
                content = _short(content, HISTORY_MAX_CHARS - len(note) - 3) + "\n" + note
            else:
                content = _short(content, HISTORY_MAX_CHARS)
            msgs.append({"role": m["role"], "content": content})
        msgs.append({"role": "user", "content": question})
        return msgs

    def _should_auto_search(self, question: str, grounded: bool, done: bool) -> bool:
        """grounded = đã có ít nhất một tool chạy thành công trong câu hỏi này."""
        return (self.auto_search and not done and not grounded
                and "search_handbook" in self.registry
                and not is_small_talk(question))

    # ------------------------------------------------------------
    def stream(self, question: str, history: list[dict] | None = None) -> Iterator[AgentEvent]:
        t0 = time.time()
        llm_calls = 0
        original = question
        if self.condense and history:
            question = self.condense_question(original, history)
            llm_calls += 1
            if question != original:
                yield AgentEvent("rewrite", {"original": original, "question": question})
            history_for_model = None      # agent chỉ thấy câu hỏi đã viết lại
        else:
            history_for_model = history
        messages = self._build_messages(question, history_for_model)
        schemas = self.registry.schemas()
        known = set(self.registry.names)
        tools_used: list[str] = []          # tool chạy thành công
        tools_failed: list[str] = []        # tool không tồn tại / sai tham số / lỗi
        ok_calls: list[dict] = []           # lời gọi thành công, gửi kèm lịch sử lượt sau
        sources: dict[str, dict] = {}
        seen_calls: set[str] = set()
        found_sections: set[int] = set()    # section_id có trong kết quả search_handbook
        semester_gpa = None                  # gpa4 của lần calculate_gpa gần nhất
        warning_state = "chưa gọi"           # bi_canh_bao của lần check_academic_warning cuối
        # văn bản làm "bằng chứng" cho tham số của công cụ tính toán
        evidence = [question, original] + [_transcript(history or [])]
        auto_done = False
        answer = None

        for step in range(1, self.max_steps + 1):
            yield AgentEvent("step", {"step": step})
            reply = self.llm.chat(messages, schemas)
            llm_calls += 1
            calls = reply.tool_calls or parse_text_tool_calls(reply.content, known)
            assistant_text = "" if (calls and not reply.tool_calls) else reply.content

            if not calls:
                grounded = any(t not in NON_GROUNDING_TOOLS for t in tools_used)
                if self._should_auto_search(question, grounded, auto_done):
                    auto_done = True
                    calls = [ToolCall("search_handbook", {"query": question})]
                    assistant_text = ""    # bỏ câu trả lời chưa có căn cứ
                    why = ("chưa gọi công cụ nào thành công" if tools_failed and not tools_used
                           else "chưa tra sổ tay")
                    yield AgentEvent("guardrail", {
                        "step": step,
                        "message": f"Mô hình định trả lời khi {why}, "
                                   "agent tự động gọi search_handbook."})
                else:
                    answer = reply.content
                    break
            elif assistant_text:
                # Mô hình vừa "nghĩ" vừa gọi tool (một số model có in suy nghĩ ra)
                yield AgentEvent("step", {"step": step, "thought": _short(assistant_text)})

            calls = calls[:MAX_CALLS_PER_STEP]
            messages.append({"role": "assistant", "content": assistant_text,
                             "tool_calls": [{"function": {"name": c.name,
                                                          "arguments": c.arguments}}
                                            for c in calls]})
            for c in calls:
                yield AgentEvent("tool_call", {"step": step, "name": c.name,
                                               "arguments": c.arguments})
                if c.name == "check_academic_warning":
                    fixed, notes = repair_warning_args(c.arguments, question, semester_gpa)
                    if notes:
                        c = ToolCall(c.name, fixed)
                        yield AgentEvent("guardrail", {
                            "step": step, "message": "Sửa tham số check_academic_warning: "
                                                     + "; ".join(notes)})
                key = f"{c.name}:{json.dumps(c.arguments, sort_keys=True, ensure_ascii=False)}"
                bad = (ungrounded_args(c.arguments, "\n".join(evidence))
                       if c.name in GROUNDED_ARG_TOOLS else {})
                section = _requested_section(c) if c.name == "read_section" else None
                if key in seen_calls:
                    out = ToolOutput(REPEATED_CALL_MSG, ok=False)
                elif section is not None and section not in found_sections:
                    out = ToolOutput(UNKNOWN_SECTION_MSG.format(
                        sid=section, found=", ".join(map(str, sorted(found_sections))) or "chưa có"),
                        ok=False)
                    tools_failed.append(c.name)
                    yield AgentEvent("guardrail", {
                        "step": step, "message": f"Chặn read_section({section}): mục này không "
                                                 "có trong kết quả tìm kiếm."})
                elif bad:
                    detail = "; ".join(f"{k}={v}" for k, v in bad.items())
                    given = ", ".join(_NUM_RE.findall(question)) or "không có"
                    out = ToolOutput(UNGROUNDED_ARGS_MSG.format(detail=detail, given=given),
                                     ok=False)
                    tools_failed.append(c.name)
                    yield AgentEvent("guardrail", {
                        "step": step, "message": f"Chặn {c.name}: số liệu không có trong câu "
                                                 f"hỏi ({detail})."})
                else:
                    seen_calls.add(key)
                    out = self.registry.execute(c.name, c.arguments)
                    if out.ok:
                        tools_used.append(c.name)
                        ok_calls.append({"name": c.name, "arguments": c.arguments})
                    else:
                        tools_failed.append(c.name)
                for h in out.data.get("hits", []):
                    hid = h.get("id") or f"{h.get('page')}:{h.get('text', '')[:40]}"
                    if hid not in sources or h.get("used"):
                        sources[hid] = h
                yield AgentEvent("tool_result", {
                    "step": step, "name": c.name, "ok": out.ok,
                    "elapsed": round(out.elapsed, 2), "preview": _short(out.content, 600),
                    "n_hits": len(out.data.get("hits", []))})
                content = out.content
                if out.ok and c.name in ("calculate_gpa", "check_academic_warning"):
                    try:
                        parsed = json.loads(content)
                    except ValueError:
                        parsed = {}
                    if c.name == "calculate_gpa":
                        semester_gpa = parsed.get("gpa4", semester_gpa)
                    else:
                        warning_state = parsed.get("bi_canh_bao")
                if out.ok and c.name == "search_handbook":
                    found_sections |= {int(x) for x in _SECTION_ID_RE.findall(content)}
                if out.ok and c.name not in EVIDENCE_EXCLUDED_TOOLS:
                    evidence.append(content)
                if len(content) > MAX_TOOL_CHARS:
                    content = content[:MAX_TOOL_CHARS] + "\n... (đã cắt bớt)"
                messages.append({"role": "tool", "tool_name": c.name, "content": content})

        if answer is None:   # hết số bước mà mô hình vẫn muốn gọi tool
            yield AgentEvent("guardrail", {"message": f"Đã đạt giới hạn {self.max_steps} "
                                                      "bước, yêu cầu mô hình trả lời ngay."})
            messages.append({"role": "user", "content": FORCE_ANSWER_PROMPT})
            answer = self.llm.chat(messages, None).content
            llm_calls += 1

        if answer and looks_not_vietnamese(answer):
            yield AgentEvent("guardrail", {"message": "Mô hình trả lời không phải tiếng Việt, "
                                                      "yêu cầu viết lại bằng tiếng Việt."})
            retry = self.llm.chat(messages + [{"role": "assistant", "content": answer},
                                              {"role": "user", "content": TRANSLATE_PROMPT}], None)
            llm_calls += 1
            if retry.content and not looks_not_vietnamese(retry.content):
                answer = retry.content
        if warning_state is None:      # công cụ nói chưa đủ dữ liệu -> không được kết luận "không bị"
            answer = fix_undecided_warning(answer or "")
        answer = clean_answer(answer or "") or "Xin lỗi, mình chưa tạo được câu trả lời. Hãy thử hỏi lại."
        yield AgentEvent("answer", {"content": answer})
        yield AgentEvent("done", {
            "tools_used": tools_used,
            "tools_failed": tools_failed,
            "tool_calls": ok_calls,
            "sources": sorted(sources.values(), key=lambda h: not h.get("used")),
            "llm_calls": llm_calls,
            "elapsed": round(time.time() - t0, 2),
            "model": getattr(self.llm, "model", "?"),
        })

    # ------------------------------------------------------------
    def run(self, question: str, history: list[dict] | None = None) -> AgentResult:
        steps, answer, done = [], "", {}
        for ev in self.stream(question, history):
            if ev.type == "answer":
                answer = ev.data["content"]
            elif ev.type == "done":
                done = ev.data
            else:
                steps.append(ev.to_dict())
        return AgentResult(answer=answer, steps=steps, tools_used=done.get("tools_used", []),
                           sources=done.get("sources", []), llm_calls=done.get("llm_calls", 0),
                           elapsed=done.get("elapsed", 0.0), model=done.get("model", "?"),
                           tools_failed=done.get("tools_failed", []),
                           tool_calls=done.get("tool_calls", []))
