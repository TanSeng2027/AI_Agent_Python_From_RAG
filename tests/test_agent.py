"""Kiểm thử vòng lặp agent bằng một LLM giả (chạy kịch bản có sẵn), không cần Ollama."""

import sys
import types
from typing import Annotated

import pytest
from pydantic import Field

from agent import Agent, ChatReply, ToolCall, ToolOutput, ToolRegistry
from agent.core import is_small_talk
from agent.llm import parse_text_tool_calls
from agent.tools import SEARCH_REMINDER, registry as default_registry


class FakeLLM:
    """Trả lần lượt các ChatReply đã soạn sẵn và ghi lại mọi lần được gọi."""
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        return self.replies.pop(0) if self.replies else ChatReply("hết kịch bản")


def make_registry(search_text="[1] [Nguồn: Điều 12, trang 21; section_id=7]\nĐiểm TB dưới 1,0..."):
    reg = ToolRegistry()
    calls = []

    @reg.tool
    def search_handbook(query: Annotated[str, Field(description="câu hỏi")]) -> ToolOutput:
        """Tra sổ tay."""
        calls.append(query)
        return ToolOutput(search_text, data={"hits": [
            {"id": "c1", "text": "Điểm TB dưới 1,0", "page": 21, "used": True}]})

    @reg.tool
    def add(a: int, b: int = 0) -> int:
        """Cộng hai số."""
        return a + b

    reg.search_calls = calls
    return reg


# ------------------------------------------------------------ registry
def test_schema_generated_from_type_hints():
    reg = make_registry()
    schema = {s["function"]["name"]: s["function"] for s in reg.schemas()}
    add = schema["add"]["parameters"]
    assert add["required"] == ["a"]
    assert add["properties"]["a"]["type"] == "integer"
    assert schema["search_handbook"]["parameters"]["properties"]["query"]["description"] == "câu hỏi"


def test_default_tools_have_flat_schemas():
    names = default_registry.names
    assert {"search_handbook", "calculate_gpa", "check_academic_warning", "calculator"} <= set(names)
    text = str(default_registry.schemas())
    assert "$ref" not in text and "$defs" not in text


def test_execute_coerces_and_reports_errors():
    reg = make_registry()
    assert reg.execute("add", {"a": "2", "b": 3}).content == "5"
    bad = reg.execute("add", {"b": 1})
    assert not bad.ok and "a" in bad.content
    assert not reg.execute("khong_co", {}).ok


def test_tool_without_docstring_rejected():
    reg = ToolRegistry()
    with pytest.raises(ValueError):
        reg.add(lambda x: x)


# ------------------------------------------------------------ vòng lặp agent
def test_agent_calls_tool_then_answers():
    reg = make_registry()
    llm = FakeLLM([ChatReply(tool_calls=[ToolCall("search_handbook", {"query": "cảnh báo"})]),
                   ChatReply("Bị cảnh báo nếu điểm TB dưới 1,0 (Điều 12, trang 21).")])
    res = Agent(llm, reg).run("Khi nào bị cảnh báo học vụ?")
    assert res.answer.startswith("Bị cảnh báo")
    assert res.tools_used == ["search_handbook"]
    assert res.llm_calls == 2
    assert res.sources and res.sources[0]["page"] == 21
    # lần gọi LLM thứ 2 phải nhìn thấy kết quả tool
    last = llm.calls[1]["messages"]
    assert last[-2]["tool_calls"][0]["function"]["name"] == "search_handbook"
    assert last[-1]["role"] == "tool" and "Điều 12" in last[-1]["content"]
    assert llm.calls[0]["tools"]                      # có gửi danh sách tool


def test_multi_step_chain():
    reg = make_registry()
    llm = FakeLLM([ChatReply(tool_calls=[ToolCall("add", {"a": 2, "b": 3})]),
                   ChatReply(tool_calls=[ToolCall("add", {"a": 5, "b": 10})]),
                   ChatReply("Kết quả là 15.")])
    events = list(Agent(llm, reg).stream("2+3 rồi cộng 10"))
    types_ = [e.type for e in events]
    assert types_.count("tool_call") == 2 and types_[-2:] == ["answer", "done"]
    assert events[-1].data["tools_used"] == ["add", "add"]


def test_guardrail_auto_search_when_model_skips_tools():
    reg = make_registry()
    llm = FakeLLM([ChatReply("Bịa: dưới 2,0 là bị cảnh báo."),
                   ChatReply("Theo sổ tay: dưới 1,0 (Điều 12, trang 21).")])
    res = Agent(llm, reg).run("Khi nào bị cảnh báo học vụ?")
    assert reg.search_calls == ["Khi nào bị cảnh báo học vụ?"]
    assert "Theo sổ tay" in res.answer
    assert any(s["type"] == "guardrail" for s in res.steps)
    # câu trả lời bịa không được gửi lại cho LLM
    assert all("Bịa" not in str(m) for m in llm.calls[1]["messages"])


def test_no_auto_search_for_small_talk_or_when_disabled():
    reg = make_registry()
    assert Agent(FakeLLM([ChatReply("Chào bạn!")]), reg).run("Xin chào").answer == "Chào bạn!"
    assert Agent(FakeLLM([ChatReply("5")]), reg, auto_search=False).run("2+3?").answer == "5"
    assert reg.search_calls == []


def test_text_tool_call_fallback():
    reg = make_registry()
    llm = FakeLLM([ChatReply('<tool_call>{"name": "add", "arguments": {"a": 1, "b": 1}}</tool_call>'),
                   ChatReply("Bằng 2.")])
    res = Agent(llm, reg).run("1+1?")
    assert res.tools_used == ["add"] and res.answer == "Bằng 2."


def test_parse_text_tool_calls_ignores_normal_answers():
    known = {"add"}
    assert parse_text_tool_calls("Điểm 7,8 là B+.", known) == []
    assert parse_text_tool_calls('{"name": "khac", "arguments": {}}', known) == []
    calls = parse_text_tool_calls('```json\n{"name": "add", "arguments": "{\\"a\\": 4}"}\n```', known)
    assert calls == [ToolCall("add", {"a": 4})]


def test_repeated_call_is_blocked():
    reg = make_registry()
    same = ChatReply(tool_calls=[ToolCall("search_handbook", {"query": "x"})])
    llm = FakeLLM([same, same, ChatReply("Xong.")])
    res = Agent(llm, reg).run("hỏi x")
    assert reg.search_calls == ["x"]                 # chỉ chạy thật 1 lần
    results = [s for s in res.steps if s["type"] == "tool_result"]
    assert results[1]["data"]["ok"] is False


def test_max_steps_forces_final_answer():
    reg = make_registry()
    llm = FakeLLM([ChatReply(tool_calls=[ToolCall("add", {"a": i})]) for i in range(3)]
                  + [ChatReply("Trả lời sau khi bị ép.")])
    res = Agent(llm, reg, max_steps=3).run("lặp mãi")
    assert res.answer == "Trả lời sau khi bị ép."
    assert llm.calls[-1]["tools"] is None            # lần cuối không cho gọi tool nữa


def test_history_is_trimmed_and_passed():
    reg = make_registry()
    llm = FakeLLM([ChatReply("ok")])
    history = [{"role": "user", "content": f"q{i}"} if i % 2 == 0 else
               {"role": "assistant", "content": f"a{i}"} for i in range(10)]
    Agent(llm, reg, auto_search=False, condense=False).run("Thế còn năm 2?", history)
    msgs = llm.calls[0]["messages"]
    assert msgs[0]["role"] == "system" and msgs[-1]["content"] == "Thế còn năm 2?"
    assert len(msgs) == 1 + 6 + 1                    # 3 lượt gần nhất


# ------------------------------------------------------------ tool tra sổ tay (rag_core giả)
@pytest.fixture
def fake_rag(monkeypatch):
    hit = {"id": "c5", "text": "Điều 12. Xử lý kết quả học tập ...", "page": 21, "page_end": 21,
           "section": "Điều 12. Xử lý kết quả học tập", "doc": "QUY CHẾ ĐÀO TẠO",
           "section_id": 7, "chunk_idx": 5, "score": 0.71, "expanded": False, "used": True}
    mod = types.SimpleNamespace(
        NOT_FOUND_MSG="Sổ tay không đề cập nội dung này.",
        index_size=lambda: 100,
        gather_context=lambda q, k=5: (([hit], [hit]) if "cảnh báo" in q else ([], [])),
        get_section=lambda sid: [dict(hit)] if sid == 7 else [],
        list_documents=lambda: [("QUY CHẾ ĐÀO TẠO", 12)],
        page_label=lambda h: f"trang {h['page']}",
        source_label=lambda h: h["section"],
        merge_context=lambda ctx: [dict(h) for h in ctx],
    )
    monkeypatch.setitem(sys.modules, "rag_core", mod)
    return mod


def test_search_handbook_tool(fake_rag):
    out = default_registry.execute("search_handbook", {"query": "cảnh báo học vụ"})
    assert out.ok and "section_id=7" in out.content and "trang 21" in out.content
    assert out.data["hits"][0]["page_label"] == "trang 21"
    miss = default_registry.execute("search_handbook", {"query": "vé xe buýt"})
    assert "Sổ tay không đề cập" in miss.content


def test_read_section_and_list_documents(fake_rag):
    assert "Điều 12" in default_registry.execute("read_section", {"section_id": 7}).content
    assert not default_registry.execute("read_section", {"section_id": 99}).ok
    assert "QUY CHẾ ĐÀO TẠO" in default_registry.execute("list_documents", {}).content


def test_search_without_index(fake_rag, monkeypatch):
    monkeypatch.setattr(fake_rag, "index_size", lambda: 0)
    out = default_registry.execute("search_handbook", {"query": "cảnh báo"})
    assert not out.ok and "chỉ mục" in out.content


# ------------------------------------------------------------ các lỗi đã sửa (v3.1)
def test_guardrail_not_bypassed_by_unknown_or_failed_tool():
    """Gọi tool bịa tên rồi trả lời luôn -> vẫn phải tự tra sổ tay (trước đây bị lọt)."""
    reg = make_registry()
    llm = FakeLLM([ChatReply(tool_calls=[ToolCall("tra_cuu", {"q": "học phí"})]),
                   ChatReply("Học phí là 10 triệu (bịa)."),
                   ChatReply("Theo sổ tay ... (Điều 12, trang 21).")])
    res = Agent(llm, reg).run("Học phí mỗi tín chỉ bao nhiêu?")
    assert reg.search_calls == ["Học phí mỗi tín chỉ bao nhiêu?"]
    assert res.answer.startswith("Theo sổ tay")
    assert res.tools_used == ["search_handbook"] and res.tools_failed == ["tra_cuu"]
    guard = [s for s in res.steps if s["type"] == "guardrail"]
    assert guard and "thành công" in guard[0]["data"]["message"]


def test_tool_with_bad_arguments_counts_as_failed():
    reg = make_registry()
    llm = FakeLLM([ChatReply(tool_calls=[ToolCall("add", {"b": 1})]),     # thiếu tham số a
                   ChatReply(tool_calls=[ToolCall("add", {"a": 2, "b": 1})]),
                   ChatReply("Bằng 3.")])
    res = Agent(llm, reg).run("2+1?")
    assert res.tools_used == ["add"] and res.tools_failed == ["add"]
    assert res.tool_calls == [{"name": "add", "arguments": {"a": 2, "b": 1}}]
    assert reg.search_calls == []                    # đã có tool thành công -> không tự tra


def test_successful_calculation_tool_is_enough_grounding():
    reg = make_registry()
    llm = FakeLLM([ChatReply(tool_calls=[ToolCall("add", {"a": 1, "b": 1})]),
                   ChatReply("Bằng 2.")])
    assert Agent(llm, reg).run("1+1?").answer == "Bằng 2."
    assert reg.search_calls == []


@pytest.mark.parametrize("q", ["Xin chào", "chào bạn!", "Cảm ơn bạn nhiều nhé",
                               "Xin chào, bạn là ai?", "bạn làm được gì?", "ok"])
def test_small_talk_detected(q):
    assert is_small_talk(q)


@pytest.mark.parametrize("q", ["Hiện tại học phí bao nhiêu?", "hi, điểm 7 là điểm gì?",
                               "ok vậy khi nào bị cảnh báo?", "Chào bạn, học bổng loại giỏi cần gì?"])
def test_real_questions_not_small_talk(q):
    assert not is_small_talk(q)


def test_history_carries_previous_tool_calls():
    reg = make_registry()
    llm = FakeLLM([ChatReply("ok")])
    history = [{"role": "user", "content": "Em được 7.5 (3 TC), năm 2, tích lũy 1.3"},
               {"role": "assistant", "content": "Em bị cảnh báo. " + "x" * 3000,
                "tool_calls": [{"name": "check_academic_warning",
                                "arguments": {"cumulative_gpa": 1.3, "study_year": 2}}]}]
    Agent(llm, reg, auto_search=False, condense=False).run("Nếu em là năm 3 thì sao?", history)
    prev = llm.calls[0]["messages"][2]["content"]
    assert prev.startswith("Em bị cảnh báo")
    assert '"cumulative_gpa": 1.3' in prev and "check_academic_warning" in prev
    assert len(prev) <= 1500                         # vẫn trong giới hạn, ghi chú không bị cắt


def test_not_found_message_in_sync_with_rag_core():
    """prompts.NOT_FOUND_MSG phải trùng rag_core.NOT_FOUND_MSG (đọc file, không import chromadb)."""
    import re
    from pathlib import Path
    from agent.prompts import NOT_FOUND_MSG
    src = (Path(__file__).resolve().parents[1] / "rag_core.py").read_text(encoding="utf-8")
    assert re.search(r'^NOT_FOUND_MSG = "(.*)"', src, re.M).group(1) == NOT_FOUND_MSG


def test_search_result_ends_with_reminder(fake_rag):
    """Kết quả tìm kiếm phải nhắc mô hình không lấy số liệu từ mục khác chủ đề."""
    out = default_registry.execute("search_handbook", {"query": "cảnh báo học vụ"})
    assert out.content.rstrip().endswith(SEARCH_REMINDER.strip()[-60:])


def test_normalize_query_maps_slang_to_handbook_terms():
    rc = pytest.importorskip("rag_core")      # cần chromadb; máy chưa cài thì bỏ qua
    assert rc.normalize_query("Điểm bao nhiêu thì bị cảnh báo học vụ?") == \
        "Điểm bao nhiêu thì bị cảnh báo học tập?"
    assert rc.normalize_query("GPA bao nhiêu thì bị Đuổi học") == \
        "điểm trung bình bao nhiêu thì bị buộc thôi học"
    assert rc.normalize_query("Học phí năm nay?") == "Học phí năm nay?"     # không đổi
    assert rc.normalize_query("gpax") == "gpax"                            # không khớp giữa từ


def test_list_documents_alone_is_not_grounding():
    """Chỉ gọi list_documents rồi trả lời -> vẫn phải tự tra sổ tay."""
    reg = make_registry()

    @reg.tool
    def list_documents() -> str:
        """Liệt kê văn bản."""
        return "- QUY CHẾ ĐÀO TẠO (từ trang 8)"

    llm = FakeLLM([ChatReply(tool_calls=[ToolCall("list_documents", {})]),
                   ChatReply("Ban cán sự lớp có nhiệm vụ: 1. Quy chế đào tạo ... (bịa)"),
                   ChatReply("Theo sổ tay ... (Điều 24, trang 70).")])
    res = Agent(llm, reg).run("Ban cán sự lớp có nhiệm vụ gì?")
    assert reg.search_calls == ["Ban cán sự lớp có nhiệm vụ gì?"]
    assert res.answer.startswith("Theo sổ tay")
    assert res.tools_used == ["list_documents", "search_handbook"]


def test_merge_context_joins_list_items_of_one_article():
    """Các chunk liền nhau của cùng một Điều được ghép thành một khối, bỏ tiền tố
    "(tiếp):" và phần chồng lấn, mỗi điểm a), b), c) một dòng."""
    rc = pytest.importorskip("rag_core")
    sec = "Điều 12. Xử lý kết quả học tập"
    pre = f"{rc._short_title(sec)} (tiếp): "
    mk = lambda idx, text, page=21: {"section_id": 14, "chunk_idx": idx, "section": sec,
                                      "doc": "QC", "page": page, "page_end": page, "text": text}
    hits = [mk(0, f"{sec} 1. Bị cảnh báo nếu vi phạm một trong các điều kiện sau:"),
            mk(1, pre + "a) Nợ quá 24 tín chỉ;"),
            mk(2, pre + "b) Điểm dưới 0,8 học kỳ đầu, dưới 1,0 các học kỳ sau;"),
            mk(3, pre + "dưới 1,0 các học kỳ sau; c) Tích lũy dưới 1,2.", page=22),   # chồng lấn
            mk(9, pre + "4. Thủ tục theo quy định.", page=22),                           # không liền kề
            {**mk(0, "Điều 13. Khác"), "section_id": 15, "section": "Điều 13. Khác"}]
    blocks = rc.merge_context(hits)
    assert len(blocks) == 2 and blocks[0]["n_chunks"] == 5
    text = blocks[0]["text"]
    assert "(tiếp)" not in text and text.count("dưới 1,0 các học kỳ sau") == 1
    assert "\na) Nợ" in text and "\nb) Điểm" in text and "\nc) Tích lũy" in text
    assert "1,2. …\n4. Thủ tục" in text               # có khoảng trống giữa chunk 3 và 9
    assert text.startswith("Điều 12. Xử lý")            # không tách "Điều 12."
    assert rc.page_label(blocks[0]) == "trang 21-22"


# ------------------------------------------------------------ nguồn gốc tham số
from agent.core import ungrounded_args  # noqa: E402


def test_ungrounded_args_detects_invented_numbers():
    q = "Học kỳ đầu mình được điểm trung bình 0,75 thì sao?"
    assert ungrounded_args({"diem_tb_hoc_ky": 0.75, "hoc_ky_dau": True}, q) == {}
    assert ungrounded_args({"nam_thu": 1}, q) == {}                 # "học kỳ đầu" -> 1
    assert ungrounded_args({"nam_thu": 4}, q) == {"nam_thu": [4.0]}
    # 0 và None nghĩa là "không có", luôn hợp lệ; chuỗi điểm chữ không kiểm tra
    assert ungrounded_args({"tin_chi_no_dong": 0, "x": None, "s": "B+"}, q) == {}
    bad = ungrounded_args({"scores": [7.0, 8.5, 0.75]}, q)
    assert bad == {"scores": [7.0, 8.5]}
    assert ungrounded_args({"nam_thu": 2}, "sinh viên năm hai") == {}
    assert ungrounded_args({"score": "7.8"}, "7,8 điểm") == {}


def make_calc_registry():
    reg = make_registry()
    seen = []

    @reg.tool
    def check_academic_warning(diem_tb_hoc_ky: float | None = None,
                               nam_thu: int | None = None) -> dict:
        """Xét cảnh báo."""
        seen.append((diem_tb_hoc_ky, nam_thu))
        return {"bi_canh_bao": diem_tb_hoc_ky is not None and diem_tb_hoc_ky < 0.8}

    @reg.tool
    def calculate_gpa(scores: list[float]) -> dict:
        """Tính điểm TB."""
        return {"diem_tb": 0.9}

    reg.warning_calls = seen
    return reg


def test_invented_argument_is_blocked_then_model_retries():
    reg = make_calc_registry()
    llm = FakeLLM([
        ChatReply(tool_calls=[ToolCall("check_academic_warning",
                                       {"diem_tb_hoc_ky": 0.75, "nam_thu": 4})]),
        ChatReply(tool_calls=[ToolCall("check_academic_warning", {"diem_tb_hoc_ky": 0.75})]),
        ChatReply("Bạn bị cảnh báo học tập.")])
    events = list(Agent(llm, reg).stream("Học kỳ này mình được 0,75 có bị cảnh báo không?"))
    assert reg.warning_calls == [(0.75, None)]                     # lần bịa không được chạy
    assert any(e.type == "guardrail" and "nam_thu" in e.data["message"] for e in events)
    first_tool_msg = llm.calls[1]["messages"][-1]
    assert not first_tool_msg["content"].find("KHÔNG tự đặt ra") < 0
    done = events[-1].data
    assert done["tools_used"] == ["check_academic_warning"]
    assert done["tools_failed"] == ["check_academic_warning"]


def test_numbers_from_previous_calculation_and_history_are_grounded():
    reg = make_calc_registry()
    # 0.9 có trong kết quả calculate_gpa ở bước trước -> được dùng tiếp
    llm = FakeLLM([ChatReply(tool_calls=[ToolCall("calculate_gpa", {"scores": [1.5]})]),
                   ChatReply(tool_calls=[ToolCall("check_academic_warning",
                                                  {"diem_tb_hoc_ky": 0.9})]),
                   ChatReply("Chưa bị cảnh báo.")])
    Agent(llm, reg).run("Mình được 1,5 điểm một môn, có bị cảnh báo không?")
    assert reg.warning_calls == [(0.9, None)]
    # số có trong lịch sử hội thoại cũng hợp lệ
    reg2 = make_calc_registry()
    history = [{"role": "user", "content": "Mình là sinh viên năm 3"},
               {"role": "assistant", "content": "Chào bạn."}]
    llm2 = FakeLLM([ChatReply(tool_calls=[ToolCall("check_academic_warning",
                                                   {"diem_tb_hoc_ky": 0.75, "nam_thu": 3})]),
                    ChatReply("ok")])
    Agent(llm2, reg2, condense=False).run("Học kỳ này 0,75 thì sao?", history=history)
    assert reg2.warning_calls == [(0.75, 3)]


def test_search_results_do_not_count_as_evidence():
    reg = make_calc_registry()   # kết quả tra cứu có "1,0" nhưng người dùng không nói 1,0
    llm = FakeLLM([ChatReply(tool_calls=[ToolCall("search_handbook", {"query": "cảnh báo"})]),
                   ChatReply(tool_calls=[ToolCall("check_academic_warning",
                                                  {"diem_tb_hoc_ky": 1.0})]),
                   ChatReply("Bạn cho mình biết điểm trung bình học kỳ nhé.")])
    Agent(llm, reg).run("Mình có bị cảnh báo không?")
    assert reg.warning_calls == []


def test_clean_answer_drops_meta_sentences():
    from agent.core import clean_answer
    a = "Sổ tay không đề cập nội dung này. Tôi sẽ gọi lại công cụ để thử từ khoá khác."
    assert clean_answer(a) == "Sổ tay không đề cập nội dung này."
    assert clean_answer("Bạn bị cảnh báo (Điều 12).") == "Bạn bị cảnh báo (Điều 12)."


# ------------------------------------------------------------ viết lại câu hỏi nối tiếp
HISTORY_78 = [{"role": "user", "content": "7,8 điểm quy ra thang 4 là bao nhiêu?"},
              {"role": "assistant", "content": "7,8 là B+, thang 4 là 3,5.",
               "tool_calls": [{"name": "convert_grade", "arguments": {"score": "7.8"}},
                              {"name": "search_handbook", "arguments": {"query": "quy đổi"}}]}]


def test_follow_up_is_rewritten_and_history_not_sent_to_agent():
    reg = make_registry()
    llm = FakeLLM([ChatReply("6,5 điểm thang 10 quy ra thang 4 là bao nhiêu?"),
                   ChatReply("ok")])
    events = list(Agent(llm, reg, auto_search=False).stream("Còn 6,5 điểm thì sao?", HISTORY_78))
    prompt = llm.calls[0]["messages"][0]["content"]          # lời gọi viết lại câu hỏi
    assert llm.calls[0]["tools"] is None
    assert "Còn 6,5 điểm thì sao?" in prompt and "7,8 là B+" in prompt
    assert "convert_grade" in prompt and "search_handbook" not in prompt   # ghi chú chỉ tính toán
    msgs = llm.calls[1]["messages"]                           # agent: không có lịch sử
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[1]["content"] == "6,5 điểm thang 10 quy ra thang 4 là bao nhiêu?"
    rw = [e for e in events if e.type == "rewrite"]
    assert rw and rw[0].data["original"] == "Còn 6,5 điểm thì sao?"
    assert events[-1].data["llm_calls"] == 2


@pytest.mark.parametrize("raw,expected", [
    ('Câu hỏi đã viết lại: "Điểm 6,5 quy ra thang 4?"', "Điểm 6,5 quy ra thang 4?"),
    ("", "Còn 6,5 thì sao?"),
    ("Điểm 6,5 là C+. " * 30, "Còn 6,5 thì sao?"),             # mô hình trả lời luôn -> bỏ
])
def test_clean_condensed(raw, expected):
    from agent.core import _clean_condensed
    assert _clean_condensed(raw, "Còn 6,5 thì sao?") == expected


def test_no_rewrite_without_history_or_for_small_talk():
    reg = make_registry()
    llm = FakeLLM([ChatReply("chào bạn")])
    Agent(llm, reg).run("Cảm ơn bạn nhiều nhé", HISTORY_78)
    assert len(llm.calls) == 1 and llm.calls[0]["tools"]       # không có bước viết lại


def test_numbers_in_history_still_ground_arguments_after_rewrite():
    reg = make_calc_registry()
    history = [{"role": "user", "content": "Mình là sinh viên năm 3"},
               {"role": "assistant", "content": "Chào bạn."}]
    llm = FakeLLM([ChatReply("Học kỳ này 0,75 thì có bị cảnh báo không?"),
                   ChatReply(tool_calls=[ToolCall("check_academic_warning",
                                                  {"diem_tb_hoc_ky": 0.75, "nam_thu": 3})]),
                   ChatReply("ok")])
    Agent(llm, reg).run("Học kỳ này 0,75 thì sao?", history=history)
    assert reg.warning_calls == [(0.75, 3)]


def test_clean_answer_drops_copied_history_note():
    from agent.core import clean_answer
    a = 'Xếp loại xuất sắc từ 3,6 (Điều 11). (Số liệu đã dùng ở lượt này: convert_grade({"score": "7.8"}))'
    assert clean_answer(a) == "Xếp loại xuất sắc từ 3,6 (Điều 11)."


def test_read_section_only_for_sections_found_by_search():
    reg = make_registry()
    read = []

    @reg.tool
    def read_section(section_id: int) -> str:
        """Đọc trọn một Điều."""
        read.append(section_id)
        return f"Điều {section_id} ..."

    llm = FakeLLM([ChatReply(tool_calls=[ToolCall("read_section", {"section_id": 123})]),
                   ChatReply(tool_calls=[ToolCall("search_handbook", {"query": "học bổng"})]),
                   ChatReply(tool_calls=[ToolCall("read_section", {"section_id": 7})]),
                   ChatReply("Điều kiện học bổng là ... (Điều 12, trang 21)")])
    events = list(Agent(llm, reg).stream("Điều kiện học bổng là gì?"))
    assert read == [7]                                    # 123 do mô hình tự nghĩ ra bị chặn
    assert "search_handbook trước" in llm.calls[1]["messages"][-1]["content"]
    assert events[-1].data["tools_used"] == ["search_handbook", "read_section"]


# ------------------------------------------------------------ sửa tham số xét cảnh báo
def test_repair_warning_args_moves_cumulative_out_of_semester_slot():
    from agent.core import repair_warning_args
    q = "Em được 7.5 môn 3 tín chỉ... Em là sinh viên năm 2, điểm tích lũy 1.3. Có bị cảnh báo không?"
    fixed, notes = repair_warning_args({"diem_tb_hoc_ky": 1.3, "nam_thu": 2}, q, 1.22)
    assert fixed == {"diem_tb_hoc_ky": 1.22, "diem_tb_tich_luy": 1.3, "nam_thu": 2} and notes
    # đã đúng thì giữ nguyên
    ok = {"diem_tb_hoc_ky": 0.9, "diem_tb_tich_luy": 1.5}
    assert repair_warning_args(ok, "học kỳ này 0,9, tích lũy 1,5", None) == (ok, [])
    # "tích lũy 45 tín chỉ" không phải điểm
    assert repair_warning_args({"diem_tb_hoc_ky": 2.0}, "đã tích lũy 45 tín chỉ", None)[1] == []


def test_fix_undecided_warning():
    from agent.core import UNDECIDED_SENTENCE, fix_undecided_warning
    a = "Em chưa bị cảnh báo học vụ. Tuy nhiên cần thêm thông tin."
    assert fix_undecided_warning(a) == UNDECIDED_SENTENCE + " Tuy nhiên cần thêm thông tin."


def test_agent_repairs_args_and_blocks_wrong_conclusion():
    reg = make_registry()
    got = []

    @reg.tool
    def calculate_gpa(scores: list[float], credits: list[int]) -> dict:
        """Tính điểm TB."""
        return {"gpa4": 1.22}

    @reg.tool
    def check_academic_warning(diem_tb_hoc_ky: float | None = None,
                               diem_tb_tich_luy: float | None = None,
                               nam_thu: int | None = None) -> dict:
        """Xét cảnh báo."""
        got.append((diem_tb_hoc_ky, diem_tb_tich_luy, nam_thu))
        return {"bi_canh_bao": None}

    llm = FakeLLM([
        ChatReply(tool_calls=[ToolCall("calculate_gpa", {"scores": [7.5, 4.2], "credits": [3, 2]})]),
        ChatReply(tool_calls=[ToolCall("check_academic_warning", {"diem_tb_hoc_ky": 1.3, "nam_thu": 2})]),
        ChatReply("Em chưa bị cảnh báo học vụ. Cho mình biết thêm số tín chỉ nợ.")])
    res = Agent(llm, reg).run("Em được 7.5 (3 tín chỉ), 4.2 (2 tín chỉ), năm 2, điểm tích lũy 1.3. "
                              "Em có bị cảnh báo không?")
    assert got == [(1.22, 1.3, 2)]
    assert "chưa bị cảnh báo" not in res.answer and res.answer.startswith("Chưa đủ thông tin")


def test_non_vietnamese_answer_is_rewritten():
    from agent.core import looks_not_vietnamese
    en = "The results show that you have been warned for academic probation because your average is low."
    vi = "Bạn bị cảnh báo học tập vì điểm trung bình tích lũy 1,3 dưới 1,4 của năm thứ hai (Điều 12)."
    assert looks_not_vietnamese(en) and not looks_not_vietnamese(vi)
    assert not looks_not_vietnamese("ok")                      # câu ngắn: bỏ qua
    reg = make_registry()
    llm = FakeLLM([ChatReply(tool_calls=[ToolCall("search_handbook", {"query": "cảnh báo"})]),
                   ChatReply(en), ChatReply(vi)])
    res = Agent(llm, reg).run("Em có bị cảnh báo không?")
    assert res.answer == vi and res.llm_calls == 3
    assert llm.calls[2]["tools"] is None
