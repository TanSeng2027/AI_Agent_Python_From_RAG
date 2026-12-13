"""
agent/tools.py - Các công cụ mà agent được phép gọi.

Nhóm 1 - Tra cứu sổ tay (dùng lại lõi RAG trong rag_core.py):
    search_handbook, read_section, list_documents
Nhóm 2 - Tính toán theo quy chế (hàm Python thuần, luôn chính xác):
    convert_grade, calculate_gpa, check_academic_warning
Nhóm 3 - Tiện ích:
    calculator, get_today

rag_core được import "lười" (bên trong hàm) để phần còn lại của agent
chạy/kiểm thử được mà không cần cài chromadb, sentence-transformers.
"""

from __future__ import annotations

import ast
import math
import operator
from datetime import datetime, timedelta, timezone
from typing import Annotated, Optional

from pydantic import Field

from . import academic_rules as rules
from .tool_registry import ToolOutput, ToolRegistry

registry = ToolRegistry()

SECTION_MAX_WORDS = 1200   # chặn độ dài khi đọc trọn một Điều


def _rc():
    import rag_core
    return rag_core


def _hit_for_ui(rc, h: dict) -> dict:
    base = ("id", "text", "page", "page_end", "section", "doc", "score", "expanded", "used",
            "section_id")
    ranks = ("bm25", "rank_vector", "rank_bm25", "rrf",    # chỉ có khi dùng tìm kiếm lai
             "duplicate")
    return {k: h.get(k) for k in base} | {k: h[k] for k in ranks if k in h} | {
        "page_label": rc.page_label(h)}


# ============================================================
# NHÓM 1 - TRA CỨU SỔ TAY
# ============================================================
@registry.tool
def search_handbook(
    query: Annotated[str, Field(description="Câu hỏi hoặc từ khoá cần tra, viết đầy đủ "
                                            "bằng tiếng Việt có dấu")],
    top_k: Annotated[int, Field(ge=1, le=10, description="Số đoạn tìm kiếm")] = 5,
) -> ToolOutput:
    """Tìm các đoạn liên quan trong Sổ tay sinh viên (quy chế, quy định, học phí,
    học bổng, khen thưởng, kỷ luật, thủ tục...). Luôn dùng công cụ này trước khi trả
    lời bất kỳ câu hỏi nào về quy định của trường. Kết quả có nhãn nguồn và
    section_id để đọc trọn Điều bằng read_section."""
    rc = _rc()
    if rc.index_size() == 0:
        return ToolOutput("LỖI: chưa có chỉ mục sổ tay. Người dùng cần tải PDF và lập chỉ mục.",
                          ok=False)
    context, hits = rc.gather_context(query, k=top_k)
    data = {"query": query, "hits": [_hit_for_ui(rc, h) for h in hits]}
    if not context:
        return ToolOutput(f"Không tìm thấy đoạn nào đủ liên quan tới '{query}'. "
                          "Có thể thử lại với từ khoá khác; nếu vẫn không có thì trả lời: "
                          f"\"{rc.NOT_FOUND_MSG}\"", data=data)
    # Ghép các đoạn liền nhau của cùng một Điều thành một khối (xem rag_core.merge_context)
    blocks = [f"[{i}] [Nguồn: {rc.source_label(b)}, {rc.page_label(b)}; "
              f"section_id={b.get('section_id')}]\n{b['text']}"
              for i, b in enumerate(rc.merge_context(context), start=1)]
    return ToolOutput("\n\n".join(blocks) + SEARCH_REMINDER, data=data)


# Đặt ở CUỐI kết quả (mô hình nhỏ chú ý phần cuối nhất). Lý do: tìm kiếm vector luôn trả
# về "đoạn gần nhất" kể cả khi không đúng chủ đề, và Qwen 3B hay lấy đại một con số trong
# đó. Ví dụ hỏi ngưỡng cảnh báo học tập nhưng chỉ nhận được bảng xếp loại học lực (Điều 11)
# -> trả lời sai "dưới 3,2" (thực ra là ngưỡng loại Giỏi).
SEARCH_REMINDER = ("\n\n---\nLƯU Ý: các đoạn trên là kết quả tìm kiếm gần đúng, có thể KHÔNG "
                   "chứa câu trả lời. Chỉ dùng đoạn nói ĐÚNG chủ đề câu hỏi; không lấy số liệu "
                   "từ mục khác (ví dụ bảng xếp loại học lực không phải ngưỡng cảnh báo học tập). "
                   "Nếu đoạn đúng chủ đề liệt kê nhiều điều kiện/trường hợp (a, b, c... hoặc "
                   "1, 2, 3...), phải trả lời ĐỦ TẤT CẢ các điểm, giữ nguyên từng con số. "
                   "Nếu chưa có đoạn nào trả lời trực tiếp, gọi lại search_handbook với từ khoá "
                   "khác (thuật ngữ trong quy chế) hoặc read_section với section_id phù hợp.")


@registry.tool
def read_section(
    section_id: Annotated[int, Field(description="section_id lấy từ kết quả search_handbook")],
) -> ToolOutput:
    """Đọc toàn bộ một mục/Điều trong sổ tay khi các đoạn tìm được bị thiếu ý
    (ví dụ chỉ thấy khoản 1 mà câu hỏi cần cả khoản 2, 3)."""
    rc = _rc()
    chunks = rc.get_section(section_id)
    if not chunks:
        return ToolOutput(f"LỖI: không có mục nào với section_id={section_id}.", ok=False)
    words, parts = 0, []
    for h in chunks:
        n = len(h["text"].split())
        if parts and words + n > SECTION_MAX_WORDS:
            parts.append("... (mục còn tiếp, đã cắt bớt)")
            break
        parts.append(h["text"])
        words += n
    first = dict(chunks[0], page_end=chunks[-1].get("page_end") or chunks[-1].get("page"))
    header = f"[Nguồn: {rc.source_label(first)}, {rc.page_label(first)}]"
    for h in chunks:
        h["used"] = h["expanded"] = True   # đọc trọn mục, không qua tìm kiếm vector
    return ToolOutput(header + "\n" + "\n".join(parts),
                      data={"hits": [_hit_for_ui(rc, h) for h in chunks]})


@registry.tool
def list_documents() -> str:
    """Liệt kê các văn bản (Quy chế, Quy định, Thông báo...) có trong sổ tay,
    dùng khi người dùng hỏi sổ tay gồm những gì."""
    rc = _rc()
    docs = rc.list_documents()
    if not docs:
        return "Chỉ mục không có thông tin tên văn bản."
    return "\n".join(f"- {doc} (từ trang {page})" for doc, page in docs)


# ============================================================
# NHÓM 2 - TÍNH TOÁN THEO QUY CHẾ
# ============================================================
@registry.tool
def convert_grade(
    score: Annotated[float | str, Field(
        description="MỘT điểm học phần: thang 10 (vd 7.8) hoặc điểm chữ (vd \"B+\")")],
) -> dict:
    """Quy đổi MỘT điểm học phần từ thang 10 sang điểm chữ và thang điểm 4 (hoặc điểm chữ
    sang thang 4) theo đúng bảng của quy chế. Dùng cho câu hỏi kiểu "7,8 là điểm chữ gì",
    "B+ được mấy điểm hệ 4", "điểm này có qua môn không". Không dùng calculator để quy
    đổi: quy đổi theo bảng, KHÔNG phải nhân chia tỉ lệ."""
    return rules.convert_grade(score)


@registry.tool
def calculate_gpa(
    scores: Annotated[list[float | str], Field(
        description="Điểm từng học phần, thang 10 (vd 7.5) hoặc điểm chữ (vd \"B+\")")],
    credits: Annotated[list[int], Field(
        description="Số tín chỉ tương ứng từng học phần, cùng thứ tự với scores")],
    only_passed: Annotated[bool, Field(
        description="true nếu chỉ tính học phần đạt (ước lượng điểm tích lũy)")] = False,
) -> dict:
    """Tính điểm trung bình (thang 4) có trọng số tín chỉ của NHIỀU học phần, quy đổi
    điểm chữ và xếp loại học lực đúng theo quy chế. Dùng khi người dùng cho điểm và số
    tín chỉ các môn. Chỉ quy đổi một điểm thì dùng convert_grade."""
    return rules.compute_gpa(scores, credits, only_passed)


@registry.tool
def check_academic_warning(
    diem_tb_hoc_ky: Annotated[Optional[float], Field(
        description="Điểm trung bình CỦA HỌC KỲ đang xét, thang 4. Người dùng nói \"học kỳ "
                    "này/học kỳ đầu được điểm trung bình X\" thì X là tham số này")] = None,
    diem_tb_tich_luy: Annotated[Optional[float], Field(
        description="Điểm trung bình TÍCH LŨY từ đầu khóa, thang 4. CHỈ điền khi người dùng "
                    "nói rõ chữ \"tích lũy\"")] = None,
    nam_thu: Annotated[Optional[int], Field(
        ge=1, le=8, description="Sinh viên năm thứ mấy (năm nhất = 1). Không biết thì bỏ trống")] = None,
    hoc_ky_dau: Annotated[bool, Field(
        description="true nếu đang xét học kỳ đầu tiên của khóa học")] = False,
    tin_chi_khong_dat: Annotated[Optional[int], Field(
        ge=0, description="Số tín chỉ KHÔNG ĐẠT trong học kỳ")] = None,
    tin_chi_dang_ky: Annotated[Optional[int], Field(
        ge=0, description="Số tín chỉ ĐÃ ĐĂNG KÝ trong học kỳ")] = None,
    tin_chi_no_dong: Annotated[Optional[int], Field(
        ge=0, description="Tổng số tín chỉ nợ đọng từ đầu khóa")] = None,
    so_lan_canh_bao_lien_tiep_truoc_do: Annotated[int, Field(
        ge=0, description="Số lần đã bị cảnh báo LIÊN TIẾP ngay trước học kỳ này")] = 0,
    tong_so_lan_canh_bao_truoc_do: Annotated[int, Field(
        ge=0, description="Tổng số lần đã bị cảnh báo từ đầu khóa (trước học kỳ này)")] = 0,
) -> dict:
    """Xét sinh viên có bị cảnh báo học tập cuối học kỳ hay không và có nguy cơ
    buộc thôi học không, theo đúng các ngưỡng trong quy chế. Chỉ truyền những
    thông tin người dùng đã cho, không tự đặt ra số liệu; điểm phải ở thang 4 (nếu chỉ
    có điểm từng môn, gọi calculate_gpa trước). Kết quả bi_canh_bao=null nghĩa là CHƯA đủ
    thông tin để kết luận: đọc trường ket_luan và hỏi lại người dùng phần còn thiếu."""
    if (all(v is None for v in (diem_tb_hoc_ky, diem_tb_tich_luy, tin_chi_khong_dat,
                                 tin_chi_dang_ky, tin_chi_no_dong))
            and not so_lan_canh_bao_lien_tiep_truoc_do and not tong_so_lan_canh_bao_truoc_do):
        # Qwen 3B gọi công cụ này không tham số cho câu "Sinh viên bị cảnh báo học tập khi nào?"
        # rồi trả lời "chưa đủ thông tin" thay vì nêu quy định.
        raise ValueError("người dùng chưa cho số liệu nào (điểm trung bình, số tín chỉ...). "
                         "Nếu câu hỏi là về quy định chung (khi nào bị cảnh báo, điều kiện "
                         "buộc thôi học...), hãy gọi search_handbook. Nếu muốn xét cho bản "
                         "thân người dùng, hãy hỏi lại số liệu của họ.")
    # Tên tham số tiếng Việt cho khớp cách người dùng nói: với tên tiếng Anh
    # (semester_gpa / cumulative_gpa), Qwen 3B hay đưa "điểm TB học kỳ này" vào ô tích lũy.
    return rules.check_warning(
        semester_gpa=diem_tb_hoc_ky, cumulative_gpa=diem_tb_tich_luy, study_year=nam_thu,
        first_semester=hoc_ky_dau, failed_credits=tin_chi_khong_dat,
        registered_credits=tin_chi_dang_ky, debt_credits=tin_chi_no_dong,
        warnings_in_a_row_before=so_lan_canh_bao_lien_tiep_truoc_do,
        total_warnings_before=tong_so_lan_canh_bao_truoc_do)


# ============================================================
# NHÓM 3 - TIỆN ÍCH
# ============================================================
_BIN_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
            ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "sqrt": math.sqrt,
          "ceil": math.ceil, "floor": math.floor}


MAX_EXPR_CHARS = 300
MAX_RESULT_DIGITS = 300       # chặn kết quả quá lớn (tránh treo máy / hết RAM)


def _check_pow(base, exp) -> None:
    """Ước lượng số chữ số của base**exp TRƯỚC khi tính. Chỉ chặn số mũ thì chưa đủ:
    ((9**99)**99)**99 có số mũ nhỏ nhưng kết quả hàng chục triệu chữ số."""
    if abs(base) > 1 and exp > 0 and exp * math.log10(abs(base)) > MAX_RESULT_DIGITS:
        raise ValueError("kết quả lũy thừa quá lớn")


def safe_eval(expr: str) -> float:
    """Tính biểu thức số học bằng cách duyệt cây cú pháp (AST).
    Không dùng eval() vì LLM có thể sinh ra mã độc."""
    if len(expr) > MAX_EXPR_CHARS:
        raise ValueError(f"biểu thức dài quá {MAX_EXPR_CHARS} ký tự")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if (isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
                and not isinstance(node.value, bool)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow):
                _check_pow(left, right)
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCS and not node.keywords):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"biểu thức không được hỗ trợ: {ast.dump(node)[:60]}")

    return ev(ast.parse(expr.replace("^", "**"), mode="eval"))


@registry.tool
def calculator(
    expression: Annotated[str, Field(description="Biểu thức số học, vd (7.5*3 + 8*2)/5")],
) -> str:
    """Máy tính cho các phép tính số học thông thường (cộng, trừ, nhân, chia, luỹ thừa,
    round, sqrt). Dùng thay vì tự tính nhẩm. KHÔNG dùng để quy đổi điểm thang 10 sang
    điểm chữ / thang 4 (dùng convert_grade) hay tính điểm trung bình (dùng calculate_gpa)."""
    result = safe_eval(expression)
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expression} = {result}"


VN_TZ = timezone(timedelta(hours=7))   # không dùng zoneinfo vì Windows thiếu tzdata
_WEEKDAYS = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]


@registry.tool
def get_today() -> str:
    """Cho biết hôm nay là ngày nào (giờ Việt Nam). Dùng khi câu hỏi liên quan
    tới thời hạn, 'còn bao nhiêu ngày', 'năm nay'."""
    now = datetime.now(VN_TZ)
    return f"{_WEEKDAYS[now.weekday()]}, ngày {now:%d/%m/%Y}, {now:%H:%M} (GMT+7)"


ALL_TOOLS = registry.names
