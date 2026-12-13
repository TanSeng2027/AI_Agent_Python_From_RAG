# Nâng cấp lên AI Agent (v3)

> Giải thích chi tiết luồng xử lý từng bước và các thay đổi của bản v3.1: xem [`luong_hoat_dong_agent.md`](luong_hoat_dong_agent.md). Tìm kiếm lai và kết quả đo Hit@K: xem [`tim_kiem_lai.md`](tim_kiem_lai.md).

Tài liệu này mô tả phần **AI Agent** thêm vào hệ thống RAG tra cứu Sổ tay sinh viên, dùng cho đồ án cuối kỳ môn Lập trình Python.

---

## 1. RAG khác AI Agent ở đâu?

| | RAG (v2) | AI Agent (v3) |
|---|---|---|
| Luồng xử lý | Cố định: câu hỏi → tìm đoạn → LLM trả lời | **LLM tự quyết định** bước tiếp theo: gọi công cụ nào, với tham số gì, gọi bao nhiêu lần |
| Khả năng | Chỉ trả lời từ văn bản | Tra văn bản **và** tính toán (GPA, cảnh báo học vụ, máy tính…), kết hợp nhiều bước |
| Câu hỏi nối tiếp | Không nhớ ngữ cảnh | Nhớ 3 lượt hỏi-đáp gần nhất ("Thế còn năm 2 thì sao?") |
| Minh bạch | Hiện đoạn nguồn | Hiện **từng bước** agent đã làm + đoạn nguồn |

Ví dụ câu hỏi mà RAG thường **không** làm được nhưng agent làm được:

> "Học kỳ này em được 7.5 môn 3 tín chỉ, 4.2 môn 2 tín chỉ và 2.5 môn 4 tín chỉ. Em là sinh viên năm 2, điểm tích lũy 1.3. Em có bị cảnh báo học vụ không?"

Agent sẽ: (1) gọi `calculate_gpa` → điểm TB học kỳ 1,22, có 4 tín chỉ không đạt; (2) gọi `check_academic_warning` với các số liệu đó → bị cảnh báo theo Điều 12 khoản 1 điểm c (TB tích lũy 1,3 < 1,4); (3) tổng hợp câu trả lời có trích Điều. LLM 3B tự tính nhẩm thường sai, còn công cụ là code Python nên luôn đúng.

---

## 2. Vòng lặp agent (kiểu ReAct: Reason + Act)

```mermaid
flowchart TD
    Q[Câu hỏi, đã viết lại thành câu đầy đủ nếu có lịch sử] --> L{LLM qwen2.5 + danh sách tool}
    L -- "tool_calls" --> T[ToolRegistry.execute<br/>kiểm tra tham số bằng Pydantic]
    T --> R[Kết quả tool<br/>role = tool]
    R --> L
    L -- "trả lời luôn, chưa gọi tool nào" --> G[Guardrail: tự gọi search_handbook]
    G --> R
    L -- "câu trả lời" --> A[Câu trả lời + các bước + nguồn]
    L -- "quá 6 bước" --> F[Ép trả lời bằng thông tin đã có] --> A
```

Cài đặt trong `agent/core.py`, lớp `Agent`:

1. Ghép `messages` = prompt hệ thống + tối đa 3 lượt hỏi-đáp trước + câu hỏi.
2. Gọi Ollama `/api/chat` kèm trường `tools` (JSON Schema của từng công cụ).
3. Nếu mô hình trả về `tool_calls` → chạy từng công cụ, thêm kết quả vào `messages` với `role = "tool"`, quay lại bước 2.
4. Nếu mô hình trả lời bằng văn bản → kết thúc.
5. `Agent.stream()` là **generator**: mỗi bước `yield` một `AgentEvent` (`step`, `tool_call`, `tool_result`, `guardrail`, `answer`, `done`) để giao diện hiển thị theo thời gian thực. `Agent.run()` chạy hết generator và trả về `AgentResult`.

### Các "rào chắn" (guardrail) cho mô hình nhỏ

Qwen 2.5 3B gọi công cụ chưa thật ổn định, nên agent có thêm:

| Vấn đề | Cách xử lý |
|---|---|
| Mô hình trả lời luôn bằng kiến thức chung (dễ bịa) | Nếu chưa có công cụ nào **chạy thành công** (kể cả khi mô hình gọi tool bịa tên hoặc sai tham số), agent **bỏ câu trả lời đó**, tự gọi `search_handbook(câu hỏi)` rồi cho mô hình trả lời lại. Tắt bằng `AGENT_AUTO_SEARCH=0`. Câu xã giao ("xin chào", "cảm ơn", "bạn là ai?") được bỏ qua. |
| Thiếu dữ liệu mà mô hình kết luận "không bị cảnh báo" | `check_academic_warning` trả `bi_canh_bao = null` + `ket_luan` nêu phần còn thiếu; prompt yêu cầu hỏi lại. |
| Mô hình in lời gọi tool ra văn bản (`<tool_call>{...}</tool_call>`) thay vì trả về `tool_calls` | `parse_text_tool_calls()` nhặt ra và chạy như bình thường. |
| Gọi lặp một công cụ với cùng tham số | Không chạy lại, báo cho mô hình dùng kết quả cũ. |
| Lặp vô hạn | Tối đa `AGENT_MAX_STEPS` (mặc định 6) bước; hết bước thì gọi LLM **không kèm tool** để ép trả lời. |
| Tham số sai kiểu (`"5"` thay vì `5`) hoặc thiếu | Pydantic tự ép kiểu; nếu vẫn sai thì trả lỗi dạng văn bản để mô hình tự sửa ở bước sau (không làm sập agent). |
| Kết quả tool quá dài | Cắt còn 6000 ký tự trước khi gửi lại cho LLM. |

---

## 3. Các công cụ (`agent/tools.py`)

| Công cụ | Nhóm | Làm gì | Dựa trên |
|---|---|---|---|
| `search_handbook(query, top_k)` | Tra cứu | Truy xuất + lọc ngưỡng + mở rộng cùng Điều (dùng lại `rag_core.gather_context`) | Lõi RAG cũ |
| `read_section(section_id)` | Tra cứu | Đọc trọn một Điều khi đoạn tìm được thiếu ý | `rag_core.get_section` |
| `list_documents()` | Tra cứu | Liệt kê các văn bản có trong sổ tay | `rag_core.list_documents` |
| `convert_grade(score)` | Tính toán | Quy đổi **một** điểm: thang 10 → điểm chữ → thang 4 theo bảng (7,8 → B+ → 3,5) | Điều 10 k2, Điều 11 k3 |
| `calculate_gpa(scores, credits, only_passed)` | Tính toán | Làm tròn điểm, quy đổi điểm chữ, TB có trọng số tín chỉ, xếp loại | Điều 10 k2, Điều 11 k3, k5, k6 |
| `check_academic_warning(diem_tb_hoc_ky, diem_tb_tich_luy, nam_thu, ...)` | Tính toán | Xét cảnh báo học tập (điểm a, b, c) và nguy cơ buộc thôi học | Điều 12 k1, k2 |
| `calculator(expression)` | Tiện ích | Tính biểu thức số học **an toàn** (duyệt AST, không dùng `eval`) | – |
| `get_today()` | Tiện ích | Ngày giờ hiện tại (GMT+7) | – |

Mọi con số truyền vào ba công cụ tính toán phải có trong câu hỏi, lịch sử hoặc kết quả tính toán trước đó, nếu không agent từ chối chạy (xem `ungrounded_args` trong `core.py`).

Các ngưỡng, bảng quy đổi nằm trong `agent/academic_rules.py`, chép từ **Sổ tay Khóa 50**. Dùng sổ tay khóa khác thì đối chiếu và sửa các bảng ở đầu file.

### Thêm một công cụ mới

Chỉ cần viết hàm có docstring và type hints, gắn decorator — registry tự sinh JSON Schema cho LLM và tự kiểm tra tham số:

```python
from typing import Annotated
from pydantic import Field
from agent.tools import registry

@registry.tool
def tinh_hoc_phi(
    so_tin_chi: Annotated[int, Field(ge=1, description="Số tín chỉ đăng ký")],
    don_gia: Annotated[int, Field(description="Học phí 1 tín chỉ (đồng)")],
) -> str:
    """Tính tổng học phí của một học kỳ."""
    return f"{so_tin_chi * don_gia:,} đồng"
```

---

## 4. Kiến thức Python thể hiện trong phần agent

Phần này có thể đưa vào báo cáo để liên hệ với nội dung môn học:

| Kiến thức | Ở đâu |
|---|---|
| Lập trình hướng đối tượng (lớp, đóng gói, Protocol/duck typing) | `Agent`, `ToolRegistry`, `OllamaChat`; `ChatModel` là `Protocol` nên test thay bằng `FakeLLM` |
| Decorator (có và không có tham số) | `@registry.tool`, `@registry.tool(name=...)` |
| Introspection: `inspect.signature`, `get_type_hints`, `Annotated` | Tự sinh JSON Schema từ chữ ký hàm (`tool_registry.py`) |
| Pydantic: `create_model`, ép kiểu, `ValidationError` | Kiểm tra tham số LLM gửi về |
| Generator / `yield` | `Agent.stream()` → API trả NDJSON → Streamlit hiển thị từng bước |
| `dataclass` | `ToolOutput`, `AgentEvent`, `AgentResult`, `CourseResult` |
| Xử lý ngoại lệ có chủ đích | Lỗi tool trả về văn bản cho LLM; lỗi Ollama → `AgentLLMError` → HTTP 502 |
| Module `ast` (an toàn khi thực thi biểu thức) | `safe_eval` trong `tools.py` |
| `decimal` (làm tròn đúng kiểu Việt Nam) | `round_half_up`: `round(6.25, 1)` của Python ra 6,2 nhưng quy chế cần 6,3 |
| Import lười (lazy import) | Tool tra cứu chỉ import `rag_core` khi chạy → test không cần chromadb |
| Đa luồng: `threading.Lock`, double-checked locking | `get_agent()` trong `api.py` |
| Kiểm thử tự động với `pytest` (parametrize, fixture, monkeypatch, server HTTP giả) | Thư mục `tests/` (109 test) |

---

## 5. API mới

| Phương thức | Đường dẫn | Chức năng |
|---|---|---|
| GET | `/agent/tools` | JSON Schema của các công cụ (đúng như gửi cho LLM) |
| POST | `/agent/chat` | `{"question": "...", "history": [{"role": "user", "content": "..."}, ...]}` → `answer`, `steps`, `tools_used`, `sources`, `llm_calls`, `elapsed` |
| POST | `/agent/stream` | Như trên nhưng trả **NDJSON**: mỗi dòng là một sự kiện, gửi ngay khi agent làm xong bước đó |

Ví dụ (PowerShell):

```powershell
$body = @{ question = "Điểm 7,8 là điểm chữ gì, quy ra thang 4 được bao nhiêu?" } | ConvertTo-Json
Invoke-RestMethod http://localhost:8000/agent/chat -Method Post -Body $body -ContentType "application/json; charset=utf-8"
```

Agent **không bắt buộc** phải có chỉ mục: các câu hỏi tính toán vẫn chạy được; khi cần tra sổ tay mà chưa có chỉ mục, công cụ báo lỗi và agent sẽ nói cho người dùng.

---

## 6. Cấu hình

Cần **Python 3.10 trở lên** (gói agent dùng cú pháp kiểu `float | str`).

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `AGENT_MODEL` | `qwen2.5:3b` | Model cho agent (phải hỗ trợ tool calling). Máy có ≥ 8 GB RAM trống nên thử `qwen2.5:7b`: gọi công cụ ổn định hơn rõ rệt |
| `AGENT_MAX_STEPS` | `6` | Số lần gọi LLM tối đa trước khi ép trả lời |
| `AGENT_AUTO_SEARCH` | `1` | `0` để tắt guardrail tự tra sổ tay |
| `AGENT_CONDENSE` | `1` | Viết lại câu hỏi nối tiếp thành câu đầy đủ thay vì gửi lịch sử cho agent. `0` để gửi lịch sử như cũ |

Chế độ RAG cũ vẫn giữ nguyên `qwen2.5:3b` cố định.

---

## 7. Đánh giá agent

```powershell
python evaluate.py --questions agent_questions.csv --agent
```

`agent_questions.csv` có 9 câu: tính toán (`tinh_toan`), nhiều bước (`nhieu_buoc`), tổng hợp và ngoài phạm vi. Cột `expected_tools` ghi công cụ cần dùng; script tự tính **tỉ lệ agent chọn đúng công cụ**, ngoài ra ghi `agent_answer`, `agent_tools`, `agent_steps`, `agent_time` để nhóm chấm tay cột `agent_correct`.

Gợi ý bảng số liệu cho báo cáo: so sánh RAG và Agent về độ chính xác trên từng loại câu hỏi, thời gian trung bình, số lần gọi LLM trung bình, tỉ lệ chọn đúng công cụ; thử thêm với `AGENT_MODEL=qwen2.5:7b` để thấy ảnh hưởng của cỡ mô hình.

Chạy kiểm thử (không cần Ollama, không cần chỉ mục):

```powershell
pip install pytest
python -m pytest -q
```

---

## 8. Kịch bản demo gợi ý

1. Chế độ **So sánh cả hai** với câu "Điểm trung bình bao nhiêu thì bị cảnh báo học vụ?" → nhắc lại vì sao cần RAG.
2. Chuyển sang **AI Agent**, cùng câu hỏi → mở phần "Agent đã thực hiện…" để thấy agent tự gọi `search_handbook`.
3. Câu hỏi tính toán nhiều bước (ví dụ ở mục 1) → agent gọi `calculate_gpa` rồi `check_academic_warning`.
4. Hỏi nối tiếp: "Nếu em là sinh viên năm 3 thì sao?" → agent dùng lại số liệu ở lượt trước.
5. Câu ngoài phạm vi ("Giá vé xe buýt…") → agent tra sổ tay, không thấy, trả lời đúng câu từ chối.
