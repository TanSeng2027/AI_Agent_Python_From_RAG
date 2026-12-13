# Luồng hoạt động của AI Agent – từ RAG đến Agent

> Tài liệu này giải thích **từng bước** gói `agent/` xử lý một câu hỏi: dữ liệu đi qua những file nào, hàm nào, và tại sao lại thiết kế như vậy.
> Luồng RAG gốc (lập chỉ mục PDF, tìm kiếm vector) được mô tả trong [`luong_hoat_dong.md`](luong_hoat_dong.md). Tổng quan tính năng, cấu hình và API của agent có trong [`ai_agent.md`](ai_agent.md).

---

## 1. Ý tưởng trong một câu

> **RAG** là một *đường ống cố định* (tìm → dán vào prompt → LLM trả lời).
> **Agent** biến đường ống đó thành **một công cụ** (`search_handbook`), đặt cạnh các công cụ khác (tính GPA, xét cảnh báo học vụ, máy tính…), rồi để **LLM tự quyết định** gọi công cụ nào, theo thứ tự nào, bao nhiêu lần.

So sánh hai hàm trung tâm:

```python
# RAG – rag_core.answer_with_rag(): luôn đúng 1 lượt, code quyết định mọi thứ
context, hits = gather_context(question)          # 1. luôn luôn tìm
prompt = RAG_PROMPT.format(context=..., question=question)
answer = call_llm(prompt)                         # 2. gọi LLM đúng 1 lần
```

```python
# Agent – agent/core.py, Agent.stream(): vòng lặp, LLM quyết định
for step in range(1, max_steps + 1):
    reply = llm.chat(messages, tool_schemas)      # LLM xem câu hỏi + danh sách công cụ
    if reply.tool_calls:                          # LLM muốn gọi công cụ
        for call in reply.tool_calls:
            out = registry.execute(call.name, call.arguments)
            messages.append({"role": "tool", "content": out.content})
        continue                                  # quay lại cho LLM đọc kết quả
    answer = reply.content                        # LLM thấy đủ thông tin -> trả lời
    break
```

Điểm quan trọng: **lõi RAG không bị viết lại**. Hàm `rag_core.gather_context()` (tìm kiếm + lọc ngưỡng + mở rộng cùng Điều) được dùng chung cho cả chế độ RAG và công cụ `search_handbook` của agent.

---

## 2. Các file trong `agent/` và vai trò

| File | Vai trò | Thành phần chính |
|---|---|---|
| [`__init__.py`](../agent/__init__.py) | Cửa vào gói, lắp ráp agent | `create_agent()` = `OllamaChat` + `ToolRegistry` → `Agent` |
| [`core.py`](../agent/core.py) | **Bộ não**: vòng lặp ReAct + rào chắn | `Agent.stream()`, `Agent.run()`, `AgentEvent`, `AgentResult`, `is_small_talk()` |
| [`llm.py`](../agent/llm.py) | Nói chuyện với Ollama | `OllamaChat.chat()`, `ChatReply`, `ToolCall`, `parse_text_tool_calls()` |
| [`tool_registry.py`](../agent/tool_registry.py) | Biến hàm Python thành công cụ cho LLM | decorator `@registry.tool`, `Tool.schema()`, `ToolRegistry.execute()` |
| [`tools.py`](../agent/tools.py) | 7 công cụ cụ thể | `search_handbook`, `read_section`, `list_documents`, `calculate_gpa`, `check_academic_warning`, `calculator`, `get_today` |
| [`academic_rules.py`](../agent/academic_rules.py) | Quy chế viết bằng Python thuần | `compute_gpa()`, `check_warning()`, `round_half_up()`, các bảng quy đổi |
| [`prompts.py`](../agent/prompts.py) | Lời dặn cho LLM | `SYSTEM_PROMPT`, `FORCE_ANSWER_PROMPT`, `REPEATED_CALL_MSG` |

Quan hệ phụ thuộc (mũi tên = "gọi tới"):

```mermaid
flowchart LR
    UI[app.py<br/>Streamlit] -- "POST /agent/stream" --> API[api.py<br/>FastAPI]
    API --> INIT[agent/__init__.py<br/>create_agent]
    INIT --> CORE[core.py<br/>Agent]
    CORE --> LLM[llm.py<br/>OllamaChat]
    LLM -- "/api/chat + tools" --> OLLAMA[(Ollama<br/>qwen2.5)]
    CORE --> REG[tool_registry.py<br/>ToolRegistry]
    REG --> TOOLS[tools.py]
    TOOLS -- "tra cứu" --> RAG[rag_core.py<br/>gather_context, get_section]
    TOOLS -- "tính toán" --> RULES[academic_rules.py]
    RAG --> CHROMA[(ChromaDB)]
    CORE --> PROMPTS[prompts.py]
```

---

## 3. Luồng tổng thể của một câu hỏi

```mermaid
flowchart TD
    A[Người dùng gõ câu hỏi trên Streamlit] --> B[app.py: history_for_agent<br/>gom 3 lượt hỏi-đáp gần nhất + tool_calls]
    B --> C[POST /agent/stream]
    C --> D[api.py: get_agent → Agent.stream]
    D --> R{Có lịch sử?}
    R -- "có" --> R2[condense_question:<br/>1 lời gọi LLM viết lại thành<br/>câu hỏi đầy đủ]
    R -- "không" --> E
    R2 --> E[_build_messages:<br/>system prompt + câu hỏi<br/>KHÔNG kèm lịch sử]
    E --> F{{Gọi LLM kèm JSON Schema<br/>của 8 công cụ}}
    F -- "có tool_calls<br/>(hoặc in ra dạng văn bản)" --> G[ToolRegistry.execute<br/>Pydantic kiểm tra tham số]
    G -- "thành công" --> H[ghi vào tools_used,<br/>gom nguồn trích dẫn]
    G -- "lỗi / sai tên / gọi lặp" --> H2[ghi vào tools_failed,<br/>lỗi gửi lại cho LLM dạng văn bản]
    H --> I[messages += role=tool]
    H2 --> I
    I --> F
    F -- "trả lời bằng văn bản" --> K[Câu trả lời cuối]
    F -- "hết max_steps (6)" --> M[FORCE_ANSWER_PROMPT,<br/>gọi LLM không kèm tool] --> K
    K --> N[yield answer, done<br/>→ NDJSON → Streamlit hiển thị]
```

---

## 4. Chi tiết từng bước trong `Agent.stream()`

### Bước 0 – Khởi tạo (`create_agent`, chạy một lần)

`api.get_agent()` tạo agent **một lần duy nhất** (khoá `threading.Lock` kiểu double-checked) rồi dùng lại cho mọi request. `Agent` không lưu trạng thái của câu hỏi trong `self`: mọi biến (`messages`, `tools_used`…) là biến cục bộ của `stream()`, nên nhiều request chạy song song không ảnh hưởng nhau.

### Bước 1 – Viết lại câu hỏi nối tiếp (`condense_question`)

Khi giao diện gửi kèm lịch sử (3 lượt gần nhất), agent **không** đưa lịch sử vào hội thoại với mô hình. Thay vào đó, một lời gọi LLM ngắn (không kèm công cụ, prompt `CONDENSE_PROMPT`) viết lại câu hỏi mới thành câu tự hiểu được:

```text
Đoạn hội thoại trước:
Người dùng: Mình được 7.8 điểm thang 10 thì quy ra điểm chữ và thang 4 là bao nhiêu?
Trợ lý: Điểm 7,8 quy ra B+, thang 4 là 3,5 ... (cắt còn 300 ký tự)
(Số liệu đã dùng ở lượt này: convert_grade({"score": "7.8"}))

CÂU HỎI MỚI: Còn 6,5 điểm thì sao?
→ "Còn 6,5 điểm thì quy đổi thành điểm chữ và thang 4 là bao nhiêu?"
```

Câu hỏi đã đủ nghĩa hoặc hỏi chủ đề khác thì được chép nguyên văn. Đầu ra rỗng hoặc quá dài (mô hình trả lời luôn thay vì viết lại) thì dùng câu gốc. Câu xã giao không qua bước này. Giao diện hiện dòng *"✏️ Hiểu câu hỏi là: …"* khi câu hỏi được viết lại (sự kiện `rewrite`).

Ghi chú *"(Số liệu đã dùng ở lượt này: …)"* tạo từ trường `tool_calls` mà giao diện gửi kèm. Ghi chú chỉ gồm công cụ tính toán, vì tra cứu không mang số liệu cần dùng lại. Nhờ ghi chú này, câu *"Nếu em là sinh viên năm 3 thì sao?"* vẫn được viết lại đủ số liệu dù câu trả lời trước không nhắc lại các con số.

**Vì sao không gửi thẳng lịch sử cho agent?** Qwen 3B *bắt chước* câu trả lời cũ thay vì dùng nó. Hỏi "xếp loại xuất sắc" ngay sau câu "7,8 quy ra thang 4" thì 3/3 lần mô hình chèn lại "7,8 = 3,5", 2/3 lần chép cả dòng ghi chú. Hỏi "Còn 6,5 điểm thì sao?" thì 3/3 lần trả lời sai (C / 4,25) mà không gọi `convert_grade`. Sau khi viết lại câu hỏi: 3/3 lần đúng cho cả hai câu (C+ / 2,5), đổi lại tốn thêm 1 lời gọi LLM ngắn mỗi câu có lịch sử. Tắt bằng `AGENT_CONDENSE=0` để quay về cách cũ.

### Dựng hội thoại (`_build_messages`)

```text
[system]    SYSTEM_PROMPT (quy tắc: phải tra sổ tay, dùng công cụ để tính, ghi nguồn...)
[user]      câu hỏi (đã viết lại nếu có lịch sử)
```

Với `AGENT_CONDENSE=0`, lịch sử được chèn vào giữa như trước (tối đa 3 lượt, mỗi tin 1500 ký tự, kèm ghi chú số liệu).

### Bước 2 – Gọi LLM (`OllamaChat.chat`)

Gửi `POST {OLLAMA_URL}/api/chat` với `messages` + `tools` (danh sách JSON Schema) + `temperature=0.1`. Ollama trả về **một trong hai**:

- `message.tool_calls = [{"function": {"name": "...", "arguments": {...}}}]`: mô hình muốn gọi công cụ.
- `message.content = "..."`: mô hình trả lời luôn.

Lỗi kết nối, hết thời gian, chưa pull model, model không hỗ trợ tool đều được đổi thành `AgentLLMError`, sau đó API trả HTTP 502 (hoặc một sự kiện `error` khi stream).

**Phương án dự phòng:** Qwen 3B đôi khi *in* lời gọi ra văn bản, ví dụ `<tool_call>{"name": "search_handbook", ...}</tool_call>`. Khi đó `parse_text_tool_calls()` nhặt lời gọi ra và xử lý như bình thường, nhưng chỉ chấp nhận tên công cụ có thật.

### Bước 3 – Chạy công cụ (`ToolRegistry.execute`)

Với mỗi lời gọi (tối đa 4 lời gọi mỗi bước):

1. **Chặn gọi lặp**: khoá `tên + tham số (JSON đã sắp xếp)` đã gặp thì không chạy lại, trả `REPEATED_CALL_MSG`.
2. **Tìm công cụ**: không có tên đó thì trả `"LỖI: không có công cụ 'x'. Các công cụ hợp lệ: ..."`.
3. **Kiểm tra tham số bằng Pydantic**: tự ép kiểu (`"5"` → `5`, `"3"` → `3`). Sai thì trả `"LỖI tham số ..."`.
4. **Chạy hàm**: ngoại lệ bên trong (ví dụ số điểm khác số tín chỉ) thành `"LỖI khi chạy ...: ..."`.

`execute()` **không bao giờ ném lỗi**. Mọi lỗi được trả về dạng văn bản (`ok=False`) để LLM đọc rồi tự sửa ở bước sau, agent không bị sập.

Kết quả được phân loại:

| Kết quả | Ghi vào | Ý nghĩa |
|---|---|---|
| `ok=True` | `tools_used`, `tool_calls` | Công cụ chạy thành công |
| `ok=False` | `tools_failed` | Sai tên, sai tham số, lỗi, gọi lặp |

Nếu kết quả có `data["hits"]` (đoạn sổ tay), các đoạn được gom vào `sources` để giao diện hiển thị nguồn. Nội dung gửi lại LLM bị cắt còn tối đa 6000 ký tự.

### Bước 4 – Quan sát và lặp lại

Kết quả được nối vào `messages` dưới dạng `{"role": "tool", "tool_name": ..., "content": ...}` rồi quay lại **Bước 2**. Ở lượt sau, LLM thấy kết quả và quyết định gọi tiếp (ví dụ lấy `gpa4` từ `calculate_gpa` truyền vào `check_academic_warning`) hoặc trả lời.

### Bước 5 – Kết thúc

- **Bình thường:** LLM trả lời bằng văn bản (không gọi công cụ). Câu đó là câu trả lời cuối.
- **Hết `max_steps` (mặc định 6):** thêm `FORCE_ANSWER_PROMPT` rồi gọi LLM **không kèm danh sách công cụ**, buộc mô hình trả lời bằng những gì đã có.

Cuối cùng phát hai sự kiện: `answer` (nội dung) và `done` (`tools_used`, `tools_failed`, `tool_calls`, `sources`, `llm_calls`, `elapsed`, `model`).

---

## 5. Từ hàm Python đến công cụ cho LLM (`tool_registry.py`)

Viết một hàm có **docstring** và **type hints**, rồi gắn `@registry.tool`:

```python
@registry.tool
def calculator(
    expression: Annotated[str, Field(description="Biểu thức số học, vd (7.5*3 + 8*2)/5")],
) -> str:
    """Máy tính cho các phép tính số học thông thường (...). Dùng thay vì tự tính nhẩm."""
```

`ToolRegistry.add()` sẽ:

1. Đọc chữ ký hàm bằng `inspect.signature` + `get_type_hints(include_extras=True)`.
2. Tạo một model Pydantic bằng `create_model("calculator_args", expression=(str, ...))`.
3. Sinh JSON Schema rồi **làm phẳng** (`_inline_refs`: bỏ `$ref`/`$defs` và các `title` thừa) để mô hình nhỏ dễ đọc.

Schema thật gửi cho Ollama:

```json
{"type": "function",
 "function": {"name": "calculator",
              "description": "Máy tính cho các phép tính số học thông thường (...). Dùng thay vì tự tính nhẩm.",
              "parameters": {"type": "object",
                             "properties": {"expression": {"type": "string",
                                                           "description": "Biểu thức số học, vd (7.5*3 + 8*2)/5"}},
                             "required": ["expression"]}}}
```

→ **Docstring chính là "hướng dẫn sử dụng"** mà LLM đọc để biết khi nào nên gọi công cụ. Vì vậy hàm thiếu docstring sẽ bị từ chối đăng ký.

### Hai nhóm công cụ, hai cách đảm bảo đúng

| Nhóm | Công cụ | Nguồn sự thật | Vì sao |
|---|---|---|---|
| Tra cứu | `search_handbook`, `read_section`, `list_documents` | Văn bản sổ tay (ChromaDB qua `rag_core`) | Nội dung quy định dài, thay đổi theo khóa nên phải tra, không chép cứng |
| Tính toán | `calculate_gpa`, `check_academic_warning` | Bảng quy đổi và ngưỡng trong `academic_rules.py` | LLM 3B tính nhẩm hay sai, còn code Python thì luôn cho cùng một kết quả và kiểm thử được |
| Tiện ích | `calculator`, `get_today` | `safe_eval` (duyệt AST), đồng hồ GMT+7 | Phép tính phụ (ví dụ điểm học bổng), câu hỏi về thời hạn |

`rag_core` được import **lười** (bên trong hàm `_rc()`), nên các công cụ tính toán và toàn bộ test chạy được mà không cần cài ChromaDB hay mô hình embedding.

---

## 6. Các rào chắn (guardrail) cho mô hình nhỏ

| Vấn đề của Qwen 3B | Cách `core.py` xử lý |
|---|---|
| Gọi công cụ **không tồn tại** hoặc sai tham số | Lần gọi đó nằm trong `tools_failed`, lỗi được trả về dạng văn bản để mô hình tự sửa ở bước sau. |
| **Tự bịa số liệu** khi gọi công cụ tính toán (bịa cả danh sách 19 điểm, tự đặt "năm 4", tự trừ 18 − 10 = 8) | `ungrounded_args()`: với `convert_grade`, `calculate_gpa`, `check_academic_warning`, mọi con số trong tham số phải xuất hiện trong câu hỏi, lịch sử hội thoại hoặc kết quả **công cụ tính toán** trước đó (kết quả tra cứu không tính, vì chứa đầy ngưỡng 0,8; 1,0; năm 2…). Hiểu cả "0,75" = 0.75 và "năm nhất", "học kỳ đầu" = 1. Số 0 luôn hợp lệ. Vi phạm thì **không chạy** công cụ, trả lỗi kèm danh sách số người dùng đã cho để mô hình gọi lại. |
| Gọi `read_section` với `section_id` **tự nghĩ ra** (hỏi điều kiện học bổng thì gọi `read_section(123)` và đọc nhầm Điều về rèn luyện) | Chỉ cho đọc `section_id` đã xuất hiện trong kết quả `search_handbook` của câu hỏi này; ngược lại báo lỗi "gọi search_handbook trước". |
| Bắt chước câu trả lời cũ trong lịch sử | Viết lại câu hỏi nối tiếp, không gửi lịch sử cho agent (Bước 1). `clean_answer()` bỏ dòng ghi chú nếu mô hình vẫn chép ra. |
| In lời gọi công cụ ra văn bản | `parse_text_tool_calls()` nhặt ra và chạy. |
| Gọi lặp cùng công cụ, cùng tham số | Không chạy lại, nhắc mô hình dùng kết quả cũ. |
| Lặp vô hạn | Tối đa `AGENT_MAX_STEPS` bước, sau đó ép trả lời không kèm công cụ. |
| Kết quả công cụ quá dài | Cắt còn 6000 ký tự. |
| Viết câu nội bộ ra câu trả lời ("Tôi sẽ gọi lại công cụ để thử từ khoá khác.") | `clean_answer()` bỏ các câu nói về việc gọi công cụ trước khi gửi cho người dùng. |
| Đọc `false` thành "không bị cảnh báo" khi thực ra **thiếu dữ liệu** | `check_academic_warning` trả `bi_canh_bao = null` kèm `ket_luan` ghi rõ còn thiếu gì. Quy tắc 6 trong prompt cấm kết luận "không bị cảnh báo" trong trường hợp này. |
| Biểu thức phá hoại trong `calculator` | Duyệt AST thay vì `eval()`. Ước lượng số chữ số **trước khi** tính luỹ thừa (chặn kết quả > 300 chữ số) và giới hạn độ dài biểu thức 300 ký tự. |

### `check_academic_warning` – ba trạng thái

| `bi_canh_bao` | Khi nào | Agent nên nói |
|---|---|---|
| `true` | Vi phạm ít nhất một tiêu chí (một tiêu chí là đủ) | "Bị cảnh báo theo Điều 12 khoản 1 điểm …" |
| `false` | Đã xét **đủ** điểm a, b, c và không vi phạm | "Không bị cảnh báo" |
| `null` | Các tiêu chí đã xét chưa vi phạm nhưng **còn thiếu thông tin** | "Chưa kết luận được, cho mình biết thêm …" |

---

## 7. Ví dụ chạy từng bước

Câu hỏi:

> *"Học kỳ này em được 7.5 môn 3 tín chỉ, 4.2 môn 2 tín chỉ và 2.5 môn 4 tín chỉ. Em là sinh viên năm 2, điểm tích lũy 1.3. Em có bị cảnh báo học vụ không?"*

```mermaid
sequenceDiagram
    participant U as Streamlit
    participant A as Agent (core.py)
    participant L as Qwen (Ollama)
    participant T as ToolRegistry
    U->>A: câu hỏi + lịch sử
    A->>L: messages + 7 JSON Schema
    L-->>A: tool_calls: calculate_gpa(scores, credits)
    A->>T: execute("calculate_gpa", ...)
    T-->>A: gpa4=1.22, tin_chi_khong_dat=4
    A-->>U: sự kiện tool_call, tool_result
    A->>L: messages + role=tool
    L-->>A: tool_calls: check_academic_warning(1.22, 1.3, năm 2, 4/9)
    A->>T: execute("check_academic_warning", ...)
    T-->>A: bi_canh_bao=true, Điểm c
    A-->>U: sự kiện tool_call, tool_result
    A->>L: messages + role=tool
    L-->>A: "Em BỊ cảnh báo vì ... (Điều 12 khoản 1 điểm c)"
    A-->>U: answer, done
```

Kết quả thật của từng công cụ (chạy trực tiếp `registry.execute`):

**Bước 1:** `calculate_gpa(scores=[7.5, 4.2, 2.5], credits=[3, 2, 4])`

```json
{"gpa4": 1.22, "gpa10_tham_khao": 4.54, "xep_loai": "Yếu", "tong_tin_chi_tinh_diem": 9,
 "tin_chi_khong_dat": 4,
 "hoc_phan": [{"diem10": 7.5, "diem_chu": "B", "diem4": 3.0, "tin_chi": 3, "dat": true},
              {"diem10": 4.2, "diem_chu": "D", "diem4": 1.0, "tin_chi": 2, "dat": true},
              {"diem10": 2.5, "diem_chu": "F", "diem4": 0.0, "tin_chi": 4, "dat": false}],
 "can_cu": "Sổ tay SV K50 – Quy chế đào tạo, Điều 10 khoản 2; Điều 11 khoản 3, 5, 6"}
```

Cách tính: (3,0×3 + 1,0×2 + 0×4) / 9 = 11/9 = 1,222… → làm tròn **lên khi gặp 5** (`round_half_up`) thành **1,22**.

**Bước 2:** `check_academic_warning(diem_tb_hoc_ky=1.22, diem_tb_tich_luy=1.3, nam_thu=2, tin_chi_khong_dat=4, tin_chi_dang_ky=9)`

```json
{"bi_canh_bao": true,
 "ket_luan": "BỊ cảnh báo học tập theo Điều 12 khoản 1: Điểm c.",
 "ly_do": ["Điểm c: điểm TB tích lũy 1.3 dưới 1.4 (sinh viên trình độ năm thứ 2)"],
 "nguy_co_buoc_thoi_hoc": [],
 "thieu_thong_tin": ["tổng số tín chỉ nợ đọng từ đầu khóa"], ...}
```

- Điểm a: 4/9 tín chỉ không đạt (44%), không vượt 50% → không vi phạm.
- Điểm b: TB học kỳ 1,22 không dưới 1,0 → không vi phạm.
- Điểm c: TB tích lũy 1,3 dưới 1,4 (năm 2) → **vi phạm**.

Dù còn thiếu "tín chỉ nợ đọng", kết luận vẫn là `true` vì chỉ cần một tiêu chí vi phạm là đủ.

**Bước 3:** LLM đọc hai kết quả trên và viết câu trả lời có trích Điều. Tổng cộng **3 lần gọi LLM, 2 lần gọi công cụ**.

Nếu người dùng chỉ hỏi *"Điểm TB học kỳ em 1.22, em có bị cảnh báo không?"*, công cụ trả `bi_canh_bao: null` kèm danh sách thiếu (tín chỉ không đạt/đăng ký, nợ đọng, điểm tích lũy và năm học). Agent sẽ hỏi lại thay vì nói "không bị".

---

## 8. Dữ liệu đi tới giao diện (streaming)

`Agent.stream()` là **generator**. Mỗi `yield` được `api.py` đổi thành một dòng JSON (NDJSON) và gửi ngay về Streamlit, nên người dùng thấy agent đang làm gì mà không phải đợi tới cuối.

| `type` | `data` | Streamlit hiển thị |
|---|---|---|
| `step` | `step` (và `thought` nếu mô hình vừa nghĩ vừa gọi tool) | "Agent đang suy nghĩ (bước n)…" |
| `tool_call` | `name`, `arguments` | **Bước n** · Tính điểm TB → `calculate_gpa(...)` |
| `tool_result` | `ok`, `elapsed`, `preview`, `n_hits` | ✅/⚠️ kết quả sau x s, k đoạn |
| `guardrail` | `message` | 🛡️ lý do agent can thiệp |
| `answer` | `content` | Câu trả lời |
| `done` | `tools_used`, `tools_failed`, `tool_calls`, `sources`, `llm_calls`, `elapsed`, `model` | Nguồn trích dẫn, thống kê |
| `error` | `message` | Thông báo lỗi (chỉ do `api.py` phát) |

`tool_calls` trong `done` được Streamlit lưu lại. Ở câu hỏi sau, `history_for_agent()` gửi kèm lại để agent dùng tiếp (xem Bước 1).

---

## 9. Thay đổi trong bản sửa v3.1 (so với v3)

| # | Vấn đề ở v3 | Sửa thế nào | File |
|---|---|---|---|
| 1 | Mô hình gọi công cụ **bịa tên** (vd `tra_cuu`) rồi trả lời từ kiến thức chung → guardrail không kích hoạt vì `tools_used` đã có tên | Chỉ lần gọi **thành công** mới tính là có căn cứ. Thêm `tools_failed` và `tool_calls` vào kết quả | `core.py`, `api.py` |
| 2 | `check_academic_warning()` không truyền gì vẫn ra `bi_canh_bao: false`, mô hình dễ trả lời sai thành "không bị cảnh báo" | Ba trạng thái `true/false/null` + trường `ket_luan`, cập nhật docstring công cụ và quy tắc 6 trong prompt | `academic_rules.py`, `tools.py`, `prompts.py` |
| 3 | "bạn là ai?" hoặc "xin chào, bạn là ai?" bị đem đi tra sổ tay | `is_small_talk()` bỏ dần từ chào hỏi ở đầu câu và nhận các câu hỏi về trợ lý. "hi" không còn khớp nhầm "hiện tại" | `core.py` |
| 4 | Câu hỏi nối tiếp mất số liệu nếu câu trả lời trước không nhắc lại | Lịch sử gửi kèm `tool_calls` của lượt trước, agent chèn ghi chú "Số liệu đã dùng…" | `core.py`, `api.py`, `app.py` |
| 5 | `calculator` chỉ chặn số mũ > 100, nên `((9**99)**99)**99` vẫn làm treo máy | Ước lượng số chữ số của kết quả trước khi tính luỹ thừa, giới hạn độ dài biểu thức, không nhận `True/False` | `tools.py` |
| 6 | Không tìm thấy thì từ chối ngay | Prompt cho phép thử lại **một** lần với từ khoá khác. Thêm quy tắc 7: công cụ báo lỗi thì sửa tham số, không gọi công cụ ngoài danh sách | `prompts.py` |
| 7 | `NOT_FOUND_MSG` khai báo ở hai nơi, có thể lệch nhau | Thêm test so khớp `agent/prompts.py` với `rag_core.py` | `tests/test_agent.py` |
| 8 | Hỏi *"Điểm trung bình bao nhiêu thì bị cảnh báo **học vụ**?"* thì agent trả lời sai **"dưới 3,2"**. Sổ tay viết "cảnh báo **học tập**", nên Điều 12 chỉ xếp hạng 8 và bị loại khỏi top‑5. Mô hình chỉ thấy bảng xếp loại học lực (Điều 11, có số 3,2 của loại Giỏi) và lấy nhầm số đó | `normalize_query()` đổi cách nói thường ngày sang thuật ngữ của sổ tay trước khi tìm (`học vụ → học tập`, `GPA → điểm trung bình`, `đuổi học → buộc thôi học`…). Điều 12 lên hạng 2 và agent trả lời đúng 0,8 / 1,0 / 1,2–1,8. Áp dụng cho **cả chế độ RAG** | `rag_core.py` (`QUERY_SYNONYMS`) |
| 9 | Tìm kiếm vector luôn trả về "đoạn gần nhất" dù sai chủ đề, và mô hình 3B lấy đại số liệu trong đó | Cuối mỗi kết quả `search_handbook` có thêm `SEARCH_REMINDER`: chỉ dùng đoạn đúng chủ đề, nếu chưa có thì tra lại bằng từ khoá khác | `tools.py` |

| 10 | Tìm kiếm chỉ theo nghĩa (vector) hiểu sai thuật ngữ ngắn: *"buộc thôi học"* ra toàn đoạn "nghỉ học tạm thời" | **Tìm kiếm lai**: vector + BM25 (`bm25.py`), gộp bằng Reciprocal Rank Fusion. Hit@1 51,2% → 67,4%, Hit@5 81,4% → 90,7% trên 43 câu. Chi tiết và cách đo ở [`tim_kiem_lai.md`](tim_kiem_lai.md) | `bm25.py`, `rag_core.py`, `evaluate.py` |
| 11 | Quy chế đại học và cao đẳng gần như giống hệt nhau, các bản sao chiếm hết suất mở rộng nên khoản b, c Điều 12 bị đẩy ra ngoài ngữ cảnh | Bỏ đoạn trùng nội dung trước khi mở rộng. `EXPAND_MAX_CHUNKS` 8 → 12 (vẫn giới hạn 1500 từ) | `rag_core.py` |
| 13 | Một Điều bị chia thành nhiều chunk ("…nếu vi phạm một trong các điều kiện sau:" / "a) …" / "b) …" / "c) …"), gửi cho LLM thành từng khối riêng nên Qwen 3B coi là các đoạn rời rạc và trả lời thiếu, ví dụ chỉ nêu "dưới 0,8 với học kỳ đầu" mà bỏ "dưới 1,0 các học kỳ sau" | `merge_context()` ghép các chunk liền nhau của cùng Điều thành một khối, bỏ tiền tố "(tiếp):" và phần chồng lấn, mỗi điểm a), b), c) một dòng. Áp dụng cho cả `search_handbook` và chế độ RAG (`build_context`). Prompt agent thêm quy tắc "nêu ĐỦ tất cả các điểm a, b, c" | `rag_core.py`, `tools.py`, `prompts.py` |
| 12 | Mô hình gọi `list_documents` cho câu *"Ban cán sự lớp có nhiệm vụ gì?"* rồi bịa từ danh sách tên văn bản | `list_documents`, `get_today` không được tính là có căn cứ (`NON_GROUNDING_TOOLS`) | `core.py` |
| 14 | *"7,8 điểm thang 10 quy ra điểm chữ, thang 4"* bị trả lời "7,8 thang 4" hoặc 7,8 × 4 / 10 = 3,12 (lỗi có từ bản gốc: chỉ có `calculate_gpa` cho nhiều môn và `calculator`, mô hình chọn nhân chia tỉ lệ) | Công cụ mới `convert_grade(score)`: quy đổi **theo bảng** của quy chế, 7,8 → B+ → 3,5, kèm khoảng điểm của điểm chữ. Prompt và docstring tách rõ: 1 điểm → `convert_grade`, nhiều môn → `calculate_gpa`, `calculator` không dùng để quy đổi. Chạy thật 5/5 lần đúng | `academic_rules.py`, `tools.py`, `prompts.py`, `app.py` |
| 15 | Tham số tiếng Anh `semester_gpa` / `cumulative_gpa`: Qwen 3B đưa *"học kỳ đầu được 0,75"* vào ô **tích lũy** nên kết luận "chưa bị cảnh báo" | Đổi tên tham số công cụ sang tiếng Việt đúng cách người dùng nói (`diem_tb_hoc_ky`, `diem_tb_tich_luy`, `nam_thu`, `hoc_ky_dau`, `tin_chi_khong_dat`, …). Mô tả ghi rõ chỉ điền tích lũy khi người dùng nói "tích lũy". Hàm `academic_rules.check_warning` bên trong giữ nguyên | `tools.py`, `prompts.py` |
| 16 | Mô hình tự bịa số liệu cho công cụ tính toán | Guardrail kiểm tra nguồn gốc tham số (xem mục 6). Câu *"18 đăng ký, không đạt 10"*: lời gọi bịa bị chặn nên không còn kết luận sai, nhưng Qwen 3B vẫn đọc thành 8 tín chỉ và chưa tự gọi lại đúng, câu trả lời dừng ở mức "có thể bị cảnh báo, cần thêm thông tin" | `core.py`, `prompts.py` |
| 17 | Câu nội bộ "Tôi sẽ gọi lại công cụ…" lọt vào câu trả lời | `clean_answer()` | `core.py` |
| 18 | Câu trả lời chèn nội dung câu hỏi trước ("xếp loại xuất sắc" mà nhắc lại "7,8 = 3,5") và chép dòng "(Số liệu đã dùng ở lượt này: …)"; câu nối tiếp "Còn 6,5 điểm thì sao?" trả lời sai | Viết lại câu hỏi nối tiếp (`condense_question`), agent không nhận lịch sử. Ghi chú lịch sử chỉ còn công cụ tính toán. Đo 3 lần mỗi câu: từ 0/3 lên 3/3 đúng | `core.py`, `prompts.py`, `app.py` |
| 19 | `read_section(123)` với số tự nghĩ ra, trả lời câu học bổng bằng nội dung Điều về rèn luyện (3/3 lần) | `read_section` chỉ nhận `section_id` có trong kết quả tìm kiếm của câu hỏi. Sau sửa: 3/3 lần tìm kiếm và trả lời đúng | `core.py`, `prompts.py` |
| 20 | Mỗi lời gọi Ollama / backend chậm thêm **~2 giây**: trên Windows, `localhost` được thử IPv6 `::1` trước, Ollama và Uvicorn chỉ nghe IPv4 nên phải chờ rồi mới chuyển sang `127.0.0.1`. Một câu hỏi 2–4 lời gọi LLM là mất 4–8 giây chờ không | Đổi địa chỉ mặc định sang `127.0.0.1` (`OLLAMA_URL`, `API_URL`, `run.ps1`). Đo lại: câu cảnh báo học tập 6,9 s → 2,3 s, câu nối tiếp "Còn 6,5 điểm thì sao?" 9,1 s → 2,4 s | `llm.py`, `rag_core.py`, `app.py`, `run.ps1` |
| 21 | Không giới hạn số token sinh ra: khi Qwen 3B rơi vào vòng lặp lặp chữ, Ollama sinh mãi (tự dời ngữ cảnh), GPU chạy hết công suất tới khi hết 300 giây | `num_predict` = `LLM_NUM_PREDICT` (mặc định 1024; câu trả lời bình thường chỉ 20–150 token) cho cả agent và chế độ RAG | `llm.py`, `rag_core.py` |
| 22 | Câu *"Sinh viên bị cảnh báo học tập khi nào?"* bị gọi `check_academic_warning()` **không tham số** (5/5 lần, lỗi xuất hiện sau khi đổi tên tham số sang tiếng Việt ở mục 15: mô tả công cụ khớp chữ gần y hệt câu hỏi), công cụ trả "chưa đủ thông tin" và bot trả lời đúng câu đó | Công cụ báo lỗi khi không có số liệu nào và chỉ sang `search_handbook`. Sau sửa 5/5 lần tra sổ tay, nêu đủ a, b, c. (Thử thêm câu "KHÔNG dùng cho câu hỏi chung" vào mô tả thì mô hình né luôn công cụ ở câu có số liệu, nên đã bỏ) | `tools.py` |
| 23 | Câu nhiều bước *"…năm 2, điểm tích lũy 1.3"*: mô hình đưa 1,3 vào ô điểm **học kỳ**, bỏ mất 1,22 vừa tính; công cụ trả `null` nhưng mô hình vẫn kết luận "Em chưa bị cảnh báo" (3/3 lần, có từ trước) | `repair_warning_args()`: câu hỏi có "tích lũy X" (X ≤ 4) mà ô tích lũy trống thì điền X; nếu X bị đặt nhầm vào ô học kỳ thì thay bằng `gpa4` của `calculate_gpa`. `fix_undecided_warning()`: công cụ trả `null` thì câu "chưa/không bị cảnh báo" được thay bằng "Chưa đủ thông tin để kết luận…". Sau sửa 3/3 lần kết luận đúng: bị cảnh báo theo điểm c | `core.py` |
| 24 | Mô hình trả lời bằng **tiếng Anh** sau khi đọc kết quả JSON dài | `looks_not_vietnamese()`: câu trả lời ≥ 12 từ mà dưới 15% số từ có dấu tiếng Việt thì gọi thêm 1 lần, yêu cầu viết lại bằng tiếng Việt (`TRANSLATE_PROMPT`) | `core.py`, `prompts.py` |
| 25 | Lẫn quy định hình thức **vừa làm vừa học** (Điều 13, "cuối mỗi năm học") vào câu trả lời như quy định chung | Quy tắc 5 trong prompt: các đoạn thuộc nhiều hình thức đào tạo thì ghi rõ phần nào áp dụng cho hình thức nào. Sau sửa 3/3 lần chia rõ "chính quy" / "vừa làm vừa học" | `prompts.py` |

Khi gặp câu hỏi tìm sai: thêm cặp từ vào `QUERY_SYNONYMS` (`rag_core.py`) hoặc thêm câu vào `retrieval_questions.csv`, rồi chạy `python evaluate.py --compare` để xem chỉ số thay đổi thế nào.

Ý nghĩa của `tools_used` trong `evaluate.py` cũng đổi theo: giờ chỉ gồm các công cụ **chạy thành công**, nên "tỉ lệ chọn đúng công cụ" phản ánh sát thực tế hơn.

### v3.2 – Gỡ guardrail tự tra sổ tay

Đã xoá hẳn khỏi code (không phải tắt bằng biến môi trường): hằng `AUTO_SEARCH` và biến `AGENT_AUTO_SEARCH`, `NON_GROUNDING_TOOLS`, tham số `auto_search` của `Agent`, phương thức `_should_auto_search()` và nhánh tự gọi `search_handbook` trong `Agent.stream()`.

Hành vi mới: khi mô hình trả lời bằng văn bản (không gọi công cụ) thì đó là **câu trả lời cuối**, agent không tự tra sổ tay nữa.

- Mục **1** và mục **12** ở bảng v3.1 không còn áp dụng: hai mục này chỉ có ý nghĩa khi còn guardrail tự tra sổ tay. `tools_failed` và `tool_calls` (thêm ở mục 1) vẫn giữ.
- Các guardrail khác giữ nguyên: `ungrounded_args`, `repair_warning_args`, chặn `read_section` với `section_id` lạ, chặn gọi lặp, `fix_undecided_warning`, `clean_answer`, `looks_not_vietnamese`. `is_small_talk()` vẫn giữ vì `condense_question` dùng.
- Hệ quả: nhanh hơn ở những câu mô hình bỏ qua công cụ (bớt 1 lần tra cứu và 1 lần gọi LLM), nhưng Qwen 3B **có thể trả lời bằng kiến thức chung, không trích nguồn sổ tay**, ví dụ câu ngoài phạm vi hoặc câu mô hình tưởng là đã biết.

---

## 10. Kiểm thử

```powershell
pip install pytest
python -m pytest -q        # 109 test, không cần Ollama, không cần chỉ mục (test rag_core tự bỏ qua nếu chưa cài chromadb)
```

| File | Kiểm tra gì |
|---|---|
| `tests/test_agent.py` | Registry sinh schema đúng, vòng lặp nhiều bước, câu trả lời văn bản kết thúc vòng lặp (không tự tra sổ tay), gọi tool bịa tên ghi vào `tools_failed`, chặn gọi lặp, ép trả lời, lịch sử kèm `tool_calls`, viết lại câu hỏi nối tiếp, chặn số liệu bịa và `section_id` lạ, sửa tham số xét cảnh báo, ép trả lời tiếng Việt, nhận diện câu xã giao, công cụ tra cứu với `rag_core` giả |
| `tests/test_rules.py` | Bảng quy đổi điểm, làm tròn half-up, GPA có trọng số, xếp loại, cảnh báo học vụ ba trạng thái, buộc thôi học, `safe_eval` chặn mã độc và kết quả quá lớn |
| `tests/test_bm25.py` | Tách từ tiếng Việt (cặp âm tiết, bỏ từ để hỏi, chuẩn NFC), xếp hạng BM25, IDF, gộp RRF, các hàm đo của `evaluate.py` |
| `tests/test_llm.py` | Client Ollama với server HTTP giả: chạy trọn một vòng có gọi tool, model không hỗ trợ tool, Ollama chưa bật |

Test dùng `FakeLLM`, một lớp có hàm `chat()` trả về kịch bản soạn sẵn. Lớp này dùng được thay `OllamaChat` vì `Agent` chỉ cần một đối tượng thỏa `Protocol` `ChatModel`, không phụ thuộc lớp cụ thể.
