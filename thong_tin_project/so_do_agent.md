# Sơ đồ hoạt động của AI Agent (v3.2)

Sơ đồ khớp với code hiện tại (`agent/core.py`, `agent/tools.py`, `rag_core.py`, `bm25.py`).
Xem trực tiếp trong VS Code (Markdown Preview, cần tiện ích hỗ trợ Mermaid) hoặc dán khối code bên dưới vào https://mermaid.live để xuất PNG/SVG.

Quy ước: mũi tên liền = luồng xử lý; mũi tên đứt = sự kiện gửi về giao diện; mũi tên đậm = gọi hàm Python.

```mermaid
flowchart TD
    %% ================= 1. GIAO DIỆN =================
    subgraph UI_LAYER["1. GIAO DIỆN & CỔNG GIAO TIẾP"]
        direction LR
        USER["Người dùng – Streamlit (app.py)<br/>câu hỏi + tối đa 3 lượt lịch sử + tool_calls"]
        API["FastAPI (api.py, cổng 8000)<br/>POST /agent/stream → NDJSON"]
        USER -- "HTTP (127.0.0.1)" --> API
    end

    %% ================= 2. BỘ NÃO AGENT =================
    subgraph CORE["2. BỘ NÃO AI AGENT – VÒNG LẶP ReAct (agent/core.py)"]
        HIST{"Có lịch sử<br/>hội thoại?"}
        CONDENSE["condense_question()<br/>1 lời gọi LLM, không kèm công cụ<br/>viết lại thành câu hỏi đầy đủ<br/>(sự kiện rewrite)"]
        BUILD["_build_messages()<br/>SYSTEM_PROMPT (8 quy tắc) + câu hỏi<br/>(không gửi lịch sử cho agent)"]
        LLM{{"OllamaChat – qwen2.5:3b<br/>kèm JSON Schema phẳng của 8 công cụ<br/>num_predict ≤ 1024"}}
        PARSE["Đọc tool_calls<br/>(JSON chuẩn hoặc in trong văn bản)"]
        PRE["Kiểm tra trước khi chạy<br/>• chặn gọi lặp cùng tham số<br/>• repair_warning_args(): sửa ô tích lũy / học kỳ<br/>• ungrounded_args(): chặn số liệu bịa<br/>• read_section: chỉ section_id đã tìm thấy"]
        EXEC["ToolRegistry.execute()<br/>Pydantic kiểm tra và ép kiểu tham số"]
        FAIL["Ghi tools_failed<br/>lỗi trả về dạng văn bản để LLM tự sửa"]
        OK["Ghi tools_used + gom nguồn trích dẫn<br/>lưu gpa4 / bi_canh_bao cho bước sau"]
        APPEND["Nối kết quả vào messages<br/>(role = tool, ≤ 6000 ký tự)"]
        FORCE["FORCE_ANSWER_PROMPT<br/>gọi LLM không kèm công cụ"]
        POST["Hậu xử lý câu trả lời<br/>• không phải tiếng Việt → LLM viết lại<br/>• fix_undecided_warning(): null ≠ 'không bị cảnh báo'<br/>• clean_answer(): bỏ câu nội bộ"]
        DONE["answer + done<br/>(công cụ đã dùng, nguồn, số lần gọi LLM, thời gian)"]

        HIST -- "có" --> CONDENSE --> BUILD
        HIST -- "không" --> BUILD
        BUILD --> LLM
        LLM -- "có tool_calls (≤ 4 / bước)" --> PARSE --> PRE
        PRE -- "bị chặn" --> FAIL
        PRE -- "hợp lệ" --> EXEC
        EXEC -- "ok = False" --> FAIL
        EXEC -- "ok = True" --> OK
        FAIL --> APPEND
        OK --> APPEND
        APPEND -- "lặp lại (bước < 6)" --> LLM
        LLM -- "trả lời văn bản<br/>(câu trả lời cuối)" --> POST
        LLM -- "hết 6 bước" --> FORCE --> POST
        POST --> DONE
    end

    API --> HIST
    APPEND -. "phát ngay từng bước: step, rewrite,<br/>tool_call, tool_result, guardrail" .-> API
    DONE -. "answer, done" .-> API
    API -. "NDJSON (hiển thị trực tiếp)" .-> USER

    %% ================= 3. CÔNG CỤ =================
    subgraph TOOLS["3. 8 CÔNG CỤ (agent/tools.py)"]
        direction LR
        subgraph T_RULE["Tính toán – academic_rules.py"]
            T1["convert_grade(score)<br/>1 điểm → điểm chữ → thang 4<br/>7,8 → B+ → 3,5"]
            T2["calculate_gpa(scores, credits)<br/>điểm TB có trọng số tín chỉ, xếp loại"]
            T3["check_academic_warning(...)<br/>Điều 12: true / false / null<br/>không có số liệu → báo lỗi,<br/>chỉ sang search_handbook"]
        end
        subgraph T_UTIL["Tiện ích"]
            T4["calculator(expression)<br/>duyệt AST an toàn"]
            T5["get_today()<br/>ngày giờ hiện tại"]
        end
        subgraph T_SEARCH["Tra cứu – rag_core.py"]
            T6["search_handbook(query, top_k)"]
            T7["read_section(section_id)"]
            T8["list_documents()<br/>liệt kê văn bản trong sổ tay"]
        end
    end

    EXEC == "gọi hàm Python" ==> TOOLS

    %% ================= 4. TÌM KIẾM LAI =================
    subgraph SEARCH["4. BÊN TRONG search_handbook – TÌM KIẾM LAI"]
        NQ["normalize_query()<br/>chuẩn hoá NFC + từ đồng nghĩa<br/>'học vụ' → 'học tập', 'GPA' → 'điểm trung bình'"]
        VEC["Tìm theo nghĩa – ChromaDB<br/>top-30, MiniLM 384 chiều"]
        BM["Tìm theo từ khoá – BM25 (bm25.py)<br/>top-30, âm tiết + cặp âm tiết"]
        RRF["Reciprocal Rank Fusion (k = 60)<br/>gộp thứ hạng → top-K = 5"]
        FILT["Lọc ngưỡng cosine ≥ 0,30<br/>+ bỏ đoạn trùng nội dung (QC ĐH ≈ QC CĐ)"]
        EXP["Mở rộng cùng Điều từ 3 đoạn đầu<br/>(≤ 12 chunk, ngữ cảnh ≤ 1500 từ)<br/>+ merge_context(): ghép liền mạch a), b), c)"]
        NQ --> VEC
        NQ --> BM
        VEC --> RRF
        BM --> RRF
        RRF --> FILT --> EXP
    end

    T6 --> NQ
    EXP -- "ngữ cảnh + nguồn (Điều, trang, section_id)<br/>+ lời nhắc 'trả lời đủ ý'" --> T6

    %% ================= Màu =================
    classDef ui fill:#fbeefd,stroke:#c77dd6
    classDef core fill:#eefbf7,stroke:#3cb89a
    classDef guard fill:#fff4d6,stroke:#d4a017
    classDef tool fill:#fff6ec,stroke:#e3995a
    classDef search fill:#fdeeee,stroke:#d97a7a
    class USER,API ui
    class HIST,CONDENSE,BUILD,LLM,PARSE,EXEC,FAIL,OK,APPEND,FORCE,DONE core
    class PRE,POST guard
    class T1,T2,T3,T4,T5,T6,T7,T8 tool
    class NQ,VEC,BM,RRF,FILT,EXP search
```

## Khác với sơ đồ v3 cũ

| Chỗ thay đổi | Trước | Bây giờ |
|---|---|---|
| Lịch sử hội thoại | Gửi kèm 3 lượt cho agent | Viết lại câu hỏi nối tiếp (`condense_question`), agent chỉ thấy câu hỏi đã viết lại |
| Số công cụ | 7 | 8 (thêm `convert_grade`) |
| Trước khi chạy công cụ | Chỉ chặn gọi lặp | Thêm sửa tham số xét cảnh báo, chặn số liệu bịa, chặn `section_id` lạ |
| Sau khi có câu trả lời | Trả thẳng | Hậu xử lý: ép tiếng Việt, không kết luận "không bị cảnh báo" khi thiếu dữ liệu, bỏ câu nội bộ |
| Guardrail tự tra sổ tay | Mô hình trả lời mà chưa có công cụ có căn cứ thì agent tự gọi `search_handbook` | Đã gỡ ở v3.2: trả lời bằng văn bản là câu trả lời cuối |
| Ô màu vàng | – | Các guardrail thêm cho Qwen 3B |
