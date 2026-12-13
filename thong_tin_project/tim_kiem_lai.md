# Tìm kiếm lai (Hybrid Search) – cách hoạt động và kết quả đo

> Bản v3.1 thay bộ truy xuất "chỉ theo nghĩa" (vector) bằng **tìm kiếm lai**: tìm theo nghĩa **và** theo từ khoá (BM25), rồi gộp hai danh sách bằng **Reciprocal Rank Fusion (RRF)**.
> Tài liệu này giải thích vì sao cần, cách cài đặt, cách đo và kết quả trên 43 câu hỏi.
> Luồng RAG gốc: [`luong_hoat_dong.md`](luong_hoat_dong.md). Luồng agent: [`luong_hoat_dong_agent.md`](luong_hoat_dong_agent.md).

---

## 1. Vấn đề

Mô hình embedding `paraphrase-multilingual-MiniLM-L12-v2` nhỏ và đa ngôn ngữ. Nó nắm ý chung khá tốt nhưng hay **hiểu sai thuật ngữ ngắn**. Hai lỗi gặp khi chạy thử:

| Câu hỏi | Tìm theo nghĩa trả về | Đoạn đúng |
|---|---|---|
| *"Khi nào thì bị đuổi học?"* (kể cả khi đã đổi thành "buộc thôi học") | 5 đoạn về **nghỉ học tạm thời** (Điều 16, Điều 30) | Điều 12 khoản 2 / Điều 31 khoản 4 (**buộc thôi học**): không có trong top‑10 |
| *"Điểm trung bình bao nhiêu thì bị cảnh báo học vụ?"* | Bảng xếp loại học lực (Điều 11) xếp trên. Điều 12 chỉ đứng **hạng 8** | Điều 12 khoản 1 (sổ tay viết "cảnh báo **học tập**") |

Hệ quả: Qwen nhận ngữ cảnh sai rồi trả lời sai, ví dụ *"bị cảnh báo khi điểm dưới 3,2"*, trong khi 3,2 thực ra là ngưỡng loại Giỏi.

---

## 2. Hai cách tìm bù cho nhau

| | Theo nghĩa (vector) | Theo từ khoá (BM25) |
|---|---|---|
| Ý tưởng | Câu hỏi và đoạn văn → vector 384 chiều → so **cosine** | Đếm từ trùng, **từ càng hiếm trong sổ tay càng được tính điểm cao** |
| Mạnh khi | Hỏi khác chữ nhưng cùng ý | Có thuật ngữ, con số: *"buộc thôi học"*, *"24 tín chỉ"*, *"HBKKHT"* |
| Yếu khi | Câu ngắn, thuật ngữ chuyên môn | Hỏi bằng từ khác sổ tay: *"học vụ"* ≠ *"học tập"* |
| Cài đặt | ChromaDB (có sẵn từ v2) | [`bm25.py`](../bm25.py) – tự viết, khoảng 60 dòng, không thêm thư viện |

### 2.1. BM25 (`bm25.py`)

**Tách từ (`tokenize`)**: chữ thường, chuẩn Unicode NFC, tách theo âm tiết. Thêm **cặp âm tiết liền nhau** vì một âm tiết đứng riêng thường mơ hồ:

```text
"Khi nào thì bị buộc thôi học?"
→ âm tiết: khi, bị, buộc, thôi, học                 (bỏ từ để hỏi: nào, thì)
→ cặp:     bị_buộc, buộc_thôi, thôi_học
```

Phải bỏ từ để hỏi ("bao nhiêu", "gì", "nào", "thì"…). Các từ này **hiếm** trong văn bản quy chế nên có IDF cao, và sẽ kéo nhầm những đoạn tình cờ chứa chúng.

**Chấm điểm** cho đoạn D và câu hỏi Q:

```text
score(D, Q) = Σ_{t ∈ Q}  IDF(t) · tf(t,D) · (k1 + 1) / ( tf(t,D) + k1 · (1 − b + b · |D| / avgdl) )
IDF(t)      = ln(1 + (N − n(t) + 0.5) / (n(t) + 0.5))          k1 = 1,5   b = 0,75
```

Cài đặt dùng **chỉ mục ngược** (`từ → [(đoạn, số lần xuất hiện)]`), nên mỗi truy vấn chỉ duyệt các đoạn có chứa từ của câu hỏi. Chỉ mục BM25 được dựng **trong bộ nhớ** từ chính các đoạn đã lưu trong ChromaDB: khoảng 0,3 giây cho 1 825 đoạn, chỉ dựng lần đầu. Vì vậy **không cần lập chỉ mục lại** PDF. Khi lập chỉ mục mới, cache tự dựng lại (khoá theo `collection.id` và số đoạn).

### 2.2. Gộp bằng Reciprocal Rank Fusion

Điểm cosine (0–1) và điểm BM25 (0–vài chục) khác thang đo nên không cộng thẳng được. RRF chỉ dùng **thứ hạng**:

```text
RRF(d) = 1/(60 + hạng_vector(d)) + 1/(60 + hạng_BM25(d))        (đoạn không có trong danh sách → bỏ số hạng đó)
```

Ví dụ thật với *"buộc thôi học"*:

| Đoạn | Hạng vector | Hạng BM25 | RRF |
|---|---|---|---|
| Điều 31 k4 – *"Sinh viên bị buộc thôi học nếu…"* (trang 78) | 12 | 1 | 1/72 + 1/61 = **0,0303** |
| Điều 16 – nghỉ học tạm thời (trang 51) | 1 | ngoài top‑30 | 1/61 = 0,0164 |

→ Đoạn được **cả hai cách** xếp khá cao thắng đoạn chỉ một cách thích.

### 2.3. Luồng mới trong `rag_core.retrieve()` và `gather_context()`

```mermaid
flowchart TD
    Q[Câu hỏi] --> N[normalize_query<br/>NFC + 'học vụ'→'học tập', 'GPA'→'điểm trung bình'...]
    N --> V[Vector: top-30 từ ChromaDB]
    N --> B[BM25: top-30 từ bm25.py]
    V --> F[RRF gộp → top-K = 5]
    B --> F
    F --> C[Tính cosine cho đoạn chỉ BM25 tìm thấy<br/>→ trường score giữ nghĩa cũ]
    C --> T[Lọc ngưỡng tuyệt đối MIN_SCORE = 0,30]
    T --> D[Bỏ đoạn trùng nội dung<br/>QC đại học ≈ QC cao đẳng]
    D --> E[Mở rộng cùng Điều: tối đa 12 đoạn lân cận]
    E --> P[Giới hạn 1500 từ → ngữ cảnh cho LLM / agent]
```

Những điểm đổi so với v2:

| Thay đổi | Lý do |
|---|---|
| `RETRIEVAL_MODE = hybrid` (đặt `vector` để quay về như v2) | Kết quả đo ở mục 4 |
| Bỏ ngưỡng **tương đối** (`top − 0,10`) ở chế độ hybrid, chỉ giữ ngưỡng tuyệt đối 0,30 | Đoạn do BM25 kéo lên (đúng thuật ngữ) thường có cosine thấp hơn top một chút, nên sẽ bị ngưỡng tương đối loại oan |
| **Bỏ đoạn trùng nội dung** trước khi mở rộng | Quy chế đại học và cao đẳng gần như giống hệt nhau (Điều 11, 12 lặp ở trang 21 và 45–46). Các bản sao chiếm hết suất mở rộng, đẩy mất khoản b, c của Điều 12 |
| `EXPAND_MAX_CHUNKS` 8 → 12 | Ngữ cảnh mới dùng khoảng 530/1500 từ. Thêm suất mở rộng giúp lấy đủ các khoản a, b, c (Context‑hit hybrid 90,7% → 93,0%) |
| Giao diện hiện thêm *"hạng theo nghĩa / hạng theo từ khoá"* cho từng đoạn nguồn | Lúc demo thấy được BM25 đã kéo đoạn nào lên |

---

## 3. Cách đo

### 3.1. Bộ câu hỏi `retrieval_questions.csv`

- **43 câu**, rải trên 10 văn bản của sổ tay: quy chế đào tạo, công tác sinh viên, rèn luyện, ngoại ngữ, ngoại trú, NCKH, quy tắc ứng xử, nghị định hỗ trợ sinh viên sư phạm, thông báo miễn giảm học phí.
- 36 câu **trang trọng** (gần cách viết trong quy chế) và 7 câu **đời thường** ("đuổi học", "rớt môn", "GPA", "nợ môn"…).
- **Trang đáp án** được xác định bằng cách tìm **đúng đoạn chứa câu trả lời** trong chỉ mục, rồi đọc lại nội dung. Câu có đáp án ở hai văn bản thì ghi cả hai trang (`22;78`). Ví dụ "buộc thôi học" có ở Điều 12 khoản 2 Quy chế đào tạo (trang 22) **và** Điều 31 khoản 4 Quy chế CTSV (trang 78).

### 3.2. Chỉ số

| Chỉ số | Ý nghĩa |
|---|---|
| **Hit@K** | Tỉ lệ câu có ít nhất một đoạn trong top‑K phủ trang đáp án |
| **MRR@10** | Trung bình của 1/hạng của đoạn đúng đầu tiên (hạng 1 → 1; hạng 2 → 0,5; ngoài top‑10 → 0). Thưởng cho việc xếp đoạn đúng **càng cao càng tốt** |
| **Context‑hit** | Trang đáp án có nằm trong **ngữ cảnh thật sự gửi cho LLM** không, tức là sau khi lọc ngưỡng, bỏ trùng và mở rộng. Đây là chỉ số gần với chất lượng câu trả lời nhất |
| ms/câu | Thời gian truy xuất trung bình (không gồm LLM) |

### 3.3. Bốn cấu hình

| Tên | Tìm kiếm | Chuẩn hoá từ ngữ |
|---|---|---|
| `vector_goc` | vector | không (**= bộ truy xuất bản v2**) |
| `vector` | vector | có |
| `bm25` | chỉ BM25 | có |
| `hybrid` | vector + BM25, gộp RRF | có (**mặc định từ v3.1**) |

---

## 4. Kết quả

Chạy: `python evaluate.py --compare` (top‑K = 5, 43 câu, chỉ truy xuất, không cần Ollama).

| Chỉ số | vector_goc (v2) | vector | bm25 | **hybrid (v3.1)** |
|---|---:|---:|---:|---:|
| Hit@1 | 51,2% | 51,2% | 55,8% | **67,4%** |
| Hit@3 | 76,7% | 74,4% | 79,1% | **81,4%** |
| Hit@5 | 81,4% | 81,4% | 88,4% | **90,7%** |
| Hit@10 | 86,0% | 86,0% | **97,7%** | **97,7%** |
| MRR@10 | 0,639 | 0,634 | 0,698 | **0,759** |
| Context‑hit (k=5) | 83,7% | 83,7% | 90,7% | **93,0%** |
| ms/câu | 96* | 34 | 43 | 43 |
| Hit@5 – câu đời thường (7) | 85,7% | 85,7% | 71,4% | 85,7% |
| Hit@5 – câu trang trọng (36) | 80,6% | 80,6% | 91,7% | 91,7% |

\* Cấu hình chạy đầu tiên bị tính cả thời gian nạp mô hình embedding. Thời gian thực của vector gần với cột thứ hai.

### 4.1. Nhận xét

1. **Hybrid tốt nhất ở mọi chỉ số tổng hợp.** So với v2: Hit@1 **+16,2 điểm %** (51,2% → 67,4%), Hit@5 +9,3 điểm, MRR +0,12, Context‑hit +9,3 điểm. Truy xuất chậm thêm khoảng 9 ms/câu, không đáng kể so với vài giây của LLM.
2. **BM25 đơn lẻ mạnh với câu trang trọng** (91,7% so với 80,6%) nhưng **yếu với câu đời thường** (71,4%). Hybrid giữ được điểm mạnh của cả hai: 91,7% và 85,7%.
3. **Những câu vector bỏ sót hoàn toàn mà hybrid tìm thấy:** "đuổi học" (ngoài top‑10 → hạng 1), "miễn học phí" (→ 5), "chuyển đổi điểm NCKH" (→ 3), "ứng xử trên mạng xã hội" (→ 7), "điểm thành phần" (→ 7), "ban cán sự lớp" (10 → 1).
4. **Hybrid không phải lúc nào cũng thắng.** *"Học mấy năm thì hết hạn không được học nữa?"*: vector xếp hạng 1, hybrid tụt xuống hạng 6. Câu này không có từ khoá nào khớp với sổ tay ("thời gian học tập tối đa"), nên BM25 chỉ thêm nhiễu. *"Nghỉ học tạm thời"*: BM25 hạng 1, hybrid hạng 5 (vector xếp hạng 9 nên kéo xuống). Đây là đặc tính của RRF: chia đều trọng số cho hai cách tìm.
5. **Chuẩn hoá từ ngữ không cải thiện chỉ số tổng hợp trên bộ này** (`vector_goc` ≈ `vector`). Lý do là phần lớn câu đã dùng đúng thuật ngữ. Riêng câu *"Nợ môn…"* tụt từ hạng 2 xuống 4. Bước này vẫn được giữ vì nó sửa được những câu cụ thể đã gặp khi dùng thật (mục 1), và BM25 cũng cần nó: BM25 không thể biết "học vụ" = "học tập".

### 4.2. Bộ câu hỏi cũ `questions.csv` (7 câu có trang đáp án)

`python evaluate.py --no-llm --mode vector` và `--mode hybrid` đều cho **Hit@5 = 4/7**. Hai câu hybrid "trượt" thực ra đều tìm ra **một nguồn khác cũng đúng**:

- *"Khi nào thì bị đuổi học?"*: hybrid ra trang 78 (Điều 31 khoản 4 Quy chế CTSV, liệt kê các trường hợp buộc thôi học). File cũ chỉ ghi trang 22.
- *"Muốn tạm nghỉ học một học kỳ thì làm thế nào?"*: hybrid ra trang 75–76 (Điều 30 Quy chế CTSV về nghỉ học tạm thời). File cũ chỉ ghi trang 26.

Nếu ghi nhận cả các nguồn này thì hybrid đạt 6/7. File `questions.csv` được giữ nguyên để so sánh với số liệu cũ.

### 4.3. Thử agent thật (Qwen 2.5 3B) trước và sau

| Câu hỏi | v3 (vector) | v3.1 (hybrid + bỏ trùng + mở rộng 12) |
|---|---|---|
| Điểm trung bình bao nhiêu thì bị cảnh báo học vụ? | ❌ "dưới 3,2" (lấy nhầm từ bảng xếp loại học lực) | ⚠️ Không còn số sai, nhưng chỉ nêu **một** trong các điểm của Điều 12 khoản 1 (xem mục 4.4) |
| Khi nào thì bị đuổi học? | ❌ Nói về thời gian nghỉ học tạm thời | ✅ Đúng nguồn (Điều 31 khoản 4, rèn luyện yếu kém 2 lần), dẫn chiếu khoản 2 Điều 12 |
| Ban cán sự lớp có nhiệm vụ gì? | ❌ Gọi nhầm `list_documents` rồi liệt kê tên văn bản | ⚠️ Guardrail bắt được và tự tra sổ tay, nhưng câu trả lời vẫn lẫn các đoạn "nhiệm vụ" của mục khác (đo khi còn guardrail tự tra sổ tay, đã gỡ ở v3.2) |

### 4.4. Câu trả lời thiếu ý: giới hạn của mô hình 3B

Đáp án đầy đủ của *"Điểm trung bình bao nhiêu thì bị cảnh báo học vụ?"* có 3 điểm: **a)** tín chỉ không đạt > 50% hoặc nợ đọng > 24; **b)** TB học kỳ < 0,8 (học kỳ đầu) / < 1,0 (các học kỳ sau); **c)** TB tích lũy < 1,2 / 1,4 / 1,6 / 1,8. Chạy mỗi cấu hình **5 lần** (Qwen 2.5 3B, temperature 0,1), đếm số lần câu trả lời có từng điểm:

| Cách đưa ngữ cảnh cho LLM | Agent: a / b / c | RAG: a / b / c | Lần nào có số sai "3,2" |
|---|---|---|---|
| Mỗi chunk một khối riêng (trước khi sửa) | 0 / 3 / 2. Điểm b có khi chỉ còn vế "dưới 0,8" | 0 / 0 / 5 | 0 |
| **Ghép chunk cùng Điều + mỗi điểm một dòng** (`merge_context`) | 0 / **5** / 0, cả 5 lần đều đủ hai vế 0,8 **và** 1,0 | 0 / 0 / 5 | 0 |
| Thêm bước "tự kiểm tra rồi viết lại" (thử, **không** dùng) | 0 / 0 / 0. Mô hình chỉ in ra "Điều 12, trang 21-22" | – | – |

Ngữ cảnh gửi cho Qwen đã có đủ a, b, c, trình bày đúng như sổ tay, và prompt đã yêu cầu "nêu ĐỦ tất cả các điểm". Dù vậy mô hình 3B vẫn hiểu "điểm trung bình **bao nhiêu**" là hỏi **một** con số, nên chỉ chọn một điểm. Sau khi sửa, câu trả lời **ổn định và không còn số sai**, nhưng muốn đủ ý thì cần mô hình lớn hơn (`qwen2.5:7b`), hoặc viết công cụ trả về quy định dưới dạng có cấu trúc.

→ **Ngữ cảnh đã đúng hơn rõ rệt.** Phần còn sai giờ chủ yếu do khả năng đọc hiểu của mô hình 3B (bỏ sót ý, trộn đoạn). Thử `AGENT_MODEL=qwen2.5:7b` sẽ thấy khác biệt.

---

## 5. Hạn chế của phép đo

- **43 câu vẫn ít.** Mỗi câu chiếm khoảng 2,3 điểm %. Riêng nhóm đời thường chỉ có 7 câu nên chưa đủ để kết luận.
- **Người soạn câu hỏi cũng là người soạn danh sách từ đồng nghĩa** (`QUERY_SYNONYMS`). Các câu đời thường như "rớt môn", "GPA" có thể đã được lợi từ danh sách đó. Danh sách này áp dụng như nhau cho `vector`, `bm25`, `hybrid`, còn `vector_goc` cho thấy kết quả khi không dùng nó.
- **Đo theo trang, không theo đoạn.** Một đoạn cùng trang nhưng khác Điều vẫn được tính là trúng. Ví dụ trang 21 có cả Điều 11 lẫn Điều 12. Vì vậy Context‑hit có thể cao hơn thực tế. Đó cũng là lý do mục 4.3 kiểm tra thêm bằng agent thật.
- Tham số (RRF k = 60, 30 ứng viên, k1 = 1,5, b = 0,75) dùng **giá trị chuẩn**, không tinh chỉnh theo bộ câu hỏi, để tránh "học thuộc" bộ đo. Riêng `EXPAND_MAX_CHUNKS = 12` được chọn sau khi thử 8 và 12 trên chính bộ này.

## 6. Hướng phát triển

- **RRF có trọng số** (ví dụ tăng trọng số BM25 cho câu chứa thuật ngữ), hoặc lấy **mô hình xếp hạng lại** (cross‑encoder) cho top‑20.
- Mô hình embedding tiếng Việt tốt hơn (ví dụ `bkai-foundation-models/vietnamese-bi-encoder`). Đổi mô hình thì cần lập chỉ mục lại.
- Bổ sung bộ câu hỏi do **người khác** soạn (bạn cùng lớp) để giảm thiên lệch.

## 7. Chạy lại

```powershell
python evaluate.py --compare                          # bảng so sánh ở mục 4, ghi retrieval_compare.csv
python evaluate.py --no-llm --mode vector             # Hit@K trên questions.csv với bộ truy xuất cũ
$env:RETRIEVAL_MODE = "vector"; .\run.ps1             # chạy cả ứng dụng với bộ truy xuất cũ để demo so sánh
python -m pytest -q tests/test_bm25.py                # kiểm thử BM25 và RRF
```
