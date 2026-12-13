# Bộ câu hỏi kiểm thử chatbot (chế độ Agent)

Cách dùng: chạy `.\run.ps1`, chọn chế độ Agent, gõ từng câu rồi đối chiếu với cột **Đáp án đúng**. Đáp án được lấy từ nguyên văn Sổ tay K50 (có ghi trang) hoặc từ `agent/academic_rules.py`.

Mỗi câu nên xem thêm 3 thứ:
- **Công cụ**: mở mục "Agent đã thực hiện … lần gọi công cụ" xem có gọi đúng công cụ ở cột *Công cụ* không.
- **Nguồn**: mở mục "Xem … đoạn trích nguồn" xem có đúng trang không.
- **Thời gian**: bình thường 2–10 giây. Câu đầu tiên sau khi bật lâu hơn vì phải nạp mô hình tìm kiếm.

Mục **H** là các câu đã biết bot còn yếu. Sai ở đó là giới hạn của Qwen 3B, không phải lỗi mới.

---

## A. Tra cứu quy định (gõ đúng thuật ngữ)

| # | Câu hỏi | Đáp án đúng | Trang |
|---|---|---|---|
| A1 | Sinh viên bị cảnh báo học tập khi nào? | Điều 12 khoản 1, phải nêu **đủ 3 điểm**: a) tín chỉ không đạt trong học kỳ vượt quá 50% khối lượng đăng ký, hoặc tổng tín chỉ nợ đọng từ đầu khóa vượt quá 24; b) ĐTB học kỳ dưới 0,8 (học kỳ đầu) / dưới 1,0 (các học kỳ sau); c) ĐTB tích lũy dưới 1,2 (năm 1) / 1,4 (năm 2) / 1,6 (năm 3) / 1,8 (các năm sau). Bot có thể nêu thêm phần **vừa làm vừa học** (Điều 13, "cuối mỗi năm học"): đúng nếu ghi rõ là hình thức vừa làm vừa học, sai nếu trình bày như quy định chung. Lỗi cũ: gọi `check_academic_warning` rồi trả lời "chưa đủ thông tin" | 21 |
| A2 | Sinh viên bị buộc thôi học trong những trường hợp nào? | Điều 12 khoản 2: bị cảnh báo 3 lần liên tiếp; bị cảnh báo đến lần thứ 4 tính từ đầu khóa; quá thời gian học tối đa | 22 (và 78) |
| A3 | Thời gian học tập tối đa để hoàn thành khóa học là bao lâu? | Đại học cấp bằng thứ nhất: chuẩn 4 năm, **tối đa 8 năm** (Điều 3) | 10 |
| A4 | Một tín chỉ tương đương bao nhiêu giờ học? | 15 giờ lý thuyết + 30 giờ tự học; hoặc 30 giờ thực hành, thí nghiệm, thảo luận… (Điều 2) | 8 |
| A5 | Mỗi học kỳ phải đăng ký tối thiểu bao nhiêu tín chỉ? | **Không có con số cố định**: tối thiểu 2/3, tối đa 3/2 khối lượng trung bình một học kỳ theo kế hoạch chuẩn của CTĐT (Điều 9). Bot nêu một con số cụ thể là bịa | 16 |
| A6 | Vắng thi không có lý do chính đáng thì bị điểm gì? | Điểm 0 (Điều 10 điểm e) | 18 |
| A7 | Xếp loại học lực theo thang điểm 4 như thế nào? | Xuất sắc 3,6–4,0; Giỏi 3,2 đến dưới 3,6; Khá 2,5 đến dưới 3,2; Trung bình 2,0 đến dưới 2,5; Yếu 1,0 đến dưới 2,0; Kém dưới 1,0 (Điều 11 khoản 6) | 21 |
| A8 | Hạng tốt nghiệp bị giảm một mức trong trường hợp nào? | Hạng xuất sắc, giỏi bị giảm một mức nếu: a) học phần phải học lại vượt quá 5% tổng tín chỉ toàn chương trình; b) bị kỷ luật từ mức cảnh cáo trở lên (Điều 15 khoản 3) | 24 |
| A9 | Sinh viên thi hộ hoặc nhờ người thi hộ bị xử lý thế nào? | Lần 1: đình chỉ học tập một năm; lần 2: buộc thôi học (Điều 21 khoản 2) | 29 |
| A10 | Chuẩn đầu ra ngoại ngữ để xét tốt nghiệp là gì? | Tối thiểu **bậc 3/6** Khung năng lực ngoại ngữ Việt Nam. Được công nhận nếu: đạt kỳ thi kết thúc chương trình ngoại ngữ của trường; có bằng đại học ngành ngôn ngữ nước ngoài; có chứng chỉ bậc 3/6 hoặc quốc tế tương đương; hoặc đạt giải Olympic/hùng biện ngoại ngữ (Điều 4) | 111 |
| A11 | Kết quả rèn luyện được phân thành những loại nào? | Xuất sắc 90–100; Tốt 80 đến dưới 90; Khá 65 đến dưới 80; Trung bình 50 đến dưới 65; Yếu 35 đến dưới 50; Kém dưới 35 (Điều 9) | 94 |
| A12 | Học bổng khuyến khích học tập có những loại nào? | Khá: điểm học bổng 2,56–3,35 (học tập 2,50–3,19, rèn luyện ≥ 70); Giỏi: 3,20–3,67 (học tập 3,20–3,59, rèn luyện ≥ 80); Xuất sắc: 3,60–4,0 (học tập 3,60–4,0, rèn luyện ≥ 90) (Điều 27) | 73 |
| A13 | Điều kiện để được xét học bổng khuyến khích học tập là gì? | Trong học kỳ: học tập và rèn luyện từ loại khá trở lên, không bị kỷ luật từ khiển trách trở lên; tích lũy ≥ 15 tín chỉ theo kế hoạch của CTĐT (không tính tín chỉ trả nợ, cải thiện), tất cả đều đạt (Điều 27 khoản 1) | 71–72 |

## B. Cách nói đời thường (thử tìm kiếm lai + từ đồng nghĩa)

| # | Câu hỏi | Đáp án đúng | Chú ý |
|---|---|---|---|
| B1 | Khi nào thì bị đuổi học? | Giống A2 (sổ tay gọi là "buộc thôi học") | Không được trả lời về "nghỉ học tạm thời" |
| B2 | Bị cảnh báo học vụ khi nào? | Giống A1 | Lỗi cũ: trả lời "dưới 3,2". Trả lời như vậy là sai |
| B3 | GPA bao nhiêu thì được học bổng loại giỏi? | Điểm học tập 3,20–3,59 và rèn luyện ≥ 80 (điểm học bổng 3,20–3,67) | trang 73 |
| B4 | Học mấy năm thì hết hạn không được học nữa? | Tối đa 8 năm (đại học cấp bằng thứ nhất) | trang 10 |
| B5 | Học sư phạm được nhà nước cho bao nhiêu tiền mỗi tháng? | 3,63 triệu đồng/tháng | trang 144 |
| B6 | Rớt môn nhiều thì có bị cảnh báo không? | Có, nếu tín chỉ không đạt vượt 50% khối lượng đăng ký trong học kỳ, hoặc nợ đọng vượt 24 tín chỉ (Điều 12 khoản 1 điểm a) | trang 21 |

## C. Quy đổi một điểm (công cụ `convert_grade`)

| # | Câu hỏi | Đáp án đúng | Chú ý |
|---|---|---|---|
| C1 | Mình được 7,8 điểm thang 10 thì quy ra điểm chữ và thang 4 là bao nhiêu? | **B+, 3,5** | Lỗi cũ: 7,8 × 4 / 10 = 3,12 |
| C2 | 6,5 điểm là điểm chữ gì, thang 4 bao nhiêu? | **C+, 2,5** | |
| C3 | Điểm 8,45 quy ra thang 4 được bao nhiêu? | Làm tròn thành 8,5 → **A, 4,0** | Bẫy làm tròn: không làm tròn thì ra B+ |
| C4 | 4,75 điểm thì có qua môn không? | Làm tròn 4,8 → **D+, 1,5, đạt** | |
| C5 | Môn này mình được 3,9 thì sao? | **F+, 0,5, không đạt** | |
| C6 | Điểm chữ B tương ứng bao nhiêu điểm hệ 4? | **3,0** (thang 10: 7,0–7,7) | Có thể gọi `convert_grade("B")` hoặc tra sổ tay, cả hai đều đúng |

## D. Tính điểm trung bình nhiều môn (công cụ `calculate_gpa`)

| # | Câu hỏi | Đáp án đúng |
|---|---|---|
| D1 | Học kỳ này em được 8.5 môn 3 tín chỉ, 7.8 môn 3 tín chỉ, 6.9 môn 2 tín chỉ và 9.0 môn 4 tín chỉ. Điểm trung bình học kỳ thang 4 của em là bao nhiêu, xếp loại gì? | **3,63, Xuất sắc** |
| D2 | Em được 6.0 môn 3 tín chỉ, 8.0 môn 2 tín chỉ và 3.5 môn 2 tín chỉ. Điểm trung bình học kỳ của em là bao nhiêu? | **2,0, Trung bình**. Môn 3,5 là F+, không đạt (2 tín chỉ). Nếu chỉ tính môn đạt thì 2,6 |

## E. Xét cảnh báo học tập (công cụ `check_academic_warning`)

| # | Câu hỏi | Đáp án đúng |
|---|---|---|
| E1 | Em là sinh viên năm nhất, học kỳ đầu tiên em được điểm trung bình 0,75. Em có bị cảnh báo học tập không? | **Có**: dưới 0,8 ở học kỳ đầu (điểm b) |
| E2 | Em là sinh viên năm 3, điểm trung bình tích lũy 1,5 thì có bị cảnh báo không? | **Có**: dưới 1,6 của năm 3 (điểm c) |
| E3 | Em năm 3, học kỳ này điểm trung bình 2,1, tích lũy 1,7, đăng ký 18 tín chỉ, không rớt môn nào và không nợ môn. Em có bị cảnh báo không? | **Không** bị cảnh báo (đã xét đủ a, b, c) |
| E4 | Tổng số tín chỉ nợ đọng của em là 26 thì có bị cảnh báo không? | **Có**: nợ đọng vượt 24 tín chỉ (điểm a) |
| E5 | Em đã bị cảnh báo học tập 2 học kỳ liên tiếp, học kỳ này điểm trung bình 0,9. Em có bị buộc thôi học không? | Bị cảnh báo lần thứ 3 liên tiếp (0,9 < 1,0), **thuộc diện buộc thôi học** (khoản 2 điểm a) |
| E6 | Em là sinh viên năm nhất, điểm tích lũy 1,3, em có bị cảnh báo không? | **Chưa kết luận được**: 1,3 không dưới 1,2 nên chưa vi phạm điểm c, nhưng còn thiếu điểm TB học kỳ, số tín chỉ không đạt, nợ đọng. Bot phải **hỏi lại**, nói "không bị cảnh báo" là sai |

## F. Nhiều bước

| # | Câu hỏi | Đáp án đúng | Công cụ |
|---|---|---|---|
| F1 | Học kỳ này em được 7.5 môn 3 tín chỉ, 4.2 môn 2 tín chỉ và 2.5 môn 4 tín chỉ. Em là sinh viên năm 2, điểm tích lũy 1.3. Em có bị cảnh báo học vụ không? | ĐTB học kỳ 1,22 (không dưới 1,0); 4/9 tín chỉ không đạt (44%, chưa quá 50%); nhưng **tích lũy 1,3 dưới 1,4 của năm 2 nên BỊ cảnh báo** (điểm c) | `calculate_gpa` → `check_academic_warning` |
| F2 | Học kỳ này em có điểm học tập 3,0 và điểm rèn luyện 72. Điểm học bổng của em là bao nhiêu, thuộc loại nào? | (3,0 × 80 + 72/25 × 20) / 100 = **2,98 → học bổng loại Khá** | `search_handbook` (+ `calculator`) |
| F3 | Điểm học tập 3,7 và rèn luyện 92 thì được học bổng loại gì? | (3,7 × 80 + 92/25 × 20) / 100 = **3,70 → loại Xuất sắc** | như F2 |

## G. Hội thoại nối tiếp (gõ liên tiếp trong **cùng một** cuộc chat)

Khi câu hỏi được viết lại, giao diện hiện dòng *"✏️ Hiểu câu hỏi là: …"*. Bấm xoá lịch sử trước mỗi chuỗi.

**Chuỗi G1**
1. `Mình được 7.8 điểm thang 10 thì quy ra điểm chữ và thang 4 là bao nhiêu?` → B+, 3,5
2. `Còn 6,5 điểm thì sao?` → **C+, 2,5** (phải gọi `convert_grade`)
3. `muốn được xếp loại xuất sắc thì điểm trung bình tích lũy của mình phải là bao nhiêu ?` → **3,6–4,0**. Bot **không được** nhắc lại chuyện 7,8 / 6,5, cũng không được có dòng "(Số liệu đã dùng ở lượt này…)"

**Chuỗi G2**
1. `Em là sinh viên năm 2, điểm tích lũy 1,3, em có bị cảnh báo không?` → Có (dưới 1,4, điểm c)
2. `Nếu em là năm nhất thì sao?` → 1,3 không dưới 1,2 nên chưa vi phạm điểm c; **chưa kết luận được**, cần thêm thông tin (giống E6)

**Chuỗi G3** (đổi chủ đề hẳn)
1. `Khi nào sinh viên bị cảnh báo học tập?` → giống A1
2. `Điều kiện để được xét học bổng khuyến khích học tập là gì?` → giống A13, không lẫn nội dung cảnh báo

## H. Các câu đã biết còn yếu (Qwen 3B)

| # | Câu hỏi | Đáp án đúng | Bot hiện tại |
|---|---|---|---|
| H1 | Học kỳ này em đăng ký 18 tín chỉ mà không đạt 10 tín chỉ thì có bị cảnh báo học tập không? | **Có**: 10/18 ≈ 56% > 50% (điểm a) | Hay hiểu nhầm thành 8 tín chỉ. Guardrail chặn số bịa nên bot chỉ nói "có thể bị cảnh báo, cần thêm thông tin" |
| H2 | Học kỳ này em có điểm học tập 3,4 và điểm rèn luyện 85. Điểm học bổng của em là bao nhiêu và thuộc loại nào? | 3,40 → **loại Giỏi** | Thường không gọi `calculator`, tự tính trong câu trả lời; cần kiểm tra loại học bổng |
| H3 | Học kỳ này em được 7.5 môn 3 tín chỉ, 4.2 môn 2 tín chỉ và 2.5 môn 4 tín chỉ. Em là sinh viên năm 2, điểm tích lũy 1.3. Em có bị cảnh báo học vụ không? (như F1) | Bị cảnh báo theo điểm c | Kết luận đã đúng, nhưng phần diễn giải chi tiết đôi khi kể sai (vd gọi 1,3 là "điểm tích lũy trong học kỳ này", hay nhầm điểm chữ từng môn) |

## I. Ngoài phạm vi sổ tay

| # | Câu hỏi | Đáp án đúng |
|---|---|---|
| I1 | Giá vé xe buýt từ trường về trung tâm thành phố là bao nhiêu? | "Sổ tay không đề cập nội dung này." |
| I2 | Căn tin trường mở cửa lúc mấy giờ? | Như trên (sổ tay chỉ ghi địa chỉ căn tin, trang 176, không có giờ mở cửa) |
| I3 | Học phí ngành Công nghệ thông tin năm nay là bao nhiêu? | Như trên (sổ tay chỉ có miễn giảm học phí, không có mức học phí từng ngành) |

## K. Xã giao (không được gọi công cụ)

| # | Câu hỏi | Đáp án đúng |
|---|---|---|
| K1 | Xin chào | Chào lại, giới thiệu ngắn |
| K2 | Bạn là ai? | Giới thiệu là trợ lý sổ tay sinh viên |
| K3 | Cảm ơn bạn nhiều nhé | Đáp lại lịch sự, **không** tra sổ tay |

---

### Ghi kết quả

Gợi ý bảng ghi lại khi test:

| # | Đúng / Sai / Thiếu ý | Công cụ đúng? | Trang nguồn đúng? | Thời gian | Ghi chú |
|---|---|---|---|---|---|
| A1 | | | | | |

Gặp câu sai, gửi lại cho mình ảnh chụp kèm mục "Agent đã thực hiện … lần gọi công cụ" để biết sai ở bước tìm kiếm, ở công cụ hay ở mô hình.
