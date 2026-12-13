"""
agent/academic_rules.py - Quy tắc tính điểm và xử lý học vụ, chép từ Sổ tay
sinh viên Khóa 50 (Quy chế đào tạo trình độ đại học):

  - Điều 10 khoản 2: điểm học phần làm tròn 1 chữ số thập phân, quy đổi điểm chữ
  - Điều 11 khoản 3: quy đổi điểm chữ -> thang điểm 4
  - Điều 11 khoản 5: điểm trung bình làm tròn 2 chữ số thập phân
  - Điều 11 khoản 6: xếp loại học lực
  - Điều 12 khoản 1, 2: cảnh báo học tập, buộc thôi học (đào tạo chính quy)

Đây là các hàm Python thuần (không gọi LLM, không cần chỉ mục), nên kết quả
tính toán luôn chính xác và kiểm thử được. Nếu dùng sổ tay khóa khác, hãy đối
chiếu và sửa các bảng bên dưới.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

# (điểm thang 10 thấp nhất, điểm chữ, điểm thang 4) - Điều 10 khoản 2a + Điều 11 khoản 3
GRADE_TABLE = [
    (8.5, "A", 4.0),
    (7.8, "B+", 3.5),
    (7.0, "B", 3.0),
    (6.3, "C+", 2.5),
    (5.5, "C", 2.0),
    (4.8, "D+", 1.5),
    (4.0, "D", 1.0),
    (3.0, "F+", 0.5),
    (0.0, "F", 0.0),
]
LETTER_TO_4 = {letter: g4 for _, letter, g4 in GRADE_TABLE}
PASS_LETTERS = {"A", "B+", "B", "C+", "C", "D+", "D"}

# (điểm thang 4 thấp nhất, xếp loại) - Điều 11 khoản 6
RANK_TABLE = [
    (3.6, "Xuất sắc"),
    (3.2, "Giỏi"),
    (2.5, "Khá"),
    (2.0, "Trung bình"),
    (1.0, "Yếu"),
    (0.0, "Kém"),
]

# Điều 12 khoản 1
SEM_GPA_MIN_FIRST = 0.8      # học kỳ đầu khóa
SEM_GPA_MIN = 1.0            # các học kỳ sau
CUM_GPA_MIN_BY_YEAR = {1: 1.2, 2: 1.4, 3: 1.6}   # năm 4 trở đi: 1.8
CUM_GPA_MIN_LATER = 1.8
FAILED_RATIO_MAX = 0.5       # tín chỉ không đạt / tín chỉ đăng ký trong học kỳ
DEBT_CREDITS_MAX = 24        # tổng tín chỉ nợ đọng từ đầu khóa
# Điều 12 khoản 2
DISMISS_CONSECUTIVE = 3
DISMISS_TOTAL = 4

SOURCE = "Sổ tay SV K50 – Quy chế đào tạo"


def round_half_up(x: float, digits: int) -> float:
    """Làm tròn kiểu thông thường (0,125 -> 0,13). Hàm round() có sẵn của Python
    làm tròn về số chẵn (round(0.125, 2) == 0.12, round(6.25, 1) == 6.2) và còn
    bị sai số nhị phân của float, nên không dùng được cho điểm."""
    q = Decimal(1).scaleb(-digits)
    return float(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def score10_to_letter(score: float) -> tuple[str, float]:
    """Điểm học phần thang 10 -> (điểm chữ, điểm thang 4)."""
    if not 0 <= score <= 10:
        raise ValueError(f"Điểm {score} nằm ngoài thang 0-10")
    s = round_half_up(score, 1)
    for low, letter, g4 in GRADE_TABLE:
        if s >= low:
            return letter, g4
    return "F", 0.0


def parse_grade(value: float | str) -> tuple[float | None, str, float]:
    """Nhận điểm thang 10 (7.5, '7,5') hoặc điểm chữ ('B+').
    Trả về (điểm thang 10 đã làm tròn hoặc None, điểm chữ, điểm thang 4)."""
    if isinstance(value, str):
        v = value.strip().upper().replace(" ", "")
        if v in LETTER_TO_4:
            return None, v, LETTER_TO_4[v]
        value = float(v.replace(",", "."))
    s = round_half_up(float(value), 1)
    letter, g4 = score10_to_letter(s)
    return s, letter, g4


def _fmt(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def letter_range(letter: str) -> str:
    """Khoảng điểm thang 10 của một điểm chữ, ví dụ "B+" -> "7,8 – 8,4"."""
    for i, (low, name, _) in enumerate(GRADE_TABLE):
        if name == letter:
            high = 10.0 if i == 0 else round(GRADE_TABLE[i - 1][0] - 0.1, 1)
            return f"{_fmt(low)} – {_fmt(high)}"
    raise ValueError(f"Không có điểm chữ {letter}")


def convert_grade(value: float | str) -> dict:
    """Quy đổi MỘT điểm học phần: thang 10 -> điểm chữ -> thang 4 (hoặc điểm chữ -> thang 4).
    Quy đổi theo BẢNG của quy chế, không phải nhân/chia tỉ lệ (7,8 -> B+ -> 3,5, không phải 3,12)."""
    s10, letter, g4 = parse_grade(value)
    return {
        "diem10_da_lam_tron": s10,
        "diem_chu": letter,
        "khoang_diem10_cua_diem_chu": letter_range(letter),
        "diem4": g4,
        "dat": letter in PASS_LETTERS,
        "ghi_chu": "Quy đổi theo bảng (Điều 10 khoản 2, Điều 11 khoản 3), không phải nhân chia tỉ lệ.",
        "can_cu": f"{SOURCE}, Điều 10 khoản 2; Điều 11 khoản 3",
    }


def rank_of(gpa4: float) -> str:
    for low, name in RANK_TABLE:
        if gpa4 >= low:
            return name
    return "Kém"


@dataclass
class CourseResult:
    score10: float | None
    letter: str
    grade4: float
    credits: int
    passed: bool


def compute_gpa(grades: list[float | str], credits: list[int],
                only_passed: bool = False) -> dict:
    if not grades:
        raise ValueError("Cần ít nhất một học phần")
    if len(grades) != len(credits):
        raise ValueError(f"Số điểm ({len(grades)}) khác số tín chỉ ({len(credits)})")
    if any(c <= 0 for c in credits):
        raise ValueError("Số tín chỉ phải lớn hơn 0")

    courses = []
    for g, c in zip(grades, credits):
        s10, letter, g4 = parse_grade(g)
        courses.append(CourseResult(s10, letter, g4, int(c), letter in PASS_LETTERS))

    counted = [x for x in courses if x.passed] if only_passed else courses
    total_credits = sum(x.credits for x in counted)
    if total_credits == 0:
        raise ValueError("Không có học phần nào được tính điểm trung bình")
    gpa4 = round_half_up(sum(x.grade4 * x.credits for x in counted) / total_credits, 2)
    with10 = [x for x in counted if x.score10 is not None]
    gpa10 = None
    if len(with10) == len(counted):
        gpa10 = round_half_up(sum(x.score10 * x.credits for x in with10) / total_credits, 2)

    failed = [x for x in courses if not x.passed]
    return {
        "gpa4": gpa4,
        "gpa10_tham_khao": gpa10,
        "xep_loai": rank_of(gpa4),
        "tong_tin_chi_tinh_diem": total_credits,
        "tin_chi_khong_dat": sum(x.credits for x in failed),
        "hoc_phan": [{"diem10": x.score10, "diem_chu": x.letter, "diem4": x.grade4,
                      "tin_chi": x.credits, "dat": x.passed} for x in courses],
        "can_cu": f"{SOURCE}, Điều 10 khoản 2; Điều 11 khoản 3, 5, 6",
    }


def check_warning(semester_gpa: float | None = None,
                  cumulative_gpa: float | None = None,
                  study_year: int | None = None,
                  first_semester: bool = False,
                  failed_credits: int | None = None,
                  registered_credits: int | None = None,
                  debt_credits: int | None = None,
                  warnings_in_a_row_before: int = 0,
                  total_warnings_before: int = 0) -> dict:
    """Xét cảnh báo học tập cuối học kỳ chính (Điều 12 khoản 1) và nguy cơ
    buộc thôi học (Điều 12 khoản 2a, 2b). Thông tin nào không có thì bỏ qua
    và ghi vào 'thieu_thong_tin'.

    'bi_canh_bao' có ba giá trị:
      True  - vi phạm ít nhất một tiêu chí (chỉ cần một tiêu chí là đủ bị cảnh báo)
      False - đã xét ĐỦ cả ba điểm a, b, c và không vi phạm tiêu chí nào
      None  - các tiêu chí đã xét chưa vi phạm nhưng còn thiếu thông tin, CHƯA kết luận được
    Không trả False khi thiếu dữ liệu, vì mô hình nhỏ dễ đọc thành "không bị cảnh báo".
    """
    reasons, missing = [], []

    # Điểm a
    if failed_credits is not None and registered_credits:
        ratio = failed_credits / registered_credits
        if ratio > FAILED_RATIO_MAX:
            reasons.append(f"Điểm a: {failed_credits}/{registered_credits} tín chỉ không đạt "
                           f"({ratio:.0%}) vượt quá 50% khối lượng đăng ký trong học kỳ")
    else:
        missing.append("số tín chỉ không đạt và số tín chỉ đã đăng ký trong học kỳ")
    if debt_credits is not None:
        if debt_credits > DEBT_CREDITS_MAX:
            reasons.append(f"Điểm a: tổng tín chỉ nợ đọng {debt_credits} vượt quá "
                           f"{DEBT_CREDITS_MAX}")
    else:
        missing.append("tổng số tín chỉ nợ đọng từ đầu khóa")

    # Điểm b
    if semester_gpa is not None:
        limit = SEM_GPA_MIN_FIRST if first_semester else SEM_GPA_MIN
        if semester_gpa < limit:
            which = "học kỳ đầu của khóa" if first_semester else "các học kỳ tiếp theo"
            reasons.append(f"Điểm b: điểm TB học kỳ {semester_gpa} dưới {limit} ({which})")
    else:
        missing.append("điểm trung bình học kỳ (thang 4)")

    # Điểm c
    if cumulative_gpa is not None and study_year:
        limit = CUM_GPA_MIN_BY_YEAR.get(study_year, CUM_GPA_MIN_LATER)
        if cumulative_gpa < limit:
            reasons.append(f"Điểm c: điểm TB tích lũy {cumulative_gpa} dưới {limit} "
                           f"(sinh viên trình độ năm thứ {study_year})")
    else:
        missing.append("điểm trung bình tích lũy (thang 4) và trình độ năm thứ mấy")

    if reasons:
        warned = True
        points = dict.fromkeys(r.split(":")[0] for r in reasons)   # bỏ trùng, giữ thứ tự
        conclusion = "BỊ cảnh báo học tập theo Điều 12 khoản 1: " + ", ".join(points) + "."
    elif missing:
        warned = None
        conclusion = ("CHƯA ĐỦ THÔNG TIN để kết luận: các tiêu chí đã xét chưa vi phạm, nhưng "
                      "còn thiếu " + ", ".join(missing) + ". Hãy hỏi thêm người dùng các thông "
                      "tin này, không được kết luận là không bị cảnh báo.")
    else:
        warned = False
        conclusion = "KHÔNG bị cảnh báo học tập: đã xét đủ điểm a, b, c và không vi phạm."

    dismiss = []
    if warned:
        if warnings_in_a_row_before + 1 >= DISMISS_CONSECUTIVE:
            dismiss.append(f"Khoản 2a: đây sẽ là lần cảnh báo thứ "
                           f"{warnings_in_a_row_before + 1} liên tiếp")
        if total_warnings_before + 1 >= DISMISS_TOTAL:
            dismiss.append(f"Khoản 2b: đây sẽ là lần cảnh báo thứ "
                           f"{total_warnings_before + 1} tính từ đầu khóa")

    return {
        "bi_canh_bao": warned,
        "ket_luan": conclusion,
        "ly_do": reasons,
        "nguy_co_buoc_thoi_hoc": dismiss,
        "thieu_thong_tin": missing,
        "can_cu": f"{SOURCE}, Điều 12 khoản 1, 2 (hình thức chính quy)",
    }
