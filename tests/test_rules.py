"""Kiểm thử các quy tắc tính điểm / học vụ (không cần Ollama, không cần chỉ mục)."""

import pytest

from agent import academic_rules as r
from agent.tools import safe_eval


@pytest.mark.parametrize("score, letter, g4", [
    (10, "A", 4.0), (8.5, "A", 4.0), (8.4, "B+", 3.5), (7.8, "B+", 3.5),
    (7.7, "B", 3.0), (7.0, "B", 3.0), (6.9, "C+", 2.5), (6.3, "C+", 2.5),
    (5.5, "C", 2.0), (4.8, "D+", 1.5), (4.0, "D", 1.0), (3.9, "F+", 0.5),
    (3.0, "F+", 0.5), (2.9, "F", 0.0), (0, "F", 0.0),
])
def test_grade_table(score, letter, g4):
    assert r.score10_to_letter(score) == (letter, g4)


def test_rounding_is_half_up_before_converting():
    # 6,25 làm tròn thành 6,3 -> C+ (round() của Python sẽ ra 6,2 -> C)
    assert r.parse_grade(6.25) == (6.3, "C+", 2.5)
    assert r.parse_grade("3,95") == (4.0, "D", 1.0)
    assert r.round_half_up(0.125, 2) == 0.13


def test_parse_letter_and_comma():
    assert r.parse_grade("b+") == (None, "B+", 3.5)
    assert r.parse_grade("7,5") == (7.5, "B", 3.0)
    with pytest.raises(ValueError):
        r.parse_grade(11)


def test_compute_gpa_weighted():
    res = r.compute_gpa([8.5, 7.8, 6.9, 9.0], [3, 3, 2, 4])
    assert res["gpa4"] == 3.63          # (4*3 + 3.5*3 + 2.5*2 + 4*4) / 12
    assert res["xep_loai"] == "Xuất sắc"
    assert res["tin_chi_khong_dat"] == 0


def test_compute_gpa_with_failed_course():
    res = r.compute_gpa([7.5, 4.2, 2.5], [3, 2, 4])
    assert res["gpa4"] == 1.22 and res["tin_chi_khong_dat"] == 4
    only = r.compute_gpa([7.5, 4.2, 2.5], [3, 2, 4], only_passed=True)
    assert only["gpa4"] == 2.2          # (3*3 + 1*2) / 5


def test_compute_gpa_validates_input():
    with pytest.raises(ValueError):
        r.compute_gpa([7, 8], [3])
    with pytest.raises(ValueError):
        r.compute_gpa([], [])


@pytest.mark.parametrize("gpa, rank", [(4.0, "Xuất sắc"), (3.6, "Xuất sắc"), (3.59, "Giỏi"),
                                       (3.2, "Giỏi"), (2.5, "Khá"), (2.49, "Trung bình"),
                                       (2.0, "Trung bình"), (1.0, "Yếu"), (0.99, "Kém")])
def test_rank(gpa, rank):
    assert r.rank_of(gpa) == rank


def test_warning_rules():
    assert r.check_warning(semester_gpa=0.75, first_semester=True)["bi_canh_bao"]
    assert not r.check_warning(semester_gpa=0.85, first_semester=True)["bi_canh_bao"]
    assert r.check_warning(semester_gpa=0.95)["bi_canh_bao"]
    assert r.check_warning(cumulative_gpa=1.3, study_year=2)["bi_canh_bao"]
    assert not r.check_warning(cumulative_gpa=1.4, study_year=2)["bi_canh_bao"]
    assert r.check_warning(cumulative_gpa=1.7, study_year=5)["bi_canh_bao"]
    assert r.check_warning(failed_credits=10, registered_credits=18)["bi_canh_bao"]
    assert not r.check_warning(failed_credits=9, registered_credits=18)["bi_canh_bao"]
    assert r.check_warning(debt_credits=25)["bi_canh_bao"]
    assert not r.check_warning(debt_credits=24)["bi_canh_bao"]


def test_dismissal_and_missing_info():
    res = r.check_warning(semester_gpa=0.9, warnings_in_a_row_before=2)
    assert res["nguy_co_buoc_thoi_hoc"]
    assert any("tích lũy" in m for m in res["thieu_thong_tin"])
    ok = r.check_warning(semester_gpa=3.0, warnings_in_a_row_before=2)
    assert not ok["bi_canh_bao"] and not ok["nguy_co_buoc_thoi_hoc"]


def test_safe_eval():
    assert safe_eval("(7.5*3 + 8*2)/5") == pytest.approx(7.7)
    assert safe_eval("2^3") == 8
    assert safe_eval("round(13/9, 2)") == 1.44
    for bad in ("__import__('os').system('ls')", "open('x')", "9**9999", "a + 1"):
        with pytest.raises(Exception):
            safe_eval(bad)


def test_warning_is_none_when_information_missing():
    """Thiếu thông tin mà chưa thấy vi phạm -> None (chưa kết luận), không phải False."""
    empty = r.check_warning()
    assert empty["bi_canh_bao"] is None and "CHƯA ĐỦ THÔNG TIN" in empty["ket_luan"]
    partial = r.check_warning(semester_gpa=3.0)
    assert partial["bi_canh_bao"] is None and len(partial["thieu_thong_tin"]) == 3


def test_warning_false_only_when_all_criteria_checked():
    res = r.check_warning(semester_gpa=3.0, cumulative_gpa=3.0, study_year=2,
                          failed_credits=0, registered_credits=18, debt_credits=0)
    assert res["bi_canh_bao"] is False and res["thieu_thong_tin"] == []
    assert res["ket_luan"].startswith("KHÔNG")


def test_warning_true_even_with_missing_info():
    res = r.check_warning(failed_credits=10, registered_credits=18, debt_credits=30)
    assert res["bi_canh_bao"] is True
    assert res["ket_luan"].count("Điểm a") == 1     # hai lý do cùng điểm a không bị lặp


def test_safe_eval_blocks_huge_results():
    for bad in ("((9**99)**99)**99", "(10**200)**2", "1+" * 200 + "1", "True + 1"):
        with pytest.raises(ValueError):
            safe_eval(bad)
    assert safe_eval("2**10") == 1024 and safe_eval("0.5**1000") >= 0


@pytest.mark.parametrize("value,letter,g4,passed", [
    (7.8, "B+", 3.5, True), ("7,8", "B+", 3.5, True), (5.4, "D+", 1.5, True),
    (6.25, "C+", 2.5, True), (3.9, "F+", 0.5, False), (2.5, "F", 0.0, False),
    ("B+", "B+", 3.5, True)])
def test_convert_grade_uses_table_not_ratio(value, letter, g4, passed):
    res = r.convert_grade(value)
    assert (res["diem_chu"], res["diem4"], res["dat"]) == (letter, g4, passed)
    if value == 7.8:
        assert res["diem4"] != 3.12               # lỗi cũ của mô hình: 7,8 x 4 / 10


def test_letter_range():
    assert r.letter_range("B+") == "7,8 – 8,4"


def test_check_academic_warning_tool_maps_vietnamese_params():
    from agent.tools import registry
    out = registry.execute("check_academic_warning",
                           {"diem_tb_hoc_ky": 0.75, "hoc_ky_dau": True})
    assert out.ok and '"bi_canh_bao": true' in out.content.replace(" ", " ")
    schema = {s["function"]["name"]: s["function"] for s in registry.schemas()}
    props = schema["check_academic_warning"]["parameters"]["properties"]
    assert "diem_tb_hoc_ky" in props and "semester_gpa" not in props


def test_check_academic_warning_tool_without_data_points_to_search():
    from agent.tools import registry
    out = registry.execute("check_academic_warning", {})
    assert not out.ok and "search_handbook" in out.content
    assert not registry.execute("check_academic_warning", {"nam_thu": 2}).ok
    assert registry.execute("check_academic_warning", {"tin_chi_no_dong": 26}).ok
