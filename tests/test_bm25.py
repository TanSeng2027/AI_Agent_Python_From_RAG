"""Kiểm thử tìm kiếm từ khoá BM25 và gộp xếp hạng RRF (Python thuần, không cần chromadb)."""

import math

import pytest

from bm25 import BM25, RRF_K, rrf_fuse, tokenize

DOCS = {
    "d12": "Sinh viên bị buộc thôi học trong các trường hợp sau: bị cảnh báo học tập 03 lần liên tiếp",
    "d16": "Sinh viên được xin nghỉ học tạm thời và tiếp nhận trở lại học",
    "d11": "Sinh viên được xếp loại học lực theo điểm trung bình học kỳ",
    "d02": "Tín chỉ được sử dụng để tính khối lượng học tập của sinh viên",
}


@pytest.fixture
def index():
    return BM25(list(DOCS), list(DOCS.values()))


def test_tokenize_lowercase_bigrams_and_stopwords():
    toks = tokenize("Điểm trung bình bao nhiêu thì bị BUỘC THÔI HỌC?")
    assert "buộc" in toks and "thôi_học" in toks and "buộc_thôi" in toks
    # từ để hỏi bị bỏ, kể cả trong cặp âm tiết
    assert not {"bao", "nhiêu", "thì", "bao_nhiêu", "nhiêu_thì"} & set(toks)


def test_tokenize_normalizes_unicode():
    nfd = "học"                      # "học" viết dạng tổ hợp (NFD)
    assert tokenize(nfd) == tokenize("học") == ["học"]


def test_rare_phrase_ranks_first(index):
    # "buộc thôi học" chỉ có ở d12 -> lên đầu dù "học" có ở mọi đoạn
    assert index.search("buộc thôi học", k=2)[0][0] == "d12"
    assert index.search("nghỉ học tạm thời", k=1)[0][0] == "d16"


def test_idf_common_term_lower_than_rare(index):
    assert index.idf["sinh"] < index.idf["buộc"]
    n, df = 4, 4                           # "sinh" có ở cả 4 đoạn
    assert index.idf["sinh"] == pytest.approx(math.log(1 + (n - df + 0.5) / (df + 0.5)))


def test_no_match_returns_empty(index):
    assert index.search("căn tin mở cửa", k=5) == []
    assert index.search("bao nhiêu?", k=5) == []       # chỉ toàn từ để hỏi


def test_ids_texts_length_mismatch():
    with pytest.raises(ValueError):
        BM25(["a"], ["x", "y"])


def test_rrf_prefers_documents_ranked_well_by_both():
    vector = ["d16", "d31", "d12"]         # tìm theo nghĩa xếp d12 thứ 3
    keyword = ["d12", "d40", "d16"]        # tìm theo từ khoá xếp d12 thứ 1
    fused = dict(rrf_fuse([vector, keyword]))
    assert fused["d12"] == pytest.approx(1 / (RRF_K + 3) + 1 / (RRF_K + 1))
    order = [d for d, _ in rrf_fuse([vector, keyword])]
    assert order[:2] == ["d12", "d16"]     # có mặt ở cả hai danh sách -> đứng đầu
    assert set(order[2:]) == {"d31", "d40"}


def test_evaluate_helpers():
    ev = pytest.importorskip("evaluate")   # import rag_core -> cần chromadb
    assert ev.parse_pages("22;78") == {22, 78} and ev.parse_pages("") == set()
    hits = [{"page": 75, "page_end": 76}, {"page": 21}, {"page": 22}]
    assert ev.first_hit_rank(hits, {22, 78}) == 3
    assert ev.first_hit_rank(hits, {76}) == 1          # đoạn trải trang 75-76
    assert ev.first_hit_rank(hits, {99}) is None
    assert ev.page_hit(hits, 21) and not ev.page_hit(hits, {30})
