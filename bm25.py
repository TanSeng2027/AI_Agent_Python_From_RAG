"""
bm25.py - Tìm kiếm theo từ khoá (BM25) và gộp kết quả bằng Reciprocal Rank Fusion.

Viết bằng Python thuần (không cần thư viện ngoài) để dùng cho TÌM KIẾM LAI trong
rag_core.py:

    câu hỏi ─┬─► tìm theo nghĩa (vector, ChromaDB) ──► danh sách hạng A ─┐
             └─► tìm theo từ khoá (BM25, file này) ──► danh sách hạng B ─┴─► RRF ─► top-K

Vì sao cần: mô hình embedding nhỏ (MiniLM) hiểu sai các thuật ngữ ngắn. Ví dụ hỏi
"buộc thôi học" thì Điều 12 khoản 2 không lọt top-10 tìm theo nghĩa, trong khi đoạn
đó chứa đúng cụm "buộc thôi học" (cụm hiếm trong sổ tay) nên BM25 xếp rất cao.

Công thức BM25 cho một đoạn D và câu hỏi Q:

    score(D, Q) = Σ_{t ∈ Q}  IDF(t) · tf(t, D) · (k1 + 1)
                             ─────────────────────────────────────────────
                             tf(t, D) + k1 · (1 - b + b · |D| / avgdl)

    IDF(t) = ln(1 + (N - n(t) + 0.5) / (n(t) + 0.5))

  tf(t, D): số lần từ t xuất hiện trong D;  |D|: độ dài D;  avgdl: độ dài trung bình
  N: tổng số đoạn;  n(t): số đoạn chứa t  ->  từ càng hiếm, IDF càng lớn.
  k1 điều chỉnh mức "bão hoà" khi một từ lặp nhiều lần; b điều chỉnh mức phạt đoạn dài.
"""

from __future__ import annotations

import heapq
import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Iterable, Sequence

K1 = 1.5
B = 0.75
RRF_K = 60     # hằng số chuẩn của RRF (Cormack và cộng sự, 2009)

# Từ để hỏi / xưng hô / hư từ rất phổ biến. Phải bỏ vì các từ để hỏi ("bao nhiêu", "gì",
# "nào") HIẾM trong văn bản quy chế -> IDF cao -> kéo nhầm những đoạn tình cờ chứa chúng.
STOPWORDS = frozenset("""
    bao nhiêu gì nào sao thì là và của các những có được em mình tôi tớ bạn ạ à ơi
    vậy thế nhỉ nhé nha hả muốn hỏi xin ai đâu mấy
""".split())

_WORD_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Tách văn bản tiếng Việt thành các "từ" để đếm.

    Tiếng Việt viết cách nhau theo âm tiết ("buộc", "thôi", "học"), một âm tiết đứng
    riêng thường mơ hồ ("học" có ở khắp nơi). Vì vậy ngoài âm tiết đơn, thêm cả cặp
    âm tiết liền nhau ("buộc_thôi", "thôi_học") để bắt được cụm từ.
    """
    words = _WORD_RE.findall(unicodedata.normalize("NFC", text).lower())
    unigrams = [w for w in words if w not in STOPWORDS]
    bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])
               if a not in STOPWORDS and b not in STOPWORDS]
    return unigrams + bigrams


class BM25:
    """Chỉ mục BM25 trong bộ nhớ, dựng một lần từ danh sách (id, văn bản)."""

    def __init__(self, ids: Sequence[str], texts: Sequence[str], k1: float = K1, b: float = B):
        if len(ids) != len(texts):
            raise ValueError("ids và texts phải cùng độ dài")
        self.ids = list(ids)
        self.k1, self.b = k1, b
        docs = [tokenize(t) for t in texts]
        self.doc_len = [len(d) for d in docs]
        self.avgdl = (sum(self.doc_len) / len(docs)) if docs else 0.0
        # chỉ mục ngược: từ -> [(vị trí đoạn, số lần xuất hiện)]
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                self.postings[term].append((i, tf))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.postings.items()}

    def __len__(self) -> int:
        return len(self.ids)

    def scores(self, query: str) -> dict[int, float]:
        """Điểm BM25 của mọi đoạn có chứa ít nhất một từ của câu hỏi."""
        acc: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                acc[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return acc

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Top-k (id, điểm BM25), điểm giảm dần. Đoạn không chứa từ nào thì không có mặt."""
        top = heapq.nlargest(k, self.scores(query).items(), key=lambda t: t[1])
        return [(self.ids[i], round(s, 4)) for i, s in top]


def rrf_fuse(rankings: Iterable[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: gộp nhiều danh sách xếp hạng thành một.

        điểm(d) = Σ  1 / (k + hạng của d trong từng danh sách)     (hạng tính từ 1)

    Chỉ dùng THỨ HẠNG nên không cần đưa điểm cosine (0..1) và điểm BM25 (0..vài chục)
    về cùng thang. Đoạn được cả hai cách xếp khá cao sẽ thắng đoạn chỉ một cách thích.
    """
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, id_ in enumerate(ranking, start=1):
            fused[id_] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda t: (-t[1], t[0]))
