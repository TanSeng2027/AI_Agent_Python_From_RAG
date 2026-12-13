"""
rag_core.py - Lõi RAG cho ứng dụng tra cứu Sổ tay sinh viên.

Luồng xử lý:
  Pha 1 (lập chỉ mục): PDF -> trích xuất văn bản theo trang -> bỏ header/footer
                        -> tách theo văn bản (Quy chế, Thông báo...) và mục
                           ("Điều N", tiêu đề in hoa, "Chương", "I. ...")
                        -> chia chunk theo "khoản", không vượt giới hạn token
                           của mô hình embedding -> embedding -> ChromaDB
  Pha 2 (hỏi đáp):     câu hỏi -> chuẩn hoá từ ngữ -> TÌM KIẾM LAI: vector (ChromaDB)
                           + từ khoá (BM25, bm25.py), gộp bằng RRF -> top-K -> lọc theo ngưỡng
                        -> mở rộng: lấy thêm chunk cùng mục với các đoạn đạt ngưỡng
                        -> ghép prompt -> Qwen (chạy cục bộ qua Ollama)
"""

import logging
import os
import re
import threading
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

try:
    import pymupdf as fitz  # PyMuPDF (tên mới)
except ImportError:
    import fitz  # PyMuPDF bản cũ
import chromadb
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

from bm25 import BM25, rrf_fuse

log = logging.getLogger("rag_core")
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(name)s] %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False

# ============================================================
# CẤU HÌNH (có thể ghi đè bằng biến môi trường, trừ mô hình LLM)
# ============================================================
EMBED_MODEL_NAME = os.getenv(
    "EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "so_tay_sv")
# Tăng số này mỗi khi đổi cách chia chunk / metadata -> chỉ mục cũ bị báo "lỗi thời"
INDEX_SCHEMA = 2

CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "65"))       # số từ tối đa mỗi chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "15"))   # 0 = không chồng lấn
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.30"))       # ngưỡng tương đồng tuyệt đối
REL_SCORE_GAP = float(os.getenv("REL_SCORE_GAP", "0.10"))  # ngưỡng tương đối so với top

# Cách tìm: "vector" (chỉ theo nghĩa, như bản v2), "bm25" (chỉ theo từ khoá),
# "hybrid" (cả hai, gộp bằng Reciprocal Rank Fusion). So sánh: python evaluate.py --compare
RETRIEVAL_MODES = ("vector", "bm25", "hybrid")
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")
if RETRIEVAL_MODE not in RETRIEVAL_MODES:
    raise ValueError(f"RETRIEVAL_MODE phải là một trong {RETRIEVAL_MODES}")
HYBRID_CANDIDATES = int(os.getenv("HYBRID_CANDIDATES", "30"))  # số ứng viên lấy từ mỗi cách
USE_QUERY_SYNONYMS = os.getenv("QUERY_SYNONYMS", "1") == "1"

# Mở rộng: lấy thêm chunk cùng mục với các đoạn đạt ngưỡng (ưu tiên chunk liền kề)
EXPAND_SECTIONS = os.getenv("EXPAND_SECTIONS", "1") == "1"
EXPAND_TOP_N = int(os.getenv("EXPAND_TOP_N", "3"))         # số đoạn gốc được mở rộng
EXPAND_MAX_CHUNKS = int(os.getenv("EXPAND_MAX_CHUNKS", "12"))  # v3.1: 8 -> 12 (xem tim_kiem_lai.md)
MAX_CONTEXT_WORDS = int(os.getenv("MAX_CONTEXT_WORDS", "1500"))  # chặn context phình

# LLM: cố định Qwen 2.5 3B chạy cục bộ qua Ollama
LLM_PROVIDER = "ollama"
LLM_MODEL = "qwen2.5:3b"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))  # mặc định của Ollama quá nhỏ
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "300"))         # giây tối đa cho mỗi lần gọi
LLM_NUM_PREDICT = int(os.getenv("LLM_NUM_PREDICT", "1024"))  # token tối đa mỗi lần sinh

NOT_FOUND_MSG = "Sổ tay không đề cập nội dung này."

# "Điều 12." / "Điều 12:" ở đầu dòng (bắt buộc có dấu để không bắt nhầm
# câu dẫn chiếu kiểu "Điều 6 của Nghị định này ...")
HEADING_RE = re.compile(r"^(Điều|ĐIỀU)\s+\d+[a-zA-Z]?\s*[.:]")
# "Chương I", "Phần 4" (có thể kèm tiêu đề in hoa trên cùng dòng)
CHAPTER_RE = re.compile(r"^(Chương|CHƯƠNG|Phần|PHẦN)\s+([IVXLC]+|\d+)\b\.?\s*(.*)$")
# Mục La Mã in hoa: "I. ĐỐI TƯỢNG MIỄN, GIẢM HỌC PHÍ"
ROMAN_RE = re.compile(r"^[IVX]+\.\s+\S")
# Đầu một văn bản mới (quốc hiệu / cơ quan ban hành)
DOC_START_RE = re.compile(
    r"^(CỘNG HÒA|CỘNG HOÀ) XÃ HỘI CHỦ NGHĨA VIỆT NAM|^(BỘ GIÁO DỤC VÀ ĐÀO TẠO|CHÍNH PHỦ)$")
# Loại văn bản đứng riêng một dòng
DOC_TYPE_RE = re.compile(
    r"^(QUY CHẾ|QUY ĐỊNH|QUY TRÌNH|THÔNG BÁO|NGHỊ ĐỊNH|QUYẾT ĐỊNH|HƯỚNG DẪN|THÔNG TƯ)$")
# Ranh giới "khoản" ở đầu dòng: "1." / "1.2." / "a)" / "-" / "–" / "•" / "+"
KHOAN_RE = re.compile(r"^(\d+(\.\d+)*\.|[a-zđ]\)|[-–•+*])\s+")

_DOC_HEADER_MAX_LINES = 15   # quá số dòng này mà chưa thấy loại văn bản -> không phải đầu văn bản
_FILL_RE = re.compile(r"[.…_]{4,}")   # dòng chấm/gạch dưới để điền biểu mẫu


# ============================================================
# 1. ĐỌC PDF
# ============================================================
def extract_pages(pdf_path):
    """Trả về list[{"page": số trang (bắt đầu từ 1), "text": nội dung}]."""
    pages = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            text = unicodedata.normalize("NFC", page.get_text("text"))
            pages.append({"page": i, "text": text})
    return pages


def is_scanned(pages, min_chars_per_page=30):
    """PDF scan (ảnh) gần như không trích được chữ."""
    if not pages:
        return True
    total = sum(len(p["text"].strip()) for p in pages)
    return total / len(pages) < min_chars_per_page


def _normalize_line(line):
    # Bỏ hẳn số và gộp khoảng trắng: "8   SỔ TAY ... KHÓA 50" (trang chẵn) và
    # "SỔ TAY ... KHÓA 50   9" (trang lẻ) được xem là cùng một dòng lặp
    return re.sub(r"\s+", " ", re.sub(r"\d+", "", line.lower())).strip()


def remove_repeated_lines(pages, ratio=0.4):
    """Loại header/footer (dòng ngắn lặp trên > ratio số trang) và dòng chỉ có số trang."""
    if len(pages) < 4:
        return pages
    counter = Counter()
    for p in pages:
        counter.update({_normalize_line(l) for l in p["text"].splitlines() if l.strip()})
    threshold = len(pages) * ratio
    repeated = {l for l, c in counter.items()
                if c > threshold and len(l) < 120 and sum(ch.isalpha() for ch in l) >= 3}

    cleaned = []
    for p in pages:
        lines = [l for l in p["text"].splitlines()
                 if l.strip() and l.strip() != str(p["page"])
                 and _normalize_line(l) not in repeated]
        cleaned.append({"page": p["page"], "text": "\n".join(lines)})
    return cleaned


# ============================================================
# 2. TÁCH MỤC VÀ CHIA CHUNK
# ============================================================
def _is_upper_heading(s):
    """Dòng tiêu đề in hoa, ví dụ "NHỮNG QUY ĐỊNH CHUNG"."""
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 8 or len(s) > 100 or len(s.split()) < 2 or s.endswith(";"):
        return False
    return sum(c.isupper() for c in letters) / len(letters) >= 0.9


@dataclass
class Section:
    title: str
    doc: str = ""
    chapter: str = ""
    kind: str = "text"          # "dieu" | "doc_header" | "heading" | "text"
    lines: list = field(default_factory=list)   # [(dòng, số trang)]
    n_head: int = 0             # số dòng tiêu đề ở đầu mục
    has_body: bool = False
    sid: int = -1               # mã mục duy nhất, gán khi đóng mục

    def add(self, line, page, heading=False):
        self.lines.append((line, page))
        if heading and not self.has_body:
            self.n_head = len(self.lines)
        else:
            self.has_body = True


def build_sections(pages):
    """Gom văn bản thành các mục.

    Mục mới bắt đầu ở: "Điều N.", đầu văn bản (quốc hiệu + loại văn bản),
    "Chương"/"Phần", mục La Mã "I. ...", hoặc dòng tiêu đề in hoa.
    Mỗi mục nhớ tên văn bản chứa nó (doc) để phân biệt các Điều trùng tên
    giữa các quy chế khác nhau.
    """
    sections = []
    doc = chapter = ""
    want_subject = False      # dòng ngay sau "QUY CHẾ"/"THÔNG BÁO" là tên văn bản
    want_chapter_title = False
    cur = Section(title="Phần mở đầu")

    def close():
        # Bỏ mục chỉ có tiêu đề (ví dụ "Chương I NHỮNG QUY ĐỊNH CHUNG" ngay trước Điều 1)
        if cur.has_body:
            cur.sid = len(sections)
            sections.append(cur)

    for p in pages:
        for raw in p["text"].splitlines():
            # Dòng chấm/gạch để điền biểu mẫu ("..........", "______") là nhiễu
            s = _FILL_RE.sub(" … ", raw).strip()
            if not any(ch.isalnum() for ch in s):
                continue
            pg = p["page"]

            # Đầu văn bản kéo dài quá lâu mà không thấy loại văn bản -> mục thường
            if (cur.kind == "doc_header" and not want_subject and not doc
                    and len(cur.lines) > _DOC_HEADER_MAX_LINES):
                cur.kind = "text"

            if DOC_START_RE.match(s):
                if cur.kind != "doc_header":
                    close()
                    doc = chapter = ""
                    cur = Section(title=s, kind="doc_header")
                cur.add(s, pg, heading=True)
                continue

            if DOC_TYPE_RE.match(s):
                if cur.kind != "doc_header" or doc:
                    close()
                    chapter = ""
                    cur = Section(title=s, kind="doc_header")
                doc = s
                want_subject = True
                cur.title = cur.doc = doc
                cur.add(s, pg, heading=True)
                continue

            if want_subject:
                doc = f"{doc} {s}"[:120]
                cur.title = cur.doc = doc
                want_subject = False
                cur.add(s, pg)
                continue

            if HEADING_RE.match(s):
                close()
                cur = Section(title=s[:120], doc=doc, chapter=chapter, kind="dieu")
                cur.add(s, pg, heading=True)
                want_chapter_title = False
                continue

            m = CHAPTER_RE.match(s)
            if m and (not m.group(3) or _is_upper_heading(m.group(3))):
                close()
                # "Phần 1..4" (số Ả Rập) là phần lớn của sổ tay, chứa nhiều văn bản;
                # "Phần I" (La Mã) là phần bên trong một văn bản
                if m.group(1) in ("Phần", "PHẦN") and m.group(2).isdigit():
                    doc = ""
                chapter = s[:100]
                want_chapter_title = not m.group(3)
                cur = Section(title=chapter, doc=doc, chapter=chapter, kind="heading")
                cur.add(s, pg, heading=True)
                continue

            in_open_header = cur.kind == "doc_header" and not doc
            is_heading = (not in_open_header and
                          (_is_upper_heading(s) or (ROMAN_RE.match(s) and _is_upper_heading(s[2:]))))
            if is_heading:
                if want_chapter_title:
                    chapter = f"{chapter} {s}"[:150]
                if cur.has_body or cur.kind in ("dieu", "doc_header"):
                    close()
                    cur = Section(title=s[:150], doc=doc, chapter=chapter, kind="heading")
                else:   # tiêu đề nhiều dòng liền nhau -> nối vào tên mục
                    cur.title = f"{cur.title} {s}"[:150]
                cur.chapter = chapter
                cur.add(s, pg, heading=True)
                continue

            want_chapter_title = False
            cur.add(s, pg)
    close()
    return sections


def _section_units(section):
    """Tách mục thành các 'khoản' (list[(từ, trang)]).

    Khoản mới bắt đầu ở dòng khớp KHOAN_RE. Dòng tiêu đề và dòng nội dung
    đầu tiên luôn nằm chung khoản đầu, nên không có chunk chỉ chứa tên Điều.
    """
    units, cur = [], []
    for idx, (line, pg) in enumerate(section.lines):
        if idx > section.n_head and cur and KHOAN_RE.match(line):
            units.append(cur)
            cur = []
        cur.extend((w, pg) for w in line.split())
    if cur:
        units.append(cur)
    return units


def _join(words):
    return " ".join(w for w, _ in words)


def _short_title(title, max_words=12):
    words = title.split()
    return " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")


def _make_fits(max_words, token_len, token_limit):
    def fits(text):
        if len(text.split()) > max_words:
            return False
        return token_len is None or token_len(text) <= token_limit
    return fits


def _split_long_unit(unit, prefix, max_words, overlap_words, fits):
    """Cắt một khoản quá dài thành các mảnh vừa ngân sách (tính cả tiền tố "(tiếp)")."""
    budget = max(5, max_words - len(prefix.split()))
    pieces, start, n = [], 0, len(unit)
    while start < n:
        end = min(start + budget, n)
        while end - start > 5 and not fits(prefix + _join(unit[start:end])):
            end = start + max(5, int((end - start) * 0.85))
        pieces.append(unit[start:end])
        if end >= n:
            break
        ov = min(overlap_words, (end - start) // 4)
        start = max(end - ov, start + 1)
    return pieces


def split_section(section, max_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP,
                  token_len=None, token_limit=None):
    """Cắt một mục thành chunk theo ranh giới khoản.

    - Gói nhiều khoản liền nhau vào 1 chunk, không cắt giữa khoản
      (trừ khoản dài hơn ngân sách: cắt theo từ, chồng lấn tối đa `overlap` từ).
    - overlap > 0: chunk sau lặp lại khoản cuối của chunk trước nếu còn chỗ.
    - Chunk thứ 2 trở đi có tiền tố "<tên mục> (tiếp):" để giữ ngữ cảnh.
    - Không chunk nào vượt max_words từ hay token_limit token (nếu truyền token_len).
    """
    fits = _make_fits(max_words, token_len, token_limit)
    prefix = f"{_short_title(section.title)} (tiếp): "
    overlap_words = min(overlap, max_words // 4)

    pieces = []
    for unit in _section_units(section):
        if fits(prefix + _join(unit)):
            pieces.append(unit)
        else:
            pieces.extend(_split_long_unit(unit, prefix, max_words, overlap_words, fits))

    # Gói tham lam các mảnh liền nhau (lưu theo chỉ số mảnh)
    packs, cur = [], []
    for i, piece in enumerate(pieces):
        pre = prefix if packs else ""
        if cur and not fits(pre + _join([wp for j in cur + [i] for wp in pieces[j]])):
            packs.append(cur)
            cur = []
        cur.append(i)
    if cur:
        packs.append(cur)

    # Chồng lấn: thêm mảnh cuối của chunk trước nếu chunk trước có >= 2 mảnh
    # (tránh chunk mới chứa trọn chunk cũ) và vẫn vừa ngân sách
    if overlap > 0:
        for k in range(len(packs) - 1, 0, -1):
            prev = packs[k - 1]
            if len(prev) >= 2:
                cand = [prev[-1]] + packs[k]
                if fits(prefix + _join([wp for j in cand for wp in pieces[j]])):
                    packs[k] = cand

    chunks = []
    for k, pack in enumerate(packs):
        flat = [wp for j in pack for wp in pieces[j]]
        body = _join(flat)
        pages_in = sorted({pg for _, pg in flat})
        chunks.append({
            "text": body if k == 0 else prefix + body,
            "page": pages_in[0],
            "page_end": pages_in[-1],
            "section": section.title,
            "section_id": section.sid,
            "doc": section.doc,
            "chapter": section.chapter,
        })
    return chunks


def make_chunks(pages, max_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP,
                token_len=None, token_limit=None):
    chunks = []
    for sec in build_sections(pages):
        chunks.extend(split_section(sec, max_words, overlap, token_len, token_limit))
    for i, c in enumerate(chunks):
        c["chunk_idx"] = i
    return chunks


# ============================================================
# 3. EMBEDDING + CHROMADB
# ============================================================
_embed_model = None
_chroma_client = None
_init_lock = threading.Lock()


def get_embed_model():
    global _embed_model
    if _embed_model is None:
        with _init_lock:
            if _embed_model is None:
                _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def get_chroma():
    global _chroma_client
    if _chroma_client is None:
        with _init_lock:
            if _chroma_client is None:
                _chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _chroma_client


def embed(texts):
    """Vector đã chuẩn hoá về độ dài 1 -> cosine = tích vô hướng."""
    return get_embed_model().encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    ).tolist()


def _token_counter():
    """Trả về (hàm đếm token, giới hạn token nội dung) của mô hình embedding."""
    model = get_embed_model()
    tok = model.tokenizer
    limit = model.max_seq_length - 2          # chừa chỗ cho [CLS] và [SEP]
    return (lambda t: len(tok.encode(t, add_special_tokens=False, verbose=False))), limit


def _drop_collection(client, name):
    try:
        client.delete_collection(name)
    except Exception:
        pass


def build_index(pdf_path, max_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP,
                name=COLLECTION_NAME, batch_size=128):
    """Lập chỉ mục lại từ đầu cho một file PDF. Trả về thống kê.

    Ghi vào collection tạm rồi mới thay collection cũ, nên nếu lỗi giữa
    chừng thì chỉ mục đang dùng vẫn còn nguyên.
    """
    pages = extract_pages(pdf_path)
    if is_scanned(pages):
        raise ValueError("PDF có vẻ là ảnh scan (không trích được chữ). "
                         "Cần OCR trước khi lập chỉ mục.")
    pages = remove_repeated_lines(pages)
    token_len, limit = _token_counter()
    chunks = make_chunks(pages, max_words, overlap, token_len, limit)
    if not chunks:
        raise ValueError("Không tạo được đoạn văn bản nào từ file PDF.")

    client = get_chroma()
    tmp_name = f"{name}__building"
    _drop_collection(client, tmp_name)
    col = client.create_collection(
        tmp_name, metadata={"hnsw:space": "cosine", "schema": INDEX_SCHEMA})
    try:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            col.add(
                ids=[f"c{c['chunk_idx']}" for c in batch],
                documents=[c["text"] for c in batch],
                embeddings=embed([c["text"] for c in batch]),
                metadatas=[{k: c[k] for k in ("page", "page_end", "section", "section_id",
                                              "doc", "chapter", "chunk_idx")}
                           for c in batch],
            )
    except Exception:
        _drop_collection(client, tmp_name)
        raise
    _drop_collection(client, name)
    col.modify(name=name)
    _bm25_cache.pop(name, None)      # chỉ mục BM25 dựng lại ở lần tìm kiếm tới

    too_long = sum(1 for c in chunks if token_len(c["text"]) > limit)
    if too_long:
        log.warning("CẢNH BÁO: %d/%d chunk vượt %d token.", too_long, len(chunks), limit)
    stats = {
        "pages": len(pages),
        "sections": len({c["section_id"] for c in chunks}),
        "chunks": len(chunks),
        "too_long": too_long,
        "token_limit": limit + 2,
    }
    log.info("Đã lập chỉ mục: %s", stats)
    return stats


def index_size(name=COLLECTION_NAME):
    try:
        return get_chroma().get_collection(name).count()
    except Exception:
        return 0


def index_is_current(name=COLLECTION_NAME):
    """False nếu chỉ mục được tạo bằng cách chia chunk cũ (cần lập chỉ mục lại)."""
    try:
        meta = get_chroma().get_collection(name).metadata or {}
    except Exception:
        return False
    return meta.get("schema") == INDEX_SCHEMA


# ============================================================
# 4. TRUY XUẤT
# ============================================================
def _make_hit(id_, doc, meta, score, expanded=False):
    return {
        "id": id_,
        "text": doc,
        "page": meta.get("page"),
        "page_end": meta.get("page_end"),
        "section": meta.get("section", ""),
        "doc": meta.get("doc", ""),
        "section_id": meta.get("section_id"),
        "chunk_idx": meta.get("chunk_idx"),
        "score": score,
        "expanded": expanded,   # True: lấy thêm cùng mục, không qua tìm kiếm vector
        "used": False,          # True: đã đưa vào prompt cho LLM
    }


# Cách nói thường ngày -> thuật ngữ trong sổ tay. Mô hình embedding nhỏ không hiểu
# đây là cùng một ý: ví dụ hỏi "cảnh báo học vụ" thì Điều 12 (sổ tay viết "cảnh báo
# học tập") chỉ xếp hạng 8 và bị loại khỏi top-5; đổi sang "cảnh báo học tập" thì lên hạng 2.
# Thêm cặp mới khi thấy câu hỏi tìm sai (chạy evaluate.py để kiểm tra Hit@K).
QUERY_SYNONYMS = [
    ("cảnh báo học vụ", "cảnh báo học tập"),
    ("xử lý học vụ", "xử lý kết quả học tập"),
    ("đuổi học", "buộc thôi học"),
    ("gpa", "điểm trung bình"),
    ("cpa", "điểm trung bình tích lũy"),
    ("điểm tb", "điểm trung bình"),
    ("đtb", "điểm trung bình"),
    ("điểm tích lũy", "điểm trung bình tích lũy"),
    ("rớt môn", "học phần không đạt"),
    ("trượt môn", "học phần không đạt"),
    ("nợ môn", "tín chỉ nợ đọng"),
]
_SYNONYM_RES = [(re.compile(rf"(?<!\w){re.escape(a)}(?!\w)", re.I), b) for a, b in QUERY_SYNONYMS]


def normalize_query(question):
    """Chuẩn hoá câu hỏi trước khi tìm kiếm: Unicode NFC (giống văn bản lúc lập chỉ
    mục) và thay cách nói thường ngày bằng thuật ngữ của sổ tay."""
    q = unicodedata.normalize("NFC", question)
    if USE_QUERY_SYNONYMS:
        for pattern, term in _SYNONYM_RES:
            q = pattern.sub(term, q)
    return q


_bm25_cache = {}          # tên collection -> (khoá phiên bản, BM25)
_bm25_lock = threading.Lock()


def get_bm25(name=COLLECTION_NAME):
    """Chỉ mục BM25 dựng từ chính các đoạn trong ChromaDB (không lưu ra đĩa, ~1 giây
    cho 2000 đoạn). Tự dựng lại khi collection đổi, kể cả khi tiến trình khác lập chỉ mục."""
    col = get_chroma().get_collection(name)
    key = (str(col.id), col.count())
    cached = _bm25_cache.get(name)
    if cached and cached[0] == key:
        return cached[1]
    with _bm25_lock:
        cached = _bm25_cache.get(name)
        if cached and cached[0] == key:
            return cached[1]
        t0 = time.time()
        got = col.get(include=["documents"])
        index = BM25(got["ids"], got["documents"])
        _bm25_cache[name] = (key, index)
        log.info("[BM25] dựng chỉ mục từ khoá cho %d đoạn (%.2fs)", len(index), time.time() - t0)
        return index


def _vector_search(col, qvec, n):
    res = col.query(query_embeddings=[qvec], n_results=n,
                    include=["documents", "metadatas", "distances"])
    return [_make_hit(i, doc, meta, round(1 - dist, 4))   # khoảng cách cosine -> tương đồng
            for i, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                          res["metadatas"][0], res["distances"][0])]


def retrieve(question, k=TOP_K, name=COLLECTION_NAME, mode=None):
    """Top-K đoạn liên quan nhất (chưa lọc ngưỡng, chưa mở rộng) — dùng cho cả đo Hit@K.

    mode: "vector" | "bm25" | "hybrid" (mặc định RETRIEVAL_MODE).
    Mọi chế độ đều trả về "score" = độ tương đồng cosine với câu hỏi (để lọc ngưỡng và
    hiển thị như cũ); chế độ bm25/hybrid thêm "bm25", "rank_vector", "rank_bm25", "rrf".
    """
    mode = mode or RETRIEVAL_MODE
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"mode phải là một trong {RETRIEVAL_MODES}")
    col = get_chroma().get_collection(name)
    n = col.count()
    if n == 0:
        return []
    query = normalize_query(question)
    if query != question:
        log.info("[RAG] chuẩn hoá câu hỏi: %r -> %r", question, query)
    qvec = embed([query])[0]
    if mode == "vector":
        return _vector_search(col, qvec, min(k, n))

    # --- bm25 / hybrid: lấy nhiều ứng viên từ mỗi cách rồi xếp lại ---
    n_cand = min(max(k, HYBRID_CANDIDATES), n)
    vec_hits = _vector_search(col, qvec, n_cand) if mode == "hybrid" else []
    bm_hits = get_bm25(name).search(query, n_cand)
    rank_vec = {h["id"]: r for r, h in enumerate(vec_hits, start=1)}
    rank_bm = {id_: r for r, (id_, _) in enumerate(bm_hits, start=1)}
    bm_score = dict(bm_hits)
    if mode == "hybrid":
        fused = rrf_fuse([[h["id"] for h in vec_hits], [id_ for id_, _ in bm_hits]])
    else:
        fused = [(id_, 0.0) for id_, _ in bm_hits]
    top = fused[:k]

    # Lấy văn bản + vector cho các đoạn chưa có (đoạn chỉ BM25 tìm thấy) để tính cosine
    by_id = {h["id"]: h for h in vec_hits}
    missing = [id_ for id_, _ in top if id_ not in by_id]
    if missing:
        got = col.get(ids=missing, include=["documents", "metadatas", "embeddings"])
        q = np.asarray(qvec)
        for id_, doc, meta, emb in zip(got["ids"], got["documents"], got["metadatas"],
                                       got["embeddings"]):
            by_id[id_] = _make_hit(id_, doc, meta, round(float(np.dot(q, emb)), 4))
    hits = []
    for id_, rrf in top:
        h = dict(by_id[id_], bm25=bm_score.get(id_, 0.0), rank_vector=rank_vec.get(id_),
                 rank_bm25=rank_bm.get(id_))
        if mode == "hybrid":
            h["rrf"] = round(rrf, 5)
        hits.append(h)
    return hits


def expand_hits(seeds, exclude_ids, name=COLLECTION_NAME, max_chunks=EXPAND_MAX_CHUNKS):
    """Lấy thêm chunk cùng mục (section_id) với các đoạn gốc.

    Ưu tiên chunk gần đoạn gốc nhất (liền trước/liền sau), rồi xa dần.
    Chỉ mục cũ không có section_id -> không mở rộng.
    """
    sids = []
    for h in seeds:
        if h.get("section_id") is not None and h["section_id"] not in sids:
            sids.append(h["section_id"])
    if not sids or max_chunks <= 0:
        return []
    try:
        got = get_chroma().get_collection(name).get(
            where={"section_id": {"$in": sids}}, include=["documents", "metadatas"])
    except Exception as e:
        log.warning("Không mở rộng được mục: %s", e)
        return []

    cands = []
    for id_, doc, meta in zip(got["ids"], got["documents"], got["metadatas"]):
        if id_ in exclude_ids:
            continue
        sid, idx = meta.get("section_id"), meta.get("chunk_idx", 0)
        dist = min(abs(idx - h["chunk_idx"]) for h in seeds
                   if h.get("section_id") == sid and h.get("chunk_idx") is not None)
        cands.append((dist, sids.index(sid), idx, _make_hit(id_, doc, meta, 0.0, True)))
    cands.sort(key=lambda t: t[:3])
    return [c[-1] for c in cands[:max_chunks]]


def _reading_order(hits):
    """Gom các đoạn cùng mục lại và xếp theo thứ tự trong tài liệu.

    Mục chứa đoạn điểm cao nhất đứng trước.
    """
    rank = {}
    for h in hits:
        rank.setdefault(h.get("section_id"), len(rank))
    return sorted(hits, key=lambda h: (rank[h.get("section_id")],
                                       h.get("chunk_idx") if h.get("chunk_idx") is not None else 0))


def _strip_cont_prefix(hit):
    """Bỏ tiền tố "<tên mục> (tiếp): " mà split_section gắn vào chunk thứ 2 trở đi."""
    text = hit["text"]
    prefix = f"{_short_title(hit.get('section') or '')} (tiếp): "
    return text[len(prefix):] if text.startswith(prefix) else text


def _join_overlap(a, b, max_overlap=40):
    """Nối hai chunk liền nhau, bỏ phần chồng lấn (CHUNK_OVERLAP) bị lặp lại."""
    wa, wb = a.split(), b.split()
    for m in range(min(max_overlap, len(wa), len(wb)), 0, -1):
        if wa[-m:] == wb[:m]:
            return " ".join(wa + wb[m:])
    return a + " " + b


# Xuống dòng trước "a) ", "b) ", "1. ", "2. "... để danh sách điều kiện hiện rõ ràng
# (mô hình nhỏ chép đủ danh sách tốt hơn khi mỗi ý nằm một dòng). Không tách "Điều 12."
_LIST_MARK_RE = re.compile(r"(?<!Điều)(?<!ĐIỀU)(?<!Chương) (?=(?:[a-zđ]\)|\d{1,2}\.) )")


def merge_context(hits):
    """Ghép các đoạn LIỀN NHAU của cùng một mục thành một khối văn bản liền mạch.

    Vì sao: một Điều bị chia thành nhiều chunk ("...nếu vi phạm một trong các điều kiện
    sau:" | "a) ..." | "b) ..." | "c) ..."). Đưa cho LLM thành từng khối riêng, mỗi khối
    một nhãn nguồn dài, thì Qwen 3B coi là các đoạn rời rạc và chỉ trả lời một ý (lúc
    điểm b, lúc điểm c). Ghép lại thì mô hình đọc được cả danh sách như trong sổ tay.

    hits phải theo thứ tự đọc (_reading_order). Trả về danh sách khối dạng dict có
    page/page_end/section/doc/section_id (dùng được với page_label, source_label).
    """
    blocks = []
    for h in hits:
        text = _strip_cont_prefix(h)
        sid, idx = h.get("section_id"), h.get("chunk_idx")
        last = blocks[-1] if blocks else None
        if last is not None and sid is not None and last["section_id"] == sid:
            if idx is not None and last["_last_idx"] is not None and idx == last["_last_idx"] + 1:
                last["text"] = _join_overlap(last["text"], text)
            else:
                last["text"] += " … " + text          # có khoảng trống giữa hai đoạn
            last["page_end"] = max(last["page_end"], h.get("page_end") or h["page"])
            last["_last_idx"] = idx
            last["n_chunks"] += 1
        else:
            blocks.append({"section_id": sid, "section": h.get("section", ""),
                           "doc": h.get("doc", ""), "page": h["page"],
                           "page_end": h.get("page_end") or h["page"], "text": text,
                           "n_chunks": 1, "_last_idx": idx})
    for b in blocks:
        b.pop("_last_idx")
        b["text"] = _LIST_MARK_RE.sub("\n", b["text"])
    return blocks


def page_label(hit):
    p, pe = hit["page"], hit.get("page_end")
    return f"trang {p}" if not pe or pe == p else f"trang {p}-{pe}"


def source_label(hit):
    doc, sec = hit.get("doc") or "", hit.get("section") or ""
    if doc and doc != sec:
        return f"{_short_title(doc, 10)} – {sec}"
    return sec


# ============================================================
# 5. GỌI LLM (Qwen qua Ollama)
# ============================================================
SYSTEM_PROMPT = (
    "Bạn là trợ lý tra cứu Sổ tay sinh viên. "
    "Trả lời ngắn gọn, chính xác bằng tiếng Việt."
)

RAG_PROMPT = """Quy tắc bắt buộc:
1. Chỉ dùng thông tin trong các đoạn trích bên dưới, không dùng kiến thức bên ngoài.
2. Nếu các đoạn trích không có thông tin để trả lời, chỉ trả lời đúng câu: "{not_found}"
3. Giữ nguyên các con số, mốc thời gian, điều kiện như trong đoạn trích.
4. Trả lời ĐẦY ĐỦ mọi khoản/điều kiện liên quan có trong các đoạn trích
   (ví dụ: nếu Điều có 4 điều kiện a, b, c, d thì liệt kê cả 4).
5. Cuối mỗi ý ghi nguồn ngắn gọn dạng (Điều X, trang Y) lấy từ nhãn [Nguồn: ...]
   của đoạn trích; không chép lại cả nhãn.

Các đoạn trích từ Sổ tay sinh viên:
{context}

Câu hỏi: {question}
Trả lời:"""


class LLMError(RuntimeError):
    """Lỗi khi gọi mô hình ngôn ngữ (Ollama chưa chạy, chưa có model, quá thời gian...)."""


def call_llm(prompt, temperature=0.1):
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": LLM_MODEL,
                "stream": False,
                "keep_alive": "30m",
                "options": {"temperature": temperature, "num_ctx": OLLAMA_NUM_CTX,
                            "num_predict": LLM_NUM_PREDICT},   # chặn vòng lặp sinh chữ vô hạn
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": prompt}],
            },
            timeout=(5, LLM_TIMEOUT),   # (kết nối, chờ trả lời)
        )
    except requests.ConnectionError:
        raise LLMError(f"Không kết nối được Ollama tại {OLLAMA_URL}. "
                       "Hãy mở Ollama hoặc chạy: ollama serve") from None
    except requests.Timeout:
        raise LLMError(f"Ollama không trả lời sau {LLM_TIMEOUT} giây.") from None
    if resp.status_code == 404:
        raise LLMError(f"Ollama chưa có model {LLM_MODEL}. Hãy chạy: ollama pull {LLM_MODEL}")
    if not resp.ok:
        raise LLMError(f"Ollama báo lỗi {resp.status_code}: {resp.text[:300]}")
    return (resp.json().get("message", {}).get("content") or "").strip()


# ============================================================
# 6. HỎI ĐÁP
# ============================================================
def build_context(hits):
    return "\n\n".join(f"[Nguồn: {source_label(b)}, {page_label(b)}]\n{b['text']}"
                       for b in merge_context(hits))


def _dup_key(text):
    return " ".join(text.lower().split())


def gather_context(question, k=TOP_K, min_score=MIN_SCORE, max_words=MAX_CONTEXT_WORDS,
                   mode=None):
    """Truy xuất + lọc ngưỡng + mở rộng cùng mục + chặn ngân sách từ.

    Trả về (context, hits):
      - context: các đoạn được dùng, đã xếp theo thứ tự đọc trong tài liệu
      - hits: top-K (kể cả đoạn dưới ngưỡng, used=False) + đoạn mở rộng đã dùng
    Dùng chung cho chế độ RAG thường và cho tool `search_handbook` của agent.
    """
    t0 = time.time()
    mode = mode or RETRIEVAL_MODE
    hits = retrieve(question, k, mode=mode)

    top = max((h["score"] for h in hits), default=0.0)
    if mode == "vector":
        threshold = max(min_score, top - REL_SCORE_GAP)
    else:
        # Thứ hạng đã do RRF/BM25 quyết định. Không lọc tương đối theo cosine nữa, vì đoạn
        # BM25 kéo lên (đúng thuật ngữ) thường có cosine thấp hơn top một chút -> sẽ bị loại
        # oan. Chỉ giữ ngưỡng tuyệt đối để loại đoạn hoàn toàn lạc đề.
        threshold = min_score
    relevant = [h for h in hits if h["score"] >= threshold] if top >= min_score else []

    # Bỏ đoạn TRÙNG NỘI DUNG: sổ tay có Quy chế đại học và Quy chế cao đẳng gần như giống
    # hệt nhau (Điều 11, 12... lặp ở trang 21 và 46). Nếu không bỏ, các bản sao chiếm hết
    # suất "đoạn gốc" và suất mở rộng, đẩy mất phần trả lời thật (ví dụ khoản b, c Điều 12).
    seen, unique = set(), []
    for h in relevant:
        key = _dup_key(h["text"])
        if key in seen:
            h["duplicate"] = True
        else:
            seen.add(key)
            unique.append(h)
    relevant = unique

    extra = []
    if relevant and EXPAND_SECTIONS:
        cands = expand_hits(relevant[:EXPAND_TOP_N], {h["id"] for h in hits},
                            max_chunks=2 * EXPAND_MAX_CHUNKS)
        for h in cands:
            key = _dup_key(h["text"])
            if key not in seen and len(extra) < EXPAND_MAX_CHUNKS:
                seen.add(key)
                extra.append(h)

    context, n_words = [], 0
    for h in relevant + extra:
        w = len(h["text"].split())
        if context and n_words + w > max_words:
            continue
        h["used"] = True
        context.append(h)
        n_words += w
    extra = [h for h in extra if h["used"]]

    log.info("[RAG] %s top-%d: %d đạt ngưỡng (top=%.2f, thr=%.2f), +%d đoạn mở rộng, "
             "%d từ context (%.2fs)", mode, len(hits), len(relevant), top, threshold,
             len(extra), n_words, time.time() - t0)
    return _reading_order(context), hits + extra


def get_section(section_id, name=COLLECTION_NAME):
    """Toàn bộ các chunk của một mục (một Điều), theo thứ tự trong tài liệu."""
    got = get_chroma().get_collection(name).get(
        where={"section_id": int(section_id)}, include=["documents", "metadatas"])
    hits = [_make_hit(i, d, m, 0.0) for i, d, m in
            zip(got["ids"], got["documents"], got["metadatas"])]
    return sorted(hits, key=lambda h: h.get("chunk_idx") or 0)


def list_documents(name=COLLECTION_NAME):
    """Danh sách các văn bản (Quy chế, Quy định...) có trong chỉ mục, kèm trang đầu."""
    got = get_chroma().get_collection(name).get(include=["metadatas"])
    docs = {}
    for m in got["metadatas"]:
        doc = (m.get("doc") or "").strip()
        if doc and (doc not in docs or m.get("page", 0) < docs[doc]):
            docs[doc] = m.get("page", 0)
    return sorted(docs.items(), key=lambda t: t[1])


def answer_with_rag(question, k=TOP_K, min_score=MIN_SCORE):
    """Trả về (câu trả lời, danh sách đoạn, có gọi LLM hay không).

    Danh sách đoạn = top-K (kể cả đoạn dưới ngưỡng, used=False)
    + các đoạn mở rộng thực sự được đưa vào prompt (expanded=True).
    Lỗi LLM được ném ra dưới dạng LLMError.
    """
    context, all_hits = gather_context(question, k, min_score)
    if not context:
        return NOT_FOUND_MSG, all_hits, False

    prompt = RAG_PROMPT.format(not_found=NOT_FOUND_MSG,
                               context=build_context(context),
                               question=question)
    t1 = time.time()
    log.info("[RAG] đang gọi %s ...", LLM_MODEL)
    answer = call_llm(prompt)
    log.info("[RAG] LLM trả lời sau %.2fs", time.time() - t1)
    return answer, all_hits, True


def answer_without_rag(question):
    return call_llm(question)
