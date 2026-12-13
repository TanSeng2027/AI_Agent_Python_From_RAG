"""
api.py - Backend FastAPI cho trợ lý tra cứu Sổ tay sinh viên.

Chạy:   uvicorn api:app --reload --port 8000
Tài liệu API tự sinh: http://localhost:8000/docs
LLM cố định: Qwen 2.5 3B chạy cục bộ qua Ollama (xem rag_core.LLM_MODEL).

Từ v3: thêm AI Agent (gói agent/) - mô hình tự chọn công cụ (tra sổ tay, tính
GPA, xét cảnh báo học vụ, máy tính...) qua /agent/chat và /agent/stream.
"""

import json
import os
import shutil
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import agent as ag
import rag_core as rc

DATA_DIR = os.getenv("DATA_DIR", "data")
PDF_PATH = os.path.join(DATA_DIR, "so_tay.pdf")
os.makedirs(DATA_DIR, exist_ok=True)

# Chỉ cho một lần lập chỉ mục chạy tại một thời điểm
_index_lock = threading.Lock()
_last_stats: dict = {}

_agent = None
_agent_lock = threading.Lock()


def get_agent() -> ag.Agent:
    """Tạo agent một lần (lười) rồi dùng lại cho mọi request."""
    global _agent
    if _agent is None:
        with _agent_lock:
            if _agent is None:
                _agent = ag.create_agent()
    return _agent


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tải mô hình embedding một lần khi khởi động server
    rc.get_embed_model()
    if rc.index_size() and not rc.index_is_current():
        rc.log.warning("Chỉ mục hiện có được tạo bằng phiên bản cũ, hãy lập chỉ mục lại.")
    yield


app = FastAPI(
    title="API tra cứu Sổ tay sinh viên (RAG)",
    version="3.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# SCHEMA
# ============================================================
class Hit(BaseModel):
    text: str
    page: Optional[int] = None
    page_end: Optional[int] = None
    section: str = ""
    doc: str = ""
    score: float
    expanded: bool = False   # lấy thêm cùng mục, không qua tìm kiếm vector
    used: bool = False       # đã đưa vào prompt cho LLM
    page_label: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    mode: Literal["rag", "no_rag", "compare"] = "rag"
    top_k: int = Field(rc.TOP_K, ge=1, le=20)
    min_score: float = Field(rc.MIN_SCORE, ge=0.0, le=1.0)


class AskResponse(BaseModel):
    question: str
    mode: str
    rag_answer: Optional[str] = None
    no_rag_answer: Optional[str] = None
    hits: list[Hit] = []
    llm_called: bool = False
    provider: str = rc.LLM_PROVIDER
    model: str = rc.LLM_MODEL
    elapsed: float


class HistoryToolCall(BaseModel):
    name: str = Field(..., max_length=100)
    arguments: dict = Field(default_factory=dict)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)
    # Lời gọi tool thành công của lượt trả lời này (agent dùng lại số liệu cho câu hỏi nối tiếp)
    tool_calls: list[HistoryToolCall] = Field(default_factory=list, max_length=10)


class AgentRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20,
                                          description="Các lượt hỏi-đáp trước (câu hỏi nối tiếp)")


class AgentResponse(BaseModel):
    question: str
    answer: str
    steps: list[dict] = []        # các sự kiện: step / tool_call / tool_result / guardrail
    tools_used: list[str] = []    # tool chạy thành công
    tools_failed: list[str] = []  # tool gọi sai tên / sai tham số / bị lỗi
    tool_calls: list[dict] = []   # [{name, arguments}] thành công, gửi lại trong history lượt sau
    sources: list[dict] = []
    llm_calls: int = 0
    model: str
    elapsed: float


class IndexResponse(BaseModel):
    pages: int
    sections: int
    chunks: int
    too_long: int
    token_limit: int
    elapsed: float


class StatusResponse(BaseModel):
    ready: bool
    chunks: int
    indexing: bool
    outdated: bool          # chỉ mục tạo bằng cách chia chunk cũ -> cần lập lại
    last_stats: dict


# ============================================================
# ENDPOINTS
# ============================================================
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/config")
def config():
    """Giá trị mặc định để giao diện hiển thị."""
    return {
        "chunk_words": rc.CHUNK_WORDS,
        "chunk_overlap": rc.CHUNK_OVERLAP,
        "top_k": rc.TOP_K,
        "min_score": rc.MIN_SCORE,
        "llm_provider": rc.LLM_PROVIDER,
        "llm_model": rc.LLM_MODEL,
        "embed_model": rc.EMBED_MODEL_NAME,
        "retrieval_mode": rc.RETRIEVAL_MODE,
        "agent_model": ag.AGENT_MODEL,
        "agent_tools": ag.default_registry.names,
    }


@app.get("/index/status", response_model=StatusResponse)
def index_status():
    n = rc.index_size()
    return StatusResponse(ready=n > 0, chunks=n, indexing=_index_lock.locked(),
                          outdated=n > 0 and not rc.index_is_current(),
                          last_stats=_last_stats)


@app.post("/index", response_model=IndexResponse)
def build_index(
    file: UploadFile = File(..., description="File PDF Sổ tay sinh viên"),
    chunk_words: int = Form(rc.CHUNK_WORDS, ge=20, le=400),
    chunk_overlap: int = Form(rc.CHUNK_OVERLAP, ge=0, le=200),
):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Chỉ nhận file PDF.")
    if chunk_overlap >= chunk_words:
        raise HTTPException(400, "Chồng lấn phải nhỏ hơn số từ / chunk.")
    if not _index_lock.acquire(blocking=False):
        raise HTTPException(409, "Đang lập chỉ mục, hãy thử lại sau.")
    tmp_path = PDF_PATH + ".uploading"
    try:
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        t0 = time.time()
        try:
            stats = rc.build_index(tmp_path, chunk_words, chunk_overlap)
        except ValueError as e:
            raise HTTPException(400, str(e))
        os.replace(tmp_path, PDF_PATH)
        stats["elapsed"] = round(time.time() - t0, 1)
        _last_stats.clear()
        _last_stats.update(stats)
        return IndexResponse(**stats)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        _index_lock.release()


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    use_rag = req.mode in ("rag", "compare")
    if use_rag and rc.index_size() == 0:
        raise HTTPException(409, "Chưa có chỉ mục. Hãy tải PDF và lập chỉ mục trước.")
    if use_rag and _index_lock.locked():
        raise HTTPException(409, "Đang lập chỉ mục, hãy thử lại sau.")

    out = AskResponse(question=req.question, mode=req.mode, elapsed=0.0)
    t0 = time.time()
    try:
        if use_rag:
            answer, hits, called = rc.answer_with_rag(req.question, req.top_k, req.min_score)
            out.rag_answer = answer
            out.llm_called = called
            out.hits = [Hit(**h, page_label=rc.page_label(h)) for h in hits]
        if req.mode in ("no_rag", "compare"):
            out.no_rag_answer = rc.answer_without_rag(req.question)
    except rc.LLMError as e:   # Ollama chưa chạy, chưa pull model, quá thời gian...
        raise HTTPException(502, f"Lỗi khi gọi mô hình ngôn ngữ: {e}")
    out.elapsed = round(time.time() - t0, 2)
    return out


# ============================================================
# AI AGENT
# ============================================================
def _check_agent_ready():
    if _index_lock.locked():
        raise HTTPException(409, "Đang lập chỉ mục, hãy thử lại sau.")


@app.get("/agent/tools")
def agent_tools():
    """Danh sách công cụ (đúng JSON Schema gửi cho LLM)."""
    return ag.default_registry.schemas()


@app.post("/agent/chat", response_model=AgentResponse)
def agent_chat(req: AgentRequest):
    """Chạy agent tới khi có câu trả lời, trả về cả các bước trung gian."""
    _check_agent_ready()
    history = [m.model_dump() for m in req.history]
    try:
        res = get_agent().run(req.question, history)
    except ag.AgentLLMError as e:
        raise HTTPException(502, f"Lỗi khi gọi mô hình ngôn ngữ: {e}")
    return AgentResponse(question=req.question, answer=res.answer, steps=res.steps,
                         tools_used=res.tools_used, tools_failed=res.tools_failed,
                         tool_calls=res.tool_calls, sources=res.sources,
                         llm_calls=res.llm_calls, model=res.model,
                         elapsed=res.elapsed)


@app.post("/agent/stream")
def agent_stream(req: AgentRequest):
    """Như /agent/chat nhưng trả từng sự kiện ngay khi xảy ra (NDJSON: mỗi dòng 1 JSON),
    để giao diện hiển thị agent đang làm gì theo thời gian thực."""
    _check_agent_ready()
    history = [m.model_dump() for m in req.history]

    def events():
        try:
            for ev in get_agent().stream(req.question, history):
                yield json.dumps(ev.to_dict(), ensure_ascii=False, default=str) + "\n"
        except ag.AgentLLMError as e:
            yield json.dumps({"type": "error", "data": {"message": str(e)}},
                             ensure_ascii=False) + "\n"
        except Exception as e:   # không để luồng bị cắt ngang mà giao diện không biết lý do
            rc.log.exception("Agent lỗi")
            yield json.dumps({"type": "error", "data": {"message": f"Lỗi agent: {e}"}},
                             ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson; charset=utf-8")
