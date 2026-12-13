"""
app.py - Giao diện Streamlit, gọi backend FastAPI (api.py) qua HTTP.

Chạy backend trước:  uvicorn api:app --port 8000
Rồi chạy giao diện:  streamlit run app.py
"""

import json
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
MODES = {"AI Agent (tự gọi công cụ)": "agent", "Có RAG": "rag", "Không RAG": "no_rag",
         "So sánh cả hai": "compare"}
TOOL_LABELS = {
    "search_handbook": "Tra sổ tay",
    "read_section": "Đọc trọn Điều",
    "list_documents": "Liệt kê văn bản",
    "calculate_gpa": "Tính điểm trung bình",
    "check_academic_warning": "Xét cảnh báo học vụ",
    "calculator": "Máy tính",
    "convert_grade": "Quy đổi điểm",
    "get_today": "Xem ngày hôm nay",
}
EXAMPLES = [
    "Điểm trung bình bao nhiêu thì bị cảnh báo học vụ?",
    "Học kỳ này em được 7.5 môn 3 tín chỉ, 4.2 môn 2 tín chỉ và 2.5 môn 4 tín chỉ. "
    "Em là sinh viên năm 2, điểm tích lũy 1.3. Em có bị cảnh báo học vụ không?",
    "Điểm 7,8 là điểm chữ gì, quy ra thang 4 được bao nhiêu?",
]

st.set_page_config(page_title="Tra cứu Sổ tay sinh viên", layout="wide")


# ------------------------------------------------------------
# GỌI API
# ------------------------------------------------------------
def api(method, path, timeout=30, **kwargs):
    """Gọi API; trả về (dữ liệu, thông báo lỗi)."""
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
    except requests.ConnectionError:
        return None, (f"Không kết nối được backend tại {API_URL}. "
                      "Hãy chạy: uvicorn api:app --port 8000")
    except requests.Timeout:
        return None, "Backend phản hồi quá lâu."
    if r.ok:
        return r.json(), None
    try:
        detail = r.json().get("detail", r.text)
    except ValueError:
        detail = r.text
    if isinstance(detail, list):  # lỗi kiểm tra dữ liệu của FastAPI
        detail = "; ".join(d.get("msg", str(d)) for d in detail)
    return None, f"Lỗi {r.status_code}: {detail}"


@st.cache_data(ttl=60, show_spinner=False)
def get_config():
    return api("GET", "/config")


cfg, err = get_config()
if err:
    st.error(err)
    st.stop()


# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.header("1. Tài liệu")
    uploaded = st.file_uploader("Tải file PDF Sổ tay sinh viên", type="pdf")
    col_a, col_b = st.columns(2)
    chunk_words = col_a.number_input("Từ / chunk", 20, 400, cfg["chunk_words"], 5)
    overlap = col_b.number_input("Chồng lấn", 0, 200, cfg["chunk_overlap"], 5)

    if st.button("Lập chỉ mục", type="primary", disabled=uploaded is None,
                 use_container_width=True):
        with st.spinner("Đang đọc PDF, chia đoạn và tạo embedding..."):
            stats, err = api(
                "POST", "/index", timeout=1800,
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                data={"chunk_words": int(chunk_words), "chunk_overlap": int(overlap)},
            )
        if err:
            st.error(err)
        else:
            st.session_state.messages = []
            st.success(f"Xong trong {stats['elapsed']}s")

    status, err = api("GET", "/index/status")
    if err:
        st.error(err)
    elif status["ready"]:
        st.caption(f"Chỉ mục hiện có **{status['chunks']}** đoạn.")
        if status.get("outdated"):
            st.warning("Chỉ mục được tạo bằng phiên bản cũ của bộ chia đoạn. "
                       "Hãy tải PDF và bấm **Lập chỉ mục** lại.")
        s = status["last_stats"]
        if s:
            st.caption(f"{s['pages']} trang · {s['sections']} mục · {s['chunks']} đoạn")
            if s["too_long"]:
                st.warning(f"{s['too_long']} đoạn vượt {s['token_limit']} token "
                           "của mô hình embedding, phần cuối bị cắt khi mã hoá. "
                           "Hãy giảm số từ / chunk.")
    elif status["indexing"]:
        st.info("Backend đang lập chỉ mục...")
    else:
        st.info("Chưa có chỉ mục. Hãy tải PDF và bấm **Lập chỉ mục**.")

    st.header("2. Mô hình ngôn ngữ")
    st.caption(f"RAG: **{cfg['llm_model']}** · Agent: **{cfg.get('agent_model', '?')}** "
               "(chạy cục bộ qua Ollama)")
    if cfg.get("agent_tools"):
        st.caption("Công cụ của agent: " + ", ".join(
            TOOL_LABELS.get(t, t) for t in cfg["agent_tools"]))

    st.header("3. Truy xuất (chế độ RAG)")
    top_k = st.slider("Số đoạn truy xuất (K)", 1, 15, cfg["top_k"])
    min_score = st.slider("Ngưỡng tương đồng tối thiểu", 0.0, 1.0,
                          float(cfg["min_score"]), 0.05)

    st.header("4. Chế độ")
    mode_label = st.radio("Trả lời", list(MODES))
    if st.button("Xoá lịch sử hỏi đáp", use_container_width=True):
        st.session_state.messages = []

    st.caption(f"Backend: {API_URL}")


# ------------------------------------------------------------
# KHU VỰC CHÍNH
# ------------------------------------------------------------
st.title("Trợ lý AI Sổ tay sinh viên")
st.caption("AI Agent: mô hình tự quyết định tra sổ tay (RAG), tính điểm trung bình, "
           "xét cảnh báo học vụ... rồi tổng hợp câu trả lời kèm nguồn.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(hits):
    with st.expander(f"Xem {len(hits)} đoạn trích nguồn"):
        for i, h in enumerate(hits, start=1):
            if h.get("expanded"):
                how = "*bổ sung cùng mục*"
            else:
                how = f"tương đồng `{h['score']:.2f}`"
                if "rank_bm25" in h:   # tìm kiếm lai: hạng theo từng cách tìm
                    rv, rb = h.get("rank_vector"), h.get("rank_bm25")
                    how += (f" · hạng theo nghĩa `{rv or '>30'}`"
                            f" · hạng theo từ khoá `{rb or '>30'}`")
                if h.get("duplicate"):
                    how += " · *trùng nội dung đoạn khác, không dùng*"
                elif not h.get("used"):
                    how += " · *dưới ngưỡng, không dùng*"
            where = f"{h['doc']} › " if h.get("doc") and h["doc"] != h["section"] else ""
            st.markdown(f"**{i}. {where}{h['section']}** · {h['page_label']} · {how}")
            st.caption(h["text"])


def describe_event(ev):
    """Một dòng mô tả cho mỗi sự kiện của agent."""
    t, d = ev["type"], ev.get("data", {})
    if t == "step":
        return f"💭 {d['thought']}" if d.get("thought") else None
    if t == "tool_call":
        args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}"
                         for k, v in (d.get("arguments") or {}).items())
        return f"**Bước {d['step']}** · {TOOL_LABELS.get(d['name'], d['name'])} → `{d['name']}({args})`"
    if t == "tool_result":
        extra = f", {d['n_hits']} đoạn" if d.get("n_hits") else ""
        mark = "✅" if d.get("ok") else "⚠️"
        return f"{mark} kết quả sau {d.get('elapsed', 0)}s{extra}"
    if t == "guardrail":
        return f"🛡️ *{d.get('message')}*"
    if t == "rewrite":
        return f"✏️ Hiểu câu hỏi là: *{d.get('question')}*"
    return None


def show_steps(steps, expanded=False):
    lines = [x for x in (describe_event(ev) for ev in steps) if x]
    if not lines:
        st.caption("Agent trả lời trực tiếp, không cần gọi công cụ.")
        return
    with st.expander(f"Agent đã thực hiện {sum(e['type'] == 'tool_call' for e in steps)} "
                     "lần gọi công cụ", expanded=expanded):
        for ev in steps:
            line = describe_event(ev)
            if line:
                st.markdown(line)
            if ev["type"] == "tool_result" and ev["data"].get("preview"):
                st.caption(ev["data"]["preview"])


def render_agent(a):
    st.markdown(a["answer"])
    show_steps(a.get("steps", []))
    used = [h for h in a.get("sources", []) if h.get("used")]
    if used:
        show_sources(used)
    st.caption(f"Agent · {a.get('model', '?')} · {a.get('llm_calls', 0)} lần gọi LLM · "
               f"{a.get('elapsed', 0):.1f}s")


def run_agent_stream(question, history):
    """Gọi /agent/stream, hiển thị từng bước ngay khi agent làm. Trả về (kết quả, lỗi)."""
    result = {"answer": "", "steps": [], "sources": [], "elapsed": 0}
    status = st.status("Agent đang suy nghĩ...", expanded=True)
    try:
        # mỗi lần gọi LLM tối đa LLM_TIMEOUT (300s) ở backend
        with requests.post(f"{API_URL}/agent/stream", stream=True, timeout=(5, 330),
                           json={"question": question, "history": history}) as r:
            if not r.ok:
                status.update(label="Agent gặp lỗi", state="error")
                try:
                    return None, f"Lỗi {r.status_code}: {r.json().get('detail', r.text)}"
                except ValueError:
                    return None, f"Lỗi {r.status_code}: {r.text}"
            for line in r.iter_lines():          # mỗi dòng là một JSON (bytes UTF-8)
                if not line:
                    continue
                ev = json.loads(line)
                t, d = ev["type"], ev.get("data", {})
                if t == "error":
                    status.update(label="Agent gặp lỗi", state="error")
                    return None, d.get("message")
                if t == "answer":
                    result["answer"] = d["content"]
                elif t == "done":
                    result.update(d)
                else:
                    result["steps"].append(ev)
                    if t == "step" and not d.get("thought"):
                        status.update(label=f"Agent đang suy nghĩ (bước {d['step']})...")
                    desc = describe_event(ev)
                    if desc:
                        status.markdown(desc)
    except requests.ConnectionError:
        status.update(label="Mất kết nối", state="error")
        return None, f"Không kết nối được backend tại {API_URL}."
    except requests.Timeout:
        status.update(label="Quá thời gian", state="error")
        return None, "Backend phản hồi quá lâu."
    except requests.RequestException as e:   # ví dụ backend bị tắt giữa chừng
        status.update(label="Luồng dữ liệu bị ngắt", state="error")
        return None, f"Kết nối tới backend bị ngắt: {e}"
    if not result["answer"]:
        status.update(label="Không nhận được câu trả lời", state="error")
        return None, "Backend kết thúc mà không gửi câu trả lời."
    n = sum(e["type"] == "tool_call" for e in result["steps"])
    status.update(label=f"Xong: {n} lần gọi công cụ, {result['elapsed']:.1f}s",
                  state="complete", expanded=False)
    return result, None


def history_for_agent(messages, max_turns=3, max_chars=1500):
    """Chuyển lịch sử chat trên giao diện thành [{role, content, tool_calls}] gửi cho agent.

    tool_calls (các công cụ agent đã gọi thành công kèm tham số) giúp câu hỏi nối tiếp
    như "Nếu em là sinh viên năm 3 thì sao?" dùng lại được số liệu của lượt trước."""
    out = []
    for m in messages:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif "agent" in m:
            out.append({"role": "assistant", "content": m["agent"]["answer"],
                        "tool_calls": (m["agent"].get("tool_calls") or [])[:10]})
        elif "resp" in m:
            r = m["resp"]
            out.append({"role": "assistant",
                        "content": r.get("rag_answer") or r.get("no_rag_answer") or ""})
    return [dict(m, content=m["content"][:max_chars])
            for m in out[-2 * max_turns:] if m["content"]]


def render_answer(msg):
    if "agent" in msg:
        render_agent(msg["agent"])
        return
    r = msg["resp"]
    if r["mode"] == "compare":
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### Không RAG")
            st.markdown(r["no_rag_answer"])
        with c2:
            st.markdown("##### Có RAG")
            st.markdown(r["rag_answer"])
            show_sources(r["hits"])
    elif r["mode"] == "rag":
        st.markdown(r["rag_answer"])
        show_sources(r["hits"])
    else:
        st.markdown(r["no_rag_answer"])
    st.caption(f"{r['provider']} · {r['model']} · {r['elapsed']:.1f}s")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg)

question = st.chat_input("Ví dụ: Điểm trung bình bao nhiêu thì bị cảnh báo học vụ?")
if not st.session_state.messages and not question:
    st.markdown("**Thử hỏi:**")
    for i, ex in enumerate(EXAMPLES):
        if st.button(ex, key=f"ex{i}"):
            question = ex

if question:
    mode = MODES[mode_label]
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if mode == "agent":
            result, err = run_agent_stream(question,
                                           history_for_agent(st.session_state.messages))
            if err:
                st.error(err)
                st.stop()
            msg = {"role": "assistant", "agent": result}
        else:
            with st.spinner("Đang tìm trong sổ tay và soạn câu trả lời..."):
                # compare = 2 lần gọi LLM, mỗi lần tối đa LLM_TIMEOUT (300s) ở backend
                resp, err = api("POST", "/ask", timeout=660, json={
                    "question": question, "mode": mode,
                    "top_k": top_k, "min_score": min_score,
                })
            if err:
                st.error(err)
                st.stop()
            msg = {"role": "assistant", "resp": resp}
        render_answer(msg)
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(msg)
