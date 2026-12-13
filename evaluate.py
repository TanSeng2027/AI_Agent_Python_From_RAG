"""
evaluate.py - Đánh giá hệ thống.

  python evaluate.py --no-llm                      # chỉ đo truy xuất (Hit@K) trên questions.csv
  python evaluate.py                               # + câu trả lời Có RAG / Không RAG để chấm tay
  python evaluate.py --questions agent_questions.csv --agent
  python evaluate.py --compare                     # SO SÁNH các cách tìm kiếm (không cần Ollama)

--compare chạy 4 cấu hình trên retrieval_questions.csv:
  vector_goc  chỉ tìm theo nghĩa, không chuẩn hoá từ ngữ  (= bộ truy xuất bản v2)
  vector      tìm theo nghĩa + chuẩn hoá từ ngữ (QUERY_SYNONYMS)
  bm25        tìm theo từ khoá + chuẩn hoá từ ngữ
  hybrid      kết hợp vector + BM25 bằng RRF + chuẩn hoá từ ngữ (mặc định từ v3.1)
và báo Hit@1/3/5/10, MRR@10, Context-hit (trang đáp án có nằm trong các đoạn thực sự
gửi cho LLM sau khi lọc ngưỡng + mở rộng hay không).
"""

import argparse
import csv
import time

import rag_core as rc

try:
    import agent as ag
except ImportError:   # cho phép chạy evaluate cũ khi chưa có gói agent
    ag = None


def parse_pages(value):
    """'21' -> {21};  '22;78' -> {22, 78} (câu có đáp án ở nhiều nơi);  '' -> set()."""
    return {int(p) for p in str(value or "").replace(",", ";").split(";") if p.strip().isdigit()}


def covers(hit, pages):
    start = hit["page"]
    end = hit.get("page_end") or start
    return any(start <= p <= end for p in pages)


def page_hit(hits, expected):
    """Có đoạn nào trong danh sách phủ (một trong) các trang đáp án không."""
    pages = expected if isinstance(expected, (set, frozenset)) else {int(expected)}
    return any(covers(h, pages) for h in hits)


def first_hit_rank(hits, pages):
    """Hạng (từ 1) của đoạn đầu tiên phủ trang đáp án; None nếu không có."""
    for rank, h in enumerate(hits, start=1):
        if covers(h, pages):
            return rank
    return None


# (tên, chế độ tìm kiếm, có chuẩn hoá từ ngữ không)
COMPARE_CONFIGS = [
    ("vector_goc", "vector", False),
    ("vector", "vector", True),
    ("bm25", "bm25", True),
    ("hybrid", "hybrid", True),
]
HIT_KS = (1, 3, 5, 10)


def run_compare(rows, k, min_score, out_path):
    """So sánh các cách tìm kiếm trên cùng bộ câu hỏi (chỉ truy xuất, không gọi LLM)."""
    rows = [r for r in rows if parse_pages(r.get("expected_page"))]
    if not rows:
        raise SystemExit("Bộ câu hỏi không có cột expected_page hợp lệ.")
    depth = max(max(HIT_KS), k)
    per_q = [{"question": r["question"].strip(), "phrasing": r.get("phrasing", ""),
              "expected_page": r["expected_page"]} for r in rows]
    summary = {}
    saved_flag = rc.USE_QUERY_SYNONYMS
    try:
        for name, mode, synonyms in COMPARE_CONFIGS:
            rc.USE_QUERY_SYNONYMS = synonyms
            ranks, ctx_hits, t0 = [], [], time.time()
            for r, out in zip(rows, per_q):
                pages = parse_pages(r["expected_page"])
                hits = rc.retrieve(out["question"], k=depth, mode=mode)
                rank = first_hit_rank(hits, pages)
                context, _ = rc.gather_context(out["question"], k=k, min_score=min_score,
                                               mode=mode)
                ranks.append(rank)
                ctx_hits.append(page_hit(context, pages))
                out[f"rank_{name}"] = rank or ""
                out[f"context_{name}"] = int(ctx_hits[-1])
            n = len(ranks)
            m = {f"Hit@{x}": sum(1 for rk in ranks if rk and rk <= x) / n for x in HIT_KS}
            m["MRR@10"] = sum(1 / rk for rk in ranks if rk and rk <= 10) / n
            m[f"Context-hit (k={k})"] = sum(ctx_hits) / n
            m["ms/câu"] = 1000 * (time.time() - t0) / n
            for group in sorted({o["phrasing"] for o in per_q if o["phrasing"]}):
                idx = [i for i, o in enumerate(per_q) if o["phrasing"] == group]
                m[f"Hit@5 {group} ({len(idx)})"] = sum(
                    1 for i in idx if ranks[i] and ranks[i] <= 5) / len(idx)
            summary[name] = m
    finally:
        rc.USE_QUERY_SYNONYMS = saved_flag

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_q[0].keys()))
        writer.writeheader()
        writer.writerows(per_q)

    names = [c[0] for c in COMPARE_CONFIGS]
    metrics = list(next(iter(summary.values())).keys())
    print(f"\n========== SO SÁNH TRUY XUẤT ({len(rows)} câu) ==========")
    print("| Chỉ số | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(names))
    for metric in metrics:
        cells = []
        for nm in names:
            v = summary[nm][metric]
            cells.append(f"{v:.0f}" if metric == "ms/câu" else
                         (f"{v:.3f}" if metric.startswith("MRR") else f"{100 * v:.1f}%"))
        print(f"| {metric} | " + " | ".join(cells) + " |")

    # Những câu mà các cách tìm cho kết quả khác nhau (để phân tích trong báo cáo)
    print("\nCâu có kết quả khác nhau (hạng của đoạn đúng đầu tiên; '-' = không có trong top-10):")
    for o in per_q:
        rk = [o[f"rank_{nm}"] for nm in names]
        if len({bool(x) and x <= 5 for x in rk}) > 1:
            print("  " + " | ".join(f"{nm}={x or '-'}" for nm, x in zip(names, rk))
                  + f"  <- {o['question']}")
    print(f"\nĐã ghi chi tiết từng câu vào {out_path}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", help="Lập chỉ mục lại từ file PDF này trước khi đánh giá")
    ap.add_argument("--questions", default="questions.csv")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--k", type=int, default=rc.TOP_K)
    ap.add_argument("--min-score", type=float, default=rc.MIN_SCORE)
    ap.add_argument("--no-llm", action="store_true", help="Chỉ đánh giá bộ truy xuất")
    ap.add_argument("--agent", action="store_true",
                    help="Chạy thêm AI Agent cho mỗi câu (cột agent_answer, agent_tools)")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="Nghỉ giữa các câu (giây) cho máy đỡ nóng khi chạy LLM cục bộ")
    ap.add_argument("--mode", choices=rc.RETRIEVAL_MODES, default=rc.RETRIEVAL_MODE,
                    help="Cách tìm kiếm dùng cho lần chạy này (mặc định theo RETRIEVAL_MODE)")
    ap.add_argument("--compare", action="store_true",
                    help="So sánh vector / bm25 / hybrid trên retrieval_questions.csv "
                         "(chỉ truy xuất, không cần Ollama)")
    args = ap.parse_args()
    rc.RETRIEVAL_MODE = args.mode

    if args.pdf:
        print("Đang lập chỉ mục:", rc.build_index(args.pdf))
    if rc.index_size() == 0:
        raise SystemExit("Chưa có chỉ mục. Chạy lại với --pdf data/so_tay.pdf")
    if not rc.index_is_current():
        raise SystemExit("Chỉ mục được tạo bằng phiên bản cũ. Chạy lại với --pdf data/so_tay.pdf")

    if args.compare:
        if args.questions == "questions.csv":        # mặc định của --compare
            args.questions = "retrieval_questions.csv"
        if args.out == "results.csv":
            args.out = "retrieval_compare.csv"

    with open(args.questions, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if args.compare:
        run_compare(rows, args.k, args.min_score, args.out)
        return

    results = []
    hit_total = hit_count = 0
    oos_total = oos_refused = oos_refused_norag = 0
    rag_times, norag_times, agent_times = [], [], []
    oos_refused_agent = 0
    tool_total = tool_ok = 0
    if args.agent:
        if ag is None or args.no_llm:
            raise SystemExit("--agent cần gói agent/ và không dùng chung với --no-llm")
        bot = ag.create_agent()

    for i, row in enumerate(rows, start=1):
        q = row["question"].strip()
        qtype = row.get("type", "").strip()
        exp_page = row.get("expected_page", "").strip()
        print(f"[{i}/{len(rows)}] {q}")

        out = {**row, "retrieved_pages": "", "top1_score": "", "hit": "",
               "rag_answer": "", "no_rag_answer": "",
               "rag_time": "", "no_rag_time": "",
               "rag_correct": "", "no_rag_correct": ""}
        if args.agent:
            out.update({"agent_answer": "", "agent_tools": "", "agent_steps": "",
                        "agent_time": "", "agent_tool_match": "", "agent_correct": ""})

        if args.no_llm:
            hits = rc.retrieve(q, args.k)
        else:
            try:
                t0 = time.time()
                out["rag_answer"], hits, _ = rc.answer_with_rag(q, args.k, args.min_score)
                rag_times.append(time.time() - t0)
                out["rag_time"] = f"{rag_times[-1]:.2f}"

                t0 = time.time()
                out["no_rag_answer"] = rc.answer_without_rag(q)
                norag_times.append(time.time() - t0)
                out["no_rag_time"] = f"{norag_times[-1]:.2f}"
                if args.agent:
                    res = bot.run(q)
                    agent_times.append(res.elapsed)
                    out["agent_answer"] = res.answer
                    out["agent_tools"] = ";".join(res.tools_used)
                    out["agent_steps"] = res.llm_calls
                    out["agent_time"] = f"{res.elapsed:.2f}"
                    expected = {t.strip() for t in row.get("expected_tools", "").split(";") if t.strip()}
                    if expected:
                        tool_total += 1
                        match = expected <= set(res.tools_used)
                        tool_ok += match
                        out["agent_tool_match"] = int(match)
            except rc.LLMError as e:
                raise SystemExit(f"Lỗi LLM: {e}")
            except Exception as e:
                if ag is not None and isinstance(e, ag.AgentLLMError):
                    raise SystemExit(f"Lỗi LLM (agent): {e}")
                raise

        # Hit@K chỉ tính trên top-K thật, bỏ các đoạn mở rộng cùng mục
        hits = [h for h in hits if not h.get("expanded")]
        out["retrieved_pages"] = "; ".join(rc.page_label(h) for h in hits)
        out["top1_score"] = f"{hits[0]['score']:.3f}" if hits else ""

        if parse_pages(exp_page):
            hit_total += 1
            ok = page_hit(hits, parse_pages(exp_page))
            hit_count += ok
            out["hit"] = int(ok)

        if qtype == "ngoai_pham_vi" and not args.no_llm:
            oos_total += 1
            oos_refused += rc.NOT_FOUND_MSG.lower() in out["rag_answer"].lower()
            # Với "Không RAG" chỉ coi là từ chối nếu mô hình tự nói không biết
            ans = out["no_rag_answer"].lower()
            oos_refused_norag += any(s in ans for s in ("không có thông tin", "không biết",
                                                        "không rõ", "không đề cập"))
            if args.agent:
                oos_refused_agent += rc.NOT_FOUND_MSG.lower() in out["agent_answer"].lower()
        results.append(out)
        if args.sleep:
            time.sleep(args.sleep)

    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\n========== TỔNG HỢP ==========")
    if hit_total:
        print(f"Hit@{args.k} của bộ truy xuất ({args.mode}): {hit_count}/{hit_total} "
              f"= {100 * hit_count / hit_total:.1f}%")
    if oos_total:
        print(f"Từ chối đúng câu ngoài phạm vi - Có RAG:   {oos_refused}/{oos_total}")
        print(f"Từ chối đúng câu ngoài phạm vi - Không RAG: {oos_refused_norag}/{oos_total}"
              " (ước lượng theo từ khoá, nên kiểm tra lại bằng mắt)")
        if args.agent:
            print(f"Từ chối đúng câu ngoài phạm vi - Agent:    {oos_refused_agent}/{oos_total}")
    if rag_times:
        print(f"Thời gian trung bình - Có RAG: {sum(rag_times) / len(rag_times):.2f}s, "
              f"Không RAG: {sum(norag_times) / len(norag_times):.2f}s")
    if agent_times:
        print(f"Thời gian trung bình - Agent: {sum(agent_times) / len(agent_times):.2f}s")
    if tool_total:
        print(f"Agent chọn đúng công cụ: {tool_ok}/{tool_total} = "
              f"{100 * tool_ok / tool_total:.1f}%")
    print(f"Đã ghi chi tiết vào {args.out}. Mở bằng Excel và chấm cột "
          "rag_correct / no_rag_correct (/ agent_correct) để tính độ chính xác.")


if __name__ == "__main__":
    main()
