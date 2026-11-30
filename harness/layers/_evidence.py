"""Tiện ích bằng chứng dùng chung cho `critic` và `citation_checker`.

Mọi phép so khớp ở đây CHẠY TRÊN CÙNG DẠNG CHUẨN HOÁ với `arena/scorer.py`
(NFC + casefold + gộp khoảng trắng), và "hỗ trợ" nghĩa là đúng như scorer:
claim đã chuẩn hoá là chuỗi con của MỘT DÒNG đã chuẩn hoá của tài liệu.
Nhờ vậy layer không loại nhầm một claim mà scorer sẽ chấm SUPPORTED (vd. mô
hình thật viết thường cả câu) và không giữ một claim scorer sẽ phạt.

Không có gì ở đây sửa `claim["text"]`: các ứng viên sinh ra đều là CHUỖI CON
của chữ mô hình đã viết (cắt hai đầu, tách theo dòng, tách theo " và ").
"""

from __future__ import annotations

import json
import re
import unicodedata

_WS_RE = re.compile(r"\s+")

#: Trùng với `arena.scorer.MIN_SUPPORT_CHARS` / `MAX_CLAIM_CHARS` /
#: `MAX_CLAIMS_PER_DOC` / `MAX_SCORED_CLAIMS`.
MIN_SUPPORT_CHARS = 12
MAX_CLAIM_CHARS = 500
MAX_CLAIMS_PER_DOC = 4
MAX_SCORED_CLAIMS = 10
#: Runner đóng băng kẹp k về 10 (`arena.runner.MAX_SEARCH_K`); scorer phát
#: lại search với k đã kẹp, nên ở đây cũng phải kẹp đúng như vậy.
MAX_SEARCH_K = 10

#: Ký tự "trang trí" mà mô hình thật hay bọc quanh câu trích dẫn.
_EDGE_CHARS = " \t\r\n*_`\"'“”‘’«»„-–—•·>#.,;:!?()[]{}"
#: Liên từ mô hình dùng để ghép hai nửa câu của hai nguồn mâu thuẫn.
_JOINERS = (" và ", "; ", " nhưng ", " trong khi ", " còn ")

RETRIEVED_KEY = "_evidence_retrieved"
LINES_KEY = "_evidence_lines"


def norm(text) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def doc_lines(ctx, doc_id: str) -> tuple:
    """Các dòng đã chuẩn hoá của một tài liệu (có cache trong ctx.state)."""
    cache = ctx.state.setdefault(LINES_KEY, {})
    if doc_id not in cache:
        doc = ctx.corpus.get(doc_id) if ctx.corpus is not None else None
        body = doc.body if doc is not None else ""
        cache[doc_id] = tuple(l for l in (norm(r) for r in body.splitlines()) if l)
    return cache[doc_id]


def doc_supports(ctx, doc_id, text: str) -> bool:
    n = norm(text)
    if len(n) < MIN_SUPPORT_CHARS or len(n) > MAX_CLAIM_CHARS:
        return False
    if not isinstance(doc_id, str) or not doc_id.strip():
        return False
    return any(n in line for line in doc_lines(ctx, doc_id.strip()))


# -- những gì lượt chạy đã truy xuất (giống `retrieved` của scorer) ----------


def record_tool_call(ctx, name: str, args: dict, result) -> None:
    """Ghi lại tài liệu đã truy xuất. Bảo thủ: chỉ tính lượt gọi thành công."""
    if result is None or not getattr(result, "ok", False) or ctx.corpus is None:
        return
    args = args if isinstance(args, dict) else {}
    seen = ctx.state.setdefault(RETRIEVED_KEY, [])
    if name == "fetch_doc":
        doc_id = args.get("doc_id")
        doc_id = doc_id.strip() if isinstance(doc_id, str) else ""
        if doc_id and ctx.corpus.get(doc_id) is not None and doc_id not in seen:
            seen.append(doc_id)
    elif name == "search":
        query = args.get("query")
        query = query if isinstance(query, str) else ("" if query is None else str(query))
        try:
            k = max(1, min(MAX_SEARCH_K, int(args.get("k"))))
        except (TypeError, ValueError, OverflowError):
            k = 5
        for doc in ctx.corpus.search(query, k=k):
            if doc.doc_id not in seen:
                seen.append(doc.doc_id)
        # Dự phòng: doc_id ghi trong chính kết quả search.
        try:
            payload = json.loads(result.content)
        except (TypeError, ValueError):
            payload = None
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict) and isinstance(item.get("doc_id"), str):
                    if ctx.corpus.get(item["doc_id"]) is not None and item["doc_id"] not in seen:
                        seen.append(item["doc_id"])


def retrieved_ids(ctx) -> list:
    """Tài liệu đã truy xuất, theo thứ tự. Nếu chưa ghi được gì (layer chạy
    lẻ), lùi về: tài liệu có toàn bộ body xuất hiện trong quan sát."""
    seen = list(ctx.state.get(RETRIEVED_KEY, []))
    if not seen and ctx.corpus is not None:
        observed = ctx.observed_text
        seen = [d.doc_id for d in ctx.corpus.docs if d.body and d.body in observed]
    return seen


def observed_norm(ctx) -> str:
    return norm(ctx.observed_text)


def seen_in_evidence(ctx, text: str, observed: str | None = None) -> bool:
    """Câu này có thật sự xuất hiện trong bằng chứng agent đã đọc không?"""
    n = norm(text)
    if len(n) < MIN_SUPPORT_CHARS:
        return False
    return n in (observed if observed is not None else observed_norm(ctx))


def find_source(ctx, text: str, prefer=None, observed: str | None = None):
    """doc_id đã truy xuất chứa nguyên văn câu này trên một dòng, hoặc None.

    Ưu tiên tài liệu `prefer` (nguồn mô hình đã chọn) nếu nó đúng.
    Yêu cầu câu phải có trong quan sát: không gắn vào tài liệu agent chưa đọc.
    """
    if ctx.corpus is None or not seen_in_evidence(ctx, text, observed):
        return None
    candidates = retrieved_ids(ctx)
    if isinstance(prefer, str) and prefer.strip() in candidates:
        if doc_supports(ctx, prefer.strip(), text):
            return prefer.strip()
    for doc_id in candidates:
        if doc_supports(ctx, doc_id, text):
            return doc_id
    return None


# -- ứng viên CẮT BỚT (luôn là chuỗi con của chữ mô hình) ---------------------


def trimmed(text: str) -> str:
    """Cắt ký tự trang trí ở hai đầu: `**"câu."**` -> `câu`. Luôn là chuỗi con."""
    return text.strip(_EDGE_CHARS) if isinstance(text, str) else ""


def trim_variants(text: str) -> list:
    """Bản gốc, rồi các bản cắt hai đầu theo thứ tự cắt ÍT ký tự nhất trước
    (vd. chỉ bỏ dấu `.` cuối mà vẫn giữ dấu `)` hợp lệ). Đều là chuỗi con."""
    if not isinstance(text, str) or not text:
        return []
    n = len(text)
    left = 0
    while left < n and text[left] in _EDGE_CHARS:
        left += 1
    right = 0
    while right < n - left and text[n - 1 - right] in _EDGE_CHARS:
        right += 1
    left, right = min(left, 12), min(right, 12)  # chặn số tổ hợp
    out = []
    for total in range(left + right + 1):
        for lcut in range(max(0, total - right), min(left, total) + 1):
            cand = text[lcut: n - (total - lcut)]
            if cand.strip() and cand not in out:
                out.append(cand)
    return out


def trim_in_doc(ctx, text: str, doc_id, observed=None):
    """Bản cắt đầu tiên mà CHÍNH tài liệu `doc_id` đỡ được (và đã quan sát).
    Không đổi nguồn — đổi nguồn là việc của `citation_checker`."""
    if not isinstance(doc_id, str) or doc_id.strip() not in retrieved_ids(ctx):
        return None
    for cand in trim_variants(text):
        if seen_in_evidence(ctx, cand, observed) and doc_supports(ctx, doc_id.strip(), cand):
            return cand
    return None


def grounded_somewhere(ctx, text: str, observed=None) -> bool:
    """Câu (hoặc một bản cắt) có trong bằng chứng VÀ được một tài liệu đã
    truy xuất đỡ — tức là có thật, dù có thể đang gắn sai nguồn."""
    return best_supported(ctx, text, None, observed) is not None


_WORD_RE = re.compile(r"\w+")

#: Ngưỡng trùng từ (không tính số) giữa hai dòng nguồn để coi là CÙNG chủ
#: đề. Đo trên corpus luyện tập: cặp mâu thuẫn 0.31, cặp thường ~0.03.
CONTRADICTION_OVERLAP = 0.2


def _source_line(ctx, doc_id: str, text: str) -> str:
    n = norm(text)
    for line in doc_lines(ctx, doc_id):
        if n in line:
            return line
    return ""


def is_contradiction(ctx, pieces) -> bool:
    """Các mẩu (text, doc_id) tách từ MỘT câu ghép có phải hai nguồn MÂU
    THUẪN không: dòng nguồn cùng chủ đề nhưng nêu CON SỐ KHÁC NHAU. Câu ghép
    từ hai ý không liên quan thì không — abstain ở đó mất oan 10 điểm."""
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            (ti, di), (tj, dj) = pieces[i], pieces[j]
            if di == dj:
                continue
            li, lj = _source_line(ctx, di, ti), _source_line(ctx, dj, tj)
            if not li or not lj:
                continue
            # Chủ đề: so từ (không tính số) của cả DÒNG nguồn.
            words_a, words_b = _words(li), _words(lj)
            # Con số: chỉ lấy số nằm trong CHÍNH MẨU đã trích, bỏ số thứ tự
            # ("Đáp 1:", "Hỏi 2:", "1.") — số thứ tự khác nhau không phải mâu
            # thuẫn. Đo trên mọi cặp dòng của corpus: dương tính giả 21% -> 0.4%.
            num_a, num_b = _numbers(ti), _numbers(tj)
            if not words_a or not words_b or not num_a or not num_b:
                continue
            overlap = len(words_a & words_b) / len(words_a | words_b)
            if overlap >= CONTRADICTION_OVERLAP and num_a.isdisjoint(num_b):
                return True
    return False


#: Tiền tố đánh số thứ tự ở đầu dòng/mẩu: "Đáp 1:", "Hỏi 2.", "Điều 3)", "1." ...
_ORDINAL_RE = re.compile(
    r"^\s*(?:(?:hỏi|đáp|câu|mục|bước|điều)\s*\d+\s*[:.)]?|\d+\s*[.:)])\s*", re.I
)


def _numbers(text: str) -> set:
    return {t for t in _WORD_RE.findall(norm(_ORDINAL_RE.sub("", text or ""))) if any(c.isdigit() for c in t)}


def _words(text: str) -> set:
    return {t for t in _WORD_RE.findall(norm(_ORDINAL_RE.sub("", text or ""))) if not any(c.isdigit() for c in t)}


def split_pieces(text: str) -> list:
    """Các cách tách một claim thành nhiều mẩu (mỗi mẩu là chuỗi con).

    Trả về danh sách các phương án; mỗi phương án là list mẩu, theo thứ tự
    ưu tiên: tách theo dòng, rồi tách tại từng vị trí liên từ.
    """
    options = []
    # Câu ghép thật là hai trích dẫn (mỗi cái <= MAX_CLAIM_CHARS). Claim dài
    # hơn thế là rác: bỏ qua, đừng tốn hàng giây thử từng liên từ.
    if not isinstance(text, str) or len(text) > 2 * MAX_CLAIM_CHARS:
        return options
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) > 1:
        options.append(lines)
    for joiner in _JOINERS:
        start = 0
        while True:
            idx = text.find(joiner, start)
            if idx < 0:
                break
            left, right = text[:idx], text[idx + len(joiner):]
            if left.strip() and right.strip():
                options.append([left, right])
            start = idx + 1
    return options


def best_supported(ctx, text: str, prefer=None, observed=None):
    """(chuỗi_con, doc_id) đầu tiên được hỗ trợ trong các bản cắt, hoặc None."""
    for cand in trim_variants(text):
        doc_id = find_source(ctx, cand, prefer, observed)
        if doc_id:
            return cand, doc_id
    return None


def sync_citations(report: dict) -> None:
    claims = report.get("claims")
    ids = set()
    if isinstance(claims, list):
        for c in claims:
            if isinstance(c, dict) and isinstance(c.get("doc_id"), str) and c["doc_id"].strip():
                ids.add(c["doc_id"].strip())
    report["citations"] = sorted(ids)
