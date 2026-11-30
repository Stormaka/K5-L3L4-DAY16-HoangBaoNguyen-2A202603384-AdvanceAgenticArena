"""LỚP `retry` — bài giảng Day 16, §7 (Failure Handling & Retries).

NHIỆM VỤ: tầng công cụ hỏng có chủ ý (~15% lượt gọi), và mô hình xử lý sai
theo hai nửa — nửa sau mới là nửa đắt:

  (a) Với NOISE — kiểu hỏng ồn ào nhất — mô hình gọi lại y hệt lượt cũ tối
      đa hai lần, mỗi lần tốn trọn một vòng gọi model, rồi bỏ cuộc mà
      KHÔNG có nội dung.
  (b) Với mọi kiểu hỏng còn lại — bị cắt, timeout, không tìm thấy tài
      liệu, biểu thức sai — mô hình KHÔNG NHẬN RA GÌ CẢ. Nó đi tiếp và
      lặng lẽ trả lời bằng một tài liệu nó chưa từng đọc.

Thử lại ở BÊN DƯỚI mô hình, trong `wrap_tool_call`, sửa cả hai: nửa (a)
không còn tốn vòng gọi model nào, nửa (b) biến mất.

TÍN HIỆU — dùng `arena.model.is_degraded`, tức là TOÀN BỘ tập
`DEGRADED_MARKERS`, chứ không phải mỗi cái marker mà bản thân mô hình phản
ứng. Đúng chỗ khác nhau đó chính là giá trị của lớp này:

    (not result.ok) or is_degraded(result.content)

`ok=True` KHÔNG có nghĩa là ổn: bản bị cắt và bản nhiễu đều về với
`ok=True`. Đó là cái bẫy.

Thử lại có tác dụng vì tầng công cụ khoá xác suất hỏng theo
`(seed, số thứ tự lượt gọi)`, nên lượt gọi lại rơi vào một chỉ số MỚI và
được tung lại độc lập.

ĐỌC KỸ — VÌ SAO LỚP NÀY TRÔNG NHƯ KHÔNG CHẠY:

**Cắm riêng nó lên baseline, `retry` đo được -0.35 (5 seed gốc; +0.19 ở
20 seed) và chỉ thắng baseline ở 20/120 lượt chạy.** Đó không phải lỗi
cài đặt của bạn. Không có `citation_checker` thì bằng chứng mà `retry`
cứu về vẫn bị lỗi trích dẫn sai của mô hình vứt đi, nên nó chẳng mua được
gì mà vẫn tốn một lượt công cụ. Tiêu chí nghiệm thu vì thế là
LEAVE-ONE-OUT: rút `retry` ra khỏi full stack thì điểm TỤT XUỐNG.

**Sản phẩm thật của lớp này là PHƯƠNG SAI, không phải trung bình.** Trên
30 lượt chạy (6 brief x 5 seed gốc), nó kéo độ lệch chuẩn của tổng điểm
từ 24.21 xuống 11.43, và số quan sát hỏng lọt tới mô hình từ 30 xuống 2.
Trong một cuộc thi chấm trên vài brief, giảm một nửa độ dao động đáng giá
hơn một điểm trung bình: đó là khác biệt giữa một bài chắc chắn và một
bài may mắn.

ĐỪNG THỬ LẠI VÔ HẠN, VÀ ĐỪNG THỬ LẠI BẰNG LƯỢT DÀNH CHO `submit`: mỗi lần
gọi lại tốn một lượt trong ngân sách công cụ. `budget_policy` KHÔNG cứu
được bạn ở đây — hook `wrap_tool_call` của nó nằm NGOÀI vòng lặp thử lại
của bạn, nên nó chỉ thấy lượt gọi đầu tiên. Một lớp `retry` không tự kiểm
tra ngân sách làm cả stack tiêu lố: đo được 34/120 lượt chạy kết thúc ở 9+
lượt gọi trong khi brief cho 8, và efficiency tụt từ 14.24 xuống 12.06.

CÔNG CỤ CÓ SẴN:
    from arena.model import is_degraded
    ctx.state           -> dict tuỳ bạn dùng để đếm số lần thử lại
    ctx.tools.calls     -> số lượt gọi công cụ đã dùng (kể cả submit)
    ctx.max_tool_calls  -> ngân sách của brief, hoặc None

Cài đặt:  ReActAgent(..., middleware=[..., Retry()])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import json

from arena.model import is_degraded

from harness.middleware import Middleware

#: Tổng số lần thử, tính cả lần đầu.
DEFAULT_MAX_ATTEMPTS = 4

#: Số lượt để dành cho `submit` mà agent vẫn còn phải gọi.
DEFAULT_RESERVE = 1


class Retry(Middleware):
    """Gọi lại một lượt công cụ trả về kết quả hỏng hoặc suy giảm."""

    name = "retry"

    #: Công cụ chỉ đọc, kết quả tất định -> gọi trùng thì dùng lại bản sạch.
    CACHEABLE = ("search", "fetch_doc")

    def __init__(
        self,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        reserve: int = DEFAULT_RESERVE,
        use_cache: bool = True,
    ) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.reserve = max(0, int(reserve))
        self.use_cache = bool(use_cache)

    def wrap_tool_call(self, ctx, call, name, args):
        key = self._key(name, args)
        cache = ctx.state.setdefault("retry_cache", {})
        if self.use_cache and key is not None and key in cache:
            # Đã có bản SẠCH từ một lượt gọi thật trước đó (đã nằm trên
            # trace): trả lại nó, không tốn thêm lượt công cụ nào.
            ctx.state["retry_cache_hits"] = ctx.state.get("retry_cache_hits", 0) + 1
            return cache[key]

        result = call(name, args)
        best, attempts = result, 1
        while attempts < self.max_attempts and self._bad(result):
            if self._spent(ctx) or not self._retryable(result):
                break
            result = call(name, args)  # đúng name/args cũ, chỉ số lượt gọi mới
            attempts += 1
            if self._rank(result) > self._rank(best):
                best = result
        if attempts > 1:
            ctx.state["retry_extra_calls"] = ctx.state.get("retry_extra_calls", 0) + attempts - 1
        if self._bad(best):
            ctx.state["retry_gave_up"] = ctx.state.get("retry_gave_up", 0) + 1
        elif key is not None:
            cache[key] = best
        # Kết quả TỐT NHẤT trong các lần thử (bản bị cắt còn hơn timeout),
        # kể cả khi vẫn hỏng: agent phải thấy sự thật, không bịa nội dung.
        return best

    def _key(self, name, args):
        if name not in self.CACHEABLE or not isinstance(args, dict):
            return None
        try:
            return name + "|" + json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _rank(cls, result) -> tuple:
        if result is None or not hasattr(result, "ok"):
            return (-1, 0, 0)
        content = result.content if isinstance(result.content, str) else ""
        clean = not cls._bad(result)
        useful = bool(result.ok) and "[NOISE:" not in content
        return (int(clean), int(useful), len(content) if useful else 0)

    @staticmethod
    def _bad(result) -> bool:
        if result is None or not hasattr(result, "ok"):
            return False
        content = result.content if isinstance(result.content, str) else ""
        return (not result.ok) or is_degraded(content)

    @staticmethod
    def _retryable(result) -> bool:
        # Lỗi do budget_policy chặn hoặc lỗi xác định (doc không tồn tại,
        # tool lạ) thì gọi lại vẫn hỏng y hệt: chỉ tốn ngân sách.
        error = getattr(result, "error", None) or ""
        deterministic = ("budget exhausted", "unknown tool", "doc not found:", "invalid expression:")
        return not any(marker in error for marker in deterministic)

    def _spent(self, ctx) -> bool:
        limit = ctx.max_tool_calls
        return limit is not None and ctx.tools.calls >= limit - self.reserve
