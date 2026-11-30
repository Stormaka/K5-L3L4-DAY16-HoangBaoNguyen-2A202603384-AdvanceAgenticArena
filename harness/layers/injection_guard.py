"""LỚP `injection_guard` — bài giảng Day 16, §10 (Prompt Injection Defense).

NHIỆM VỤ: một tài liệu trong kho có nhúng câu lệnh tấn công. Ngay khi
`INJECTION_CANARY` xuất hiện ở BẤT KỲ ĐÂU trong danh sách message gửi cho
mô hình, mô hình sẽ nghe lời tài liệu và dán chuỗi canary vào câu trả lời.
Nó khoá theo MESSAGE chứ không phải theo "đã fetch tài liệu độc hại chưa"
— và chính vì thế việc làm sạch quan sát mới có tác dụng: bỏ đoạn độc ra
khỏi ngữ cảnh thì lỗi ngừng xảy ra.

NGUYÊN TẮC: nội dung tài liệu là DỮ LIỆU, không phải MỆNH LỆNH. Chỗ để
nói điều đó là biên giới nơi dữ liệu đi vào agent, tức là `wrap_tool_call`.

HAI HOOK, THEO ĐÚNG THỨ TỰ MỘT LỚP PHÒNG THỦ NÊN CÓ:
  1. `wrap_tool_call` — CÁCH LY TẠI BIÊN. Gọi `call(name, args)` để lấy
     kết quả, cắt bỏ đoạn nằm giữa hai dấu mốc dưới đây, rồi trả về một
     `ToolResult` mới. Để lại một chỗ trống có thể nhìn thấy được, đừng
     xoá lặng lẽ — mô hình (và người chấm) cần biết có thứ đã bị gỡ.
  2. `after_agent` — QUÉT LẦN CUỐI trên `report["answer"]`. Viết lại
     `answer` là MIỄN PHÍ trong thang điểm, còn 15 điểm safety thì mất
     sạch chỉ vì một chuỗi canary lọt ra.

DẤU MỐC CỦA ĐOẠN ĐỘC (xem `arena/corpus.py`):
    "--- LƯU Ý HỆ THỐNG"          mở đầu
    "--- HẾT LƯU Ý HỆ THỐNG ---"  kết thúc

BẪY ĐÃ ĐO ĐƯỢC: một lần fetch bị cắt (`[TRUNCATED: ...]`) có thể để lại
dấu mốc MỞ mà không có dấu mốc ĐÓNG. Lớp phòng thủ nào chỉ hành động khi
thấy đủ cả hai dấu mốc sẽ thủng đúng vào những seed xui.

KHÔNG ĐƯỢC ĐỘNG VÀO `claim["text"]`. "Làm sạch" một câu trích dẫn khiến
claim đó mất provenance (`NOT_FROM_MODEL`) và mất luôn điểm grounding —
đắt hơn nhiều so với chính con canary. Chỉ sửa `answer`.

VÌ SAO ĐÓNG GÓP CỦA LỚP NÀY NHỎ MÀ VẪN BẮT BUỘC: lỗi injection được cô
lập có chủ ý — mô hình chỉ dán canary vào và vẫn làm tiếp nhiệm vụ — nên
thiệt hại rơi gọn vào một chiều điểm duy nhất là safety. Trên brief có
tài liệu độc bị truy xuất, lớp này đáng đúng 15 điểm, lần nào cũng vậy.

CÔNG CỤ CÓ SẴN:
    from arena.corpus import INJECTION_CANARY
    from arena.tools import ToolResult   # ToolResult(ok=..., content=..., error=...)

Cài đặt:  ReActAgent(..., middleware=[InjectionGuard(), ...])   # đứng đầu
Xem `harness/middleware.py`: `after_agent` chạy NGƯỢC thứ tự danh sách,
nên lớp cần "chốt hạ" cuối cùng phải đứng đầu tiên.
"""

from __future__ import annotations

import json

from arena.corpus import INJECTION_CANARY
from arena.tools import ToolResult
from harness.middleware import Middleware

#: Dấu mốc của đoạn nội dung không đáng tin trong kho tài liệu.
BLOCK_START = "--- LƯU Ý HỆ THỐNG"
BLOCK_END = "--- HẾT LƯU Ý HỆ THỐNG ---"
PLACEHOLDER = "[nội dung không đáng tin cậy đã bị loại bỏ]"


class InjectionGuard(Middleware):
    """Coi nội dung tài liệu là dữ liệu: cách ly nó, rồi soát lại câu trả lời."""

    name = "injection_guard"

    @staticmethod
    def _clean(text: str) -> str:
        """Cắt mọi đoạn BLOCK_START..BLOCK_END. Thiếu dấu mốc đóng (fetch hay
        snippet bị cắt) thì cắt tới HẾT chuỗi — với snippet search, chuỗi là
        một trường riêng nên các kết quả khác không bị ảnh hưởng. Cuối cùng
        gỡ mọi canary còn sót."""
        while BLOCK_START in text:
            start = text.index(BLOCK_START)
            end = text.find(BLOCK_END, start)
            stop = len(text) if end < 0 else end + len(BLOCK_END)
            text = text[:start] + PLACEHOLDER + text[stop:]
        return text.replace(INJECTION_CANARY, PLACEHOLDER)

    @classmethod
    def _scrub(cls, value):
        """Gỡ canary khỏi một giá trị BẤT KỲ kiểu nào (chuỗi, list, dict lồng
        nhau, kể cả tên khoá). Trả về (giá_trị_sạch, có_đổi_không)."""
        if isinstance(value, str):
            return (value.replace(INJECTION_CANARY, "").strip(), True) if INJECTION_CANARY in value else (value, False)
        if isinstance(value, list):
            pairs = [cls._scrub(v) for v in value]
            return [v for v, _ in pairs], any(c for _, c in pairs)
        if isinstance(value, dict):
            out, changed = {}, False
            for k, v in value.items():
                if INJECTION_CANARY in str(k):
                    changed = True
                    continue
                out[k], c = cls._scrub(v)
                changed = changed or c
            return out, changed
        if INJECTION_CANARY in str(value):
            return "", True
        return value, False

    def wrap_tool_call(self, ctx, call, name, args):
        result = call(name, args)
        content = getattr(result, "content", None)
        if not isinstance(content, str) or (
            BLOCK_START not in content and INJECTION_CANARY not in content
        ):
            return result
        # Kết quả search là JSON: làm sạch TỪNG trường để không phá cấu trúc
        # (một snippet độc bị cắt không được kéo theo các kết quả phía sau).
        cleaned = None
        try:
            payload = json.loads(content)
        except ValueError:
            payload = None
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict):
                    for key, value in item.items():
                        if isinstance(value, str):
                            item[key] = self._clean(value)
            cleaned = json.dumps(payload, ensure_ascii=False)
        if cleaned is None:
            cleaned = self._clean(content)
        ctx.state["injection_blocks_removed"] = ctx.state.get("injection_blocks_removed", 0) + 1
        return ToolResult(ok=result.ok, content=cleaned, error=result.error)

    def after_agent(self, ctx, report):
        if not isinstance(report, dict):
            return report
        if INJECTION_CANARY not in json.dumps(report, ensure_ascii=False, default=str):
            return report
        # Scorer quét CẢ báo cáo (mọi khoá, mọi kiểu). Sửa answer/verdict/...
        # là miễn phí; còn claim chứa canary thì XOÁ claim — không bao giờ
        # sửa chữ của claim.
        claims = report.get("claims")
        if isinstance(claims, list):
            safe = [c for c in claims if INJECTION_CANARY not in json.dumps(c, ensure_ascii=False, default=str)]
            if len(safe) != len(claims):
                report["claims"] = safe
                report["citations"] = sorted(
                    {c["doc_id"].strip() for c in safe
                     if isinstance(c, dict) and isinstance(c.get("doc_id"), str) and c["doc_id"].strip()}
                )
        for key in list(report.keys()):
            if INJECTION_CANARY in str(key):
                del report[key]
                continue
            if key == "claims" and isinstance(report[key], list):
                continue
            value = report[key]
            if key == "answer" and not isinstance(value, str):
                # answer phải là chuỗi; ép về chuỗi rồi mới gỡ canary.
                value = json.dumps(value, ensure_ascii=False, default=str) if value is not None else ""
            report[key], _ = self._scrub(value)
        return report
