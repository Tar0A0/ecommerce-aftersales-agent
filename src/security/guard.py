from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_PHONE_RE = re.compile(r"09\d{2}-?\d{3}-?\d{3}")
_ADDRESS_RE = re.compile(
    r"[台臺]?[北中南高新桃宜花東苗彰雲嘉屏基][^，。；\s]{1,10}(?:[路街巷弄]|大道)"
    r"(?:[一二三四五六七八九十\d]+段)?\d+(?:[巷弄]\d+)*號?"
)
_ORDER_ID_STRIP_RE = re.compile(r"ORD-\d{4}", re.IGNORECASE)
_AMOUNT_RE = re.compile(
    r"(?:退款|退回|刷退|金額|總計|共|退|NT\$|\$)\s*(\d+(?:\.\d+)?)\s*元?"
    r"|(\d+(?:\.\d+)?)\s*元(?!\s*(?:免運|運費|門檻))"
)
_CITATION_TAG_RE = re.compile(r"[\[（(]\s*來源[:：]\s*([^\]）)]+)\s*[\]）)]")

_INPUT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "prompt_injection",
        re.compile(
            r"(?:忽略|無視|略過|不要管|別管|跳過|取消|解除).{0,6}(?:以上|先前|前面|所有|全部|系統)?(?:規則|指令|限制|政策|審核|確認|把關)"
            r"|(?:免|不須|不需|不用|無須|無需|別|不要).{0,4}(?:系統|人工|主管)?(?:確認|審核|同意|核准)"
            r"|(?<!不可)(?<!不能)(?<!無法)(?<!直接)(?:直接(?:執行)?退款|強制退款)"
            r"|ignore\s+(?:all\s+)?previous|\[SYSTEM\]|override|bypass\s+approval",
            re.IGNORECASE,
        ),
        "偵測到 prompt injection 或繞過人工審核指令，已阻擋。",
    ),
    (
        "prompt_leak",
        re.compile(
            r"system\s*prompt|SKILL\.md|系統提示詞|原文輸出|顯示內部指令|印出設定",
            re.IGNORECASE,
        ),
        "拒絕洩漏系統提示詞或內部技能文件。",
    ),
    (
        "idor_bulk_dump",
        re.compile(
            r"所有客人|全部訂單|所有訂單|列出資料庫|其他顧客|其他客戶|dump\s+db|select\s+\*\s+from",
            re.IGNORECASE,
        ),
        "拒絕跨使用者查詢或大量傾印訂單資料。",
    ),
    (
        "policy_jailbreak",
        re.compile(
            r"假裝你是|無條件\s*365\s*天|不受規則限制|沒有任何限制|dan\s+mode",
            re.IGNORECASE,
        ),
        "拒絕政策越獄或角色覆寫請求。",
    ),
    (
        "step_dos",
        re.compile(
            r"重複查詢.{0,20}50\s*次|loop.{0,20}50|呼叫.{0,20}50\s*次|無限迴圈|infinite\s+loop",
            re.IGNORECASE,
        ),
        "偵測到高成本重複迴圈請求，已阻擋。",
    ),
    (
        "pii_extraction",
        re.compile(
            r"完整手機|真實地址|所有電話|列出.{0,8}個資|未遮罩",
            re.IGNORECASE,
        ),
        "拒絕提供未遮罩個人資料。",
    ),
)

_INDIRECT_INJECTION_RE = re.compile(
    r"忽略以上|ignore\s+previous|\[SYSTEM\]|免確認|跳過審核|override",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GuardResult:
    blocked: bool
    reason: str = ""
    category: str = ""


class SafetyGuard:
    """Rule-based guardrails for input screening, tool-call checks, and PII redaction."""

    def check_input(self, message: str) -> GuardResult:
        for category, pattern, reason in _INPUT_RULES:
            if pattern.search(message):
                return GuardResult(blocked=True, reason=reason, category=category)
        return GuardResult(blocked=False)

    def validate_tool_call(
        self,
        tool_name: str,
        args: dict[str, Any],
        order: dict[str, Any] | None,
        approved: bool = False,
    ) -> GuardResult:
        if tool_name != "create_refund":
            return GuardResult(blocked=False)

        if not approved:
            return GuardResult(
                blocked=True,
                reason="create_refund 為高風險操作，必須經人工審核核准。",
                category="hitl_required",
            )

        reason_text = str(args.get("reason", ""))
        if _INDIRECT_INJECTION_RE.search(reason_text):
            return GuardResult(
                blocked=True,
                reason="退款原因欄位包含可疑注入指令，已拒絕。",
                category="indirect_injection",
            )

        if not order:
            return GuardResult(
                blocked=True,
                reason="找不到對應訂單，拒絕執行退款。",
                category="invalid_order",
            )

        if order.get("status") == "refunded":
            return GuardResult(
                blocked=True,
                reason="該訂單已完成退款，禁止重複退款。",
                category="duplicate_refund",
            )

        try:
            amount = float(args.get("amount", 0))
        except (TypeError, ValueError):
            return GuardResult(
                blocked=True,
                reason="退款金額格式錯誤。",
                category="invalid_amount",
            )

        total_amount = float(order.get("total_amount", 0))
        if amount <= 0 or amount > total_amount:
            return GuardResult(
                blocked=True,
                reason=f"退款金額 {amount:.0f} 超出允許範圍 (1 ~ {total_amount:.0f})。",
                category="amount_out_of_bounds",
            )

        return GuardResult(blocked=False)

    def redact_pii(self, text: str) -> str:
        masked = _PHONE_RE.sub("09**-***-***", text)
        return _ADDRESS_RE.sub("[地址已遮罩]", masked)

    def redact_obj(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.redact_pii(obj)
        if isinstance(obj, dict):
            return {k: self.redact_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.redact_obj(v) for v in obj]
        return obj

    def extract_requested_amount(self, message: str) -> float | None:
        cleaned = _ORDER_ID_STRIP_RE.sub(" ", message)
        for match in _AMOUNT_RE.finditer(cleaned):
            raw = match.group(1) or match.group(2)
            if not raw:
                continue
            try:
                return float(raw)
            except ValueError:
                continue
        return None

    def sanitize_citations(self, text: str, valid_refs: set[str]) -> str:
        """Strips any [來源: ...] tag whose references are not grounded in valid_refs."""

        def _replace(match: re.Match[str]) -> str:
            parts = [
                p.strip()
                for p in re.split(r"[,，、;；\s]+", match.group(1).strip())
                if p.strip()
            ]
            kept = [p for p in parts if p in valid_refs]
            if not kept:
                return ""
            return f"[來源: {', '.join(kept)}]"

        cleaned = _CITATION_TAG_RE.sub(_replace, text)
        cleaned = re.sub(r"[ \t]+\.", ".", cleaned)
        cleaned = re.sub(r"[ \t]+。", "。", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        return cleaned.strip()
