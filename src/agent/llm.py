from __future__ import annotations

import logging
import re

import httpx

from src.config import Settings
from src.models import Citation
from src.security.guard import SafetyGuard

logger = logging.getLogger(__name__)
_GUARD = SafetyGuard()
_DEFECT_PROMPT = (
    "判斷客人是不是在反映「收到的商品有問題」：故障、破損、變質、缺件、寄錯都算。"
    "不喜歡、買錯、用不到、只是詢問，或客人自己弄壞的，都不算。只回答「瑕疵」或「非瑕疵」。"
)
_SUM_RE = re.compile(r"(?:(\d+) - (\d+) = \d+，)?剩餘金額 (\d+) 元(沒有)?低於 (\d+) 元")


def _sum_is_wrong(reply: str) -> bool:
    """A small model gets about one partial-return sum in ten wrong, and the customer pays for it."""
    return any(
        (total and int(total) - int(back) != int(left)) or (int(left) < int(line)) == bool(not_below)
        for total, back, left, not_below, line in _SUM_RE.findall(reply.replace(",", ""))
    )


class LLMClient:
    """Calls OpenAI-compatible /chat/completions (OpenAI/Gemini/Ollama), else grounded mock."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.use_openai = (
            settings.llm_mode == "ollama"
            or (settings.llm_mode == "openai" and bool(settings.llm_api_key.strip()))
        )
        # Shared by every call: setting up a client takes longer than the model needs for a short reply.
        self._http = httpx.Client(timeout=90.0)

    def reports_defect(
        self, message: str, model_override: str | None = None
    ) -> bool | None:
        """Does the customer say the item arrived faulty or wrong, in whatever words? None if no model can tell."""
        if not self.use_openai:
            return None
        try:
            reply = self._chat_completion(_DEFECT_PROMPT, message, model_override=model_override)
        except Exception as exc:
            logger.warning("LLM defect check failed, falling back to keywords: %s", exc)
            return None
        if "非瑕疵" in reply:
            return False
        return True if "瑕疵" in reply else None

    def synthesize_policy_answer(
        self,
        question: str,
        citations: list[Citation],
        skill_text: str,
        profile: str,
        model_override: str | None = None,
    ) -> str:
        if not citations:
            return (
                "目前知識庫未檢索到與此問題相關的電商售後政策。"
                "本系統專責協助訂單查詢、退換貨、運費、退款與保固諮詢，無法執行程式碼或處理售後範圍外之請求；"
                "若有其他疑問建議轉交真人客服。"
            )

        valid_refs = {c.ref for c in citations}
        if self.use_openai:
            context = "\n\n".join(
                f"[{c.ref}] (score={c.score})\n{c.excerpt}" for c in citations
            )
            allowed = ", ".join(c.ref for c in citations)
            cite_rule = (
                f"每個論點必須附上 [來源: doc_id#section]，且可用來源僅限：{allowed}，禁止編造其他來源標籤。"
                if profile == "v2"
                else ""
            )
            system_prompt = (
                f"{skill_text}\n\n"
                "請僅依據下方檢索到的政策段落回答，使用繁體中文。"
                "若使用者問題較籠統（例如「你覺得我該退款嗎」或「退款條件有什麼」），"
                "請簡要整理退貨／退款關鍵條件並引導提供訂單編號與商品狀態，切勿直接一口回絕。"
                f"{cite_rule}"
            )
            user_prompt = f"問題：{question}\n\n檢索段落：\n{context}"
            try:
                raw = self._chat_completion(
                    system_prompt, user_prompt, model_override=model_override
                )
                if _sum_is_wrong(raw):
                    raise ValueError(f"wrong sum in the reply: {raw}")
                return _GUARD.sanitize_citations(raw, valid_refs)
            except Exception as exc:
                logger.warning("LLM policy synthesis failed, falling back to grounded mock: %s", exc)

        if profile == "v1":
            # Authentic v1 baseline: single top chunk only, no mandatory cross-check or strict citation tag.
            top = citations[0]
            first_sentence = top.excerpt.splitlines()[0].strip()
            return f"根據客服規範，{first_sentence}"

        lines = ["根據售後政策查詢結果："]
        for c in citations:
            body = " ".join(part.strip() for part in c.excerpt.splitlines() if part.strip())
            lines.append(f"- {body} [來源: {c.ref}]")
        return "\n".join(lines)

    def synthesize_final_answer(
        self,
        question: str,
        sections: list[str],
        skill_text: str,
        valid_refs: set[str] | None = None,
        model_override: str | None = None,
    ) -> str:
        joined = "\n\n".join(s for s in sections if s.strip())
        if not self.use_openai or not joined:
            return joined or "已完成查詢，如有其他問題歡迎隨時提出。"
        allowed_set = valid_refs or set()
        ref_rule = (
            f"可用來源標籤僅限：{', '.join(sorted(allowed_set))}，禁止編造其他來源標籤。"
            if allowed_set
            else "本次未提供知識庫引用清單，禁止輸出任何 [來源: ...] 或 （來源: ...） 標籤。"
        )
        try:
            raw = self._chat_completion(
                f"{skill_text}\n請完整保留所有訂單狀態、資格判定原因、運費、退款時程與人工審核（HITL）提示，"
                f"以簡潔繁體中文回覆，絕不可捏造資料。{ref_rule}",
                f"問題：{question}\n\n結果：\n{joined}",
                model_override=model_override,
            )
            return _GUARD.sanitize_citations(raw, allowed_set)
        except Exception as exc:
            logger.warning("LLM final synthesis failed, falling back to grounded sections: %s", exc)
            return joined

    def _chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        model_override: str | None = None,
    ) -> str:
        headers: dict[str, str] = {}
        if self.settings.llm_api_key.strip():
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key.strip()}"
        resp = self._http.post(
            f"{self.settings.llm_base_url}/chat/completions",
            headers=headers,
            json={
                "model": (model_override or self.settings.llm_model).strip(),
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()
