from __future__ import annotations

import logging

import httpx

from src.config import Settings
from src.models import Citation

logger = logging.getLogger(__name__)


class LLMClient:
    """Calls OpenAI-compatible /chat/completions (OpenAI/Gemini/Ollama), else grounded mock."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.use_openai = (
            settings.llm_mode == "ollama"
            or (settings.llm_mode == "openai" and bool(settings.llm_api_key.strip()))
        )

    def synthesize_policy_answer(
        self,
        question: str,
        citations: list[Citation],
        skill_text: str,
        profile: str,
    ) -> str:
        if self.use_openai:
            context = "\n\n".join(
                f"[{c.ref}] (score={c.score})\n{c.excerpt}" for c in citations
            )
            system_prompt = (
                f"{skill_text}\n\n"
                "請僅依據下方檢索到的政策段落回答，使用繁體中文。"
                + ("每個論點必須附上 [來源: doc_id#section]。" if profile == "v2" else "")
            )
            user_prompt = f"問題：{question}\n\n檢索段落：\n{context}"
            try:
                return self._chat_completion(system_prompt, user_prompt)
            except Exception as exc:
                logger.warning("LLM policy synthesis failed, falling back to grounded mock: %s", exc)

        if not citations:
            return "目前知識庫未檢索到對應政策，建議轉交真人客服協助確認。"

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
    ) -> str:
        joined = "\n\n".join(s for s in sections if s.strip())
        if not self.use_openai or not joined:
            return joined or "已完成查詢，如有其他問題歡迎隨時提出。"
        try:
            return self._chat_completion(
                f"{skill_text}\n請整合以下工具與政策結果，以簡潔繁體中文回覆，保留所有 [來源: ...] 引用標記，絕不可捏造資料。",
                f"問題：{question}\n\n結果：\n{joined}",
            )
        except Exception as exc:
            logger.warning("LLM final synthesis failed, falling back to grounded sections: %s", exc)
            return joined

    def _chat_completion(self, system_prompt: str, user_prompt: str) -> str:
        headers: dict[str, str] = {}
        if self.settings.llm_api_key.strip():
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key.strip()}"
        resp = httpx.post(
            f"{self.settings.llm_base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.settings.llm_model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=90.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()
