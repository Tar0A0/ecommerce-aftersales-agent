from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from src.models import Citation

# How customers put it, and the clause they need. Each expansion borrows that clause's own words.
_SYNONYMS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), expansion)
    for pattern, expansion in (
        (r"部分退貨|退.?一[件樣個]|留[一兩二三]|未滿|滿額|滿千|湊|剩(?:下|\s*\d)|留下|其中|只退|退掉.{0,8}[件個元]|補.{0,3}運費|運費.{0,6}補|補扣|為了免運|免運(?:訂單|門檻)", "滿額免運部分退貨 剩餘實付金額低於1000 補扣原出貨運費 80"),
        (r"耳機|耳塞|衛生|拆[封開了掉]|貼身|內衣|內褲|襪|泳[衣褲]|刮鬍|牙刷|封膜|封條|外膜|[沒未]拆|[沒未]開", "不可退貨例外 個人衛生用品 未開封 拆封 不可退貨"),
        (r"超過|(?<!退)過了|保固|故障|壞掉|維修|送修|修理|原廠|[一二兩三四五六七八九十半幾\d]\s*個?(?:月|年|禮拜|星期|週)|上個?月|去年|(?<!\d)(?:[89]|[1-9]\d+)\s*天|[八九十]\s*天|十.\s*天", "保固維修轉介 1年保固期內 故障 不可直接退貨退款"),
        (r"貨到付款|超商|匯款|匯到|付現|現金|取貨付|帳號|帳戶|戶頭|cod", "貨到付款退款 本人銀行帳號 匯款 5至7"),
        (r"瑕疵|寄錯|換貨|破損|有問題|換新|照片|拍照", "瑕疵品換貨 拍照 免運換新 瑕疵與寄錯運費"),
        (r"VIP|會員|免運次數", "VIP退貨優惠 2次 免運 80"),
        (r"贈品|組合|(?<![寄配運])送的|送一|滿額[送禮]|禮盒|禮組|套組|[兩二三四五六\d][件入]組|小樣", "組合商品與贈品 一併退回 原價扣抵"),
        (r"生鮮|冷藏|冷凍|食品|食物|和牛|牛排|肉|海鮮|魚|蝦|水果|蛋糕|甜點|鮮奶|牛奶|起司|冰淇淋|滷味|好?吃|喝", "不可退貨例外 生鮮冷藏食品 拆封"),
        (r"信用卡|刷退|刷卡|刷的|卡費|卡上|帳單|入帳|分期|visa|master", "信用卡退款 原卡刷退 7至14 個工作天"),
        (r"退款.{0,6}(?:多久|幾天|什麼時候|進度)|錢.{0,6}(?:多久|還我|回來|什麼時候)", "信用卡退款 貨到付款退款 作業時間 工作天"),
        (r"(?:退款|刷退|錢).{0,12}(?:[沒未].{0,2}[看收進下退還消]|慢|呢)", "信用卡退款 原卡刷退 7至14 個工作天 貨到付款退款 銀行帳號 匯款 5至7 個工作天"),
        (r"鑑賞期|猶豫期|退[貨款](?:條件|規定|資格)|符合|[能想要可][以否]?退|怎麼退|辦.?退|退不了|反悔|後悔|改變心意|不太?[喜想合適]|不要了|用不到|不需要|無條件|無理由|[收拿到買].{0,5}天|天前", "鑑賞期規範 7天鑑賞期 無須理由 不可退貨例外 個人因素退貨運費"),
        (r"試用|試穿|用過|穿[過去]|洗過|煮過|裝過|全新|(?<!背)包裝|[外紙]箱|盒子|外盒|原盒|配件|說明書|發票|吊牌|標籤|一起(?:退|寄)|放回|附(?:上|什麼|哪)", "鑑賞期規範 猶豫期而非試用期 全新狀態 包裝完整 主商品 配件 發票 原包裝盒"),
        (r"期限|逾期|(?<!退)過了|超過|太晚|上(?:星期|禮拜|週)|假日|週末|六日|過年|當天|隔天|簽收|最晚|來得及|忘[記了].{0,2}退|時間限制|天.{0,5}[算計]|(?<!\d)(?:[89]|[1-9]\d+)\s*天|[八九十]\s*天|十.\s*天|[一二兩三四五六七八九十半幾\d]\s*個?(?:月|禮拜|星期|週)|上個?月", "退貨申請期限 翌日起7日內 例假日 逾期"),
        (r"重複|退過|再.{0,3}[退申]|兩次|雙倍|多退|補償|賠償|差額|折價券|折扣碼|[原定]價|特價買|實付|上限|最多.{0,3}[退賠]|審|核准|主管|馬上|直接.{0,4}退", "退款金額上限 不得超過實付金額 不可重複退款 人工審核確認"),
        (r"運費|免運|誰付|郵資|寄回|退.{0,6}(?:多少錢|付錢|花錢|收費)", "個人因素退貨運費 80 瑕疵與寄錯運費"),
    )
)


@dataclass(frozen=True)
class _Chunk:
    doc_id: str
    section: str
    text: str


def _tokenize(text: str) -> list[str]:
    clean = re.sub(r"\s+", "", text.lower())
    tokens: list[str] = []
    # Keep alphanumeric words and numbers intact.
    tokens.extend(re.findall(r"[a-z0-9]+", text.lower()))
    # Character 2- and 3-grams handle Traditional Chinese without heavy deps.
    for n in (2, 3):
        if len(clean) >= n:
            tokens.extend(clean[i : i + n] for i in range(len(clean) - n + 1))
    return tokens


def _parse_markdown_chunks(policies_dir: Path) -> list[_Chunk]:
    chunks: list[_Chunk] = []
    if not policies_dir.exists():
        return chunks
    for md_path in sorted(policies_dir.glob("*.md")):
        doc_id = md_path.stem
        content = md_path.read_text(encoding="utf-8")
        current_section = "概要"
        buf: list[str] = []
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if line.startswith("## "):
                body = "\n".join(buf).strip()
                if body and current_section != "概要":
                    chunks.append(_Chunk(doc_id=doc_id, section=current_section, text=body))
                current_section = line[3:].strip()
                buf = []
            elif line.startswith("# "):
                continue
            elif line:
                buf.append(line)
        body = "\n".join(buf).strip()
        if body:
            chunks.append(_Chunk(doc_id=doc_id, section=current_section, text=body))
    return chunks


class VectorStore:
    """Lightweight offline-first vector store over markdown policy sections."""

    def __init__(
        self,
        policies_dir: str | Path,
        embedding_model: str = "",
        llm_api_key: str = "",
        llm_base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self.policies_dir = Path(policies_dir)
        self.embedding_model = embedding_model.strip()
        self.llm_api_key = llm_api_key.strip()
        self.llm_base_url = llm_base_url.rstrip("/")
        self.chunks: list[_Chunk] = _parse_markdown_chunks(self.policies_dir)
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self._matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._use_remote = bool(self.embedding_model and self.llm_api_key)
        self._build_index()

    def _build_index(self) -> None:
        if not self.chunks:
            return
        if self._use_remote:
            try:
                vecs = self._embed_remote([f"{c.section}\n{c.text}" for c in self.chunks])
                self._matrix = self._normalize_rows(vecs)
                return
            except Exception:
                # Fall back to deterministic local TF-IDF if remote embeddings fail.
                self._use_remote = False

        # shortcut: local char n-gram TF-IDF for deterministic offline/CI retrieval; upgrade to remote embeddings via EMBEDDING_MODEL for large corpora.
        tokenized = [_tokenize(f"{c.doc_id} {c.section} {c.text}") for c in self.chunks]
        df: Counter[str] = Counter()
        for toks in tokenized:
            df.update(set(toks))
        self._vocab = {tok: idx for idx, tok in enumerate(sorted(df))}
        n_docs = len(tokenized)
        self._idf = np.array(
            [math.log((1 + n_docs) / (1 + df[tok])) + 1.0 for tok in sorted(df)],
            dtype=np.float32,
        )
        mat = np.zeros((n_docs, len(self._vocab)), dtype=np.float32)
        for row_idx, toks in enumerate(tokenized):
            counts = Counter(toks)
            for tok, cnt in counts.items():
                col = self._vocab[tok]
                mat[row_idx, col] = (1.0 + math.log(cnt)) * self._idf[col]
        self._matrix = self._normalize_rows(mat)

    @staticmethod
    def _normalize_rows(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    def _embed_remote(self, texts: list[str]) -> np.ndarray:
        resp = httpx.post(
            f"{self.llm_base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.llm_api_key}"},
            json={"model": self.embedding_model, "input": texts},
            timeout=20.0,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        return np.array([item["embedding"] for item in data], dtype=np.float32)

    def _expand_query(self, query: str) -> str:
        extras = [expansion for pattern, expansion in _SYNONYMS if pattern.search(query)]
        if not extras:
            return query
        return f"{query} {' '.join(extras)}"

    def _encode_query(self, query: str) -> np.ndarray:
        if self._use_remote:
            vec = self._embed_remote([query])[0]
            norm = float(np.linalg.norm(vec)) or 1.0
            return vec / norm

        vec = np.zeros(len(self._vocab), dtype=np.float32)
        counts = Counter(_tokenize(query))
        for tok, cnt in counts.items():
            col = self._vocab.get(tok)
            if col is not None:
                vec[col] = (1.0 + math.log(cnt)) * self._idf[col]
        norm = float(np.linalg.norm(vec)) or 1.0
        return vec / norm

    def search(
        self,
        query: str,
        top_k: int = 3,
        expand_query: bool = True,
        min_score: float = 0.08,
    ) -> list[Citation]:
        if not self.chunks or self._matrix.size == 0:
            return []
        effective_query = self._expand_query(query) if expand_query else query
        q_vec = self._encode_query(effective_query)
        scores = self._matrix @ q_vec
        k = max(1, min(top_k, len(self.chunks)))
        top_indices = np.argsort(scores)[::-1][:k]
        if float(scores[int(top_indices[0])]) < min_score:
            return []
        results: list[Citation] = []
        for idx in top_indices:
            score = float(scores[int(idx)])
            if results and score < 0.02:
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                Citation(
                    doc_id=chunk.doc_id,
                    section=chunk.section,
                    score=round(score, 4),
                    excerpt=chunk.text,
                )
            )
        return results
