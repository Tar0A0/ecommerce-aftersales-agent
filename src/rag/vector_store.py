from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from src.models import Citation

_SYNONYMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"部分退貨|退一件|未滿|滿額"), "滿額免運 補扣 運費 1000 80"),
    (re.compile(r"耳機|衛生|拆封|貼身"), "個人衛生 未開封 拆封 不可退貨"),
    (re.compile(r"超過\s*7\s*天|15\s*天|保固|故障|壞掉"), "保固維修轉介 1年保固 不可直接退貨"),
    (re.compile(r"貨到付款|超商|匯款"), "貨到付款退款 銀行帳號 匯款 5至7"),
    (re.compile(r"瑕疵|寄錯|換貨|破損"), "瑕疵品換貨 拍照 免運換新"),
    (re.compile(r"VIP|會員|免運次數", re.IGNORECASE), "VIP退貨優惠 2次 免運 80"),
    (re.compile(r"贈品|組合"), "組合商品與贈品 一併退回 原價扣抵"),
    (re.compile(r"生鮮|冷藏|食品|和牛"), "不可退貨例外 生鮮冷藏食品 拆封"),
    (re.compile(r"信用卡|刷退"), "信用卡退款 原卡刷退 7至14 個工作天"),
    (re.compile(r"鑑賞期|猶豫期|退貨條件|退款條件|退貨規定|退款規定|可以退|怎麼退"), "鑑賞期規範 7天 不可退貨例外 退貨申請期限 退款金額上限"),
    (re.compile(r"運費|誰付"), "個人因素退貨運費 80 瑕疵與寄錯運費"),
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
