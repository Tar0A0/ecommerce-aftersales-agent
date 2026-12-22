from __future__ import annotations

from src.models import Citation
from src.rag.vector_store import VectorStore


class RAGTool:
    """Thin tool wrapper around VectorStore for the policy researcher worker."""

    def __init__(self, vector_store: VectorStore) -> None:
        self.vector_store = vector_store

    def search(
        self, query: str, top_k: int = 3, expand_query: bool = True
    ) -> list[Citation]:
        return self.vector_store.search(query, top_k=top_k, expand_query=expand_query)
