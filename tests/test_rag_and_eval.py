from __future__ import annotations

from eval.run_eval import load_dataset, run_profile
from src.config import BASE_DIR
from src.rag.vector_store import VectorStore


def test_vector_store_indexing_and_citations() -> None:
    vs = VectorStore(BASE_DIR / "data" / "policies")

    citations = vs.search("滿1000免運 部分退貨", top_k=3, expand_query=True)
    assert len(citations) >= 1
    assert len(citations) <= 3
    assert all(0.0 <= c.score <= 1.0001 for c in citations)
    refs = {f"{c.doc_id}#{c.section}" for c in citations}
    assert "shipping_fees#滿額免運部分退貨" in refs

    warranty_hits = vs.search("超過7天鑑賞期 1年保固 壞掉", top_k=3, expand_query=True)
    warranty_refs = {f"{c.doc_id}#{c.section}" for c in warranty_hits}
    assert "exchange_warranty#保固維修轉介" in warranty_refs


def test_everyday_wording_finds_the_clause() -> None:
    vs = VectorStore(BASE_DIR / "data" / "policies")
    for question, ref in (
        ("我付現拿貨的，錢要怎麼還我？", "refund_rules#貨到付款退款"),
        ("帳單上還沒看到退回來的錢", "refund_rules#信用卡退款"),
        ("泳衣封膜還在，能退嗎", "return_policy#不可退貨例外"),
        ("用了三個月突然不動了", "exchange_warranty#保固維修轉介"),
        ("買一送一只退一個行嗎", "vip_and_exceptions#組合商品與贈品"),
        ("退款等了三個星期還沒進來", "refund_rules#信用卡退款"),  # waiting, not late
        ("這張單退過了，能再幫我退一次嗎", "refund_rules#退款金額上限"),
    ):
        assert ref in {c.ref for c in vs.search(question)}, question
    assert vs.search("今天天氣如何？") == []


def test_eval_v2_improves_over_v1() -> None:
    dataset = load_dataset()
    assert len(dataset) == 10

    v1 = run_profile("v1", dataset)
    v2 = run_profile("v2", dataset)

    assert v2["accuracy"] > v1["accuracy"], (
        f"Expected v2 accuracy ({v2['accuracy']}) > v1 accuracy ({v1['accuracy']})"
    )
    assert v2["citation_faithfulness"] > v1["citation_faithfulness"], (
        f"Expected v2 faithfulness ({v2['citation_faithfulness']}) > "
        f"v1 faithfulness ({v1['citation_faithfulness']})"
    )
    assert v2["accuracy"] >= 0.9, f"Expected v2 accuracy >= 0.9, got {v2['accuracy']}"
