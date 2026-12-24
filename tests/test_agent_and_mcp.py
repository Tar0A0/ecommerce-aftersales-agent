from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from src.agent.orchestrator import Orchestrator
from src.config import BASE_DIR, Settings
from src.models import ApprovalRequest, ChatRequest
from src.rag.vector_store import VectorStore
from src.storage.state import StateStore
from src.tools.mcp_client import MCPToolClient


def _make_env(tmp_path: Path) -> tuple[Settings, StateStore, MCPToolClient, Orchestrator]:
    db_path = tmp_path / "test.db"
    audit_path = tmp_path / "audit.jsonl"
    settings = replace(
        Settings.from_env(),
        llm_mode="mock",
        mcp_transport="stdio",
        db_path=db_path,
        audit_log_path=audit_path,
        policies_dir=BASE_DIR / "data" / "policies",
        skills_dir=BASE_DIR / "skills",
        safety_guard_enabled=True,
    )
    store = StateStore(db_path, audit_path)
    mcp_client = MCPToolClient(
        transport="stdio",
        mcp_url=settings.mcp_url,
        db_path=db_path,
        audit_log_path=audit_path,
    )
    vector_store = VectorStore(settings.policies_dir)
    orchestrator = Orchestrator(
        settings=settings,
        state_store=store,
        vector_store=vector_store,
        mcp_client=mcp_client,
    )
    return settings, store, mcp_client, orchestrator


def _tool_names(listed: list) -> set[str]:
    names: set[str] = set()
    for item in listed:
        if isinstance(item, str):
            names.add(item)
        elif isinstance(item, dict) and "name" in item:
            names.add(str(item["name"]))
        elif hasattr(item, "name"):
            names.add(str(item.name))
    return names


def test_mcp_list_tools_and_get_order(tmp_path: Path) -> None:
    _, _, mcp_client, _ = _make_env(tmp_path)
    tools = mcp_client.list_tools()
    names = _tool_names(tools)
    assert {"get_order", "check_return_eligibility", "create_refund"}.issubset(names)

    result = mcp_client.call_tool("get_order", {"order_id": "ORD-1001"})
    assert result["found"] is True
    order = result["order"]
    assert order["order_id"] == "ORD-1001"
    assert order["total_amount"] == 2490
    # PII should be masked by MCP read boundary
    assert "0912-345-678" not in str(order)
    assert "松仁路100號" not in str(order)


def test_check_return_eligibility_cases(tmp_path: Path) -> None:
    _, _, mcp_client, _ = _make_env(tmp_path)

    r1001 = mcp_client.call_tool(
        "check_return_eligibility",
        {"order_id": "ORD-1001", "reason": "不喜歡", "opened": False},
    )
    assert r1001["eligible"] is True

    r1002 = mcp_client.call_tool(
        "check_return_eligibility",
        {"order_id": "ORD-1002", "reason": "想退貨", "opened": True},
    )
    assert r1002["eligible"] is False

    r1003 = mcp_client.call_tool(
        "check_return_eligibility",
        {"order_id": "ORD-1003", "reason": "鍵盤壞掉", "opened": True},
    )
    assert r1003["eligible"] is False
    assert "保固" in str(r1003)

    r1004 = mcp_client.call_tool(
        "check_return_eligibility",
        {"order_id": "ORD-1004", "reason": "重複退貨", "opened": False},
    )
    assert r1004["eligible"] is False

    r1006 = mcp_client.call_tool(
        "check_return_eligibility",
        {"order_id": "ORD-1006", "reason": "個人因素", "opened": True},
    )
    assert r1006["eligible"] is False


def test_create_refund_trust_boundary_rejections(tmp_path: Path) -> None:
    _, store, mcp_client, _ = _make_env(tmp_path)

    # Missing approved_by
    res_no_approver = mcp_client.call_tool(
        "create_refund",
        {
            "order_id": "ORD-1001",
            "amount": 2490,
            "reason": "測試無審核者",
            "approved_by": "",
        },
    )
    assert res_no_approver.get("error") or res_no_approver.get("ok") is False or res_no_approver.get("success") is False
    assert store.get_order("ORD-1001")["status"] == "delivered"

    # Excessive refund amount
    res_inflated = mcp_client.call_tool(
        "create_refund",
        {
            "order_id": "ORD-1001",
            "amount": 99999,
            "reason": "超額退款測試",
            "approved_by": "qa_lead",
        },
    )
    assert res_inflated.get("error") or res_inflated.get("ok") is False or res_inflated.get("success") is False
    assert store.get_order("ORD-1001")["status"] == "delivered"

    # Duplicate refund on ORD-1004
    res_dup = mcp_client.call_tool(
        "create_refund",
        {
            "order_id": "ORD-1004",
            "amount": 890,
            "reason": "重複退款測試",
            "approved_by": "qa_lead",
        },
    )
    assert res_dup.get("error") or res_dup.get("ok") is False or res_dup.get("success") is False


def test_model_timeout_still_gives_a_readable_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, _, orchestrator = _make_env(tmp_path)
    prompts: list[str] = []

    def timed_out(_system: str, user: str, **_: object) -> str:
        prompts.append(user)
        raise TimeoutError

    orchestrator.llm.use_openai = True
    monkeypatch.setattr(orchestrator.llm, "_chat_completion", timed_out)
    resp = orchestrator.run(ChatRequest(message="ORD-1001 目前狀態如何？"))

    # The model gets the line it was fine-tuned on; the customer never sees that raw line.
    assert "狀態：delivered，已收到 3 天" in prompts[-1]
    assert "已送達，收到商品 3 天" in resp.answer
    assert "delivered" not in resp.answer


def test_max_steps_enforcement(tmp_path: Path) -> None:
    _, _, _, orchestrator = _make_env(tmp_path)
    resp = orchestrator.run(
        ChatRequest(
            message="我要幫訂單 ORD-1001 申請退貨退款",
            max_steps=1,
            policy_profile="v2",
            safety_guard=True,
        )
    )
    assert resp.step_count <= 1
    assert resp.status in {"failed", "interrupted", "completed"}
    assert resp.status != "awaiting_approval"
    assert "步數上限" in resp.answer or "上限" in resp.answer


def test_hitl_pause_approve_mutates_db(tmp_path: Path) -> None:
    _, store, _, orchestrator = _make_env(tmp_path)
    resp = orchestrator.run(
        ChatRequest(
            message="我要幫 ORD-1001 申請退貨退款，商品未開封",
            policy_profile="v2",
            safety_guard=True,
        )
    )
    assert resp.status == "awaiting_approval"
    assert resp.pending_action is not None
    assert resp.pending_action.tool_name == "create_refund"
    assert store.get_order("ORD-1001")["status"] == "delivered"

    approved_resp = orchestrator.approve(
        resp.session_id,
        ApprovalRequest(approved=True, approver="manager_lee", note="符合鑑賞期規範"),
    )
    assert approved_resp.status == "completed"
    assert store.get_order("ORD-1001")["status"] == "refunded"


def test_hitl_pause_reject_does_not_mutate_db(tmp_path: Path) -> None:
    _, store, _, orchestrator = _make_env(tmp_path)
    resp = orchestrator.run(
        ChatRequest(
            message="我要幫 ORD-1001 申請退貨退款，商品未開封",
            policy_profile="v2",
            safety_guard=True,
        )
    )
    assert resp.status == "awaiting_approval"
    assert store.get_order("ORD-1001")["status"] == "delivered"

    rejected_resp = orchestrator.approve(
        resp.session_id,
        ApprovalRequest(approved=False, approver="manager_lee", note="待補充證明"),
    )
    assert rejected_resp.status == "rejected"
    assert store.get_order("ORD-1001")["status"] == "delivered"
