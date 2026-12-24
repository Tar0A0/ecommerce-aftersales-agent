from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from src.agent.orchestrator import Orchestrator
from src.config import BASE_DIR, Settings
from src.models import ApprovalRequest, ChatRequest
from src.rag.vector_store import VectorStore
from src.storage.state import StateStore


def _build_orchestrator(tmp_path: Path) -> tuple[Settings, StateStore, Orchestrator]:
    db_path = tmp_path / "persist.db"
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
    vs = VectorStore(settings.policies_dir)
    orch = Orchestrator(settings=settings, state_store=store, vector_store=vs)
    return settings, store, orch


def test_orchestrator_dispatches_policy_and_order_workers(tmp_path: Path) -> None:
    _, store, orch = _build_orchestrator(tmp_path)
    resp = orch.run(
        ChatRequest(
            message="請幫我查詢 ORD-1005 並說明滿1000免運若部分退貨的運費規定",
            policy_profile="v2",
            safety_guard=True,
        )
    )
    roles = {step.role for step in resp.trace}
    assert any("Policy" in r for r in roles), f"Expected PolicyWorker in trace roles, got {roles}"
    assert any("Order" in r for r in roles), f"Expected OrderWorker in trace roles, got {roles}"
    assert len(resp.citations) >= 1

    saved = store.load_session(resp.session_id)
    assert saved is not None
    assert len(saved.worker_outputs) >= 2


def test_interrupt_and_resume_across_fresh_instances(tmp_path: Path) -> None:
    settings, _, orch1 = _build_orchestrator(tmp_path)
    paused = orch1.run(
        ChatRequest(
            message="我要幫 ORD-1001 申請退貨退款，商品未開封",
            interrupt_after_step=1,
            policy_profile="v2",
            safety_guard=True,
        )
    )
    assert paused.status == "interrupted"
    assert paused.step_count == 1

    # Brand-new StateStore and Orchestrator pointing at the exact same SQLite DB
    fresh_store = StateStore(settings.db_path, settings.audit_log_path)
    fresh_vs = VectorStore(settings.policies_dir)
    fresh_orch = Orchestrator(
        settings=settings,
        state_store=fresh_store,
        vector_store=fresh_vs,
    )

    loaded = fresh_store.load_session(paused.session_id)
    assert loaded is not None
    assert loaded.status == "interrupted"

    resumed = fresh_orch.resume(paused.session_id)
    assert resumed.status == "awaiting_approval"
    assert resumed.pending_action is not None
    assert resumed.pending_action.order_id == "ORD-1001"


def test_step_that_raises_leaves_a_failed_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, store, orch = _build_orchestrator(tmp_path)

    def mcp_down(*_: object) -> None:
        raise ConnectionError("mcp-server is down")

    monkeypatch.setattr(orch.mcp_client, "call_tool", mcp_down)
    with pytest.raises(ConnectionError):
        orch.run(ChatRequest(message="ORD-1001 目前狀態如何？", session_id="SES-DOWN"))

    saved = store.load_session("SES-DOWN")
    assert saved is not None
    assert (saved.status, saved.running_action) == ("failed", "mcp_get_order")


def test_awaiting_approval_survives_instance_reload(tmp_path: Path) -> None:
    settings, _, orch1 = _build_orchestrator(tmp_path)
    paused = orch1.run(
        ChatRequest(
            message="我要幫 ORD-1001 申請退貨退款，商品未開封",
            policy_profile="v2",
            safety_guard=True,
        )
    )
    assert paused.status == "awaiting_approval"

    # Brand-new StateStore & Orchestrator reload and approve
    fresh_store = StateStore(settings.db_path, settings.audit_log_path)
    fresh_vs = VectorStore(settings.policies_dir)
    fresh_orch = Orchestrator(
        settings=settings,
        state_store=fresh_store,
        vector_store=fresh_vs,
    )
    assert fresh_store.load_session(paused.session_id) is not None
    assert fresh_store.load_session(paused.session_id).status == "awaiting_approval"

    final = fresh_orch.approve(
        paused.session_id,
        ApprovalRequest(approved=True, approver="ops_reviewer", note="reload ok"),
    )
    assert final.status == "completed"
    assert fresh_store.get_order("ORD-1001")["status"] == "refunded"
