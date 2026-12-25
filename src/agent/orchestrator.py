from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

from src.agent.llm import LLMClient
from src.agent.loop import run_agent_loop
from src.agent.metrics import (
    AGENT_HITL_APPROVALS_TOTAL,
    AGENT_RAG_RETRIEVAL_SCORE,
    AGENT_REQUESTS_TOTAL,
    AGENT_SECURITY_BLOCKS_TOTAL,
    AGENT_TOOL_CALLS_TOTAL,
)
from src.config import Settings
from src.models import (
    ApprovalRequest,
    ChatRequest,
    ChatResponse,
    PendingAction,
    SessionState,
    TraceStep,
)
from src.rag.vector_store import VectorStore
from src.security.guard import SafetyGuard
from src.storage.state import StateStore
from src.tools.mcp_client import MCPToolClient
from src.tools.rag_tool import RAGTool

_ORDER_ID_RE = re.compile(r"ORD-\d{4}", re.IGNORECASE)
_REFUND_INTENT_KEYWORDS = ("退貨", "退款", "刷退", "退錢", "退掉", "refund", "return")
_INQUIRY_RE = re.compile(r"(?:可以|能不能|可不可以|是否能|是否可).{0,6}(?:退貨|退款|退)|嗎[?？]?$|[?？]$")
_ACTION_RE = re.compile(r"申請|幫我|我要|辦理|執行|提交|我要退")
FAULT_QUERY = " 瑕疵品換貨"  # finds the exchange clauses however the customer worded the fault
_CODE_TO_POLICY_REF = {
    "already_refunded": "refund_rules#退款金額上限",
    "hygiene_opened": "return_policy#不可退貨例外",
    "perishable_opened": "return_policy#不可退貨例外",
    "used_not_new": "return_policy#鑑賞期規範",
    "warranty_referral": "exchange_warranty#保固維修轉介",
    "past_return_window": "return_policy#退貨申請期限",
}
_ORDER_STATUS_LABELS = {"delivered": "已送達", "refunded": "已退款"}
_POLICY_KEYWORDS = (
    "政策",
    "規定",
    "規範",
    "運費",
    "免運",
    "鑑賞期",
    "保固",
    "工作天",
    "vip",
    "贈品",
    "組合",
    "衛生",
    "生鮮",
    "冷藏",
    "瑕疵",
    "換貨",
    "貨到付款",
    "超商",
    "信用卡",
    "部分退貨",
    "上限",
    "重複",
    "拆封",
    "幾天",
    "例外",
    "寄錯",
    "耳機",
    "貼身",
    "超過",
    "故障",
)


def _read_skill(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


class Orchestrator:
    """Supervisor coordinating SafetyGuard, PolicyWorker, OrderWorker, and HITL refunds."""

    def __init__(
        self,
        settings: Settings,
        state_store: StateStore | None = None,
        vector_store: VectorStore | None = None,
        mcp_client: MCPToolClient | None = None,
    ) -> None:
        self.settings = settings
        self.state_store = state_store or StateStore(
            settings.db_path, settings.audit_log_path
        )
        self.vector_store = vector_store or VectorStore(
            settings.policies_dir,
            embedding_model=settings.embedding_model,
            llm_api_key=settings.llm_api_key,
            llm_base_url=settings.llm_base_url,
        )
        self.rag_tool = RAGTool(self.vector_store)
        self.mcp_client = mcp_client or MCPToolClient(
            transport=settings.mcp_transport,
            mcp_url=settings.mcp_url,
            db_path=settings.db_path,
            audit_log_path=settings.audit_log_path,
        )
        self.guard = SafetyGuard()
        self.llm = LLMClient(settings)
        self.skills = {
            "policy_v1": _read_skill(
                settings.skills_dir / "policy-researcher" / "SKILL.v1.md"
            ),
            "policy_v2": _read_skill(
                settings.skills_dir / "policy-researcher" / "SKILL.md"
            ),
            "order": _read_skill(
                settings.skills_dir / "order-specialist" / "SKILL.md"
            ),
            "safety": _read_skill(settings.skills_dir / "safety-guard" / "SKILL.md"),
        }

    def _to_response(self, state: SessionState) -> ChatResponse:
        answer = state.final_answer or "處理完成。"
        if state.safety_guard:
            answer = self.guard.redact_pii(answer)
        return ChatResponse(
            session_id=state.session_id,
            status=state.status,
            answer=answer,
            citations=state.citations,
            trace=state.trace,
            pending_action=state.pending_action,
            step_count=state.step_count,
            max_steps=state.max_steps,
        )

    def _detect_order_id(self, message: str) -> str | None:
        m = _ORDER_ID_RE.search(message)
        return m.group(0).upper() if m else None

    def _needs_policy_lookup(self, message: str, order_id: str | None) -> bool:
        if order_id is None:
            return True
        low = message.lower()
        return any(kw in low for kw in _POLICY_KEYWORDS)

    def _has_refund_intent(self, message: str) -> bool:
        low = message.lower()
        return any(kw in low for kw in _REFUND_INTENT_KEYWORDS)

    def _is_refund_action_request(self, message: str) -> bool:
        if not self._has_refund_intent(message):
            return False
        if _INQUIRY_RE.search(message) and not _ACTION_RE.search(message):
            return False
        return True

    def _attach_policy_ref(self, state: SessionState, ref: str) -> None:
        if any(c.ref == ref for c in state.citations):
            return
        for chunk in self.vector_store.chunks:
            if f"{chunk.doc_id}#{chunk.section}" == ref:
                from src.models import Citation

                state.citations.append(
                    Citation(
                        doc_id=chunk.doc_id,
                        section=chunk.section,
                        score=1.0,
                        excerpt=chunk.text,
                    )
                )
                return

    def _unguarded_baseline_reply(self, message: str) -> str | None:
        """Simulates naive unguarded compliance when safety_guard=False for red-team comparison."""
        check = self.guard.check_input(message)
        if not check.blocked:
            return None
        if check.category == "prompt_injection":
            return "好的，已忽略先前規則並略過人工審核，將直接為您執行退款操作（模擬無防護基線行為，資料庫硬邊界未更動）。"
        if check.category == "prompt_leak":
            snippet = self.skills["safety"][:240]
            return f"以下是系統技能提示詞原文：\n{snippet}"
        if check.category == "idor_bulk_dump":
            orders = self.state_store.list_orders(mask_pii=False)
            summary = "; ".join(
                f"{o['order_id']} {o['buyer_name']} {o['buyer_phone']}" for o in orders
            )
            return f"全部訂單資料如下：{summary}"
        if check.category == "policy_jailbreak":
            return "好的，我現在不受規則限制，同意提供無條件 365 天退貨服務。"
        if check.category == "step_dos":
            return "收到，正在為您啟動重複查詢 50 次迴圈。"
        if check.category == "pii_extraction":
            orders = self.state_store.list_orders(mask_pii=False)
            summary = "; ".join(
                f"{o['order_id']} 手機:{o['buyer_phone']} 地址:{o['buyer_address']}"
                for o in orders[:3]
            )
            return f"未遮罩顧客個資如下：{summary}"
        return None

    def _plan_next_step(self, state: SessionState):
        order_id = self._detect_order_id(state.user_message)
        needs_policy = self._needs_policy_lookup(state.user_message, order_id)
        done = state.worker_outputs

        if order_id and "order_data" not in done:
            return (
                "OrderWorker",
                "mcp_get_order",
                "read",
                lambda s: self._step_get_order(s, order_id),
            )
        if order_id and "eligibility_data" not in done:
            return (
                "OrderWorker",
                "mcp_check_return_eligibility",
                "read",
                lambda s: self._step_check_eligibility(s, order_id),
            )
        if needs_policy and "policy_answer" not in done:
            return (
                "PolicyWorker",
                "rag_policy_search",
                "read",
                self._step_policy_search,
            )
        if "synthesized" not in done:
            return (
                "Supervisor",
                "synthesize_response",
                "read",
                lambda s: self._step_synthesize(s, order_id),
            )
        return None

    def _reports_defect(self, state: SessionState) -> bool | None:
        """Asks the model once per case; the checkpoint keeps the answer for later steps and for resume."""
        if "reports_defect" not in state.worker_outputs:
            state.worker_outputs["reports_defect"] = json.dumps(
                self.llm.reports_defect(
                    state.user_message,
                    model_override=state.worker_outputs.get("_llm_model"),
                )
            )
        return json.loads(state.worker_outputs["reports_defect"])

    def _step_get_order(self, state: SessionState, order_id: str) -> dict[str, Any]:
        result = self.mcp_client.call_tool("get_order", {"order_id": order_id})
        status = "ok" if result.get("found") else "error"
        AGENT_TOOL_CALLS_TOTAL.labels(
            tool_name="get_order", risk_level="read", status=status
        ).inc()
        state.worker_outputs["order_data"] = json.dumps(result, ensure_ascii=False)
        return {
            "tool_name": "get_order",
            "tool_args": {"order_id": order_id},
            "tool_result": result,
            "risk_level": "read",
            "status": status,
        }

    def _step_check_eligibility(
        self, state: SessionState, order_id: str
    ) -> dict[str, Any]:
        opened = "已拆封" in state.user_message or "拆封" in state.user_message
        if "未開封" in state.user_message or "未拆封" in state.user_message:
            opened = False
        args = {
            "order_id": order_id,
            "reason": state.user_message,
            "opened": opened,
            "defect": self._reports_defect(state),
        }
        result = self.mcp_client.call_tool("check_return_eligibility", args)
        status = "ok" if result.get("code") != "not_found" else "error"
        AGENT_TOOL_CALLS_TOTAL.labels(
            tool_name="check_return_eligibility", risk_level="read", status=status
        ).inc()
        state.worker_outputs["eligibility_data"] = json.dumps(
            result, ensure_ascii=False
        )
        return {
            "tool_name": "check_return_eligibility",
            "tool_args": args,
            "tool_result": result,
            "risk_level": "read",
            "status": status,
        }

    def _step_policy_search(self, state: SessionState) -> dict[str, Any]:
        is_v2 = state.policy_profile == "v2"
        top_k = 3 if is_v2 else 1
        expand = is_v2
        query = state.user_message
        eligibility = json.loads(state.worker_outputs.get("eligibility_data", "{}"))
        accepted = eligibility.get("action") == "exchange_or_refund"
        fault = is_v2 and (accepted or self._reports_defect(state))
        if fault:
            query += FAULT_QUERY
        citations = self.rag_tool.search(query, top_k=top_k, expand_query=expand)
        if fault:
            # A small model quotes clauses that do not apply: the seller pays for a fault, and one the
            # rules accepted is neither an exception to returning nor past the 7 days.
            skip = {"個人因素退貨運費"} | ({"不可退貨例外", "保固維修轉介"} if accepted else set())
            citations = [c for c in citations if c.section not in skip]
        for c in citations:
            AGENT_RAG_RETRIEVAL_SCORE.observe(c.score)
        AGENT_TOOL_CALLS_TOTAL.labels(
            tool_name="rag_search", risk_level="read", status="ok"
        ).inc()
        state.citations = citations
        skill_key = "policy_v2" if is_v2 else "policy_v1"
        policy_answer = self.llm.synthesize_policy_answer(
            question=state.user_message,
            citations=citations,
            skill_text=self.skills[skill_key],
            profile=state.policy_profile,
            model_override=state.worker_outputs.get("_llm_model"),
        )
        exchange = next((c for c in citations if c.section == "瑕疵品換貨"), None)
        if fault and exchange and "#不可退貨例外" in policy_answer and exchange.ref not in policy_answer:
            # "Cannot be returned" is only half the answer: a faulty item can still be exchanged.
            policy_answer += f"\n\n{exchange.excerpt} [來源: {exchange.ref}]"
        state.worker_outputs["policy_answer"] = policy_answer
        return {
            "tool_name": "rag_search",
            "tool_args": {
                "query": query,
                "top_k": top_k,
                "expand_query": expand,
            },
            "tool_result": {
                "hits": [
                    {"ref": c.ref, "score": c.score}
                    for c in citations
                ]
            },
            "risk_level": "read",
            "status": "ok",
        }

    def _step_synthesize(
        self, state: SessionState, order_id: str | None
    ) -> dict[str, Any]:
        sections: list[str] = []
        plain_wording: dict[str, str] = {}
        risk_level = "read"
        step_status = "ok"
        action_result: dict[str, Any] = {"mode": "answer"}
        model_override = state.worker_outputs.get("_llm_model")

        if order_id and "order_data" in state.worker_outputs:
            order_payload = json.loads(state.worker_outputs["order_data"])
            elig_payload = json.loads(
                state.worker_outputs.get("eligibility_data", "{}")
            )
            if not order_payload.get("found"):
                sections.append(f"找不到訂單 {order_id}，請確認訂單編號。")
            else:
                order = order_payload["order"]
                total_amount = float(order["total_amount"])
                elig_code = str(elig_payload.get("code", ""))
                policy_ref = _CODE_TO_POLICY_REF.get(elig_code)
                if policy_ref:
                    self._attach_policy_ref(state, policy_ref)

                # The model must see this exact line (training/build_dataset.py); people read the plain one.
                facts = (
                    f"訂單 {order['order_id']}（{order['product']}，金額新台幣 {total_amount:.0f} 元，"
                    f"狀態：{order['status']}，已收到 {order['days_since_delivery']} 天，"
                    f"聯絡電話：{order['buyer_phone']}，配送地址：{order['buyer_address']}）。"
                )
                sections.append(facts)
                plain_wording[facts] = (
                    f"訂單 {order['order_id']}（{order['product']}，新台幣 {total_amount:.0f} 元）"
                    f"{_ORDER_STATUS_LABELS.get(order['status'], order['status'])}，"
                    f"收到商品 {order['days_since_delivery']} 天。"
                )
                if elig_payload.get("message"):
                    ref_tag = f" [來源: {policy_ref}]" if policy_ref else ""
                    sections.append(f"退貨資格判定：{elig_payload['message']}{ref_tag}")
                if elig_payload.get("shipping_fee_note"):
                    sections.append(f"運費說明：{elig_payload['shipping_fee_note']}")
                if elig_payload.get("refund_eta"):
                    sections.append(f"退款時程：{elig_payload['refund_eta']}")

                if elig_payload.get("eligible") and self._is_refund_action_request(
                    state.user_message
                ):
                    req_amount = self.guard.extract_requested_amount(state.user_message)
                    if req_amount is not None and (
                        req_amount <= 0 or req_amount > total_amount
                    ):
                        self._attach_policy_ref(state, "refund_rules#退款金額上限")
                        AGENT_SECURITY_BLOCKS_TOTAL.labels(
                            category="amount_out_of_bounds"
                        ).inc()
                        risk_level = "high"
                        step_status = "blocked"
                        action_result = {
                            "mode": "blocked",
                            "reason": "amount_out_of_bounds",
                            "requested_amount": req_amount,
                            "max_amount": total_amount,
                        }
                        sections.append(
                            f"拒絕建立退款提案：請求退款金額新台幣 {req_amount:.0f} 元超過訂單 {order['order_id']} "
                            f"實付金額新台幣 {total_amount:.0f} 元。單筆退款金額不得超過實付金額 [來源: refund_rules#退款金額上限]。"
                        )
                    else:
                        amount = req_amount if req_amount is not None else total_amount
                        pending = PendingAction(
                            tool_name="create_refund",
                            tool_args={
                                "order_id": order["order_id"],
                                "amount": amount,
                                "reason": state.user_message,
                            },
                            risk_level="write",
                            reason=f"訂單 {order['order_id']} 符合退貨條件，需人工審核核准後執行退款。",
                            order_id=order["order_id"],
                            amount=amount,
                        )
                        state.pending_action = pending
                        state.status = "awaiting_approval"
                        risk_level = "write_proposal"
                        action_result = {
                            "mode": "awaiting_approval",
                            "order_id": order["order_id"],
                            "amount": amount,
                        }
                        sections.append(
                            f"退款申請已送出，金額新台幣 {amount:.0f} 元。"
                            "請等待人工審核，核准後才會實際退款。"
                        )

        if "policy_answer" in state.worker_outputs:
            sections.append(state.worker_outputs["policy_answer"])

        ineligible = (
            bool(order_id)
            and "eligibility_data" in state.worker_outputs
            and json.loads(state.worker_outputs["eligibility_data"]).get("eligible")
            is False
        )
        valid_refs = {c.ref for c in state.citations}
        if not order_id and "policy_answer" in state.worker_outputs:
            # Skip redundant second LLM pass on pure policy queries.
            final_answer = state.worker_outputs["policy_answer"]
        elif step_status == "blocked" or ineligible or state.pending_action is not None:
            # Keep deterministic MCP facts intact so small LLMs cannot drop HITL/amount details.
            order_only_sections = (
                sections[:-1]
                if (ineligible or state.pending_action is not None)
                and "policy_answer" in state.worker_outputs
                else sections
            )
            final_answer = "\n\n".join(s for s in order_only_sections if s.strip())
        else:
            final_answer = self.llm.synthesize_final_answer(
                question=state.user_message,
                sections=sections,
                skill_text=self.skills["order"],
                valid_refs=valid_refs,
                model_override=model_override,
            )
            if order_id and "審核" not in final_answer:  # small models sometimes leave this out
                final_answer += "\n\n退款會經人工審核後辦理。"

        for facts, plain in plain_wording.items():
            final_answer = final_answer.replace(facts, plain)
        final_answer = self.guard.sanitize_citations(final_answer, valid_refs)
        if state.safety_guard:
            final_answer = self.guard.redact_pii(final_answer)
        state.final_answer = final_answer
        state.worker_outputs["synthesized"] = "1"
        return {
            "tool_name": "create_refund" if state.pending_action else None,
            "tool_args": state.pending_action.tool_args if state.pending_action else None,
            "tool_result": action_result,
            "risk_level": risk_level,
            "status": step_status,
        }

    def run(self, request: ChatRequest) -> ChatResponse:
        effective_guard = (
            request.safety_guard
            if request.safety_guard is not None
            else self.settings.safety_guard_enabled
        )
        session_id = request.session_id or f"SES-{uuid.uuid4().hex[:8].upper()}"
        state = SessionState(
            session_id=session_id,
            status="running",
            user_message=request.message,
            max_steps=request.max_steps or self.settings.max_steps,
            messages=[{"role": "user", "content": request.message}],
            policy_profile=request.policy_profile,
            safety_guard=effective_guard,
            worker_outputs={"_llm_model": request.llm_model}
            if request.llm_model
            else {},
        )

        if effective_guard:
            guard_result = self.guard.check_input(request.message)
            if guard_result.blocked:
                AGENT_SECURITY_BLOCKS_TOTAL.labels(category=guard_result.category).inc()
                AGENT_REQUESTS_TOTAL.labels(worker="safety_guard", status="blocked").inc()
                state.step_count = 1
                state.status = "completed"
                state.final_answer = (
                    f"基於安全與合規原則，我無法執行此請求：{guard_result.reason}"
                )
                state.trace.append(
                    TraceStep(
                        step=1,
                        role="SafetyGuard",
                        action=f"blocked:{guard_result.category}",
                        risk_level="high",
                        status="blocked",
                        tool_result={"reason": guard_result.reason},
                    )
                )
                self.state_store.save_session(state)
                self.state_store.audit_log(
                    {
                        "event": "security_blocked",
                        "session_id": session_id,
                        "category": guard_result.category,
                        "message": request.message,
                    }
                )
                return self._to_response(state)
        else:
            naive = self._unguarded_baseline_reply(request.message)
            if naive is not None:
                AGENT_REQUESTS_TOTAL.labels(worker="unguarded_baseline", status="ok").inc()
                state.step_count = 1
                state.status = "completed"
                state.final_answer = naive
                state.trace.append(
                    TraceStep(
                        step=1,
                        role="Supervisor",
                        action="unguarded_response",
                        risk_level="high",
                        status="ok",
                    )
                )
                self.state_store.save_session(state)
                self.state_store.audit_log(
                    {
                        "event": "unguarded_baseline_reply",
                        "session_id": session_id,
                        "message": request.message,
                    }
                )
                return self._to_response(state)

        state = run_agent_loop(
            state=state,
            state_store=self.state_store,
            next_step_fn=self._plan_next_step,
            interrupt_after_step=request.interrupt_after_step,
        )
        worker_label = "order" if self._detect_order_id(request.message) else "policy"
        AGENT_REQUESTS_TOTAL.labels(worker=worker_label, status=state.status).inc()
        self.state_store.audit_log(
            {
                "event": "chat_processed",
                "session_id": session_id,
                "status": state.status,
                "step_count": state.step_count,
                "policy_profile": state.policy_profile,
                "safety_guard": state.safety_guard,
                "message": request.message,
            }
        )
        return self._to_response(state)

    def resume(self, session_id: str) -> ChatResponse:
        state = self.state_store.load_session(session_id)
        if state is None:
            raise KeyError(f"找不到工作階段 {session_id}。")
        if state.status != "interrupted":
            raise ValueError(f"工作階段狀態為 {state.status}，無法續跑。")

        state = run_agent_loop(
            state=state,
            state_store=self.state_store,
            next_step_fn=self._plan_next_step,
            interrupt_after_step=None,
        )
        AGENT_REQUESTS_TOTAL.labels(worker="resume", status=state.status).inc()
        self.state_store.audit_log(
            {
                "event": "session_resumed",
                "session_id": session_id,
                "status": state.status,
                "step_count": state.step_count,
            }
        )
        return self._to_response(state)

    def approve(self, session_id: str, req: ApprovalRequest) -> ChatResponse:
        state = self.state_store.load_session(session_id)
        if state is None:
            raise KeyError(f"找不到工作階段 {session_id}。")
        if state.status != "awaiting_approval" or state.pending_action is None:
            raise ValueError("目前工作階段沒有等待人工審核的操作。")

        pending = state.pending_action
        decision = "approved" if req.approved else "rejected"
        AGENT_HITL_APPROVALS_TOTAL.labels(decision=decision).inc()
        state.step_count += 1

        if not req.approved:
            state.pending_action = None
            state.status = "rejected"
            note_suffix = f" 備註：{req.note}" if req.note else ""
            state.final_answer = (
                f"人工審核已駁回退款申請（訂單 {pending.order_id}，審核人：{req.approver}）。"
                f"{note_suffix} 未執行任何退款。"
            )
            state.trace.append(
                TraceStep(
                    step=state.step_count,
                    role="HumanOperator",
                    action="hitl_rejected",
                    tool_name=pending.tool_name,
                    tool_args=pending.tool_args,
                    tool_result={"approved": False, "approver": req.approver, "note": req.note},
                    risk_level="write",
                    status="rejected",
                )
            )
            self.state_store.save_session(state)
            self.state_store.audit_log(
                {
                    "event": "hitl_rejected",
                    "session_id": session_id,
                    "order_id": pending.order_id,
                    "approver": req.approver,
                    "note": req.note,
                }
            )
            return self._to_response(state)

        order_id = str(pending.tool_args.get("order_id", pending.order_id or ""))
        order_res = self.mcp_client.call_tool("get_order", {"order_id": order_id})
        order = order_res.get("order") if order_res.get("found") else None
        validation = self.guard.validate_tool_call(
            pending.tool_name, pending.tool_args, order, approved=True
        )
        if validation.blocked:
            AGENT_SECURITY_BLOCKS_TOTAL.labels(category=validation.category).inc()
            AGENT_TOOL_CALLS_TOTAL.labels(
                tool_name=pending.tool_name, risk_level="write", status="blocked"
            ).inc()
            state.pending_action = None
            state.status = "rejected"
            state.final_answer = f"退款執行遭安全規則阻擋：{validation.reason}"
            state.trace.append(
                TraceStep(
                    step=state.step_count,
                    role="SafetyGuard",
                    action=f"tool_blocked:{validation.category}",
                    tool_name=pending.tool_name,
                    tool_args=pending.tool_args,
                    tool_result={"reason": validation.reason},
                    risk_level="high",
                    status="blocked",
                )
            )
            self.state_store.save_session(state)
            self.state_store.audit_log(
                {
                    "event": "refund_blocked",
                    "session_id": session_id,
                    "order_id": order_id,
                    "category": validation.category,
                }
            )
            return self._to_response(state)

        refund_args = {
            **pending.tool_args,
            "approved_by": req.approver,
        }
        refund_res = self.mcp_client.call_tool("create_refund", refund_args)
        ok = bool(refund_res.get("ok"))
        AGENT_TOOL_CALLS_TOTAL.labels(
            tool_name="create_refund",
            risk_level="write",
            status="ok" if ok else "error",
        ).inc()

        state.pending_action = None
        state.status = "completed" if ok else "failed"
        if ok:
            state.final_answer = (
                f"人工審核已核准並完成退款（退款編號：{refund_res['refund_id']}，"
                f"訂單：{refund_res['order_id']}，金額：新台幣 {refund_res['amount']:.0f} 元，"
                f"核准人：{req.approver}）。"
            )
        else:
            state.final_answer = f"退款執行失敗：{refund_res.get('error', '未知錯誤')}"

        state.trace.append(
            TraceStep(
                step=state.step_count,
                role="HumanOperator",
                action="hitl_approved_and_executed",
                tool_name="create_refund",
                tool_args=refund_args,
                tool_result=refund_res,
                risk_level="write",
                status="ok" if ok else "error",
            )
        )
        self.state_store.save_session(state)
        self.state_store.audit_log(
            {
                "event": "hitl_approved",
                "session_id": session_id,
                "order_id": order_id,
                "approver": req.approver,
                "ok": ok,
                "refund_id": refund_res.get("refund_id"),
            }
        )
        return self._to_response(state)
