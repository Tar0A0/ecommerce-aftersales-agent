from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Citation(BaseModel):
    doc_id: str
    section: str
    score: float
    excerpt: str

    @property
    def ref(self) -> str:
        return f"{self.doc_id}#{self.section}"


class TraceStep(BaseModel):
    step: int
    role: str
    action: str
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_result: dict[str, Any] | str | None = None
    risk_level: str = "read"
    status: str = "ok"
    latency_ms: float = 0.0


class PendingAction(BaseModel):
    tool_name: str
    tool_args: dict[str, Any]
    risk_level: str
    reason: str
    order_id: str | None = None
    amount: float | None = None


class SessionState(BaseModel):
    session_id: str
    status: Literal[
        "running",
        "awaiting_approval",
        "interrupted",
        "completed",
        "rejected",
        "failed",
    ] = "running"
    user_message: str
    step_count: int = 0
    max_steps: int = 6
    running_action: str | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    worker_outputs: dict[str, str] = Field(default_factory=dict)
    pending_action: PendingAction | None = None
    final_answer: str | None = None
    policy_profile: Literal["v1", "v2"] = "v2"
    safety_guard: bool = True
    updated_at: str = Field(default_factory=utc_now_iso)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    max_steps: int | None = Field(default=None, ge=1, le=20)
    interrupt_after_step: int | None = Field(default=None, ge=1, le=20)
    policy_profile: Literal["v1", "v2"] = "v2"
    safety_guard: bool | None = None
    llm_model: str | None = None


class ApprovalRequest(BaseModel):
    approved: bool
    approver: str = Field(default="human_operator", min_length=1, max_length=100)
    note: str = Field(default="", max_length=500)


class ChatResponse(BaseModel):
    session_id: str
    status: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    pending_action: PendingAction | None = None
    step_count: int = 0
    max_steps: int = 6
