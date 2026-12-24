from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from src.agent.metrics import AGENT_STEP_DURATION_SECONDS
from src.models import SessionState, TraceStep
from src.storage.state import StateStore

StepHandler = Callable[[SessionState], dict[str, Any]]


def run_agent_loop(
    state: SessionState,
    state_store: StateStore,
    next_step_fn: Callable[[SessionState], tuple[str, str, str, StepHandler] | None],
    interrupt_after_step: int | None = None,
) -> SessionState:
    """Explicit bounded agent loop with per-step SQLite checkpointing."""
    state.status = "running"
    state_store.save_session(state)

    while state.step_count < state.max_steps:
        spec = next_step_fn(state)
        if spec is None:
            if state.status == "running":
                state.status = "awaiting_approval" if state.pending_action else "completed"
            state_store.save_session(state)
            return state

        role, action, risk_level, handler = spec
        state.running_action = action
        state_store.save_session(state)
        start = time.perf_counter()
        try:
            outcome = handler(state)
        except Exception:
            # Left as "running", the case would look in progress forever and /resume would refuse it.
            state.status = "failed"
            state_store.save_session(state)
            raise
        elapsed = time.perf_counter() - start
        state.running_action = None
        AGENT_STEP_DURATION_SECONDS.labels(role=role).observe(elapsed)

        state.step_count += 1
        step_record = TraceStep(
            step=state.step_count,
            role=role,
            action=action,
            tool_name=outcome.get("tool_name"),
            tool_args=outcome.get("tool_args"),
            tool_result=outcome.get("tool_result"),
            risk_level=outcome.get("risk_level", risk_level),
            status=outcome.get("status", "ok"),
            latency_ms=round(elapsed * 1000.0, 2),
        )
        state.trace.append(step_record)
        state_store.save_session(state)

        if outcome.get("stop"):
            return state

        if interrupt_after_step is not None and state.step_count >= interrupt_after_step:
            # Only interrupt if there is still remaining work to resume.
            if next_step_fn(state) is not None:
                state.status = "interrupted"
                state.final_answer = (
                    f"流程已依設定於第 {state.step_count} 步中斷並保存檢查點（session_id: {state.session_id}），"
                    "可點擊「續跑 / Resume」從下一階段繼續執行。"
                )
                state_store.save_session(state)
                return state

    # Hit max_steps while work remains.
    if next_step_fn(state) is not None:
        state.status = "failed"
        state.final_answer = (
            f"已達最大步數上限（步數上限 {state.max_steps}），任務已安全中止。"
            "請縮減單次查詢範圍或調高 max_steps 後重試。"
        )
    elif state.status == "running":
        state.status = "awaiting_approval" if state.pending_action else "completed"
    state_store.save_session(state)
    return state
