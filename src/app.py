from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.agent.orchestrator import Orchestrator
from src.config import Settings
from src.models import ApprovalRequest, ChatRequest, ChatResponse

settings = Settings.from_env()
orchestrator = Orchestrator(settings)
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

app = FastAPI(title="電商售後 AI Agent 服務", version="1.0.0")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "llm_mode": settings.llm_mode,
        "llm_model": settings.llm_model,
        "mcp_transport": settings.mcp_transport,
        "safety_guard_enabled": settings.safety_guard_enabled,
    }


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    return orchestrator.run(request)


@app.get("/api/sessions")
def list_sessions(limit: int = 20) -> list[dict[str, Any]]:
    return orchestrator.state_store.list_sessions(limit=limit)


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    state = orchestrator.state_store.load_session(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="找不到指定工作階段")
    return state.model_dump()


@app.post("/api/sessions/{session_id}/approve", response_model=ChatResponse)
def approve_session(session_id: str, req: ApprovalRequest) -> ChatResponse:
    try:
        return orchestrator.approve(session_id, req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/sessions/{session_id}/resume", response_model=ChatResponse)
def resume_session(session_id: str) -> ChatResponse:
    try:
        return orchestrator.resume(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/orders")
def list_orders() -> list[dict[str, Any]]:
    return orchestrator.state_store.list_orders(mask_pii=True)


@app.get("/api/audit")
def list_audit(limit: int = 50) -> list[dict[str, Any]]:
    return orchestrator.state_store.read_audit_logs(limit=limit)


@app.post("/api/demo/reset")
def reset_demo() -> dict[str, Any]:
    count = orchestrator.state_store.reset_demo_orders()
    return {"ok": True, "orders_reset": count}
