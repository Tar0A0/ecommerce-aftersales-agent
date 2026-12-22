from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    llm_mode: str = "mock"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = ""
    mcp_transport: str = "stdio"
    mcp_url: str = "http://localhost:8001/mcp"
    max_steps: int = 6
    db_path: Path = BASE_DIR / "data" / "app.db"
    audit_log_path: Path = BASE_DIR / "data" / "audit.jsonl"
    policies_dir: Path = BASE_DIR / "data" / "policies"
    skills_dir: Path = BASE_DIR / "skills"
    safety_guard_enabled: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            llm_mode=os.getenv("LLM_MODE", "mock").strip().lower(),
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "").strip(),
            mcp_transport=os.getenv("MCP_TRANSPORT", "stdio").strip().lower(),
            mcp_url=os.getenv("MCP_URL", "http://localhost:8001/mcp").strip(),
            max_steps=max(1, int(os.getenv("MAX_STEPS", "6"))),
            db_path=Path(os.getenv("DB_PATH", str(BASE_DIR / "data" / "app.db"))),
            audit_log_path=Path(os.getenv("AUDIT_LOG_PATH", str(BASE_DIR / "data" / "audit.jsonl"))),
            policies_dir=Path(os.getenv("POLICIES_DIR", str(BASE_DIR / "data" / "policies"))),
            skills_dir=Path(os.getenv("SKILLS_DIR", str(BASE_DIR / "skills"))),
            safety_guard_enabled=_env_bool("SAFETY_GUARD_ENABLED", True),
        )
