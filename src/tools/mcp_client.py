from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

from src.config import BASE_DIR


def _run_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _parse_tool_result(result: Any) -> dict[str, Any]:
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        return structured.get("result", structured) if list(structured.keys()) == ["result"] else structured

    content = getattr(result, "content", None) or []
    texts: list[str] = []
    for item in content:
        txt = getattr(item, "text", None)
        if txt:
            texts.append(txt)
    if not texts:
        return {"ok": not bool(getattr(result, "isError", False))}
    raw = "\n".join(texts).strip()
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"result": parsed}
    except json.JSONDecodeError:
        return {"text": raw, "is_error": bool(getattr(result, "isError", False))}


class MCPToolClient:
    """Real MCP SDK client speaking stdio or Streamable HTTP."""

    def __init__(
        self,
        transport: str = "stdio",
        mcp_url: str = "http://localhost:8001/mcp",
        db_path: str | Path | None = None,
        audit_log_path: str | Path | None = None,
    ) -> None:
        self.transport = transport.lower()
        self.mcp_url = mcp_url
        self.db_path = Path(db_path) if db_path else None
        self.audit_log_path = Path(audit_log_path) if audit_log_path else None

    def _stdio_params(self) -> StdioServerParameters:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["PYTHONPATH"] = str(BASE_DIR)
        if self.db_path:
            env["DB_PATH"] = str(self.db_path)
        if self.audit_log_path:
            env["AUDIT_LOG_PATH"] = str(self.audit_log_path)
        return StdioServerParameters(
            command=sys.executable,
            args=["-m", "src.mcp_server", "--transport", "stdio"],
            env=env,
            cwd=str(BASE_DIR),
        )

    async def alist_tools(self) -> list[str]:
        if self.transport == "http":
            async with streamable_http_client(self.mcp_url) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.list_tools()
                    return [t.name for t in res.tools]

        async with stdio_client(self._stdio_params()) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                res = await session.list_tools()
                return [t.name for t in res.tools]

    async def acall_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self.transport == "http":
            async with streamable_http_client(self.mcp_url) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.call_tool(name, args)
                    return _parse_tool_result(res)

        async with stdio_client(self._stdio_params()) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                res = await session.call_tool(name, args)
                return _parse_tool_result(res)

    def list_tools(self) -> list[str]:
        return _run_sync(self.alist_tools())

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return _run_sync(self.acall_tool(name, args))
