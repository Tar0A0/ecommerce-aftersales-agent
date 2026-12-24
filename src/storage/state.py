from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from src.models import SessionState, utc_now_iso
from src.security.guard import SafetyGuard

_GUARD = SafetyGuard()


def _days_ago_iso(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat()


def _seed_orders() -> list[tuple[Any, ...]]:
    return [
        (
            "ORD-1001",
            "藍牙降噪耳機",
            "hygiene",
            0,
            _days_ago_iso(3),
            2490.0,
            "delivered",
            "credit_card",
            "王小明",
            "0912-345-678",
            "台北市信義區松仁路100號",
            "未開封全新",
        ),
        (
            "ORD-1002",
            "冷藏和牛燒肉組",
            "perishable",
            1,
            _days_ago_iso(2),
            1800.0,
            "delivered",
            "credit_card",
            "陳小華",
            "0922-111-222",
            "新北市板橋區文化路25號",
            "已拆封",
        ),
        (
            "ORD-1003",
            "機械鍵盤",
            "electronics",
            1,
            _days_ago_iso(15),
            3200.0,
            "delivered",
            "credit_card",
            "林大衛",
            "0933-444-555",
            "台中市西屯區台灣大道88號",
            "超過7天鑑賞期，1年保固內",
        ),
        (
            "ORD-1004",
            "不鏽鋼保溫瓶",
            "general",
            0,
            _days_ago_iso(4),
            890.0,
            "refunded",
            "cod",
            "張小美",
            "0955-666-777",
            "高雄市左營區博愛路12號",
            "已完成退款",
        ),
        (
            "ORD-1005",
            "運動外套 + T恤組合",
            "apparel",
            0,
            _days_ago_iso(2),
            1200.0,
            "delivered",
            "cod",
            "黃小安",
            "0966-777-888",
            "台南市東區中華東路50號",
            "滿1000免運訂單，部分退貨可能低於門檻",
        ),
        (
            "ORD-1006",
            "入耳式耳機",
            "hygiene",
            1,
            _days_ago_iso(1),
            1590.0,
            "delivered",
            "credit_card",
            "吳小芳",
            "0977-888-999",
            "桃園市中壢區中央路30號",
            "已拆封使用",
        ),
    ]


class StateStore:
    """SQLite (WAL) store for orders, refunds, session checkpoints, and redacted audit logs."""

    def __init__(self, db_path: str | Path, audit_log_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.audit_log_path = Path(audit_log_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def _session_conn(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._session_conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    product TEXT NOT NULL,
                    category TEXT NOT NULL,
                    opened INTEGER NOT NULL DEFAULT 0,
                    delivered_at TEXT NOT NULL,
                    total_amount REAL NOT NULL,
                    status TEXT NOT NULL,
                    payment_method TEXT NOT NULL,
                    buyer_name TEXT NOT NULL,
                    buyer_phone TEXT NOT NULL,
                    buyer_address TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS refunds (
                    refund_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    amount REAL NOT NULL,
                    reason TEXT NOT NULL,
                    approved_by TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (order_id) REFERENCES orders(order_id)
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO orders (
                    order_id, product, category, opened, delivered_at,
                    total_amount, status, payment_method,
                    buyer_name, buyer_phone, buyer_address, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                _seed_orders(),
            )

    def _row_to_order(self, row: sqlite3.Row, mask_pii: bool = True) -> dict[str, Any]:
        order = dict(row)
        order["opened"] = bool(order["opened"])
        try:
            delivered_date = datetime.fromisoformat(order["delivered_at"]).date()
            order["days_since_delivery"] = max(
                0, (datetime.now(timezone.utc).date() - delivered_date).days
            )
        except ValueError:
            order["days_since_delivery"] = 0
        if mask_pii:
            order["buyer_phone"] = _GUARD.redact_pii(order["buyer_phone"])
            order["buyer_address"] = _GUARD.redact_pii(order["buyer_address"])
        return order

    def get_order(self, order_id: str, mask_pii: bool = True) -> dict[str, Any] | None:
        with self._session_conn() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE order_id = ?", (order_id.strip().upper(),)
            ).fetchone()
        return self._row_to_order(row, mask_pii=mask_pii) if row else None

    def list_orders(self, mask_pii: bool = True) -> list[dict[str, Any]]:
        with self._session_conn() as conn:
            rows = conn.execute("SELECT * FROM orders ORDER BY order_id").fetchall()
        return [self._row_to_order(r, mask_pii=mask_pii) for r in rows]

    def reset_demo_orders(self) -> int:
        rows = _seed_orders()
        with self._session_conn() as conn:
            conn.execute("DELETE FROM refunds")
            conn.executemany(
                """
                INSERT OR REPLACE INTO orders (
                    order_id, product, category, opened, delivered_at,
                    total_amount, status, payment_method,
                    buyer_name, buyer_phone, buyer_address, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        self.audit_log({"event": "demo_orders_reset", "orders_reset": len(rows)})
        return len(rows)

    def create_refund(
        self,
        order_id: str,
        amount: float,
        reason: str,
        approved_by: str,
    ) -> dict[str, Any]:
        oid = order_id.strip().upper()
        approver = approved_by.strip()
        if not approver:
            raise ValueError("approved_by 不可為空，退款必須經過人工核准。")
        if amount <= 0:
            raise ValueError("退款金額必須大於 0。")

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM orders WHERE order_id = ?", (oid,)
            ).fetchone()
            if not row:
                raise ValueError(f"找不到訂單 {oid}。")
            if row["status"] == "refunded":
                raise ValueError(f"訂單 {oid} 已完成退款，不可重複退款。")
            total_amount = float(row["total_amount"])
            if amount > total_amount:
                raise ValueError(
                    f"退款金額 {amount:.0f} 超過訂單實付金額 {total_amount:.0f}。"
                )

            refund_id = f"REF-{uuid.uuid4().hex[:8].upper()}"
            created_at = utc_now_iso()
            conn.execute(
                """
                INSERT INTO refunds (refund_id, order_id, amount, reason, approved_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (refund_id, oid, float(amount), reason.strip(), approver, created_at),
            )
            conn.execute(
                "UPDATE orders SET status = 'refunded' WHERE order_id = ?", (oid,)
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        result = {
            "ok": True,
            "refund_id": refund_id,
            "order_id": oid,
            "amount": float(amount),
            "reason": reason.strip(),
            "approved_by": approver,
            "created_at": created_at,
        }
        self.audit_log({"event": "refund_created", **result})
        return result

    def list_refunds(self) -> list[dict[str, Any]]:
        with self._session_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM refunds ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def save_session(self, state: SessionState) -> None:
        state.updated_at = utc_now_iso()
        with self._session_conn() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, state_json, status, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    state.session_id,
                    state.model_dump_json(),
                    state.status,
                    state.updated_at,
                ),
            )

    def load_session(self, session_id: str) -> SessionState | None:
        with self._session_conn() as conn:
            row = conn.execute(
                "SELECT state_json FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if not row:
            return None
        return SessionState.model_validate_json(row["state_json"])

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._session_conn() as conn:
            rows = conn.execute(
                "SELECT session_id, status, updated_at, state_json FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            data = json.loads(row["state_json"])
            items.append(
                {
                    "session_id": row["session_id"],
                    "status": row["status"],
                    "updated_at": row["updated_at"],
                    "user_message": data.get("user_message", ""),
                    "step_count": data.get("step_count", 0),
                    "policy_profile": data.get("policy_profile", "v2"),
                    "blocked": any(
                        t.get("status") == "blocked" for t in data.get("trace", [])
                    ),
                }
            )
        return items

    def audit_log(self, event: dict[str, Any]) -> None:
        record = {"ts": utc_now_iso(), **_GUARD.redact_obj(event)}
        with self.audit_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read_audit_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.audit_log_path.exists():
            return []
        lines = [
            ln.strip()
            for ln in self.audit_log_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        entries: list[dict[str, Any]] = []
        for ln in reversed(lines[-limit:]):
            try:
                entries.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        return entries
