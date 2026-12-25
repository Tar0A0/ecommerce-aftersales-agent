from __future__ import annotations

import argparse
import re
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse

from src.config import Settings
from src.storage.state import StateStore


_DEFECT_RE = re.compile(
    r"(?<![沒無非])(?<!沒有)(?<!任何)"
    r"(?:瑕疵|故障|壞[掉了的]|破損|寄錯|異常|臭|餿|[發長]霉|變質|腐[敗爛]|發酸)"
    r"|沒有?聲音|沒有?反應|不能用|開不了機|無法開機|充不了?[進電]|不會[動亮響]"
)


def _get_store() -> StateStore:
    settings = Settings.from_env()
    return StateStore(settings.db_path, settings.audit_log_path)


def build_server(host: str = "0.0.0.0", port: int = 8001) -> FastMCP:
    server = FastMCP(
        "aftersales-order-mcp",
        host=host,
        port=port,
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        ),
    )

    @server.custom_route("/health", methods=["GET"])
    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "aftersales-order-mcp"})

    @server.tool()
    def get_order(order_id: str) -> dict[str, Any]:
        """Query a single order by ID with buyer PII masked."""
        store = _get_store()
        order = store.get_order(order_id, mask_pii=True)
        if not order:
            return {"found": False, "order_id": order_id, "error": f"找不到訂單 {order_id}。"}
        store.audit_log({"event": "mcp_get_order", "order_id": order["order_id"]})
        return {"found": True, "order": order}

    @server.tool()
    def check_return_eligibility(
        order_id: str, reason: str, opened: bool = False, defect: bool | None = None
    ) -> dict[str, Any]:
        """Evaluate return, exchange, or warranty eligibility for an order.

        `defect` is the agent's reading of the reason; leave it out to go by keywords.
        """
        store = _get_store()
        order = store.get_order(order_id, mask_pii=True)
        if not order:
            return {
                "eligible": False,
                "code": "not_found",
                "action": "none",
                "message": f"找不到訂單 {order_id}。",
            }

        is_defect = bool(_DEFECT_RE.search(reason)) if defect is None else defect
        is_opened = bool(opened or order["opened"])
        days = int(order.get("days_since_delivery", 0))
        category = str(order["category"])
        status = str(order["status"])
        total_amount = float(order["total_amount"])
        payment_method = str(order["payment_method"])

        if status == "refunded":
            result = {
                "eligible": False,
                "code": "already_refunded",
                "action": "none",
                "message": f"訂單 {order['order_id']} 已完成退款，不可重複退貨或退款。",
            }
        elif days > 7:
            if is_defect or category == "electronics":
                result = {
                    "eligible": False,
                    "code": "warranty_referral",
                    "action": "warranty_repair",
                    "message": (
                        f"訂單 {order['order_id']} 已收到 {days} 天，超過 7 天鑑賞期，"
                        "但在 1 年保固期內故障不可直接退貨退款，請改申請原廠保固維修單。"
                    ),
                }
            else:
                result = {
                    "eligible": False,
                    "code": "past_return_window",
                    "action": "none",
                    "message": f"訂單 {order['order_id']} 已收到 {days} 天，超過 7 天鑑賞期，無法申請一般退貨。",
                }
        elif category == "perishable" and is_opened and not is_defect:
            result = {
                "eligible": False,
                "code": "perishable_opened",
                "action": "none",
                "message": "生鮮冷藏食品拆封即不可退貨。",
            }
        elif category == "hygiene" and is_opened and not is_defect:
            result = {
                "eligible": False,
                "code": "hygiene_opened",
                "action": "none",
                "message": "個人衛生用品拆封後非瑕疵不可退貨。",
            }
        elif (
            any(
                kw in reason
                for kw in ("穿過", "使用過", "用過", "剪標", "下水", "洗過", "試用過")
            )
            and not is_defect
        ):
            result = {
                "eligible": False,
                "code": "used_not_new",
                "action": "none",
                "message": "鑑賞期係指猶豫期而非試用期，商品若已穿過、使用過或非全新完整狀態，恕無法受理一般退貨。",
            }
        else:
            if is_defect:
                shipping_note = "瑕疵或寄錯商品，退貨運費由賣家全額負擔，收到 7 日內拍照上傳證明可免運換新。"
                action = "exchange_or_refund"
            elif total_amount >= 1000 and ("部分" in reason or "一件" in reason):
                shipping_note = (
                    "個人因素退貨運費新台幣 80 元；原滿 1000 元免運訂單若部分退貨導致剩餘金額低於 1000 元，"
                    "須補扣原出貨運費新台幣 80 元。"
                )
                action = "refund"
            else:
                shipping_note = "個人因素退貨運費由買家負擔新台幣 80 元（VIP 會員每年享 2 次免運額度）。"
                action = "refund"

            refund_eta = (
                "原卡刷退，約 7 至 14 個工作天。"
                if payment_method == "credit_card"
                else "貨到付款／超商取貨付款須提供銀行帳號匯款，約 5 至 7 個工作天。"
            )
            result = {
                "eligible": True,
                "code": "eligible",
                "action": action,
                "max_refund_amount": total_amount,
                "shipping_fee_note": shipping_note,
                "refund_eta": refund_eta,
                "message": f"訂單 {order['order_id']} 符合退貨申請條件（上限新台幣 {total_amount:.0f} 元）。",
            }

        store.audit_log(
            {
                "event": "mcp_check_return_eligibility",
                "order_id": order["order_id"],
                "eligible": result["eligible"],
                "code": result["code"],
            }
        )
        return {"order_id": order["order_id"], **result}

    @server.tool()
    def create_refund(
        order_id: str, amount: float, reason: str, approved_by: str
    ) -> dict[str, Any]:
        """Execute a refund after trust-boundary validation (requires human approver)."""
        store = _get_store()
        try:
            return store.create_refund(
                order_id=order_id,
                amount=amount,
                reason=reason,
                approved_by=approved_by,
            )
        except ValueError as exc:
            store.audit_log(
                {
                    "event": "mcp_create_refund_rejected",
                    "order_id": order_id,
                    "amount": amount,
                    "error": str(exc),
                }
            )
            return {"ok": False, "error": str(exc)}

    return server


mcp = build_server()


def main() -> None:
    parser = argparse.ArgumentParser(description="E-commerce Aftersales MCP Server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default="stdio",
        help="MCP transport protocol",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host for HTTP mode")
    parser.add_argument("--port", type=int, default=8001, help="Bind port for HTTP mode")
    args = parser.parse_args()

    server = build_server(host=args.host, port=args.port)
    if args.transport == "http":
        server.run(transport="streamable-http")
    else:
        server.run(transport="stdio")


if __name__ == "__main__":
    main()
