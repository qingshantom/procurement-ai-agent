"""Minimal read-only MCP Server exposing the 3 procurement business tools (W53 Day 3).

Design constraints:
- Strictly <200 LOC thin protocol adapter over ``ProcurementToolkit`` (zero duplicated rules).
- Supports both ``LEDGER_BACKEND=json`` and ``LEDGER_BACKEND=http`` via ``build_ledger_client()``.
- Preserves the exact 3-category structured ``ToolResult`` contract (validation_error /
  business_rule_violation / downstream_unavailable) and secret redaction.
"""

from __future__ import annotations

import uuid
from typing import Any

from mcp.server.mcpserver import MCPServer

from procurement_agent.http_ledger_client import build_ledger_client
from procurement_agent.tools import ProcurementToolkit

MCP_SERVER_NAME = "procurement-agent-readonly"
MCP_SERVER_INSTRUCTIONS = (
    "星辰智造采购与供应链只读合规工具集（支持供应商状态核查、部门预算核验与 2026 版审批级次核算）。"
    "所有工具均为只读操作，严格返回结构化 ToolResult（含 3 类受控失败语义）。"
)


def _resolve_trace_id(trace_id: str | None) -> str:
    if trace_id and (cleaned := trace_id.strip()):
        return cleaned
    return "mcp-" + uuid.uuid4().hex[:12]


def create_mcp_server(toolkit: ProcurementToolkit | None = None) -> MCPServer:
    """Create a read-only MCP Server wrapping ``ProcurementToolkit``."""
    active_toolkit = toolkit or ProcurementToolkit(build_ledger_client())
    server = MCPServer(
        name=MCP_SERVER_NAME,
        instructions=MCP_SERVER_INSTRUCTIONS,
    )

    @server.tool(
        name="get_supplier_status",
        description=(
            "只读查询供应商台账状态、评级及准入红线（黑名单/暂停合作/C级观察期20万单笔上限与单一来源禁止）。"
        ),
    )
    def get_supplier_status(
        supplier_query: str,
        order_amount_wan: float | None = None,
        is_single_source: bool = False,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "supplier_query": supplier_query,
            "is_single_source": is_single_source,
        }
        if order_amount_wan is not None:
            args["order_amount_wan"] = order_amount_wan
        return active_toolkit.get_supplier_status(
            args, trace_id=_resolve_trace_id(trace_id)
        ).model_dump(mode="json")

    @server.tool(
        name="check_department_budget",
        description="只读核验指定部门年度剩余可用预算是否足以覆盖本次采购申请金额。",
    )
    def check_department_budget(
        department_query: str,
        requested_amount_wan: float,
        fiscal_year: int = 2026,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "department_query": department_query,
            "requested_amount_wan": requested_amount_wan,
            "fiscal_year": fiscal_year,
        }
        return active_toolkit.check_department_budget(
            args, trace_id=_resolve_trace_id(trace_id)
        ).model_dump(mode="json")

    @server.tool(
        name="determine_approval_level",
        description=(
            "按 2026 版采购管理办法确定性核算单笔采购金额（万元）对应的采购方式与分级审批链。"
        ),
    )
    def determine_approval_level(
        amount_wan: float,
        is_single_source: bool = False,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "amount_wan": amount_wan,
            "is_single_source": is_single_source,
        }
        return active_toolkit.determine_approval_level(
            args, trace_id=_resolve_trace_id(trace_id)
        ).model_dump(mode="json")

    return server


def main() -> None:
    """Run the read-only procurement MCP Server over stdio transport."""
    ledger = build_ledger_client()
    try:
        server = create_mcp_server(ProcurementToolkit(ledger))
        server.run(transport="stdio")
    finally:
        close_fn = getattr(ledger, "close", None)
        if callable(close_fn):
            close_fn()


if __name__ == "__main__":
    main()
