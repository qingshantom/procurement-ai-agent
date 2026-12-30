"""Protocol-level unit tests for the minimal read-only MCP Server (W53 Day 3)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

from procurement_agent.http_ledger_client import HttpLedgerClient
from procurement_agent.ledger_client import (
    DepartmentBudgetRecord,
    JsonLedgerClient,
    LedgerTimeoutError,
    SupplierRecord,
)
from procurement_agent.mcp_server import create_mcp_server
from procurement_agent.tools import ALLOWED_TOOL_NAMES, ProcurementToolkit


def _extract_tool_payload(call_result: Any) -> dict[str, Any]:
    """Extract structured JSON dict from MCP v2 CallToolResult."""
    structured = getattr(call_result, "structuredContent", None)
    if isinstance(structured, dict):
        return structured
    for block in call_result.content:
        text = getattr(block, "text", None)
        if text:
            return json.loads(text)
    raise AssertionError(f"Unexpected MCP CallToolResult without JSON payload: {call_result}")


class _FailingTimeoutLedger:
    def get_supplier(
        self,
        supplier_query: str,
        *,
        trace_id: str | None = None,
    ) -> SupplierRecord | None:
        _ = (supplier_query, trace_id)
        raise LedgerTimeoutError("ERP timeout Bearer secret_mcp_tok_99999")

    def get_department_budget(
        self,
        department_query: str,
        *,
        fiscal_year: int = 2026,
        trace_id: str | None = None,
    ) -> DepartmentBudgetRecord | None:
        _ = (department_query, fiscal_year, trace_id)
        raise LedgerTimeoutError("ERP timeout sk-mcpsecret123456")


def test_mcp_server_discovers_exactly_three_readonly_tools() -> None:
    server = create_mcp_server(ProcurementToolkit(JsonLedgerClient()))
    tools = asyncio.run(server.list_tools())

    tool_names = tuple(tool.name for tool in tools)
    assert tool_names == ALLOWED_TOOL_NAMES
    for tool in tools:
        assert tool.description and tool.description.strip()
        assert tool.input_schema["type"] == "object"


def test_mcp_server_executes_normal_readonly_tools_successfully() -> None:
    server = create_mcp_server(ProcurementToolkit(JsonLedgerClient()))

    sup = _extract_tool_payload(
        asyncio.run(server.call_tool("get_supplier_status", {"supplier_query": "SUP-001"}))
    )
    assert sup["ok"] is True
    assert sup["data"]["supplier_code"] == "SUP-001"
    assert sup["data"]["grade"] == "A"

    budget = _extract_tool_payload(
        asyncio.run(
            server.call_tool(
                "check_department_budget",
                {"department_query": "DEPT-RD", "requested_amount_wan": 40.0},
            )
        )
    )
    assert budget["ok"] is True
    assert budget["data"]["projected_remaining_wan"] == 25.0

    approval = _extract_tool_payload(
        asyncio.run(
            server.call_tool(
                "determine_approval_level",
                {"amount_wan": 60.0, "is_single_source": True},
            )
        )
    )
    assert approval["ok"] is True
    assert approval["data"]["approval_level"] == "L4"
    assert "总经理办公会" in approval["data"]["approval_chain"]


def test_mcp_server_preserves_all_three_controlled_failure_categories() -> None:
    server = create_mcp_server(ProcurementToolkit(JsonLedgerClient()))

    # 1. validation_error -> retryable=True
    val_err = _extract_tool_payload(
        asyncio.run(server.call_tool("determine_approval_level", {"amount_wan": -10.0}))
    )
    assert val_err["ok"] is False
    assert val_err["failure_category"] == "validation_error"
    assert val_err["retryable"] is True

    # 2. business_rule_violation -> hard_stop=True
    blacklisted = _extract_tool_payload(
        asyncio.run(server.call_tool("get_supplier_status", {"supplier_query": "SUP-003"}))
    )
    assert blacklisted["ok"] is False
    assert blacklisted["failure_category"] == "business_rule_violation"
    assert blacklisted["error_code"] == "SUPPLIER_BLACKLISTED"
    assert blacklisted["hard_stop"] is True

    over_budget = _extract_tool_payload(
        asyncio.run(
            server.call_tool(
                "check_department_budget",
                {"department_query": "DEPT-MKT", "requested_amount_wan": 20.0},
            )
        )
    )
    assert over_budget["ok"] is False
    assert over_budget["failure_category"] == "business_rule_violation"
    assert over_budget["error_code"] == "BUDGET_INSUFFICIENT"
    assert over_budget["hard_stop"] is True

    # 3. downstream_unavailable -> fallback_to_human=True + secret redaction
    timeout_server = create_mcp_server(ProcurementToolkit(_FailingTimeoutLedger()))
    timeout_res = _extract_tool_payload(
        asyncio.run(timeout_server.call_tool("get_supplier_status", {"supplier_query": "SUP-001"}))
    )
    assert timeout_res["ok"] is False
    assert timeout_res["failure_category"] == "downstream_unavailable"
    assert timeout_res["error_code"] == "LEDGER_TIMEOUT"
    assert timeout_res["fallback_to_human"] is True
    assert "secret_mcp_tok_99999" not in timeout_res["message"]
    assert "[REDACTED_SECRET]" in timeout_res["message"]


def test_mcp_server_works_seamlessly_with_http_ledger_client_and_trace_id() -> None:
    seen_traces: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_traces.append(request.headers.get("X-Trace-Id"))
        return httpx.Response(
            200,
            json={
                "supplier_code": "SUP-002",
                "name": "启明软件系统有限公司",
                "grade": "B",
                "status": "active",
                "registered_capital_wan": 1200.0,
                "years_operating": 5,
                "blacklist_until": None,
                "blacklist_reason": None,
                "single_order_limit_wan": None,
                "categories": ["企业软件"],
            },
        )

    with HttpLedgerClient(
        base_url="http://mock-erp.local:8081",
        api_key="mcp-test-key",
        transport=httpx.MockTransport(handler),
    ) as http_client:
        server = create_mcp_server(ProcurementToolkit(http_client))
        res = _extract_tool_payload(
            asyncio.run(
                server.call_tool(
                    "get_supplier_status",
                    {"supplier_query": "SUP-002", "trace_id": "mcp-trace-001"},
                )
            )
        )

    assert res["ok"] is True
    assert res["data"]["supplier_code"] == "SUP-002"
    assert seen_traces == ["mcp-trace-001"]


def test_mcp_server_works_seamlessly_with_http_ledger_client_and_non_trace_id() -> None:
    seen_traces: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_traces.append(request.headers.get("X-Trace-Id"))
        return httpx.Response(
            200,
            json={
                "supplier_code": "SUP-002",
                "name": "启明软件系统有限公司",
                "grade": "B",
                "status": "active",
                "registered_capital_wan": 1200.0,
                "years_operating": 5,
                "blacklist_until": None,
                "blacklist_reason": None,
                "single_order_limit_wan": None,
                "categories": ["企业软件"],
            },
        )

    with HttpLedgerClient(
        base_url="http://mock-erp.local:8081",
        api_key="mcp-test-key",
        transport=httpx.MockTransport(handler),
    ) as http_client:
        server = create_mcp_server(ProcurementToolkit(http_client))
        res = _extract_tool_payload(
            asyncio.run(
                server.call_tool(
                    "get_supplier_status",
                    {"supplier_query": "SUP-002"},
                )
            )
        )

    assert res["ok"] is True
    assert res["data"]["supplier_code"] == "SUP-002"
    assert (
        len(seen_traces) == 1 and seen_traces[0] is not None and seen_traces[0].startswith("mcp-")
    )
