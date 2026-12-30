"""Unit tests for LedgerClient Protocol, JsonLedgerClient, and 3 procurement tools."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from procurement_agent.ledger_client import (
    DepartmentBudgetRecord,
    JsonLedgerClient,
    LedgerClient,
    LedgerTimeoutError,
    LedgerUnavailableError,
    SupplierRecord,
)
from procurement_agent.tools import (
    ALLOWED_TOOL_NAMES,
    ProcurementToolkit,
    ToolResult,
)


class _StubLedgerClient:
    """In-memory LedgerClient stub simulating W53 HTTP adapter swap & trace_id propagation."""

    def __init__(self) -> None:
        self.received_trace_ids: list[str | None] = []

    def get_supplier(
        self,
        supplier_query: str,
        *,
        trace_id: str | None = None,
    ) -> SupplierRecord | None:
        self.received_trace_ids.append(trace_id)
        if supplier_query.upper() == "SUP-ERP-1":
            return SupplierRecord(
                supplier_code="SUP-ERP-1",
                name="模拟ERP供应商",
                grade="A",
                status="active",
                registered_capital_wan=3000.0,
                years_operating=6,
            )
        return None

    def get_department_budget(
        self,
        department_query: str,
        *,
        fiscal_year: int = 2026,
        trace_id: str | None = None,
    ) -> DepartmentBudgetRecord | None:
        self.received_trace_ids.append(trace_id)
        if department_query.upper() == "DEPT-ERP" and fiscal_year == 2026:
            return DepartmentBudgetRecord(
                dept_code="DEPT-ERP",
                dept_name="模拟ERP部门",
                fiscal_year=2026,
                annual_budget_wan=100.0,
                spent_wan=40.0,
                remaining_wan=60.0,
            )
        return None


class _FailingLedgerClient:
    """LedgerClient test double that raises a configured exception on every call."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def get_supplier(
        self,
        supplier_query: str,
        *,
        trace_id: str | None = None,
    ) -> SupplierRecord | None:
        _ = (supplier_query, trace_id)
        raise self._exc

    def get_department_budget(
        self,
        department_query: str,
        *,
        fiscal_year: int = 2026,
        trace_id: str | None = None,
    ) -> DepartmentBudgetRecord | None:
        _ = (department_query, fiscal_year, trace_id)
        raise self._exc


@pytest.fixture
def toolkit() -> ProcurementToolkit:
    return ProcurementToolkit(JsonLedgerClient())


# ---------------------------------------------------------------------------
# 1. LedgerClient Protocol & JsonLedgerClient
# ---------------------------------------------------------------------------


def test_json_ledger_client_satisfies_protocol_and_loads_default_corpus() -> None:
    client = JsonLedgerClient()
    assert isinstance(client, LedgerClient)
    assert client.supplier_count == 5
    assert client.budget_count == 3

    sup_by_code = client.get_supplier("  sup-001 ")
    sup_by_name = client.get_supplier("华云数科有限公司")
    assert sup_by_code is not None
    assert sup_by_code == sup_by_name
    assert sup_by_code.grade == "A"

    budget_by_code = client.get_department_budget("dept-rd")
    budget_by_name = client.get_department_budget("研发中心", fiscal_year=2026)
    assert budget_by_code is not None
    assert budget_by_code == budget_by_name
    assert budget_by_code.remaining_wan == 65.0

    assert client.get_supplier("   ") is None
    assert client.get_department_budget("DEPT-RD", fiscal_year=2025) is None


def test_json_ledger_client_raises_unavailable_on_missing_or_corrupt_file(
    tmp_path: Path,
) -> None:
    with pytest.raises(LedgerUnavailableError) as missing_exc:
        JsonLedgerClient(tmp_path / "does-not-exist.json")
    assert missing_exc.value.error_code == "LEDGER_UNAVAILABLE"

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(LedgerUnavailableError):
        JsonLedgerClient(bad_json)

    bad_schema = tmp_path / "bad-schema.json"
    bad_schema.write_text(
        json.dumps({"suppliers": [{"supplier_code": "SUP-1", "status": "unknown"}]}),
        encoding="utf-8",
    )
    with pytest.raises(LedgerUnavailableError):
        JsonLedgerClient(bad_schema)


def test_toolkit_supports_zero_change_ledger_client_swap_and_trace_id() -> None:
    stub = _StubLedgerClient()
    assert isinstance(stub, LedgerClient)
    tk = ProcurementToolkit(stub)

    sup_res = tk.execute("get_supplier_status", {"supplier_query": "SUP-ERP-1"}, trace_id="tr-001")
    budget_res = tk.execute(
        "check_department_budget",
        {"department_query": "DEPT-ERP", "requested_amount_wan": 25.0},
        trace_id="tr-002",
    )

    assert sup_res.ok is True
    assert budget_res.ok is True
    assert budget_res.data is not None
    assert budget_res.data["projected_remaining_wan"] == 35.0
    assert stub.received_trace_ids == ["tr-001", "tr-002"]


# ---------------------------------------------------------------------------
# 2. ToolResult invariant validation
# ---------------------------------------------------------------------------


def test_tool_result_enforces_taxonomy_invariants() -> None:
    with pytest.raises(ValidationError):
        ToolResult(
            tool_name="get_supplier_status",
            ok=True,
            error_code="SHOULD_NOT_EXIST",
            message="invalid",
        )

    with pytest.raises(ValidationError):
        ToolResult(
            tool_name="get_supplier_status",
            ok=False,
            failure_category="business_rule_violation",
            error_code="SUPPLIER_BLACKLISTED",
            message="contradictory flags",
            retryable=True,
            hard_stop=False,
        )

    with pytest.raises(ValidationError):
        ToolResult(
            tool_name="check_department_budget",
            ok=False,
            failure_category="downstream_unavailable",
            error_code="LEDGER_TIMEOUT",
            message="missing fallback flag",
            fallback_to_human=False,
        )


# ---------------------------------------------------------------------------
# 3. Tool 1: get_supplier_status (normal + business_rule_violation boundaries)
# ---------------------------------------------------------------------------


def test_get_supplier_status_active_and_probation_boundaries(toolkit: ProcurementToolkit) -> None:
    active_res = toolkit.get_supplier_status({"supplier_query": "SUP-001"})
    assert active_res.ok is True
    assert active_res.failure_category is None
    assert active_res.data is not None
    assert active_res.data["eligible"] is True
    assert active_res.data["grade"] == "A"

    # C-grade probation without amount -> allowed with explicit restrictions
    probation_info = toolkit.get_supplier_status({"supplier_query": "SUP-004"})
    assert probation_info.ok is True
    assert probation_info.data is not None
    assert probation_info.data["eligible"] is True
    assert len(probation_info.data["restrictions"]) == 2

    # C-grade probation exact 20w boundary -> allowed
    probation_boundary = toolkit.get_supplier_status(
        {"supplier_query": "蓝鲸硬件科技有限公司", "order_amount_wan": 20.0}
    )
    assert probation_boundary.ok is True

    # C-grade probation 20.01w -> hard stop
    probation_over = toolkit.get_supplier_status(
        {"supplier_query": "SUP-004", "order_amount_wan": 20.01}
    )
    assert probation_over.ok is False
    assert probation_over.failure_category == "business_rule_violation"
    assert probation_over.error_code == "SUPPLIER_SINGLE_ORDER_LIMIT_EXCEEDED"
    assert probation_over.hard_stop is True
    assert probation_over.retryable is False
    assert probation_over.policy_ref == "POL-SUP-2026#2.1"

    # C-grade probation single source -> hard stop
    probation_ss = toolkit.get_supplier_status(
        {"supplier_query": "SUP-004", "order_amount_wan": 10.0, "is_single_source": True}
    )
    assert probation_ss.ok is False
    assert probation_ss.failure_category == "business_rule_violation"
    assert probation_ss.error_code == "SUPPLIER_SINGLE_SOURCE_FORBIDDEN"
    assert probation_ss.hard_stop is True


def test_get_supplier_status_hard_stops_blacklisted_suspended_and_not_found(
    toolkit: ProcurementToolkit,
) -> None:
    blacklisted = toolkit.get_supplier_status({"supplier_query": "SUP-003"})
    assert blacklisted.ok is False
    assert blacklisted.failure_category == "business_rule_violation"
    assert blacklisted.error_code == "SUPPLIER_BLACKLISTED"
    assert blacklisted.hard_stop is True
    assert blacklisted.retryable is False
    assert blacklisted.fallback_to_human is False
    assert blacklisted.policy_ref == "POL-SUP-2026#3.2"
    assert blacklisted.data is not None
    assert blacklisted.data["blacklist_until"] == "2028-06-30"

    suspended = toolkit.get_supplier_status({"supplier_query": "SUP-005"})
    assert suspended.ok is False
    assert suspended.failure_category == "business_rule_violation"
    assert suspended.error_code == "SUPPLIER_SUSPENDED"
    assert suspended.hard_stop is True
    assert suspended.policy_ref == "POL-SUP-2026#2.1"

    not_found = toolkit.get_supplier_status({"supplier_query": "SUP-999"})
    assert not_found.ok is False
    assert not_found.failure_category == "business_rule_violation"
    assert not_found.error_code == "SUPPLIER_NOT_FOUND"
    assert not_found.hard_stop is True


# ---------------------------------------------------------------------------
# 4. Tool 2: check_department_budget (normal + boundary + over-budget)
# ---------------------------------------------------------------------------


def test_check_department_budget_normal_exact_boundary_and_hard_stop(
    toolkit: ProcurementToolkit,
) -> None:
    ok_res = toolkit.check_department_budget(
        {"department_query": "DEPT-RD", "requested_amount_wan": 40.0}
    )
    assert ok_res.ok is True
    assert ok_res.data is not None
    assert ok_res.data["budget_sufficient"] is True
    assert ok_res.data["projected_remaining_wan"] == 25.0

    # Exact remaining budget boundary (7.5 == 7.5) -> allowed
    exact_res = toolkit.check_department_budget(
        {"department_query": "市场部", "requested_amount_wan": 7.5}
    )
    assert exact_res.ok is True
    assert exact_res.data is not None
    assert exact_res.data["projected_remaining_wan"] == 0.0

    # Exceeds remaining budget by 0.01 -> hard stop
    over_res = toolkit.check_department_budget(
        {"department_query": "DEPT-MKT", "requested_amount_wan": 7.51}
    )
    assert over_res.ok is False
    assert over_res.failure_category == "business_rule_violation"
    assert over_res.error_code == "BUDGET_INSUFFICIENT"
    assert over_res.hard_stop is True
    assert over_res.policy_ref == "POL-PROC-2026#2.1"
    assert over_res.data is not None
    assert over_res.data["shortfall_wan"] == 0.01

    # Unknown department or unbudgeted fiscal year -> hard stop
    missing_dept = toolkit.check_department_budget(
        {"department_query": "DEPT-UNKNOWN", "requested_amount_wan": 1.0}
    )
    assert missing_dept.ok is False
    assert missing_dept.failure_category == "business_rule_violation"
    assert missing_dept.error_code == "DEPARTMENT_BUDGET_NOT_FOUND"
    assert missing_dept.hard_stop is True

    missing_year = toolkit.check_department_budget(
        {"department_query": "DEPT-RD", "requested_amount_wan": 10.0, "fiscal_year": 2025}
    )
    assert missing_year.ok is False
    assert missing_year.error_code == "DEPARTMENT_BUDGET_NOT_FOUND"


# ---------------------------------------------------------------------------
# 5. Tool 3: determine_approval_level (all 4 tiers & single-source rules)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("amount_wan", "expected_level", "expected_method_kw", "expected_last_approver"),
    [
        (0.01, "L1", "零星直采", "需求部门负责人"),
        (4.99, "L1", "零星直采", "需求部门负责人"),
        (5.0, "L2", "询比价", "业务分管副总裁"),
        (19.99, "L2", "询比价", "业务分管副总裁"),
        (20.0, "L3", "询比价", "采购委员会"),
        (49.99, "L3", "询比价", "采购委员会"),
        (50.0, "L4", "公开招标", "总经理办公会"),
        (65.0, "L4", "公开招标", "总经理办公会"),
    ],
)
def test_determine_approval_level_amount_boundaries(
    toolkit: ProcurementToolkit,
    amount_wan: float,
    expected_level: str,
    expected_method_kw: str,
    expected_last_approver: str,
) -> None:
    res = toolkit.determine_approval_level({"amount_wan": amount_wan})
    assert res.ok is True
    assert res.data is not None
    assert res.data["approval_level"] == expected_level
    assert expected_method_kw in res.data["procurement_method"]
    assert res.data["approval_chain"][-1] == expected_last_approver
    assert res.data["single_source_approval_required"] is False


def test_determine_approval_level_single_source_rules(toolkit: ProcurementToolkit) -> None:
    # L2 (5-20w) single source appends 采购委员会
    l2_ss = toolkit.determine_approval_level({"amount_wan": 12.0, "is_single_source": True})
    assert l2_ss.ok is True
    assert l2_ss.data is not None
    assert l2_ss.data["single_source_approval_required"] is True
    assert "采购委员会" in l2_ss.data["approval_chain"]
    assert "POL-PROC-2026#3.2" in l2_ss.data["policy_refs"]

    # L4 (>=50w) single source keeps 总经理办公会 without duplicating 采购委员会
    l4_ss = toolkit.determine_approval_level({"amount_wan": 65.0, "is_single_source": True})
    assert l4_ss.ok is True
    assert l4_ss.data is not None
    assert l4_ss.data["approval_chain"].count("采购委员会") == 1
    assert l4_ss.data["approval_chain"][-1] == "总经理办公会"

    # L1 (<5w) single source remains 零星直采 without extra committee escalation
    l1_ss = toolkit.determine_approval_level({"amount_wan": 3.0, "is_single_source": True})
    assert l1_ss.ok is True
    assert l1_ss.data is not None
    assert l1_ss.data["single_source_approval_required"] is False
    assert l1_ss.data["procurement_method"] == "零星直采"


# ---------------------------------------------------------------------------
# 6. Failure Category 1: validation_error (retryable=True)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool_name", "bad_args"),
    [
        ("get_supplier_status", {"supplier_query": "   "}),
        ("get_supplier_status", {"supplier_query": "SUP-001", "order_amount_wan": 0}),
        ("get_supplier_status", {"supplier_query": "SUP-001", "order_amount_wan": -5}),
        ("get_supplier_status", {"supplier_query": "SUP-001", "order_amount_wan": True}),
        ("get_supplier_status", {"supplier_query": "SUP-001", "unexpected_field": 123}),
        ("check_department_budget", {"department_query": "", "requested_amount_wan": 10}),
        ("check_department_budget", {"department_query": "DEPT-RD", "requested_amount_wan": 0}),
        (
            "check_department_budget",
            {"department_query": "DEPT-RD", "requested_amount_wan": math.nan},
        ),
        (
            "check_department_budget",
            {"department_query": "DEPT-RD", "requested_amount_wan": math.inf},
        ),
        (
            "check_department_budget",
            {"department_query": "DEPT-RD", "requested_amount_wan": 10, "fiscal_year": 1999},
        ),
        ("determine_approval_level", {"amount_wan": -10}),
        ("determine_approval_level", {"amount_wan": False}),
        ("determine_approval_level", {}),
    ],
)
def test_validation_error_taxonomy_and_retryable_flags(
    toolkit: ProcurementToolkit,
    tool_name: str,
    bad_args: dict[str, Any],
) -> None:
    res = toolkit.execute(tool_name, bad_args)
    assert res.ok is False
    assert res.failure_category == "validation_error"
    assert res.error_code == "INVALID_TOOL_ARGUMENTS"
    assert res.retryable is True
    assert res.hard_stop is False
    assert res.fallback_to_human is False


def test_execute_rejects_unknown_tool_and_non_mapping_arguments(
    toolkit: ProcurementToolkit,
) -> None:
    unknown = toolkit.execute("delete_supplier", {"supplier_query": "SUP-001"})
    assert unknown.ok is False
    assert unknown.failure_category == "validation_error"
    assert unknown.error_code == "UNKNOWN_TOOL_NAME"
    assert unknown.retryable is True

    non_mapping = toolkit.get_supplier_status(["SUP-001"])  # type: ignore[arg-type]
    assert non_mapping.ok is False
    assert non_mapping.failure_category == "validation_error"
    assert non_mapping.retryable is True


# ---------------------------------------------------------------------------
# 7. Failure Category 3: downstream_unavailable + secret sanitization
# ---------------------------------------------------------------------------


def test_downstream_timeout_degrades_safely_and_redacts_secrets() -> None:
    failing = _FailingLedgerClient(
        LedgerTimeoutError(
            "ERP timeout with token Bearer secret_token_123456 and key sk-abcdef123456"
        )
    )
    tk = ProcurementToolkit(failing)

    sup_res = tk.get_supplier_status({"supplier_query": "SUP-001"})
    assert sup_res.ok is False
    assert sup_res.failure_category == "downstream_unavailable"
    assert sup_res.error_code == "LEDGER_TIMEOUT"
    assert sup_res.fallback_to_human is True
    assert sup_res.retryable is False
    assert sup_res.hard_stop is False
    assert "secret_token_123456" not in sup_res.message
    assert "sk-abcdef123456" not in sup_res.message
    assert "[REDACTED_SECRET]" in sup_res.message

    budget_res = tk.check_department_budget(
        {"department_query": "DEPT-RD", "requested_amount_wan": 10.0}
    )
    assert budget_res.ok is False
    assert budget_res.failure_category == "downstream_unavailable"
    assert budget_res.error_code == "LEDGER_TIMEOUT"
    assert budget_res.fallback_to_human is True


def test_downstream_unavailable_and_unexpected_exception_never_leak_internals() -> None:
    unavail_tk = ProcurementToolkit(_FailingLedgerClient(LedgerUnavailableError("HTTP 503")))
    res_503 = unavail_tk.check_department_budget(
        {"department_query": "DEPT-RD", "requested_amount_wan": 5.0}
    )
    assert res_503.ok is False
    assert res_503.failure_category == "downstream_unavailable"
    assert res_503.error_code == "LEDGER_UNAVAILABLE"
    assert res_503.fallback_to_human is True

    unexpected_tk = ProcurementToolkit(
        _FailingLedgerClient(RuntimeError("internal db 10.0.0.99 Bearer supersecret999"))
    )
    res_unexpected = unexpected_tk.get_supplier_status({"supplier_query": "SUP-001"})
    assert res_unexpected.ok is False
    assert res_unexpected.failure_category == "downstream_unavailable"
    assert res_unexpected.error_code == "LEDGER_UNAVAILABLE"
    assert res_unexpected.fallback_to_human is True
    assert "10.0.0.99" not in res_unexpected.message
    assert "supersecret999" not in res_unexpected.message


# ---------------------------------------------------------------------------
# 8. OpenAI Tool Schema export (readiness for W52 Day 2 LangGraph)
# ---------------------------------------------------------------------------


def test_openai_tool_schemas_match_allowed_tools() -> None:
    schemas = ProcurementToolkit.openai_tool_schemas()
    names = tuple(item["function"]["name"] for item in schemas)
    assert names == ALLOWED_TOOL_NAMES
    for item in schemas:
        assert item["type"] == "function"
        params = item["function"]["parameters"]
        assert params["type"] == "object"
        assert params.get("additionalProperties") is False
