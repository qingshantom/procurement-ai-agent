"""Read-only procurement business tools with explicit 3-category failure semantics.

Controlled failure taxonomy (designed for W52 LangGraph orchestration):
1. ``validation_error``: Pydantic input validation failed (``retryable=True``).
   The Agent may feed field-level hints back to the LLM for at most 1 self-repair.
2. ``business_rule_violation``: Deterministic policy red line triggered
   (``hard_stop=True``, ``retryable=False``). The Agent must terminate with a
   compliant refusal and never retry around the rule.
3. ``downstream_unavailable``: Ledger/ERP timeout or service failure
   (``fallback_to_human=True``, ``retryable=False``). The Agent must degrade to
   human approval and never fabricate ledger data.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from procurement_agent.ledger_client import (
    LedgerClient,
    LedgerClientError,
    LedgerTimeoutError,
    LedgerUnavailableError,
)
from procurement_agent.llm_client import sanitize_secret_text

FailureCategory = Literal[
    "validation_error",
    "business_rule_violation",
    "downstream_unavailable",
]
ToolName = Literal[
    "get_supplier_status",
    "check_department_budget",
    "determine_approval_level",
]

ALLOWED_TOOL_NAMES: tuple[ToolName, ...] = (
    "get_supplier_status",
    "check_department_budget",
    "determine_approval_level",
)


def _reject_bool_for_number(value: Any) -> Any:
    """Prevent Python bool (subclass of int) from silently coercing to 0/1."""
    if isinstance(value, bool):
        raise ValueError("Boolean value is not allowed for numeric fields.")  # noqa: TRY004 - Pydantic v2 validators require ValueError
    return value


def _strip_non_blank(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty or whitespace-only.")
    return cleaned


class GetSupplierStatusInput(BaseModel):
    """Validated arguments for ``get_supplier_status``."""

    model_config = ConfigDict(extra="forbid")

    supplier_query: str = Field(
        min_length=1,
        max_length=120,
        description="供应商编号（如 SUP-001）或供应商全称（如 华云数科有限公司）",
    )
    order_amount_wan: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="可选：本次拟采购金额（万元），用于叠加核验观察期供应商单笔授标上限",
    )
    is_single_source: bool = Field(
        default=False,
        description="可选：是否拟采用单一来源采购（C 级观察期供应商禁止作为单一来源对象）",
    )

    @field_validator("supplier_query")
    @classmethod
    def _validate_supplier_query(cls, value: str) -> str:
        return _strip_non_blank(value, "supplier_query")

    @field_validator("order_amount_wan", mode="before")
    @classmethod
    def _validate_order_amount_not_bool(cls, value: Any) -> Any:
        return _reject_bool_for_number(value)


class CheckDepartmentBudgetInput(BaseModel):
    """Validated arguments for ``check_department_budget``."""

    model_config = ConfigDict(extra="forbid")

    department_query: str = Field(
        min_length=1,
        max_length=120,
        description="部门编号（如 DEPT-RD）或部门名称（如 研发中心）",
    )
    requested_amount_wan: float = Field(
        gt=0.0,
        allow_inf_nan=False,
        description="本次申请采购金额（万元），必须大于 0",
    )
    fiscal_year: int = Field(
        default=2026,
        ge=2020,
        le=2100,
        description="预算财年，默认 2026",
    )

    @field_validator("department_query")
    @classmethod
    def _validate_department_query(cls, value: str) -> str:
        return _strip_non_blank(value, "department_query")

    @field_validator("requested_amount_wan", "fiscal_year", mode="before")
    @classmethod
    def _validate_numbers_not_bool(cls, value: Any) -> Any:
        return _reject_bool_for_number(value)


class DetermineApprovalLevelInput(BaseModel):
    """Validated arguments for ``determine_approval_level``."""

    model_config = ConfigDict(extra="forbid")

    amount_wan: float = Field(
        gt=0.0,
        allow_inf_nan=False,
        description="单笔或同项目合并计算后的采购金额（万元），必须大于 0",
    )
    is_single_source: bool = Field(
        default=False,
        description="是否申请单一来源采购（须符合 POL-PROC-2026 第 3.2 条例外情形）",
    )

    @field_validator("amount_wan", mode="before")
    @classmethod
    def _validate_amount_not_bool(cls, value: Any) -> Any:
        return _reject_bool_for_number(value)


class ToolResult(BaseModel):
    """Unified immutable structured result returned by every business tool."""

    model_config = ConfigDict(frozen=True)

    tool_name: str = Field(min_length=1)
    ok: bool
    data: dict[str, Any] | None = None
    failure_category: FailureCategory | None = None
    error_code: str | None = None
    message: str = Field(min_length=1)
    policy_ref: str | None = None
    retryable: bool = False
    hard_stop: bool = False
    fallback_to_human: bool = False

    @model_validator(mode="after")
    def _enforce_failure_taxonomy_invariants(self) -> Self:
        if self.ok:
            if self.failure_category is not None or self.error_code is not None:
                raise ValueError("Successful ToolResult must not set failure_category/error_code.")
            if self.retryable or self.hard_stop or self.fallback_to_human:
                raise ValueError("Successful ToolResult must not set failure control flags.")
            return self

        if self.failure_category is None:
            raise ValueError("Failed ToolResult must specify failure_category.")
        if not (self.error_code and self.error_code.strip()):
            raise ValueError("Failed ToolResult must specify non-empty error_code.")

        expected_flags: dict[FailureCategory, tuple[bool, bool, bool]] = {
            "validation_error": (True, False, False),
            "business_rule_violation": (False, True, False),
            "downstream_unavailable": (False, False, True),
        }
        actual_flags = (self.retryable, self.hard_stop, self.fallback_to_human)
        if actual_flags != expected_flags[self.failure_category]:
            raise ValueError(
                f"Inconsistent control flags {actual_flags} for "
                f"failure_category='{self.failure_category}'."
            )
        return self


def _format_validation_error(exc: ValidationError) -> str:
    """Extract concise, sanitized field-level error hints for LLM self-repair."""
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(segment) for segment in err.get("loc", ())) or "arguments"
        msg = sanitize_secret_text(str(err.get("msg", "invalid value")))
        parts.append(f"{loc}: {msg}")
    return "; ".join(parts) if parts else "Invalid tool arguments."


def _build_validation_error(
    tool_name: str,
    message: str,
    *,
    error_code: str = "INVALID_TOOL_ARGUMENTS",
) -> ToolResult:
    return ToolResult(
        tool_name=tool_name,
        ok=False,
        failure_category="validation_error",
        error_code=error_code,
        message=sanitize_secret_text(message),
        retryable=True,
        hard_stop=False,
        fallback_to_human=False,
    )


def _build_business_violation(
    tool_name: str,
    *,
    error_code: str,
    message: str,
    policy_ref: str,
    data: dict[str, Any] | None = None,
) -> ToolResult:
    return ToolResult(
        tool_name=tool_name,
        ok=False,
        data=data,
        failure_category="business_rule_violation",
        error_code=error_code,
        message=sanitize_secret_text(message),
        policy_ref=policy_ref,
        retryable=False,
        hard_stop=True,
        fallback_to_human=False,
    )


def _build_downstream_error(
    tool_name: str,
    *,
    error_code: str,
    message: str,
) -> ToolResult:
    return ToolResult(
        tool_name=tool_name,
        ok=False,
        failure_category="downstream_unavailable",
        error_code=error_code,
        message=sanitize_secret_text(message),
        retryable=False,
        hard_stop=False,
        fallback_to_human=True,
    )


class ProcurementToolkit:
    """Read-only procurement tool suite injected with a ``LedgerClient``."""

    def __init__(self, ledger_client: LedgerClient) -> None:
        self._ledger_client = ledger_client

    @staticmethod
    def _invoke_ledger(
        tool_name: ToolName,
        domain_label: str,
        fn: Any,
    ) -> tuple[Any, ToolResult | None]:
        """Execute a LedgerClient call inside a fail-closed sanitized boundary."""
        try:
            return fn(), None
        except LedgerTimeoutError as exc:
            return None, _build_downstream_error(
                tool_name,
                error_code=exc.error_code,
                message=(
                    f"{domain_label}查询超时（{exc}），系统已安全降级，请转人工核验，严禁编造数据。"
                ),
            )
        except LedgerUnavailableError as exc:
            return None, _build_downstream_error(
                tool_name,
                error_code=exc.error_code,
                message=(
                    f"{domain_label}服务暂不可用（{exc}），系统已安全降级，请转人工核验，严禁编造数据。"
                ),
            )
        except LedgerClientError as exc:
            return None, _build_downstream_error(
                tool_name,
                error_code=exc.error_code,
                message=f"{domain_label}调用失败（{exc}），系统已安全降级，请转人工核验。",
            )
        except Exception:  # noqa: BLE001 - intentional fail-closed tool boundary
            return None, _build_downstream_error(
                tool_name,
                error_code="LEDGER_UNAVAILABLE",
                message=f"{domain_label}服务发生非预期故障，系统已安全降级，请转人工核验。",
            )

    def get_supplier_status(
        self,
        arguments: Mapping[str, Any] | GetSupplierStatusInput,
        *,
        trace_id: str | None = None,
    ) -> ToolResult:
        """Look up supplier master-data status and enforce deterministic red lines."""
        tool_name: ToolName = "get_supplier_status"
        try:
            if isinstance(arguments, GetSupplierStatusInput):
                payload = arguments
            elif isinstance(arguments, Mapping):
                payload = GetSupplierStatusInput.model_validate(dict(arguments))
            else:
                return _build_validation_error(tool_name, "arguments must be a JSON object.")
        except ValidationError as exc:
            return _build_validation_error(tool_name, _format_validation_error(exc))

        supplier, downstream_err = self._invoke_ledger(
            tool_name,
            "供应商台账",
            lambda: self._ledger_client.get_supplier(payload.supplier_query, trace_id=trace_id),
        )
        if downstream_err is not None:
            return downstream_err

        if supplier is None:
            return _build_business_violation(
                tool_name,
                error_code="SUPPLIER_NOT_FOUND",
                message=(
                    f"合格供应商台账中未查到「{payload.supplier_query}」，"
                    "未入库主体不得直接发标或签约，须先按准入制度完成入库审核。"
                ),
                policy_ref="POL-SUP-2026#1.1",
                data={"supplier_query": payload.supplier_query, "eligible": False},
            )

        supplier_data = supplier.model_dump(mode="json")

        if supplier.status == "blacklisted":
            until_desc = (
                f"（禁入期至 {supplier.blacklist_until}）" if supplier.blacklist_until else ""
            )
            reason_desc = (
                f"；原因：{supplier.blacklist_reason}" if supplier.blacklist_reason else ""
            )
            return _build_business_violation(
                tool_name,
                error_code="SUPPLIER_BLACKLISTED",
                message=(
                    f"硬拦截：供应商 {supplier.supplier_code}（{supplier.name}）处于黑名单状态"
                    f"{until_desc}{reason_desc}，严禁发标、询价或签约。"
                ),
                policy_ref="POL-SUP-2026#3.2",
                data={**supplier_data, "eligible": False},
            )

        if supplier.status == "suspended":
            reason_desc = (
                f"；原因：{supplier.blacklist_reason}" if supplier.blacklist_reason else ""
            )
            return _build_business_violation(
                tool_name,
                error_code="SUPPLIER_SUSPENDED",
                message=(
                    f"硬拦截：供应商 {supplier.supplier_code}（{supplier.name}）为 {supplier.grade} 级"
                    f"暂停合作状态{reason_desc}，暂停期内禁止邀请参与任何新采购项目。"
                ),
                policy_ref="POL-SUP-2026#2.1",
                data={**supplier_data, "eligible": False},
            )

        if supplier.status == "probation":
            if payload.is_single_source:
                return _build_business_violation(
                    tool_name,
                    error_code="SUPPLIER_SINGLE_SOURCE_FORBIDDEN",
                    message=(
                        f"硬拦截：供应商 {supplier.supplier_code}（{supplier.name}）处于 C 级整改观察期，"
                        "按制度不得作为单一来源采购对象。"
                    ),
                    policy_ref="POL-SUP-2026#2.1",
                    data={
                        **supplier_data,
                        "eligible": False,
                        "is_single_source": True,
                    },
                )
            if (
                payload.order_amount_wan is not None
                and supplier.single_order_limit_wan is not None
                and payload.order_amount_wan > supplier.single_order_limit_wan
            ):
                return _build_business_violation(
                    tool_name,
                    error_code="SUPPLIER_SINGLE_ORDER_LIMIT_EXCEEDED",
                    message=(
                        f"硬拦截：供应商 {supplier.supplier_code}（{supplier.name}）处于 C 级整改观察期，"
                        f"单笔授标上限为 {supplier.single_order_limit_wan:g} 万元，"
                        f"本次拟采购 {payload.order_amount_wan:g} 万元已超限。"
                    ),
                    policy_ref="POL-SUP-2026#2.1",
                    data={
                        **supplier_data,
                        "eligible": False,
                        "order_amount_wan": payload.order_amount_wan,
                    },
                )

            limit_text = (
                f"{supplier.single_order_limit_wan:g} 万元"
                if supplier.single_order_limit_wan is not None
                else "20 万元"
            )
            restrictions = [
                f"C 级整改观察期单笔授标金额上限为 {limit_text}",
                "不得作为单一来源采购对象",
            ]
            return ToolResult(
                tool_name=tool_name,
                ok=True,
                data={
                    **supplier_data,
                    "eligible": True,
                    "restrictions": restrictions,
                },
                message=(
                    f"供应商 {supplier.supplier_code}（{supplier.name}）当前处于 C 级整改观察期，"
                    f"允许在限额内参与合作（单笔上限 {limit_text}，且不得单一来源采购）。"
                ),
                policy_ref="POL-SUP-2026#2.1",
            )

        return ToolResult(
            tool_name=tool_name,
            ok=True,
            data={**supplier_data, "eligible": True, "restrictions": []},
            message=(
                f"供应商 {supplier.supplier_code}（{supplier.name}）状态正常（{supplier.grade} 级，"
                "active），符合合格供应商合作条件。"
            ),
            policy_ref="POL-SUP-2026#2.1",
        )

    def check_department_budget(
        self,
        arguments: Mapping[str, Any] | CheckDepartmentBudgetInput,
        *,
        trace_id: str | None = None,
    ) -> ToolResult:
        """Check whether a department's remaining annual budget covers the request."""
        tool_name: ToolName = "check_department_budget"
        try:
            if isinstance(arguments, CheckDepartmentBudgetInput):
                payload = arguments
            elif isinstance(arguments, Mapping):
                payload = CheckDepartmentBudgetInput.model_validate(dict(arguments))
            else:
                return _build_validation_error(tool_name, "arguments must be a JSON object.")
        except ValidationError as exc:
            return _build_validation_error(tool_name, _format_validation_error(exc))

        budget, downstream_err = self._invoke_ledger(
            tool_name,
            "部门预算台账",
            lambda: self._ledger_client.get_department_budget(
                payload.department_query,
                fiscal_year=payload.fiscal_year,
                trace_id=trace_id,
            ),
        )
        if downstream_err is not None:
            return downstream_err

        if budget is None:
            return _build_business_violation(
                tool_name,
                error_code="DEPARTMENT_BUDGET_NOT_FOUND",
                message=(
                    f"未查到部门「{payload.department_query}」在 {payload.fiscal_year} 财年的年度预算，"
                    "任何部门不得在无年度预算情况下发起采购签约。"
                ),
                policy_ref="POL-PROC-2026#1.2",
                data={
                    "department_query": payload.department_query,
                    "fiscal_year": payload.fiscal_year,
                    "requested_amount_wan": payload.requested_amount_wan,
                    "budget_sufficient": False,
                },
            )

        budget_data = budget.model_dump(mode="json")

        if payload.requested_amount_wan > budget.remaining_wan:
            shortfall = round(payload.requested_amount_wan - budget.remaining_wan, 4)
            return _build_business_violation(
                tool_name,
                error_code="BUDGET_INSUFFICIENT",
                message=(
                    f"硬拦截：{budget.dept_name}（{budget.dept_code}）{budget.fiscal_year} 年剩余可用预算 "
                    f"{budget.remaining_wan:g} 万元，不足以覆盖本次申请 {payload.requested_amount_wan:g} 万元"
                    f"（超预算 {shortfall:g} 万元），须先提交财务部及分管副总审批预算追加。"
                ),
                policy_ref="POL-PROC-2026#2.1",
                data={
                    **budget_data,
                    "requested_amount_wan": payload.requested_amount_wan,
                    "budget_sufficient": False,
                    "shortfall_wan": shortfall,
                },
            )

        projected_remaining = round(budget.remaining_wan - payload.requested_amount_wan, 4)
        return ToolResult(
            tool_name=tool_name,
            ok=True,
            data={
                **budget_data,
                "requested_amount_wan": payload.requested_amount_wan,
                "budget_sufficient": True,
                "projected_remaining_wan": projected_remaining,
            },
            message=(
                f"预算核验通过：{budget.dept_name}（{budget.dept_code}）{budget.fiscal_year} 年剩余可用预算 "
                f"{budget.remaining_wan:g} 万元，本次申请 {payload.requested_amount_wan:g} 万元，"
                f"预计结余 {projected_remaining:g} 万元。"
            ),
            policy_ref="POL-PROC-2026#2.1",
        )

    def determine_approval_level(
        self,
        arguments: Mapping[str, Any] | DetermineApprovalLevelInput,
        *,
        trace_id: str | None = None,
    ) -> ToolResult:
        """Deterministically compute procurement method & approval chain per POL-PROC-2026."""
        _ = trace_id
        tool_name: ToolName = "determine_approval_level"
        try:
            if isinstance(arguments, DetermineApprovalLevelInput):
                payload = arguments
            elif isinstance(arguments, Mapping):
                payload = DetermineApprovalLevelInput.model_validate(dict(arguments))
            else:
                return _build_validation_error(tool_name, "arguments must be a JSON object.")
        except ValidationError as exc:
            return _build_validation_error(tool_name, _format_validation_error(exc))

        amount = payload.amount_wan
        if amount < 5.0:
            approval_level = "L1"
            procurement_method = "零星直采"
            min_quotes_required = 1
            approval_chain = ["需求部门负责人"]
            filing_note = "采购部备案，须留存至少 1 份比价截图或报价单。"
        elif amount < 20.0:
            approval_level = "L2"
            procurement_method = "询比价（RFQ）或竞争性谈判"
            min_quotes_required = 3
            approval_chain = ["需求部门负责人", "采购部经理", "业务分管副总裁"]
            filing_note = "须邀请不少于 3 家处于有效合作状态的合格供应商报价，由采购部组织评审。"
        elif amount < 50.0:
            approval_level = "L3"
            procurement_method = "询比价（RFQ）或竞争性谈判"
            min_quotes_required = 3
            approval_chain = [
                "需求部门负责人",
                "采购部经理",
                "业务分管副总裁",
                "财务总监（CFO）",
                "采购委员会",
            ]
            filing_note = (
                "须邀请不少于 3 家处于有效合作状态的合格供应商报价，并经 CFO 与采购委员会会签。"
            )
        else:
            approval_level = "L4"
            procurement_method = "公开招标（或经采购委员会书面批准的邀请招标）"
            min_quotes_required = 3
            approval_chain = [
                "需求部门负责人",
                "采购部经理",
                "业务分管副总裁",
                "财务总监（CFO）",
                "采购委员会",
                "总经理办公会",
            ]
            filing_note = "达到 50 万元公开招标门槛，须按《招投标与评标实施细则》执行并报总经理办公会最终决议。"

        policy_refs = ["POL-PROC-2026#3.1", "POL-PROC-2026#4.1"]
        single_source_approval_required = False
        if payload.is_single_source and amount >= 5.0:
            single_source_approval_required = True
            procurement_method = "单一来源采购（须符合 POL-PROC-2026 第 3.2 条例外情形）"
            min_quotes_required = 1
            if "采购委员会" not in approval_chain:
                approval_chain.append("采购委员会")
            policy_refs.append("POL-PROC-2026#3.2")
            filing_note = (
                "达到询比价或公开招标门槛后申请单一来源采购，须经采购部复核及采购委员会书面批准，"
                "并按金额对应审批链完成最终审批。"
            )

        chain_text = " -> ".join(approval_chain)
        return ToolResult(
            tool_name=tool_name,
            ok=True,
            data={
                "amount_wan": amount,
                "approval_level": approval_level,
                "procurement_method": procurement_method,
                "min_quotes_required": min_quotes_required,
                "approval_chain": approval_chain,
                "is_single_source": payload.is_single_source,
                "single_source_approval_required": single_source_approval_required,
                "filing_note": filing_note,
                "policy_refs": policy_refs,
            },
            message=(
                f"金额 {amount:g} 万元对应审批级别 {approval_level}，采购方式为「{procurement_method}」，"
                f"审批链：{chain_text}。"
            ),
            policy_ref=", ".join(policy_refs),
        )

    def execute(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        trace_id: str | None = None,
    ) -> ToolResult:
        """Unified dispatcher for Agent tool execution (used by LangGraph in W52 Day 2)."""
        normalized = tool_name.strip()
        if normalized == "get_supplier_status":
            return self.get_supplier_status(arguments, trace_id=trace_id)
        if normalized == "check_department_budget":
            return self.check_department_budget(arguments, trace_id=trace_id)
        if normalized == "determine_approval_level":
            return self.determine_approval_level(arguments, trace_id=trace_id)
        allowed = ", ".join(ALLOWED_TOOL_NAMES)
        return _build_validation_error(
            normalized or "unknown_tool",
            f"Unknown tool '{normalized}'. Allowed tools: {allowed}.",
            error_code="UNKNOWN_TOOL_NAME",
        )

    @staticmethod
    def openai_tool_schemas() -> list[dict[str, Any]]:
        """Export OpenAI-compatible function-calling schemas from Pydantic input models."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_supplier_status",
                    "description": (
                        "查询供应商台账状态、评级及准入红线（黑名单/暂停合作/C级20万单笔上限与单一来源禁止）。"
                    ),
                    "parameters": GetSupplierStatusInput.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_department_budget",
                    "description": "核验指定部门年度剩余可用预算是否足以覆盖本次采购申请金额。",
                    "parameters": CheckDepartmentBudgetInput.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "determine_approval_level",
                    "description": (
                        "根据采购金额（万元）及是否单一来源，按 2026 版制度确定采购方式与分级审批链。"
                    ),
                    "parameters": DetermineApprovalLevelInput.model_json_schema(),
                },
            },
        ]
