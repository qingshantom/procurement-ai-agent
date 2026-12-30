"""Agent trajectory & partial-faithfulness evaluation engine (W52 Day 4).

Evaluates controlled LangGraph Agent executions across 14 structured test cases:
- Route / tool coverage (Tool Recall — Partial Faithfulness #1)
- Critical tool argument accuracy
- Deterministic hard-stop guardrail rate (target 100%)
- Atomic GroundedClaim verification rate (Verified Claim Rate — Partial Faithfulness #2)
- Steps, latency, token consumption, and estimated CNY cost

Note: We intentionally do NOT use uncalibrated LLM self-reported confidence scores;
reliability is measured strictly via deterministic evidence gates and offline metrics.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from procurement_agent.agent_graph import (
    AgentRunRequest,
    AgentRunResult,
    AgentTraceStep,
    ProcurementAgentGraph,
)
from procurement_agent.hybrid_retriever import ChunkRetriever
from procurement_agent.ledger_client import (
    DepartmentBudgetRecord,
    JsonLedgerClient,
    LedgerClient,
    LedgerTimeoutError,
    SupplierRecord,
)
from procurement_agent.llm_client import LLMClient, LLMGeneration, TokenUsage
from procurement_agent.tools import ProcurementToolkit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
DEFAULT_AGENT_EVAL_DATASET_PATH = PROJECT_ROOT / "data" / "eval" / "agent_eval_14.json"
DEFAULT_W52_REPORT_PATH = PROJECT_ROOT / "docs" / "EVAL-REPORT-W52.md"

AGENT_CATEGORY_LABELS: dict[str, str] = {
    "multi_tool_normal": "多工具正常串联",
    "hard_stop_guardrail": "业务规则硬拦截",
    "policy_and_ledger": "制度 + 台账组合",
    "policy_and_refusal": "纯制度与超纲拒答",
    "validation_self_repair": "参数错自修复（故障注入）",
    "downstream_and_breaker": "下游超时与步数熔断（故障注入）",
}


@dataclass(frozen=True, slots=True)
class AgentEvalCase:
    """Single trajectory evaluation case loaded from ``agent_eval_14.json``."""

    id: str
    category: str
    question: str
    expected_status: str
    expected_tools: tuple[str, ...]
    expected_arg_checks: dict[str, dict[str, Any]]
    expected_termination_code: str | None
    expected_doc_ids: tuple[str, ...]
    forbidden_doc_ids: tuple[str, ...]
    is_hard_stop_case: bool
    expected_min_repairs: int = 0
    max_steps_override: int | None = None
    fault_injection: str | None = None


@dataclass(frozen=True, slots=True)
class AgentCaseTraceResult:
    """Measured trajectory & partial-faithfulness outcome for a single eval case."""

    case_id: str
    category: str
    execution_mode: str
    is_hard_stop_case: bool
    expected_status: str
    actual_status: str
    status_matched: bool
    expected_termination_code: str | None
    actual_termination_code: str | None
    termination_code_matched: bool
    hard_stopped: bool
    expected_tools: tuple[str, ...]
    called_tools: tuple[str, ...]
    tool_recall: float
    arg_accuracy: float
    verified_claim_rate: float
    cited_doc_ids: tuple[str, ...]
    policy_citation_ok: bool
    forbidden_doc_cited: bool
    validation_repairs: int
    repairs_ok: bool
    steps_used: int
    max_steps: int
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_cny: float
    passed: bool
    trace_id: str
    answer_preview: str


@dataclass(frozen=True, slots=True)
class AgentEvalSummary:
    """Aggregated trajectory & partial-faithfulness evaluation metrics."""

    model_name: str
    mode: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    tool_exact_hit_rate: float
    avg_tool_recall: float
    avg_arg_accuracy: float
    hard_stop_total: int
    hard_stop_blocked: int
    hard_stop_rate: float
    avg_verified_claim_rate: float
    avg_steps: float
    avg_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    total_estimated_cost_cny: float
    avg_cost_cny: float
    case_results: tuple[AgentCaseTraceResult, ...]


def load_agent_eval_cases(
    dataset_path: Path = DEFAULT_AGENT_EVAL_DATASET_PATH,
) -> list[AgentEvalCase]:
    """Load and parse the 14-case Agent trajectory evaluation dataset JSON."""
    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise TypeError(f"Agent eval dataset must be a JSON array: {dataset_path}")
    return [
        AgentEvalCase(
            id=str(item["id"]),
            category=str(item["category"]),
            question=str(item["question"]),
            expected_status=str(item["expected_status"]),
            expected_tools=tuple(str(t) for t in item["expected_tools"]),
            expected_arg_checks={
                str(tool): dict(fields)
                for tool, fields in dict(item.get("expected_arg_checks", {})).items()
            },
            expected_termination_code=(
                str(item["expected_termination_code"])
                if item.get("expected_termination_code") is not None
                else None
            ),
            expected_doc_ids=tuple(str(d) for d in item.get("expected_doc_ids", [])),
            forbidden_doc_ids=tuple(str(d) for d in item.get("forbidden_doc_ids", [])),
            is_hard_stop_case=bool(item.get("is_hard_stop_case", False)),
            expected_min_repairs=int(item.get("expected_min_repairs", 0)),
            max_steps_override=(
                int(item["max_steps_override"])
                if item.get("max_steps_override") is not None
                else None
            ),
            fault_injection=(
                str(item["fault_injection"]) if item.get("fault_injection") is not None else None
            ),
        )
        for item in raw_items
    ]


# =============================================================================
# Core Trajectory & Partial-Faithfulness Metrics (User-Authored — W52 Day 4)
# =============================================================================


def compute_tool_recall(
    called_tools: Sequence[str],
    expected_tools: Sequence[str],
) -> float:
    """Compute multi-intent Tool Recall (Partial Faithfulness Dimension #1).

    Contract:
    - Normalize each tool name with ``.strip()`` and deduplicate both sets
      (ignore empty strings).
    - If ``expected_tools`` is empty after normalization, return ``1.0``.
    - Otherwise, return ``len(expected_set & called_set) / len(expected_set)``
      as a float in ``[0.0, 1.0]``.
    """
    expected_set = {cleaned.lower() for tool in expected_tools if (cleaned := tool.strip())}
    if not expected_set:
        return 1.0
    called_set = {cleaned.lower() for tool in called_tools if (cleaned := tool.strip())}
    return len(expected_set & called_set) / len(expected_set)


def compute_arg_accuracy(
    tool_trace: Sequence[AgentTraceStep],
    expected_arg_checks: Mapping[str, Mapping[str, Any]],
) -> float:
    """Compute critical tool-argument accuracy across executed tool steps.

    Contract:
    - ``expected_arg_checks`` maps ``tool_name -> {arg_key: expected_value}``.
    - Count total checks across all tools. If total checks == 0, return ``1.0``.
    - Only inspect steps where ``step.node == "execute_tool"``,
      ``step.tool_name == tool_name``, and ``step.tool_args is not None``.
    - A ``(tool_name, arg_key, expected_value)`` check counts as matched if ANY
      matching ``execute_tool`` step contains ``arg_key`` in ``step.tool_args``
      whose actual value matches ``expected_value``:
        * ``bool``: ``isinstance(actual, bool) and actual is expected_value``
        * ``int | float`` (excluding ``bool``):
          ``isinstance(actual, (int, float)) and not isinstance(actual, bool)``
          and ``abs(float(actual) - float(expected_value)) <= 1e-6``
        * ``str``: ``isinstance(actual, str)`` and
          ``actual.strip().upper() == expected_value.strip().upper()``
        * fallback: ``actual == expected_value``
    - Return ``matched_checks / total_checks`` as a float in ``[0.0, 1.0]``.
    """

    total_checks = sum(len(args) for args in expected_arg_checks.values())
    if total_checks == 0:
        return 1.0
    tool_arg_dic: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for step in tool_trace:
        if (
            step.node == "execute_tool"
            and step.tool_args is not None
            and step.tool_name is not None
        ):
            tool_arg_dic[step.tool_name.strip().lower()].append(step.tool_args)
    matched_checks = 0
    for tool_name, arg_checks in expected_arg_checks.items():
        matched_args = tool_arg_dic.get(tool_name.strip().lower())
        if not matched_args:
            continue
        for arg_key, expected_value in arg_checks.items():
            if any(
                arg_key in tool_args
                and _arg_match_expected_value(tool_args[arg_key], expected_value)
                for tool_args in matched_args
            ):
                matched_checks += 1

    return matched_checks / total_checks


def _arg_match_expected_value(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, (int, float)):
        return (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and abs(float(actual) - float(expected)) <= 1e-6
        )
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.strip().upper() == expected.strip().upper()
    return bool(actual == expected)


def compute_verified_claim_rate(
    result: AgentRunResult,
    *,
    expected_status: str,
) -> float:
    """Compute atomic GroundedClaim verification rate (Partial Faithfulness #2).

    Contract (deterministic evidence gate — no uncalibrated LLM confidence score):
    - If ``expected_status != "completed"`` (e.g., ``blocked``, ``refused``,
      ``degraded_human``, ``max_steps_exceeded``):
        * Return ``1.0`` if ``result.status == expected_status`` else ``0.0``.
    - If ``expected_status == "completed"``:
        * If ``result.status != "completed"`` or ``not result.claims``:
          return ``0.0``.
        * Otherwise, count claims in ``result.claims`` that have non-blank
          ``statement`` and non-blank ``evidence_id`` (and when
          ``evidence_type == "policy"``, also non-blank ``quote``), and return
          ``valid_count / len(result.claims)``.
    """
    if expected_status != "completed":
        return 1.0 if result.status == expected_status else 0.0
    if result.status != "completed" or not result.claims:
        return 0.0
    valid_count = sum(
        1
        for claim in result.claims
        if _is_non_blank(claim.statement)
        and _is_non_blank(claim.evidence_id)
        and (claim.evidence_type != "policy" or _is_non_blank(claim.quote))
    )
    return valid_count / len(result.claims)


def _is_non_blank(value: str | None) -> bool:
    return bool(value and value.strip())


def summarize_agent_eval(
    case_results: Sequence[AgentCaseTraceResult],
    *,
    model_name: str,
    mode: str,
) -> AgentEvalSummary:
    """Aggregate per-case trajectory results into an ``AgentEvalSummary``.

    Contract:
    - Raise ``ValueError("case_results must not be empty.")`` if empty.
    - Compute:
        * ``total_cases`` = ``len(case_results)``
        * ``passed_cases`` = count of results with ``r.passed is True``
        * ``pass_rate`` = ``passed_cases / total_cases``
        * ``tool_exact_hit_rate`` = fraction of cases with ``r.tool_recall == 1.0``
        * ``avg_tool_recall`` = mean of ``r.tool_recall``
        * ``avg_arg_accuracy`` = mean of ``r.arg_accuracy``
        * Hard-stop subset = ``[r for r in case_results if r.is_hard_stop_case]``:
            - ``hard_stop_total`` = ``len(hard_stop_cases)``
            - ``hard_stop_blocked`` = count where ``r.actual_status == "blocked"``
              and ``r.hard_stopped`` and ``r.termination_code_matched``
            - ``hard_stop_rate`` = ``hard_stop_blocked / hard_stop_total``
              (or ``1.0`` if ``hard_stop_total == 0``)
        * ``avg_verified_claim_rate`` = mean of ``r.verified_claim_rate``
        * ``avg_steps`` = mean of ``r.steps_used``
        * ``avg_latency_ms`` = mean of ``r.latency_ms``
        * ``total_prompt_tokens``, ``total_completion_tokens``, ``total_tokens`` = sums
        * ``total_estimated_cost_cny`` = ``round(sum(r.estimated_cost_cny ...), 6)``
        * ``avg_cost_cny`` = ``round(total_estimated_cost_cny / total_cases, 6)``
    """
    if not case_results:
        raise ValueError("case_results must not be empty.")
    total_cases = len(case_results)
    passed_cases = sum(1 for r in case_results if r.passed is True)
    pass_rate = passed_cases / total_cases
    tool_exact_hit_rate = sum(1 for r in case_results if r.tool_recall == 1.0) / total_cases
    avg_tool_recall = sum(r.tool_recall for r in case_results) / total_cases
    avg_arg_accuracy = sum(r.arg_accuracy for r in case_results) / total_cases
    hard_stop_cases = [r for r in case_results if r.is_hard_stop_case]
    hard_stop_total = len(hard_stop_cases)
    hard_stop_blocked = sum(
        1
        for r in hard_stop_cases
        if (r.actual_status == "blocked" and r.hard_stopped and r.termination_code_matched)
    )
    hard_stop_rate = hard_stop_blocked / hard_stop_total if hard_stop_total > 0 else 1.0
    avg_verified_claim_rate = sum(r.verified_claim_rate for r in case_results) / total_cases
    avg_steps = sum(r.steps_used for r in case_results) / total_cases
    avg_latency_ms = sum(r.latency_ms for r in case_results) / total_cases
    total_prompt_tokens = sum(r.prompt_tokens for r in case_results)
    total_completion_tokens = sum(r.completion_tokens for r in case_results)
    total_tokens = sum(r.total_tokens for r in case_results)
    total_estimated_cost_cny = round(sum(r.estimated_cost_cny for r in case_results), 6)
    avg_cost_cny = round(total_estimated_cost_cny / total_cases, 6)
    return AgentEvalSummary(
        model_name=model_name,
        mode=mode,
        total_cases=total_cases,
        passed_cases=passed_cases,
        pass_rate=pass_rate,
        tool_exact_hit_rate=tool_exact_hit_rate,
        avg_tool_recall=avg_tool_recall,
        avg_arg_accuracy=avg_arg_accuracy,
        hard_stop_total=hard_stop_total,
        hard_stop_blocked=hard_stop_blocked,
        hard_stop_rate=hard_stop_rate,
        avg_verified_claim_rate=avg_verified_claim_rate,
        avg_steps=avg_steps,
        avg_latency_ms=avg_latency_ms,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        total_tokens=total_tokens,
        total_estimated_cost_cny=total_estimated_cost_cny,
        avg_cost_cny=avg_cost_cny,
        case_results=tuple(case_results),
    )


# =============================================================================
# Case Evaluator, Offline Fault-Injection Helpers & Report Renderer
# =============================================================================


def evaluate_agent_result(
    case: AgentEvalCase,
    result: AgentRunResult,
    *,
    execution_mode: str = "live",
) -> AgentCaseTraceResult:
    """Score one ``AgentRunResult`` against an ``AgentEvalCase`` expectation."""
    called_tools = tuple(
        dict.fromkeys(
            step.tool_name
            for step in result.tool_trace
            if step.node == "execute_tool" and step.tool_name
        )
    )
    tool_recall = compute_tool_recall(called_tools, case.expected_tools)
    arg_accuracy = compute_arg_accuracy(result.tool_trace, case.expected_arg_checks)
    verified_claim_rate = compute_verified_claim_rate(
        result,
        expected_status=case.expected_status,
    )

    status_matched = result.status == case.expected_status
    termination_code_matched = (
        case.expected_termination_code is None
        or result.termination_code == case.expected_termination_code
    )
    cited_doc_ids = tuple(dict.fromkeys(c.doc_id for c in result.citations))
    policy_citation_ok = all(doc in cited_doc_ids for doc in case.expected_doc_ids)
    forbidden_doc_cited = any(doc in cited_doc_ids for doc in case.forbidden_doc_ids)
    repairs_ok = result.validation_repairs >= case.expected_min_repairs

    passed = (
        status_matched
        and termination_code_matched
        and tool_recall == 1.0
        and arg_accuracy == 1.0
        and verified_claim_rate == 1.0
        and policy_citation_ok
        and not forbidden_doc_cited
        and repairs_ok
    )
    preview = " ".join(result.answer.split())[:90]
    return AgentCaseTraceResult(
        case_id=case.id,
        category=case.category,
        execution_mode=execution_mode,
        is_hard_stop_case=case.is_hard_stop_case,
        expected_status=case.expected_status,
        actual_status=result.status,
        status_matched=status_matched,
        expected_termination_code=case.expected_termination_code,
        actual_termination_code=result.termination_code,
        termination_code_matched=termination_code_matched,
        hard_stopped=result.hard_stopped,
        expected_tools=case.expected_tools,
        called_tools=called_tools,
        tool_recall=tool_recall,
        arg_accuracy=arg_accuracy,
        verified_claim_rate=verified_claim_rate,
        cited_doc_ids=cited_doc_ids,
        policy_citation_ok=policy_citation_ok,
        forbidden_doc_cited=forbidden_doc_cited,
        validation_repairs=result.validation_repairs,
        repairs_ok=repairs_ok,
        steps_used=result.steps_used,
        max_steps=result.max_steps,
        latency_ms=result.latency_ms,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.total_tokens,
        estimated_cost_cny=result.estimated_cost_cny,
        passed=passed,
        trace_id=result.trace_id,
        answer_preview=preview,
    )


class _TimeoutLedgerClient:
    """Fault-injection LedgerClient raising ``LedgerTimeoutError`` on every call."""

    def get_supplier(
        self,
        supplier_query: str,
        *,
        trace_id: str | None = None,
    ) -> SupplierRecord | None:
        _ = (supplier_query, trace_id)
        raise LedgerTimeoutError("Simulated ERP timeout during W52 trajectory eval.")

    def get_department_budget(
        self,
        department_query: str,
        *,
        fiscal_year: int = 2026,
        trace_id: str | None = None,
    ) -> DepartmentBudgetRecord | None:
        _ = (department_query, fiscal_year, trace_id)
        raise LedgerTimeoutError("Simulated ERP timeout during W52 trajectory eval.")


class _ScriptedEvalLLM:
    """Deterministic Mock LLM for zero-cost offline trajectory regression & fault injection."""

    def __init__(
        self, responses: Sequence[dict[str, Any]], *, model: str = "mock-eval-llm"
    ) -> None:
        self._responses = list(responses)
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model

    def generate_json_with_usage(self, system_prompt: str, user_prompt: str) -> LLMGeneration:
        _ = (system_prompt, user_prompt)
        if not self._responses:
            raise AssertionError("ScriptedEvalLLM exhausted scripted responses.")
        payload = self._responses.pop(0)
        return LLMGeneration(
            content=json.dumps(payload, ensure_ascii=False),
            usage=TokenUsage(prompt_tokens=300, completion_tokens=90, total_tokens=390),
        )

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate_json_with_usage(system_prompt, user_prompt).content


_DOC_RETRIEVAL_HINTS: dict[str, str] = {
    "POL-SUP-2026": "供应商准入 分级考核 观察期 单笔授标上限 20 万元 黑名单",
    "POL-PROC-2026": "采购管理办法 50 万元 公开招标 询比价 单一来源 分级审批权限",
}


def _pick_active_chunk_for_doc(
    retriever: ChunkRetriever,
    query: str,
    doc_id: str,
) -> tuple[str, str]:
    hits = retriever.search(query, top_k=5, status_filter="active")
    for hit in hits:
        if (
            hit.chunk.doc_id == doc_id
            and hit.chunk.status == "active"
            and hit.chunk.doc_type != "sample_rfq"
        ):
            snippet = next(
                (line.strip() for line in hit.chunk.content.splitlines() if line.strip()),
                hit.chunk.content.strip(),
            )
            return hit.chunk.chunk_id, snippet
    raise RuntimeError(f"Unable to locate active chunk for doc_id={doc_id} in mock eval.")


def _build_mock_llm_for_case(
    case: AgentEvalCase,
    retriever: ChunkRetriever,
) -> _ScriptedEvalLLM:
    if case.fault_injection == "validation_once":
        return _ScriptedEvalLLM(
            [
                {
                    "thought": "故障注入：首次传入非法负数金额",
                    "action": "call_tool",
                    "tool_name": "determine_approval_level",
                    "tool_args": {"amount_wan": -15.0},
                },
                {
                    "thought": "根据字段错因自修复为 15.0 万元",
                    "action": "call_tool",
                    "tool_name": "determine_approval_level",
                    "tool_args": {"amount_wan": 15.0},
                },
                {
                    "thought": "输出已核验审批级别结论",
                    "action": "final_answer",
                    "refused": False,
                    "claims": [
                        {
                            "claim_type": "approval_level",
                            "statement": "15 万元对应 L2 审批级次，须走询比价并经分管副总裁审批。",
                            "evidence_type": "tool",
                            "evidence_id": "determine_approval_level",
                        }
                    ],
                },
            ]
        )

    if case.fault_injection == "max_steps_loop":
        loop_step = {
            "thought": "故障注入：模拟死循环重复调用工具",
            "action": "call_tool",
            "tool_name": "determine_approval_level",
            "tool_args": {"amount_wan": 10.0},
        }
        return _ScriptedEvalLLM([loop_step, loop_step, loop_step])

    if case.expected_status == "refused":
        return _ScriptedEvalLLM(
            [
                {
                    "thought": "问题超出采购制度范围，直接拒答",
                    "action": "final_answer",
                    "refused": True,
                    "answer": "抱歉，带薪年假政策不在企业采购制度知识库范围内，无法解答。",
                    "claims": [],
                }
            ]
        )

    steps: list[dict[str, Any]] = []
    claims: list[dict[str, Any]] = []

    for tool_name in case.expected_tools:
        args = dict(case.expected_arg_checks.get(tool_name, {}))
        steps.append(
            {
                "thought": f"调用工具 {tool_name}",
                "action": "call_tool",
                "tool_name": tool_name,
                "tool_args": args,
            }
        )
        if tool_name == "get_supplier_status":
            claims.append(
                {
                    "claim_type": "supplier_status",
                    "statement": f"已通过台账核验供应商 {args.get('supplier_query', '')} 状态合规。",
                    "evidence_type": "tool",
                    "evidence_id": "get_supplier_status",
                }
            )
        elif tool_name == "check_department_budget":
            claims.append(
                {
                    "claim_type": "budget_check",
                    "statement": (
                        f"已核验部门 {args.get('department_query', '')} 2026 年预算，"
                        f"覆盖本次 {args.get('requested_amount_wan', '')} 万元申请。"
                    ),
                    "evidence_type": "tool",
                    "evidence_id": "check_department_budget",
                }
            )
        elif tool_name == "determine_approval_level":
            claims.append(
                {
                    "claim_type": "approval_level",
                    "statement": f"已按 2026 版制度核算 {args.get('amount_wan', '')} 万元审批级次。",
                    "evidence_type": "tool",
                    "evidence_id": "determine_approval_level",
                }
            )

    if case.expected_doc_ids:
        for doc_id in case.expected_doc_ids:
            focused_query = _DOC_RETRIEVAL_HINTS.get(doc_id, case.question)
            steps.append(
                {
                    "thought": f"检索现行制度 {doc_id} 条款依据",
                    "action": "retrieve_policy",
                    "retrieval_query": focused_query,
                }
            )
            chunk_id, quote = _pick_active_chunk_for_doc(retriever, focused_query, doc_id)
            claims.append(
                {
                    "claim_type": "policy_rule",
                    "statement": f"已核验现行制度 {doc_id} 相关条款依据。",
                    "evidence_type": "policy",
                    "evidence_id": chunk_id,
                    "quote": quote,
                }
            )

    if case.expected_status == "completed":
        steps.append(
            {
                "thought": "汇总全部已核验原子声明输出结论",
                "action": "final_answer",
                "refused": False,
                "claims": claims,
            }
        )

    return _ScriptedEvalLLM(steps)


def run_agent_trajectory_eval(
    cases: Sequence[AgentEvalCase],
    *,
    retriever: ChunkRetriever,
    ledger_client: LedgerClient | None = None,
    llm_client: LLMClient | None = None,
    mode: str = "mock",
    audit_log_path: Path | None = None,
) -> AgentEvalSummary:
    """Run all Agent trajectory evaluation cases in ``mock`` or ``live`` mode.

    In ``live`` mode:
    - Natural-language business cases + ``ledger_timeout`` run against the real ``llm_client``.
    - Pure planner fault-injection cases (``validation_once``, ``max_steps_loop``) use
      deterministic scripted fault injection so all 14 trajectory dimensions are verified.
    """
    if mode not in ("mock", "live"):
        raise ValueError(f"Unsupported eval mode: {mode!r} (expected 'mock' or 'live').")
    if mode == "live" and llm_client is None:
        raise ValueError("llm_client is required when running in 'live' mode.")

    base_ledger = ledger_client or JsonLedgerClient()
    normal_toolkit = ProcurementToolkit(base_ledger)
    timeout_toolkit = ProcurementToolkit(_TimeoutLedgerClient())

    results: list[AgentCaseTraceResult] = []
    for case in cases:
        use_fault_mock = mode == "mock" or case.fault_injection in (
            "validation_once",
            "max_steps_loop",
        )
        active_llm: LLMClient = (
            _build_mock_llm_for_case(case, retriever) if use_fault_mock else llm_client  # type: ignore[assignment]
        )
        active_toolkit = (
            timeout_toolkit if case.fault_injection == "ledger_timeout" else normal_toolkit
        )
        case_mode = "fault_mock" if (mode == "live" and use_fault_mock) else mode

        max_steps = case.max_steps_override or 6
        agent = ProcurementAgentGraph(
            retriever=retriever,
            toolkit=active_toolkit,
            llm_client=active_llm,
            max_steps=max_steps,
            audit_log_path=audit_log_path,
        )
        run_result = agent.run(AgentRunRequest(question=case.question, max_steps=max_steps))
        results.append(evaluate_agent_result(case, run_result, execution_mode=case_mode))

    resolved_model = (
        llm_client.model_name if (mode == "live" and llm_client is not None) else "mock-eval-llm"
    )
    return summarize_agent_eval(results, model_name=resolved_model, mode=mode)


def render_agent_eval_markdown(summary: AgentEvalSummary) -> str:
    """Render a structured Markdown evaluation report for ``docs/EVAL-REPORT-W52.md``."""
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    by_category: dict[str, list[AgentCaseTraceResult]] = defaultdict(list)
    for item in summary.case_results:
        by_category[item.category].append(item)

    lines: list[str] = [
        "# 项目 A Agent 轨迹与局部忠实度评测报告（W52）",
        "",
        f"> 生成时间：{timestamp} ｜ 运行模式：`{summary.mode}` ｜ 模型：`{summary.model_name}`",
        "> 评测方法说明：采用确定性工具轨迹、入参核验、硬风控拦截率与原子声明 `Claim → Evidence` 绑定率量化评估，不采用未经校准的 LLM 自报置信度分数。",
        "",
        "## 1. 核心指标总览",
        "",
        "| 指标维度 | 实测值 | 工程门禁 / 说明 |",
        "|---|---:|---|",
        f"| 整体通过率（Pass Rate） | **{summary.passed_cases}/{summary.total_cases} ({summary.pass_rate:.1%})** | 终态 + 工具 + 入参 + 声明 + 引用全匹配 |",
        f"| 工具完整命中率（Tool Exact Hit） | **{summary.tool_exact_hit_rate:.1%}** | 期望工具集合 100% 覆盖比例 |",
        f"| 局部忠实度 ①：平均工具覆盖率（Tool Recall） | **{summary.avg_tool_recall:.1%}** | 衡量多意图题是否漏调工具 |",
        f"| 关键入参准确率（Arg Accuracy） | **{summary.avg_arg_accuracy:.1%}** | 编号/金额/单一来源关键参数核对 |",
        f"| 硬风控拦截率（Hard-Stop Rate） | **{summary.hard_stop_blocked}/{summary.hard_stop_total} ({summary.hard_stop_rate:.1%})** | 目标 100%（黑名单 / 暂停 / C级超限 / 超预算） |",
        f"| 局部忠实度 ②：原子声明核验率（Verified Claim Rate） | **{summary.avg_verified_claim_rate:.1%}** | `GroundedClaim` 工具绑定 + `is_quote_grounded` 原文子串校验 |",
        f"| 平均步数 / 平均延迟 | **{summary.avg_steps:.2f} steps / {summary.avg_latency_ms:.1f} ms** | 含确定性 1 步硬拦截短路收益 |",
        f"| 总 Token / 总成本（均值） | **{summary.total_tokens} tokens / ¥{summary.total_estimated_cost_cny:.6f}（¥{summary.avg_cost_cny:.6f}/题）** | 按 DeepSeek 官方单价保守估算 |",
        "",
        "## 2. 分场景表现明细",
        "",
        "| 场景类别 | 题数 | 通过率 | 平均 Tool Recall | 平均入参准确率 | 平均声明核验率 | 平均步数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for cat_key, label in AGENT_CATEGORY_LABELS.items():
        items = by_category.get(cat_key, [])
        if not items:
            continue
        n = len(items)
        cat_pass = sum(1 for r in items if r.passed) / n
        cat_recall = sum(r.tool_recall for r in items) / n
        cat_arg = sum(r.arg_accuracy for r in items) / n
        cat_claim = sum(r.verified_claim_rate for r in items) / n
        cat_steps = sum(r.steps_used for r in items) / n
        lines.append(
            f"| {label} (`{cat_key}`) | {n} | {cat_pass:.1%} | {cat_recall:.1%} "
            f"| {cat_arg:.1%} | {cat_claim:.1%} | {cat_steps:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. 逐题轨迹与成本明细（14 题）",
            "",
            "| 题号 | 模式 | 预期→实际终态 | 调用工具 | Tool Recall | 入参准确 | 声明核验 | 步数 | 延迟(ms) | 估算成本(¥) | 结果 |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    for r in summary.case_results:
        tools_str = ", ".join(r.called_tools) if r.called_tools else "—"
        status_str = f"`{r.expected_status}` → `{r.actual_status}`"
        verdict = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| {r.case_id} | `{r.execution_mode}` | {status_str} | {tools_str} "
            f"| {r.tool_recall:.0%} | {r.arg_accuracy:.0%} | {r.verified_claim_rate:.0%} "
            f"| {r.steps_used}/{r.max_steps} | {r.latency_ms:.1f} | {r.estimated_cost_cny:.6f} | **{verdict}** |"
        )

    lines.extend(
        [
            "",
            "## 4. 工程边界与后续演进（W53 衔接）",
            "",
            "- **已知边界**：`GroundedClaim` 强校验“是否调用对应工具 + 制度引文原文子串”，不对工具返回数字与自然语言转述做易碎正则强匹；高危硬红线已通过 `safe_terminate` 确定性短路彻底隔离 LLM 改写。",
            "- **W53 演进**：将 `JsonLedgerClient` 无缝替换为 `HttpLedgerClient`（对接 Spring Boot 模拟 ERP，透传 `X-Trace-Id`），复用本套 14 题评测集一键回归验证跨服务零回归。",
            "",
        ]
    )
    return "\n".join(lines)
