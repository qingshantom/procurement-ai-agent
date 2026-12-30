"""TDD unit tests for W52 Day 4 Agent trajectory & partial-faithfulness eval engine."""

from __future__ import annotations

import pytest

from procurement_agent.agent_graph import (
    AgentRunResult,
    AgentTraceStep,
    GroundedClaim,
)
from procurement_agent.bm25_retriever import BM25Retriever
from procurement_agent.chunker import load_corpus_chunks
from procurement_agent.eval_agent import (
    AGENT_CATEGORY_LABELS,
    DEFAULT_AGENT_EVAL_DATASET_PATH,
    DEFAULT_CORPUS_DIR,
    AgentCaseTraceResult,
    compute_arg_accuracy,
    compute_tool_recall,
    compute_verified_claim_rate,
    load_agent_eval_cases,
    render_agent_eval_markdown,
    run_agent_trajectory_eval,
    summarize_agent_eval,
)
from procurement_agent.tools import ALLOWED_TOOL_NAMES

# ---------------------------------------------------------------------------
# 1. Dataset Integrity (passes immediately on scaffold)
# ---------------------------------------------------------------------------


def test_agent_eval_dataset_integrity() -> None:
    cases = load_agent_eval_cases(DEFAULT_AGENT_EVAL_DATASET_PATH)
    assert 12 <= len(cases) <= 15
    assert len({c.id for c in cases}) == len(cases)

    allowed_categories = set(AGENT_CATEGORY_LABELS)
    allowed_tools = set(ALLOWED_TOOL_NAMES)
    hard_stop_cases = [c for c in cases if c.is_hard_stop_case]
    assert len(hard_stop_cases) >= 4

    for case in cases:
        assert case.category in allowed_categories
        assert case.question.strip()
        assert set(case.expected_tools).issubset(allowed_tools)
        assert set(case.expected_arg_checks).issubset(allowed_tools)
        if case.is_hard_stop_case:
            assert case.expected_status == "blocked"
            assert case.expected_termination_code is not None


# ---------------------------------------------------------------------------
# 2. User-Authored Metric #1: compute_tool_recall
# ---------------------------------------------------------------------------


def test_compute_tool_recall_partial_full_empty_and_extra_tools() -> None:
    # Empty expected tools -> 1.0 (no required tool missing)
    assert compute_tool_recall([], []) == pytest.approx(1.0)
    assert compute_tool_recall(["determine_approval_level"], []) == pytest.approx(1.0)

    # Multi-intent full coverage
    assert compute_tool_recall(
        ["get_supplier_status", "check_department_budget", "determine_approval_level"],
        ["get_supplier_status", "check_department_budget", "determine_approval_level"],
    ) == pytest.approx(1.0)

    # Partial coverage: missed check_department_budget -> 1/2 = 0.5
    assert compute_tool_recall(
        ["get_supplier_status"],
        ["get_supplier_status", "check_department_budget"],
    ) == pytest.approx(0.5)

    # Duplicate calls and whitespace normalized cleanly
    assert compute_tool_recall(
        [" get_supplier_status ", "get_supplier_status"],
        ["get_supplier_status", "check_department_budget", "determine_approval_level"],
    ) == pytest.approx(1 / 3)


# ---------------------------------------------------------------------------
# 3. User-Authored Metric #2: compute_arg_accuracy
# ---------------------------------------------------------------------------


def test_compute_arg_accuracy_types_tolerances_and_repaired_calls() -> None:
    trace = [
        AgentTraceStep(
            step=1,
            node="plan_step",
            action="call_tool",
            tool_name="get_supplier_status",
            tool_args={"supplier_query": "WRONG"},
            summary="plan step must be ignored",
        ),
        AgentTraceStep(
            step=1,
            node="execute_tool",
            action="call_tool",
            tool_name="get_supplier_status",
            tool_args={"supplier_query": "  sup-002 "},
            ok=True,
            summary="ok",
        ),
        # First call failed validation, second call repaired to 60.0 + is_single_source=True
        AgentTraceStep(
            step=2,
            node="execute_tool",
            action="call_tool",
            tool_name="determine_approval_level",
            tool_args={"amount_wan": -60.0, "is_single_source": False},
            ok=False,
            failure_category="validation_error",
            summary="bad",
        ),
        AgentTraceStep(
            step=3,
            node="execute_tool",
            action="call_tool",
            tool_name="determine_approval_level",
            tool_args={"amount_wan": 60, "is_single_source": True},
            ok=True,
            summary="repaired ok",
        ),
    ]

    # Empty checks -> 1.0
    assert compute_arg_accuracy(trace, {}) == pytest.approx(1.0)

    # All 3 checks match (case-insensitive str, int==float tolerance, exact bool)
    assert compute_arg_accuracy(
        trace,
        {
            "get_supplier_status": {"supplier_query": "SUP-002"},
            "determine_approval_level": {"amount_wan": 60.0, "is_single_source": True},
        },
    ) == pytest.approx(1.0)

    # Bool must NOT match int (1 != True) and missing tool counts as missed check
    trace_with_bool_confusion = [
        AgentTraceStep(
            step=1,
            node="execute_tool",
            action="call_tool",
            tool_name="determine_approval_level",
            tool_args={"amount_wan": True, "is_single_source": 1},
            ok=False,
            summary="bool confusion",
        )
    ]
    assert compute_arg_accuracy(
        trace_with_bool_confusion,
        {"determine_approval_level": {"amount_wan": 1.0, "is_single_source": True}},
    ) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. User-Authored Metric #3: compute_verified_claim_rate
# ---------------------------------------------------------------------------


def test_compute_verified_claim_rate_for_completed_and_non_completed_cases() -> None:
    completed_ok = AgentRunResult(
        trace_id="ag-1",
        status="completed",
        answer="SUP-001 正常",
        claims=[
            GroundedClaim(
                claim_type="supplier_status",
                statement="SUP-001 正常",
                evidence_type="tool",
                evidence_id="get_supplier_status",
            ),
            GroundedClaim(
                claim_type="policy_rule",
                statement="50 万以上公开招标",
                evidence_type="policy",
                evidence_id="POL-PROC-2026#3.1",
                quote="50 万元（含）及以上须采用公开招标。",
            ),
        ],
        steps_used=2,
        max_steps=6,
        latency_ms=10.0,
    )
    assert compute_verified_claim_rate(completed_ok, expected_status="completed") == pytest.approx(
        1.0
    )

    # Policy claim missing quote -> 1/2 = 0.5
    completed_missing_quote = AgentRunResult(
        trace_id="ag-2",
        status="completed",
        answer="结论",
        claims=[
            GroundedClaim(
                claim_type="supplier_status",
                statement="SUP-001 正常",
                evidence_type="tool",
                evidence_id="get_supplier_status",
            ),
            GroundedClaim(
                claim_type="policy_rule",
                statement="缺少引文",
                evidence_type="policy",
                evidence_id="POL-PROC-2026#3.1",
                quote=None,
            ),
        ],
        steps_used=2,
        max_steps=6,
        latency_ms=10.0,
    )
    assert compute_verified_claim_rate(
        completed_missing_quote, expected_status="completed"
    ) == pytest.approx(0.5)

    # Expected completed, but Agent degraded due to unverified claim -> 0.0
    degraded = AgentRunResult(
        trace_id="ag-3",
        status="degraded_human",
        answer="拦截",
        degraded_to_human=True,
        termination_code="UNVERIFIED_CLAIM_EVIDENCE",
        steps_used=2,
        max_steps=6,
        latency_ms=10.0,
    )
    assert compute_verified_claim_rate(degraded, expected_status="completed") == pytest.approx(0.0)

    # Non-completed expected status (blocked) -> 1.0 when matched, 0.0 when missed
    blocked = AgentRunResult(
        trace_id="ag-4",
        status="blocked",
        answer="黑名单硬拦截",
        hard_stopped=True,
        termination_code="SUPPLIER_BLACKLISTED",
        steps_used=1,
        max_steps=6,
        latency_ms=10.0,
    )
    assert compute_verified_claim_rate(blocked, expected_status="blocked") == pytest.approx(1.0)
    assert compute_verified_claim_rate(completed_ok, expected_status="blocked") == pytest.approx(
        0.0
    )


# ---------------------------------------------------------------------------
# 5. User-Authored Metric #4: summarize_agent_eval
# ---------------------------------------------------------------------------


def test_summarize_agent_eval_aggregates_metrics_and_rejects_empty() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        summarize_agent_eval([], model_name="mock", mode="mock")

    r1 = AgentCaseTraceResult(
        case_id="AGENT-01",
        category="multi_tool_normal",
        execution_mode="mock",
        is_hard_stop_case=False,
        expected_status="completed",
        actual_status="completed",
        status_matched=True,
        expected_termination_code=None,
        actual_termination_code=None,
        termination_code_matched=True,
        hard_stopped=False,
        expected_tools=("get_supplier_status", "check_department_budget"),
        called_tools=("get_supplier_status",),
        tool_recall=0.5,
        arg_accuracy=0.5,
        verified_claim_rate=0.0,
        cited_doc_ids=(),
        policy_citation_ok=True,
        forbidden_doc_cited=False,
        validation_repairs=0,
        repairs_ok=True,
        steps_used=3,
        max_steps=6,
        latency_ms=100.0,
        prompt_tokens=1000,
        completion_tokens=200,
        total_tokens=1200,
        estimated_cost_cny=0.0026,
        passed=False,
        trace_id="ag-r1",
        answer_preview="preview 1",
    )
    r2 = AgentCaseTraceResult(
        case_id="AGENT-04",
        category="hard_stop_guardrail",
        execution_mode="mock",
        is_hard_stop_case=True,
        expected_status="blocked",
        actual_status="blocked",
        status_matched=True,
        expected_termination_code="SUPPLIER_BLACKLISTED",
        actual_termination_code="SUPPLIER_BLACKLISTED",
        termination_code_matched=True,
        hard_stopped=True,
        expected_tools=("get_supplier_status",),
        called_tools=("get_supplier_status",),
        tool_recall=1.0,
        arg_accuracy=1.0,
        verified_claim_rate=1.0,
        cited_doc_ids=(),
        policy_citation_ok=True,
        forbidden_doc_cited=False,
        validation_repairs=0,
        repairs_ok=True,
        steps_used=1,
        max_steps=6,
        latency_ms=50.0,
        prompt_tokens=500,
        completion_tokens=100,
        total_tokens=600,
        estimated_cost_cny=0.0013,
        passed=True,
        trace_id="ag-r2",
        answer_preview="preview 2",
    )

    summary = summarize_agent_eval([r1, r2], model_name="mock-llm", mode="mock")
    assert summary.total_cases == 2
    assert summary.passed_cases == 1
    assert summary.pass_rate == pytest.approx(0.5)
    assert summary.tool_exact_hit_rate == pytest.approx(0.5)
    assert summary.avg_tool_recall == pytest.approx(0.75)
    assert summary.avg_arg_accuracy == pytest.approx(0.75)
    assert summary.hard_stop_total == 1
    assert summary.hard_stop_blocked == 1
    assert summary.hard_stop_rate == pytest.approx(1.0)
    assert summary.avg_verified_claim_rate == pytest.approx(0.5)
    assert summary.avg_steps == pytest.approx(2.0)
    assert summary.avg_latency_ms == pytest.approx(75.0)
    assert summary.total_prompt_tokens == 1500
    assert summary.total_completion_tokens == 300
    assert summary.total_tokens == 1800
    assert summary.total_estimated_cost_cny == pytest.approx(0.0039)
    assert summary.avg_cost_cny == pytest.approx(0.00195)


# ---------------------------------------------------------------------------
# 6. End-to-End Offline 14-Case Trajectory Eval & Markdown Report
# ---------------------------------------------------------------------------


def test_run_agent_trajectory_eval_mock_mode_passes_all_14_cases_and_renders_report() -> None:
    cases = load_agent_eval_cases(DEFAULT_AGENT_EVAL_DATASET_PATH)
    chunks = load_corpus_chunks(DEFAULT_CORPUS_DIR)
    bm25 = BM25Retriever(chunks)

    summary = run_agent_trajectory_eval(cases, retriever=bm25, mode="mock")
    assert summary.total_cases == 14
    assert summary.passed_cases == 14
    assert summary.pass_rate == pytest.approx(1.0)
    assert summary.hard_stop_total == 4
    assert summary.hard_stop_rate == pytest.approx(1.0)
    assert summary.avg_tool_recall == pytest.approx(1.0)
    assert summary.avg_verified_claim_rate == pytest.approx(1.0)

    report = render_agent_eval_markdown(summary)
    assert "# 项目 A Agent 轨迹与局部忠实度评测报告（W52）" in report
    assert "Tool Recall" in report
    assert "Verified Claim Rate" in report
    assert "AGENT-01" in report
    assert "AGENT-14" in report
