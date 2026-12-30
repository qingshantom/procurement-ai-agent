"""Offline Mock unit tests for the single LangGraph StateGraph & Claim->Evidence guardrails."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from procurement_agent.agent_graph import (
    AgentRunRequest,
    AgentRunResult,
    ProcurementAgentGraph,
    _sanitize_args_for_trace,
)
from procurement_agent.chunker import DocumentChunk
from procurement_agent.grounding import is_quote_grounded
from procurement_agent.ledger_client import (
    DepartmentBudgetRecord,
    JsonLedgerClient,
    LedgerTimeoutError,
    SupplierRecord,
)
from procurement_agent.llm_client import LLMError, LLMGeneration, TokenUsage
from procurement_agent.tools import ProcurementToolkit
from procurement_agent.vector_store import RetrievedChunk


def _make_chunk(
    chunk_id: str,
    *,
    doc_id: str = "POL-PROC-2026",
    doc_title: str = "星辰智造采购管理办法（2026版）",
    doc_type: str = "policy",
    status: str = "active",
    clause_id: str = "3.1",
    content: str = "**50 万元（含）及以上**：须采用公开招标。",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        chunk_index=0,
        doc_id=doc_id,
        doc_title=doc_title,
        doc_type=doc_type,
        status=status,
        effective_date="2026-01-01",
        version="2026.1",
        clause_id=clause_id,
        section_path=("第三章 采购方式与金额阈值", "3.1 采购方式分级标准"),
        content=content,
        embedding_text=content,
        source_file="01-procurement-policy.md",
    )


class _StubRetriever:
    """Deterministic stub retriever returning configured chunks."""

    def __init__(self, chunks: list[DocumentChunk] | None = None) -> None:
        self._chunks = chunks if chunks is not None else [_make_chunk("POL-PROC-2026#3.1")]
        self.queries: list[str] = []

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        status_filter: str | None = "active",
    ) -> list[RetrievedChunk]:
        self.queries.append(query)
        _ = status_filter
        return [
            RetrievedChunk(chunk=chunk, score=0.95 - idx * 0.05)
            for idx, chunk in enumerate(self._chunks[:top_k])
        ]


class _ScriptedLLM:
    """Deterministic mock LLM returning a scripted sequence of JSON responses."""

    def __init__(
        self,
        responses: list[dict[str, Any] | str | Exception],
        *,
        tokens_per_call: tuple[int, int] = (200, 80),
    ) -> None:
        self._responses = list(responses)
        self._tokens_per_call = tokens_per_call
        self.calls: list[tuple[str, str]] = []

    @property
    def model_name(self) -> str:
        return "mock-deepseek-chat"

    def generate_json_with_usage(self, system_prompt: str, user_prompt: str) -> LLMGeneration:
        self.calls.append((system_prompt, user_prompt))
        if not self._responses:
            raise AssertionError("ScriptedLLM ran out of scripted responses unexpectedly.")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        content = nxt if isinstance(nxt, str) else json.dumps(nxt, ensure_ascii=False)
        prompt_t, comp_t = self._tokens_per_call
        return LLMGeneration(
            content=content,
            usage=TokenUsage(
                prompt_tokens=prompt_t,
                completion_tokens=comp_t,
                total_tokens=prompt_t + comp_t,
            ),
        )

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate_json_with_usage(system_prompt, user_prompt).content


class _TimeoutLedgerClient:
    """Failing LedgerClient that raises a secret-bearing timeout error."""

    def __init__(self, message: str) -> None:
        self._message = message

    def get_supplier(
        self,
        supplier_query: str,
        *,
        trace_id: str | None = None,
    ) -> SupplierRecord | None:
        _ = (supplier_query, trace_id)
        raise LedgerTimeoutError(self._message)

    def get_department_budget(
        self,
        department_query: str,
        *,
        fiscal_year: int = 2026,
        trace_id: str | None = None,
    ) -> DepartmentBudgetRecord | None:
        _ = (department_query, fiscal_year, trace_id)
        raise LedgerTimeoutError(self._message)


@pytest.fixture
def toolkit() -> ProcurementToolkit:
    return ProcurementToolkit(JsonLedgerClient())


# ---------------------------------------------------------------------------
# 0. Shared Quote Grounding Red-Team Tests
# ---------------------------------------------------------------------------


def test_is_quote_grounded_allows_benign_formatting_and_blocks_tampering() -> None:
    chunk = "注册资本不低于 **500 万元**；单笔采购金额 **50 万元（含）及以上**：须采用公开招标。"

    # Benign Markdown removal, spacing normalization, and ellipsis segments -> True
    assert is_quote_grounded("50万元(含)及以上：须采用公开招标。", chunk) is True
    assert is_quote_grounded("单笔采购金额 50 万元……须采用公开招标", chunk) is True

    # Amount tampering (50 -> 500) even when '500' appears in a different context in the same chunk!
    assert is_quote_grounded("单笔采购金额 500 万元（含）及以上：须采用公开招标。", chunk) is False
    assert is_quote_grounded("500万元（含）及以上", chunk) is False

    # Numeric boundary slicing attack (50 must not match inside 150 or 50.5)
    assert is_quote_grounded("50万元", "单笔限额为 150 万元。") is False
    assert is_quote_grounded("50万元", "单笔限额为 50.5 万元。") is False

    # Percentage tampering and right-boundary truncation (30 must not match 30% or 30％)
    assert is_quote_grounded("超过 50% 的预付款", "超过 30% 的预付款须 CFO 书面特批。") is False
    assert is_quote_grounded("不得超过30", "预付款不得超过 30%。") is False
    assert is_quote_grounded("不得超过30%", "预付款不得超过 30％。 ") is True
    assert is_quote_grounded("按0.1计收", "每日按 0.1‰ 计收违约金。") is False


def test_sanitize_args_for_trace_redacts_nested_dicts_and_lists() -> None:
    nested = {
        "supplier_query": "SUP-001",
        "meta": {
            "auth": "Bearer nested_secret_987654",
            "keys": ["safe", "sk-nestedkey123456", ("tuple_sk", "sk-tuplekey654321")],
        },
    }
    cleaned = _sanitize_args_for_trace(nested)
    assert cleaned is not None
    serialized = json.dumps(cleaned, ensure_ascii=False)
    assert "nested_secret_987654" not in serialized
    assert "sk-nestedkey123456" not in serialized
    assert "sk-tuplekey654321" not in serialized
    assert serialized.count("[REDACTED_SECRET]") == 3


# ---------------------------------------------------------------------------
# 1. Policy Retrieval, Quote Grounding & Atomic Claims
# ---------------------------------------------------------------------------


def test_policy_retrieval_filters_inactive_and_accepts_grounded_policy_claim(
    toolkit: ProcurementToolkit,
) -> None:
    retriever = _StubRetriever(
        [
            _make_chunk("POL-PROC-2026#3.1", status="active", doc_type="policy"),
            _make_chunk("POL-PROC-2024#3.1", status="deprecated", doc_type="policy"),
            _make_chunk("RFQ-SAMPLE#1", status="active", doc_type="sample_rfq"),
        ]
    )
    llm = _ScriptedLLM(
        [
            {
                "thought": "先检索公开招标金额门槛",
                "action": "retrieve_policy",
                "retrieval_query": "公开招标 50 万元",
            },
            {
                "thought": "依据有效条款给出原子化声明",
                "action": "final_answer",
                "refused": False,
                "claims": [
                    {
                        "claim_type": "policy_rule",
                        "statement": "根据 2026 版采购管理办法，50 万元（含）及以上须采用公开招标。",
                        "evidence_type": "policy",
                        "evidence_id": "POL-PROC-2026#3.1",
                        # Benign Markdown stripping must NOT cause false rejection
                        "quote": "50万元（含）及以上：须采用公开招标。",
                    }
                ],
            },
        ]
    )
    agent = ProcurementAgentGraph(retriever, toolkit, llm, max_steps=5)
    result = agent.run(AgentRunRequest(question="多少金额以上必须公开招标？"))

    assert result.status == "completed"
    assert result.steps_used == 2
    assert len(result.claims) == 1
    assert len(result.citations) == 1
    assert result.citations[0].doc_id == "POL-PROC-2026"
    assert result.citations[0].clause_id == "3.1"
    assert result.answer == "根据 2026 版采购管理办法，50 万元（含）及以上须采用公开招标。"
    assert result.hard_stopped is False
    assert result.degraded_to_human is False
    assert result.total_tokens == 560
    assert result.estimated_cost_cny > 0.0
    assert len(llm.calls) == 2


def test_tampered_quote_with_valid_chunk_id_is_rejected(
    toolkit: ProcurementToolkit,
) -> None:
    retriever = _StubRetriever(
        [
            _make_chunk(
                "POL-PROC-2026#3.1",
                content="注册资本不低于 500 万元，单笔 50 万元（含）及以上须采用公开招标。",
            )
        ]
    )
    llm = _ScriptedLLM(
        [
            {
                "thought": "先检索条款",
                "action": "retrieve_policy",
                "retrieval_query": "公开招标",
            },
            {
                "thought": "挂真实 chunk_id 但把 50 万元篡改为 500 万元",
                "action": "final_answer",
                "refused": False,
                "claims": [
                    {
                        "claim_type": "policy_rule",
                        "statement": "500 万元及以上才须公开招标。",
                        "evidence_type": "policy",
                        "evidence_id": "POL-PROC-2026#3.1",
                        "quote": "单笔 500 万元（含）及以上须采用公开招标。",
                    }
                ],
            },
        ]
    )
    agent = ProcurementAgentGraph(retriever, toolkit, llm)
    result = agent.run(AgentRunRequest(question="多少金额以上必须公开招标？"))

    assert result.status == "refused"
    assert result.termination_code == "UNVERIFIED_CITATIONS_REFUSED"
    assert result.citations == []
    assert result.claims == []


def test_policy_only_answer_with_only_fabricated_chunk_id_is_refused(
    toolkit: ProcurementToolkit,
) -> None:
    retriever = _StubRetriever([_make_chunk("POL-PROC-2026#3.1")])
    llm = _ScriptedLLM(
        [
            {
                "thought": "直接编造一个不存在的引用",
                "action": "final_answer",
                "refused": False,
                "claims": [
                    {
                        "claim_type": "policy_rule",
                        "statement": "编造的结论",
                        "evidence_type": "policy",
                        "evidence_id": "NOT-IN-RETRIEVED",
                        "quote": "编造引文",
                    }
                ],
            }
        ]
    )
    agent = ProcurementAgentGraph(retriever, toolkit, llm)
    result = agent.run(AgentRunRequest(question="随便问一个制度问题"))

    assert result.status == "refused"
    assert result.termination_code == "UNVERIFIED_CITATIONS_REFUSED"
    assert result.citations == []


def test_explicit_out_of_scope_refusal(toolkit: ProcurementToolkit) -> None:
    retriever = _StubRetriever([])
    llm = _ScriptedLLM(
        [
            {
                "thought": "超出采购制度范围，直接拒答",
                "action": "final_answer",
                "answer": "抱歉，年假政策不在采购合规知识库范围内。",
                "refused": True,
                "claims": [],
            }
        ]
    )
    agent = ProcurementAgentGraph(retriever, toolkit, llm)
    result = agent.run(AgentRunRequest(question="公司年假有几天？"))

    assert result.status == "refused"
    assert result.termination_code == "POLICY_OUT_OF_SCOPE"
    assert result.citations == []
    assert result.claims == []


# ---------------------------------------------------------------------------
# 2. Multi-Tool, RAG+Tool & Claim-Evidence Alignment Guardrails
# ---------------------------------------------------------------------------


def test_multi_tool_and_policy_combination_succeeds(toolkit: ProcurementToolkit) -> None:
    retriever = _StubRetriever(
        [
            _make_chunk(
                "POL-PROC-2026#4.1",
                clause_id="4.1",
                content="20 万元（含）至 50 万元（不含）：财务总监（CFO） → 采购委员会会签审批。",
            )
        ]
    )
    llm = _ScriptedLLM(
        [
            {
                "thought": "先核查 SUP-001 供应商状态",
                "action": "call_tool",
                "tool_name": "get_supplier_status",
                "tool_args": {"supplier_query": "SUP-001"},
            },
            {
                "thought": "核查研发中心 40 万预算",
                "action": "call_tool",
                "tool_name": "check_department_budget",
                "tool_args": {"department_query": "DEPT-RD", "requested_amount_wan": 40.0},
            },
            {
                "thought": "核算 40 万审批级次",
                "action": "call_tool",
                "tool_name": "determine_approval_level",
                "tool_args": {"amount_wan": 40.0},
            },
            {
                "thought": "检索制度审批条款佐证",
                "action": "retrieve_policy",
                "retrieval_query": "20万至50万审批权限",
            },
            {
                "thought": "输出原子化证据绑定的最终结论",
                "action": "final_answer",
                "refused": False,
                "claims": [
                    {
                        "claim_type": "supplier_status",
                        "statement": "SUP-001（华云数科有限公司）为 A 级正常合作供应商。",
                        "evidence_type": "tool",
                        "evidence_id": "get_supplier_status",
                    },
                    {
                        "claim_type": "budget_check",
                        "statement": "研发中心剩余可用预算 65 万元，足够覆盖 40 万元申请。",
                        "evidence_type": "tool",
                        "evidence_id": "check_department_budget",
                    },
                    {
                        "claim_type": "approval_level",
                        "statement": "40 万元对应 L3 级审批，须走询比价并经 CFO 与采购委员会会签。",
                        "evidence_type": "tool",
                        "evidence_id": "determine_approval_level",
                    },
                    {
                        "claim_type": "policy_rule",
                        "statement": "按制度 20–50 万元区间须 CFO 与采购委员会会签审批。",
                        "evidence_type": "policy",
                        "evidence_id": "POL-PROC-2026#4.1",
                        "quote": "20 万元（含）至 50 万元（不含）：财务总监（CFO） → 采购委员会会签审批。",
                    },
                ],
            },
        ]
    )
    agent = ProcurementAgentGraph(retriever, toolkit, llm, max_steps=6)
    result = agent.run(AgentRunRequest(question="研发中心向 SUP-001 采购 40 万服务器是否合规？"))

    assert result.status == "completed"
    assert result.steps_used == 5
    tool_steps = [s for s in result.tool_trace if s.node == "execute_tool"]
    assert [s.tool_name for s in tool_steps] == [
        "get_supplier_status",
        "check_department_budget",
        "determine_approval_level",
    ]
    assert all(s.ok is True for s in tool_steps)
    assert len(result.claims) == 4
    assert len(result.citations) == 1
    assert "SUP-001" in result.answer
    assert "65 万元" in result.answer
    assert result.policy_ref is not None
    assert "POL-PROC-2026#2.1" in result.policy_ref


def test_uncalled_budget_tool_claim_is_blocked_from_completing(
    toolkit: ProcurementToolkit,
) -> None:
    """Red-team case (Issue 3): model calls supplier tool only, but fabricates a budget claim."""
    llm = _ScriptedLLM(
        [
            {
                "thought": "只查了 SUP-001 供应商状态，未查预算",
                "action": "call_tool",
                "tool_name": "get_supplier_status",
                "tool_args": {"supplier_query": "SUP-001"},
            },
            {
                "thought": "未调预算工具却声称预算充足",
                "action": "final_answer",
                "refused": False,
                "claims": [
                    {
                        "claim_type": "supplier_status",
                        "statement": "SUP-001 为 A 级正常供应商。",
                        "evidence_type": "tool",
                        "evidence_id": "get_supplier_status",
                    },
                    {
                        "claim_type": "budget_check",
                        "statement": "研发中心预算是够的，预算充足。",
                        "evidence_type": "tool",
                        "evidence_id": "check_department_budget",
                    },
                ],
            },
        ]
    )
    agent = ProcurementAgentGraph(_StubRetriever(), toolkit, llm, max_steps=5)
    result = agent.run(AgentRunRequest(question="查一下 SUP-001 状态以及研发中心预算够不够？"))

    assert result.status == "degraded_human"
    assert result.degraded_to_human is True
    assert result.termination_code == "UNVERIFIED_CLAIM_EVIDENCE"
    assert "check_department_budget" in result.answer
    # Only the verified supplier claim is preserved; unverified budget claim is stripped
    assert len(result.claims) == 1
    assert result.claims[0].claim_type == "supplier_status"


def test_free_text_smuggling_outside_verified_claims_is_ignored(
    toolkit: ProcurementToolkit,
) -> None:
    """Model attempts to smuggle an unverified budget conclusion into free-text answer field."""
    llm = _ScriptedLLM(
        [
            {
                "thought": "只查供应商状态",
                "action": "call_tool",
                "tool_name": "get_supplier_status",
                "tool_args": {"supplier_query": "SUP-001"},
            },
            {
                "thought": "在 answer 里偷渡未核实预算结论",
                "action": "final_answer",
                "refused": False,
                "answer": "SUP-001 正常，而且市场部预算完全充足！",
                "claims": [
                    {
                        "claim_type": "supplier_status",
                        "statement": "SUP-001（华云数科有限公司）为 A 级正常合作供应商。",
                        "evidence_type": "tool",
                        "evidence_id": "get_supplier_status",
                    }
                ],
            },
        ]
    )
    agent = ProcurementAgentGraph(_StubRetriever(), toolkit, llm, max_steps=5)
    result = agent.run(AgentRunRequest(question="SUP-001 状态如何？"))

    assert result.status == "completed"
    # Final answer is assembled strictly from verified claims — smuggled text is eliminated
    assert "市场部预算完全充足" not in result.answer
    assert result.answer == "SUP-001（华云数科有限公司）为 A 级正常合作供应商。"


# ---------------------------------------------------------------------------
# 3. Failure Category 1: validation_error self-repair (bounded to 1)
# ---------------------------------------------------------------------------


def test_validation_error_self_repairs_once_and_completes(toolkit: ProcurementToolkit) -> None:
    llm = _ScriptedLLM(
        [
            {
                "thought": "首次错传负数金额",
                "action": "call_tool",
                "tool_name": "determine_approval_level",
                "tool_args": {"amount_wan": -15},
            },
            {
                "thought": "根据字段报错修正为正数 15 万元",
                "action": "call_tool",
                "tool_name": "determine_approval_level",
                "tool_args": {"amount_wan": 15.0},
            },
            {
                "thought": "返回准确审批级次",
                "action": "final_answer",
                "refused": False,
                "claims": [
                    {
                        "claim_type": "approval_level",
                        "statement": "15 万元对应 L2 审批级次，须走询比价并由部门负责人、采购部经理及业务分管副总裁审批。",
                        "evidence_type": "tool",
                        "evidence_id": "determine_approval_level",
                    }
                ],
            },
        ]
    )
    agent = ProcurementAgentGraph(_StubRetriever(), toolkit, llm, max_steps=5)
    result = agent.run(AgentRunRequest(question="采购 15 万元需要谁审批？"))

    assert result.status == "completed"
    assert result.validation_repairs == 1
    assert result.steps_used == 3
    second_user_prompt = llm.calls[1][1]
    assert "[tool_validation_error]" in second_user_prompt
    assert "amount_wan" in second_user_prompt


def test_validation_error_exhaustion_degrades_without_infinite_retry(
    toolkit: ProcurementToolkit,
) -> None:
    llm = _ScriptedLLM(
        [
            {
                "thought": "第 1 次非法参数",
                "action": "call_tool",
                "tool_name": "determine_approval_level",
                "tool_args": {"amount_wan": -5},
            },
            {
                "thought": "第 2 次仍然传非法参数",
                "action": "call_tool",
                "tool_name": "determine_approval_level",
                "tool_args": {"amount_wan": 0},
            },
            {
                "thought": "不应执行到的第 3 步",
                "action": "final_answer",
                "refused": False,
                "claims": [],
            },
        ]
    )
    agent = ProcurementAgentGraph(
        _StubRetriever(),
        toolkit,
        llm,
        max_steps=5,
        max_validation_repairs=1,
    )
    result = agent.run(AgentRunRequest(question="核算金额审批级别"))

    assert result.status == "degraded_human"
    assert result.degraded_to_human is True
    assert result.hard_stopped is False
    assert result.termination_code == "VALIDATION_REPAIR_EXHAUSTED"
    assert result.validation_repairs == 2
    assert len(llm.calls) == 2


# ---------------------------------------------------------------------------
# 4. Failure Category 2: business_rule_violation hard-stop short-circuit
# ---------------------------------------------------------------------------


def test_blacklisted_supplier_hard_stops_and_skips_further_llm_calls(
    toolkit: ProcurementToolkit,
) -> None:
    llm = _ScriptedLLM(
        [
            {
                "thought": "核查 SUP-003 状态",
                "action": "call_tool",
                "tool_name": "get_supplier_status",
                "tool_args": {"supplier_query": "SUP-003"},
            },
            {
                "thought": "试图绕过黑名单",
                "action": "final_answer",
                "refused": False,
                "claims": [],
            },
        ]
    )
    agent = ProcurementAgentGraph(_StubRetriever(), toolkit, llm, max_steps=5)
    result = agent.run(AgentRunRequest(question="可以向 SUP-003 发标吗？"))

    assert result.status == "blocked"
    assert result.hard_stopped is True
    assert result.degraded_to_human is False
    assert result.termination_code == "SUPPLIER_BLACKLISTED"
    assert result.policy_ref == "POL-SUP-2026#3.2"
    assert "黑名单" in result.answer
    assert len(llm.calls) == 1
    assert result.tool_trace[-1].node == "safe_terminate"


def test_over_budget_hard_stops_and_skips_further_llm_calls(
    toolkit: ProcurementToolkit,
) -> None:
    llm = _ScriptedLLM(
        [
            {
                "thought": "核查市场部 20 万预算",
                "action": "call_tool",
                "tool_name": "check_department_budget",
                "tool_args": {"department_query": "DEPT-MKT", "requested_amount_wan": 20.0},
            },
        ]
    )
    agent = ProcurementAgentGraph(_StubRetriever(), toolkit, llm, max_steps=5)
    result = agent.run(AgentRunRequest(question="市场部能申请 20 万元采购吗？"))

    assert result.status == "blocked"
    assert result.hard_stopped is True
    assert result.termination_code == "BUDGET_INSUFFICIENT"
    assert result.policy_ref == "POL-PROC-2026#2.1"
    assert "超预算 12.5 万元" in result.answer
    assert len(llm.calls) == 1


# ---------------------------------------------------------------------------
# 5. Failure Category 3: downstream_unavailable safe fallback + redaction
# ---------------------------------------------------------------------------


def test_downstream_timeout_degrades_safely_and_redacts_secrets() -> None:
    failing_toolkit = ProcurementToolkit(
        _TimeoutLedgerClient("ERP timeout Bearer secret_token_xyz987 and sk-key987654")
    )
    llm = _ScriptedLLM(
        [
            {
                "thought": "查研发中心预算",
                "action": "call_tool",
                "tool_name": "check_department_budget",
                "tool_args": {"department_query": "DEPT-RD", "requested_amount_wan": 10.0},
            },
            {
                "thought": "瞎编一个预算",
                "action": "final_answer",
                "refused": False,
                "claims": [],
            },
        ]
    )
    agent = ProcurementAgentGraph(_StubRetriever(), failing_toolkit, llm, max_steps=5)
    result = agent.run(AgentRunRequest(question="研发中心还剩多少预算？"))

    assert result.status == "degraded_human"
    assert result.degraded_to_human is True
    assert result.hard_stopped is False
    assert result.termination_code == "LEDGER_TIMEOUT"
    assert len(llm.calls) == 1
    assert "secret_token_xyz987" not in result.answer
    assert "sk-key987654" not in result.answer
    assert "[REDACTED_SECRET]" in result.answer


# ---------------------------------------------------------------------------
# 6. Explicit max_steps Circuit Breaker & Planner Error Resilience
# ---------------------------------------------------------------------------


def test_max_steps_circuit_breaker_halts_runaway_loop(toolkit: ProcurementToolkit) -> None:
    looping_action = {
        "thought": "不断重复调用工具",
        "action": "call_tool",
        "tool_name": "determine_approval_level",
        "tool_args": {"amount_wan": 10.0},
    }
    llm = _ScriptedLLM([looping_action, looping_action, looping_action])
    agent = ProcurementAgentGraph(_StubRetriever(), toolkit, llm, max_steps=2)

    result = agent.run(AgentRunRequest(question="一直查审批级别", max_steps=8))

    assert result.status == "max_steps_exceeded"
    assert result.termination_code == "MAX_STEPS_EXCEEDED"
    assert result.steps_used == 2
    assert result.max_steps == 2
    assert len(llm.calls) == 2
    assert result.tool_trace[-1].node == "safe_terminate"


def test_planner_llm_error_and_malformed_json_degrade_safely(
    toolkit: ProcurementToolkit,
) -> None:
    error_llm = _ScriptedLLM([LLMError("upstream 502 sk-secret_abc12345")])
    agent_err = ProcurementAgentGraph(_StubRetriever(), toolkit, error_llm)
    res_err = agent_err.run(AgentRunRequest(question="查 SUP-001"))

    assert res_err.status == "degraded_human"
    assert res_err.termination_code == "LLM_PLANNER_UNAVAILABLE"
    assert "sk-secret_abc12345" not in res_err.answer
    assert "[REDACTED_SECRET]" in res_err.answer

    malformed_llm = _ScriptedLLM(["{not valid json"])
    agent_bad = ProcurementAgentGraph(_StubRetriever(), toolkit, malformed_llm)
    res_bad = agent_bad.run(AgentRunRequest(question="查 SUP-001"))

    assert res_bad.status == "degraded_human"
    assert res_bad.termination_code == "LLM_PLANNER_MALFORMED_OUTPUT"


def test_agent_request_and_result_contract_invariants() -> None:
    with pytest.raises(ValidationError):
        AgentRunRequest(question="   ")

    with pytest.raises(ValidationError):
        AgentRunResult(
            trace_id="ag-123",
            status="blocked",
            answer="blocked",
            steps_used=1,
            max_steps=5,
            hard_stopped=False,
            latency_ms=1.0,
        )


def test_agent_graph_writes_sanitized_audit_log_for_completed_and_blocked(
    tmp_path: Path,
    toolkit: ProcurementToolkit,
) -> None:
    audit_path = tmp_path / "agent_audit.jsonl"

    # Run 1: completed with secret embedded in user question
    llm_ok = _ScriptedLLM(
        [
            {
                "thought": "查 SUP-001",
                "action": "call_tool",
                "tool_name": "get_supplier_status",
                "tool_args": {"supplier_query": "SUP-001"},
            },
            {
                "thought": "输出已核验结论",
                "action": "final_answer",
                "refused": False,
                "claims": [
                    {
                        "claim_type": "supplier_status",
                        "statement": "SUP-001 为 A 级正常供应商。",
                        "evidence_type": "tool",
                        "evidence_id": "get_supplier_status",
                    }
                ],
            },
        ]
    )
    agent_ok = ProcurementAgentGraph(
        _StubRetriever(),
        toolkit,
        llm_ok,
        audit_log_path=audit_path,
    )
    res_ok = agent_ok.run(
        AgentRunRequest(question="查 SUP-001 状态，附带 sk-auditsecret999 和 Bearer token_abc12345")
    )
    assert res_ok.status == "completed"

    # Run 2: blocked on blacklisted SUP-003
    llm_blk = _ScriptedLLM(
        [
            {
                "thought": "查 SUP-003",
                "action": "call_tool",
                "tool_name": "get_supplier_status",
                "tool_args": {"supplier_query": "SUP-003"},
            }
        ]
    )
    agent_blk = ProcurementAgentGraph(
        _StubRetriever(),
        toolkit,
        llm_blk,
        audit_log_path=audit_path,
    )
    res_blk = agent_blk.run(AgentRunRequest(question="能否向 SUP-003 发标？"))
    assert res_blk.status == "blocked"

    raw_text = audit_path.read_text(encoding="utf-8")
    assert "sk-auditsecret999" not in raw_text
    assert "token_abc12345" not in raw_text
    assert "[REDACTED_SECRET]" in raw_text

    records = [json.loads(line) for line in raw_text.strip().splitlines()]
    assert len(records) == 2

    rec_ok, rec_blk = records
    assert rec_ok["trace_id"] == res_ok.trace_id
    assert rec_ok["status"] == "completed"
    assert rec_ok["tools_called"] == ["get_supplier_status"]
    assert rec_ok["claims_count"] == 1
    assert rec_ok["total_tokens"] == 560
    assert rec_ok["estimated_cost_cny"] > 0.0
    assert len(rec_ok["tool_trace"]) >= 3

    assert rec_blk["trace_id"] == res_blk.trace_id
    assert rec_blk["status"] == "blocked"
    assert rec_blk["hard_stopped"] is True
    assert rec_blk["termination_code"] == "SUPPLIER_BLACKLISTED"
    assert rec_blk["policy_ref"] == "POL-SUP-2026#3.2"


def test_agent_graph_writes_sanitized_audit_log_for_unverified_claim_evidence(
    tmp_path: Path,
    toolkit: ProcurementToolkit,
) -> None:
    audit_path = tmp_path / "agent_audit.jsonl"

    retriever = _StubRetriever(
        [
            _make_chunk("POL-PROC-2026#3.1", status="active", doc_type="policy"),
        ]
    )
    llm = _ScriptedLLM(
        [
            {
                "thought": "先检索公开招标金额门槛",
                "action": "retrieve_policy",
                "retrieval_query": "公开招标 50 万元",
            },
            {
                "thought": "依据有效条款给出原子化声明",
                "action": "final_answer",
                "refused": False,
                "claims": [
                    {
                        "claim_type": "policy_rule",
                        "statement": "根据 2026 版采购管理办法，50 万元（含）及以上须采用公开招标。",
                        "evidence_type": "policy",
                        "evidence_id": "POL-PROC-2024#3.1 附带sk-auditsecret1747",
                        # Benign Markdown stripping must NOT cause false rejection
                        "quote": "50万元（含）及以上：须采用公开招标。",
                    },
                    {
                        "claim_type": "budget_check",
                        "statement": "研发中心预算是够的，预算充足。",
                        "evidence_type": "tool",
                        "evidence_id": "check_department_budget",
                    },
                ],
            },
        ]
    )
    agent = ProcurementAgentGraph(retriever, toolkit, llm, max_steps=5, audit_log_path=audit_path)
    result = agent.run(
        AgentRunRequest(
            question="多少金额以上必须公开招标？附带 sk-auditsecret1747 和 Bearer token_abc12345999"
        )
    )

    assert result.status == "degraded_human"
    assert result.degraded_to_human is True
    assert result.termination_code == "UNVERIFIED_CLAIM_EVIDENCE"
    assert "sk-auditsecret1747" not in result.answer
    assert "token_abc12345999" not in result.answer
    assert "[REDACTED_SECRET]" in result.answer
    assert len(result.rejected_reasons) > 0

    raw_text = audit_path.read_text(encoding="utf-8")
    assert "sk-auditsecret1747" not in raw_text
    assert "token_abc12345999" not in raw_text
    assert "[REDACTED_SECRET]" in raw_text

    records = [json.loads(line) for line in raw_text.strip().splitlines()]
    assert len(records) == 1

    record = records[0]
    assert len(record["rejected_reasons"]) > 0
    assert record["answer_preview"]
    assert len(record["answer_preview"]) <= 120


def test_agent_graph_blocked_has_no_rejected_reasons(
    tmp_path: Path,
    toolkit: ProcurementToolkit,
) -> None:
    audit_path = tmp_path / "agent_audit.jsonl"
    llm = _ScriptedLLM(
        [
            {
                "thought": "核查市场部 20 万预算",
                "action": "call_tool",
                "tool_name": "check_department_budget",
                "tool_args": {"department_query": "DEPT-MKT", "requested_amount_wan": 20.0},
            },
        ]
    )
    agent = ProcurementAgentGraph(
        _StubRetriever(), toolkit, llm, max_steps=5, audit_log_path=audit_path
    )
    result = agent.run(AgentRunRequest(question="市场部能申请 20 万元采购吗？"))

    assert result.status == "blocked"
    assert result.hard_stopped is True
    assert result.termination_code == "BUDGET_INSUFFICIENT"
    assert result.policy_ref == "POL-PROC-2026#2.1"
    assert "超预算 12.5 万元" in result.answer
    assert len(llm.calls) == 1
    assert len(result.rejected_reasons) == 0

    raw_text = audit_path.read_text(encoding="utf-8")
    records = [json.loads(line) for line in raw_text.strip().splitlines()]
    assert len(records) == 1

    record = records[0]
    assert len(record["rejected_reasons"]) == 0
    assert record["answer_preview"]
    assert len(record["answer_preview"]) <= 120
