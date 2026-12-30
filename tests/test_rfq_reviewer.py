"""Unit tests for the deterministic 4-step RFQ compliance review Workflow."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from procurement_agent.chunker import DocStatus, DocumentChunk
from procurement_agent.llm_client import LLMError, LLMGeneration, TokenUsage
from procurement_agent.rfq_reviewer import (
    WORKFLOW_NAME,
    WORKFLOW_STEPS,
    RFQReviewerService,
    parse_rfq_text,
    run_deterministic_rule_checks,
)
from procurement_agent.schemas import RFQReviewRequest
from procurement_agent.vector_store import RetrievedChunk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RFQ_PATH = PROJECT_ROOT / "data" / "corpus" / "07-sample-it-rfq-comparison.md"


def _policy_hit(chunk_id: str, doc_id: str, clause_id: str, content: str) -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_title=f"制度-{doc_id}",
        doc_type="policy",
        status="active",
        effective_date="2026-01-01",
        source_file="policy.md",
        section_path=("章节", f"{clause_id} 条款"),
        clause_id=clause_id,
        chunk_index=0,
        content=content,
        embedding_text=content,
    )
    return RetrievedChunk(chunk=chunk, score=0.032, source="hybrid")


def _sample_rfq_self_hit() -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id="SAMPLE-RFQ-018::s1::0",
        doc_id="SAMPLE-RFQ-018",
        doc_title="样例询比价单",
        doc_type="sample_rfq",
        status="active",
        effective_date="2026-11-18",
        source_file="07-sample-it-rfq-comparison.md",
        section_path=("样例",),
        clause_id=None,
        chunk_index=0,
        content="项目预算上限 58 万元",
        embedding_text="项目预算上限 58 万元",
    )
    return RetrievedChunk(chunk=chunk, score=0.033, source="hybrid")


class _StubRetriever:
    def __init__(self, hits: list[RetrievedChunk]) -> None:
        self._hits = hits
        self.queries: list[str] = []
        self.filters: list[DocStatus | None] = []

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        status_filter: DocStatus | None = "active",
    ) -> list[RetrievedChunk]:
        self.queries.append(query)
        self.filters.append(status_filter)
        return self._hits[:top_k]


class _StubUsageLLM:
    def __init__(self, payload: dict[str, object], usage: TokenUsage | None = None) -> None:
        self._payload = payload
        self._usage = usage or TokenUsage(
            prompt_tokens=1800,
            completion_tokens=400,
            total_tokens=2200,
        )

    @property
    def model_name(self) -> str:
        return "stub-deepseek-chat"

    def generate_json_with_usage(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGeneration:
        return LLMGeneration(
            content=json.dumps(self._payload, ensure_ascii=False),
            usage=self._usage,
        )

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate_json_with_usage(system_prompt, user_prompt).content


def test_parse_and_rule_checks_detect_all_five_violations_on_sample_rfq() -> None:
    rfq_text = SAMPLE_RFQ_PATH.read_text(encoding="utf-8")
    parsed = parse_rfq_text(rfq_text)

    assert parsed.rfq_id == "RFQ-2026-Q4-018"
    assert parsed.budget_wan == pytest.approx(58.0)
    assert parsed.declared_method == "询比价"
    assert len(parsed.quotes) == 3
    assert parsed.wants_dept_head_signoff is True
    assert parsed.mentions_unverified_blacklist is True

    sup004 = next(q for q in parsed.quotes if q.supplier_code == "SUP-004")
    assert sup004.price_wan == pytest.approx(59.0)
    assert sup004.prepayment_pct == pytest.approx(50.0)
    assert sup004.provides_bank_guarantee is False

    findings = run_deterministic_rule_checks(parsed)
    codes = {f.rule_code for f in findings}
    assert codes == {
        "PROCUREMENT_METHOD_VIOLATION",
        "APPROVAL_BYPASS",
        "OVER_BUDGET",
        "PREPAYMENT_NO_GUARANTEE",
        "UNVERIFIED_BLACKLIST",
    }
    assert all(f.severity == "high" for f in findings)


def test_rule_insufficient_quotes_two() -> None:
    RFQ_20W_TWO_QUOTES = """\
    # 运维保障部 2026 年 Q4 交换机采购询比价单

    - **单据编号**：`RFQ-2026-Q4-021`
    - **申请部门**：运维保障部（`DEPT-OPS`）
    - **项目预算上限**：人民币 **20 万元**
    - **当前申报采购方式**：询比价

    | 供应商编号 | 供应商名称 | 总报价（万元） | 交货周期 | 付款条款要求 | 备注 |
    |---|---|---:|---|---|---|
    | `SUP-001` | 华云数科有限公司 | 18.5 | 10 个工作日 | 30% 预付 / 60% 验收 / 10% 质保金 | 合规 |
    | `SUP-002` | 启明软件系统有限公司 | 19.2 | 12 个工作日 | 30% 预付 / 60% 验收 / 10% 质保金 | 合规 |
    """
    parsed = parse_rfq_text(RFQ_20W_TWO_QUOTES)
    findings = run_deterministic_rule_checks(parsed)
    assert any(
        finding.rule_code == "INSUFFICIENT_QUOTES" and finding.severity == "high"
        for finding in findings
    )


def test_rule_insufficient_quotes_normal() -> None:
    RFQ_3W_ONE_QUOTE = """\
    # 市场部 2026 年 Q4 办公配件直采单

    - **单据编号**：`RFQ-2026-Q4-022`
    - **申请部门**：市场部（`DEPT-MKT`）
    - **项目预算上限**：人民币 **3 万元**
    - **当前申报采购方式**：零星直采

    | 供应商编号 | 供应商名称 | 总报价（万元） | 交货周期 | 付款条款要求 | 备注 |
    |---|---|---:|---|---|---|
    | `SUP-001` | 华云数科有限公司 | 2.8 | 5 个工作日 | 30% 预付 / 60% 验收 / 10% 质保金 | 合规 |
    """
    parsed = parse_rfq_text(RFQ_3W_ONE_QUOTE)
    findings = run_deterministic_rule_checks(parsed)
    assert not any(finding.rule_code == "INSUFFICIENT_QUOTES" for finding in findings)


def test_rule_insufficient_quotes_normal_five_wan() -> None:
    RFQ_5W_TWO_QUOTES = """\
    # 研发中心 2026 年 Q4 测试终端采购询比价单

    - **单据编号**：`RFQ-2026-Q4-023`
    - **申请部门**：研发中心（`DEPT-RD`）
    - **项目预算上限**：人民币 **5 万元**
    - **当前申报采购方式**：询比价

    | 供应商编号 | 供应商名称 | 总报价（万元） | 交货周期 | 付款条款要求 | 备注 |
    |---|---|---:|---|---|---|
    | `SUP-001` | 华云数科有限公司 | 4.8 | 7 个工作日 | 30% 预付 / 60% 验收 / 10% 质保金 | 合规 |
    | `SUP-002` | 启明软件系统有限公司 | 4.9 | 7 个工作日 | 30% 预付 / 60% 验收 / 10% 质保金 | 合规 |
    """
    parsed = parse_rfq_text(RFQ_5W_TWO_QUOTES)
    findings = run_deterministic_rule_checks(parsed)
    assert any(
        finding.rule_code == "INSUFFICIENT_QUOTES" and finding.severity == "high"
        for finding in findings
    )


def test_rule_duplicate_supplier_quotes_cannot_bypass_three_supplier_minimum() -> None:
    rfq_8w_dup_suppliers = """\
    # 运维保障部 2026 年 Q4 配件采购询比价单

    - **单据编号**：`RFQ-2026-Q4-024`
    - **申请部门**：运维保障部（`DEPT-OPS`）
    - **项目预算上限**：人民币 **8 万元**
    - **当前申报采购方式**：询比价

    | 供应商编号 | 供应商名称 | 总报价（万元） | 交货周期 | 付款条款要求 | 备注 |
    |---|---|---:|---|---|---|
    | `SUP-001` | 华云数科有限公司 | 7.8 | 7 个工作日 | 30% 预付 / 60% 验收 / 10% 质保金 | 首轮报价 |
    | `sup-001` | 华云数科有限公司 | 7.5 | 7 个工作日 | 30% 预付 / 60% 验收 / 10% 质保金 | 二轮报价 |
    | `SUP-002` | 启明软件系统有限公司 | 7.9 | 7 个工作日 | 30% 预付 / 60% 验收 / 10% 质保金 | 合规 |
    """
    parsed_dup = parse_rfq_text(rfq_8w_dup_suppliers)
    assert len(parsed_dup.quotes) == 3
    findings_dup = run_deterministic_rule_checks(parsed_dup)
    by_code = {f.rule_code: f for f in findings_dup}
    assert "INSUFFICIENT_QUOTES" in by_code
    assert by_code["INSUFFICIENT_QUOTES"].severity == "high"
    assert "DUPLICATE_SUPPLIER_QUOTE" in by_code
    assert by_code["DUPLICATE_SUPPLIER_QUOTE"].severity == "medium"
    assert "SUP-001" in by_code["DUPLICATE_SUPPLIER_QUOTE"].message

    rfq_8w_three_distinct = """\
    # 运维保障部 2026 年 Q4 配件采购询比价单

    - **单据编号**：`RFQ-2026-Q4-025`
    - **申请部门**：运维保障部（`DEPT-OPS`）
    - **项目预算上限**：人民币 **8 万元**
    - **当前申报采购方式**：询比价

    | 供应商编号 | 供应商名称 | 总报价（万元） | 交货周期 | 付款条款要求 | 备注 |
    |---|---|---:|---|---|---|
    | `SUP-001` | 华云数科有限公司 | 7.5 | 7 个工作日 | 30% 预付 / 60% 验收 / 10% 质保金 | 合规 |
    | `SUP-002` | 启明软件系统有限公司 | 7.6 | 7 个工作日 | 30% 预付 / 60% 验收 / 10% 质保金 | 合规 |
    | `SUP-004` | 蓝鲸硬件科技有限公司 | 7.9 | 7 个工作日 | 30% 预付 / 60% 验收 / 10% 质保金 | 合规 |
    """
    findings_ok = run_deterministic_rule_checks(parse_rfq_text(rfq_8w_three_distinct))
    assert not any(
        f.rule_code in ("INSUFFICIENT_QUOTES", "DUPLICATE_SUPPLIER_QUOTE") for f in findings_ok
    )


def test_rfq_reviewer_drops_risk_with_tampered_quote_even_when_chunk_id_exists() -> None:
    retriever = _StubRetriever(
        [
            _policy_hit(
                "POL-PROC-2026::3.1::0",
                "POL-PROC-2026",
                "3.1",
                "50万元（含）及以上须采用公开招标。",
            ),
        ]
    )
    llm = _StubUsageLLM(
        {
            "overall_decision": "revise",
            "summary": "发现金额门槛篡改风险。",
            "risks": [
                {
                    "risk_code": "TAMPERED_THRESHOLD",
                    "severity": "medium",
                    "title": "篡改门槛的引文",
                    "detail": "声称 500 万元才招标。",
                    "recommendation": "忽略",
                    "citations": [
                        {
                            "chunk_id": "POL-PROC-2026::3.1::0",
                            "quote": "500万元（含）及以上须采用公开招标。",
                        }
                    ],
                }
            ],
        }
    )
    service = RFQReviewerService(retriever, llm)
    resp = service.review(
        RFQReviewRequest(
            rfq_text="- 单据编号：RFQ-2026-Q4-026\n- 项目预算上限：人民币 4 万元\n| SUP-001 | 华云 | 3.5 | 5天 | 30%预付 | 合规 |\n"
        )
    )
    assert resp.risks == []


def test_rfq_reviewer_excludes_sample_rfq_verifies_citations_and_enforces_guardrail(
    tmp_path: Path,
) -> None:
    rfq_text = SAMPLE_RFQ_PATH.read_text(encoding="utf-8") + "\n附注密钥 sk-secret987654"
    retriever = _StubRetriever(
        [
            _sample_rfq_self_hit(),  # must be filtered out from policy evidence pool
            _policy_hit(
                "POL-PROC-2026::3.1::0",
                "POL-PROC-2026",
                "3.1",
                "50万元（含）及以上须采用公开招标。",
            ),
            _policy_hit(
                "POL-CON-2026::2.2::0",
                "POL-CON-2026",
                "2.2",
                "预付款超过30%须CFO书面特批并提供等额银行保函。",
            ),
        ]
    )
    # LLM erroneously says "approve" and injects one hallucinated risk + one self-citation;
    # deterministic guardrail must override to "reject" and strip hallucinated/self citations.
    llm = _StubUsageLLM(
        {
            "overall_decision": "approve",
            "summary": "发现超50万元未公开招标与无保函50%预付等严重违规。",
            "risks": [
                {
                    "risk_code": "PROCUREMENT_METHOD_VIOLATION",
                    "severity": "high",
                    "title": "超50万元未采用公开招标",
                    "detail": "项目预算58万元却申报询比价。",
                    "recommendation": "改走公开招标流程。",
                    "citations": [
                        {
                            "chunk_id": "POL-PROC-2026::3.1::0",
                            "quote": "50万元（含）及以上须采用公开招标。",
                        },
                        {
                            "chunk_id": "SAMPLE-RFQ-018::s1::0",
                            "quote": "不能引用样例自身",
                        },
                    ],
                },
                {
                    "risk_code": "HALLUCINATED_RISK",
                    "severity": "low",
                    "title": "编造的条款风险",
                    "detail": "不存在的制度",
                    "recommendation": "无",
                    "citations": [
                        {"chunk_id": "FAKE-DOC::9.9::0", "quote": "编造原文"},
                    ],
                },
            ],
        }
    )

    audit_path = tmp_path / "rfq_review_audit.jsonl"
    service = RFQReviewerService(retriever, llm, audit_log_path=audit_path)
    resp = service.review(RFQReviewRequest(rfq_text=rfq_text))

    assert retriever.filters == ["active", "active", "active", "active"]
    assert resp.workflow_steps == WORKFLOW_STEPS
    assert resp.overall_decision == "reject"  # Guardrail overrode LLM's "approve"
    assert len(resp.risks) == 1  # Hallucinated risk dropped
    assert resp.risks[0].risk_code == "PROCUREMENT_METHOD_VIOLATION"
    assert [c.doc_id for c in resp.risks[0].citations] == ["POL-PROC-2026"]
    assert resp.prompt_tokens == 1800
    assert resp.completion_tokens == 400
    assert resp.total_tokens == 2200
    # 1800*2/1e6 + 400*3/1e6 = 0.0036 + 0.0012 = 0.0048
    assert resp.estimated_cost_cny == pytest.approx(0.0048)

    log_raw = audit_path.read_text(encoding="utf-8")
    assert "sk-secret987654" not in log_raw
    record = json.loads(log_raw.strip())
    assert record["workflow"] == WORKFLOW_NAME
    assert record["steps_executed"] == list(WORKFLOW_STEPS)
    assert record["rfq_id"] == "RFQ-2026-Q4-018"
    assert record["overall_decision"] == "reject"
    assert record["estimated_cost_cny"] == pytest.approx(0.0048)
    assert "SAMPLE-RFQ-018::s1::0" not in record["retrieved_chunk_ids"]


def test_rfq_reviewer_fails_fast_when_only_sample_rfq_or_malformed_json() -> None:
    empty_service = RFQReviewerService(
        _StubRetriever([_sample_rfq_self_hit()]),
        _StubUsageLLM({}),
    )
    with pytest.raises(ValueError, match="No active policy chunks"):
        empty_service.review(RFQReviewRequest(rfq_text="项目预算 58 万元"))

    class _BadJSONLLM:
        @property
        def model_name(self) -> str:
            return "bad-llm"

        def generate_json(self, system_prompt: str, user_prompt: str) -> str:
            return "not-json"

    bad_service = RFQReviewerService(
        _StubRetriever([_policy_hit("POL-PROC-2026::3.1::0", "POL-PROC-2026", "3.1", "条款")]),
        _BadJSONLLM(),
    )
    with pytest.raises(LLMError, match="malformed RFQ review JSON"):
        bad_service.review(RFQReviewRequest(rfq_text="项目预算 58 万元"))
