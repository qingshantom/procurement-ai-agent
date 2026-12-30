"""Deterministic 4-step RFQ compliance review Workflow (W51 Day 4).

Architecture note (Workflow vs Agent):
Unlike an autonomous Agent that dynamically chooses tools in a loop, this module implements
a fixed, deterministic 4-step compliance review pipeline:
  1. parse_rfq: deterministically extract RFQ metadata & supplier quote table
  2. retrieve_active_policies: fetch active policy/FAQ chunks across 4 fixed compliance dimensions
  3. deterministic_rule_checks: run hard Python compliance rules so red lines cannot be missed
  4. llm_synthesis_and_citation_verify: synthesize grounded risks, verify chunk_ids, write audit log
"""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from procurement_agent.chunker import DocumentChunk
from procurement_agent.grounding import is_quote_grounded
from procurement_agent.hybrid_retriever import ChunkRetriever
from procurement_agent.llm_client import (
    LLMClient,
    LLMError,
    LLMGeneration,
    TokenUsage,
    estimate_cost_cny,
    sanitize_secret_text,
)
from procurement_agent.schemas import (
    Citation,
    ParsedRFQSummary,
    ReviewDecision,
    RFQQuoteItem,
    RFQReviewRequest,
    RFQReviewResponse,
    RiskItem,
    RiskSeverity,
    RuleFinding,
)

WORKFLOW_NAME = "rfq_compliance_review"
WORKFLOW_STEPS: tuple[str, ...] = (
    "parse_rfq",
    "retrieve_active_policies",
    "deterministic_rule_checks",
    "llm_synthesis_and_citation_verify",
)

# 4 fixed compliance dimensions queried against active policies/FAQs only.
POLICY_REVIEW_QUERIES: tuple[tuple[str, str], ...] = (
    ("采购方式与金额阈值", "采购方式分级标准 50万元 公开招标 询比价 预算"),
    ("审批权限矩阵", "分级审批权限 50万元 总经理办公会 部门负责人"),
    ("付款比例与违约条款", "3-6-1 预付款 30% 50% CFO 银行保函 逾期交付违约金 0.1%"),
    ("供应商准入与黑名单及废标", "合同签署 黑名单 强制拦截 超过项目预算上限 废标"),
)

_RFQ_ID_RE = re.compile(r"\b(RFQ-[A-Za-z0-9-]+)\b")
_DEPT_RE = re.compile(r"申请部门[*`：\s:]+([^\n]+)")
_BUDGET_RE = re.compile(r"(?:项目)?预算(?:上限)?[^\d\n]{0,16}(\d+(?:\.\d+)?)\s*万")
_METHOD_RE = re.compile(r"(?:当前)?(?:申报)?采购方式[*`：\s:]+([^\n（(]+)")
_SUPPLIER_CODE_RE = re.compile(r"\b(SUP-\d+)\b", re.IGNORECASE)
_PREPAY_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*预付")
_NO_GUARANTEE_RE = re.compile(r"(不提供|未提供|无).{0,6}保函")
_HAS_GUARANTEE_RE = re.compile(r"(提供|附带|出具).{0,8}保函")

RFQ_REVIEW_SYSTEM_PROMPT = """你是星辰智造科技有限公司的采购合规审查专家。
请严格依据【现行制度条款证据】，结合【原始询比价单】与【系统硬规则初检线索】，输出结构化合规风险审查报告。

输出要求（必须返回合法 JSON 对象，字段如下）：
{
  "overall_decision": "reject | revise | approve",
  "summary": "2-3句高度概括的核心审查结论",
  "risks": [
    {
      "risk_code": "简短英文大写风险代码，如 PROCUREMENT_METHOD_VIOLATION / APPROVAL_BYPASS / OVER_BUDGET / PREPAYMENT_NO_GUARANTEE / UNVERIFIED_BLACKLIST / PENALTY_CLAUSE_MISSING",
      "severity": "high | medium | low",
      "title": "风险标题",
      "detail": "具体违规事实（含金额、比例、供应商编号）及违反的制度要求",
      "recommendation": "明确可执行的整改建议",
      "citations": [
        {
          "chunk_id": "必须原样复制【现行制度条款证据】中的 chunk_id",
          "quote": "从该条证据原文中摘录的关键条款句子"
        }
      ]
    }
  ]
}

硬性规则：
1. 每条 risk 至少提供 1 条来自【现行制度条款证据】的 citation，且 chunk_id 必须原样复制，严禁编造或引用证据之外的文档。
2. 所有【系统硬规则初检线索】指出的高风险项都必须在 risks 中明确体现并匹配对应制度依据；同时检查单据中其他条款偏离（如逾期违约金条款缺失）。
3. 若存在任一 high 级别风险，overall_decision 必须为 "reject"；仅存在 medium/low 风险时为 "revise"；无风险时为 "approve"。"""


class _LLMRiskCitation(BaseModel):
    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class _LLMRiskItem(BaseModel):
    risk_code: str = Field(min_length=1)
    severity: RiskSeverity
    title: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    recommendation: str = Field(min_length=1)
    citations: list[_LLMRiskCitation] = Field(default_factory=list)


class _LLMReviewOutput(BaseModel):
    overall_decision: Literal["reject", "revise", "approve"]
    summary: str = Field(min_length=1)
    risks: list[_LLMRiskItem] = Field(default_factory=list)


def _strip_frontmatter(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if normalized.startswith("---\n"):
        end_idx = normalized.find("\n---\n", 4)
        if end_idx != -1:
            return normalized[end_idx + 5 :]
    return normalized


def _clean_md_value(raw: str) -> str:
    return raw.strip().strip("*` ").strip()


def _parse_prepayment_info(payment_col: str, notes_col: str) -> tuple[float | None, bool | None]:
    combined = f"{payment_col} {notes_col}"
    prepay_match = _PREPAY_RE.search(combined)
    prepay_pct = float(prepay_match.group(1)) if prepay_match else None

    if _NO_GUARANTEE_RE.search(combined):
        provides_guarantee: bool | None = False
    elif _HAS_GUARANTEE_RE.search(combined):
        provides_guarantee = True
    else:
        provides_guarantee = None
    return prepay_pct, provides_guarantee


def parse_rfq_text(rfq_text: str) -> ParsedRFQSummary:
    """Workflow Step 1: Deterministically extract RFQ key fields & supplier quote rows."""
    body = _strip_frontmatter(rfq_text)

    rfq_id_match = _RFQ_ID_RE.search(body)
    dept_match = _DEPT_RE.search(body)
    budget_match = _BUDGET_RE.search(body)
    method_match = _METHOD_RE.search(body)

    quotes: list[RFQQuoteItem] = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or stripped.startswith("|---"):
            continue
        cells = [_clean_md_value(c) for c in stripped.strip("|").split("|")]
        if len(cells) < 3:
            continue
        sup_match = _SUPPLIER_CODE_RE.search(cells[0])
        if not sup_match:
            continue
        price_match = re.search(r"(\d+(?:\.\d+)?)", cells[2])
        if not price_match:
            continue
        payment_col = cells[4] if len(cells) > 4 else ""
        notes_col = cells[5] if len(cells) > 5 else ""
        prepay_pct, provides_guarantee = _parse_prepayment_info(payment_col, notes_col)
        quotes.append(
            RFQQuoteItem(
                supplier_code=sup_match.group(1).upper(),
                supplier_name=cells[1] or sup_match.group(1).upper(),
                price_wan=float(price_match.group(1)),
                prepayment_pct=prepay_pct,
                provides_bank_guarantee=provides_guarantee,
                notes=notes_col,
            )
        )

    wants_dept_head_signoff = bool(re.search(r"部门负责人.{0,6}(签字|下单|直接审批)", body))
    mentions_unverified_blacklist = bool(re.search(r"(未核验|未检查|未查询).{0,6}黑名单", body))

    return ParsedRFQSummary(
        rfq_id=rfq_id_match.group(1) if rfq_id_match else None,
        department=_clean_md_value(dept_match.group(1)) if dept_match else None,
        budget_wan=float(budget_match.group(1)) if budget_match else None,
        declared_method=_clean_md_value(method_match.group(1)) if method_match else None,
        quotes=quotes,
        wants_dept_head_signoff=wants_dept_head_signoff,
        mentions_unverified_blacklist=mentions_unverified_blacklist,
    )


def run_deterministic_rule_checks(parsed: ParsedRFQSummary) -> list[RuleFinding]:
    """Workflow Step 3: Run deterministic Python compliance rules before LLM synthesis."""
    findings: list[RuleFinding] = []

    if (
        parsed.budget_wan is not None
        and parsed.budget_wan >= 50.0
        and parsed.declared_method is not None
        and any(kw in parsed.declared_method for kw in ("询比价", "直采", "比价"))
    ):
        findings.append(
            RuleFinding(
                rule_code="PROCUREMENT_METHOD_VIOLATION",
                severity="high",
                message=(
                    f"项目预算上限为 {parsed.budget_wan:g} 万元（已达 50 万元公开招标门槛），"
                    f"但当前申报采购方式为「{parsed.declared_method}」，涉嫌规避公开招标。"
                ),
            )
        )

    supplier_quote_counts: dict[str, int] = {}
    for q in parsed.quotes:
        norm_code = q.supplier_code.strip().upper()
        supplier_quote_counts[norm_code] = supplier_quote_counts.get(norm_code, 0) + 1
    duplicate_codes = sorted(code for code, cnt in supplier_quote_counts.items() if cnt > 1)
    if duplicate_codes:
        findings.append(
            RuleFinding(
                rule_code="DUPLICATE_SUPPLIER_QUOTE",
                severity="medium",
                message=(
                    f"检测到同一供应商存在多条报价记录（{', '.join(duplicate_codes)}），"
                    "重复报价不计入有效比价家数，定标前须明确唯一最终有效报价。"
                ),
            )
        )

    distinct_supplier_count = len(supplier_quote_counts)
    if parsed.budget_wan is not None and parsed.budget_wan >= 5.0 and distinct_supplier_count < 3:
        findings.append(
            RuleFinding(
                rule_code="INSUFFICIENT_QUOTES",
                severity="high",
                message=(
                    f"5 万元及以上采购须不少于 3 家独立供应商报价，"
                    f"但当前去重后有效供应商家数为 {distinct_supplier_count}（总报价行数 {len(parsed.quotes)}）。"
                ),
            )
        )

    if parsed.wants_dept_head_signoff and (parsed.budget_wan is None or parsed.budget_wan >= 5.0):
        budget_desc = f"{parsed.budget_wan:g} 万元" if parsed.budget_wan is not None else "达标金额"
        findings.append(
            RuleFinding(
                rule_code="APPROVAL_BYPASS",
                severity="high",
                message=(
                    f"单据申请直接由部门负责人签字下单，但项目金额（{budget_desc}）已超出"
                    "部门负责人 5 万元以下独立审批权限（50 万元及以上须总经理办公会审批）。"
                ),
            )
        )

    if parsed.budget_wan is not None:
        for q in parsed.quotes:
            if q.price_wan > parsed.budget_wan:
                findings.append(
                    RuleFinding(
                        rule_code="OVER_BUDGET",
                        severity="high",
                        message=(
                            f"供应商 {q.supplier_code}（{q.supplier_name}）总报价 {q.price_wan:g} 万元"
                            f"超过项目预算上限 {parsed.budget_wan:g} 万元。"
                        ),
                    )
                )

    for q in parsed.quotes:
        if q.prepayment_pct is not None and q.prepayment_pct > 30.0:
            if q.provides_bank_guarantee is False:
                findings.append(
                    RuleFinding(
                        rule_code="PREPAYMENT_NO_GUARANTEE",
                        severity="high",
                        message=(
                            f"供应商 {q.supplier_code}（{q.supplier_name}）要求 {q.prepayment_pct:g}% "
                            "预付款（超过 30% 标准上限）且明确不提供银行保函，违反超比例预付款例外审批条件。"
                        ),
                    )
                )
            elif q.provides_bank_guarantee is None:
                findings.append(
                    RuleFinding(
                        rule_code="PREPAYMENT_EXCEPTION_REQUIRED",
                        severity="medium",
                        message=(
                            f"供应商 {q.supplier_code}（{q.supplier_name}）要求 {q.prepayment_pct:g}% "
                            "预付款（超过 30% 标准上限），须核验 CFO 书面特批及等额银行保函。"
                        ),
                    )
                )

    if parsed.mentions_unverified_blacklist:
        findings.append(
            RuleFinding(
                rule_code="UNVERIFIED_BLACKLIST",
                severity="high",
                message="单据备注存在供应商未核验黑名单状态，合同签署与定标前须强制完成黑名单与准入核验。",
            )
        )

    return findings


def _format_review_prompt(
    rfq_text: str,
    parsed: ParsedRFQSummary,
    rule_findings: list[RuleFinding],
    policy_chunks: list[DocumentChunk],
) -> str:
    rule_lines = (
        "\n".join(f"- [{f.severity.upper()}] {f.rule_code}: {f.message}" for f in rule_findings)
        if rule_findings
        else "- （无硬规则自动命中，请结合现行制度条款做全面核查）"
    )

    evidence_blocks: list[str] = []
    for idx, c in enumerate(policy_chunks, start=1):
        clause_label = c.clause_id or "无编号章节"
        section = " > ".join(c.section_path) if c.section_path else c.doc_title
        evidence_blocks.append(
            f"[条款证据 {idx}]\n"
            f"chunk_id: {c.chunk_id}\n"
            f"doc_id: {c.doc_id}\n"
            f"doc_title: {c.doc_title}\n"
            f"clause_id: {clause_label}\n"
            f"section: {section}\n"
            f"content:\n{c.content}"
        )
    evidence_text = "\n\n---\n\n".join(evidence_blocks)
    parsed_json = parsed.model_dump_json(indent=2)

    return (
        f"【原始询比价单】\n{rfq_text}\n\n"
        f"【结构化解析摘要】\n{parsed_json}\n\n"
        f"【系统硬规则初检线索】\n{rule_lines}\n\n"
        f"【现行制度条款证据】\n{evidence_text}"
    )


class RFQReviewerService:
    """Fixed 4-step deterministic Workflow service for RFQ compliance review."""

    def __init__(
        self,
        retriever: ChunkRetriever,
        llm_client: LLMClient,
        *,
        audit_log_path: Path | None = None,
    ) -> None:
        self._retriever = retriever
        self._llm_client = llm_client
        self._audit_log_path = audit_log_path

    @property
    def model_name(self) -> str:
        return self._llm_client.model_name

    def review(self, request: RFQReviewRequest) -> RFQReviewResponse:
        t0 = time.perf_counter()
        trace_id = f"rfq-{uuid.uuid4().hex[:12]}"

        # Step 1: Deterministic RFQ parsing
        parsed = parse_rfq_text(request.rfq_text)

        # Step 2: Fixed 4-dimension active policy retrieval (excluding sample_rfq self-hits)
        policy_chunks = self._retrieve_active_policy_chunks(request.top_k_per_dimension)
        if not policy_chunks:
            raise ValueError("No active policy chunks available for RFQ compliance review.")

        # Step 3: Deterministic hard-rule checks
        rule_findings = run_deterministic_rule_checks(parsed)

        # Step 4: Grounded LLM synthesis + deterministic citation check + audit log
        user_prompt = _format_review_prompt(
            request.rfq_text,
            parsed,
            rule_findings,
            policy_chunks,
        )
        generation = self._invoke_llm(RFQ_REVIEW_SYSTEM_PROMPT, user_prompt)
        llm_output = self._parse_llm_output(generation.content)

        chunks_by_id = {c.chunk_id: c for c in policy_chunks}
        verified_risks = self._verify_risk_citations(llm_output.risks, chunks_by_id)
        decision = self._enforce_decision_guardrail(
            llm_output.overall_decision,
            rule_findings,
            verified_risks,
        )

        usage = generation.usage
        cost_cny = estimate_cost_cny(usage)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        response = RFQReviewResponse(
            trace_id=trace_id,
            workflow_steps=WORKFLOW_STEPS,
            parsed_rfq=parsed,
            rule_findings=rule_findings,
            overall_decision=decision,
            summary=llm_output.summary.strip(),
            risks=verified_risks,
            latency_ms=latency_ms,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            estimated_cost_cny=cost_cny,
        )
        self._write_audit_log(
            request.rfq_text,
            [c.chunk_id for c in policy_chunks],
            response,
        )
        return response

    def _retrieve_active_policy_chunks(self, top_k_per_dimension: int) -> list[DocumentChunk]:
        by_id: dict[str, DocumentChunk] = {}
        for _, query in POLICY_REVIEW_QUERIES:
            hits = self._retriever.search(
                query,
                top_k=top_k_per_dimension + 2,
                status_filter="active",
            )
            added = 0
            for hit in hits:
                # Never cite sample_rfq business documents as compliance policy rules.
                if hit.chunk.doc_type == "sample_rfq" or hit.chunk.status != "active":
                    continue
                if hit.chunk.chunk_id not in by_id:
                    by_id[hit.chunk.chunk_id] = hit.chunk
                added += 1
                if added >= top_k_per_dimension:
                    break
        return list(by_id.values())

    def _invoke_llm(self, system_prompt: str, user_prompt: str) -> LLMGeneration:
        with_usage_fn = getattr(self._llm_client, "generate_json_with_usage", None)
        if callable(with_usage_fn):
            result = with_usage_fn(system_prompt, user_prompt)
            if isinstance(result, LLMGeneration):
                return result
        raw_json = self._llm_client.generate_json(system_prompt, user_prompt)
        return LLMGeneration(content=raw_json, usage=TokenUsage())

    @staticmethod
    def _parse_llm_output(raw_json: str) -> _LLMReviewOutput:
        try:
            payload = json.loads(raw_json)
            return _LLMReviewOutput.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise LLMError(
                f"LLM returned malformed RFQ review JSON: {sanitize_secret_text(str(exc))}"
            ) from None

    @staticmethod
    def _verify_risk_citations(
        raw_risks: list[_LLMRiskItem],
        chunks_by_id: dict[str, DocumentChunk],
    ) -> list[RiskItem]:
        verified: list[RiskItem] = []
        for item in raw_risks:
            citations: list[Citation] = []
            seen_ids: set[str] = set()
            for raw_cit in item.citations:
                cid = raw_cit.chunk_id.strip()
                if cid in seen_ids or cid not in chunks_by_id:
                    continue
                chunk = chunks_by_id[cid]
                quote = raw_cit.quote.strip()
                if not is_quote_grounded(quote, chunk.content):
                    continue
                seen_ids.add(cid)
                citations.append(
                    Citation(
                        doc_id=chunk.doc_id,
                        doc_title=chunk.doc_title,
                        clause_id=chunk.clause_id,
                        section_path=chunk.section_path,
                        quote=quote,
                    )
                )
            # Only keep risks backed by at least one verifiable active policy citation.
            if not citations:
                continue
            verified.append(
                RiskItem(
                    risk_code=item.risk_code.strip(),
                    severity=item.severity,
                    title=item.title.strip(),
                    detail=item.detail.strip(),
                    recommendation=item.recommendation.strip(),
                    citations=citations,
                )
            )
        return verified

    @staticmethod
    def _enforce_decision_guardrail(
        llm_decision: ReviewDecision,
        rule_findings: list[RuleFinding],
        verified_risks: list[RiskItem],
    ) -> ReviewDecision:
        """Hard engineering guardrail: any high-severity finding forbids 'approve'."""
        has_high = any(f.severity == "high" for f in rule_findings) or any(
            r.severity == "high" for r in verified_risks
        )
        if has_high:
            return "reject"
        has_medium_or_low = bool(rule_findings) or bool(verified_risks)
        if has_medium_or_low and llm_decision == "approve":
            return "revise"
        return llm_decision

    def _write_audit_log(
        self,
        rfq_text: str,
        retrieved_chunk_ids: list[str],
        response: RFQReviewResponse,
    ) -> None:
        if self._audit_log_path is None:
            return
        self._audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        cited_docs = list(dict.fromkeys(c.doc_id for r in response.risks for c in r.citations))
        record = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "trace_id": response.trace_id,
            "workflow": WORKFLOW_NAME,
            "steps_executed": list(response.workflow_steps),
            "model": self._llm_client.model_name,
            "rfq_id": response.parsed_rfq.rfq_id,
            "rfq_preview": sanitize_secret_text(" ".join(rfq_text.split()))[:80],
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "rule_finding_codes": [f.rule_code for f in response.rule_findings],
            "risk_count": len(response.risks),
            "cited_doc_ids": cited_docs,
            "overall_decision": response.overall_decision,
            "latency_ms": response.latency_ms,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "total_tokens": response.total_tokens,
            "estimated_cost_cny": response.estimated_cost_cny,
        }
        with self._audit_log_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
