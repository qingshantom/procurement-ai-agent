"""End-to-end QA sampling evaluation (grounding, refusal, latency, tokens, and CNY cost)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from procurement_agent.eval_rag import CATEGORY_LABELS, EvalCase
from procurement_agent.qa_service import QAService
from procurement_agent.schemas import QARequest

# 8 balanced cases across all 5 categories, including EVAL-23 (high-RRF out-of-scope distractor).
DEFAULT_E2E_SAMPLE_IDS: tuple[str, ...] = (
    "EVAL-01",  # single_clause_fact
    "EVAL-06",  # cross_doc_synthesis
    "EVAL-07",  # cross_doc_synthesis
    "EVAL-12",  # deprecated_distractor
    "EVAL-14",  # deprecated_distractor
    "EVAL-16",  # exact_identifier (SUP-003)
    "EVAL-21",  # out_of_scope_refusal (annual leave)
    "EVAL-23",  # out_of_scope_refusal (performance bonus - high RRF distractor)
)

E2E_SECTION_HEADING = "## 4. 端到端抽样 Eval 基线（真实 LLM 引用 / 拒答 / 延迟 / 成本）"


@dataclass(frozen=True, slots=True)
class E2ECaseResult:
    """Single end-to-end QA evaluation outcome paired with audit token/cost telemetry."""

    case_id: str
    category: str
    should_refuse: bool
    actual_refused: bool
    refusal_matched: bool
    expected_doc_ids: tuple[str, ...]
    cited_doc_ids: tuple[str, ...]
    citation_hit: bool
    forbidden_doc_cited: bool
    passed: bool
    trace_id: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_cny: float
    answer_preview: str


@dataclass(frozen=True, slots=True)
class E2ESummary:
    """Aggregated metrics across sampled end-to-end QA evaluation cases."""

    model_name: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    refusal_accuracy: float
    answerable_citation_hit_rate: float
    forbidden_citation_count: int
    avg_latency_ms: float
    max_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    total_estimated_cost_cny: float
    case_results: tuple[E2ECaseResult, ...]


def select_e2e_sample_cases(
    cases: Sequence[EvalCase],
    sample_ids: Sequence[str] = DEFAULT_E2E_SAMPLE_IDS,
) -> list[EvalCase]:
    """Select an ordered subset of EvalCase items by ID (fail fast if any ID is missing)."""
    by_id = {case.id: case for case in cases}
    missing = [cid for cid in sample_ids if cid not in by_id]
    if missing:
        raise ValueError(f"Unknown eval case IDs in sample selection: {missing}")
    return [by_id[cid] for cid in sample_ids]


def _load_audit_by_trace_id(audit_log_path: Path) -> dict[str, dict[str, object]]:
    if not audit_log_path.is_file():
        return {}
    records: dict[str, dict[str, object]] = {}
    for line in audit_log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        trace_id = item.get("trace_id")
        if isinstance(trace_id, str):
            records[trace_id] = item
    return records


def _extract_doc_ids_from_chunk_ids(chunk_ids: Sequence[str]) -> tuple[str, ...]:
    seen: list[str] = []
    for cid in chunk_ids:
        doc_id = cid.split("::", 1)[0]
        if doc_id not in seen:
            seen.append(doc_id)
    return tuple(seen)


def run_e2e_sample_eval(
    qa_service: QAService,
    cases: Sequence[EvalCase],
    *,
    audit_log_path: Path,
    top_k: int = 5,
) -> E2ESummary:
    """Execute end-to-end QA across sampled cases and aggregate quality/latency/cost metrics."""
    if not cases:
        raise ValueError("cases must not be empty for E2E evaluation.")

    responses = [
        qa_service.answer(QARequest(question=case.question, top_k=top_k))
        for case in cases
    ]
    audit_by_trace = _load_audit_by_trace_id(audit_log_path)

    results: list[E2ECaseResult] = []
    for case, resp in zip(cases, responses, strict=True):
        expected_docs = _extract_doc_ids_from_chunk_ids(case.expected_chunk_ids)
        cited_docs = tuple(dict.fromkeys(c.doc_id for c in resp.citations))
        refusal_matched = resp.refused == case.should_refuse
        forbidden_cited = bool(set(case.forbidden_doc_ids) & set(cited_docs))

        if case.should_refuse:
            citation_hit = False
            passed = resp.refused and len(cited_docs) == 0
        else:
            citation_hit = bool(set(expected_docs) & set(cited_docs))
            passed = (not resp.refused) and citation_hit and (not forbidden_cited)

        audit = audit_by_trace.get(resp.trace_id, {})
        prompt_tokens = int(audit.get("prompt_tokens", 0) or 0)
        completion_tokens = int(audit.get("completion_tokens", 0) or 0)
        total_tokens = int(audit.get("total_tokens", 0) or 0)
        cost_cny = float(audit.get("estimated_cost_cny", 0.0) or 0.0)

        results.append(
            E2ECaseResult(
                case_id=case.id,
                category=case.category,
                should_refuse=case.should_refuse,
                actual_refused=resp.refused,
                refusal_matched=refusal_matched,
                expected_doc_ids=expected_docs,
                cited_doc_ids=cited_docs,
                citation_hit=citation_hit,
                forbidden_doc_cited=forbidden_cited,
                passed=passed,
                trace_id=resp.trace_id,
                latency_ms=resp.latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_cny=cost_cny,
                answer_preview=" ".join(resp.answer.split())[:72],
            )
        )

    total = len(results)
    passed_cases = sum(1 for r in results if r.passed)
    refusal_matched_count = sum(1 for r in results if r.refusal_matched)
    answerable_results = [r for r in results if not r.should_refuse]
    citation_hits = sum(1 for r in answerable_results if r.citation_hit)
    forbidden_count = sum(1 for r in results if r.forbidden_doc_cited)

    latencies = [r.latency_ms for r in results]
    total_prompt = sum(r.prompt_tokens for r in results)
    total_completion = sum(r.completion_tokens for r in results)
    total_tokens_sum = sum(r.total_tokens for r in results)
    total_cost = round(sum(r.estimated_cost_cny for r in results), 6)

    return E2ESummary(
        model_name=qa_service.model_name,
        total_cases=total,
        passed_cases=passed_cases,
        pass_rate=passed_cases / total,
        refusal_accuracy=refusal_matched_count / total,
        answerable_citation_hit_rate=(
            citation_hits / len(answerable_results) if answerable_results else 0.0
        ),
        forbidden_citation_count=forbidden_count,
        avg_latency_ms=round(sum(latencies) / total, 2),
        max_latency_ms=round(max(latencies), 2),
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_tokens=total_tokens_sum,
        total_estimated_cost_cny=total_cost,
        case_results=tuple(results),
    )


def render_e2e_markdown_section(summary: E2ESummary) -> str:
    """Render Section 4 Markdown block for docs/EVAL-REPORT-W51.md."""
    run_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        E2E_SECTION_HEADING,
        "",
        f"> 实测时间：{run_at}｜模型：`{summary.model_name}`｜抽样题数：{summary.total_cases} 题（覆盖全部 5 大类，含高 RRF 干扰超纲题 `EVAL-23`）",
        "",
        "### 4.1 端到端汇总指标",
        "",
        "| 指标 | 实测结果 |",
        "|---|---:|",
        f"| 综合通过率（可答题引用命中且无禁用 + 拒答题正确拒答） | {summary.passed_cases}/{summary.total_cases} ({summary.pass_rate:.1%}) |",
        f"| 拒答判定准确率（`refused == should_refuse`） | {summary.refusal_accuracy:.1%} |",
        f"| 可答题期望文档引用命中率 | {summary.answerable_citation_hit_rate:.1%} |",
        f"| 废止文档误引次数 | {summary.forbidden_citation_count} |",
        f"| 平均端到端延迟 / 最大延迟 | {summary.avg_latency_ms:.2f} ms / {summary.max_latency_ms:.2f} ms |",
        f"| 累计 Token（Prompt / Completion / Total） | {summary.total_prompt_tokens} / {summary.total_completion_tokens} / {summary.total_tokens} |",
        f"| 累计估算成本（保守未命中单价） | ¥{summary.total_estimated_cost_cny:.6f} |",
        "",
        "### 4.2 逐题实测明细",
        "",
        "| 题号 | 类别 | 应拒答 | 实测拒答 | 引用文档 | 延迟(ms) | Tokens (In/Out) | 估算成本(元) | 结果 |",
        "|---|---|---|---|---|---:|---:|---:|---|",
    ]

    for r in summary.case_results:
        cat_label = CATEGORY_LABELS.get(r.category, r.category)
        cited_str = ", ".join(r.cited_doc_ids) if r.cited_doc_ids else "-"
        status_str = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| {r.case_id} | {cat_label} | {'是' if r.should_refuse else '否'} "
            f"| {'是' if r.actual_refused else '否'} | `{cited_str}` "
            f"| {r.latency_ms:.1f} | {r.prompt_tokens}/{r.completion_tokens} "
            f"| {r.estimated_cost_cny:.6f} | {status_str} |"
        )
    return "\n".join(lines) + "\n"


def upsert_e2e_report_section(report_path: Path, section_markdown: str) -> None:
    """Idempotently append or replace Section 4 in docs/EVAL-REPORT-W51.md."""
    if report_path.is_file():
        existing = report_path.read_text(encoding="utf-8")
        marker_idx = existing.find(E2E_SECTION_HEADING)
        if marker_idx != -1:
            base = existing[:marker_idx].rstrip()
        else:
            base = existing.rstrip()
        combined = f"{base}\n\n{section_markdown.lstrip()}"
    else:
        combined = section_markdown
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(combined, encoding="utf-8")
