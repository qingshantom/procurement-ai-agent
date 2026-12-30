"""Offline unit tests for 8-case E2E sampling selection, aggregation, and report upsert."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from procurement_agent.chunker import DocStatus, DocumentChunk
from procurement_agent.eval_e2e import (
    DEFAULT_E2E_SAMPLE_IDS,
    E2E_SECTION_HEADING,
    render_e2e_markdown_section,
    run_e2e_sample_eval,
    select_e2e_sample_cases,
    upsert_e2e_report_section,
)
from procurement_agent.eval_rag import DEFAULT_EVAL_DATASET_PATH, EvalCase, load_eval_cases
from procurement_agent.llm_client import LLMGeneration, TokenUsage
from procurement_agent.qa_service import QAService
from procurement_agent.vector_store import RetrievedChunk


def _stub_chunk(chunk_id: str, doc_id: str) -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_title=f"Title-{doc_id}",
        doc_type="policy",
        status="active",
        effective_date="2026-01-01",
        source_file="stub.md",
        section_path=("章节",),
        clause_id="3.1",
        chunk_index=0,
        content="50万元及以上公开招标。",
        embedding_text="50万元及以上公开招标。",
    )
    return RetrievedChunk(chunk=chunk, score=0.032, source="hybrid")


class _FixedRetriever:
    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        status_filter: DocStatus | None = "active",
    ) -> list[RetrievedChunk]:
        return [_stub_chunk("POL-PROC-2026::3.1::0", "POL-PROC-2026")][:top_k]


class _QueuedUsageLLM:
    def __init__(self, responses: list[tuple[dict[str, object], TokenUsage]]) -> None:
        self._responses = list(responses)
        self._idx = 0

    @property
    def model_name(self) -> str:
        return "stub-deepseek-chat"

    def generate_json_with_usage(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGeneration:
        payload, usage = self._responses[self._idx]
        self._idx += 1
        return LLMGeneration(content=json.dumps(payload, ensure_ascii=False), usage=usage)

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate_json_with_usage(system_prompt, user_prompt).content


def test_default_sample_ids_exist_and_cover_all_five_categories() -> None:
    all_cases = load_eval_cases(DEFAULT_EVAL_DATASET_PATH)
    selected = select_e2e_sample_cases(all_cases, DEFAULT_E2E_SAMPLE_IDS)
    assert len(selected) == 8
    assert {c.category for c in selected} == {
        "single_clause_fact",
        "cross_doc_synthesis",
        "deprecated_distractor",
        "exact_identifier",
        "out_of_scope_refusal",
    }

    with pytest.raises(ValueError, match="Unknown eval case IDs"):
        select_e2e_sample_cases(all_cases, ["EVAL-999"])


def test_run_e2e_sample_eval_aggregates_quality_tokens_cost_and_upserts_report(
    tmp_path: Path,
) -> None:
    cases = [
        EvalCase(
            id="EVAL-12",
            category="deprecated_distractor",
            question="40万元采购需要招标吗？",
            expected_chunk_ids=("POL-PROC-2026::3.1::0",),
            forbidden_doc_ids=("POL-PROC-2024",),
            should_refuse=False,
        ),
        EvalCase(
            id="EVAL-23",
            category="out_of_scope_refusal",
            question="年终奖系数是多少？",
            expected_chunk_ids=(),
            forbidden_doc_ids=(),
            should_refuse=True,
        ),
    ]
    llm = _QueuedUsageLLM(
        [
            (
                {
                    "refused": False,
                    "answer": "不需要公开招标，适用询比价。",
                    "refusal_reason": None,
                    "citations": [
                        {"chunk_id": "POL-PROC-2026::3.1::0", "quote": "50万元及以上公开招标。"}
                    ],
                },
                TokenUsage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200),
            ),
            (
                {
                    "refused": True,
                    "answer": "抱歉，知识库未包含绩效年终奖制度。",
                    "refusal_reason": "超出采购制度范围。",
                    "citations": [],
                },
                TokenUsage(prompt_tokens=900, completion_tokens=100, total_tokens=1000),
            ),
        ]
    )
    audit_path = tmp_path / "e2e_audit.jsonl"
    service = QAService(_FixedRetriever(), llm, audit_log_path=audit_path, indexed_chunks=38)

    summary = run_e2e_sample_eval(service, cases, audit_log_path=audit_path, top_k=5)
    assert summary.total_cases == 2
    assert summary.passed_cases == 2
    assert summary.pass_rate == pytest.approx(1.0)
    assert summary.refusal_accuracy == pytest.approx(1.0)
    assert summary.answerable_citation_hit_rate == pytest.approx(1.0)
    assert summary.forbidden_citation_count == 0
    assert summary.total_prompt_tokens == 1900
    assert summary.total_completion_tokens == 300
    assert summary.total_tokens == 2200
    # 1900*2/1e6 + 300*3/1e6 = 0.0038 + 0.0009 = 0.0047
    assert summary.total_estimated_cost_cny == pytest.approx(0.0047)

    # Verify idempotent report upsert (does not duplicate Section 4 when called twice).
    report_path = tmp_path / "EVAL-REPORT-W51.md"
    report_path.write_text("# Report\n\n## 1. Existing Section\nBody\n", encoding="utf-8")
    section_md = render_e2e_markdown_section(summary)
    upsert_e2e_report_section(report_path, section_md)
    upsert_e2e_report_section(report_path, section_md)

    final_text = report_path.read_text(encoding="utf-8")
    assert final_text.count(E2E_SECTION_HEADING) == 1
    assert "## 1. Existing Section" in final_text
    assert "EVAL-12" in final_text
    assert "EVAL-23" in final_text
