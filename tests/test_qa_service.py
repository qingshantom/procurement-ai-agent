"""Unit tests for QAService, Pydantic cross-field validation, and sanitized audit logging."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from procurement_agent.chunker import DocStatus, DocumentChunk
from procurement_agent.llm_client import (
    DeepSeekClient,
    LLMError,
    LLMGeneration,
    TokenUsage,
    estimate_cost_cny,
    sanitize_secret_text,
)
from procurement_agent.qa_service import QAService
from procurement_agent.schemas import Citation, QARequest, QAResponse
from procurement_agent.vector_store import RetrievedChunk


def _sample_hit() -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id="POL-PROC-2026::3.1::0",
        doc_id="POL-PROC-2026",
        doc_title="星辰智造采购管理办法（2026版）",
        doc_type="policy",
        status="active",
        effective_date="2026-01-01",
        source_file="01-procurement-policy.md",
        section_path=("第三章 采购方式与金额阈值", "3.1 采购方式分级标准"),
        clause_id="3.1",
        chunk_index=0,
        content="50 万元（含）及以上须采用公开招标。",
        embedding_text="【星辰智造采购管理办法（2026版） | 3.1】\n50 万元（含）及以上须采用公开招标。",
    )
    return RetrievedChunk(chunk=chunk, score=0.032, source="hybrid")


def _sample_low_score_hit() -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id="POL-PROC-2025::3.1::0",
        doc_id="POL-PROC-2025",
        doc_title="星辰智造采购管理办法（2025版）",
        doc_type="policy",
        status="active",
        effective_date="2025-01-01",
        source_file="01-procurement-policy.md",
        section_path=("第三章 采购方式与金额阈值", "3.1 采购方式分级标准低评分"),
        clause_id="3.1",
        chunk_index=0,
        content="50 万元（含）及以上须采用公开招标。",
        embedding_text="【星辰智造采购管理办法（2026版） | 3.1】\n50 万元（含）及以上须采用公开招标（低评分）。",
    )
    return RetrievedChunk(chunk=chunk, score=0.015, source="hybrid")


class _StubRetriever:
    def __init__(self, hits: list[RetrievedChunk]) -> None:
        self._hits = hits
        self.last_status_filter: DocStatus | None = None

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        status_filter: DocStatus | None = "active",
    ) -> list[RetrievedChunk]:
        self.last_status_filter = status_filter
        return self._hits[:top_k]


class _StubLLM:
    def __init__(self, raw_json: str) -> None:
        self._raw_json = raw_json
        self.call_count = 0

    @property
    def model_name(self) -> str:
        return "stub-deepseek"

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        self.call_count += 1
        return self._raw_json


class _StubUsageLLM(_StubLLM):
    def __init__(self, raw_json: str, usage: TokenUsage) -> None:
        super().__init__(raw_json)
        self._usage = usage

    def generate_json_with_usage(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGeneration:
        self.call_count += 1
        return LLMGeneration(content=self._raw_json, usage=self._usage)


def test_qa_response_enforces_cross_field_grounding_invariants() -> None:
    # refused=False without citations must fail
    with pytest.raises(ValidationError, match="citations must be non-empty"):
        QAResponse(
            answer="50万元以上公开招标",
            refused=False,
            citations=[],
            trace_id="qa-1",
            latency_ms=1.0,
        )

    # refused=True without refusal_reason must fail
    with pytest.raises(ValidationError, match="refusal_reason must be provided"):
        QAResponse(
            answer="无法回答",
            refused=True,
            refusal_reason=None,
            citations=[],
            trace_id="qa-2",
            latency_ms=1.0,
        )

    # refused=True with citations must fail
    with pytest.raises(ValidationError, match="citations must be empty"):
        QAResponse(
            answer="无法回答",
            refused=True,
            refusal_reason="超纲",
            citations=[
                Citation(
                    doc_id="POL-PROC-2026",
                    doc_title="采购办法",
                    quote="摘录",
                )
            ],
            trace_id="qa-3",
            latency_ms=1.0,
        )


def test_qa_service_response_quote_blank() -> None:
    # refused=false with citations quote blank
    with pytest.raises(ValidationError, match="quote must not be empty"):
        QAResponse(
            answer="50万元以上公开招标",
            refused=False,
            citations=[
                Citation(
                    doc_id="POL-PROC-2026",
                    doc_title="采购办法",
                    quote=" ",
                )
            ],
            trace_id="qa-3",
            latency_ms=1.0,
        )


def test_qa_service_response_quote_strip() -> None:
    resp = QAResponse(
        answer="50万元以上公开招标",
        refused=False,
        citations=[
            Citation(
                doc_id="POL-PROC-2026",
                doc_title="采购办法",
                quote=" 摘录 ",
            )
        ],
        trace_id="qa-3",
        latency_ms=1.0,
    )
    assert resp.citations[0].quote == "摘录"


def test_qa_service_grounded_answer_and_sanitized_audit_log(tmp_path: Path) -> None:
    retriever = _StubRetriever([_sample_hit()])
    llm = _StubLLM(
        json.dumps(
            {
                "refused": False,
                "answer": "单笔采购金额达到 50 万元（含）及以上须采用公开招标。",
                "refusal_reason": None,
                "citations": [
                    {
                        "chunk_id": "POL-PROC-2026::3.1::0",
                        "quote": "50 万元（含）及以上须采用公开招标。",
                    }
                ],
            },
            ensure_ascii=False,
        )
    )
    audit_path = tmp_path / "qa_audit.jsonl"
    service = QAService(retriever, llm, audit_log_path=audit_path, indexed_chunks=38)

    resp = service.answer(QARequest(question="多少钱要公开招标？附带 sk-secret123456"))
    assert retriever.last_status_filter == "active"
    assert resp.refused is False
    assert len(resp.citations) == 1
    assert resp.citations[0].doc_id == "POL-PROC-2026"
    assert resp.citations[0].clause_id == "3.1"
    assert resp.citations[0].section_path == ("第三章 采购方式与金额阈值", "3.1 采购方式分级标准")

    # Verify audit log exists and redacts secrets.
    log_text = audit_path.read_text(encoding="utf-8")
    assert "sk-secret123456" not in log_text
    assert "[REDACTED_SECRET]" in log_text
    record = json.loads(log_text.strip())
    assert record["trace_id"] == resp.trace_id
    assert record["cited_doc_ids"] == ["POL-PROC-2026"]


def test_qa_service_refuses_without_calling_llm_on_empty_retrieval() -> None:
    retriever = _StubRetriever([])
    llm = _StubLLM("{}")
    service = QAService(retriever, llm)

    resp = service.answer(QARequest(question="公司年假有几天？"))
    assert resp.refused is True
    assert resp.citations == []
    assert llm.call_count == 0


def test_qa_service_blocks_hallucinated_citations() -> None:
    retriever = _StubRetriever([_sample_hit()])
    llm = _StubLLM(
        json.dumps(
            {
                "refused": False,
                "answer": "编造的结论",
                "refusal_reason": None,
                "citations": [
                    {"chunk_id": "FAKE-DOC::9.9::0", "quote": "不存在的条款"},
                ],
            },
            ensure_ascii=False,
        )
    )
    service = QAService(retriever, llm)
    resp = service.answer(QARequest(question="测试幻觉引用"))
    assert resp.refused is True
    assert resp.citations == []
    assert "幻觉引用拦截" in (resp.refusal_reason or "")


def test_qa_service_blocks_tampered_quote_with_valid_chunk_id() -> None:
    retriever = _StubRetriever([_sample_hit()])
    llm = _StubLLM(
        json.dumps(
            {
                "refused": False,
                "answer": "500 万元及以上才须公开招标。",
                "refusal_reason": None,
                "citations": [
                    {
                        "chunk_id": "POL-PROC-2026::3.1::0",
                        "quote": "500 万元（含）及以上须采用公开招标。",
                    }
                ],
            },
            ensure_ascii=False,
        )
    )
    service = QAService(retriever, llm)
    resp = service.answer(QARequest(question="多少钱需要公开招标？"))
    assert resp.refused is True
    assert resp.citations == []


def test_qa_service_blocks_low_score(tmp_path: Path) -> None:
    retriever = _StubRetriever([_sample_low_score_hit()])
    llm = _StubLLM(
        json.dumps(
            {
                "refused": False,
                "answer": "单笔采购金额达到 50 万元（含）及以上须采用公开招标。",
                "refusal_reason": None,
                "citations": [
                    {
                        "chunk_id": "POL-PROC-2025::3.1::0",
                        "quote": "50 万元（含）及以上须采用公开招标（低评分）。",
                    }
                ],
            },
            ensure_ascii=False,
        )
    )
    audit_path = tmp_path / "qa_audit.jsonl"
    service = QAService(retriever, llm, audit_log_path=audit_path)
    resp = service.answer(QARequest(question="测试低分引用", min_score=0.02))
    assert llm.call_count == 0
    assert resp.refused is True
    assert resp.citations == []
    assert "知识库检索到相关条款评分不达标" in (resp.refusal_reason or "")

    # Verify audit log not exists chunk.
    log_text = audit_path.read_text(encoding="utf-8")
    record = json.loads(log_text.strip())
    assert len(record["retrieved_chunk_ids"]) == 0


def test_qa_service_blocks_low_score_reserve_high_score(tmp_path: Path) -> None:
    retriever = _StubRetriever([_sample_low_score_hit(), _sample_hit()])
    llm = _StubLLM(
        json.dumps(
            {
                "refused": False,
                "answer": "单笔采购金额达到 50 万元（含）及以上须采用公开招标。",
                "refusal_reason": None,
                "citations": [
                    {
                        "chunk_id": "POL-PROC-2026::3.1::0",
                        "quote": "50 万元（含）及以上须采用公开招标。",
                    },
                    {
                        "chunk_id": "POL-PROC-2025::3.1::0",
                        "quote": "50 万元（含）及以上须采用公开招标（低评分）。",
                    },
                ],
            },
            ensure_ascii=False,
        )
    )
    audit_path = tmp_path / "qa_audit.jsonl"
    service = QAService(retriever, llm, audit_log_path=audit_path)
    resp = service.answer(QARequest(question="测试低分引用", min_score=0.02))
    assert llm.call_count == 1
    assert resp.refused is False
    assert len(resp.citations) == 1
    assert resp.citations[0].doc_id == "POL-PROC-2026"
    assert resp.citations[0].clause_id == "3.1"

    # Verify audit log exists only high score chunk id.
    log_text = audit_path.read_text(encoding="utf-8")
    record = json.loads(log_text.strip())
    assert record["retrieved_chunk_ids"] == ["POL-PROC-2026::3.1::0"]


def test_qa_service_blocks_low_score_reserve_low_score() -> None:
    retriever = _StubRetriever([_sample_low_score_hit(), _sample_hit()])
    llm = _StubLLM(
        json.dumps(
            {
                "refused": False,
                "answer": "单笔采购金额达到 50 万元（含）及以上须采用公开招标。",
                "refusal_reason": None,
                "citations": [
                    {
                        "chunk_id": "POL-PROC-2025::3.1::0",
                        "quote": "50 万元（含）及以上须采用公开招标（低评分）。",
                    },
                ],
            },
            ensure_ascii=False,
        )
    )
    service = QAService(retriever, llm)
    resp = service.answer(QARequest(question="测试低分引用", min_score=0.02))
    assert llm.call_count == 1
    assert resp.refused is True
    assert resp.citations == []
    assert "幻觉引用拦截" in (resp.refusal_reason or "")


def test_qa_service_raises_llm_error_on_malformed_json() -> None:
    retriever = _StubRetriever([_sample_hit()])
    llm = _StubLLM("not-valid-json")
    service = QAService(retriever, llm)

    with pytest.raises(LLMError, match="malformed structured JSON"):
        service.answer(QARequest(question="测试非法输出"))


def test_sanitize_secret_text_redacts_keys_and_bearer() -> None:
    raw = "Auth failed for sk-abc123456789 and Bearer eyJhbGciOiJIUzI1NiJ9.token"
    sanitized = sanitize_secret_text(raw)
    assert "sk-abc123456789" not in sanitized
    assert "eyJhbGciOiJIUzI1NiJ9" not in sanitized
    assert sanitized.count("[REDACTED_SECRET]") == 2


def test_qa_request_min_score() -> None:
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        QARequest(question="50万元以上公开招标", min_score=-0.1)
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        QARequest(question="50万元以上公开招标", min_score=1.5)


def test_qa_request_score_valid() -> None:
    req1 = QARequest(question="50万元以上公开招标")
    assert req1.min_score == 0.0

    req2 = QARequest(question="50万元以上公开招标", min_score=1.0)
    assert req2.min_score == 1.0


def test_token_usage_and_estimate_cost_cny() -> None:
    usage = TokenUsage(prompt_tokens=1_000, completion_tokens=500, total_tokens=1_500)
    # Default prices: 2.0 CNY / 1M input, 3.0 CNY / 1M output -> 0.002 + 0.0015 = 0.0035
    assert estimate_cost_cny(usage) == 0.0035
    assert estimate_cost_cny(TokenUsage()) == 0.0
    assert (
        estimate_cost_cny(
            usage,
            input_price_per_million=1.0,
            output_price_per_million=4.0,
        )
        == 0.003
    )

    with pytest.raises(ValueError, match="non-negative"):
        TokenUsage(prompt_tokens=-1)
    with pytest.raises(ValueError, match="non-negative"):
        estimate_cost_cny(usage, input_price_per_million=-0.5)


def test_deepseek_client_generate_json_with_usage_and_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = DeepSeekClient(api_key="sk-test-mock-key-123456")

    fake_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
        usage=SimpleNamespace(prompt_tokens=1200, completion_tokens=300, total_tokens=1500),
    )
    monkeypatch.setattr(
        client._client.chat.completions,
        "create",
        lambda **kwargs: fake_completion,
    )

    gen = client.generate_json_with_usage("sys", "usr")
    assert gen.content == '{"ok": true}'
    assert gen.usage == TokenUsage(prompt_tokens=1200, completion_tokens=300, total_tokens=1500)
    assert client.generate_json("sys", "usr") == '{"ok": true}'

    # Missing usage falls back cleanly to zeros.
    fake_no_usage = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
        usage=None,
    )
    monkeypatch.setattr(
        client._client.chat.completions,
        "create",
        lambda **kwargs: fake_no_usage,
    )
    gen_no_usage = client.generate_json_with_usage("sys", "usr")
    assert gen_no_usage.usage == TokenUsage(0, 0, 0)


def test_qa_service_audit_log_records_token_usage_and_cost(tmp_path: Path) -> None:
    retriever = _StubRetriever([_sample_hit()])
    usage = TokenUsage(prompt_tokens=1_000, completion_tokens=500, total_tokens=1_500)
    llm = _StubUsageLLM(
        json.dumps(
            {
                "refused": False,
                "answer": "单笔采购金额达到 50 万元（含）及以上须采用公开招标。",
                "refusal_reason": None,
                "citations": [
                    {
                        "chunk_id": "POL-PROC-2026::3.1::0",
                        "quote": "50 万元（含）及以上须采用公开招标。",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        usage=usage,
    )
    audit_path = tmp_path / "qa_audit.jsonl"
    service = QAService(retriever, llm, audit_log_path=audit_path, indexed_chunks=38)

    resp = service.answer(QARequest(question="多少钱要公开招标？"))
    assert resp.refused is False

    record = json.loads(audit_path.read_text(encoding="utf-8").strip())
    assert record["prompt_tokens"] == 1_000
    assert record["completion_tokens"] == 500
    assert record["total_tokens"] == 1_500
    assert record["estimated_cost_cny"] == 0.0035


def test_qa_service_audit_log_records_zero_cost_when_llm_skipped(tmp_path: Path) -> None:
    audit_path = tmp_path / "qa_audit.jsonl"

    # Case 1: Empty retrieval skips LLM -> 0 tokens & 0.0 CNY
    empty_llm = _StubUsageLLM("{}", TokenUsage(999, 999, 1998))
    empty_service = QAService(_StubRetriever([]), empty_llm, audit_log_path=audit_path)
    resp_empty = empty_service.answer(QARequest(question="公司年假有几天？"))
    assert resp_empty.refused is True
    assert empty_llm.call_count == 0

    # Case 2: min_score gate skips LLM -> 0 tokens & 0.0 CNY
    low_llm = _StubUsageLLM("{}", TokenUsage(999, 999, 1998))
    low_service = QAService(
        _StubRetriever([_sample_low_score_hit()]),
        low_llm,
        audit_log_path=audit_path,
    )
    resp_low = low_service.answer(QARequest(question="低分拦截测试", min_score=0.05))
    assert resp_low.refused is True
    assert low_llm.call_count == 0

    lines = [
        json.loads(line) for line in audit_path.read_text(encoding="utf-8").strip().splitlines()
    ]
    assert len(lines) == 2
    for record in lines:
        assert record["prompt_tokens"] == 0
        assert record["completion_tokens"] == 0
        assert record["total_tokens"] == 0
        assert record["estimated_cost_cny"] == 0.0
