"""Grounded procurement QA orchestration with citation verification and sanitized audit logging."""

from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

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
from procurement_agent.schemas import Citation, QARequest, QAResponse
from procurement_agent.vector_store import RetrievedChunk

SYSTEM_PROMPT = """你是星辰智造科技有限公司的企业采购合规问答助手。
你必须严格基于【检索证据】回答用户问题，严禁编造任何制度条款、金额阈值或数字。

输出要求（必须返回合法 JSON 对象，字段如下）：
{
  "refused": false,
  "answer": "简洁准确的合规结论与说明",
  "refusal_reason": null,
  "citations": [
    {
      "chunk_id": "必须原样复制证据中的 chunk_id",
      "quote": "从该条证据原文中摘录的关键依据句子"
    }
  ]
}

硬性规则：
1. 仅当【检索证据】直接支持回答时，设置 "refused": false，并至少提供 1 条来自【检索证据】的 citation（chunk_id 必须原样复制）。
2. 若问题超出采购/供应链制度范围（如年假、差旅报销、人事薪酬、天气等），或【检索证据】不足以给出确切结论，必须设置：
   "refused": true,
   "answer": "抱歉，当前企业采购制度知识库中未检索到与该问题直接相关的有效条款依据，无法为您解答。",
   "refusal_reason": "简明说明拒答原因（如：问题超出采购制度范围 / 知识库无相关依据）",
   "citations": []
3. 严禁引用【检索证据】之外的任何文档或条款号。"""


class _LLMCitation(BaseModel):
    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class _LLMOutput(BaseModel):
    refused: bool
    answer: str = Field(min_length=1)
    refusal_reason: str | None = None
    citations: list[_LLMCitation] = Field(default_factory=list)


def _format_evidence_prompt(question: str, hits: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for idx, item in enumerate(hits, start=1):
        c = item.chunk
        clause_label = c.clause_id or "无编号章节"
        section = " > ".join(c.section_path) if c.section_path else c.doc_title
        blocks.append(
            f"[证据 {idx}]\n"
            f"chunk_id: {c.chunk_id}\n"
            f"doc_id: {c.doc_id}\n"
            f"doc_title: {c.doc_title}\n"
            f"clause_id: {clause_label}\n"
            f"section: {section}\n"
            f"content:\n{c.content}"
        )
    evidence_text = "\n\n---\n\n".join(blocks)
    return f"【用户问题】\n{question}\n\n【检索证据】\n{evidence_text}"


class QAService:
    """Orchestrates HybridRetriever + LLMClient + deterministic citation check + audit log."""

    def __init__(
        self,
        retriever: ChunkRetriever,
        llm_client: LLMClient,
        *,
        audit_log_path: Path | None = None,
        indexed_chunks: int = 0,
    ) -> None:
        self._retriever = retriever
        self._llm_client = llm_client
        self._audit_log_path = audit_log_path
        self._indexed_chunks = indexed_chunks

    @property
    def model_name(self) -> str:
        return self._llm_client.model_name

    @property
    def indexed_chunks(self) -> int:
        return self._indexed_chunks

    def answer(self, request: QARequest) -> QAResponse:
        t0 = time.perf_counter()
        trace_id = f"qa-{uuid.uuid4().hex[:12]}"

        hits = self._retriever.search(
            request.question,
            top_k=request.top_k,
            status_filter="active",
        )
        if not hits:
            response = QAResponse(
                answer="抱歉，当前企业采购制度知识库中未检索到与该问题相关的有效条款依据，无法为您解答。",
                refused=True,
                refusal_reason="知识库未检索到相关有效条款（已跳过大模型生成）。",
                citations=[],
                trace_id=trace_id,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
            self._write_audit_log(request.question, [], response)
            return response

        qualified_hits = [h for h in hits if h.score >= request.min_score]
        if not qualified_hits:
            response = QAResponse(
                answer="抱歉，当前企业采购制度知识库中检索到与该问题相关的条款依据没有达到规定评分，无法为您解答。",
                refused=True,
                refusal_reason="知识库检索到相关条款评分不达标（已跳过大模型生成）。",
                citations=[],
                trace_id=trace_id,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
            self._write_audit_log(request.question, [], response)
            return response

        user_prompt = _format_evidence_prompt(request.question, qualified_hits)
        generation = self._invoke_llm(SYSTEM_PROMPT, user_prompt)
        llm_output = self._parse_llm_output(generation.content)

        retrieved_by_id = {hit.chunk.chunk_id: hit.chunk for hit in qualified_hits}
        response = self._build_grounded_response(
            llm_output=llm_output,
            retrieved_by_id=retrieved_by_id,
            trace_id=trace_id,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
        self._write_audit_log(
            request.question,
            [hit.chunk.chunk_id for hit in qualified_hits],
            response,
            usage=generation.usage,
        )
        return response

    def _invoke_llm(self, system_prompt: str, user_prompt: str) -> LLMGeneration:
        with_usage_fn = getattr(self._llm_client, "generate_json_with_usage", None)
        if callable(with_usage_fn):
            result = with_usage_fn(system_prompt, user_prompt)
            if isinstance(result, LLMGeneration):
                return result
        raw_json = self._llm_client.generate_json(system_prompt, user_prompt)
        return LLMGeneration(content=raw_json, usage=TokenUsage())

    @staticmethod
    def _parse_llm_output(raw_json: str) -> _LLMOutput:
        try:
            payload = json.loads(raw_json)
            return _LLMOutput.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise LLMError(
                f"LLM returned malformed structured JSON: {sanitize_secret_text(str(exc))}"
            ) from None

    @staticmethod
    def _build_grounded_response(
        *,
        llm_output: _LLMOutput,
        retrieved_by_id: dict[str, object],
        trace_id: str,
        latency_ms: float,
    ) -> QAResponse:
        if llm_output.refused:
            reason = (llm_output.refusal_reason or "").strip() or "问题超出当前采购制度知识库范围。"
            return QAResponse(
                answer=llm_output.answer.strip(),
                refused=True,
                refusal_reason=reason,
                citations=[],
                trace_id=trace_id,
                latency_ms=latency_ms,
            )

        verified_citations: list[Citation] = []
        seen_chunk_ids: set[str] = set()
        for raw_cit in llm_output.citations:
            cid = raw_cit.chunk_id.strip()
            if cid in seen_chunk_ids or cid not in retrieved_by_id:
                continue
            chunk = retrieved_by_id[cid]
            quote = raw_cit.quote.strip()
            if not is_quote_grounded(quote, chunk.content):  # type: ignore[attr-defined]
                continue
            seen_chunk_ids.add(cid)
            verified_citations.append(
                Citation(
                    doc_id=chunk.doc_id,  # type: ignore[attr-defined]
                    doc_title=chunk.doc_title,  # type: ignore[attr-defined]
                    clause_id=chunk.clause_id,  # type: ignore[attr-defined]
                    section_path=chunk.section_path,  # type: ignore[attr-defined]
                    quote=quote,
                )
            )

        # Hard guardrail: if LLM answered without any verifiable retrieved chunk, refuse safely.
        if not verified_citations:
            return QAResponse(
                answer="抱歉，系统未能核验到有效的制度条款引用依据，为防止合规误导已拒绝回答。",
                refused=True,
                refusal_reason="模型输出缺少可核验的检索条款引用（幻觉引用拦截）。",
                citations=[],
                trace_id=trace_id,
                latency_ms=latency_ms,
            )

        return QAResponse(
            answer=llm_output.answer.strip(),
            refused=False,
            refusal_reason=None,
            citations=verified_citations,
            trace_id=trace_id,
            latency_ms=latency_ms,
        )

    def _write_audit_log(
        self,
        question: str,
        retrieved_chunk_ids: list[str],
        response: QAResponse,
        *,
        usage: TokenUsage | None = None,
    ) -> None:
        if self._audit_log_path is None:
            return
        resolved_usage = usage or TokenUsage()
        self._audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "trace_id": response.trace_id,
            "model": self._llm_client.model_name,
            "question_preview": sanitize_secret_text(question)[:80],
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "cited_doc_ids": [c.doc_id for c in response.citations],
            "refused": response.refused,
            "latency_ms": response.latency_ms,
            "prompt_tokens": resolved_usage.prompt_tokens,
            "completion_tokens": resolved_usage.completion_tokens,
            "total_tokens": resolved_usage.total_tokens,
            "estimated_cost_cny": estimate_cost_cny(resolved_usage),
        }
        with self._audit_log_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
