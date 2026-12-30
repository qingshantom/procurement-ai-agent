"""FastAPI contract tests for GET /health and POST /api/v1/qa."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from procurement_agent import api as api_module
from procurement_agent.agent_graph import ProcurementAgentGraph
from procurement_agent.api import create_app
from procurement_agent.chunker import DocStatus, DocumentChunk
from procurement_agent.ledger_client import JsonLedgerClient
from procurement_agent.llm_client import LLMError
from procurement_agent.qa_service import QAService
from procurement_agent.rfq_reviewer import RFQReviewerService
from procurement_agent.tools import ProcurementToolkit
from procurement_agent.vector_store import RetrievedChunk


def _hit() -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id="POL-CON-2026::2.2::0",
        doc_id="POL-CON-2026",
        doc_title="采购合同付款节点与履约异常处理规范",
        doc_type="policy",
        status="active",
        effective_date="2026-01-15",
        source_file="05-contract-payment-sla.md",
        section_path=("第二章 付款比例与质保金规范", "2.2 超比例预付款例外审批"),
        clause_id="2.2",
        chunk_index=0,
        content="超过 30% 的预付款须由 CFO 书面特批并提供等额银行保函。",
        embedding_text="【合同规范 | 2.2】\n超过 30% 的预付款须由 CFO 书面特批并提供等额银行保函。",
    )
    return RetrievedChunk(chunk=chunk, score=0.032, source="hybrid")


class _StubRetriever:
    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        status_filter: DocStatus | None = "active",
    ) -> list[RetrievedChunk]:
        return [_hit()][:top_k]


class _OkLLM:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    @property
    def model_name(self) -> str:
        return "mock-deepseek"

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps(self._payload, ensure_ascii=False)


class _FailingLLM:
    @property
    def model_name(self) -> str:
        return "mock-deepseek"

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        raise LLMError("Upstream error with leaked key sk-live999888777")


def test_health_and_qa_endpoint_grounded_success() -> None:
    service = QAService(
        _StubRetriever(),
        _OkLLM(
            {
                "refused": False,
                "answer": "不可以口头同意，超 30% 预付款须 CFO 书面特批并提供等额银行保函。",
                "refusal_reason": None,
                "citations": [
                    {
                        "chunk_id": "POL-CON-2026::2.2::0",
                        "quote": "超过 30% 的预付款须由 CFO 书面特批并提供等额银行保函。",
                    }
                ],
            }
        ),
        indexed_chunks=38,
    )
    client = TestClient(create_app(qa_service=service))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "indexed_chunks": 38, "model": "mock-deepseek"}

    resp = client.post("/api/v1/qa", json={"question": "45%预付款口头同意行不行？"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["refused"] is False
    assert data["citations"][0]["doc_id"] == "POL-CON-2026"
    assert data["citations"][0]["clause_id"] == "2.2"
    assert data["trace_id"].startswith("qa-")


def test_qa_endpoint_refusal_and_validation_errors() -> None:
    service = QAService(
        _StubRetriever(),
        _OkLLM(
            {
                "refused": True,
                "answer": "抱歉，知识库不包含年假制度。",
                "refusal_reason": "问题超出采购制度知识库范围。",
                "citations": [],
            }
        ),
        indexed_chunks=38,
    )
    client = TestClient(create_app(qa_service=service))

    resp = client.post("/api/v1/qa", json={"question": "员工年假有几天？"})
    assert resp.status_code == 200
    assert resp.json()["refused"] is True
    assert resp.json()["citations"] == []

    # Blank question & out-of-range top_k -> 422
    assert client.post("/api/v1/qa", json={"question": "   "}).status_code == 422
    assert client.post("/api/v1/qa", json={"question": "招标", "top_k": 99}).status_code == 422


def test_qa_endpoint_sanitizes_upstream_502_error() -> None:
    service = QAService(_StubRetriever(), _FailingLLM(), indexed_chunks=38)
    client = TestClient(create_app(qa_service=service))

    resp = client.post("/api/v1/qa", json={"question": "公开招标金额门槛"})
    assert resp.status_code == 502
    assert "sk-live999888777" not in resp.text
    assert "[REDACTED_SECRET]" in resp.text


def test_rfq_review_endpoint_success_validation_and_502_sanitization() -> None:
    rfq_service = RFQReviewerService(
        _StubRetriever(),
        _OkLLM(
            {
                "overall_decision": "reject",
                "summary": "发现 50% 预付无保函等高风险违规。",
                "risks": [
                    {
                        "risk_code": "PREPAYMENT_NO_GUARANTEE",
                        "severity": "high",
                        "title": "超比例预付款无保函",
                        "detail": "SUP-004 要求 50% 预付且不提供银行保函。",
                        "recommendation": "驳回该条款或要求 CFO 特批并提供等额保函。",
                        "citations": [
                            {
                                "chunk_id": "POL-CON-2026::2.2::0",
                                "quote": "超过 30% 的预付款须由 CFO 书面特批并提供等额银行保函。",
                            }
                        ],
                    }
                ],
            }
        ),
    )
    client = TestClient(create_app(rfq_service=rfq_service))

    sample_rfq = (
        "- 单据编号：RFQ-2026-Q4-018\n"
        "- 项目预算上限：人民币 58 万元\n"
        "- 当前申报采购方式：询比价\n"
        "| SUP-004 | 蓝鲸硬件 | 59.0 | 10工作日 | 50% 预付（不提供银行保函） | 超预算 |\n"
    )
    resp = client.post("/api/v1/rfq/review", json={"rfq_text": sample_rfq})
    assert resp.status_code == 200
    data = resp.json()
    assert data["trace_id"].startswith("rfq-")
    assert data["overall_decision"] == "reject"
    assert len(data["workflow_steps"]) == 4
    assert data["risks"][0]["citations"][0]["doc_id"] == "POL-CON-2026"

    # Blank rfq_text -> 422
    assert client.post("/api/v1/rfq/review", json={"rfq_text": "   "}).status_code == 422

    # Upstream LLMError -> sanitized 502
    fail_client = TestClient(
        create_app(rfq_service=RFQReviewerService(_StubRetriever(), _FailingLLM()))
    )
    fail_resp = fail_client.post("/api/v1/rfq/review", json={"rfq_text": sample_rfq})
    assert fail_resp.status_code == 502
    assert "sk-live999888777" not in fail_resp.text
    assert "[REDACTED_SECRET]" in fail_resp.text


class _SequenceLLM:
    def __init__(self, payloads: list[dict[str, object]]) -> None:
        self._payloads = list(payloads)

    @property
    def model_name(self) -> str:
        return "mock-deepseek-agent"

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps(self._payloads.pop(0), ensure_ascii=False)


def test_agent_query_endpoint_completed_blocked_validation_and_audit(tmp_path: Path) -> None:
    audit_path = tmp_path / "agent_audit.jsonl"
    toolkit = ProcurementToolkit(JsonLedgerClient())

    # 1. Completed multi-step call + audit log
    llm_ok = _SequenceLLM(
        [
            {
                "thought": "查 SUP-001 状态",
                "action": "call_tool",
                "tool_name": "get_supplier_status",
                "tool_args": {"supplier_query": "SUP-001"},
            },
            {
                "thought": "输出原子化核验结论",
                "action": "final_answer",
                "refused": False,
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
    agent_ok = ProcurementAgentGraph(
        _StubRetriever(),
        toolkit,
        llm_ok,
        audit_log_path=audit_path,
    )
    client = TestClient(create_app(agent_service=agent_ok))
    resp = client.post("/api/v1/agent/query", json={"question": "SUP-001 能正常合作吗？"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["trace_id"].startswith("ag-")
    assert body["status"] == "completed"
    assert len(body["claims"]) == 1
    assert body["hard_stopped"] is False
    assert audit_path.exists()

    # 2. Hard-blocked blacklisted supplier -> 200 with status="blocked"
    llm_blocked = _SequenceLLM(
        [
            {
                "thought": "查 SUP-003 状态",
                "action": "call_tool",
                "tool_name": "get_supplier_status",
                "tool_args": {"supplier_query": "SUP-003"},
            }
        ]
    )
    blocked_client = TestClient(
        create_app(
            agent_service=ProcurementAgentGraph(
                _StubRetriever(),
                toolkit,
                llm_blocked,
                audit_log_path=audit_path,
            )
        )
    )
    resp_blk = blocked_client.post("/api/v1/agent/query", json={"question": "向 SUP-003 发标"})
    assert resp_blk.status_code == 200
    blk_body = resp_blk.json()
    assert blk_body["status"] == "blocked"
    assert blk_body["hard_stopped"] is True
    assert blk_body["termination_code"] == "SUPPLIER_BLACKLISTED"

    # 3. Validation errors -> 422
    assert client.post("/api/v1/agent/query", json={"question": "   "}).status_code == 422
    assert (
        client.post("/api/v1/agent/query", json={"question": "查预算", "max_steps": 99}).status_code
        == 422
    )

    # 4. Upstream LLMError inside planner -> graceful degraded_human with secret redaction
    degraded_client = TestClient(
        create_app(
            agent_service=ProcurementAgentGraph(
                _StubRetriever(),
                toolkit,
                _FailingLLM(),
                audit_log_path=audit_path,
            )
        )
    )
    resp_deg = degraded_client.post("/api/v1/agent/query", json={"question": "查研发中心预算"})
    assert resp_deg.status_code == 200
    deg_body = resp_deg.json()
    assert deg_body["status"] == "degraded_human"
    assert deg_body["degraded_to_human"] is True
    assert "sk-live999888777" not in deg_body["answer"]
    assert "[REDACTED_SECRET]" in deg_body["answer"]


def test_ensure_default_services_is_thread_safe_under_cold_start_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_calls = 0
    sentinel_triplet = (object(), object(), object())

    def _slow_builder() -> tuple[object, object, object]:
        nonlocal build_calls
        build_calls += 1
        time.sleep(0.05)
        return sentinel_triplet

    monkeypatch.setattr(api_module, "_default_qa_service", None)
    monkeypatch.setattr(api_module, "_default_rfq_service", None)
    monkeypatch.setattr(api_module, "_default_agent_service", None)
    monkeypatch.setattr(api_module, "build_default_services", _slow_builder)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: api_module._ensure_default_services(), range(6)))

    assert build_calls == 1
    assert all(res == sentinel_triplet for res in results)


def test_build_default_services_switches_qdrant_url_from_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store_kwargs: list[dict[str, object]] = []

    class _FakeStore:
        def __init__(self, embedder: object, **kwargs: object) -> None:
            _ = embedder
            store_kwargs.append(kwargs)

        def count(self) -> int:
            return 999

        def search(
            self,
            query: str,
            *,
            top_k: int = 5,
            status_filter: DocStatus | None = "active",
        ) -> list[RetrievedChunk]:
            _ = (query, top_k, status_filter)
            return []

    monkeypatch.setattr(api_module, "QdrantVectorStore", _FakeStore)
    monkeypatch.setattr(api_module, "FastEmbedder", lambda **_: object())
    monkeypatch.setattr(api_module, "DeepSeekClient", lambda: _OkLLM({}))
    monkeypatch.setattr(api_module, "load_corpus_chunks", lambda _: [_hit().chunk])
    monkeypatch.setattr(api_module, "build_ledger_client", lambda **_: JsonLedgerClient())

    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    api_module.build_default_services(qdrant_dir=tmp_path / "unused_local")
    assert store_kwargs[-1] == {"url": "http://qdrant:6333"}

    monkeypatch.delenv("QDRANT_URL", raising=False)
    local_dir = tmp_path / "local_qdrant"
    api_module.build_default_services(qdrant_dir=local_dir)
    assert store_kwargs[-1] == {"path": local_dir}
