"""FastAPI web entrypoint exposing /health, /api/v1/qa, /api/v1/rfq/review, and /api/v1/agent/query."""

from __future__ import annotations

import os
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException

from procurement_agent.agent_graph import (
    AgentRunRequest,
    AgentRunResult,
    ProcurementAgentGraph,
)
from procurement_agent.bm25_retriever import BM25Retriever
from procurement_agent.chunker import load_corpus_chunks
from procurement_agent.embeddings import FastEmbedder
from procurement_agent.http_ledger_client import build_ledger_client
from procurement_agent.hybrid_retriever import HybridRetriever
from procurement_agent.llm_client import DeepSeekClient, LLMError, sanitize_secret_text
from procurement_agent.qa_service import QAService
from procurement_agent.rfq_reviewer import RFQReviewerService
from procurement_agent.schemas import (
    HealthResponse,
    QARequest,
    QAResponse,
    RFQReviewRequest,
    RFQReviewResponse,
)
from procurement_agent.tools import ProcurementToolkit
from procurement_agent.vector_store import QDRANT_URL_ENV, QdrantVectorStore

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_DIR = _PROJECT_ROOT / "data" / "corpus"
DEFAULT_QDRANT_DIR = _PROJECT_ROOT / "data" / "qdrant_local"
DEFAULT_AUDIT_LOG_PATH = _PROJECT_ROOT / "data" / "audit_logs" / "qa_audit.jsonl"
DEFAULT_RFQ_AUDIT_LOG_PATH = _PROJECT_ROOT / "data" / "audit_logs" / "rfq_review_audit.jsonl"
DEFAULT_AGENT_AUDIT_LOG_PATH = _PROJECT_ROOT / "data" / "audit_logs" / "agent_audit.jsonl"

_default_qa_service: QAService | None = None
_default_rfq_service: RFQReviewerService | None = None
_default_agent_service: ProcurementAgentGraph | None = None
_default_services_lock = Lock()


def build_default_services(
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    qdrant_dir: Path = DEFAULT_QDRANT_DIR,
    qdrant_url: str | None = None,
    audit_log_path: Path = DEFAULT_AUDIT_LOG_PATH,
    rfq_audit_log_path: Path = DEFAULT_RFQ_AUDIT_LOG_PATH,
    agent_audit_log_path: Path = DEFAULT_AGENT_AUDIT_LOG_PATH,
    ledger_path: Path | None = None,
    local_files_only: bool = True,
) -> tuple[QAService, RFQReviewerService, ProcurementAgentGraph]:
    """Assemble QA, RFQ, and LangGraph Agent services sharing a single Qdrant handle."""
    chunks = load_corpus_chunks(corpus_dir)
    embedder = FastEmbedder(local_files_only=local_files_only)
    resolved_qdrant_url = (
        qdrant_url if qdrant_url is not None else os.environ.get(QDRANT_URL_ENV, "")
    ).strip() or None
    vector_store = (
        QdrantVectorStore(embedder, url=resolved_qdrant_url)
        if resolved_qdrant_url is not None
        else QdrantVectorStore(embedder, path=qdrant_dir)
    )
    if vector_store.count() < len(chunks):
        vector_store.upsert_chunks(chunks)
    bm25 = BM25Retriever(chunks)
    retriever = HybridRetriever(vector_store, bm25)
    llm_client = DeepSeekClient()
    resolved_ledger = ledger_path or (corpus_dir / "08-suppliers-and-budgets.json")
    toolkit = ProcurementToolkit(build_ledger_client(ledger_path=resolved_ledger))

    qa_service = QAService(
        retriever=retriever,
        llm_client=llm_client,
        audit_log_path=audit_log_path,
        indexed_chunks=len(chunks),
    )
    rfq_service = RFQReviewerService(
        retriever=retriever,
        llm_client=llm_client,
        audit_log_path=rfq_audit_log_path,
    )
    agent_service = ProcurementAgentGraph(
        retriever=retriever,
        toolkit=toolkit,
        llm_client=llm_client,
        audit_log_path=agent_audit_log_path,
    )
    return qa_service, rfq_service, agent_service


def build_default_qa_service(
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    qdrant_dir: Path = DEFAULT_QDRANT_DIR,
    audit_log_path: Path = DEFAULT_AUDIT_LOG_PATH,
    local_files_only: bool = True,
) -> QAService:
    """Backward-compatible factory returning the default QAService."""
    qa_service, _, _ = build_default_services(
        corpus_dir=corpus_dir,
        qdrant_dir=qdrant_dir,
        audit_log_path=audit_log_path,
        local_files_only=local_files_only,
    )
    return qa_service


def _ensure_default_services() -> tuple[QAService, RFQReviewerService, ProcurementAgentGraph]:
    global _default_qa_service, _default_rfq_service, _default_agent_service
    if (
        _default_qa_service is None
        or _default_rfq_service is None
        or _default_agent_service is None
    ):
        with _default_services_lock:
            if (
                _default_qa_service is None
                or _default_rfq_service is None
                or _default_agent_service is None
            ):
                (
                    _default_qa_service,
                    _default_rfq_service,
                    _default_agent_service,
                ) = build_default_services()
    return _default_qa_service, _default_rfq_service, _default_agent_service


def get_qa_service() -> QAService:
    """FastAPI dependency provider (override in tests via app.dependency_overrides)."""
    qa_service, _, _ = _ensure_default_services()
    return qa_service


def get_rfq_reviewer_service() -> RFQReviewerService:
    """FastAPI dependency provider for the deterministic RFQ compliance review workflow."""
    _, rfq_service, _ = _ensure_default_services()
    return rfq_service


def get_agent_service() -> ProcurementAgentGraph:
    """FastAPI dependency provider for the controlled LangGraph Procurement Agent."""
    _, _, agent_service = _ensure_default_services()
    return agent_service


def create_app(
    qa_service: QAService | None = None,
    rfq_service: RFQReviewerService | None = None,
    agent_service: ProcurementAgentGraph | None = None,
) -> FastAPI:
    """Create the FastAPI application with optional injected services."""
    application = FastAPI(
        title="Enterprise Procurement AI Agent",
        version="0.1.0",
        description=(
            "Hybrid RAG procurement compliance QA, deterministic RFQ review, "
            "and controlled LangGraph Agent API."
        ),
    )

    if qa_service is not None:
        application.dependency_overrides[get_qa_service] = lambda: qa_service
    if rfq_service is not None:
        application.dependency_overrides[get_rfq_reviewer_service] = lambda: rfq_service
    if agent_service is not None:
        application.dependency_overrides[get_agent_service] = lambda: agent_service

    @application.get("/health", response_model=HealthResponse)
    def health(
        service: Annotated[QAService, Depends(get_qa_service)],
    ) -> HealthResponse:
        return HealthResponse(
            status="ok",
            indexed_chunks=service.indexed_chunks,
            model=service.model_name,
        )

    @application.post("/api/v1/qa", response_model=QAResponse)
    def qa(
        request: QARequest,
        service: Annotated[QAService, Depends(get_qa_service)],
    ) -> QAResponse:
        try:
            return service.answer(request)
        except LLMError as exc:
            raise HTTPException(
                status_code=502,
                detail=sanitize_secret_text(str(exc)),
            ) from None
        except ValueError as exc:
            raise HTTPException(
                status_code=503,
                detail=sanitize_secret_text(str(exc)),
            ) from None

    @application.post("/api/v1/rfq/review", response_model=RFQReviewResponse)
    def review_rfq(
        request: RFQReviewRequest,
        service: Annotated[RFQReviewerService, Depends(get_rfq_reviewer_service)],
    ) -> RFQReviewResponse:
        try:
            return service.review(request)
        except LLMError as exc:
            raise HTTPException(
                status_code=502,
                detail=sanitize_secret_text(str(exc)),
            ) from None
        except ValueError as exc:
            raise HTTPException(
                status_code=503,
                detail=sanitize_secret_text(str(exc)),
            ) from None

    @application.post("/api/v1/agent/query", response_model=AgentRunResult)
    def query_agent(
        request: AgentRunRequest,
        service: Annotated[ProcurementAgentGraph, Depends(get_agent_service)],
    ) -> AgentRunResult:
        try:
            return service.run(request)
        except LLMError as exc:
            raise HTTPException(
                status_code=502,
                detail=sanitize_secret_text(str(exc)),
            ) from None
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(
                status_code=503,
                detail=sanitize_secret_text(str(exc)),
            ) from None

    return application


app = create_app()
