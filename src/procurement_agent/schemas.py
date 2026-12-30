"""Pydantic v2 request/response contracts with cross-field citation & refusal invariants."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class QARequest(BaseModel):
    """Input payload for POST /api/v1/qa."""

    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("question")
    @classmethod
    def _strip_and_check_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be empty or whitespace-only.")
        return cleaned


class Citation(BaseModel):
    """Grounded citation pointing to an active corpus document and clause."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(min_length=1)
    doc_title: str = Field(min_length=1)
    clause_id: str | None = None
    section_path: tuple[str, ...] = ()
    quote: str = Field(min_length=1)

    @field_validator("quote")
    @classmethod
    def _strip_and_check_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("quote must not be empty or whitespace-only.")
        return cleaned


class QAResponse(BaseModel):
    """Structured QA output enforcing grounding (citations) or explicit refusal."""

    model_config = ConfigDict(frozen=True)

    answer: str = Field(min_length=1)
    refused: bool
    refusal_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    trace_id: str = Field(min_length=1)
    latency_ms: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _enforce_grounding_or_refusal(self) -> Self:
        if self.refused:
            if not (self.refusal_reason and self.refusal_reason.strip()):
                raise ValueError("refusal_reason must be provided when refused=True.")
            if self.citations:
                raise ValueError("citations must be empty when refused=True.")
        else:
            if not self.citations:
                raise ValueError("citations must be non-empty when refused=False.")
        return self


class HealthResponse(BaseModel):
    """Health check payload for GET /health."""

    status: Literal["ok"] = "ok"
    indexed_chunks: int = Field(ge=0)
    model: str = Field(min_length=1)


RiskSeverity = Literal["high", "medium", "low"]
ReviewDecision = Literal["reject", "revise", "approve"]


class RFQReviewRequest(BaseModel):
    """Input payload for POST /api/v1/rfq/review."""

    rfq_text: str = Field(min_length=1, max_length=12000)
    top_k_per_dimension: int = Field(default=3, ge=1, le=5)

    @field_validator("rfq_text")
    @classmethod
    def _strip_and_check_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("rfq_text must not be empty or whitespace-only.")
        return cleaned


class RFQQuoteItem(BaseModel):
    """Structured supplier quote parsed from an RFQ comparison table."""

    model_config = ConfigDict(frozen=True)

    supplier_code: str = Field(min_length=1)
    supplier_name: str = Field(min_length=1)
    price_wan: float = Field(gt=0.0)
    prepayment_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    provides_bank_guarantee: bool | None = None
    notes: str = ""


class ParsedRFQSummary(BaseModel):
    """Deterministic parse output extracted in Workflow Step 1."""

    model_config = ConfigDict(frozen=True)

    rfq_id: str | None = None
    department: str | None = None
    budget_wan: float | None = Field(default=None, gt=0.0)
    declared_method: str | None = None
    quotes: list[RFQQuoteItem] = Field(default_factory=list)
    wants_dept_head_signoff: bool = False
    mentions_unverified_blacklist: bool = False


class RuleFinding(BaseModel):
    """Deterministic hard-rule compliance finding emitted in Workflow Step 3."""

    model_config = ConfigDict(frozen=True)

    rule_code: str = Field(min_length=1)
    severity: RiskSeverity
    message: str = Field(min_length=1)


class RiskItem(BaseModel):
    """Grounded compliance risk item returned by POST /api/v1/rfq/review."""

    model_config = ConfigDict(frozen=True)

    risk_code: str = Field(min_length=1)
    severity: RiskSeverity
    title: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    recommendation: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)


class RFQReviewResponse(BaseModel):
    """Structured compliance review output for the deterministic RFQ Workflow."""

    model_config = ConfigDict(frozen=True)

    trace_id: str = Field(min_length=1)
    workflow_steps: tuple[str, ...]
    parsed_rfq: ParsedRFQSummary
    rule_findings: list[RuleFinding] = Field(default_factory=list)
    overall_decision: ReviewDecision
    summary: str = Field(min_length=1)
    risks: list[RiskItem] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_cny: float = Field(default=0.0, ge=0.0)
