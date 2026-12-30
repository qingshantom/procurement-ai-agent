"""Unit tests for offline retrieval metrics and evaluation orchestration."""

from __future__ import annotations

import pytest

from procurement_agent.chunker import DocStatus, DocumentChunk
from procurement_agent.eval_rag import (
    EvalCase,
    evaluate_strategy,
    hit_rate_at_k,
    mrr,
    precision_at_k,
    recall_at_k,
    render_markdown_report,
    summarize_scores,
)
from procurement_agent.vector_store import RetrievedChunk


def _chunk(chunk_id: str, doc_id: str, status: DocStatus = "active") -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_title=f"Title-{doc_id}",
        doc_type="policy",
        status=status,
        effective_date="2026-01-01",
        source_file="stub.md",
        section_path=("章节",),
        clause_id="1.1",
        chunk_index=0,
        content="测试内容",
        embedding_text="测试内容",
    )


class _MappingRetriever:
    def __init__(self, responses: dict[str, list[RetrievedChunk]]) -> None:
        self._responses = responses
        self.seen_filters: list[DocStatus | None] = []

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        status_filter: DocStatus | None = "active",
    ) -> list[RetrievedChunk]:
        self.seen_filters.append(status_filter)
        hits = self._responses.get(query, [])
        if status_filter is not None:
            hits = [h for h in hits if h.chunk.status == status_filter]
        return hits[:top_k]


def test_metrics_compute_exact_values_with_k_cutoff_and_dedup() -> None:
    retrieved = [
        ["c1", "c2", "c3"],  # hits c1 at rank 1 (1/1 expected)
        ["x1", "c2", "c3", "c4"],  # with k=3 hits c2,c3 (rank 2; 2/3 expected, c4 cut off)
        ["x1", "x2", "x3"],  # miss
        ["c5", "c5", "x1"],  # duplicate retrieved ID should not inflate recall > 1.0
    ]
    expected = [
        ["c1"],
        ["c2", "c3", "c4"],
        ["c9"],
        ["c5", "c5"],  # duplicate expected ID should deduplicate cleanly
    ]

    assert hit_rate_at_k(retrieved, expected, k=3) == pytest.approx(3.0 / 4.0)
    # Recalls: 1.0, 2/3, 0.0, 1.0 -> mean = (8/3) / 4 = 2/3
    assert recall_at_k(retrieved, expected, k=3) == pytest.approx(2.0 / 3.0)
    # RRs: 1.0, 0.5, 0.0, 1.0 -> mean = 2.5 / 4 = 0.625
    assert mrr(retrieved, expected, k=3) == pytest.approx(0.625)

    # Expanding k=4 includes c4 in query 2 -> recall becomes (1 + 1 + 0 + 1) / 4 = 0.75
    assert recall_at_k(retrieved, expected, k=4) == pytest.approx(0.75)

    # Expanding k=4 includes c4 in query 2 -> precision becomes ((1/4) + (3/4) + (0/4) + (1/4)) / 4 = 0.3125
    assert precision_at_k(retrieved, expected, k=4) == pytest.approx(0.3125)

    # Expanding k=3 includes c4 in query 2 -> precision becomes ((1/3) + (2/3) + (0/3) + (1/3)) / 4 = 1/3
    assert precision_at_k(retrieved, expected, k=3) == pytest.approx(1 / 3)

    assert precision_at_k([[]], [["c1"]], k=5) == 0.0


def test_metrics_handle_empty_batch_and_fail_fast_validation() -> None:
    assert hit_rate_at_k([], [], k=5) == 0.0
    assert recall_at_k([], [], k=5) == 0.0
    assert mrr([], [], k=5) == 0.0
    assert precision_at_k([], [], k=5) == 0.0

    for fn in (hit_rate_at_k, recall_at_k, mrr, precision_at_k):
        with pytest.raises(ValueError, match="greater than 0"):
            fn([["a"]], [["a"]], k=0)
        with pytest.raises(ValueError, match="same length"):
            fn([["a"]], [["a"], ["b"]], k=5)
        with pytest.raises(ValueError, match="expected must not be empty"):
            fn([["a"]], [[]], k=5)


def test_summarize_scores_handles_empty_and_values() -> None:
    empty = summarize_scores([])
    assert empty.count == 0
    assert empty.min_score == 0.0

    dist = summarize_scores([0.03279, 0.01639, 0.025])
    assert dist.count == 3
    assert dist.min_score == pytest.approx(0.01639)
    assert dist.median_score == pytest.approx(0.025)
    assert dist.max_score == pytest.approx(0.03279)


def test_evaluate_strategy_tracks_metrics_leaks_and_report_rendering() -> None:
    cases = [
        EvalCase(
            id="E1",
            category="single_clause_fact",
            question="q1",
            expected_chunk_ids=("POL-PROC-2026::3.1::0",),
            forbidden_doc_ids=(),
            should_refuse=False,
        ),
        EvalCase(
            id="E2",
            category="deprecated_distractor",
            question="q2",
            expected_chunk_ids=("POL-PROC-2026::3.1::0",),
            forbidden_doc_ids=("POL-PROC-2024",),
            should_refuse=False,
        ),
        EvalCase(
            id="E3",
            category="out_of_scope_refusal",
            question="q3",
            expected_chunk_ids=(),
            forbidden_doc_ids=(),
            should_refuse=True,
        ),
    ]
    retriever = _MappingRetriever(
        {
            "q1": [
                RetrievedChunk(
                    chunk=_chunk("POL-PROC-2026::3.1::0", "POL-PROC-2026", "active"),
                    score=0.032,
                    source="hybrid",
                )
            ],
            "q2": [
                RetrievedChunk(
                    chunk=_chunk("POL-PROC-2024::3.1::0", "POL-PROC-2024", "deprecated"),
                    score=0.031,
                    source="hybrid",
                ),
                RetrievedChunk(
                    chunk=_chunk("POL-PROC-2026::3.1::0", "POL-PROC-2026", "active"),
                    score=0.028,
                    source="hybrid",
                ),
            ],
            "q3": [
                RetrievedChunk(
                    chunk=_chunk("POL-FAQ-2026::1.1::0", "POL-FAQ-2026", "active"),
                    score=0.016,
                    source="hybrid",
                )
            ],
        }
    )

    active_report = evaluate_strategy(
        "Hybrid RRF (active)",
        retriever,
        cases,
        top_k=5,
        status_filter="active",
    )
    assert active_report.hit_rate_at_k == pytest.approx(1.0)
    assert active_report.recall_at_k == pytest.approx(1.0)
    assert active_report.mrr == pytest.approx(1.0)
    assert active_report.deprecated_case_count == 1
    assert active_report.deprecated_leak_count == 0
    assert active_report.deprecated_leak_rate == 0.0
    assert active_report.answerable_score_dist.count == 2
    assert active_report.refusal_score_dist.count == 1
    assert active_report.refusal_score_dist.max_score == pytest.approx(0.016)

    unfiltered_report = evaluate_strategy(
        "Hybrid RRF (unfiltered)",
        retriever,
        cases,
        top_k=5,
        status_filter=None,
    )
    assert unfiltered_report.deprecated_leak_count == 1
    assert unfiltered_report.deprecated_leak_rate == pytest.approx(1.0)
    assert unfiltered_report.mrr == pytest.approx(0.75)  # E1 rank 1 (1.0), E2 rank 2 (0.5)

    md = render_markdown_report([active_report, unfiltered_report], top_k=5)
    assert "Hybrid RRF (active)" in md
    assert "Hybrid RRF (unfiltered)" in md
    assert "min_score" in md
    assert "E3" in md
