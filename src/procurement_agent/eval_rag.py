"""Offline retrieval evaluation engine for Vector, BM25, and Hybrid RRF strategies.

Zero LLM API cost: evaluates retrieval quality (Hit Rate@K, Recall@K, MRR@K,
deprecated-policy leak rate, and Top-1 score distributions) purely locally.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from procurement_agent.bm25_retriever import BM25Retriever
from procurement_agent.chunker import DocStatus, load_corpus_chunks
from procurement_agent.embeddings import FastEmbedder
from procurement_agent.hybrid_retriever import ChunkRetriever, HybridRetriever
from procurement_agent.vector_store import QdrantVectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
DEFAULT_EVAL_DATASET_PATH = PROJECT_ROOT / "data" / "eval" / "rag_eval_25.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "EVAL-REPORT-W51.md"

CATEGORY_LABELS: dict[str, str] = {
    "single_clause_fact": "单条款精确数值",
    "cross_doc_synthesis": "跨文档综合",
    "deprecated_distractor": "2024 废止干扰",
    "exact_identifier": "精确编号",
    "colloquial_paraphrase": "零原词口语改写",
    "out_of_scope_refusal": "超纲拒答",
}


@dataclass(frozen=True, slots=True)
class EvalCase:
    """Single offline evaluation question loaded from rag_eval_25.json."""

    id: str
    category: str
    question: str
    expected_chunk_ids: tuple[str, ...]
    forbidden_doc_ids: tuple[str, ...]
    should_refuse: bool


@dataclass(frozen=True, slots=True)
class CaseEvalResult:
    """Per-question retrieval trace captured during offline evaluation."""

    case_id: str
    category: str
    should_refuse: bool
    retrieved_chunk_ids: tuple[str, ...]
    retrieved_doc_ids: tuple[str, ...]
    top_score: float
    forbidden_leaked: bool


@dataclass(frozen=True, slots=True)
class ScoreDistribution:
    """Summary statistics of Top-1 retrieval scores for min_score calibration."""

    count: int
    min_score: float
    median_score: float
    max_score: float


@dataclass(frozen=True, slots=True)
class StrategyReport:
    """Aggregated offline evaluation metrics for one retriever configuration."""

    name: str
    status_filter: DocStatus | None
    top_k: int
    hit_rate_at_k: float
    recall_at_k: float
    mrr: float
    category_hit_rates: dict[str, float]
    deprecated_leak_count: int
    deprecated_case_count: int
    deprecated_leak_rate: float
    answerable_score_dist: ScoreDistribution
    refusal_score_dist: ScoreDistribution
    case_results: tuple[CaseEvalResult, ...]


def load_eval_cases(dataset_path: Path = DEFAULT_EVAL_DATASET_PATH) -> list[EvalCase]:
    """Load and parse the offline RAG evaluation dataset JSON."""
    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise TypeError(f"Eval dataset must be a JSON array: {dataset_path}")
    return [
        EvalCase(
            id=str(item["id"]),
            category=str(item["category"]),
            question=str(item["question"]),
            expected_chunk_ids=tuple(item["expected_chunk_ids"]),
            forbidden_doc_ids=tuple(item["forbidden_doc_ids"]),
            should_refuse=bool(item["should_refuse"]),
        )
        for item in raw_items
    ]


# =============================================================================
# Core Retrieval Evaluation Metrics (User-Authored — W51 Day 2)
# =============================================================================


def hit_rate_at_k(
    retrieved_lists: Sequence[Sequence[str]],
    expected_lists: Sequence[Sequence[str]],
    *,
    k: int = 5,
) -> float:
    """Compute Hit Rate@K across a batch of queries.

    Rules:
    1. Validate `k > 0` and `len(retrieved_lists) == len(expected_lists)`
       (raise ValueError otherwise).
    2. If `len(retrieved_lists) == 0`, return `0.0`.
    3. For each `(retrieved, expected)` pair:
       - Deduplicate `expected_set = set(expected)`; fail fast with ValueError if empty.
       - If `set(retrieved[:k]) & expected_set` is non-empty, count as `1.0`, else `0.0`.
    4. Return `hits / len(retrieved_lists)`.
    """

    if k <= 0:
        raise ValueError("k must be greater than 0")
    if len(retrieved_lists) != len(expected_lists):
        raise ValueError("retrieved_lists and expected_lists must have the same length")
    if not retrieved_lists:
        return 0.0
    hits = 0.0
    for idx, (retrieved, expected) in enumerate(zip(retrieved_lists, expected_lists, strict=True)):
        expected_set = set(expected)
        if not expected_set:
            raise ValueError(f"expected must not be empty at index:{idx}")
        hit = 1.0 if (set(retrieved[:k]) & expected_set) else 0.0
        hits += hit
    return hits / len(retrieved_lists)


def recall_at_k(
    retrieved_lists: Sequence[Sequence[str]],
    expected_lists: Sequence[Sequence[str]],
    *,
    k: int = 5,
) -> float:
    """Compute macro-averaged Recall@K across a batch of queries.

    Rules:
    1. Validate `k > 0` and `len(retrieved_lists) == len(expected_lists)`
       (raise ValueError otherwise).
    2. If `len(retrieved_lists) == 0`, return `0.0`.
    3. For each `(retrieved, expected)` pair:
       - Deduplicate `top_k_set = set(retrieved[:k])` and `expected_set = set(expected)`.
       - Fail fast with ValueError if `expected_set` is empty.
       - Otherwise add `len(top_k_set & expected_set) / len(expected_set)`.
    4. Return the mean recall across all queries (`total_recall / len(retrieved_lists)`).
    """
    if k <= 0:
        raise ValueError("k must be greater than 0")
    if len(retrieved_lists) != len(expected_lists):
        raise ValueError("retrieved_lists and expected_lists must have the same length")
    if not retrieved_lists:
        return 0.0
    total_recall = 0.0
    for idx, (retrieved, expected) in enumerate(zip(retrieved_lists, expected_lists, strict=True)):
        expected_set = set(expected)
        if not expected_set:
            raise ValueError(f"expected must not be empty at index:{idx}")
        top_k_set = set(retrieved[:k])
        recall = len(top_k_set & expected_set) / len(expected_set)
        total_recall += recall
    return total_recall / len(retrieved_lists)


def precision_at_k(
    retrieved_lists: Sequence[Sequence[str]], expected_lists: Sequence[Sequence[str]], *, k: int = 5
) -> float:
    if k <= 0:
        raise ValueError("k must be greater than 0")
    if len(retrieved_lists) != len(expected_lists):
        raise ValueError("retrieved_lists and expected_lists must have the same length")
    if not retrieved_lists:
        return 0.0
    total_precision = 0.0
    for idx, (retrieved, expected) in enumerate(zip(retrieved_lists, expected_lists, strict=True)):
        expected_set = set(expected)
        if not expected_set:
            raise ValueError(f"expected must not be empty at index:{idx}")
        top_k_set = set(retrieved[:k])
        precision = len(top_k_set & expected_set) / k
        total_precision += precision
    return total_precision / len(retrieved_lists)


def mrr(
    retrieved_lists: Sequence[Sequence[str]],
    expected_lists: Sequence[Sequence[str]],
    *,
    k: int = 5,
) -> float:
    """Compute Mean Reciprocal Rank (MRR@K) across a batch of queries.

    Rules:
    1. Validate `k > 0` and `len(retrieved_lists) == len(expected_lists)`
       (raise ValueError otherwise).
    2. If `len(retrieved_lists) == 0`, return `0.0`.
    3. For each `(retrieved, expected)` pair:
       - Deduplicate `expected_set = set(expected)`; fail fast with ValueError if empty.
       - Scan `retrieved[:k]` with 1-based rank (`enumerate(retrieved[:k], start=1)`):
         - On the FIRST `cid` found in `expected_set`, add `1.0 / rank` and `break`.
         - If none matches, this query contributes `0.0`.
    4. Return `total_rr / len(retrieved_lists)`.
    """
    if k <= 0:
        raise ValueError("k must be greater than 0")
    if len(retrieved_lists) != len(expected_lists):
        raise ValueError("retrieved_lists and expected_lists must have the same length")
    if not retrieved_lists:
        return 0.0
    total_rr = 0.0
    for idx, (retrieved, expected) in enumerate(zip(retrieved_lists, expected_lists, strict=True)):
        expected_set = set(expected)
        if not expected_set:
            raise ValueError(f"expected must not be empty at index:{idx}")
        for rank, cid in enumerate(retrieved[:k], start=1):
            if cid in expected_set:
                total_rr += 1.0 / rank
                break
    return total_rr / len(retrieved_lists)


# =============================================================================
# Offline Evaluation Orchestration & Report Rendering
# =============================================================================


def summarize_scores(scores: Sequence[float]) -> ScoreDistribution:
    """Compute min / median / max summary for a sequence of Top-1 retrieval scores."""
    if not scores:
        return ScoreDistribution(count=0, min_score=0.0, median_score=0.0, max_score=0.0)
    return ScoreDistribution(
        count=len(scores),
        min_score=round(min(scores), 5),
        median_score=round(float(statistics.median(scores)), 5),
        max_score=round(max(scores), 5),
    )


def evaluate_strategy(
    name: str,
    retriever: ChunkRetriever,
    cases: Sequence[EvalCase],
    *,
    top_k: int = 5,
    status_filter: DocStatus | None = "active",
) -> StrategyReport:
    """Evaluate one retriever strategy against all EvalCase items."""
    case_results: list[CaseEvalResult] = []
    answerable_retrieved: list[tuple[str, ...]] = []
    answerable_expected: list[tuple[str, ...]] = []
    by_category: dict[str, tuple[list[tuple[str, ...]], list[tuple[str, ...]]]] = defaultdict(
        lambda: ([], [])
    )
    answerable_top_scores: list[float] = []
    refusal_top_scores: list[float] = []
    deprecated_case_count = 0
    deprecated_leak_count = 0

    for case in cases:
        hits = retriever.search(case.question, top_k=top_k, status_filter=status_filter)
        retrieved_chunk_ids = tuple(h.chunk.chunk_id for h in hits)
        retrieved_doc_ids = tuple(h.chunk.doc_id for h in hits)
        top_score = float(hits[0].score) if hits else 0.0

        forbidden_set = set(case.forbidden_doc_ids)
        forbidden_leaked = bool(forbidden_set.intersection(retrieved_doc_ids))
        if forbidden_set:
            deprecated_case_count += 1
            if forbidden_leaked:
                deprecated_leak_count += 1

        case_results.append(
            CaseEvalResult(
                case_id=case.id,
                category=case.category,
                should_refuse=case.should_refuse,
                retrieved_chunk_ids=retrieved_chunk_ids,
                retrieved_doc_ids=retrieved_doc_ids,
                top_score=top_score,
                forbidden_leaked=forbidden_leaked,
            )
        )

        if case.should_refuse:
            refusal_top_scores.append(top_score)
        else:
            answerable_top_scores.append(top_score)
            answerable_retrieved.append(retrieved_chunk_ids)
            answerable_expected.append(case.expected_chunk_ids)
            by_category[case.category][0].append(retrieved_chunk_ids)
            by_category[case.category][1].append(case.expected_chunk_ids)

    overall_hit = hit_rate_at_k(answerable_retrieved, answerable_expected, k=top_k)
    overall_recall = recall_at_k(answerable_retrieved, answerable_expected, k=top_k)
    overall_mrr = mrr(answerable_retrieved, answerable_expected, k=top_k)
    category_hit_rates = {
        cat: hit_rate_at_k(ret_list, exp_list, k=top_k)
        for cat, (ret_list, exp_list) in by_category.items()
    }
    leak_rate = deprecated_leak_count / deprecated_case_count if deprecated_case_count > 0 else 0.0

    return StrategyReport(
        name=name,
        status_filter=status_filter,
        top_k=top_k,
        hit_rate_at_k=overall_hit,
        recall_at_k=overall_recall,
        mrr=overall_mrr,
        category_hit_rates=category_hit_rates,
        deprecated_leak_count=deprecated_leak_count,
        deprecated_case_count=deprecated_case_count,
        deprecated_leak_rate=leak_rate,
        answerable_score_dist=summarize_scores(answerable_top_scores),
        refusal_score_dist=summarize_scores(refusal_top_scores),
        case_results=tuple(case_results),
    )


def run_offline_retrieval_eval(
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    dataset_path: Path = DEFAULT_EVAL_DATASET_PATH,
    top_k: int = 5,
) -> list[StrategyReport]:
    """Run all 5 retrieval strategy comparisons locally (zero LLM API cost)."""
    chunks = load_corpus_chunks(corpus_dir)
    cases = load_eval_cases(dataset_path)

    embedder = FastEmbedder()
    bm25_retriever = BM25Retriever(chunks)

    with QdrantVectorStore(embedder, path=None) as vector_store:
        vector_store.upsert_chunks(chunks)
        hybrid_retriever = HybridRetriever(vector_store, bm25_retriever)

        configs: list[tuple[str, ChunkRetriever, DocStatus | None]] = [
            ("Vector Only (active)", vector_store, "active"),
            ("BM25 Only (active)", bm25_retriever, "active"),
            ("Hybrid RRF (active)", hybrid_retriever, "active"),
            ("Vector Only (unfiltered)", vector_store, None),
            ("Hybrid RRF (unfiltered)", hybrid_retriever, None),
        ]
        return [
            evaluate_strategy(name, retriever, cases, top_k=top_k, status_filter=status_filter)
            for name, retriever, status_filter in configs
        ]


def render_markdown_report(
    reports: Sequence[StrategyReport],
    *,
    top_k: int = 5,
) -> str:
    """Render a reproducible Markdown evaluation report with min_score calibration data."""
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    first = reports[0] if reports else None
    answerable_total = first.answerable_score_dist.count if first else 0
    refusal_total = first.refusal_score_dist.count if first else 0
    total_cases = answerable_total + refusal_total
    deprecated_total = first.deprecated_case_count if first else 0

    lines: list[str] = [
        "# 项目 A 检索层离线评测报告（W51 / W54 扩充版）",
        "",
        f"> 生成时间：{generated_at}",
        f"> 评测数据集：`data/eval/rag_eval_25.json`（{total_cases} 题：{answerable_total} 道可答题 + {refusal_total} 道超纲拒答题，含 W54 增补 5 道零原词口语改写题）",
        f"> 评测配置：本地 `FastEmbedder (BAAI/bge-small-zh-v1.5)` + `Qdrant` + `BM25` + `RRF (k=60)`，Top-K = {top_k}，**零 LLM API 成本**",
        "",
        f"## 1. 总体检索指标对比（{answerable_total} 道可答题 + {deprecated_total} 道废止干扰泄漏率）",
        "",
        f"| 策略 | `status_filter` | Hit Rate@{top_k} | Recall@{top_k} | MRR@{top_k} | 废止文档泄漏（{deprecated_total}题） |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for r in reports:
        filter_label = f"`{r.status_filter}`" if r.status_filter is not None else "`None`（无过滤）"
        leak_str = (
            f"{r.deprecated_leak_count}/{r.deprecated_case_count} ({r.deprecated_leak_rate:.0%})"
        )
        lines.append(
            f"| {r.name} | {filter_label} | {r.hit_rate_at_k:.1%} | "
            f"{r.recall_at_k:.1%} | {r.mrr:.4f} | {leak_str} |"
        )

    answerable_categories = [
        "single_clause_fact",
        "cross_doc_synthesis",
        "deprecated_distractor",
        "exact_identifier",
        "colloquial_paraphrase",
    ]
    lines.extend(
        [
            "",
            f"## 2. 分大类 Hit Rate@{top_k} 明细（每类 5 题）",
            "",
            "| 策略 | " + " | ".join(CATEGORY_LABELS[c] for c in answerable_categories) + " |",
            "|---|" + "|".join("---:" for _ in answerable_categories) + "|",
        ]
    )
    for r in reports:
        cells = [f"{r.category_hit_rates.get(cat, 0.0):.0%}" for cat in answerable_categories]
        lines.append(f"| {r.name} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## 3. Top-1 分数分布与 `min_score` 刻度标定",
            "",
            f"| 策略 | 可答题 ({answerable_total}题) min / median / max | 超纲拒答题 ({refusal_total}题) min / median / max | 分数可分性观察 |",
            "|---|---|---|---|",
        ]
    )

    for r in reports:
        if r.status_filter != "active":
            continue
        ans = r.answerable_score_dist
        ref = r.refusal_score_dist
        gap = ans.min_score - ref.max_score
        if gap > 0:
            obs = f"存在清晰间隔（gap={gap:.5f}）"
        else:
            obs = f"存在重叠区间（overlap={abs(gap):.5f}）"
        lines.append(
            f"| {r.name} | `{ans.min_score:.5f}` / `{ans.median_score:.5f}` / `{ans.max_score:.5f}` "
            f"| `{ref.min_score:.5f}` / `{ref.median_score:.5f}` / `{ref.max_score:.5f}` | {obs} |"
        )

    hybrid_active = next((r for r in reports if r.name == "Hybrid RRF (active)"), None)
    if hybrid_active is not None:
        lines.extend(
            [
                "",
                "### 3.1 `Hybrid RRF (active)` 逐题 Top-1 分数与命中明细",
                "",
                "| 题号 | 类别 | 应拒答 | Top-1 RRF 分数 | Top-1 命中 chunk_id |",
                "|---|---|---|---:|---|",
            ]
        )
        for item in hybrid_active.case_results:
            top_cid = item.retrieved_chunk_ids[0] if item.retrieved_chunk_ids else "(empty)"
            cat_label = CATEGORY_LABELS.get(item.category, item.category)
            refuse_label = "是" if item.should_refuse else "否"
            lines.append(
                f"| {item.case_id} | {cat_label} | {refuse_label} | "
                f"`{item.top_score:.5f}` | `{top_cid}` |"
            )

        ans = hybrid_active.answerable_score_dist
        ref = hybrid_active.refusal_score_dist
        lines.extend(
            [
                "",
                "### 3.2 `min_score` 标定结论（基于实测刻度）",
                "",
                (
                    "- **RRF 刻度特性**：在 `k=60`、双路等权（`w=1`）配置下，单路最高分为 "
                    "`1/(60+1) ≈ 0.01639`，双路均排第 1 的理论上限为 `2/(60+1) ≈ 0.03279`。"
                ),
                (
                    f"- **实测分布**：{ans.count} 道可答题 Top-1 RRF 区间为 "
                    f"`{ans.min_score:.5f} ~ {ans.max_score:.5f}`"
                    f"（中位数 `{ans.median_score:.5f}`）；{ref.count} 道超纲拒答题 Top-1 RRF 区间为 "
                    f"`{ref.min_score:.5f} ~ {ref.max_score:.5f}`（中位数 `{ref.median_score:.5f}`）。"
                ),
                "- **工程标定建议**：",
                "  1. 若把 `QARequest.min_score` 设为过高值（如 `>= 0.025`），会误杀只被单路召回的精确编号/长尾题；",
                "  2. 由于 RRF 只依赖**排名而非原始相似度绝对值**，即使超纲问题也会在向量库中返回最“相对接近”的 Top-K 文档，导致 Top-1 RRF 分数可能与可答题重叠；",
                "  3. 因此当前系统采用**双层防线**：`min_score` 设为保守防噪声下限（默认 `0.0` 或仅在需要时设为 `< 可答题最小值`，防止低排名残片挤入上下文），真正的高精度拒答由 **LLM 强证据 Prompt + 服务端确定性引用核验拦截** 兜底。",
            ]
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI entrypoint: run offline eval and write docs/EVAL-REPORT-W51.md."""
    existing_tail = ""
    if DEFAULT_REPORT_PATH.is_file():
        existing_text = DEFAULT_REPORT_PATH.read_text(encoding="utf-8")
        marker = "\n## 4. "
        idx = existing_text.find(marker)
        if idx != -1:
            existing_tail = existing_text[idx:]

    reports = run_offline_retrieval_eval(top_k=5)
    markdown = render_markdown_report(reports, top_k=5)
    if existing_tail:
        markdown = markdown.rstrip("\n") + "\n" + existing_tail
    DEFAULT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_REPORT_PATH.write_text(markdown, encoding="utf-8")
    print(f"Wrote offline retrieval eval report to: {DEFAULT_REPORT_PATH}")
    for r in reports:
        print(
            f"  - {r.name:26s} | Hit@5={r.hit_rate_at_k:.1%} "
            f"| Recall@5={r.recall_at_k:.1%} | MRR@5={r.mrr:.4f} "
            f"| Leak={r.deprecated_leak_count}/{r.deprecated_case_count}"
        )


if __name__ == "__main__":
    main()
