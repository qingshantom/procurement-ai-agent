r"""Run 8-case sampled real deepseek-chat E2E evaluation (W51 Day 3).

Usage (PowerShell, inside project root):
    $env:DEEPSEEK_API_KEY = "sk-..."
    .\.venv\Scripts\python.exe scripts/eval_e2e_sample.py --write-report
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from procurement_agent.bm25_retriever import BM25Retriever
from procurement_agent.chunker import load_corpus_chunks
from procurement_agent.embeddings import FastEmbedder
from procurement_agent.eval_e2e import (
    DEFAULT_E2E_SAMPLE_IDS,
    render_e2e_markdown_section,
    run_e2e_sample_eval,
    select_e2e_sample_cases,
    upsert_e2e_report_section,
)
from procurement_agent.eval_rag import (
    DEFAULT_CORPUS_DIR,
    DEFAULT_EVAL_DATASET_PATH,
    DEFAULT_REPORT_PATH,
    PROJECT_ROOT,
    load_eval_cases,
)
from procurement_agent.hybrid_retriever import HybridRetriever
from procurement_agent.llm_client import DeepSeekClient
from procurement_agent.qa_service import QAService
from procurement_agent.vector_store import QdrantVectorStore

DEFAULT_E2E_AUDIT_LOG = PROJECT_ROOT / "data" / "audit_logs" / "eval_e2e_sample.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 8-case sampled E2E QA evaluation.")
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write/update Section 4 in docs/EVAL-REPORT-W51.md with measured results.",
    )
    args = parser.parse_args(argv)

    if not (os.environ.get("DEEPSEEK_API_KEY") or "").strip():
        print("ERROR: 请先在当前终端设置环境变量 DEEPSEEK_API_KEY 后再运行。")
        return 2

    chunks = load_corpus_chunks(DEFAULT_CORPUS_DIR)
    all_cases = load_eval_cases(DEFAULT_EVAL_DATASET_PATH)
    sample_cases = select_e2e_sample_cases(all_cases, DEFAULT_E2E_SAMPLE_IDS)

    embedder = FastEmbedder()
    bm25_retriever = BM25Retriever(chunks)
    llm_client = DeepSeekClient()

    audit_path: Path = DEFAULT_E2E_AUDIT_LOG
    with QdrantVectorStore(embedder, path=None) as vector_store:
        vector_store.upsert_chunks(chunks)
        hybrid = HybridRetriever(vector_store, bm25_retriever)
        qa_service = QAService(
            hybrid,
            llm_client,
            audit_log_path=audit_path,
            indexed_chunks=len(chunks),
        )
        summary = run_e2e_sample_eval(
            qa_service,
            sample_cases,
            audit_log_path=audit_path,
            top_k=5,
        )

    print(
        f"\n=== E2E Sample Eval ({summary.model_name}, {summary.total_cases} cases) ===\n"
        f"Pass rate             : {summary.passed_cases}/{summary.total_cases} "
        f"({summary.pass_rate:.1%})\n"
        f"Refusal accuracy      : {summary.refusal_accuracy:.1%}\n"
        f"Answerable cite hit   : {summary.answerable_citation_hit_rate:.1%}\n"
        f"Forbidden doc cites   : {summary.forbidden_citation_count}\n"
        f"Latency avg / max     : {summary.avg_latency_ms:.2f} ms / {summary.max_latency_ms:.2f} ms\n"
        f"Total tokens (in/out) : {summary.total_prompt_tokens} / "
        f"{summary.total_completion_tokens} (total={summary.total_tokens})\n"
        f"Estimated total cost  : ¥{summary.total_estimated_cost_cny:.6f}\n"
    )
    for r in summary.case_results:
        status = "PASS" if r.passed else "FAIL"
        print(
            f"  [{status}] {r.case_id} ({r.category}) | refused={r.actual_refused} "
            f"| cited={list(r.cited_doc_ids)} | {r.latency_ms:.1f}ms "
            f"| tokens={r.prompt_tokens}/{r.completion_tokens} | ¥{r.estimated_cost_cny:.6f}"
        )

    if args.write_report:
        section_md = render_e2e_markdown_section(summary)
        upsert_e2e_report_section(DEFAULT_REPORT_PATH, section_md)
        print(f"\nUpdated report Section 4: {DEFAULT_REPORT_PATH}")

    return 0 if summary.passed_cases == summary.total_cases else 1


if __name__ == "__main__":
    sys.exit(main())
