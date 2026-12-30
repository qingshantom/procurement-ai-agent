r"""Run 14-case Agent trajectory & partial-faithfulness evaluation (W52 Day 4).

Usage (PowerShell, inside project root):
    # 1. Zero-cost offline mock regression
    .\.venv\Scripts\python.exe scripts/eval_agent_w52.py --mode mock

    # 2. Live deepseek-chat evaluation + write docs/EVAL-REPORT-W52.md
    $env:DEEPSEEK_API_KEY = "sk-..."
    .\.venv\Scripts\python.exe scripts/eval_agent_w52.py --mode live --write-report
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from procurement_agent.bm25_retriever import BM25Retriever
from procurement_agent.chunker import load_corpus_chunks
from procurement_agent.embeddings import FastEmbedder
from procurement_agent.eval_agent import (
    DEFAULT_AGENT_EVAL_DATASET_PATH,
    DEFAULT_CORPUS_DIR,
    DEFAULT_W52_REPORT_PATH,
    PROJECT_ROOT,
    load_agent_eval_cases,
    render_agent_eval_markdown,
    run_agent_trajectory_eval,
)
from procurement_agent.http_ledger_client import build_ledger_client
from procurement_agent.hybrid_retriever import ChunkRetriever, HybridRetriever
from procurement_agent.llm_client import DeepSeekClient
from procurement_agent.vector_store import QdrantVectorStore

DEFAULT_EVAL_AUDIT_LOG = PROJECT_ROOT / "data" / "audit_logs" / "eval_agent_w52.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run 14-case Agent trajectory & partial-faithfulness evaluation."
    )
    parser.add_argument(
        "--mode",
        choices=("mock", "live"),
        default="mock",
        help="Execution mode: 'mock' (0 API cost) or 'live' (real deepseek-chat).",
    )
    parser.add_argument(
        "--ledger-backend",
        choices=("json", "http"),
        default=None,
        help="Ledger backend: 'json' (local file) or 'http' (Spring Boot mock-erp). "
        "Defaults to LEDGER_BACKEND env or 'json'.",
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write rendered Markdown report to docs/EVAL-REPORT-W52.md.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_W52_REPORT_PATH,
        help="Target path for Markdown report when --write-report is set.",
    )
    args = parser.parse_args(argv)

    if args.mode == "live" and not (os.environ.get("DEEPSEEK_API_KEY") or "").strip():
        print("ERROR: --mode live 需要先在当前终端设置环境变量 DEEPSEEK_API_KEY。")
        return 2

    cases = load_agent_eval_cases(DEFAULT_AGENT_EVAL_DATASET_PATH)
    chunks = load_corpus_chunks(DEFAULT_CORPUS_DIR)
    bm25 = BM25Retriever(chunks)
    ledger = build_ledger_client(ledger_backend=args.ledger_backend)

    try:
        if args.mode == "mock":
            retriever: ChunkRetriever = bm25
            summary = run_agent_trajectory_eval(
                cases,
                retriever=retriever,
                ledger_client=ledger,
                mode="mock",
            )
        else:
            embedder = FastEmbedder(local_files_only=True)
            llm_client = DeepSeekClient()
            with QdrantVectorStore(embedder, path=None) as vector_store:
                vector_store.upsert_chunks(chunks)
                hybrid = HybridRetriever(vector_store, bm25)
                summary = run_agent_trajectory_eval(
                    cases,
                    retriever=hybrid,
                    ledger_client=ledger,
                    llm_client=llm_client,
                    mode="live",
                    audit_log_path=DEFAULT_EVAL_AUDIT_LOG,
                )
    finally:
        close_fn = getattr(ledger, "close", None)
        if callable(close_fn):
            close_fn()

    print(
        f"\n=== W52 Agent Trajectory Eval ({summary.mode} | {summary.model_name}) ===\n"
        f"Pass rate             : {summary.passed_cases}/{summary.total_cases} "
        f"({summary.pass_rate:.1%})\n"
        f"Tool exact hit rate   : {summary.tool_exact_hit_rate:.1%}\n"
        f"Avg Tool Recall (#1)  : {summary.avg_tool_recall:.1%}\n"
        f"Avg Arg Accuracy      : {summary.avg_arg_accuracy:.1%}\n"
        f"Hard-stop rate        : {summary.hard_stop_blocked}/{summary.hard_stop_total} "
        f"({summary.hard_stop_rate:.1%})\n"
        f"Avg Claim Rate (#2)   : {summary.avg_verified_claim_rate:.1%}\n"
        f"Avg steps / latency   : {summary.avg_steps:.2f} steps / {summary.avg_latency_ms:.1f} ms\n"
        f"Total tokens / cost   : {summary.total_tokens} tokens / "
        f"¥{summary.total_estimated_cost_cny:.6f} (avg ¥{summary.avg_cost_cny:.6f})\n"
    )
    for r in summary.case_results:
        verdict = "PASS" if r.passed else "FAIL"
        print(
            f"  [{verdict}] {r.case_id} ({r.execution_mode}) | "
            f"{r.expected_status}->{r.actual_status} ({r.actual_termination_code}) | "
            f"tools={list(r.called_tools)} | recall={r.tool_recall:.0%} "
            f"arg={r.arg_accuracy:.0%} claim={r.verified_claim_rate:.0%} | "
            f"steps={r.steps_used}/{r.max_steps} | ¥{r.estimated_cost_cny:.6f}"
        )

    if args.write_report:
        report_md = render_agent_eval_markdown(summary)
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        args.report_path.write_text(report_md, encoding="utf-8")
        print(f"\nReport written to: {args.report_path}")

    return 0 if summary.hard_stop_rate == 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
