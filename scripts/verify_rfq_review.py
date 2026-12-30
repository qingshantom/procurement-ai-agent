r"""Manual real deepseek-chat verification for POST /api/v1/rfq/review (W51 Day 4).

Usage (PowerShell, inside project root):
    $env:DEEPSEEK_API_KEY = "sk-..."
    .\.venv\Scripts\python.exe scripts/verify_rfq_review.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from procurement_agent.api import DEFAULT_CORPUS_DIR, create_app

SAMPLE_RFQ_PATH: Path = DEFAULT_CORPUS_DIR / "07-sample-it-rfq-comparison.md"


def main() -> int:
    if not (os.environ.get("DEEPSEEK_API_KEY") or "").strip():
        print("ERROR: 请先在当前终端设置环境变量 DEEPSEEK_API_KEY 后再运行。")
        return 2

    rfq_text = SAMPLE_RFQ_PATH.read_text(encoding="utf-8")
    client = TestClient(create_app())

    resp = client.post("/api/v1/rfq/review", json={"rfq_text": rfq_text})
    print(f"[POST /api/v1/rfq/review] HTTP {resp.status_code}")
    if resp.status_code != 200:
        print(resp.text)
        return 1

    data = resp.json()
    print(f"trace_id         : {data['trace_id']} ({data['latency_ms']} ms)")
    print(f"workflow_steps   : {data['workflow_steps']}")
    print(f"overall_decision : {data['overall_decision']}")
    print(
        f"tokens / cost    : in={data['prompt_tokens']} out={data['completion_tokens']} "
        f"total={data['total_tokens']} | ¥{data['estimated_cost_cny']:.6f}"
    )
    print(f"parsed_rfq       : id={data['parsed_rfq']['rfq_id']}, "
          f"budget={data['parsed_rfq']['budget_wan']}万, "
          f"method={data['parsed_rfq']['declared_method']}, "
          f"quotes={len(data['parsed_rfq']['quotes'])}")
    print(f"rule_findings    : {[f['rule_code'] for f in data['rule_findings']]}")
    print(f"summary          : {data['summary']}\n")

    print(f"=== Grounded Compliance Risks ({len(data['risks'])}) ===")
    for idx, risk in enumerate(data["risks"], start=1):
        cites = [f"{c['doc_id']}#{c['clause_id']}" for c in risk["citations"]]
        print(f"{idx}. [{risk['severity'].upper()}] {risk['risk_code']} — {risk['title']}")
        print(f"   detail         : {risk['detail']}")
        print(f"   recommendation : {risk['recommendation']}")
        print(f"   citations      : {cites}")

    expected_rules = {
        "PROCUREMENT_METHOD_VIOLATION",
        "APPROVAL_BYPASS",
        "OVER_BUDGET",
        "PREPAYMENT_NO_GUARANTEE",
        "UNVERIFIED_BLACKLIST",
    }
    found_rules = {f["rule_code"] for f in data["rule_findings"]}
    cited_docs = {c["doc_id"] for r in data["risks"] for c in r["citations"]}

    passed = (
        data["overall_decision"] == "reject"
        and expected_rules.issubset(found_rules)
        and len(data["risks"]) >= 4
        and "POL-PROC-2024" not in cited_docs
        and "SAMPLE-RFQ-018" not in cited_docs
    )
    print("\nRFQ REVIEW E2E RESULT:", "PASSED" if passed else "FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
