"""Three-container Docker Compose HTTP smoke verification (infra / live / outage).

Usage:
    # Zero LLM API cost: verify /health, Qdrant points_count=38, and mock-erp auth boundary
    python scripts/smoke_compose.py --mode infra

    # Live 3-case E2E (~¥0.04 DeepSeek cost): QA + RFQ + Agent(mock-erp)
    python scripts/smoke_compose.py --mode live

    # Live outage check (~¥0.003): run while mock-erp is stopped (`docker compose stop mock-erp`)
    python scripts/smoke_compose.py --mode outage
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import httpx

PROJECT_DIR = Path(__file__).resolve().parents[1]


def _agent_base_url() -> str:
    port = os.environ.get("AGENT_HOST_PORT", "18000").strip() or "18000"
    return f"http://127.0.0.1:{port}"


def _erp_base_url() -> str:
    port = os.environ.get("ERP_HOST_PORT", "18081").strip() or "18081"
    return f"http://127.0.0.1:{port}"


def _qdrant_base_url() -> str:
    port = os.environ.get("QDRANT_HOST_PORT", "16333").strip() or "16333"
    return f"http://127.0.0.1:{port}"


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_infra_checks(client: httpx.Client) -> None:
    print("=== [INFRA] 3-Container Health, Qdrant Index & Mock-ERP Auth ===")

    r_agent = client.get(f"{_agent_base_url()}/health")
    _assert(r_agent.status_code == 200, f"Agent /health failed: {r_agent.status_code}")
    agent_health = r_agent.json()
    _assert(agent_health["status"] == "ok", f"Unexpected agent health: {agent_health}")
    _assert(agent_health["indexed_chunks"] == 38, f"Expected 38 chunks: {agent_health}")
    print(f"  [PASS] Agent /health    : {agent_health}")

    r_erp = client.get(f"{_erp_base_url()}/health")
    _assert(r_erp.status_code == 200, f"Mock-ERP /health failed: {r_erp.status_code}")
    print(f"  [PASS] Mock-ERP /health : {r_erp.json()}")

    r_qdrant = client.get(f"{_qdrant_base_url()}/collections/procurement_chunks")
    _assert(r_qdrant.status_code == 200, f"Qdrant collection check failed: {r_qdrant.status_code}")
    points = r_qdrant.json()["result"]["points_count"]
    _assert(points == 38, f"Expected 38 Qdrant points, got {points}")
    print(f"  [PASS] Qdrant collection: procurement_chunks points_count={points}")

    # Auth boundary check on mock-erp: missing API key must return 401
    r_unauth = client.get(f"{_erp_base_url()}/api/v1/suppliers/SUP-001")
    _assert(r_unauth.status_code == 401, f"Expected 401 without key, got {r_unauth.status_code}")
    print("  [PASS] Mock-ERP auth    : missing X-Internal-Api-Key rejected with HTTP 401")

    erp_key = (os.environ.get("ERP_INTERNAL_API_KEY") or "").strip()
    if erp_key:
        r_auth = client.get(
            f"{_erp_base_url()}/api/v1/suppliers/SUP-001",
            headers={"X-Internal-Api-Key": erp_key, "X-Trace-Id": "compose-infra-01"},
        )
        _assert(r_auth.status_code == 200, f"Authenticated mock-erp failed: {r_auth.status_code}")
        _assert(r_auth.headers.get("X-Trace-Id") == "compose-infra-01", "Trace ID not echoed")
        print(
            f"  [PASS] Mock-ERP query   : SUP-001={r_auth.json()['status']} "
            "(X-Trace-Id echoed, secret redacted)"
        )


def run_live_checks(client: httpx.Client) -> None:
    print("\n=== [LIVE] 3-Case Cross-Container E2E (QA / RFQ / Agent -> Mock-ERP) ===")

    # 1. QA over standalone Qdrant container
    qa_resp = client.post(
        f"{_agent_base_url()}/api/v1/qa",
        json={"question": "供应商要求预付款45%才能锁货，业务部门口头同意行不行？"},
    )
    _assert(qa_resp.status_code == 200, f"QA HTTP {qa_resp.status_code}: {qa_resp.text}")
    qa_data: dict[str, Any] = qa_resp.json()
    _assert(qa_data["refused"] is False, f"QA unexpectedly refused: {qa_data}")
    _assert(len(qa_data["citations"]) >= 1, f"QA missing citations: {qa_data}")
    cites = [f"{c['doc_id']}#{c['clause_id']}" for c in qa_data["citations"]]
    print(
        f"  [PASS] CASE-1 QA        : trace={qa_data['trace_id']} | cites={cites} "
        f"| {qa_data['latency_ms']:.1f}ms"
    )

    # 2. RFQ compliance review (using full sample RFQ document)
    rfq_text = (PROJECT_DIR / "data" / "corpus" / "07-sample-it-rfq-comparison.md").read_text(
        encoding="utf-8"
    )
    rfq_resp = client.post(f"{_agent_base_url()}/api/v1/rfq/review", json={"rfq_text": rfq_text})
    _assert(rfq_resp.status_code == 200, f"RFQ HTTP {rfq_resp.status_code}: {rfq_resp.text}")
    rfq_data = rfq_resp.json()
    _assert(rfq_data["overall_decision"] == "reject", f"RFQ should reject: {rfq_data}")
    high_count = sum(1 for f in rfq_data["rule_findings"] if f["severity"] == "high")
    _assert(high_count >= 3, f"Expected >=3 high rule findings, got {high_count}")
    print(
        f"  [PASS] CASE-2 RFQ       : trace={rfq_data['trace_id']} | "
        f"decision={rfq_data['overall_decision']} | high_rules={high_count} | "
        f"risks={len(rfq_data['risks'])} | ¥{rfq_data.get('estimated_cost_cny', 0.0):.6f}"
    )

    # 3. Agent cross-container tool calls -> Spring Boot mock-erp:8081 + Qdrant:6333
    ag_resp = client.post(
        f"{_agent_base_url()}/api/v1/agent/query",
        json={
            "question": "研发中心计划向 SUP-001 采购 40 万元研发服务器，请核查供应商状态、部门预算和审批级别。"
        },
    )
    _assert(ag_resp.status_code == 200, f"Agent HTTP {ag_resp.status_code}: {ag_resp.text}")
    ag_data = ag_resp.json()
    _assert(ag_data["status"] == "completed", f"Agent expected completed: {ag_data}")
    tools = sorted({t["tool_name"] for t in ag_data["tool_trace"] if t.get("tool_name")})
    _assert(
        tools == ["check_department_budget", "determine_approval_level", "get_supplier_status"],
        f"Unexpected tools called: {tools}",
    )
    print(
        f"  [PASS] CASE-3 Agent     : trace={ag_data['trace_id']} | status={ag_data['status']} | "
        f"tools={tools} | claims={len(ag_data['claims'])} | "
        f"¥{ag_data.get('estimated_cost_cny', 0.0):.6f}"
    )


def run_outage_check(client: httpx.Client) -> None:
    print("\n=== [OUTAGE] Cross-Container Mock-ERP Outage Degradation Check ===")
    deg_resp = client.post(
        f"{_agent_base_url()}/api/v1/agent/query",
        json={"question": "查询研发中心 2026 年剩余预算是否足够覆盖 10 万元采购。"},
    )
    _assert(deg_resp.status_code == 200, f"Outage HTTP {deg_resp.status_code}: {deg_resp.text}")
    deg_data = deg_resp.json()
    _assert(deg_data["status"] == "degraded_human", f"Expected degraded_human: {deg_data}")
    _assert(deg_data["degraded_to_human"] is True, f"Expected degraded_to_human=True: {deg_data}")
    _assert(
        deg_data["termination_code"] in ("LEDGER_UNAVAILABLE", "LEDGER_TIMEOUT"),
        f"Unexpected termination_code: {deg_data['termination_code']}",
    )
    erp_key = (os.environ.get("ERP_INTERNAL_API_KEY") or "").strip()
    if erp_key:
        _assert(erp_key not in deg_data["answer"], "Secret leaked into answer!")
    print(
        f"  [PASS] CASE-4 Outage    : trace={deg_data['trace_id']} | "
        f"status={deg_data['status']} | code={deg_data['termination_code']} | "
        f"¥{deg_data.get('estimated_cost_cny', 0.0):.6f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Smoke-test the 3-container Procurement Agent stack."
    )
    parser.add_argument("--mode", choices=("infra", "live", "outage"), default="infra")
    args = parser.parse_args()

    with httpx.Client(timeout=60.0, trust_env=False) as client:
        if args.mode == "infra":
            run_infra_checks(client)
        elif args.mode == "live":
            run_infra_checks(client)
            run_live_checks(client)
        else:
            run_outage_check(client)

    print(f"\nALL CHECKS PASSED ({args.mode} mode).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
