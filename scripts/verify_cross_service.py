r"""Live cross-service verification: Python HttpLedgerClient + Agent -> Spring Boot mock-erp.

Zero LLM API cost (uses deterministic scripted planner) while exercising real TCP/HTTP
calls, X-Trace-Id propagation, X-Internal-Api-Key auth, and controlled 503/timeout faults
against a live local Spring Boot 3 mock-erp instance.

Usage (PowerShell, inside project root):
    $env:ERP_INTERNAL_API_KEY = "dev-local-erp-key"
    .\.venv\Scripts\python.exe scripts/verify_cross_service.py
"""

from __future__ import annotations

import json
import os
import sys

import httpx

from procurement_agent.agent_graph import AgentRunRequest, ProcurementAgentGraph
from procurement_agent.http_ledger_client import DEFAULT_ERP_BASE_URL, HttpLedgerClient
from procurement_agent.ledger_client import LedgerUnavailableError
from procurement_agent.tools import ProcurementToolkit
from procurement_agent.vector_store import RetrievedChunk


class _NoopRetriever:
    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        status_filter: str | None = "active",
    ) -> list[RetrievedChunk]:
        _ = (query, top_k, status_filter)
        return []


class _ScriptedPlanner:
    def __init__(self, steps: list[dict[str, object]]) -> None:
        self._steps = list(steps)
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "cross-service-scripted-planner"

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        _ = (system_prompt, user_prompt)
        self.calls += 1
        return json.dumps(self._steps.pop(0), ensure_ascii=False)


def main() -> int:
    base_url = (os.environ.get("ERP_BASE_URL") or DEFAULT_ERP_BASE_URL).strip().rstrip("/")
    api_key = (os.environ.get("ERP_INTERNAL_API_KEY") or "").strip()
    if not api_key:
        print("ERROR: 请先设置环境变量 ERP_INTERNAL_API_KEY（需与 mock-erp 一致）。")
        return 2

    # 1. Verify /health without API key
    with httpx.Client(base_url=base_url, timeout=2.0, trust_env=False) as raw_client:
        health = raw_client.get("/health")
    assert health.status_code == 200, f"/health returned {health.status_code}"
    health_data = health.json()
    print(
        f"[1/5 PASS] GET /health -> {health_data} (X-Trace-Id={health.headers.get('X-Trace-Id')})"
    )

    # 2. Normal read-only queries (code, Chinese name, 404) + wrong key 401
    with HttpLedgerClient(base_url=base_url, api_key=api_key) as client:
        sup = client.get_supplier("sup-001", trace_id="xs-trace-sup001")
        assert sup is not None and sup.supplier_code == "SUP-001"
        sup_cn = client.get_supplier("蓝鲸硬件科技有限公司", trace_id="xs-trace-sup004-cn")
        assert sup_cn is not None and sup_cn.supplier_code == "SUP-004"
        budget_cn = client.get_department_budget(
            "研发中心", fiscal_year=2026, trace_id="xs-trace-rd"
        )
        assert budget_cn is not None and budget_cn.remaining_wan == 65.0
        assert client.get_supplier("SUP-999", trace_id="xs-trace-404") is None
    print("[2/5 PASS] HttpLedgerClient normal queries (code, Chinese name, 404 -> None)")

    with HttpLedgerClient(base_url=base_url, api_key="wrong-key") as bad_auth_client:
        try:
            bad_auth_client.get_supplier("SUP-001", trace_id="xs-trace-401")
        except LedgerUnavailableError as exc:
            assert "401" in str(exc) and "wrong-key" not in str(exc)
        else:
            raise AssertionError("Expected LedgerUnavailableError on invalid API key")
    print("[3/5 PASS] Invalid X-Internal-Api-Key -> HTTP 401 -> sanitized LedgerUnavailableError")

    # 4. Controlled 503 fault -> Agent degraded_human (zero changes to tools.py / agent_graph.py)
    with HttpLedgerClient(base_url=base_url, api_key=api_key, fault_mode="503") as client_503:
        planner_503 = _ScriptedPlanner(
            [
                {
                    "thought": "查询 SUP-001 状态",
                    "action": "call_tool",
                    "tool_name": "get_supplier_status",
                    "tool_args": {"supplier_query": "SUP-001"},
                }
            ]
        )
        agent_503 = ProcurementAgentGraph(
            retriever=_NoopRetriever(),
            toolkit=ProcurementToolkit(client_503),
            llm_client=planner_503,
        )
        res_503 = agent_503.run(AgentRunRequest(question="核查 SUP-001 状态"))
        assert res_503.status == "degraded_human"
        assert res_503.termination_code == "LEDGER_UNAVAILABLE"
        assert planner_503.calls == 1
    print(
        f"[4/5 PASS] Live mock-erp 503 fault -> Agent {res_503.status} ({res_503.termination_code})"
    )

    # 5. Controlled timeout fault (mock-erp sleeps longer than client read_timeout=0.3s)
    with HttpLedgerClient(
        base_url=base_url,
        api_key=api_key,
        connect_timeout=1.0,
        read_timeout=0.3,
        fault_mode="timeout",
    ) as client_timeout:
        planner_to = _ScriptedPlanner(
            [
                {
                    "thought": "查询研发中心预算",
                    "action": "call_tool",
                    "tool_name": "check_department_budget",
                    "tool_args": {"department_query": "DEPT-RD", "requested_amount_wan": 10.0},
                }
            ]
        )
        agent_to = ProcurementAgentGraph(
            retriever=_NoopRetriever(),
            toolkit=ProcurementToolkit(client_timeout),
            llm_client=planner_to,
        )
        res_to = agent_to.run(AgentRunRequest(question="核查研发中心 10 万预算"))
        assert res_to.status == "degraded_human"
        assert res_to.termination_code == "LEDGER_TIMEOUT"
        assert planner_to.calls == 1
    print(
        f"[5/5 PASS] Live mock-erp timeout -> httpx ReadTimeout -> "
        f"Agent {res_to.status} ({res_to.termination_code})"
    )

    print("\nCROSS-SERVICE VERIFICATION: ALL 5 CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
