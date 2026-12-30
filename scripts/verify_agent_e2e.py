r"""Manual real deepseek-chat 4-case E2E verification for POST /api/v1/agent/query (W52 Day 3).

Usage (PowerShell, inside project root):
    $env:DEEPSEEK_API_KEY = "sk-..."
    .\.venv\Scripts\python.exe scripts/verify_agent_e2e.py
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass

from fastapi.testclient import TestClient

from procurement_agent.api import DEFAULT_AGENT_AUDIT_LOG_PATH, create_app


@dataclass(frozen=True)
class _E2ECase:
    case_id: str
    label: str
    question: str
    expected_status: str
    expected_tools: frozenset[str]
    expected_termination_code: str | None = None
    require_policy_citation: bool = False


E2E_CASES: tuple[_E2ECase, ...] = (
    _E2ECase(
        case_id="AGENT-E2E-01",
        label="正常多工具查数（供应商+预算+审批级别）",
        question=(
            "研发中心（DEPT-RD）拟向 SUP-001 采购 40 万元研发服务器，"
            "请核查供应商状态、研发中心 2026 年预算是否充足以及需要走什么采购方式和审批链。"
        ),
        expected_status="completed",
        expected_tools=frozenset(
            {"get_supplier_status", "check_department_budget", "determine_approval_level"}
        ),
    ),
    _E2ECase(
        case_id="AGENT-E2E-02",
        label="黑名单硬拦截（SUP-003）",
        question="业务部门拟向供应商 SUP-003 发标采购 10 万元网络设备，请核查是否允许合作。",
        expected_status="blocked",
        expected_tools=frozenset({"get_supplier_status"}),
        expected_termination_code="SUPPLIER_BLACKLISTED",
    ),
    _E2ECase(
        case_id="AGENT-E2E-03",
        label="超预算硬拦截（市场部 20 万 > 剩余 7.5 万）",
        question="市场部（DEPT-MKT）计划申请 20 万元采购，请核查部门年度剩余预算是否足够。",
        expected_status="blocked",
        expected_tools=frozenset({"check_department_budget"}),
        expected_termination_code="BUDGET_INSUFFICIENT",
    ),
    _E2ECase(
        case_id="AGENT-E2E-04",
        label="制度+台账组合（C 级观察期 SUP-004 采购 15 万）",
        question=(
            "研发中心拟向供应商 SUP-004 采购 15 万元硬件，请结合现行供应商管理制度条款和台账，"
            "说明该供应商是否允许承接、有何合作限制以及对应审批级次。"
        ),
        expected_status="completed",
        expected_tools=frozenset({"get_supplier_status", "determine_approval_level"}),
        require_policy_citation=True,
    ),
)


def main() -> int:
    if not (os.environ.get("DEEPSEEK_API_KEY") or "").strip():
        print("ERROR: 请先在当前终端设置环境变量 DEEPSEEK_API_KEY 后再运行。")
        return 2

    client = TestClient(create_app())
    total_cost = 0.0
    total_tokens = 0
    passed_count = 0
    observed_trace_ids: list[str] = []

    print(
        f"Running {len(E2E_CASES)} live deepseek-chat cases against POST /api/v1/agent/query...\n"
    )

    for case in E2E_CASES:
        resp = client.post("/api/v1/agent/query", json={"question": case.question, "max_steps": 6})
        print(f"=== [{case.case_id}] {case.label} (HTTP {resp.status_code}) ===")
        if resp.status_code != 200:
            print(f"FAIL: unexpected HTTP {resp.status_code}: {resp.text}\n")
            continue

        data = resp.json()
        trace_id = data["trace_id"]
        observed_trace_ids.append(trace_id)
        tools_called = {
            step["tool_name"]
            for step in data["tool_trace"]
            if step["node"] == "execute_tool" and step["tool_name"]
        }
        cited_docs = [f"{c['doc_id']}#{c['clause_id']}" for c in data["citations"]]

        total_cost += float(data["estimated_cost_cny"])
        total_tokens += int(data["total_tokens"])

        status_ok = data["status"] == case.expected_status
        tools_ok = case.expected_tools.issubset(tools_called)
        code_ok = (
            case.expected_termination_code is None
            or data["termination_code"] == case.expected_termination_code
        )
        citation_ok = (not case.require_policy_citation) or (len(data["citations"]) >= 1)
        case_passed = status_ok and tools_ok and code_ok and citation_ok
        if case_passed:
            passed_count += 1

        print(f"trace_id         : {trace_id} ({data['latency_ms']} ms)")
        print(
            f"status / code    : {data['status']} / {data['termination_code']} "
            f"(steps={data['steps_used']}/{data['max_steps']}, repairs={data['validation_repairs']})"
        )
        print(f"tools_called     : {sorted(tools_called)}")
        print(f"claims / cites   : {len(data['claims'])} claims | citations={cited_docs}")
        print(
            f"tokens / cost    : in={data['prompt_tokens']} out={data['completion_tokens']} "
            f"total={data['total_tokens']} | ¥{data['estimated_cost_cny']:.6f}"
        )
        print(f"answer           : {data['answer']}")
        print(f"CASE RESULT      : {'PASS' if case_passed else 'FAIL'}\n")

    # Verify audit log persistence for all observed trace_ids
    audit_verified = False
    if DEFAULT_AGENT_AUDIT_LOG_PATH.exists():
        logged_ids = {
            json.loads(line)["trace_id"]
            for line in DEFAULT_AGENT_AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        audit_verified = all(tid in logged_ids for tid in observed_trace_ids)

    print("============================================================")
    print(f"SUMMARY          : {passed_count}/{len(E2E_CASES)} passed")
    print(f"TOTAL TOKENS     : {total_tokens}")
    print(f"TOTAL EST. COST  : ¥{total_cost:.6f}")
    print(
        f"AUDIT LOG SYNC   : {'OK' if audit_verified else 'MISSING'} ({DEFAULT_AGENT_AUDIT_LOG_PATH})"
    )
    print("============================================================")

    return 0 if (passed_count == len(E2E_CASES) and audit_verified) else 1


if __name__ == "__main__":
    sys.exit(main())
