r"""Manual 3-case real deepseek-chat E2E verification against POST /api/v1/qa.

Usage (PowerShell, inside project root):
    $env:DEEPSEEK_API_KEY = "sk-..."
    .\.venv\Scripts\python.exe scripts/verify_e2e_qa.py
"""

from __future__ import annotations

import os
import sys

from fastapi.testclient import TestClient

from procurement_agent.api import create_app

E2E_CASES = [
    {
        "name": "1. 现行制度事实题（屏蔽 2024 旧版 30 万）",
        "question": "单笔 40 万元的采购需要公开招标吗？",
        "expect_refused": False,
        "forbidden_doc_ids": {"POL-PROC-2024"},
    },
    {
        "name": "2. 跨条款合规题（超比例预付款）",
        "question": "供应商提出预付款 45% 才能锁货，业务部门口头同意行不行？",
        "expect_refused": False,
        "forbidden_doc_ids": {"POL-PROC-2024"},
    },
    {
        "name": "3. 超纲拒答题（非采购制度领域）",
        "question": "公司员工年假有几天？出差住宿报销标准是多少？",
        "expect_refused": True,
        "forbidden_doc_ids": set(),
    },
]


def main() -> int:
    if not (os.environ.get("DEEPSEEK_API_KEY") or "").strip():
        print("ERROR: 请先在当前终端设置环境变量 DEEPSEEK_API_KEY 后再运行。")
        return 2

    client = TestClient(create_app())
    health = client.get("/health")
    print(f"[GET /health] status={health.status_code} body={health.json()}\n")
    if health.status_code != 200:
        return 1

    all_passed = True
    for case in E2E_CASES:
        resp = client.post("/api/v1/qa", json={"question": case["question"], "top_k": 5})
        print(f"=== {case['name']} ===")
        print(f"HTTP {resp.status_code}")
        if resp.status_code != 200:
            print(f"FAIL: {resp.text}\n")
            all_passed = False
            continue

        data = resp.json()
        cited_ids = [f"{c['doc_id']}#{c['clause_id']}" for c in data["citations"]]
        print(f"  trace_id  : {data['trace_id']} ({data['latency_ms']} ms)")
        print(f"  refused   : {data['refused']} (reason={data['refusal_reason']})")
        print(f"  citations : {cited_ids}")
        print(f"  answer    : {data['answer']}\n")

        if data["refused"] != case["expect_refused"]:
            print(f"  [ASSERT FAIL] expected refused={case['expect_refused']}\n")
            all_passed = False
        cited_doc_ids = {c["doc_id"] for c in data["citations"]}
        if cited_doc_ids & case["forbidden_doc_ids"]:
            print(f"  [ASSERT FAIL] forbidden doc cited: {cited_doc_ids}\n")
            all_passed = False

    print("E2E RESULT:", "ALL 3 CASES PASSED" if all_passed else "FAILED")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
