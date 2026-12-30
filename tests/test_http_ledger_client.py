"""Offline unit tests for HttpLedgerClient using httpx.MockTransport (W53 Day 2)."""

from __future__ import annotations

import json
from urllib.parse import unquote

import httpx
import pytest

from procurement_agent.agent_graph import AgentRunRequest, ProcurementAgentGraph
from procurement_agent.http_ledger_client import (
    API_KEY_HEADER,
    FAULT_MODE_HEADER,
    TRACE_ID_HEADER,
    HttpLedgerClient,
    build_ledger_client,
)
from procurement_agent.ledger_client import (
    JsonLedgerClient,
    LedgerClient,
    LedgerTimeoutError,
    LedgerUnavailableError,
)
from procurement_agent.tools import ProcurementToolkit
from procurement_agent.vector_store import RetrievedChunk

SAMPLE_SUPPLIER = {
    "supplier_code": "SUP-001",
    "name": "华云数科有限公司",
    "grade": "A",
    "status": "active",
    "registered_capital_wan": 5000.0,
    "years_operating": 8,
    "blacklist_until": None,
    "blacklist_reason": None,
    "single_order_limit_wan": None,
    "categories": ["IT硬件", "研发服务器"],
}

SAMPLE_BUDGET = {
    "dept_code": "DEPT-RD",
    "dept_name": "研发中心",
    "fiscal_year": 2026,
    "annual_budget_wan": 300.0,
    "spent_wan": 235.0,
    "remaining_wan": 65.0,
}


def test_http_ledger_client_satisfies_protocol_and_propagates_headers_and_unicode() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        decoded_path = unquote(request.url.path)
        if decoded_path == "/api/v1/suppliers/华云数科有限公司":
            return httpx.Response(200, json=SAMPLE_SUPPLIER)
        if (
            decoded_path == "/api/v1/budgets/研发中心"
            and request.url.params.get("fiscal_year") == "2026"
        ):
            return httpx.Response(200, json=SAMPLE_BUDGET)
        return httpx.Response(404, json={"error_code": "NOT_FOUND"})

    with HttpLedgerClient(
        base_url="http://mock-erp.local:8081",
        api_key="super-secret-erp-key",
        transport=httpx.MockTransport(handler),
    ) as client:
        assert isinstance(client, LedgerClient)

        sup = client.get_supplier(" 华云数科有限公司 ", trace_id="ag-trace-101")
        assert sup is not None
        assert sup.supplier_code == "SUP-001"
        assert sup.grade == "A"

        budget = client.get_department_budget("研发中心", fiscal_year=2026, trace_id="ag-trace-102")
        assert budget is not None
        assert budget.dept_code == "DEPT-RD"
        assert budget.remaining_wan == 65.0

        # 404 maps cleanly to None; blank query skips HTTP call completely
        assert client.get_supplier("SUP-999", trace_id="ag-trace-103") is None
        assert client.get_supplier("   ") is None
        assert client.get_department_budget("   ") is None

    assert len(captured) == 3
    assert captured[0].headers[API_KEY_HEADER] == "super-secret-erp-key"
    assert captured[0].headers[TRACE_ID_HEADER] == "ag-trace-101"
    assert captured[1].headers[TRACE_ID_HEADER] == "ag-trace-102"
    assert captured[1].url.params["fiscal_year"] == "2026"


def test_http_ledger_client_encodes_path_traversal_safely() -> None:
    seen_raw_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_raw_paths.append(request.url.raw_path.decode("ascii"))
        return httpx.Response(404, json={"error_code": "SUPPLIER_NOT_FOUND"})

    with HttpLedgerClient(
        base_url="http://mock-erp.local:8081",
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    ) as client:
        assert client.get_supplier("../health") is None

    assert seen_raw_paths == ["/api/v1/suppliers/..%2Fhealth"]


@pytest.mark.parametrize(
    ("status_code", "expected_exc", "expected_error_code"),
    [
        (401, LedgerUnavailableError, "LEDGER_UNAVAILABLE"),
        (403, LedgerUnavailableError, "LEDGER_UNAVAILABLE"),
        (503, LedgerUnavailableError, "LEDGER_UNAVAILABLE"),
        (500, LedgerUnavailableError, "LEDGER_UNAVAILABLE"),
        (504, LedgerTimeoutError, "LEDGER_TIMEOUT"),
    ],
)
def test_http_ledger_client_maps_error_statuses_and_never_leaks_secret(
    status_code: int,
    expected_exc: type[Exception],
    expected_error_code: str,
) -> None:
    secret_key = "sk-erp-internal-secret-999999"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error_code": "ERR"})

    with HttpLedgerClient(
        base_url="http://mock-erp.local:8081",
        api_key=secret_key,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(expected_exc) as exc_info:
            client.get_supplier("SUP-001", trace_id="ag-err-1")
        assert getattr(exc_info.value, "error_code", None) == expected_error_code
        assert secret_key not in str(exc_info.value)


def test_http_ledger_client_retry_503_200(monkeypatch: pytest.MonkeyPatch) -> None:
    secret_key = "sk-erp-internal-secret-999999"
    response_list: list[httpx.Response] = []
    sleep_calls: list[float] = []
    monkeypatch.setattr(
        "procurement_agent.http_ledger_client.time.sleep",
        lambda seconds: sleep_calls.append(seconds),
    )

    def handler_503(request: httpx.Request) -> httpx.Response:
        resp = httpx.Response(503, json={"error_code": "ERR"})
        response_list.append(resp)
        return resp

    def handler_200(request: httpx.Request) -> httpx.Response:
        resp = httpx.Response(200, json=SAMPLE_SUPPLIER)
        response_list.append(resp)
        return resp

    handlers = iter([handler_503, handler_200])

    def dispatch(request: httpx.Request) -> httpx.Response:
        return next(handlers)(request)

    with HttpLedgerClient(
        base_url="http://mock-erp.local:8081",
        api_key=secret_key,
        transport=httpx.MockTransport(dispatch),
        max_retries=1,
    ) as client:
        sup = client.get_supplier("SUP-001", trace_id="ag-trace-101")
        assert sup is not None
        assert len(response_list) == 2
        assert response_list[0].status_code == 503
        assert response_list[1].status_code == 200
        assert sleep_calls == [0.5]


def test_http_ledger_client_retry_backoff_for_503_and_timeout_no_trailing_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_calls: list[float] = []
    monkeypatch.setattr(
        "procurement_agent.http_ledger_client.time.sleep",
        lambda seconds: sleep_calls.append(seconds),
    )

    # 503 exhausted after max_retries=2 -> 3 attempts, 2 non-zero backoffs [0.5, 1.0], no trailing sleep
    attempts_503 = 0

    def always_503(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_503
        attempts_503 += 1
        return httpx.Response(503, json={"error_code": "ERP_UNAVAILABLE"})

    with (
        HttpLedgerClient(
            base_url="http://mock-erp.local:8081",
            api_key="test-key",
            transport=httpx.MockTransport(always_503),
            max_retries=2,
        ) as client,
        pytest.raises(LedgerUnavailableError),
    ):
        client.get_supplier("SUP-001")

    assert attempts_503 == 3
    assert sleep_calls == [0.5, 1.0]

    # Timeout exhausted after max_retries=2 -> 3 attempts, 2 non-zero backoffs [0.5, 1.0], no trailing sleep
    sleep_calls.clear()
    attempts_timeout = 0

    def always_timeout(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_timeout
        attempts_timeout += 1
        raise httpx.ReadTimeout("simulated timeout", request=request)

    with (
        HttpLedgerClient(
            base_url="http://mock-erp.local:8081",
            api_key="test-key",
            transport=httpx.MockTransport(always_timeout),
            max_retries=2,
        ) as client,
        pytest.raises(LedgerTimeoutError),
    ):
        client.get_department_budget("DEPT-RD")

    assert attempts_timeout == 3
    assert sleep_calls == [0.5, 1.0]

    # Timeout once then 200 -> 2 attempts, 1 non-zero backoff [0.5]
    sleep_calls.clear()
    attempts_recover = 0

    def timeout_then_200(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_recover
        attempts_recover += 1
        if attempts_recover == 1:
            raise httpx.ReadTimeout("transient timeout", request=request)
        return httpx.Response(200, json=SAMPLE_SUPPLIER)

    with HttpLedgerClient(
        base_url="http://mock-erp.local:8081",
        api_key="test-key",
        transport=httpx.MockTransport(timeout_then_200),
        max_retries=2,
    ) as client:
        sup = client.get_supplier("SUP-001")
        assert sup is not None
        assert sup.supplier_code == "SUP-001"

    assert attempts_recover == 2
    assert sleep_calls == [0.5]


def test_http_ledger_client_not_retry_404() -> None:
    secret_key = "sk-erp-internal-secret-999999"
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(404, json={"error_code": "SUPPLIER_NOT_FOUND"})

    with HttpLedgerClient(
        base_url="http://mock-erp.local:8081",
        api_key=secret_key,
        transport=httpx.MockTransport(handler),
        max_retries=2,
    ) as client:
        sup = client.get_supplier("SUP-001", trace_id="ag-trace-101")
        assert sup is None
        assert len(requests) == 1


def test_http_ledger_client_not_retry_401() -> None:
    secret_key = "sk-erp-internal-secret-999999"
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(401, json={"error_code": "SUPPLIER_NOT_AUTH"})

    with HttpLedgerClient(
        base_url="http://mock-erp.local:8081",
        api_key=secret_key,
        transport=httpx.MockTransport(handler),
        max_retries=2,
    ) as client:
        with pytest.raises(LedgerUnavailableError):
            client.get_supplier("SUP-001", trace_id="ag-trace-101")
        assert len(requests) == 1


def test_http_ledger_client_maps_timeout_transport_and_bad_payload_errors() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated read timeout", request=request)

    with HttpLedgerClient(
        base_url="http://mock-erp.local:8081",
        api_key="test-key",
        transport=httpx.MockTransport(timeout_handler),
    ) as client:
        with pytest.raises(LedgerTimeoutError) as timeout_exc:
            client.get_department_budget("DEPT-RD")
        assert timeout_exc.value.error_code == "LEDGER_TIMEOUT"

    def conn_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with (
        HttpLedgerClient(
            base_url="http://mock-erp.local:8081",
            api_key="test-key",
            transport=httpx.MockTransport(conn_err_handler),
        ) as client,
        pytest.raises(LedgerUnavailableError),
    ):
        client.get_supplier("SUP-001")

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{broken-json")

    with (
        HttpLedgerClient(
            base_url="http://mock-erp.local:8081",
            api_key="test-key",
            transport=httpx.MockTransport(bad_json_handler),
        ) as client,
        pytest.raises(LedgerUnavailableError),
    ):
        client.get_supplier("SUP-001")

    def bad_schema_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"supplier_code": "SUP-001", "status": "unknown"})

    with (
        HttpLedgerClient(
            base_url="http://mock-erp.local:8081",
            api_key="test-key",
            transport=httpx.MockTransport(bad_schema_handler),
        ) as client,
        pytest.raises(LedgerUnavailableError),
    ):
        client.get_supplier("SUP-001")


def test_build_ledger_client_switches_json_and_http_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LEDGER_BACKEND", raising=False)
    default_client = build_ledger_client()
    assert isinstance(default_client, JsonLedgerClient)

    monkeypatch.setenv("LEDGER_BACKEND", "http")
    monkeypatch.setenv("ERP_BASE_URL", "http://127.0.0.1:8081")
    monkeypatch.setenv("ERP_INTERNAL_API_KEY", "test-internal-key")
    monkeypatch.setenv("ERP_CONNECT_TIMEOUT", "0.5")
    monkeypatch.setenv("ERP_READ_TIMEOUT", "1.5")

    http_client = build_ledger_client()
    assert isinstance(http_client, HttpLedgerClient)
    assert isinstance(http_client, LedgerClient)
    http_client.close()

    monkeypatch.setenv("LEDGER_BACKEND", "mysql")
    with pytest.raises(ValueError, match="Unsupported LEDGER_BACKEND"):
        build_ledger_client()

    monkeypatch.setenv("LEDGER_BACKEND", "http")
    monkeypatch.delenv("ERP_INTERNAL_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ERP_INTERNAL_API_KEY"):
        build_ledger_client()


def test_build_ledger_client_invalid_max_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LEDGER_BACKEND", "http")
    monkeypatch.setenv("ERP_BASE_URL", "http://127.0.0.1:8081")
    monkeypatch.setenv("ERP_INTERNAL_API_KEY", "test-internal-key")
    monkeypatch.setenv("ERP_CONNECT_TIMEOUT", "0.5")
    monkeypatch.setenv("ERP_READ_TIMEOUT", "1.5")

    with pytest.raises(ValueError, match="max_retries"):
        build_ledger_client(max_retries=-1)
    with pytest.raises(ValueError, match="max_retries"):
        build_ledger_client(max_retries=3)
    with pytest.raises(ValueError, match="max_retries"):
        build_ledger_client(max_retries=True)
    with pytest.raises(ValueError, match="max_retries"):
        build_ledger_client(max_retries=False)
    with pytest.raises(ValueError, match="max_retries"):
        build_ledger_client(max_retries=1.5)  # type: ignore[arg-type]


class _EmptyRetriever:
    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        status_filter: str | None = "active",
    ) -> list[RetrievedChunk]:
        _ = (query, top_k, status_filter)
        return []


class _OneShotBudgetLLM:
    def __init__(self) -> None:
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "mock-planner"

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        _ = (system_prompt, user_prompt)
        self.calls += 1
        return json.dumps(
            {
                "thought": "查询研发中心 2026 年预算",
                "action": "call_tool",
                "tool_name": "check_department_budget",
                "tool_args": {"department_query": "DEPT-RD", "requested_amount_wan": 10.0},
            },
            ensure_ascii=False,
        )


def test_agent_graph_zero_change_degrades_to_human_on_http_503_and_timeout() -> None:
    seen_fault_headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        fault = request.headers.get(FAULT_MODE_HEADER)
        seen_fault_headers.append(fault)
        if fault == "503":
            return httpx.Response(503, json={"error_code": "ERP_UNAVAILABLE"})
        raise httpx.ReadTimeout("simulated erp timeout", request=request)

    for fault_mode, expected_code in (("503", "LEDGER_UNAVAILABLE"), ("timeout", "LEDGER_TIMEOUT")):
        with HttpLedgerClient(
            base_url="http://mock-erp.local:8081",
            api_key="test-key",
            fault_mode=fault_mode,
            transport=httpx.MockTransport(handler),
        ) as http_client:
            llm = _OneShotBudgetLLM()
            agent = ProcurementAgentGraph(
                retriever=_EmptyRetriever(),
                toolkit=ProcurementToolkit(http_client),
                llm_client=llm,
            )
            result = agent.run(AgentRunRequest(question="研发中心 10 万预算够不够？"))

        assert result.status == "degraded_human"
        assert result.degraded_to_human is True
        assert result.termination_code == expected_code
        assert llm.calls == 1

    assert seen_fault_headers == ["503", "timeout"]
