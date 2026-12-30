"""HTTP LedgerClient adapter targeting the Spring Boot 3 mock-erp service (W53 Day 2).

Design invariant:
Implements the exact ``LedgerClient`` Protocol defined in ``ledger_client.py``,
propagating ``X-Trace-Id`` and ``X-Internal-Api-Key`` headers and translating HTTP
transport/timeout/status failures into sanitized ``LedgerTimeoutError`` and
``LedgerUnavailableError`` so ``tools.py`` and ``agent_graph.py`` require zero edits.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Self
from urllib.parse import quote

import httpx
from pydantic import ValidationError

from procurement_agent.ledger_client import (
    DepartmentBudgetRecord,
    JsonLedgerClient,
    LedgerClient,
    LedgerTimeoutError,
    LedgerUnavailableError,
    SupplierRecord,
)

DEFAULT_ERP_BASE_URL = "http://127.0.0.1:8081"
DEFAULT_CONNECT_TIMEOUT_S = 1.0
DEFAULT_READ_TIMEOUT_S = 2.5

TRACE_ID_HEADER = "X-Trace-Id"
API_KEY_HEADER = "X-Internal-Api-Key"
FAULT_MODE_HEADER = "X-Fault-Mode"


class HttpLedgerClient:
    """Read-only HTTP ``LedgerClient`` backed by Spring Boot ``services/mock-erp``."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT_S,
        read_timeout: float = DEFAULT_READ_TIMEOUT_S,
        fault_mode: str | None = None,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 0,
    ) -> None:
        resolved_base = (
            (base_url or os.environ.get("ERP_BASE_URL") or DEFAULT_ERP_BASE_URL).strip().rstrip("/")
        )
        if not resolved_base:
            raise ValueError("ERP_BASE_URL must not be empty.")

        resolved_key = (api_key or os.environ.get("ERP_INTERNAL_API_KEY") or "").strip()
        if not resolved_key:
            raise ValueError("ERP_INTERNAL_API_KEY is required when LEDGER_BACKEND=http.")

        if connect_timeout <= 0 or read_timeout <= 0:
            raise ValueError("connect_timeout and read_timeout must be positive numbers.")

        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or not 0 <= max_retries <= 2
        ):
            raise ValueError("max_retries must be an integer between 0 and 2 (inclusive).")

        self._base_url = resolved_base
        self._api_key = resolved_key
        self._max_retries = max_retries
        self._fault_mode = fault_mode.strip() if fault_mode and fault_mode.strip() else None
        self._timeout = httpx.Timeout(
            connect=connect_timeout,
            read=read_timeout,
            write=connect_timeout,
            pool=connect_timeout,
        )
        # trust_env=False prevents local HTTP_PROXY env vars from hijacking internal ERP calls.
        self._client = httpx.Client(
            base_url=self._base_url,
            timeout=self._timeout,
            transport=transport,
            trust_env=False,
        )

    @property
    def base_url(self) -> str:
        return self._base_url

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _build_headers(self, trace_id: str | None) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            API_KEY_HEADER: self._api_key,
        }
        if trace_id and trace_id.strip():
            headers[TRACE_ID_HEADER] = trace_id.strip()
        if self._fault_mode is not None:
            headers[FAULT_MODE_HEADER] = self._fault_mode
        return headers

    def _retry_if_need(
        self,
        fn: Callable[[], httpx.Response],
        *,
        delay: float = 0.5,
        retry_code: Sequence[int] | None = None,
        exceptions: tuple[type[Exception], ...] = (Exception,),
    ) -> httpx.Response:
        if self._max_retries == 0:
            return fn()
        retry_codes = (502, 503, 504) if retry_code is None else tuple(retry_code)
        for i in range(self._max_retries + 1):
            try:
                resp = fn()
                if resp.status_code not in retry_codes or i == self._max_retries:
                    return resp
            except exceptions:
                if i == self._max_retries:
                    raise
            time.sleep(delay * (i + 1))
        raise RuntimeError("Retry loop exited unexpectedly.")  # pragma: no cover

    def _get_json(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any] | None:
        try:
            response = self._retry_if_need(
                lambda: self._client.get(
                    path,
                    params=params,
                    headers=self._build_headers(trace_id),
                ),
                exceptions=(
                    httpx.TimeoutException,
                    httpx.TransportError,
                ),
            )
        except httpx.TimeoutException:
            raise LedgerTimeoutError("Mock ERP HTTP request timed out.") from None
        except httpx.HTTPError as exc:
            raise LedgerUnavailableError(
                f"Mock ERP HTTP transport failed ({exc.__class__.__name__})."
            ) from None

        if response.status_code == 404:
            return None
        if response.status_code == 504:
            raise LedgerTimeoutError("Mock ERP returned HTTP 504 gateway timeout.")
        if response.status_code in (401, 403):
            raise LedgerUnavailableError(
                f"Mock ERP rejected internal authentication (HTTP {response.status_code})."
            )
        if response.status_code != 200:
            raise LedgerUnavailableError(
                f"Mock ERP service unavailable (HTTP {response.status_code})."
            )

        try:
            payload = response.json()
        except ValueError:
            raise LedgerUnavailableError("Mock ERP returned invalid JSON payload.") from None

        if not isinstance(payload, dict):
            raise LedgerUnavailableError("Mock ERP returned unexpected non-object JSON payload.")
        return payload

    def get_supplier(
        self,
        supplier_query: str,
        *,
        trace_id: str | None = None,
    ) -> SupplierRecord | None:
        cleaned = supplier_query.strip()
        if not cleaned:
            return None
        encoded = quote(cleaned, safe="")
        payload = self._get_json(f"/api/v1/suppliers/{encoded}", trace_id=trace_id)
        if payload is None:
            return None
        try:
            return SupplierRecord.model_validate(payload)
        except ValidationError:
            raise LedgerUnavailableError(
                "Mock ERP supplier payload failed schema validation."
            ) from None

    def get_department_budget(
        self,
        department_query: str,
        *,
        fiscal_year: int = 2026,
        trace_id: str | None = None,
    ) -> DepartmentBudgetRecord | None:
        cleaned = department_query.strip()
        if not cleaned:
            return None
        encoded = quote(cleaned, safe="")
        payload = self._get_json(
            f"/api/v1/budgets/{encoded}",
            params={"fiscal_year": fiscal_year},
            trace_id=trace_id,
        )
        if payload is None:
            return None
        try:
            return DepartmentBudgetRecord.model_validate(payload)
        except ValidationError:
            raise LedgerUnavailableError(
                "Mock ERP budget payload failed schema validation."
            ) from None


def _parse_positive_float_env(name: str, default: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a valid positive number.") from exc
    if value <= 0:
        raise ValueError(f"Environment variable {name} must be greater than 0.")
    return value


def build_ledger_client(
    *,
    ledger_backend: str | None = None,
    ledger_path: str | Path | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    max_retries: int = 0,
) -> LedgerClient:
    """Factory switching between local ``json`` and remote Spring Boot ``http`` ledger."""
    resolved_backend = (
        (ledger_backend or os.environ.get("LEDGER_BACKEND") or "json").strip().lower()
    )

    if resolved_backend == "json":
        return JsonLedgerClient(ledger_path)

    if resolved_backend == "http":
        connect_timeout = _parse_positive_float_env(
            "ERP_CONNECT_TIMEOUT",
            DEFAULT_CONNECT_TIMEOUT_S,
        )
        read_timeout = _parse_positive_float_env(
            "ERP_READ_TIMEOUT",
            DEFAULT_READ_TIMEOUT_S,
        )
        return HttpLedgerClient(
            base_url=base_url,
            api_key=api_key,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            max_retries=max_retries,
        )

    raise ValueError(f"Unsupported LEDGER_BACKEND={resolved_backend!r}. Expected 'json' or 'http'.")
