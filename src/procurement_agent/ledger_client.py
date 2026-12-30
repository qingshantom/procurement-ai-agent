"""Read-only ledger client abstraction and local JSON implementation.

Design note (W52 -> W53 zero-change swap):
Upper-layer business tools and the LangGraph Agent depend strictly on the
``LedgerClient`` Protocol and sanitized ``LedgerClientError`` hierarchy rather
than file I/O or HTTP internals. In W53, swapping ``JsonLedgerClient`` for an
HTTP adapter targeting the Spring Boot mock ERP service requires zero changes
to tool or Agent business logic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from procurement_agent.llm_client import sanitize_secret_text

DEFAULT_LEDGER_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "corpus" / "08-suppliers-and-budgets.json"
)

SupplierStatus = Literal["active", "probation", "suspended", "blacklisted"]
SupplierGrade = Literal["A", "B", "C", "D"]


class SupplierRecord(BaseModel):
    """Immutable supplier master-data DTO returned by a LedgerClient."""

    model_config = ConfigDict(frozen=True)

    supplier_code: str = Field(min_length=1)
    name: str = Field(min_length=1)
    grade: SupplierGrade
    status: SupplierStatus
    registered_capital_wan: float = Field(ge=0.0)
    years_operating: int = Field(ge=0)
    blacklist_until: str | None = None
    blacklist_reason: str | None = None
    single_order_limit_wan: float | None = Field(default=None, ge=0.0)
    categories: tuple[str, ...] = ()


class DepartmentBudgetRecord(BaseModel):
    """Immutable department annual budget DTO returned by a LedgerClient."""

    model_config = ConfigDict(frozen=True)

    dept_code: str = Field(min_length=1)
    dept_name: str = Field(min_length=1)
    fiscal_year: int = Field(ge=2000, le=2100)
    annual_budget_wan: float = Field(ge=0.0)
    spent_wan: float = Field(ge=0.0)
    remaining_wan: float = Field(ge=0.0)


class _LedgerFilePayload(BaseModel):
    """Internal validation schema for ``08-suppliers-and-budgets.json``."""

    suppliers: list[SupplierRecord] = Field(default_factory=list)
    department_budgets: list[DepartmentBudgetRecord] = Field(default_factory=list)


class LedgerClientError(RuntimeError):
    """Base sanitized exception for downstream ledger/ERP access failures."""

    def __init__(self, message: str, *, error_code: str = "LEDGER_ERROR") -> None:
        super().__init__(sanitize_secret_text(message))
        self.error_code = error_code


class LedgerTimeoutError(LedgerClientError):
    """Raised when a downstream ledger/ERP call exceeds its timeout budget."""

    def __init__(self, message: str = "Downstream ledger service timed out.") -> None:
        super().__init__(message, error_code="LEDGER_TIMEOUT")


class LedgerUnavailableError(LedgerClientError):
    """Raised when the downstream ledger/ERP backend is unreachable or corrupted."""

    def __init__(self, message: str = "Downstream ledger service is unavailable.") -> None:
        super().__init__(message, error_code="LEDGER_UNAVAILABLE")


@runtime_checkable
class LedgerClient(Protocol):
    """Read-only supplier & budget ledger contract (Protocol for DI & W53 swap)."""

    def get_supplier(
        self,
        supplier_query: str,
        *,
        trace_id: str | None = None,
    ) -> SupplierRecord | None: ...

    def get_department_budget(
        self,
        department_query: str,
        *,
        fiscal_year: int = 2026,
        trace_id: str | None = None,
    ) -> DepartmentBudgetRecord | None: ...


class JsonLedgerClient:
    """Local read-only LedgerClient backed by ``08-suppliers-and-budgets.json``."""

    def __init__(self, ledger_path: str | Path | None = None) -> None:
        resolved_path = Path(ledger_path) if ledger_path is not None else DEFAULT_LEDGER_PATH
        self._ledger_path = resolved_path
        payload = self._load_payload(resolved_path)

        self._suppliers_by_code: dict[str, SupplierRecord] = {
            item.supplier_code.strip().upper(): item for item in payload.suppliers
        }
        self._suppliers_by_name: dict[str, SupplierRecord] = {
            item.name.strip(): item for item in payload.suppliers
        }
        self._budgets_by_code: dict[tuple[str, int], DepartmentBudgetRecord] = {
            (item.dept_code.strip().upper(), item.fiscal_year): item
            for item in payload.department_budgets
        }
        self._budgets_by_name: dict[tuple[str, int], DepartmentBudgetRecord] = {
            (item.dept_name.strip(), item.fiscal_year): item for item in payload.department_budgets
        }

    @property
    def supplier_count(self) -> int:
        return len(self._suppliers_by_code)

    @property
    def budget_count(self) -> int:
        return len(self._budgets_by_code)

    @staticmethod
    def _load_payload(path: Path) -> _LedgerFilePayload:
        try:
            raw_text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise LedgerUnavailableError(
                f"Failed to read local ledger data file ({path.name}): {exc.__class__.__name__}"
            ) from None

        try:
            raw_data = json.loads(raw_text)
        except json.JSONDecodeError:
            raise LedgerUnavailableError(
                f"Local ledger data file ({path.name}) contains invalid JSON."
            ) from None

        try:
            return _LedgerFilePayload.model_validate(raw_data)
        except ValidationError:
            raise LedgerUnavailableError(
                f"Local ledger data file ({path.name}) failed schema validation."
            ) from None

    def get_supplier(
        self,
        supplier_query: str,
        *,
        trace_id: str | None = None,
    ) -> SupplierRecord | None:
        _ = trace_id  # Reserved for W53 HTTP X-Trace-Id propagation.
        cleaned = supplier_query.strip()
        if not cleaned:
            return None
        by_code = self._suppliers_by_code.get(cleaned.upper())
        if by_code is not None:
            return by_code
        return self._suppliers_by_name.get(cleaned)

    def get_department_budget(
        self,
        department_query: str,
        *,
        fiscal_year: int = 2026,
        trace_id: str | None = None,
    ) -> DepartmentBudgetRecord | None:
        _ = trace_id  # Reserved for W53 HTTP X-Trace-Id propagation.
        cleaned = department_query.strip()
        if not cleaned:
            return None
        by_code = self._budgets_by_code.get((cleaned.upper(), fiscal_year))
        if by_code is not None:
            return by_code
        return self._budgets_by_name.get((cleaned, fiscal_year))
