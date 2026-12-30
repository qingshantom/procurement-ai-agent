package com.xingchen.mockerp;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

/**
 * Immutable DTO records strictly aligned with Python {@code ledger_client.py}
 * ({@code SupplierRecord} and {@code DepartmentBudgetRecord}) and
 * {@code 08-suppliers-and-budgets.json}.
 */
public final class LedgerDtos {

    private LedgerDtos() {
    }

    public record SupplierRecord(
            @JsonProperty("supplier_code") String supplierCode,
            @JsonProperty("name") String name,
            @JsonProperty("grade") String grade,
            @JsonProperty("status") String status,
            @JsonProperty("registered_capital_wan") double registeredCapitalWan,
            @JsonProperty("years_operating") int yearsOperating,
            @JsonProperty("blacklist_until") String blacklistUntil,
            @JsonProperty("blacklist_reason") String blacklistReason,
            @JsonProperty("single_order_limit_wan") Double singleOrderLimitWan,
            @JsonProperty("categories") List<String> categories
    ) {
        public SupplierRecord {
            categories = categories == null ? List.of() : List.copyOf(categories);
        }
    }

    public record DepartmentBudgetRecord(
            @JsonProperty("dept_code") String deptCode,
            @JsonProperty("dept_name") String deptName,
            @JsonProperty("fiscal_year") int fiscalYear,
            @JsonProperty("annual_budget_wan") double annualBudgetWan,
            @JsonProperty("spent_wan") double spentWan,
            @JsonProperty("remaining_wan") double remainingWan
    ) {
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public record LedgerPayload(
            @JsonProperty("suppliers") List<SupplierRecord> suppliers,
            @JsonProperty("department_budgets") List<DepartmentBudgetRecord> departmentBudgets
    ) {
        public LedgerPayload {
            suppliers = suppliers == null ? List.of() : List.copyOf(suppliers);
            departmentBudgets = departmentBudgets == null ? List.of() : List.copyOf(departmentBudgets);
        }
    }

    public record HealthResponse(
            @JsonProperty("status") String status,
            @JsonProperty("service") String service,
            @JsonProperty("supplier_count") int supplierCount,
            @JsonProperty("budget_count") int budgetCount
    ) {
    }

    public record ErrorResponse(
            @JsonProperty("error_code") String errorCode,
            @JsonProperty("message") String message,
            @JsonProperty("trace_id") String traceId
    ) {
    }
}
