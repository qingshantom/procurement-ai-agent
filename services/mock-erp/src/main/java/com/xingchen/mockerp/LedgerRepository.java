package com.xingchen.mockerp;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.xingchen.mockerp.LedgerDtos.DepartmentBudgetRecord;
import com.xingchen.mockerp.LedgerDtos.LedgerPayload;
import com.xingchen.mockerp.LedgerDtos.SupplierRecord;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import org.springframework.stereotype.Repository;

@Repository
public class LedgerRepository {

    private record BudgetKey(String key, int fiscalYear) {
    }

    private final Map<String, SupplierRecord> suppliersByCode;
    private final Map<String, SupplierRecord> suppliersByName;
    private final Map<BudgetKey, DepartmentBudgetRecord> budgetsByCode;
    private final Map<BudgetKey, DepartmentBudgetRecord> budgetsByName;

    public LedgerRepository(ErpProperties properties, ObjectMapper objectMapper) {
        Path ledgerPath = Path.of(properties.ledgerPath()).toAbsolutePath().normalize();
        LedgerPayload payload = loadPayload(ledgerPath, objectMapper);

        Map<String, SupplierRecord> bySupCode = new HashMap<>();
        Map<String, SupplierRecord> bySupName = new HashMap<>();
        for (SupplierRecord supplier : payload.suppliers()) {
            bySupCode.put(normalizeCode(supplier.supplierCode()), supplier);
            bySupName.put(supplier.name().trim(), supplier);
        }

        Map<BudgetKey, DepartmentBudgetRecord> byDeptCode = new HashMap<>();
        Map<BudgetKey, DepartmentBudgetRecord> byDeptName = new HashMap<>();
        for (DepartmentBudgetRecord budget : payload.departmentBudgets()) {
            byDeptCode.put(new BudgetKey(normalizeCode(budget.deptCode()), budget.fiscalYear()), budget);
            byDeptName.put(new BudgetKey(budget.deptName().trim(), budget.fiscalYear()), budget);
        }

        this.suppliersByCode = Map.copyOf(bySupCode);
        this.suppliersByName = Map.copyOf(bySupName);
        this.budgetsByCode = Map.copyOf(byDeptCode);
        this.budgetsByName = Map.copyOf(byDeptName);
    }

    public Optional<SupplierRecord> findSupplier(String query) {
        if (query == null || query.isBlank()) {
            return Optional.empty();
        }
        String cleaned = query.trim();
        SupplierRecord byCode = suppliersByCode.get(normalizeCode(cleaned));
        if (byCode != null) {
            return Optional.of(byCode);
        }
        return Optional.ofNullable(suppliersByName.get(cleaned));
    }

    public Optional<DepartmentBudgetRecord> findDepartmentBudget(String query, int fiscalYear) {
        if (query == null || query.isBlank()) {
            return Optional.empty();
        }
        String cleaned = query.trim();
        DepartmentBudgetRecord byCode = budgetsByCode.get(new BudgetKey(normalizeCode(cleaned), fiscalYear));
        if (byCode != null) {
            return Optional.of(byCode);
        }
        return Optional.ofNullable(budgetsByName.get(new BudgetKey(cleaned, fiscalYear)));
    }

    public int supplierCount() {
        return suppliersByCode.size();
    }

    public int budgetCount() {
        return budgetsByCode.size();
    }

    private static LedgerPayload loadPayload(Path path, ObjectMapper objectMapper) {
        if (!Files.isRegularFile(path)) {
            throw new IllegalStateException("Ledger JSON file not found: " + path.getFileName());
        }
        try {
            return objectMapper.readValue(Files.readString(path), LedgerPayload.class);
        } catch (IOException exc) {
            throw new IllegalStateException("Failed to load ledger JSON file: " + path.getFileName(), exc);
        }
    }

    private static String normalizeCode(String raw) {
        return raw.trim().toUpperCase(Locale.ROOT);
    }
}
