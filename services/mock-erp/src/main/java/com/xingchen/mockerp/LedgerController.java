package com.xingchen.mockerp;

import com.xingchen.mockerp.LedgerDtos.ErrorResponse;
import com.xingchen.mockerp.LedgerDtos.HealthResponse;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.slf4j.MDC;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

@RestController
public class LedgerController {

    public static final String FAULT_MODE_HEADER = "X-Fault-Mode";
    private static final Logger log = LoggerFactory.getLogger(LedgerController.class);

    private final LedgerRepository repository;
    private final ErpProperties properties;

    public LedgerController(LedgerRepository repository, ErpProperties properties) {
        this.repository = repository;
        this.properties = properties;
    }

    @GetMapping("/health")
    public HealthResponse health() {
        return new HealthResponse(
                "ok",
                "mock-erp",
                repository.supplierCount(),
                repository.budgetCount()
        );
    }

    @GetMapping("/api/v1/suppliers/{query}")
    public ResponseEntity<?> getSupplier(
            @PathVariable("query") String query,
            @RequestHeader(name = FAULT_MODE_HEADER, required = false) String faultMode
    ) {
        String traceId = currentTraceId();
        ResponseEntity<ErrorResponse> fault = maybeInjectFault(faultMode, traceId);
        if (fault != null) {
            return fault;
        }
        log.info("Read-only supplier lookup query={}", query);
        return repository.findSupplier(query)
                .<ResponseEntity<?>>map(ResponseEntity::ok)
                .orElseGet(() -> ResponseEntity.status(HttpStatus.NOT_FOUND).body(
                        new ErrorResponse("SUPPLIER_NOT_FOUND", "Supplier not found.", traceId)
                ));
    }

    @GetMapping("/api/v1/budgets/{dept}")
    public ResponseEntity<?> getDepartmentBudget(
            @PathVariable("dept") String dept,
            @RequestParam(name = "fiscal_year", defaultValue = "2026") int fiscalYear,
            @RequestHeader(name = FAULT_MODE_HEADER, required = false) String faultMode
    ) {
        String traceId = currentTraceId();
        ResponseEntity<ErrorResponse> fault = maybeInjectFault(faultMode, traceId);
        if (fault != null) {
            return fault;
        }
        log.info("Read-only budget lookup dept={} fiscal_year={}", dept, fiscalYear);
        return repository.findDepartmentBudget(dept, fiscalYear)
                .<ResponseEntity<?>>map(ResponseEntity::ok)
                .orElseGet(() -> ResponseEntity.status(HttpStatus.NOT_FOUND).body(
                        new ErrorResponse(
                                "DEPARTMENT_BUDGET_NOT_FOUND",
                                "Department budget not found.",
                                traceId
                        )
                ));
    }

    private ResponseEntity<ErrorResponse> maybeInjectFault(String faultMode, String traceId) {
        if (!properties.faultInjectionEnabled() || faultMode == null || faultMode.isBlank()) {
            return null;
        }
        String mode = faultMode.trim().toLowerCase();
        if ("503".equals(mode)) {
            log.warn("Injecting controlled 503 fault");
            return ResponseEntity.status(HttpStatus.SERVICE_UNAVAILABLE).body(
                    new ErrorResponse("ERP_UNAVAILABLE", "Injected downstream 503 fault.", traceId)
            );
        }
        if ("timeout".equals(mode)) {
            long delayMs = properties.faultDelayMs();
            log.warn("Injecting controlled timeout fault ({} ms)", delayMs);
            if (delayMs > 0) {
                try {
                    Thread.sleep(delayMs);
                } catch (InterruptedException exc) {
                    Thread.currentThread().interrupt();
                }
            }
            return ResponseEntity.status(HttpStatus.GATEWAY_TIMEOUT).body(
                    new ErrorResponse("ERP_TIMEOUT", "Injected downstream timeout fault.", traceId)
            );
        }
        return null;
    }

    private static String currentTraceId() {
        String traceId = MDC.get(TraceAndAuthFilter.MDC_TRACE_KEY);
        return traceId != null ? traceId : "no-trace";
    }
}
