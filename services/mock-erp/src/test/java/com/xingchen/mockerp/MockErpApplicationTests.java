package com.xingchen.mockerp;

import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.not;
import static org.hamcrest.Matchers.startsWith;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.TestPropertySource;
import org.springframework.test.web.servlet.MockMvc;

@SpringBootTest
@AutoConfigureMockMvc
@TestPropertySource(properties = {
        "erp.internal-api-key=test-internal-erp-key",
        "erp.fault-injection-enabled=false"
})
class MockErpApplicationTests {

    private static final String TEST_API_KEY = "test-internal-erp-key";

    @Autowired
    private MockMvc mockMvc;

    @Test
    void healthEndpointIsPublicAndGeneratesTraceId() throws Exception {
        mockMvc.perform(get("/health"))
                .andExpect(status().isOk())
                .andExpect(header().string(TraceAndAuthFilter.TRACE_ID_HEADER, startsWith("erp-")))
                .andExpect(jsonPath("$.status").value("ok"))
                .andExpect(jsonPath("$.service").value("mock-erp"))
                .andExpect(jsonPath("$.supplier_count").value(5))
                .andExpect(jsonPath("$.budget_count").value(3));
    }

    @Test
    void supplierLookupMatchesCaseInsensitiveCodeAndExactNameWithTracePropagation() throws Exception {
        mockMvc.perform(get("/api/v1/suppliers/sup-001")
                        .header(TraceAndAuthFilter.API_KEY_HEADER, TEST_API_KEY)
                        .header(TraceAndAuthFilter.TRACE_ID_HEADER, "ag-trace-001"))
                .andExpect(status().isOk())
                .andExpect(header().string(TraceAndAuthFilter.TRACE_ID_HEADER, "ag-trace-001"))
                .andExpect(jsonPath("$.supplier_code").value("SUP-001"))
                .andExpect(jsonPath("$.name").value("华云数科有限公司"))
                .andExpect(jsonPath("$.grade").value("A"))
                .andExpect(jsonPath("$.status").value("active"))
                .andExpect(jsonPath("$.registered_capital_wan").value(5000.0))
                .andExpect(jsonPath("$.years_operating").value(8));

        mockMvc.perform(get("/api/v1/suppliers/迅捷智联科技有限公司")
                        .header(TraceAndAuthFilter.API_KEY_HEADER, TEST_API_KEY))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.supplier_code").value("SUP-003"))
                .andExpect(jsonPath("$.status").value("blacklisted"))
                .andExpect(jsonPath("$.blacklist_until").value("2028-06-30"));
    }

    @Test
    void supplierLookupReturns404WhenMissing() throws Exception {
        mockMvc.perform(get("/api/v1/suppliers/SUP-999")
                        .header(TraceAndAuthFilter.API_KEY_HEADER, TEST_API_KEY)
                        .header(TraceAndAuthFilter.TRACE_ID_HEADER, "ag-missing-sup"))
                .andExpect(status().isNotFound())
                .andExpect(header().string(TraceAndAuthFilter.TRACE_ID_HEADER, "ag-missing-sup"))
                .andExpect(jsonPath("$.error_code").value("SUPPLIER_NOT_FOUND"))
                .andExpect(jsonPath("$.trace_id").value("ag-missing-sup"));
    }

    @Test
    void budgetLookupMatchesCodeNameAndFiscalYearAndReturns404WhenMissing() throws Exception {
        mockMvc.perform(get("/api/v1/budgets/dept-rd")
                        .param("fiscal_year", "2026")
                        .header(TraceAndAuthFilter.API_KEY_HEADER, TEST_API_KEY)
                        .header(TraceAndAuthFilter.TRACE_ID_HEADER, "ag-budget-01"))
                .andExpect(status().isOk())
                .andExpect(header().string(TraceAndAuthFilter.TRACE_ID_HEADER, "ag-budget-01"))
                .andExpect(jsonPath("$.dept_code").value("DEPT-RD"))
                .andExpect(jsonPath("$.dept_name").value("研发中心"))
                .andExpect(jsonPath("$.fiscal_year").value(2026))
                .andExpect(jsonPath("$.annual_budget_wan").value(300.0))
                .andExpect(jsonPath("$.spent_wan").value(235.0))
                .andExpect(jsonPath("$.remaining_wan").value(65.0));

        mockMvc.perform(get("/api/v1/budgets/市场部")
                        .header(TraceAndAuthFilter.API_KEY_HEADER, TEST_API_KEY))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.dept_code").value("DEPT-MKT"))
                .andExpect(jsonPath("$.remaining_wan").value(7.5));

        mockMvc.perform(get("/api/v1/budgets/DEPT-RD")
                        .param("fiscal_year", "2025")
                        .header(TraceAndAuthFilter.API_KEY_HEADER, TEST_API_KEY))
                .andExpect(status().isNotFound())
                .andExpect(jsonPath("$.error_code").value("DEPARTMENT_BUDGET_NOT_FOUND"));
    }

    @Test
    void apiEndpointsRejectMissingOrInvalidInternalApiKeyWithoutLeakingSecret() throws Exception {
        mockMvc.perform(get("/api/v1/suppliers/SUP-001")
                        .header(TraceAndAuthFilter.TRACE_ID_HEADER, "ag-unauth-1"))
                .andExpect(status().isUnauthorized())
                .andExpect(header().string(TraceAndAuthFilter.TRACE_ID_HEADER, "ag-unauth-1"))
                .andExpect(jsonPath("$.error_code").value("UNAUTHORIZED"))
                .andExpect(jsonPath("$.trace_id").value("ag-unauth-1"));

        mockMvc.perform(get("/api/v1/budgets/DEPT-RD")
                        .header(TraceAndAuthFilter.API_KEY_HEADER, "wrong-secret-key"))
                .andExpect(status().isUnauthorized())
                .andExpect(jsonPath("$.message", not(containsString("wrong-secret-key"))))
                .andExpect(jsonPath("$.message", not(containsString(TEST_API_KEY))));
    }

    @Test
    void faultHeaderIsIgnoredWhenFaultInjectionDisabled() throws Exception {
        mockMvc.perform(get("/api/v1/suppliers/SUP-001")
                        .header(TraceAndAuthFilter.API_KEY_HEADER, TEST_API_KEY)
                        .header(LedgerController.FAULT_MODE_HEADER, "503"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.supplier_code").value("SUP-001"));
    }
}
