package com.xingchen.mockerp;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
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
        "erp.internal-api-key=test-fault-key",
        "erp.fault-injection-enabled=true",
        "erp.fault-delay-ms=40"
})
class MockErpFaultInjectionTests {

    private static final String TEST_API_KEY = "test-fault-key";

    @Autowired
    private MockMvc mockMvc;

    @Test
    void injects503FaultWhenEnabled() throws Exception {
        mockMvc.perform(get("/api/v1/suppliers/SUP-001")
                        .header(TraceAndAuthFilter.API_KEY_HEADER, TEST_API_KEY)
                        .header(TraceAndAuthFilter.TRACE_ID_HEADER, "ag-fault-503")
                        .header(LedgerController.FAULT_MODE_HEADER, "503"))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.error_code").value("ERP_UNAVAILABLE"))
                .andExpect(jsonPath("$.trace_id").value("ag-fault-503"));
    }

    @Test
    void injectsTimeoutDelayFaultWhenEnabled() throws Exception {
        long startNanos = System.nanoTime();
        mockMvc.perform(get("/api/v1/budgets/DEPT-RD")
                        .header(TraceAndAuthFilter.API_KEY_HEADER, TEST_API_KEY)
                        .header(TraceAndAuthFilter.TRACE_ID_HEADER, "ag-fault-timeout")
                        .header(LedgerController.FAULT_MODE_HEADER, "timeout"))
                .andExpect(status().isGatewayTimeout())
                .andExpect(jsonPath("$.error_code").value("ERP_TIMEOUT"))
                .andExpect(jsonPath("$.trace_id").value("ag-fault-timeout"));
        long elapsedMs = (System.nanoTime() - startNanos) / 1_000_000;
        assertThat(elapsedMs).isGreaterThanOrEqualTo(30L);
    }
}
