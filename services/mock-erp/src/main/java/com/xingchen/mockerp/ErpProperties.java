package com.xingchen.mockerp;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "erp")
public record ErpProperties(
        String ledgerPath,
        String internalApiKey,
        boolean faultInjectionEnabled,
        long faultDelayMs
) {
    public ErpProperties {
        if (ledgerPath == null || ledgerPath.isBlank()) {
            ledgerPath = "../../data/corpus/08-suppliers-and-budgets.json";
        }
        if (internalApiKey == null) {
            internalApiKey = "";
        }
        if (faultDelayMs < 0) {
            faultDelayMs = 0;
        }
    }
}
