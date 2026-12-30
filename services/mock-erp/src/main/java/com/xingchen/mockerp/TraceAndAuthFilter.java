package com.xingchen.mockerp;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.xingchen.mockerp.LedgerDtos.ErrorResponse;
import jakarta.servlet.FilterChain;
import jakarta.servlet.ServletException;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.UUID;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.slf4j.MDC;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.filter.OncePerRequestFilter;

/**
 * Propagates {@code X-Trace-Id} into SLF4J MDC and response headers, and enforces
 * lightweight {@code X-Internal-Api-Key} verification on {@code /api/v1/**}.
 */
@Component
public class TraceAndAuthFilter extends OncePerRequestFilter {

    public static final String TRACE_ID_HEADER = "X-Trace-Id";
    public static final String API_KEY_HEADER = "X-Internal-Api-Key";
    public static final String MDC_TRACE_KEY = "traceId";
    private static final int MAX_TRACE_ID_LENGTH = 64;

    private static final Logger log = LoggerFactory.getLogger(TraceAndAuthFilter.class);

    private final ErpProperties properties;
    private final ObjectMapper objectMapper;

    public TraceAndAuthFilter(ErpProperties properties, ObjectMapper objectMapper) {
        this.properties = properties;
        this.objectMapper = objectMapper;
    }

    @Override
    protected void doFilterInternal(
            HttpServletRequest request,
            HttpServletResponse response,
            FilterChain filterChain
    ) throws ServletException, IOException {
        String traceId = resolveTraceId(request.getHeader(TRACE_ID_HEADER));
        MDC.put(MDC_TRACE_KEY, traceId);
        response.setHeader(TRACE_ID_HEADER, traceId);

        try {
            String path = request.getRequestURI();
            if (path.startsWith("/api/v1/") && !isAuthorized(request.getHeader(API_KEY_HEADER))) {
                log.warn("Rejected unauthorized request to {}", path);
                response.setStatus(HttpStatus.UNAUTHORIZED.value());
                response.setContentType(MediaType.APPLICATION_JSON_VALUE);
                response.setCharacterEncoding(StandardCharsets.UTF_8.name());
                ErrorResponse body = new ErrorResponse(
                        "UNAUTHORIZED",
                        "Missing or invalid X-Internal-Api-Key.",
                        traceId
                );
                objectMapper.writeValue(response.getWriter(), body);
                return;
            }
            filterChain.doFilter(request, response);
        } finally {
            // Always clean MDC to prevent traceId leaking across pooled Tomcat threads.
            MDC.remove(MDC_TRACE_KEY);
        }
    }

    private boolean isAuthorized(String providedKey) {
        String expectedKey = properties.internalApiKey().trim();
        if (expectedKey.isEmpty() || providedKey == null || providedKey.isBlank()) {
            return false;
        }
        return MessageDigest.isEqual(
                expectedKey.getBytes(StandardCharsets.UTF_8),
                providedKey.trim().getBytes(StandardCharsets.UTF_8)
        );
    }

    private static String resolveTraceId(String incoming) {
        if (incoming == null || incoming.isBlank()) {
            return "erp-" + UUID.randomUUID().toString().replace("-", "").substring(0, 12);
        }
        String sanitized = incoming.trim().replaceAll("[^A-Za-z0-9._-]", "");
        if (sanitized.isEmpty()) {
            return "erp-" + UUID.randomUUID().toString().replace("-", "").substring(0, 12);
        }
        return sanitized.length() > MAX_TRACE_ID_LENGTH
                ? sanitized.substring(0, MAX_TRACE_ID_LENGTH)
                : sanitized;
    }
}
