# syntax=docker/dockerfile:1

FROM maven:3.9.9-eclipse-temurin-21-alpine AS builder

WORKDIR /build

# Pre-fetch Maven dependencies in a dedicated layer before copying Java sources.
COPY pom.xml ./
RUN mvn -B dependency:go-offline

COPY src ./src
RUN mvn -B -DskipTests package


FROM eclipse-temurin:21-jre-alpine AS runtime

RUN addgroup -S appuser \
    && adduser -S -G appuser appuser

WORKDIR /app

COPY --from=builder --chown=appuser:appuser /build/target/mock-erp-*.jar /app/app.jar

RUN mkdir -p /app/data/corpus \
    && chown -R appuser:appuser /app/data

USER appuser

EXPOSE 8081

ENTRYPOINT ["java", "-XX:MaxRAMPercentage=75.0", "-XX:MaxMetaspaceSize=128m", "-jar", "/app/app.jar"]
