# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

RUN pip install --no-cache-dir uv

WORKDIR /app

# Install locked runtime dependencies first to maximize Docker layer cache hits.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --python /usr/local/bin/python3


FROM python:3.12-slim AS runtime

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    HOME="/home/appuser" \
    PYTHONUNBUFFERED="1" \
    PYTHONDONTWRITEBYTECODE="1"

RUN groupadd --system appuser \
    && useradd --system --gid appuser --create-home --home-dir /home/appuser --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser data/corpus ./data/corpus

RUN mkdir -p /app/data/audit_logs /app/data/qdrant_local /home/appuser/.cache/fastembed \
    && chown -R appuser:appuser /app/data /home/appuser/.cache

USER appuser

EXPOSE 8000

CMD ["uvicorn", "procurement_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
