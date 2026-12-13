# syntax=docker/dockerfile:1.7
# Multi-stage air-gapped friendly Dockerfile for FormSynth backend & Celery workers

FROM python:3.11-slim AS builder

ARG PIP_INDEX_URL=""
ARG PIP_TRUSTED_HOST=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY backend/pyproject.toml /build/backend/pyproject.toml
COPY backend/app /build/backend/app

RUN if [ -n "$PIP_INDEX_URL" ]; then \
        pip install --index-url "$PIP_INDEX_URL" ${PIP_TRUSTED_HOST:+--trusted-host "$PIP_TRUSTED_HOST"} /build/backend; \
    else \
        pip install /build/backend; \
    fi

# --- Runtime stage (no compilers, no outbound runtime calls) ---
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app:/app/backend" \
    STORAGE_DIR="/data/uploads"

RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 formsynth \
    && useradd --uid 10001 --gid formsynth --shell /usr/sbin/nologin --create-home formsynth \
    && mkdir -p /app /data/uploads \
    && chown -R formsynth:formsynth /app /data/uploads

COPY --from=builder /opt/venv /opt/venv
COPY --chown=formsynth:formsynth backend /app/backend
COPY --chown=formsynth:formsynth ml_core /app/ml_core
COPY --chown=formsynth:formsynth data/benchmarks /app/data/benchmarks
COPY --chown=formsynth:formsynth data/samples /app/data/samples

WORKDIR /app/backend
USER formsynth

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
