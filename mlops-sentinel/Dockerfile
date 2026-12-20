FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build
COPY mlops_sentinel/ ./mlops_sentinel/
COPY scripts/ ./scripts/
# Pre-train and register baseline model v1.0.0 during image build
RUN python3 scripts/retrain_pipeline.py --registry-dir /build/registry --data-path /build/data/churn_train.csv --version v1.0.0

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8080 \
    APP_ENV=production \
    REGISTRY_DIR=/app/registry

RUN groupadd --gid 10001 mlops \
    && useradd --uid 10001 --gid mlops --shell /usr/sbin/nologin --create-home mlops

WORKDIR /app
COPY --from=builder --chown=mlops:mlops /build/mlops_sentinel ./mlops_sentinel
COPY --from=builder --chown=mlops:mlops /build/registry ./registry
COPY --from=builder --chown=mlops:mlops /build/scripts ./scripts

USER mlops
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)"

CMD ["python3", "-m", "mlops_sentinel.server"]
