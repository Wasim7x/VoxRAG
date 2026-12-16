# syntax=docker/dockerfile:1
# CPU image. Models are not baked in: they download on first start into the /app/models volume.

ARG PYTHON_IMAGE=python:3.11-slim-bookworm

# ---------------------------------------------------------------- builder: wheels into a venv
FROM ${PYTHON_IMAGE} AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /build
# CPU-only torch first (sentence-transformers needs torch; the default wheel pulls CUDA libraries).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
COPY pyproject.toml README.md ./
COPY src ./src
ARG EXTRAS=audio,ml
RUN pip install ".[${EXTRAS}]"

# ---------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY configs ./configs
COPY data/kb ./data/kb
COPY web ./web
COPY scripts/download_models.py ./scripts/download_models.py
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
# Writable paths are volumes in compose; create them here so named volumes inherit the owner.
RUN mkdir -p /app/models /app/data/state /app/data/index /app/data/logs \
    && chown -R app:app /app/models /app/data \
    && chmod +x /usr/local/bin/entrypoint.sh
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    VOICEAGENT_ROOT=/app \
    HF_HOME=/app/models/hf \
    PORT=8000
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=600s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
ENTRYPOINT ["entrypoint.sh"]
CMD ["serve"]
