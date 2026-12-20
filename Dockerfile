# ─────────────────────────────────────────────────────────────────────────────
# HBLLM Core — Production Multi-Stage Dockerfile
# ─────────────────────────────────────────────────────────────────────────────
# Build:   docker build -t hbllm-core .
# Run:     docker run -p 8000:8000 -e HBLLM_ENV=production -e HBLLM_JWT_SECRET=... hbllm-core
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: Rust Wheel Builder ───────────────────────────────────────
FROM python:3.11-slim AS rust-builder

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    libssl-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal \
    && pip install --no-cache-dir maturin

ENV PATH="/root/.cargo/bin:${PATH}"
ENV PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1

COPY Cargo.toml Cargo.lock* ./
COPY rust/ rust/

RUN set -eu; \
    mkdir -p /build/wheels; \
    built=0; \
    for crate in rust/hcir_graph rust/compute_kernel rust/simulation_engine rust/structure_matcher rust/semantic_search rust/perception rust/knowledge_graph rust/concept_extract rust/tokenizer rust/data_tools; do \
        if [ ! -f "$crate/Cargo.toml" ]; then \
            echo "ERROR: Missing Cargo.toml for required crate: $crate" >&2; \
            exit 1; \
        fi; \
        echo "Building wheel for $crate..."; \
        (cd "$crate" && maturin build --release --out /build/wheels) || exit 1; \
        built=$((built + 1)); \
    done; \
    wheel_count="$(ls -1 /build/wheels/*.whl | wc -l)"; \
    if [ "$wheel_count" -ne 10 ] || [ "$built" -ne 10 ]; then \
        echo "ERROR: Expected 10 native wheels, built=$built wheels=$wheel_count" >&2; \
        exit 1; \
    fi


# ── Stage 2: Python Builder ───────────────────────────────────────────
FROM python:3.11-slim AS python-builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY --from=rust-builder /build/wheels /build/wheels
COPY . .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --prefix=/install ".[server,storage]" && \
    pip install --no-cache-dir --prefix=/install /build/wheels/*.whl


# ── Stage 3: Production Runtime ───────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="HBLLM Core" \
      org.opencontainers.image.description="Human-Brain-Inspired Event-Sourced Cognitive OS" \
      org.opencontainers.image.vendor="HBLLM" \
      org.opencontainers.image.source="https://github.com/hbllm/core"

RUN apt-get update && \
    LIBSSL_PKG="$(apt-cache show libssl3 >/dev/null 2>&1 && echo libssl3 || echo libssl3t64)" && \
    apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    "${LIBSSL_PKG}" \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r -g 1000 hbllm && useradd -r -u 1000 -g hbllm -d /app -s /sbin/nologin hbllm

WORKDIR /app

COPY --from=python-builder /install /usr/local
COPY hbllm/ /app/hbllm/
COPY pyproject.toml /app/

RUN mkdir -p /app/data /app/models /app/logs && \
    chown -R hbllm:hbllm /app && \
    PYTHONPATH=/app python -c "import importlib; mods=('hbllm_hcir_graph','hbllm_compute','hbllm_simulation_engine','hbllm_structure_matcher','hbllm_semantic_search','hbllm_perception_rs','hbllm_knowledge_graph','hbllm_concept_extract','hbllm_tokenizer_rs','hbllm_data_tools_rs'); [importlib.import_module(m) for m in mods]; from hbllm.native.registry import NativeAccelerationRegistry; caps=NativeAccelerationRegistry.get_instance().list_capabilities(); missing=[k for k,v in caps.items() if not v.available]; assert not missing, f'Missing native capabilities: {missing}'"

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HBLLM_DATA_DIR=/app/data \
    HBLLM_LOG_LEVEL=INFO

USER hbllm

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health/live || exit 1

ENTRYPOINT ["python", "-m", "uvicorn", "hbllm.serving.api:app"]
CMD ["--host", "0.0.0.0", "--port", "8000"]
