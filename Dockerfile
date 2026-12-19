# syntax=docker/dockerfile:1.7
#
# KnowledgeHubris API + web app (7.4, D-156).
#
#   docker build -t knowledgehubris .
#   docker build --build-arg BAKE_MODELS=true -t knowledgehubris:models .
#   docker build --build-arg LOCAL_MODELS=false -t knowledgehubris:hosted .
#
# Stage 1 builds the web app (Node 22, the version in .nvmrc and CI). Stage 2 installs the locked
# Python dependencies (no dev group) and the spaCy model Presidio needs. Stage 3 is the runtime:
# Tesseract, the virtualenv, the source and the built web app, as a non-root user.
#
# Base image: python:3.12.13-slim-bookworm (3.12 is the only version pyproject allows). Rebuilding
# with a newer 3.12 patch is a deliberate edit of PYTHON_IMAGE below, not a silent drift.
#
# Ollama is not in the image: point OLLAMA_BASE_URL at it (host.docker.internal on Docker Desktop).
# Large ML models are not baked in by default (BAKE_MODELS=false): they download into HF_HOME
# (/models, mount a volume there) on first use. `kb models download` prefetches them.
# LOCAL_MODELS=false (D-178) leaves out PyTorch, transformers and sentence-transformers, for a host
# with about 0.5 GB of memory (Railway free): it needs EMBEDDING_PROVIDER=gemini,
# RERANKER_PROVIDER=bm25 and GROUNDING_CHECK=llm, and refuses local-model settings at start-up.

ARG PYTHON_IMAGE=python:3.12.13-slim-bookworm
ARG NODE_IMAGE=node:22-bookworm-slim
ARG UV_VERSION=0.11.3
ARG SPACY_MODEL_URL=https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

# --------------------------------------------------------------------------- web
FROM ${NODE_IMAGE} AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
# The Google client ID is public but baked in at build time (Vite). Empty hides Google sign-in.
ARG VITE_GOOGLE_CLIENT_ID=""
ENV VITE_GOOGLE_CLIENT_ID=${VITE_GOOGLE_CLIENT_ID}
# The OpenAPI/TypeScript drift check needs Python and runs in web.yml, not in this stage.
RUN npm run build

# --------------------------------------------------------------------------- builder
FROM ${PYTHON_IMAGE} AS builder
ARG UV_VERSION
ARG SPACY_MODEL_URL
ARG BAKE_MODELS=false
ARG LOCAL_MODELS=true
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install --no-cache-dir "uv==${UV_VERSION}"
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# LOCAL_MODELS=false (D-178): never install the local-model stack (PyTorch, CUDA libraries,
# transformers, sentence-transformers), so the build does not download several GB to drop them.
RUN if [ "$LOCAL_MODELS" = "true" ]; then : > /tmp/uv-skip; else \
      uv export --frozen --no-dev --no-hashes --no-header \
        | grep -iE '^(nvidia|triton|cuda|torch|transformers|sentence-transformers)[-=]' \
        | cut -d' ' -f1 | cut -d= -f1 | sed 's/^/--no-install-package /' > /tmp/uv-skip; \
      grep -q -- '--no-install-package torch$' /tmp/uv-skip; \
    fi
RUN uv sync --frozen --no-dev --no-install-project $(cat /tmp/uv-skip)
COPY src ./src
RUN uv sync --frozen --no-dev $(cat /tmp/uv-skip)
# The lock resolves the CUDA build of torch for Linux; this deployment is CPU-only (D-006). Swap in
# the CPU wheel of the SAME version from PyTorch's CPU index, then drop the CUDA packages (removing
# them without the swap breaks `import torch`).
ARG TORCH_CPU_INDEX=https://download.pytorch.org/whl/cpu
# With LOCAL_MODELS=false there is nothing to swap: check that PyTorch really is absent.
RUN if [ "$LOCAL_MODELS" = "true" ]; then \
      ver="$(uv pip freeze --python /app/.venv/bin/python | sed -n 's/^torch==//p')"; \
      test -n "$ver"; \
      uv pip install --python /app/.venv/bin/python --reinstall-package torch --no-deps \
        --index-url "${TORCH_CPU_INDEX}" "torch==${ver}"; \
      names="$(uv pip freeze --python /app/.venv/bin/python | cut -d= -f1 | grep -iE '^(nvidia|triton|cuda)' || true)"; \
      if [ -n "$names" ]; then uv pip uninstall --python /app/.venv/bin/python $names; fi; \
    else \
      ! /app/.venv/bin/python -c "import torch" 2>/dev/null \
        && ! /app/.venv/bin/python -c "import sentence_transformers" 2>/dev/null; \
    fi
# The spaCy model Presidio needs (the same one `make setup-nlp` installs).
RUN uv pip install --python /app/.venv/bin/python "${SPACY_MODEL_URL}"
# Optional: bake the Hugging Face models into /models (about 1 GB larger).
ENV HF_HOME=/models
RUN mkdir -p /models && if [ "$BAKE_MODELS" = "true" ] && [ "$LOCAL_MODELS" = "true" ]; then \
      DATABASE_URL=postgresql+psycopg://build:build@localhost/build JWT_SECRET=build-time-only-not-a-secret-000000 \
      EMBEDDING_DIM=768 EMBEDDING_PROVIDER=sentence-transformers EMBEDDING_MODEL=BAAI/bge-base-en-v1.5 \
      RERANKER_PROVIDER=bm25 GROUNDING_CHECK=nli GROUNDING_NLI_MODEL=cross-encoder/nli-deberta-v3-base \
      REDIS_URL=redis://localhost:6379/0 \
      /app/.venv/bin/kb models download; \
    fi

# --------------------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --user-group --create-home --home-dir /home/kb kb \
 && mkdir -p /app /models /app/data \
 && chown -R kb:kb /app/data /models /home/kb
WORKDIR /app
# Code, prompts and config are copied below owned by root and read-only for `kb`: the runtime
# user can write only /app/data, /models and its home (audit phase 7, F13).
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models \
    SERVE_WEB=true \
    WEB_DIST_DIR=/app/web/dist
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder --chown=kb:kb /models /models
COPY src ./src
COPY migrations ./migrations
COPY alembic.ini ./alembic.ini
COPY prompts ./prompts
COPY config ./config
COPY --from=web /web/dist ./web/dist
USER kb
EXPOSE 8000
# Ready, not just alive: `/health/ready` is 503 until the models are warm and while shutting
# down, so `docker compose up --wait` and orchestrators wait for a service that can answer.
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=5 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=3)"]
# `kb serve` is uvicorn with SHUTDOWN_GRACE_SECONDS as its graceful timeout (D-150).
CMD ["kb", "serve", "--host", "0.0.0.0", "--port", "8000"]
