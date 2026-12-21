# syntax=docker/dockerfile:1
# 100% Homegrown Zero-LLM Container (Struct-HOPE 15.16M + Unified Heads 1.77MB)
# Zero external AI models, zero HuggingFace downloads, zero external LLM APIs.
# Compatible with Hugging Face Spaces (Docker SDK, port 7860) and Google Cloud Run ($PORT).

FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EMBED_BACKEND=struct_hope \
    EMBED_DEVICE=cpu \
    USE_HEAD2_STRUCTURE=1 \
    USE_HEAD3_RERANK_REFUSAL=1 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Lean CPU-only PyTorch wheel + runtime dependencies (NO transformers / NO HuggingFace)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.2.2 \
    && pip install --no-cache-dir \
        "numpy>=1.24,<2.0" \
        fastapi \
        "uvicorn[standard]" \
        python-multipart \
        pypdf \
        pymupdf \
        python-docx \
        qdrant-client \
        pyyaml \
        psutil

COPY . .

RUN useradd -m -u 1000 appuser \
    && mkdir -p /app/webapp/data /app/webapp/uploads \
    && chown -R appuser:appuser /app/webapp/data /app/webapp/uploads

USER appuser

EXPOSE 7860

CMD ["sh", "-c", "uvicorn webapp.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
