FROM python:3.12-slim AS base
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN mkdir -p /app/data && chown 10001 /app/data
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]

FROM base AS neural
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3" \
    && python -m pip install --no-cache-dir -c requirements.txt sentence-transformers==6.3.0 \
    && python -m pip check
ENV HF_HUB_OFFLINE=1 HF_HOME=/tmp/lens-hf
USER 10001
RUN python -c "from sentence_transformers import CrossEncoder"
COPY lens_auth.py login.html text_formats.py document_summary.py document_type.py pdf_ocr.py lens_trace.py app.py pdf_rank.py pdf_evidence.py pdf_group.py document_store.py vector_store.py pdf_tables.py pdf_math.py pdf_search.py notes.json demo_metrics.json index.html ./

FROM base AS ocr
RUN apt-get update && apt-get install -y --no-install-recommends poppler-utils tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*
ENV LENS_OCR=1
USER 10001
COPY lens_auth.py login.html text_formats.py document_summary.py document_type.py pdf_ocr.py lens_trace.py app.py pdf_rank.py pdf_evidence.py pdf_group.py document_store.py vector_store.py pdf_tables.py pdf_math.py pdf_search.py notes.json demo_metrics.json index.html ./

FROM base AS standard
USER 10001
COPY lens_auth.py login.html text_formats.py document_summary.py document_type.py pdf_ocr.py lens_trace.py app.py pdf_rank.py pdf_evidence.py pdf_group.py document_store.py vector_store.py pdf_tables.py pdf_math.py pdf_search.py notes.json demo_metrics.json index.html ./
