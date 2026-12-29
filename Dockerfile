FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py pdf_rank.py pdf_evidence.py pdf_group.py document_store.py vector_store.py pdf_tables.py pdf_math.py pdf_search.py notes.json demo_metrics.json index.html ./
RUN mkdir -p /app/data && chown 10001 /app/data
USER 10001
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]
