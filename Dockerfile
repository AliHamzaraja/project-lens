FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py pdf_tables.py pdf_math.py pdf_search.py notes.json demo_metrics.json index.html ./
USER 10001
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]
