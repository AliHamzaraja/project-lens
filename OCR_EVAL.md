# Local OCR and evaluation

Install the Python dependencies in requirements.txt. On macOS with Homebrew, run `brew install tesseract poppler`. Check that `tesseract --list-langs` includes eng. Start the app with the following commands from the repository root.

```sh
LENS_OCR=1 DOCUMENT_DIR=./data/v29/library python -m uvicorn app:app --host 127.0.0.1 --port 8009
```

Open http://127.0.0.1:8009. Upload trusted English documents. Limits include 10 MiB per file, 100 PDF pages, 20 scanned pages and 20 megapixels per image. Open **Document summary** in Ask to see [cited excerpts](SUMMARIES.md). Classification is heuristic. Verify names and figures against the originals.

## Reproduce the regression check

```sh
python benchmark_ocr.py --smoke --output /tmp/lens-ocr-v29.json
```

The benchmark generates four files in memory. The JPEG order and PNG invoice also appear together in a scanned PDF. Another PDF combines a receipt and report. This gives six page observations and four distinct transcripts. The benchmark enables OCR for its own process. Run without DOCUMENT_DIR for temporary uploads and without EMBED_MODEL for offline checks.

Character and word error rates divide total edit distance by total reference characters or whitespace-separated words, respectively. Whitespace is collapsed. Case and punctuation count. Field matches require the expected text on the correct page. A wrong type, OCR page list or missing field fails the check. Error rates and ingestion times are diagnostic. The optional smoke check also uploads the files through FastAPI and checks image and page attribution in local summaries. It does not evaluate model quality.

## Docker Desktop

Build only the OCR image with `docker build --target ocr -t project-lens:v2.10.0-ocr .`. For all three images use `sh docker-v210.sh check`. The OCR and standard runtime tests run without networking. The neural check requires a cached MiniLM snapshot (RERANK_MODEL) and Ollama serving embeddinggemma on the host. Builds need package downloads on a cold cache.

After building, `sh docker-v210.sh start` runs the OCR image on localhost port 8010 using the separate lens-v210-data volume. Stop any server on that port first. This launch uses host Ollama with embeddinggemma and qwen2.5:7b. It does not enable neural reranking.
