#!/bin/sh
# Run from the repository root on Docker Desktop with Ollama running.
set -eu
image=project-lens:v2.10.0-ocr
case "${1:-}" in
  check)
    docker info >/dev/null
    docker build --target ocr -t "$image" .
    docker run --rm -i --network none -e DOCUMENT_DIR=/tmp/library \
      "$image" python - --smoke < benchmark_ocr.py
    LENS_IMAGE_TAG=v2.10.0 sh docker-v28.sh check
    docker run --rm -i --network none project-lens:v2.10.0 python - < smoke_v210.py
    echo "PASS v2.10.0 OCR, standard and neural checks"
    ;;
  start)
    docker run --rm --name project-lens-v210 -p 127.0.0.1:8010:8000 \
      -v lens-v210-data:/app/data -e DOCUMENT_DIR=/app/data/library \
      -e CHROMA_DIR=/app/data/chroma -e EMBED_MODEL=embeddinggemma \
      -e OLLAMA_URL=http://host.docker.internal:11434 -e CHAT_MODEL=qwen2.5:7b "$image"
    ;;
  *) echo 'Usage: sh docker-v210.sh check|start' >&2; exit 2 ;;
esac
