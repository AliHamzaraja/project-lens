#!/bin/sh
# Docker Desktop on macOS. Run from the project root.
set -eu
case "${1:-}" in
  check|start) ;;
  *) echo "Usage: sh docker-v28.sh check|start" >&2; exit 2 ;;
esac
snapshot=${RERANK_MODEL:-"$HOME/.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L6-v2/snapshots/233902d25c440f23af6f7d6e94d2946bac0bee0a"}
for f in config.json model.safetensors tokenizer.json; do
  if [ ! -r "$snapshot/$f" ]; then
    echo "Missing $snapshot/$f. Set RERANK_MODEL to the local MiniLM snapshot." >&2
    exit 1
  fi
done
snapshot=$(cd "$snapshot" && pwd -P)
# Copy only MiniLM assets. Resolve cache links without changing host permissions.
stage=$(mktemp -d /tmp/lens-v28.XXXXXXXX)
trap 'rm -rf "$stage"' EXIT
trap 'exit 1' HUP INT TERM
root="$stage/model"
mkdir "$root"
chmod 755 "$root"
for f in config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt added_tokens.json; do
  if [ -f "$snapshot/$f" ]; then
    cp -L "$snapshot/$f" "$root/$f"
    chmod 644 "$root/$f"
  fi
done
standard=project-lens:${LENS_IMAGE_TAG:-v2.8.0}
neural=$standard-neural
run_neural() {
  docker run --rm -i --mount "type=bind,src=$root,dst=/model,readonly" \
    -e RERANK_MODEL=/model -e OLLAMA_URL=http://host.docker.internal:11434 \
    -e LENS_QUERY_CACHE=1 -e EMBED_MODEL=embeddinggemma -e CHAT_MODEL=qwen2.5:7b "$@"
}
if [ "$1" = check ]; then
  docker build --target standard -t "$standard" .
  docker run --rm -i --network none -e LENS_TRACE_LOG=1 --mount "type=bind,src=$PWD/smoke_v27.py,dst=/app/smoke_v27.py,readonly" "$standard" python - standard < smoke_v28.py
  docker build --target neural -t "$neural" .
  run_neural -e LENS_TRACE_LOG=1 --mount "type=bind,src=$PWD/smoke_v27.py,dst=/app/smoke_v27.py,readonly" "$neural" python - neural < smoke_v28.py
else
  run_neural --name project-lens-v28 -p 127.0.0.1:8008:8000 \
    -v lens-v28-data:/app/data -e DOCUMENT_DIR=/app/data/library \
    -e CHROMA_DIR=/app/data/chroma "$neural"
fi
