#!/bin/sh
# Docker Desktop on macOS. Run from the project root.
set -eu
case "${1:-}" in
  check|start) ;;
  *) echo "Usage: sh docker-v27.sh check|start" >&2; exit 2 ;;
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
stage=$(mktemp -d /tmp/lens-v27.XXXXXXXX)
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
standard=project-lens:v2.7.0
neural=project-lens:v2.7.0-neural
run_neural() {
  docker run --rm -i --mount "type=bind,src=$root,dst=/model,readonly" \
    -e RERANK_MODEL=/model -e OLLAMA_URL=http://host.docker.internal:11434 \
    -e EMBED_MODEL=embeddinggemma -e CHAT_MODEL=qwen2.5:7b "$@"
}
if [ "$1" = check ]; then
  docker build --target standard -t "$standard" .
  docker run --rm -i --network none "$standard" python - standard < smoke_v27.py
  docker build --target neural -t "$neural" .
  run_neural "$neural" python - neural < smoke_v27.py
else
  run_neural --name project-lens-v27 -p 127.0.0.1:8006:8000 \
    -v lens-v27-data:/app/data -e DOCUMENT_DIR=/app/data/library \
    -e CHROMA_DIR=/app/data/chroma "$neural"
fi
