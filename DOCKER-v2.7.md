# Running v2.7 on Docker Desktop for Mac

Build from the repository root. The default Docker target is standard and does not install PyTorch. Both targets run as user 10001. Ollama stays on the host.

## Standard image

```sh
docker build --target standard -t project-lens:v2.7.0 .
docker run --rm -i --network none project-lens:v2.7.0 python - standard < smoke_v27.py
```

Use the [README](README.md#quick-start) launch commands for the standard image. For an existing Docker library retain the original volume name and directory variables. Stop its current server before reusing the volume.

## Optional neural image

Start Docker Desktop and Ollama. The check requires the embeddinggemma model and a cached cross-encoder/ms-marco-MiniLM-L6-v2 snapshot. From an environment with huggingface_hub installed, locate the cached snapshot without downloading weights.

```sh
export RERANK_MODEL="$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('cross-encoder/ms-marco-MiniLM-L6-v2', local_files_only=True))")"
sh docker-v27.sh check
sh docker-v27.sh start
```

The first command is optional if the default snapshot in the script exists. The check builds both targets. It sends an in-memory two-page PDF through the FastAPI test client, verifies unsupported neural requests on standard, and exercises BM25, RRF, cross-encoder and evidence-aware retrieval on neural. No chat generation or persistent application library is needed for these checks. Building the images requires network access. Neural inference loads local weights offline.

The start command runs the neural image at [localhost:8006](http://127.0.0.1:8006) with a dedicated volume named `lens-v27-data`. It starts with a fresh library on first use. Press Ctrl+C to stop. The volume persists. To verify persistence, upload a PDF, save a chat, restart with the same command, and reopen the PDF. For chat and comparison, install qwen2.5:7b and llama3.2:3b in host Ollama.

The launcher copies the MiniLM weights, configuration and tokenizer into a private temporary directory under /tmp. It follows cache symlinks and sets read permissions on the copies only. Docker mounts the model subdirectory read-only at /model. The launcher removes the temporary files on normal exit. Allow Docker Desktop to share /tmp. The original cache stays unchanged.

The neural check first runs MiniLM directly on two passages so load and scoring errors include the Python traceback. PASS MiniLM scoring confirms this step. Wait for PASS neural to confirm the API tests too. For embedding errors, check that Ollama serves embeddinggemma through host.docker.internal.
