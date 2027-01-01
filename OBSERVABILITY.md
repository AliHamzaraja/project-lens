# Inspecting PDF requests in Project Lens v2.8

## Inspect a PDF request

Start the app as usual and select a PDF. Ask a question, then open **Last PDF request** under Retrieval settings. The panel updates after Ask and Compare requests with PDF settings. It clears the current detail when switching sources. It shows live requests only. Opening an old conversation does not replay a trace.

The request ID links the response to an optional server log. The X-Lens-Trace response header covers POST /ask, /chat and /compare. The panel shows the most recent PDF search and the nearest-rank P50 and P95 for up to 50 successful PDF searches across selections and modes on this page. Reload to reset. Small samples and mixed configurations are for debugging only. The dashboard measures latency, not answer quality.

- Total measures server time until response headers, including validation, loading and database operations. It excludes browser rendering and network transfer.
- Retrieval measures the search call minus ranking. It includes query embedding, fusion and any final group processing.
- Ranking measures the second-stage ordering call, including model loading and lock wait where applicable.
- Generation measures the answer pipeline call including validation inside generate, or parallel model wall time for Compare. A dash means that stage did not run. Deterministic answers can skip generation.
- The panel lists up to eight retrieved passages in final order. Group numbers follow the matching PDFs in search order. Initial rank is within a group. The first score is the search score. The ranking score is term overlap for coverage or a cross-encoder score for neural ranking. A focused match can take priority. Coverage preserves within-document order and balances groups. Evidence-aware rules can promote a confirmed cause. Scores are not confidence probabilities. A retrieved passage need not be cited.

## Optional settings

Both options default to off. For a local test with Ollama running, use a fresh server process from the project root.

```sh
LENS_TRACE_LOG=1 LENS_QUERY_CACHE=1 EMBED_MODEL=embeddinggemma CHAT_MODEL=qwen2.5:7b python -m uvicorn app:app --host 127.0.0.1 --port 8007
```

Upload a PDF and ask the same explicit question twice. For a dense search that reaches the embedding stage, the cache should show miss then hit. Change the question and check for a miss. No speedup is guaranteed. With Docker, pass the two LENS variables using docker run -e for each variable.

- LENS_TRACE_LOG=1 writes trace metadata via uvicorn.error. It omits questions, names of PDFs, IDs of documents, answers and passage text. Page numbers and ranking scores are included. This setting does not control other logs.
- LENS_QUERY_CACHE=1 retains up to 64 exact query strings and vectors in process memory, shared across sessions. The cache key includes the provider and model. It never caches retrieved passages or answers. Deleting a chat does not clear the cache. Restart the process to clear it or after replacing an embedding model. Leave caching disabled for sensitive questions.
- Existing chat storage is unchanged. Traces are not added to saved messages or exports.

## Offline evaluation

Run from the repository root with the default environment and installed requirements.

```sh
python -m unittest
node --test ask_context.test.cjs
node benchmark_memory.cjs --output /tmp/memory.json
python benchmark_lexical.py --output /tmp/lexical.json
python check_quality.py /tmp/lexical.json /tmp/memory.json
```

The GitHub Actions workflow runs these checks on pushes and pull requests. The hard suite has 32 answerable and eight unsupported cases. The checks require Recall@3 of 1.0 and MRR@3 of at least 0.8646 for TF-IDF and 0.8542 for BM25. All memory cases must pass with at least 38 cases. Review thresholds when intentionally revising the suite. These tests do not evaluate live generation or deploy an image.

## Docker checks on macOS

Start Docker Desktop and Ollama. Install embeddinggemma for retrieval and qwen2.5:7b for interactive chat. Set RERANK_MODEL to your local cross-encoder/ms-marco-MiniLM-L6-v2 snapshot directory if it differs from the default in the script.

From the project root, run `sh docker-v28.sh check`. This builds local images `project-lens:v2.8.0` and `project-lens:v2.8.0-neural`. Keep smoke_v27.py in the checkout because smoke_v28.py reuses its PDF fixture and checks.

The standard test runs offline with the cache off. The neural test uses host Ollama for embeddings and MiniLM in the container. Both verify that trace logs match response headers, request IDs change, timings are valid and passage order stays stable. The neural test also requires a miss followed by a hit. These checks use synthetic data and skip answer generation.

After the builds, run `sh docker-v28.sh start` to open a neural session at http://127.0.0.1:8008. This helper enables the query cache and stores documents and indexes in the separate lens-v28-data volume. Trace logging is enabled during checks only. Stop the foreground container with Ctrl+C.
