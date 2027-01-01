# Query embedding cache benchmark

Run in a separate process with Ollama serving embeddinggemma and RERANK_MODEL pointing to a local MiniLM snapshot.

```sh
python benchmark_cache.py --rounds 4 --output /tmp/lens-cache-v28.json
```

Use --rank coverage to run without MiniLM. Keep other Ollama activity low. The script uses FastAPI TestClient and synthetic PDFs in memory. It does not need a running Project Lens server. Generation is disabled.

## Reading the report

- The first request is reported separately. PDF construction and embedding setup have already happened. This request can include initial reranker loading and is excluded from the percentiles.
- Each round shuffles the 40 hard-suite questions with a reproducible random sequence. Each question searches its report pair (River and Harbor or Summit and Valley) so that even single-report questions exercise the group embedding path. This changes the search scope for those questions. This experiment measures caching and evidence stability, not benchmark answer accuracy.
- The two arms use the same question order and alternate which runs first. Each starts with an empty query cache. The unique pass fills the enabled cache and the repeat pass replays the same order. The expected 100% repeat hit rate depends on the set fitting within 64 entries. It does not estimate typical user behavior.
- P50 and P95 use nearest rank across pooled requests. Retrieval excludes ranking. Total is the server trace time, including overhead. Paired savings subtract cache-on retrieval time from cache-off time for each matched question and round. Positive values mean faster with caching.
- The report contains question numbers and digests of ordered document IDs, pages and passage text. Unexpected cache states or evidence changes produce a nonzero exit after writing the report. HTTP errors stop the run immediately. Inspect both timings and failures before interpreting results.
