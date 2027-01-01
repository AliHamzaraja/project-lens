# Comparing local cross-encoder ranking

Use the rag-rerank environment with sentence-transformers installed, a trusted local single-score cross-encoder directory and Ollama serving embeddinggemma. Use the same model checkpoint for repeat runs. No chat models or saved documents are needed.

```bash
python -c "import sentence_transformers as st; print(st.__version__)"
echo "$RERANK_MODEL"
python benchmark_rerank.py --rounds 3 --output /tmp/lens-rerank.json
```

If RERANK_MODEL is unset, pass `--model /absolute/path/to/local/model` to the benchmark. Use a directory containing config.json, tokenizer and model weights. Loading is local only and uses CPU. The default run takes one round. To check the smaller suite, add `--suite original` and use a separate output path.

| Run | Candidates per PDF | Ordering |
| --- | ---: | --- |
| coverage | Up to 3 | Existing hybrid order within each file and coverage across files |
| cross3 | Up to 3 | Same shortlist rescored with the local model |
| cross10 | Up to 10 | Existing production cross-encoder mode |

All runs use TF-IDF, EmbeddingGemma by default, weighted fusion and sentence chunks. Table focus and group selection rules stay active. The model may skip scoring when fewer than two candidates exist. Cross3 truncates the larger list before scoring. It is a benchmark-only control. Cross10 can see more candidates only when enough chunks meet the existing filters.

## Reading the report

- Compare coverage with cross3 to isolate ranking, then compare cross3 with cross10 to assess extra candidates. Check coverage against cross10 for the overall effect.
- MRR@3 measures the first relevant page. Binary nDCG@3 rewards all required pages, with higher credit near the top. Both use answerable cases. Review all_pages@3 and the lost and gained page IDs before deciding whether to change defaults.
- The changes section compares the first round. Repeats require stable top-three page lists. Question numbers are one-based. Unsupported cases contribute to latency and no-hit counts, never answer accuracy.
- Model warm-up and document indexing precede search timing. Median and nearest-rank P95 pool search times across all rounds, including query embedding. Three rounds rotate the execution order. They repeat the same 40 hard cases, yielding 360 searches and 40 distinct questions.

The earlier MiniLM replay in BENCHMARK.md reported a better first rank but full coverage on only 31 of 32 answerable questions. Use a fresh run to check whether that trade-off persists. This experiment measures retrieval, without scoring generated answers or changing the app defaults.
