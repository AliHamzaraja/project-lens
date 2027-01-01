# Project Lens v2.8.0 — RAG Observability and Performance Optimization

Expand **Last PDF request** after a PDF search to see which pages came back and where the server spent its time. The panel shows retrieval, ranking and generation timings, plus median and P95 latency for up to 50 successful requests on the page.

## Changes

- Match a request ID from the browser to optional server logs with `LENS_TRACE_LOG=1`. Trace metadata omits questions, answers, PDF names and passage text.
- Reuse query embeddings with `LENS_QUERY_CACHE=1`. Each process retains up to 64 exact questions and vectors across sessions. Restart the process to clear them. The app still searches the selected PDFs on each request.
- Run offline retrieval and conversational memory checks on pushes and pull requests. Docker smoke tests cover the standard and neural images.

## Performance

Across 640 timed requests on a Mac, median retrieval latency for repeated questions fell from 18.802 ms to 0.510 ms. P95 fell from 22.296 ms to 0.639 ms. All 160 cached repeats hit and every evidence comparison preserved passage content and order.

The 40-question workload fit in the cache. First-time queries saw little difference. The benchmark excluded answer generation, so these figures describe retrieval performance only.

[Benchmark results](https://github.com/AliHamzaraja/project-lens/blob/v2.8.0/CACHE_BENCHMARK.md) · [Setup and Docker checks](https://github.com/AliHamzaraja/project-lens/blob/v2.8.0/OBSERVABILITY.md) · [Full changelog](https://github.com/AliHamzaraja/project-lens/compare/v2.7.0...v2.8.0)
