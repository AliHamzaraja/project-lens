# Project Lens v2.5.0 — Retrieval benchmarks and citation checks

## Draft release notes

Project Lens now favors sentence endings when splitting long pages. Coverage ranking is the default for multi-PDF search. Fixed windows and baseline ordering remain available for comparison. An optional local cross-encoder can rerank candidate passages.

The app checks for mismatched document citations, distinguishes preliminary from final counts in supported questions, and can retry an appointment answer that cites a shortlist. For some questions about conflicting explanations, it selects a separate source excerpt from each report.

On the [development benchmark](BENCHMARK.md#v25-development-results), the Qwen pipeline matched 30 generated answers and two excerpts out of 32 answerable questions. Llama matched 14 generated answers and seven excerpts. Both declined eight unsupported questions. These examples informed development. Independent evaluation is still needed.

### Upgrading

Keep the existing library and Chroma directory. Stop the previous process before starting another one against the same storage. Rebuild the Docker image if using Docker. Opening a saved PDF for search may regenerate its embeddings when passage boundaries change. Set `LENS_CHUNKS=fixed` before startup to restore fixed windows.

## Maintainer checklist

- [ ] Review the staged diff and exclude local databases, private PDFs, environment files and raw run exports.
- [ ] Run the unit tests and both benchmark commands in [BENCHMARK.md](BENCHMARK.md#v25-development-results). Inspect citations and abstentions, including Q5, Q18, Q19, Q20 and Q31.
- [ ] Smoke-test the Docker build with separate test storage. Upload a long PDF, restart, reopen it, check a page link and confirm saved comparisons survive.
- [ ] Check a fresh pair of documents with overlapping facts. Record failures separately from development scores.
- [ ] Push the feature branch, check CI and review the changes before merging into main.
- [ ] Verify the merged commit and CI on main. Confirm the version is unused before creating and pushing the annotated tag.
- [ ] Publish the GitHub release from that tag using the notes above. Verify the release page and README links before starting the next version.
