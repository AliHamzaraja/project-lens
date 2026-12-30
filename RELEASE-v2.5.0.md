# Project Lens v2.5.0 — Retrieval benchmarks and citation checks

## Draft release notes

Project Lens now favors sentence endings when splitting long pages. Coverage ranking is the default for multi-PDF search. Fixed windows and baseline ordering remain available for comparison. An optional local cross-encoder can rerank candidate passages.

The app checks for mismatched document citations, distinguishes preliminary from final counts in supported questions, and can retry an appointment answer that cites a shortlist. For some questions about conflicting explanations, it selects a separate source excerpt from each report.

On the [development benchmark](BENCHMARK.md#v25-development-results), the Qwen pipeline matched 30 generated answers and two excerpts out of 32 answerable questions. Llama matched 15 generated answers and seven excerpts. Both declined eight unsupported questions. These examples informed development. On two new synthetic reports the first review found 11/13 fully supported answers for Qwen and 5/13 for Llama. Both declined all three unsupported questions. Later runs reused the same evidence for debugging. See the [replay results and limitations](BENCHMARK.md#second-generation-replay-and-remaining-limitations).

For paired questions about interim roles, Project Lens can check the names against explicit appointments in each document. When an explanation cites the wrong page twice, the app can return a short, labeled excerpt if it finds a unique match. Review the cited passages, especially when reports share names or contain preliminary and corrected figures.

### Upgrading

Keep the existing library and Chroma directory. Stop the previous process before starting another one against the same storage. Rebuild the Docker image if using Docker. Opening a saved PDF for search may regenerate its embeddings when passage boundaries change. Set `LENS_CHUNKS=fixed` before startup to restore fixed windows.

## Maintainer checklist

- [ ] Review the staged diff and exclude local databases, private PDFs, environment files and raw run exports.
- [x] Run 195 unit tests on the patched checkout. Run and rescore the [40-question benchmark](BENCHMARK.md#v25-development-results) and review the seven-question replay.
- [ ] Rerun the tests on the final local checkout before pushing.
- [x] Confirm the PDF library and saved comparisons survive the Docker container replacement using the same test volume.
- [ ] Open a long PDF in RC4, ask a fresh question and verify that the source link opens the supporting page.
- [x] Check a fresh pair of documents with overlapping facts. Record failures separately from development scores.
- [ ] Push the feature branch, check CI and review the changes before merging into main.
- [ ] Verify the merged commit and CI on main. Confirm the version is unused before creating and pushing the annotated tag.
- [ ] Publish the GitHub release from that tag using the notes above. Verify the release page and README links before starting the next version.
