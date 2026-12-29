# Long-page retrieval test

From the repository root, run both splitters on identical in-memory PDFs.

```bash
EMBED_MODEL=embeddinggemma LENS_RANK=coverage python benchmark_chunks.py --output /tmp/lens-chunks.json
```

For keyword search alone, run `env -u EMBED_MODEL LENS_RANK=coverage python benchmark_chunks.py`.
The script disables library and vector storage before importing the app.
It uses the test PDF helper and checks that extracted chunks match the intended text.
It does not invoke either chat model.

Two synthetic reports each contain four questions and 22 text blocks. Rotating the
blocks gives 22 placements of each question's evidence, or 176 paired trials.
These are eight unique questions. The experiment measures sensitivity to placement.
It cannot estimate answer accuracy on unseen documents or evaluate page layout.

Both splitters use a 30-word overlap. Fixed windows take up to 180 words.
Sentence mode looks for punctuation between words 140 and 180 before falling
back to the fixed boundary. This can still split a sentence or a multi-sentence fact.

- **chunks** counts all indexed passages across the 44 PDF variants.
- **intact** counts trials where a single indexed passage contains the entire annotated span.
- **first** and **top3** count trials where the first hit or any of the first three hits contains that complete span.
- **gained** and **lost** count top-three successes unique to sentence mode and fixed mode, respectively.

Inspect the saved rows for the question, placement, evidence and returned text.
A partial span can still support an answer. Review differences before changing defaults.

## Development results with EmbeddingGemma and Coverage

| Method | Indexed passages | Intact evidence | First hit | Top three |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 132 | 172/176 | 171/176 | 172/176 |
| Sentence | 132 | 176/176 | 176/176 | 176/176 |

Sentence mode gained four top-three matches and lost none in this run.
The app now uses sentence mode by default. Set `LENS_CHUNKS=fixed` and restart
to reproduce the previous boundaries. If sentence mode exceeds 500 passages
or 12,000 characters per passage, the app retries that PDF with fixed windows
under the same limits. The tests exercise this fallback separately.
