# Project Lens retrieval benchmark

Run from a checkout with the development tests and requirements installed. The command builds three synthetic four-page PDFs in memory using the test fixture. It disables the document library and Chroma for its own process. No server or PDF upload is required. The app never loads the benchmark answers.

## Reproduce the offline comparison

```bash
unset EMBED_MODEL DOCUMENT_DIR CHROMA_DIR LENS_CHUNKS
LENS_RANK=baseline python benchmark.py --output /tmp/baseline.json
LENS_RANK=coverage python benchmark.py --output /tmp/coverage.json
LENS_RANK=baseline python benchmark.py --reverse
LENS_RANK=coverage python benchmark.py --reverse
```

Each case lists selected files, a question, expected file/page IDs and expected answer patterns. The harness uses the production PDF parser, search and group ranking. It substitutes deterministic IDs for random library keys. Reversing the order tests sensitivity to those keys.

| Keyword search | Recall@3 | Precision@3 | MRR@3 |
| --- | ---: | ---: | ---: |
| v2.4 order | 0.950 | 0.3833 | 0.850 |
| Coverage | 0.950 | 0.3833 | 0.950 |
| v2.4 order reversed | 0.950 | 0.3833 | 0.875 |
| Coverage reversed | 0.950 | 0.3833 | 0.950 |

The 20 answerable questions include four that require two pages. Count each distinct file/page once. Average the fraction of required pages retrieved, the number of correct pages divided by K (empty slots count as misses), and the reciprocal rank of the first relevant page (zero for a miss). Use --k to change the cutoff. Precision has a ceiling of 0.4 at K=3 on this set. Four unsupported questions are tracked separately. Both methods returned no hits for two of them.

Coverage sorts each round of PDF candidates by distinct question terms found in the text, preserving focused evidence and within-file ordering. This fixes four first-place misses on the original order. The paraphrase about weekend supervision still misses. Generic word overlap still retrieves text for a gold medal and a grant amount. Treat these as development results. Validate on new documents before making general performance claims.

## Evaluate local models

With Ollama running, use the same embedding model in each run.

```bash
EMBED_MODEL=embeddinggemma LENS_RANK=baseline python benchmark.py --models --output /tmp/lens-before.json
EMBED_MODEL=embeddinggemma LENS_RANK=coverage python benchmark.py --models --output /tmp/lens-after.json
```

Both models receive the same hits per case. Inspect the JSON rows for answers, retrieval misses, skipped questions, and abstentions. Expected terms count generated answers containing every required pattern. Citation checks require the exact expected page set plus the app's numeric and quote checks. These are diagnostic counts out of 20. A response can contain the right words and reverse the roles. Review claims manually for accuracy and faithfulness. Check unsupported cases separately for false answers. The benchmark calls the generation pipeline directly and excludes UI timings and history.

## Optional experiments

- LENS_CHUNKS=sentence looks for sentence endings between words 140 and 180, retaining 30 overlapping words. Fixed windows remain the default. Use long documents for comparison because these short pages cannot measure this change.
- LENS_RANK=cross uses a local single-score sentence-transformers CrossEncoder, up to ten eligible candidates per PDF, returning up to three per file before the group cap. Use a separate environment with requirements.txt and sentence-transformers installed. Set RERANK_MODEL to a trusted local model directory. The standard Docker image omits these optional weights and dependencies. Loading failures return an error when scoring is needed. Test the weights separately before enabling this mode.
- LENS_RANK=baseline with fixed chunks reproduces the previous ordering. Coverage is the development default. Restart the application after changing environment settings.

## Reviewing saved model reports

Run `python benchmark.py --rescore /tmp/lens-after.json` with the same benchmark cases. Replay assumes the original fixture pages and one hit per page. Use a different --output path to save the new report. Original reports omit rejection reasons. New live runs retain reason, retry_reason and attempts where available.

Generated answers must pass both the term and citation checks for generated_both. The separate excerpt_matches count requires the expected terms inside an exact excerpt on the expected cited page. Other excerpt formats require manual review. combined_matches adds those two counts. These are pipeline diagnostics, not model accuracy.

### Development run with EmbeddingGemma and fixed chunks

| Model and ordering | Generated passing both | Matching excerpts | Answerable abstentions | Combined |
| --- | ---: | ---: | ---: | ---: |
| Qwen 2.5 7B baseline | 20 | 0 | 0 | 20/20 |
| Qwen 2.5 7B coverage | 20 | 0 | 0 | 20/20 |
| Llama 3.2 3B baseline | 10 | 8 | 2 | 18/20 |
| Llama 3.2 3B coverage | 11 | 8 | 1 | 19/20 |

MRR@3 rose from 0.90 to 1.00 while Recall@3 stayed at 1.00 and Precision@3 at 0.40. Both runs skipped two unsupported questions before generation. Both pipelines declined the other two. The South opening delay received a supported answer after ranking changed. The June deliveries comparison still received no answer from the Llama pipeline despite both required pages being present. The saved outputs cannot distinguish a model refusal from a validation failure. This small development set does not establish performance on unseen files.

### Follow-up diagnostics

The coverage run logged unsupported_number_or_quote on both attempts for the June comparison. The export does not retain rejected drafts, so the failing detail is unknown. Eight single-file Llama excerpts followed missing citations. The retry now requests values as printed with a citation per file. For direct comparisons after a second number or quotation failure, the app can display one matching source sentence per file. Ambiguous or incomplete evidence stays unanswered. Score these as excerpts separately from generated prose. This checks text and term matches, not the semantic association of every number with a date. Live post-change results remain pending.
