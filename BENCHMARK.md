# Project Lens retrieval benchmark

Run from a checkout with the development tests and requirements installed. The original suite builds three synthetic four-page PDFs in memory using the test fixture. It disables the document library and Chroma for its own process. No server or PDF upload is required. The app never loads the benchmark answers.

## v2.5 development results

Run from the repository root with Ollama running and all three models installed.

```bash
EMBED_MODEL=embeddinggemma LENS_RANK=coverage LENS_CHUNKS=sentence python benchmark.py --suite hard --models --output /tmp/lens-v25-hard.json
python benchmark.py --rescore /tmp/lens-v25-hard.json
```

The recorded run used four synthetic reports and 40 questions. The top three distinct pages included every required page for all 32 answerable questions. A relevant page ranked first on 23 of 32. Recall@3 was 1.0000, MRR@3 was 0.8542 and Precision@3 was 0.4167. The 40 required pages across 96 slots set a precision ceiling of 0.4167 on these cases. Median search time was 17.785 ms, excluding indexing and generation.

| Pipeline | Generated matches | Exact excerpt matches | Combined | Answerable abstentions |
| --- | ---: | ---: | ---: | ---: |
| Qwen 2.5 7B | 30 | 2 | 32/32 | 0 |
| Llama 3.2 3B | 14 | 7 | 21/32 | 4 |

Both pipelines declined all eight unsupported questions after retrieval returned passages. None were skipped before generation. One Llama comparison still needed attribution review.

### Changes observed across runs

- Q5 and Q18 named the right appointee but cited a shortlist. After one retry each, Qwen cited only Harbor page 6. The passage numbers differ because the retrieved order differs.
- Q19 required a certified count. Qwen retried and cited Harbor page 4. Q20 correctly used River page 3 for the same number before correction.
- Q3 and Q31 contributed the two Qwen excerpt matches. On Q31 each model selected the confirmed cause from each report separately.

These are regression results on examples that informed development. The checks look for expected terms, citations and selected details. They cannot validate every claim or establish accuracy on independent data. Keep new evaluation documents separate from tuning and review outputs against the sources. Earlier tables below describe earlier configurations.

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

- LENS_CHUNKS=sentence looks for sentence endings between words 140 and 180, retaining 30 overlapping words. Sentence mode is the default. Set LENS_CHUNKS=fixed for the old behavior. See [long-page results](CHUNKING.md). Use long documents for comparison because these short pages cannot measure this change.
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

The coverage run logged unsupported_number_or_quote on both attempts for the June comparison. The export does not retain rejected drafts, so the failing detail is unknown. Eight single-file Llama excerpts followed missing citations. The retry now requests values as printed with a citation per file. For direct comparisons after a second number or quotation failure, the app can display one matching source sentence per file. Ambiguous or incomplete evidence stays unanswered. Score these as excerpts separately from generated prose. This checks text and term matches, not the semantic association of every number with a date. In the subsequent live run Llama generated a supported comparison on the second attempt. Its 12 generated matches plus eight excerpt matches covered all 20 answerable cases. Qwen retained 20 generated matches. The other 23 cases were unchanged.

## Hard retrieval suite

Use `--suite hard` for 40 independent questions on four synthetic eight-page reports. The original 24 cases remain the default. Both suites use one passage per page. This is a development test of ranking, with no long-page chunking claims. Cases cover 16 single-report lookups, eight lookups with a competing report, eight two-report comparisons and eight unsupported requests. The benchmark alone reads the answer keys.

With Ollama running, measure retrieval without chat generation.

```bash
EMBED_MODEL=embeddinggemma LENS_RANK=baseline python benchmark.py --suite hard --output /tmp/lens-hard-baseline.json
EMBED_MODEL=embeddinggemma LENS_RANK=coverage python benchmark.py --suite hard --output /tmp/lens-hard-coverage.json
```

Repeat with --reverse and separate output paths to test ordering. Use --models to measure answer behavior separately. Use --rescore with a saved file to replay its suite. Older reports default to the original suite.

### Offline keyword results

| Order | Ranking | Recall@3 | Precision@3 | MRR@3 | Relevant first | All required pages in top 3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Listed | Baseline | 0.9688 | 0.4062 | 0.7917 | 20/32 | 31/32 |
| Listed | Coverage | 1.0000 | 0.4167 | 0.8646 | 24/32 | 32/32 |
| Reversed | Baseline | 0.9688 | 0.4062 | 0.8854 | 26/32 | 31/32 |
| Reversed | Coverage | 1.0000 | 0.4167 | 0.8958 | 26/32 | 32/32 |

Relevant first counts questions with at least one correct first page. Full coverage requires every labeled page within K. With 40 required page matches over 96 slots, maximum Precision@3 is 0.4167. All eight unsupported prompts retrieved related material in all four runs. A retrieved passage alone does not establish that an answer exists. Evaluate abstention separately.

For a concrete failure, the query about the corrected June boarding count ranks the original count above the auditor's correction. Compare changes in top rank and full coverage alongside median_search_ms. Timing covers document search including query embedding and any reranking, excluding indexing and chat generation. The first search can include lazy initialization. Repeat runs on the same hardware. The optional cross mode considers up to ten candidates per file versus three for coverage, so the result measures the whole ranking pipeline.

## Attribution and citation review

For multi-page cases the answer patterns follow the target page order in the case file. The evaluator validates that each pattern appears on its own reference page. It compares each named report with the expected fact and checks local citations where present. Ambiguous clauses go to review and are excluded from strict matches. The checker uses simple clause and label rules. Shared end citations, pronouns and complex negation may require human review.

The citation_status field describes the page set. An exact set alone cannot establish correct attribution. extra_citation_matches counts answers with additional valid pages that otherwise pass term, attribution and numeric or quotation checks against the required pages. These remain outside combined_matches. Inspect extra_pages and attribution before crediting additional answers.

### Hard suite replay with EmbeddingGemma

| Strategy | MRR@3 | Full coverage at 3 | Qwen strict | Llama strict | Qwen extra citation matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coverage | 0.8542 | 32/32 | 28/32 | 19/32 | 1 |
| MiniLM | 0.9167 | 31/32 | 26/32 | 19/32 | 1 |

These are rescored saved outputs. Llama swapped the cancellation causes in question 28 under both strategies. Question 18 had an extra citation for Qwen. In question 36 both Llama runs returned a passenger count for a supplier question. Across eight unsupported questions Qwen declined eight and Llama declined seven for each strategy.

The runtime now retries explicit mismatches between document labels and citations. Supplier-identity excerpt recovery requires an explicit provider relationship and a matching topic. This conservative English heuristic may reject abbreviated, lowercase or indirect evidence. The runtime never uses benchmark answers. Run --models again to test generation changes. Rescoring alone cannot change a saved answer.

### Comparing confirmed causes

When a question asks what caused an event across reports and the retrieved
text mentions tentative or rejected explanations, the app selects evidence
separately for each PDF. It filters for candidate causal statements and asks
the model to check them against the retrieved context from that file. It
returns exact excerpts only if every file has a selection. Otherwise it
declines the comparison. Questions about initial suspicions or excluded
causes continue through the usual path.

The benchmark scores these selections as excerpts. It checks the quoted
text, source labels, required pages and expected terms. These checks cannot
prove that the model interpreted the evidence correctly. Inspect the answer
and its context, especially when a correction is on a separate page or the
report covers several incidents. Wording outside the supported patterns
can lead to a missed answer.

### Repeated counts in different reporting stages

When a multi-PDF question asks which report has a particular integer and
the retrieved sentences label that number as both preliminary and final,
the app checks the cited passage against the requested stage and month.
For example, an original count can match another report's corrected count.
A failed check gets one retry using the matching sentences with their
original source IDs. Ambiguous matches or repeated failures lead to abstention.

This narrow check groups draft and original language together, and treats
corrected and certified counts as final. It does not verify every metric,
resolve multiple figures in a sentence or handle amounts, decimals and
percentages. Review the cited passages before relying on an answer.

### Appointment citation retries

For a single permanent appointment, an answer can name the right person
while citing only the shortlist or including an extra candidate passage.
When a candidate citation and one distinct appointment sentence in the
same PDF support a retry, the app asks the model to check the appointment
passage alone. It retains the original source IDs and checks that the
retried answer keeps the shared name and cites only that passage.
The retry is limited to recognizable two-word capitalized names and
explicit appointment language. It cannot establish role identity in
all documents. Inspect the passages for ambiguous roles and names.
