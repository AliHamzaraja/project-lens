# Millhaven table evaluation | v2.3 development

## Before table extraction

The December 26 comparison used the three-page fictional Millhaven audit, 12 questions, hybrid retrieval with EmbeddingGemma and two local Ollama models. Both saw the same retrieved text per question. The CSV had no manual ratings. These are manual judgments of the displayed outcomes, including fallbacks. They are not standalone model benchmarks.

| Measure | Qwen 2.5 7B | Llama 3.2 3B |
| --- | ---: | ---: |
| Fully correct | 9/12 | 3/12 |
| Partial | 1 | 1 |
| Wrong or unanswered | 2 | 8 |
| Retried | 1 | 9 |
| Mean model time including retries | 1.15 s | 1.16 s |

| Question topic | Qwen | Llama |
| --- | --- | --- |
| Recording and public feed | Correct | Unanswered |
| Delay | Partial, unsupported timing | Unanswered |
| Leadership handover | Correct | Correct excerpt |
| Cleaned count | Correct | Unanswered |
| Rejection difference | Citation mismatch | Citation mismatch |
| Combined rejections | Correct | Correct |
| Percent change | Correct | Citation mismatch |
| Unresolved West retests | Wrong column | Partial, unlabeled row |
| Replacement approval | Correct | Unanswered |
| April totals | Correct | Unanswered |
| Cause of rejection | Correct | Accepted refusal |
| Sensor cost | Correct refusal | Correct refusal |

Full credit includes an exact excerpt that answers the question or a refusal where no cause or price was established. A citation mismatch does not establish a math error. In particular, the validation checks source ID before result. A correct first passage did not guarantee correct interpretation.

## Change under test

Previously the raw page string contained "Still unresolved 6 9". Qwen answered 6 even though that number belonged to East. The parser now groups positioned text on a page by baseline and aligned column starts. Source cards show reconstructed rows alongside the original passage. Both models receive the same labeled rows. For a unique supported count lookup, Ask can show a cell without chat generation. Compare still calls both models and checks the number against the selected cell. A retry excerpt is scored separately from generated prose.

Re-upload the original file after restarting. Repeat the same 12 questions with the same models, record retries, outcome reasons, model seconds and page citations, and rate each answer before exporting. Check West and East individually, then reverse the column order in a new fixture. Keep arithmetic, delays and unanswerable questions as controls. See [the mixed benchmark](EVALUATION.md) for live results.

## Limits

Only simple horizontal text tables with a label column, two or more value columns and at least two aligned rows qualify. Single-line numeric and some date cells are supported. Recognition depends on PDF text positions and extraction order. Ambiguous labels, merged cells, scans, rotated content, wrapped rows and irregular layouts may fall back to ordinary text. The direct count check requires matching row and column terms. It does not verify other claims or solve general table arithmetic. Always check reconstructed tables against the linked page.

## Six-question baseline after table extraction, before structured responses

The follow-up used just the three retest rows and two columns on page 3. These scores are not directly comparable with the original 12 mixed questions. All six cell lookups selected the correct evidence.

| Model | Verified answers | Retries | Mean seconds | No verified answer |
| --- | ---: | ---: | ---: | --- |
| Qwen 2.5 7B | 4/6 | 2 | 0.705 | East unresolved, East passed |
| Llama 3.2 3B | 5/6 | 1 | 0.525 | West unresolved |

All three failures had table_mismatch followed by citation_retry. That output cannot distinguish bad formatting from a wrong value. No incorrect number was displayed.

## Structured comparison change

For an unambiguous count cell, both models now receive the labelled grid without the duplicate flattened row. Each returns integer answer and source fields. Source means passage ID, not PDF page. A zero answer with a valid citation is a real count. Two zeros signal abstention. The response schema contains no expected cell value. Ask continues to use direct extraction.

Review retry_reason and outcome_reason in each export. A wrong_cell_value means a count differed from the selected cell. A wrong_table_source means a valid passage ID did not identify the target cell. An invalid_source_id is outside the allowed choices or paired with an inconsistent abstention. An invalid_format means malformed JSON or incorrect fields or types. A retry uses the same schema once. A cell_verified outcome checks the number and citation, but cannot prove which reasoning the model used.

Repeat the same six questions with the same PDF and models. Record final verified counts, retries, and mean response time. The automatic trial is reported below.

## Structured responses with model-selected citations

On the same six questions, Qwen verified 6/6 with two retries and a mean of 0.824 seconds. Llama verified 1/6 with five retries and a mean of 0.694 seconds. All five Llama failures were wrong_table_source. The rejected values and source IDs were not recorded, so we cannot infer whether the counts were right or whether Llama confused page and passage numbers.

## Automatic vs. model-selected citations

The web comparison defaults to Automatic. For a unique integer lookup, both models see the same retrieved grids and return an integer. A response of -1 declines the question. Zero remains a valid count. The backend checks the row, column and value before attaching a passage ID. It never replaces an incorrect value. This measures count extraction with assisted citation.

Select Model selects to repeat the independent benchmark. Each model must return both the integer and the supporting passage ID. The /compare API keeps this behavior when table_citation is omitted. Pass "auto" for assisted citation or "model" for independent citation. Supported arithmetic uses the same selector with a separate scorecard.

To reproduce, run the same six questions in both modes on one PDF. Export once. Group rows by table_citation_mode (auto, model, not_applicable). citation_assigned_by is backend or model for verified cells, blank otherwise. Check the answer and cited page, count failures in the denominator and report retries separately. Do not combine assisted and independent citation scores. Repeat the original twelve-question set as a separate regression run. The first automatic table run verified 5/6 for Qwen (no retries, one abstention) and 6/6 for Llama (one retry). Mean times were 0.519 and 0.343 seconds respectively. This run measured assisted extraction only.
