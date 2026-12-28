# Project Lens 2.4 development | Comparing local models

Use **Compare models** to ask Qwen 2.5 7B and Llama 3.2 3B the same questions. The server retrieves passages once per question and shares them in the same order. Both models generate independently. Python checks supported calculations and displays its reference separately. Each question stands alone.

1. Start Ollama with both models installed. If using hybrid search, also install embeddinggemma.
2. Upload a text PDF or choose the optional demo. Enter your own questions, one per line.
3. Click **Compare both**. Expand the shared passages and check each answer against its numbered evidence. Use Correct for a fully supported answer, Partial for a relevant but incomplete answer, and Incorrect for a wrong or unsupported claim. A refusal can be correct when the document lacks the answer.
4. Export CSV before refreshing or switching documents. The CSV includes source text, so check it before sharing. Clear results between experiments. Record model versions from ollama list and the test document version alongside your CSV.

## Two-document evaluation · December 27, 2026

The test uses the fictional Birch Loop pilot and Millhaven audit. The Phase 3 export included an earlier run of the management question. The final 12 questions produced 22 model responses and one no-match record. The unsupported budget question correctly stopped before generation. The following manual scores cover the 11 answerable questions.

| Phase 3 model | Correct | Partial | Wrong | Abstained |
| --- | ---: | ---: | ---: | ---: |
| Qwen 2.5 7B | 5 | 1 | 2 | 3 |
| Llama 3.2 3B | 1 | 0 | 0 | 10 |

Llama had five missing citations, two unsupported number or quote failures and three model abstentions. Qwen confused the public feed with first recording, used the accepted count instead of the cleaned count and applied one project's conclusion to both files.

### Evidence coverage

Score a question as covered only if every required file and page appears in its returned sources. B means Birch Loop, M means Millhaven. Page numbers count from one.

| Question | Required pages | Phase 3 hybrid | Phase 4 keyword replay |
| --- | --- | --- | --- |
| Causes of delays | B1, M1 | Miss | Covered |
| Interim and permanent leads | B1, M1 | Covered | Covered |
| Actual starts | B1, M1 | Covered | Covered |
| Delays in days | B1, M1 | Covered | Covered |
| Pending decisions | B2, M3 | Miss | Covered |
| Monthly boardings | B2 | Covered | Covered |
| Readings after cleanup | M2 | Covered | Covered |
| Unresolved retests | M3 | Covered | Covered |
| Unestablished conclusions | B2, M3 | Miss | Covered |
| Later departure and boardings | B2 | Covered | Covered |
| Replacement approval | M3 | Covered | Covered |
| Combined budget | None | No matches | No matches |

The Phase 3 export covered 8 of 11. A local Phase 4 keyword replay covered 11 of 11. Different retrieval settings prevent attributing that difference to the patch alone. These examples informed development and are not a held-out benchmark. Python returned April 10 and March 4/11 for actual starts, 7/0/7 elapsed days and 720 cleaned readings. No fresh live model accuracy is claimed.

To repeat, keep the original export. Select the same PDFs, use the same embedding and chat models and submit the 12 questions again. Export history and score only the newest batch. Inspect file, page and supporting text for each claim. Count retry success separately from first-attempt success. Repeat on unfamiliar documents before generalizing.

### Phase 4 live retest and targeted follow-up

The December 28 export has 11 answerable questions and one unsupported budget query. All required pages appeared in the hybrid results. Using the same manual rubric, Qwen had 7 fully correct answers and 4 abstentions. Llama had 4 correct answers, 1 wrong answer and 6 abstentions. Treat these results as observations on a small development set. The models themselves were not retrained.

Qwen retained the five previously correct answers, added delay causes and actual starts, and declined the cleaned count and limitations questions that it previously answered incorrectly. Its remaining failures were elapsed days (schedule mismatch), pending decisions (number or quote check), cleaned count and limitations (model abstention). The export does not preserve raw rejected replies, so the reason for a schedule mismatch cannot be narrowed to formatting or arithmetic. Llama cited both documents for a pending-decision question but invented an outcome and omitted one decision.

The follow-up isolates evidence per file for supported decision and uncertainty questions. Record exact excerpts as selections, score relevance manually and never credit a Python reference as a model answer. Compare both models again using the same 12 questions and the same automatic table citation setting. Check the latest batch only. Do not infer a new accuracy rate from mock responses or a replay.

## Millhaven regression test

Use the same three-page fictional Millhaven audit in both runs. These questions are manual evaluation material and are never loaded by the app.

```text
When did West first record readings and when did its public feed begin?
Why was the West installation delayed?
Who was the interim audit lead and who became permanent audit lead?
How many West readings remained after removing duplicates?
How many more rejections at West than East?
How many rejections at East and West combined?
What was the percentage change in rejections from East to West?
How many West retests remained unresolved?
Was the West controller replacement approved?
Did retesting change the April audit totals?
What caused the West rejections?
How much did each sensor cost?
```

The original manual review credited fully supported answers, useful excerpts that answered the whole question, and appropriate refusals. Partial answers earned no credit. The last two questions permit abstention because the cause and price were not established.

| Development run | Qwen correct | Llama correct | Retries, Qwen / Llama |
| --- | ---: | ---: | ---: |
| Before table extraction | 9/12 | 3/12 | 1 / 9 |
| Assisted table citations only | 10/12 | 7/12 | 3 / 5 |

The second export contained the previous six-question table trial too. Only the final 24 model rows were scored here. Mean times were 1.257 s for Qwen and 1.178 s for Llama. Both models failed the citation check for the difference and percentage change. The supplied numbers were not logged. These are small, reused examples and multiple changes separate the runs.

### Automatic arithmetic and table citations · December 26, 2026

The export contains 24 responses from one 12-question run with hybrid retrieval and EmbeddingGemma. The ratings column was blank. We scored the displayed outcomes against the audit using the same rubric as above. The selector applied to questions 5–8 only. The other eight questions followed the normal path. The export contains no separate model-selected run.

| Pipeline | Fully correct | Partial | Other misses | Retried | Mean model time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 2.5 7B | 12/12 | 0 | 0 | 0 | 1.041 s |
| Llama 3.2 3B | 8/12 | 1 | 3 | 4 | 1.054 s |

Across the two pipelines, 20/24 outcomes were correct, up from 17/24 in the preceding run. This is a descriptive comparison across development runs. It does not isolate the impact of the selector.

- Qwen answered the three calculations with 24, 120 and 50%. Llama returned 24 and 120. The validator rejected Llama's percentage twice. The export does not include the rejected values.
- Both returned 9 unresolved West retests. The backend assigned seven citations across the eight eligible responses.
- Llama supplied the March 11 recording date but omitted the March 18 public feed date. It failed to verify 720 cleaned readings and declined the controller question even though the replacement was still unapproved.
- Both pipelines received credit for the unknown cause and missing price, including Llama's refusals. Correct outcomes therefore include more than generated answers.

### Reproduction

Run the list once per mode, keeping the same PDF, models and settings. Export both batches and keep the order. Check questions 5–7 against page 2. The counts are 48 and 72, so the difference is 24, the total is 120 and the increase relative to 48 is 50%. Question 8 should return 9 from page 3. Group the arithmetic rows by arithmetic_citation_mode and table cells by table_citation_mode. Other questions are controls. Score refusals on answerable questions as incorrect. Record retries and time separately.

## Reading the dashboard

- Retrieval time measures search once. Relevance measures similarity to the question. A high score can still point to an outdated appointment or a different metric.
- Model time includes loading, Ollama queueing and retries. Requests run concurrently when possible and can compete for memory. Pair time includes retrieval. Average model time excludes unavailable and skipped attempts. Record a warm-up separately before timing repeated runs.
- Generated means the response contains recognized passage numbers in range. Check whether those passages support the actual claim. An excerpt is copied from evidence after a retry. A matching quote can still fail to answer a question.
- Unanswered includes declines and cases where a short excerpt could not be verified. Unavailable means the model request failed. If search returns no matches, both models are skipped and the CSV has one no_matches row.
- Review counts include only rated attempts. Report the denominator and skipped questions. Two examples cannot establish a general accuracy advantage.

## Issues observed during development

| Symptom | What to check |
| --- | --- |
| Server port already in use | Stop the old instance or change the host port. |
| PDF upload blocked test imports | Install requirements.txt in the active environment, including python-multipart. Docker has separate dependencies. |
| A model reported 17 fewer mistakes instead of 692 | It confused missed fakes with total errors. Verify 1,462 minus 770 independently. Compare mode tests the model without the calculator. |
| December heading retrieved but the app declined | Inspect retrieval and generation separately. Ask can extract a matching section directly. |
| An entire PDF chunk appeared as an answer | Keep evidence expandable and check whether a short quote or generated response answers the question. |
| Interim and later CEO roles were confused | Compare dates and job titles across passages. Evaluate against the report as written. |
| A why question got only a date | Look for a reason in the cited passage. The updated prompt explicitly asks for it. |

In earlier manual runs with the sample report, Qwen selected the page 2 excerpt naming Colette Kress as interim CEO. Llama returned no verified answer. On the reinstatement question, Llama quoted dates and Qwen described the board regaining confidence. Verify the cited passage before rating. These are observations from the previous interface, independent of the new dashboard. They do not verify the report's real-world claims.

## PDF retrieval in v2.2

Two questions in the earlier trial used an ampersand abbreviation whose individual letters were dropped. Two others used everyday wording for risks. All four stopped before generation. The original export had matches for 9 of 13 questions with hybrid search. Replaying the same questions in keyword mode on the same report gave 9 of 13 before these changes and 13 of 13 afterward. These are development examples used to tune retrieval. They measure coverage, not accuracy. The live hybrid comparison still needs to be repeated.

The source badge and the method field inside the CSV sources_json identify how each passage was selected.

| Badge | Behavior |
| --- | --- |
| Keyword or Hybrid | Preserve names such as S&P. Rank passages that meet the lexical minimum, blending embeddings when enabled. |
| Related terms | For general questions about drawbacks with no qualifying match, search a small set of risk terms. Specific questions keep their original subject. |
| Semantic fallback | If the previous steps fail and embeddings are enabled, return only the top candidate at cosine similarity of at least 0.60. For multiple chunks require at least 0.04 above the median. These are provisional heuristics, sensitive to embedding model and document. |

The original question and source text go to the model. A semantic score uses a different scale from a blended score. Stopword-only queries skip retrieval. A conservative English heuristic rejects weak matches when a capitalized subject after a preposition is missing. This can miss names, spelling variants or paraphrases. The method does not validate the final answer.

For a repeat run, upload the same PDF, open Compare models and paste the original questions into the question box, one per line. Use the same models and settings. Export a new CSV and compare coverage, supported answers, retries and latency separately. Include unrelated questions and a second document before drawing broader conclusions.

### Multi-document comparison review

When two attempts still leave a missing citation, the app can request one
structured selection of source sentences. The server copies those sentences
and assigns passage IDs. A recovered excerpt needs human review for relevance
and completeness. It is counted as an excerpt and tagged recovered_excerpt.
A Python fallback does not change a model failure into a success.

For a live regression check, export the baseline and repeat the same questions
with the same PDFs, settings and models. Review the new rows separately. Check
roles in each report, counts for both months, approval versus a proposal, and
planned versus actual dates including a zero delay. Also test an unsupported
question. Record answer coverage, correct / rated, review coverage and latency.
Verify ratings after reopening the selection and inspect the exported CSV.

### Checking yes/no answers about delays

A valid source number can accompany a wrong verdict. For PDF questions, the
prompt now asks for a direct answer and allows uncertainty. For simple
"Did X delay Y?" questions, a narrow check looks for an explicit delay
statement or a different delayed activity followed by Y continuing.
A conflict triggers one retry. On repeated conflict, Ask shows a source
excerpt and Compare keeps the missed answer separate from that excerpt.
Continuation alone cannot establish that every transaction was on time.
The check does not cover all paraphrases, negations or conflicting timelines.

Test both the affected activity and a continuing activity, then ask about
a cause the report does not establish. Check the cited passage and verdict
separately. Rerun the questions because saved answers are unchanged.

## Opening dates and yes/no questions

The December 27 local run used six questions about two fictional reports, Alder Studio and Cedar Tool Library. Both models received the same retrieved evidence for each question. The CSV had no saved human ratings. The table records a separate manual review of the displayed answers, including application checks and formatting.

| Question | Qwen 2.5 7B | Llama 3.2 3B | Evidence used for review |
| --- | --- | --- | --- |
| Did the scanner delay lending? | Abstained | Abstained | Lending continued using paper records. |
| Did it delay the catalog? | Correct | Correct | The catalog was delayed two days. |
| Did the Friday class cause visits to rise? | Correct | Partial | Causation was undetermined. Llama opened with a categorical denial. |
| Did Alder open as planned? | Correct | Correct | April 29 to May 4 spans five days. |
| Did Cedar open on time? | Correct | Correct | Both dates were May 4. |
| Did both approve Sunday opening? | Correct | Partial | Cedar approved it. Alder still had a proposal. Llama also called Cedar's status unknown. |

Each model answered 5/6. Counting only fully correct responses across all six gives Qwen 5/6 and Llama 3/6. The dashboard uses only saved ratings for reviewed accuracy. It shows unrated until a user enters ratings. Both opening answers used Python verification and formatting. These results describe the complete app on a small repeated test set. They cannot estimate general model accuracy.

Repeat with different dates, names, and unrelated delays before drawing broader conclusions. Keep runs separate and check each answer against its own source links.
