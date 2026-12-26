# Project Lens 2.1 | Comparing local models

Use **Compare models** to ask Qwen 2.5 7B and Llama 3.2 3B the same questions. The server retrieves passages once per question and shares them in the same order. It bypasses the calculator and exact-heading shortcuts used in Ask. Each question stands alone.

1. Start Ollama with both models installed. If using hybrid search, also install embeddinggemma.
2. Choose Project notes, or upload the matching NVIDIA report and select its seven questions. For another PDF, type your own questions, one per line.
3. Click **Compare both**. Expand the shared passages and check each answer against its numbered evidence. Use Correct for a fully supported answer, Partial for a relevant but incomplete answer, and Incorrect for a wrong or unsupported claim. A refusal can be correct when the document lacks the answer.
4. Export CSV before refreshing or switching documents. The CSV includes source text, so check it before sharing. Clear results between experiments. Record model versions from ollama list and the test document version alongside your CSV.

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

For a repeat run, upload the same PDF, open Compare models and paste the original questions into Custom set, one per line. Use the same models and settings. Export a new CSV and compare coverage, supported answers, retries and latency separately. Include unrelated questions and a second document before drawing broader conclusions.
