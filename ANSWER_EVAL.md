# Paired answer evaluation

Run from the repo root in the reranking environment with Ollama serving
embeddinggemma, qwen2.5:7b and llama3.2:3b. Set RERANK_MODEL to the cached
MiniLM snapshot. Use a new output path for each run.

```sh
python benchmark_answers.py --output /tmp/lens-answers.json
```

The runner builds the four synthetic PDFs from the unseen suite in memory.
It retrieves once per question and ranking mode, then sends both models
independent copies of the same ordered passages through the Compare model
runner. Each model handles both modes before switching models. This keeps
model reloads down. The 160 evaluations can involve retries, rule-based
fallbacks or no call for an empty search. Missing models and offline
responses stop the run. The JSON is written after the run finishes.

## Reading the results

- Each model and rank has 32 answerable and eight unsupported cases.
  Each row's ranked list maps bracketed citations to pages, starting at 1.
  The generator sees the full search results, including pages below rank 3.
- A generated match passes the existing expected-pattern and citation audit.
  This includes quote and number checks and the multi-document attribution
  heuristic. An excerpt match requires an exact quote containing each page's
  expected pattern with the correct citation. Combined matches sum those two.
- An exact citation set alone does not establish that claims are correct.
  The pattern checks may miss paraphrases or accept misleading statements.
  Review changed answers, extra assertions and attribution manually against
  benchmark_unseen.json. The verdict review means automatic checks did not
  establish a match.
- Unsupported outcomes distinguish abstentions from empty searches and
  returned outputs. Abstention can come from application validation. Inspect
  reason and recovery_reason before attributing behavior to an LLM.
- Gains and losses list case numbers for changes in combined matches.
  A single paired run is descriptive. Outputs can vary even with identical
  evidence. Do not treat these timings as a model speed comparison.

## Rescore saved responses

Run `python benchmark_answers.py --rescore /tmp/lens-answers.json --output /tmp/lens-answers-rescored.json`.
Use the original unseen fixtures. The scorer validates the case keys and
reconstructs pages from these fixtures without rerunning retrieval or generation.
It now counts verified single-page PDF excerpts as well as recovered quotes.
This changes the scoring method only. Keep the original report.
