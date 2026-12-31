# Project Lens v2.6.0 — Conversational RAG and persistent chat history

Resume a conversation by reopening the same PDF selection. Ask a follow-up, check the wording used for search and open the cited page to verify the answer.

## What changed

- Saved chats live in SQLite alongside the document library. Start a new chat, reopen an older one, rename it or delete it.
- Ask can resolve personal pronouns using cited names. Choose a person when several match, remove a name or keep your original wording. Each question triggers a fresh search.
- Search PDF filenames in the sidebar. Use **Find chat** to search titles, questions, rewritten searches and answers within the selected group of PDFs.
- Export the active conversation as Markdown or JSON. Chat exports include citation references and omit source passage text. Comparison CSVs can include source text.
- Role checks can reject conflicting interim and permanent appointments. When the evidence is clear, the app can quote a passage to recover a missing or rejected answer.

See the [architecture diagram](README.md#how-a-saved-follow-up-works) for the path from a saved turn to a fresh search.

## Evaluation

The December 30, 2026 run on feature commit `a7bf1df` passed 217 Python tests and 14 JavaScript tests. The memory benchmark exercises the browser’s routing logic with simulated requests.

| Routing case | Passed |
| --- | ---: |
| Follow-up | 10/10 |
| Independent question | 5/5 |
| Ambiguous reference | 6/6 |
| Unsupported context | 6/6 |
| Switching subjects | 3/3 |
| Conversation isolation | 4/4 |
| Role history | 4/4 |
| **Total** | **38/38** |

### Live role checks

Each model received five resolved questions and two fixed fictional passages. These runs exercise the Compare answer pipeline and bypass retrieval, conversation routing and the direct Ask shortcut.

| Model | Generated | Recovered excerpt | Abstained |
| --- | ---: | ---: | ---: |
| Qwen 2.5 7B | 3 | 1 | 1 |
| Llama 3.2 3B | 2 | 2 | 1 |

Review of the final responses found the expected people, dates and citation IDs in all eight answerable cases. Both pipelines declined to give Owen Kim’s salary, which neither passage states.

| Question topic | Expected evidence | Qwen | Llama |
| --- | --- | --- | --- |
| Permanent managers | Arun Shah [1] and Rosa Diaz [2] | Generated | Excerpts |
| Appointment dates | May 18 [1] and June 1 [2] | Generated | Generated |
| Earlier interim managers | Leila Ford [1] and Owen Kim [2] | Generated | Excerpts |
| Owen Kim’s role | Interim manager [2] | Excerpt | Generated |
| Annual salary | No supporting evidence | Abstained | Abstained |

Source [1] is Alder Studio, page 1. Source [2] is Cedar Tool Library, page 1. The passages identify interim and permanent managers without documenting every transition. These examples cannot establish general factual accuracy or prove direct succession.

### Reproduce the checks

Run from the repository root. The final command requires Ollama with both chat models installed.

```bash
python -m unittest
node --test ask_context.test.cjs
node benchmark_memory.cjs --output /tmp/lens-memory.json
python benchmark_roles.py --output /tmp/lens-roles.json
```

Inspect the memory report for mismatches. Review each live response against its evidence and expected citation IDs. The mode counts alone do not score correctness.

## Storage and limits

Keep the same persistent volume and DOCUMENT_DIR when replacing a container. SQLite stores unencrypted documents, chats and source passages. ChromaDB caches embeddings when enabled. Protect the data directory and review exports before sharing. Earlier temporary Ask sessions cannot be reconstructed from the new history.

Pronoun resolution covers a limited set of English forms. The role checks depend on explicit wording and retrieved evidence. Check the original page when a claim matters.
