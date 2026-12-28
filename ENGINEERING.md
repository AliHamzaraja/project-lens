# Project Lens engineering notes

## How a PDF becomes an answer

FastAPI receives the upload. The PDF reader extracts text page by page and splits it into overlapping passages. Search ranks the passages using word overlap and, when enabled, EmbeddingGemma vectors. Chroma caches vectors for reuse. The application ranks the passages. The language model receives a question and selected evidence.

Ask can answer supported calculations directly. Compare retrieves once and gives both models the same passages. The server checks citations, selected excerpts and supported numerical answers. The UI links each answer to the corresponding passage and PDF page.

## What broke and how we tested it

| Symptom | Engineering change | Remaining risk |
| --- | --- | --- |
| A model reported 17 fewer deepfake errors instead of 692. | Python computes the total from false positives and missed fakes in the demo. The difference is 675 + 17. | Component counts and totals still need distinct labels in the evidence. |
| A matching PDF heading appeared below a refusal. | Direct section lookup can return an exact passage in Ask. | Flattened headings and scanned pages can defeat text extraction. |
| An interim appointment appeared as the current appointment. | Role checks cover specific comparisons of temporary and returning leaders. | A historical report cannot establish who holds a position today. |
| After a restart, the user had to select a PDF again despite cached embeddings. | SQLite stores uploaded PDFs, metadata and comparison history. Chroma caches embeddings separately. | Ask chats remain temporary. Changing the mounted folder changes which library appears. |
| A model omitted source numbers. | For supported multi-document retries, the model selects sentence IDs. The server validates them and copies the source text. | An authentic excerpt can still be irrelevant or incomplete. |
| A catalog delay appeared to delay lending. | A narrow check compares the activity in the question with the activity in the passage. A conflict triggers a retry. | Both models declined the lending question in the latest run. The report says lending continued using paper records. |
| A model counted two days from April 29 to May 4. Another marked an on-time opening late. | For a uniquely matched opening, Compare checks each model's proposed dates and verdict. Python computes elapsed days and formats the response. | Ambiguous projects or unsupported wording can bypass the check. |
| Numeric citations interrupted an answer. | The interface uses document names and page links. CSV preserves the original passage IDs. | Passage numbers belong to one question and can change on the next search. |

## Reproduce the persistence check on macOS

1. Start the [Docker library configuration](README.md#local-document-library-v24-development). Use only one app process against the data directory.
2. Choose two non-sensitive PDFs. Record their names and the comparison count. Rate one answer and record the question and rating. Export a baseline CSV before testing.
3. Stop the foreground container with Ctrl+C. Start a fresh container with the same image and the same bind mount from the same repository directory.
4. Refresh the page. Reopen both PDFs in reverse selection order. Check the question, answer, rating and count. Click a source link and confirm the page. Ask a new question to verify retrieval.
5. Record any differences. If the library appears empty, check the host path and storage variables before uploading again. Keep the data directory out of Git. Exports include source text.

## Development setup

A missing python-multipart dependency prevents FastAPI from registering the upload endpoint. Install the repository requirements in the Python environment used for tests. Docker builds install their own dependencies. After a container started with --rm exits, start a new container from the rebuilt image. A Git tag and a published GitHub release are separate steps.
