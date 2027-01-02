# Project Lens

**Ask questions about your documents and check each answer against the source page, image or text section.**

Project Lens runs locally. Search PDFs, Word documents, text and Markdown, use English OCR for scans and images, or compare Qwen and Llama on the same passages.

[Quick start](#quick-start) · [OCR setup](OCR_EVAL.md) · [Evaluation](#evaluation-results) · [Architecture](#architecture) · [API](#api) · [v2.10 release notes](RELEASE-v2.10.0.md)

![Project Lens showing a scanned order and invoice with page citations for the coordinator, items, amount and deadline](docs/summary-v29.png)

## Preview live drafts

In **Ask**, enable **Generate with Ollama** and **Preview live draft** to see text as it arrives.
The preview is off by default. It can contain unsupported claims or invalid citations. A retry
clears the draft. Only the final result goes into saved chats and exports. Calculations,
structured evidence checks and direct excerpts can skip the preview. Compare and summaries
keep their existing behavior.

POST to `/ask/stream` or `/chat/stream` with the usual Ask or Chat request body.
Each line of the NDJSON response is a JSON object. A `start` event resets the preview,
`delta` appends plain text, and `checking` clears it for verification. Use only the
`final` event's `result` and `trace` for the completed response. Discard drafts on
`error` or unexpected disconnection. Check saved history before retrying a dropped connection.

## Save a collection

With local storage enabled, check the files you want and choose **Collections → Save selected**.
Use **Open** to return to the same selection. **Update** replaces the membership with all checked
files, including those hidden by a search, and lets you rename the collection. **Delete** removes
only the collection. Deleting an individual file removes it from every collection. Chats stay
associated with their exact file selection. The local API supports GET and POST on `/collections`
and PUT and DELETE on `/collections/{id}`. Writes use `name` and `document_ids`.

## Search Word, plain text and Markdown

Upload a .docx, UTF-8 .txt, .md or .markdown file. Combine files in the library and choose **Use selected**. Open a section citation in a summary or a source passage to read the extracted text or download the original. Markdown stays plain text. Word extraction includes body paragraphs and table cells. It does not preserve layout or read embedded images, headers, footers or comments.

Section numbers refer to extracted text blocks of up to 4,000 characters. Level 1 and 2 Markdown headings begin a new section. Each file can contain up to 400,000 extracted characters and 500 sections, subject to the existing file and chunk limits. Word body XML is limited to 8 MB. Legacy .doc files need conversion to .docx.

## Read scans and summarize documents

In this fictional example, the order on page 1 lists six drafting tables. The invoice on page 2 shows **$1,275.00** due **March 15, 2027**. Select a citation to verify the wording and numbers in the original scan.

Enable [local English OCR](OCR_EVAL.md) for scanned PDFs, JPEGs and PNGs. In **Ask**, expand **Document summary** and select **Generate summary**. The example above uses local excerpts with Ollama off. With Ollama on, the model [selects excerpts](SUMMARIES.md) from each file.

## Inspect a search

After asking a document question, expand **Last document request** to see time spent on retrieval, ranking and generation. Check the returned pages and cache status alongside the request ID.

In a [640-request benchmark](CACHE_BENCHMARK.md), caching reduced median retrieval time for repeated questions from **18.802 ms to 0.510 ms**. The same passages came back in the same order. This measurement excludes answer generation.

See [observability and privacy settings](OBSERVABILITY.md) before enabling the query cache. It keeps up to 64 exact questions and their embeddings in server memory.

## Document retrieval settings

Select one or more files and expand **Retrieval settings**. Start with TF-IDF, weighted fusion and coverage. Choose BM25 to change keyword scoring or RRF to combine ranks when embeddings are enabled. The optional neural image enables cross-encoder and evidence-aware ranking. Settings apply to new searches in Ask and Compare within this tab.

[Settings and API](RETRIEVAL_UI.md) · [Docker setup and smoke tests](OBSERVABILITY.md#docker-checks-on-macos) · [BM25](BM25.md) · [RRF](RRF.md) · [Neural ranking](RERANK.md) · [Evidence rules](EVIDENCE_RANK.md)

## Local accounts and private workspaces

After installing the dependencies in Quick start, run one worker on a trusted computer.

```sh
LENS_AUTH_DIR=./data/v3/accounts CHROMA_DIR=enabled \
EMBED_MODEL=embeddinggemma CHAT_MODEL=qwen2.5:7b \
python -m uvicorn app:app --host 127.0.0.1 --port 8011
```

Open http://127.0.0.1:8011 and register with a 3–32 character username (letters, digits, dots, underscores or hyphens) and a 12–256 character password. Usernames ignore case. Sessions expire after eight hours. Sign out when finished. There is no password reset.

Keep using the same `LENS_AUTH_DIR` at every launch. Each account starts empty and has its own library, chats, comparisons, collections and caches. The previous single-user library stays separate. In account mode, any nonempty `CHROMA_DIR` enables Chroma under each user's directory inside `LENS_AUTH_DIR`. Its value does not select a shared path.

Anyone with access to this server can register. Keep it on loopback and do not expose it through a proxy. Passwords are hashed with Argon2. Files are unencrypted on disk, so protect the data directory and backups. Without `LENS_AUTH_DIR`, the app runs in single-user mode without login. The API examples below assume that mode. Account mode requires the session cookie and the matching `X-Lens-Session` header for document requests.

Run `python -m unittest test_workspaces` to check isolation and session handling.

## Quick start

### Try search without a model

From a terminal on macOS or Linux with Python 3.12 installed, run the following. If you already have the repository, start in its root directory and skip the first two lines.

```bash
git clone https://github.com/AliHamzaraja/project-lens.git
cd project-lens
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --port 8003
```

Open [Project Lens](http://127.0.0.1:8003). Choose either source and uncheck **Generate with Ollama** to run a keyword search.

- **Upload file** or drop a text PDF, DOCX, TXT or Markdown file onto the page. Ask about a term in the document. Expand the results to open the matching pages or sections.
- **Try a demo** searches [12 saved passages](notes.json) from four machine learning projects. Ask **Why did JSON parsing failures decrease?** The matching note describes how a longer sequence limit reduced truncation. Failures fell from 8 to 3 across 84 prompts.

Only the selected source is searched. The demo links to the original GitHub projects and uses a local snapshot of their results.

### Enable both models and hybrid search

Start [Ollama](https://ollama.com/download) on the host. Download the two chat models and the embedding model once.

```bash
ollama pull qwen2.5:7b
ollama pull llama3.2:3b
ollama pull embeddinggemma
```

Stop the previous server with **Ctrl+C**. Choose one launch method on port 8003.

**Python** · Run in the environment created above.

```bash
EMBED_MODEL=embeddinggemma CHAT_MODEL=qwen2.5:7b python -m uvicorn app:app --port 8003
```

**Docker Desktop on Mac (temporary session)** · The container includes Python and the app dependencies. Ollama runs on the Mac.

```bash
docker build -t project-lens:v2.10.0 .
docker run --rm -p 127.0.0.1:8003:8000 \
  -e OLLAMA_URL=http://host.docker.internal:11434 \
  -e EMBED_MODEL=embeddinggemma \
  -e CHAT_MODEL=qwen2.5:7b project-lens:v2.10.0
```

Omit the `EMBED_MODEL` setting for keyword retrieval. The chat dropdown controls **Ask** and remembers your selection. **Compare models** always requests both chat models when search finds evidence.

### Local document library

![Project Lens library with an invoice image, an order image and a scanned PDF alongside the upload area](docs/home-v29.png)

The screenshot shows the [OCR configuration](OCR_EVAL.md). The standard Docker command below supports text PDFs, DOCX, TXT and Markdown.

With Docker Desktop and Ollama running on your Mac, stop any other Project Lens server using the same data folder. Run these commands from the project root.

```bash
mkdir -p data/library data/chroma
docker build -t project-lens:v2.10.0 .
docker run --rm --name project-lens-dev -p 127.0.0.1:8003:8000 \
  -v "$(pwd)/data:/app/data" \
  -e DOCUMENT_DIR=/app/data/library -e CHROMA_DIR=/app/data/chroma \
  -e OLLAMA_URL=http://host.docker.internal:11434 \
  -e EMBED_MODEL=embeddinggemma -e CHAT_MODEL=qwen2.5:7b project-lens:v2.10.0
```

For Python, add `DOCUMENT_DIR=./data/library` to the environment settings in the next section. Use one worker and one runtime at a time. Leave both storage variables unset for automated tests.

1. Upload one or more documents. Each file has a 10 MiB limit. PDFs can have up to 100 pages. A file previously used only for caching needs one upload to save its original.
2. Choose **Close file** to return to the library. Restart the server, refresh and click a PDF title. The first question rebuilds the in-memory search index from the stored file and reuses matching embeddings.
3. Select a citation to check its page. For several PDFs, tick their boxes and click **Use selected**. Both Ask and Compare models use the active selection. Reopen the same selection in any order and choose **View comparison history** to recover results and ratings. In **Ask**, the most recently updated chat opens automatically. Use the chat menu to switch conversations. Choose **Rename** to edit the saved title. Press Enter to save or Escape to cancel. Removing a name with × temporarily excludes it from follow-up context. Reopening the conversation restores context from the saved answer. **New chat** starts a blank conversation and saves it after the first response. **Delete chat** removes only that conversation after confirmation. Deleting a PDF removes all chats involving it.
4. Uploading identical bytes under another name opens the existing entry. Different contents with the same name create separate entries.
5. **Delete** requires confirmation and removes the original and metadata from this library and matching Project Lens vectors in the configured Chroma directory. Copies already open in another tab can remain visible until refreshed.

Group search ranks passages within each PDF and interleaves them, keeping up to six passages or one per matching PDF for larger groups. Each source links to its original file and page. A missing match is reported separately. For explicit comparisons, a citation check looks for references to each matching file. It cannot verify the meaning of every claim. Use small groups to fit your model’s context window. The group ranker expands related terms, such as “delays” and “delayed”, alongside the original query. For explicit cross-document questions the app withholds an answer if a selected PDF contributes no evidence. A model can retry once after a failed citation check. A valid citation ID alone does not prove a claim.

**Evidence selection.** For supported questions about pending decisions or unresolved conclusions across PDFs, each model selects an excerpt separately from each file using a structured JSON response. The server attaches the original words, filename and passage ID. Check relevance manually. This path can take longer because each file gets its own call. Other comparisons can still use free-form generation.

**Numerical checks across a selection.** For a supported single-cell count, Project Lens checks the row and column. For paired arithmetic, it requires both operands together and a unique supporting document. It never adds unrelated figures across files. For supported start dates and delays, Python compares the planned start with actual dates separately in each document. Ask can return these results directly. Compare models asks each model for the values independently, then assigns citations only after an exact match. These checks cover limited English date and table layouts. A verified cell or date reference appears separately in Compare and in the CSV python_check field, even if a model declines. Model scores exclude that reference.

With the library enabled, send a list of saved IDs in `document_ids` to `/ask` or `/compare`. Omit `document_id` when sending the list. For history routes, join the sorted unique IDs with `~`. Removing any member deletes the comparison histories of groups containing it.

**Find chat** searches saved titles, original questions, rewritten searches and answers for the current PDF selection. Enter a word or phrase and select a result to open the conversation. Matching ignores case and treats punctuation literally. Retrieved passages are excluded. Searches run locally without calling Ollama.

**Export chat** downloads the open conversation as Markdown for reading or JSON for further analysis. Each turn includes the question, answer, timestamp, response duration, model when available, and numbered source references. Markdown shows the search wording when it changed. JSON keeps both wordings. The download omits raw source passages, but answers may quote sensitive text. Deleting a chat leaves downloaded files in place.

The SQLite file in `DOCUMENT_DIR` holds unencrypted original files, collections, metadata, comparisons and chats, including questions, rewritten searches, model responses, source passages and timestamps. Anyone with server access can read or delete these chats. Anyone who can access this server can list, read and delete saved documents. Keep the app on localhost and the data directory private. Use trusted files only. The default `data/` folder is excluded from Git and Docker builds. Omitting `DOCUMENT_DIR` disables the library and keeps existing saved files on disk.

### Reuse PDF embeddings without saving originals

Start Ollama with EmbeddingGemma installed. From the repository root, opt into local storage with the following command.

```bash
CHROMA_DIR=./data/chroma EMBED_MODEL=embeddinggemma CHAT_MODEL=qwen2.5:7b python -m uvicorn app:app --port 8003
```

Upload a text PDF and look for **Embeddings saved locally**. Stop the server without removing the PDF. Restart with the same command, refresh the page and select the same file. **Saved embeddings reused** means Project Lens skipped PDF embedding. It still parses the PDF, rebuilds keyword search and embeds new questions. The demo notes are indexed separately at startup.

ChromaDB stores vectors, page and chunk positions, and content fingerprints on disk. Treat this directory as private. The cache does not save the original file or passage text. The app checks file contents, passage fingerprints and the embedding model name before reuse. Keep the model version fixed or choose a fresh directory when replacing a model under the same name. The existing hybrid ranker still scores the vectors in memory.

After a restart, the first search of a saved PDF rebuilds its index from the stored original. Chroma reuses the PDF vectors if all passage fingerprints match. Otherwise the app embeds that PDF again when embeddings are enabled. Library counts reflect the last successful build and may need a refresh in an open tab. Saved comparisons retain their original results. No re-upload or cache deletion is required for library PDFs.

**Remove PDF** and **Replace PDF** discard the old file’s cached vectors for the active model when the last active copy is removed. Closing a tab, evicting a session or stopping the server leaves cached vectors on disk. To clear the entire cache, stop the app and remove only its dedicated cache directory. Omit `CHROMA_DIR` for temporary indexing. Without `EMBED_MODEL`, keyword search continues without writing vectors.

For Docker, rebuild the image and add `-v lens-vectors:/app/data -e CHROMA_DIR=/app/data/chroma` before the image name in the run command. Use a single worker with each local database.

## Check an answer against the PDF

Select two PDFs in the library, click **Use selected**, and ask a question that spans both documents.

> Who were the interim and permanent managers in both reports?

Qwen identifies Owen Kim and Rosa Diaz at Cedar Tool Library, then Leila Ford and Arun Shah at Alder Studio. Each paragraph links to the relevant page in its own report. Click a source label to inspect the passage and open the original PDF.

## Model comparison

![Three questions about the Northbank scan ready to compare in Project Lens](docs/compare-v29.png)

1. Select one or more files or choose **Try a demo**, then open **Compare models**.
2. Enter one question or paste up to 20 questions, one per line. The field starts empty for each new source. In group searches, file names label the evidence sent to the model.
3. Click **Compare both**. Each pair shares one retrieval result. Click the document name and page number to inspect the evidence. In CSV exports, `[2]` refers to the second passage for that question.
4. Expand the sources and rate each response **Correct**, **Partial** or **Incorrect**. Reviewed accuracy is the percentage of rated answers marked Correct. Partial and Incorrect ratings both count toward the denominator. Use **Export CSV** for a portable copy. Demo and temporary PDF results disappear on refresh or source change. Exports include the source text.

For supported PDF calculations and single-cell counts, **Automatic** checks the model’s number and links it to the supporting passage. **Model selects** also tests whether the model chooses the right passage. Separate scorecards keep those results apart. Other questions follow the usual citation checks.

### When a model gets the math wrong

Rejections rose from 48 at East to 72 at West. Python checks the percentage increase using East as the baseline. **(72 − 48) ÷ 48 × 100 = 50%**. Qwen returned 50%. Project Lens withheld Llama’s incorrect number and displayed the checked calculation.

The [Millhaven evaluation](#millhaven-audit--v23) records the results from this earlier test.

## Evaluation results

### Follow-up questions in PDF Ask (v2.6)

Ask who held a role. If the answer includes a full name that also appears in a cited passage, try “When did she join?” Check the expanded question above the input. Choose **Use original wording** to skip the substitution. When several names match, choosing a name submits the rewritten question immediately. With two names you can also choose **Both people**.

Each question runs a fresh search against the active PDFs. Reopening a saved chat reconstructs follow-up names from cited passages. Previous answers are never added to the search index. Starting a new chat resets context. Demo and temporary sessions have no saved history. **Compare this question** copies the expanded wording. The comparison endpoint and direct API calls stay independent.

When there is no previous person, the Ask interface first searches the selected PDFs without generation. It suggests names from retrieved passages, with document labels, or asks you to add a name. Even a single suggestion needs confirmation. This lookup creates no chat entry. To bypass clarification, choose **Use original wording** and press Ask again.

This version handles one English pronoun (he, she, his, him, her, they, them, their) using simple patterns. It can mistake an organization for a person or miss a name. Check the preview, particularly for possessives. It does not infer gender, remember older topics or resolve “it” or multiple pronouns together. Run the optional browser logic tests with `node --test ask_context.test.cjs`.

### v2.7 retrieval and answer evaluation

On the [unseen suite](UNSEEN.md), coverage and evidence-aware ranking each retrieved all required pages in the first three results for 31 of 32 answerable questions. Coverage placed a relevant page first on 30 questions versus 29 for evidence-aware ranking. Median search times were 16.51 ms and 23.61 ms, respectively. Coverage remains the default.

In the [paired answer evaluation](ANSWER_EVAL.md), both models reached 29/32 combined matches with coverage. Qwen had 28 generated matches and one verified excerpt. Llama had 15 generated matches and 14 verified excerpts. Each pipeline declined seven of eight unsupported questions. These checks are proxies for quality. See the [complete results and limitations](RELEASE-v2.7.0.md).

### v2.6 conversational memory

The Ask interface passed **38 of 38** scripted routing cases. For example, when two people could match a pronoun, the interface offers a choice. Choosing Rosa Diaz changes “When did she become permanent manager?” to “When did Rosa Diaz become permanent manager?” The app searches the selected PDFs again.

In a separate live test, each model received the same two fictional passages and five questions. Both pipelines returned the four expected answers with citations and declined the salary question. Three of the eight supported responses came from recovered excerpts. See the [results and limitations](RELEASE-v2.6.0.md#evaluation) for the breakdown.

### v2.5 development benchmark

The [hard suite](BENCHMARK.md#v25-development-results) uses four synthetic PDFs with overlapping facts. Both models received the same retrieved passages. The app checked citations and could retry or return a source excerpt.

| Pipeline | Generated matches | Matching excerpts | Total out of 32 | Unsupported questions declined |
| --- | ---: | ---: | ---: | ---: |
| Qwen 2.5 7B | 30 | 2 | 32 | 8/8 |
| Llama 3.2 3B | 15 | 7 | 22 | 8/8 |

The [RC4 replay](BENCHMARK.md#rc4-replay-results) shows how the app recovered a cited passage after two failed attempts.

These automated checks measure expected terms and source pages on cases used during development. A match can still contain a misleading claim. In a separate [first test on two new synthetic reports](BENCHMARK.md#first-fresh-document-check-before-follow-up-changes), Qwen passed 11 of 13 answerable questions and Llama passed five. Both declined all three unsupported questions. [Later replays](BENCHMARK.md#second-generation-replay-and-remaining-limitations) used these same examples during development. See the [long-page experiment](CHUNKING.md) for a separate test of passage boundaries.

### Two reports and six yes/no questions · v2.4

Both models answered five of six questions. A manual review counted five fully correct responses for Qwen and three for Llama. Python verified the opening dates and formatted the corresponding answers. Both models declined one question about lending. See the [question-level review](EVALUATION.md#opening-dates-and-yesno-questions) for the rubric and limitations.


### Millhaven audit · v2.3

On a fictional three-page audit, the Qwen pipeline produced 12 correct outcomes from 12 questions and the Llama pipeline produced 8. The review credited appropriate refusals. Four questions used automatic citation checks, including three calculations. Llama gave a wrong percentage that the validator withheld.

These results describe a small development set reused during tuning. See the [question list and scoring](EVALUATION.md), [arithmetic checks](ARITHMETIC.md) and [table trials](TABLE_EVALUATION.md) for limitations and earlier runs.

### Earlier report comparison

A manual run used 15 questions about an NVIDIA report and 15 about an Anthropic IPO report. Three questions had no matching passage, so both models skipped them. Each model received the other 27 questions.

| Outcome | Qwen 2.5 7B | Llama 3.2 3B |
| --- | ---: | ---: |
| Generated answer | 25 | 16 |
| Selected source excerpt | 1 | 5 |
| Related source only | 0 | 5 |
| Abstained after retrieval | 1 | 1 |
| Mean time per model attempt | 2.06 s | 1.88 s |

**How to interpret the results.** Qwen generated answers more often in this run. Counts describe response types. Measuring accuracy requires reviewing each answer against the evidence. Timings include model loading, queueing and retries, and exclude retrieval. Ollama may process requests sequentially.

**What the review caught.** Both models selected the correct gross proceeds for the issuer. On a question about share releases, Qwen gave only the first of three upcoming dates and Llama returned a source without an answer. A valid citation can still support an incomplete answer.

The sample reports are outside the repository. These observations describe answers against their text. To evaluate your own documents, follow the [evaluation guide](EVALUATION.md) and include questions with no supported answer.

## Architecture

### How a saved follow-up works

The browser uses names supported by the previous turn’s citations to clarify a question. The selected files supply the evidence for the new answer. Compare runs independently.

```mermaid
flowchart TD
    DB["SQLite chats for this file selection"] -->|Reopen| C["Restore names from cited evidence"]
    C --> Q{"Does the question need a name?"}
    Q -->|No| R["Search selected files"]
    Q -->|One clear match| W["Rewrite the question with the name"]
    Q -->|Several matches| U["Ask the user to choose"]
    Q -->|No context| L["Look up candidates in document passages"]
    L -->|Candidates found| U
    L -->|No candidates| O["Keep original wording"]
    U -->|Choose names| W
    U -->|Keep wording| O
    W --> R
    O --> R
    R --> A["Return a supported answer, excerpt, search results or abstention"]
    A -->|Save turn and sources| DB
```

### Retrieval and model comparison

**Stack** · Python 3.12, FastAPI, pypdf, scikit-learn, NumPy, ChromaDB, Ollama, HTML, CSS, JavaScript and Docker.

```mermaid
flowchart TD
    P["Document upload"] --> C["Extract passages from pages, images or sections"]
    C --> K["TF-IDF or BM25 per file"]
    K --> R["Keyword scores or hybrid fusion"]
    UI["Retrieval settings per request"] --> K
    UI --> R
    UI --> G
    C -->|Optional| Vectors["Chroma embedding cache"]
    Vectors --> R
    P -->|Optional| DB["SQLite document library"]
    DB -->|Reopen files| C
    R --> G["Interleave, use coverage or rerank with MiniLM"]
    N["Demo notes"] --> DSearch["Demo search"]
    DSearch --> S
    DSearch --> M
    G -->|No match| X["Skip generation"]
    G -->|Search only| S["Show passages"]
    G -->|Ask| A{"Direct answer available?"}
    A -->|Yes| F["Show excerpt or calculation"]
    A -->|No| M["Selected model"]
    G -->|Compare| B["Send the same passages to both models"]
    B --> V["Check each response and retry if needed"]
    M --> V
    V --> D["Show answer, excerpt or fallback with sources"]
    D -->|Saved comparisons and ratings| DB
```

- **Page citations** · [PDF search](pdf_search.py) uses up to 180 words per passage with 30 words of overlap. By default it looks for sentence endings between words 140 and 180. Set `LENS_CHUNKS=fixed` before starting the server to reproduce the old behavior. See the [chunking benchmark](CHUNKING.md). Windows stay on one page so each passage can link back to its source.
- **Hybrid retrieval** · TF-IDF is the default lexical index. Switching to BM25 builds a second keyword index on demand and reuses existing embeddings. RRF combines rank positions. With EmbeddingGemma enabled, ordinary hybrid ranking uses 55% lexical and 45% embedding similarity. PDF search can expand general risk questions, prioritize matching financial rows and use a semantic fallback when keyword evidence is weak.
- **Ranking** · Coverage balances passages across PDFs. Optional CPU cross-encoding scores up to ten candidates per file. Evidence-aware mode uses up to three per file and can promote a unique supported cause for each responding PDF. The demo keeps its own search path.
- **Direct answers** · With generation enabled, [Ask](app.py) can return a matching table row or section excerpt directly. In the demo, Python calculates supported comparisons from [sample confusion matrices](demo_metrics.json). The interface labels these responses separately.
- **Model checks** · Compare bypasses direct answers and supplies the same evidence to both models. The app checks citation numbers and, for supported financial patterns, checks for matching values or dates. A retry can select a quote from the PDF. For generated PDF responses, literal numbers and longer direct quotes are checked against the cited passages. This can reject valid conversions and still miss incorrect context. These checks cannot establish whether every claim follows from the cited text.

### Why calculate classification errors in Python?

An early response confused **17 fewer missed fakes** with the total reduction in mistakes. The [test confusion matrices](https://github.com/AliHamzaraja/deepfake-detection/blob/main/results/test.json) show that ConvNeXt-Tiny also produced 675 fewer false positives. The calculation is reproducible.

| Model | False positives | Missed fakes | Total mistakes |
| --- | ---: | ---: | ---: |
| EfficientNetV2-S | 1,365 | 97 | 1,462 |
| ConvNeXt-Tiny | 690 | 80 | 770 |

**1,462 − 770 = 692 fewer mistakes.** Try asking “How many fewer mistakes did ConvNeXt-Tiny make compared to EfficientNetV2-S?” in **Ask** after selecting **Try a demo**.

Other project sources include [Llama QLoRA](https://github.com/AliHamzaraja/llama-cti-qlora), [trajectory prediction](https://github.com/AliHamzaraja/trajectory-prediction) and [market basket analysis](https://github.com/AliHamzaraja/market-basket-analysis). The QLoRA experiment supplies evidence. The app uses the Ollama chat models you install.

## API

Open [FastAPI’s interactive docs](http://127.0.0.1:8003/docs) while the server is running.

| Endpoint | Purpose |
| --- | --- |
| `GET /retrieval-options` | Read the server defaults and embedding and reranker availability flags. See [request overrides](RETRIEVAL_UI.md). |
| `POST /documents` | Upload a multipart field named `file`. Returns a document ID, page count, skipped pages and chunk count. |
| `GET /documents/{key}/sections/{number}` | Read one numbered section as plain text in JSON. Sectioned sources include `section` and retain `page` for compatibility. |
| `POST /summary` | Send one `document_id` and an optional `chat_model` to get cited excerpts. |
| `POST /chat` | Save an Ask turn for a library selection. Send the same fields as /ask plus original wording in `original`. Omit `chat_id` to start a chat or pass the returned chat ID to continue it. |
| `GET /documents/{key}/chats` | List chats and return the latest conversation. Use `?chat_id=123` for a specific chat. |
| `POST /documents/{key}/chats/search` | Send a JSON `query` (1–200 characters) to find matching chat titles and IDs for this exact selection. |
| `PATCH /documents/{key}/chats/{chat_id}` | Rename a chat with a nonblank JSON `title` of 1–90 characters. |
| `DELETE /documents/{key}/chats/{chat_id}` | Delete one chat and return the latest remaining conversation. |
| `GET /collections` and `POST /collections` | List or create [saved collections](#save-a-collection). |
| `PUT /collections/{id}` and `DELETE /collections/{id}` | Replace a collection or remove it while preserving files. |
| `POST /ask/stream` and `POST /chat/stream` | [Stream draft events](#preview-live-drafts) followed by a final result or error. |
| `POST /ask` | Send a question. Set `generate` to true for an answer and optionally pass `chat_model`. |
| `POST /compare` | Retrieve once and return both model outcomes, timings and shared evidence. |
| `GET /documents` | Return library availability and saved document metadata. |
| `GET /documents/{key}/file` | Retrieve the original file when the library is enabled. |
| `GET /documents/{key}/comparisons` | List saved comparisons in insertion order. |
| `PATCH /documents/{key}/comparisons/{entry}` | Save a model rating. |
| `DELETE /documents/{key}/comparisons` | Clear only the current selection’s history. |
| `DELETE /documents/{key}` | Delete the saved file and matching vectors, or remove the temporary index in session mode. |

For `POST /compare`, set `table_citation` to `auto` for assisted citations on supported table and arithmetic questions. The API defaults to `model` for backward compatibility. The web interface defaults to Automatic.

Include `document_id` in either question endpoint to search only that document. Omit it to search project notes.

```bash
curl -s http://127.0.0.1:8003/compare \
  -H 'Content-Type: application/json' \
  -d '{"question":"Why did JSON parsing failures decrease?"}'
```

## Tests and limits

Run the offline suite in the Python environment.

```bash
env -u EMBED_MODEL python -m unittest -v
node --test ask_context.test.cjs
python smoke_v210.py
```

The smoke check uses a temporary library and simulated model output. For a live check, enable **Preview live draft**, ask a question with Ollama running and open the final citation. On Docker Desktop for Mac, run `sh docker-v210.sh check` with the [OCR and neural prerequisites](OCR_EVAL.md).

The tests cover [PDF arithmetic](test_pdf_math.py), [table extraction and citations](test_pdf_tables.py), [source independence](test_document_independence.py), [answer quality](test_answer_quality.py), [financial evidence checks](test_evidence.py), [portfolio answers](test_app.py), [PDF handling](test_pdf.py), [PDF retrieval](test_retrieval.py) and [model comparison](test_compare.py). [GitHub Actions](.github/workflows/check.yml) runs the suite on pushes and pull requests. Tests mock model calls. Live answer quality and latency require a separate run.

- Upload trusted, unencrypted PDFs with selectable text. Limits are 10 MiB, 100 pages and 500 chunks. For scans and images enable [local OCR](OCR_EVAL.md).
- Use one server worker. The process keeps up to four document indexes in memory. The document library can reopen indexes evicted from memory. Restarting clears active document sessions. An optional ChromaDB cache preserves PDF embeddings. Refreshing the tab loses the active ID but can leave the index cached. Uploads may temporarily spool to disk.
- PDF Ask can resolve a single English personal pronoun using names from the last cited answer. Compare runs remain independent. Reopen the exact saved file selection after a refresh to resume Ask chats. Library comparisons include questions, results, passages, timings and ratings in the same local SQLite file. Clear results deletes only the current selection’s comparisons. Deleting the PDF also deletes its history. Older unsaved sessions cannot be recovered automatically.
- Keep the service on localhost. It has no authentication or rate limiting. When enabled, embeddings and generation send text to the configured Ollama host.

### Conversational memory benchmark

Run `node benchmark_memory.cjs --output /tmp/lens-memory.json` from the repository root. Node runs the Ask form logic from the local index.html in a simulated browser with synthetic saved turns, cited passages and stubbed requests. No Ollama, saved library, PDFs or network connection are required. The optional output file contains every fixture, expected action, observed action and pass flag.

Each case counts once. The benchmark checks the outgoing question, a clarification with the expected choices, or a search without generation for possible names. It also checks the original wording and chat ID on generated requests. “Unsupported context” checks that unusable previous answers cannot supply a name. “Independent” includes wording intentionally left unchanged. Isolation cases simulate clearing or restoring a conversation and removing a name. The benchmark prints mismatches as results and exits nonzero on execution errors. It measures routing on these examples only. It does not score factual answers, model abstention, retrieval quality or database persistence.

### Role history and salary follow-ups

For a question like “Who held the position before Rosa Diaz?”, Ask can quote the interim appointment directly when a passage pairs it with the named permanent appointment in adjacent sentences. Each requested name must have one unambiguous match. This is a limited wording heuristic. It does not establish an exact handover date or prove that there were no intervening appointments. The interface labels this path separately from model answers. Generated responses also receive a check for conflicting interim role claims. The salary message describes what the app could verify from retrieved evidence.

Run `python benchmark_roles.py --output /tmp/lens-roles.json` with both Ollama models installed. This uses the Compare generation path and five already-resolved questions per model, with identical synthetic passages. It bypasses retrieval, chat history and the direct Ask shortcut so model behavior can be reviewed separately. Compare each answer against the expected facts and source IDs, including any extra claims. An unavailable model is a failed run. Use the Node benchmark above for conversational routing.

### Recovering explicit role evidence

Ask and Compare can fall back to quoted passages after validation rejects an answer or a response leaves out an appointment. Recovery recognizes simple two-part names and explicit interim, temporary, acting or permanent manager/director statements. A named role must have a unique match. A general permanent appointment question needs one clear appointment per represented document. The check is limited to retrieved passages and supported wording. It cannot resolve every possible conflict. Salary questions are outside the recovery rules.

To replay a saved role report, run `python benchmark_roles.py --replay /tmp/lens-roles-after.json --output /tmp/lens-roles-replay.json`. This reapplies recovery to saved final responses with the same passages. It keeps the original response times and makes no new model calls. Use a separate output path. For a fresh run, omit `--replay` and its argument. Counts separate generated responses, recovered excerpts and abstentions. These counts describe how answers were produced. Review each claim and its citations before scoring correctness.

## Further reading

[Engineering notes](ENGINEERING.md) · [Retrieval benchmark](BENCHMARK.md) · [Releases](https://github.com/AliHamzaraja/project-lens/releases)
