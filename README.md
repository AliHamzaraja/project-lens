# Project Lens

**Ask questions about a PDF and compare two local language models on the same evidence.**

Project Lens is a local-first retrieval-augmented generation (RAG) app. Upload a PDF, ask a question and open the cited page to check the answer. Switch to **Compare models** to see how Qwen 2.5 7B and Llama 3.2 3B respond to the same passages.

[Releases](https://github.com/AliHamzaraja/project-lens/releases) · [Quick start](#quick-start) · [Evaluation results](#evaluation-results) · [Architecture](#architecture) · [API](#api)

![Project Lens v2.3.0 home screen with PDF upload and an optional demo](docs/home-v23.png)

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

- **Upload PDF** or drop a text-based PDF onto the page. Ask about a term in the document. Expand the results to open the matching pages.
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

**Docker Desktop on Mac** · The container includes Python and the app dependencies. Ollama runs on the Mac.

```bash
docker build -t project-lens:v2.3 .
docker run --rm -p 127.0.0.1:8003:8000 \
  -e OLLAMA_URL=http://host.docker.internal:11434 \
  -e EMBED_MODEL=embeddinggemma \
  -e CHAT_MODEL=qwen2.5:7b project-lens:v2.3
```

Omit the `EMBED_MODEL` setting for keyword retrieval. The chat dropdown controls **Ask** and remembers your selection. **Compare models** always requests both chat models when search finds evidence.

## Check an answer against the PDF

In the fictional Millhaven audit, **9 West retests remained unresolved**. Expand the first citation to see the “Still unresolved” row under “West” on page 3. Project Lens reads this value directly from the table.

![Project Lens cites page 3 and shows the table with 9 unresolved retests at West](docs/answer-v23.png)

## Model comparison

1. Upload a PDF or select **Try a demo**, then open **Compare models**.
2. Enter one question or paste up to 20 questions, one per line. The field starts empty for each new source. File names are used for display only.
3. Click **Compare both**. Each pair shares one retrieval result. A citation such as `[2]` refers to the second passage. The card shows the PDF page separately.
4. Expand the sources and rate each response **Correct**, **Partial** or **Incorrect**. Reviewed accuracy is the percentage of rated answers marked Correct. Partial and Incorrect ratings both count toward the denominator. Use **Export CSV** before refreshing or changing sources. Exports include the source text.

For supported PDF calculations and single-cell counts, **Automatic** checks the model’s number and links it to the supporting passage. **Model selects** also tests whether the model chooses the right passage. Separate scorecards keep those results apart. Other questions follow the usual citation checks.

### When a model gets the math wrong

Rejections rose from 48 at East to 72 at West. Python checks the percentage increase using East as the baseline. **(72 − 48) ÷ 48 × 100 = 50%**. Qwen returned 50%. Project Lens withheld Llama’s incorrect number and displayed the checked calculation.

![Qwen and Llama results side by side with the Python percentage check and the rejected answer](docs/compare-v23.png)

*The comparison view replays one question from the saved Millhaven evaluation CSV. Timings are from the original run.*

## Evaluation results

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

**Stack** · Python 3.12, FastAPI, pypdf, scikit-learn, NumPy, Ollama, HTML, CSS, JavaScript and Docker.

```mermaid
flowchart TD
    P["PDF upload"] --> C["Extract text and split each page"]
    C --> R["Rank up to three passages"]
    N["Demo notes"] --> R
    R -->|No match| X["Skip generation"]
    R -->|Search only| S["Show passages"]
    R -->|Ask| A{"Direct answer available?"}
    A -->|Yes| F["Show excerpt or calculation"]
    A -->|No| M["Selected model"]
    R -->|Compare| B["Send the same passages to both models"]
    B --> V["Check each response and retry if needed"]
    M --> V
    V --> D["Show answer, excerpt or fallback with sources"]
```

- **Page citations** · [PDF search](pdf_search.py) extracts text in 180-word windows with 30 words of overlap. Windows stay on one page so each passage can link back to its source.
- **Hybrid retrieval** · TF-IDF measures keyword overlap. With EmbeddingGemma enabled, ordinary hybrid ranking uses 55% lexical and 45% embedding similarity. PDF search can expand general risk questions, prioritize matching financial rows and use a semantic fallback when keyword evidence is weak.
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
| `POST /documents` | Upload a multipart field named `file`. Returns a document ID, page count, skipped pages and chunk count. |
| `POST /ask` | Send a question. Set `generate` to true for an answer and optionally pass `chat_model`. |
| `POST /compare` | Retrieve once and return both model outcomes, timings and shared evidence. |
| `DELETE /documents/{key}` | Remove the temporary index using the document ID. |

For `POST /compare`, set `table_citation` to `auto` for assisted citations on supported table and arithmetic questions. The API defaults to `model` for backward compatibility. The web interface defaults to Automatic.

Include `document_id` in either question endpoint to search only that PDF. Omit it to search project notes.

```bash
curl -s http://127.0.0.1:8003/compare \
  -H 'Content-Type: application/json' \
  -d '{"question":"Why did JSON parsing failures decrease?"}'
```

## Tests and limits

Run the offline suite in the Python environment.

```bash
env -u EMBED_MODEL python -m unittest -v
```

The tests cover [PDF arithmetic](test_pdf_math.py), [table extraction and citations](test_pdf_tables.py), [source independence](test_document_independence.py), [answer quality](test_answer_quality.py), [financial evidence checks](test_evidence.py), [portfolio answers](test_app.py), [PDF handling](test_pdf.py), [PDF retrieval](test_retrieval.py) and [model comparison](test_compare.py). [GitHub Actions](.github/workflows/check.yml) runs the suite on pushes and pull requests. Tests mock model calls. Live answer quality and latency require a separate run.

- Upload trusted, unencrypted PDFs with selectable text. Limits are 10 MiB, 100 pages and 500 chunks. Image-only scans need OCR before upload.
- Use one server worker. The process keeps up to four document indexes in memory. Remove a PDF to delete its index. Restarting clears all indexes. Refreshing the tab loses the active ID but can leave the index cached. Uploads may temporarily spool to disk.
- Questions are independent even when previous messages remain visible. Refreshing or changing sources clears the conversation and comparison results.
- Keep the service on localhost. It has no authentication or rate limiting. When enabled, embeddings and generation send text to the configured Ollama host.
