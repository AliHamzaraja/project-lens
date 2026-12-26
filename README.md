# Project Lens

**Ask questions about a PDF or four machine learning projects. Compare how two local models answer from the same evidence.**

Project Lens retrieves up to three passages per question. In **Ask**, you can read those passages directly or request a cited answer from Qwen 2.5 7B or Llama 3.2 3B. In **Compare models**, both models receive the same passages in the same order. Open the sources, rate each answer and export the results as CSV.

[Quick start](#quick-start) · [Model comparison](#model-comparison) · [Architecture](#architecture) · [API](#api) · [Evaluation guide](EVALUATION.md)

![Illustration of the comparison view showing Qwen selecting an excerpt and Llama returning a related source without a verified answer](docs/compare-v21.svg)

*Illustration of the v2.1 interface using responses from two earlier manual runs. The comparison dashboard did not produce these runs.*

## Quick start

### Search without downloading a model

Use Python 3.12 on macOS or Linux. If you already have a checkout, start in the repository root and skip the first two lines.

```bash
git clone https://github.com/AliHamzaraja/project-lens.git
cd project-lens
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --port 8003
```

Open [Project Lens](http://127.0.0.1:8003), uncheck **Generate with Ollama** and ask **Why did JSON parsing failures decrease?** The matching note describes how increasing the sequence limit from 1,024 to 2,048 tokens reduced truncation. Failures fell from 8 to 3 across 84 prompts.

The app searches a local snapshot of [12 notes](notes.json). Source links open the original projects on GitHub. It does not fetch repository updates at query time.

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
docker build -t project-lens:v2.2 .
docker run --rm -p 127.0.0.1:8003:8000 \
  -e OLLAMA_URL=http://host.docker.internal:11434 \
  -e EMBED_MODEL=embeddinggemma \
  -e CHAT_MODEL=qwen2.5:7b project-lens:v2.2
```

Omit the `EMBED_MODEL` setting for keyword retrieval. The chat dropdown controls **Ask** and remembers your selection. **Compare models** always requests both chat models when search finds evidence.

## Model comparison

1. Open **Compare models** and select **Project notes** for six built-in questions. You can also upload a PDF and enter up to 20 questions, one per line. The seven-question NVIDIA preset requires your own matching report.
2. Choose **Compare both**. Expand the shared passages and check that the cited text supports each answer. A reference like `[2]` points to the second returned passage. Its PDF page number appears on the card.
3. Rate each answer **Correct**, **Partial** or **Incorrect**. Export the CSV before refreshing or changing sources. The export includes passage text.

### What the first manual trials showed

These examples come from [earlier runs with one sample PDF](EVALUATION.md). They describe how the app handled that document. The report's claims have not been independently verified here.

| Question | Qwen 2.5 7B | Llama 3.2 3B |
| --- | --- | --- |
| Who was the interim CEO? | Selected the page 2 excerpt naming Colette Kress. | Found a related passage but returned no verified short answer. |
| Why was Jensen Huang reinstated? | Described the board regaining confidence after further discussion. | Quoted the resignation and reinstatement dates without explaining why. |

The second example shows why a quote can be accurate yet miss the question. The two examples do not establish a model ranking. The dashboard separates generated responses, excerpts, unanswered questions, unavailable models and searches with no matches. **Valid source IDs** means the cited numbers exist. Human reviewers still need to check the claims.

Model times include loading, queueing and retries. Ollama may serialize the two requests. Retrieval is timed separately. See [EVALUATION.md](EVALUATION.md) for the review procedure and known failure cases.

## Architecture

```mermaid
flowchart TD
    N["12 project notes"] --> R["Retrieve up to 3 passages"]
    P["Uploaded PDF"] --> C["Extract text and split by page"]
    C --> R
    R -->|No match| X["Skip generation"]
    R -->|Search only| S["Show sources"]
    R -->|Ask| A["Selected model"]
    R -->|Compare| B["Shared evidence"]
    B --> Q["Qwen 2.5 7B"]
    B --> L["Llama 3.2 3B"]
    A --> V["Check citation IDs and retry if needed"]
    Q --> V
    L --> V
    V --> D["Answer, excerpt or no verified answer"]
```

- **Retrieval.** [FastAPI](app.py) uses scikit-learn TF-IDF cosine similarity. Hybrid ranking combines 55% lexical similarity and 45% embedding similarity. Project notes require a lexical score of 0.09. PDF search first looks for a score of at least 0.025 and can fall back to [related terms or embeddings](EVALUATION.md#pdf-retrieval-in-v22).
- **Page citations.** [PDF search](pdf_search.py) uses pypdf to extract text and splits each page into 180-word windows with 30 words of overlap. Window boundaries never cross pages.
- **Answer checks.** If a generated answer lacks valid citation numbers, the app asks the model to select evidence once more. For PDFs, it checks that the selected quote occurs in the source.
- **Ask shortcuts.** With generation enabled, Python handles supported confusion-matrix comparisons and can return a PDF section for an exact heading. Compare bypasses both shortcuts so the models handle those questions themselves.

### Why calculate classification errors in Python?

An early response confused **17 fewer missed fakes** with the total reduction in mistakes. The [test confusion matrices](https://github.com/AliHamzaraja/deepfake-detection/blob/main/results/test.json) show that ConvNeXt-Tiny also produced 675 fewer false positives. The calculation is reproducible.

| Model | False positives | Missed fakes | Total mistakes |
| --- | ---: | ---: | ---: |
| EfficientNetV2-S | 1,365 | 97 | 1,462 |
| ConvNeXt-Tiny | 690 | 80 | 770 |

**1,462 − 770 = 692 fewer mistakes.** Try asking “How many fewer mistakes did ConvNeXt-Tiny make compared to EfficientNetV2-S?” in **Ask**.

Other project sources include [Llama QLoRA](https://github.com/AliHamzaraja/llama-cti-qlora), [trajectory prediction](https://github.com/AliHamzaraja/trajectory-prediction) and [market basket analysis](https://github.com/AliHamzaraja/market-basket-analysis). The QLoRA experiment supplies evidence. The app uses the Ollama chat models you install.

## API

Open [FastAPI’s interactive docs](http://127.0.0.1:8003/docs) while the server is running.

| Endpoint | Purpose |
| --- | --- |
| `POST /documents` | Upload a multipart field named `file`. Returns a document ID, page count, skipped pages and chunk count. |
| `POST /ask` | Send a question. Set `generate` to true for an answer and optionally pass `chat_model`. |
| `POST /compare` | Retrieve once and return both model outcomes, timings and shared evidence. |
| `DELETE /documents/{key}` | Remove the temporary index using the document ID. |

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

The 38 tests cover [portfolio answers](test_app.py), [PDF handling](test_pdf.py), [PDF retrieval](test_retrieval.py) and [model comparison](test_compare.py). [GitHub Actions](.github/workflows/check.yml) runs the suite on pushes and pull requests. Tests mock model calls. Live answer quality and latency require a separate run.

- Upload trusted, unencrypted PDFs with selectable text. Limits are 10 MiB, 100 pages and 500 chunks. Image-only scans need OCR before upload.
- Use one server worker. The process keeps up to four document indexes in memory. Remove a PDF to delete its index. Restarting clears all indexes. Refreshing the tab loses the active ID but can leave the index cached. Uploads may temporarily spool to disk.
- Questions are independent even when previous messages remain visible. Refreshing or changing sources clears the conversation and comparison results.
- Keep the service on localhost. It has no authentication or rate limiting. When enabled, embeddings and generation send text to the configured Ollama host.
