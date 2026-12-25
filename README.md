# Project Lens

**Ask questions about four machine learning experiments and inspect the evidence behind each answer.**

Project Lens is a local retrieval-augmented generation (RAG) app. It searches 12 curated experiment notes, links answers to the original research repositories, and uses Python for exact comparisons of classification errors.

[Example results](#example-results) · [Architecture](#architecture) · [Run locally](#run-locally) · [Tests](#tests-and-limitations)

![Project Lens shows 692 fewer mistakes for ConvNeXt-Tiny and the underlying confusion matrix counts](docs/project-lens.webp)

## Example results

| Question | What Project Lens returns | Source |
| --- | --- | --- |
| How many fewer mistakes did ConvNeXt-Tiny make than EfficientNetV2-S? | **692 fewer** on the same test set. The two models made 770 and 1,462 errors respectively. | [Test confusion matrices](https://github.com/AliHamzaraja/deepfake-detection/blob/main/results/test.json) |
| Why did JSON parsing failures decrease? | The training sequence limit doubled from 1,024 to 2,048 tokens to reduce truncation. Failures fell from **8 to 3** across 84 prompts. | [Llama QLoRA](https://github.com/AliHamzaraja/llama-cti-qlora#readme) |
| Did neighbors improve trajectory prediction? | Each graph model won on 6 of 12 videos. The paired tests found no statistically significant benefit from neighbor edges. | [Trajectory prediction](https://github.com/AliHamzaraja/trajectory-prediction#readme) |
| What is the capital of France? | “I couldn't find enough evidence in the project notes.” | Outside the corpus |

The numbers above describe the underlying experiments. The fourth repository, [Market Basket Analysis](https://github.com/AliHamzaraja/market-basket-analysis#readme), covers PySpark runtime and association rules. Browse all [12 notes](notes.json).

## Architecture

```mermaid
flowchart TD
    A["Browser or API client"] --> B["FastAPI · POST /ask"]
    B -->|Supported count comparison in answer mode| C["Python · confusion matrices"]
    C --> D["Calculated answer + source"]
    B -->|Other questions| E["Vocabulary check and retrieval"]
    N["12 notes · in-memory index"] --> E
    E -->|No match| F["Insufficient evidence"]
    E -->|Search mode| G["Up to 3 source cards"]
    E -->|Answer mode with matches| H["Ollama · Llama 3.2 3B"]
    H -->|Valid reference numbers| I["Answer + source cards"]
    H -->|Invalid or missing references| J["Select a passage by ID"]
    J -->|Valid selection| K["Exact passage + citation"]
    J -->|No valid selection| F
    H -->|Unknown| F
```

### Engineering decisions

- **Keep arithmetic reproducible.** In an early trial, the model confused 17 fewer missed fakes with the total reduction in errors. The [comparison function](app.py) now sums false positives and missed fakes for each model. The example above follows directly from `(1,365 + 97) − (690 + 80) = 692`.
- **Preserve exact terms during semantic search.** With embeddings enabled, the ranker combines 55% TF-IDF cosine similarity and 45% embedding cosine similarity. Each returned passage must also meet a minimum lexical score of 0.09.
- **Make answers inspectable.** If a response lacks valid citation numbers, the model gets one retry to select a source. The server then quotes the selected note verbatim or declines to answer.

## Technology stack

| Layer | Tools |
| --- | --- |
| Web interface | [HTML, CSS and JavaScript](index.html) |
| API | Python 3.12, FastAPI, Pydantic, Uvicorn |
| Retrieval | scikit-learn, NumPy, optional EmbeddingGemma |
| Local generation | Ollama, Llama 3.2 3B, HTTPX |
| Packaging and tests | [Docker](Dockerfile), unittest, [GitHub Actions](.github/workflows/check.yml) |

## Run locally

### Search without a model

Use Python 3.12 on macOS or Linux.

```bash
git clone https://github.com/AliHamzaraja/project-lens.git
cd project-lens
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --port 8000
```

Open [Project Lens](http://127.0.0.1:8000) or [interactive API docs](http://127.0.0.1:8000/docs). Select **Trajectory prediction** to see the retrieved notes.

### Enable local generation and hybrid retrieval

Stop the server with Ctrl+C. Start [Ollama](https://ollama.com/download) and run the following in the same environment. The initial model downloads require several GB of storage.

```bash
ollama pull llama3.2:3b
ollama pull embeddinggemma
EMBED_MODEL=embeddinggemma CHAT_MODEL=llama3.2:3b python -m uvicorn app:app --port 8000
```

Select **Generate a cited answer with local Ollama**. The chat model uses the standard Llama weights. The QLoRA experiment is part of the evidence collection. Omit `EMBED_MODEL` to keep keyword retrieval with chat enabled.

Try the API from another terminal.

```bash
curl -s http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Why did JSON parsing failures decrease?","generate":true}'
```

### Docker Desktop on Mac

With Ollama running on the host and both models installed, run these commands from the repository root.

```bash
docker build -t project-lens .
docker run --rm -p 127.0.0.1:8002:8000 \
  -e OLLAMA_URL=http://host.docker.internal:11434 \
  -e EMBED_MODEL=embeddinggemma \
  -e CHAT_MODEL=llama3.2:3b project-lens
```

Open [the containerized app](http://127.0.0.1:8002). For search alone, use `docker run --rm -p 127.0.0.1:8002:8000 project-lens` and leave generation unchecked.

## Tests and limitations

Run the [12 offline tests](test_app.py) in the Python environment.

```bash
env -u EMBED_MODEL python -m unittest -v
```

The suite covers retrieval, unsupported queries, API validation, numerical comparisons, citation recovery and service failures. It mocks model calls. Live model quality requires separate evaluation on unseen questions.

The index is rebuilt at startup from a fixed snapshot. Vocabulary filtering can miss paraphrases. Citation checks validate reference numbers only, so compare generated claims with the displayed passages. Keep the app local because it has no authentication or rate limiting.
