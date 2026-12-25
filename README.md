# Project Lens
A local FastAPI demo for exploring Ali Hamza’s four ML experiments. Start with **Why did JSON parsing failures decrease?** Then compare **Did neighbors improve trajectory prediction?** with **Who won the World Cup?**

## Mac quick start
Unzip and open Terminal in the folder containing app.py. Use Python 3.12.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m unittest -v
    python -m uvicorn app:app --port 8000

Open http://127.0.0.1:8000 (interactive API at /docs). Choose a topic or type a question. Search mode shows evidence only and requires no model. Press Control-C to stop.

## Local RAG
Install and open Ollama from https://ollama.com/download/mac and run these commands in Terminal. First downloads require internet and several GB of disk space.

    ollama pull llama3.2:3b
    ollama pull embeddinggemma

Stop the search server. In the same activated Python environment restart with

    EMBED_MODEL=embeddinggemma python -m uvicorn app:app --port 8000

Check **Generate a cited answer**. Expect a short answer with references like [1]. Compare it against the source cards and click through to the original README. This uses a stock local model, not the CTI adapter. To use only lexical retrieval with generation, omit EMBED_MODEL and pull just the chat model. If the embedding server is unavailable at startup, start Ollama or omit EMBED_MODEL. If generation fails the app labels its fallback and returns the retrieved sources.

    curl http://127.0.0.1:8000/ask -H 'Content-Type: application/json' -d '{"question":"How many association rules were found?","generate":true}'

## Design and limits
notes.json is a curated snapshot of 12 passages. Each row contains a GitHub repository slug, section title and evidence summary. Edit it and restart to rebuild the index. The four sources are https://github.com/AliHamzaraja/llama-cti-qlora, https://github.com/AliHamzaraja/deepfake-detection, https://github.com/AliHamzaraja/trajectory-prediction and https://github.com/AliHamzaraja/market-basket-analysis.

FastAPI → query vocabulary check → TF-IDF cosine similarity → optional dense cosine blend (55% lexical, 45% dense) → up to three notes → optional Ollama chat → citation range check. The in-memory index is appropriate for this small corpus. Coverage and similarity thresholds are heuristics. They may reject paraphrases or retrieve passages for unsupported questions. Citation checks verify reference numbers only. They do not prove factual support.

Run tests with EMBED_MODEL unset. The 12 authored retrieval examples and two off-topic checks are development smoke tests, not an independent benchmark. Chat and dense integration tests use mocks. Before claiming measured RAG performance, write fresh questions, include plausible missing facts, label relevant notes, compare retrieval modes, then manually score citation support and refusals. Do not claim a public deployment until one is running.

## Docker
    docker build -t project-lens .
    docker run --rm -p 127.0.0.1:8000:8000 project-lens

For Docker Desktop on Mac, setting OLLAMA_URL=http://host.docker.internal:11434 in the container requires a reachable host Ollama service. Native mode is simplest. Keep the demo local. There is no authentication or rate limiting.
