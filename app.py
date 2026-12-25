"""Local portfolio Q&A. The server controls the corpus and all outbound URLs."""
import json
import os
import re
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).parent
HOST = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
CHAT = os.getenv("CHAT_MODEL", "llama3.2:3b")
DENSE = os.getenv("EMBED_MODEL")
NOTES = json.loads((ROOT / "notes.json").read_text())
documents = [title + " " + body for _, title, body in NOTES]
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
index = vectorizer.fit_transform(documents)
app = FastAPI(title="Project Lens")
UNKNOWN = "I couldn't find enough evidence in the project notes."


def ollama(endpoint, **data):
    response = httpx.post(HOST + "/api/" + endpoint, json=data, timeout=90)
    response.raise_for_status()
    return response.json()


def embed(texts):
    return np.asarray(ollama("embed", model=DENSE, input=texts)["embeddings"])


# Build the small in-memory vector index once per server process.
dense_index = embed(documents) if DENSE else None


def search(question):
    tokens = set(vectorizer.build_tokenizer()(question.lower())) - vectorizer.get_stop_words()
    known = tokens.intersection(vectorizer.vocabulary_)
    if len(known) / max(1, len(tokens)) < 0.4:
        return []
    lexical = cosine_similarity(vectorizer.transform([question]), index)[0]
    scores = lexical
    if dense_index is not None:
        semantic = cosine_similarity(embed([question]), dense_index)[0]
        scores = .55 * lexical + .45 * semantic
    # Require a lexical anchor even when dense reranking is enabled.
    hits = []
    for i in np.argsort(-scores)[:3]:
        if lexical[i] < .09:
            continue
        repo, title, body = NOTES[i]
        hits.append(dict(title=title, text=body, score=round(float(scores[i]), 3),
                         url=f"https://github.com/AliHamzaraja/{repo}#readme"))
    return hits


# Snapshot from results/test.json (git blob 5e450da7e8087a667ee2b45094a47035d7eae7a9).
# Rows = true class, columns = predicted class. Order: fake, real.
MATRICES = {"ConvNeXt-Tiny":[[5412,80],[690,4723]],"EfficientNetV2-S":[[5395,97],[1365,4048]]}
MATRIX_URL = "https://github.com/AliHamzaraja/deepfake-detection/blob/main/results/test.json"


def error_comparison(question):
    """Compute supported test-set counts independently of model arithmetic."""
    q = re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()
    if not (re.search(r"\bconvnext(?: tiny)?\b", q) and
            re.search(r"\befficientnet(?: ?v2)?(?: s)?\b", q)):
        return None
    if not re.search(r"\b(how many|number|count|difference|fewer|more|total)\b", q):
        return None
    if re.search(r"\b(train|training|validation|unseen|videos?|cost|percent|rate|other|new|why)\b", q) or '%' in question:
        return None
    fp = re.search(r"\bfalse (?:positives?|alarms?)\b", q)
    fn = re.search(r"\b(?:false negatives?|missed fakes?)\b", q)
    overall = re.search(r"\b(?:mistakes?|errors?|misclassifications?)\b", q)
    if not (overall or fp or fn):
        return None
    rows = []
    for name, matrix in MATRICES.items():
        misses, alarms = matrix[0][1], matrix[1][0]
        rows.append((name, alarms, misses))
    if overall or (fp and fn):
        metric, value = "mistakes", lambda r: r[1] + r[2]
    elif fp:
        metric, value = "false positives", lambda r: r[1]
    else:
        metric, value = "missed fakes", lambda r: r[2]
    low, high = sorted(rows, key=value)
    gap = value(high) - value(low)
    answer = (f"{low[0]} had {gap:,} fewer {metric} than {high[0]} "
              f"on the test set ({value(low):,} vs. {value(high):,}) [1].")
    evidence = " ".join(f"{name}: {a:,} false positives + {m:,} missed fakes = {a+m:,} mistakes."
                        for name, a, m in rows)
    return dict(mode="calculated", answer=answer, sources=[dict(
        title="Deepfake detection · Test confusion matrices", text=evidence, url=MATRIX_URL)])


def generate(question, hits):
    context = "\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits, 1))
    system = ("Answer only from the evidence. Mistakes and errors are synonyms. "
              "For a numerical question use the explicitly reported total when available. "
              "Do not confuse total errors with false positives. Cite the supporting "
              "passage with a bracketed number like [1]. If unsupported, return UNKNOWN.")
    messages = [{"role":"system","content":system},
                {"role":"user","content":f"Evidence:\n{context}\nQuestion: {question}"}]
    result = ollama("chat", model=CHAT, stream=False, options={"temperature": 0},
                    messages=messages)
    answer = result["message"]["content"].strip()
    if not answer or answer.upper().startswith("UNKNOWN"):
        return dict(mode="abstained", answer=UNKNOWN, reason="model_abstained", sources=hits)
    refs = re.findall(r"\[(\d+)\]", answer)
    if refs and all(n in {str(i) for i in range(1, len(hits)+1)} for n in refs):
        return dict(mode="generated", answer=answer, sources=hits, attempts=1)

    # Retry by selecting evidence rather than inventing a citation for unverified prose.
    choices = {str(i): h["text"] for i, h in enumerate(hits, 1)}
    schema = {"type":"object", "properties":{"source":{"type":"string",
              "enum":["0", *choices]}}, "required":["source"], "additionalProperties":False}
    retry = ollama("chat", model=CHAT, stream=False, format=schema,
                   options={"temperature":0}, messages=[
        {"role":"system","content":'Select the passage that directly answers the question. '
         'Return JSON {"source":"1"} for passage 1, or {"source":"0"} if none answers it.'},
        messages[1]])
    try:
        selection = json.loads(retry["message"]["content"])
    except (ValueError, TypeError):
        selection = None
    key = selection.get("source") if isinstance(selection, dict) else None
    if isinstance(key, str) and key in choices:
        return dict(mode="extractive", answer=f'From the project notes [{key}]: {choices[key]}',
                    sources=hits, attempts=2)
    return dict(mode="abstained", answer=UNKNOWN, sources=hits, attempts=2,
                reason="model_abstained" if key == "0" else "citation_error")


class Query(BaseModel):
    question: str = Field(min_length=2, max_length=500, pattern=r"\S")
    generate: bool = False


@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")


@app.post("/ask")
def ask(query: Query):
    if query.generate:
        calculated = error_comparison(query.question)
        if calculated:
            return calculated
    try:
        hits = search(query.question)
    except (httpx.HTTPError, KeyError, ValueError):
        return dict(mode="unavailable", answer="Embedding service unavailable.", sources=[])
    if not hits:
        return dict(mode="abstained", answer=UNKNOWN, sources=[])
    if not query.generate:
        return dict(mode="search", answer="Matching passages", sources=hits)
    try:
        return generate(query.question, hits)
    except (httpx.HTTPError, KeyError, ValueError, TypeError):
        return dict(mode="offline", answer="Local generator unavailable. Showing retrieved passages.", sources=hits)
