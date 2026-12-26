"""One temporary PDF index per upload. Use a single local server process."""
from io import BytesIO
from secrets import token_urlsafe
from threading import Lock
import re
import numpy as np
from fastapi import HTTPException
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MAX_BYTES = 10 * 1024 * 1024
_cache = {}
_lock = Lock()


def split_page(text):
    """Keep page boundaries intact, with 30 words of context across windows."""
    words = text.split()
    for start in range(0, len(words), 150):
        yield " ".join(words[start:start + 180])
        if start + 180 >= len(words):
            break


def extract(raw, page_lines=None):
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Choose a PDF under 10 MB.")
    if not raw.startswith(b"%PDF-"):
        raise HTTPException(422, "Choose a valid PDF file.")
    try:
        reader = PdfReader(BytesIO(raw))
        if reader.is_encrypted:
            raise HTTPException(422, "Use an unencrypted PDF.")
        if len(reader.pages) > 100:
            raise HTTPException(413, "Choose a PDF of at most 100 pages.")
        chunks, skipped = [], []
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            if page_lines is not None:
                page_lines[number] = [line.strip() for line in text.splitlines() if line.strip()]
            if not text.strip():
                skipped.append(number)
            for chunk in split_page(text):
                if len(chunks) >= 500 or len(chunk) > 12000:
                    raise HTTPException(413, "Too much text. Try a shorter document.")
                chunks.append((number, chunk))
        if not chunks:
            raise HTTPException(422, "No readable text. Run OCR on scanned pages first.")
        return len(reader.pages), skipped, chunks
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(422, "Could not read this PDF. Try exporting it again.") from error


class Document:
    def __init__(self, raw, name, embed=None):
        self.page_lines = {}
        self.pages, self.skipped, self.chunks = extract(raw, self.page_lines)
        self.name = name
        texts = [text for _, text in self.chunks]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        try:
            self.index = self.vectorizer.fit_transform(texts)
        except ValueError as error:
            raise HTTPException(422, "No searchable words in this document.") from error
        self.embed = embed
        self.dense = None
        if embed:
            self.dense = np.vstack([embed(texts[i:i+16]) for i in range(0, len(texts), 16)])

    def section(self, question, hit):
        """Return a bounded excerpt only for an exact standalone heading in this hit."""
        def normalize(value):
            clean = " ".join(value.split()).rstrip("?").casefold()
            return re.sub(r"^(?:the|an|a) ", "", clean)

        title = normalize(question)
        if len(title.split()) < 2 or title not in normalize(hit["text"]):
            return None
        lines = self.page_lines[hit["page"]]
        matches = [i for i, line in enumerate(lines) if normalize(line) == title]
        if len(matches) != 1:
            return None
        body = []
        for line in lines[matches[0]+1:]:
            if re.match(r"^(What|Why|When|How|Who|Where|Which)\b", line) and len(line.split()) <= 12:
                break
            if body and re.search(r"[.!?]\s*(?:\[\d+\])?$", body[-1]) and (
                re.fullmatch(r"[A-Z][^.!?:]{1,60}", line) and len(line.split()) <= 8
            ):
                break
            body.append(line)
            if len(" ".join(body)) > 1200:
                return None
        excerpt = " ".join(" ".join(body).split())
        if len(excerpt.split()) < 5 or excerpt not in hit["text"]:
            return None
        return excerpt

    def search(self, question):
        query = self.vectorizer.transform([question])
        if not query.nnz:
            return []
        lexical = cosine_similarity(query, self.index)[0]
        scores = lexical
        if self.dense is not None:
            scores = .55 * lexical + .45 * cosine_similarity(self.embed([question]), self.dense)[0]
        hits = []
        for i in np.argsort(-scores):
            if lexical[i] < .025:
                continue
            page, body = self.chunks[i]
            hits.append(dict(title=f"{self.name} · Page {page}", text=body,
                             page=page, score=round(float(scores[i]), 3)))
            if len(hits) == 3:
                break
        return hits


def save(doc):
    key = token_urlsafe(24)
    with _lock:
        if len(_cache) >= 4:
            del _cache[next(iter(_cache))]
        _cache[key] = doc
    return key


def get(key):
    with _lock:
        doc = _cache.get(key)
    if doc is None:
        raise HTTPException(404, "PDF expired. Please upload it again.")
    return doc


def remove(key):
    with _lock:
        _cache.pop(key, None)
