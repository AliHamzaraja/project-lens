"""One temporary PDF index per upload. Use a single local server process."""
from io import BytesIO
from secrets import token_urlsafe
from threading import Lock
import re
import os
import pdf_rank
import pdf_ocr
import text_formats
import document_type
from time import monotonic
import lens_trace
import pdf_tables
import vector_store
import numpy as np
from fastapi import HTTPException
from pypdf import PdfReader
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MAX_BYTES = 10 * 1024 * 1024
_cache = {}
_lock = Lock()


def chunk_mode():
    mode = os.getenv("LENS_CHUNKS", "sentence")
    if mode not in ("fixed", "sentence"):
        raise ValueError("LENS_CHUNKS must be fixed or sentence")
    return mode


def split_page(text, mode=None):
    """Keep page boundaries intact, with 30 words of context across windows."""
    mode = mode or chunk_mode()
    words = text.split()
    start = 0
    while start < len(words):
        end = min(start + 180, len(words))
        if end < len(words) and mode == "sentence":
            end = next((i for i in range(end, start + 139, -1)
                        if words[i-1].endswith((".", "!", "?"))), end)
        yield " ".join(words[start:end])
        if end == len(words):
            break
        start = end - 30


def _append_chunks(chunks, number, text, mode):
    for chunk in split_page(text, mode):
        if len(chunks) >= 500 or len(chunk) > 12000:
            raise HTTPException(413, "Too much text. Try a shorter document.")
        chunks.append((number, chunk))


def extract(raw, page_lines=None, tables=None, ocr_pages=None):
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Choose a file up to 10 MB.")
    if pdf_ocr.image_type(raw):
        text = pdf_ocr.recognize(raw, 1, monotonic() + 30)
        if not text.strip():
            raise HTTPException(422, "No readable text found. Try a clearer photo with printed English text.")
        if page_lines is not None:
            page_lines[1] = [s.strip() for s in text.splitlines() if s.strip()]
        if ocr_pages is not None:
            ocr_pages.append(1)
        chunks = []
        _append_chunks(chunks, 1, text, chunk_mode())
        return 1, [], chunks
    if not raw.startswith(b"%PDF-"):
        raise HTTPException(422, "Choose a valid PDF, JPEG or PNG file.")
    mode = chunk_mode()
    try:
        reader = PdfReader(BytesIO(raw))
        if reader.is_encrypted:
            raise HTTPException(422, "Use an unencrypted PDF.")
        if len(reader.pages) > 100:
            raise HTTPException(413, "Choose a PDF of at most 100 pages.")
        chunks, skipped, texts = [], [], []
        use_ocr = pdf_ocr.status() != "off"
        attempts = 0
        for number, page in enumerate(reader.pages, 1):
            text, grids = pdf_tables.read_page(page)
            if use_ocr and not text.strip():
                if not attempts:
                    deadline = monotonic() + 120
                attempts += 1
                if attempts > pdf_ocr.MAX_PAGES:
                    raise HTTPException(413, "More than 20 pages need OCR. Split the PDF into smaller files.")
                text = pdf_ocr.recognize(raw, number, deadline)
                if text and ocr_pages is not None:
                    ocr_pages.append(number)
            if tables is not None and grids:
                tables[number] = grids
            if page_lines is not None:
                page_lines[number] = [line.strip() for line in text.splitlines() if line.strip()]
            if not text.strip():
                skipped.append(number)
            # A previously accepted PDF may exceed the limits after reflow.
            # Retry the whole document with fixed windows, without reparsing.
            if mode == "sentence":
                texts.append(text)
            try:
                _append_chunks(chunks, number, text, mode)
            except HTTPException as exc:
                if mode == "fixed" or exc.status_code != 413:
                    raise
                mode = "fixed"
                chunks.clear()
                for n, earlier in enumerate(texts, 1):
                    _append_chunks(chunks, n, earlier, mode)
                texts.clear()
        if not chunks:
            raise HTTPException(422, "OCR found no readable text. Try a clearer scan." if use_ocr else
                                "No readable text. Enable LENS_OCR=1 or run OCR on scanned pages first.")
        return len(reader.pages), skipped, chunks
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(422, "Could not read this PDF. Try exporting it again.") from error


# Keep short ampersand names as a single feature. Original text stays intact
# for citations and embeddings.
TOKEN = r"(?u)\b(?:\w+(?:&\w+)+|\w{2,})\b"
MIN_LEXICAL = .025
MIN_SEMANTIC = .60
MIN_MARGIN = .04


def normalize_terms(text):
    return re.sub(r"\b([a-z])\s*&\s*([a-z])\b", r"\1&\2", text.lower())


def expand_risk_terms(terms):
    """Only expand a general request. Avoid dropping a specific subject."""
    words = set(terms) - {"thing", "things", "parts", "part", "main", "biggest", "major", "report", "document", "business", "company", "future"}
    if words and words <= {"worry", "worries", "worried", "bad", "downsides",
                           "drawbacks", "problems", "disadvantages", "negatives", "risks", "challenges", "risk"}:
        return "risks concerns exposure drawbacks limitations weaknesses downside pressure commitments unused capacity failures challenges"
    return None


# A short verbatim span can disambiguate similar figures in flattened PDF tables.
def evidence_span(question, text):
    q = question.lower().strip(" ?.")
    multiple = re.search(r"\b(\d+(?:\.\d+)?)\s*[x×](?!\w)", q)
    amount = r"\$[\d,]+(?:\.\d+)?\s*(?:billion|million|trillion|[bmt])\b"
    if multiple and "revenue" in q and "multiple" in q and re.search("revenue needed|required revenue", text, re.I):
        pattern = r"(?<![\d.])" + re.escape(multiple[1]) + r"\s*[x×]\s+" + amount
        kind = "Revenue at requested multiple"
    elif re.fullmatch(r"how much (?:money )?did [\w.-]+ raise", q):
        pattern = (r"\b" + re.escape(q.split()[-2]) + r" received (?:about |approximately )?" + amount +
                   r" gross\.(?: [^.]{0,75}?" + amount + r" net[^.]{0,90}\.)?")
        kind = "Issuer proceeds"
    elif re.fullmatch(r"when can (?:existing )?(?:shareholders|holders|investors) sell (?:more |their )?shares", q):
        pattern = r"Earliest release date.{1,350}?Scheduled(?: [A-Za-z]+ \d{1,2}, \d{4} [\d,.]+ (?:million|billion) Scheduled)*(?: [^.]{1,120}?(?:conditions|conditional|subject to) [^.]{1,80}\.)?"
        kind = "Earliest release dates"
    else:
        # Match a segment named in the query, without assuming the company or value.
        segment = re.fullmatch(r"(?:what (?:is|was) (?:the )?)?([\w-]+(?: [\w-]+){0,3}?) (?:revenue |sales )?(share|revenue|sales)", q)
        if not segment:
            return None
        pattern = r"\b" + re.escape(segment[1]) + r"\s+" + amount + r"\s*/\s*\d+(?:\.\d+)?%"
        kind = "Segment share" if segment[2] == "share" else "Segment sales"
    match = re.search(pattern, text, re.I)
    if match:
        return {"label": kind, "quote": match[0]}
    return None


RRF_K = 60


def fusion_mode():
    mode = os.getenv("LENS_FUSION", "weighted")
    if mode not in ("weighted", "rrf"):
        raise ValueError("LENS_FUSION must be weighted or rrf")
    return mode


def reciprocal_rank_fusion(lexical, dense):
    """Rank all chunks within one PDF. Exact ties share their best rank."""
    def contribution(values):
        ranks = 1 + np.searchsorted(np.sort(-values), -values)
        return 1.0 / (RRF_K + ranks)

    # Scale both first-place votes to 1 for display, preserving order.
    return (contribution(lexical) + contribution(dense)) * ((RRF_K + 1) / 2)


def lexical_mode():
    mode = os.getenv("LENS_LEXICAL", "tfidf")
    if mode not in ("tfidf", "bm25"):
        raise ValueError("LENS_LEXICAL must be tfidf or bm25")
    return mode


class BM25:
    """Sparse BM25 over one PDF. Store term weights once per document."""
    def __init__(self, counts, k1=1.2, b=0.75):
        n = counts.shape[0]
        df = counts.getnnz(axis=0)
        self.idf = np.log1p((n - df + 0.5) / (df + 0.5))
        self.ceiling = (k1 + 1) * self.idf
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        weights = counts.astype(float).tocsr()
        weights.data *= self.ceiling[weights.indices] / (
            weights.data + np.repeat(norm, np.diff(weights.indptr)))
        self.weights = weights

    def score(self, query):
        # Count distinct in-vocabulary query features once. The query-specific
        # upper bound keeps lexical scores comparable with dense cosine scores.
        cols = query.indices
        if not len(cols):
            return np.zeros(self.weights.shape[0])
        raw = np.asarray(self.weights[:, cols].sum(axis=1)).ravel()
        return raw / self.ceiling[cols].sum()


class Document:
    def __init__(self, raw, name, embed=None, *, cache_dir=None, model=None):
        self.page_lines = {}
        tables = {}
        self.is_image = bool(pdf_ocr.image_type(raw))
        self.ocr_pages = []
        self.sectioned = text_formats.suffix(name) in text_formats.MIME
        if self.sectioned:
            groups = text_formats.sections(raw, name)
            self.pages, self.skipped, self.chunks = len(groups), [], []
            for n, lines in enumerate(groups, 1):
                self.page_lines[n] = lines
                _append_chunks(self.chunks, n, "\n".join(lines), chunk_mode())
        else:
            self.pages, self.skipped, self.chunks = extract(raw, self.page_lines, tables, self.ocr_pages)
        self.tables = pdf_tables.locate(tables, self.chunks)
        self.name = name
        self.document_type = document_type.classify(self.chunks)
        texts = [text for _, text in self.chunks]
        self.lexical_mode = lexical_mode()
        self.fusion = fusion_mode()
        self.vectorizer, self.index = self._build_index(self.lexical_mode, texts)
        self._alternate = None
        self._index_lock = Lock()
        self.trace_model = model
        self.embed = embed
        self.dense = None
        self.cache_ref = None
        self.vector_cache = "off"
        if embed:
            def encode():
                return np.vstack([embed(texts[i:i+16]) for i in range(0, len(texts), 16)])

            if cache_dir and model:
                self.dense, self.vector_cache, self.cache_ref = vector_store.load_or_embed(
                    cache_dir, model, raw, self.chunks, encode)
            else:
                self.dense = encode()

    @staticmethod
    def _build_index(mode, texts):
        factory = CountVectorizer if mode == "bm25" else TfidfVectorizer
        vectorizer = factory(stop_words="english", ngram_range=(1, 2),
                                  token_pattern=TOKEN, preprocessor=normalize_terms)
        try:
            matrix = vectorizer.fit_transform(texts)
            return vectorizer, BM25(matrix) if mode == "bm25" else matrix
        except ValueError as error:
            raise HTTPException(422, "No searchable words in this document.") from error

    def _index_for(self, mode):
        if mode == self.lexical_mode:
            return self.vectorizer, self.index
        if mode not in ("tfidf", "bm25"):
            raise ValueError("Unknown keyword index")
        # The second index shares extracted text and dense vectors with the first.
        with self._index_lock:
            if self._alternate is None:
                self._alternate = self._build_index(mode, [text for _, text in self.chunks])
            return self._alternate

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

    def search(self, question, query_embedding=None, variants="", *, grouped=False,
               lexical=None, fusion=None, rank=None):
        lexical_kind = lexical or self.lexical_mode
        vectorizer, index = self._index_for(lexical_kind)
        terms = {t for t in vectorizer.build_analyzer()(question) if " " not in t}
        if not terms:
            return []
        known = terms.intersection(vectorizer.vocabulary_)
        # A single generic term like "capital" is weak evidence when the
        # named subject following a preposition is absent from this PDF.
        subjects = re.findall(r"\b(?i:of|for|in|about)\s+([A-Z][a-z]{2,})\b", question)
        if len(known) <= 1 and any(w.lower() in terms - known for w in subjects):
            return []

        def similarity(text):
            query = vectorizer.transform([text])
            if lexical_kind == "bm25":
                return index.score(query)
            return cosine_similarity(query, index)[0]

        lexical = similarity(question)
        method = "hybrid" if self.dense is not None else "keyword"
        # Allow a report-wide risk question to name the document subject.
        subject = re.fullmatch(r"(?:what are (?:the )?)?(?:major |biggest |main )?(?:risks|challenges) facing (\w+)[?]?", question.strip(), re.I)
        if subject and subject[1].lower() not in known:
            return []
        if subject and subject[1].lower() in known:
            expanded = expand_risk_terms({"risks"})
        else:
            expanded = expand_risk_terms(terms)
        if expanded and not known.intersection({"bad", "worry", "drawbacks", "downsides"}):
            related = similarity(expanded)
            if subject:
                # Retain the named subject as a ranking signal, regardless of the file name.
                related = .75 * related + .25 * similarity(subject[1])
            if related.max() >= MIN_LEXICAL:
                lexical = related
                method = "expanded"

        if variants:
            # Keep original lexical and semantic evidence. Word variants can
            # recover a missed passage and rerank generic matches.
            related = similarity(variants)
            if related.max() >= MIN_LEXICAL:
                lexical = np.maximum(lexical, related) + .35 * related
                method = "expanded"

        # Search the full index for requested table rows before the top-three cut.
        spans = {i: span for i, (_, body) in enumerate(self.chunks)
                 if (span := evidence_span(question, body))}

        if len({span["quote"] for span in spans.values()}) > 1:
            spans.clear()  # Do not choose arbitrarily across periods.

        if not spans:
            spans = pdf_tables.cell_focus(question, self.tables)

        # Embed the user's actual question even when no indexed term matched.
        dense = None
        if self.dense is not None:
            dense = cosine_similarity(lens_trace.query_vector(self.embed, self.trace_model, question) if query_embedding is None else query_embedding, self.dense)[0]

        if spans or lexical.max() >= MIN_LEXICAL:
            scores = lexical if dense is None else .55 * lexical + .45 * dense
            if dense is not None and (fusion or self.fusion) == "rrf":
                weighted = scores
                scores = reciprocal_rank_fusion(lexical, dense)
                # Break fused ties by the previous blend, then by chunk order.
                order = np.lexsort((-weighted, -scores))
            else:
                order = np.argsort(-scores)
            ranked = [i for i in order if i in spans or lexical[i] >= MIN_LEXICAL]
            limit = 10 if (rank or pdf_rank.MODE) == "cross" else 3
            indices = sorted(ranked, key=lambda i: i not in spans)[:limit]
        else:
            if dense is None or dense.max() < MIN_SEMANTIC:
                return []
            # Reject uniformly similar results rather than always returning
            # the nearest chunk. Only offer the strongest semantic candidate.
            if len(dense) > 1 and dense.max() - np.median(dense) < MIN_MARGIN:
                return []
            method, scores, indices = "semantic", dense, [int(dense.argmax())]

        hits = []
        for i in indices:
            page, body = self.chunks[i]
            hits.append(dict(title=f"{self.name} · Page {page}", text=body,
                             page=page, score=round(float(scores[i]), 3), method=method))
            if self.sectioned:
                hits[-1].update(section=page, title=f"{self.name} · Section {page}")
            if self.is_image:
                hits[-1]["image"] = True
            if page in self.ocr_pages:
                hits[-1]["ocr"] = True
            if i in self.tables:
                hits[-1]["tables"] = self.tables[i]
            if i in spans:
                hits[-1]["focus"] = spans[i]
        if grouped:
            return hits
        if rank is None:
            return pdf_rank.order(question, [hits])
        return pdf_rank.order(question, [hits], rank=rank)


def scoped_key(key):
    scope = lens_trace.workspace.get()
    return (scope, key) if scope else key


def save(doc, key=None):
    original = key or token_urlsafe(24)
    key = scoped_key(original)
    with _lock:
        if key not in _cache and len(_cache) >= 4:
            del _cache[next(iter(_cache))]
        _cache[key] = doc
    return original


def get(key):
    key = scoped_key(key)
    with _lock:
        doc = _cache.get(key)
    if doc is None:
        raise HTTPException(404, "PDF expired. Please upload it again.")
    return doc


def remove(key):
    key = scoped_key(key)
    with _lock:
        doc = _cache.get(key)
        if doc and doc.cache_ref and not any(
                other != key and item.cache_ref == doc.cache_ref for other, item in _cache.items()):
            vector_store.remove(doc.cache_ref)
        _cache.pop(key, None)


def forget(key):
    key = scoped_key(key)
    with _lock:
        _cache.pop(key, None)
