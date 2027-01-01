"""Bounded second-stage ranking. Only the original evidence text is scored."""
import os
import re
from functools import lru_cache
from threading import Lock

import pdf_evidence
import lens_trace
import numpy as np
from fastapi import HTTPException
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

MODE = os.getenv("LENS_RANK", "coverage")
if MODE not in {"baseline", "coverage", "cross", "evidence"}:
    raise ValueError("LENS_RANK must be baseline, coverage, cross or evidence")
_lock = Lock()


@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(os.environ["RERANK_MODEL"], local_files_only=True,
                        trust_remote_code=False, max_length=512, device="cpu")


def terms(text):
    return set(re.findall(r"\b\w{2,}\b", text.casefold())) - ENGLISH_STOP_WORDS


def promote_causes(question, ranked):
    """Move one explicit cause per responding PDF ahead of tentative leads."""
    if not pdf_evidence.cause_comparison(question, ranked):
        return ranked
    if (pdf_evidence.TENTATIVE.search(question) or pdf_evidence.DOUBT.search(question)
            or re.search(r"\b(?:theory|theories|dismissed|rejected|originally|speculated)\b", question, re.I)
            or any("focus" in h for h in ranked)):
        return ranked
    topic = terms(question) - {"actually", "ultimately", "caused", "cause", "root",
                               "actual", "confirmed", "reports", "report", "document", "documents"}
    if not topic:
        return ranked
    # Single-PDF hits have no document_id. Use copies only for sentence selection.
    sources = [dict(h, document_id=h.get("document_id", "")) for h in ranked]
    groups = pdf_evidence.candidates(sources, "cause")
    selected = set()
    for options in groups.values():
        if len(options) != 1:
            return ranked
        number, sentence = options[0]
        hit = ranked[number - 1]
        if (not topic.issubset(terms(sentence))
                or pdf_evidence.TENTATIVE.search(hit["text"])
                or pdf_evidence.LIMIT.search(hit["text"])
                or re.search(r"\b(?:reversed|refuted|invalidated|dismissed|mistaken|speculated)\b",
                             hit["text"], re.I)):
            return ranked
        selected.add(number)
    return ([h for i, h in enumerate(ranked, 1) if i in selected] +
            [h for i, h in enumerate(ranked, 1) if i not in selected])


def order(question, groups, *, rank=None):
    """Retain one candidate per responding PDF per round before filling extras."""
    with lens_trace.stage("ranking"):
        lens_trace.ranks(groups)
        return _order(question, groups, rank or MODE)


def _order(question, groups, rank):
    if rank == "baseline":
        return [group[i] for i in range(3) for group in groups if i < len(group)]
    candidates = [hit for group in groups for hit in group]
    if len(candidates) < 2:
        return candidates
    if rank in ("cross", "evidence"):
        try:
            with _lock:
                scores = np.asarray(encoder().predict(
                    [(question, h["text"]) for h in candidates],
                    batch_size=8, show_progress_bar=False)).reshape(-1)
            if len(scores) != len(candidates) or not np.isfinite(scores).all():
                raise ValueError("Expected one finite score per passage")
        except Exception as exc:
            raise HTTPException(503, "Check the local cross-encoder and RERANK_MODEL.") from exc
    else:
        query = terms(question)
        scores = [len(query & terms(h["text"])) for h in candidates]
    values = {id(h): s for h, s in zip(candidates, scores)}

    lens_trace.ranks(groups, values)

    def priority(hit):
        return ("focus" in hit, values[id(hit)])

    # Preserve the hybrid order inside each PDF in coverage mode.
    if rank in ("cross", "evidence"):
        groups = [sorted(group, key=priority, reverse=True) for group in groups]
    ranked = [hit for i in range(3)
            for hit in sorted((g[i] for g in groups if i < len(g)), key=priority, reverse=True)]
    return promote_causes(question, ranked) if rank == "evidence" else ranked
