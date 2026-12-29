"""Bounded second-stage ranking. Only the original evidence text is scored."""
import os
import re
from functools import lru_cache
from threading import Lock

import numpy as np
from fastapi import HTTPException
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

MODE = os.getenv("LENS_RANK", "coverage")
if MODE not in {"baseline", "coverage", "cross"}:
    raise ValueError("LENS_RANK must be baseline, coverage or cross")
_lock = Lock()


@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(os.environ["RERANK_MODEL"], local_files_only=True,
                        trust_remote_code=False, max_length=512, device="cpu")


def terms(text):
    return set(re.findall(r"\b\w{2,}\b", text.casefold())) - ENGLISH_STOP_WORDS


def order(question, groups):
    """Retain one candidate per responding PDF per round before filling extras."""
    if MODE == "baseline":
        return [group[i] for i in range(3) for group in groups if i < len(group)]
    candidates = [hit for group in groups for hit in group]
    if len(candidates) < 2:
        return candidates
    if MODE == "cross":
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

    def priority(hit):
        return ("focus" in hit, values[id(hit)])

    # Preserve the hybrid order inside each PDF in coverage mode.
    if MODE == "cross":
        groups = [sorted(group, key=priority, reverse=True) for group in groups]
    return [hit for i in range(3)
            for hit in sorted((g[i] for g in groups if i < len(g)), key=priority, reverse=True)]
