"""Request-scoped PDF diagnostics. Never emit raw inputs or source text."""
import json
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from time import perf_counter
from uuid import uuid4

import numpy as np

workspace = ContextVar("lens_workspace", default=None)
current = ContextVar("lens_trace", default=None)
log = logging.getLogger("uvicorn.error")


@contextmanager
def stage(name):
    state = current.get()
    if state is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        state[name] = (perf_counter() - start) * 1000


async def monitor(request, call_next):
    path = request.url.path
    if request.method != "POST" or path not in ("/chat", "/ask", "/compare"):
        return await call_next(request)
    state = dict(id=uuid4().hex, route=path, cache="off", pages=[])
    token = current.set(state)
    start = perf_counter()
    try:
        response = await call_next(request)
        response.headers["X-Lens-Trace"] = finish(state, start, response.status_code)
        return response
    finally:
        current.reset(token)


def finish(state, start, status):
    state["status"] = status
    state["total"] = (perf_counter() - start) * 1000
    if "search" in state:
        state["retrieval"] = max(0, state.pop("search") - state.get("ranking", 0))
    for key, value in state.items():
        if isinstance(value, float):
            state[key] = round(value, 3)
    encoded = json.dumps(state, separators=(",", ":"), allow_nan=False)
    if os.getenv("LENS_TRACE_LOG") == "1":
        log.info("lens %s", encoded)
    return encoded


def record(hits):
    state = current.get()
    if state is None:
        return
    state["count"] = len(hits)
    state["pages"] = [dict(page=int(h["page"]), score=float(h["score"]),
                           method=h["method"], focus=bool(h.get("focus")),
                           **state.get("_ranks", {}).get(id(h), {}))
                      for h in hits[:8] if "page" in h and "score" in h]
    state.pop("_ranks", None)


def ranks(groups, scores=None):
    state = current.get()
    if state is None:
        return
    state["_ranks"] = {}
    for doc, group in enumerate(groups, 1):
        for before, hit in enumerate(group, 1):
            entry = dict(group=doc, before=before)
            if scores is not None:
                entry["rankScore"] = round(float(scores[id(hit)]), 4)
            state["_ranks"][id(hit)] = entry


@lru_cache(maxsize=64)
def _vector(provider, model, question, scope=None):
    result = np.asarray(provider([question]))
    if result.ndim != 2 or result.shape[0] != 1 or not result.size or not np.isfinite(result).all():
        raise ValueError("Invalid embedding")
    if current.get() is not None:
        current.get()["cache"] = "miss"
    return result.copy()


def query_vector(provider, model, question):
    state = current.get()
    if state is None or os.getenv("LENS_QUERY_CACHE") != "1":
        return provider([question])
    state["cache"] = "hit"
    try:
        return _vector(provider, model, question, workspace.get()).copy()
    except Exception:
        state["cache"] = "error"
        raise
