"""Run as a standalone process. Only synthetic PDFs are used."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch


def percentiles(values):
    ordered = sorted(values)
    if not ordered or not all(math.isfinite(v) for v in ordered):
        raise ValueError("Expected finite measurements")
    return {f"p{p}": round(ordered[math.ceil(len(ordered) * p / 100) - 1], 3)
            for p in (50, 95)}


def signature(sources):
    keys = ("document_id", "page", "text")
    ordered = [[s[k] for k in keys] for s in sources]
    return hashlib.sha256(json.dumps(ordered).encode()).hexdigest()


def measure(request, clear, size, rounds, seed=28):
    if size < 1 or rounds < 1:
        raise ValueError("Need at least one question and round")
    samples, failures = [], []
    rng = random.Random(seed)
    try:
        clear()
        first = request(0, False)
        for n in range(rounds):
            ids = list(range(size))
            rng.shuffle(ids)
            for enabled in ((False, True) if n % 2 == 0 else (True, False)):
                clear()
                for phase in ("unique", "repeat"):
                    for i in ids:
                        row = request(i, enabled)
                        expected = ("miss" if phase == "unique" else "hit") if enabled else "off"
                        if row["cache"] != expected:
                            failures.append(f"Round {n+1} Q{i+1} {phase} expected {expected}, got {row['cache']}")
                        samples.append(dict(row, phase=phase, enabled=enabled, question_id=i+1, round=n+1))
    finally:
        clear()
    by_key = {(s["round"], s["question_id"], s["phase"], s["enabled"]): s for s in samples}
    stats = {}
    for phase in ("unique", "repeat"):
        for enabled in (False, True):
            rows = [s for s in samples if s["phase"] == phase and s["enabled"] == enabled]
            counts = Counter(s["cache"] for s in rows)
            label = phase + ("_on" if enabled else "_off")
            stats[label] = dict(n=len(rows), cache=dict(counts),
                                hit_rate=counts["hit"]/len(rows) if enabled else None,
                                **{k: percentiles([s[k] for s in rows])
                                   for k in ("retrieval_ms", "ranking_ms", "total_ms")})
        deltas = []
        for s in samples:
            if s["phase"] != phase or not s["enabled"]:
                continue
            key = s["round"], s["question_id"]
            base = by_key[(*key, phase, False)]
            deltas.append(base["retrieval_ms"] - s["retrieval_ms"])
            if base["signature"] != s["signature"]:
                failures.append(f"Round {key[0]} Q{key[1]} {phase} cache changed ordered evidence")
            if phase == "repeat":
                for flag in (False, True):
                    if by_key[(*key, "unique", flag)]["signature"] != by_key[(*key, phase, flag)]["signature"]:
                        failures.append(f"Round {key[0]} Q{key[1]} unstable evidence, cache={flag}")
        stats[phase + "_paired_retrieval_saved_ms"] = percentiles(deltas)
    return dict(first_request=first, summary=stats, failures=failures, samples=samples)


def run(rank, rounds, limit=None):
    import app
    import benchmark
    import lens_trace
    from fastapi.testclient import TestClient
    from test_pdf import fixture

    suite = benchmark.load_suite("hard")
    questions = [(selection.split()[0], q) for selection, q, *_ in suite["cases"][:limit]]
    if len(set(q for _, q in questions)) != len(questions) or len(questions) > lens_trace._vector.cache_info().maxsize:
        raise ValueError("Use distinct questions that fit in the query cache")
    if not app.DENSE or (rank == "evidence" and not app.neural_configured()):
        raise RuntimeError("Check EMBED_MODEL and RERANK_MODEL or use --rank coverage")
    docs = {"lib_" + name: app.build_pdf(fixture(*pages), name + ".pdf")
            for name, pages in suite["pages"].items()}
    library = SimpleNamespace(listing=lambda: [dict(document_id=k, name=d.name) for k, d in docs.items()])
    pairs = {name: ["lib_" + x for x in pair] for pair in
             (("River", "Harbor"), ("Summit", "Valley")) for name in pair}
    settings = dict(lexical="bm25", fusion="rrf", rank=rank)

    def resolve(key):
        return app.PdfGroup(key) if "~" in key else docs[key]

    def request(i, enabled):
        os.environ["LENS_QUERY_CACHE"] = "1" if enabled else "0"
        name, question = questions[i]
        response = client.post("/ask", json=dict(document_ids=pairs[name], question=question,
                                                 retrieval=settings, generate=False))
        if response.status_code != 200:
            raise RuntimeError(f"Q{i+1} HTTP {response.status_code}: {response.text[:250]}")
        trace = json.loads(response.headers["X-Lens-Trace"])
        sources = response.json()["sources"]
        return dict(cache=trace["cache"], retrieval_ms=trace["retrieval"],
                    ranking_ms=trace.get("ranking", 0), total_ms=trace["total"],
                    count=len(sources), signature=signature(sources))

    with patch.dict(os.environ, {"LENS_TRACE_LOG": "0"}), patch.object(app, "active_pdf", resolve), \
            patch.object(app, "saved_library", lambda: library), TestClient(app.app) as client:
        report = measure(request, lens_trace._vector.cache_clear, len(questions), rounds)
    report["config"] = dict(settings, embedding=app.DENSE, rounds=rounds, questions=len(questions), seed=28)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", choices=["coverage", "evidence"], default="evidence")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    for key in ("CHROMA_DIR", "DOCUMENT_DIR"):
        os.environ.pop(key, None)
    os.environ.setdefault("EMBED_MODEL", "embeddinggemma")
    result = run(args.rank, args.rounds)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))
    raise SystemExit(int(bool(result["failures"])))
