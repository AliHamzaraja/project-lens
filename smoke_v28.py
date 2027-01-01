"""Run from docker-v28.sh with smoke_v27.py mounted read-only."""
import json
import math
import sys
from unittest import TestCase

from fastapi.testclient import TestClient

import app
import lens_trace
from smoke_v27 import check, fixture


def verify(neural):
    settings = dict(lexical="bm25", fusion="rrf" if neural else "weighted",
                    rank="evidence" if neural else "coverage")
    question = "What caused the shutdown?"
    lens_trace._vector.cache_clear()
    with TestClient(app.app) as client:
        assert "X-Lens-Trace" in client.get("/").text
        upload = client.post("/documents", files={"file": ("trace-check.pdf", fixture(), "application/pdf")})
        upload.raise_for_status()
        key = upload.json()["document_id"]
        request = dict(question=question, document_id=key, retrieval=settings, generate=False)
        ids = set()
        evidence = []
        for expected in (("miss", "hit") if neural else ("off", "off")):
            with TestCase().assertLogs(lens_trace.log, level="INFO") as logged:
                response = client.post("/ask", json=request)
            response.raise_for_status()
            header = response.headers["X-Lens-Trace"]
            assert [r.getMessage() for r in logged.records] == ["lens " + header]
            assert all(value not in header for value in
                       (question, key, "trace-check.pdf", "broken fan", "power surge")), header
            trace = json.loads(header)
            assert trace["route"] == "/ask" and trace["status"] == 200
            assert trace["cache"] == expected and trace["rank"] == settings["rank"], trace
            assert trace["lexical"] == "bm25" and trace["fusion"] == ("rrf" if neural else None)
            assert trace["id"] and trace["id"] not in ids
            ids.add(trace["id"])
            for stage in ("retrieval", "ranking", "total"):
                assert math.isfinite(trace[stage]) and 0 <= trace[stage] <= trace["total"], trace
            sources = response.json()["sources"]
            assert trace["count"] == len(sources) == 2
            assert [p["page"] for p in trace["pages"]] == [s["page"] for s in sources]
            evidence.append([(s["page"], s["text"]) for s in sources])
        assert evidence[0] == evidence[1], "Ordered passages changed"
    print("PASS traces and stable evidence | cache " + ("miss -> hit" if neural else "off"))


if __name__ == "__main__":
    neural = sys.argv[1] == "neural"
    check(neural)
    verify(neural)
