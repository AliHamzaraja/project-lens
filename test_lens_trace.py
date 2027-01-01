import json
import os
import unittest
from unittest.mock import Mock, patch
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from fastapi.testclient import TestClient
import app
import lens_trace as trace
from test_pdf import fixture


class TraceTests(unittest.TestCase):
    def setUp(self):
        doc = app.pdf_search.Document(fixture("Ava directed the store.", "The store closed."), "secret.pdf")
        handle = patch.object(app, "active_pdf", return_value=doc)
        handle.start()
        self.addCleanup(handle.stop)
        self.client = TestClient(app.app)
        self.query = dict(question="Who directed the store?", document_id="private")

    def test_request_scope(self):
        def request(i):
            result = self.client.post("/ask", json=self.query)
            self.assertEqual(result.status_code, 200)
            raw = result.headers["x-lens-trace"]
            for item in ["private", "Ava", "secret", "store"]:
                self.assertNotIn(item, raw)
            data = json.loads(raw)
            self.assertEqual([v["page"] for v in data["pages"]], [v["page"] for v in result.json()["sources"]])
            self.assertGreaterEqual(data["total"]+.002, data["retrieval"]+data["ranking"])
            self.assertNotIn("generation", data)
            return data["id"]
        with ThreadPoolExecutor(3) as pool:
            self.assertEqual(len(set(pool.map(request, range(5)))), 5)
        self.assertNotIn("x-lens-trace", self.client.get("/").headers)

    def test_validation_error(self):
        data = json.loads(self.client.post("/ask", json={}).headers["x-lens-trace"])
        self.assertEqual(data["status"], 422)
        self.assertEqual(data["pages"], [])

    @patch.object(app, "LIBRARY", None)
    @patch.object(app, "run_model", return_value={})
    def test_compare(self, model):
        result = self.client.post("/compare", json=self.query)
        self.assertEqual(result.status_code, 200)
        self.assertIn("generation", json.loads(result.headers["x-lens-trace"]))

    @patch.dict(os.environ, LENS_QUERY_CACHE="1")
    def test_cache(self):
        self.addCleanup(trace._vector.cache_clear)
        provider = Mock(return_value=np.array([[1.,2.]]))
        token = trace.current.set({})
        self.addCleanup(trace.current.reset, token)
        trace.query_vector(provider, "a", "q")[0,0]=5
        self.assertEqual(trace.current.get()["cache"], "miss")
        self.assertEqual(trace.query_vector(provider, "a", "q")[0,0], 1)
        self.assertEqual(trace.current.get()["cache"], "hit")
        trace.query_vector(provider, "b", "q")
        self.assertEqual(provider.call_count,2)
        provider.return_value = [[np.nan]]
        for _ in range(2):
            with self.assertRaises(ValueError):
                trace.query_vector(provider, "b", "bad")
        self.assertEqual(provider.call_count,4)

    @patch.object(app, "generate")
    def test_generation_log(self, generate):
        generate.return_value = dict(mode="generated", answer="Private result", sources=[])
        with patch.dict(os.environ, LENS_TRACE_LOG="1"), self.assertLogs("uvicorn.error") as logs:
            result = self.client.post("/ask", json=dict(self.query, generate=True))
        self.assertIn("generation", json.loads(result.headers["x-lens-trace"]))
        self.assertNotIn("Private result", str(logs.output))
        self.assertNotIn("store", str(logs.output))

    def test_gates(self):
        from check_quality import check
        values = dict(answerable=32, unsupported=8, **{"Recall@3": 1, "MRR@3": .70})
        with self.assertRaisesRegex(ValueError, "tfidf"):
            check({"runs": {"tfidf": {"summary": values}}}, {})
