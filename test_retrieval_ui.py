from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import app
import pdf_rank
import pdf_search
from test_pdf import fixture


class RetrievalSettingsTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app.app)
        self.raw = fixture("Ava was director of the store.", "A former director left in March.")
        self.doc = pdf_search.Document(self.raw, "Store.pdf")
        self.options = dict(lexical="bm25", fusion="weighted", rank="baseline")
        self.payload = dict(question="Who was director?", document_id="abc", retrieval=self.options)

    def test_concurrent_requests_leave_defaults_alone(self):
        original = self.doc.search("director")
        def query(kind):
            return self.doc.search("director", lexical=kind, rank="baseline")
        kinds = ["tfidf", "bm25"] * 8
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(query, kinds))
        self.assertNotEqual(results[0], results[1])
        self.assertEqual(results, results[:2] * 8)
        self.assertEqual(self.doc.search("director"), original)

    @patch.object(app, "DENSE", None)
    @patch.object(app, "neural_configured", return_value=False)
    def test_capabilities_and_invalid_requests(self, configured):
        data = self.client.get("/retrieval-options").json()
        self.assertFalse(data["dense"] or data["neural"])
        with patch.object(app, "active_pdf", return_value=self.doc):
            for change in [dict(fusion="rrf"), dict(rank="evidence"), dict(rank="cross"),
                           dict(lexical="other"), dict(model_path="x")]:
                body = dict(self.payload, retrieval={**self.options, **change})
                self.assertEqual(self.client.post("/ask", json=body).status_code, 422)
            self.assertEqual(self.client.post("/ask", json=dict(self.payload, document_id=None)).status_code, 422)

    @patch.object(app, "DENSE", None)
    @patch.object(app, "LIBRARY", None)
    def test_ask_compare_and_fallback(self):
        with patch.object(app, "active_pdf", return_value=self.doc), patch.object(app, "run_model", return_value={}):
            ask = self.client.post("/ask", json=self.payload).json()
            compare = self.client.post("/compare", json=self.payload).json()
            self.assertEqual(ask["sources"], compare["sources"])
            self.assertEqual(ask["retrieval"], dict(self.options, fusion=None))
            self.assertEqual(compare["retrieval"], "BM25 · baseline")
            old = self.client.post("/ask", json=dict(self.payload, retrieval=None)).json()
            self.assertEqual(old["sources"], self.doc.search(self.payload["question"]))

    @patch.object(app, "DENSE", "test")
    @patch.object(app, "neural_configured", return_value=True)
    def test_group_fusion_and_ranking(self, configured):
        def embed(texts):
            return np.ones((len(texts), 2))
        doc = pdf_search.Document(self.raw, "Store.pdf", embed)
        dense = doc.dense
        defaults = pdf_rank.MODE
        with patch.object(app, "active_pdf", return_value=doc), patch.object(app, "embed", embed), \
             patch.object(app, "saved_library") as library, patch.object(pdf_rank, "encoder") as encoder, \
             patch.object(pdf_search, "reciprocal_rank_fusion", wraps=pdf_search.reciprocal_rank_fusion) as fuse:
            library.return_value.listing.return_value = [dict(document_id=k, name=k) for k in ("a", "b")]
            encoder.return_value.predict.side_effect = lambda pairs, **kw: list(range(len(pairs)))
            settings = app.Retrieval(lexical="bm25", fusion="rrf", rank="evidence")
            hits = app.search_pdf(app.PdfGroup("a~b"), "director", settings)
            self.assertEqual(fuse.call_count, 2)
            self.assertEqual({h["document_id"] for h in hits[:2]}, {"a", "b"})
            encoder.return_value.predict.assert_called_once()
            self.assertIs(doc.dense, dense)
            self.assertEqual(pdf_rank.MODE, defaults)
