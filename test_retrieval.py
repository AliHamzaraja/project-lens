"""PDF retrieval regressions. No model downloads or private documents needed."""
import unittest
from unittest.mock import patch

import numpy as np

import app
from pdf_search import Document
from test_pdf import client, fixture, upload


def document(*pages, vectors=None):
    def embed(texts):
        return np.array([vectors[text] for text in texts])
    return Document(fixture(*pages), "example.pdf", embed if vectors else None)


class RetrievalTests(unittest.TestCase):
    def test_short_names(self):
        doc = document("A rating from S&P.", "R & D spending grew.")
        for q, page in [("What are S&P?", 1), ("s & p outcomes", 1), ("r&d", 2)]:
            self.assertEqual([hit["page"] for hit in doc.search(q)], [page])
        self.assertIn("R & D", doc.search("R&D")[0]["text"])

    def test_risk_expansion(self):
        doc = document("A meal plan.", "Project risks and limitations.")
        for q in ["What are the things to worry about?", "What is the bad part?", "Drawbacks?"]:
            hit, = doc.search(q)
            self.assertEqual((hit["page"], hit["method"]), (2, "expanded"))
        self.assertEqual(doc.search("Should I worry about tornadoes?"), [])

    def test_direct_match_before_expansion(self):
        doc = document("Bad weather.", "Trading risks.")
        self.assertEqual(doc.search("bad part")[0]["method"], "keyword")

    def test_semantic_only(self):
        doc = document("automobile", "railway", vectors={
            "automobile": [1, 0], "railway": [0, 1], "car": [.96, .28]})
        hit, = doc.search("car")
        self.assertEqual((hit["method"], hit["page"], hit["score"]), ("semantic", 1, .96))

    def test_weak_or_ambiguous(self):
        doc = document("automobile", "railway", vectors={
            "automobile": [1, 0], "railway": [0, 1], "uncertain": [1, 1],
            "ocean": [-1, 0]})
        for q in ["uncertain", "ocean", "what is the", "???"]:
            self.assertEqual(doc.search(q), [])

    def test_missing_named_subject(self):
        doc = document("Access to capital in Germany.")
        self.assertEqual(doc.search("What is the capital of France?"), [])
        self.assertTrue(doc.search("Access to capital in Germany?"))

    def test_unrelated_without_embeddings(self):
        doc = document("The company sold green apples.")
        for q in ["Who won the 2022 FIFA World Cup?", "Who is Ali Hamza?", "downsides"]:
            self.assertEqual(doc.search(q), [])

    def test_compare_and_ask_share_fallback(self):
        vectors = {"automobile": [1, 0], "railway": [0, 1], "car": [1, 0]}
        def embed(texts):
            return np.array([vectors[text] for text in texts])
        with patch.object(app, "DENSE", "demo"), patch.object(app, "embed", embed):
            key = upload(fixture("automobile", "railway")).json()["document_id"]
            self.addCleanup(client.delete, "/documents/" + key)
            payload = dict(document_id=key, question="car")
            search = client.post("/ask", json=payload).json()
            with patch.object(app, "ollama", return_value={"message": {"content": "automobile [1]"}}):
                pair = client.post("/compare", json=payload).json()
            self.assertEqual(search["sources"], pair["sources"])
            self.assertEqual(pair["sources"][0]["method"], "semantic")
            self.assertEqual(len(pair["results"]), 2)
