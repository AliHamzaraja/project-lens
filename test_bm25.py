import os
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

import benchmark_lexical
import pdf_search
from test_pdf import fixture


class LexicalTests(unittest.TestCase):
    def test_default_and_invalid(self):
        with patch.dict(os.environ):
            os.environ.pop("LENS_LEXICAL", None)
            self.assertEqual(pdf_search.lexical_mode(), "tfidf")
            os.environ["LENS_LEXICAL"] = "unknown"
            with self.assertRaisesRegex(ValueError, "LENS_LEXICAL"):
                pdf_search.lexical_mode()

    def test_weights_and_saturation(self):
        v = CountVectorizer()
        index = pdf_search.BM25(v.fit_transform(["beta beta common", "common", "common"]))
        self.assertGreater(index.idf[v.vocabulary_["beta"]], index.idf[v.vocabulary_["common"]])
        score = index.score(v.transform(["beta"]))
        np.testing.assert_allclose(score, [2 / (2 + 1.2 * (.25 + .75 * 3 / (5/3))), 0, 0])
        np.testing.assert_allclose(score, index.score(v.transform(["beta beta"])))
        np.testing.assert_array_equal(index.score(v.transform(["missing"])), [0, 0, 0])

    def test_length_normalization(self):
        v = CountVectorizer()
        index = pdf_search.BM25(v.fit_transform(["clinic", "clinic equipment grant"]))
        short, long = index.score(v.transform(["clinic"]))
        self.assertGreater(short, long)

    @patch.dict(os.environ, LENS_LEXICAL="bm25")
    def test_one_passage_and_no_match(self):
        doc = pdf_search.Document(fixture("Rosa Diaz became permanent manager on June 1."), "a.pdf")
        self.assertIsInstance(doc.index, pdf_search.BM25)
        self.assertEqual(doc.search("Who became permanent manager?")[0]["page"], 1)
        self.assertEqual(doc.search("unrelated"), [])
        self.assertEqual(doc.search("the and"), [])

    @patch.dict(os.environ, LENS_LEXICAL="bm25")
    def test_dense_blend(self):
        doc = pdf_search.Document(fixture("Clinic equipment grant.", "Clinic equipment grant."),
                                  "a.pdf", lambda texts: np.eye(2))
        hits = doc.search("clinic", query_embedding=np.array([[0., 1.]]))
        self.assertEqual(hits[0]["page"], 2)
        self.assertEqual(hits[0]["method"], "hybrid")

    def test_paired_report(self):
        row = dict(selection="A", question="Who?", gold=["A2"], ranked=["A1", "A2"], rr=.5)
        before = dict(rows=[row])
        result = benchmark_lexical.compare(before, dict(rows=[dict(row, ranked=["A2"], rr=1)]))
        self.assertEqual(result[0]["rr_delta"], .5)
        with self.assertRaises(ValueError):
            benchmark_lexical.compare(before, dict(rows=[dict(row, question="Why?")]))
