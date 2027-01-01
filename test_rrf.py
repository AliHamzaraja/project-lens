import os
import unittest
from unittest.mock import patch

import numpy as np
import benchmark_lexical
import pdf_search as pdf
from test_pdf import fixture


class FusionTests(unittest.TestCase):
    def test_default_and_validation(self):
        with patch.dict(os.environ):
            os.environ.pop("LENS_FUSION", None)
            self.assertEqual(pdf.fusion_mode(), "weighted")
            os.environ["LENS_FUSION"] = "oops"
            with self.assertRaisesRegex(ValueError, "LENS_FUSION"):
                pdf.fusion_mode()

    def test_exact_formula_ties_and_symmetry(self):
        a = np.array([.8, .8, .1])
        b = np.array([.9, .7, .2])
        scores = pdf.reciprocal_rank_fusion(a, b)
        np.testing.assert_allclose(scores, [1, (1/61 + 1/62)*30.5, 61/63])
        np.testing.assert_array_equal(scores, pdf.reciprocal_rank_fusion(b, a))

    def test_rank_invariance(self):
        a = np.array([.99, .2, .1])
        b = np.array([.2, .7, .1])
        np.testing.assert_array_equal(pdf.reciprocal_rank_fusion(a, b),
                                      pdf.reciprocal_rank_fusion(a**2, b*2))

    @patch.dict(os.environ, LENS_FUSION="rrf")
    def test_without_embeddings(self):
        doc = pdf.Document(fixture("Clinic requested equipment.", "Clinic received approval."), "test")
        hits = doc.search("clinic approval")
        doc.fusion = "weighted"
        self.assertEqual(hits, doc.search("clinic approval"))

    @patch.dict(os.environ, LENS_FUSION="rrf")
    def test_hybrid_tie_break_and_eligibility(self):
        doc = pdf.Document(fixture("Clinic equipment.", "Clinic equipment.", "Gardening tools."),
                           "test", lambda texts: np.eye(3))
        hits = doc.search("clinic", query_embedding=np.array([[0., .5, 1.]]))
        self.assertEqual([h["page"] for h in hits], [2, 1])
        self.assertEqual(hits[0]["score"], round((1/61 + 1/62)*30.5, 3))
        # Identical dense ranks preserve original order.
        tied = doc.search("clinic", query_embedding=np.ones((1, 3)))
        self.assertEqual([h["page"] for h in tied], [1, 2])

    @patch.dict(os.environ, LENS_FUSION="rrf")
    def test_semantic_fallback(self):
        doc = pdf.Document(fixture("Clinic equipment.", "Gardening tools."),
                           "test", lambda texts: np.eye(2))
        self.assertEqual(doc.search("unseen", query_embedding=np.ones((1, 2))), [])
        hit = doc.search("unseen", query_embedding=np.array([[0., 1.]]))[0]
        self.assertEqual((hit["method"], hit["page"]), ("semantic", 2))

    def test_comparison_labels(self):
        row = dict(selection="A", question="Who?", gold=["A2"], ranked=["A1", "A2"], rr=.5)
        changes = benchmark_lexical.compare({"rows": [row]},
            {"rows": [dict(row, ranked=["A2"], rr=1)]}, ("weighted", "rrf"))
        self.assertEqual(changes[0]["weighted"], ["A1", "A2"])
        self.assertEqual(changes[0]["rrf"], ["A2"])
        self.assertEqual(changes[0]["rr_delta"], .5)
